"""Self-contained synthetic offline benchmark for full-duplex streaming profiles."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config import ActionFormat, DuplexProfile, DuplexSettings
from ..protocol import ActionKind
from ..providers.base import TurnContext
from ..runtime.virtual import VirtualDesktopRuntime
from .realtime_adapter import RealtimeDuplexPlanner
from .vllm_duplex import VllmDuplexPlanner


async def _emit_mock_response(
    ws: Any,
    *,
    is_aura: bool,
    action_format: ActionFormat,
    user_text: str,
) -> None:
    if "SILENT_CHECK" in user_text:
        if is_aura:
            await ws.send(json.dumps({"type": "response.listen"}))
            return
        delta = "<|silent|>"
    elif action_format == "skydive_17":
        delta = "move 500,500\nclick" if "Step: 1" in user_text else "stop"
    elif "Step: 1" in user_text:
        delta = json.dumps({"action": "click", "x": 500, "y": 500, "label": "CONFIRM"})
    else:
        delta = json.dumps({"action": "done", "reason": "Confirmed via duplex"})

    if is_aura:
        event = {"type": "response.output_audio_transcript.delta", "delta": f"<|respond|>{delta}"}
    else:
        event = {"type": "response.text.delta", "delta": delta}
    await ws.send(json.dumps(event))
    await ws.send(json.dumps({"type": "response.done", "response": {"status": "completed"}}))


def _make_mock_realtime_handler(
    stats: dict[str, int], *, action_format: ActionFormat = "skydive_17"
) -> Any:
    """Create an in-process mock `/v1/realtime?duplex=1` server supporting `aura_silent` & `minicpm_tdm`."""

    async def _handler(ws: Any) -> None:
        stats["ws_connections"] = stats.get("ws_connections", 0) + 1
        # Emit an unsolicited session.created to verify handshake resilience.
        await ws.send(json.dumps({"type": "session.created", "session": {"ready": True}}))

        is_aura = False
        aura_user_text = ""
        last_item_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                session_cfg = msg.get("session") or {}
                extra_body = session_cfg.get("extra_body")
                if isinstance(extra_body, dict):
                    if "aura_system_prompt" in extra_body:
                        is_aura = True
                    if "aura_user_text" in extra_body:
                        aura_user_text = str(extra_body.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": session_cfg}))
            elif mtype == "conversation.item.create":
                item = msg.get("item") or {}
                parts = item.get("content") or []
                if parts and isinstance(parts[0], dict):
                    last_item_text = str(parts[0].get("text") or "")
            elif mtype == "response.cancel":
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "cancelled"}})
                )
            elif (
                mtype == "input_audio_buffer.commit"
                and is_aura
                and msg.get("create_response") is True
            ) or mtype == "response.create":
                await _emit_mock_response(
                    ws,
                    is_aura=is_aura,
                    action_format=action_format,
                    user_text=aura_user_text if is_aura else last_item_text,
                )

    return _handler


def _extract_last_user_text(messages: list[Any]) -> str:
    if not messages or not isinstance(messages[-1], dict):
        return ""
    content = messages[-1].get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _build_mock_vllm_app(
    stats: dict[str, int],
    *,
    action_format: ActionFormat,
    silent_token_id: int,
    im_end_token_id: int,
) -> FastAPI:
    """Create an in-process mock stock-vLLM `/v1/chat/completions` SSE server."""
    app = FastAPI(title="MySky Mock vLLM Bench")

    @app.post("/v1/chat/completions")
    async def _chat_completions(request: Request) -> StreamingResponse:
        body = await request.json()
        stats["http_requests"] = stats.get("http_requests", 0) + 1
        req_num = stats["http_requests"]

        if body.get("stream") is not True:
            raise HTTPException(status_code=400, detail="stream must be True")
        if body.get("skip_special_tokens") is not False:
            raise HTTPException(status_code=400, detail="skip_special_tokens must be False")
        if body.get("include_stop_str_in_output") is not True:
            raise HTTPException(status_code=400, detail="include_stop_str_in_output must be True")
        if body.get("chat_template_kwargs") != {"enable_thinking": False}:
            raise HTTPException(status_code=400, detail="missing enable_thinking=False")
        if body.get("stop_token_ids") != [silent_token_id, im_end_token_id]:
            raise HTTPException(status_code=400, detail="invalid stop_token_ids")

        messages = body.get("messages") or []
        user_text = _extract_last_user_text(messages)
        logit_bias = body.get("logit_bias")

        if "SILENT_CHECK" in user_text:
            if logit_bias is not None:
                raise HTTPException(status_code=400, detail="passive turn must omit logit_bias")
            sse_chunks = [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "<|silent|>"},
                            "finish_reason": "stop",
                            "stop_reason": silent_token_id,
                        }
                    ]
                }
            ]
        else:
            if logit_bias != {str(silent_token_id): -100}:
                raise HTTPException(
                    status_code=400,
                    detail=f"active turn {req_num} missing silent_token_id logit_bias",
                )
            if "Step: 1" in user_text:
                if len(messages) != 2:
                    raise HTTPException(
                        status_code=400,
                        detail=f"passive silent turn leaked into history (len={len(messages)})",
                    )
                if action_format == "skydive_17":
                    text_out = "<|respond|>move 500,500\nclick<|im_end|>"
                else:
                    text_out = (
                        "<|respond|>"
                        + json.dumps({"action": "click", "x": 500, "y": 500, "label": "CONFIRM"})
                        + "<|im_end|>"
                    )
            else:
                if len(messages) != 4:
                    raise HTTPException(
                        status_code=400,
                        detail=f"step 2 expected 4-message persistent prefix, got {len(messages)}",
                    )
                if action_format == "skydive_17":
                    text_out = "<|respond|>stop<|im_end|>"
                else:
                    text_out = (
                        "<|respond|>"
                        + json.dumps({"action": "done", "reason": "Confirmed via vllm_native"})
                        + "<|im_end|>"
                    )
            sse_chunks = [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": text_out},
                            "finish_reason": "stop",
                            "stop_reason": im_end_token_id,
                        }
                    ]
                }
            ]

        async def _stream() -> AsyncIterator[str]:
            for chunk in sse_chunks:
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")

    return app


async def _run_vllm_native_bench(
    *,
    action_format: ActionFormat,
    video_stream_fps: float,
) -> dict[str, Any]:
    stats = {"http_requests": 0}
    defaults = DuplexSettings()
    app = _build_mock_vllm_app(
        stats,
        action_format=action_format,
        silent_token_id=defaults.silent_token_id,
        im_end_token_id=defaults.im_end_token_id,
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    srv_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)

    port = server.servers[0].sockets[0].getsockname()[1]
    cfg = DuplexSettings(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="synthetic-vllm_native",
        profile="vllm_native",
        action_format=action_format,
        video_stream_fps=max(0.0, min(4.0, video_stream_fps)),
    )
    planner = VllmDuplexPlanner(cfg)
    runtime = VirtualDesktopRuntime()
    try:
        t0 = time.perf_counter()
        frame1 = runtime.capture_frame(1)

        # Turn 0: passive cognitive silent gate check (must omit logit_bias and not mutate history)
        silent_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=0,
                goal="SILENT_CHECK",
                frame=frame1,
                passive_frame=True,
            )
        )

        # Turn 1: explicit text goal -> click CONFIRM (with silent_token logit_bias)
        step1_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=1,
                goal="Click CONFIRM button",
                frame=frame1,
            )
        )
        runtime.dispatch(step1_res.action, "bench-1")

        # Turn 2: visual follow-up on updated screen -> stop/done reusing persistent KV prefix
        frame2 = runtime.capture_frame(2)
        step2_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=2,
                goal="Click CONFIRM button",
                frame=frame2,
            )
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        await planner.close()
        server.should_exit = True
        await srv_task

    return {
        "profile": "vllm_native",
        "action_format": action_format,
        "silent_gate_noop": silent_res.action.kind is ActionKind.NOOP,
        "step1_action": step1_res.action.kind.value,
        "step2_action": step2_res.action.kind.value,
        "confirm_clicks": runtime.buttons[0].clicked_count,
        "http_requests": stats["http_requests"],
        "ws_connections": 0,
        "total_ms": round(total_ms, 2),
    }


async def run_duplex_bench(
    *,
    profile: DuplexProfile = "vllm_native",
    action_format: ActionFormat = "skydive_17",
    video_stream_fps: float = 1.5,
) -> dict[str, Any]:
    """Run an offline 3-turn benchmark (silent gate + Step 1 text goal click + Step 2 visual follow-up)."""
    if profile == "vllm_native":
        return await _run_vllm_native_bench(
            action_format=action_format,
            video_stream_fps=video_stream_fps,
        )

    stats = {"ws_connections": 0}
    async with websockets.serve(
        _make_mock_realtime_handler(stats, action_format=action_format), "127.0.0.1", 0
    ) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model=f"synthetic-{profile}",
            profile=profile,
            action_format=action_format,
            video_stream_fps=max(0.0, min(4.0, video_stream_fps)),
        )
        planner = RealtimeDuplexPlanner(cfg)
        runtime = VirtualDesktopRuntime()

        t0 = time.perf_counter()
        frame1 = runtime.capture_frame(1)

        # Turn 0: cognitive silent gate check
        silent_res = await planner.plan(
            TurnContext(session_id="bench", revision=1, step=0, goal="SILENT_CHECK", frame=frame1)
        )

        # Turn 1: explicit text goal -> click CONFIRM
        step1_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=1,
                goal="Click CONFIRM button",
                frame=frame1,
            )
        )
        runtime.dispatch(step1_res.action, "bench-1")

        # Turn 2: visual follow-up on updated screen -> stop/done on reused persistent WS
        frame2 = runtime.capture_frame(2)
        step2_res = await planner.plan(
            TurnContext(
                session_id="bench",
                revision=1,
                step=2,
                goal="Click CONFIRM button",
                frame=frame2,
            )
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        await planner.close()

        return {
            "profile": profile,
            "action_format": action_format,
            "silent_gate_noop": silent_res.action.kind is ActionKind.NOOP,
            "step1_action": step1_res.action.kind.value,
            "step2_action": step2_res.action.kind.value,
            "confirm_clicks": runtime.buttons[0].clicked_count,
            "ws_connections": stats["ws_connections"],
            "total_ms": round(total_ms, 2),
        }

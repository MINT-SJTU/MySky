"""Comprehensive unit and integration tests for native stock-vLLM full-duplex (`vllm_mysky`)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from mysky.cli import build_parser, main
from mysky.client import MySkyController
from mysky.config import (
    AppSettings,
    DuplexSettings,
    GatewaySettings,
    ModelSettings,
    SafetySettings,
    validate_http_base_url,
)
from mysky.duplex import (
    RealtimeDuplexPlanner,
    VllmDuplexPlanner,
    is_silent_output,
    strip_duplex_control_tags,
)
from mysky.duplex.bench import run_duplex_bench
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, FrameRecord
from mysky.providers import PlannerError, TurnContext
from mysky.runtime import VirtualDesktopRuntime
from mysky.skydive_dsl import SKYDIVE_17_SYSTEM_PROMPT

_EXPECTED_SKYDIVE_PROMPT_SHA256 = "5cb831af891f958d93f93a2361650c17a0df5cb36349d640f0488e7b026dee37"


def _sse_bytes(chunks: list[dict[str, Any]], *, include_done: bool = True) -> bytes:
    lines: list[str] = [": keep-alive\n\n"]
    for chunk in chunks:
        lines.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
    if include_done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _single_chunk_sse(
    content: str,
    *,
    finish_reason: str | None = "stop",
    stop_reason: Any = 248046,
    include_done: bool = True,
) -> bytes:
    return _sse_bytes(
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": content},
                        "finish_reason": finish_reason,
                        "stop_reason": stop_reason,
                    }
                ]
            }
        ],
        include_done=include_done,
    )


def _mk_frame(
    seq: int,
    *,
    payload: bytes | None = None,
    window_title: str = "Google Chrome",
    ax_tree: str = "",
) -> FrameRecord:
    data = payload if payload is not None else f"jpeg-frame-{seq}".encode()
    return FrameRecord(
        frame_seq=seq,
        captured_ms=seq * 1000,
        width=1280,
        height=720,
        jpeg_bytes=data,
        digest=f"d-{seq}",
        window_title=window_title,
        ax_tree=ax_tree,
    )


def test_skydive_system_prompt_sha256_lock() -> None:
    digest = hashlib.sha256(SKYDIVE_17_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    assert digest == _EXPECTED_SKYDIVE_PROMPT_SHA256


def test_strip_duplex_control_tags_handles_vllm_im_end_endoftext_and_im_start() -> None:
    assert strip_duplex_control_tags("<|respond|>move 60,181\nclick<|im_end|>") == (
        "move 60,181\nclick"
    )
    assert strip_duplex_control_tags("<|im_start|><|respond|>move 60,181\nclick<|im_end|>") == (
        "move 60,181\nclick"
    )
    assert strip_duplex_control_tags("<|respond|>stop<|endoftext|>") == "stop"
    assert strip_duplex_control_tags("<|silent|><|im_end|>") == "<|silent|>"
    assert is_silent_output("<|silent|><|im_end|>") is True
    assert is_silent_output("<|im_end|>") is True
    assert is_silent_output("<|endoftext|>") is True
    assert is_silent_output("<|respond|><|im_end|>") is True
    assert (
        strip_duplex_control_tags(
            "<|im_start|><|respond|><0 seconds>\nmove 500,500\nclick</|respond|><|im_end|>"
        )
        == "move 500,500\nclick"
    )
    # Inner tags and trailing <|im_start|> must NOT be stripped (fail closed).
    assert strip_duplex_control_tags("move 10,20<|im_end|>\nclick") == "move 10,20<|im_end|>\nclick"
    assert strip_duplex_control_tags("stop<|im_start|>") == "stop<|im_start|>"


def test_vllm_mysky_config_env_cli_and_url_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "MYSKY_DUPLEX_PROFILE",
        "MYSKY_DUPLEX_BASE_URL",
        "MYSKY_DUPLEX_WS_URL",
        "MYSKY_DUPLEX_MODEL",
        "MYSKY_DUPLEX_MAX_IMAGE_ROUNDS",
        "MYSKY_DUPLEX_EVICT_IMAGE_ROUNDS",
        "MYSKY_DUPLEX_SILENT_TOKEN_ID",
        "MYSKY_DUPLEX_IM_END_TOKEN_ID",
        "MYSKY_DUPLEX_ENABLE_THINKING",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = DuplexSettings.from_env()
    assert defaults.profile == "vllm_mysky"
    assert defaults.model == "syding9/MySky-9B-v2"
    assert defaults.base_url == "http://127.0.0.1:8000/v1"
    assert defaults.max_image_rounds == 6
    assert defaults.evict_image_rounds == 3
    assert defaults.silent_token_id == 248070
    assert defaults.im_end_token_id == 248046
    assert defaults.enable_thinking is False

    # Clamping max_image_rounds (1..16) and evict_image_rounds (1..max_image_rounds)
    monkeypatch.setenv("MYSKY_DUPLEX_MAX_IMAGE_ROUNDS", "0")
    monkeypatch.setenv("MYSKY_DUPLEX_EVICT_IMAGE_ROUNDS", "99")
    low = DuplexSettings.from_env()
    assert low.max_image_rounds == 1
    assert low.evict_image_rounds == 1

    monkeypatch.setenv("MYSKY_DUPLEX_MAX_IMAGE_ROUNDS", "99")
    monkeypatch.setenv("MYSKY_DUPLEX_EVICT_IMAGE_ROUNDS", "0")
    monkeypatch.setenv("MYSKY_DUPLEX_ENABLE_THINKING", "true")
    high = DuplexSettings.from_env()
    assert high.max_image_rounds == 16
    assert high.evict_image_rounds == 1
    assert high.enable_thinking is True

    monkeypatch.delenv("MYSKY_DUPLEX_MAX_IMAGE_ROUNDS")
    monkeypatch.delenv("MYSKY_DUPLEX_EVICT_IMAGE_ROUNDS")
    monkeypatch.delenv("MYSKY_DUPLEX_ENABLE_THINKING")

    # Ergonomic HTTP fallback from MYSKY_DUPLEX_WS_URL when MYSKY_DUPLEX_BASE_URL is unset
    monkeypatch.setenv("MYSKY_DUPLEX_WS_URL", "https://vllm.example.com/v1/")
    fallback_cfg = DuplexSettings.from_env()
    assert fallback_cfg.base_url == "https://vllm.example.com/v1"
    monkeypatch.delenv("MYSKY_DUPLEX_WS_URL")

    # Negative or bool token IDs rejected
    with pytest.raises(ValueError, match="silent_token_id"):
        DuplexSettings(silent_token_id=-1)
    with pytest.raises(ValueError, match="im_end_token_id"):
        DuplexSettings(im_end_token_id=-5)
    with pytest.raises(ValueError, match="silent_token_id"):
        DuplexSettings(silent_token_id=True)

    monkeypatch.setenv("MYSKY_DUPLEX_SILENT_TOKEN_ID", "-2")
    with pytest.raises(ValueError, match="silent_token_id"):
        DuplexSettings.from_env()
    monkeypatch.delenv("MYSKY_DUPLEX_SILENT_TOKEN_ID")

    # Profile mismatch fail-fast
    with pytest.raises(ValueError, match="vllm_mysky"):
        RealtimeDuplexPlanner(DuplexSettings(profile="vllm_mysky"))
    with pytest.raises(ValueError, match="vllm_mysky"):
        VllmDuplexPlanner(DuplexSettings(profile="aura_silent"))

    # Endpoint resolution & URL fail-closed validation (strictly base_url; never hijacked by ws_url)
    p_default = VllmDuplexPlanner(DuplexSettings())
    assert p_default.endpoint == "http://127.0.0.1:8000/v1/chat/completions"
    p_exact = VllmDuplexPlanner(
        DuplexSettings(base_url="http://127.0.0.1:8000/v1/chat/completions/")
    )
    assert p_exact.endpoint == "http://127.0.0.1:8000/v1/chat/completions"
    p_ignore_ws = VllmDuplexPlanner(DuplexSettings(ws_url="https://stale.example.com/v1/"))
    assert p_ignore_ws.endpoint == "http://127.0.0.1:8000/v1/chat/completions"

    # Explicit MYSKY_DUPLEX_BASE_URL=http://127.0.0.1:8000/v1 MUST NOT be hijacked by stale WS_URL
    monkeypatch.setenv("MYSKY_DUPLEX_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("MYSKY_DUPLEX_WS_URL", "https://stale.example.com/v1")
    explicit_env_cfg = DuplexSettings.from_env()
    assert explicit_env_cfg.base_url == "http://127.0.0.1:8000/v1"
    assert (
        VllmDuplexPlanner(explicit_env_cfg).endpoint == "http://127.0.0.1:8000/v1/chat/completions"
    )
    monkeypatch.delenv("MYSKY_DUPLEX_BASE_URL")
    monkeypatch.delenv("MYSKY_DUPLEX_WS_URL")

    bad_port = 99999
    for bad_url in (
        "",
        "ws://127.0.0.1:8000/v1",
        "wss://example.com/v1",
        "ftp://example.com/v1",
        "http://user:pass@127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1?api_key=secret",
        "http://127.0.0.1:8000/v1?token=abc",
        "http://127.0.0.1:8000/v1\nX-Evil: 1",
        "http:///v1",
        f"http://127.0.0.1:{bad_port}/v1",
    ):
        with pytest.raises(ValueError):
            validate_http_base_url(bad_url)
        with pytest.raises(ValueError):
            VllmDuplexPlanner(DuplexSettings(base_url=bad_url))

    # CLI flags & bad base URL exit code 2
    parser = build_parser()
    gw_args = parser.parse_args(
        [
            "gateway",
            "--duplex-profile",
            "vllm_mysky",
            "--duplex-base-url",
            "http://127.0.0.1:8000/v1",
        ]
    )
    assert gw_args.duplex_profile == "vllm_mysky"
    assert gw_args.duplex_base_url == "http://127.0.0.1:8000/v1"

    bench_defaults = parser.parse_args(["duplex-bench"])
    assert bench_defaults.profile == "vllm_mysky"

    assert main(["gateway", "--duplex-base-url", "ws://127.0.0.1:8000/v1"]) == 2
    assert (
        main(
            [
                "gateway",
                "--duplex-profile",
                "vllm_mysky",
                "--duplex-url",
                "ws://127.0.0.1:8000/v1/realtime?duplex=1",
            ]
        )
        == 2
    )

    # Ergonomic CLI fallback: --duplex-url http(s)://... populates base_url for vllm_mysky
    captured_app: list[Any] = []
    monkeypatch.setattr("mysky.cli.uvicorn.run", lambda app, **kw: captured_app.append(app))
    rc = main(
        [
            "gateway",
            "--duplex-profile",
            "vllm_mysky",
            "--duplex-url",
            "https://vllm.example.com/v1/",
        ]
    )
    assert rc == 0
    assert len(captured_app) == 1
    assert isinstance(captured_app[0].state.mysky.planner, VllmDuplexPlanner)
    assert (
        captured_app[0].state.mysky.planner.endpoint
        == "https://vllm.example.com/v1/chat/completions"
    )

    # Explicit CLI --duplex-base-url http://127.0.0.1:8000/v1 with stale HTTP MYSKY_DUPLEX_WS_URL
    captured_app.clear()
    monkeypatch.setenv("MYSKY_DUPLEX_WS_URL", "https://stale.example.com/v1")
    rc2 = main(
        [
            "gateway",
            "--duplex-profile",
            "vllm_mysky",
            "--duplex-base-url",
            "http://127.0.0.1:8000/v1",
        ]
    )
    monkeypatch.delenv("MYSKY_DUPLEX_WS_URL")
    assert rc2 == 0
    assert len(captured_app) == 1
    assert (
        captured_app[0].state.mysky.planner.endpoint == "http://127.0.0.1:8000/v1/chat/completions"
    )


@pytest.mark.asyncio
async def test_vllm_mysky_wire_contract_skydive_json_and_silent_gates() -> None:
    captured_bodies: list[dict[str, Any]] = []
    captured_headers: list[dict[str, str]] = []
    responses: list[bytes] = [
        # 1. Passive turn -> stop_reason=248070 + <|silent|>
        _single_chunk_sse("<|silent|>", stop_reason=248070),
        # 2. Passive turn -> stop_reason="<|silent|>" with empty text
        _single_chunk_sse("", stop_reason="<|silent|>"),
        # 3. Active turn -> skydive_17 click with <|respond|>...<|im_end|>
        _single_chunk_sse("<|respond|>move 60,181\nclick<|im_end|>", stop_reason=248046),
        # 4. Steered passive frame -> must override logit_bias and commit
        _single_chunk_sse("<|im_start|><|respond|>stop<|im_end|>", stop_reason=248046),
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:8000/v1/chat/completions"
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        captured_headers.append(dict(request.headers))
        payload = responses.pop(0)
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    cfg = DuplexSettings(
        profile="vllm_mysky",
        base_url="http://127.0.0.1:8000/v1",
        model="syding9/MySky-9B-v2",
        api_key="unit-key",
        action_format="skydive_17",
    )
    planner = VllmDuplexPlanner(cfg, client=client)
    f1 = _mk_frame(1, window_title="Google Chrome")
    f2 = _mk_frame(2, window_title="Google Chrome")

    # 1) Passive frame -> NOOP, no logit_bias, NOT committed
    r_p1 = await planner.plan(TurnContext("s-wire", 1, 0, "Watch GitHub", f1, passive_frame=True))
    assert r_p1.action.kind is ActionKind.NOOP
    assert r_p1.action.reason == "duplex_silent_gate"

    # 2) Passive frame stopping on "<|silent|>" string stop_reason -> NOOP, NOT committed
    r_p2 = await planner.plan(TurnContext("s-wire", 1, 0, "Watch GitHub", f1, passive_frame=True))
    assert r_p2.action.kind is ActionKind.NOOP
    assert r_p2.action.reason == "duplex_silent_gate"

    # 3) Active turn -> includes logit_bias, commits <|respond|>move 60,181\nclick (without <|im_end|>)
    r_a1 = await planner.plan(TurnContext("s-wire", 1, 1, "Click Issues", f1))
    assert r_a1.action.kind is ActionKind.CLICK
    assert r_a1.action.target is not None
    assert (r_a1.action.target.x, r_a1.action.target.y) == (60, 181)

    # 4) Passive frame WITH live steering -> includes logit_bias and reuses committed Turn 1 prefix
    r_steer = await planner.plan(
        TurnContext(
            "s-wire",
            1,
            2,
            "Click Issues",
            f2,
            passive_frame=True,
            steering_text="Actually stop now",
        )
    )
    assert r_steer.action.kind is ActionKind.DONE
    await planner.close()
    await client.aclose()

    assert len(captured_bodies) == 4
    assert captured_headers[0]["authorization"] == "Bearer unit-key"
    for body in captured_bodies:
        assert body["stream"] is True
        assert body["skip_special_tokens"] is False
        assert body["include_stop_str_in_output"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["stop_token_ids"] == [248070, 248046]
        assert body["messages"][0] == {"role": "system", "content": SKYDIVE_17_SYSTEM_PROMPT}

    # Passive turns omitted logit_bias and never mutated history
    assert "logit_bias" not in captured_bodies[0]
    assert "logit_bias" not in captured_bodies[1]
    assert len(captured_bodies[2]["messages"]) == 2
    assert captured_bodies[2]["logit_bias"] == {"248070": -100}

    # Steered Turn 2 reused Turn 1's committed assistant message without <|im_end|>
    assert captured_bodies[3]["logit_bias"] == {"248070": -100}
    assert len(captured_bodies[3]["messages"]) == 4
    assert captured_bodies[3]["messages"][2] == {
        "role": "assistant",
        "content": "<|respond|>move 60,181\nclick",
    }

    # Verify JSON action_format + deduplicated stop_token_ids
    json_bodies: list[dict[str, Any]] = []

    def _json_handler(request: httpx.Request) -> httpx.Response:
        json_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            content=_single_chunk_sse(
                '<|respond|>{"action":"click","x":111,"y":222,"label":"Go"}<|im_end|>'
            ),
            headers={"content-type": "text/event-stream"},
        )

    jclient = httpx.AsyncClient(transport=httpx.MockTransport(_json_handler))
    jplanner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            action_format="json",
            silent_token_id=248070,
            im_end_token_id=248070,
        ),
        client=jclient,
    )
    jr = await jplanner.plan(TurnContext("s-json", 1, 1, "Click Go", f1))
    assert jr.action.kind is ActionKind.CLICK
    assert jr.action.target is not None
    assert (jr.action.target.x, jr.action.target.y) == (111, 222)
    assert json_bodies[0]["stop_token_ids"] == [248070]
    await jplanner.close()
    await jclient.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_batch_eviction_ax_stripping_and_passive_non_mutation() -> None:
    """Verify K=6 / evict=3 batch eviction, AX stripping on evicted turns, and passive immutability."""
    captured_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if "logit_bias" not in body:
            return httpx.Response(
                200,
                content=_single_chunk_sse("<|silent|>", stop_reason=248070),
                headers={"content-type": "text/event-stream"},
            )
        turn_no = sum(1 for b in captured_bodies if "logit_bias" in b)
        x = 100 + turn_no * 10
        return httpx.Response(
            200,
            content=_single_chunk_sse(f"<|respond|>move {x},200\nclick<|im_end|>"),
            headers={"content-type": "text/event-stream"},
        )

    def _count_images(messages: list[dict[str, Any]]) -> int:
        count = 0
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                count += sum(1 for part in content if part.get("type") == "image_url")
        return count

    def _user_text_at(messages: list[dict[str, Any]], user_turn_idx: int) -> str:
        # user_turn_idx 0 -> messages[1], 1 -> messages[3], ...
        content = messages[1 + user_turn_idx * 2]["content"]
        if isinstance(content, str):
            return content
        return "\n".join(part["text"] for part in content if part.get("type") == "text")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            max_image_rounds=6,
            evict_image_rounds=3,
            max_session_turns=20,
        ),
        client=client,
    )

    # Active Turns 1..6: strictly append-only (1..6 images) with unique AX trees per turn
    for step in range(1, 7):
        frame = _mk_frame(
            step,
            window_title=f"App-{step}",
            ax_tree=f"[1] AXButton 'Btn-{step}' center=(100,200)",
        )
        res = await planner.plan(TurnContext("s-evict", 1, step, "Run multi-step", frame))
        assert res.action.kind is ActionKind.CLICK
        assert _count_images(captured_bodies[-1]["messages"]) == step

    # Passive silent check after Turn 6: must stay <= 6 images AND NOT mutate committed history!
    p_frame = _mk_frame(99, window_title="App-6")
    p_res = await planner.plan(
        TurnContext("s-evict", 1, 6, "Run multi-step", p_frame, passive_frame=True)
    )
    assert p_res.action.kind is ActionKind.NOOP
    assert _count_images(captured_bodies[-1]["messages"]) == 4  # 6 - 3 evicted + 1 passive
    assert len(planner._sessions["s-evict"].turns) == 6
    assert sum(1 for t in planner._sessions["s-evict"].turns if t.image_b64 is not None) == 6

    # Active Turn 7: overflows 6+1 > 6 -> batch-evicts turns 0,1,2 (images & AX stripped!)
    f7 = _mk_frame(7, window_title="App-7", ax_tree="[1] AXButton 'Btn-7' center=(170,200)")
    await planner.plan(TurnContext("s-evict", 1, 7, "Run multi-step", f7))
    msgs7 = captured_bodies[-1]["messages"]
    assert _count_images(msgs7) == 4  # turns 3,4,5 + current turn 6 (0-indexed)
    for evicted_idx in (0, 1, 2):
        assert isinstance(msgs7[1 + evicted_idx * 2]["content"], str)
        evicted_txt = _user_text_at(msgs7, evicted_idx)
        assert f"Btn-{evicted_idx + 1}" not in evicted_txt
        assert "accessibility tree" not in evicted_txt.lower()
        assert "Run multi-step" in evicted_txt
    for kept_idx in (3, 4, 5):
        assert isinstance(msgs7[1 + kept_idx * 2]["content"], list)
        kept_txt = _user_text_at(msgs7, kept_idx)
        assert f"Btn-{kept_idx + 1}" in kept_txt

    # Turns 8 & 9: append-only (5 and 6 images); Turn 10: second batch eviction -> 4 images!
    for step, expected_imgs in ((8, 5), (9, 6), (10, 4)):
        f = _mk_frame(step, window_title=f"App-{step}")
        await planner.plan(TurnContext("s-evict", 1, step, "Run multi-step", f))
        assert _count_images(captured_bodies[-1]["messages"]) == expected_imgs

    # Rebase when max_session_turns is reached
    small_planner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", max_session_turns=2),
        client=client,
    )
    await small_planner.plan(TurnContext("s-rebase", 1, 1, "Goal", _mk_frame(1)))
    await small_planner.plan(TurnContext("s-rebase", 1, 2, "Goal", _mk_frame(2)))
    await small_planner.plan(TurnContext("s-rebase", 1, 3, "Goal", _mk_frame(3)))
    assert len(captured_bodies[-1]["messages"]) == 2  # freshly rebased on Turn 3

    await small_planner.close()
    await planner.close()
    await client.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_cancel_inflight_live_http_stream_and_recovery() -> None:
    """Barge-in cancel_inflight() aborts real HTTP SSE mid-stream, skips commit, and recovers."""
    stream_started = asyncio.Event()
    client_disconnected = asyncio.Event()
    request_count = 0
    seen_message_counts: list[int] = []

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def _completions(request: Request) -> StreamingResponse:
        nonlocal request_count
        body = await request.json()
        request_count += 1
        req_id = request_count
        seen_message_counts.append(len(body["messages"]))

        async def _gen() -> AsyncIterator[str]:
            if req_id == 2:
                # Slow mid-stream turn that yields 1 chunk and stalls until cancelled
                chunk = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "<|respond|>move 10,"},
                            "finish_reason": None,
                        }
                    ]
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                stream_started.set()
                try:
                    for _ in range(100):
                        if await request.is_disconnected():
                            client_disconnected.set()
                            return
                        await asyncio.sleep(0.02)
                except asyncio.CancelledError:
                    client_disconnected.set()
                    raise
                return

            out = (
                "<|respond|>move 500,500\nclick<|im_end|>"
                if req_id == 1
                else "<|respond|>stop<|im_end|>"
            )
            chunk = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": out},
                        "finish_reason": "stop",
                        "stop_reason": 248046,
                    }
                ]
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    srv_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]

    planner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", base_url=f"http://127.0.0.1:{port}/v1")
    )
    f1 = _mk_frame(1)
    f2 = _mk_frame(2)
    f3 = _mk_frame(3)
    try:
        # Turn 1 commits cleanly
        r1 = await planner.plan(TurnContext("s-barge", 1, 1, "Open Issues", f1))
        assert r1.action.kind is ActionKind.CLICK
        assert len(planner._sessions["s-barge"].turns) == 1

        # Turn 2 stalls mid-stream; cancel_inflight aborts it cleanly without committing
        t2 = asyncio.create_task(planner.plan(TurnContext("s-barge", 1, 2, "Open Issues", f2)))
        await asyncio.wait_for(stream_started.wait(), timeout=2.0)
        await planner.cancel_inflight("s-barge")
        with pytest.raises(PlannerError, match="cancelled"):
            await asyncio.wait_for(t2, timeout=2.0)

        assert len(planner._sessions["s-barge"].turns) == 1  # cancelled turn NOT committed!
        assert not planner._sessions["s-barge"].lock.locked()

        # Turn 3 immediately acquires lock, reuses Turn 1 prefix (len=4), and succeeds
        r3 = await planner.plan(
            TurnContext("s-barge", 1, 3, "Open Issues", f3, steering_text="Stop now")
        )
        assert r3.action.kind is ActionKind.DONE
        assert seen_message_counts == [2, 4, 4]
        assert len(planner._sessions["s-barge"].turns) == 2

        # on_revision_reset & on_session_close evict immediately
        planner.on_revision_reset("s-barge", 2)
        assert "s-barge" not in planner._sessions
        await planner.plan(TurnContext("s-close", 1, 1, "Stop", f1))
        assert "s-close" in planner._sessions
        planner.on_session_close("s-close")
        assert "s-close" not in planner._sessions
    finally:
        await planner.close()
        server.should_exit = True
        await srv_task


def test_vllm_mysky_sync_hooks_without_loop_lru_cap_and_push_video_dedup() -> None:
    from mysky.duplex.vllm_duplex import _MAX_SESSIONS, _VllmSession

    planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"))
    assert planner.supports_persistent_stream() is True
    assert (
        VllmDuplexPlanner(
            DuplexSettings(profile="vllm_mysky", persistent_session=False)
        ).supports_persistent_stream()
        is False
    )

    # Sync reset/close without running loop must not raise
    s1 = _VllmSession(revision=1)
    s2 = _VllmSession(revision=1)
    planner._sessions["s1"] = s1
    planner._sessions["s2"] = s2
    planner.on_revision_reset("s1", 2)
    planner.on_session_close("s2")
    assert s1.closed is True and s2.closed is True
    assert planner._sessions == {}

    # LRU cap prevents unbounded session memory growth
    for i in range(_MAX_SESSIONS + 5):
        planner._get_or_create_session(f"lru-{i}", 1)
    assert len(planner._sessions) == _MAX_SESSIONS
    assert "lru-0" not in planner._sessions
    assert f"lru-{_MAX_SESSIONS + 4}" in planner._sessions

    # push_video_frame deduplicates digests without creating session turns
    f1 = _mk_frame(1, payload=b"img-a")
    f2 = _mk_frame(2, payload=b"img-b")
    f_empty = _mk_frame(3, payload=b"")
    assert asyncio.run(planner.push_video_frame("stateless", f1)) is False
    assert asyncio.run(planner.push_video_frame("s-vid", f_empty)) is False
    assert asyncio.run(planner.push_video_frame("s-vid", f1)) is True
    assert asyncio.run(planner.push_video_frame("s-vid", f1)) is False
    assert asyncio.run(planner.push_video_frame("s-vid", f2)) is True
    assert "s-vid" not in planner._sessions


@pytest.mark.asyncio
async def test_vllm_mysky_fail_closed_errors_never_mutate_history() -> None:
    """HTTP errors, truncated EOF, bad JSON, oversize streams, partial silent stop, and timeouts fail closed."""
    f1 = _mk_frame(1)
    f2 = _mk_frame(2)

    error_cases: list[tuple[str, httpx.Response, str]] = [
        (
            "http_500",
            httpx.Response(500, content=b"backend\nexploded\x00" + b"X" * 4000),
            "HTTP 500",
        ),
        (
            "premature_eof",
            httpx.Response(
                200,
                content=_sse_bytes(
                    [{"choices": [{"index": 0, "delta": {"content": "<|respond|>move 10,20"}}]}],
                    include_done=False,
                ),
            ),
            "terminate cleanly with stop",
        ),
        (
            "malformed_json",
            httpx.Response(200, content=b"data: {not-json}\n\ndata: [DONE]\n\n"),
            "malformed JSON",
        ),
        (
            "non_object_chunk",
            httpx.Response(200, content=b"data: [1, 2, 3]\n\ndata: [DONE]\n\n"),
            "non-object JSON",
        ),
        (
            "non_string_delta",
            httpx.Response(
                200,
                content=_sse_bytes(
                    [
                        {
                            "choices": [
                                {"index": 0, "delta": {"content": 123}, "finish_reason": "stop"}
                            ]
                        }
                    ]
                ),
            ),
            "must be a string",
        ),
        (
            "oversize_stream",
            httpx.Response(
                200,
                content=_single_chunk_sse("A" * 70_000),
            ),
            "exceeded maximum length",
        ),
        (
            "partial_then_silent_stop",
            httpx.Response(
                200,
                content=_single_chunk_sse("<|respond|>move 10,20", stop_reason=248070),
            ),
            "silent token after partial output",
        ),
        (
            "aborted_finish_reason",
            httpx.Response(
                200,
                content=_single_chunk_sse("<|respond|>stop", finish_reason="abort"),
            ),
            "terminate cleanly with stop",
        ),
        (
            "mid_stream_error_obj",
            httpx.Response(
                200,
                content=_sse_bytes([{"error": {"message": "OOM"}}]),
            ),
            "upstream error",
        ),
    ]

    for label, err_resp, match_pat in error_cases:
        call_no = 0

        def _handler(
            request: httpx.Request,
            bad_resp: httpx.Response = err_resp,
        ) -> httpx.Response:
            nonlocal call_no
            _ = request
            call_no += 1
            if call_no == 1:
                return httpx.Response(
                    200, content=_single_chunk_sse("<|respond|>move 10,20\nclick")
                )
            return bad_resp

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"), client=client)
        r1 = await planner.plan(TurnContext(f"s-{label}", 1, 1, "Click", f1))
        assert r1.action.kind is ActionKind.CLICK
        assert len(planner._sessions[f"s-{label}"].turns) == 1

        with pytest.raises(PlannerError, match=match_pat):
            await planner.plan(TurnContext(f"s-{label}", 1, 2, "Click", f2))
        assert len(planner._sessions[f"s-{label}"].turns) == 1, label
        await planner.close()
        await client.aclose()

    # Empty image fails fast without HTTP request
    empty_planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"))
    with pytest.raises(PlannerError, match="valid image frame"):
        await empty_planner.plan(TurnContext("s-empty", 1, 1, "Click", _mk_frame(1, payload=b"")))
    await empty_planner.close()

    # Timeout fails closed and does not commit
    async def _slow_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        await asyncio.sleep(2.0)
        return httpx.Response(200, content=_single_chunk_sse("<|respond|>stop"))

    tclient = httpx.AsyncClient(transport=httpx.MockTransport(_slow_handler))
    tplanner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", turn_timeout_s=0.1), client=tclient
    )
    with pytest.raises(PlannerError, match="timed out"):
        await tplanner.plan(TurnContext("s-to", 1, 1, "Click", f1))
    assert len(tplanner._sessions["s-to"].turns) == 0
    await tplanner.close()
    await tclient.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_streaming_partial_isolation_and_parse_retry_safety() -> None:
    captured_bodies: list[dict[str, Any]] = []
    replies: list[str] = [
        "<|respond|>move 500,500\nclick<|im_end|>",  # Turn 1 persistent
        "<|respond|>move 100,100\nclick<|im_end|>",  # streaming_partial (ephemeral!)
        "<|respond|>click<|im_end|>",  # Turn 2 attempt 1 (invalid bare click)
        "<|respond|>move 222,333\nclick<|im_end|>",  # Turn 2 attempt 2 (recovered!)
        "<|respond|>invalid_dsl_garbage<|im_end|>",  # Turn 3 attempt 1 (fails)
        "<|respond|>still_invalid_garbage<|im_end|>",  # Turn 3 attempt 2 (fails)
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=_single_chunk_sse(replies.pop(0)))

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", max_parse_retries=1),
        client=client,
    )
    f1 = _mk_frame(1)
    f2 = _mk_frame(2)

    # 1) Turn 1 commits 1 turn
    r1 = await planner.plan(TurnContext("s-iso", 1, 1, "Click CONFIRM", f1))
    assert r1.action.kind is ActionKind.CLICK
    assert len(planner._sessions["s-iso"].turns) == 1

    # 2) streaming_partial runs ephemerally without logit_bias and without touching sess.turns
    r_part = await planner.plan(
        TurnContext("s-iso", 1, 2, "Click top left", f2, streaming_partial=True)
    )
    assert r_part.action.kind is ActionKind.CLICK
    assert "logit_bias" not in captured_bodies[1]
    assert len(captured_bodies[1]["messages"]) == 2
    assert len(planner._sessions["s-iso"].turns) == 1

    # 3) Turn 2 retries parse failure on request copy and commits ONLY 1 turn upon success
    r2 = await planner.plan(TurnContext("s-iso", 1, 2, "Click target", f2))
    assert r2.action.kind is ActionKind.CLICK
    assert r2.action.target is not None
    assert (r2.action.target.x, r2.action.target.y) == (222, 333)
    assert len(captured_bodies[2]["messages"]) == 4
    assert len(captured_bodies[3]["messages"]) == 4
    assert "Previous output failed Skydive-17 validation" in str(captured_bodies[3]["messages"][-1])
    assert len(planner._sessions["s-iso"].turns) == 2

    # 4) Turn 3 exhausts retries -> raises PlannerError and leaves sess.turns untouched (still 2)
    with pytest.raises(PlannerError, match="invalid Skydive-17"):
        await planner.plan(TurnContext("s-iso", 1, 3, "Click target", f2))
    assert len(planner._sessions["s-iso"].turns) == 2

    await planner.close()
    await client.aclose()


def test_vllm_mysky_cli_duplex_bench_exit_zero() -> None:
    assert main(["duplex-bench", "--profile", "vllm_mysky", "--action-format", "skydive_17"]) == 0
    assert main(["duplex-bench", "--profile", "vllm_mysky", "--action-format", "json"]) == 0


@pytest.mark.asyncio
async def test_vllm_mysky_gateway_e2e_and_offline_bench() -> None:
    # 1) Offline duplex-bench for both skydive_17 and json
    for fmt in ("skydive_17", "json"):
        report = await run_duplex_bench(profile="vllm_mysky", action_format=fmt)
        assert report["profile"] == "vllm_mysky"
        assert report["action_format"] == fmt
        assert report["silent_gate_noop"] is True
        assert report["step1_action"] == "click"
        assert report["step2_action"] == "done"
        assert report["confirm_clicks"] == 1
        assert report["http_requests"] == 3
        assert report["ws_connections"] == 0

    # 2) Gateway /healthz default check
    with TestClient(create_gateway_app(AppSettings())) as tc:
        health = tc.get("/healthz").json()
        assert health["ok"] is True
        assert health["provider"] == "duplex"
        assert health["duplex_profile"] == "vllm_mysky"
        assert health["duplex_streaming"] is True
        assert health["action_format"] == "skydive_17"

    # 3) Full closed-loop Gateway + VllmDuplexPlanner + VirtualDesktopRuntime + MySkyController
    mock_app = FastAPI()
    step_calls = 0

    @mock_app.post("/v1/chat/completions")
    async def _mock_vllm(request: Request) -> StreamingResponse:
        nonlocal step_calls
        _ = await request.json()
        step_calls += 1
        out = (
            "<|respond|>move 500,500\nclick<|im_end|>"
            if step_calls == 1
            else "<|respond|>stop<|im_end|>"
        )

        async def _gen() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': out}, 'finish_reason': 'stop', 'stop_reason': 248046}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    vllm_srv = uvicorn.Server(uvicorn.Config(mock_app, host="127.0.0.1", port=0, log_level="error"))
    vllm_task = asyncio.create_task(vllm_srv.serve())
    while not vllm_srv.started:
        await asyncio.sleep(0.01)
    vport = vllm_srv.servers[0].sockets[0].getsockname()[1]

    gw_cfg = AppSettings(
        gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=10.0),
        model=ModelSettings(provider="duplex"),
        duplex=DuplexSettings(
            profile="vllm_mysky",
            base_url=f"http://127.0.0.1:{vport}/v1",
            model="syding9/MySky-9B-v2",
            action_format="skydive_17",
            video_stream_fps=0.0,
        ),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(gw_cfg)
    assert isinstance(gw_app.state.mysky.planner, VllmDuplexPlanner)
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gport = gw_srv.servers[0].sockets[0].getsockname()[1]

    try:
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, gw_cfg)
        summary = await asyncio.wait_for(
            ctrl.run_goal("Click CONFIRM button", gateway_url=f"ws://127.0.0.1:{gport}/ws/session"),
            timeout=10.0,
        )
        assert summary.completed is True
        assert rt.buttons[0].clicked_count == 1
        assert step_calls == 2
    finally:
        gw_srv.should_exit = True
        await gw_task
        vllm_srv.should_exit = True
        await vllm_task


@pytest.mark.asyncio
async def test_vllm_mysky_strict_finish_reason_allowlist_and_byte_utf8_limits() -> None:
    """Reject non-'stop' finish_reason, missing finish_reason, oversized lines/bytes, and bad UTF-8."""
    f1 = _mk_frame(1)
    f2 = _mk_frame(2)

    bad_streams: list[tuple[str, bytes, str]] = [
        (
            "length_click",
            _single_chunk_sse("<|respond|>move 500,500\nclick", finish_reason="length"),
            "terminate cleanly with stop",
        ),
        (
            "length_text",
            _single_chunk_sse("<|respond|>text order 12", finish_reason="length"),
            "terminate cleanly with stop",
        ),
        (
            "content_filter",
            _single_chunk_sse("<|respond|>move 500,500\nclick", finish_reason="content_filter"),
            "terminate cleanly with stop",
        ),
        (
            "done_without_finish_reason",
            _single_chunk_sse("<|respond|>move 500,500\nclick", finish_reason=None),
            "terminate cleanly with stop",
        ),
        (
            "oversize_single_comment_line",
            b": " + (b"X" * 150_000) + b"\n\n" + _single_chunk_sse("<|respond|>stop"),
            "maximum byte length",
        ),
        (
            "oversize_total_stream_bytes",
            (b": " + (b"Y" * 1024) + b"\n") * 600 + _single_chunk_sse("<|respond|>stop"),
            "maximum byte size",
        ),
        (
            "invalid_utf8_bytes",
            _single_chunk_sse("<|respond|>text order X").replace(b"order X", b"order \xff"),
            "invalid UTF-8",
        ),
    ]

    for label, payload, match_pat in bad_streams:
        calls = 0

        def _handler(request: httpx.Request, raw: bytes = payload) -> httpx.Response:
            nonlocal calls
            _ = request
            calls += 1
            if calls == 1:
                return httpx.Response(
                    200, content=_single_chunk_sse("<|respond|>move 10,20\nclick")
                )
            return httpx.Response(200, content=raw, headers={"content-type": "text/event-stream"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"), client=client)
        r1 = await planner.plan(TurnContext(f"s-strict-{label}", 1, 1, "Click", f1))
        assert r1.action.kind is ActionKind.CLICK
        assert len(planner._sessions[f"s-strict-{label}"].turns) == 1

        with pytest.raises(PlannerError, match=match_pat):
            await planner.plan(TurnContext(f"s-strict-{label}", 1, 2, "Click", f2))
        assert len(planner._sessions[f"s-strict-{label}"].turns) == 1, label
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_zero_secret_body_and_thought_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never reflect credentials, raw HTTP error bodies, SSE errors, or model <think> text."""
    canary = "CANARY-SECRET-MARKER-9981"
    thought = "INTERNAL_THOUGHT_LEAK_MARKER"

    # 1) Control characters in api_key fail closed without echoing the secret
    for bad_key in (f"{canary}\nX-Injected: 1", f"{canary}\r\n", f"{canary}\x00", f"{canary}\x7f"):
        with pytest.raises(ValueError) as exc_info:
            DuplexSettings(profile="vllm_mysky", api_key=bad_key)
        assert canary not in str(exc_info.value)

    monkeypatch.setenv("MYSKY_DUPLEX_API_KEY", f"{canary}\ninvalid")
    with pytest.raises(ValueError) as env_exc:
        DuplexSettings.from_env()
    assert canary not in str(env_exc.value)
    assert main(["gateway", "--duplex-profile", "vllm_mysky"]) == 2
    monkeypatch.delenv("MYSKY_DUPLEX_API_KEY")

    # 2) HTTP 503 body, SSE error payload, transport error, and <think> parse errors never echo
    cases: list[tuple[str, str, Any]] = [
        (
            "http_503",
            "skydive_17",
            httpx.Response(503, content=f"Bearer {canary}\nsecret".encode()),
        ),
        (
            "sse_error",
            "skydive_17",
            httpx.Response(200, content=_sse_bytes([{"error": {"message": f"Bearer {canary}"}}])),
        ),
        (
            "thought_skydive",
            "skydive_17",
            httpx.Response(200, content=_single_chunk_sse(f"<think>{thought}\nstop")),
        ),
        (
            "thought_json",
            "json",
            httpx.Response(
                200, content=_single_chunk_sse(f'<think>{thought}\n{{"action":"done"}}')
            ),
        ),
        ("transport_err", "skydive_17", httpx.ConnectError(f"failed with Bearer {canary}")),
    ]
    frame = _mk_frame(1)
    for label, fmt, outcome in cases:

        def _handler(request: httpx.Request, resp_or_exc: Any = outcome) -> httpx.Response:
            _ = request
            if isinstance(resp_or_exc, Exception):
                raise resp_or_exc
            return resp_or_exc

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = VllmDuplexPlanner(
            DuplexSettings(profile="vllm_mysky", api_key=canary, action_format=fmt),  # type: ignore[arg-type]
            client=client,
        )
        with pytest.raises(PlannerError) as err:
            await planner.plan(TurnContext(f"s-leak-{label}", 1, 1, "Work", frame))
        import pickle

        from fastapi.encoders import jsonable_encoder

        msg = str(err.value)
        assert canary not in msg, label
        assert thought not in msg, label
        assert canary not in repr(err.value), label
        assert thought not in repr(err.value), label
        assert vars(err.value) == {}, label
        encoded = str(jsonable_encoder(err.value))
        pickled = pickle.dumps(err.value)
        assert canary not in encoded and thought not in encoded, label
        assert canary.encode() not in pickled and thought.encode() not in pickled, label
        assert err.value.__cause__ is None, label
        if label in {"http_503", "sse_error", "transport_err"}:
            assert err.value.parse_detail is None, label
            assert err.value.raw_text_snippet is None, label
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_parse_error_offline_diagnostics_without_str_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attach non-serialized parse_detail & 120-char raw_text_snippet while str/vars/pickle stay redacted."""
    import pickle

    from fastapi.encoders import jsonable_encoder

    # 1) Direct PlannerError compatibility & 120-char truncation without leaking into str/repr/vars/pickle
    plain = PlannerError("plain failure")
    assert str(plain) == "plain failure"
    assert plain.parse_detail is None
    assert plain.raw_text_snippet is None
    assert vars(plain) == {}

    long_raw = "BAD_TOKEN_" + ("Z" * 180)
    detailed = PlannerError(
        "Duplex model emitted invalid Skydive-17 action",
        parse_detail="Unknown Skydive verb 'tap'",
        raw_text_snippet=long_raw,
    )
    assert str(detailed) == "Duplex model emitted invalid Skydive-17 action"
    assert repr(detailed) == "PlannerError('Duplex model emitted invalid Skydive-17 action')"
    assert vars(detailed) == {}
    assert "BAD_TOKEN_" not in str(jsonable_encoder(detailed))
    assert b"BAD_TOKEN_" not in pickle.dumps(detailed)
    assert b"Unknown Skydive verb" not in pickle.dumps(detailed)
    assert detailed.parse_detail == "Unknown Skydive verb 'tap'"
    assert detailed.raw_text_snippet == long_raw[:120]
    assert len(detailed.raw_text_snippet) == 120

    # 2) Offline diagnostics across skydive_17, v32_stream (with retry keeping last attempt), and json
    frame = _mk_frame(1)
    long_bad_v32 = "<|respond|>bogus_verb " + ("x" * 150)
    cases: list[tuple[str, DuplexSettings, list[str], str, str, str]] = [
        (
            "skydive_17",
            DuplexSettings(profile="vllm_mysky", action_format="skydive_17", max_parse_retries=0),
            ["<|respond|>tap 100,200"],
            "Duplex model emitted invalid Skydive-17 action",
            "tap",
            "<|respond|>tap 100,200",
        ),
        (
            "v32_retry_last_attempt",
            DuplexSettings(
                profile="vllm_mysky",
                prompt_protocol="v32_stream",
                max_parse_retries=1,
            ),
            ["missing_respond_prefix", long_bad_v32],
            "Duplex model emitted invalid Skydive-17 action",
            "bogus_verb",
            long_bad_v32[:120],
        ),
        (
            "json",
            DuplexSettings(profile="vllm_mysky", action_format="json", max_parse_retries=0),
            ['<|respond|>{"action":"not_a_real_kind"}'],
            "Duplex model emitted invalid action JSON",
            "not_a_real_kind",
            '<|respond|>{"action":"not_a_real_kind"}',
        ),
    ]

    def _v32_sse(content: str) -> bytes:
        chunk = {
            "id": "req-diag",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": "stop",
                    "stop_reason": 248046,
                }
            ],
        }
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode()

    for label, cfg, outputs, expected_msg, detail_needle, expected_snippet in cases:
        queue = list(outputs)
        use_v32_sse = cfg.prompt_protocol == "v32_stream"

        def _handler(
            request: httpx.Request,
            q: list[str] = queue,
            v32_wire: bool = use_v32_sse,
        ) -> httpx.Response:
            _ = request
            raw = _v32_sse(q.pop(0)) if v32_wire else _single_chunk_sse(q.pop(0))
            return httpx.Response(200, content=raw)

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = VllmDuplexPlanner(cfg, client=client)
        with pytest.raises(PlannerError) as err_info:
            await planner.plan(
                TurnContext(f"s-diag-{label}", 1, 1, "Work", frame, platform_os="darwin")
            )
        exc = err_info.value
        assert str(exc) == expected_msg, label
        assert detail_needle not in str(exc), label
        assert detail_needle not in repr(exc), label
        assert vars(exc) == {}, label
        assert detail_needle not in str(jsonable_encoder(exc)), label
        assert detail_needle.encode() not in pickle.dumps(exc), label
        assert exc.__cause__ is None, label
        assert exc.parse_detail is not None and detail_needle in exc.parse_detail, label
        assert exc.raw_text_snippet == expected_snippet, label
        assert len(exc.raw_text_snippet) <= 120, label
        await planner.close()
        await client.aclose()

    # 3) Reserved tokens are pre-cached in VllmDuplexPlanner.__init__ (not re-derived per step)
    import mysky.duplex.v32_stream as v32_mod
    import mysky.duplex.vllm_duplex as vllm_mod

    derive_calls = 0
    orig_derive = v32_mod.derive_reserved_tokens

    def _counting_derive(tokenizer: Any | None = None) -> tuple[str, ...]:
        nonlocal derive_calls
        derive_calls += 1
        return orig_derive(tokenizer)

    monkeypatch.setattr(vllm_mod, "derive_reserved_tokens", _counting_derive)
    monkeypatch.setattr(v32_mod, "derive_reserved_tokens", _counting_derive)

    client_cache = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, content=_v32_sse("<|respond|>stop"))
        )
    )
    planner_cache = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol="v32_stream",
            allow_post_respond_think=True,
        ),
        client=client_cache,
    )
    assert derive_calls == 1
    for step in (1, 2):
        res = await planner_cache.plan(
            TurnContext("s-cache", 1, step, "Finish", frame, platform_os="darwin")
        )
        assert res.action.kind is ActionKind.DONE
    assert derive_calls == 1
    await planner_cache.close()
    await client_cache.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_preserves_stable_ax_tree_across_batch_eviction() -> None:
    """When foreground window & AX tree remain identical, Turn 7 re-injects AX after evicting Turn 1."""
    for fmt in ("skydive_17", "json"):
        captured_bodies: list[dict[str, Any]] = []
        reply = (
            "<|respond|>move 120,50\nclick<|im_end|>"
            if fmt == "skydive_17"
            else '<|respond|>{"action":"click","x":120,"y":50}<|im_end|>'
        )

        def _handler(
            request: httpx.Request,
            out: str = reply,
            sink: list[dict[str, Any]] = captured_bodies,
        ) -> httpx.Response:
            sink.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=_single_chunk_sse(out))

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        planner = VllmDuplexPlanner(
            DuplexSettings(
                profile="vllm_mysky",
                action_format=fmt,  # type: ignore[arg-type]
                max_image_rounds=6,
                evict_image_rounds=3,
            ),
            client=client,
        )
        ax_counts: list[int] = []
        for step in range(1, 11):
            frame = _mk_frame(
                step,
                window_title="Editor",
                ax_tree="[1] AXButton 'STABLE_AX_MARK' center=(120,50)",
            )
            res = await planner.plan(TurnContext(f"s-ax-{fmt}", 1, step, "Click button", frame))
            assert res.action.kind is ActionKind.CLICK
            ax_counts.append(json.dumps(captured_bodies[-1]["messages"]).count("STABLE_AX_MARK"))
        assert ax_counts == [1] * 10, (fmt, ax_counts)
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_portable_dual_cancel_queued_waiters_and_close_guards() -> None:
    """Verify close guard, queued waiter cancellation, dual cancel propagation, and boundary hook."""
    # 1) Planner rejects calls after close() without recreating sessions
    closed_planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"))
    await closed_planner.close()
    with pytest.raises(PlannerError, match="closed"):
        await closed_planner.plan(TurnContext("s-closed", 1, 1, "Click", _mk_frame(1)))
    assert "s-closed" not in closed_planner._sessions

    # 2) Real loopback socket: queued waiters + dual cancellation + boundary race
    for mode in ("both", "both_cancel", "queue_revision", "queue_close"):
        received = asyncio.Event()
        released = asyncio.Event()
        req_count = 0

        async def _tcp_handle(
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
            ev_received: asyncio.Event = received,
            ev_released: asyncio.Event = released,
        ) -> None:
            nonlocal req_count
            try:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                clen = int(head.lower().split("content-length: ")[1].split("\r")[0])
                await reader.readexactly(clen)
                req_count += 1
                hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                writer.write(hdr + b": ready\n\n")
                await writer.drain()
                ev_received.set()
                try:
                    await reader.read()
                finally:
                    ev_released.set()
            except (ConnectionError, asyncio.IncompleteReadError):
                pass
            finally:
                writer.close()

        srv = await asyncio.start_server(_tcp_handle, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        planner = VllmDuplexPlanner(
            DuplexSettings(profile="vllm_mysky", base_url=f"http://127.0.0.1:{port}/v1")
        )
        t1 = asyncio.create_task(planner.plan(TurnContext("sid", 1, 1, "Goal", _mk_frame(1))))
        await asyncio.wait_for(received.wait(), timeout=2.0)
        queued: asyncio.Task[Any] | None = None
        if mode.startswith("queue_"):
            queued = asyncio.create_task(
                planner.plan(TurnContext("sid", 1, 2, "Goal", _mk_frame(2)))
            )
            await asyncio.sleep(0)

        if mode == "both":
            planner.on_revision_reset("sid", 2)
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(t1, timeout=2.0)
        elif mode == "both_cancel":
            t1.cancel()
            await planner.cancel_inflight("sid")
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(t1, timeout=2.0)
        elif mode == "queue_revision":
            planner.on_revision_reset("sid", 2)
            with pytest.raises(PlannerError, match="cancelled"):
                await asyncio.wait_for(t1, timeout=2.0)
            assert queued is not None
            with pytest.raises(PlannerError, match="cancelled"):
                await asyncio.wait_for(queued, timeout=2.0)
            assert "sid" not in planner._sessions
            assert req_count == 1
        elif mode == "queue_close":
            await planner.close()
            with pytest.raises(PlannerError):
                await asyncio.wait_for(t1, timeout=2.0)
            assert queued is not None
            with pytest.raises(PlannerError, match="closed"):
                await asyncio.wait_for(queued, timeout=2.0)
            assert "sid" not in planner._sessions
            assert req_count == 1

        await asyncio.wait_for(released.wait(), timeout=2.0)
        await planner.close()
        srv.close()
        await srv.wait_closed()

    # 3) Boundary race: cancel_inflight / reset right after stream_task finishes before plan resumes
    for hook in ("cancel", "reset", "session"):

        def _ok_handler(request: httpx.Request) -> httpx.Response:
            _ = request
            return httpx.Response(200, content=_single_chunk_sse("<|respond|>move 120,130\nclick"))

        client = httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler))
        planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"), client=client)
        t = asyncio.create_task(planner.plan(TurnContext("sid", 1, 1, "Goal", _mk_frame(1))))
        await asyncio.sleep(0)
        sess = planner._sessions["sid"]
        child = sess.active_task
        assert child is not None
        while not child.done():
            await asyncio.sleep(0)
        if hook == "cancel":
            await planner.cancel_inflight("sid")
        elif hook == "reset":
            planner.on_revision_reset("sid", 2)
        else:
            planner.on_session_close("sid")
        with pytest.raises(PlannerError, match="cancelled"):
            await asyncio.wait_for(t, timeout=2.0)
        assert len(sess.turns) == 0, hook
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_vllm_mysky_compact1f_text_only_history_ax_liveness_and_cli_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify max_image_rounds=1 (Compact1f): 1 image/turn, text-only committed history, AX liveness, CLI."""
    captured_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        if "logit_bias" not in body:
            return httpx.Response(
                200,
                content=_single_chunk_sse("<|silent|>", stop_reason=248070),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            content=_single_chunk_sse("<|respond|>move 320,240\nclick<|im_end|>"),
            headers={"content-type": "text/event-stream"},
        )

    def _count_images(messages: list[dict[str, Any]]) -> int:
        count = 0
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                count += sum(1 for part in content if part.get("type") == "image_url")
        return count

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            max_image_rounds=1,
            evict_image_rounds=1,
            max_session_turns=20,
        ),
        client=client,
    )

    try:
        for step in range(1, 6):
            frame = _mk_frame(
                step,
                window_title="Browser",
                ax_tree="[1] AXButton 'COMPACT1F_AX_MARK' center=(320,240)",
            )
            res = await planner.plan(TurnContext("s-c1f", 1, step, "Click button", frame))
            assert res.action.kind is ActionKind.CLICK
            msgs = captured_bodies[-1]["messages"]
            # Exactly 1 image (the active turn) and exactly 1 copy of the AX tree every turn
            assert _count_images(msgs) == 1
            assert json.dumps(msgs).count("COMPACT1F_AX_MARK") == 1
            # Prior user messages are strictly text-only strings with historical AX stripped
            for prev_idx in range(step - 1):
                prev_content = msgs[1 + prev_idx * 2]["content"]
                assert isinstance(prev_content, str)
                assert "COMPACT1F_AX_MARK" not in prev_content
            # Committed turns immediately release base64 screenshots from RAM
            sess = planner._sessions["s-c1f"]
            assert len(sess.turns) == step
            assert all(t.image_b64 is None for t in sess.turns)

            # Interleaved passive <|silent|> frame stays at 1 image and never mutates history
            passive = await planner.plan(
                TurnContext(
                    "s-c1f",
                    1,
                    step,
                    "Click button",
                    _mk_frame(100 + step, window_title="Browser"),
                    passive_frame=True,
                )
            )
            assert passive.action.kind is ActionKind.NOOP
            assert _count_images(captured_bodies[-1]["messages"]) == 1
            assert len(sess.turns) == step
    finally:
        await planner.close()
        await client.aclose()

    # CLI flags: --duplex-max-image-rounds 1 auto-clamps evict_image_rounds to 1; invalid exits 2
    captured_app: list[Any] = []
    monkeypatch.setattr("mysky.cli.uvicorn.run", lambda app, **kw: captured_app.append(app))
    rc = main(
        [
            "gateway",
            "--duplex-profile",
            "vllm_mysky",
            "--duplex-max-image-rounds",
            "1",
            "--duplex-evict-text-turns",
            "4",
        ]
    )
    assert rc == 0
    assert len(captured_app) == 1
    planner_cfg = captured_app[0].state.mysky.settings.duplex
    assert planner_cfg.max_image_rounds == 1
    assert planner_cfg.evict_image_rounds == 1
    assert planner_cfg.evict_text_turns == 4

    assert main(["gateway", "--duplex-max-image-rounds", "0"]) == 2
    assert main(["gateway", "--duplex-max-image-rounds", "17"]) == 2
    assert main(["gateway", "--duplex-evict-image-rounds", "0"]) == 2
    assert (
        main(
            [
                "gateway",
                "--duplex-max-image-rounds",
                "2",
                "--duplex-evict-image-rounds",
                "3",
            ]
        )
        == 2
    )

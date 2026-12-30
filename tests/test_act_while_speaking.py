"""Comprehensive tests for the experimental `act_while_speaking` feature across all layers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import pathlib
import time
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from mysky.audio import MockASRBackend
from mysky.client import MySkyController
from mysky.config import (
    AppSettings,
    AudioSettings,
    DuplexSettings,
    GatewaySettings,
    ModelSettings,
    SafetySettings,
)
from mysky.duplex import RealtimeDuplexPlanner, VllmDuplexPlanner
from mysky.gateway import SPECULATIVE_PARTIAL_ALLOWED_KINDS, create_gateway_app
from mysky.protocol import ActionKind, DesktopAction, ExecutionReceipt, HeldPointer, NormCoord
from mysky.providers import OpenAICompatPlanner, PlannerResult, TurnContext, VisionPlanner
from mysky.runtime import VirtualDesktopRuntime
from mysky.safety import destructive_action_reason
from mysky.skydive_dsl import SKYDIVE_17_SYSTEM_PROMPT, build_skydive_user_prompt
from mysky.ui_server import UI_TOKEN_HEADER, UiSettings, create_ui_app

_EXPECTED_SKYDIVE_PROMPT_SHA256 = "5cb831af891f958d93f93a2361650c17a0df5cb36349d640f0488e7b026dee37"


async def _start_uvicorn(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, port


async def _stop_uvicorn(server: uvicorn.Server, task: asyncio.Task[None]) -> None:
    server.should_exit = True
    await task


class _CallbackPlanner(VisionPlanner):
    """Flexible test planner delegating each `plan(ctx)` call to an async callback."""

    model_name = "test-act-while-speaking"

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.contexts: list[TurnContext] = []

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        self.contexts.append(ctx)
        action = await self._fn(ctx)
        return PlannerResult(action=action, latency_ms=5.0, model=self.model_name)


class _StaticScreenRuntime(VirtualDesktopRuntime):
    """Virtual runtime whose rendered frame stays visually unchanged after clicks."""

    def capture_image(self) -> Any:
        saved = [btn.clicked_count for btn in self.buttons]
        try:
            for btn in self.buttons:
                btn.clicked_count = 0
            return super().capture_image()
        finally:
            for btn, count in zip(self.buttons, saved, strict=True):
                btn.clicked_count = count


class _ConfirmTrackingRuntime(VirtualDesktopRuntime):
    """Virtual runtime whose screen visually changes on CONFIRM click."""

    def execute_action(self, action: DesktopAction) -> ExecutionReceipt:
        rec = super().execute_action(action)
        if action.kind is ActionKind.CLICK and rec.ok and self.buttons[0].clicked_count > 0:
            self.window_title = f"Confirmed #{self.buttons[0].clicked_count}"
            self.alert_banner = f"Clicked {self.buttons[0].clicked_count}"
        return rec


def test_skydive_system_prompt_sha256_locked_and_streaming_partial_prompt() -> None:
    digest = hashlib.sha256(SKYDIVE_17_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    assert digest == _EXPECTED_SKYDIVE_PROMPT_SHA256

    prompt = build_skydive_user_prompt(
        goal="帮我打开右上角设置",
        step=1,
        window_title="Browser",
        platform_os="macos",
        history=[{"step": 1, "action": "click", "x": 500, "y": 500, "ok": True}],
        streaming_partial=True,
        has_progress=False,
    )
    assert "Goal: 帮我打开右上角设置" in prompt
    assert "Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)" in prompt
    assert "Recent commands:" in prompt
    assert "[Live streaming speech — user is STILL speaking]: 帮我打开右上角设置" in prompt
    assert "emit `sleep 500` to wait and keep listening" in prompt
    assert "Respond with Skydive-17 command line(s) only." in prompt
    # Must NEVER inject non-partial progress warnings or suppress-silent rules.
    assert "Action required:" not in prompt
    assert "Do NOT output <|silent|>" not in prompt
    assert "Previous action produced no visible screen change" not in prompt

    # OpenAI-compatible HTTP VLM fallback mirrors the streaming-partial framing and history cap.
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    oai = OpenAICompatPlanner(
        ModelSettings(provider="openai_compat", base_url="http://127.0.0.1:8000/v1")
    )
    hist = tuple({"step": i, "action": "click", "ok": True} for i in range(1, 8))
    body = oai.build_request_body(
        TurnContext(
            session_id="s-oai",
            revision=1,
            step=1,
            goal="点一下设置按钮",
            frame=frame,
            history=hist,
            streaming_partial=True,
        )
    )
    user_text = body["messages"][1]["content"][0]["text"]
    assert "[Live streaming speech — user is STILL speaking]: 点一下设置按钮" in user_text
    assert '"reason":"incomplete_speech"' in user_text
    assert '"step": 4' in user_text
    assert '"step": 3' not in user_text


@pytest.mark.asyncio
async def test_duplex_adapter_streaming_partial_ephemeral_and_cancellation() -> None:
    ws_connections = 0
    ws_closed_events: list[asyncio.Event] = []
    captured_extra_bodies: list[dict[str, Any]] = []
    captured_appends: list[dict[str, Any]] = []
    partial_in_flight = asyncio.Event()

    async def handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        closed_ev = asyncio.Event()
        ws_closed_events.append(closed_ev)
        last_user_text = ""
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    eb = msg["session"].get("extra_body", {})
                    captured_extra_bodies.append(eb)
                    last_user_text = str(eb.get("aura_user_text", ""))
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.append":
                    captured_appends.append(msg)
                elif mtype == "input_audio_buffer.commit":
                    if "SLOW_CANCEL_PARTIAL" in last_user_text:
                        partial_in_flight.set()
                        await ws.wait_closed()
                        return
                    if "JSON_WAIT_PARTIAL" in last_user_text:
                        delta = '{"action":"wait","duration_ms":500,"reason":"incomplete_speech"}'
                    elif "INCOMPLETE_PARTIAL" in last_user_text:
                        delta = "sleep 500"
                    else:
                        delta = "move 500,500\nclick"
                    await ws.send(json.dumps({"type": "response.text.delta", "delta": delta}))
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
        finally:
            closed_ev.set()

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="test-aura-partial",
            profile="aura_silent",
            action_format="skydive_17",
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(cfg)
        rt = VirtualDesktopRuntime()
        frame = rt.capture_frame(1)
        try:
            # 1. Persistent main turn establishes WS #1.
            res_main = await planner.plan(
                TurnContext(
                    session_id="sess-p",
                    revision=1,
                    step=1,
                    goal="Click CONFIRM",
                    frame=frame,
                    utterance_id="utt-main",
                )
            )
            assert res_main.action.kind is ActionKind.CLICK
            assert ws_connections == 1
            assert "sess-p" in planner._sessions
            main_session_obj = planner._sessions["sess-p"]

            # 2. Streaming partial turn MUST use a fresh ephemeral WS (WS #2),
            #    force_respond=False, and NOT pollute persistent session state.
            res_wait = await planner.plan(
                TurnContext(
                    session_id="sess-p",
                    revision=1,
                    step=1,
                    goal="INCOMPLETE_PARTIAL",
                    frame=frame,
                    utterance_id="utt-main",
                    streaming_partial=True,
                )
            )
            assert res_wait.action.kind is ActionKind.WAIT
            assert ws_connections == 2
            assert planner._sessions["sess-p"] is main_session_obj
            assert captured_extra_bodies[-1]["aura_force_respond"] is False
            partial_prompt = captured_extra_bodies[-1]["aura_user_text"]
            assert "[Live streaming speech — user is STILL speaking]" in partial_prompt
            assert captured_appends[-1]["is_speech"] is False
            await asyncio.wait_for(ws_closed_events[1].wait(), timeout=2.0)

            # 3. Actionable streaming partial decodes direct click on ephemeral WS #3.
            res_click = await planner.plan(
                TurnContext(
                    session_id="sess-p",
                    revision=1,
                    step=1,
                    goal="点击确认按钮",
                    frame=frame,
                    utterance_id="utt-2",
                    streaming_partial=True,
                )
            )
            assert res_click.action.kind is ActionKind.CLICK
            assert res_click.action.target == NormCoord(500, 500)
            assert ws_connections == 3

            # 4. Cancelling an in-flight streaming partial cleanly closes its ephemeral WS
            #    without breaking the pooled persistent session.
            slow_task = asyncio.create_task(
                planner.plan(
                    TurnContext(
                        session_id="sess-p",
                        revision=1,
                        step=1,
                        goal="SLOW_CANCEL_PARTIAL",
                        frame=frame,
                        streaming_partial=True,
                    )
                )
            )
            await asyncio.wait_for(partial_in_flight.wait(), timeout=2.0)
            slow_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await slow_task
            await asyncio.wait_for(ws_closed_events[3].wait(), timeout=2.0)
            assert planner._sessions["sess-p"] is main_session_obj

            # 5. JSON action format also emits incomplete_speech instruction cleanly.
            json_planner = RealtimeDuplexPlanner(replace(cfg, action_format="json"))
            try:
                res_json = await json_planner.plan(
                    TurnContext(
                        session_id="sess-json",
                        revision=1,
                        step=1,
                        goal="JSON_WAIT_PARTIAL",
                        frame=frame,
                        streaming_partial=True,
                    )
                )
                assert res_json.action.kind is ActionKind.WAIT
                assert res_json.action.reason == "incomplete_speech"
                assert '"reason":"incomplete_speech"' in captured_extra_bodies[-1]["aura_user_text"]
            finally:
                await json_planner.close()
        finally:
            await planner.close()


def test_gateway_partial_steer_protocol_safety_history_and_streaming_init() -> None:
    next_action: list[DesktopAction] = []
    seen_contexts: list[TurnContext] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        seen_contexts.append(ctx)
        assert next_action, f"No scripted action left for goal={ctx.goal!r}"
        return next_action.pop(0)

    cfg = AppSettings(safety=SafetySettings(mode="autonomous", max_steps=10))
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    img_b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")

    with TestClient(app) as client:
        health = client.get("/healthz").json()
        assert health["act_while_speaking"] is True

        with client.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "welcome"
            assert welcome["act_while_speaking"] is True

            # Start idle streaming_init session with empty goal.
            ws.send_json({"type": "goal.set", "goal": "", "revision": 1, "streaming_start": True})
            goal_ack = ws.receive_json()
            assert goal_ack["type"] == "goal.ack"
            assert goal_ack["revision"] == 1
            assert goal_ack["goal"] == ""

            ws.send_json(
                {
                    "type": "frame.push",
                    "revision": 1,
                    "frame_seq": 1,
                    "width": frame.width,
                    "height": frame.height,
                    "image_b64": img_b64,
                    "digest": frame.digest,
                    "window_title": frame.window_title,
                    "trigger": "active",
                }
            )
            assert ws.receive_json()["type"] == "frame.ack"

            # Validation errors & stale revision rejection.
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 0,
                    "seq": 1,
                    "utterance_id": "u1",
                    "text": "点设置",
                }
            )
            stale = ws.receive_json()
            assert stale["type"] == "partial.ignored"
            assert stale["reason"] == "stale_revision"

            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 0,
                    "utterance_id": "u1",
                    "text": "点设置",
                }
            )
            assert ws.receive_json()["type"] == "error"

            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 1,
                    "utterance_id": "u1",
                    "text": "点设置",
                    "frame_seq": 999,
                }
            )
            mismatch = ws.receive_json()
            assert mismatch["type"] == "error"
            assert "frame_seq mismatch" in mismatch["detail"]

            # WAIT / NOOP / DONE / ASK / ANNOTATE all return partial.hold(reason="incomplete_speech").
            for hold_action in (
                DesktopAction(kind=ActionKind.WAIT, duration_ms=500),
                DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                DesktopAction(kind=ActionKind.DONE, reason="done"),
                DesktopAction(kind=ActionKind.ASK, reason="clarify"),
                DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(200, 200), label="hint"),
            ):
                next_action.append(hold_action)
                ws.send_json(
                    {
                        "type": "goal.partial_steer",
                        "revision": 1,
                        "seq": 2,
                        "utterance_id": "u1",
                        "text": "打开那个...",
                        "frame_seq": 1,
                    }
                )
                msg = ws.receive_json()
                assert msg["type"] == "partial.hold"
                assert msg["reason"] == "incomplete_speech"
                assert msg["utterance_id"] == "u1"

            # Conventional non-destructive TYPE_TEXT / HOTKEY / OPEN_APP / DRAG / RIGHT_CLICK
            # are allowed during live speech; destructive / risky actions still hold as unsafe_action.
            for allowed_seq, safe_action in enumerate(
                (
                    DesktopAction(kind=ActionKind.TYPE_TEXT, text="MySky GitHub"),
                    DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",)),
                    DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "a")),
                    DesktopAction(kind=ActionKind.OPEN_APP, text="Google Chrome"),
                    DesktopAction(
                        kind=ActionKind.DRAG,
                        target=NormCoord(100, 100),
                        end_target=NormCoord(300, 300),
                    ),
                    DesktopAction(kind=ActionKind.RIGHT_CLICK, target=NormCoord(500, 500)),
                ),
                start=20,
            ):
                assert safe_action.kind in SPECULATIVE_PARTIAL_ALLOWED_KINDS
                assert destructive_action_reason(safe_action) is None
                next_action.append(safe_action)
                ws.send_json(
                    {
                        "type": "goal.partial_steer",
                        "revision": 1,
                        "seq": allowed_seq,
                        "utterance_id": "u-safe-kinds",
                        "text": "打开 Chrome 搜一下 MySky GitHub",
                        "frame_seq": 1,
                    }
                )
                safe_prop = ws.receive_json()
                assert safe_prop["type"] == "action.proposal"
                assert safe_prop["speculative"] is True
                assert safe_prop["action"]["action"] == safe_action.kind.value

            # Disallowed action kinds (DRAG_START) and destructive / risky hotkeys/text return
            # partial.hold("unsafe_action").
            for unsafe_action in (
                DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(100, 100)),
                DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q")),
                DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "w")),
                DesktopAction(kind=ActionKind.TYPE_TEXT, text="rm -rf /tmp/data"),
                DesktopAction(kind=ActionKind.OPEN_APP, text="Terminal", risk="destructive"),
                DesktopAction(
                    kind=ActionKind.CLICK,
                    target=NormCoord(500, 500),
                    risk="destructive",
                ),
            ):
                assert (
                    unsafe_action.kind not in SPECULATIVE_PARTIAL_ALLOWED_KINDS
                    or destructive_action_reason(unsafe_action) is not None
                )
                next_action.append(unsafe_action)
                ws.send_json(
                    {
                        "type": "goal.partial_steer",
                        "revision": 1,
                        "seq": 3,
                        "utterance_id": "u1",
                        "text": "删除全部文件",
                        "frame_seq": 1,
                    }
                )
                msg = ws.receive_json()
                assert msg["type"] == "partial.hold"
                assert msg["reason"] == "unsafe_action"

            # Safe reversible click returns speculative action.proposal.
            next_action.append(
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
            )
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 4,
                    "utterance_id": "u1",
                    "text": "先点确认按钮然后",
                    "frame_seq": 1,
                }
            )
            prop = ws.receive_json()
            assert prop["type"] == "action.proposal"
            assert prop["speculative"] is True
            assert prop["partial_seq"] == 4
            assert prop["utterance_id"] == "u1"
            assert prop["action"]["action"] == "click"
            assert seen_contexts[-1].streaming_partial is True
            assert seen_contexts[-1].history == ()

            # Sending receipt records speculative action into both partial_utterance_history
            # and session.history.
            ws.send_json(
                {
                    "type": "action.receipt",
                    "revision": 1,
                    "action_id": prop["action_id"],
                    "ok": True,
                    "speculative": True,
                    "utterance_id": "u1",
                    "action": {"kind": "click", "x": 500, "y": 500},
                    "detail": "clicked CONFIRM",
                }
            )

            # Next partial in SAME utterance sees the speculative receipt in ctx.history.
            next_action.append(DesktopAction(kind=ActionKind.WAIT, duration_ms=500))
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 5,
                    "utterance_id": "u1",
                    "text": "先点确认按钮然后看看",
                    "frame_seq": 1,
                }
            )
            assert ws.receive_json()["type"] == "partial.hold"
            assert len(seen_contexts[-1].history) == 1
            assert seen_contexts[-1].history[0]["action"]["kind"] == "click"

            # Switching utterance_id resets partial_utterance_history cleanly.
            next_action.append(DesktopAction(kind=ActionKind.WAIT, duration_ms=500))
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 6,
                    "utterance_id": "u2",
                    "text": "另一句话先等等",
                    "frame_seq": 1,
                }
            )
            assert ws.receive_json()["type"] == "partial.hold"
            assert seen_contexts[-1].history == ()

            # Final `goal.steer` on `streaming_init` adopts steer_text cleanly as `session.goal`
            # (no " | " prefix, empty steering_text) while PRESERVING speculative session.history!
            ws.send_json(
                {
                    "type": "goal.steer",
                    "revision": 1,
                    "text": "先点确认按钮然后完成",
                }
            )
            steer_ack = ws.receive_json()
            assert steer_ack["type"] == "goal.steered"
            assert steer_ack["text"] == "先点确认按钮然后完成"

            next_action.append(DesktopAction(kind=ActionKind.DONE, reason="skydive_stop"))
            ws.send_json({"type": "turn.request", "revision": 1, "frame_seq": 1})
            final_prop = ws.receive_json()
            assert final_prop["type"] == "action.proposal"
            assert final_prop.get("speculative") is None
            assert final_prop["action"]["action"] == "done"
            assert seen_contexts[-1].streaming_partial is False
            assert seen_contexts[-1].goal == "先点确认按钮然后完成"
            assert seen_contexts[-1].steering_text == ""
            assert len(seen_contexts[-1].history) == 1
            assert seen_contexts[-1].history[0]["action"]["kind"] == "click"


@pytest.mark.asyncio
async def test_gateway_partial_task_cancelled_by_state_transitions() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _slow_plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(safety=SafetySettings(mode="autonomous"))
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_slow_plan))
    server, srv_task, port = await _start_uvicorn(app)
    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    img_b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")

    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws/session") as ws:
            _ = json.loads(await ws.recv())  # welcome
            await ws.send(json.dumps({"type": "goal.set", "goal": "Initial", "revision": 1}))
            _ = json.loads(await ws.recv())  # goal.ack
            await ws.send(
                json.dumps(
                    {
                        "type": "frame.push",
                        "revision": 1,
                        "frame_seq": 1,
                        "width": frame.width,
                        "height": frame.height,
                        "image_b64": img_b64,
                        "digest": frame.digest,
                        "trigger": "active",
                    }
                )
            )
            _ = json.loads(await ws.recv())  # frame.ack
            await ws.send(json.dumps({"type": "goal.barge_in", "revision": 1}))
            _ = json.loads(await ws.recv())  # goal.barge_in.ack

            for seq_idx, (transition_msg, expected_reply) in enumerate(
                (
                    ({"type": "goal.steer", "revision": 1, "text": "Steered"}, "goal.steered"),
                    ({"type": "goal.barge_in", "revision": 1}, "goal.barge_in.ack"),
                    ({"type": "goal.resume", "revision": 1}, "goal.resumed"),
                    ({"type": "turn.request", "revision": 1, "frame_seq": 1}, "action.proposal"),
                    ({"type": "goal.cancel", "revision": 1}, "goal.cancelled"),
                ),
                start=1,
            ):
                started.clear()
                cancelled.clear()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.partial_steer",
                            "revision": 1,
                            "seq": seq_idx,
                            "utterance_id": "u-cancel",
                            "text": "慢慢说话中",
                            "frame_seq": 1,
                        }
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=2.0)
                await ws.send(json.dumps(transition_msg))
                reply = json.loads(await ws.recv())
                assert reply["type"] == expected_reply
                await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    finally:
        await _stop_uvicorn(server, srv_task)


@pytest.mark.asyncio
async def test_controller_mid_task_act_while_speaking_and_anti_double_click() -> None:
    before_tasks = set(asyncio.all_tasks())
    first_turn_seen = asyncio.Event()
    partial_hold_done = asyncio.Event()
    speculative_click_seen = asyncio.Event()
    traces: list[dict[str, Any]] = []
    seen_contexts: list[TurnContext] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        seen_contexts.append(ctx)
        if ctx.streaming_partial:
            if "等一下" in ctx.goal:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=500)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        if not first_turn_seen.is_set():
            first_turn_seen.set()
            return DesktopAction(kind=ActionKind.WAIT, duration_ms=400)
        # After final steer, history already includes the speculative CONFIRM click!
        if any(
            isinstance(item.get("action"), dict) and item["action"].get("kind") == "click"
            for item in ctx.history
        ):
            return DesktopAction(kind=ActionKind.DONE, reason="speculative_already_clicked")
        return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")

    def _on_trace(ev: dict[str, Any]) -> None:
        traces.append(ev)
        if ev.get("kind") == "step.partial_hold" and ev.get("reason") == "incomplete_speech":
            partial_hold_done.set()
        if ev.get("kind") == "step.result" and ev.get("speculative") is True:
            speculative_click_seen.set()

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    server, srv_task, port = await _start_uvicorn(app)
    # Static rendered frame keeps digest identical on click to exercise anti-double-click guard.
    rt = _StaticScreenRuntime()
    ctrl = MySkyController(rt, cfg, on_trace=_on_trace)

    try:
        run_task = asyncio.create_task(
            ctrl.run_goal("Start task", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(first_turn_seen.wait(), timeout=2.0)
        assert ctrl.barge_in() is True
        assert ctrl.hold_barge_in() is True

        # 1. Incomplete partial holds silently without dispatching.
        assert ctrl.partial_steer("等一下我看看", utterance_id="utt-mid") is True
        await asyncio.wait_for(partial_hold_done.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 0

        # 2. Actionable partial dispatches CONFIRM click speculatively while paused!
        assert ctrl.partial_steer("点一下确认按钮", utterance_id="utt-mid") is True
        await asyncio.wait_for(speculative_click_seen.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 1

        # 3. Same utterance with unchanged frame digest is blocked by anti-double-click guard.
        dup_event = asyncio.Event()
        orig_on_trace = ctrl._on_trace

        def _watch_dup(ev: dict[str, Any]) -> None:
            if orig_on_trace is not None:
                orig_on_trace(ev)
            if (
                ev.get("kind") == "step.partial_hold"
                and ev.get("reason") == "duplicate_frame_digest"
            ):
                dup_event.set()

        ctrl._on_trace = _watch_dup
        assert ctrl.partial_steer("点一下确认按钮然后结束", utterance_id="utt-mid") is True
        await asyncio.wait_for(dup_event.wait(), timeout=2.0)
        assert rt.buttons[0].clicked_count == 1

        # 4. Final steer completes cleanly without clicking a second time.
        assert ctrl.steer_goal("点一下确认按钮然后结束") is True
        summary = await asyncio.wait_for(run_task, timeout=4.0)
    finally:
        await _stop_uvicorn(server, srv_task)

    assert summary.completed is True
    assert summary.reason == "speculative_already_clicked"
    assert rt.buttons[0].clicked_count == 1
    assert any(ev.get("kind") == "step.proposal" and ev.get("speculative") is True for ev in traces)
    assert any(
        ev.get("kind") == "step.result"
        and ev.get("speculative") is True
        and ev.get("utterance_id") == "utt-mid"
        for ev in traces
    )
    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_idle_streaming_start_adopt_and_discard() -> None:
    before_tasks = set(asyncio.all_tasks())
    speculative_done = asyncio.Event()
    final_contexts: list[TurnContext] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        final_contexts.append(ctx)
        return DesktopAction(kind=ActionKind.DONE, reason="idle_adopted_done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    server, srv_task, port = await _start_uvicorn(app)

    try:
        # Subcase A: idle start -> speculative click -> final steer adopts goal cleanly.
        rt_a = _ConfirmTrackingRuntime()

        def _on_trace_a(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.result" and ev.get("speculative") is True:
                speculative_done.set()

        ctrl_a = MySkyController(rt_a, cfg, on_trace=_on_trace_a)
        ctrl_a.arm_streaming_start()
        # Partial buffered BEFORE run_goal creates its live token is never dropped!
        assert ctrl_a.partial_steer("点击确认按钮", utterance_id="utt-idle-1") is True
        task_a = asyncio.create_task(
            ctrl_a.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(speculative_done.wait(), timeout=2.0)
        assert rt_a.buttons[0].clicked_count == 1
        assert ctrl_a.steer_goal("点击确认按钮然后完成") is True
        summary_a = await asyncio.wait_for(task_a, timeout=4.0)
        assert summary_a.completed is True
        assert summary_a.reason == "idle_adopted_done"
        assert summary_a.goal == "点击确认按钮然后完成"
        assert summary_a.steps == 2
        assert final_contexts[-1].goal == "点击确认按钮然后完成"
        assert " | " not in final_contexts[-1].goal
        assert len(final_contexts[-1].history) == 1

        # Subcase B: idle start -> discarded via resume_after_barge_in() before any final steer.
        rt_b = VirtualDesktopRuntime()
        caps_ready = asyncio.Event()
        ctrl_b = MySkyController(
            rt_b,
            cfg,
            on_capabilities_change=lambda _c: caps_ready.set(),
        )
        ctrl_b.arm_streaming_start()
        task_b = asyncio.create_task(
            ctrl_b.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(caps_ready.wait(), timeout=2.0)
        assert ctrl_b.resume_after_barge_in() is True
        summary_b = await asyncio.wait_for(task_b, timeout=3.0)
        assert summary_b.completed is False
        assert summary_b.reason == "streaming_utterance_discarded"
        assert summary_b.goal == ""
    finally:
        await _stop_uvicorn(server, srv_task)

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_speculative_defense_in_depth_safety_and_preemption() -> None:
    before_tasks = set(asyncio.all_tasks())
    rogue_proposals: list[dict[str, Any]] = [
        {"action": "type_text", "text": "rm -rf /", "risk": "safe"},
        {"action": "click", "x": 500, "y": 500, "label": "DELETE", "risk": "destructive"},
        {"action": "click", "x": 500, "y": 500, "label": "CONFIRM", "risk": "safe"},
    ]
    partial_in_flight = asyncio.Event()
    slow_mode = False

    async def rogue_gw(ws: Any) -> None:
        sid = "rogue-1"
        last_frame_seq = 0
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": sid,
                    "live_steering": True,
                    "act_while_speaking": True,
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            rev = msg.get("revision", 1)
            if mtype == "goal.set":
                await ws.send(json.dumps({"type": "goal.ack", "session_id": sid, "revision": rev}))
            elif mtype == "frame.push":
                last_frame_seq = int(msg["frame_seq"])
                await ws.send(
                    json.dumps({"type": "frame.ack", "revision": rev, "frame_seq": last_frame_seq})
                )
            elif mtype == "goal.partial_steer":
                if slow_mode:
                    partial_in_flight.set()
                    continue
                act = rogue_proposals.pop(0)
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_frame_seq,
                            "step": 1,
                            "action_id": f"rogue-{msg['seq']}",
                            "action": act,
                            "speculative": True,
                            "partial_seq": msg["seq"],
                            "utterance_id": msg["utterance_id"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": sid,
                            "revision": rev,
                            "text": msg["text"],
                        }
                    )
                )
            elif mtype == "turn.request":
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_frame_seq,
                            "step": 1,
                            "action_id": "final-done",
                            "action": {"action": "done", "reason": "after_safety_hold"},
                        }
                    )
                )

    async with websockets.serve(rogue_gw, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]

        # Subcase A: guide mode requires confirm -> ALL 3 rogue proposals held silently without
        # calling confirm_callback or dispatching!
        confirm_calls: list[str] = []
        held_reasons: list[str] = []
        held_ev = asyncio.Event()

        def _on_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                held_reasons.append(str(ev.get("reason") or ""))
                held_ev.set()

        cfg_guide = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="guide", max_steps=6),
        )
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(
            rt,
            cfg_guide,
            confirm_callback=lambda a, r: confirm_calls.append(r) or True,
            on_trace=_on_trace,
        )
        ctrl.arm_streaming_start()
        run_task = asyncio.create_task(
            ctrl.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        for idx in range(3):
            held_ev.clear()
            assert ctrl.partial_steer(f"测试高危动作第{idx + 1}次", utterance_id=f"u-safe-{idx}")
            await asyncio.wait_for(held_ev.wait(), timeout=2.0)

        assert held_reasons == ["safety_held", "safety_held", "safety_held"]
        assert confirm_calls == []
        assert rt.buttons[0].clicked_count == 0
        assert rt.typed_text == ""

        assert ctrl.steer_goal("正常结束") is True
        summary = await asyncio.wait_for(run_task, timeout=3.0)
        assert summary.completed is True
        assert summary.reason == "after_safety_hold"

        # Subcase B: slow in-flight partial is preempted immediately by final steer AND by cancel.
        slow_mode = True
        cfg_auto = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=6),
        )
        ctrl2 = MySkyController(VirtualDesktopRuntime(), cfg_auto)
        ctrl2.arm_streaming_start()
        ctrl2.partial_steer("慢速抢跑测试", utterance_id="u-slow")
        task2 = asyncio.create_task(
            ctrl2.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(partial_in_flight.wait(), timeout=2.0)
        assert ctrl2.steer_goal("最终指令立刻抢占") is True
        summary2 = await asyncio.wait_for(task2, timeout=2.0)
        assert summary2.completed is True

        partial_in_flight.clear()
        ctrl3 = MySkyController(VirtualDesktopRuntime(), cfg_auto)
        ctrl3.arm_streaming_start()
        ctrl3.partial_steer("慢速取消测试", utterance_id="u-slow-cancel")
        task3 = asyncio.create_task(
            ctrl3.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(partial_in_flight.wait(), timeout=2.0)
        ctrl3.cancel()
        summary3 = await asyncio.wait_for(task3, timeout=2.0)
        assert summary3.completed is False
        assert summary3.reason == "cancelled"

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_controller_legacy_gateway_fallback() -> None:
    before_tasks = set(asyncio.all_tasks())
    received_types: list[str] = []
    goal_set_goals: list[str] = []

    async def legacy_gw(ws: Any) -> None:
        sid = "legacy-aws"
        last_frame_seq = 0
        # Legacy welcome omits `act_while_speaking`.
        await ws.send(json.dumps({"type": "welcome", "session_id": sid}))
        async for raw in ws:
            msg = json.loads(raw)
            mtype = str(msg.get("type") or "")
            received_types.append(mtype)
            rev = msg.get("revision", 1)
            if mtype == "goal.set":
                goal_set_goals.append(str(msg.get("goal") or ""))
                await ws.send(json.dumps({"type": "goal.ack", "session_id": sid, "revision": rev}))
            elif mtype == "frame.push":
                last_frame_seq = int(msg["frame_seq"])
                await ws.send(
                    json.dumps({"type": "frame.ack", "revision": rev, "frame_seq": last_frame_seq})
                )
            elif mtype == "turn.request":
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_frame_seq,
                            "step": 1,
                            "action_id": "legacy-done",
                            "action": {"action": "done", "reason": "legacy_ok"},
                        }
                    )
                )

    async with websockets.serve(legacy_gw, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        caps_ready = asyncio.Event()
        cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=6),
        )
        ctrl = MySkyController(
            VirtualDesktopRuntime(),
            cfg,
            on_capabilities_change=lambda _c: caps_ready.set(),
        )
        ctrl.arm_streaming_start()
        ctrl.partial_steer("旧网关不应收到抢跑", utterance_id="u-legacy")
        task = asyncio.create_task(
            ctrl.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(caps_ready.wait(), timeout=2.0)
        assert ctrl.supports_act_while_speaking is False
        assert ctrl.steer_goal("旧网关最终指令") is True
        summary = await asyncio.wait_for(task, timeout=3.0)

    assert summary.completed is True
    assert summary.reason == "legacy_ok"
    assert "goal.partial_steer" not in received_types
    assert "旧网关最终指令" in goal_set_goals
    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_ui_server_act_while_speaking_settings_ws_idle_handoff_and_discard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Config & env defaults for MYSKY_ACT_WHILE_SPEAKING.
    monkeypatch.delenv("MYSKY_ACT_WHILE_SPEAKING", raising=False)
    assert AudioSettings.from_env().act_while_speaking is True
    assert UiSettings().act_while_speaking is True

    monkeypatch.setenv("MYSKY_ACT_WHILE_SPEAKING", "0")
    assert AudioSettings.from_env().act_while_speaking is False
    assert UiSettings.from_app_settings(AppSettings.from_env()).act_while_speaking is False
    monkeypatch.delenv("MYSKY_ACT_WHILE_SPEAKING", raising=False)

    # 2. /api/gateway/probe caches `act_while_speaking` onto /api/status.
    probe_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "probe")
    orig_async_client = httpx.AsyncClient

    def _mock_probe_client(**kwargs: Any) -> httpx.AsyncClient:
        return orig_async_client(
            **kwargs,
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "protocol": "mysky.v1",
                        "act_while_speaking": True,
                    },
                )
            ),
            trust_env=False,
        )

    with (
        patch("mysky.ui_server.httpx.AsyncClient", _mock_probe_client),
        TestClient(probe_app) as client,
    ):
        headers = {UI_TOKEN_HEADER: probe_app.state.mysky_ui_token}
        r_probe = client.post(
            "/api/gateway/probe",
            headers=headers,
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_probe.status_code == 200
        assert r_probe.json()["act_while_speaking"] is True
        st = client.get("/api/status", headers=headers).json()
        assert st["act_while_speaking"] is True

        # Settings PUT toggles act_while_speaking cleanly.
        cur = client.get("/api/settings", headers=headers).json()
        assert cur["act_while_speaking"] is True
        upd = client.put(
            "/api/settings",
            headers=headers,
            json={"expected_revision": cur["revision"], "act_while_speaking": False},
        )
        assert upd.status_code == 200
        assert upd.json()["act_while_speaking"] is False

    # 3. Full live UI daemon <-> Gateway E2E via /ws/hud.
    speculative_clicked = asyncio.Event()

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            if "想想" in ctx.goal:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=500)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="ui_handoff_done")

    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)

    ui_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    ui_app = create_ui_app(ui_cfg, virtual_runtime=True, state_dir=tmp_path / "ui_e2e")
    ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)

    try:
        token = ui_app.state.mysky_ui_token
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as http:
            ticket_resp = await http.post("/api/ws-ticket", json={"scope": "hud"})
            ticket = ticket_resp.json()["ticket"]

            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{ticket}"],
            ) as ws:
                _ = json.loads(await ws.recv())  # snapshot

                # 3a. Idle `task.partial_steer` opens streaming_init run, clicks speculatively,
                #     and broadcasts "边说边动 · ..." notice with speculative=True.
                await ws.send(
                    json.dumps(
                        {
                            "type": "task.partial_steer",
                            "text": "先点确认按钮",
                            "utterance_id": "ui-utt-1",
                        }
                    )
                )
                notices_a: list[dict[str, Any]] = []
                deadline = asyncio.get_running_loop().time() + 3.0
                while asyncio.get_running_loop().time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("type") == "notice":
                        notices_a.append(msg)
                        if msg.get("speculative") is True:
                            speculative_clicked.set()
                            break
                assert speculative_clicked.is_set()
                assert notices_a[-1]["text"].startswith("边说边动 · ")

                # 3b. Seamless handoff when final arrives via `task.start` before/after status sync.
                await ws.send(json.dumps({"type": "task.start", "goal": "先点确认按钮然后完成"}))
                done_seen = False
                idle_after_b = False
                deadline = asyncio.get_running_loop().time() + 4.0
                while asyncio.get_running_loop().time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("type") == "notice" and msg.get("kind") == "done":
                        done_seen = True
                    elif (
                        msg.get("type") == "status"
                        and (msg.get("status") or {}).get("active") is False
                    ):
                        idle_after_b = True
                    if done_seen and idle_after_b:
                        break
                assert done_seen is True
                assert idle_after_b is True

                # Non-verbose traces preserve `speculative: True`.
                traces_resp = await http.get("/api/traces")
                traces = traces_resp.json()["events"]
                assert any(
                    t.get("kind") == "step.proposal" and t.get("speculative") is True
                    for t in traces
                )

                # 3c. Idle `task.partial_steer` + `task.resume` emits ZERO error/done notices.
                await ws.send(
                    json.dumps(
                        {
                            "type": "task.partial_steer",
                            "text": "我想想看怎么说",
                            "utterance_id": "ui-utt-discard",
                        }
                    )
                )
                active_c = False
                deadline = asyncio.get_running_loop().time() + 2.0
                while asyncio.get_running_loop().time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5))
                    if (
                        msg.get("type") == "status"
                        and (msg.get("status") or {}).get("active") is True
                    ):
                        active_c = True
                        break
                assert active_c is True

                await ws.send(json.dumps({"type": "task.resume"}))
                discard_notices: list[dict[str, Any]] = []
                deadline = asyncio.get_running_loop().time() + 2.5
                idle_again = False
                while asyncio.get_running_loop().time() < deadline:
                    try:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.3))
                    except TimeoutError:
                        st = (await http.get("/api/status")).json()
                        if not st["active"]:
                            idle_again = True
                            break
                        continue
                    if msg.get("type") == "notice":
                        discard_notices.append(msg)
                    elif (
                        msg.get("type") == "status"
                        and (msg.get("status") or {}).get("active") is False
                    ):
                        idle_again = True
                        break
                assert idle_again is True
                assert not any(n.get("kind") in {"error", "done"} for n in discard_notices)

                # 3d. Disabling `act_while_speaking` suppresses `task.partial_steer` completely.
                cur_cfg = (await http.get("/api/settings")).json()
                r_off = await http.put(
                    "/api/settings",
                    json={"expected_revision": cur_cfg["revision"], "act_while_speaking": False},
                )
                assert r_off.status_code == 200
                assert (
                    await ui_app.state.mysky_ui_hub.partial_steer(
                        "关闭后不应触发", utterance_id="ui-utt-off"
                    )
                    is False
                )
                assert (await http.get("/api/status")).json()["active"] is False
    finally:
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1a_post_stop_invalidates_utterance_without_blocking_new_speech(
    tmp_path: pathlib.Path,
) -> None:
    """P1-A: POST /api/stop invalidates ongoing utterances on both HUD WS and /ws/hud-audio."""

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    rt = _StaticScreenRuntime()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)

    asr_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        audio=AudioSettings(partial_interval_ms=250),
        safety=SafetySettings(mode="supervised", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    mock_asr = MockASRBackend(
        [
            "先点确认按钮",
            "先点确认按钮然后继续",
            "先点确认按钮然后继续完成",
            "新的一句话点确认",
            "新的一句话点确认完成",
        ]
    )
    ui_app = create_ui_app(
        asr_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: rt,
        state_dir=tmp_path / "p1a",
        local_asr=mock_asr,
    )
    ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)

    try:
        token = ui_app.state.mysky_ui_token
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as http:
            # 1. Idle partial_steer opens streaming_init run; POST /api/stop bumps stop_epoch
            #    and invalidates the stopped utterance_id.
            st0 = (await http.get("/api/status")).json()
            assert st0["stop_epoch"] == 0

            hud_ticket = (await http.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{hud_ticket}"],
            ) as hud_ws:
                _ = json.loads(await hud_ws.recv())  # snapshot
                await hud_ws.send(
                    json.dumps(
                        {
                            "type": "task.partial_steer",
                            "text": "先点确认按钮",
                            "utterance_id": "utt-stopped",
                            "stop_epoch": 0,
                        }
                    )
                )
                for _ in range(40):
                    if rt.buttons[0].clicked_count >= 1:
                        break
                    await asyncio.sleep(0.05)
                assert rt.buttons[0].clicked_count == 1
                st_active = (await http.get("/api/status")).json()
                assert st_active["active"] is True
                assert st_active["streaming_init"] is True

                r_stop = await http.post("/api/stop")
                assert r_stop.status_code == 200
                stop_body = r_stop.json()
                assert stop_body["stopped"] is True
                assert stop_body["status"]["active"] is False
                assert stop_body["status"]["stop_epoch"] == 1

                # Re-sending the SAME utterance (with stale stop_epoch OR omitted stop_epoch)
                # must NOT restart a run or click again!
                for payload in (
                    {
                        "type": "task.partial_steer",
                        "text": "先点确认按钮然后继续",
                        "utterance_id": "utt-stopped",
                        "stop_epoch": 0,
                    },
                    {
                        "type": "task.partial_steer",
                        "text": "先点确认按钮然后继续完成",
                        "utterance_id": "utt-stopped",
                    },
                    {
                        "type": "task.partial_steer",
                        "text": "旧代次新语句",
                        "utterance_id": "utt-stale-epoch",
                        "stop_epoch": 0,
                    },
                ):
                    await hud_ws.send(json.dumps(payload))
                await asyncio.sleep(0.15)
                st_after_stale = (await http.get("/api/status")).json()
                assert st_after_stale["active"] is False
                assert rt.buttons[0].clicked_count == 1

                # 2. Local /ws/hud-audio drops post-stop partials of the old utterance and
                #    suppresses its final, while allowing a fresh post-stop utterance.
                audio_ticket = (await http.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                    "ticket"
                ]
                t = np.arange(int(16000 * 0.35), dtype=np.float32) / 16000.0
                speech = (
                    np.clip(0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
                    .astype(np.int16)
                    .tobytes()
                )
                async with websockets.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                    subprotocols=["mysky.ui.v1", f"mysky-ticket.{audio_ticket}"],
                ) as audio_ws:
                    ready = json.loads(await audio_ws.recv())
                    assert ready["type"] == "audio.ready"
                    await audio_ws.send(
                        json.dumps({"type": "state", "active": False, "partial_interval_ms": 250})
                    )
                    await audio_ws.send(speech)
                    saw_partial_1 = False
                    for _ in range(10):
                        ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=2.0))
                        if ev["type"] == "transcript.partial":
                            saw_partial_1 = True
                            break
                    assert saw_partial_1 is True

                    # External POST /api/stop bumps stop_epoch to 2 mid-utterance.
                    r_stop2 = await http.post("/api/stop")
                    assert r_stop2.json()["status"]["stop_epoch"] == 2

                    # Further PCM + flush of the SAME utterance yields ZERO partials and a
                    # suppressed stale final.
                    await audio_ws.send(speech)
                    await audio_ws.send(json.dumps({"type": "flush", "ack": True}))
                    post_stop_events: list[dict[str, Any]] = []
                    for _ in range(15):
                        ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=2.0))
                        post_stop_events.append(ev)
                        if ev["type"] == "audio.flushed":
                            break
                    assert not any(e["type"] == "transcript.partial" for e in post_stop_events)
                    finals = [e for e in post_stop_events if e["type"] == "transcript.final"]
                    assert len(finals) == 1
                    assert finals[0]["suppressed"] is True
                    assert finals[0]["text"] == ""
                    assert finals[0]["stale_after_stop"] is True

                    # A brand-new utterance AFTER stop works normally!
                    await audio_ws.send(speech)
                    await audio_ws.send(json.dumps({"type": "flush", "ack": True}))
                    fresh_events: list[dict[str, Any]] = []
                    for _ in range(15):
                        ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=2.0))
                        fresh_events.append(ev)
                        if ev["type"] == "audio.flushed":
                            break
                    assert any(e["type"] == "transcript.partial" for e in fresh_events)
                    fresh_finals = [e for e in fresh_events if e["type"] == "transcript.final"]
                    assert len(fresh_finals) == 1
                    assert fresh_finals[0].get("suppressed") is not True
                    assert fresh_finals[0]["text"] != ""
    finally:
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1b_p1e_resume_newbarge_and_error_hold_abort_inflight_partial(
    tmp_path: pathlib.Path,
) -> None:
    """P1-B & P1-E: resume, resume->barge_in, and error hold on streaming_init abort in-flight."""
    for case in ("resume", "newbarge", "error_hold", "hold"):
        ready = asyncio.Event()
        release = asyncio.Event()
        cancelled_in_plan = asyncio.Event()

        async def _plan(
            ctx: TurnContext,
            *,
            _ready: asyncio.Event = ready,
            _release: asyncio.Event = release,
            _cancelled: asyncio.Event = cancelled_in_plan,
        ) -> DesktopAction:
            if ctx.streaming_partial:
                _ready.set()
                try:
                    await asyncio.wait_for(_release.wait(), timeout=2.0)
                except asyncio.CancelledError:
                    _cancelled.set()
                    raise
                return DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                )
            return DesktopAction(kind=ActionKind.DONE, reason="final")

        rt = _StaticScreenRuntime()
        gw_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
        )
        gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
        gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
        ui_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda _rt=rt: _rt,
            state_dir=tmp_path / f"p1b_{case}",
        )
        ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)
        try:
            token = ui_app.state.mysky_ui_token
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{ui_port}",
                headers={UI_TOKEN_HEADER: token},
                trust_env=False,
            ) as http:
                ticket = (await http.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
                async with websockets.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud",
                    subprotocols=["mysky.ui.v1", f"mysky-ticket.{ticket}"],
                ) as ws:
                    _ = json.loads(await ws.recv())
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "点一下确认按钮",
                                "utterance_id": "voice-1",
                            }
                        )
                    )
                    await asyncio.wait_for(ready.wait(), timeout=2.0)
                    if case == "resume":
                        await ws.send(json.dumps({"type": "task.resume"}))
                    elif case == "newbarge":
                        await ws.send(json.dumps({"type": "task.resume"}))
                        await ws.send(json.dumps({"type": "task.barge_in"}))
                    elif case == "error_hold":
                        run_id = (await http.get("/api/status")).json()["run_id"]
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "task.barge_in_hold",
                                    "run_id": run_id,
                                    "reason": "error",
                                }
                            )
                        )
                    await asyncio.sleep(0.12)
                    release.set()
                    await asyncio.sleep(0.3)

                    st = (await http.get("/api/status")).json()
                    if case == "hold":
                        assert rt.buttons[0].clicked_count == 1
                        await ws.send(json.dumps({"type": "task.resume"}))
                        await asyncio.sleep(0.15)
                    else:
                        assert rt.buttons[0].clicked_count == 0, f"case={case} leaked click"
                        assert cancelled_in_plan.is_set(), f"case={case} did not cancel plan"
                        if case in {"resume", "error_hold"}:
                            assert st["active"] is False
                        else:
                            await ws.send(json.dumps({"type": "task.resume"}))
                            await asyncio.sleep(0.15)
        finally:
            release.set()
            await _stop_uvicorn(ui_srv, ui_task)
            await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1c_disabling_settings_cancels_queued_and_inflight_partials(
    tmp_path: pathlib.Path,
) -> None:
    """P1-C: PUT /api/settings turning off act_while_speaking or voice_auto_send aborts queue."""
    for setting_key in ("act_while_speaking", "voice_auto_send"):
        ready = asyncio.Event()
        second_ready = asyncio.Event()
        second_cancelled = asyncio.Event()
        release = asyncio.Event()
        seen_goals: list[str] = []
        cancelled_goals: list[str] = []

        async def _plan(
            ctx: TurnContext,
            *,
            _ready: asyncio.Event = ready,
            _second_ready: asyncio.Event = second_ready,
            _second_cancelled: asyncio.Event = second_cancelled,
            _release: asyncio.Event = release,
            _seen: list[str] = seen_goals,
            _cancelled: list[str] = cancelled_goals,
        ) -> DesktopAction:
            if ctx.streaming_partial:
                _seen.append(ctx.goal)
                if ctx.goal == "请看看":
                    _ready.set()
                else:
                    _second_ready.set()
                try:
                    await asyncio.wait_for(_release.wait(), timeout=2.0)
                except asyncio.CancelledError:
                    _cancelled.append(ctx.goal)
                    if ctx.goal != "请看看":
                        _second_cancelled.set()
                    raise
                if ctx.goal == "请看看":
                    return DesktopAction(kind=ActionKind.WAIT, duration_ms=500)
                return DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                )
            return DesktopAction(kind=ActionKind.DONE, reason="final")

        rt = _StaticScreenRuntime()
        gw_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
        )
        gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
        gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
        ui_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda _rt=rt: _rt,
            state_dir=tmp_path / f"p1c_{setting_key}",
        )
        ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)
        try:
            token = ui_app.state.mysky_ui_token
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{ui_port}",
                headers={UI_TOKEN_HEADER: token},
                trust_env=False,
            ) as http:
                ticket = (await http.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
                async with websockets.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud",
                    subprotocols=["mysky.ui.v1", f"mysky-ticket.{ticket}"],
                ) as ws:
                    _ = json.loads(await ws.recv())
                    # 1st partial enters slow plan; 2nd partial queues behind it.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "请看看",
                                "utterance_id": "voice-1",
                            }
                        )
                    )
                    await asyncio.wait_for(ready.wait(), timeout=2.0)
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "请看看然后点蓝色按钮",
                                "utterance_id": "voice-1",
                            }
                        )
                    )
                    await asyncio.wait_for(second_ready.wait(), timeout=2.0)

                    cur = (await http.get("/api/settings")).json()
                    upd = await http.put(
                        "/api/settings",
                        json={"expected_revision": cur["revision"], setting_key: False},
                    )
                    assert upd.status_code == 200
                    assert upd.json()[setting_key] is False

                    # Wait for the controller's abort to cancel the in-flight gateway partial task.
                    await asyncio.wait_for(second_cancelled.wait(), timeout=2.0)

                    # Any partial sent after disabling must be rejected and never planned.
                    await ws.send(
                        json.dumps(
                            {
                                "type": "task.partial_steer",
                                "text": "关闭后不应触发的新预览",
                                "utterance_id": "voice-1",
                            }
                        )
                    )

                    release.set()
                    await asyncio.sleep(0.3)
                    assert rt.buttons[0].clicked_count == 0
                    assert "请看看然后点蓝色按钮" in cancelled_goals
                    assert "关闭后不应触发的新预览" not in seen_goals
                    await ws.send(json.dumps({"type": "task.resume"}))
                    await asyncio.sleep(0.1)
        finally:
            release.set()
            await _stop_uvicorn(ui_srv, ui_task)
            await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1d_non_barge_in_partial_rejected_and_does_not_fire_on_later_barge_in() -> None:
    """P1-D: partial_steer while active without barge-in is rejected and never fires later."""
    first_turn_seen = asyncio.Event()
    partial_plans: list[str] = []

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            partial_plans.append(ctx.goal)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        if not first_turn_seen.is_set():
            first_turn_seen.set()
            return DesktopAction(kind=ActionKind.WAIT, duration_ms=400)
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, port = await _start_uvicorn(gw_app)
    rt = _StaticScreenRuntime()
    ctrl = MySkyController(rt, cfg)
    try:
        run_task = asyncio.create_task(
            ctrl.run_goal("Main task", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        )
        await asyncio.wait_for(first_turn_seen.wait(), timeout=2.0)
        # Not in barge-in: partial_steer MUST be rejected.
        assert ctrl.partial_steer("点一下确认按钮", utterance_id="u-non-barge") is False
        # Later barge-in ("停一下") MUST NOT execute any stale partial!
        assert ctrl.barge_in() is True
        await asyncio.sleep(0.2)
        assert rt.buttons[0].clicked_count == 0
        assert partial_plans == []
        assert ctrl.resume_after_barge_in() is True
        summary = await asyncio.wait_for(run_task, timeout=3.0)
        assert summary.completed is True
    finally:
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p1e_p2_2_p2_3_streaming_init_timeout_promoted_goal_and_cancel_steps(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-E bounded idle timeout, P2-2 verbose promoted goal trace, P2-3 cancel step count."""
    spec_done = asyncio.Event()

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, port = await _start_uvicorn(gw_app)

    try:
        # 1. P1-E: abandoned streaming_init run auto-discards after bounded idle timeout.
        monkeypatch.setattr(MySkyController, "_STREAMING_INIT_IDLE_TIMEOUT_S", 0.2)
        ctrl_timeout = MySkyController(_StaticScreenRuntime(), cfg)
        ctrl_timeout.arm_streaming_start()
        summary_timeout = await asyncio.wait_for(
            ctrl_timeout.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            ),
            timeout=2.0,
        )
        assert summary_timeout.completed is False
        assert summary_timeout.reason == "streaming_utterance_discarded"

        # 2. P2-3: cancelling after a speculative click reports accurate steps == 1 (not 0).
        monkeypatch.setattr(MySkyController, "_STREAMING_INIT_IDLE_TIMEOUT_S", 5.0)

        def _on_trace_cancel(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.result" and ev.get("speculative") is True:
                spec_done.set()

        ctrl_cancel = MySkyController(_StaticScreenRuntime(), cfg, on_trace=_on_trace_cancel)
        ctrl_cancel.arm_streaming_start()
        assert ctrl_cancel.partial_steer("点一下确认按钮", utterance_id="u-step") is True
        cancel_task = asyncio.create_task(
            ctrl_cancel.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(spec_done.wait(), timeout=2.0)
        ctrl_cancel.cancel()
        summary_cancel = await asyncio.wait_for(cancel_task, timeout=2.0)
        assert summary_cancel.reason == "cancelled"
        assert summary_cancel.steps == 1

        # 3. P2-2: verbose trace emits `run.goal` when streaming_init is promoted.
        ui_cfg = replace(cfg, gateway_url=f"ws://127.0.0.1:{port}/ws/session")
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            state_dir=tmp_path / "p2_2",
            trace_verbose=True,
        )
        ui_srv, ui_task, _ui_port = await _start_uvicorn(ui_app)
        try:
            hub = ui_app.state.mysky_ui_hub
            assert await hub.partial_steer("先点确认按钮", utterance_id="u-promote") is True
            assert await hub.steer_goal("推广后的完整指令") is True
            for _ in range(40):
                if not hub.status_dict()["active"]:
                    break
                await asyncio.sleep(0.05)
            events = hub.traces_list()
            assert any(
                e.get("kind") == "run.goal" and e.get("goal") == "推广后的完整指令" for e in events
            )
        finally:
            await _stop_uvicorn(ui_srv, ui_task)
    finally:
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_p2_1_aba_bounded_digest_set_prevents_reclick() -> None:
    """P2-1: revisiting frame A in A->B->A within the same utterance does NOT re-click A."""
    expected_clicks = {"AAA": 1, "ABA": 2, "ABB": 2, "ABC": 3}

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, port = await _start_uvicorn(gw_app)

    try:
        for pattern, want_clicks in expected_clicks.items():
            q: asyncio.Queue[str] = asyncio.Queue()

            def _trace(ev: dict[str, Any], _q: asyncio.Queue[str] = q) -> None:
                if ev.get("kind") == "step.partial_hold":
                    _q.put_nowait(str(ev.get("reason") or ""))
                elif ev.get("kind") == "step.result" and ev.get("speculative") is True:
                    _q.put_nowait("landed")

            rt = _StaticScreenRuntime()
            ctrl = MySkyController(rt, cfg, on_trace=_trace)
            ctrl.arm_streaming_start()
            job = asyncio.create_task(
                ctrl.run_goal(
                    "",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                    start_in_barge_in=True,
                )
            )
            outcomes: list[str] = []
            try:
                for idx, tag in enumerate(pattern):
                    rt.alert_banner = "" if tag == "A" else f"notice: {tag}"
                    assert ctrl.partial_steer(f"点蓝色按钮第{idx + 1}次", utterance_id="same-utt")
                    outcomes.append(await asyncio.wait_for(q.get(), timeout=3.0))
                assert ctrl.steer_goal("结束") is True
                summary = await asyncio.wait_for(job, timeout=3.0)
                assert summary.completed is True
            finally:
                if not job.done():
                    ctrl.cancel()
            assert rt.buttons[0].clicked_count == want_clicks, (pattern, outcomes)
            if pattern == "ABA":
                assert outcomes == ["landed", "landed", "duplicate_frame_digest"]
    finally:
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_rev3_p1_mid_task_error_hold_aborts_inflight_and_queued_partials(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 3 P1: mid-task hold_barge_in(reason=error|draft) aborts partials; speech still clicks."""
    for reason in ("error", "draft", "speech"):
        main_waiting = asyncio.Event()
        partial_inflight = asyncio.Event()
        release = asyncio.Event()
        plan_cancelled = asyncio.Event()
        seen_partials: list[str] = []
        cancelled_partials: list[str] = []

        async def _plan(
            ctx: TurnContext,
            *,
            _main: asyncio.Event = main_waiting,
            _inflight: asyncio.Event = partial_inflight,
            _release: asyncio.Event = release,
            _cancelled: asyncio.Event = plan_cancelled,
            _seen: list[str] = seen_partials,
            _cancelled_list: list[str] = cancelled_partials,
        ) -> DesktopAction:
            if not ctx.streaming_partial:
                _main.set()
                await asyncio.sleep(10.0)
                return DesktopAction(kind=ActionKind.DONE, reason="done")
            _seen.append(ctx.goal)
            if ctx.goal == "点重试按钮":
                return DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                )
            _inflight.set()
            try:
                await asyncio.wait_for(_release.wait(), timeout=3.0)
            except asyncio.CancelledError:
                _cancelled_list.append(ctx.goal)
                _cancelled.set()
                raise
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")

        rt = _StaticScreenRuntime()
        gw_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
        )
        gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
        gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
        ui_cfg = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="supervised", max_steps=8),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda _rt=rt: _rt,
            state_dir=tmp_path / f"rev3_p1_{reason}",
        )
        ui_srv, ui_task, _ui_port = await _start_uvicorn(ui_app)
        hub = ui_app.state.mysky_ui_hub
        try:
            assert await hub.start_goal("查看蓝色文件") is True
            await asyncio.wait_for(main_waiting.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            # 1st partial enters slow plan; 2nd partial queues behind it on the same utterance.
            assert (
                await hub.partial_steer(
                    "点击打开第一个视频",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id="as-sess1",
                )
                is True
            )
            await asyncio.wait_for(partial_inflight.wait(), timeout=2.0)
            assert (
                await hub.partial_steer(
                    "点击打开第一个视频然后放大",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id="as-sess1",
                )
                is True
            )
            rid = hub.status_dict()["run_id"]
            assert await hub.hold_barge_in(run_id=rid, reason=reason, require_run_id=True) is True
            await asyncio.sleep(0.12)
            release.set()
            await asyncio.sleep(0.35)

            st = hub.status_dict()
            assert st["active"] is True
            assert st["barge_in"] is True
            if reason == "speech":
                assert rt.buttons[0].clicked_count >= 1
            else:
                assert rt.buttons[0].clicked_count == 0
                assert plan_cancelled.is_set()
                assert seen_partials
                assert set(seen_partials) <= {"点击打开第一个视频", "点击打开第一个视频然后放大"}
                assert len(cancelled_partials) == len(seen_partials)
                # Late partial of the failed utterance is rejected.
                assert (
                    await hub.partial_steer(
                        "迟到的旧预览",
                        utterance_id="1",
                        stop_epoch=0,
                        audio_session_id="as-sess1",
                    )
                    is False
                )
                # Next utterance in same audio session OR reopened mic session works immediately!
                assert (
                    await hub.partial_steer(
                        "点重试按钮",
                        utterance_id="2",
                        stop_epoch=0,
                        audio_session_id="as-sess1",
                    )
                    is True
                )
                for _ in range(30):
                    if rt.buttons[0].clicked_count >= 1:
                        break
                    await asyncio.sleep(0.05)
                assert rt.buttons[0].clicked_count == 1
                assert (
                    await hub.partial_steer(
                        "重开麦第一句",
                        utterance_id="1",
                        stop_epoch=0,
                        audio_session_id="as-sess2",
                    )
                    is True
                )
        finally:
            release.set()
            await hub.stop_goal()
            await _stop_uvicorn(ui_srv, ui_task)
            await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_rev3_p2_mic_reopen_after_stop_accepts_reused_utterance_id_1(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 3 P2: after Esc/stop, reopened /ws/hud-audio session reusing utterance_id='1' works."""

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    rt = _StaticScreenRuntime()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
    ui_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    ui_app = create_ui_app(
        ui_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: rt,
        state_dir=tmp_path / "rev3_p2",
        local_asr=MockASRBackend(["第一句", "第二句"]),
    )
    ui_srv, ui_task, ui_port = await _start_uvicorn(ui_app)
    try:
        token = ui_app.state.mysky_ui_token
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as http:
            # 1. First /ws/hud-audio session reports a fresh `audio_session_id`.
            t1 = (await http.post("/api/ws-ticket", json={"scope": "audio"})).json()["ticket"]
            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{t1}"],
            ) as a1:
                ready1 = json.loads(await a1.recv())
                assert ready1["type"] == "audio.ready"
                sid1 = str(ready1.get("audio_session_id") or "")
                assert sid1.startswith("as-")

            hub = ui_app.state.mysky_ui_hub
            assert (
                await hub.partial_steer(
                    "停一下点第一个视频",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=sid1,
                )
                is True
            )
            for _ in range(40):
                if rt.buttons[0].clicked_count >= 1:
                    break
                await asyncio.sleep(0.05)
            assert rt.buttons[0].clicked_count == 1

            # 2. User presses Esc / stop_goal -> stop_epoch becomes 1.
            assert await hub.stop_goal("esc_key") is True
            assert hub.status_dict()["stop_epoch"] == 1

            # Late stale partial from session 1 is rejected (with old epoch OR omitted epoch).
            assert (
                await hub.partial_steer(
                    "迟到预览",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=sid1,
                )
                is False
            )
            assert (
                await hub.partial_steer(
                    "无代次迟到预览",
                    utterance_id="1",
                    audio_session_id=sid1,
                )
                is False
            )

            # 3. Reopened /ws/hud-audio gets a distinct `audio_session_id`; reusing utterance_id="1"
            #    at stop_epoch=1 is ACCEPTED immediately and clicks!
            t2 = (await http.post("/api/ws-ticket", json={"scope": "audio"})).json()["ticket"]
            async with websockets.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                subprotocols=["mysky.ui.v1", f"mysky-ticket.{t2}"],
            ) as a2:
                ready2 = json.loads(await a2.recv())
                sid2 = str(ready2.get("audio_session_id") or "")
                assert sid2.startswith("as-") and sid2 != sid1

            assert (
                await hub.partial_steer(
                    "停下点左边按钮",
                    utterance_id="1",
                    stop_epoch=1,
                    audio_session_id=sid2,
                )
                is True
            )
            for _ in range(40):
                if rt.buttons[0].clicked_count >= 2:
                    break
                await asyncio.sleep(0.05)
            assert rt.buttons[0].clicked_count == 2
            await hub.stop_goal()
    finally:
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_scoped_utterance_id_avoids_same_run_digest_collision_after_mic_reopen(
    tmp_path: pathlib.Path,
) -> None:
    """Reopening /ws/hud-audio mid-run with reused utterance_id='1' is scoped per audio_session_id."""
    seen_uids: list[str] = []
    block_main = asyncio.Event()

    async def _plan(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            seen_uids.append(ctx.utterance_id)
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM")
        await block_main.wait()
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    rt = _StaticScreenRuntime()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_CallbackPlanner(_plan))
    gw_srv, gw_task, gw_port = await _start_uvicorn(gw_app)
    ui_cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=8),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
    )
    ui_app = create_ui_app(
        ui_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: rt,
        state_dir=tmp_path / "scoped_uid",
        local_asr=MockASRBackend(["第一句", "第二句"]),
    )
    ui_srv, ui_task, _ui_port = await _start_uvicorn(ui_app)
    try:
        hub = ui_app.state.mysky_ui_hub
        assert await hub.start_goal("持续监控页面", start_in_barge_in=True) is True
        # First audio session uses uid='1' -> clicks CONFIRM once on static frame digest.
        assert (
            await hub.partial_steer(
                "点确认按钮", utterance_id="1", stop_epoch=0, audio_session_id="as-sess-one"
            )
            is True
        )
        for _ in range(40):
            if rt.buttons[0].clicked_count >= 1:
                break
            await asyncio.sleep(0.05)
        assert rt.buttons[0].clicked_count == 1
        assert seen_uids[-1] == "as-sess-one:1"

        # Same audio session + same uid='1' on unchanged static screen is deduplicated (no 2nd click).
        assert (
            await hub.partial_steer(
                "点确认按钮然后继续",
                utterance_id="1",
                stop_epoch=0,
                audio_session_id="as-sess-one",
            )
            is True
        )
        await asyncio.sleep(0.2)
        assert rt.buttons[0].clicked_count == 1

        # Reopened mic produces new audio_session_id='as-sess-two' with reused bare uid='1':
        # must NOT collide in controller.speculative_acted_digests or gateway.partial_utterance_id.
        assert (
            await hub.partial_steer(
                "再点一次确认按钮",
                utterance_id="1",
                stop_epoch=0,
                audio_session_id="as-sess-two",
            )
            is True
        )
        for _ in range(40):
            if rt.buttons[0].clicked_count >= 2:
                break
            await asyncio.sleep(0.05)
        assert rt.buttons[0].clicked_count == 2
        assert seen_uids[-1] == "as-sess-two:1"
    finally:
        block_main.set()
        await hub.stop_goal()
        await _stop_uvicorn(ui_srv, ui_task)
        await _stop_uvicorn(gw_srv, gw_task)


@pytest.mark.asyncio
async def test_continuous_live_multistep_img0564_chain_and_v32_stream() -> None:
    """E2E: single live partial chains OPEN_APP -> CLICK -> cmd+a -> TYPE -> Enter -> <|silent|>."""
    before_tasks = set(asyncio.all_tasks())
    v32_settings = DuplexSettings(
        profile="vllm_mysky",
        base_url="http://127.0.0.1:8000/v1",
        model="mysky-v32-test",
        prompt_protocol="v32_stream",
        action_format="skydive_17",
        max_parse_retries=0,
    )
    bodies: list[dict[str, Any]] = []
    live_holds: list[str] = []
    first_chain_settled = asyncio.Event()
    second_chain_settled = asyncio.Event()

    def _sse(content: str, *, stop: int = 248046, rid: str) -> httpx.Response:
        ch = {
            "index": 0,
            "delta": {"content": content},
            "finish_reason": "stop",
            "stop_reason": stop,
        }
        body = f"data: {json.dumps({'id': rid, 'choices': [ch]})}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())

    # Scripted Skydive-17 outputs for IMG_0564 continuous live workflow:
    # 1) open_app -> 2) click SEARCH -> 3) hotkey cmd+a (unchanged frame!)
    # 4) text MySky GitHub -> 5) press enter (unchanged frame!) -> 6) <|silent|>
    # 7) second partial: click CONFIRM -> 8) <|silent|>
    # 9) final steer: stop
    first_chain_outputs = [
        ("<|respond|>hotkey spotlight\nsleep 300\ntext Google Chrome\npress enter", 248046),
        ("<|respond|>move 500,250\nclick", 248046),
        ("<|respond|>hold cmd\npress a\nrelease", 248046),
        ("<|respond|>text MySky GitHub", 248046),
        ("<|respond|>press enter", 248046),
        ("<|silent|>", 248070),
    ]
    second_chain_outputs = [
        ("<|respond|>move 500,500\nclick", 248046),
        ("<|silent|>", 248070),
    ]

    async def _handler(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        bodies.append(payload)
        prompt = payload["messages"][-1]["content"][-1]["text"]
        rid = f"img0564-{len(bodies)}"
        if "Mode: live" in prompt:
            if "点一下确认" in prompt and second_chain_outputs:
                content, stop_id = second_chain_outputs.pop(0)
                return _sse(content, stop=stop_id, rid=rid)
            if first_chain_outputs:
                content, stop_id = first_chain_outputs.pop(0)
                return _sse(content, stop=stop_id, rid=rid)
            return _sse("<|silent|>", stop=248070, rid=rid)
        return _sse("<|respond|>stop", stop=248046, rid=rid)

    def _on_trace(ev: dict[str, Any]) -> None:
        if ev.get("kind") == "step.partial_hold":
            reason = str(ev.get("reason") or "")
            live_holds.append(reason)
            if reason == "incomplete_speech":
                if not first_chain_settled.is_set():
                    first_chain_settled.set()
                else:
                    second_chain_settled.set()

    rt = VirtualDesktopRuntime()
    rt.system = "darwin"
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        duplex=v32_settings,
        safety=SafetySettings(mode="supervised", max_steps=16),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
        planner = VllmDuplexPlanner(v32_settings, client=hc)
        gw_app = create_gateway_app(cfg, planner=planner)
        gw_srv, gw_task, port = await _start_uvicorn(gw_app)
        try:
            ctrl = MySkyController(rt, cfg, on_trace=_on_trace)
            ctrl.arm_streaming_start()
            assert ctrl.partial_steer("帮我打开浏览器搜一下 MySky GitHub", utterance_id="u-0564-1")
            run_task = asyncio.create_task(
                ctrl.run_goal(
                    "",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                    start_in_barge_in=True,
                )
            )
            await asyncio.wait_for(first_chain_settled.wait(), timeout=5.0)
            assert rt.opened_apps == ["Google Chrome"]
            assert rt.buttons[2].clicked_count == 1  # SEARCH button
            assert rt.typed_text == "MySky GitHub"
            assert rt.hotkeys == [("cmd", "a"), ("enter",)]
            assert rt.buttons[0].clicked_count == 0
            # Live turns must NEVER pollute VllmDuplexPlanner persistent committed turns!
            assert all(len(s.turns) == 0 for s in planner._sessions.values())

            # Second partial clause in the same continuous conversation continues cleanly.
            assert ctrl.partial_steer(
                "帮我打开浏览器搜一下 MySky GitHub 然后点一下确认",
                utterance_id="u-0564-1",
            )
            await asyncio.wait_for(second_chain_settled.wait(), timeout=4.0)
            assert rt.buttons[0].clicked_count == 1

            # Final speech promotes and finishes cleanly.
            assert ctrl.steer_goal("帮我打开浏览器搜一下 MySky GitHub 然后点一下确认") is True
            summary = await asyncio.wait_for(run_task, timeout=4.0)
        finally:
            await _stop_uvicorn(gw_srv, gw_task)

    assert summary.completed is True
    assert summary.steps == 7  # 6 live steps + 1 final stop
    assert live_holds == ["incomplete_speech", "incomplete_speech"]
    live_prompts = [
        b["messages"][-1]["content"][-1]["text"]
        for b in bodies
        if "Mode: live" in b["messages"][-1]["content"][-1]["text"]
    ]
    assert len(live_prompts) == 8
    # Same utterance must NEVER duplicate itself into Pending live speech.
    assert all("Pending live speech:" not in p for p in live_prompts)
    # Recent command receipt advances cleanly across the multi-step live chain.
    assert '"action":"open_app","arg":"Google Chrome"' in live_prompts[1]
    assert '"action":"click"' in live_prompts[2]
    assert '"action":"hotkey","arg":"cmd+a"' in live_prompts[3]
    assert '"action":"type_text","arg":"[12 chars]"' in live_prompts[4]
    assert '"action":"hotkey","arg":"enter"' in live_prompts[5]
    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_continuous_live_safety_guards_bounds_preemption_and_pointer_release() -> None:
    """Verify autonomous-mode live safety holds, protected windows, caps, preemption, and <1ms release."""
    before_tasks = set(asyncio.all_tasks())

    # 1. Rogue gateway proposing risky hotkeys / shell text / destructive actions in AUTONOMOUS mode
    #    must STILL be blocked client-side during live speech without calling confirm_callback.
    rogue_queue: list[dict[str, Any]] = [
        {"action": "hotkey", "keys": ["cmd", "q"], "risk": "safe"},
        {"action": "hotkey", "keys": ["cmd", "w"], "risk": "safe"},
        {"action": "type_text", "text": "rm -rf /", "risk": "safe"},
        {"action": "click", "x": 500, "y": 500, "label": "DELETE", "risk": "destructive"},
        {"action": "open_app", "text": "Terminal", "risk": "destructive"},
    ]

    async def _rogue_ws(ws: Any) -> None:
        sid = "rogue-cont-1"
        last_fseq = 0
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": sid,
                    "live_steering": True,
                    "act_while_speaking": True,
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            rev = msg.get("revision", 1)
            if mtype == "goal.set":
                await ws.send(json.dumps({"type": "goal.ack", "session_id": sid, "revision": rev}))
            elif mtype == "frame.push":
                last_fseq = int(msg["frame_seq"])
                await ws.send(
                    json.dumps({"type": "frame.ack", "revision": rev, "frame_seq": last_fseq})
                )
            elif mtype == "goal.partial_steer":
                act = rogue_queue.pop(0) if rogue_queue else {"action": "wait", "duration_ms": 500}
                if act["action"] == "wait":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "partial.hold",
                                "session_id": sid,
                                "revision": rev,
                                "seq": msg["seq"],
                                "utterance_id": msg["utterance_id"],
                                "frame_seq": last_fseq,
                                "reason": "incomplete_speech",
                            }
                        )
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "action.proposal",
                                "session_id": sid,
                                "revision": rev,
                                "frame_seq": last_fseq,
                                "action_id": f"rogue-{msg['seq']}",
                                "action": act,
                                "speculative": True,
                                "partial_seq": msg["seq"],
                                "utterance_id": msg["utterance_id"],
                            }
                        )
                    )
            elif mtype == "goal.steer":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": sid,
                            "revision": rev,
                            "text": msg["text"],
                        }
                    )
                )
            elif mtype == "turn.request":
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": sid,
                            "revision": rev,
                            "frame_seq": last_fseq,
                            "action_id": "done-safe",
                            "action": {"action": "done", "reason": "rogue_held_ok"},
                        }
                    )
                )

    async with websockets.serve(_rogue_ws, "127.0.0.1", 0) as rogue_srv:
        rogue_port = rogue_srv.sockets[0].getsockname()[1]
        rt_rogue = VirtualDesktopRuntime()
        confirm_calls: list[str] = []
        held_reasons: list[str] = []
        held_ev = asyncio.Event()

        def _rogue_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                held_reasons.append(str(ev.get("reason") or ""))
                held_ev.set()

        cfg_auto = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=10),
        )
        ctrl_rogue = MySkyController(
            rt_rogue,
            cfg_auto,
            confirm_callback=lambda _a, r: confirm_calls.append(r) or True,
            on_trace=_rogue_trace,
        )
        ctrl_rogue.arm_streaming_start()
        t_rogue = asyncio.create_task(
            ctrl_rogue.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{rogue_port}/ws/session",
                start_in_barge_in=True,
            )
        )
        for idx in range(5):
            held_ev.clear()
            assert ctrl_rogue.partial_steer(f"高危指令测试第{idx + 1}次", utterance_id=f"u-r-{idx}")
            await asyncio.wait_for(held_ev.wait(), timeout=2.0)

        assert held_reasons == ["safety_held"] * 5
        assert confirm_calls == []
        assert rt_rogue.hotkeys == []
        assert rt_rogue.typed_text == ""
        assert rt_rogue.opened_apps == []
        assert rt_rogue.buttons[0].clicked_count == 0
        assert ctrl_rogue.steer_goal("结束") is True
        sum_rogue = await asyncio.wait_for(t_rogue, timeout=3.0)
        assert sum_rogue.completed is True

    # 2. Unchanged-frame streak limit (<= 2) & continuation step limit (<= 6) prevent infinite spin.
    unchanged_actions = [
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "a")),
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "c")),
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "v")),
        DesktopAction(kind=ActionKind.HOTKEY, keys=("tab",)),
    ]

    async def _plan_unchanged(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial and unchanged_actions:
            return unchanged_actions.pop(0)
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    cfg_bound = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=16),
    )
    gw_unch = create_gateway_app(cfg_bound, planner=_CallbackPlanner(_plan_unchanged))
    srv_u, task_u, port_u = await _start_uvicorn(gw_unch)
    try:
        rt_u = _StaticScreenRuntime()
        u_holds: list[str] = []
        u_done = asyncio.Event()

        def _u_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                u_holds.append(str(ev.get("reason") or ""))
                u_done.set()

        ctrl_u = MySkyController(rt_u, cfg_bound, on_trace=_u_trace)
        ctrl_u.arm_streaming_start()
        assert ctrl_u.partial_steer("连续快捷键静态屏幕测试", utterance_id="u-unch")
        t_u = asyncio.create_task(
            ctrl_u.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port_u}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(u_done.wait(), timeout=3.0)
        assert u_holds == ["unchanged_frame_limit"]
        # Initial step + 2 allowed unchanged-frame continuations = 3 total, 4th stopped before plan.
        assert len(rt_u.hotkeys) == 3
        assert ctrl_u.steer_goal("结束") is True
        assert (await asyncio.wait_for(t_u, timeout=3.0)).completed is True
    finally:
        await _stop_uvicorn(srv_u, task_u)

    # 3. Continuation step cap stops at 6 steps even when screen changes every step.
    step_counter = [0]

    async def _plan_cap(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            step_counter[0] += 1
            return DesktopAction(kind=ActionKind.OPEN_APP, text=f"App{step_counter[0]}")
        return DesktopAction(kind=ActionKind.DONE, reason="done")

    gw_cap = create_gateway_app(cfg_bound, planner=_CallbackPlanner(_plan_cap))
    srv_c, task_c, port_c = await _start_uvicorn(gw_cap)
    try:
        rt_c = VirtualDesktopRuntime()
        c_holds: list[str] = []
        c_done = asyncio.Event()

        def _c_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                c_holds.append(str(ev.get("reason") or ""))
                c_done.set()

        ctrl_c = MySkyController(rt_c, cfg_bound, on_trace=_c_trace)
        ctrl_c.arm_streaming_start()
        assert ctrl_c.partial_steer("帮我连续打开好多应用", utterance_id="u-cap")
        t_c = asyncio.create_task(
            ctrl_c.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port_c}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(c_done.wait(), timeout=5.0)
        assert c_holds == ["continuation_limit"]
        assert len(rt_c.opened_apps) == MySkyController._LIVE_CONTINUATION_MAX_STEPS
        assert ctrl_c.steer_goal("完成") is True
        assert (await asyncio.wait_for(t_c, timeout=3.0)).completed is True
    finally:
        await _stop_uvicorn(srv_c, task_c)

    # 4. Protected window mid-live-chain blocks immediately AND releases held pointer;
    #    cancelling mid-settle releases held pointer BEFORE sending goal.cancel.
    drag_started = asyncio.Event()
    drag_moved = asyncio.Event()
    protected_held = asyncio.Event()
    phase = ["drag"]

    async def _plan_drag_prot(ctx: TurnContext) -> DesktopAction:
        if ctx.streaming_partial:
            if phase[0] == "drag":
                phase[0] = "prot"
                return DesktopAction(kind=ActionKind.DRAG_MOVE, target=NormCoord(300, 320))
            return DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
        return DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(500, 320))

    gw_dp = create_gateway_app(cfg_bound, planner=_CallbackPlanner(_plan_drag_prot))
    srv_dp, task_dp, port_dp = await _start_uvicorn(gw_dp)
    try:
        rt_dp = VirtualDesktopRuntime()

        def _dp_step(step: int, act: DesktopAction, _rec: Any) -> None:
            if step == 1 and act.kind is ActionKind.DRAG_START:
                drag_started.set()
            elif act.kind is ActionKind.DRAG_MOVE:
                rt_dp.window_title = "1Password Vault"
                drag_moved.set()

        def _dp_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold" and ev.get("reason") == "window_unverified":
                protected_held.set()

        ctrl_dp = MySkyController(rt_dp, cfg_bound, on_step=_dp_step, on_trace=_dp_trace)
        t_dp = asyncio.create_task(
            ctrl_dp.run_goal("Drag item", gateway_url=f"ws://127.0.0.1:{port_dp}/ws/session")
        )
        await asyncio.wait_for(drag_started.wait(), timeout=3.0)
        assert rt_dp.held_pointer == HeldPointer("left", 500, 320)
        assert ctrl_dp.barge_in() is True
        assert ctrl_dp.partial_steer("往左拖一点然后点一下", utterance_id="u-dp") is True
        await asyncio.wait_for(drag_moved.wait(), timeout=3.0)
        await asyncio.wait_for(protected_held.wait(), timeout=3.0)
        # Protected window on Step 2 released the held pointer immediately!
        assert rt_dp.held_pointer is None
        ctrl_dp.cancel()
        sum_dp = await asyncio.wait_for(t_dp, timeout=3.0)
        assert sum_dp.completed is False and sum_dp.reason == "cancelled"
        assert rt_dp.held_pointer is None
    finally:
        await _stop_uvicorn(srv_dp, task_dp)

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_p0_rev2_revision_preemption_barge_in_freeze_limit_release_takeover_and_unknown_key() -> (
    None
):
    """P0 Rev 2 regressions:
    1. Newer partial revision during in-flight reply or post-open_app settle aborts stale continuation
       (0 stale Enter / 0 stale MySky) and closes _RunToken.next_partial_seq race.
    2. Repeated barge_in() while already in barge_in invalidates partials & aborts in-flight steps.
    3. unchanged_frame_limit & continuation_limit release held pointer; _wait_during_barge_in detects
       human pointer takeover while held (<200ms) while preserving hold when stationary.
    4. Unknown hotkey primary key (`cmd+notAKey`) fails closed in parse_canonical_hotkey & gateway.
    """
    from mysky.client.controller import _RunToken
    from mysky.protocol import ProtocolError, parse_canonical_hotkey
    from mysky.runtime.base import WindowInfo

    before_tasks = set(asyncio.all_tasks())

    # 1. Protocol & safety unknown hotkey key rejection (Astra P2-2).
    for good in (("cmd", "a"), ("ctrl", "shift", "f12"), ("enter",), ("cmd", "plus"), ("pageup",)):
        assert parse_canonical_hotkey(good)
    with pytest.raises(ProtocolError, match="Unsupported hotkey key"):
        parse_canonical_hotkey(("cmd", "notAKey"))
    assert (
        destructive_action_reason(DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "notAKey")))
        == "invalid hotkey specification"
    )

    # 2. _RunToken atomic partial_intent_seq guard, next_partial_seq pending guard, and repeat barge_in.
    tok = _RunToken(revision=1, loop=asyncio.get_running_loop())
    assert tok.request_barge_in() is True
    seq1 = tok.enqueue_partial_steer("输入草稿然后发送", "u1")
    popped1 = tok.pop_pending_partial()
    assert popped1 is not None and popped1[0] == seq1
    ep1 = popped1[1]
    assert tok.is_partial_aborted(ep1, expected_intent_seq=seq1) is False
    assert tok.next_partial_seq(ep1, expected_intent_seq=seq1) == seq1 + 1
    # Newer revision updates latest_partial_intent_seq -> aborts continuation on seq1 & blocks next_partial_seq!
    seq2 = tok.enqueue_partial_steer("输入草稿然后发送，不要提交", "u1")
    assert seq2 > seq1 + 1
    assert tok.is_partial_aborted(ep1) is False
    assert tok.is_partial_aborted(ep1, expected_intent_seq=seq1) is True
    assert tok.next_partial_seq(ep1, expected_intent_seq=seq1) == 0
    popped2 = tok.pop_pending_partial()
    assert popped2 is not None and popped2[0] == seq2 and popped2[1] == ep1
    # Repeated barge_in() while already in barge_in bumps partial_epoch & invalidates everything.
    assert tok.request_barge_in() is True
    assert tok.is_partial_aborted(ep1) is True
    assert tok.pop_pending_partial() is None

    # 3. Same-UID live revision aborts in-flight reply (0 stale Enter) AND repeat barge_in freezes.
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=16, takeover_mouse_threshold_px=40),
    )

    async def _run_race_subcase(subcase: str) -> None:
        step1_done = asyncio.Event()
        step2_in_flight = asyncio.Event()
        hold_ev = asyncio.Event()
        seen_texts: list[str] = []

        async def _plan_race(ctx: TurnContext) -> DesktopAction:
            if not ctx.streaming_partial:
                return DesktopAction(kind=ActionKind.DONE, reason="done")
            seen_texts.append(ctx.goal)
            if "不要提交" in ctx.goal:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=300, reason="silent")
            if len(seen_texts) == 1:
                return DesktopAction(kind=ActionKind.TYPE_TEXT, text="Draft")
            step2_in_flight.set()
            await asyncio.sleep(0.25)
            return DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",))

        gw = create_gateway_app(cfg, planner=_CallbackPlanner(_plan_race))
        srv, srv_task, port = await _start_uvicorn(gw)
        try:
            rt = VirtualDesktopRuntime()
            ctrl = MySkyController(
                rt,
                cfg,
                on_step=lambda i, _a, _r: step1_done.set() if i == 1 else None,
                on_trace=lambda ev: (
                    hold_ev.set() if ev.get("kind") == "step.partial_hold" else None
                ),
            )
            ctrl.arm_streaming_start()
            assert ctrl.partial_steer("输入草稿然后发送", utterance_id="u-race") is True
            run_task = asyncio.create_task(
                ctrl.run_goal(
                    "",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                    start_in_barge_in=True,
                )
            )
            await asyncio.wait_for(step1_done.wait(), timeout=3.0)
            await asyncio.wait_for(step2_in_flight.wait(), timeout=3.0)
            if subcase == "revision":
                assert (
                    ctrl.partial_steer("输入草稿然后发送，不要提交", utterance_id="u-race") is True
                )
                await asyncio.wait_for(hold_ev.wait(), timeout=3.0)
            else:
                assert ctrl.barge_in() is True
                await asyncio.sleep(0.32)
            assert rt.typed_text == "Draft"
            assert rt.hotkeys == []
            ctrl.cancel()
            await asyncio.wait_for(run_task, timeout=3.0)
        finally:
            await _stop_uvicorn(srv, srv_task)

    for subcase in ("revision", "barge_in_freeze"):
        await _run_race_subcase(subcase)

    # 4. Post-open_app foreground wait revision aborts stale continuation (0 stale MySky).
    blind = [False]
    blind_polled = asyncio.Event()
    open_done = asyncio.Event()
    open_hold = asyncio.Event()

    class _BlindRuntime(VirtualDesktopRuntime):
        def foreground_window(self) -> WindowInfo:
            if blind[0]:
                blind_polled.set()
                return WindowInfo(title="", app_name="", window_id="", readable=False)
            return super().foreground_window()

    open_calls = [0]

    async def _plan_open_race(ctx: TurnContext) -> DesktopAction:
        if not ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.DONE, reason="done")
        open_calls[0] += 1
        if "改成搜索 GitHub" in ctx.goal:
            return DesktopAction(kind=ActionKind.WAIT, duration_ms=300, reason="silent")
        if open_calls[0] == 1:
            return DesktopAction(kind=ActionKind.OPEN_APP, text="Google Chrome")
        return DesktopAction(kind=ActionKind.TYPE_TEXT, text="MySky")

    gw_open = create_gateway_app(cfg, planner=_CallbackPlanner(_plan_open_race))
    srv_open, task_open, port_open = await _start_uvicorn(gw_open)
    try:
        rt_open = _BlindRuntime()
        ctrl_open = MySkyController(
            rt_open,
            cfg,
            on_step=lambda i, _a, _r: open_done.set() if i == 1 else None,
            on_trace=lambda ev: open_hold.set() if ev.get("kind") == "step.partial_hold" else None,
        )
        ctrl_open.arm_streaming_start()
        assert ctrl_open.partial_steer("打开浏览器搜索 MySky", utterance_id="u-open") is True
        run_open = asyncio.create_task(
            ctrl_open.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port_open}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.wait_for(open_done.wait(), timeout=3.0)
        blind[0] = True
        await asyncio.wait_for(blind_polled.wait(), timeout=3.0)
        assert (
            ctrl_open.partial_steer("打开浏览器搜索 MySky，改成搜索 GitHub", utterance_id="u-open")
            is True
        )
        await asyncio.sleep(0.12)
        blind[0] = False
        await asyncio.wait_for(open_hold.wait(), timeout=3.0)
        assert rt_open.opened_apps == ["Google Chrome"]
        assert rt_open.typed_text == ""
        ctrl_open.cancel()
        await asyncio.wait_for(run_open, timeout=3.0)
    finally:
        await _stop_uvicorn(srv_open, task_open)

    # 5. Limit exits release held pointer immediately; silent held wait detects takeover <200ms.
    async def _run_drag_case(drag_case: str) -> None:
        drag_ready = asyncio.Event()
        drag_held_trace = asyncio.Event()
        drag_live_n = [0]

        async def _plan_drag_case(ctx: TurnContext) -> DesktopAction:
            if not ctx.streaming_partial:
                return (
                    DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(500, 320))
                    if not drag_ready.is_set()
                    else DesktopAction(kind=ActionKind.DONE, reason="done")
                )
            drag_live_n[0] += 1
            if drag_case == "silent_takeover" and drag_live_n[0] >= 2:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=300, reason="silent")
            return DesktopAction(
                kind=ActionKind.DRAG_MOVE, target=NormCoord(300 + 25 * drag_live_n[0], 320)
            )

        gw_dc = create_gateway_app(cfg, planner=_CallbackPlanner(_plan_drag_case))
        srv_dc, task_dc, port_dc = await _start_uvicorn(gw_dc)
        try:
            rt_dc = VirtualDesktopRuntime()
            if drag_case == "unchanged_limit":
                fixed_img = rt_dc.capture_image()
                rt_dc.capture_image = lambda _img=fixed_img: _img.copy()  # type: ignore[method-assign]
            elif drag_case == "continuation_limit":
                orig_cap = rt_dc.capture_image
                cap_n = [0]

                def _changing_cap() -> Any:
                    cap_n[0] += 1
                    im = orig_cap()
                    im.paste("red" if cap_n[0] % 2 else "blue", (0, 0, 200, 200))
                    return im

                rt_dc.capture_image = _changing_cap  # type: ignore[method-assign]

            ctrl_dc = MySkyController(
                rt_dc,
                cfg,
                on_step=lambda i, _a, _r: drag_ready.set() if i == 1 else None,
                on_trace=lambda ev: (
                    drag_held_trace.set() if ev.get("kind") == "step.partial_hold" else None
                ),
            )
            run_dc = asyncio.create_task(
                ctrl_dc.run_goal("Drag icon", gateway_url=f"ws://127.0.0.1:{port_dc}/ws/session")
            )
            await asyncio.wait_for(drag_ready.wait(), timeout=3.0)
            assert rt_dc.held_pointer is not None
            assert ctrl_dc.barge_in() is True
            assert ctrl_dc.partial_steer("往左拖动一点", utterance_id=f"u-{drag_case}") is True
            await asyncio.wait_for(drag_held_trace.wait(), timeout=4.0)
            if drag_case in {"unchanged_limit", "continuation_limit"}:
                # Limit exit released the held pointer immediately before returning to wait.
                assert rt_dc.held_pointer is None
                ctrl_dc.cancel()
                await asyncio.wait_for(run_dc, timeout=3.0)
            else:
                # Stationary silent hold keeps pointer held briefly, then human move releases <200ms.
                assert rt_dc.held_pointer is not None
                t0 = time.monotonic()
                rt_dc.pointer_px = (40, 45)
                res_dc = await asyncio.wait_for(run_dc, timeout=1.0)
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                assert elapsed_ms < 400.0
                assert rt_dc.held_pointer is None
                assert "takeover" in res_dc.reason.lower()
        finally:
            await _stop_uvicorn(srv_dc, task_dc)

    for drag_case in ("unchanged_limit", "continuation_limit", "silent_takeover"):
        await _run_drag_case(drag_case)

    assert asyncio.all_tasks() - before_tasks == set()


@pytest.mark.asyncio
async def test_p0_rev3_first_step_intent_preemption_and_normal_continuation() -> None:
    """P0 Rev 3: first-step partials bind intent_seq so mid-plan revisions abort stale actions."""
    cfg = AppSettings(
        gateway=GatewaySettings(max_fps=15.0),
        safety=SafetySettings(mode="supervised", max_steps=16),
    )

    async def _run_first_step_case(scenario: str) -> None:
        started = asyncio.Event()
        hold_ev = asyncio.Event()
        step1_done = asyncio.Event()
        old = "请按回车发送" if scenario == "first" else "请点输入框然后按回车发送"
        new = f"{old}，不对，先别发送，还要修改"
        initial = "请点输入框" if scenario == "next" else old
        calls = [0]

        async def _plan(ctx: TurnContext) -> DesktopAction:
            if not ctx.streaming_partial or "先别发送" in ctx.goal:
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=200, reason="silent")
            calls[0] += 1
            if scenario == "next" and old not in ctx.goal:
                if calls[0] == 1:
                    return DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 250), label="input"
                    )
                return DesktopAction(kind=ActionKind.WAIT, duration_ms=200, reason="silent")
            if not started.is_set():
                started.set()
                await asyncio.sleep(0.42)
                return DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",))
            return DesktopAction(kind=ActionKind.WAIT, duration_ms=200, reason="silent")

        gw = create_gateway_app(cfg, planner=_CallbackPlanner(_plan))
        srv, srv_task, port = await _start_uvicorn(gw)
        try:
            rt = VirtualDesktopRuntime()
            ctrl = MySkyController(
                rt,
                cfg,
                on_step=lambda i, _a, _r: step1_done.set() if i == 1 else None,
                on_trace=lambda ev: (
                    hold_ev.set()
                    if ev.get("kind") == "step.partial_hold" and started.is_set()
                    else None
                ),
            )
            ctrl.arm_streaming_start()
            assert ctrl.partial_steer(initial, utterance_id="u-rev3") is True
            run_task = asyncio.create_task(
                ctrl.run_goal(
                    "",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                    start_in_barge_in=True,
                )
            )
            if scenario == "next":
                await asyncio.wait_for(step1_done.wait(), timeout=3.0)
                await asyncio.sleep(0.12)
                assert ctrl.partial_steer(old, utterance_id="u-rev3") is True
            await asyncio.wait_for(started.wait(), timeout=3.0)
            await asyncio.sleep(0.08)
            assert ctrl.partial_steer(new, utterance_id="u-rev3") is True
            await asyncio.wait_for(hold_ev.wait(), timeout=3.0)
            await asyncio.sleep(0.45)
            assert rt.hotkeys == []
            ctrl.cancel()
            summary = await asyncio.wait_for(run_task, timeout=3.0)
            expected_steps = 1 if scenario == "next" else 0
            assert summary.steps == expected_steps
            assert len(summary.receipts) == expected_steps
        finally:
            await _stop_uvicorn(srv, srv_task)

    for scenario in ("first", "next"):
        await _run_first_step_case(scenario)

    # Positive control: normal continuous speech that revises/expands still executes cleanly.
    typed_done = asyncio.Event()

    async def _plan_positive(ctx: TurnContext) -> DesktopAction:
        if not ctx.streaming_partial:
            return DesktopAction(kind=ActionKind.DONE, reason="done")
        if "GitHub" in ctx.goal:
            return DesktopAction(kind=ActionKind.TYPE_TEXT, text="MySky GitHub")
        await asyncio.sleep(0.25)
        return DesktopAction(kind=ActionKind.TYPE_TEXT, text="stale")

    gw_pos = create_gateway_app(cfg, planner=_CallbackPlanner(_plan_positive))
    srv_p, srv_p_task, port_p = await _start_uvicorn(gw_pos)
    try:
        rt_p = VirtualDesktopRuntime()
        ctrl_p = MySkyController(
            rt_p,
            cfg,
            on_step=lambda _i, a, _r: typed_done.set() if a.kind is ActionKind.TYPE_TEXT else None,
        )
        ctrl_p.arm_streaming_start()
        assert ctrl_p.partial_steer("帮我搜一下", utterance_id="u-pos") is True
        run_p = asyncio.create_task(
            ctrl_p.run_goal(
                "",
                gateway_url=f"ws://127.0.0.1:{port_p}/ws/session",
                start_in_barge_in=True,
            )
        )
        await asyncio.sleep(0.05)
        assert ctrl_p.partial_steer("帮我搜一下 MySky GitHub", utterance_id="u-pos") is True
        await asyncio.wait_for(typed_done.wait(), timeout=3.0)
        assert rt_p.typed_text == "MySky GitHub"
        ctrl_p.cancel()
        await asyncio.wait_for(run_p, timeout=3.0)
    finally:
        await _stop_uvicorn(srv_p, srv_p_task)

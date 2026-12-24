"""Focused realtime full-duplex adapter tests for R3-P0-1 and R3-P1-2."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest
import uvicorn
import websockets

from mysky.config import AppSettings, DuplexSettings, ModelSettings, SafetySettings
from mysky.duplex import RealtimeDuplexPlanner
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, FrameRecord, NormCoord, ProtocolError
from mysky.providers import PlannerError, TurnContext
from mysky.runtime import VirtualDesktopRuntime
from mysky.skydive_dsl import SKYDIVE_17_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_realtime_adapter_forwards_last_pointer_coord_for_plan() -> None:
    """R3-P0-1: `plan()` passes `ctx.last_pointer_coord` to Skydive-17."""
    scripted_outputs: list[str] = [
        "<|respond|>click",
        "<|respond|>click right",
        "<|respond|>click\nclick",
        "<|respond|>drag\nmove 620,510\nrelease",
        "<|respond|>move +30,-10",
        "<|respond|>click",
    ]
    commit_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal commit_count
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                delta = scripted_outputs.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    frame = VirtualDesktopRuntime().capture_frame(1)
    origin = NormCoord(420, 310)

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                persistent_session=True,
                max_parse_retries=0,
            )
        )
        try:
            r_click = await planner.plan(
                TurnContext("s-ptr", 1, 2, "Click hovered item", frame, last_pointer_coord=origin)
            )
            assert r_click.action.kind is ActionKind.CLICK
            assert r_click.action.target == origin

            r_rclick = await planner.plan(
                TurnContext("s-ptr", 1, 3, "Open context menu", frame, last_pointer_coord=origin)
            )
            assert r_rclick.action.kind is ActionKind.RIGHT_CLICK
            assert r_rclick.action.target == origin

            r_dbl = await planner.plan(
                TurnContext("s-ptr", 1, 4, "Open hovered file", frame, last_pointer_coord=origin)
            )
            assert r_dbl.action.kind is ActionKind.DOUBLE_CLICK
            assert r_dbl.action.target == origin

            r_drag = await planner.plan(
                TurnContext("s-ptr", 1, 5, "Drag item", frame, last_pointer_coord=origin)
            )
            assert r_drag.action.kind is ActionKind.DRAG
            assert r_drag.action.target == origin
            assert r_drag.action.end_target == NormCoord(620, 510)

            r_rel = await planner.plan(
                TurnContext("s-ptr", 1, 6, "Nudge pointer", frame, last_pointer_coord=origin)
            )
            assert r_rel.action.kind is ActionKind.MOVE
            assert r_rel.action.target == NormCoord(450, 300)

            # Without last_pointer_coord, bare click still fails closed with original ProtocolError.
            with pytest.raises(
                PlannerError, match="Skydive click requires a preceding move X,Y coordinate"
            ):
                await planner.plan(
                    TurnContext("s-ptr-none", 1, 1, "Bare click", frame, last_pointer_coord=None)
                )
            assert commit_count == 6
            assert scripted_outputs == []
        finally:
            await planner.close()


@pytest.mark.asyncio
async def test_plan_returns_silent_noop_directly_without_evicting_or_retrying() -> None:
    """`<|silent|>` / `response.listen` returns NOOP(duplex_silent_gate) in 1 turn without WS eviction."""
    ws_connections = 0
    disconnects = 0
    commit_count = 0
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections, disconnects, commit_count
        ws_connections += 1
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "session.update":
                    eb = msg["session"].get("extra_body") or {}
                    seen_updates.append(eb)
                    await ws.send(
                        json.dumps({"type": "session.updated", "session": msg["session"]})
                    )
                elif mtype == "input_audio_buffer.commit":
                    commit_count += 1
                    if commit_count in (1, 2):
                        await ws.send(json.dumps({"type": "response.listen"}))
                        continue
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": "<|respond|>click",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )
        finally:
            disconnects += 1

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                persistent_session=True,
                force_respond=False,
                max_parse_retries=0,
            )
        )
        try:
            # 1) Step 1 explicit goal receiving silence returns NOOP directly in 1 turn (no eviction).
            r1 = await planner.plan(TurnContext("s-no-evict", 1, 1, "Move to Save", frame))
            assert r1.action.kind is ActionKind.NOOP
            assert r1.action.reason == "duplex_silent_gate"
            assert ws_connections == 1
            assert disconnects == 0
            assert commit_count == 1
            assert "aura_system_prompt" in seen_updates[0]

            # 2) Mid-task steer receiving silence sets aura_force_respond=True and still returns
            #    NOOP directly in 1 turn without evicting or retrying on the persistent WS.
            r2 = await planner.plan(
                TurnContext(
                    "s-no-evict",
                    1,
                    2,
                    "Move to Save | Click it now",
                    frame,
                    history=({"action": {"kind": "move", "x": 420, "y": 310}, "ok": True},),
                    steering_text="Click it now",
                    last_pointer_coord=NormCoord(420, 310),
                )
            )
            assert r2.action.kind is ActionKind.NOOP
            assert r2.action.reason == "duplex_silent_gate"
            assert ws_connections == 1
            assert disconnects == 0
            assert commit_count == 2
            assert seen_updates[1]["aura_force_respond"] is True
            assert "aura_system_prompt" not in seen_updates[1]

            # 3) Next turn reuses the exact same persistent WS #1 and resolves bare click cleanly.
            r3 = await planner.plan(
                TurnContext(
                    "s-no-evict",
                    1,
                    3,
                    "Move to Save | Click it now",
                    frame,
                    history=({"action": {"kind": "move", "x": 420, "y": 310}, "ok": True},),
                    steering_text="Click it now",
                    last_pointer_coord=NormCoord(420, 310),
                )
            )
            assert r3.action.kind is ActionKind.CLICK
            assert r3.action.target == NormCoord(420, 310)
            assert ws_connections == 1
            assert disconnects == 0
            assert commit_count == 3
        finally:
            await planner.close()


@pytest.mark.asyncio
async def test_issue19_skydive_prompt_distinguishes_websites_and_silent_returns_noop() -> None:
    """Issue #19: Skydive user prompt keeps website guidance while silence returns NOOP in 1 turn."""
    seen_updates: list[dict[str, Any]] = []
    ws_connections = 0
    attempt = 0

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections, attempt
        ws_connections += 1
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                attempt += 1
                if attempt == 1:
                    await ws.send(json.dumps({"type": "response.listen"}))
                else:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "response.output_audio_transcript.delta",
                                "delta": "<|respond|>hold cmd\npress l\nrelease",
                            }
                        )
                    )
                    await ws.send(
                        json.dumps({"type": "response.done", "response": {"status": "completed"}})
                    )

    frame = FrameRecord(
        1, 1000, 1280, 720, b"chrome-jpeg", "d-chrome", window_title="Google Chrome"
    )
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        port = backend.sockets[0].getsockname()[1]
        planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                persistent_session=True,
                force_respond=False,
                max_parse_retries=0,
            )
        )
        try:
            r1 = await planner.plan(
                TurnContext("s-issue19", 1, 1, "打开小红书", frame, platform_os="Darwin")
            )
            assert r1.action.kind is ActionKind.NOOP
            assert r1.action.reason == "duplex_silent_gate"
            assert len(seen_updates) == 1
            assert ws_connections == 1

            r2 = await planner.plan(
                TurnContext("s-issue19", 1, 2, "打开小红书", frame, platform_os="Darwin")
            )
            assert r2.action.kind is ActionKind.HOTKEY
            assert r2.action.keys == ("cmd", "l")
            assert ws_connections == 1
        finally:
            await planner.close()

    assert len(seen_updates) == 2
    assert "NEVER search a website in Spotlight" in seen_updates[0]["aura_user_text"]
    assert "{" not in seen_updates[0]["aura_user_text"]
    assert "}" not in seen_updates[0]["aura_user_text"]
    assert "{" not in seen_updates[1]["aura_user_text"]
    assert "}" not in seen_updates[1]["aura_user_text"]


@pytest.mark.asyncio
async def test_r4_p0_2a_aura_timestamp_tag_gating_silent_noop_prefix_and_fail_closed() -> None:
    """R4-P0-2a: `<N seconds>` strips as silent/prefix while malformed tags fail closed."""
    scripted_deltas: list[str] = [
        # 1) Task with prior progress: `<0 seconds>`, `<1 second>`, `<2.5 seconds>`,
        #    and `<|respond|><0 seconds></|respond|>` settle cleanly to NOOP(duplex_silent_gate).
        "<0 seconds>",
        "<1 second>",
        "<2.5 seconds>",
        "<|respond|><0 seconds></|respond|>",
        # 2) Zero-progress Step 1: `<0 seconds>` returns NOOP directly in 1 turn without eviction;
        #    subsequent turn on the same WS parses prefixed `<0 seconds>\nmove 500,500\nclick`.
        "<0 seconds>",
        "<0 seconds>\nmove 500,500\nclick",
        # 3) Gateway passive frame: `<0 seconds>` returns wire `turn.silent`.
        "<0 seconds>",
        # 4) Malformed tags: strictly fail closed with PlannerError.
        "<-1 seconds>",
        "<foo seconds>",
        "<abc seconds>",
        "<script>",
        "<1e309 seconds>",
        "move 500,500\n<0 seconds>\nclick",
    ]
    ws_connections = 0
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        nonlocal ws_connections
        ws_connections += 1
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = scripted_deltas.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    prior_progress = ({"action": {"kind": "open_app", "app": "Calculator"}, "ok": True},)

    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
            profile="aura_silent",
            action_format="skydive_17",
            persistent_session=True,
            force_respond=False,
            max_parse_retries=0,
        )
        planner = RealtimeDuplexPlanner(duplex_cfg)
        try:
            # 1) With prior mutating progress, timestamp-only outputs cleanly gate to NOOP.
            for step_no in range(2, 6):
                res = await planner.plan(
                    TurnContext(
                        "s-ts-progress",
                        1,
                        step_no,
                        "Open Calculator",
                        frame,
                        history=prior_progress,
                    )
                )
                assert res.action.kind is ActionKind.NOOP
                assert res.action.reason == "duplex_silent_gate"

            # 2) Zero-progress Step 1 returns NOOP on `<0 seconds>` without evicting WS;
            #    next turn on same WS parses prefixed `<0 seconds>\nmove...`.
            ws_before = ws_connections
            r_silent = await planner.plan(TurnContext("s-ts-retry", 1, 1, "Click CONFIRM", frame))
            assert r_silent.action.kind is ActionKind.NOOP
            assert r_silent.action.reason == "duplex_silent_gate"
            assert ws_connections == ws_before + 1

            r_prefixed = await planner.plan(TurnContext("s-ts-retry", 1, 2, "Click CONFIRM", frame))
            assert r_prefixed.action.kind is ActionKind.CLICK
            assert r_prefixed.action.target == NormCoord(500, 500)
            assert ws_connections == ws_before + 1
            assert "aura_system_prompt" not in seen_updates[-1]

            # 3) Passive frame through gateway emits `turn.silent` when model returns `<0 seconds>`.
            gw_cfg = AppSettings(
                model=ModelSettings(provider="duplex"),
                duplex=duplex_cfg,
                safety=SafetySettings(mode="autonomous"),
            )
            app = create_gateway_app(gw_cfg, planner=planner)
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            srv_task = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.01)
            try:
                gport = server.servers[0].sockets[0].getsockname()[1]
                async with websockets.connect(f"ws://127.0.0.1:{gport}/ws/session") as ws:
                    welcome = json.loads(await ws.recv())
                    assert welcome["type"] == "welcome"
                    await ws.send(
                        json.dumps(
                            {
                                "type": "goal.set",
                                "goal": "Monitor Calculator",
                                "revision": 1,
                                "stream_frames": True,
                            }
                        )
                    )
                    assert json.loads(await ws.recv())["type"] == "goal.ack"
                    await ws.send(
                        json.dumps(
                            {
                                "type": "frame.push",
                                "frame_seq": 2,
                                "captured_ms": frame.captured_ms,
                                "width": frame.width,
                                "height": frame.height,
                                "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
                                "digest": frame.digest,
                                "window_title": frame.window_title,
                                "trigger": "passive",
                            }
                        )
                    )
                    assert json.loads(await ws.recv())["type"] == "frame.ack"
                    silent_msg = json.loads(await ws.recv())
                    assert silent_msg["type"] == "turn.silent"
                    assert silent_msg["frame_seq"] == 2
            finally:
                server.should_exit = True
                await srv_task

            # 4) Malformed or interior tags MUST NOT be stripped and MUST fail closed.
            for idx in range(6):
                with pytest.raises(PlannerError, match="invalid Skydive-17 action"):
                    await planner.plan(
                        TurnContext(
                            f"s-ts-bad-{idx}",
                            1,
                            2,
                            "Open Calculator",
                            frame,
                            history=prior_progress,
                        )
                    )
        finally:
            await planner.close()

    assert scripted_deltas == []


@pytest.mark.asyncio
async def test_r5_p2_2_parse_retry_note_guides_completed_goal_to_stop_and_done() -> None:
    """R5-P2-2: `_parse_retry_note` steers completed-screen parse retries cleanly to DONE."""
    # Verify retry-note error wording stays out of SKYDIVE_17_SYSTEM_PROMPT.
    assert "Previous output failed Skydive-17 validation" not in SKYDIVE_17_SYSTEM_PROMPT

    scripted_deltas: list[str] = [
        # Skydive-17 Case 1: bare URL prose -> retry emits `stop` -> ActionKind.DONE.
        "<|respond|>bilibili.com",
        "<|respond|>stop",
        # Skydive-17 Case 2: status prose -> retry emits `stop` -> ActionKind.DONE.
        "<|respond|>launch success",
        "<|respond|>stop",
        # JSON mode Case 3: status prose -> retry emits `{"action": "done"}` -> ActionKind.DONE.
        "<|respond|>launch success",
        '<|respond|>{"action": "done"}',
    ]
    seen_updates: list[dict[str, Any]] = []

    async def _handler(ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                seen_updates.append(msg["session"].get("extra_body") or {})
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = scripted_deltas.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    frame = FrameRecord(1, 1000, 1280, 720, b"bili-jpeg", "d-bili", window_title="Bilibili")
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        skydive_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                persistent_session=True,
                max_parse_retries=1,
            )
        )
        json_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="json",
                persistent_session=True,
                max_parse_retries=1,
            )
        )
        try:
            skydive_note = skydive_planner._parse_retry_note(ProtocolError("bad"))
            assert skydive_note == (
                "Previous output failed Skydive-17 validation (bad). "
                "Output ONLY valid Skydive-17 command line(s) (or `stop` if done)."
            )
            assert "{" not in skydive_note and "}" not in skydive_note

            json_note = json_planner._parse_retry_note(ProtocolError("bad"))
            assert json_note == (
                "Previous output failed schema validation (bad). "
                "Output ONLY one valid mysky.v1 JSON action object."
            )

            r_url = await skydive_planner.plan(
                TurnContext("s-r5-url", 1, 2, "打开 Bilibili", frame)
            )
            assert r_url.action.kind is ActionKind.DONE
            assert r_url.action.reason == "skydive_stop"
            assert (
                "Output ONLY valid Skydive-17 command line(s) (or `stop` if done)."
                in seen_updates[-1]["aura_user_text"]
            )

            r_ok = await skydive_planner.plan(TurnContext("s-r5-ok", 1, 2, "打开 Bilibili", frame))
            assert r_ok.action.kind is ActionKind.DONE
            assert r_ok.action.reason == "skydive_stop"

            r_json = await json_planner.plan(TurnContext("s-r5-json", 1, 2, "打开 Bilibili", frame))
            assert r_json.action.kind is ActionKind.DONE
            assert (
                "Output ONLY one valid mysky.v1 JSON action object."
                in seen_updates[-1]["aura_user_text"]
            )
        finally:
            await skydive_planner.close()
            await json_planner.close()

    assert scripted_deltas == []


@pytest.mark.asyncio
async def test_duplex_parse_retry_default_zero_fails_fast_and_opt_in_retries_once() -> None:
    """Default `max_parse_retries=0` fails fast in 1 turn; opt-in `1` retries once."""
    assert DuplexSettings().max_parse_retries == 0
    assert ModelSettings().max_parse_retries == 1

    scripted_turns: list[str] = [
        # 1) Default max_parse_retries=0: fails fast in 1 WS turn with PlannerError.
        "<|respond|>Sure, clicking now!",
        # 2) Explicit max_parse_retries=1: retries once and succeeds.
        "<|respond|>Sure, clicking now!",
        "<|respond|>move 500,500\nclick",
    ]
    commit_count = 0

    async def _handler(ws: Any) -> None:
        nonlocal commit_count
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                commit_count += 1
                delta = scripted_turns.pop(0)
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    frame = VirtualDesktopRuntime().capture_frame(1)
    async with websockets.serve(_handler, "127.0.0.1", 0) as backend:
        bport = backend.sockets[0].getsockname()[1]
        default_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
            )
        )
        opt_in_planner = RealtimeDuplexPlanner(
            DuplexSettings(
                ws_url=f"ws://127.0.0.1:{bport}/v1/realtime?duplex=1",
                profile="aura_silent",
                action_format="skydive_17",
                max_parse_retries=1,
            )
        )
        try:
            with pytest.raises(PlannerError, match="invalid Skydive-17 action"):
                await default_planner.plan(TurnContext("s-fail-fast", 1, 1, "Click CONFIRM", frame))
            assert commit_count == 1

            r_opt = await opt_in_planner.plan(TurnContext("s-opt-in", 1, 1, "Click CONFIRM", frame))
            assert r_opt.action.kind is ActionKind.CLICK
            assert r_opt.action.target == NormCoord(500, 500)
            assert commit_count == 3
        finally:
            await default_planner.close()
            await opt_in_planner.close()

    assert scripted_turns == []

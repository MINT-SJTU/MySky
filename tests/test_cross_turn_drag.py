"""Unit and end-to-end tests for cross-turn continuous hold-and-drag and auto-release safety."""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import uvicorn

from mysky.client.controller import MySkyController
from mysky.config import AppSettings, DuplexSettings, SafetySettings
from mysky.duplex import VllmDuplexPlanner
from mysky.duplex.v32_stream import (
    ObservationView,
    PendingConfirmView,
    ReconciledReceipt,
    parse_v32_stream_output,
    render_v32_observation,
)
from mysky.gateway.server import SessionState, _record_action_receipt, create_gateway_app
from mysky.protocol import (
    ActionKind,
    DesktopAction,
    HeldPointer,
    NormCoord,
    ProtocolError,
)
from mysky.runtime.base import DispatchAborted, PointerStuck, WindowInfo
from mysky.runtime.desktop import LocalDesktopRuntime
from mysky.runtime.virtual import VirtualDesktopRuntime
from mysky.skydive_dsl import (
    SkydiveVerb,
    desktop_action_to_skydive_program,
    parse_skydive_program,
    parse_skydive_to_desktop_action,
)

_V32_SETTINGS = DuplexSettings(prompt_protocol="v32_stream")


def _sse(content: str, *, stop: int = 248046, rid: str = "req-drag") -> httpx.Response:
    choice = {
        "index": 0,
        "delta": {"content": content},
        "finish_reason": "stop",
        "stop_reason": stop,
    }
    data = json.dumps({"id": rid, "choices": [choice]})
    return httpx.Response(200, content=f"data: {data}\n\ndata: [DONE]\n\n".encode())


def _scripted_vllm_client(
    outputs: list[tuple[str, int]], bodies: list[dict[str, Any]]
) -> httpx.AsyncClient:
    queue = list(outputs)

    def _respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if not queue:
            return _sse("<|respond|>stop", rid=f"req-{len(bodies)}")
        content, stop = queue.pop(0)
        return _sse(content, stop=stop, rid=f"req-{len(bodies)}")

    return httpx.AsyncClient(transport=httpx.MockTransport(_respond))


async def _run_v32_e2e(
    replies: list[tuple[str, int]],
    *,
    runtime: VirtualDesktopRuntime | None = None,
    safety: SafetySettings | None = None,
    confirm_callback: Callable[[DesktopAction, str], bool] | None = None,
    on_step: Callable[[int, DesktopAction, Any], None] | None = None,
    configure_controller: Callable[[MySkyController], None] | None = None,
    goal: str = "Drag the video window to the left",
) -> tuple[Any, VirtualDesktopRuntime, list[dict[str, Any]]]:
    bodies: list[dict[str, Any]] = []
    dev = runtime or VirtualDesktopRuntime()
    cfg = AppSettings(
        duplex=_V32_SETTINGS,
        safety=safety or SafetySettings(mode="autonomous", max_steps=16),
    )
    async with _scripted_vllm_client(replies, bodies) as hc:
        app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl = MySkyController(dev, cfg, confirm_callback=confirm_callback, on_step=on_step)
            if configure_controller is not None:
                configure_controller(ctl)
            summary = await asyncio.wait_for(
                ctl.run_goal(goal, gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                10.0,
            )
            return summary, dev, bodies
        finally:
            server.should_exit = True
            await srv_task


def _prompt_text(body: dict[str, Any]) -> str:
    content = body["messages"][-1]["content"]
    if isinstance(content, list):
        return str(content[-1]["text"])
    return str(content)


def test_dsl_zero_new_verbs_closed_drag_compat_and_open_drag_parsing() -> None:
    assert len(SkydiveVerb) == 17

    # 1. Single-turn closed drag stays 100% compatible.
    closed = parse_skydive_to_desktop_action("move 100,200\ndrag\nmove 600,700\nrelease")
    assert closed == DesktopAction(
        kind=ActionKind.DRAG, target=NormCoord(100, 200), end_target=NormCoord(600, 700)
    )
    assert closed.to_dict() == {"action": "drag", "x": 100, "y": 200, "end_x": 600, "end_y": 700}

    # 2. Cross-turn drag_start forms: move+drag, move+drag+move, bare drag w/ initial_pos, buttons.
    start_hold = parse_skydive_to_desktop_action("move 500,320\ndrag")
    assert start_hold == DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(500, 320))
    assert DesktopAction.from_dict(start_hold.to_dict()) == start_hold

    start_move = parse_skydive_to_desktop_action("move 500,320\ndrag\nmove 450,320")
    assert start_move == DesktopAction(
        kind=ActionKind.DRAG_START,
        target=NormCoord(500, 320),
        end_target=NormCoord(450, 320),
    )
    assert DesktopAction.from_dict(start_move.to_dict()) == start_move

    start_right = parse_skydive_to_desktop_action("move 500,320\ndrag right\nmove +20,-10")
    assert start_right == DesktopAction(
        kind=ActionKind.DRAG_START,
        target=NormCoord(500, 320),
        end_target=NormCoord(520, 310),
        button="right",
    )
    assert DesktopAction.from_dict(start_right.to_dict()) == start_right

    start_bare = parse_skydive_to_desktop_action("drag middle", initial_pos=NormCoord(300, 400))
    assert start_bare == DesktopAction(
        kind=ActionKind.DRAG_START, target=NormCoord(300, 400), button="middle"
    )

    # 3. Release forms: move+release (absolute & relative) and v32 standalone release.
    move_rel = parse_skydive_to_desktop_action("move 200,320\nrelease")
    assert move_rel == DesktopAction(kind=ActionKind.RELEASE, target=NormCoord(200, 320))
    assert DesktopAction.from_dict(move_rel.to_dict()) == move_rel

    rel_move_rel = parse_skydive_to_desktop_action(
        "move -50,+30\nrelease", initial_pos=NormCoord(250, 290)
    )
    assert rel_move_rel == DesktopAction(kind=ActionKind.RELEASE, target=NormCoord(200, 320))

    v32_rel = parse_v32_stream_output("<|respond|>release", mode="active", platform_os="darwin")
    assert v32_rel.desktop_action == DesktopAction(kind=ActionKind.RELEASE)

    # 4. Round-trip back to Skydive DSL lines.
    assert desktop_action_to_skydive_program(start_hold).to_text() == "move 500,320\ndrag"
    assert (
        desktop_action_to_skydive_program(start_move).to_text()
        == "move 500,320\ndrag\nmove 450,320"
    )
    assert desktop_action_to_skydive_program(move_rel).to_text() == "move 200,320\nrelease"
    assert (
        desktop_action_to_skydive_program(DesktopAction(kind=ActionKind.RELEASE)).to_text()
        == "release"
    )

    # 5. Unbalanced keyboard `hold` MUST still be rejected everywhere!
    for bad_hold in (
        "hold cmd\npress c",
        "hold shift\nmove 100,100\ndrag",
        "hold left\nmove 200,200",
    ):
        with pytest.raises(ProtocolError, match="Unbalanced hold/drag"):
            parse_skydive_program(bad_hold, allow_open_drag=True)
        with pytest.raises(ProtocolError, match="Unbalanced hold/drag"):
            parse_skydive_to_desktop_action(bad_hold)
        with pytest.raises(ProtocolError, match="Unbalanced hold/drag"):
            parse_v32_stream_output(f"<|respond|>{bad_hold}", mode="active", platform_os="darwin")

    # Invalid trailing commands after release or mixing release before open drag fail closed.
    for bad_seq in (
        "release\nmove 200,200",
        "release\nmove 100,100\ndrag",
        "move 100,100\ndrag\ndrag",
    ):
        with pytest.raises(ProtocolError):
            parse_skydive_to_desktop_action(bad_seq)


def test_v32_held_pointer_rendering_exact_format_and_zero_diff_when_none() -> None:
    base_obs = ObservationView(
        mode="final",
        step=2,
        foreground_window="Chrome - Video",
        platform_os="macOS",
        goal_chain=("Drag video left",),
        final_speech="往左一点",
        pending_confirmation=PendingConfirmView("c1", "Chrome", "confirm 3000 200,300", "Drop?"),
        recent_command=ReconciledReceipt(2, "drag_move", "ok", "changed", "400,320"),
    )
    rendered_unheld = render_v32_observation(base_obs, include_image_placeholder=False)
    assert "Held pointer:" not in rendered_unheld

    held_obs = ObservationView(
        mode="final",
        step=2,
        foreground_window="Chrome - Video",
        platform_os="macOS",
        goal_chain=("Drag video left",),
        final_speech="往左一点",
        pending_confirmation=PendingConfirmView("c1", "Chrome", "confirm 3000 200,300", "Drop?"),
        recent_command=ReconciledReceipt(2, "drag_move", "ok", "changed", "400,320"),
        held_pointer=HeldPointer(button="left", x=500, y=320),
    )
    rendered_held = render_v32_observation(held_obs, include_image_placeholder=False)
    lines = rendered_held.splitlines()
    speech_idx = lines.index('[User speech]: "往左一点"')
    held_idx = lines.index('Held pointer: {"button":"left","x":500,"y":320}')
    confirm_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Pending confirmation: "))
    assert speech_idx < held_idx < confirm_idx
    assert rendered_held.replace('Held pointer: {"button":"left","x":500,"y":320}\n', "") == (
        rendered_unheld
    )


async def test_e2e_cross_turn_drag_full_lifecycle_and_single_turn_regression() -> None:
    # 1. Full cross-turn lifecycle: drag_start -> drag_move -> relative drag_move -> silent -> sleep -> move+release -> stop
    summary, dev, bodies = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>move 400,320", 248046),
            ("<|respond|>move -80,+20", 248046),
            ("<|silent|>", 248070),
            ("<|respond|>sleep 100", 248046),
            ("<|respond|>move 200,340\nrelease", 248046),
            ("<|respond|>stop", 248046),
        ]
    )
    assert summary.completed is True and summary.reason == "skydive_stop"
    assert dev.held_pointer is None
    assert dev.drag_path == [
        ("drag_start", "left", 500, 320),
        ("drag_move", "left", 400, 320),
        ("drag_move", "left", 320, 340),
        ("drag_move", "left", 200, 340),
        ("release", "left", 200, 340),
    ]

    prompts = [_prompt_text(b) for b in bodies]
    assert "Held pointer:" not in prompts[0]
    assert 'Held pointer: {"button":"left","x":500,"y":320}' in prompts[1]
    assert json.loads(prompts[1].split("Recent command: ")[1])["action"] == "drag_start"

    assert 'Held pointer: {"button":"left","x":400,"y":320}' in prompts[2]
    assert json.loads(prompts[2].split("Recent command: ")[1])["action"] == "drag_move"

    # Relative move -80,+20 resolved from (400, 320) -> (320, 340)
    assert 'Held pointer: {"button":"left","x":320,"y":340}' in prompts[3]
    assert json.loads(prompts[3].split("Recent command: ")[1])["arg"] == "320,340"

    # After <|silent|> and sleep 100, pointer remained held at (320, 340)!
    assert 'Held pointer: {"button":"left","x":320,"y":340}' in prompts[4]
    assert 'Held pointer: {"button":"left","x":320,"y":340}' in prompts[5]

    # After move 200,340 + release, Held pointer is gone and Recent command is "release"
    assert "Held pointer:" not in prompts[6]
    rec6 = json.loads(prompts[6].split("Recent command: ")[1])
    assert rec6["action"] == "release" and rec6["arg"] == "200,340"

    # 2. Start-with-move (`move X1,Y1\ndrag\nmove X2,Y2`), bare `release`, and unheld `release` NOOP
    summary2, dev2, bodies2 = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag\nmove 450,320", 248046),
            ("<|respond|>release", 248046),
            ("<|respond|>release", 248046),  # unheld release: idempotent NOOP
            ("<|respond|>stop", 248046),
        ]
    )
    assert summary2.completed is True
    assert dev2.held_pointer is None
    assert dev2.drag_path == [
        ("drag_start", "left", 500, 320),
        ("drag_move", "left", 450, 320),
        ("release", "left", 450, 320),
    ]
    p2 = [_prompt_text(b) for b in bodies2]
    assert 'Held pointer: {"button":"left","x":450,"y":320}' in p2[1]
    assert json.loads(p2[1].split("Recent command: ")[1])["action"] == "drag_start"
    assert "Held pointer:" not in p2[2]
    assert json.loads(p2[2].split("Recent command: ")[1])["action"] == "release"
    assert "Held pointer:" not in p2[3]

    # 3. Single-turn closed drag zero regression
    summary3, dev3, bodies3 = await _run_v32_e2e(
        [
            ("<|respond|>move 100,100\ndrag\nmove 600,600\nrelease", 248046),
            ("<|respond|>stop", 248046),
        ]
    )
    assert summary3.completed is True
    assert dev3.held_pointer is None
    assert dev3.drag_path == []
    p3 = [_prompt_text(b) for b in bodies3]
    assert "Held pointer:" not in p3[1]
    assert json.loads(p3[1].split("Recent command: ")[1])["action"] == "drag"


async def test_e2e_auto_release_on_stop_hangup_conflicts_confirm_protected_takeover_timeout_cancel_and_error() -> (
    None
):
    # 1. `stop` while held releases pointer cleanly
    res_stop, dev_stop, _ = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>stop", 248046),
        ]
    )
    assert res_stop.completed is True
    assert dev_stop.held_pointer is None
    assert dev_stop.drag_path[-1] == ("release", "left", 500, 320)

    # 2. `hangup` while held releases pointer cleanly
    res_hangup, dev_hangup, _ = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>hangup", 248046),
        ]
    )
    assert res_hangup.completed is False and res_hangup.reason == "skydive_hangup"
    assert dev_hangup.held_pointer is None
    assert dev_hangup.drag_path[-1] == ("release", "left", 500, 320)

    # 3. Conflicting actions (`click`, `text`) auto-release BEFORE executing, and clear gateway Held pointer
    res_conflict, dev_conflict, bodies_conflict = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>move 500,500\nclick", 248046),
            ("<|respond|>move 400,300\ndrag", 248046),
            ("<|respond|>text hello", 248046),
            ("<|respond|>stop", 248046),
        ]
    )
    assert res_conflict.completed is True
    assert dev_conflict.held_pointer is None
    assert dev_conflict.buttons[0].clicked_count == 1
    assert dev_conflict.typed_text == "hello"
    assert dev_conflict.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
        ("drag_start", "left", 400, 300),
        ("release", "left", 400, 300),
    ]
    assert "Held pointer:" not in _prompt_text(bodies_conflict[2])
    assert "Held pointer:" not in _prompt_text(bodies_conflict[4])

    # 4. Protected foreground window mid-drag blocks `move` (drag_move is write-screen!) and auto-releases
    dev_prot = VirtualDesktopRuntime()

    def _switch_to_protected(step: int, _act: DesktopAction, _rec: Any) -> None:
        if step == 1:
            dev_prot.window_title = "1Password - Vault"

    res_prot, _, _ = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>move 300,320", 248046),
        ],
        runtime=dev_prot,
        on_step=_switch_to_protected,
    )
    assert res_prot.completed is False and "protected" in res_prot.reason.lower()
    assert dev_prot.held_pointer is None
    assert dev_prot.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]

    # 5. Human pointer takeover mid-drag blocks and auto-releases
    dev_takeover = VirtualDesktopRuntime()

    def _human_moves_mouse(step: int, _act: DesktopAction, _rec: Any) -> None:
        if step == 1:
            dev_takeover.pointer_px = (50, 50)

    res_takeover, _, _ = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>move 400,320", 248046),
        ],
        runtime=dev_takeover,
        safety=SafetySettings(mode="autonomous", max_steps=10, takeover_mouse_threshold_px=40),
        on_step=_human_moves_mouse,
    )
    assert res_takeover.completed is False and "takeover" in res_takeover.reason.lower()
    assert dev_takeover.held_pointer is None
    assert dev_takeover.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]

    # 6. Pending confirmation card: (a) `confirm` while held releases immediately; (b) denied confirm on `drag_start` / held `move` releases & never bypasses!
    res_conf1, dev_conf1, bodies_conf1 = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>confirm 5000 500,320 : Drop into trash?", 248046),
            ("<|respond|>move 300,320\ndrag", 248046),
        ],
        confirm_callback=lambda _a, _r: False,
    )
    assert res_conf1.completed is False and "denied" in res_conf1.reason.lower()
    assert dev_conf1.held_pointer is None
    assert "Held pointer:" not in _prompt_text(bodies_conf1[2])
    assert "Pending confirmation:" in _prompt_text(bodies_conf1[2])

    # Confirm card active + already held -> `move` promotes to `drag_move`, MUST NOT bypass `_gate_confirm`, and releases before prompt!
    saw_held_at_confirm: list[HeldPointer | None] = []
    dev_conf2 = VirtualDesktopRuntime()

    def _deny_and_record(_a: DesktopAction, _r: str) -> bool:
        saw_held_at_confirm.append(dev_conf2.held_pointer)
        return False

    res_conf2, _, _ = await _run_v32_e2e(
        [
            ("<|respond|>confirm 5000 500,320 : Confirm drag?", 248046),
            ("<|respond|>move 500,320\ndrag", 248046),
        ],
        runtime=dev_conf2,
        confirm_callback=_deny_and_record,
    )
    assert res_conf2.completed is False and "denied" in res_conf2.reason.lower()
    assert saw_held_at_confirm == [None]
    assert dev_conf2.held_pointer is None

    # 7. Hard safety max hold timeout auto-releases AND clears gateway Held pointer on next turn!
    res_timeout, dev_timeout, bodies_timeout = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>sleep 250", 248046),
            ("<|respond|>stop", 248046),
        ],
        configure_controller=lambda ctl: setattr(ctl, "_MAX_HELD_POINTER_S", 0.06),
    )
    assert res_timeout.completed is True
    assert dev_timeout.held_pointer is None
    assert dev_timeout.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]
    assert "Held pointer:" not in _prompt_text(bodies_timeout[2])

    # 8. `ctl.cancel()` while held auto-releases cleanly
    dev_cancel = VirtualDesktopRuntime()
    ctl_ref: list[MySkyController] = []

    def _cancel_after_step1(step: int, _act: DesktopAction, _rec: Any) -> None:
        if step == 1 and ctl_ref:
            ctl_ref[0].cancel()

    res_cancel, _, _ = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>move 400,320", 248046),
        ],
        runtime=dev_cancel,
        on_step=_cancel_after_step1,
        configure_controller=ctl_ref.append,
    )
    assert res_cancel.completed is False and res_cancel.reason == "cancelled"
    assert dev_cancel.held_pointer is None
    assert dev_cancel.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]

    # 9. Unhandled exception mid-run still releases in `finally:`!
    class _CrashAfterDragRuntime(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self._captures = 0

        def capture_image(self) -> Any:
            self._captures += 1
            if self._captures >= 2 and self.held_pointer is not None:
                raise RuntimeError("injected capture crash")
            return super().capture_image()

    dev_crash = _CrashAfterDragRuntime()
    with pytest.raises(RuntimeError, match="injected capture crash"):
        await _run_v32_e2e(
            [
                ("<|respond|>move 500,320\ndrag", 248046),
                ("<|respond|>move 400,320", 248046),
            ],
            runtime=dev_crash,
        )
    assert dev_crash.held_pointer is None
    assert dev_crash.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]

    # 10. Held `move` while a pending confirmation card is active MUST NOT bypass `_gate_confirm`,
    # and MUST release the held pointer before prompting/denying.
    dev_conf_held = VirtualDesktopRuntime()
    dev_conf_held.dispatch(
        DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(500, 320)), "pre-hold"
    )
    assert dev_conf_held.held_pointer == HeldPointer("left", 500, 320)
    held_at_cb: list[HeldPointer | None] = []
    cfg_conf = AppSettings(
        duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=6)
    )

    def _cb_held(_a: DesktopAction, _r: str) -> bool:
        held_at_cb.append(dev_conf_held.held_pointer)
        return False

    ctl_conf = MySkyController(dev_conf_held, cfg_conf, confirm_callback=_cb_held)
    sent_ws: list[dict[str, Any]] = []

    class _FakeWs:
        async def send(self, raw: str) -> None:
            sent_ws.append(json.loads(raw))

    from mysky.client.controller import _GoalLoopState, _RunToken

    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctl_conf.guard, monitor=ctl_conf.monitor)
    st = _GoalLoopState(goal="drag", token=tok, guard=ctl_conf.guard, platform_os="darwin")
    eff_act = ctl_conf._resolve_effective_action(
        DesktopAction(kind=ActionKind.MOVE, target=NormCoord(300, 320))
    )
    assert eff_act.kind is ActionKind.DRAG_MOVE
    gate_status, gate_sum = await ctl_conf._gate_confirm(
        _FakeWs(),
        st,
        step=2,
        action_id="a-conf-move",
        action=eff_act,
        confirm=("card-0001", "Drop file?"),
    )
    assert gate_status == "rejected" and gate_sum is not None
    assert held_at_cb == [None]
    assert dev_conf_held.held_pointer is None
    assert sent_ws and sent_ws[-1]["held_pointer"] is None

    # 11. `inspect` in Mode: final while held keeps pointer held (does NOT drop drag),
    # and abrupt WS disconnect while held auto-releases in `finally:`.
    dev_ws = VirtualDesktopRuntime()
    started_ws = asyncio.Event()
    inspected_ws = asyncio.Event()
    drop_ws_now = asyncio.Event()

    async def _ws_drop_handler(req: httpx.Request) -> httpx.Response:
        txt = _prompt_text(json.loads(req.content))
        if "Mode: final" in txt and "背景聊天" in txt:
            return _sse("<|respond|>inspect", rid="r-insp")
        if "Held pointer:" in txt:
            await drop_ws_now.wait()
            return _sse("<|respond|>stop", rid="r-after")
        return _sse("<|respond|>move 500,320\ndrag", rid="r-start")

    def _on_step_ws(step: int, act: DesktopAction, _rec: Any) -> None:
        if step == 1 and act.kind is ActionKind.DRAG_START:
            started_ws.set()
        if act.kind is ActionKind.NOOP and act.reason == "skydive_inspect":
            inspected_ws.set()

    async with httpx.AsyncClient(transport=httpx.MockTransport(_ws_drop_handler)) as hc:
        app = create_gateway_app(cfg_conf, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_ws = MySkyController(dev_ws, cfg_conf, on_step=_on_step_ws)
            run_task = asyncio.create_task(
                ctl_ws.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(started_ws.wait(), 3.0)
            assert ctl_ws.steer_goal("背景聊天")
            await asyncio.wait_for(inspected_ws.wait(), 3.0)
            # `inspect` preserved held_pointer!
            assert dev_ws.held_pointer == HeldPointer("left", 500, 320)
            # Force abrupt server shutdown / WS disconnect while held -> `finally:` releases!
            server.should_exit = True
            drop_ws_now.set()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(run_task, 5.0)
        finally:
            server.should_exit = True
            with contextlib.suppress(Exception):
                await srv_task
    assert dev_ws.held_pointer is None
    assert dev_ws.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]


async def test_e2e_live_speech_drag_move_release_and_barge_in_timeout_auto_release() -> None:
    # 1. Live speech during drag: user speaks "往左一点" -> speculative drag_move, then "松手" -> release!
    dev = VirtualDesktopRuntime()
    cfg = AppSettings(duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=10))
    bodies: list[dict[str, Any]] = []
    started = asyncio.Event()
    moved_live = asyncio.Event()
    released_live = asyncio.Event()

    def _on_step(step: int, act: DesktopAction, _rec: Any) -> None:
        if step == 1 and act.kind is ActionKind.DRAG_START:
            started.set()
        elif act.kind is ActionKind.DRAG_MOVE:
            moved_live.set()
        elif act.kind is ActionKind.RELEASE:
            released_live.set()

    async def _handler(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        bodies.append(b)
        txt = _prompt_text(b)
        if "Mode: live" in txt and '[Live speech stream (speaking...)]: "好了松手"' in txt:
            return _sse("<|respond|>release", rid=f"r-{len(bodies)}")
        if "Mode: live" in txt and '[Live speech stream (speaking...)]: "往左一点"' in txt:
            return _sse("<|respond|>move 300,320", rid=f"r-{len(bodies)}")
        if len(bodies) == 1:
            return _sse("<|respond|>move 500,320\ndrag", rid=f"r-{len(bodies)}")
        return _sse("<|respond|>stop", rid=f"r-{len(bodies)}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
        app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl = MySkyController(dev, cfg, on_step=_on_step)
            run_task = asyncio.create_task(
                ctl.run_goal("Drag video left", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(started.wait(), 3.0)
            assert ctl.barge_in()
            assert ctl.partial_steer("往左一点", utterance_id="u-live")
            await asyncio.wait_for(moved_live.wait(), 3.0)
            assert dev.held_pointer == HeldPointer("left", 300, 320)
            assert ctl.partial_steer("好了松手", utterance_id="u-live-2")
            await asyncio.wait_for(released_live.wait(), 3.0)
            assert dev.held_pointer is None
            assert ctl.steer_goal("好了松手")
            summary = await asyncio.wait_for(run_task, 5.0)
        finally:
            if not run_task.done():
                ctl.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(run_task, 2.0)
            server.should_exit = True
            await srv_task

    assert summary.completed is True
    assert dev.held_pointer is None
    assert dev.drag_path == [
        ("drag_start", "left", 500, 320),
        ("drag_move", "left", 300, 320),
        ("release", "left", 300, 320),
    ]
    live_prompts = [_prompt_text(b) for b in bodies if "Mode: live" in _prompt_text(b)]
    assert 'Held pointer: {"button":"left","x":500,"y":320}' in live_prompts[0]
    assert 'Held pointer: {"button":"left","x":300,"y":320}' in live_prompts[1]

    # 2. Barge-in idle timeout while held auto-releases and clears gateway Held pointer
    dev_bi = VirtualDesktopRuntime()
    bodies_bi: list[dict[str, Any]] = []
    started_bi = asyncio.Event()
    ctl_bi_ref: list[MySkyController] = []

    def _barge_after_drag(step: int, act: DesktopAction, _rec: Any) -> None:
        if step == 1 and act.kind is ActionKind.DRAG_START:
            started_bi.set()
            if ctl_bi_ref:
                ctl_bi_ref[0].barge_in()

    async with _scripted_vllm_client(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>stop", 248046),
        ],
        bodies_bi,
    ) as hc:
        app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_bi = MySkyController(dev_bi, cfg, on_step=_barge_after_drag)
            ctl_bi._BARGE_IN_AUTO_RESUME_S = 0.08
            ctl_bi_ref.append(ctl_bi)
            summary_bi = await asyncio.wait_for(
                ctl_bi.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session"), 5.0
            )
        finally:
            server.should_exit = True
            await srv_task

    assert summary_bi.completed is True
    assert dev_bi.held_pointer is None
    assert dev_bi.drag_path == [
        ("drag_start", "left", 500, 320),
        ("release", "left", 500, 320),
    ]
    assert "Held pointer:" not in _prompt_text(bodies_bi[1])


@pytest.mark.parametrize(
    ("button", "down_ev", "drag_ev", "up_ev", "cg_btn"),
    [
        ("left", "left_down", "left_drag", "left_up", 0),
        ("right", "right_down", "right_drag", "right_up", 1),
        ("middle", "other_down", "other_drag", "other_up", 2),
    ],
)
def test_macos_quartz_cross_turn_drag_dispatch_and_auto_release(
    button: Any, down_ev: str, drag_ev: str, up_ev: str, cg_btn: int
) -> None:
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []

    quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: [
            {
                "kCGWindowNumber": 1,
                "kCGWindowOwnerPID": 1,
                "kCGWindowOwnerName": "Safari",
                "kCGWindowName": "Safari",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 1001, "Height": 1001},
            }
        ],
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        kCGEventRightMouseDown="right_down",
        kCGEventRightMouseDragged="right_drag",
        kCGEventRightMouseUp="right_up",
        kCGEventOtherMouseDown="other_down",
        kCGEventOtherMouseDragged="other_drag",
        kCGEventOtherMouseUp="other_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (warps.append(pt), 0)[1],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    rt = LocalDesktopRuntime(independent_cursor=False)
    rt.system = "darwin"
    rt.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]
    rt.foreground_window = lambda: WindowInfo(
        title="Safari", app_name="Safari", window_id="cgwin:1:1"
    )  # type: ignore[method-assign]

    with (
        patch.dict(sys.modules, {"Quartz": quartz}),
        patch(
            "mysky.runtime.desktop._macos_app_info_for_pid",
            lambda _p: ("Safari", "com.apple.Safari"),
        ),
    ):
        # Unheld release is a zero-event idempotent NOOP.
        r_noop = rt.dispatch(DesktopAction(kind=ActionKind.RELEASE), "m0")
        assert r_noop.ok and r_noop.detail == "release noop" and posted == []

        # drag_start holds button down (no Up event!)
        r_start = rt.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG_START,
                target=NormCoord(100, 200),
                button=None if button == "left" else button,
            ),
            "m1",
        )
        assert r_start.ok and rt.held_pointer == HeldPointer(button, 100, 200)
        assert (down_ev, (100.0, 200.0), cg_btn) in posted
        assert all(ev[0] != up_ev for ev in posted)

        # drag_move emits OS-native *MouseDragged events without Down/Up
        posted.clear()
        r_move = rt.dispatch(DesktopAction(kind=ActionKind.MOVE, target=NormCoord(300, 250)), "m2")
        assert r_move.ok and rt.held_pointer == HeldPointer(button, 300, 250)
        assert any(ev == (drag_ev, (300.0, 250.0), cg_btn) for ev in posted)
        assert all(ev[0] not in {down_ev, up_ev} for ev in posted)

        # release with destination drags then emits Up and clears held_pointer
        posted.clear()
        r_rel = rt.dispatch(
            DesktopAction(kind=ActionKind.RELEASE, target=NormCoord(400, 250)), "m3"
        )
        assert r_rel.ok and rt.held_pointer is None
        assert any(ev[0] == drag_ev for ev in posted)
        assert posted[-1] == (up_ev, (400.0, 250.0), cg_btn)

        # Conflicting click auto-releases held button BEFORE clicking, and release_held_pointer is idempotent
        posted.clear()
        rt.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG_START,
                target=NormCoord(100, 100),
                end_target=NormCoord(150, 100),
                button=None if button == "left" else button,
            ),
            "m4",
        )
        assert rt.held_pointer == HeldPointer(button, 150, 100)
        assert rt.release_held_pointer() is True
        assert rt.held_pointer is None
        assert posted[-1] == (up_ev, (150.0, 100.0), cg_btn)
        before_len = len(posted)
        assert rt.release_held_pointer() is False
        assert len(posted) == before_len


def test_windows_win32_cross_turn_drag_dispatch_and_independent_cursor_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_move_cursor",
        lambda x, y: events.append(("move", (x, y))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_button",
        lambda btn, *, down: events.append(("btn", (btn, down))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_click",
        lambda btn: events.append(("click", btn)),
    )

    rt = LocalDesktopRuntime(independent_cursor=False)
    rt.system = "windows"
    rt.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]

    r_start = rt.dispatch(
        DesktopAction(
            kind=ActionKind.DRAG_START,
            target=NormCoord(100, 200),
            end_target=NormCoord(200, 200),
            button="right",
        ),
        "w1",
    )
    assert r_start.ok and rt.held_pointer == HeldPointer("right", 200, 200)
    assert ("btn", ("right", True)) in events
    assert ("btn", ("right", False)) not in events
    assert events[-1] == ("move", (200, 200))

    events.clear()
    r_move = rt.dispatch(DesktopAction(kind=ActionKind.DRAG_MOVE, target=NormCoord(350, 220)), "w2")
    assert r_move.ok and rt.held_pointer == HeldPointer("right", 350, 220)
    assert all(e[0] == "move" for e in events) and events[-1] == ("move", (350, 220))

    events.clear()
    r_click = rt.dispatch(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "w3")
    assert r_click.ok and rt.held_pointer is None
    assert events[0] == ("btn", ("right", False))
    assert ("click", "left") in events

    # Explicit release_held_pointer is idempotent
    events.clear()
    rt.dispatch(DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(120, 120)), "w4")
    assert rt.release_held_pointer() is True
    assert rt.release_held_pointer() is False
    assert events[-1] == ("btn", ("left", False))

    # Independent cursor mode fails closed without touching Win32 pointer
    events.clear()
    rt_ind = LocalDesktopRuntime(independent_cursor=True)
    rt_ind.system = "windows"
    rt_ind.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]
    r_blk = rt_ind.dispatch(
        DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(100, 100)), "w5"
    )
    assert r_blk.ok is False and r_blk.blocked is True and events == []


def test_linux_x11_cross_turn_drag_dispatch_and_error_auto_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    fail_on_move_to: set[str] = set()

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        calls.append(list(cmd))
        if len(cmd) >= 4 and cmd[:2] == ["xdotool", "mousemove"] and cmd[-2] in fail_on_move_to:
            raise RuntimeError("x11 drag boom")
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _fake_run)

    rt = LocalDesktopRuntime(independent_cursor=False)
    rt.system = "linux"
    rt.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]
    rt.pointer_position = lambda: (0, 0)  # type: ignore[method-assign]

    r_start = rt.dispatch(
        DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(100, 200), button="middle"),
        "x1",
    )
    assert r_start.ok and rt.held_pointer == HeldPointer("middle", 100, 200)
    assert ["xdotool", "mousedown", "2"] in calls
    assert not any(c[:2] == ["xdotool", "mouseup"] for c in calls)

    calls.clear()
    r_move = rt.dispatch(DesktopAction(kind=ActionKind.MOVE, target=NormCoord(250, 300)), "x2")
    assert r_move.ok and rt.held_pointer == HeldPointer("middle", 250, 300)
    assert calls == [["xdotool", "mousemove", "--sync", "250", "300"]]

    calls.clear()
    r_rel = rt.dispatch(DesktopAction(kind=ActionKind.RELEASE, target=NormCoord(300, 300)), "x3")
    assert r_rel.ok and rt.held_pointer is None
    assert calls == [
        ["xdotool", "mousemove", "--sync", "300", "300"],
        ["xdotool", "mouseup", "2"],
    ]

    # Mid-drag error immediately releases mouseup!
    calls.clear()
    fail_on_move_to.add("600")
    r_err = rt.dispatch(
        DesktopAction(
            kind=ActionKind.DRAG_START,
            target=NormCoord(100, 100),
            end_target=NormCoord(600, 100),
        ),
        "x4",
    )
    assert r_err.ok is False and rt.held_pointer is None
    assert calls[-1] == ["xdotool", "mouseup", "1"]
    with contextlib.suppress(Exception):
        assert rt.release_held_pointer() is False


def test_pointer_lease_retry_stuck_recovery_late_down_timeout_and_inflight_cancel_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    import threading
    import time

    # 1. Transient failure auto-retries; persistent failure marks stuck & blocks MOVE/CLICK until recovery.
    rt = LocalDesktopRuntime(independent_cursor=False)
    rt.system = "linux"
    rt.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]
    rt.pointer_position = lambda: (100, 100)  # type: ignore[method-assign]
    rt._pointer_lease._retry_delay_s = 0.0

    up_fail_budget = [1]
    down_state = [False]
    ops: list[str] = []

    def _fake_x11(cmd: list[str], **kw: Any) -> Any:
        op = cmd[1]
        ops.append(op)
        if op == "mousedown":
            down_state[0] = True
            return SimpleNamespace(returncode=0)
        if op == "mouseup":
            if up_fail_budget[0] > 0:
                up_fail_budget[0] -= 1
                if kw.get("check"):
                    raise subprocess.CalledProcessError(1, cmd)
                return SimpleNamespace(returncode=1)
            down_state[0] = False
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _fake_x11)
    assert rt.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "s1").ok
    assert rt.release_held_pointer() is True
    assert rt.held_pointer is None and down_state[0] is False
    assert ops == ["mousedown", "mouseup", "mouseup"]

    # Persistent failure (all 3 retries fail) -> keeps held_pointer, sets stuck, blocks MOVE, recovers later!
    ops.clear()
    up_fail_budget[0] = 10
    assert rt.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "s2").ok
    with pytest.raises(PointerStuck):
        rt.release_held_pointer()
    assert rt.held_pointer == HeldPointer("left", 100, 100)
    assert rt._pointer_lease.stuck is True and down_state[0] is True
    r_blk = rt.dispatch(DesktopAction(ActionKind.MOVE, target=NormCoord(300, 300)), "s3")
    assert r_blk.ok is False and r_blk.detail == "pointer_release_failed"
    assert "mousemove" not in ops
    # OS recovers -> next release_held_pointer retries and clears stuck state cleanly.
    up_fail_budget[0] = 0
    assert rt.release_held_pointer() is True
    assert rt.held_pointer is None and rt._pointer_lease.stuck is False and down_state[0] is False

    # 2. Ambiguous `mousedown` timeout rolls back with verified `mouseup`.
    def _timeout_down(cmd: list[str], **_kw: Any) -> Any:
        if cmd[1] == "mousedown":
            down_state[0] = True
            raise subprocess.TimeoutExpired(cmd, 5)
        if cmd[1] == "mouseup":
            down_state[0] = False
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("mysky.runtime.desktop.subprocess.run", _timeout_down)
    r_to = rt.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "s4")
    assert r_to.ok is False and rt.held_pointer is None and down_state[0] is False

    # 3. Slow in-flight `os_down` + concurrent `release_held_pointer()` bumps `gen` and self-releases on return.
    started_down = threading.Event()
    unblock_down = threading.Event()
    race_events: list[str] = []

    def _slow_btn(_btn: Any, _pt: tuple[int, int], *, down: bool, check: bool = True) -> None:
        _ = check
        if down:
            race_events.append("down")
            started_down.set()
            unblock_down.wait(2.0)
        else:
            race_events.append("up")

    rt._os_mouse_button = _slow_btn  # type: ignore[method-assign]
    rt._os_move_for_drag_start = lambda _pt: None  # type: ignore[method-assign]
    result_box: list[Any] = []
    worker = threading.Thread(
        target=lambda: result_box.append(
            rt.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "s5")
        )
    )
    worker.start()
    assert started_down.wait(2.0)
    assert rt.release_held_pointer() is False  # bumps gen while os_down is still in flight
    unblock_down.set()
    worker.join(2.0)
    assert race_events == ["down", "up"]
    assert rt.held_pointer is None
    assert result_box and result_box[0].ok is False

    # 4. macOS RELEASE cancelled mid-interpolation posts LeftMouseUp at last dragged pixel (not start!).
    posted: list[tuple[str, tuple[float, float], int]] = []
    quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: [
            {
                "kCGWindowNumber": 1,
                "kCGWindowOwnerPID": 1,
                "kCGWindowOwnerName": "Safari",
                "kCGWindowName": "Safari",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 1001, "Height": 1001},
            }
        ],
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda _pt: 0,
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )
    rt_mac = LocalDesktopRuntime(independent_cursor=False)
    rt_mac.system = "darwin"
    rt_mac.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]

    def _cancel_step3() -> bool:
        return sum(1 for ev in posted if ev[0] == "left_drag") >= 2

    with (
        patch.dict(sys.modules, {"Quartz": quartz}),
        patch(
            "mysky.runtime.desktop._macos_app_info_for_pid",
            lambda _p: ("Safari", "com.apple.Safari"),
        ),
    ):
        rt_mac.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "mc1")
        posted.clear()
        with (
            rt_mac.pin_action_prep({"_is_cancelled": _cancel_step3}),
            pytest.raises(DispatchAborted) as exc_info,
        ):
            rt_mac.dispatch(DesktopAction(ActionKind.RELEASE, target=NormCoord(500, 100)), "mc2")
    assert exc_info.value.kind == "cancelled"
    assert rt_mac.held_pointer is None
    last_drag = [ev[1] for ev in posted if ev[0] == "left_drag"][-1]
    last_up = [ev[1] for ev in posted if ev[0] == "left_up"][-1]
    assert last_up == last_drag and last_up != (100.0, 100.0)

    # 5. Independent daemon Timer watchdog releases automatically without controller polling.
    dev_wd = VirtualDesktopRuntime()
    dev_wd.set_max_hold_s(0.05)
    dev_wd.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(400, 300)), "wd1")
    assert dev_wd.held_pointer == HeldPointer("left", 400, 300)
    time.sleep(0.15)
    assert dev_wd.held_pointer is None
    assert dev_wd.drag_path[-1] == ("release", "left", 400, 300)


async def test_rev2_stuck_stop_confirm_approve_live_blocked_and_early_barge_in_wake() -> None:
    from mysky.client.controller import _GoalLoopState

    # 1. Persistent PointerStuck on `stop` MUST return completed=False, reason="pointer_release_failed".
    class _StuckUpRuntime(VirtualDesktopRuntime):
        def __post_init__(self) -> None:
            super().__post_init__()
            self._pointer_lease._retry_delay_s = 0.0

        def _virtual_mouse_up(self, button: Any, px: tuple[int, int]) -> None:
            raise OSError("persistent mouse-up hardware fault")

    dev_stuck = _StuckUpRuntime()
    res_stuck, _, _ = await _run_v32_e2e(
        [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>stop", 248046),
        ],
        runtime=dev_stuck,
    )
    assert res_stuck.completed is False and res_stuck.reason == "pointer_release_failed"
    assert dev_stuck.held_pointer == HeldPointer("left", 500, 320)

    # 2. Approved confirm on held DRAG_MOVE returns `hold_released_for_confirm` & clears gateway card.
    dev_b = VirtualDesktopRuntime()
    dev_b.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(500, 320)), "pre-b")
    cfg_b = AppSettings(duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=5))
    ctl_b = MySkyController(dev_b, cfg_b, confirm_callback=lambda _a, _r: True)
    tok_b = ctl_b._start_run_token(asyncio.get_running_loop())
    assert tok_b.guard is not None
    st_b = _GoalLoopState(goal="drop", token=tok_b, guard=tok_b.guard, platform_os="darwin")
    eff_b = ctl_b._resolve_effective_action(
        DesktopAction(ActionKind.MOVE, target=NormCoord(700, 320))
    )

    class _NoopWs:
        async def send(self, _raw: str) -> None:
            return

    disp_b = await ctl_b._evaluate_and_dispatch_action(
        _NoopWs(), st_b, 2, dev_b.capture_frame(2), "act-b", eff_b, ("card-0001", "Drop file?")
    )
    assert disp_b.receipt is not None
    assert disp_b.receipt.ok is False and disp_b.receipt.detail == "hold_released_for_confirm"
    assert disp_b.approved_card_id == "card-0001"
    gw_sess = SessionState("s-confirm-clear")
    gw_sess.v32_pending_confirm = PendingConfirmView(
        "card-0001",
        "Editor",
        "confirm 60000 700,320 : Drop?",
        "Drop?",
        expires_at_ms=9_999_999_999_999,
    )
    _record_action_receipt(
        gw_sess,
        {
            "action_id": "act-b",
            **disp_b.receipt.to_dict(),
            "action": {"kind": "drag_move", "x": 700, "y": 320},
            "card_id": "card-0001",
            "approved": True,
            "held_pointer": None,
        },
        v32=True,
    )
    assert gw_sess.v32_pending_confirm is None

    # 3. Mode: live speculative BLOCKED inside `_safe_dispatch_sync` (human takeover) releases & yields!
    class _LiveTakeoverRaceRuntime(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.armed = False
            self.in_dispatch = False

        def resolve_action_bounds(self, action: DesktopAction) -> tuple[int, int, int, int] | None:
            if self.armed and action.kind is ActionKind.DRAG_MOVE:
                self.in_dispatch = True
            return super().resolve_action_bounds(action)

        def pointer_position(self) -> tuple[int, int]:
            if self.in_dispatch:
                return (5, 5)
            return super().pointer_position()

    dev_race = _LiveTakeoverRaceRuntime()
    cfg_race = AppSettings(
        duplex=_V32_SETTINGS,
        safety=SafetySettings(mode="autonomous", max_steps=6, takeover_mouse_threshold_px=40),
    )
    started_race = asyncio.Event()
    held_at_trace: list[HeldPointer | None] = []

    def _on_step_race(step: int, act: DesktopAction, _rec: Any) -> None:
        if step == 1 and act.kind is ActionKind.DRAG_START:
            started_race.set()

    def _on_trace_race(ev: dict[str, Any]) -> None:
        if ev.get("kind") == "step.partial_hold" and ev.get("reason") == "safety_held":
            held_at_trace.append(dev_race.held_pointer)

    async def _race_handler(req: httpx.Request) -> httpx.Response:
        txt = _prompt_text(json.loads(req.content))
        if "Mode: live" in txt:
            return _sse("<|respond|>move 300,320", rid="live-race")
        return _sse("<|respond|>move 500,320\ndrag", rid="start-race")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_race_handler)) as hc:
        app = create_gateway_app(cfg_race, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_race = MySkyController(
                dev_race, cfg_race, on_step=_on_step_race, on_trace=_on_trace_race
            )
            run_task = asyncio.create_task(
                ctl_race.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(started_race.wait(), 3.0)
            assert ctl_race.barge_in() and ctl_race.hold_barge_in()
            dev_race.armed = True
            assert ctl_race.partial_steer("往左拖", utterance_id="u-race")
            summary_race = await asyncio.wait_for(run_task, 4.0)
        finally:
            server.should_exit = True
            await srv_task
    assert summary_race.completed is False and "takeover" in summary_race.reason.lower()
    assert held_at_trace == [None] and dev_race.held_pointer is None

    # 4. `_wait_during_barge_in` early wake before deadline MUST continue instead of returning timeout.
    dev_bi = VirtualDesktopRuntime()
    ctl_bi = MySkyController(dev_bi, AppSettings())
    tok_bi = ctl_bi._start_run_token(asyncio.get_running_loop())
    assert tok_bi.guard is not None
    tok_bi.request_barge_in()
    st_bi = _GoalLoopState(goal="g", token=tok_bi, guard=tok_bi.guard, platform_os="darwin")
    calls_bi = 0

    async def _early_wake(*_a: Any, **_kw: Any) -> tuple[str, int, str | None]:
        nonlocal calls_bi
        calls_bi += 1
        return ("timeout", 0, None) if calls_bi == 1 else ("cancelled", 0, None)

    ctl_bi._dequeue_ws_msg = _early_wake  # type: ignore[method-assign]
    outcome_bi, _ = await ctl_bi._wait_during_barge_in(st_bi, timeout_s=20.0)
    assert outcome_bi == "cancelled" and calls_bi == 2


async def test_rev2_pointer_stuck_watchdog_wakeup_exit_surfacing_and_ui_hub_handoff(
    tmp_path: Any,
) -> None:
    from mysky.ui_server import UiControlHub, UiSettings, UiSettingsStore

    class _BudgetStuckRuntime(VirtualDesktopRuntime):
        def __init__(self, fail_budget: int = 100) -> None:
            super().__init__()
            self._pointer_lease._retry_delay_s = 0.0
            self.fail_budget = fail_budget
            self.up_attempts = 0
            self.sim_down = False
            self.motion_while_down: list[bool] = []

        def _virtual_mouse_down(self, _button: Any, px: tuple[int, int]) -> None:
            self.sim_down = True
            super()._virtual_mouse_down(_button, px)

        def _virtual_mouse_up(self, button: Any, px: tuple[int, int]) -> None:
            self.up_attempts += 1
            if self.up_attempts <= self.fail_budget:
                raise OSError("persistent mouse-up failure")
            self.sim_down = False
            super()._virtual_mouse_up(button, px)

        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            if action.kind is ActionKind.MOVE:
                self.motion_while_down.append(self.sim_down)
            return super().dispatch(action, action_id)

    # 1. Watchdog persistent failure wakes `hold_barge_in` immediately and exits with pointer_release_failed.
    dev_wd = _BudgetStuckRuntime(fail_budget=100)
    started_wd = asyncio.Event()
    cfg_wd = AppSettings(
        duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=6)
    )
    async with _scripted_vllm_client([("<|respond|>move 500,320\ndrag", 248046)], []) as hc:
        app = create_gateway_app(cfg_wd, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_wd = MySkyController(
                dev_wd,
                cfg_wd,
                on_step=lambda i, _a, _r: started_wd.set() if i == 1 else None,
            )
            ctl_wd._MAX_HELD_POINTER_S = 0.08
            run_task = asyncio.create_task(
                ctl_wd.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(started_wd.wait(), 3.0)
            assert ctl_wd.barge_in() and ctl_wd.hold_barge_in()
            # Must self-terminate right after watchdog 3x failure without any external cancel!
            sum_wd = await asyncio.wait_for(run_task, 2.0)
        finally:
            server.should_exit = True
            await srv_task
    assert sum_wd.completed is False and sum_wd.reason == "pointer_release_failed"
    assert dev_wd.pointer_stuck is True and dev_wd.up_attempts == 3 and dev_wd.sim_down is True

    # 2. Protected window / planner error / WS disconnect all surface `pointer_release_failed` + cause.
    dev_prot = _BudgetStuckRuntime(fail_budget=100)
    res_prot, _, _ = await _run_v32_e2e(
        [("<|respond|>move 500,320\ndrag", 248046), ("<|respond|>stop", 248046)],
        runtime=dev_prot,
        on_step=lambda i, _a, _r: (
            setattr(dev_prot, "window_title", "1Password - Vault") if i == 1 else None
        ),
    )
    assert res_prot.completed is False
    assert res_prot.reason.startswith("pointer_release_failed:")
    assert "protected" in res_prot.reason.lower() and dev_prot.pointer_stuck is True

    dev_disc = _BudgetStuckRuntime(fail_budget=100)
    started_disc = asyncio.Event()
    async with _scripted_vllm_client(
        [("<|respond|>move 500,320\ndrag", 248046), ("<|respond|>stop", 248046)], []
    ) as hc:
        app = create_gateway_app(cfg_wd, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_disc = MySkyController(
                dev_disc,
                cfg_wd,
                on_step=lambda i, _a, _r: started_disc.set() if i == 1 else None,
            )
            run_task = asyncio.create_task(
                ctl_disc.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(started_disc.wait(), 3.0)
            assert ctl_disc._active_ws is not None
            await ctl_disc._active_ws.close()
            with pytest.raises(PointerStuck, match="pointer_release_failed:"):
                await asyncio.wait_for(run_task, 3.0)
        finally:
            server.should_exit = True
            await srv_task
    assert dev_disc.pointer_stuck is True and dev_disc.up_attempts == 3

    # 3. UiControlHub cross-task handoff: budget=3 recovers on 4th try before task 2; budget=6 blocks task 2.
    for budget, expect_second_accepted in ((3, True), (6, False)):
        created: list[_BudgetStuckRuntime] = []
        notes: list[tuple[Any, Any]] = []
        replies = [
            ("<|respond|>move 500,320\ndrag", 248046),
            ("<|respond|>stop", 248046),
            ("<|respond|>move 280,260", 248046),
            ("<|respond|>stop", 248046),
        ]
        async with _scripted_vllm_client(replies, []) as hc:
            app = create_gateway_app(cfg_wd, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            srv_task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                url = f"ws://127.0.0.1:{port}/ws/session"
                ui = UiSettings.from_app_settings(cfg_wd).model_copy(update={"gateway_url": url})
                store = UiSettingsStore(tmp_path / f"hub_{budget}", ui)

                def _factory(
                    b: int = budget,
                    out: list[_BudgetStuckRuntime] = created,
                ) -> _BudgetStuckRuntime:
                    rt = _BudgetStuckRuntime(fail_budget=b)
                    out.append(rt)
                    return rt

                hub = UiControlHub(
                    cfg_wd, store, runtime_factory=_factory, auto_update_background=False
                )

                async def _capture_broadcast(
                    msg: dict[str, Any],
                    *_a: Any,
                    out: list[tuple[Any, Any]] = notes,
                    **_kw: Any,
                ) -> None:
                    if msg.get("type") == "notice":
                        out.append((msg.get("kind"), msg.get("text")))

                hub.broadcast = _capture_broadcast  # type: ignore[method-assign]
                try:
                    assert await hub.start_goal("Drag handle") is True
                    assert hub._task is not None
                    await asyncio.wait_for(asyncio.shield(hub._task), 5.0)
                    assert created[0].pointer_stuck is True and created[0].up_attempts == 3
                    assert hub._stuck_pointer_runtime is created[0]

                    accepted2 = await hub.start_goal("Move pointer")
                    if hub._task is not None:
                        await asyncio.wait_for(asyncio.shield(hub._task), 5.0)
                    assert accepted2 is expect_second_accepted
                    if expect_second_accepted:
                        assert len(created) == 2
                        assert created[0].up_attempts == 4 and created[0].sim_down is False
                        assert created[0].pointer_stuck is False
                        assert hub._stuck_pointer_runtime is None
                        assert created[1].motion_while_down == [False]
                    else:
                        assert len(created) == 1
                        assert created[0].up_attempts == 6 and created[0].pointer_stuck is True
                        assert hub._stuck_pointer_runtime is created[0]
                        assert notes[-1] == ("error", "pointer_release_failed")
                finally:
                    await hub.close()
            finally:
                server.should_exit = True
                await srv_task


@pytest.mark.asyncio
async def test_rev2_pointer_stuck_x11_errors_barge_preempt_and_virtual_dispatch() -> None:
    """Neon R2_P1_1 & R2_P2_1: never mask PointerStuck under X11 errors or barge-in preemption."""
    # 1. LocalDesktopRuntime Linux X11 CalledProcessError & TimeoutExpired + persistent mouseup fail
    for err_kind in ("cpe", "timeout"):
        rt = LocalDesktopRuntime(independent_cursor=False)
        rt.system = "linux"
        rt.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]
        rt.pointer_position = lambda: (100, 100)  # type: ignore[method-assign]
        rt._pointer_lease._retry_delay_s = 0.0
        fail_all = [False]

        def _fake_run(
            cmd: list[str],
            *,
            kind: str = err_kind,
            flag: list[bool] = fail_all,
            **_kw: Any,
        ) -> Any:
            if flag[0]:
                if kind == "cpe":
                    raise subprocess.CalledProcessError(1, cmd)
                raise subprocess.TimeoutExpired(cmd, 5)
            return SimpleNamespace(returncode=0, stdout="")

        with patch("mysky.runtime.desktop.subprocess.run", side_effect=_fake_run):
            r1 = rt.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "x1")
            assert r1.ok and rt.held_pointer is not None
            fail_all[0] = True
            r2 = rt.dispatch(DesktopAction(ActionKind.DRAG_MOVE, target=NormCoord(300, 300)), "x2")
            assert r2.ok is False and r2.detail == "pointer_release_failed"
            assert rt.pointer_stuck is True
            fail_all[0] = False
            assert rt.release_held_pointer() is True

    # 2. Concurrent barge-in preemption during RELEASE PointerStuck must halt, not enter barge-in.
    class _PreemptStuckRuntime(VirtualDesktopRuntime):
        def __post_init__(self) -> None:
            super().__post_init__()
            self._pointer_lease._retry_delay_s = 0.0
            self.ctl: MySkyController | None = None

        def _virtual_mouse_up(self, _button: Any, _px: tuple[int, int]) -> None:
            if self.ctl is not None:
                self.ctl.barge_in()
                self.ctl.hold_barge_in()
            raise OSError("persistent mouse-up failure during barge-in")

    dev_pre = _PreemptStuckRuntime()
    cfg_pre = AppSettings(
        duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=6)
    )
    q_pre = ["<|respond|>move 500,320\ndrag", "<|respond|>release", "<|respond|>stop"]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: _sse(q_pre.pop(0) if q_pre else "<|respond|>stop", rid="pre")
        )
    ) as hc:
        app = create_gateway_app(cfg_pre, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_pre = MySkyController(dev_pre, cfg_pre)
            dev_pre.ctl = ctl_pre
            summary_pre = await asyncio.wait_for(
                ctl_pre.run_goal(
                    "Drag release preempt",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                ),
                3.0,
            )
        finally:
            server.should_exit = True
            await srv_task
    assert summary_pre.completed is False and summary_pre.reason == "pointer_release_failed"
    assert dev_pre.pointer_stuck is True

    # 3. VirtualDesktopRuntime.dispatch catches DRAG_START rollback PointerStuck & DRAG_MOVE race.
    class _BothFailVirtual(VirtualDesktopRuntime):
        def __post_init__(self) -> None:
            super().__post_init__()
            self._pointer_lease._retry_delay_s = 0.0

        def _virtual_mouse_down(self, _button: Any, _px: tuple[int, int]) -> None:
            raise OSError("down fail")

        def _virtual_mouse_up(self, _button: Any, _px: tuple[int, int]) -> None:
            raise OSError("up fail")

    dev_bf = _BothFailVirtual()
    r_bf = dev_bf.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "v1")
    assert r_bf.ok is False and r_bf.detail == "pointer_release_failed" and dev_bf.pointer_stuck

    dev_race = VirtualDesktopRuntime()
    dev_race.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(100, 100)), "v2a")
    orig_snap = dev_race._pointer_lease.snapshot

    def _expire_after_snap(*args: Any, **kwargs: Any) -> Any:
        res = orig_snap(*args, **kwargs)
        dev_race._pointer_lease.release_all()
        return res

    dev_race._pointer_lease.snapshot = _expire_after_snap  # type: ignore[method-assign]
    r_race = dev_race.dispatch(
        DesktopAction(ActionKind.DRAG_MOVE, target=NormCoord(200, 200)), "v2b"
    )
    assert r_race.ok is False and r_race.detail == "no_held_pointer"


@pytest.mark.asyncio
async def test_rev3_ui_hub_stop_surfaces_stuck_retries_release_and_blocks_raced_start(
    tmp_path: Any,
) -> None:
    """Astra Rev 3: stop_goal surfaces PointerStuck, retries release, and blocks raced start."""
    import threading

    from mysky.ui_server import UiControlHub, UiSettings, UiSettingsStore

    class _SlowBudgetRuntime(VirtualDesktopRuntime):
        def __init__(
            self,
            fail_budget: int,
            *,
            retry_delay_s: float = 0.0,
            on_up4: threading.Event | None = None,
        ) -> None:
            super().__init__()
            self._pointer_lease._retry_delay_s = retry_delay_s
            self.fail_budget = fail_budget
            self.up_attempts = 0
            self.sim_down = False
            self.on_up4 = on_up4
            self.clicks = 0

        def _virtual_mouse_down(self, _button: Any, px: tuple[int, int]) -> None:
            self.sim_down = True
            super()._virtual_mouse_down(_button, px)

        def _virtual_mouse_up(self, button: Any, px: tuple[int, int]) -> None:
            self.up_attempts += 1
            if self.up_attempts == 4 and self.on_up4 is not None:
                self.on_up4.set()
            if self.up_attempts <= self.fail_budget:
                raise OSError(f"fail #{self.up_attempts}")
            self.sim_down = False
            super()._virtual_mouse_up(button, px)

        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            if action.kind is ActionKind.CLICK:
                self.clicks += 1
            return super().dispatch(action, action_id)

    cfg = AppSettings(duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=6))

    # 1. Active stop_goal cancels held drag -> 3 up fails -> broadcasts pointer_release_failed;
    #    second idle stop_goal triggers attempt #4 and releases the stuck button.
    req1 = [0]
    action_seen = asyncio.Event()

    async def _h_active(_req: httpx.Request) -> httpx.Response:
        req1[0] += 1
        if req1[0] == 1:
            return _sse("<|respond|>move 500,320\ndrag", rid="s1")
        await asyncio.sleep(0.8)
        return _sse("<|respond|>stop", rid="s2")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_h_active)) as hc:
        app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/ws/session"
            ui = UiSettings.from_app_settings(cfg).model_copy(update={"gateway_url": url})
            store = UiSettingsStore(tmp_path / "active", ui)
            created: list[_SlowBudgetRuntime] = []
            notes: list[tuple[Any, Any]] = []

            def _mk_rt1() -> _SlowBudgetRuntime:
                rt = _SlowBudgetRuntime(fail_budget=3)
                created.append(rt)
                return rt

            hub = UiControlHub(cfg, store, runtime_factory=_mk_rt1, auto_update_background=False)

            async def _cap1(msg: dict[str, Any], *_a: Any, **_kw: Any) -> None:
                if msg.get("type") == "notice":
                    notes.append((msg.get("kind"), msg.get("text")))
                    if msg.get("kind") == "action":
                        action_seen.set()

            hub.broadcast = _cap1  # type: ignore[method-assign]
            try:
                assert await hub.start_goal("Drag active") is True
                await asyncio.wait_for(action_seen.wait(), 3.0)
                assert await hub.stop_goal("user") is True
                assert created[0].up_attempts == 3 and created[0].sim_down is True
                assert hub._stuck_pointer_runtime is created[0]
                assert notes[-1] == ("error", "pointer_release_failed")
                assert not any(
                    kind == "info" and "已停止当前操作" in str(text) for kind, text in notes
                )

                # Idle second stop_goal retries release (#4 succeeds!)
                assert await hub.stop_goal("emergency_stop") is True
                assert created[0].up_attempts == 4 and created[0].sim_down is False
                assert hub._stuck_pointer_runtime is None
            finally:
                await hub.close()
        finally:
            server.should_exit = True
            await srv_task

    # 2. stop_goal during start_goal's _clear_stuck_pointer_runtime() must prevent task 2 launch.
    req2 = [0]

    async def _h_pending(_req: httpx.Request) -> httpx.Response:
        req2[0] += 1
        if req2[0] == 1:
            return _sse("<|respond|>move 500,320\ndrag", rid="p1")
        if req2[0] == 2:
            return _sse("<|respond|>stop", rid="p2")
        return _sse("<|respond|>move 280,260\nclick", rid="p3")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_h_pending)) as hc:
        app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/ws/session"
            ui = UiSettings.from_app_settings(cfg).model_copy(update={"gateway_url": url})
            store = UiSettingsStore(tmp_path / "pending", ui)
            up4_ev = threading.Event()
            created2: list[_SlowBudgetRuntime] = []

            def _mk_rt2() -> _SlowBudgetRuntime:
                rt = _SlowBudgetRuntime(fail_budget=5, retry_delay_s=0.05, on_up4=up4_ev)
                created2.append(rt)
                return rt

            hub2 = UiControlHub(cfg, store, runtime_factory=_mk_rt2, auto_update_background=False)
            try:
                assert await hub2.start_goal("Drag 1") is True
                assert hub2._task is not None
                await asyncio.wait_for(asyncio.shield(hub2._task), 5.0)
                assert hub2._stuck_pointer_runtime is created2[0] and created2[0].up_attempts == 3

                start2 = asyncio.create_task(hub2.start_goal("Click 2", client_req_id="hud-2"))
                assert await asyncio.to_thread(up4_ev.wait, 2.0) is True
                await hub2.stop_goal("emergency_stop")
                accepted2 = await asyncio.wait_for(start2, 3.0)
                assert accepted2 is False
                assert hub2.is_active() is False
                assert created2[0].sim_down is False and hub2._stuck_pointer_runtime is None
                assert len(created2) == 1 and req2[0] == 2 and created2[0].clicks == 0
            finally:
                await hub2.close()
        finally:
            server.should_exit = True
            await srv_task


@pytest.mark.asyncio
async def test_stage2_immediate_release_under_ws_close_stall_reject_contract_and_live_steps() -> (
    None
):
    """Rev 2 regression: release before WS send/close stall, exact _reject_action wire contract, and live_release steps."""
    import time

    from mysky.client.controller import _GoalLoopState, _RunToken

    # 1. Cancel under stalled WS close handshake must release pointer immediately (not wait for WS close).
    class _TimedUpRuntime(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self._pointer_lease._retry_delay_s = 0.0
            self.up_mono: list[float] = []

        def _virtual_mouse_up(self, button: Any, px: tuple[int, int]) -> None:
            self.up_mono.append(time.monotonic())
            super()._virtual_mouse_up(button, px)

    dev_cancel = _TimedUpRuntime()
    cfg_cancel = AppSettings(
        duplex=_V32_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=6)
    )
    step2_waiting = asyncio.Event()
    calls_cancel = [0]

    async def _slow_step2(_req: httpx.Request) -> httpx.Response:
        calls_cancel[0] += 1
        if calls_cancel[0] == 1:
            return _sse("<|respond|>move 500,320\ndrag", rid="c1")
        step2_waiting.set()
        await asyncio.sleep(5.0)
        return _sse("<|respond|>stop", rid="c2")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_step2)) as hc:
        app = create_gateway_app(cfg_cancel, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        gw_port = server.servers[0].sockets[0].getsockname()[1]

        pause_down = asyncio.Event()
        resume_down = asyncio.Event()

        async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            rr, ww = await asyncio.open_connection("127.0.0.1", gw_port)

            async def _pipe(
                src: asyncio.StreamReader, dst: asyncio.StreamWriter, downstream: bool
            ) -> None:
                try:
                    while True:
                        data = await src.read(65536)
                        if downstream and pause_down.is_set():
                            await resume_down.wait()
                        if not data:
                            break
                        dst.write(data)
                        await dst.drain()
                except ConnectionError:
                    pass
                finally:
                    dst.close()

            await asyncio.gather(_pipe(reader, ww, False), _pipe(rr, writer, True))

        proxy = await asyncio.start_server(_relay, "127.0.0.1", 0)
        try:
            proxy_port = proxy.sockets[0].getsockname()[1]
            ctl = MySkyController(dev_cancel, cfg_cancel)
            run_task = asyncio.create_task(
                ctl.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{proxy_port}/ws/session")
            )
            await asyncio.wait_for(step2_waiting.wait(), 3.0)
            assert dev_cancel.held_pointer is not None
            pause_down.set()
            t_cancel = time.monotonic()
            ctl.cancel()
            # Must release well before the 0.45s WS close stall lifts!
            await asyncio.sleep(0.25)
            assert dev_cancel.held_pointer is None
            assert len(dev_cancel.up_mono) == 1
            assert (dev_cancel.up_mono[0] - t_cancel) < 0.20
            assert not run_task.done()
            resume_down.set()
            summary = await asyncio.wait_for(run_task, 3.0)
            assert summary.completed is False and summary.reason == "cancelled"
        finally:
            resume_down.set()
            proxy.close()
            await proxy.wait_closed()
            server.should_exit = True
            await srv_task

    # 2. _reject_action releases BEFORE wire receipt and preserves stuck detail across wire/receipt/trace.
    class _FailToggleRuntime(VirtualDesktopRuntime):
        def __init__(self, fail_up: bool) -> None:
            super().__init__()
            self._pointer_lease._retry_delay_s = 0.0
            self.fail_up = fail_up
            self.up_attempts = 0

        def _virtual_mouse_up(self, button: Any, px: tuple[int, int]) -> None:
            self.up_attempts += 1
            if self.fail_up:
                raise OSError("hardware up fault")
            super()._virtual_mouse_up(button, px)

    for fail_up in (False, True):
        rt_rej = _FailToggleRuntime(fail_up=fail_up)
        rt_rej.dispatch(DesktopAction(ActionKind.DRAG_START, target=NormCoord(500, 320)), "r0")
        traces: list[dict[str, Any]] = []
        sent_wire: list[dict[str, Any]] = []

        class _CaptureWs:
            async def send(self, raw: str, sink: list[dict[str, Any]] = sent_wire) -> None:
                sink.append(json.loads(raw))

        ctl_rej = MySkyController(rt_rej, cfg_cancel, on_trace=traces.append)
        tok_rej = _RunToken(
            1, asyncio.get_running_loop(), guard=ctl_rej.guard, monitor=ctl_rej.monitor
        )
        st_rej = _GoalLoopState(
            goal="drag", token=tok_rej, guard=ctl_rej.guard, platform_os="linux"
        )
        rej_sum = await ctl_rej._reject_action(
            _CaptureWs(),
            st_rej,
            step=2,
            action_id="a-rej",
            reason="Human pointer takeover detected; yielding control",
        )
        assert len(sent_wire) == 1
        assert len(rej_sum.receipts) == 1
        assert traces and traces[-1]["kind"] == "step.result"
        if not fail_up:
            assert rt_rej.held_pointer is None and rt_rej.up_attempts == 1
            assert sent_wire[0]["held_pointer"] is None
            assert sent_wire[0]["detail"] == "blocked:human_takeover"
            assert rej_sum.reason == "Human pointer takeover detected; yielding control"
            assert rej_sum.receipts[-1].detail == rej_sum.reason
            assert traces[-1]["detail"] == rej_sum.reason
        else:
            assert rt_rej.pointer_stuck is True and rt_rej.up_attempts == 3
            assert sent_wire[0]["detail"] == "pointer_release_failed"
            assert rej_sum.reason == (
                "pointer_release_failed:Human pointer takeover detected; yielding control"
            )
            assert rej_sum.receipts[-1].detail == rej_sum.reason
            assert traces[-1]["detail"] == rej_sum.reason

    # 3. Speculative live `release` failing 3x must report summary.steps == 1 (matching 1 completed receipt).
    dev_live = _FailToggleRuntime(fail_up=True)
    started_live = asyncio.Event()

    async def _live_rel_handler(req: httpx.Request) -> httpx.Response:
        txt = _prompt_text(json.loads(req.content))
        if "Mode: live" in txt:
            return _sse("<|respond|>release", rid="lr-2")
        return _sse("<|respond|>move 500,320\ndrag", rid="lr-1")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_live_rel_handler)) as hc:
        app = create_gateway_app(cfg_cancel, planner=VllmDuplexPlanner(_V32_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_live = MySkyController(
                dev_live,
                cfg_cancel,
                on_step=lambda i, _a, _r: started_live.set() if i == 1 else None,
            )
            run_live = asyncio.create_task(
                ctl_live.run_goal("Drag", gateway_url=f"ws://127.0.0.1:{port}/ws/session")
            )
            await asyncio.wait_for(started_live.wait(), 3.0)
            assert ctl_live.barge_in()
            assert ctl_live.partial_steer("松手", utterance_id="u-live-stuck")
            sum_live = await asyncio.wait_for(run_live, 4.0)
        finally:
            server.should_exit = True
            await srv_task
    assert sum_live.completed is False and sum_live.reason == "pointer_release_failed"
    assert sum_live.steps == 1 and len(sum_live.receipts) == 1
    assert dev_live.up_attempts == 3 and dev_live.pointer_stuck is True


def test_macos_default_independent_cursor_allows_cross_turn_drag_and_strict_env_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS default independent_cursor=True permits controlled cross-turn drag; strict env blocks."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    posted: list[tuple[str, tuple[float, float], int]] = []
    fail_first_up = [False]

    def _post(_tap: Any, ev: tuple[str, tuple[float, float], int]) -> None:
        if ev[0] == "left_up" and fail_first_up[0]:
            fail_first_up[0] = False
            raise RuntimeError("injected first mouse-up failure")
        posted.append(ev)

    windows = [
        {
            "kCGWindowNumber": 9001,
            "kCGWindowOwnerPID": 777,
            "kCGWindowOwnerName": "MySky",
            "kCGWindowName": "HUD",
            "kCGWindowLayer": 1001,
            "kCGWindowBounds": {"X": 0, "Y": 700, "Width": 250, "Height": 200},
        },
        {
            "kCGWindowNumber": 1001,
            "kCGWindowOwnerPID": 200,
            "kCGWindowOwnerName": "TextEdit",
            "kCGWindowName": "Untitled",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 600, "Height": 1001},
        },
        {
            "kCGWindowNumber": 8001,
            "kCGWindowOwnerPID": 900,
            "kCGWindowOwnerName": "1Password",
            "kCGWindowName": "Vault",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 600, "Y": 0, "Width": 401, "Height": 1001},
        },
    ]
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")
    quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventPost=_post,
        CGWarpMouseCursorPosition=lambda _pt: 0,
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    rt = LocalDesktopRuntime(independent_cursor=True)
    rt.system = "darwin"
    rt.screen_bounds = lambda: (0, 0, 1001, 1001)  # type: ignore[method-assign]
    rt._pointer_lease._retry_delay_s = 0.0

    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(100, 100))
    start_act = DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(100, 200))
    move_act = DesktopAction(kind=ActionKind.DRAG_MOVE, target=NormCoord(300, 250))
    assert rt.uses_independent_cursor(click_act) is True
    assert rt.uses_independent_cursor(start_act) is False
    assert rt.uses_independent_cursor(move_act) is False

    pid_map = {
        200: ("TextEdit", "com.apple.TextEdit"),
        900: ("1Password", "com.1password.1password"),
    }
    with (
        patch.dict(sys.modules, {"Quartz": quartz}),
        patch("mysky.runtime.desktop._macos_app_info_for_pid", lambda p: pid_map.get(p)),
    ):
        r_start = rt.dispatch(start_act, "ind-1")
        assert r_start.ok and rt.held_pointer == HeldPointer("left", 100, 200)
        r_move = rt.dispatch(
            DesktopAction(kind=ActionKind.MOVE, target=NormCoord(300, 250)), "ind-2"
        )
        assert r_move.ok and rt.held_pointer == HeldPointer("left", 300, 250)
        r_rel = rt.dispatch(DesktopAction(kind=ActionKind.RELEASE), "ind-3")
        assert r_rel.ok and rt.held_pointer is None
        assert ("left_down", (100.0, 200.0), 0) in posted
        assert ("left_up", (300.0, 250.0), 0) in posted

        # Protected window / HUD blocking on DRAG, DRAG_START, DRAG_MOVE, and RELEASE(target):
        # zero events enter 1Password or HUD, and any held button releases cleanly at safe cur_px.
        posted.clear()
        r_prot_start = rt.dispatch(
            DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(700, 200)), "ind-prot-start"
        )
        assert r_prot_start.ok is False and r_prot_start.blocked is True
        assert "protected target window" in r_prot_start.detail.lower()
        assert posted == [] and rt.held_pointer is None

        r_hud_drag = rt.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG, target=NormCoord(100, 200), end_target=NormCoord(100, 800)
            ),
            "ind-hud-drag",
        )
        assert r_hud_drag.ok is False and r_hud_drag.blocked is True
        assert "excluded mysky window" in r_hud_drag.detail.lower()
        assert posted == [] and rt.held_pointer is None

        # DRAG_MOVE onto 1Password releases held button in-place on safe TextEdit.
        assert rt.dispatch(start_act, "ind-safe-s1").ok
        posted.clear()
        r_prot_move = rt.dispatch(
            DesktopAction(kind=ActionKind.DRAG_MOVE, target=NormCoord(700, 200)), "ind-prot-move"
        )
        assert r_prot_move.ok is False and r_prot_move.blocked is True
        assert rt.held_pointer is None
        assert posted == [("left_up", (100.0, 200.0), 0)]

        # RELEASE(target=1Password) releases held button at safe cur_px (never moves into vault).
        assert rt.dispatch(start_act, "ind-safe-s2").ok
        posted.clear()
        r_prot_rel = rt.dispatch(
            DesktopAction(kind=ActionKind.RELEASE, target=NormCoord(700, 200)), "ind-prot-rel"
        )
        assert r_prot_rel.ok is False and r_prot_rel.blocked is True
        assert rt.held_pointer is None
        assert posted == [("left_up", (100.0, 200.0), 0)]

        # Single-turn DRAG uses PointerLease retry on transient first mouse-up fault.
        posted.clear()
        fail_first_up[0] = True
        r_retry_drag = rt.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG, target=NormCoord(100, 200), end_target=NormCoord(300, 250)
            ),
            "ind-drag-up-retry",
        )
        assert r_retry_drag.ok is True
        assert rt.held_pointer is None and rt.pointer_stuck is False
        assert posted[-1] == ("left_up", (300.0, 250.0), 0)

        # Opt-in strict env var blocks DRAG_START with zero Quartz calls.
        posted.clear()
        monkeypatch.setenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", "1")
        assert rt.uses_independent_cursor(start_act) is True
        r_blk = rt.dispatch(start_act, "ind-strict")
        assert r_blk.ok is False and r_blk.blocked is True
        assert "drag_start requires moving the macos pointer" in r_blk.detail.lower()
        assert posted == [] and rt.held_pointer is None

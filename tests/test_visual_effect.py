"""Action feedback under desktop capture noise."""

from __future__ import annotations

import asyncio
import base64
import io
import random
from dataclasses import replace

import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image, ImageChops, ImageDraw

from mysky.client.controller import MySkyController
from mysky.config import AppSettings, SafetySettings
from mysky.duplex._prompts import (
    _has_succeeded_mutating_history,
    format_duplex_delta_turn,
    format_duplex_user_turn,
)
from mysky.gateway.server import (
    SessionState,
    _reconcile_action_effect,
    _record_action_receipt,
    _remember_proposal_frame,
    create_gateway_app,
)
from mysky.protocol import ActionKind, DesktopAction, FrameRecord, NormCoord, summarize_action
from mysky.providers import PlannerResult, ScriptedPlanner, TurnContext
from mysky.runtime.base import encode_frame_jpeg
from mysky.runtime.virtual import VirtualDesktopRuntime
from mysky.skydive_dsl import UNCHANGED_ACTION_WARNING
from mysky.visual import FrameVisual, jpeg_fingerprint, visual_fingerprint


def _desktop(second: int = 0, *, scroll: int = 0) -> Image.Image:
    image = Image.new("RGB", (1280, 720), "#eeeeee")
    draw = ImageDraw.Draw(image)
    for y in (0, 688):
        draw.rectangle((0, y, 1279, y + 31), fill="#242424")
        draw.text((1170, y + 7), f"12:34:{second:02}", fill="white")
    for i in range(15):
        y = 100 + i * 32 - scroll
        draw.text((240, y), f"Document {i + 1} - notes for review", fill="#333333")
    draw.rectangle((510, 306, 830, 340), fill="white", outline="gray")
    draw.rectangle((510, 380, 527, 397), outline="black")
    return image


def _variant(case: str) -> Image.Image:
    if case == "clock":
        return _desktop(1)
    if case == "scroll":
        return _desktop(scroll=17)
    image = _desktop()
    draw = ImageDraw.Draw(image)
    if case == "noise":
        noise = Image.frombytes("L", image.size, random.Random(42).randbytes(1280 * 720))
        noise = noise.point(lambda v: v % 13).convert("RGB")
        return ImageChops.add(image, noise, offset=-6)
    if case == "caret":
        draw.line((519, 311, 519, 332), fill="black", width=2)
    if case == "dot":
        draw.ellipse((150, 120, 156, 126), fill="red")
    if case == "pointer":
        draw.polygon([(709, 400), (709, 417), (713, 412), (721, 412)], fill="black")
    if case == "dialog":
        draw.rectangle((420, 204, 780, 430), fill="white", outline="black")
    if case == "menu":
        draw.rectangle((510, 340, 620, 440), fill="#bbbbbb")
    if case == "typing":
        draw.text((519, 311), "Hello world", fill="black")
    if case == "button":
        draw.rectangle((680, 382, 744, 410), fill="#2288ee")
    if case == "checkbox":
        draw.rectangle((511, 381, 526, 396), fill="#1264cd")
        draw.line([(514, 388), (517, 391), (523, 385)], fill="white", width=2)
    if case == "highlight":
        draw.rectangle((245, 127, 393, 149), fill="#beceff")
    return image


def _frame(image: Image.Image, quality: int = 80) -> FrameRecord:
    data, digest = encode_frame_jpeg(image, quality=quality)
    return FrameRecord(1, 0, *image.size, data, digest, "Editor")


@pytest.mark.parametrize("case", ["same", "noise", "clock", "caret", "dot", "pointer", "near"])
def test_noisy_screen_is_unchanged(case: str) -> None:
    before, after = _desktop(), _variant(case)
    if case in {"pointer", "near"}:
        after = _variant("pointer")
        x = 300 if case == "pointer" else 689
        ImageDraw.Draw(before).polygon(
            [(x, 400), (x, 417), (x + 4, 412), (x + 12, 412)], fill="black"
        )
    ref = FrameVisual.from_frame(_frame(before))
    assert ref.changed(_frame(before)) is False
    # Force comparison even if the original pre-encoding digests match.
    for quality in (55, 95):
        frame = replace(_frame(after, quality), digest="different")
        assert ref.changed(frame) is False
    first = FrameVisual("a", fingerprint=visual_fingerprint(before))
    second = FrameVisual("b", fingerprint=visual_fingerprint(after))
    assert first.changed(second) is False


@pytest.mark.parametrize(
    "case", ["menu", "dialog", "scroll", "typing", "button", "checkbox", "highlight"]
)
def test_visible_control_changes(case: str) -> None:
    before, after = _desktop(), _variant(case)
    ref = FrameVisual.from_frame(_frame(before))
    for quality in (55, 95):
        assert ref.changed(_frame(after, quality)) is True
    first = FrameVisual("a", fingerprint=visual_fingerprint(before))
    second = FrameVisual("b", fingerprint=visual_fingerprint(after))
    assert first.changed(second) is True


def test_jpeg_reencoding() -> None:
    first = _frame(_desktop(), 90)
    ref = FrameVisual.from_frame(first)
    with Image.open(io.BytesIO(first.jpeg_bytes)) as decoded:
        assert ref.changed(replace(_frame(decoded, 40), digest="reencoded")) is False


def test_digest_shortcut_and_invalid_jpeg_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame(_desktop())
    data = frame.jpeg_bytes
    pos = data.index(b"\xff\xc0") + 5
    oversize = data[:pos] + b"\x20\x00\x20\x00" + data[pos + 4 :]
    ref = FrameVisual.from_frame(frame)
    for raw in (b"", b"fake", data[:100], data[:-500], oversize):
        assert jpeg_fingerprint(raw) is None
        bad = replace(frame, jpeg_bytes=raw, digest="tick")
        assert ref.changed(bad) is True
        assert FrameVisual.from_frame(bad).changed(frame) is True
        assert FrameVisual.from_frame(bad).changed(bad) is False
    assert ref.changed(replace(frame, digest="")) is None
    monkeypatch.setattr("mysky.protocol.jpeg_fingerprint", lambda _: pytest.fail("decoded JPEG"))
    assert ref.changed(replace(frame)) is False
    assert ref.changed(replace(frame, window_title="Another window")) is True


def test_gateway_stream_stall_recovery_and_steer() -> None:
    turns: list[TurnContext] = []

    class Planner(ScriptedPlanner):
        async def plan(self, ctx: TurnContext) -> PlannerResult:
            turns.append(ctx)
            return await super().plan(ctx)

    click = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(220, 400))
    app = create_gateway_app(AppSettings(), planner=Planner([click]))
    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        assert ws.receive_json()["type"] == "welcome"
        ws.send_json({"type": "goal.set", "goal": "open", "revision": 1})
        assert ws.receive_json()["type"] == "goal.ack"

        def push(seq: int, case: str, *, stream: bool = False) -> None:
            frame = _frame(_variant(case))
            ws.send_json(
                {
                    "type": "frame.push",
                    "trigger": "stream" if stream else "active",
                    "frame_seq": seq,
                    "image_b64": base64.b64encode(frame.jpeg_bytes).decode(),
                    "window_title": frame.window_title,
                    "digest": frame.digest,
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "frame.ack" and not ack.get("dropped")

        def plan() -> str:
            ws.send_json({"type": "turn.request", "revision": 1})
            return ws.receive_json()["action_id"]

        def receipt(aid: str) -> None:
            ws.send_json(
                {
                    "type": "action.receipt",
                    "action_id": aid,
                    "ok": True,
                    "action": summarize_action(click),
                }
            )

        push(1, "same")
        receipt(plan())
        push(2, "noise", stream=True)
        plan()
        assert turns[-1].history[-1]["effect"] == "unknown"
        push(3, "caret")
        plan()
        stalled = turns[-1]
        entry = stalled.history[-1]
        assert entry["screen_changed"] is False and entry["effect"] == "unchanged"
        for history in (entry, {k: v for k, v in entry.items() if k != "screen_changed"}):
            ctx = replace(stalled, history=(history,))
            assert not _has_succeeded_mutating_history(ctx.history)
            for formatter in (format_duplex_user_turn, format_duplex_delta_turn):
                prompt = formatter(ctx, ctx.goal, skydive_17=True)
                assert UNCHANGED_ACTION_WARNING in prompt
                assert "[ok: screen & foreground unchanged]" in prompt
        push(4, "dialog")
        receipt(plan())
        assert turns[-1].history[0]["effect"] == "changed"
        assert "screen_changed" not in turns[-1].history[0]
        assert entry["effect"] == "unchanged"
        stale_id = plan()
        ws.send_json({"type": "goal.steer", "text": "new", "revision": 1})
        assert ws.receive_json()["type"] == "goal.steered"
        receipt(stale_id)
        push(5, "dialog")
        plan()
        assert turns[-1].suppress_unchanged_warning
        assert [item["effect"] for item in turns[-1].history] == ["changed", "unknown", "unknown"]


def test_speculative_receipt_updates_after_delayed_stream_change() -> None:
    session = SessionState("test", partial_utterance_id="utterance")
    frame = _frame(_desktop())
    _remember_proposal_frame(session, "id", frame)
    _record_action_receipt(
        session,
        {
            "action_id": "id",
            "ok": True,
            "speculative": True,
            "utterance_id": "utterance",
            "action": {"kind": "click"},
        },
    )
    _reconcile_action_effect(session, _frame(_variant("noise")), is_stream=True)
    assert session.pending_effect_check is not None
    _reconcile_action_effect(session, frame, is_stream=False)
    assert session.partial_utterance_history[0]["effect"] == "unchanged"
    _reconcile_action_effect(session, _frame(_variant("pointer")), is_stream=True)
    assert session.last_unchanged_effect is not None
    _reconcile_action_effect(session, _frame(_variant("menu")), is_stream=True)
    assert session.last_unchanged_effect is None
    assert session.history == session.partial_utterance_history
    assert session.history[0]["effect"] == "changed"
    assert "screen_changed" not in session.history[0]


def test_unknown_receipts_and_window_switch() -> None:
    session = SessionState("test")
    frame = _frame(_desktop())
    for kind, ok, blocked in (
        ("wait", True, False),
        ("click", False, False),
        ("click", True, True),
    ):
        _remember_proposal_frame(session, "id", frame)
        _record_action_receipt(
            session, {"action_id": "id", "ok": ok, "blocked": blocked, "action": {"kind": kind}}
        )
        _reconcile_action_effect(session, frame, is_stream=False)
        assert session.history[-1]["effect"] == "unknown"
        assert "screen_changed" not in session.history[-1]
    msg = {"action_id": "id", "ok": True, "action": {"kind": "click"}}
    _record_action_receipt(session, msg)
    assert session.pending_effect_check is None and session.history[-1]["effect"] == "unknown"
    _remember_proposal_frame(session, "id", frame)
    _record_action_receipt(session, msg)
    _reconcile_action_effect(session, replace(frame, window_title="Browser"), is_stream=True)
    assert session.history[-1]["effect"] == "changed"
    assert session.pending_effect_check is None


@pytest.mark.parametrize(
    "kind",
    [
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.HOTKEY,
        ActionKind.WAIT,
    ],
)
@pytest.mark.parametrize("progress", [False, True])
async def test_controller_repeat_limit(kind: ActionKind, progress: bool) -> None:
    digests: list[str] = []

    class Desktop(VirtualDesktopRuntime):
        def capture_image(self) -> Image.Image:
            step = len(digests)
            image = _desktop(step)
            draw = ImageDraw.Draw(image)
            draw.rectangle((20, 4, 140, 24), fill=(40 + step,) * 3)
            if progress and step >= 2:
                draw.rectangle((200, 300, 500, 500), fill="gray")
            digests.append(_frame(image).digest)
            return image

    if kind is ActionKind.HOTKEY:
        action = DesktopAction(kind=kind, keys=("ctrl", "t"))
    elif kind is ActionKind.WAIT:
        action = DesktopAction(kind=kind, duration_ms=10)
    else:
        action = DesktopAction(kind=kind, target=NormCoord(200, 200))
    planner = ScriptedPlanner([action] * 3 + [DesktopAction(kind=ActionKind.DONE)])
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", loop_repeat_limit=3))
    app = create_gateway_app(cfg, planner=planner)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        summary = await MySkyController(Desktop(), cfg).run_goal(
            "open document", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert len(set(digests[:3])) == 3
        if progress:
            assert summary.completed and summary.steps == 4
        elif kind is ActionKind.WAIT:
            assert summary.reason == "wait_without_progress" and summary.steps == 3
        else:
            assert summary.reason.startswith("Loop guard triggered") and summary.steps == 3
            assert summary.receipts[-1].blocked
    finally:
        server.should_exit = True
        await task

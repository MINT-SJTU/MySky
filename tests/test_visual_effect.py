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
from PIL import Image, ImageChops, ImageDraw, ImageFont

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
    for raw in (b"", b"fake", b"\xff\xd8", data[:100], data[:-500], oversize):
        assert jpeg_fingerprint(raw) is None
        bad = replace(frame, jpeg_bytes=raw, digest="tick")
        # Decode failure must not blindly report a visual change when only the digest differs.
        assert ref.changed(bad) is None
        assert FrameVisual.from_frame(bad).changed(frame) is None
        assert FrameVisual.from_frame(bad).changed(bad) is False
        assert ref.changed(replace(bad, window_title="Another window")) is True
    assert ref.changed(replace(frame, digest="")) is None
    assert ref.changed(FrameVisual("other", fingerprint=b"short")) is None

    # Gateway reconciliation keeps effect="unknown" on a corrupted frame and reconciles later.
    session = SessionState("bad-jpeg")
    _remember_proposal_frame(session, "act-1", frame)
    _record_action_receipt(session, {"action_id": "act-1", "ok": True, "action": {"kind": "click"}})
    _reconcile_action_effect(
        session, replace(frame, jpeg_bytes=data[:100], digest="corrupt"), is_stream=False
    )
    assert session.history[-1]["effect"] == "unknown"
    assert session.pending_effect_check is not None
    _reconcile_action_effect(session, _frame(_variant("dialog")), is_stream=False)
    assert session.history[-1]["effect"] == "changed"
    assert session.pending_effect_check is None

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


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_cjk_run(
    draw: ImageDraw.ImageDraw, x: int, y: int, *, n_chars: int, size: int, fill: str
) -> None:
    """Render deterministic CJK-density glyphs independent of host font availability."""
    step = size + max(1, size // 8)
    for idx in range(n_chars):
        cx = x + idx * step
        draw.rectangle((cx + 1, y + 1, cx + size - 2, y + size - 2), outline=fill, width=1)
        draw.line((cx + 2, y + size // 3, cx + size - 3, y + size // 3), fill=fill, width=1)
        draw.line((cx + 2, y + 2 * size // 3, cx + size - 3, y + 2 * size // 3), fill=fill, width=1)
        draw.line((cx + size // 2, y + 1, cx + size // 2, y + size - 2), fill=fill, width=1)


@pytest.mark.parametrize(
    ("font_size", "static_screen"),
    [(16, False), (22, False), (30, False), (16, True)],
)
async def test_counter_repeated_clicks_allowed_and_static_blocked(
    font_size: int, static_screen: bool
) -> None:
    """16/22/30px counter clicks (0->1->2->3) pass 3x while static clicks still trip Loop Guard."""
    plus_font = _font(26)
    num_font = _font(font_size)

    class _CounterRuntime(VirtualDesktopRuntime):
        def capture_image(self) -> Image.Image:
            count = self.buttons[0].clicked_count
            img = Image.new("RGB", (1280, 720), "white")
            draw = ImageDraw.Draw(img)
            draw.rectangle((540, 310, 740, 410), fill="#096acd")
            draw.text((640, 360), "+", font=plus_font, fill="white", anchor="mm")
            if not static_screen:
                draw.text((495, 360), str(count), font=num_font, fill="#111111", anchor="mm")
            return img

    click = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
    planner = ScriptedPlanner([click] * 3 + [DesktopAction(kind=ActionKind.DONE, reason="done")])
    cfg = AppSettings(safety=SafetySettings(mode="supervised", loop_repeat_limit=3))
    app = create_gateway_app(cfg, planner=planner)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        runtime = _CounterRuntime()
        summary = await MySkyController(runtime, cfg).run_goal(
            "Click + three times", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        if static_screen:
            assert not summary.completed
            assert runtime.buttons[0].clicked_count == 2
            assert summary.reason.startswith("Loop guard triggered")
            assert summary.receipts[-1].blocked
        else:
            assert summary.completed
            assert runtime.buttons[0].clicked_count == 3
            assert summary.steps == 4
    finally:
        server.should_exit = True
        await task


@pytest.mark.parametrize("size", [16, 18])
@pytest.mark.parametrize("filled", [False, True])
def test_small_checkbox_tick_and_fill_detected_across_pixel_shifts(size: int, filled: bool) -> None:
    """720p 16px and 18px tick-only and filled checkboxes are reliably detected across shifts."""
    base = Image.new("RGB", (1280, 720), "white")
    detected = 0
    for shift in range(10):
        before = base.copy()
        draw_a = ImageDraw.Draw(before)
        x, y = 512 + shift, 360 + shift
        box = (x, y, x + size - 1, y + size - 1)
        draw_a.rectangle(box, outline="#646464", width=1)
        after = before.copy()
        draw_b = ImageDraw.Draw(after)
        if filled:
            draw_b.rectangle(box, fill="#1166DD")
        draw_b.line(
            [(x + 2, y + size // 2), (x + size // 2 - 1, y + size - 4), (x + size - 3, y + 3)],
            width=2,
            fill="white" if filled else "black",
        )
        if FrameVisual.from_frame(_frame(before)).changed(_frame(after)) is True:
            detected += 1
    assert detected == 10


def test_retina_placeholder_short_words_and_18px_checkbox_detected() -> None:
    """2560x1440->1280x720 typing over gray placeholder and 18px checkbox are detected."""
    for font_px_1440 in (16, 18, 24):
        fnt = _font(font_px_1440)
        before_1440 = Image.new("RGB", (2560, 1440), "#f5f5f5")
        d0 = ImageDraw.Draw(before_1440)
        d0.rectangle((0, 0, 2559, 56), fill="#242424")
        d0.rectangle((800, 600, 1500, 660), fill="white", outline="#cccccc", width=2)
        d0.text((816, 616), "Type text here...", font=fnt, fill="#888888")
        before_720 = before_1440.resize((1280, 720), Image.Resampling.LANCZOS)
        ref = FrameVisual.from_frame(_frame(before_720))

        # Short ASCII word ("MySky v32") replacing gray placeholder
        ascii_1440 = Image.new("RGB", (2560, 1440), "#f5f5f5")
        d1 = ImageDraw.Draw(ascii_1440)
        d1.rectangle((0, 0, 2559, 56), fill="#242424")
        d1.rectangle((800, 600, 1500, 660), fill="white", outline="#cccccc", width=2)
        d1.text((816, 616), "MySky v32", font=fnt, fill="#222222")
        ascii_720 = ascii_1440.resize((1280, 720), Image.Resampling.LANCZOS)

        # Short 4-char CJK word ("具身智能" density) replacing gray placeholder
        cjk_1440 = Image.new("RGB", (2560, 1440), "#f5f5f5")
        d2 = ImageDraw.Draw(cjk_1440)
        d2.rectangle((0, 0, 2559, 56), fill="#242424")
        d2.rectangle((800, 600, 1500, 660), fill="white", outline="#cccccc", width=2)
        _draw_cjk_run(d2, 816, 616, n_chars=4, size=font_px_1440, fill="#222222")
        cjk_720 = cjk_1440.resize((1280, 720), Image.Resampling.LANCZOS)

        for quality in (55, 80, 95):
            assert ref.changed(_frame(ascii_720, quality)) is True
            assert ref.changed(_frame(cjk_720, quality)) is True

    # 18 CSS px checkbox on 2560x1440 Retina (36px physical -> 18px at 720p), tick-only & filled
    for filled in (False, True):
        cb_before = Image.new("RGB", (2560, 1440), "white")
        box = (1020, 720, 1055, 755)
        ImageDraw.Draw(cb_before).rectangle(box, outline="#767676", width=2)
        cb_after = cb_before.copy()
        db = ImageDraw.Draw(cb_after)
        if filled:
            db.rectangle(box, fill="#0075ff")
        db.line(
            [(1026, 738), (1035, 747), (1050, 729)],
            width=4,
            fill="white" if filled else "black",
        )
        ref_cb = FrameVisual.from_frame(
            _frame(cb_before.resize((1280, 720), Image.Resampling.LANCZOS))
        )
        after_cb = _frame(cb_after.resize((1280, 720), Image.Resampling.LANCZOS))
        assert ref_cb.changed(after_cb) is True


def test_pointer_moves_and_menubar_noise_stay_unchanged() -> None:
    """50 random cursor moves (solid, outlined, light<->dark) and menu bar ticks stay unchanged."""
    rng = random.Random(2026)

    def _mixed_ide() -> Image.Image:
        img = Image.new("RGB", (1280, 720), "#ffffff")
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, 1279, 31), fill="#242424")
        draw.rectangle((0, 32, 240, 719), fill="#1e1e1e")
        draw.rectangle((241, 32, 1279, 72), fill="#f3f3f3")
        for i in range(12):
            draw.text((280, 100 + i * 36), f"def func_{i}(x): return x + {i}", fill="#222222")
        return img

    for outlined, bg_factory in (
        (False, _desktop),
        (True, _desktop),
        (True, _mixed_ide),
    ):
        false_positives = 0
        for _ in range(50):
            x1, y1 = rng.randint(20, 1240), rng.randint(45, 650)
            x2, y2 = rng.randint(20, 1240), rng.randint(45, 650)
            if max(abs(x1 - x2), abs(y1 - y2)) < 20:
                x2 = (x1 + 120) % 1200 + 20
            im1, im2 = bg_factory(), bg_factory()
            for im, x, y in ((im1, x1, y1), (im2, x2, y2)):
                draw = ImageDraw.Draw(im)
                if outlined:
                    pts = [
                        (x, y),
                        (x, y + 17),
                        (x + 4, y + 12),
                        (x + 7, y + 18),
                        (x + 9, y + 17),
                        (x + 6, y + 11),
                        (x + 12, y + 11),
                    ]
                    draw.polygon(pts, fill="black", outline="white")
                else:
                    draw.polygon(
                        [(x, y), (x, y + 17), (x + 5, y + 12), (x + 14, y + 12)], fill="black"
                    )
            if FrameVisual.from_frame(_frame(im1)).changed(_frame(im2)) is True:
                false_positives += 1
        assert false_positives == 0

    # Astra frames probe pointer geometry at 720p and 1080p
    for wh in ((1280, 720), (1920, 1080)):
        pa = Image.new("RGB", wh, "white")
        ImageDraw.Draw(pa).polygon([(500, 300), (500, 317), (505, 312), (514, 312)], fill="black")
        pb = Image.new("RGB", wh, "white")
        ImageDraw.Draw(pb).polygon([(665, 435), (665, 452), (670, 447), (679, 447)], fill="black")
        assert FrameVisual.from_frame(_frame(pa)).changed(_frame(pb)) is False

    # Realistic macOS top menu bar clock + CPU monitor updates stay unchanged
    bar_font = _font(14)
    mb_a, mb_b = _desktop(), _desktop()
    ImageDraw.Draw(mb_a).rectangle((900, 0, 1279, 30), fill="#242424")
    ImageDraw.Draw(mb_a).text((950, 7), "CPU 14.2%  12:34:56", font=bar_font, fill="white")
    ImageDraw.Draw(mb_b).rectangle((900, 0, 1279, 30), fill="#242424")
    ImageDraw.Draw(mb_b).text((950, 7), "CPU 18.7%  12:34:57", font=bar_font, fill="white")
    assert FrameVisual.from_frame(_frame(mb_a)).changed(_frame(mb_b)) is False


@pytest.mark.parametrize("size", [16, 18])
@pytest.mark.parametrize("filled", [False, True])
@pytest.mark.parametrize("outlined", [False, True])
@pytest.mark.parametrize("uncheck", [False, True])
def test_cursor_moving_onto_checkbox_and_toggling_is_detected(
    size: int, filled: bool, outlined: bool, uncheck: bool
) -> None:
    """Moving a cursor onto a 16/18px checkbox and toggling it must not be swallowed as pointer-only."""

    def _draw_cursor(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
        if outlined:
            pts = [
                (x, y),
                (x, y + 17),
                (x + 4, y + 12),
                (x + 7, y + 18),
                (x + 9, y + 17),
                (x + 6, y + 11),
                (x + 12, y + 11),
            ]
            draw.polygon(pts, fill="black", outline="white")
        else:
            draw.polygon([(x, y), (x, y + 17), (x + 5, y + 12), (x + 14, y + 12)], fill="black")

    def _draw_checked(draw: ImageDraw.ImageDraw, cx: int, cy: int) -> None:
        box = (cx, cy, cx + size - 1, cy + size - 1)
        if filled:
            draw.rectangle(box, fill="#1166DD")
        else:
            draw.rectangle(box, outline="#646464", width=1)
        draw.line(
            [
                (cx + 2, cy + size // 2),
                (cx + size // 2 - 1, cy + size - 4),
                (cx + size - 3, cy + 3),
            ],
            width=2,
            fill="white" if filled else "black",
        )

    detected = 0
    for shift in range(10):
        cx, cy = 512 + shift, 360 + shift
        box = (cx, cy, cx + size - 1, cy + size - 1)
        im_a = Image.new("RGB", (1280, 720), "white")
        da = ImageDraw.Draw(im_a)
        if uncheck:
            _draw_checked(da, cx, cy)
        else:
            da.rectangle(box, outline="#646464", width=1)
        _draw_cursor(da, 200 + shift, 200 + shift)

        im_b = Image.new("RGB", (1280, 720), "white")
        db = ImageDraw.Draw(im_b)
        if uncheck:
            db.rectangle(box, outline="#646464", width=1)
        else:
            _draw_checked(db, cx, cy)
        _draw_cursor(db, cx + size // 2, cy + size // 2)

        if FrameVisual.from_frame(_frame(im_a)).changed(_frame(im_b)) is True:
            detected += 1
    assert detected == 10

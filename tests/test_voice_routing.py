"""Tests for backend single-source voice routing (`classify_voice_utterance` & `UiControlHub`)."""

from __future__ import annotations

import pathlib

import pytest

from mysky.audio.pipeline import (
    StopPreviewState,
    classify_voice_utterance,
    is_conflicting_stop_preview_final,
    is_idle_voice_noise,
    is_pure_voice_filler,
    update_stop_preview,
)
from mysky.config import AppSettings
from mysky.ui_server import UiControlHub, UiSettings, UiSettingsStore

_IMMEDIATE_STOPS = (
    "别动",
    "停下来",
    "快停下来！",
    "别操作了，停一下",
    "别操作了",
    "别点了",
    "不要点了",
    "不要动",
    "停止执行",
    "停止操作",
    "全部停止",
    "停手",
    "停停停",
    "stop now",
    "STOP now!",
    "stop it",
    "abort",
    "halt",
    "please stop",
    "STOP PLEASE",
    "stop，please",
    "stop stop",
    "please stop now",
)

_FINAL_ONLY_STOPS = (
    "停",
    "停下",
    "停一下",
    "停一下。",
    "停住",
    "停住！",
    "先停一下",
    "停止",
    "停止运行",
    "暂停",
    "暂停运行",
    "取消",
    "算了",
    "不对",
    "不对。",
    "哦不对。",
    "哦，不对。",
    "等等",
    "等等！",
    "给我停",
    "帮我停一下",
    "stop",
    "cancel",
    "cancel please",
    "pause",
    "pause please",
    "wait",
    "Wait.",
)


@pytest.mark.parametrize("phrase", _IMMEDIATE_STOPS)
def test_immediate_hard_stops_trigger_on_both_partial_and_final(phrase: str) -> None:
    p_cls = classify_voice_utterance(phrase, partial=True, active=True)
    f_cls = classify_voice_utterance(phrase, partial=False, active=True)
    assert p_cls.is_stop is True
    assert p_cls.is_ambiguous_stop_preview is False
    assert p_cls.voice_route == "stop"
    assert f_cls.is_stop is True
    assert f_cls.voice_route == "stop"


@pytest.mark.parametrize("phrase", _FINAL_ONLY_STOPS)
def test_ambiguous_stop_and_correction_openers_freeze_partial_and_stop_standalone_final(
    phrase: str,
) -> None:
    p_cls = classify_voice_utterance(phrase, partial=True, active=True)
    f_cls = classify_voice_utterance(phrase, partial=False, active=True)
    assert p_cls.is_stop is False
    assert p_cls.is_ambiguous_stop_preview is True
    assert p_cls.voice_route == "ambiguous_stop_preview"
    assert f_cls.is_stop is True
    assert f_cls.is_ambiguous_stop_preview is False
    assert f_cls.voice_route == "stop"


def test_polite_multi_clause_stops_and_non_stop_commands() -> None:
    assert classify_voice_utterance("stop pause").is_stop is True
    assert classify_voice_utterance("please, stop").is_stop is True
    assert classify_voice_utterance("please, now").is_stop is False
    assert classify_voice_utterance("please, now", active=True).is_short_active_draft is True

    # Full steering / correction sentences MUST never be hijacked as emergency stops.
    for full_cmd in (
        "不对，先别搜那个，改成打开计算器",
        "哦不对，改成打开计算器",
        "等等，先别搜那个，改成打开计算器",
        "停一下，别往下滚了，点击打开第一个视频。",
        "停下，帮我换成另一个关键词",
        "停一下，我想改成搜索 GitHub",
        "先停一下，别往下滚了，帮我点击上面的 issues 标签",
        "wait, open calculator",
        "stop and open the settings page",
        "please stop and open the settings page",
    ):
        for partial in (False, True):
            cls = classify_voice_utterance(full_cmd, partial=partial, active=True)
            assert cls.is_stop is False, f"unexpected stop for {full_cmd!r} (partial={partial})"
        final_cls = classify_voice_utterance(
            full_cmd, partial=False, active=True, saw_stop_preview=True
        )
        assert final_cls.is_ambiguous_stop_draft is False, full_cmd
        assert final_cls.voice_route == "command", full_cmd

    # Everyday commands without a prior stop preview must never be treated as stops.
    for cmd in ("停止运行这个程序", "帮我取消这个订单", "打开设置", "暂停一下视频"):
        assert classify_voice_utterance(cmd, partial=False, active=False).is_stop is False, cmd
        assert classify_voice_utterance(cmd, partial=True, active=True).is_stop is False, cmd

    assert classify_voice_utterance("wait open calculator").is_ambiguous_stop_draft is False


def test_rule_a_ambiguous_stop_draft_and_preview_backed_drift() -> None:
    drifted_stops = (
        "停向下",
        "停象",
        "停宁下",
        "停一下停零下",
        "停下停留一下",
        "停下象停下",
        "停一下屏重",
        "屏重停一下",
        "提下停下",
        "下停下",
        "停下点左边",
        "停止屏幕共享",
        "暂停一下视频",
        "stop clicking",
        "PLEASE STOP CLICKING",
        "stop clicking please",
        "cancel that clicking",
        "stop，clicking",
        "wait stop",
        "红蓝停",
    )
    for phrase in drifted_stops:
        cls = classify_voice_utterance(phrase, active=True)
        assert cls.is_stop is False, phrase
        assert cls.is_ambiguous_stop_draft is True, phrase
        assert cls.voice_route == "draft", phrase

    for preview_drift in ("留一下", "零一下停灵一下", "请下得意一下。", "Tingzhu."):
        cls = classify_voice_utterance(preview_drift, active=True, saw_stop_preview=True)
        assert cls.is_ambiguous_stop_draft is True, preview_drift
        assert cls.voice_route == "draft", preview_drift


def test_rule_b_short_active_draft_vs_idle_commands_and_fillers() -> None:
    for filler in ("", "。", "嗯", "啊", "哈哈哈", "uh", "hmm"):
        assert is_pure_voice_filler(filler) is True
        cls = classify_voice_utterance(filler, active=True)
        assert cls.is_filler is True
        assert cls.is_ambiguous_stop_draft is False
        assert cls.is_short_active_draft is False
        assert cls.voice_route == "filler"

    for idle_noise in ("", "嗯", "哈哈哈", "屏", "屏屏屏"):
        assert is_idle_voice_noise(idle_noise) is True
    for direction in ("上", "下", "左", "右"):
        assert is_idle_voice_noise(direction) is False
        assert classify_voice_utterance(direction, active=False).voice_route == "command"

    everyday_short = (
        "鼠标点一下",
        "左键点一下",
        "右键点一下",
        "快进一下",
        "点一下",
        "滚一下",
        "下一首",
        "音量调大",
        "截个图",
        "大声点",
        "全屏",
        "按空格",
        "点蓝色",
        "点登录",
        "下一页",
        "打开设置",
        "帮我取消点赞",
        "向下",
        "下",
    )
    for phrase in everyday_short:
        idle_cls = classify_voice_utterance(phrase, active=False)
        assert idle_cls.is_ambiguous_stop_draft is False, phrase
        assert idle_cls.is_idle_noise is False, phrase
        assert idle_cls.voice_route == "command", phrase

    active_short = (
        "屏",
        "屏屏屏",
        "好",
        "发",
        "提一下",
        "屏重提一下",
        "提一下提一下",
        "零一下零一下",
        "快给我提一点吧",
        "屏重提一点儿",
        "屏重提一下屏重提一下",
        "鼠标点一下",
        "快进一下",
        "点一下",
        "滚一下",
        "下一首",
        "音量调大",
        "截个图",
        "大声点",
        "Tingzhu.",
        "ST PLEASE",
        "please ST",
        "ST now",
        "uh ST please",
        "ST ST",
        "please",
        "please, now",
        "don't",
        "don't please",
        "don't don’t",
        "don’t don't please",
    )
    for phrase in active_short:
        cls = classify_voice_utterance(phrase, active=True)
        assert cls.is_short_active_draft is True, phrase
        assert cls.voice_route == "draft", phrase

    for active_long_en in (
        "scroll down",
        "open settings",
        "please open settings",
        "don't click that",
    ):
        cls = classify_voice_utterance(active_long_en, active=True)
        assert cls.is_short_active_draft is False, active_long_en
        assert cls.voice_route == "command", active_long_en


def test_stop_preview_tracker_blocks_trailing_silence_drift_and_supports_rearming() -> None:
    p = update_stop_preview(None, "停一下。")
    assert p == StopPreviewState(
        stop_text_len=3, stop_voiced_ms=None, saw_non_stop_continuation=False
    )
    assert is_conflicting_stop_preview_final(p, "留一下。") is True
    assert is_conflicting_stop_preview_final(p, "停一下。") is False

    # Trailing-silence pinyin drift (<160ms voiced growth) stays conflicting.
    p_just12 = update_stop_preview(
        update_stop_preview(None, "停下。", voiced_ms=512), "停下。", voiced_ms=512
    )
    assert is_conflicting_stop_preview_final(p_just12, "平ing夏。", voiced_ms=512) is True

    p_stay1 = update_stop_preview(
        update_stop_preview(None, "停住。", voiced_ms=480), "平ingzhu。", voiced_ms=480
    )
    assert p_stay1 is not None and p_stay1.saw_non_stop_continuation is False
    assert is_conflicting_stop_preview_final(p_stay1, "Tingzhu.", voiced_ms=480) is True

    # Real correction opener ("不对。" 74ms) followed by full sentence steers cleanly.
    p_corr = update_stop_preview(None, "不对。", voiced_ms=74)
    assert p_corr is not None and p_corr.saw_non_stop_continuation is False
    p_corr2 = update_stop_preview(p_corr, "不对，先别搜那个，改成打开计算器", voiced_ms=1100)
    assert p_corr2 is not None and p_corr2.saw_non_stop_continuation is True
    assert (
        is_conflicting_stop_preview_final(
            p_corr2, "不对，先别搜那个，改成打开计算器", voiced_ms=1200
        )
        is False
    )

    # Same-UID re-arming: continuation -> standalone stop -> drift conflicts -> fresh continuation unfreezes.
    p_cont = update_stop_preview(
        update_stop_preview(None, "停一下", voiced_ms=420),
        "停一下，我想改成搜索 GitHub",
        voiced_ms=920,
    )
    assert p_cont is not None and p_cont.saw_non_stop_continuation is True
    for stop_word in ("停", "取消", "stop"):
        p_rearmed = update_stop_preview(p_cont, stop_word, voiced_ms=1650)
        assert p_rearmed is not None
        assert p_rearmed.saw_non_stop_continuation is False
        assert p_rearmed.stop_voiced_ms == 1650
        p_drift = update_stop_preview(p_rearmed, "平一下继续试试看", voiced_ms=1700)
        assert p_drift is not None and p_drift.saw_non_stop_continuation is False
        assert (
            is_conflicting_stop_preview_final(p_drift, "平一下继续试试看", voiced_ms=1720) is True
        )
        p_resumed = update_stop_preview(p_rearmed, "停一下，我想改成搜索 OpenAI", voiced_ms=1900)
        assert p_resumed is not None and p_resumed.saw_non_stop_continuation is True


def test_hub_injects_authoritative_voice_routing_fields_and_preserves_stale_guards(
    tmp_path: pathlib.Path,
) -> None:
    cfg = AppSettings()
    store = UiSettingsStore(tmp_path / "state", UiSettings.from_app_settings(cfg))
    hub = UiControlHub(cfg, store, virtual_runtime=True, auto_update_background=False)
    hub._state = "running"
    hub._run_id = 5

    # 1. Correction opener freezes on partial, unfreezes on full continuation, routes to command on final.
    hub.record_audio_utterance_event("as-1", 10, is_open=True)
    partial1 = {"type": "transcript.partial", "utterance_id": 10, "text": "不对。", "voiced_ms": 80}
    assert hub.attach_audio_utterance_meta(partial1, session_id="as-1", drop_if_stale=True) is True
    assert partial1["origin_run_id"] == 5
    assert partial1["stop_epoch"] == 0
    assert partial1["is_stop"] is False
    assert partial1["is_ambiguous_stop_preview"] is True
    assert partial1["voice_route"] == "ambiguous_stop_preview"

    partial2 = {
        "type": "transcript.partial",
        "utterance_id": 10,
        "text": "不对，先别搜那个，改成打开计算器",
        "voiced_ms": 1100,
    }
    assert hub.attach_audio_utterance_meta(partial2, session_id="as-1", drop_if_stale=True) is True
    assert partial2["is_stop"] is False
    assert partial2["is_ambiguous_stop_preview"] is False
    assert partial2["voice_route"] == "command"

    final1 = {
        "type": "transcript.final",
        "utterance_id": 10,
        "text": "不对，先别搜那个，改成打开计算器",
        "voiced_ms": 1200,
    }
    hub.apply_audio_final_guard(final1, session_id="as-1")
    assert final1["is_stop"] is False
    assert final1["stop_preview_conflict"] is False
    assert final1["is_ambiguous_stop_draft"] is False
    assert final1["voice_route"] == "command"

    # 2. Stop preview followed by drifted short final flags stop_preview_conflict=True and voice_route="draft".
    hub.record_audio_utterance_event("as-1", 11, is_open=True)
    p_stop = {"type": "transcript.partial", "utterance_id": 11, "text": "停住。", "voiced_ms": 480}
    assert hub.attach_audio_utterance_meta(p_stop, session_id="as-1") is True
    assert p_stop["is_ambiguous_stop_preview"] is True
    f_drift = {"type": "transcript.final", "utterance_id": 11, "text": "Tingzhu.", "voiced_ms": 480}
    hub.apply_audio_final_guard(f_drift, session_id="as-1")
    assert f_drift["is_stop"] is False
    assert f_drift["stop_preview_conflict"] is True
    assert f_drift["is_ambiguous_stop_draft"] is True
    assert f_drift["voice_route"] == "draft"

    # 3. Stale utterance after stop_epoch bump suppresses normal finals but still honors emergency stop!
    hub.record_audio_utterance_event("as-1", 12, is_open=True)
    hub.record_audio_utterance_event("as-1", 13, is_open=True)
    hub._stop_epoch = 1

    stale_partial = {"type": "transcript.partial", "utterance_id": 12, "text": "打开设置"}
    assert (
        hub.attach_audio_utterance_meta(stale_partial, session_id="as-1", drop_if_stale=True)
        is False
    )

    stale_final = {"type": "transcript.final", "utterance_id": 12, "text": "打开设置"}
    hub.apply_audio_final_guard(stale_final, session_id="as-1")
    assert stale_final["suppressed"] is True
    assert stale_final["stale_after_stop"] is True
    assert stale_final["text"] == ""
    assert stale_final["is_stop"] is False
    assert stale_final["voice_route"] == "filler"

    stale_stop = {"type": "transcript.final", "utterance_id": 13, "text": "停下"}
    hub.apply_audio_final_guard(stale_stop, session_id="as-1")
    assert stale_stop["is_stop"] is True
    assert stale_stop["voice_route"] == "stop"


def test_trailing_le_particle_alignment_and_suanle_stop() -> None:
    """Neon P2-1: trailing '了' is stripped for draft checks without breaking '算了' stop."""
    c_stop_draft = classify_voice_utterance("屏重停了", active=True)
    assert c_stop_draft.is_stop is False
    assert c_stop_draft.is_ambiguous_stop_draft is True
    assert c_stop_draft.voice_route == "draft"

    c_short_draft = classify_voice_utterance("打开页面了", active=True)
    assert c_short_draft.is_stop is False
    assert c_short_draft.is_short_active_draft is True
    assert c_short_draft.voice_route == "draft"

    c_suanle = classify_voice_utterance("算了", active=True)
    assert c_suanle.is_stop is True
    assert c_suanle.voice_route == "stop"


def test_download_error_sanitizer_never_echoes_raw_exception_payload() -> None:
    """Astra P2: never trust exception prefix to echo arbitrary str(exc), tokens, or <think> tags."""
    from mysky.ui_server import _sanitize_local_asr_error, _sanitize_voice_model_download_error

    marker = "SyntheticMarkerD204"
    for exc in (
        RuntimeError(f"下载失败。模拟字段 {marker} <think>secret</think>"),
        ValueError(f"模型下载异常 {marker} <think>"),
        RuntimeError(f"不支持 {marker}"),
    ):
        msg = _sanitize_voice_model_download_error(exc)
        assert marker not in msg
        assert "<think>" not in msg
        assert "模型下载失败" in msg

    asr_msg = _sanitize_local_asr_error(RuntimeError(f"未找到 {marker} <think>leak</think>"))
    assert marker not in asr_msg
    assert "<think>" not in asr_msg


@pytest.mark.asyncio
async def test_local_asr_loop_authoritative_freeze_and_stop_without_hud_ws_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    """History P1: backend _run_local_asr_loop freezes/stops immediately even when /ws/hud lags."""
    import asyncio
    import json
    from unittest.mock import patch

    from mysky.audio.asr import ASRBackend
    from mysky.audio.pipeline import AudioEvent, AudioGatePipeline
    from mysky.ui_server import _run_local_asr_loop, _UiAppContext, _WsTicketStore

    class _FakeCtrl:
        has_active_session = False

        def __init__(self) -> None:
            self.barge_in_calls = 0
            self.hold_calls: list[bool] = []
            self.cancelled = False

        def barge_in(self) -> bool:
            self.barge_in_calls += 1
            return True

        def hold_barge_in(self, *, invalidate_partials: bool = False) -> bool:
            self.hold_calls.append(invalidate_partials)
            return True

        def cancel(self) -> None:
            self.cancelled = True

    class _EchoASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, sample_rate: int = 16000) -> str:
            _ = sample_rate
            return pcm16.decode("utf-8").strip("\0")

        async def close(self) -> None:
            return None

    def _fake_push(_gate: AudioGatePipeline, frame: bytes) -> list[AudioEvent]:
        kind, uid, text = json.loads(frame.decode("utf-8"))
        return [
            AudioEvent(
                kind=kind,
                utterance_id=uid,
                pcm16=text.encode("utf-8").ljust(32000, b"\0") if text else b"",
                voiced_ms=400,
            )
        ]

    cfg = AppSettings()
    store = UiSettingsStore(tmp_path / "state", UiSettings.from_app_settings(cfg))
    hub = UiControlHub(
        cfg, store, virtual_runtime=True, local_asr=_EchoASR(), auto_update_background=False
    )
    ctx = _UiAppContext(store, hub, _WsTicketStore(), "tok", "inst", True, tmp_path / "dist")

    async def _run_events(
        events_to_send: list[tuple[str, int, str]],
    ) -> tuple[_FakeCtrl, list[dict]]:
        ctrl = _FakeCtrl()
        hub._run_id += 1
        hub._state = "running"
        hub._goal = "第一项处理"
        hub._barge_in = False
        hub._controller = ctrl  # type: ignore[assignment]
        in_q: asyncio.Queue[dict] = asyncio.Queue()
        sent: list[dict] = []
        done_ev = asyncio.Event()
        expected = len(events_to_send)

        class _Ws:
            async def receive(self) -> dict:
                return await in_q.get()

            async def send_json(self, payload: dict) -> None:
                sent.append(payload)
                if sum(1 for m in sent if m.get("type") != "audio.ready") >= expected:
                    done_ev.set()

        with patch.object(AudioGatePipeline, "push_pcm16", _fake_push):
            task = asyncio.create_task(_run_local_asr_loop(_Ws(), asyncio.Lock(), ctx))  # type: ignore[arg-type]
            for kind, uid, text in events_to_send:
                await in_q.put(
                    {"type": "websocket.receive", "bytes": json.dumps([kind, uid, text]).encode()}
                )
            await asyncio.wait_for(done_ev.wait(), timeout=2.0)
            await in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, timeout=2.0)
        return ctrl, sent

    # 1. Ambiguous stop preview partial ("停") freezes + holds immediately on backend without HUD WS.
    ctrl1, _ = await _run_events([("speech_start", 1, ""), ("utterance_partial", 1, "停")])
    assert ctrl1.barge_in_calls >= 1
    assert ctrl1.hold_calls == [False]
    assert hub._barge_in is True

    # 2. Immediate hard stop partial ("别动") stops the active goal immediately on backend.
    ctrl2, _ = await _run_events([("speech_start", 2, ""), ("utterance_partial", 2, "别动")])
    assert ctrl2.cancelled is True
    assert hub.is_active() is False

    # 3. Active short draft final ("打开") freezes + holds draft on backend even without HUD WS.
    ctrl3, sent3 = await _run_events([("speech_start", 3, ""), ("utterance_end", 3, "打开")])
    assert ctrl3.barge_in_calls >= 1
    assert ctrl3.hold_calls == [True]
    fin3 = next(m for m in sent3 if m.get("type") == "transcript.final")
    assert fin3["voice_route"] == "draft"
    assert fin3["is_short_active_draft"] is True

    await hub.close()


@pytest.mark.asyncio
async def test_rev3_same_uid_stop_idempotent_late_final_and_new_uid_stop(
    tmp_path: pathlib.Path,
) -> None:
    """Astra P1-1 + Neon P1-1a: same-uid stop partial suppresses late final; new uid still stops."""
    import asyncio
    import json
    from unittest.mock import patch

    from mysky.audio.asr import ASRBackend
    from mysky.audio.pipeline import AudioEvent, AudioGatePipeline
    from mysky.ui_server import _run_local_asr_loop, _UiAppContext, _WsTicketStore

    class _FakeCtrl:
        has_active_session = False

        def __init__(self) -> None:
            self.barge_in_calls = 0
            self.hold_calls: list[bool] = []
            self.cancelled = False

        def barge_in(self) -> bool:
            self.barge_in_calls += 1
            return True

        def hold_barge_in(self, *, invalidate_partials: bool = False) -> bool:
            self.hold_calls.append(invalidate_partials)
            return True

        def cancel(self) -> None:
            self.cancelled = True

    class _EchoASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, sample_rate: int = 16000) -> str:
            _ = sample_rate
            return pcm16.decode("utf-8").strip("\0")

        async def close(self) -> None:
            return None

    def _fake_push(_gate: AudioGatePipeline, frame: bytes) -> list[AudioEvent]:
        kind, uid, text = json.loads(frame.decode("utf-8"))
        return [
            AudioEvent(
                kind=kind,
                utterance_id=uid,
                pcm16=text.encode("utf-8").ljust(32000, b"\0") if text else b"",
                voiced_ms=400,
            )
        ]

    cfg = AppSettings()
    store = UiSettingsStore(tmp_path / "state", UiSettings.from_app_settings(cfg))
    hub = UiControlHub(
        cfg, store, virtual_runtime=True, local_asr=_EchoASR(), auto_update_background=False
    )
    ctx = _UiAppContext(store, hub, _WsTicketStore(), "tok", "inst", True, tmp_path / "dist")

    ctrl1 = _FakeCtrl()
    hub._run_id = 1
    hub._state = "running"
    hub._goal = "第一项处理"
    hub._controller = ctrl1  # type: ignore[assignment]

    in_q: asyncio.Queue[dict] = asyncio.Queue()
    sent: list[dict] = []
    ready_ev = asyncio.Event()
    wait_count = [0]
    got_ev = asyncio.Event()

    class _Ws:
        async def receive(self) -> dict:
            return await in_q.get()

        async def send_json(self, payload: dict) -> None:
            if payload.get("type") == "audio.ready":
                ready_ev.set()
                return
            sent.append(payload)
            if len(sent) >= wait_count[0]:
                got_ev.set()

    async def _feed(kind: str, uid: int, text: str = "", expect_delta: int = 1) -> None:
        wait_count[0] = len(sent) + expect_delta
        got_ev.clear()
        await in_q.put(
            {"type": "websocket.receive", "bytes": json.dumps([kind, uid, text]).encode()}
        )
        if expect_delta > 0:
            await asyncio.wait_for(got_ev.wait(), timeout=2.0)

    with patch.object(AudioGatePipeline, "push_pcm16", _fake_push):
        task = asyncio.create_task(
            _run_local_asr_loop(_Ws(), asyncio.Lock(), ctx, audio_session_id="as-rev3")  # type: ignore[arg-type]
        )
        await asyncio.wait_for(ready_ev.wait(), timeout=2.0)

        # 1. uid=2 stop partial stops Run 1 immediately with stop_handled=True and stop_epoch=1.
        await _feed("barge_in", 2, "")
        await _feed("utterance_partial", 2, "别动")
        assert ctrl1.cancelled is True
        assert hub.is_active() is False
        assert hub.stop_epoch == 1
        p_stop = next(m for m in sent if m.get("type") == "transcript.partial")
        assert p_stop["is_stop"] is True
        assert p_stop["stop_handled"] is True

        # 2. User immediately launches Run 2; delayed uid=2 final MUST NOT stop Run 2!
        ctrl2 = _FakeCtrl()
        hub._run_id = 2
        hub._state = "running"
        hub._goal = "新的独立任务"
        hub._controller = ctrl2  # type: ignore[assignment]
        await _feed("utterance_end", 2, "别动")
        assert ctrl2.cancelled is False
        assert hub.is_active() is True
        assert hub.stop_epoch == 1
        f_late = next(
            m for m in sent if m.get("type") == "transcript.final" and m.get("utterance_id") == 2
        )
        assert f_late["stale_after_stop"] is True
        assert f_late["suppressed"] is True
        assert f_late["is_stop"] is False
        assert f_late["voice_route"] == "filler"

        # 3. Brand-new uid=3 stop final still stops Run 2 with stop_handled=True.
        await _feed("barge_in", 3, "")
        await _feed("utterance_end", 3, "别动")
        assert ctrl2.cancelled is True
        assert hub.is_active() is False
        assert hub.stop_epoch == 2
        f_new = next(
            m for m in sent if m.get("type") == "transcript.final" and m.get("utterance_id") == 3
        )
        assert f_new["is_stop"] is True
        assert f_new["stop_handled"] is True

        # 4. Overlapping uid=4 ("打开") while uid=5 is open MUST NOT lock draft hold;
        #    uid=5 ("计算器") merges to "command" and STILL must not lock draft hold!
        ctrl3 = _FakeCtrl()
        hub._run_id = 3
        hub._state = "running"
        hub._goal = "第三项处理"
        hub._barge_in = False
        hub._controller = ctrl3  # type: ignore[assignment]
        await _feed("barge_in", 4, "")
        await _feed("barge_in", 5, "")
        await _feed("utterance_end", 4, "打开")
        assert ctrl3.hold_calls == []
        await _feed("utterance_end", 5, "计算器")
        assert ctrl3.hold_calls == []
        f5 = next(
            m for m in sent if m.get("type") == "transcript.final" and m.get("utterance_id") == 5
        )
        assert f5["merged_voice_route"] == "command"

        await in_q.put({"type": "websocket.disconnect"})
        await asyncio.wait_for(task, timeout=2.0)

    await hub.close()


@pytest.mark.asyncio
async def test_rev4_queued_utterance_end_final_pending_preserves_merged_route_and_skips_early_draft_hold(
    tmp_path: pathlib.Path,
) -> None:
    """Astra Rev 4 P1: utterances already past utterance_end (is_open=False) still pending ASR final keep final_pending=True."""
    import asyncio
    import json
    from unittest.mock import patch

    from mysky.audio.asr import ASRBackend
    from mysky.audio.pipeline import AudioEvent, AudioGatePipeline
    from mysky.ui_server import _run_local_asr_loop, _UiAppContext, _WsTicketStore

    class _FakeCtrl:
        has_active_session = False

        def __init__(self) -> None:
            self.barge_in_calls = 0
            self.hold_calls: list[bool] = []

        def barge_in(self) -> bool:
            self.barge_in_calls += 1
            return True

        def hold_barge_in(self, *, invalidate_partials: bool = False) -> bool:
            self.hold_calls.append(invalidate_partials)
            return True

        def cancel(self) -> None:
            return None

    gate_ev = asyncio.Event()
    entered_ev = asyncio.Event()

    class _SlowFirstASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, sample_rate: int = 16000) -> str:
            _ = sample_rate
            txt = pcm16.decode("utf-8").strip("\0")
            if txt.startswith("wait "):
                entered_ev.set()
                await gate_ev.wait()
                return txt[5:]
            return txt

        async def close(self) -> None:
            return None

    def _fake_push(_gate: AudioGatePipeline, frame: bytes) -> list[AudioEvent]:
        kind, uid, text = json.loads(frame.decode("utf-8"))
        return [
            AudioEvent(
                kind=kind,
                utterance_id=uid,
                pcm16=text.encode("utf-8").ljust(32000, b"\0") if text else b"",
                voiced_ms=400,
            )
        ]

    cfg = AppSettings()
    store = UiSettingsStore(tmp_path / "state", UiSettings.from_app_settings(cfg))
    hub = UiControlHub(
        cfg, store, virtual_runtime=True, local_asr=_SlowFirstASR(), auto_update_background=False
    )
    ctx = _UiAppContext(store, hub, _WsTicketStore(), "tok", "inst", True, tmp_path / "dist")

    async def _run_queued(parts: list[str]) -> tuple[_FakeCtrl, list[dict]]:
        gate_ev.clear()
        entered_ev.clear()
        ctrl = _FakeCtrl()
        hub._run_id += 1
        hub._state = "running"
        hub._goal = "第一项处理"
        hub._barge_in = False
        hub._controller = ctrl  # type: ignore[assignment]
        in_q: asyncio.Queue[dict] = asyncio.Queue()
        sent: list[dict] = []
        ready_ev = asyncio.Event()
        all_finals = asyncio.Event()

        class _Ws:
            async def receive(self) -> dict:
                return await in_q.get()

            async def send_json(self, payload: dict) -> None:
                if payload.get("type") == "audio.ready":
                    ready_ev.set()
                    return
                sent.append(payload)
                if sum(1 for m in sent if m.get("type") == "transcript.final") >= len(parts):
                    all_finals.set()

        with patch.object(AudioGatePipeline, "push_pcm16", _fake_push):
            ws_obj: object = _Ws()
            task = asyncio.create_task(_run_local_asr_loop(ws_obj, asyncio.Lock(), ctx))  # type: ignore[arg-type]
            await asyncio.wait_for(ready_ev.wait(), timeout=2.0)
            # First utterance enters slow ASR while remaining utterances finish utterance_end (is_open=False) and queue!
            await in_q.put(
                {"type": "websocket.receive", "bytes": json.dumps(["barge_in", 2, ""]).encode()}
            )
            await in_q.put(
                {
                    "type": "websocket.receive",
                    "bytes": json.dumps(["utterance_end", 2, f"wait {parts[0]}"]).encode(),
                }
            )
            await asyncio.wait_for(entered_ev.wait(), timeout=2.0)
            for idx, word in enumerate(parts[1:], start=3):
                await in_q.put(
                    {
                        "type": "websocket.receive",
                        "bytes": json.dumps(["barge_in", idx, ""]).encode(),
                    }
                )
                await in_q.put(
                    {
                        "type": "websocket.receive",
                        "bytes": json.dumps(["utterance_end", idx, word]).encode(),
                    }
                )
            await asyncio.sleep(0.05)
            # Verify all queued utterances have is_open=False while final_pending=True.
            assert hub.has_open_audio_utterance() is False
            gate_ev.set()
            await asyncio.wait_for(all_finals.wait(), timeout=2.0)
            await in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(task, timeout=2.0)
        return ctrl, [m for m in sent if m.get("type") == "transcript.final"]

    # 1. Two-part valid command queued behind slow first ASR ("打开" + "计算器") -> merged command, 0 draft hold.
    ctrl_cmd, finals_cmd = await _run_queued(["打开", "计算器"])
    assert ctrl_cmd.hold_calls == []
    assert finals_cmd[-1]["merged_voice_route"] == "command"

    # 2. Three-part valid command queued behind slow first ASR ("帮我" + "打开" + "计算器") -> merged command, 0 draft hold.
    ctrl_tri, finals_tri = await _run_queued(["帮我", "打开", "计算器"])
    assert ctrl_tri.hold_calls == []
    assert finals_tri[1]["merged_voice_route"] == "draft"
    assert finals_tri[2]["merged_voice_route"] == "command"

    # 3. Two-part short draft queued behind slow first ASR ("打开" + "设置") -> merged draft + locks draft hold on final.
    ctrl_draft, finals_draft = await _run_queued(["打开", "设置"])
    assert finals_draft[-1]["merged_voice_route"] == "draft"
    assert ctrl_draft.hold_calls == [True]

    await hub.close()


def test_rev3_deferred_merged_draft_no_draft_guards_and_models_overview_order(
    tmp_path: pathlib.Path,
) -> None:
    """Astra P1-2 + Neon P1-1c + Neon P2-1: merged classification, no-draft guards, read order."""
    from unittest.mock import patch

    from mysky.ui_server import _audio_models_overview, _UiAppContext, _WsTicketStore

    cfg = AppSettings()
    store = UiSettingsStore(tmp_path / "state", UiSettings.from_app_settings(cfg))
    hub = UiControlHub(cfg, store, virtual_runtime=True, auto_update_background=False)
    hub._run_id = 1
    hub._state = "running"
    hub._goal = "测试任务"

    # 1. All 5 overlapping short-draft pairs classify as merged_voice_route="draft"; full command as "command".
    for idx, (first, second, expected_route) in enumerate(
        [
            ("打开", "设置", "draft"),
            ("打开", "页面了", "draft"),
            ("打开", "打开", "draft"),
            ("打。", "开。", "draft"),
            ("open", "open", "draft"),
            ("打开", "计算器", "command"),
        ],
        start=1,
    ):
        sid = f"as-split-{idx}"
        hub.record_audio_utterance_event(sid, 10, is_open=True)
        hub.record_audio_utterance_event(sid, 11, is_open=True)
        p1: dict = {"type": "transcript.final", "utterance_id": 10, "text": first}
        hub.apply_audio_final_guard(p1, session_id=sid)
        assert "merged_voice_route" not in p1
        assert hub._deferred_audio_parts[sid] == [first]

        p2: dict = {"type": "transcript.final", "utterance_id": 11, "text": second}
        hub.apply_audio_final_guard(p2, session_id=sid)
        assert p2["merged_voice_route"] == expected_route
        assert sid not in hub._deferred_audio_parts

    # 2. Filler second utterance clears deferred parts cleanly without emitting merged_*.
    hub.record_audio_utterance_event("as-fill", 1, is_open=True)
    hub.record_audio_utterance_event("as-fill", 2, is_open=True)
    hub.apply_audio_final_guard(
        {"type": "transcript.final", "utterance_id": 1, "text": "打开"}, session_id="as-fill"
    )
    assert hub._deferred_audio_parts["as-fill"] == ["打开"]
    pf: dict = {"type": "transcript.final", "utterance_id": 2, "text": "嗯"}
    hub.apply_audio_final_guard(pf, session_id="as-fill")
    assert "merged_voice_route" not in pf
    assert "as-fill" not in hub._deferred_audio_parts

    # 3. chunk_truncated, audio_incomplete, error, and multi-chunk never emit voice_route="draft".
    for bad_payload, exp_route in (
        (
            {
                "type": "transcript.final",
                "utterance_id": 20,
                "text": "打开",
                "chunk_truncated": True,
            },
            "command",
        ),
        (
            {
                "type": "transcript.final",
                "utterance_id": 21,
                "text": "打开",
                "audio_incomplete": True,
            },
            "filler",
        ),
        (
            {"type": "transcript.final", "utterance_id": 22, "text": "打开", "error": "asr_failed"},
            "filler",
        ),
        (
            {"type": "transcript.final", "utterance_id": 23, "text": "打开", "chunk_index": 1},
            "command",
        ),
    ):
        hub.record_audio_utterance_event("as-guard", bad_payload["utterance_id"], is_open=True)
        hub.apply_audio_final_guard(bad_payload, session_id="as-guard")
        assert bad_payload["voice_route"] == exp_route
        assert bad_payload["is_short_active_draft"] is False
        assert bad_payload["is_ambiguous_stop_draft"] is False

    # 4. _audio_models_overview reads download snapshot BEFORE inspecting disk inventory.
    import mysky.audio as audio_pkg

    order: list[str] = []
    orig_dl = hub.voice_model_download_snapshot
    orig_inv = audio_pkg.inspect_local_voice_models

    def _rec_dl() -> dict:
        order.append("download_snapshot")
        return orig_dl()

    def _rec_inv(models_dir: str | pathlib.Path) -> dict:
        order.append("inspect_inventory")
        return orig_inv(models_dir)

    ctx = _UiAppContext(store, hub, _WsTicketStore(), "tok", "inst", True, tmp_path / "dist")
    with (
        patch.object(hub, "voice_model_download_snapshot", side_effect=_rec_dl),
        patch.object(audio_pkg, "inspect_local_voice_models", side_effect=_rec_inv),
    ):
        _audio_models_overview(ctx)
    assert order == ["download_snapshot", "inspect_inventory"]

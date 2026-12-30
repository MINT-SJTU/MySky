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

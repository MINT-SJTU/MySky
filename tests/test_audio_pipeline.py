"""Tests for the 5-layer anti-noise audio gate and stop-phrase filter."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from mysky.audio import AudioGatePipeline, is_stop_phrase, should_suppress_transcript
from mysky.audio.pipeline import normalize_phrase
from mysky.config import AudioSettings


def _pcm_from_float(sig: np.ndarray) -> bytes:
    return np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes()


def _sine_wave(freq_hz: float, duration_s: float, amplitude: float, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return _pcm_from_float(amplitude * np.sin(2.0 * np.pi * freq_hz * t))


def _make_minimal_onnx_bytes(payload_bytes: int = 1_050_000) -> bytes:
    """Build a minimal valid top-level ONNX protobuf (ir_version=8, graph field 7, opset field 8)."""

    def _varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            out.append(b | 0x80 if val else b)
            if not val:
                return bytes(out)

    def _ld(fnum: int, data: bytes) -> bytes:
        return _varint((fnum << 3) | 2) + _varint(len(data)) + data

    graph = _ld(5, _ld(9, b"\x00" * max(1, payload_bytes)))
    return b"\x08\x08" + _ld(7, graph) + _ld(8, b"\x10\x0d")


def _make_qwen3_onnx_dir(
    root: pathlib.Path,
    *,
    file_bytes: int = 1_050_000,
    vocab: dict[str, object] | None = None,
    merges: str = "a b\n",
) -> pathlib.Path:
    import json

    tok_dir = root / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    blob = _make_minimal_onnx_bytes(file_bytes)
    (root / "conv_frontend.onnx").write_bytes(blob)
    (root / "encoder.int8.onnx").write_bytes(blob)
    (root / "decoder.int8.onnx").write_bytes(blob)
    (tok_dir / "vocab.json").write_text(
        json.dumps({"a": 0} if vocab is None else vocab), encoding="utf-8"
    )
    (tok_dir / "merges.txt").write_text(merges, encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 512}), encoding="utf-8"
    )
    return root


def test_low_freq_rumble_and_far_field_noise_do_not_trigger() -> None:
    pipe = AudioGatePipeline(AudioSettings(), active=True)
    # 40 Hz HVAC hum attenuated by 80 Hz HPF.
    hum_events = pipe.push_pcm16(_sine_wave(40.0, 0.5, 0.03))
    assert hum_events == []

    # Quiet far-field voice (RMS ~0.008 < active threshold ~0.036).
    far_events = pipe.push_pcm16(_sine_wave(440.0, 0.5, 0.011))
    assert far_events == []


def test_near_field_speech_triggers_barge_in_and_utterance_end() -> None:
    pipe = AudioGatePipeline(AudioSettings(), active=True)
    speech_events = pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.18))
    assert any(ev.kind == "barge_in" for ev in speech_events)

    silence = bytes(34 * 1024)  # 1.088s (34 frames >= default 32) triggers release
    end_events = pipe.push_pcm16(silence)
    assert any(ev.kind == "utterance_end" and len(ev.pcm16) > 0 for ev in end_events)


def test_stop_phrase_and_single_char_suppression() -> None:
    assert is_stop_phrase("停下！")
    assert is_stop_phrase("哦，不对。")
    assert is_stop_phrase("STOP")
    assert not should_suppress_transcript("停", active=True)
    assert should_suppress_transcript("啊", active=True)
    assert should_suppress_transcript("嗯！", active=True)
    assert should_suppress_transcript("hmm...", active=True)
    assert not should_suppress_transcript("啊", active=False)
    # Meaningful single-character steering directions/commands must NOT be suppressed.
    for short_cmd in ("左", "右", "上", "下", "好", "是"):
        assert not should_suppress_transcript(short_cmd, active=True)
    assert should_suppress_transcript("。。。", active=True)
    assert not should_suppress_transcript("打开浏览器", active=True)


def test_unicode_normalize_multilingual_fillers_and_brand_symbols() -> None:
    """EXP2-P1-2: NFKC normalization, brand symbol preservation, and strict filler whitelist."""
    # NFKC + Unicode category stripping keeps letters, combining marks (Mn/Mc), and brand symbols.
    assert normalize_phrase("เอ็น") == "เอ็น"
    assert normalize_phrase("เอ็น。") == "เอ็น"
    assert normalize_phrase("嗯…") == "嗯"
    assert normalize_phrase("hmm...") == "hmm"
    assert normalize_phrase("。。。") == ""
    assert normalize_phrase("「嗯」") == "嗯"
    assert normalize_phrase("🤔🎉") == ""
    assert normalize_phrase("हम्म।") == "हम्म"
    assert normalize_phrase("H&M") == "h&m"
    assert normalize_phrase("Ｈ＆Ｍ") == "h&m"
    assert normalize_phrase("H & M") == "h&m"
    assert normalize_phrase("C++") == "c++"
    assert normalize_phrase("¥99") == "¥99"

    # Active suppression: strict whitelist of confirmed multilingual hesitation fillers + repeats.
    for filler in (
        "嗯。",
        "嗯…",
        "嗯嗯嗯",
        "嗯嗯嗯！",
        "hmm...",
        "hmmmmm",
        "uhhhh",
        "ummmm",
        "mmm...",
        "erm",
        "er",
        "ん",
        "うん",
        "うーん",
        "うーーーん",
        "えー",
        "あー",
        "응",
        "음",
        "으음",
        "เอ็น",
        "เอ็น.",
        "เอ่อ",
        "อืม",
        "อือ",
        "อือออ",
        "อ่า",
        "эм",
        "мм",
        "ммм",
        "хм",
        "إم",
        "هم",
        "हम्म",
        "हम्म।",
    ):
        assert should_suppress_transcript(filler, active=True), f"suppress: {filler!r}"

    # Stop phrases ALWAYS take precedence over suppression (including fullwidth ASCII).
    for stop_text in (
        "停",
        "停下！",
        "停…",
        "stop",
        "STOP...",
        "ＳＴＯＰ",
        "cancel",
        "哦，不对。",
        "等等",
    ):
        assert is_stop_phrase(stop_text)
        assert not should_suppress_transcript(stop_text, active=True)

    # Idle mode (active=False) keeps prior behavior: only empty/punct-only is suppressed.
    assert should_suppress_transcript("", active=False)
    assert should_suppress_transcript("。。。", active=False)
    for idle_text in (
        "啊",
        "嗯",
        "嗯嗯嗯",
        "hmm...",
        "erm",
        "ん",
        "응",
        "เอ็น",
        "เอ่อ",
        "อืม",
        "อือออ",
        "эм",
        "إم",
        "हम्म",
    ):
        assert not should_suppress_transcript(idle_text, active=False), f"idle: {idle_text!r}"

    # Real foreign commands, affirmatives, brands, and short CN/EN commands MUST NEVER be suppressed.
    for keep_cmd in (
        "上",
        "下",
        "左",
        "右",
        "好",
        "是",
        "滚",
        "回车",
        "打开浏览器",
        "up",
        "down",
        "go",
        "ok",
        "no",
        "yes",
        "tab",
        "esc",
        "m",
        "5",
        "ＯＫ",
        "ＵＰ",
        "１２３",
        "H&M",
        "Ｈ＆Ｍ",
        "M&M",
        "ครับ",
        "ええ",
        "어",
        "ストップ",
        "やめて",
        "취소",
        "멈춰",
        "стоп",
        "отмена",
        "หยุด",
        "スクロール",
        "스크롤",
        "вниз",
        "下にスクロールしてください",
        "아래로 스크롤해 주세요",
        "아래로 스크롤",
        "スクロールしてください",
    ):
        assert not should_suppress_transcript(keep_cmd, active=True), f"keep: {keep_cmd!r}"


def test_soft_near_field_speech_and_tts_echo_multiplier() -> None:
    # Amplitude 0.022 -> RMS ~0.0155 (normal soft laptop mic speech).
    soft_speech = _sine_wave(440.0, 0.35, 0.022)

    # Idle and active (without TTS playback) must both detect soft near-field speech.
    idle_pipe = AudioGatePipeline(AudioSettings(), active=False)
    assert any(ev.kind == "speech_start" for ev in idle_pipe.push_pcm16(soft_speech))

    active_silent_pipe = AudioGatePipeline(AudioSettings(), active=True, tts_active=False)
    assert any(ev.kind == "barge_in" for ev in active_silent_pipe.push_pcm16(soft_speech))

    # When TTS playback IS active, the echo multiplier raises the floor (0.012 * 1.35 = 0.0162)
    # so 0.0155 RMS echo is rejected while slightly stronger user barge-in (0.030 amp -> 0.021 RMS) passes.
    tts_pipe = AudioGatePipeline(AudioSettings(), active=True, tts_active=True)
    assert tts_pipe.push_pcm16(soft_speech) == []
    assert any(ev.kind == "barge_in" for ev in tts_pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.030)))


def test_pre_onset_ring_buffer_preserves_leading_audio_before_trigger() -> None:
    cfg = AudioSettings(pre_roll_frames=6, onset_frames_idle=3)
    pipe = AudioGatePipeline(cfg, active=False)

    # 8 quiet lead-in frames (below threshold; last 6 frames kept in pre-roll ring buffer).
    lead_in = _sine_wave(440.0, 8 * 0.032, 0.008)
    assert pipe.push_pcm16(lead_in) == []

    # 3 voiced onset frames trigger speech_start and include 6 pre-roll + 3 onset = 9 frames (9216 B).
    voiced = _sine_wave(440.0, 3 * 0.032, 0.15)
    start_events = pipe.push_pcm16(voiced)
    assert any(ev.kind == "speech_start" for ev in start_events)
    flushed = pipe.flush()
    assert len(flushed) == 1
    assert flushed[0].reason == "flush"
    assert flushed[0].truncated is False
    assert len(flushed[0].pcm16) == 9 * 1024


def test_natural_mid_sentence_pause_does_not_split_utterance() -> None:
    pipe = AudioGatePipeline(AudioSettings(), active=False)
    voiced = _sine_wave(440.0, 0.32, 0.16)
    # 800 ms (25 frames < default 32 frames / 1024 ms) pause must NOT close the utterance.
    mid_pause = bytes(25 * 1024)
    ev1 = pipe.push_pcm16(voiced) + pipe.push_pcm16(mid_pause) + pipe.push_pcm16(voiced)
    assert sum(1 for e in ev1 if e.kind == "speech_start") == 1
    assert not any(e.kind == "utterance_end" for e in ev1)

    # 1088 ms (34 frames >= 32) silence closes the single continuous utterance cleanly.
    end_events = pipe.push_pcm16(bytes(34 * 1024))
    ends = [e for e in end_events if e.kind == "utterance_end"]
    assert len(ends) == 1
    assert ends[0].reason == "silence"
    assert ends[0].truncated is False
    assert ends[0].chunk_index == 0


def test_max_utterance_chunk_metadata_and_optional_partial_events() -> None:
    cfg = AudioSettings(max_utterance_ms=1000, partial_interval_ms=320)
    pipe = AudioGatePipeline(cfg, active=False)
    events = pipe.push_pcm16(_sine_wave(440.0, 1.4, 0.2)) + pipe.flush()
    partials = [e for e in events if e.kind == "utterance_partial"]
    ends = [e for e in events if e.kind == "utterance_end"]
    assert len(partials) >= 2
    assert len(ends) == 2
    assert ends[0].reason == "max_utterance"
    assert ends[0].truncated is True
    assert ends[0].chunk_index == 0
    assert ends[1].reason == "flush"
    assert ends[1].truncated is False
    assert ends[1].chunk_index == 1
    assert ends[0].utterance_id == ends[1].utterance_id > 0


def test_exact_cap_flush_and_silence_emit_non_truncated_terminator() -> None:
    cfg = AudioSettings(
        max_utterance_ms=1024, pre_roll_frames=0, onset_frames_idle=3, silence_release_frames=22
    )
    # Case 1: 32 voiced frames == exact 32768 B cap, followed by flush().
    pipe1 = AudioGatePipeline(cfg, active=False)
    ev1 = pipe1.push_pcm16(_sine_wave(440.0, 32 * 0.032, 0.18)) + pipe1.flush()
    ends1 = [e for e in ev1 if e.kind == "utterance_end"]
    assert [(len(e.pcm16), e.reason, e.chunk_index, e.truncated) for e in ends1] == [
        (32768, "max_utterance", 0, True),
        (0, "flush", 1, False),
    ]
    assert ends1[0].utterance_id == ends1[1].utterance_id

    # Case 2: 10 voiced + 22 silence frames == exact 32768 B cap closed by natural silence.
    pipe2 = AudioGatePipeline(cfg, active=False)
    ev2 = pipe2.push_pcm16(_sine_wave(440.0, 10 * 0.032, 0.18)) + pipe2.push_pcm16(bytes(22 * 1024))
    ends2 = [e for e in ev2 if e.kind == "utterance_end"]
    assert [(len(e.pcm16), e.reason, e.chunk_index, e.truncated) for e in ends2] == [
        (32768, "max_utterance", 0, True),
        (0, "silence", 1, False),
    ]
    assert ends2[0].utterance_id == ends2[1].utterance_id


def test_post_reset_damaged_sub_onset_does_not_leak_into_clean_preroll() -> None:
    cfg = AudioSettings()
    marker = _sine_wave(1000.0, 2 * 0.032, 0.18)
    clean = _sine_wave(440.0, 12 * 0.032, 0.18)
    for gap_frames in (2, 3, 4, 5, 6):
        pipe = AudioGatePipeline(cfg, active=False)
        pipe.push_pcm16(_sine_wave(440.0, 6 * 0.032, 0.18))
        pipe.reset(mark_tail_damaged=True, force_damaged=True)
        events = pipe.push_pcm16(marker + bytes(gap_frames * 1024) + clean) + pipe.flush()
        ends = [e for e in events if e.kind == "utterance_end"]
        assert len(ends) == 1
        end = ends[0]
        if gap_frames < max(3, cfg.onset_frames_idle):
            assert end.damaged is True
        else:
            assert end.damaged is False
            samples = np.frombuffer(end.pcm16, dtype="<i2").reshape(-1, 512)
            peak_bins = np.argmax(np.abs(np.fft.rfft(samples, axis=1)), axis=1)
            assert int(np.sum(peak_bins == 32)) == 0, f"gap={gap_frames} leaked marker"


def test_audio_stream_session_coalesces_slow_partials_and_drops_stale_after_final() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        partial_started = asyncio.Event()
        release_partial = asyncio.Event()
        calls: list[int] = []
        sent: list[dict[str, object]] = []

        class _SlowPartialFastFinalASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                calls.append(len(pcm16))
                if len(pcm16) < 4000:
                    partial_started.set()
                    await release_partial.wait()
                    return "stale-partial"
                return "打开设置"

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(
            send_json=_send,
            asr=_SlowPartialFastFinalASR(),
            sample_rate=16000,
        )
        try:
            await session.emit(AudioEvent(kind="speech_start", utterance_id=1), active=False)
            # Trigger first slow partial, then two newer partials while it is still running.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=b"\x01\x00" * 400, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(partial_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=b"\x01\x00" * 600, utterance_id=1),
                active=False,
            )
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=b"\x01\x00" * 800, utterance_id=1),
                active=False,
            )
            # Final arrives before slow partial finishes -> must emit immediately and drop stale partial.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 2500, utterance_id=1),
                active=False,
            )
            release_partial.set()
            for _ in range(30):
                if any(m.get("type") == "transcript.final" for m in sent):
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
        finally:
            await session.close()

        types = [m["type"] for m in sent]
        assert types == ["speech_start", "transcript.final"]
        assert sent[-1]["text"] == "打开设置"
        # Intermediate 600-sample and 800-sample partials were coalesced & dropped on final.
        assert calls == [800, 5000]

    asyncio.run(_exercise())


def test_local_asr_dead_silence_guard_preserves_padded_quiet_speech(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    from types import SimpleNamespace

    from mysky.audio import Qwen3OnnxLocalASRBackend
    from mysky.audio.asr import _LocalASRBackendBase

    assert (
        _LocalASRBackendBase._clean_decoded_text("<|zh|><|NEUTRAL|><|Speech|> 打开浏览器 ")
        == "打开浏览器"
    )
    _make_qwen3_onnx_dir(tmp_path, file_bytes=16)

    decoded_calls: list[int] = []

    class _FakeStream:
        def __init__(self) -> None:
            self.samples_len = 0
            self.result = SimpleNamespace(text="")

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            assert sr == 16000
            self.samples_len = int(samples.size)

    class _FakeRecognizer:
        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def decode_stream(self, stream: _FakeStream) -> None:
            decoded_calls.append(stream.samples_len)
            stream.result = SimpleNamespace(text="<|zh|><|Speech|>好")

    async def _exercise() -> None:
        backend = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _FakeRecognizer(),
        )
        try:
            # 1. Dead silence and sub-threshold floor never invoke ONNX.
            assert await backend.transcribe(bytes(32000)) == ""
            assert await backend.transcribe(_sine_wave(440.0, 0.5, 0.002)) == ""
            click_buf = np.zeros(16000, dtype=np.float32)
            click_buf[100] = 0.005
            assert await backend.transcribe(_pcm_from_float(click_buf)) == ""
            assert decoded_calls == []

            # 2. Short quiet spoken word padded with 0.9s silence (rms < 0.003, max_abs >= 0.008)
            # must NOT be dropped by the dead-silence guard.
            padded_quiet = (
                bytes(int(16000 * 0.2) * 2)
                + _sine_wave(440.0, 0.1, 0.011)
                + bytes(int(16000 * 0.7) * 2)
            )
            samples = np.frombuffer(padded_quiet, dtype="<i2").astype(np.float32) / 32768.0
            assert float(np.sqrt(np.mean(samples * samples))) < 0.003
            assert float(np.max(np.abs(samples))) >= 0.008
            assert await backend.transcribe(padded_quiet) == "好"
            assert len(decoded_calls) == 1
        finally:
            await backend.close()

    asyncio.run(_exercise())


def test_local_asr_path_redaction_and_close_race(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    import threading
    from types import SimpleNamespace

    from mysky.audio import Qwen3OnnxLocalASRBackend

    _make_qwen3_onnx_dir(tmp_path, file_bytes=16)
    voiced = _sine_wave(440.0, 0.3, 0.2)

    # 1. Unexpected loader exceptions redact local filesystem paths.
    async def _exercise_redaction() -> None:
        def _broken_factory(**_kwargs: object) -> object:
            raise ValueError("failed to open /secret/local/path/encoder.int8.onnx")

        backend = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=_broken_factory,
        )
        try:
            expected_err = r"本机 Qwen3-ASR-0\.6B \(ONNX\) 模型加载失败（ValueError）"
            with pytest.raises(RuntimeError, match=expected_err) as ei:
                await backend.ensure_ready()
            assert "/secret/local/path" not in str(ei.value)
        finally:
            await backend.close()

    asyncio.run(_exercise_redaction())

    # 2. close() during in-flight decode or executor shutdown returns "" cleanly without raising.
    async def _exercise_close_race() -> None:
        entered = threading.Event()
        release = threading.Event()

        class _SlowStream:
            def __init__(self) -> None:
                self.result = SimpleNamespace(text="hello")

            def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
                return None

        class _SlowRecognizer:
            def create_stream(self) -> _SlowStream:
                return _SlowStream()

            def decode_stream(self, stream: _SlowStream) -> None:
                entered.set()
                release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello")

        backend = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )
        inflight = asyncio.create_task(backend.transcribe(voiced))
        assert await asyncio.to_thread(entered.wait, 2.0)
        await backend.close()
        release.set()
        assert await inflight == ""
        assert await backend.transcribe(voiced) == ""

        backend2 = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )
        backend2._executor.shutdown(wait=False)
        backend2._closed = True
        assert await backend2.transcribe(voiced) == ""

        backend3 = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )

        def _closing_factory(**_kwargs: object) -> object:
            backend3._closed = True
            raise RuntimeError("closed mid-load")

        backend3._recognizer_factory = _closing_factory
        try:
            assert await backend3.transcribe(voiced) == ""
        finally:
            await backend3.close()

    asyncio.run(_exercise_close_race())


def test_audio_stream_session_reset_drops_queued_and_inflight_finals_and_errors() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        u1_started = asyncio.Event()
        u1_release = asyncio.Event()
        u4_started = asyncio.Event()
        u4_release = asyncio.Event()
        calls: list[bytes] = []
        sent: list[dict[str, object]] = []

        class _ResetAwareASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                calls.append(pcm16)
                if pcm16 == b"\x01\x00" * 100:
                    u1_started.set()
                    await u1_release.wait()
                    return "pre-reset-inflight"
                if pcm16 == b"\x02\x00" * 100:
                    return "pre-reset-queued"
                if pcm16 == b"\x03\x00" * 100:
                    return "post-reset-ok"
                if pcm16 == b"\x04\x00" * 100:
                    u4_started.set()
                    await u4_release.wait()
                    raise RuntimeError("stale pre-reset boom")
                return "post-error-reset-ok"

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_ResetAwareASR(), sample_rate=16000)
        try:
            # u1 runs in-flight, u2 waits in _final_queue; on_reset() must drop both.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 100, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(u1_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x02\x00" * 100, utterance_id=2),
                active=False,
            )
            session.on_reset()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x03\x00" * 100, utterance_id=3),
                active=False,
            )
            u1_release.set()
            for _ in range(50):
                if any(m.get("utterance_id") == 3 for m in sent):
                    break
                await asyncio.sleep(0.01)

            assert [(m["type"], m.get("utterance_id"), m.get("text")) for m in sent] == [
                ("transcript.final", 3, "post-reset-ok")
            ]
            # Queued u2 was drained before ever reaching ASR.
            assert b"\x02\x00" * 100 not in calls

            # Pre-reset in-flight ASR error must NOT emit transcript.error after on_reset().
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x04\x00" * 100, utterance_id=4),
                active=False,
            )
            await asyncio.wait_for(u4_started.wait(), timeout=1.0)
            session.on_reset()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x05\x00" * 100, utterance_id=5),
                active=False,
            )
            u4_release.set()
            for _ in range(50):
                if any(m.get("utterance_id") == 5 for m in sent):
                    break
                await asyncio.sleep(0.01)

            assert not any(m.get("type") == "transcript.error" for m in sent)
            assert sent[-1]["type"] == "transcript.final"
            assert sent[-1]["utterance_id"] == 5
            assert sent[-1]["text"] == "post-error-reset-ok"
        finally:
            await session.close()

    asyncio.run(_exercise())


def test_audio_stream_session_final_priority_retirement_and_partial_recovery() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        final1_started = asyncio.Event()
        final1_release = asyncio.Event()
        u3_partial_release = asyncio.Event()
        err_started = asyncio.Event()
        err_release = asyncio.Event()
        order: list[str] = []
        sent: list[dict[str, object]] = []

        p_final1 = b"\x11\x00" * 50
        p_2a = b"\x21\x00" * 50
        p_2b = b"\x22\x00" * 50
        p_3_old = b"\x31\x00" * 50
        p_4_end = b"\x41\x00" * 50
        p_5_err = b"\x51\x00" * 50
        p_5_ok = b"\x52\x00" * 50

        class _OrderedASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                if pcm16 == p_final1:
                    order.append("final:1")
                    final1_started.set()
                    await final1_release.wait()
                    return "最终一"
                if pcm16 == p_2a:
                    order.append("partial:2a")
                    return "旧预览"
                if pcm16 == p_2b:
                    order.append("partial:2b")
                    return "新预览"
                if pcm16 == p_3_old:
                    order.append("partial:3")
                    await u3_partial_release.wait()
                    return "过期旧句"
                if pcm16 == p_4_end:
                    order.append("final:4")
                    return "新句完成"
                if pcm16 == p_5_err:
                    order.append("partial:5err")
                    err_started.set()
                    await err_release.wait()
                    raise RuntimeError("transient partial failure")
                if pcm16 == p_5_ok:
                    order.append("partial:5ok")
                    return "恢复成功"
                return ""

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_OrderedASR(), sample_rate=16000)
        try:
            # 1. Strict final priority: while final 1 runs, partials for utterance 2 coalesce and wait.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=p_final1, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(final1_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_2a, utterance_id=2),
                active=False,
            )
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_2b, utterance_id=2),
                active=False,
            )
            for _ in range(5):
                await asyncio.sleep(0)
            assert order == ["final:1"]

            final1_release.set()
            for _ in range(50):
                if any(
                    m.get("type") == "transcript.partial" and m.get("utterance_id") == 2
                    for m in sent
                ):
                    break
                await asyncio.sleep(0.01)
            assert order == ["final:1", "partial:2b"]
            assert [(m["type"], m.get("utterance_id"), m.get("text")) for m in sent] == [
                ("transcript.final", 1, "最终一"),
                ("transcript.partial", 2, "新预览"),
            ]

            # 2. Older utterance partial is retired synchronously when a newer utterance ends.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_3_old, utterance_id=3),
                active=False,
            )
            assert session._active_partial_key == (3, 0)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=p_4_end, utterance_id=4),
                active=False,
            )
            u3_partial_release.set()
            for _ in range(50):
                if any(
                    m.get("type") == "transcript.final" and m.get("utterance_id") == 4 for m in sent
                ):
                    break
                await asyncio.sleep(0.01)
            # Late partial for older completed utterance 3 is ignored without calling ASR.
            before_calls = len(order)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_3_old, utterance_id=3),
                active=False,
            )
            assert len(order) == before_calls
            assert not any(m.get("utterance_id") == 3 for m in sent)

            # 3. Transient RuntimeError in partial degrades silently and still drains pending partial.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_5_err, utterance_id=5),
                active=False,
            )
            await asyncio.wait_for(err_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=p_5_ok, utterance_id=5),
                active=False,
            )
            err_release.set()
            for _ in range(50):
                if any(
                    m.get("type") == "transcript.partial" and m.get("text") == "恢复成功"
                    for m in sent
                ):
                    break
                await asyncio.sleep(0.01)
            assert session._closed is False
            assert any(
                m.get("type") == "transcript.partial"
                and m.get("utterance_id") == 5
                and m.get("text") == "恢复成功"
                for m in sent
            )
        finally:
            await session.close()

    asyncio.run(_exercise())


def test_audio_stream_session_emit_flushed_ordering_and_reset_accounting() -> None:
    import asyncio

    from mysky.audio import ASRBackend, AudioEvent, AudioStreamSession

    async def _exercise() -> None:
        u1_started = asyncio.Event()
        u1_release = asyncio.Event()
        sent: list[dict[str, object]] = []

        class _GateASR(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                if pcm16 == b"\x01\x00" * 40:
                    u1_started.set()
                    await u1_release.wait()
                    return "第一句"
                return "第二句"

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        session = AudioStreamSession(send_json=_send, asr=_GateASR(), sample_rate=16000)
        try:
            # 1. Idle session emits audio.flushed immediately.
            await session.emit_flushed()
            assert sent == [{"type": "audio.flushed"}]
            sent.clear()

            # 2. Multi-utterance drain emits audio.flushed strictly AFTER both finals.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 40, utterance_id=1),
                active=False,
            )
            await asyncio.wait_for(u1_started.wait(), timeout=1.0)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x02\x00" * 40, utterance_id=2),
                active=False,
            )
            assert session._pending_finals == 2
            await session.emit_flushed()
            # flush_ack sentinel must NOT inflate _pending_finals.
            assert session._pending_finals == 2
            assert sent == []

            u1_release.set()
            for _ in range(50):
                if any(m.get("type") == "audio.flushed" for m in sent):
                    break
                await asyncio.sleep(0.01)
            assert [(m["type"], m.get("utterance_id"), m.get("text")) for m in sent] == [
                ("transcript.final", 1, "第一句"),
                ("transcript.final", 2, "第二句"),
                ("audio.flushed", None, None),
            ]
            assert session._pending_finals == 0

            # 3. on_reset() drains queued flush_ack without underflowing _pending_finals.
            sent.clear()
            u1_started.clear()
            u1_release.clear()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=b"\x01\x00" * 40, utterance_id=3),
                active=False,
            )
            await asyncio.wait_for(u1_started.wait(), timeout=1.0)
            await session.emit_flushed()
            session.on_reset()
            assert session._pending_finals == 1
            u1_release.set()
            for _ in range(20):
                if session._pending_finals == 0:
                    break
                await asyncio.sleep(0.01)
            assert session._pending_finals == 0
            assert sent == []
        finally:
            await session.close()

    asyncio.run(_exercise())


def test_probe_local_asr_status_rejects_empty_partial_unreadable_and_warmup_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import importlib.util
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import patch

    import mysky.audio.asr as asr_mod
    from mysky.audio import (
        Qwen3OnnxLocalASRBackend,
        probe_local_asr_status,
        resolve_local_qwen3_onnx_files,
    )

    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: object() if name == "sherpa_onnx" else None
    )

    # 1. Empty 0-byte ONNX is rejected.
    d_empty = _make_qwen3_onnx_dir(tmp_path / "empty_model", file_bytes=1_050_000)
    (d_empty / "encoder.int8.onnx").write_bytes(b"")
    ok, _ = probe_local_asr_status(str(d_empty), model="qwen3_asr_06b")
    assert ok is False

    # 2. Truncated 4KB ONNX is rejected as incomplete.
    d_partial = _make_qwen3_onnx_dir(tmp_path / "partial_model", file_bytes=4096)
    ok, detail = probe_local_asr_status(str(d_partial), model="qwen3_asr_06b")
    assert ok is False and "不完整" in detail

    # 3. Empty vocab.json or whitespace-only merges.txt is rejected.
    d_bad_vocab = _make_qwen3_onnx_dir(tmp_path / "bad_vocab", vocab={})
    ok, detail = probe_local_asr_status(str(d_bad_vocab), model="qwen3_asr_06b")
    assert ok is False and "不完整" in detail

    d_bad_merges = _make_qwen3_onnx_dir(tmp_path / "bad_merges", merges="  \n\t\n")
    ok, detail = probe_local_asr_status(str(d_bad_merges), model="qwen3_asr_06b")
    assert ok is False and "不完整" in detail

    # 4. Complete ONNX files pass probe.
    d_ok = _make_qwen3_onnx_dir(tmp_path / "complete_model")
    assert probe_local_asr_status(str(d_ok), model="qwen3_asr_06b") == (True, "ok")

    # 5. PermissionError on parent iterdir does not crash resolve_local_qwen3_onnx_files.
    d_unreadable = tmp_path / "unreadable_root"
    d_unreadable.mkdir()
    orig_iterdir = pathlib.Path.iterdir

    def _deny_iterdir(self: pathlib.Path) -> object:
        if self == d_unreadable:
            raise PermissionError("denied")
        return orig_iterdir(self)

    monkeypatch.setattr(pathlib.Path, "iterdir", _deny_iterdir)
    assert resolve_local_qwen3_onnx_files(str(d_unreadable)) is None

    # 6. Pre-flight rejects incomplete files BEFORE C++ load, and silent warmup catches runtime errors.
    factory_called = False

    class _BrokenWarmupStream:
        def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
            return None

    class _BrokenWarmupRecognizer:
        def create_stream(self) -> _BrokenWarmupStream:
            return _BrokenWarmupStream()

        def decode_stream(self, _stream: _BrokenWarmupStream) -> None:
            raise IndexError("token id out of range at /secret/model/vocab.json")

    def _fake_from_qwen3(**_kwargs: object) -> _BrokenWarmupRecognizer:
        nonlocal factory_called
        factory_called = True
        return _BrokenWarmupRecognizer()

    fake_sherpa = ModuleType("sherpa_onnx")
    fake_sherpa.OfflineRecognizer = SimpleNamespace(  # type: ignore[attr-defined]
        from_qwen3_asr=_fake_from_qwen3
    )

    async def _exercise_warmup() -> None:
        backend_bad = Qwen3OnnxLocalASRBackend(model_dir=str(d_partial))
        try:
            with (
                patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}),
                pytest.raises(RuntimeError, match="不完整"),
            ):
                await backend_bad.ensure_ready()
            assert factory_called is False
        finally:
            await backend_bad.close()

        backend = Qwen3OnnxLocalASRBackend(model_dir=str(d_ok))
        try:
            expected_err = r"本机 Qwen3-ASR-0\.6B \(ONNX\) 模型加载失败（IndexError）"
            with (
                patch.dict(sys.modules, {"sherpa_onnx": fake_sherpa}),
                pytest.raises(RuntimeError, match=expected_err) as ei,
            ):
                await backend.ensure_ready()
            assert factory_called is True
            assert "/secret/model" not in str(ei.value)
            assert backend._recognizer is None
        finally:
            await backend.close()

    asyncio.run(_exercise_warmup())


def test_local_asr_concurrent_close_queued_futures_and_external_cancel(
    tmp_path: pathlib.Path,
) -> None:
    import asyncio
    import threading
    from types import SimpleNamespace

    from mysky.audio import Qwen3OnnxLocalASRBackend

    _make_qwen3_onnx_dir(tmp_path, file_bytes=16)
    voiced = _sine_wave(440.0, 0.2, 0.2)

    async def _exercise() -> None:
        entered = threading.Event()
        release = threading.Event()

        class _SlowStream:
            def __init__(self) -> None:
                self.result = SimpleNamespace(text="hello")

            def accept_waveform(self, _sr: int, _samples: np.ndarray) -> None:
                return None

        class _SlowRecognizer:
            def create_stream(self) -> _SlowStream:
                return _SlowStream()

            def decode_stream(self, stream: _SlowStream) -> None:
                entered.set()
                release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello")

        # 1. Queued transcribe() returns "" and queued ensure_ready() raises RuntimeError on close().
        backend = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _SlowRecognizer(),
        )
        t_running = asyncio.create_task(backend.transcribe(voiced))
        assert await asyncio.to_thread(entered.wait, 2.0)
        t_queued_tr = asyncio.create_task(backend.transcribe(voiced))
        t_queued_ready = asyncio.create_task(backend.ensure_ready())
        await asyncio.sleep(0)
        await backend.close()
        release.set()

        assert await t_running == ""
        assert await t_queued_tr == ""
        with pytest.raises(RuntimeError, match="Local ASR backend is closed"):
            await t_queued_ready

        # 2. In-flight ensure_ready() finishing AFTER close() never reports success.
        load_entered = threading.Event()
        load_release = threading.Event()

        def _slow_factory(**_kwargs: object) -> _SlowRecognizer:
            load_entered.set()
            load_release.wait(timeout=2.0)
            return _SlowRecognizer()

        backend2 = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=_slow_factory,
        )
        t_inflight_ready = asyncio.create_task(backend2.ensure_ready())
        assert await asyncio.to_thread(load_entered.wait, 2.0)
        await backend2.close()
        load_release.set()
        with pytest.raises(RuntimeError, match="Local ASR backend is closed"):
            await t_inflight_ready

        # 3. External task.cancel() on an open backend still propagates CancelledError.
        ext_entered = threading.Event()
        ext_release = threading.Event()

        class _ExtRecognizer(_SlowRecognizer):
            def decode_stream(self, stream: _SlowStream) -> None:
                ext_entered.set()
                ext_release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello")

        backend3 = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _ExtRecognizer(),
        )
        try:
            t_hold = asyncio.create_task(backend3.transcribe(voiced))
            assert await asyncio.to_thread(ext_entered.wait, 2.0)
            t_cancel = asyncio.create_task(backend3.transcribe(voiced))
            await asyncio.sleep(0)
            t_cancel.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_cancel
            ext_release.set()
            assert await t_hold == "hello"
        finally:
            await backend3.close()

        # 4. Same-tick external task.cancel() followed immediately by close() (Py3.10-safe)
        #    MUST still propagate asyncio.CancelledError for both transcribe() and ensure_ready().
        race_entered = threading.Event()
        race_release = threading.Event()

        class _RaceRecognizer(_SlowRecognizer):
            def decode_stream(self, stream: _SlowStream) -> None:
                race_entered.set()
                race_release.wait(timeout=2.0)
                stream.result = SimpleNamespace(text="hello")

        backend4 = Qwen3OnnxLocalASRBackend(
            model_dir=str(tmp_path),
            recognizer_factory=lambda **_kwargs: _RaceRecognizer(),
        )
        t_hold4 = asyncio.create_task(backend4.transcribe(voiced))
        assert await asyncio.to_thread(race_entered.wait, 2.0)
        t_race_tr = asyncio.create_task(backend4.transcribe(voiced))
        t_race_ready = asyncio.create_task(backend4.ensure_ready())
        await asyncio.sleep(0)
        t_race_tr.cancel()
        t_race_ready.cancel()
        await backend4.close()
        race_release.set()
        assert await t_hold4 == ""
        with pytest.raises(asyncio.CancelledError):
            await t_race_tr
        with pytest.raises(asyncio.CancelledError):
            await t_race_ready

    asyncio.run(_exercise())


def test_issue30_asr_hallucination_suppression_and_verbose_json_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #30: Whisper prompt-echo / hotword-list hallucinations must never execute as goals."""
    import asyncio

    from mysky.audio import (
        AudioEvent,
        AudioStreamSession,
        is_asr_hallucination,
        should_suppress_transcript,
    )
    from mysky.config import AudioSettings

    issue30_prompt = (
        "浏览器，Chrome，Safari，Firefox，Edge，哔哩哔哩，B站，小红书，知乎，微博，抖音，"
        "淘宝，京东，微信，飞书，钉钉，GitHub，YouTube，Google，tab，标签页，关闭，停止，停下，打开。"
    )
    short_subset = "浏览器，Chrome，Safari，Firefox，Edge，哔哩哔哩"

    # 1. Zero-config suppression in BOTH idle (active=False) and active (active=True) modes.
    for sample in (issue30_prompt, short_subset):
        assert is_asr_hallucination(sample) is True
        assert should_suppress_transcript(sample, active=False) is True
        assert should_suppress_transcript(sample, active=True) is True

    # 2. Operator-configured MYSKY_ASR_SUPPRESS_PROMPTS splits on newlines only (never `;`)
    #    and NEVER suppresses standalone emergency stop phrases.
    monkeypatch.setenv(
        "MYSKY_ASR_SUPPRESS_PROMPTS",
        "浏览器;Chrome;打开;关闭;停止;取消;不对;Wait\n"
        "CustomDict, AlphaTerm, BetaTerm, GammaTerm\n"
        "Please transcribe accurately.\n"
        "不对\nWait\n停止",
    )
    env_cfg = AudioSettings.from_env()
    assert len(env_cfg.asr_suppress_prompts) == 6
    assert (
        is_asr_hallucination(
            "Please transcribe accurately.", prompt_hints=env_cfg.asr_suppress_prompts
        )
        is True
    )
    assert (
        should_suppress_transcript(
            "AlphaTerm, BetaTerm, GammaTerm, CustomDict",
            active=False,
            prompt_hints=env_cfg.asr_suppress_prompts,
        )
        is True
    )
    assert (
        is_asr_hallucination(
            "浏览器，Chrome，打开，关闭，停止，取消", prompt_hints=env_cfg.asr_suppress_prompts
        )
        is True
    )
    for stop_word in ("不对。", "Wait.", "停止", "取消", "停一下", "stop"):
        assert is_asr_hallucination(stop_word, prompt_hints=env_cfg.asr_suppress_prompts) is False
        assert (
            should_suppress_transcript(
                stop_word, active=True, prompt_hints=env_cfg.asr_suppress_prompts
            )
            is False
        )

    # 3. Real multi-clause commands, app lists with verbs/negations, long dictation lists,
    #    numeric lists, and emergency stops MUST NOT be suppressed (both with prompt_hints
    #    containing issue30_prompt and zero-config).
    combined_hints = (*env_cfg.asr_suppress_prompts, issue30_prompt)
    for real_cmd in (
        "关掉微信、淘宝、京东、微博、抖音、小红书、支付宝。",
        "关掉微信、淘宝、京东、微博、抖音、小红书、浏览器。",
        "退出微信、淘宝、京东、微博、抖音、小红书、浏览器。",
        "关闭，微信、淘宝、京东、微博、抖音、小红书、浏览器。",
        "Block Chrome, Safari, Firefox, edge, Google, YouTube, Github.",
        "不要点击搜索微信、淘宝、京东、微博、抖音、小红书、支付宝。",
        "微信、淘宝、京东、微博、抖音、小红书、支付宝",
        "微信、淘宝、京东、微博、抖音、小红书、支付宝、网易、百度、谷歌、微软、苹果、美团、快手、优酷、携程、腾讯、百度。",
        "打开微信、淘宝、京东、微博、抖音、小红书",
        "搜索Chrome、Safari、Firefox、Edge、哔哩哔哩、B站",
        "不要点击，Safari，Firefox，Edge，哔哩哔哩",
        "Open Chrome, Safari, Firefox, Edge, GitHub, YouTube",
        "Don't click bright, red, blue, green, gray, white, black, brown, yellow, pink, silver, gold, orange.",
        "打开Chrome，进入B站，搜索具身智能，点击第一个视频，开启全屏，然后调大音量",
        "输入 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
        "请打开哔哩哔哩搜索具身智能机器人",
        "苹果，香蕉，橘子，西瓜，葡萄，草莓",
        "停止",
    ):
        for hints in ((), env_cfg.asr_suppress_prompts, combined_hints):
            assert is_asr_hallucination(real_cmd, prompt_hints=hints) is False
            assert should_suppress_transcript(real_cmd, active=False, prompt_hints=hints) is False
            assert should_suppress_transcript(real_cmd, active=True, prompt_hints=hints) is False

    async def _exercise_http_and_session() -> None:
        # 4. AudioStreamSession suppresses hallucinated partials AND finals (even truncated).
        class _EchoAsr:
            async def transcribe(self, _pcm: bytes, *, sample_rate: int = 16000) -> str:
                _ = sample_rate
                return issue30_prompt

        sent: list[dict[str, object]] = []

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)

        pcm = b"\x01\x00" * 1600
        session = AudioStreamSession(send_json=_send, asr=_EchoAsr(), sample_rate=16000)
        await session.emit(
            AudioEvent(kind="utterance_partial", pcm16=pcm, utterance_id=1), active=False
        )
        await session.emit(
            AudioEvent(
                kind="utterance_end",
                pcm16=pcm,
                utterance_id=1,
                chunk_index=1,
                truncated=True,
            ),
            active=False,
        )
        await session.emit_flushed()
        await session.close()

        assert not any(m.get("type") == "transcript.partial" for m in sent)
        finals = [m for m in sent if m.get("type") == "transcript.final"]
        assert len(finals) == 1
        assert finals[0]["suppressed"] is True
        assert finals[0]["text"] == ""
        assert finals[0]["is_stop"] is False

    asyncio.run(_exercise_http_and_session())


def test_audio_gate_voiced_ms_ignores_trailing_silence_and_forwards_in_session() -> None:
    import asyncio

    from mysky.audio.pipeline import AudioEvent
    from mysky.audio.session import AudioStreamSession

    cfg = AudioSettings(
        sample_rate=16000,
        frame_ms=32,
        onset_frames_idle=3,
        silence_release_frames=18,
        partial_interval_ms=250,
    )
    gate = AudioGatePipeline(settings=cfg)

    t_speech = np.arange(512 * 16, dtype=np.float32) / 16000.0
    speech_f32 = np.clip(0.25 * np.sin(2.0 * np.pi * 500.0 * t_speech), -1.0, 1.0)
    speech_pcm = (speech_f32 * 32767.0).astype(np.int16).tobytes()
    silence_pcm = b"\x00\x00" * (512 * 24)

    # 1. Utterance with 512ms speech followed by pure trailing silence:
    #    voiced_ms stops growing once silence begins (delta == 0ms to final).
    events = gate.push_pcm16(speech_pcm)
    speech_partials = [ev for ev in events if ev.kind == "utterance_partial"]
    assert speech_partials
    end_events = gate.push_pcm16(silence_pcm)
    silence_partials = [ev for ev in end_events if ev.kind == "utterance_partial"]
    finals = [ev for ev in end_events if ev.kind == "utterance_end"]
    assert silence_partials
    assert len(finals) == 1
    assert finals[0].voiced_ms == 512
    for sp in silence_partials:
        assert sp.voiced_ms == finals[0].voiced_ms

    # 2. Second utterance with continued speech after a brief mid-sentence pause:
    #    voiced_ms increases by the additional voiced frames (reset cleanly between utterances).
    pause_pcm = b"\x00\x00" * (512 * 4)
    ev2_a = gate.push_pcm16(speech_pcm)
    early_partials = [ev for ev in ev2_a if ev.kind == "utterance_partial"]
    assert early_partials
    ev2_b = gate.push_pcm16(pause_pcm + speech_pcm + silence_pcm)
    finals2 = [ev for ev in ev2_b if ev.kind == "utterance_end"]
    assert len(finals2) == 1
    assert finals2[0].voiced_ms == 1024
    assert finals2[0].voiced_ms - early_partials[-1].voiced_ms >= 400

    # 3. AudioStreamSession forwards voiced_ms on both transcript.partial and transcript.final.
    class _StubAsr:
        async def transcribe(self, _pcm: bytes, *, sample_rate: int = 16000) -> str:
            _ = sample_rate
            return "停下"

    sent: list[dict[str, object]] = []

    async def _send(msg: dict[str, object]) -> None:
        sent.append(msg)

    async def _run_session() -> None:
        session = AudioStreamSession(send_json=_send, asr=_StubAsr(), sample_rate=16000)
        await session.emit(
            AudioEvent(kind="utterance_partial", pcm16=speech_pcm, utterance_id=1, voiced_ms=512),
            active=True,
        )
        await session.emit(
            AudioEvent(kind="utterance_end", pcm16=speech_pcm, utterance_id=1, voiced_ms=512),
            active=True,
        )
        await session.emit_flushed()
        await session.close()

    asyncio.run(_run_session())
    partial_msgs = [m for m in sent if m.get("type") == "transcript.partial"]
    final_msgs = [m for m in sent if m.get("type") == "transcript.final"]
    assert partial_msgs and partial_msgs[0]["voiced_ms"] == 512
    assert final_msgs and final_msgs[0]["voiced_ms"] == 512


def test_spectral_denoiser_attenuates_stationary_noise_and_preserves_speech_and_length() -> None:
    from mysky.audio import SpectralDenoiser

    rng = np.random.default_rng(42)
    dn = SpectralDenoiser(sample_rate=16000)

    # 1. Stationary broadband white noise (RMS ~0.015) drops > 6 dB in steady state.
    noise = (rng.standard_normal(512 * 40).astype(np.float32)) * 0.015
    out_frames: list[np.ndarray] = []
    for i in range(40):
        frame = noise[i * 512 : (i + 1) * 512]
        out = dn.enhance(frame)
        assert out.shape == frame.shape
        assert out.dtype == np.float32
        out_frames.append(out)
    in_rms = float(np.sqrt(np.mean(noise[512 * 12 :] ** 2)))
    out_rms = float(np.sqrt(np.mean(np.concatenate(out_frames[12:]) ** 2)))
    attenuation_db = 20.0 * np.log10(max(out_rms, 1e-9) / max(in_rms, 1e-9))
    assert attenuation_db <= -6.0, f"expected >6 dB attenuation, got {attenuation_db:.2f} dB"

    # 2. Clean tonal speech probe after reset preserves amplitude without poisoning noise PSD.
    dn.reset()
    t = np.arange(512 * 10, dtype=np.float32) / 16000.0
    clean = (0.022 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    clean_out = np.concatenate([dn.enhance(clean[i * 512 : (i + 1) * 512]) for i in range(10)])
    clean_in_rms = float(np.sqrt(np.mean(clean[512 * 2 :] ** 2)))
    clean_out_rms = float(np.sqrt(np.mean(clean_out[512 * 2 :] ** 2)))
    assert clean_out_rms >= 0.90 * clean_in_rms

    # 3. Arbitrary non-multiple-of-256 tail lengths preserve exact length (including 0).
    assert dn.enhance(np.zeros(0, dtype=np.float32)).size == 0
    for tail_len in (1, 123, 368, 700):
        tail = (rng.standard_normal(tail_len).astype(np.float32)) * 0.01
        assert dn.enhance(tail).shape == (tail_len,)


def test_silero_neural_vad_chunking_reset_and_elevated_noise_snr(
    tmp_path: pathlib.Path,
) -> None:
    from mysky.audio import (
        SileroOnnxVad,
        resolve_neural_vad_model,
        resolve_silero_vad_model,
    )

    # 1. Model discovery validates >= 100 KB and resolves Silero VAD.
    tiny = tmp_path / "silero_vad.onnx"
    tiny.write_bytes(b"x" * 1000)
    assert resolve_silero_vad_model(str(tmp_path)) is None
    tiny.write_bytes(b"x" * 120_000)
    assert resolve_silero_vad_model(str(tmp_path)) == tiny
    assert resolve_neural_vad_model(str(tmp_path)) == (tiny, "silero")

    # 2. Path A: VadModel (`is_speech` + `reset`) with arbitrary chunk sizes.
    seen_lens_a: list[int] = []
    resets_a = [0]

    class _FakeVadModel:
        def is_speech(self, samples: np.ndarray) -> bool:
            seen_lens_a.append(len(samples))
            return float(np.sqrt(np.mean(samples * samples))) >= 0.013

        def reset(self) -> None:
            resets_a[0] += 1

    vad_a = SileroOnnxVad(
        tiny,
        sample_rate=16000,
        threshold=0.5,
        window_size=512,
        vad_factory=lambda **_kw: _FakeVadModel(),
    )
    assert vad_a.is_neural is True
    # Sub-window chunk returns cached probability (0.0), then completes 512-sample window.
    tone = (
        0.025 * np.sin(2.0 * np.pi * 440.0 * np.arange(768, dtype=np.float32) / 16000.0)
    ).astype(np.float32)
    assert vad_a.probability(tone[:256]) == 0.0
    assert vad_a.probability(tone[256:512]) == 1.0
    assert seen_lens_a == [512]
    vad_a.reset()
    assert resets_a[0] == 1

    # 3. Path B: VoiceActivityDetector (`accept_waveform`, `is_speech_detected`, `empty`, `pop`).
    popped = [0]
    resets_b = [0]

    class _FakeDetector:
        def __init__(self) -> None:
            self._queue = 0
            self._speech = False

        def accept_waveform(self, samples: np.ndarray) -> None:
            self._speech = float(np.sqrt(np.mean(samples * samples))) >= 0.013
            if self._speech:
                self._queue += 1

        def is_speech_detected(self) -> bool:
            return self._speech

        def empty(self) -> bool:
            return self._queue == 0

        def pop(self) -> None:
            self._queue -= 1
            popped[0] += 1

        def reset(self) -> None:
            self._queue = 0
            self._speech = False
            resets_b[0] += 1

    vad_b = SileroOnnxVad(
        tiny,
        sample_rate=16000,
        threshold=0.5,
        window_size=512,
        vad_factory=lambda **_kw: _FakeDetector(),
    )
    assert vad_b.probability(tone[:512]) == 1.0
    assert popped[0] == 1
    vad_b.reset()
    assert resets_b[0] == 1

    # 4. Neural VAD relaxes SNR under elevated indoor noise floor (0.009) while preserving TTS guard.
    pipe = AudioGatePipeline(AudioSettings(vad_threshold=0.50), vad=vad_a, active=False)
    pipe._noise_floor = 0.009
    # Normal volume speech (amp 0.023 -> RMS ~0.0163, SNR 1.81 < legacy 2.6) MUST trigger!
    events = pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.023))
    assert any(ev.kind == "speech_start" for ev in events)
    # Reset propagates to neural VAD.
    prev_resets = resets_a[0]
    pipe.reset()
    assert resets_a[0] == prev_resets + 1

    # TTS echo guard remains enforced even with neural VAD.
    tts_pipe = AudioGatePipeline(
        AudioSettings(vad_threshold=0.50), vad=vad_a, active=True, tts_active=True
    )
    tts_pipe._noise_floor = 0.009
    assert tts_pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.021)) == []
    assert any(ev.kind == "barge_in" for ev in tts_pipe.push_pcm16(_sine_wave(440.0, 0.35, 0.030)))


def test_fallback_energy_vad_handles_elevated_ambient_noise_floor() -> None:
    rng = np.random.default_rng(7)
    pipe = AudioGatePipeline(AudioSettings(), active=False)

    # Prime noise floor with 1.0 s of steady broadband indoor ambient noise (RMS ~0.009).
    ambient = (rng.standard_normal(16000).astype(np.float32)) * 0.009
    assert pipe.push_pcm16(_pcm_from_float(ambient)) == []
    assert pipe._noise_floor >= 0.0075

    # Normal speech (RMS ~0.018) on top of the same ambient noise MUST trigger reliably.
    t = np.arange(int(16000 * 0.4), dtype=np.float32) / 16000.0
    speech = (
        0.018 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.012 * np.sin(2.0 * np.pi * 880.0 * t)
        + (rng.standard_normal(t.size).astype(np.float32)) * 0.009
    ).astype(np.float32)
    ev = pipe.push_pcm16(_pcm_from_float(speech))
    assert any(e.kind == "speech_start" for e in ev)
    # Steady ambient noise after speech releases utterance cleanly without re-triggering.
    tail_noise = (rng.standard_normal(512 * 34).astype(np.float32)) * 0.009
    end_ev = pipe.push_pcm16(_pcm_from_float(tail_noise))
    assert any(e.kind == "utterance_end" and len(e.pcm16) > 0 for e in end_ev)
    assert not any(e.kind == "speech_start" for e in end_ev)


def test_denoise_modes_off_balanced_neural_fallback_and_sensitivity_presets(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from mysky.audio import (
        GtcrnOnnxDenoiser,
        SpectralDenoiser,
        build_audio_gate_pipeline,
    )

    rng = np.random.default_rng(123)
    base_cfg = AudioSettings(
        local_asr_model_dir=str(tmp_path / "empty"),
        vad_model_path=str(tmp_path / "missing_vad.onnx"),
        denoiser_model_path=str(tmp_path / "missing_gtcrn.onnx"),
    )

    # 1. Mode "off": denoiser=None, denoise_asr=False; Track B receives untouched HPF PCM.
    gate_off, meta_off = build_audio_gate_pipeline(base_cfg, denoise_mode="off")
    assert gate_off.denoiser is None
    assert gate_off.denoise_asr is False
    assert meta_off.requested_denoise_mode == "off"
    assert meta_off.effective_denoise_mode == "off"

    # 2. Mode "balanced": SpectralDenoiser enhances BOTH Track A and Track B (ASR).
    gate_bal, meta_bal = build_audio_gate_pipeline(base_cfg, denoise_mode="balanced")
    assert isinstance(gate_bal.denoiser, SpectralDenoiser)
    assert gate_bal.denoise_asr is True
    assert meta_bal.effective_denoise_mode == "balanced"

    # Verify Track B denoised PCM has strictly lower ambient noise energy than "off".
    lead_noise = _pcm_from_float((rng.standard_normal(512 * 16).astype(np.float32)) * 0.012)
    t = np.arange(512 * 10, dtype=np.float32) / 16000.0
    noisy_speech = _pcm_from_float(
        (
            0.08 * np.sin(2.0 * np.pi * 440.0 * t)
            + (rng.standard_normal(t.size).astype(np.float32)) * 0.012
        ).astype(np.float32)
    )
    tail_noise = _pcm_from_float((rng.standard_normal(512 * 10).astype(np.float32)) * 0.012)
    ev_off = gate_off.push_pcm16(lead_noise + noisy_speech + tail_noise) + gate_off.flush()
    ev_bal = gate_bal.push_pcm16(lead_noise + noisy_speech + tail_noise) + gate_bal.flush()
    pcm_off = next(e.pcm16 for e in ev_off if e.kind == "utterance_end")
    pcm_bal = next(e.pcm16 for e in ev_bal if e.kind == "utterance_end")
    assert pcm_off != pcm_bal
    tail_off_f = np.frombuffer(pcm_off[-512 * 6 * 2 :], dtype="<i2").astype(np.float32) / 32768.0
    tail_bal_f = np.frombuffer(pcm_bal[-512 * 6 * 2 :], dtype="<i2").astype(np.float32) / 32768.0
    assert float(np.sqrt(np.mean(tail_bal_f**2))) < float(np.sqrt(np.mean(tail_off_f**2))) * 0.65

    # 3. Mode "neural" with missing model safely falls back to SpectralDenoiser ("balanced").
    gate_fb, meta_fb = build_audio_gate_pipeline(base_cfg, denoise_mode="neural")
    assert isinstance(gate_fb.denoiser, SpectralDenoiser)
    assert gate_fb.denoise_asr is True
    assert meta_fb.requested_denoise_mode == "neural"
    assert meta_fb.effective_denoise_mode == "balanced"
    assert meta_fb.denoise_fallback_reason != ""

    # 4. Mode "neural" with injectable OnlineSpeechDenoiser streams exact-length enhanced frames.
    online_resets = [0]

    class _FakeOnlineGtcrn:
        frame_shift_in_samples = 256

        def __call__(self, samples: np.ndarray, sample_rate: int) -> SimpleNamespace:
            _ = sample_rate
            return SimpleNamespace(samples=(samples * 0.95).astype(np.float32), sample_rate=16000)

        def reset(self) -> None:
            online_resets[0] += 1

    gate_online, meta_online = build_audio_gate_pipeline(
        base_cfg,
        denoise_mode="neural",
        denoiser_factory=lambda **_kw: _FakeOnlineGtcrn(),
    )
    assert isinstance(gate_online.denoiser, GtcrnOnnxDenoiser)
    assert gate_online.denoiser.mode == "online"
    assert meta_online.effective_denoise_mode == "neural"
    # Includes non-frame-aligned tail samples (368 samples) on flush -> exact length preserved.
    speech_with_tail = _sine_wave(440.0, (512 * 8 + 368) / 16000.0, 0.15)
    ev_on = gate_online.push_pcm16(speech_with_tail) + gate_online.flush()
    ends_on = [e for e in ev_on if e.kind == "utterance_end"]
    assert len(ends_on) == 1
    assert len(ends_on[0].pcm16) == len(speech_with_tail)
    assert online_resets[0] >= 1

    # 5. Mode "neural" with injectable OfflineSpeechDenoiser enhances finalized utterance PCM.
    offline_calls = [0]

    class _FakeOfflineGtcrn:
        def __call__(self, samples: np.ndarray, sample_rate: int) -> SimpleNamespace:
            _ = sample_rate
            offline_calls[0] += 1
            return SimpleNamespace(samples=(samples * 0.5).astype(np.float32), sample_rate=16000)

    gate_offline, meta_offline = build_audio_gate_pipeline(
        base_cfg,
        denoise_mode="neural",
        denoiser_factory=lambda **_kw: _FakeOfflineGtcrn(),
    )
    assert isinstance(gate_offline.denoiser, GtcrnOnnxDenoiser)
    assert gate_offline.denoiser.mode == "offline"
    assert gate_offline.denoiser.utterance_only_asr is True
    assert meta_offline.effective_denoise_mode == "neural"
    ev_off_gt = gate_offline.push_pcm16(_sine_wave(440.0, 0.35, 0.18)) + gate_offline.flush()
    assert any(e.kind == "utterance_end" and len(e.pcm16) > 0 for e in ev_off_gt)
    assert offline_calls[0] == 1

    # 6. Voice sensitivity presets ("high" vs "balanced" vs "strict") calibrate thresholds cleanly.
    whisper = _sine_wave(440.0, 0.35, 0.012)  # RMS ~0.0085
    moderate = _sine_wave(440.0, 0.35, 0.020)  # RMS ~0.0141
    strong = _sine_wave(440.0, 0.35, 0.045)  # RMS ~0.0318

    g_high, _ = build_audio_gate_pipeline(base_cfg, denoise_mode="off", sensitivity="high")
    g_mid, _ = build_audio_gate_pipeline(base_cfg, denoise_mode="off", sensitivity="balanced")
    g_strict, _ = build_audio_gate_pipeline(base_cfg, denoise_mode="off", sensitivity="strict")

    assert any(e.kind == "speech_start" for e in g_high.push_pcm16(whisper))
    assert g_mid.push_pcm16(whisper) == []
    assert g_strict.push_pcm16(whisper) == []

    g_mid2, _ = build_audio_gate_pipeline(base_cfg, denoise_mode="off", sensitivity="balanced")
    g_strict2, _ = build_audio_gate_pipeline(base_cfg, denoise_mode="off", sensitivity="strict")
    assert any(e.kind == "speech_start" for e in g_mid2.push_pcm16(moderate))
    assert g_strict2.push_pcm16(moderate) == []
    assert any(e.kind == "speech_start" for e in g_strict2.push_pcm16(strong))

    # 7. AudioSettings.from_env parses new env vars and rejects invalid choices.
    monkeypatch.setenv("MYSKY_AUDIO_DENOISE_MODE", "neural")
    monkeypatch.setenv("MYSKY_VOICE_SENSITIVITY", "high")
    monkeypatch.setenv("MYSKY_VAD_MODEL_PATH", str(tmp_path / "custom_vad.onnx"))
    monkeypatch.setenv("MYSKY_DENOISER_MODEL_PATH", str(tmp_path / "custom_dn.onnx"))
    parsed_env = AudioSettings.from_env()
    assert parsed_env.denoise_mode == "neural"
    assert parsed_env.voice_sensitivity == "high"
    assert parsed_env.vad_model_path.endswith("custom_vad.onnx")
    assert parsed_env.denoiser_model_path.endswith("custom_dn.onnx")
    monkeypatch.setenv("MYSKY_AUDIO_DENOISE_MODE", "invalid_mode")
    with pytest.raises(ValueError, match="MYSKY_AUDIO_DENOISE_MODE"):
        AudioSettings.from_env()


def test_review_p1_p2_streaming_zero_holes_silero_window_fault_resilience_and_installer_hardening(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import tarfile
    import threading
    from types import SimpleNamespace

    import httpx

    from mysky.audio import (
        ASRBackend,
        AudioEvent,
        AudioStreamSession,
        GtcrnOnnxDenoiser,
        SileroOnnxVad,
        SpectralDenoiser,
        build_audio_gate_pipeline,
        extract_utterance_enhancer,
    )
    from mysky.audio.models import _default_download, _safe_extract_tar_bz2

    # 1. [P1-4] SpectralDenoiser streaming at non-hop frame_ms=20 (320 samples, hop=256)
    #    never inserts mid-stream zero holes and stays finite across NaN/Inf inputs.
    dn = SpectralDenoiser(sample_rate=16000)
    t = np.arange(320 * 20, dtype=np.float32) / 16000.0
    sig = (0.20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    chunks = [dn.enhance(sig[i * 320 : (i + 1) * 320]) for i in range(20)]
    assert all(c.shape == (320,) for c in chunks)
    streamed = np.concatenate(chunks)
    # After 512-sample startup (256 priming + 256 OLA), every 64-sample slice has full energy.
    for off in range(512, streamed.size - 64, 64):
        sl_rms = float(np.sqrt(np.mean(streamed[off : off + 64] ** 2)))
        assert sl_rms > 0.10, f"unexpected mid-stream hole at sample {off}: rms={sl_rms}"

    # [P2-2] NaN / Inf sample must not poison SpectralDenoiser output or subsequent frames.
    bad_frame = np.full(512, np.nan, dtype=np.float32)
    bad_frame[0] = np.inf
    bad_frame[1] = -np.inf
    out_bad = dn.enhance(bad_frame)
    assert np.all(np.isfinite(out_bad))
    # Drain the 512-sample constant STFT+priming pipeline latency (sanitized zeros),
    # then verify subsequent clean speech emerges finite and unattenuated.
    out_drain = dn.enhance(sig[:512])
    out_after = dn.enhance(sig[512:1024])
    assert np.all(np.isfinite(out_drain))
    assert np.all(np.isfinite(out_after))
    assert float(np.sqrt(np.mean(out_after**2))) > 0.05

    # 2. [P1-4] GtcrnOnnxDenoiser streaming with non-divisor frame_shift=160 on 512-sample frames
    #    produces exact contiguous output with zero mid-stream holes.
    class _Shift160Gtcrn:
        frame_shift_in_samples = 160

        def __call__(self, samples: np.ndarray, sample_rate: int) -> SimpleNamespace:
            _ = sample_rate
            return SimpleNamespace(samples=(samples * 0.5).astype(np.float32), sample_rate=16000)

    gt = GtcrnOnnxDenoiser(
        "gtcrn_simple.onnx",
        sample_rate=16000,
        denoiser_factory=lambda **_kw: _Shift160Gtcrn(),
    )
    ramp = np.linspace(0.1, 0.9, 512 * 10, dtype=np.float32)
    gt_out = np.concatenate([gt.enhance(ramp[i * 512 : (i + 1) * 512]) for i in range(10)])
    assert gt_out.shape == ramp.shape
    # Constant 160-sample priming prefix, then exact contiguous 0.5 * ramp[:-160].
    assert np.allclose(gt_out[:160], 0.0)
    assert np.allclose(gt_out[160:], ramp[:-160] * 0.5, atol=1e-5)

    # 3. [P1-4] Silero VAD always receives native window_size (512 @ 16kHz, 256 @ 8kHz),
    #    even when AudioSettings.frame_ms=20 (frame_samples=320 / 160).
    seen_win_sizes: list[int] = []

    class _PassVad:
        def is_speech(self, _samples: np.ndarray) -> bool:
            return False

    def _capture_vad_factory(**kw: object) -> _PassVad:
        win_size = kw["window_size"]
        assert isinstance(win_size, int)
        seen_win_sizes.append(win_size)
        return _PassVad()

    build_audio_gate_pipeline(
        AudioSettings(
            sample_rate=16000,
            frame_ms=20,
            vad_model_path=str(tmp_path / "missing.onnx"),
            denoiser_model_path=str(tmp_path / "missing.onnx"),
        ),
        denoise_mode="off",
        vad_factory=_capture_vad_factory,
    )
    build_audio_gate_pipeline(
        AudioSettings(
            sample_rate=8000,
            frame_ms=20,
            vad_model_path=str(tmp_path / "missing.onnx"),
            denoiser_model_path=str(tmp_path / "missing.onnx"),
        ),
        denoise_mode="off",
        vad_factory=_capture_vad_factory,
    )
    assert seen_win_sizes == [512, 256]

    # 4. [P2-2] Runtime ONNX faults in SileroOnnxVad & GtcrnOnnxDenoiser degrade gracefully.
    class _CrashVad:
        def is_speech(self, _samples: np.ndarray) -> bool:
            raise RuntimeError("onnx crash")

    crash_vad = SileroOnnxVad("silero_vad.onnx", vad_factory=lambda **_kw: _CrashVad())
    assert crash_vad.probability(np.ones(512, dtype=np.float32) * 0.1) == 0.0

    class _CrashOnlineGtcrn:
        frame_shift_in_samples = 256

        def __call__(self, _samples: np.ndarray, _sr: int) -> SimpleNamespace:
            raise RuntimeError("onnx runtime boom")

    crash_gt = GtcrnOnnxDenoiser(
        "gtcrn_simple.onnx", denoiser_factory=lambda **_kw: _CrashOnlineGtcrn()
    )
    probe = np.ones(512, dtype=np.float32) * 0.25
    fallback_out = crash_gt.enhance(probe)
    assert fallback_out.shape == (512,)
    # Constant 1-hop (256-sample) startup latency precedes the fallback pass-through samples.
    assert np.allclose(fallback_out[:256], 0.0)
    assert np.allclose(fallback_out[256:], probe[:-256])

    # 5. [P2-2] Off-loop AudioStreamSession utterance_enhancer executes on a worker thread
    #    and falls back to original PCM on exception.
    enhancer_threads: list[int] = []
    seen_asr_pcms: list[bytes] = []

    class _OfflineMarkGtcrn:
        def __call__(self, samples: np.ndarray, _sr: int) -> SimpleNamespace:
            enhancer_threads.append(threading.get_ident())
            return SimpleNamespace(samples=(samples * 0.25).astype(np.float32), sample_rate=16000)

    gate_deferred, _ = build_audio_gate_pipeline(
        AudioSettings(
            vad_model_path=str(tmp_path / "missing.onnx"),
            denoiser_model_path=str(tmp_path / "missing.onnx"),
        ),
        denoise_mode="neural",
        defer_utterance_enhance=True,
        denoiser_factory=lambda **_kw: _OfflineMarkGtcrn(),
    )
    enhancer_fn = extract_utterance_enhancer(gate_deferred)
    assert enhancer_fn is not None

    class _RecAsr(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            _ = sample_rate
            seen_asr_pcms.append(pcm16)
            return "测试"

    async def _run_offloop() -> None:
        loop_tid = threading.get_ident()
        sent: list[dict[str, object]] = []
        flushed = asyncio.Event()

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)
            if msg.get("type") == "audio.flushed":
                flushed.set()

        raw_pcm = _sine_wave(440.0, 0.2, 0.2)
        sess = AudioStreamSession(
            send_json=_send,
            asr=_RecAsr(),
            sample_rate=16000,
            utterance_enhancer=enhancer_fn,
        )
        flushed.clear()
        await sess.emit(
            AudioEvent(kind="utterance_end", pcm16=raw_pcm, utterance_id=1), active=False
        )
        await sess.emit_flushed()
        await asyncio.wait_for(flushed.wait(), timeout=2.0)
        assert enhancer_threads and enhancer_threads[0] != loop_tid
        assert seen_asr_pcms and seen_asr_pcms[0] != raw_pcm

        # Failing enhancer falls back to original raw_pcm without crashing ASR.
        def _boom_enhancer(_pcm: bytes, _sr: int) -> bytes:
            raise RuntimeError("offline gtcrn failure")

        sess.set_utterance_enhancer(_boom_enhancer)
        flushed.clear()
        await sess.emit(
            AudioEvent(kind="utterance_end", pcm16=raw_pcm, utterance_id=2), active=False
        )
        await sess.emit_flushed()
        await asyncio.wait_for(flushed.wait(), timeout=2.0)
        await sess.close()
        assert len(seen_asr_pcms) == 2
        assert seen_asr_pcms[1] == raw_pcm

    asyncio.run(_run_offloop())

    # 6. [P2-3] Installer rejects HTTPS -> HTTP redirect downgrade and tar-bomb byte cap.
    from collections.abc import AsyncIterator

    class _DowngradeResp:
        def __init__(self) -> None:
            self.status_code = 200
            self.url = httpx.URL("http://insecure.example.invalid/model.onnx")
            self.headers: dict[str, str] = {}

        async def __aenter__(self) -> _DowngradeResp:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 1024) -> AsyncIterator[bytes]:
            _ = chunk_size
            yield b"abc"

    class _DowngradeClient:
        def __init__(self, **_kw: object) -> None:
            return None

        async def __aenter__(self) -> _DowngradeClient:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

        def stream(self, _method: str, _url: str) -> _DowngradeResp:
            return _DowngradeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _DowngradeClient)
    with pytest.raises(ValueError, match="non-HTTPS redirect"):
        _default_download("https://github.com/example/model.onnx", tmp_path / "dl.tmp")

    bomb_archive = tmp_path / "bomb.tar.bz2"
    big_file = tmp_path / "big.txt"
    big_file.write_bytes(b"0" * 4096)
    with tarfile.open(bomb_archive, "w:bz2") as tf:
        tf.add(big_file, arcname="dir/big.txt")
    with pytest.raises(ValueError, match="maximum allowed extracted size"):
        _safe_extract_tar_bz2(bomb_archive, tmp_path / "bomb_stage", max_extract_bytes=1024)


def test_rev3_variable_chunk_continuity_prehop_redirect_spectral_seed_and_health_recovery(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys
    import time
    from types import ModuleType, SimpleNamespace

    import httpx
    from fastapi.testclient import TestClient

    import mysky.audio.asr as asr_mod
    import mysky.audio.enhancer as enh_mod
    from mysky.audio import GtcrnOnnxDenoiser, SpectralDenoiser
    from mysky.audio.models import QWEN3_ASR_06B_ONNX_DIR_NAME, _default_download
    from mysky.config import AppSettings, AudioSettings
    from mysky.ui_server import create_ui_app

    # 1. [P2-1] Mid-stream chunk-size switch (512 -> 320 -> 173) produces ZERO mid-stream holes
    #    in both SpectralDenoiser and online GtcrnOnnxDenoiser (including 0-sample hop-1 warm-up).
    class _WarmupHopGtcrn:
        frame_shift_in_samples = 256

        def __init__(self) -> None:
            self._calls = 0

        def __call__(self, samples: np.ndarray, _sr: int) -> SimpleNamespace:
            self._calls += 1
            if self._calls == 1:
                return SimpleNamespace(samples=np.zeros(0, dtype=np.float32), sample_rate=16000)
            return SimpleNamespace(samples=(samples * 0.5).astype(np.float32), sample_rate=16000)

    sizes = [512] * 14 + [320] * 24
    total_n = sum(sizes) + 173
    t = np.arange(total_n, dtype=np.float32) / 16000.0
    sig = (0.20 * np.sin(2.0 * np.pi * 430.0 * t)).astype(np.float32)

    for denoiser in (
        SpectralDenoiser(sample_rate=16000),
        GtcrnOnnxDenoiser("gtcrn_simple.onnx", denoiser_factory=lambda **_kw: _WarmupHopGtcrn()),
    ):
        parts: list[np.ndarray] = []
        pos = 0
        for n in sizes:
            y = denoiser.enhance(sig[pos : pos + n])
            assert y.shape == (n,) and np.all(np.isfinite(y))
            parts.append(y)
            pos += n
        tail = denoiser.flush_tail(sig[pos:])
        assert tail.shape == (173,) and np.all(np.isfinite(tail))
        parts.append(tail)
        joined = np.concatenate(parts)
        gaps = [i for i in range(1024, joined.size - 300, 64) if not np.any(joined[i : i + 64])]
        assert gaps == [], f"unexpected mid-stream zero gap in {type(denoiser).__name__}: {gaps}"

    # 2. [P2-3 Rev 4] _default_download validates redirect target BEFORE issuing the next hop
    #    (mixed https -> http -> https issues ZERO http requests) and enforces redirect limit.
    real_async_client = httpx.AsyncClient
    for chain, expect_ok, expect_seen in (
        (["https", "https", "https"], True, ["https", "https", "https"]),
        (["https", "http", "https"], False, ["https"]),
        (["https", "http"], False, ["https"]),
        (["http"], False, []),
    ):
        seen: list[str] = []

        def _handle(
            request: httpx.Request,
            *,
            _chain: list[str] = chain,
            _seen: list[str] = seen,
        ) -> httpx.Response:
            idx = len(_seen)
            _seen.append(request.url.scheme)
            if idx + 1 < len(_chain):
                return httpx.Response(
                    302,
                    headers={"location": f"{_chain[idx + 1]}://test.invalid/hop{idx + 1}"},
                )
            return httpx.Response(200, content=b"payload")

        def _client_factory(
            _handler: object = _handle,
            **kw: object,
        ) -> httpx.AsyncClient:
            return real_async_client(transport=httpx.MockTransport(_handler), **kw)  # type: ignore[arg-type]

        out_path = tmp_path / f"dl_{'_'.join(chain)}.tmp"
        with monkeypatch.context() as mp:
            mp.setattr(httpx, "AsyncClient", _client_factory)
            if expect_ok:
                _default_download(f"{chain[0]}://test.invalid/hop0", out_path)
                assert out_path.read_bytes() == b"payload"
            else:
                with pytest.raises(ValueError, match="non-HTTPS"):
                    _default_download(f"{chain[0]}://test.invalid/hop0", out_path)
                assert not out_path.exists()
        assert seen == expect_seen

    def _loop_handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": str(request.url) + "x"})

    with monkeypatch.context() as mp:
        mp.setattr(
            httpx,
            "AsyncClient",
            lambda **kw: real_async_client(transport=httpx.MockTransport(_loop_handle), **kw),
        )
        with pytest.raises(ValueError, match="Too many redirects"):
            _default_download("https://test.invalid/loop", tmp_path / "loop.tmp")

    # 3. [Neon P2-2] SpectralDenoiser skips half-zero hop #1 when seeding broadband noise PSD so
    #    amp=0.020 (seed=42) converges to strong steady-state attenuation without freezing.
    rng = np.random.default_rng(42)
    noise = (0.020 * rng.standard_normal(16000)).astype(np.float32)
    sd = SpectralDenoiser(sample_rate=16000)
    out_chunks = [sd.enhance(noise[i : i + 512]) for i in range(0, noise.size, 512)]
    out_sig = np.concatenate(out_chunks)
    in_rms = float(np.sqrt(np.mean(noise[4096:] ** 2)))
    out_rms = float(np.sqrt(np.mean(out_sig[4096:] ** 2)))
    drop_msg = f"expected >=9 dB steady-state noise drop, got {out_rms / in_rms:.3f}"
    assert out_rms < 0.35 * in_rms, drop_msg

    # 4. Runtime prewarm/load failure updates /api/health `local_asr_ready` to False until files change.
    onnx_dir = _make_qwen3_onnx_dir(tmp_path / "models_health" / QWEN3_ASR_06B_ONNX_DIR_NAME)

    class _FailRec:
        @staticmethod
        def from_qwen3_asr(**_kw: object) -> object:
            raise IndexError("simulated_runtime_mismatch")

    fake_fail_sherpa = ModuleType("sherpa_onnx")
    fake_fail_sherpa.OfflineRecognizer = _FailRec  # type: ignore[attr-defined]
    with monkeypatch.context() as mp:
        mp.setattr(asr_mod, "is_apple_silicon", lambda: False)
        mp.setattr(enh_mod, "is_apple_silicon", lambda: False)
        mp.setattr(
            importlib.util, "find_spec", lambda name: object() if name == "sherpa_onnx" else None
        )
        mp.setitem(sys.modules, "sherpa_onnx", fake_fail_sherpa)
        ui_app = create_ui_app(
            AppSettings(
                audio=AudioSettings(
                    local_asr_model="qwen3_asr_06b", local_asr_model_dir=str(onnx_dir)
                )
            ),
            virtual_runtime=True,
            state_dir=tmp_path / "ui_health_state",
        )
        with TestClient(ui_app) as tc:
            hdrs = {"X-MySky-UI-Token": ui_app.state.mysky_ui_token}
            health_after: dict[str, object] = {}
            for _ in range(40):
                health_after = tc.get("/api/health", headers=hdrs).json()
                if health_after.get("local_asr_ready") is False:
                    break
                time.sleep(0.05)
            assert health_after["local_asr_ready"] is False
            caps_after = health_after["audio_capabilities"]
            assert isinstance(caps_after, dict) and caps_after["local_asr_ready"] is False
            # Re-writing merges.txt invalidates the cached load error so repaired files recover live.
            (onnx_dir / "tokenizer" / "merges.txt").write_text("a b\nc d\n", encoding="utf-8")
            assert tc.get("/api/health", headers=hdrs).json()["local_asr_ready"] is True


def _make_minimal_safetensors(payload_bytes: int = 64) -> bytes:
    import json
    import struct

    header = json.dumps(
        {"w": {"dtype": "F16", "shape": [payload_bytes // 2], "data_offsets": [0, payload_bytes]}}
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + (b"\x00" * payload_bytes)


def test_qwen3_asr_default_mlx_backend_installer_and_no_firered_download(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import importlib.util
    import json
    from types import SimpleNamespace

    import mysky.audio.asr as asr_mod
    import mysky.audio.enhancer as enh_mod
    from mysky.audio import (
        DEFAULT_QWEN3_ASR_HOTWORDS,
        GTCRN_DENOISER_URL,
        QWEN3_ASR_06B_DIR_NAME,
        QWEN3_ASR_17B_DIR_NAME,
        SILERO_VAD_URL,
        Qwen3MlxLocalASRBackend,
        build_local_asr_backend,
        coerce_local_asr_model,
        probe_local_asr_status,
        probe_local_audio_capabilities,
        public_local_audio_capabilities,
        resolve_local_qwen3_asr_dir,
        setup_local_voice_models,
    )
    from mysky.cli import build_parser
    from mysky.config import DEFAULT_LOCAL_ASR_MODEL, AudioSettings

    assert DEFAULT_LOCAL_ASR_MODEL == "qwen3_asr_06b"
    assert AudioSettings().local_asr_model == "qwen3_asr_06b"

    cache_root = tmp_path / "xdg" / "mysky" / "models"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(enh_mod, "is_apple_silicon", lambda: True)

    valid_st = _make_minimal_safetensors(128)
    dl_urls: list[str] = []

    def _fake_qwen3_download(url: str, dest_tmp: pathlib.Path) -> None:
        dl_urls.append(url)
        assert "fire-red" not in url.lower() and "firered" not in url.lower()
        if url == SILERO_VAD_URL:
            dest_tmp.write_bytes(b"v" * 120_000)
        elif url == GTCRN_DENOISER_URL:
            dest_tmp.write_bytes(b"g" * 60_000)
        elif url.endswith("/config.json"):
            is_17b = "1.7B" in url
            dest_tmp.write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_asr",
                        "quantization": {"bits": 4 if is_17b else 8},
                        "thinker_config": {
                            "text_config": {"hidden_size": 2048 if is_17b else 1024},
                            "audio_config": {"d_model": 1024 if is_17b else 896},
                        },
                    }
                ),
                encoding="utf-8",
            )
        elif url.endswith("/model.safetensors.index.json"):
            dest_tmp.write_text(
                json.dumps({"weight_map": {"w": "model.safetensors"}}),
                encoding="utf-8",
            )
        elif url.endswith("/model.safetensors"):
            dest_tmp.write_bytes(valid_st)
        else:
            dest_tmp.write_text("{}", encoding="utf-8")

    # 1. Default setup_local_voice_models downloads Qwen3-ASR-0.6B-8bit + VAD + GTCRN and NEVER FireRedASR2.
    summary = setup_local_voice_models(models_dir=cache_root, download_fn=_fake_qwen3_download)
    assert summary["ok"] is True
    assert summary["asr_model"] == "qwen3_asr_06b"
    assert summary["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
    assert "firered_asr2" not in summary["artifacts"]
    assert not any("fire-red" in u.lower() or "firered" in u.lower() for u in dl_urls)
    assert any("Qwen3-ASR-0.6B-8bit/resolve/main/model.safetensors" in u for u in dl_urls)

    # Re-run skips cleanly with zero downloads.
    dl_urls.clear()
    summary2 = setup_local_voice_models(models_dir=cache_root, download_fn=_fake_qwen3_download)
    assert summary2["artifacts"]["qwen3_asr_06b"]["status"] == "skipped"
    assert summary2["artifacts"]["silero_vad"]["status"] == "skipped"
    assert summary2["artifacts"]["gtcrn_denoiser"]["status"] == "skipped"
    assert dl_urls == []

    # Optional 1.7B modelscope source downloads ONLY 1.7B weights and NEVER FireRedASR2.
    dl_urls.clear()
    summary_17b = setup_local_voice_models(
        models_dir=cache_root,
        asr_model="qwen3_asr_17b",
        source="modelscope",
        skip_vad=True,
        skip_denoiser=True,
        download_fn=_fake_qwen3_download,
    )
    assert summary_17b["artifacts"]["qwen3_asr_17b"]["status"] == "downloaded"
    assert any(
        u
        == "https://modelscope.cn/models/mlx-community/Qwen3-ASR-1.7B-4bit/resolve/master/model.safetensors"
        for u in dl_urls
    )
    assert not any("fire-red" in u.lower() or "firered" in u.lower() for u in dl_urls)

    # 2. Variant discovery keeps 0.6B and 1.7B strictly distinct.
    dir_06 = resolve_local_qwen3_asr_dir("", model="qwen3_asr_06b")
    dir_17 = resolve_local_qwen3_asr_dir("", model="qwen3_asr_17b")
    assert dir_06 is not None and dir_06.name == QWEN3_ASR_06B_DIR_NAME
    assert dir_17 is not None and dir_17.name == QWEN3_ASR_17B_DIR_NAME

    # 3. Non-Apple-Silicon hosts without sherpa_onnx or qwen_asr default 0.6B to sherpa_onnx
    #    with local-asr install guidance (never MLX-only or FireRedASR2); 1.7B fails fast.
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(enh_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert asr_mod.resolve_qwen3_asr_engine("qwen3_asr_06b") == "sherpa_onnx"
    ok_non_mac, detail_non_mac = probe_local_asr_status("")
    assert ok_non_mac is False
    assert "sherpa-onnx" in detail_non_mac and "local-asr" in detail_non_mac
    assert "MLX" not in detail_non_mac and "firered_asr2" not in detail_non_mac
    caps_no_deps = probe_local_audio_capabilities(AudioSettings())
    assert caps_no_deps["local_asr_engine"] == "sherpa_onnx"
    assert caps_no_deps["local_asr_ready"] is False
    built_no_deps = asr_mod.build_local_asr_backend(AudioSettings())
    assert isinstance(built_no_deps, asr_mod.Qwen3OnnxLocalASRBackend)
    asyncio.run(built_no_deps.close())
    with pytest.raises(RuntimeError) as exc_info:
        setup_local_voice_models(models_dir=cache_root, asr_model="qwen3_asr_17b")
    err_17 = str(exc_info.value)
    assert "Apple Silicon" in err_17 and "Qwen3-ASR-0.6B" in err_17
    assert "local-asr-torch" not in err_17

    # 4. On Apple Silicon + mlx_audio installed (even WITHOUT sherpa_onnx!), Qwen3-ASR reports ready.
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(enh_mod, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "mlx_audio" else None,
    )
    assert probe_local_asr_status("") == (True, "files_present_unverified")
    caps_qwen = probe_local_audio_capabilities(AudioSettings())
    assert caps_qwen["local_asr_model"] == "qwen3_asr_06b"
    assert caps_qwen["local_asr_ready"] is True
    assert caps_qwen["sherpa_onnx_installed"] is False
    pub_qwen = public_local_audio_capabilities(AudioSettings())
    assert pub_qwen["local_asr_ready"] is True
    assert "Qwen3-ASR-0.6B" in pub_qwen["local_asr_hint"]

    # 5. Truncated safetensors shard (<16B) and optional sha256 mismatch are rejected & trigger reinstall.
    import hashlib

    shard_06 = dir_06 / "model.safetensors"
    shard_06.write_bytes(b"short")
    ok_trunc, detail_trunc = probe_local_asr_status("")
    assert ok_trunc is False
    assert "不完整" in detail_trunc
    dl_urls.clear()
    reinstalled = setup_local_voice_models(
        models_dir=cache_root,
        skip_vad=True,
        skip_denoiser=True,
        download_fn=_fake_qwen3_download,
    )
    assert reinstalled["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
    assert probe_local_asr_status("") == (True, "files_present_unverified")

    (dir_06 / "sha256sums.json").write_text(
        json.dumps({"model.safetensors": hashlib.sha256(valid_st).hexdigest()}), encoding="utf-8"
    )
    assert probe_local_asr_status("") == (True, "files_present_unverified")
    (dir_06 / "sha256sums.json").write_text(
        json.dumps({"model.safetensors": "0" * 64}), encoding="utf-8"
    )
    assert probe_local_asr_status("")[0] is False
    (dir_06 / "sha256sums.json").unlink()

    # 6. Qwen3MlxLocalASRBackend pins language="Chinese", merges hotwords, resamples, guards silence,
    #    redacts loader paths, and builds cleanly via build_local_asr_backend().
    seen_calls: list[dict[str, object]] = []

    class _FakeQwen3Model:
        def generate(self, audio: np.ndarray, **kwargs: object) -> object:
            seen_calls.append({"len": int(audio.size), **kwargs})
            return SimpleNamespace(text="<|zh|>打开 Google Chrome<unk>")

    async def _run_qwen3() -> None:
        backend = Qwen3MlxLocalASRBackend(
            model="qwen3_asr_06b",
            hotwords=("Cursor", "MySky"),
            model_loader=lambda path: (assert_path := path) and _FakeQwen3Model(),  # noqa: F841
        )
        try:
            await backend.ensure_ready()
            # Dead silence is gated BEFORE calling MLX generate().
            assert await backend.transcribe(bytes(16000)) == ""
            assert seen_calls == []
            # 48 kHz input is resampled to 16 kHz (0.25s = 4000 samples).
            t48 = np.arange(12000, dtype=np.float32) / 48000.0
            pcm48 = _pcm_from_float(0.15 * np.sin(2.0 * np.pi * 440.0 * t48))
            txt = await backend.transcribe(pcm48, sample_rate=48000)
            assert txt == "打开 Google Chrome"
            assert len(seen_calls) == 1
            call = seen_calls[0]
            assert call["len"] == 4000
            assert call["language"] == "Chinese"
            assert call["temperature"] == 0.0
            assert call["max_tokens"] == 256
            hw = call["hotwords"]
            assert isinstance(hw, list)
            assert "Cursor" in hw and DEFAULT_QWEN3_ASR_HOTWORDS[0] in hw
            assert hw.count("MySky") == 1
        finally:
            await backend.close()

        # Loader failure redacts local filesystem paths.
        broken = Qwen3MlxLocalASRBackend(
            model="qwen3_asr_06b",
            model_loader=lambda _p: (_ for _ in ()).throw(
                OSError("cannot mmap /secret/user/path/model.safetensors")
            ),
        )
        try:
            with pytest.raises(
                RuntimeError, match=r"本机 Qwen3-ASR-0\.6B 模型加载失败（OSError）"
            ) as ei:
                await broken.ensure_ready()
            assert "/secret/user/path" not in str(ei.value)
        finally:
            await broken.close()

    asyncio.run(_run_qwen3())

    built_default = build_local_asr_backend(AudioSettings())
    monkeypatch.setenv("MYSKY_LOCAL_ASR_MODEL", "firered_asr2")
    migrated_env_cfg = AudioSettings.from_env()
    assert migrated_env_cfg.local_asr_model == "qwen3_asr_06b"
    built_legacy = build_local_asr_backend(migrated_env_cfg)
    assert isinstance(built_default, Qwen3MlxLocalASRBackend)
    assert built_default.model == "qwen3_asr_06b"
    assert isinstance(built_legacy, Qwen3MlxLocalASRBackend)
    assert built_legacy.model == "qwen3_asr_06b"
    assert coerce_local_asr_model("firered_asr2") == "qwen3_asr_06b"
    assert coerce_local_asr_model("firered_asr2_ctc") == "qwen3_asr_06b"
    assert coerce_local_asr_model("sensevoice") == "qwen3_asr_06b"
    assert coerce_local_asr_model("qwen3_asr_0_6b_pt") == "qwen3_asr_06b"
    asyncio.run(built_default.close())
    asyncio.run(built_legacy.close())

    # 7. CLI `mysky setup-voice` parses active --asr-model values and rejects retired firered_asr2.
    parsed_default = build_parser().parse_args(["setup-voice"])
    assert parsed_default.asr_model is None
    assert parsed_default.source == "huggingface"
    parsed_17b = build_parser().parse_args(
        ["setup-voice", "--asr-model", "qwen3_asr_17b", "--source", "modelscope"]
    )
    assert parsed_17b.asr_model == "qwen3_asr_17b"
    assert parsed_17b.source == "modelscope"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["setup-voice", "--asr-model", "firered_asr2"])


def test_qwen3_asr_strict_safetensors_symlink_variant_and_atomic_install(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import concurrent.futures
    import json
    import os
    import struct
    import sys
    import threading
    import types

    import mysky.audio.asr as asr_mod
    import mysky.audio.models as models_mod
    from mysky.audio import (
        QWEN3_ASR_06B_DIR_NAME,
        QWEN3_ASR_17B_DIR_NAME,
        Qwen3MlxLocalASRBackend,
        local_asr_model_fingerprint,
        probe_local_asr_status,
        resolve_local_qwen3_asr_dir,
        setup_local_voice_models,
    )

    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)

    def _st_blob(header_obj: dict[str, object] | bytes, payload: bytes) -> bytes:
        raw_hdr = (
            header_obj
            if isinstance(header_obj, bytes)
            else json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        )
        return struct.pack("<Q", len(raw_hdr)) + raw_hdr + payload

    def _make_qwen3_dir(
        root: pathlib.Path,
        *,
        cfg: dict[str, object],
        shards: dict[str, bytes],
        weight_map: dict[str, str] | None = None,
    ) -> pathlib.Path:
        root.mkdir(parents=True, exist_ok=True)
        for fname in asr_mod.QWEN3_ASR_METADATA_FILES:
            (root / fname).write_text("{}", encoding="utf-8")
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        for sname, sbytes in shards.items():
            (root / sname).write_bytes(sbytes)
        if weight_map is not None:
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )
        return root

    # 1. Multi-shard weight_map manifest validation & duplicate JSON key rejection.
    shard_a = _st_blob({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"aaaa")
    shard_b = _st_blob({"b": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"bbbb")
    cfg_06 = {
        "model_type": "qwen3_asr",
        "quantization": {"bits": 8},
        "thinker_config": {"text_config": {"hidden_size": 1024}},
    }
    cfg_17 = {
        "model_type": "qwen3_asr",
        "quantization": {"bits": 4},
        "thinker_config": {"text_config": {"hidden_size": 2048}},
    }

    ok_two = _make_qwen3_dir(
        tmp_path / "two_ok",
        cfg=cfg_06,
        shards={"p1.safetensors": shard_a, "p2.safetensors": shard_b},
        weight_map={"a": "p1.safetensors", "b": "p2.safetensors"},
    )
    assert asr_mod._inspect_qwen3_asr_dir(ok_two, model="qwen3_asr_06b")[0] is True

    # Multishard fingerprint changes when ONLY the 2nd shard changes.
    fp_before = local_asr_model_fingerprint(str(ok_two), model="qwen3_asr_06b")
    (ok_two / "p2.safetensors").write_bytes(
        _st_blob({"b": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, b"12345678")
    )
    fp_after = local_asr_model_fingerprint(str(ok_two), model="qwen3_asr_06b")
    assert fp_before is not None and fp_after is not None and fp_before != fp_after

    # Duplicate JSON key or missing shard in index.json fails cleanly.
    dup_idx = _make_qwen3_dir(
        tmp_path / "dup_idx",
        cfg=cfg_06,
        shards={"model.safetensors": shard_a},
    )
    (dup_idx / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "model.safetensors", "a": "model.safetensors"}}',
        encoding="utf-8",
    )
    assert asr_mod._inspect_qwen3_asr_dir(dup_idx, model="qwen3_asr_06b")[0] is False

    missing_shard = _make_qwen3_dir(
        tmp_path / "missing_shard",
        cfg=cfg_06,
        shards={"p1.safetensors": shard_a},
        weight_map={"a": "p1.safetensors", "b": "p2.safetensors"},
    )
    assert asr_mod._inspect_qwen3_asr_dir(missing_shard, model="qwen3_asr_06b")[0] is False

    # 3. Symlink containment: all escaping file symlinks AND root directory symlinks are rejected.
    can_symlink = True
    probe_target = tmp_path / "_symlink_probe_target"
    probe_link = tmp_path / "_symlink_probe_link"
    probe_target.write_text("ok", encoding="utf-8")
    try:
        probe_link.symlink_to(probe_target)
    except OSError as exc:
        if sys.platform == "win32" and getattr(exc, "winerror", None) == 1314:
            can_symlink = False
        else:
            raise
    finally:
        probe_link.unlink(missing_ok=True)
        probe_target.unlink(missing_ok=True)

    if can_symlink:
        for escaped in (
            "config.json",
            "vocab.json",
            "model.safetensors.index.json",
            "model.safetensors",
        ):
            sym_case = _make_qwen3_dir(
                tmp_path / f"esc_{escaped}",
                cfg=cfg_06,
                shards={"model.safetensors": shard_a},
                weight_map={"a": "model.safetensors"},
            )
            outside = tmp_path / f"outside_{escaped}"
            (sym_case / escaped).rename(outside)
            (sym_case / escaped).symlink_to(outside)
            assert asr_mod._inspect_qwen3_asr_dir(sym_case, model="qwen3_asr_06b")[0] is False

        real_dir = _make_qwen3_dir(
            tmp_path / "real_06b_dir",
            cfg=cfg_06,
            shards={"model.safetensors": shard_a},
            weight_map={"a": "model.safetensors"},
        )
        symlink_cache = tmp_path / "symlink_cache"
        symlink_cache.mkdir()
        dir_symlink = symlink_cache / QWEN3_ASR_06B_DIR_NAME
        dir_symlink.symlink_to(real_dir)
        assert asr_mod._inspect_qwen3_asr_dir(dir_symlink, model="qwen3_asr_06b")[0] is False
        assert resolve_local_qwen3_asr_dir(str(symlink_cache), model="qwen3_asr_06b") is None

    # 4. Variant identity check when MYSKY_LOCAL_ASR_MODEL_DIR points directly to one variant.
    dir_06 = _make_qwen3_dir(
        tmp_path / QWEN3_ASR_06B_DIR_NAME,
        cfg=cfg_06,
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    dir_17 = _make_qwen3_dir(
        tmp_path / QWEN3_ASR_17B_DIR_NAME,
        cfg=cfg_17,
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        asr_mod.importlib.util, "find_spec", lambda name: object() if name == "mlx_audio" else None
    )
    ok_mm_1, msg_mm_1 = probe_local_asr_status(str(dir_06), model="qwen3_asr_17b")
    assert ok_mm_1 is False and "不匹配" in msg_mm_1 and str(tmp_path) not in msg_mm_1
    ok_mm_2, msg_mm_2 = probe_local_asr_status(str(dir_17), model="qwen3_asr_06b")
    assert ok_mm_2 is False and "不匹配" in msg_mm_2 and str(tmp_path) not in msg_mm_2

    # Architecture hidden_size=1024 takes precedence over custom quant bits=4.
    custom_06_4bit = _make_qwen3_dir(
        tmp_path / "custom_06_4bit",
        cfg={
            "model_type": "qwen3_asr",
            "quantization": {"bits": 4},
            "thinker_config": {"text_config": {"hidden_size": 1024}},
        },
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    assert asr_mod._inspect_qwen3_asr_dir(custom_06_4bit, model="qwen3_asr_06b")[0] is True
    assert asr_mod._inspect_qwen3_asr_dir(custom_06_4bit, model="qwen3_asr_17b")[0] is False

    # Backend ensure_ready rejects mismatched single dir before invoking loader.
    loader_called: list[str] = []

    async def _check_backend_mismatch_and_mlx_close() -> None:
        mismatch_backend = Qwen3MlxLocalASRBackend(
            model="qwen3_asr_17b",
            model_dir=str(dir_06),
            model_loader=lambda p: loader_called.append(p) or object(),
        )
        try:
            with pytest.raises(RuntimeError, match="不匹配"):
                await mismatch_backend.ensure_ready()
            assert loader_called == []
        finally:
            await mismatch_backend.close()

        # Qwen3MlxLocalASRBackend.close() clears recognizer, ready flag, and calls mx.clear_cache().
        cleared: list[bool] = []
        fake_mlx = types.ModuleType("mlx")
        fake_mx = types.ModuleType("mlx.core")
        fake_mx.synchronize = lambda: None  # type: ignore[attr-defined]
        fake_mx.clear_cache = lambda: cleared.append(True)  # type: ignore[attr-defined]
        fake_ma = types.ModuleType("mlx_audio")
        fake_ma_stt = types.ModuleType("mlx_audio.stt")
        fake_ma_utils = types.ModuleType("mlx_audio.stt.utils")

        class _DummyMlxModel:
            def generate(self, *_a: object, **_kw: object) -> str:
                return ""

        fake_ma_utils.load_model = lambda _p: _DummyMlxModel()  # type: ignore[attr-defined]
        fake_mods = {
            "mlx": fake_mlx,
            "mlx.core": fake_mx,
            "mlx_audio": fake_ma,
            "mlx_audio.stt": fake_ma_stt,
            "mlx_audio.stt.utils": fake_ma_utils,
        }
        with monkeypatch.context() as mp:
            for mod_name, mod_obj in fake_mods.items():
                mp.setitem(sys.modules, mod_name, mod_obj)
            mlx_backend = Qwen3MlxLocalASRBackend(model="qwen3_asr_06b", model_dir=str(dir_06))
            await mlx_backend.ensure_ready()
            assert mlx_backend._ready is True and mlx_backend._recognizer is not None
            await mlx_backend.close()
            assert mlx_backend._ready is False
            assert mlx_backend._recognizer is None
            assert mlx_backend._mx_module is None
            assert cleared == [True]

    asyncio.run(_check_backend_mismatch_and_mlx_close())

    # 5. Hidden .stage / .backup directories are excluded from discovery.
    hidden_root = tmp_path / "hidden_scan"
    _make_qwen3_dir(
        hidden_root / ".qwen3_asr_06b-stage.tmp123",
        cfg=cfg_06,
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    _make_qwen3_dir(
        hidden_root / ".qwen3_asr_06b-backup.tmp456",
        cfg=cfg_06,
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    assert resolve_local_qwen3_asr_dir(str(hidden_root), model="qwen3_asr_06b") is None

    # 6. Non-dir target cleanup (regular file and symlink) + concurrent installer serialization.
    def _dl_for_tag(tag: str) -> models_mod.DownloadFn:
        def _dl(url: str, dest: pathlib.Path) -> None:
            name = url.rsplit("/", 1)[-1]
            if name == "config.json":
                dest.write_text(json.dumps({**cfg_06, "tag": tag}), encoding="utf-8")
            elif name == "model.safetensors.index.json":
                dest.write_text(
                    json.dumps({"weight_map": {"a": "model.safetensors"}}),
                    encoding="utf-8",
                )
            elif name == "model.safetensors":
                dest.write_bytes(shard_a)
            else:
                dest.write_text("{}", encoding="utf-8")

        return _dl

    for kind in ("file", "symlink") if can_symlink else ("file",):
        dest_root = tmp_path / f"nondir_{kind}"
        dest_root.mkdir()
        target_slot = dest_root / QWEN3_ASR_06B_DIR_NAME
        ext_dir = dest_root / "external_keep"
        if kind == "file":
            target_slot.write_bytes(b"not-a-dir")
        else:
            _make_qwen3_dir(
                ext_dir,
                cfg={**cfg_06, "tag": "external"},
                shards={"model.safetensors": shard_a},
                weight_map={"a": "model.safetensors"},
            )
            target_slot.symlink_to(ext_dir)
        res = setup_local_voice_models(
            models_dir=dest_root,
            skip_vad=True,
            skip_denoiser=True,
            force=True,
            download_fn=_dl_for_tag("fresh"),
        )
        assert res["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
        assert [p.name for p in dest_root.iterdir() if p.name.startswith(".")] == []
        assert (
            json.loads((target_slot / "config.json").read_text(encoding="utf-8"))["tag"] == "fresh"
        )
        if kind == "symlink":
            assert (
                json.loads((ext_dir / "config.json").read_text(encoding="utf-8"))["tag"]
                == "external"
            )

    # Concurrent writers targeting the same model serialize cleanly with zero orphan backups.
    conc_root = tmp_path / "concurrent_install"
    conc_target = conc_root / QWEN3_ASR_06B_DIR_NAME
    _make_qwen3_dir(
        conc_target,
        cfg={**cfg_06, "tag": "initial"},
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    in_gap = threading.Event()
    release_gap = threading.Event()
    real_replace = os.replace

    def _paused_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        real_replace(src, dst)
        if pathlib.Path(src) == conc_target and not in_gap.is_set():
            in_gap.set()
            release_gap.wait(5.0)

    monkeypatch.setattr(models_mod, "_INSTALL_LOCK_TIMEOUT_S", 0.3)
    with (
        monkeypatch.context() as mp,
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
    ):
        mp.setattr(os, "replace", _paused_replace)
        fut_a = pool.submit(
            setup_local_voice_models,
            models_dir=conc_root,
            skip_vad=True,
            skip_denoiser=True,
            force=True,
            download_fn=_dl_for_tag("writer_a"),
        )
        assert in_gap.wait(3.0)
        assert resolve_local_qwen3_asr_dir(str(conc_root), model="qwen3_asr_06b") is None
        fut_b = pool.submit(
            setup_local_voice_models,
            models_dir=conc_root,
            skip_vad=True,
            skip_denoiser=True,
            force=True,
            download_fn=_dl_for_tag("writer_b"),
        )
        with pytest.raises(BlockingIOError):
            fut_b.result(timeout=3.0)
        release_gap.set()
        res_a = fut_a.result(timeout=3.0)
    assert res_a["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
    assert [p.name for p in conc_root.iterdir() if p.name.startswith(".")] == []
    assert (
        json.loads((conc_target / "config.json").read_text(encoding="utf-8"))["tag"] == "writer_a"
    )

    # 7. Extra visible *.safetensors files (truncated, symlink, duplicate key) must fail
    #    inspection, invalidate the fingerprint, and be repaired by ordinary force=False install.
    for extra_kind in (
        ("truncated", "extra_link", "duplicate") if can_symlink else ("truncated", "duplicate")
    ):
        extra_root = tmp_path / f"extra_{extra_kind}"
        extra_target = extra_root / QWEN3_ASR_06B_DIR_NAME
        _make_qwen3_dir(
            extra_target,
            cfg={**cfg_06, "tag": "before"},
            shards={"model.safetensors": shard_a},
            weight_map={"a": "model.safetensors"},
        )
        fp_clean = local_asr_model_fingerprint(str(extra_root), model="qwen3_asr_06b")
        stale = extra_target / "stale.safetensors"
        ext_blob = extra_root / "outside_extra.safetensors"
        if extra_kind == "truncated":
            stale.write_bytes(b"short")
        elif extra_kind == "extra_link":
            ext_blob.write_bytes(shard_b)
            stale.symlink_to(ext_blob)
        else:
            stale.write_bytes(shard_a)

        assert asr_mod._inspect_qwen3_asr_dir(extra_target, model="qwen3_asr_06b")[0] is False
        fp_dirty = local_asr_model_fingerprint(str(extra_root), model="qwen3_asr_06b")
        assert fp_clean is not None and fp_dirty is not None and fp_dirty != fp_clean

        repaired = setup_local_voice_models(
            models_dir=extra_root,
            skip_vad=True,
            skip_denoiser=True,
            force=False,
            download_fn=_dl_for_tag("repaired"),
        )
        assert repaired["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
        assert not stale.exists() and not stale.is_symlink()
        assert asr_mod._inspect_qwen3_asr_dir(extra_target, model="qwen3_asr_06b")[0] is True
        if extra_kind == "extra_link":
            assert ext_blob.read_bytes() == shard_b

    # Bracketed directory path (`cache[v2]`) is handled without glob wildcard bugs.
    bracket_root = tmp_path / "cache[v2]"
    bracket_target = bracket_root / QWEN3_ASR_06B_DIR_NAME
    _make_qwen3_dir(
        bracket_target,
        cfg=cfg_06,
        shards={"model.safetensors": shard_a},
        weight_map={"a": "model.safetensors"},
    )
    assert asr_mod._inspect_qwen3_asr_dir(bracket_target, model="qwen3_asr_06b")[0] is True


def test_qwen3_asr_cross_platform_sherpa_onnx_backend_and_security(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import importlib.util
    import io
    import json
    import sys
    import tarfile
    from types import ModuleType, SimpleNamespace

    import mysky.audio.asr as asr_mod
    import mysky.audio.enhancer as enh_mod
    from mysky.audio import (
        DEFAULT_QWEN3_ASR_HOTWORDS,
        GTCRN_DENOISER_URL,
        QWEN3_ASR_06B_ONNX_DIR_NAME,
        QWEN3_ASR_06B_ONNX_URL,
        SILERO_VAD_URL,
        Qwen3OnnxLocalASRBackend,
        build_local_asr_backend,
        local_asr_model_fingerprint,
        probe_local_asr_status,
        probe_local_audio_capabilities,
        public_local_audio_capabilities,
        resolve_local_qwen3_onnx_files,
        resolve_qwen3_asr_engine,
        setup_local_voice_models,
    )
    from mysky.cli import build_parser
    from mysky.config import AudioSettings

    cache_root = tmp_path / "xdg" / "mysky" / "models"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("MYSKY_QWEN3_ASR_BACKEND", raising=False)
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(enh_mod, "is_apple_silicon", lambda: False)

    # 1. Non-Apple-Silicon default 0.6B uses sherpa-onnx ONNX; 1.7B is unsupported.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "sherpa_onnx" else None,
    )
    assert resolve_qwen3_asr_engine("qwen3_asr_06b") == "sherpa_onnx"
    assert resolve_qwen3_asr_engine("qwen3_asr_17b") == "unsupported"
    assert probe_local_asr_status("", model="qwen3_asr_06b")[0] is False
    ok_17_unsup, detail_17 = probe_local_asr_status("", model="qwen3_asr_17b")
    assert ok_17_unsup is False
    assert "Apple Silicon" in detail_17 and "Qwen3-ASR-0.6B" in detail_17
    assert "local-asr-torch" not in detail_17

    onnx_urls: list[str] = []

    def _write_fake_qwen3_onnx_tar(
        dest: pathlib.Path,
        *,
        tag: str = "v1",
        file_bytes: int = 1_050_000,
    ) -> None:
        blob = _make_minimal_onnx_bytes(file_bytes)
        with tarfile.open(dest, "w:bz2") as tf:
            entries: list[tuple[str, bytes]] = [
                (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/conv_frontend.onnx", blob),
                (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/encoder.int8.onnx", blob),
                (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/decoder.int8.onnx", blob),
                (
                    f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/vocab.json",
                    json.dumps({"tag": tag}).encode("utf-8"),
                ),
                (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/merges.txt", b"a b\n"),
                (
                    f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/tokenizer_config.json",
                    json.dumps({"model_max_length": 512}).encode("utf-8"),
                ),
            ]
            for name, payload in entries:
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))

    def _fake_onnx_dl(url: str, dest: pathlib.Path) -> None:
        onnx_urls.append(url)
        if url == QWEN3_ASR_06B_ONNX_URL:
            _write_fake_qwen3_onnx_tar(dest, tag="v1")
        elif url == SILERO_VAD_URL:
            dest.write_bytes(b"v" * 120_000)
        elif url == GTCRN_DENOISER_URL:
            dest.write_bytes(b"g" * 60_000)
        else:
            raise AssertionError(f"Unexpected download URL: {url}")

    summary_onnx = setup_local_voice_models(models_dir=cache_root, download_fn=_fake_onnx_dl)
    assert summary_onnx["ok"] is True
    assert summary_onnx["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
    assert summary_onnx["artifacts"]["qwen3_asr_06b"]["engine"] == "sherpa_onnx"
    assert QWEN3_ASR_06B_ONNX_URL in onnx_urls

    # Re-run skips cleanly.
    onnx_urls.clear()
    summary_onnx_skip = setup_local_voice_models(models_dir=cache_root, download_fn=_fake_onnx_dl)
    assert summary_onnx_skip["artifacts"]["qwen3_asr_06b"]["status"] == "skipped"
    assert onnx_urls == []

    onnx_files = resolve_local_qwen3_onnx_files("")
    assert onnx_files is not None
    assert probe_local_asr_status("", model="qwen3_asr_06b") == (True, "ok")
    caps_onnx = probe_local_audio_capabilities(AudioSettings())
    assert caps_onnx["local_asr_ready"] is True
    assert caps_onnx["local_asr_engine"] == "sherpa_onnx"
    pub_onnx = public_local_audio_capabilities(AudioSettings())
    assert pub_onnx["local_asr_ready"] is True
    assert "sherpa-onnx INT8" in pub_onnx["local_asr_hint"]

    # Incomplete archive (<1MB weight) raises ValueError & preserves valid cache intact.
    def _bad_small_dl(url: str, dest: pathlib.Path) -> None:
        assert url == QWEN3_ASR_06B_ONNX_URL
        _write_fake_qwen3_onnx_tar(dest, tag="bad", file_bytes=4096)

    with pytest.raises(ValueError, match="completeness"):
        setup_local_voice_models(
            models_dir=cache_root,
            skip_vad=True,
            skip_denoiser=True,
            force=True,
            download_fn=_bad_small_dl,
        )
    assert json.loads((onnx_files[3] / "vocab.json").read_text(encoding="utf-8")) == {"tag": "v1"}
    assert probe_local_asr_status("", model="qwen3_asr_06b") == (True, "ok")

    # Truncated ONNX file (<1MB) invalidates fingerprint, fails probe, and repairs via force=False.
    fp1 = local_asr_model_fingerprint("", model="qwen3_asr_06b")
    onnx_files[2].write_bytes(b"D" * 4096)
    fp2 = local_asr_model_fingerprint("", model="qwen3_asr_06b")
    assert fp1 is not None and fp2 is not None and fp1 != fp2
    ok_trunc, detail_trunc = probe_local_asr_status("", model="qwen3_asr_06b")
    assert ok_trunc is False and "不完整" in detail_trunc
    repaired_onnx = setup_local_voice_models(
        models_dir=cache_root,
        skip_vad=True,
        skip_denoiser=True,
        download_fn=_fake_onnx_dl,
    )
    assert repaired_onnx["artifacts"]["qwen3_asr_06b"]["status"] == "downloaded"
    assert probe_local_asr_status("", model="qwen3_asr_06b") == (True, "ok")

    # Tar path-traversal attack is rejected before extracting any file outside staging.
    evil_archive = tmp_path / "evil_onnx.tar.bz2"
    evil_payload = tmp_path / "evil_onnx.txt"
    evil_payload.write_text("bad", encoding="utf-8")
    with tarfile.open(evil_archive, "w:bz2") as tf:
        tf.add(evil_payload, arcname="../escaped_onnx.txt")
    with pytest.raises(ValueError, match="Unsafe path-traversal"):
        setup_local_voice_models(
            models_dir=tmp_path / "evil_onnx_root",
            asr_model="qwen3_asr_06b",
            skip_vad=True,
            skip_denoiser=True,
            download_fn=lambda _u, d: d.write_bytes(evil_archive.read_bytes()),
        )
    assert not (tmp_path / "escaped_onnx.txt").exists()

    # Empty vocab.json or whitespace-only merges.txt is rejected.
    orig_vocab = (onnx_files[3] / "vocab.json").read_bytes()
    orig_merges = (onnx_files[3] / "merges.txt").read_bytes()
    (onnx_files[3] / "vocab.json").write_text("{}", encoding="utf-8")
    assert asr_mod._inspect_qwen3_onnx_files(*onnx_files)[0] is False
    (onnx_files[3] / "vocab.json").write_bytes(orig_vocab)
    (onnx_files[3] / "merges.txt").write_text("   \n\t\n", encoding="utf-8")
    assert asr_mod._inspect_qwen3_onnx_files(*onnx_files)[0] is False
    (onnx_files[3] / "merges.txt").write_bytes(orig_merges)
    assert asr_mod._inspect_qwen3_onnx_files(*onnx_files) == (True, "ok")

    # Qwen3OnnxLocalASRBackend merges hotwords, guards silence, redacts paths, and checks version.
    onnx_calls: list[dict[str, object]] = []

    class _FakeOnnxStream:
        def __init__(self) -> None:
            self.samples: list[tuple[int, int]] = []
            self.result = SimpleNamespace(text="<|zh|>打开 Chrome<unk>")

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            self.samples.append((sr, int(samples.size)))

    class _FakeOnnxRec:
        def create_stream(self) -> _FakeOnnxStream:
            return _FakeOnnxStream()

        def decode_stream(self, stream: _FakeOnnxStream) -> None:
            onnx_calls.append({"decoded": stream.samples[-1]})

    def _fake_onnx_factory(**kwargs: object) -> _FakeOnnxRec:
        onnx_calls.append({"factory": kwargs})
        return _FakeOnnxRec()

    async def _run_onnx_backend() -> None:
        backend = Qwen3OnnxLocalASRBackend(
            hotwords=("Cursor", "MySky"),
            recognizer_factory=_fake_onnx_factory,
        )
        try:
            await backend.ensure_ready()
            assert await backend.transcribe(bytes(16000)) == ""
            t48 = np.arange(12000, dtype=np.float32) / 48000.0
            pcm48 = _pcm_from_float(0.15 * np.sin(2.0 * np.pi * 440.0 * t48))
            assert await backend.transcribe(pcm48, sample_rate=48000) == "打开 Chrome"
            factory_kw = onnx_calls[0]["factory"]
            assert isinstance(factory_kw, dict)
            assert "Cursor" in str(factory_kw["hotwords"])
            assert DEFAULT_QWEN3_ASR_HOTWORDS[0] in str(factory_kw["hotwords"])
            assert onnx_calls[1]["decoded"] == (48000, 12000)
        finally:
            await backend.close()

        broken_onnx = Qwen3OnnxLocalASRBackend(
            recognizer_factory=lambda **_kw: (_ for _ in ()).throw(
                RuntimeError("bad /secret/path/decoder.int8.onnx")
            )
        )
        try:
            with pytest.raises(
                RuntimeError, match=r"本机 Qwen3-ASR-0\.6B \(ONNX\) 模型加载失败（RuntimeError）"
            ) as ei:
                await broken_onnx.ensure_ready()
            assert "/secret/path" not in str(ei.value)
        finally:
            await broken_onnx.close()

        fake_old = ModuleType("sherpa_onnx")
        fake_old.OfflineRecognizer = SimpleNamespace()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_old)
        old_backend = Qwen3OnnxLocalASRBackend()
        try:
            with pytest.raises(RuntimeError, match="版本过旧"):
                await old_backend.ensure_ready()
        finally:
            await old_backend.close()

    asyncio.run(_run_onnx_backend())
    built_06 = build_local_asr_backend(AudioSettings())
    assert isinstance(built_06, Qwen3OnnxLocalASRBackend)
    asyncio.run(built_06.close())

    parsed_cli = build_parser().parse_args(
        ["setup-voice", "--models-dir", str(cache_root), "--skip-vad", "--skip-denoiser", "--force"]
    )
    assert parsed_cli.command == "setup-voice"
    assert (
        parsed_cli.skip_vad is True
        and parsed_cli.skip_denoiser is True
        and parsed_cli.force is True
    )


def test_p0_neural_vad_tail_continuity_release_window_and_partial_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.audio import apply_voice_sensitivity

    # 1. Defaults & env parsing for silence_release_frames (32) and partial_window_seconds (12.0).
    defaults = AudioSettings()
    assert defaults.silence_release_frames == 32
    assert defaults.partial_window_seconds == 12.0
    for sens in ("high", "balanced", "strict"):
        eff = apply_voice_sensitivity(defaults, sens, is_neural_vad=True)
        assert eff.silence_release_frames == 32

    monkeypatch.setenv("MYSKY_SILENCE_RELEASE_FRAMES", "40")
    monkeypatch.setenv("MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS", "18.5")
    env_cfg = AudioSettings.from_env()
    assert env_cfg.silence_release_frames == 40
    assert env_cfg.partial_window_seconds == 18.5

    monkeypatch.setenv("MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS", "1.0")
    assert AudioSettings.from_env().partial_window_seconds == 4.0
    monkeypatch.setenv("MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS", "99.0")
    assert AudioSettings.from_env().partial_window_seconds == 30.0
    monkeypatch.setenv("MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS", "nan")
    with pytest.raises(ValueError, match="MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS"):
        AudioSettings.from_env()
    monkeypatch.delenv("MYSKY_SILENCE_RELEASE_FRAMES", raising=False)
    monkeypatch.delenv("MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS", raising=False)

    # 2. Neural VAD protects quiet word tails (rms=0.008, vad_prob=0.65) while in_speech and not TTS,
    #    yet preserves strict rms_floor at onset and whenever tts_active=True.
    class _FixedNeuralVad:
        is_neural: bool = True

        def __init__(self, prob: float = 0.65) -> None:
            self.prob = prob

        def probability(self, _frame_f32: np.ndarray) -> float:
            return self.prob

    quiet_tail = _sine_wave(440.0, 0.032, 0.0113)  # RMS ~0.008 (< 0.012 onset floor, > 0.006 tail)
    normal_speech = _sine_wave(440.0, 0.032, 0.025)  # RMS ~0.0177 (> 0.012 onset floor)

    vad = _FixedNeuralVad(0.65)
    onset_pipe = AudioGatePipeline(AudioSettings(vad_threshold=0.50), vad=vad, active=False)
    # Onset MUST reject rms=0.008 even with neural VAD prob=0.65.
    assert onset_pipe.push_pcm16(quiet_tail * 6) == []
    assert onset_pipe._in_speech is False

    # After entering speech (even with elevated indoor noise floor 0.006), quiet tails stay voiced!
    tail_pipe = AudioGatePipeline(AudioSettings(vad_threshold=0.50), vad=vad, active=True)
    tail_pipe._noise_floor = 0.006
    start_evs = tail_pipe.push_pcm16(normal_speech * 5)
    assert any(ev.kind == "barge_in" for ev in start_evs)
    assert tail_pipe._in_speech is True
    # 40 frames (1.28s) of quiet tails MUST keep utterance alive without splitting or firing barge_in.
    tail_evs = tail_pipe.push_pcm16(quiet_tail * 40)
    assert not any(ev.kind in {"utterance_end", "barge_in"} for ev in tail_evs)
    assert tail_pipe._silence_streak == 0

    # A 0.8s (25-frame) true pause does NOT split; resuming speech does NOT re-trigger barge_in.
    vad.prob = 0.05
    pause_evs = tail_pipe.push_pcm16(bytes(25 * 1024))
    assert not any(ev.kind == "utterance_end" for ev in pause_evs)
    vad.prob = 0.65
    resume_evs = tail_pipe.push_pcm16(normal_speech * 5)
    assert not any(ev.kind == "barge_in" for ev in resume_evs)

    # A >1.05s (34-frame) silence releases cleanly.
    vad.prob = 0.05
    rel_evs = tail_pipe.push_pcm16(bytes(34 * 1024))
    assert [ev.kind for ev in rel_evs if ev.kind == "utterance_end"] == ["utterance_end"]

    # When tts_active=True, soft tails (rms=0.008) MUST NOT bypass the echo guard!
    vad.prob = 0.65
    tts_pipe = AudioGatePipeline(
        AudioSettings(vad_threshold=0.50), vad=vad, active=True, tts_active=True
    )
    strong_barge = _sine_wave(440.0, 0.032, 0.030)  # RMS ~0.0212 > 0.0162 TTS floor
    assert any(ev.kind == "barge_in" for ev in tts_pipe.push_pcm16(strong_barge * 5))
    tts_tail_evs = tts_pipe.push_pcm16(quiet_tail * 34)
    assert any(ev.kind == "utterance_end" for ev in tts_tail_evs)

    # 3. Continuous 8s speech partial keeps full audio (no 4s head truncation) and caps at partial_window_seconds.
    pipe_12s = AudioGatePipeline(
        AudioSettings(max_utterance_ms=15000, partial_interval_ms=500, pre_roll_frames=0),
        active=False,
    )
    evs_8s = pipe_12s.push_pcm16(_sine_wave(440.0, 8.0, 0.18))
    partials_8s = [ev for ev in evs_8s if ev.kind == "utterance_partial"]
    assert partials_8s
    assert len(partials_8s[-1].pcm16) >= int(16000 * 7.5 * 2)

    # Pushing 6 more seconds (14s total < 15s max_utterance) bounds partial to 12s (384,000 B).
    evs_14s = pipe_12s.push_pcm16(_sine_wave(440.0, 6.0, 0.18))
    partials_14s = [ev for ev in evs_14s if ev.kind == "utterance_partial"]
    assert partials_14s
    assert len(partials_14s[-1].pcm16) == 16000 * 12 * 2

    # Custom lower bound (4s) still caps partials cleanly at 128,000 B.
    pipe_4s = AudioGatePipeline(
        AudioSettings(
            max_utterance_ms=15000,
            partial_interval_ms=500,
            pre_roll_frames=0,
            partial_window_seconds=4.0,
        ),
        active=False,
    )
    partials_4s = [
        ev
        for ev in pipe_4s.push_pcm16(_sine_wave(440.0, 6.0, 0.18))
        if ev.kind == "utterance_partial"
    ]
    assert partials_4s
    assert len(partials_4s[-1].pcm16) == 16000 * 4 * 2


def test_p0_qwen3_mlx_rolling_context_hotwords_ttl_reset_and_echo_guard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import json
    from types import SimpleNamespace

    import mysky.audio.asr as asr_mod
    import mysky.audio.session as session_mod
    from mysky.audio import (
        DEFAULT_QWEN3_ASR_HOTWORDS,
        ASRBackend,
        AudioEvent,
        AudioStreamSession,
        Qwen3MlxLocalASRBackend,
        is_asr_hallucination,
    )

    # 1. Core dev/desktop hotwords present with zero duplicates.
    for term in (
        "issue",
        "GitHub Issue",
        "Pull Request",
        "PR",
        "repo",
        "commit",
        "branch",
        "tab",
        "URL",
    ):
        assert term in DEFAULT_QWEN3_ASR_HOTWORDS

    # 2. Prepare minimal valid MLX model directory for injected model_loader.
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    qwen_dir = tmp_path / "mlx-community--Qwen3-ASR-0.6B-8bit"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_asr", "quantization": {"bits": 8}}),
        encoding="utf-8",
    )

    now_box = [1000.0]
    monkeypatch.setattr(session_mod, "_monotonic", lambda: now_box[0])
    voiced_pcm = _sine_wave(440.0, 0.25, 0.18)

    async def _exercise() -> None:
        gen_calls: list[dict[str, object]] = []
        scripted = [
            "帮我打开 GitHub 看看 MySky 开源项目",  # utt 1 final -> recorded
            "然后提这个",  # utt 2 partial -> sees utt 1 context
            "然后提这个 issue",  # utt 2 final -> sees utt 1 context, NOT hallucination
            "嗯",  # utt 3 final (active=True filler) -> suppressed, NOT recorded
            "停下",  # utt 4 final (stop phrase) -> NOT recorded
            "帮我打开 GitHub 看看 MySky 开源项目 然后提这个 issue",  # utt 5 partial -> exact system_prompt echo -> suppressed
            "帮我打开 GitHub 看看 MySky 开源项目 然后提这个 issue",  # utt 5 final -> exact system_prompt echo -> suppressed
            "看一下最新的 Pull Request 和 commit",  # utt 6 final -> sees utt 1 + utt 2
            "A" * 150,  # utt 7 final -> long utterance clipped <= 120 chars
            "切换 branch 看看",  # utt 8 final -> sees <= 120 chars context
            "过期后的新一句",  # utt 9 final (after 65s TTL) -> NO system_prompt
            "重置后的新一句",  # utt 10 final (after on_reset) -> NO system_prompt
        ]

        class _FakeQwen3Gen:
            def generate(self, _audio: np.ndarray, **kwargs: object) -> object:
                gen_calls.append(dict(kwargs))
                return SimpleNamespace(text=scripted.pop(0))

        backend = Qwen3MlxLocalASRBackend(
            model="qwen3_asr_06b",
            model_dir=str(qwen_dir),
            model_loader=lambda _p: _FakeQwen3Gen(),
        )
        assert backend.supports_rolling_context is True
        sent: list[dict[str, object]] = []
        flushed = asyncio.Event()

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)
            if msg.get("type") == "audio.flushed":
                flushed.set()

        session = AudioStreamSession(send_json=_send, asr=backend, sample_rate=16000)

        async def _drain() -> None:
            flushed.clear()
            await session.emit_flushed()
            await asyncio.wait_for(flushed.wait(), timeout=2.0)

        try:
            # Utterance 1: empty context -> NO system_prompt kwarg passed.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=1),
                active=False,
            )
            await _drain()
            assert "system_prompt" not in gen_calls[0]
            assert gen_calls[0]["language"] == "Chinese"
            hw0 = gen_calls[0]["hotwords"]
            assert isinstance(hw0, list) and "issue" in hw0

            # Utterance 2 partial & final receive Utterance 1 as system_prompt; "然后提这个 issue" passes.
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=voiced_pcm, utterance_id=2),
                active=False,
            )
            for _ in range(50):
                if session._partial_task is None or session._partial_task.done():
                    break
                await asyncio.sleep(0.01)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=2),
                active=False,
            )
            await _drain()
            assert gen_calls[1].get("system_prompt") == "帮我打开 GitHub 看看 MySky 开源项目"
            assert gen_calls[2].get("system_prompt") == "帮我打开 GitHub 看看 MySky 开源项目"
            finals_so_far = [m for m in sent if m.get("type") == "transcript.final"]
            assert finals_so_far[-1]["text"] == "然后提这个 issue"
            assert finals_so_far[-1]["suppressed"] is False

            # Utterance 3 (suppressed filler) and Utterance 4 (stop phrase) do NOT pollute context.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=3),
                active=True,
            )
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=4),
                active=True,
            )
            await _drain()

            # Utterance 5 partial & final echo exact 2-sentence system_prompt -> suppressed!
            expected_ctx_2 = "帮我打开 GitHub 看看 MySky 开源项目 然后提这个 issue"
            partials_before = sum(1 for m in sent if m.get("type") == "transcript.partial")
            await session.emit(
                AudioEvent(kind="utterance_partial", pcm16=voiced_pcm, utterance_id=5),
                active=False,
            )
            for _ in range(50):
                if session._partial_task is None or session._partial_task.done():
                    break
                await asyncio.sleep(0.01)
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=5),
                active=False,
            )
            await _drain()
            assert gen_calls[5].get("system_prompt") == expected_ctx_2
            assert gen_calls[6].get("system_prompt") == expected_ctx_2
            assert sum(1 for m in sent if m.get("type") == "transcript.partial") == partials_before
            finals_after_5 = [m for m in sent if m.get("type") == "transcript.final"]
            assert finals_after_5[-1]["suppressed"] is True
            assert finals_after_5[-1]["text"] == ""

            # Utterance 6 still gets clean 2-sentence context (utt 3/4/5 skipped).
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=6),
                active=False,
            )
            await _drain()
            assert gen_calls[7].get("system_prompt") == expected_ctx_2

            # Utterance 7 (150 chars) -> Utterance 8 sees <= 120 chars bounded context.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=7),
                active=False,
            )
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=8),
                active=False,
            )
            await _drain()
            ctx_8 = str(gen_calls[9].get("system_prompt") or "")
            assert 0 < len(ctx_8) <= 120

            # TTL expiry (> 60s) clears context automatically.
            now_box[0] += 61.0
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=9),
                active=False,
            )
            await _drain()
            assert "system_prompt" not in gen_calls[10]

            # on_reset() clears context immediately.
            session.on_reset()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=10),
                active=False,
            )
            await _drain()
            assert "system_prompt" not in gen_calls[11]
        finally:
            await session.close()
            assert session._active_rolling_context() == ""
            await backend.close()

        # 3. Direct hallucination guard checks: follow-ups, substrings, and short repeats pass;
        #    full/repeated system_prompt echoes (>=12 norm chars) are blocked.
        ctx = "帮我打开 GitHub 看一下 MySky 开源项目"
        assert is_asr_hallucination("然后提这个 issue", rolling_context=ctx) is False
        assert is_asr_hallucination("看一下 MySky 开源项目", rolling_context=ctx) is False
        assert is_asr_hallucination("往下滚动", rolling_context="往下滚动") is False
        assert is_asr_hallucination(f"{ctx}。", rolling_context=ctx) is True
        assert is_asr_hallucination(f"{ctx}，{ctx}", rolling_context=ctx) is True

        # 4. Legacy ASRBackend without supports_rolling_context NEVER receives context kwarg.
        legacy_calls: list[int] = []

        class _StrictLegacyAsr(ASRBackend):
            async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
                _ = sample_rate
                legacy_calls.append(len(pcm16))
                return "打开浏览器"

        legacy_sess = AudioStreamSession(send_json=_send, asr=_StrictLegacyAsr(), sample_rate=16000)
        try:
            await legacy_sess.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=1),
                active=False,
            )
            await legacy_sess.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=2),
                active=False,
            )
            flushed.clear()
            await legacy_sess.emit_flushed()
            await asyncio.wait_for(flushed.wait(), timeout=2.0)
        finally:
            await legacy_sess.close()
        assert len(legacy_calls) == 2

        # 5. Qwen3MlxLocalASRBackend degrades cleanly when generate() does not accept system_prompt,
        #    disabling rolling-context echo suppression so repeated long commands are preserved.
        legacy_gen_calls: list[tuple[int, str]] = []
        compat_reply = ["打开这个 GitHub issue 看看详细描述"]

        class _NoSystemPromptGen:
            def generate(
                self,
                audio: np.ndarray,
                *,
                temperature: float = 0.0,
                max_tokens: int = 256,
                language: str = "Chinese",
                hotwords: list[str] | None = None,
            ) -> object:
                _ = (temperature, max_tokens, hotwords)
                legacy_gen_calls.append((int(audio.size), language))
                return SimpleNamespace(text=compat_reply[0])

        compat_backend = Qwen3MlxLocalASRBackend(
            model="qwen3_asr_06b",
            model_dir=str(qwen_dir),
            model_loader=lambda _p: _NoSystemPromptGen(),
        )
        compat_msgs: list[dict[str, object]] = []
        compat_flushed = asyncio.Event()

        async def _send_compat(msg: dict[str, object]) -> None:
            if msg.get("type") == "audio.flushed":
                compat_flushed.set()
            else:
                compat_msgs.append(msg)

        compat_sess = AudioStreamSession(
            send_json=_send_compat, asr=compat_backend, sample_rate=16000
        )
        try:
            for uid_idx in (1, 2):
                compat_flushed.clear()
                await compat_sess.emit(
                    AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=uid_idx),
                    active=True,
                )
                await compat_sess.emit_flushed()
                await asyncio.wait_for(compat_flushed.wait(), timeout=2.0)
            assert compat_backend.supports_rolling_context is False
            assert compat_sess._active_rolling_context() == ""
            assert len(legacy_gen_calls) == 2
            finals = [m for m in compat_msgs if m.get("type") == "transcript.final"]
            assert len(finals) == 2
            assert finals[0]["text"] == "打开这个 GitHub issue 看看详细描述"
            assert finals[0]["suppressed"] is False
            assert finals[1]["text"] == "打开这个 GitHub issue 看看详细描述"
            assert finals[1]["suppressed"] is False
        finally:
            await compat_sess.close()
            await compat_backend.close()

    asyncio.run(_exercise())


def test_p0_short_onset_rolling_context_echo_guard_and_session_voiced_ms(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short sub-500ms onset echoes of 4-11 char rolling_context are suppressed while normal repeats and stops pass."""
    import asyncio
    import json
    from types import SimpleNamespace

    import mysky.audio.asr as asr_mod
    from mysky.audio import (
        AudioEvent,
        AudioStreamSession,
        Qwen3MlxLocalASRBackend,
        is_asr_hallucination,
        should_suppress_transcript,
    )

    # 1. Direct guard checks reproducing the exact 11-norm-char real-world echo.
    ctx_11 = "OK，帮我打开这个浏览器。"
    assert is_asr_hallucination(ctx_11, rolling_context=ctx_11, voiced_ms=120) is True
    assert is_asr_hallucination(f"{ctx_11}{ctx_11}", rolling_context=ctx_11, voiced_ms=120) is True
    assert (
        should_suppress_transcript(ctx_11, active=True, rolling_context=ctx_11, voiced_ms=120)
        is True
    )
    assert is_asr_hallucination(ctx_11, rolling_context=ctx_11, voiced_ms=499) is True
    # Normal duration (>= 500ms) and synthetic defaults (0 / None) preserve legitimate short repeats.
    assert is_asr_hallucination(ctx_11, rolling_context=ctx_11, voiced_ms=500) is False
    assert is_asr_hallucination(ctx_11, rolling_context=ctx_11, voiced_ms=1200) is False
    assert is_asr_hallucination(ctx_11, rolling_context=ctx_11, voiced_ms=0) is False
    assert is_asr_hallucination(ctx_11, rolling_context=ctx_11, voiced_ms=None) is False
    assert (
        should_suppress_transcript(ctx_11, active=True, rolling_context=ctx_11, voiced_ms=1200)
        is False
    )
    # 4-char floor applies on sub-500ms frames; <4-char commands and different speech pass.
    assert is_asr_hallucination("打开终端", rolling_context="打开终端", voiced_ms=120) is True
    assert is_asr_hallucination("打开终端", rolling_context="打开终端", voiced_ms=1200) is False
    assert is_asr_hallucination("继续", rolling_context="继续", voiced_ms=120) is False
    assert is_asr_hallucination("改成打开终端", rolling_context=ctx_11, voiced_ms=120) is False
    # Emergency stop phrases MUST ALWAYS pass regardless of voiced_ms or rolling_context.
    for stop_word in ("停", "停下", "停止执行", "取消任务", "stop"):
        assert is_asr_hallucination(stop_word, rolling_context=stop_word, voiced_ms=120) is False
        assert (
            should_suppress_transcript(
                stop_word, active=True, rolling_context=stop_word, voiced_ms=120
            )
            is False
        )

    # 2. AudioStreamSession passes voiced_ms on both partial and final emissions.
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    qwen_dir = tmp_path / "mlx-community--Qwen3-ASR-0.6B-8bit"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_asr", "quantization": {"bits": 8}}),
        encoding="utf-8",
    )
    voiced_pcm = _sine_wave(440.0, 0.25, 0.18)

    async def _exercise() -> None:
        scripted = [
            "OK，帮我打开这个浏览器。",  # utt 1 final (voiced_ms=1400) -> passes, recorded
            "OK，帮我打开这个浏览器。",  # utt 2 partial 1 (voiced_ms=120) -> suppressed echo
            "改成打开终端",  # utt 2 partial 2 (voiced_ms=420) -> passes
            "改成打开终端",  # utt 2 final (voiced_ms=1200) -> passes
            "OK，帮我打开这个浏览器。 改成打开终端",  # utt 3 final (voiced_ms=150) -> suppressed echo
            "改成打开终端",  # utt 4 final (voiced_ms=1200, len<12) -> normal repeat passes
        ]

        class _FakeQwen3Gen:
            def generate(self, _audio: np.ndarray, **_kwargs: object) -> object:
                return SimpleNamespace(text=scripted.pop(0))

        backend = Qwen3MlxLocalASRBackend(
            model="qwen3_asr_06b",
            model_dir=str(qwen_dir),
            model_loader=lambda _p: _FakeQwen3Gen(),
        )
        sent: list[dict[str, object]] = []
        flushed = asyncio.Event()

        async def _send(msg: dict[str, object]) -> None:
            sent.append(msg)
            if msg.get("type") == "audio.flushed":
                flushed.set()

        session = AudioStreamSession(send_json=_send, asr=backend, sample_rate=16000)

        async def _drain() -> None:
            flushed.clear()
            await session.emit_flushed()
            await asyncio.wait_for(flushed.wait(), timeout=2.0)

        async def _wait_partial() -> None:
            for _ in range(50):
                if session._partial_task is None or session._partial_task.done():
                    break
                await asyncio.sleep(0.01)

        try:
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=1, voiced_ms=1400),
                active=False,
            )
            await _drain()

            # utt 2 onset partial at 120ms echoes utt 1 verbatim -> must be dropped.
            await session.emit(
                AudioEvent(
                    kind="utterance_partial", pcm16=voiced_pcm, utterance_id=2, voiced_ms=120
                ),
                active=True,
            )
            await _wait_partial()
            assert [m for m in sent if m.get("type") == "transcript.partial"] == []

            # utt 2 genuine speech partial at 420ms + final at 1200ms pass cleanly.
            await session.emit(
                AudioEvent(
                    kind="utterance_partial", pcm16=voiced_pcm, utterance_id=2, voiced_ms=420
                ),
                active=True,
            )
            await _wait_partial()
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=2, voiced_ms=1200),
                active=True,
            )
            await _drain()

            # utt 3 short final echo -> suppressed; utt 4 normal-duration short repeat -> passes.
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=3, voiced_ms=150),
                active=True,
            )
            await session.emit(
                AudioEvent(kind="utterance_end", pcm16=voiced_pcm, utterance_id=4, voiced_ms=1200),
                active=True,
            )
            await _drain()

            partials = [m for m in sent if m.get("type") == "transcript.partial"]
            assert [m["text"] for m in partials] == ["改成打开终端"]
            finals = [m for m in sent if m.get("type") == "transcript.final"]
            assert [m["text"] for m in finals] == [
                "OK，帮我打开这个浏览器。",
                "改成打开终端",
                "",
                "改成打开终端",
            ]
            assert [m["suppressed"] for m in finals] == [False, False, True, False]
        finally:
            await session.close()
            await backend.close()

    asyncio.run(_exercise())


def test_immediate_vs_final_stop_phrases_and_correction_opener_streaming() -> None:
    """Correction openers ('不对'/'哦不对'/'等等'/'wait') never fire immediate partial stops."""
    import asyncio

    from mysky.audio import AudioStreamSession, MockASRBackend, is_immediate_stop_phrase
    from mysky.audio.pipeline import AudioEvent

    # 1. Hard immediate stops match both partial=True and partial=False (1-to-1 with Desktop).
    for hard in (
        "STOP now!",
        "stop it",
        "please stop",
        "halt",
        "abort",
        "别动",
        "不要动",
        "停下来",
        "停手",
        "停止操作",
    ):
        assert is_immediate_stop_phrase(hard) is True, hard
        assert is_stop_phrase(hard, partial=True) is True, hard
        assert is_stop_phrase(hard) is True, hard

    # 2. Ambiguous & correction openers match ONLY finalized standalone utterances, never partials.
    for opener in (
        "stop",
        "STOP!",
        "cancel",
        "cancel it",
        "pause",
        "wait",
        "Wait.",
        "停",
        "停下！",
        "停一下",
        "停住",
        "停止",
        "暂停",
        "取消",
        "算了",
        "不对",
        "不对。",
        "哦，不对。",
        "等等",
        "等等！",
    ):
        assert is_immediate_stop_phrase(opener) is False, opener
        assert is_stop_phrase(opener, partial=True) is False, opener
        assert is_stop_phrase(opener) is True, opener

    # 3. Full correction sentence is never a stop phrase.
    correction = "不对，先别搜那个，改成打开计算器"
    assert is_immediate_stop_phrase(correction) is False
    assert is_stop_phrase(correction, partial=True) is False
    assert is_stop_phrase(correction) is False

    # 4. Streaming AudioStreamSession: 74ms partial '不对' -> truncated '不对' -> full correction
    #    never flags is_stop=True, while '停' and '别动' still flag immediate stop.
    async def _stream() -> None:
        sent: list[dict[str, object]] = []
        flushed = asyncio.Event()

        async def _send(payload: dict[str, object]) -> None:
            sent.append(payload)
            if payload.get("type") == "audio.flushed":
                flushed.set()

        asr = MockASRBackend(
            [
                "不对。",  # partial 1 (74ms)
                "不对。",  # truncated chunk 0
                correction,  # full final
                "别动",  # immediate partial stop
                "停",  # immediate final stop
                "不对。",  # standalone complete final
            ]
        )
        sess = AudioStreamSession(send_json=_send, asr=asr, sample_rate=16000)
        pcm = _sine_wave(440.0, 0.2, 0.12)

        async def _drain() -> None:
            flushed.clear()
            await sess.emit_flushed()
            await asyncio.wait_for(flushed.wait(), timeout=2.0)

        try:
            await sess.emit(
                AudioEvent(kind="utterance_partial", pcm16=pcm, utterance_id=1, voiced_ms=74),
                active=True,
            )
            await asyncio.sleep(0.02)
            await sess.emit(
                AudioEvent(
                    kind="utterance_end",
                    pcm16=pcm,
                    utterance_id=1,
                    chunk_index=0,
                    truncated=True,
                    voiced_ms=120,
                ),
                active=True,
            )
            await sess.emit(
                AudioEvent(
                    kind="utterance_end",
                    pcm16=pcm,
                    utterance_id=1,
                    chunk_index=1,
                    truncated=False,
                    voiced_ms=1400,
                ),
                active=True,
            )
            await _drain()

            await sess.emit(
                AudioEvent(kind="utterance_partial", pcm16=pcm, utterance_id=2, voiced_ms=120),
                active=True,
            )
            await asyncio.sleep(0.02)
            await sess.emit(
                AudioEvent(kind="utterance_end", pcm16=pcm, utterance_id=2, voiced_ms=260),
                active=True,
            )
            await sess.emit(
                AudioEvent(kind="utterance_end", pcm16=pcm, utterance_id=3, voiced_ms=320),
                active=True,
            )
            await _drain()
            asr.supports_rolling_context = True  # type: ignore[attr-defined]
            for stop_final in ("暂停", "算了", "停一下", "停住"):
                sess._record_rolling_context(stop_final)
            assert list(sess._rolling_context_chunks) == []
            sess._record_rolling_context(correction)
            assert list(sess._rolling_context_chunks) == [correction]
        finally:
            await sess.close()

        partials = [m for m in sent if m.get("type") == "transcript.partial"]
        finals = [m for m in sent if m.get("type") == "transcript.final"]
        assert [(m["text"], m["is_stop"]) for m in partials] == [
            ("不对。", False),
            ("别动", True),
        ]
        assert [(m["text"], m["is_stop"], m["suppressed"]) for m in finals] == [
            ("不对。", False, False),
            (correction, False, False),
            ("停", True, False),
            ("不对。", True, False),
        ]

    asyncio.run(_stream())

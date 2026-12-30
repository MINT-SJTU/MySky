"""Unit tests for local voice model progress reporting, cancellation cleanup, inspection, and safe deletion."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import socket
import struct
import tarfile
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from mysky.audio import (
    GTCRN_DENOISER_FILENAME,
    GTCRN_DENOISER_URL,
    QWEN3_ASR_06B_DIR_NAME,
    QWEN3_ASR_06B_ONNX_DIR_NAME,
    QWEN3_ASR_06B_ONNX_URL,
    QWEN3_ASR_17B_DIR_NAME,
    SILERO_VAD_FILENAME,
    SILERO_VAD_URL,
    VoiceModelDownloadCancelled,
    VoiceModelProgressEvent,
    coerce_local_asr_model,
    delete_local_voice_model,
    inspect_local_voice_models,
    setup_local_voice_models,
)
from mysky.audio import asr as asr_mod
from mysky.audio import models as models_mod
from mysky.ui_server import UiSettings


def _make_dummy_safetensors(size_bytes: int = 1024, key: str = "w") -> bytes:
    n_bytes = max(4, int(size_bytes) - (int(size_bytes) % 4))
    hdr = json.dumps(
        {key: {"dtype": "F32", "shape": [n_bytes // 4], "data_offsets": [0, n_bytes]}}
    ).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(n_bytes)


def _make_minimal_onnx_bytes(payload_bytes: int = 1_050_000) -> bytes:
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


def _build_qwen3_onnx_tar_bz2(model_bytes: bytes | None = None) -> bytes:
    raw_model = model_bytes if model_bytes is not None else _make_minimal_onnx_bytes()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        for name, data in (
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/conv_frontend.onnx", raw_model),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/encoder.int8.onnx", raw_model),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/decoder.int8.onnx", raw_model),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/vocab.json", b'{"a": 0}'),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/merges.txt", b"a b\n"),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/tokenizer_config.json", b"{}"),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeAsyncStreamResponse:
    def __init__(
        self,
        url: str,
        chunks: list[bytes],
        *,
        include_content_length: bool = True,
        on_chunk_index: Any = None,
    ) -> None:
        self.status_code = 200
        self.url = type("_Url", (), {"scheme": "https"})()
        total = sum(len(c) for c in chunks)
        self.headers: dict[str, str] = (
            {"content-length": str(total)} if include_content_length else {}
        )
        self._chunks = chunks
        self._on_chunk_index = on_chunk_index
        self._url = url

    def raise_for_status(self) -> None:
        return None

    async def aiter_bytes(self, chunk_size: int = 65536) -> AsyncIterator[bytes]:
        _ = chunk_size
        for idx, chunk in enumerate(self._chunks):
            if self._on_chunk_index is not None:
                self._on_chunk_index(self._url, idx)
            yield chunk

    async def __aenter__(self) -> _FakeAsyncStreamResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


def _patch_fake_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
    payloads: dict[str, list[bytes]],
    *,
    include_content_length: bool = True,
    on_chunk_index: Any = None,
) -> None:
    class _FakeAsyncClient:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _FakeAsyncStreamResponse:
            assert method == "GET"
            chunks = payloads[url]
            return _FakeAsyncStreamResponse(
                url,
                chunks,
                include_content_length=include_content_length,
                on_chunk_index=on_chunk_index,
            )

    monkeypatch.setattr(models_mod.httpx, "AsyncClient", _FakeAsyncClient)


def _split_bytes(data: bytes, n_chunks: int) -> list[bytes]:
    size = max(1, (len(data) + n_chunks - 1) // n_chunks)
    return [data[i : i + size] for i in range(0, len(data), size)]


def _make_qwen3_payloads(model: str, *, source: str = "huggingface") -> dict[str, list[bytes]]:
    valid_st = _make_dummy_safetensors(8192, key="w")
    is_17b = model == "qwen3_asr_17b"
    cfg = json.dumps(
        {
            "model_type": "qwen3_asr",
            "quantization": {"bits": 4 if is_17b else 8},
            "thinker_config": {
                "text_config": {"hidden_size": 2048 if is_17b else 1024},
                "audio_config": {"d_model": 1024 if is_17b else 896},
            },
        }
    ).encode("utf-8")
    index_json = json.dumps(
        {
            "weight_map": {
                "w": "model-00001-of-00002.safetensors",
                "w2": "model-00002-of-00002.safetensors",
            }
        }
    ).encode("utf-8")
    shard2 = _make_dummy_safetensors(512, key="w2")

    out: dict[str, list[bytes]] = {}
    for fname in asr_mod.QWEN3_ASR_METADATA_FILES:
        url = models_mod.qwen3_asr_file_url(model, fname, source=source)  # type: ignore[arg-type]
        out[url] = [cfg if fname == "config.json" else b"{}"]
    idx_url = models_mod.qwen3_asr_file_url(
        model,
        models_mod.QWEN3_ASR_INDEX_FILENAME,
        source=source,  # type: ignore[arg-type]
    )
    out[idx_url] = [index_json]
    s1_url = models_mod.qwen3_asr_file_url(
        model,
        "model-00001-of-00002.safetensors",
        source=source,  # type: ignore[arg-type]
    )
    s2_url = models_mod.qwen3_asr_file_url(
        model,
        "model-00002-of-00002.safetensors",
        source=source,  # type: ignore[arg-type]
    )
    out[s1_url] = _split_bytes(valid_st, 4)
    out[s2_url] = _split_bytes(shard2, 3)
    out[SILERO_VAD_URL] = _split_bytes(b"v" * 120_000, 3)
    out[GTCRN_DENOISER_URL] = _split_bytes(b"g" * 60_000, 2)
    return out


def test_progress_callback_monotonic_known_and_unknown_content_length(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_bytes = _build_qwen3_onnx_tar_bz2()
    payloads = {
        QWEN3_ASR_06B_ONNX_URL: _split_bytes(archive_bytes, 6),
        SILERO_VAD_URL: _split_bytes(b"v" * 120_000, 3),
        GTCRN_DENOISER_URL: _split_bytes(b"g" * 60_000, 2),
    }
    monkeypatch.setattr(models_mod, "_PROGRESS_THROTTLE_S", 0.0)
    monkeypatch.setattr(models_mod, "_PROGRESS_THROTTLE_BYTES", 1)
    _patch_fake_httpx_client(monkeypatch, payloads, include_content_length=True)

    events_known: list[VoiceModelProgressEvent] = []
    dir_known = tmp_path / "known"
    res = setup_local_voice_models(
        models_dir=dir_known,
        asr_model="qwen3_asr_06b",
        qwen3_engine="sherpa_onnx",
        progress_cb=events_known.append,
    )
    assert res["ok"] is True
    dl_events = [e for e in events_known if e.phase == "downloading"]
    ext_events = [e for e in events_known if e.phase == "extracting"]
    ver_events = [e for e in events_known if e.phase == "verifying"]
    assert len(dl_events) >= 6
    assert len(ext_events) >= 1
    assert len(ver_events) >= 1
    assert all(not e.indeterminate for e in dl_events)
    assert all(e.total_bytes is not None and e.percent is not None for e in dl_events)
    all_pcts = [float(e.percent) for e in events_known if e.percent is not None]
    assert all_pcts == sorted(all_pcts), f"Non-monotonic progress sequence: {all_pcts}"
    assert all(p < 100.0 for p in all_pcts), f"Must not emit 100% prematurely: {all_pcts}"
    assert all_pcts[-1] == 99.9
    archive_dl = [e for e in dl_events if e.file_index == 1]
    vad_dl = [e for e in dl_events if e.file_index == 2]
    gtcrn_dl = [e for e in dl_events if e.file_index == 3]
    assert [e.downloaded_bytes for e in archive_dl] == sorted(
        e.downloaded_bytes for e in archive_dl
    )
    assert archive_dl[-1].downloaded_bytes == len(archive_bytes)
    assert archive_dl[-1].total_bytes == len(archive_bytes)
    assert vad_dl[-1].downloaded_bytes == 120_000 and vad_dl[-1].total_bytes == 120_000
    assert gtcrn_dl[-1].downloaded_bytes == 60_000 and gtcrn_dl[-1].total_bytes == 60_000
    assert dl_events[-1].file_index == 3
    assert dl_events[-1].file_count == 3
    assert all(".tmp" not in e.current_file for e in ext_events)
    assert all(".tmp" not in e.message for e in ext_events)

    # 2. Unknown Content-Length (server omits header): indeterminate=True, total_bytes=None, percent=None.
    _patch_fake_httpx_client(monkeypatch, payloads, include_content_length=False)
    events_unknown: list[VoiceModelProgressEvent] = []
    dir_unknown = tmp_path / "unknown"
    res2 = setup_local_voice_models(
        models_dir=dir_unknown,
        asr_model="qwen3_asr_06b",
        qwen3_engine="sherpa_onnx",
        skip_vad=True,
        skip_denoiser=True,
        progress_cb=events_unknown.append,
    )
    assert res2["ok"] is True
    dl_unk = [e for e in events_unknown if e.phase == "downloading"]
    assert len(dl_unk) >= 3
    assert all(e.indeterminate is True for e in dl_unk)
    assert all(e.total_bytes is None and e.percent is None for e in dl_unk)
    unk_bytes_seq = [e.downloaded_bytes for e in dl_unk]
    assert unk_bytes_seq == sorted(unk_bytes_seq)
    assert unk_bytes_seq[-1] == len(archive_bytes)

    # 3. Multi-shard Qwen3 MLX: metadata files <= 5%, shards dominate progress, full sequence monotonic < 100%.
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    qwen_payloads = _make_qwen3_payloads("qwen3_asr_06b")
    _patch_fake_httpx_client(monkeypatch, qwen_payloads, include_content_length=True)
    events_qwen: list[VoiceModelProgressEvent] = []
    dir_qwen = tmp_path / "qwen"
    res3 = setup_local_voice_models(
        models_dir=dir_qwen,
        asr_model="qwen3_asr_06b",
        progress_cb=events_qwen.append,
    )
    assert res3["ok"] is True
    qwen_dl = [e for e in events_qwen if e.phase == "downloading"]
    meta_count = len(asr_mod.QWEN3_ASR_METADATA_FILES) + 1
    meta_events = [e for e in qwen_dl if e.file_index <= meta_count]
    assert meta_events
    assert max(float(e.percent or 0.0) for e in meta_events) <= 5.0
    assert qwen_dl[-1].file_index == qwen_dl[-1].file_count
    assert qwen_dl[-1].file_count == meta_count + 2 + 2
    all_qwen_pcts = [float(e.percent) for e in events_qwen if e.percent is not None]
    assert all_qwen_pcts == sorted(all_qwen_pcts)
    assert all(p < 100.0 for p in all_qwen_pcts)
    assert all_qwen_pcts[-1] == 99.9


def test_mid_stream_and_mid_extract_cancellation_cleans_all_temp_files(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "models"
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)

    archive_bytes = _build_qwen3_onnx_tar_bz2()
    base_payloads = {
        QWEN3_ASR_06B_ONNX_URL: _split_bytes(archive_bytes, 2),
        SILERO_VAD_URL: [b"v" * 120_000],
        GTCRN_DENOISER_URL: [b"g" * 60_000],
    }
    _patch_fake_httpx_client(monkeypatch, base_payloads, include_content_length=True)
    setup_local_voice_models(
        models_dir=models_root, asr_model="qwen3_asr_06b", qwen3_engine="sherpa_onnx"
    )

    # 1. Cancel mid-stream during Qwen3-1.7B MLX shard download.
    cancel_ev = threading.Event()
    qwen_payloads = _make_qwen3_payloads("qwen3_asr_17b")
    shard1_url = models_mod.qwen3_asr_file_url("qwen3_asr_17b", "model-00001-of-00002.safetensors")

    def _trigger_cancel_mid_shard(url: str, idx: int) -> None:
        if url == shard1_url and idx == 1:
            cancel_ev.set()

    _patch_fake_httpx_client(
        monkeypatch,
        qwen_payloads,
        include_content_length=True,
        on_chunk_index=_trigger_cancel_mid_shard,
    )
    with pytest.raises(VoiceModelDownloadCancelled):
        setup_local_voice_models(
            models_dir=models_root,
            asr_model="qwen3_asr_17b",
            cancel_event=cancel_ev,
        )

    leftover_tmp = [p for p in models_root.iterdir() if p.name.startswith(".")]
    assert leftover_tmp == [], f"Expected zero leftover temp/stage entries, found {leftover_tmp}"
    assert not (models_root / QWEN3_ASR_17B_DIR_NAME).exists()
    inv = inspect_local_voice_models(models_root)
    by_id = {m["id"]: m for m in inv["models"]}
    assert set(by_id) == {"qwen3_asr_06b", "qwen3_asr_17b"}
    assert by_id["qwen3_asr_17b"]["installed"] is False
    assert inv["silero_vad_ready"] is True
    assert inv["gtcrn_denoiser_ready"] is True

    # 2. Cancel mid-extraction inside _safe_extract_tar_bz2 preserves existing ONNX install.
    extract_cancel = threading.Event()
    _patch_fake_httpx_client(monkeypatch, base_payloads, include_content_length=True)

    def _on_progress_cancel_on_extract(ev: VoiceModelProgressEvent) -> None:
        if ev.phase == "extracting":
            extract_cancel.set()

    with pytest.raises(VoiceModelDownloadCancelled):
        setup_local_voice_models(
            models_dir=models_root,
            asr_model="qwen3_asr_06b",
            qwen3_engine="sherpa_onnx",
            force=True,
            cancel_event=extract_cancel,
            progress_cb=_on_progress_cancel_on_extract,
        )
    leftover_after_extract = [p for p in models_root.iterdir() if p.name.startswith(".")]
    assert leftover_after_extract == []
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: False)
    inv2 = inspect_local_voice_models(models_root)
    assert {m["id"]: m["installed"] for m in inv2["models"]}["qwen3_asr_06b"] is True


def test_inspect_and_delete_local_voice_models_security_and_shared_preservation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "models"
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)

    all_payloads: dict[str, list[bytes]] = {
        **_make_qwen3_payloads("qwen3_asr_06b"),
        **_make_qwen3_payloads("qwen3_asr_17b"),
    }
    _patch_fake_httpx_client(monkeypatch, all_payloads, include_content_length=True)
    setup_local_voice_models(models_dir=models_root, asr_model="qwen3_asr_06b")
    setup_local_voice_models(
        models_dir=models_root, asr_model="qwen3_asr_17b", skip_vad=True, skip_denoiser=True
    )

    inv = inspect_local_voice_models(models_root)
    by_id = {m["id"]: m for m in inv["models"]}
    assert set(by_id) == {"qwen3_asr_06b", "qwen3_asr_17b"}
    assert inv["silero_vad_ready"] is True
    assert inv["gtcrn_denoiser_ready"] is True
    assert by_id["qwen3_asr_06b"]["installed"] is True
    assert by_id["qwen3_asr_06b"]["engine"] == "mlx"
    assert by_id["qwen3_asr_06b"]["supports_source_select"] is True
    assert by_id["qwen3_asr_06b"]["bytes_on_disk"] > 0
    assert by_id["qwen3_asr_17b"]["installed"] is True
    assert by_id["qwen3_asr_17b"]["bytes_on_disk"] > 0

    # Non-Apple Silicon marks 1.7B as installable=False and 0.6B as sherpa_onnx.
    with monkeypatch.context() as mp:
        mp.setattr(asr_mod, "is_apple_silicon", lambda: False)
        mp.setattr(importlib.util, "find_spec", lambda _name: None)
        inv_non_mac = inspect_local_voice_models(models_root)
        by_non_mac = {m["id"]: m for m in inv_non_mac["models"]}
        assert by_non_mac["qwen3_asr_17b"]["installable"] is False
        assert by_non_mac["qwen3_asr_17b"]["engine"] == "unsupported"
        hint_17 = by_non_mac["qwen3_asr_17b"]["install_hint"]
        assert "Apple Silicon" in hint_17 and "Qwen3-ASR-0.6B" in hint_17
        assert "local-asr-torch" not in hint_17
        assert by_non_mac["qwen3_asr_06b"]["engine"] == "sherpa_onnx"
        assert by_non_mac["qwen3_asr_06b"]["supports_source_select"] is False

    # Delete each model one by one and confirm exact freed_bytes and preserved shared VAD/GTCRN.
    size_06 = by_id["qwen3_asr_06b"]["bytes_on_disk"]
    del_06 = delete_local_voice_model("qwen3_asr_06b", models_root)
    assert del_06["ok"] is True
    assert del_06["deleted"] is True
    assert del_06["freed_bytes"] == size_06
    assert del_06["remaining_installed"] == ["qwen3_asr_17b"]
    assert not (models_root / QWEN3_ASR_06B_DIR_NAME).exists()
    assert (models_root / SILERO_VAD_FILENAME).is_file()
    assert (models_root / GTCRN_DENOISER_FILENAME).is_file()

    del_06_again = delete_local_voice_model("qwen3_asr_06b", models_root)
    assert del_06_again["deleted"] is False
    assert del_06_again["freed_bytes"] == 0

    size_17 = by_id["qwen3_asr_17b"]["bytes_on_disk"]
    del_17 = delete_local_voice_model("qwen3_asr_17b", models_root)
    assert del_17["deleted"] is True
    assert del_17["freed_bytes"] == size_17
    assert del_17["remaining_installed"] == []
    assert not (models_root / QWEN3_ASR_17B_DIR_NAME).exists()
    assert (models_root / SILERO_VAD_FILENAME).is_file()
    assert (models_root / GTCRN_DENOISER_FILENAME).is_file()

    # Whitelist enforcement rejects retired/arbitrary/traversal model names.
    for bad_id in ("firered_asr2", "../etc", "silero_vad.onnx", "gtcrn_simple.onnx", "", "whisper"):
        with pytest.raises(ValueError, match="Unsupported asr_model"):
            delete_local_voice_model(bad_id, models_root)

    # Symlink trap: model directory replaced by a symlink to an external victim directory.
    victim_dir = tmp_path / "victim_outside"
    victim_dir.mkdir()
    victim_file = victim_dir / "keep_me.txt"
    victim_file.write_text("precious data", encoding="utf-8")
    symlink_slot = models_root / QWEN3_ASR_06B_ONNX_DIR_NAME
    try:
        symlink_slot.symlink_to(victim_dir, target_is_directory=True)
    except OSError:
        pytest.skip("Platform does not permit creating directory symlinks in test sandbox")
    inv_sym = inspect_local_voice_models(models_root)
    assert {m["id"]: m["bytes_on_disk"] for m in inv_sym["models"]}["qwen3_asr_06b"] == 0
    del_sym = delete_local_voice_model("qwen3_asr_06b", models_root)
    assert del_sym["deleted"] is True
    assert del_sym["freed_bytes"] == 0
    assert not symlink_slot.is_symlink() and not symlink_slot.exists()
    assert victim_file.is_file() and victim_file.read_text(encoding="utf-8") == "precious data"

    # Symlinked models_dir root itself is refused by default (inspect, delete, setup) unless explicitly opted in.
    root_symlink = tmp_path / "models_link"
    with contextlib.suppress(OSError):
        root_symlink.symlink_to(models_root, target_is_directory=True)
    if root_symlink.is_symlink():
        inv_root_sym = inspect_local_voice_models(root_symlink)
        assert inv_root_sym["silero_vad_ready"] is False
        assert inv_root_sym["gtcrn_denoiser_ready"] is False
        assert all(
            m["installed"] is False and m["installable"] is False for m in inv_root_sym["models"]
        )
        assert all("符号链接" in m["install_hint"] for m in inv_root_sym["models"])
        with pytest.raises(ValueError, match="symlinked"):
            delete_local_voice_model("qwen3_asr_06b", root_symlink)
        with pytest.raises(ValueError, match="符号链接"):
            setup_local_voice_models(models_dir=root_symlink, asr_model="qwen3_asr_06b")
        with pytest.raises(ValueError, match="符号链接"):
            setup_local_voice_models(
                models_dir=root_symlink,
                asr_model="qwen3_asr_06b",
                reject_symlink_root=True,
            )
        cli_res = setup_local_voice_models(
            models_dir=root_symlink,
            asr_model="qwen3_asr_06b",
            skip_vad=True,
            skip_denoiser=True,
            allow_symlink_root=True,
        )
        assert cli_res["ok"] is True


def test_async_stalled_stream_and_real_loopback_stall_cancel_quickly_with_zero_residue(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream_entered = threading.Event()

    class _StalledAsyncResp:
        def __init__(self) -> None:
            self.status_code = 200
            self.url = type("_Url", (), {"scheme": "https"})()
            self.headers = {"content-length": "10485760"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 65536) -> AsyncIterator[bytes]:
            _ = chunk_size
            yield b"first-chunk-bytes"
            stream_entered.set()
            await asyncio.sleep(60.0)

        async def __aenter__(self) -> _StalledAsyncResp:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class _StalledAsyncClient:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        async def __aenter__(self) -> _StalledAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _StalledAsyncResp:
            _ = method, url
            return _StalledAsyncResp()

    models_dir = tmp_path / "stalled_async"
    models_dir.mkdir()
    cancel_ev = threading.Event()
    errors: list[BaseException] = []

    with monkeypatch.context() as mp:
        mp.setattr(models_mod.httpx, "AsyncClient", _StalledAsyncClient)

        def _worker() -> None:
            try:
                setup_local_voice_models(
                    models_dir=models_dir,
                    asr_model="qwen3_asr_06b",
                    qwen3_engine="sherpa_onnx",
                    cancel_event=cancel_ev,
                )
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        assert stream_entered.wait(timeout=3.0)
        t0 = time.monotonic()
        cancel_ev.set()
        t.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert not t.is_alive()
        assert elapsed < 1.0, f"Expected cancellation in <1s, took {elapsed:.2f}s"
        assert len(errors) == 1 and isinstance(errors[0], VoiceModelDownloadCancelled)
        assert [p for p in models_dir.iterdir() if p.name.startswith(".")] == []

    # 2. Real loopback TCP server hanging during TLS handshake aborts in <1s on cancel_event.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]
    accepted_conns: list[socket.socket] = []
    accepted_ev = threading.Event()

    def _accept_and_hang() -> None:
        srv.settimeout(3.0)
        with contextlib.suppress(OSError):
            conn, _ = srv.accept()
            accepted_conns.append(conn)
            accepted_ev.set()

    srv_thread = threading.Thread(target=_accept_and_hang, daemon=True)
    srv_thread.start()
    real_cancel = threading.Event()
    real_dest = tmp_path / "real_hang.tmp"
    real_errors: list[BaseException] = []
    try:

        def _real_worker() -> None:
            try:
                models_mod._default_download(
                    f"https://127.0.0.1:{port}/stalled.tar.bz2",
                    real_dest,
                    cancel_event=real_cancel,
                )
            except BaseException as exc:
                real_errors.append(exc)

        rt = threading.Thread(target=_real_worker, daemon=True)
        rt.start()
        assert accepted_ev.wait(timeout=3.0)
        t0 = time.monotonic()
        real_cancel.set()
        rt.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert not rt.is_alive()
        assert elapsed < 1.0, f"Real loopback stall cancel took {elapsed:.2f}s"
        assert len(real_errors) == 1 and isinstance(real_errors[0], VoiceModelDownloadCancelled)
    finally:
        for conn in accepted_conns:
            with contextlib.suppress(OSError):
                conn.close()
        with contextlib.suppress(OSError):
            srv.close()
        srv_thread.join(timeout=1.0)


def test_legacy_model_coercion_download_size_cap_format_integrity_and_cross_host_redirect(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. All retired/legacy settings values smoothly migrate to active default without raising.
    for legacy in (
        "firered_asr2",
        "firered_asr2_ctc",
        "sensevoice",
        "qwen3_asr_0_6b_pt",
        "unknown",
        "",
        None,
        [],
    ):
        assert coerce_local_asr_model(legacy) == "qwen3_asr_06b"
    assert coerce_local_asr_model("qwen3_asr_06b") == "qwen3_asr_06b"
    assert coerce_local_asr_model("qwen3_asr_17b") == "qwen3_asr_17b"
    assert UiSettings(local_asr_model="firered_asr2").local_asr_model == "qwen3_asr_06b"  # type: ignore[arg-type]

    # 2. _default_download enforces max_bytes cap and rejects cross-host redirects to untrusted domains.
    orig_async_client = httpx.AsyncClient
    url = "https://example.invalid/huge.bin"
    _patch_fake_httpx_client(monkeypatch, {url: [b"A" * 2048]}, include_content_length=True)
    with pytest.raises(ValueError, match="maximum allowed size"):
        models_mod._default_download(url, tmp_path / "cap1.tmp", max_bytes=1024)

    _patch_fake_httpx_client(
        monkeypatch, {url: [b"A" * 600, b"B" * 600]}, include_content_length=False
    )
    with pytest.raises(ValueError, match="maximum allowed size"):
        models_mod._default_download(url, tmp_path / "cap2.tmp", max_bytes=1024)

    with monkeypatch.context() as mp:

        async def _cross_host_handler(req: httpx.Request) -> httpx.Response:
            if req.url.host == "one.invalid":
                return httpx.Response(302, headers={"location": "https://two.invalid/asset"})
            return httpx.Response(200, content=b"evil")

        mp.setattr(
            models_mod.httpx,
            "AsyncClient",
            lambda **kw: orig_async_client(
                transport=httpx.MockTransport(_cross_host_handler), **kw
            ),
        )
        with pytest.raises(ValueError, match="untrusted host"):
            models_mod._default_download("https://one.invalid/model", tmp_path / "xh.tmp")

    with monkeypatch.context() as mp:

        async def _trusted_cdn_handler(req: httpx.Request) -> httpx.Response:
            if req.url.host == "github.com":
                return httpx.Response(
                    302,
                    headers={"location": "https://objects.githubusercontent.com/release/model.bin"},
                )
            return httpx.Response(200, content=b"trusted-ok")

        mp.setattr(
            models_mod.httpx,
            "AsyncClient",
            lambda **kw: orig_async_client(
                transport=httpx.MockTransport(_trusted_cdn_handler), **kw
            ),
        )
        ok_dst = tmp_path / "cdn.tmp"
        models_mod._default_download("https://github.com/k2-fsa/model.bin", ok_dst)
        assert ok_dst.read_bytes() == b"trusted-ok"

    # 3. ONNX wire-format integrity + optional sha256sums.json reject truncation/tampering.
    onnx_dir = tmp_path / QWEN3_ASR_06B_ONNX_DIR_NAME
    tok_dir = onnx_dir / "tokenizer"
    tok_dir.mkdir(parents=True)
    conv_b = _make_minimal_onnx_bytes(1_050_000)
    enc_b = _make_minimal_onnx_bytes(1_050_000)
    dec_b = _make_minimal_onnx_bytes(1_050_000)
    (onnx_dir / "conv_frontend.onnx").write_bytes(conv_b)
    (onnx_dir / "encoder.int8.onnx").write_bytes(enc_b)
    (onnx_dir / "decoder.int8.onnx").write_bytes(dec_b)
    (tok_dir / "vocab.json").write_text(json.dumps({"a": 0}), encoding="utf-8")
    (tok_dir / "merges.txt").write_text("a b\n", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({"max": 512}), encoding="utf-8")
    files = asr_mod._qwen3_onnx_files_in_dir(onnx_dir)
    assert files is not None
    assert asr_mod._inspect_qwen3_onnx_files(*files) == (True, "ok")

    # Truncating 4096 bytes breaks protobuf EOF check even though file size stays > 1 MiB.
    (onnx_dir / "decoder.int8.onnx").write_bytes(dec_b[:-4096])
    assert asr_mod._inspect_qwen3_onnx_files(*files)[0] is False
    (onnx_dir / "decoder.int8.onnx").write_bytes(dec_b)

    manifest = {
        "conv_frontend.onnx": hashlib.sha256(conv_b).hexdigest(),
        "encoder.int8.onnx": hashlib.sha256(enc_b).hexdigest(),
        "decoder.int8.onnx": hashlib.sha256(dec_b).hexdigest(),
    }
    (onnx_dir / "sha256sums.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert asr_mod._inspect_qwen3_onnx_files(*files) == (True, "ok")

    (onnx_dir / "decoder.int8.onnx").write_bytes(_make_minimal_onnx_bytes(1_050_100))
    assert asr_mod._inspect_qwen3_onnx_files(*files)[0] is False


def test_safe_extract_tar_bz2_streaming_cancel_aborts_immediately_and_cleans_up(
    tmp_path: pathlib.Path,
) -> None:
    """Large bz2 archives cancel immediately during streaming decompression without waiting for a full scan."""
    archive_path = tmp_path / "large_archive.tar.bz2"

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

    # Random incompressible payload inside valid ONNX wire framing so streaming bz2 stays multi-block.
    rand_onnx = (
        b"\x08\x08" + _ld(7, _ld(5, _ld(9, os.urandom(2 * 1024 * 1024)))) + _ld(8, b"\x10\x0d")
    )
    archive_path.write_bytes(_build_qwen3_onnx_tar_bz2(rand_onnx))

    models_root = tmp_path / "models_cancel"
    models_root.mkdir()
    cancel_ev = threading.Event()
    ext_started = threading.Event()

    def _on_prog(ev: VoiceModelProgressEvent) -> None:
        if ev.phase == "extracting":
            ext_started.set()

    def _copy_archive(url: str, dest: pathlib.Path) -> None:
        assert url == QWEN3_ASR_06B_ONNX_URL
        dest.write_bytes(archive_path.read_bytes())

    errors: list[BaseException] = []

    def _run_install() -> None:
        try:
            setup_local_voice_models(
                models_dir=models_root,
                asr_model="qwen3_asr_06b",
                qwen3_engine="sherpa_onnx",
                download_fn=_copy_archive,
                cancel_event=cancel_ev,
                progress_cb=_on_prog,
                skip_vad=True,
                skip_denoiser=True,
            )
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=_run_install, daemon=True)
    th.start()
    assert ext_started.wait(timeout=5.0), "extraction never started"
    t0 = time.monotonic()
    cancel_ev.set()
    th.join(timeout=3.0)
    elapsed = time.monotonic() - t0
    assert not th.is_alive(), "streaming bz2 extraction did not abort promptly on cancel"
    assert elapsed < 1.5, f"streaming bz2 extraction cancel took {elapsed:.2f}s"
    assert len(errors) == 1 and isinstance(errors[0], VoiceModelDownloadCancelled)
    assert list(models_root.iterdir()) == [], f"Leftover temp files: {list(models_root.iterdir())}"

    models_ok = tmp_path / "models_ok"
    models_ok.mkdir()
    res = setup_local_voice_models(
        models_dir=models_ok,
        asr_model="qwen3_asr_06b",
        qwen3_engine="sherpa_onnx",
        download_fn=_copy_archive,
        skip_vad=True,
        skip_denoiser=True,
    )
    assert res["ok"] is True
    assert [p for p in models_ok.iterdir() if p.name.startswith(".")] == []


def test_target_install_lock_posix_reopen_oserror_fail_closed_and_transient_retry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neon P1-3: POSIX inode-mismatch reopen OSError must retry & fail-closed, never yield unlocked."""
    import errno
    import sys

    from mysky.audio import models as models_mod

    if sys.platform == "win32":
        pytest.skip("POSIX inode-mismatch lock test")

    real_open = os.open
    real_lstat = os.lstat

    # 1. Persistent OSError on reopen after inode mismatch MUST raise BlockingIOError (never enter body).
    target_fail = tmp_path / "model_fail"
    open_calls = 0
    lstat_mismatched = False

    def _fail_open(path: str, flags: int, mode: int = 0o777) -> int:
        nonlocal open_calls
        if ".mysky_model_" in str(path):
            open_calls += 1
            if open_calls >= 2:
                raise OSError(errno.ELOOP, "synthetic symlink loop on reopen")
        return real_open(path, flags, mode)

    def _mismatch_lstat(path: os.PathLike[str] | str) -> os.stat_result:
        nonlocal lstat_mismatched
        res = real_lstat(path)
        if ".mysky_model_" in str(path) and not lstat_mismatched:
            lstat_mismatched = True
            return os.stat_result((res.st_mode, -1, res.st_dev, *res[3:]))
        return res

    monkeypatch.setattr(os, "open", _fail_open)
    monkeypatch.setattr(os, "lstat", _mismatch_lstat)
    entered = False
    with (
        pytest.raises(BlockingIOError),
        models_mod._target_install_lock(target_fail, timeout_s=0.12),
    ):
        entered = True
    assert entered is False
    assert open_calls >= 2

    # 2. Transient OSError on reopen retries and acquires lock cleanly once os.open recovers.
    import fcntl

    target_ok = tmp_path / "model_retry"
    retry_opens = 0
    retry_lstat_mismatched = False
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def _retry_open(path: str, flags: int, mode: int = 0o777) -> int:
        nonlocal retry_opens
        if ".mysky_model_" in str(path):
            retry_opens += 1
            if retry_opens == 2:
                raise OSError(errno.EAGAIN, "transient reopen error")
        return real_open(path, flags, mode)

    def _retry_lstat(path: os.PathLike[str] | str) -> os.stat_result:
        nonlocal retry_lstat_mismatched
        res = real_lstat(path)
        if ".mysky_model_" in str(path) and not retry_lstat_mismatched:
            retry_lstat_mismatched = True
            return os.stat_result((res.st_mode, -1, res.st_dev, *res[3:]))
        return res

    def _rec_flock(fd: int, operation: int) -> None:
        if operation & fcntl.LOCK_EX:
            flock_fds.append(fd)
        real_flock(fd, operation)

    monkeypatch.setattr(os, "open", _retry_open)
    monkeypatch.setattr(os, "lstat", _retry_lstat)
    monkeypatch.setattr(fcntl, "flock", _rec_flock)
    entered_retry = False
    with models_mod._target_install_lock(target_ok, timeout_s=0.5):
        entered_retry = True
    assert entered_retry is True
    assert retry_opens == 3
    assert len(flock_fds) == 2

    # 3. Persistent lstat OSError (statfail) & repeated inode mismatch (repeatMismatch) must honor deadline.
    for mode in ("statfail", "repeatMismatch"):
        target_bound = tmp_path / f"model_{mode}"

        def _bad_lstat(
            path: os.PathLike[str] | str,
            *,
            _mode: str = mode,
        ) -> os.stat_result:
            res = real_lstat(path)
            if ".mysky_model_" in str(path):
                if _mode == "statfail":
                    raise OSError(errno.EIO, "persistent lstat failure")
                return os.stat_result((res.st_mode, res.st_ino + 1, res.st_dev, *res[3:]))
            return res

        monkeypatch.setattr(os, "open", real_open)
        monkeypatch.setattr(os, "lstat", _bad_lstat)
        monkeypatch.setattr(fcntl, "flock", real_flock)
        t0 = time.monotonic()
        entered_bad = False
        with (
            pytest.raises(BlockingIOError),
            models_mod._target_install_lock(target_bound, timeout_s=0.12),
        ):
            entered_bad = True
        elapsed = time.monotonic() - t0
        assert entered_bad is False
        assert elapsed < 0.45, f"{mode} exceeded deadline budget: {elapsed:.3f}s"
        # Lock must be cleanly reacquirable once lstat recovers.
        monkeypatch.setattr(os, "lstat", real_lstat)
        with models_mod._target_install_lock(target_bound, timeout_s=0.2):
            pass

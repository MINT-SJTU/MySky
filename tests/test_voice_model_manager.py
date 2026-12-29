"""Unit tests for local voice model progress reporting, cancellation cleanup, inspection, and safe deletion."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import pathlib
import socket
import struct
import tarfile
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from mysky.audio import (
    FIRERED_ASR2_DIR_NAME,
    FIRERED_ASR2_URL,
    GTCRN_DENOISER_FILENAME,
    GTCRN_DENOISER_URL,
    QWEN3_ASR_06B_DIR_NAME,
    QWEN3_ASR_17B_DIR_NAME,
    SILERO_VAD_FILENAME,
    SILERO_VAD_URL,
    VoiceModelDownloadCancelled,
    VoiceModelProgressEvent,
    delete_local_voice_model,
    inspect_local_voice_models,
    setup_local_voice_models,
)
from mysky.audio import asr as asr_mod
from mysky.audio import models as models_mod


def _make_minimal_safetensors(num_floats: int = 128) -> bytes:
    header = json.dumps(
        {
            "w": {
                "dtype": "F32",
                "shape": [num_floats],
                "data_offsets": [0, num_floats * 4],
            }
        }
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + (b"\x00" * (num_floats * 4))


def _make_firered_onnx_bytes(total_bytes: int = 1_050_000) -> bytes:
    def _varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            if val:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def _ld(fnum: int, payload: bytes) -> bytes:
        return _varint((fnum << 3) | 2) + _varint(len(payload)) + payload

    kv_model_type = _ld(1, b"model_type") + _ld(2, b"fire-red-asr-2-ctc")
    kv_vocab = _ld(1, b"vocab_size") + _ld(2, b"1005")
    prefix = _ld(14, kv_model_type) + _ld(14, kv_vocab)
    pad = max(0, total_bytes - len(prefix))
    # Add a harmless unknown-like length-delimited padding field (field 99) so protobuf scan succeeds cleanly.
    if pad > 16:
        filler = _ld(99, b"\x00" * (pad - 10))
        return prefix + filler
    return prefix


def _make_firered_tokens_text(count: int = 1005) -> bytes:
    lines = ["<blk> 0"] + [f"tok{i} {i}" for i in range(1, count)]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _build_firered_tar_bz2(model_bytes: bytes | None = None) -> bytes:
    raw_model = model_bytes if model_bytes is not None else _make_firered_onnx_bytes()
    raw_tokens = _make_firered_tokens_text()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tf:
        for name, data in (
            (f"{FIRERED_ASR2_DIR_NAME}/model.int8.onnx", raw_model),
            (f"{FIRERED_ASR2_DIR_NAME}/tokens.txt", raw_tokens),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeStreamResponse:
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

    def iter_bytes(self, chunk_size: int = 65536) -> Iterator[bytes]:
        _ = chunk_size
        for idx, chunk in enumerate(self._chunks):
            if self._on_chunk_index is not None:
                self._on_chunk_index(self._url, idx)
            yield chunk

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _patch_fake_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
    payloads: dict[str, list[bytes]],
    *,
    include_content_length: bool = True,
    on_chunk_index: Any = None,
) -> None:
    class _FakeClient:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _FakeStreamResponse:
            assert method == "GET"
            chunks = payloads[url]
            return _FakeStreamResponse(
                url,
                chunks,
                include_content_length=include_content_length,
                on_chunk_index=on_chunk_index,
            )

    monkeypatch.setattr(models_mod.httpx, "Client", _FakeClient)


def _split_bytes(data: bytes, n_chunks: int) -> list[bytes]:
    size = max(1, (len(data) + n_chunks - 1) // n_chunks)
    return [data[i : i + size] for i in range(0, len(data), size)]


def _make_qwen3_payloads(model: str, *, source: str = "huggingface") -> dict[str, list[bytes]]:
    valid_st = _make_minimal_safetensors(2048)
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
    shard2_header = json.dumps(
        {"w2": {"dtype": "F32", "shape": [64], "data_offsets": [0, 256]}}
    ).encode("utf-8")
    shard2 = struct.pack("<Q", len(shard2_header)) + shard2_header + (b"\x00" * 256)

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
    # 1. Known Content-Length on tar.bz2 archive + VAD + GTCRN:
    #    weighted monotonic percent across downloading -> extracting -> verifying -> VAD -> GTCRN,
    #    strictly < 100% until manager completion, per-file real bytes, zero `.tmp` filename leakage.
    archive_bytes = _build_firered_tar_bz2()
    payloads = {
        FIRERED_ASR2_URL: _split_bytes(archive_bytes, 6),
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
        asr_model="firered_asr2",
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
    # Full cross-phase percent must be strictly monotonic non-decreasing and never prematurely 100%.
    all_pcts = [float(e.percent) for e in events_known if e.percent is not None]
    assert all_pcts == sorted(all_pcts), f"Non-monotonic progress sequence: {all_pcts}"
    assert all(p < 100.0 for p in all_pcts), f"Must not emit 100% prematurely: {all_pcts}"
    assert all_pcts[-1] == 99.9
    # Per-file byte accounting: each file reports its own bytes (not prior + current).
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
    # Extraction events must never leak `.tmp` temp archive names.
    assert all(".tmp" not in e.current_file for e in ext_events)
    assert all(".tmp" not in e.message for e in ext_events)

    # 2. Unknown Content-Length (server omits header): indeterminate=True, total_bytes=None, percent=None, real bytes increase.
    _patch_fake_httpx_client(monkeypatch, payloads, include_content_length=False)
    events_unknown: list[VoiceModelProgressEvent] = []
    dir_unknown = tmp_path / "unknown"
    res2 = setup_local_voice_models(
        models_dir=dir_unknown,
        asr_model="firered_asr2",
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

    # Pre-install an existing FireRed model + shared VAD/GTCRN to ensure cancellation never damages them.
    archive_bytes = _build_firered_tar_bz2()
    base_payloads = {
        FIRERED_ASR2_URL: _split_bytes(archive_bytes, 2),
        SILERO_VAD_URL: [b"v" * 120_000],
        GTCRN_DENOISER_URL: [b"g" * 60_000],
    }
    _patch_fake_httpx_client(monkeypatch, base_payloads, include_content_length=True)
    setup_local_voice_models(models_dir=models_root, asr_model="firered_asr2")

    # 1. Cancel mid-stream during Qwen3 shard download.
    cancel_ev = threading.Event()
    qwen_payloads = _make_qwen3_payloads("qwen3_asr_06b")
    shard1_url = models_mod.qwen3_asr_file_url("qwen3_asr_06b", "model-00001-of-00002.safetensors")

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
            asr_model="qwen3_asr_06b",
            cancel_event=cancel_ev,
        )

    leftover_tmp = [p for p in models_root.iterdir() if p.name.startswith(".")]
    assert leftover_tmp == [], f"Expected zero leftover temp/stage entries, found {leftover_tmp}"
    assert not (models_root / QWEN3_ASR_06B_DIR_NAME).exists()
    # Existing FireRed model + shared VAD/GTCRN must remain 100% intact.
    inv = inspect_local_voice_models(models_root)
    by_id = {m["id"]: m for m in inv["models"]}
    assert by_id["firered_asr2"]["installed"] is True
    assert by_id["qwen3_asr_06b"]["installed"] is False
    assert inv["silero_vad_ready"] is True
    assert inv["gtcrn_denoiser_ready"] is True

    # 2. Cancel mid-extraction inside _safe_extract_tar_bz2.
    extract_cancel = threading.Event()
    _patch_fake_httpx_client(monkeypatch, base_payloads, include_content_length=True)

    def _on_progress_cancel_on_extract(ev: VoiceModelProgressEvent) -> None:
        if ev.phase == "extracting":
            extract_cancel.set()

    with pytest.raises(VoiceModelDownloadCancelled):
        setup_local_voice_models(
            models_dir=models_root,
            asr_model="firered_asr2",
            force=True,
            cancel_event=extract_cancel,
            progress_cb=_on_progress_cancel_on_extract,
        )
    leftover_after_extract = [p for p in models_root.iterdir() if p.name.startswith(".")]
    assert leftover_after_extract == []
    # Original installed FireRed dir must still be intact because atomic replace never ran.
    inv2 = inspect_local_voice_models(models_root)
    assert {m["id"]: m["installed"] for m in inv2["models"]}["firered_asr2"] is True


def test_inspect_and_delete_local_voice_models_security_and_shared_preservation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_root = tmp_path / "models"
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)

    # Install all 3 models + shared VAD/GTCRN.
    archive_bytes = _build_firered_tar_bz2()
    all_payloads: dict[str, list[bytes]] = {
        FIRERED_ASR2_URL: [archive_bytes],
        **_make_qwen3_payloads("qwen3_asr_06b"),
        **_make_qwen3_payloads("qwen3_asr_17b"),
    }
    _patch_fake_httpx_client(monkeypatch, all_payloads, include_content_length=True)
    setup_local_voice_models(models_dir=models_root, asr_model="qwen3_asr_06b")
    setup_local_voice_models(
        models_dir=models_root, asr_model="qwen3_asr_17b", skip_vad=True, skip_denoiser=True
    )
    setup_local_voice_models(
        models_dir=models_root, asr_model="firered_asr2", skip_vad=True, skip_denoiser=True
    )

    inv = inspect_local_voice_models(models_root)
    by_id = {m["id"]: m for m in inv["models"]}
    assert inv["silero_vad_ready"] is True
    assert inv["gtcrn_denoiser_ready"] is True
    assert by_id["qwen3_asr_06b"]["installed"] is True
    assert by_id["qwen3_asr_06b"]["engine"] == "mlx"
    assert by_id["qwen3_asr_06b"]["supports_source_select"] is True
    assert by_id["qwen3_asr_06b"]["bytes_on_disk"] > 0
    assert by_id["qwen3_asr_17b"]["installed"] is True
    assert by_id["qwen3_asr_17b"]["bytes_on_disk"] > 0
    assert by_id["firered_asr2"]["installed"] is True
    assert by_id["firered_asr2"]["engine"] == "sherpa_onnx"
    assert by_id["firered_asr2"]["supports_source_select"] is False
    assert by_id["firered_asr2"]["bytes_on_disk"] > 1_000_000

    # Non-Apple Silicon without torch/qwen_asr marks 1.7B as installable=False with explicit hint.
    with monkeypatch.context() as mp:
        mp.setattr(asr_mod, "is_apple_silicon", lambda: False)
        mp.setattr(importlib.util, "find_spec", lambda _name: None)
        inv_non_mac = inspect_local_voice_models(models_root)
        by_non_mac = {m["id"]: m for m in inv_non_mac["models"]}
        assert by_non_mac["qwen3_asr_17b"]["installable"] is False
        assert by_non_mac["qwen3_asr_17b"]["engine"] == "unsupported"
        assert "local-asr-torch" in by_non_mac["qwen3_asr_17b"]["install_hint"]
        assert by_non_mac["qwen3_asr_06b"]["engine"] == "sherpa_onnx"
        assert by_non_mac["qwen3_asr_06b"]["supports_source_select"] is False

    # Delete each model one by one and confirm exact freed_bytes and preserved shared VAD/GTCRN.
    size_06 = by_id["qwen3_asr_06b"]["bytes_on_disk"]
    del_06 = delete_local_voice_model("qwen3_asr_06b", models_root)
    assert del_06["ok"] is True
    assert del_06["deleted"] is True
    assert del_06["freed_bytes"] == size_06
    assert set(del_06["remaining_installed"]) == {"qwen3_asr_17b", "firered_asr2"}
    assert not (models_root / QWEN3_ASR_06B_DIR_NAME).exists()
    assert (models_root / SILERO_VAD_FILENAME).is_file()
    assert (models_root / GTCRN_DENOISER_FILENAME).is_file()

    # Idempotent re-delete returns deleted=False, freed_bytes=0.
    del_06_again = delete_local_voice_model("qwen3_asr_06b", models_root)
    assert del_06_again["deleted"] is False
    assert del_06_again["freed_bytes"] == 0

    size_17 = by_id["qwen3_asr_17b"]["bytes_on_disk"]
    del_17 = delete_local_voice_model("qwen3_asr_17b", models_root)
    assert del_17["deleted"] is True
    assert del_17["freed_bytes"] == size_17
    assert del_17["remaining_installed"] == ["firered_asr2"]
    assert not (models_root / QWEN3_ASR_17B_DIR_NAME).exists()

    size_fr = by_id["firered_asr2"]["bytes_on_disk"]
    del_fr = delete_local_voice_model("firered_asr2", models_root)
    assert del_fr["deleted"] is True
    assert del_fr["freed_bytes"] == size_fr
    assert del_fr["remaining_installed"] == []
    assert (models_root / SILERO_VAD_FILENAME).is_file()
    assert (models_root / GTCRN_DENOISER_FILENAME).is_file()

    # Whitelist enforcement rejects arbitrary / traversal model names.
    for bad_id in ("../etc", "silero_vad.onnx", "gtcrn_simple.onnx", "", "whisper"):
        with pytest.raises(ValueError, match="Unsupported asr_model"):
            delete_local_voice_model(bad_id, models_root)

    # Symlink trap: model directory replaced by a symlink to an external victim directory.
    victim_dir = tmp_path / "victim_outside"
    victim_dir.mkdir()
    victim_file = victim_dir / "keep_me.txt"
    victim_file.write_text("precious data", encoding="utf-8")
    symlink_slot = models_root / FIRERED_ASR2_DIR_NAME
    try:
        symlink_slot.symlink_to(victim_dir, target_is_directory=True)
    except OSError:
        pytest.skip("Platform does not permit creating directory symlinks in test sandbox")
    # Byte measurement must NOT follow symlink either.
    inv_sym = inspect_local_voice_models(models_root)
    assert {m["id"]: m["bytes_on_disk"] for m in inv_sym["models"]}["firered_asr2"] == 0
    # Deletion must unlink ONLY the symlink and leave victim_dir completely untouched!
    del_sym = delete_local_voice_model("firered_asr2", models_root)
    assert del_sym["deleted"] is True
    assert del_sym["freed_bytes"] == 0
    assert not symlink_slot.is_symlink() and not symlink_slot.exists()
    assert victim_file.is_file() and victim_file.read_text(encoding="utf-8") == "precious data"

    # Symlinked models_dir root itself is refused for delete and blocked in inspect/reject_symlink_root.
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
            delete_local_voice_model("firered_asr2", root_symlink)
        with pytest.raises(ValueError, match="符号链接"):
            setup_local_voice_models(
                models_dir=root_symlink,
                asr_model="firered_asr2",
                reject_symlink_root=True,
            )
        # CLI default (`reject_symlink_root=False`) preserves existing symlink behavior.
        cli_res = setup_local_voice_models(
            models_dir=root_symlink,
            asr_model="firered_asr2",
            skip_vad=True,
            skip_denoiser=True,
        )
        assert cli_res["ok"] is True


def test_async_stalled_stream_and_real_loopback_stall_cancel_quickly_with_zero_residue(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Stalled AsyncClient stream (simulates mid-body hang with 120s read timeout) cancels in < 1s.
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
        assert models_mod.httpx.Client is models_mod._ORIG_HTTPX_CLIENT
        mp.setattr(models_mod.httpx, "AsyncClient", _StalledAsyncClient)

        def _worker() -> None:
            try:
                setup_local_voice_models(
                    models_dir=models_dir,
                    asr_model="firered_asr2",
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

    # 2. Real loopback TCP server that accepts and hangs forever during TLS handshake:
    #    real httpx.AsyncClient must abort in < 1s on cancel_event without waiting for 15s connect timeout.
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


def test_inspect_local_voice_models_dual_engine_matches_runtime_readiness(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both sherpa_onnx and torch are importable and only Torch 0.6B weights exist, inspect reports installed=True."""
    models_root = tmp_path / "dual_engine"
    torch_dir = models_root / asr_mod.qwen3_asr_torch_dir_name("qwen3_asr_06b")
    torch_dir.mkdir(parents=True)
    cfg = {
        "model_type": "qwen3_asr",
        "thinker_config": {
            "text_config": {"hidden_size": 1024},
            "audio_config": {"d_model": 896},
        },
    }
    for fname in asr_mod.QWEN3_ASR_METADATA_FILES:
        (torch_dir / fname).write_text(
            json.dumps(cfg) if fname == "config.json" else "{}", encoding="utf-8"
        )
    (torch_dir / "model.safetensors").write_bytes(_make_minimal_safetensors(64))

    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in {"sherpa_onnx", "torch", "qwen_asr"} else None,
    )
    inv = inspect_local_voice_models(models_root)
    by_id = {m["id"]: m for m in inv["models"]}
    assert by_id["qwen3_asr_06b"]["engine"] == "torch"
    assert by_id["qwen3_asr_06b"]["installed"] is True
    assert by_id["qwen3_asr_06b"]["supports_source_select"] is True
    assert by_id["qwen3_asr_06b"]["bytes_on_disk"] > 0
    assert inv["silero_vad_ready"] is False
    assert inv["gtcrn_denoiser_ready"] is False

    # Completing missing shared VAD/GTCRN must reuse existing verified Torch weights
    # and MUST NOT download the sherpa-onnx Qwen3-ASR archive or switch runtime engine.
    requested_urls: list[str] = []

    def _component_only_download(url: str, dest: pathlib.Path) -> None:
        requested_urls.append(url)
        if url == SILERO_VAD_URL:
            dest.write_bytes(b"V" * 200_000)
        elif url == GTCRN_DENOISER_URL:
            dest.write_bytes(b"G" * 80_000)
        else:
            raise AssertionError(f"Unexpected ASR download during component repair: {url}")

    summary = setup_local_voice_models(
        models_dir=models_root,
        asr_model="qwen3_asr_06b",
        download_fn=_component_only_download,
        reject_symlink_root=True,
    )
    assert requested_urls == [SILERO_VAD_URL, GTCRN_DENOISER_URL]
    assert summary["artifacts"]["qwen3_asr_06b"]["status"] == "skipped"
    assert summary["artifacts"]["qwen3_asr_06b"]["engine"] == "torch"
    assert not (models_root / models_mod.QWEN3_ASR_06B_ONNX_DIR_NAME).exists()

    inv_after = inspect_local_voice_models(models_root)
    by_id_after = {m["id"]: m for m in inv_after["models"]}
    assert by_id_after["qwen3_asr_06b"]["engine"] == "torch"
    assert by_id_after["qwen3_asr_06b"]["installed"] is True
    assert inv_after["silero_vad_ready"] is True
    assert inv_after["gtcrn_denoiser_ready"] is True


def test_safe_extract_tar_bz2_streaming_cancel_aborts_immediately_and_cleans_up(
    tmp_path: pathlib.Path,
) -> None:
    """Large bz2 archives cancel immediately during streaming decompression without waiting for a full scan."""
    import os

    archive_path = tmp_path / "large_firered.tar.bz2"
    # Wrap incompressible pseudo-random bytes inside a valid protobuf field 99 so ONNX metadata
    # validation passes while bz2 stays multi-MB and performs many 64 KiB reads.
    rand_blob = os.urandom(6 * 1024 * 1024)
    val = len(rand_blob)
    varint_len = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        varint_len.append(b | 0x80 if val else b)
        if not val:
            break
    # Field 99 wire type 2 => (99 << 3) | 2 = 794 => varint [0x9A, 0x06]
    payload = (
        _make_firered_onnx_bytes(1_050_000) + bytes([0x9A, 0x06]) + bytes(varint_len) + rand_blob
    )
    archive_path.write_bytes(_build_firered_tar_bz2(payload))

    # Cancel right after the first progress callback (during streaming bz2 read).
    models_root = tmp_path / "models_cancel"
    models_root.mkdir()
    cancel_ev = threading.Event()
    ext_started = threading.Event()

    def _on_prog(ev: VoiceModelProgressEvent) -> None:
        if ev.phase == "extracting":
            ext_started.set()

    def _copy_archive(url: str, dest: pathlib.Path) -> None:
        assert url == FIRERED_ASR2_URL
        dest.write_bytes(archive_path.read_bytes())

    errors: list[BaseException] = []

    def _run_install() -> None:
        try:
            setup_local_voice_models(
                models_dir=models_root,
                asr_model="firered_asr2",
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

    # Uncancelled full install of the exact same archive succeeds cleanly with zero temp remnants.
    models_ok = tmp_path / "models_ok"
    models_ok.mkdir()
    res = setup_local_voice_models(
        models_dir=models_ok,
        asr_model="firered_asr2",
        download_fn=_copy_archive,
        skip_vad=True,
        skip_denoiser=True,
    )
    assert res["artifacts"]["firered_asr2"]["status"] == "downloaded"
    assert [p.name for p in models_ok.iterdir()] == [FIRERED_ASR2_DIR_NAME]

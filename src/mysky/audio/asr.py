"""Pluggable ASR backend interfaces (HTTP OpenAI-compatible, local FireRedASR2-CTC / SenseVoice ONNX, Mock)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import importlib.util
import io
import os
import pathlib
import re
import threading
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_CTC_SPECIAL_TOKEN_RE = re.compile(r"<[a-z][a-z0-9_]*>", re.IGNORECASE)
_NON_SPEECH_EVENTS: frozenset[str] = frozenset(
    {"bgm", "applause", "laughter", "crying", "sneeze", "cough"}
)
_MIN_SENSEVOICE_MODEL_BYTES = 1_000_000
_MIN_FIRERED_MODEL_BYTES = 1_000_000
_MIN_SENSEVOICE_TOKEN_LINES = 1000
_FIRERED_ONNX_MODEL_TYPE = "fire-red-asr-2-ctc"
_MISSING_SHERPA_ONNX_MSG = (
    "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'，或在设置里切回远端网关识别）"
)
_INCOMPLETE_SENSEVOICE_MODEL_MSG = "本机 SenseVoice 模型或词表文件不完整（请重新下载完整模型到 ~/.cache/mysky/models/ 或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"
_MISSING_FIRERED_MODEL_MSG = "未找到本机 FireRedASR2 模型文件（请运行 mysky setup-voice 一键下载，或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"
_INCOMPLETE_FIRERED_MODEL_MSG = "本机 FireRedASR2 模型或词表文件不完整（请运行 mysky setup-voice --force 重新下载，或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"
_INCOMPATIBLE_FIRERED_MODEL_MSG = "检测到不兼容的旧版本机语音模型，MySky 已升级为 FireRedASR2-CTC（请运行 mysky setup-voice 重新下载，并清空或更新 MYSKY_LOCAL_ASR_MODEL_DIR；文字输入不受影响）"
_UPGRADE_SHERPA_FIRERED_MSG = "本机 sherpa-onnx 版本过旧，不支持 FireRedASR2-CTC（请运行 pip install -U 'mysky[local-asr]' 升级）"
_CLOSED_SENTINEL: Any = object()


def _incompatible_firered_model_msg(detected_type: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "", (detected_type or "").strip())[:40]
    if not clean:
        return _INCOMPATIBLE_FIRERED_MODEL_MSG
    return (
        f"检测到不兼容的本机语音模型（{clean}），MySky 已升级为 FireRedASR2-CTC"
        "（请运行 mysky setup-voice 重新下载，并清空或更新 MYSKY_LOCAL_ASR_MODEL_DIR；文字输入不受影响）"
    )


def _read_proto_varint(fh: Any, limit: int) -> int | None:
    shift = 0
    value = 0
    while True:
        if fh.tell() >= limit:
            return None
        raw = fh.read(1)
        if not raw:
            return None
        byte = raw[0]
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value
        shift += 7
        if shift > 63:
            return None


def _iter_proto_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Parse small in-memory protobuf wire messages into `(field_num, wire_type, value)` triples."""
    out: list[tuple[int, int, Any]] = []
    idx = 0
    n = len(buf)
    while idx < n:
        tag = 0
        shift = 0
        while idx < n:
            b = buf[idx]
            idx += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
            if shift > 63:
                return out
        else:
            return out
        fnum = tag >> 3
        wtype = tag & 7
        if fnum <= 0:
            return out
        if wtype == 0:
            val = 0
            shift = 0
            while idx < n:
                b = buf[idx]
                idx += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
                if shift > 63:
                    return out
            else:
                return out
            out.append((fnum, wtype, val))
        elif wtype == 1:
            if idx + 8 > n:
                return out
            out.append((fnum, wtype, buf[idx : idx + 8]))
            idx += 8
        elif wtype == 5:
            if idx + 4 > n:
                return out
            out.append((fnum, wtype, buf[idx : idx + 4]))
            idx += 4
        elif wtype == 2:
            length = 0
            shift = 0
            while idx < n:
                b = buf[idx]
                idx += 1
                length |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
                if shift > 63:
                    return out
            else:
                return out
            if length < 0 or idx + length > n:
                return out
            out.append((fnum, wtype, buf[idx : idx + length]))
            idx += length
        else:
            return out
    return out


def _parse_onnx_kv_entry(buf: bytes) -> tuple[str, str]:
    key = ""
    val = ""
    for fnum, wtype, chunk in _iter_proto_fields(buf):
        if wtype != 2:
            return "", ""
        if fnum == 1:
            key = chunk.decode("utf-8", errors="replace")
        elif fnum == 2:
            val = chunk.decode("utf-8", errors="replace")
    return key, val


def _parse_onnx_output_value_info(buf: bytes) -> tuple[str, list[int | str | None]]:
    """Decode an ONNX `ValueInfoProto` into `(name, dims)` without external protobuf libraries."""
    name = ""
    dims: list[int | str | None] = []
    for fnum, wtype, val in _iter_proto_fields(buf):
        if fnum == 1 and wtype == 2:
            name = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 2:  # TypeProto
            for tf, tw, tv in _iter_proto_fields(val):
                if tf == 1 and tw == 2:  # TypeProto.Tensor
                    for sf, sw, sv in _iter_proto_fields(tv):
                        if sf == 2 and sw == 2:  # TensorShapeProto
                            for df, dw, dv in _iter_proto_fields(sv):
                                if df == 1 and dw == 2:  # TensorShapeProto.Dimension
                                    dval: int | str | None = None
                                    for kf, kw, kv in _iter_proto_fields(dv):
                                        if kf == 1 and kw == 0:
                                            dval = int(kv)
                                        elif kf == 2 and kw == 2:
                                            dval = kv.decode("utf-8", errors="replace")
                                    dims.append(dval)
    return name, dims


def _scan_onnx_graph_vocab_size(fh: Any, graph_end: int) -> int | None:
    """Scan `GraphProto.output` (field 12) seeking past nodes/initializers for CTC vocab dim."""
    fallback_vocab: int | None = None
    for _ in range(16384):
        if fh.tell() >= graph_end:
            break
        tag = _read_proto_varint(fh, graph_end)
        if tag is None or tag == 0:
            break
        fnum = tag >> 3
        wtype = tag & 7
        if fnum <= 0:
            break
        if wtype == 0:
            if _read_proto_varint(fh, graph_end) is None:
                break
        elif wtype == 1:
            if fh.tell() + 8 > graph_end:
                break
            fh.seek(8, os.SEEK_CUR)
        elif wtype == 5:
            if fh.tell() + 4 > graph_end:
                break
            fh.seek(4, os.SEEK_CUR)
        elif wtype == 2:
            length = _read_proto_varint(fh, graph_end)
            if length is None or length < 0 or fh.tell() + length > graph_end:
                break
            if fnum == 12 and 0 < length <= 65536:
                out_name, dims = _parse_onnx_output_value_info(fh.read(length))
                if dims and isinstance(dims[-1], int) and dims[-1] > 0:
                    if out_name == "log_probs":
                        return dims[-1]
                    if len(dims) == 3 and fallback_vocab is None:
                        fallback_vocab = dims[-1]
            else:
                fh.seek(length, os.SEEK_CUR)
        else:
            break
    return fallback_vocab


def read_onnx_model_info(model_path: pathlib.Path) -> tuple[str | None, int | None]:
    """Read ONNX `metadata_props['model_type']` and CTC output vocab size in O(1)-seek I/O."""
    try:
        file_size = model_path.stat().st_size
    except OSError:
        return None, None
    if file_size <= 0:
        return None, None
    model_type: str | None = None
    vocab_size: int | None = None
    try:
        with model_path.open("rb") as fh:
            for _ in range(4096):
                if fh.tell() >= file_size:
                    break
                tag = _read_proto_varint(fh, file_size)
                if tag is None or tag == 0:
                    return None, None
                fnum = tag >> 3
                wtype = tag & 7
                if fnum <= 0:
                    return None, None
                if wtype == 0:
                    if _read_proto_varint(fh, file_size) is None:
                        return None, None
                elif wtype == 1:
                    if fh.tell() + 8 > file_size:
                        return None, None
                    fh.seek(8, os.SEEK_CUR)
                elif wtype == 5:
                    if fh.tell() + 4 > file_size:
                        return None, None
                    fh.seek(4, os.SEEK_CUR)
                elif wtype == 2:
                    length = _read_proto_varint(fh, file_size)
                    if length is None or length < 0 or fh.tell() + length > file_size:
                        return None, None
                    if fnum == 14 and 0 < length <= 65536:
                        key, val = _parse_onnx_kv_entry(fh.read(length))
                        if key == "model_type":
                            model_type = val.strip()
                        elif key == "vocab_size" and vocab_size is None:
                            with contextlib.suppress(ValueError):
                                parsed_vocab = int(val.strip())
                                if parsed_vocab > 0:
                                    vocab_size = parsed_vocab
                    elif fnum == 7 and vocab_size is None:
                        graph_end = fh.tell() + length
                        vocab_size = _scan_onnx_graph_vocab_size(fh, graph_end)
                        fh.seek(graph_end, os.SEEK_SET)
                    else:
                        fh.seek(length, os.SEEK_CUR)
                else:
                    return None, None
    except OSError:
        return None, None
    return model_type, vocab_size


def read_onnx_model_type(model_path: pathlib.Path) -> str | None:
    """Read ONNX `ModelProto.metadata_props['model_type']` in O(1) I/O without loading weights."""
    return read_onnx_model_info(model_path)[0]


_CTC_BLANK_TOKENS: frozenset[str] = frozenset({"<blk>", "<eps>", "<blank>"})
_SENSEVOICE_TOKEN_MARKERS: tuple[str, ...] = ("<|zh|>", "<|en|>", "<|NEUTRAL|>", "<|Speech|>")


def _tokens_look_like_sensevoice(tokens_path: pathlib.Path) -> bool:
    """Detect legacy SenseVoice token tables (`<|zh|>`, `<|en|>`, `<|NEUTRAL|>`, `<|Speech|>`)."""
    try:
        with tokens_path.open("rb") as fh:
            for idx, raw_line in enumerate(fh):
                line = raw_line.decode("utf-8", errors="ignore")
                if any(m in line for m in _SENSEVOICE_TOKEN_MARKERS):
                    return True
                if idx >= 63:
                    break
            # SenseVoice special markers live near the end of its ~25k-line tokens.txt.
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size > 0:
                fh.seek(max(0, size - 16384), os.SEEK_SET)
                tail = fh.read().decode("utf-8", errors="ignore")
                if any(m in tail for m in _SENSEVOICE_TOKEN_MARKERS):
                    return True
    except OSError:
        return False
    return False


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def strip_sensevoice_tags(text: str) -> str:
    """Remove inline SenseVoice metadata tokens (`<|zh|>`, `<|NEUTRAL|>`, etc.)."""
    return _SENSEVOICE_TAG_RE.sub("", text or "").strip()


def _model_files_in_dir(directory: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path] | None:
    try:
        if not directory.is_dir():
            return None
        tokens = directory / "tokens.txt"
        if not tokens.is_file() or tokens.stat().st_size <= 0:
            return None
        for candidate in ("model.int8.onnx", "model.onnx"):
            model_path = directory / candidate
            if model_path.is_file() and model_path.stat().st_size > 0:
                return model_path, tokens
    except OSError:
        return None
    return None


def _default_model_cache_root() -> pathlib.Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = pathlib.Path(xdg).expanduser() if xdg else pathlib.Path.home() / ".cache"
    return base / "mysky" / "models"


def _is_firered_dir_name(name: str) -> bool:
    low = name.lower()
    return "fire-red" in low or "firered" in low


def resolve_local_firered_files(model_dir: str = "") -> tuple[pathlib.Path, pathlib.Path] | None:
    """Locate FireRedASR2-CTC ONNX (`model.int8.onnx` or `model.onnx`) and `tokens.txt` on disk.

    When `model_dir` is explicitly configured, checks `model_dir` directly first and then
    1-level child directories matching `fire-red` / `firered`. When auto-scanning the default
    cache `~/.cache/mysky/models/`, ONLY matches `fire-red` / `firered` child directories so
    an older SenseVoice directory is never mistakenly loaded into `from_fire_red_asr_ctc`.
    """
    explicit = model_dir.strip()
    if explicit:
        root = pathlib.Path(explicit).expanduser()
        direct = _model_files_in_dir(root)
        if direct is not None:
            return direct
        roots = [root]
    else:
        roots = [_default_model_cache_root()]

    for root in roots:
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        children: list[pathlib.Path] = []
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir() and _is_firered_dir_name(entry.name):
                    children.append(entry)
        children.sort(
            key=lambda p: (
                0 if "asr2" in p.name.lower() else 1,
                0 if "ctc" in p.name.lower() else 1,
                p.name,
            )
        )
        for child in children:
            found = _model_files_in_dir(child)
            if found is not None:
                return found
    return None


def resolve_local_sensevoice_files(model_dir: str = "") -> tuple[pathlib.Path, pathlib.Path] | None:
    """Locate SenseVoice ONNX (`model.int8.onnx` or `model.onnx`) and `tokens.txt` on disk."""
    roots: list[pathlib.Path] = []
    if model_dir.strip():
        roots.append(pathlib.Path(model_dir.strip()).expanduser())
    else:
        roots.append(_default_model_cache_root())

    for root in roots:
        direct = _model_files_in_dir(root)
        if direct is not None:
            return direct
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        children: list[pathlib.Path] = []
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir():
                    children.append(entry)
        children.sort(key=lambda p: (0 if "sense" in p.name.lower() else 1, p.name))
        for child in children:
            found = _model_files_in_dir(child)
            if found is not None:
                return found
    return None


def _inspect_tokens_table(tokens_path: pathlib.Path) -> tuple[bool, bool, bool, int]:
    """Single-pass UTF-8 token table check returning `(valid_ids, has_ctc_blank, has_sensevoice_markers, count)`."""
    ids: set[int] = set()
    count = 0
    min_id: int | None = None
    max_id = -1
    has_ctc_blank = False
    has_sensevoice_markers = False
    try:
        with tokens_path.open("r", encoding="utf-8", errors="strict") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.rsplit(maxsplit=1)
                if len(parts) == 1 and " " in line:
                    parts = line.rsplit(" ", 1)
                if len(parts) != 2 or not parts[0]:
                    return False, False, False, 0
                symbol = parts[0].strip()
                if symbol in _CTC_BLANK_TOKENS:
                    has_ctc_blank = True
                if not has_sensevoice_markers and any(
                    m in symbol for m in _SENSEVOICE_TOKEN_MARKERS
                ):
                    has_sensevoice_markers = True
                token_id = int(parts[1])
                if token_id < 0 or token_id in ids:
                    return False, False, False, 0
                ids.add(token_id)
                count += 1
                if min_id is None or token_id < min_id:
                    min_id = token_id
                if token_id > max_id:
                    max_id = token_id
    except (OSError, UnicodeDecodeError, ValueError):
        return False, False, False, 0
    valid_ids = (
        count >= _MIN_SENSEVOICE_TOKEN_LINES
        and len(ids) == count
        and min_id == 0
        and max_id == count - 1
    )
    return valid_ids, has_ctc_blank, has_sensevoice_markers, count


def _validate_sensevoice_tokens_file(tokens_path: pathlib.Path) -> bool:
    """Verify UTF-8 `tokens.txt` contains contiguous 0..N-1 token IDs without gaps."""
    return _inspect_tokens_table(tokens_path)[0]


def _has_complete_sensevoice_files(model_path: pathlib.Path, tokens_path: pathlib.Path) -> bool:
    try:
        if model_path.stat().st_size < _MIN_SENSEVOICE_MODEL_BYTES:
            return False
    except OSError:
        return False
    return _validate_sensevoice_tokens_file(tokens_path)


def _inspect_firered_files(model_path: pathlib.Path, tokens_path: pathlib.Path) -> tuple[bool, str]:
    """Single authoritative completeness + ONNX/tokens compatibility check for FireRedASR2-CTC."""
    try:
        size = model_path.stat().st_size
    except OSError:
        return False, _INCOMPLETE_FIRERED_MODEL_MSG
    valid_ids, has_ctc_blank, looks_like_sensevoice, token_count = _inspect_tokens_table(
        tokens_path
    )
    if size < _MIN_FIRERED_MODEL_BYTES or not valid_ids:
        return False, _INCOMPLETE_FIRERED_MODEL_MSG
    # Check token-table compatibility BEFORE accepting ONNX model_type so a mixed directory
    # (FireRed ONNX + legacy SenseVoice tokens.txt without <blk>/<eps>/<blank>) never skips
    # reinstall or aborts the daemon with exit(255) inside sherpa-onnx C++.
    if looks_like_sensevoice:
        return False, _incompatible_firered_model_msg("sense_voice_ctc")
    if not has_ctc_blank:
        return False, _incompatible_firered_model_msg("missing_ctc_blank")
    detected_type, expected_vocab_size = read_onnx_model_info(model_path)
    if detected_type == _FIRERED_ONNX_MODEL_TYPE:
        if expected_vocab_size is not None and token_count != expected_vocab_size:
            return False, _INCOMPLETE_FIRERED_MODEL_MSG
        return True, "files_present_unverified"
    if detected_type:
        return False, _incompatible_firered_model_msg(detected_type)
    return False, _INCOMPLETE_FIRERED_MODEL_MSG


def _has_complete_firered_files(model_path: pathlib.Path, tokens_path: pathlib.Path) -> bool:
    return _inspect_firered_files(model_path, tokens_path)[0]


def probe_local_asr_status(model_dir: str = "") -> tuple[bool, str]:
    """Check whether local `sherpa-onnx` FireRedASR2-CTC runtime and model weights are installed."""
    if importlib.util.find_spec("sherpa_onnx") is None:
        return False, _MISSING_SHERPA_ONNX_MSG
    files = resolve_local_firered_files(model_dir)
    if files is None:
        return False, _MISSING_FIRERED_MODEL_MSG
    return _inspect_firered_files(*files)


class ASRBackend(ABC):
    @abstractmethod
    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class MockASRBackend(ASRBackend):
    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or ["click confirm"])
        self._idx = 0

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if not pcm16:
            return ""
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return text


class HttpASRBackend(ASRBackend):
    """Calls any OpenAI-compatible `/v1/audio/transcriptions` endpoint configured via env."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        api_key: str = "",
        model: str = "whisper-1",
        timeout_s: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if not pcm16:
            return ""
        wav_data = pcm16_to_wav_bytes(pcm16, sample_rate=sample_rate)
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        files = {"file": ("utterance.wav", wav_data, "audio/wav")}
        data = {"model": self.model}
        resp = await self._client.post(self.endpoint_url, headers=headers, files=files, data=data)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError("ASR backend returned non-object JSON payload")
        raw_segments = payload.get("segments")
        if isinstance(raw_segments, list) and raw_segments:
            dict_segments = [s for s in raw_segments if isinstance(s, dict)]
            if dict_segments and all(
                (
                    isinstance(s.get("no_speech_prob"), int | float)
                    and not isinstance(s.get("no_speech_prob"), bool)
                    and float(s["no_speech_prob"]) > 0.85
                )
                or (
                    isinstance(s.get("compression_ratio"), int | float)
                    and not isinstance(s.get("compression_ratio"), bool)
                    and float(s["compression_ratio"]) > 2.8
                )
                for s in dict_segments
            ):
                return ""
        return str(payload.get("text") or "").strip()


class _LocalOnnxASRBackendBase(ASRBackend):
    """Shared single-thread executor and safe-close lifecycle for on-device ONNX ASR backends."""

    def __init__(
        self,
        *,
        model_dir: str = "",
        num_threads: int = 0,
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_dir = model_dir.strip()
        cpu_count = os.cpu_count() or 2
        auto_threads = min(4, max(2, cpu_count // 2)) if cpu_count >= 2 else 1
        self.num_threads = (
            max(1, min(8, int(num_threads))) if int(num_threads) > 0 else auto_threads
        )
        self._recognizer_factory = recognizer_factory
        self._recognizer: Any | None = None
        self._load_lock = threading.Lock()
        self._futures_lock = threading.Lock()
        self._pending_futures: set[concurrent.futures.Future[Any]] = set()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mysky-local-asr"
        )
        self._closed = False
        self._leading_silence_pad_s: float = 0.0

    @abstractmethod
    def _ensure_loaded_sync(self) -> Any:
        raise NotImplementedError

    @abstractmethod
    def _format_decode_result(self, res: Any) -> str:
        raise NotImplementedError

    def _decode_sync(self, pcm16: bytes, sample_rate: int) -> str:
        if self._closed:
            return ""
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable <= 0:
            return ""
        samples = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        if self._closed or samples.size == 0:
            return ""
        max_abs = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
        # Guard against dead-silence hallucinations on zero/near-zero buffers without
        # swallowing short quiet utterances padded with pre-roll and silence.
        if max_abs < 0.003 or (rms < 0.0005 and max_abs < 0.008):
            return ""
        rec = self._ensure_loaded_sync()
        if self._closed:
            return ""
        if self._leading_silence_pad_s > 0.0:
            pad_samples = int(max(8000, int(sample_rate)) * self._leading_silence_pad_s)
            if pad_samples > 0:
                samples = np.concatenate((np.zeros(pad_samples, dtype=np.float32), samples))
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        if self._closed:
            return ""
        return self._format_decode_result(stream.result)

    async def _await_executor_future(
        self,
        fut: concurrent.futures.Future[Any],
        *,
        return_empty_on_close: bool,
    ) -> Any:
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[Any] = loop.create_future()

        def _on_fut_done(done_fut: concurrent.futures.Future[Any]) -> None:
            def _resolve() -> None:
                if waiter.done():
                    return
                if done_fut.cancelled():
                    if self._closed:
                        waiter.set_result(_CLOSED_SENTINEL)
                    else:
                        waiter.cancel()
                    return
                exc = done_fut.exception()
                if exc is not None:
                    waiter.set_exception(exc)
                else:
                    waiter.set_result(done_fut.result())

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve)

        with self._futures_lock:
            self._pending_futures.add(fut)
            if self._closed:
                fut.cancel()
        fut.add_done_callback(_on_fut_done)
        try:
            result = await waiter
        except asyncio.CancelledError:
            fut.cancel()
            raise
        except RuntimeError as exc:
            if self._closed:
                if return_empty_on_close:
                    return ""
                raise RuntimeError("Local ASR backend is closed") from exc
            raise
        finally:
            with self._futures_lock:
                self._pending_futures.discard(fut)
        if result is _CLOSED_SENTINEL or self._closed:
            if return_empty_on_close:
                return ""
            raise RuntimeError("Local ASR backend is closed")
        return result

    async def ensure_ready(self) -> None:
        """Eagerly validate and load the local ONNX recognizer on the worker thread."""
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")
        try:
            fut = self._executor.submit(self._ensure_loaded_sync)
        except RuntimeError as exc:
            if self._closed:
                raise RuntimeError("Local ASR backend is closed") from exc
            raise
        await self._await_executor_future(fut, return_empty_on_close=False)

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        if self._closed or not pcm16:
            return ""
        try:
            fut = self._executor.submit(self._decode_sync, pcm16, max(8000, int(sample_rate)))
        except RuntimeError:
            if self._closed:
                return ""
            raise
        result = await self._await_executor_future(fut, return_empty_on_close=True)
        return str(result)

    async def close(self) -> None:
        self._closed = True
        with self._futures_lock:
            for fut in list(self._pending_futures):
                fut.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)


class SenseVoiceLocalASRBackend(_LocalOnnxASRBackendBase):
    """On-device SenseVoiceSmall INT8 ONNX recognizer powered by optional `sherpa-onnx`."""

    def __init__(
        self,
        *,
        model_dir: str = "",
        language: str = "auto",
        num_threads: int = 0,
        use_itn: bool = True,
        allowed_languages: frozenset[str] | None = None,
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            num_threads=num_threads,
            recognizer_factory=recognizer_factory,
        )
        self.language = (language or "auto").strip().lower() or "auto"
        self.use_itn = bool(use_itn)
        self.allowed_languages = allowed_languages

    def _ensure_loaded_sync(self) -> Any:
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")
        if self._recognizer is not None:
            return self._recognizer
        with self._load_lock:
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            if self._recognizer is not None:
                return self._recognizer
            files = resolve_local_sensevoice_files(self.model_dir)
            if files is None:
                raise RuntimeError(
                    "未找到本机 SenseVoice 模型文件（请放到 ~/.cache/mysky/models/ 或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"
                )
            model_path, tokens_path = files
            resolved_factory: Callable[..., Any]
            if self._recognizer_factory is not None:
                resolved_factory = self._recognizer_factory
            else:
                if not _validate_sensevoice_tokens_file(tokens_path):
                    raise RuntimeError(_INCOMPLETE_SENSEVOICE_MODEL_MSG)
                try:
                    import sherpa_onnx
                except ImportError as exc:
                    raise RuntimeError(_MISSING_SHERPA_ONNX_MSG) from exc
                resolved_factory = sherpa_onnx.OfflineRecognizer.from_sense_voice
            lang_arg = "" if self.language == "auto" else self.language
            try:
                rec = resolved_factory(
                    model=str(model_path),
                    tokens=str(tokens_path),
                    num_threads=self.num_threads,
                    language=lang_arg,
                    use_itn=self.use_itn,
                )
                if self._recognizer_factory is None:
                    probe_stream = rec.create_stream()
                    probe_stream.accept_waveform(16000, np.zeros(1600, dtype=np.float32))
                    rec.decode_stream(probe_stream)
            except Exception as exc:
                msg = f"本机 SenseVoice 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = rec
            return self._recognizer

    def _format_decode_result(self, res: Any) -> str:
        raw_text = str(getattr(res, "text", "") or "")
        raw_text_lower = raw_text.lower()
        raw_lang = strip_sensevoice_tags(str(getattr(res, "lang", "") or "")).lower()
        raw_lang_tag = str(getattr(res, "lang", "") or "").strip().lower()
        raw_event = str(getattr(res, "event", "") or "").strip().lower()
        if "nospeech" in raw_lang_tag or "<|nospeech|>" in raw_text_lower:
            return ""
        if any(ev in raw_event or f"<|{ev}|>" in raw_text_lower for ev in _NON_SPEECH_EVENTS):
            return ""
        if self.allowed_languages is not None:
            detected = raw_lang or raw_lang_tag.strip("<|> ")
            if detected and detected not in self.allowed_languages:
                return ""
        return strip_sensevoice_tags(raw_text)


class FireRedLocalASRBackend(_LocalOnnxASRBackendBase):
    """On-device FireRedASR2-CTC INT8 bilingual (zh/en) ONNX recognizer via `sherpa-onnx`."""

    def __init__(
        self,
        *,
        model_dir: str = "",
        num_threads: int = 0,
        decoding_method: str = "greedy_search",
        provider: str = "cpu",
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            num_threads=num_threads,
            recognizer_factory=recognizer_factory,
        )
        self.decoding_method = (decoding_method or "greedy_search").strip() or "greedy_search"
        self.provider = (provider or "cpu").strip() or "cpu"
        # Prepend 200ms leading silence so FireRedASR2-CTC's conv+LFR encoder has clean left
        # context for utterance-initial plosives (e.g. "停一下" / "停下" / "点左边").
        self._leading_silence_pad_s = 0.20

    def _ensure_loaded_sync(self) -> Any:
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")
        if self._recognizer is not None:
            return self._recognizer
        with self._load_lock:
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            if self._recognizer is not None:
                return self._recognizer
            files = resolve_local_firered_files(self.model_dir)
            if files is None:
                raise RuntimeError(_MISSING_FIRERED_MODEL_MSG)
            model_path, tokens_path = files
            resolved_factory: Callable[..., Any]
            if self._recognizer_factory is not None:
                resolved_factory = self._recognizer_factory
            else:
                # Guard BEFORE invoking sherpa-onnx C++ because `from_fire_red_asr_ctc` calls
                # process exit(255) on incompatible or truncated ONNX metadata.
                ok_files, detail = _inspect_firered_files(model_path, tokens_path)
                if not ok_files:
                    raise RuntimeError(detail)
                try:
                    import sherpa_onnx
                except ImportError as exc:
                    raise RuntimeError(_MISSING_SHERPA_ONNX_MSG) from exc
                raw_factory = getattr(sherpa_onnx.OfflineRecognizer, "from_fire_red_asr_ctc", None)
                if not callable(raw_factory):
                    raise RuntimeError(_UPGRADE_SHERPA_FIRERED_MSG)
                resolved_factory = raw_factory
            try:
                rec = resolved_factory(
                    model=str(model_path),
                    tokens=str(tokens_path),
                    num_threads=self.num_threads,
                    decoding_method=self.decoding_method,
                    provider=self.provider,
                )
                if self._recognizer_factory is None:
                    probe_stream = rec.create_stream()
                    probe_stream.accept_waveform(16000, np.zeros(1600, dtype=np.float32))
                    rec.decode_stream(probe_stream)
            except Exception as exc:
                msg = f"本机 FireRedASR2 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = rec
            return self._recognizer

    def _format_decode_result(self, res: Any) -> str:
        raw_text = str(getattr(res, "text", "") or "")
        cleaned = _CTC_SPECIAL_TOKEN_RE.sub("", strip_sensevoice_tags(raw_text))
        return cleaned.strip()

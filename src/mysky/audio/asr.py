"""Pluggable ASR backend interfaces (Qwen3-ASR via MLX / sherpa-onnx ONNX / PyTorch CUDA, FireRedASR2-CTC ONNX, Mock)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import importlib.util
import json
import math
import os
import pathlib
import platform
import re
import stat
import struct
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from ..config import DEFAULT_LOCAL_ASR_MODEL, LOCAL_ASR_MODELS, AudioSettings, LocalAsrModel

_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_CTC_SPECIAL_TOKEN_RE = re.compile(r"<[a-z][a-z0-9_]*>", re.IGNORECASE)
_MIN_FIRERED_MODEL_BYTES = 1_000_000
_MIN_TOKEN_LINES = 1000
_FIRERED_ONNX_MODEL_TYPE = "fire-red-asr-2-ctc"
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
# Official safetensors Dtype bit-widths (up through safetensors 0.8.x).
_SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}

QWEN3_ASR_06B_REPO_ID = "mlx-community/Qwen3-ASR-0.6B-8bit"
QWEN3_ASR_17B_REPO_ID = "mlx-community/Qwen3-ASR-1.7B-4bit"
QWEN3_ASR_06B_DIR_NAME = "mlx-community--Qwen3-ASR-0.6B-8bit"
QWEN3_ASR_17B_DIR_NAME = "mlx-community--Qwen3-ASR-1.7B-4bit"
QWEN3_ASR_06B_ONNX_DIR_NAME = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
QWEN3_ASR_06B_TORCH_REPO_ID = "Qwen/Qwen3-ASR-0.6B"
QWEN3_ASR_17B_TORCH_REPO_ID = "Qwen/Qwen3-ASR-1.7B"
QWEN3_ASR_06B_TORCH_DIR_NAME = "Qwen--Qwen3-ASR-0.6B"
QWEN3_ASR_17B_TORCH_DIR_NAME = "Qwen--Qwen3-ASR-1.7B"
QWEN3_ASR_ONNX_TOKENIZER_FILES: tuple[str, ...] = (
    "vocab.json",
    "merges.txt",
    "tokenizer_config.json",
)
_MIN_QWEN3_ONNX_FILE_BYTES = 1_000_000
Qwen3AsrEngine = Literal["mlx", "sherpa_onnx", "torch", "unsupported"]
QWEN3_ASR_METADATA_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "chat_template.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)
DEFAULT_QWEN3_ASR_HOTWORDS: tuple[str, ...] = (
    "MySky",
    "Chrome",
    "Google Chrome",
    "Safari",
    "VS Code",
    "Terminal",
    "Finder",
    "TextEdit",
    "GitHub",
    "issue",
    "GitHub Issue",
    "Pull Request",
    "PR",
    "repo",
    "commit",
    "branch",
    "tab",
    "URL",
    "WeChat",
    "微信",
    "飞书",
    "小红书",
    "B站",
    "知乎",
    "Command",
    "Escape",
    "Confirm",
)
_ROLLING_CONTEXT_MAX_CHARS = 120
_ROLLING_CONTEXT_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]+")

_MISSING_SHERPA_ONNX_MSG = "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'）"
_MISSING_MLX_AUDIO_MSG = "未安装 mlx-audio（运行 pip install 'mysky[local-asr]'）"
_NON_APPLE_SILICON_QWEN3_MSG = (
    "Qwen3-ASR (MLX) 仅支持 Apple Silicon macOS；当前平台请切换为小红书备选模型 FireRedASR2-CTC"
    "（在设置中选择或运行 mysky setup-voice --asr-model firered_asr2）"
)
_MISSING_FIRERED_MODEL_MSG = (
    "未找到本机 FireRedASR2 模型文件（请运行 mysky setup-voice --asr-model firered_asr2 按需下载，"
    "或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"
)
_INCOMPLETE_FIRERED_MODEL_MSG = (
    "本机 FireRedASR2 模型或词表文件不完整（请运行 mysky setup-voice --asr-model firered_asr2 --force 重新下载，"
    "或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"
)
_INCOMPATIBLE_FIRERED_MODEL_MSG = (
    "检测到不兼容的旧版本机语音模型，备选 CPU 引擎要求 FireRedASR2-CTC"
    "（请运行 mysky setup-voice --asr-model firered_asr2 重新下载，并清空或更新 MYSKY_LOCAL_ASR_MODEL_DIR；文字输入不受影响）"
)
_UPGRADE_SHERPA_FIRERED_MSG = "本机 sherpa-onnx 版本过旧，不支持 FireRedASR2-CTC（请运行 pip install -U 'mysky[local-asr]' 升级）"
_UPGRADE_SHERPA_QWEN3_MSG = (
    "本机 sherpa-onnx 版本过旧，不支持 Qwen3-ASR（请运行 pip install -U 'mysky[local-asr]' 升级）"
)
_MISSING_QWEN3_TORCH_MSG = (
    "Qwen3-ASR-1.7B 在非 Apple Silicon 平台需要安装 PyTorch + qwen-asr（推荐 NVIDIA GPU CUDA；"
    "运行 pip install 'mysky[local-asr-torch]'），或切换为默认跨平台模型 Qwen3-ASR-0.6B（sherpa-onnx）"
)
_MISSING_QWEN3_ONNX_MSG = (
    "未找到本机 Qwen3-ASR-0.6B (ONNX) 模型文件（请运行 mysky setup-voice 一键下载，"
    "或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"
)
_INCOMPLETE_QWEN3_ONNX_MSG = (
    "本机 Qwen3-ASR-0.6B (ONNX) 模型或分词器文件不完整（请运行 mysky setup-voice --force 重新下载，"
    "或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"
)
_CLOSED_SENTINEL: Any = object()


def is_apple_silicon() -> bool:
    """Return True iff the current host is Apple Silicon macOS (`darwin` + `arm64`)."""
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def is_qwen3_torch_available() -> bool:
    """Return True iff both `torch` and `qwen_asr` are importable in this Python environment."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("qwen_asr") is not None
    )


_CUDA_AVAILABLE_CACHE: bool | None = None


def is_cuda_available() -> bool:
    """Return True iff PyTorch is installed and reports an available CUDA GPU."""
    global _CUDA_AVAILABLE_CACHE
    if importlib.util.find_spec("torch") is None:
        return False
    if _CUDA_AVAILABLE_CACHE is not None:
        return _CUDA_AVAILABLE_CACHE
    try:
        import torch

        _CUDA_AVAILABLE_CACHE = bool(torch.cuda.is_available())
        return _CUDA_AVAILABLE_CACHE
    except Exception:
        return False


def qwen3_asr_torch_dir_name(model: LocalAsrModel) -> str:
    return (
        QWEN3_ASR_17B_TORCH_DIR_NAME if model == "qwen3_asr_17b" else QWEN3_ASR_06B_TORCH_DIR_NAME
    )


def qwen3_asr_torch_repo_id(model: LocalAsrModel) -> str:
    return QWEN3_ASR_17B_TORCH_REPO_ID if model == "qwen3_asr_17b" else QWEN3_ASR_06B_TORCH_REPO_ID


def coerce_local_asr_model(
    raw: object, default: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
) -> LocalAsrModel:
    if isinstance(raw, str):
        clean = raw.strip().lower()
        if clean == "qwen3_asr_06b":
            return "qwen3_asr_06b"
        if clean == "qwen3_asr_17b":
            return "qwen3_asr_17b"
        if clean == "firered_asr2":
            return "firered_asr2"
    return default


def qwen3_asr_display_name(model: LocalAsrModel) -> str:
    return "Qwen3-ASR-1.7B" if model == "qwen3_asr_17b" else "Qwen3-ASR-0.6B"


def qwen3_asr_dir_name(model: LocalAsrModel) -> str:
    return QWEN3_ASR_17B_DIR_NAME if model == "qwen3_asr_17b" else QWEN3_ASR_06B_DIR_NAME


def qwen3_asr_repo_id(model: LocalAsrModel) -> str:
    return QWEN3_ASR_17B_REPO_ID if model == "qwen3_asr_17b" else QWEN3_ASR_06B_REPO_ID


def _setup_cmd_for_model(model: LocalAsrModel) -> str:
    if model == DEFAULT_LOCAL_ASR_MODEL:
        return "mysky setup-voice"
    return f"mysky setup-voice --asr-model {model}"


def _missing_qwen3_model_msg(model: LocalAsrModel) -> str:
    label = qwen3_asr_display_name(model)
    cmd = _setup_cmd_for_model(model)
    return f"未找到本机 {label} 模型文件（请运行 {cmd} 一键下载，或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"


def _incomplete_qwen3_model_msg(model: LocalAsrModel) -> str:
    label = qwen3_asr_display_name(model)
    cmd = _setup_cmd_for_model(model)
    return f"本机 {label} 模型或权重文件不完整（请运行 {cmd} --force 重新下载，或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"


def _incompatible_qwen3_model_msg(model: LocalAsrModel, detected_type: str) -> str:
    label = qwen3_asr_display_name(model)
    cmd = _setup_cmd_for_model(model)
    clean = re.sub(r"[^A-Za-z0-9._-]+", "", (detected_type or "").strip())[:40]
    suffix = f"（{clean}）" if clean else ""
    return (
        f"检测到不兼容的本机语音模型{suffix}，当前选择需要 {label}"
        f"（请运行 {cmd} 重新下载，或更新 MYSKY_LOCAL_ASR_MODEL_DIR；文字输入不受影响）"
    )


def _mismatched_qwen3_variant_msg(
    expected_model: LocalAsrModel,
    detected_model: LocalAsrModel,
) -> str:
    expected_label = qwen3_asr_display_name(expected_model)
    detected_label = qwen3_asr_display_name(detected_model)
    cmd = _setup_cmd_for_model(expected_model)
    return (
        f"检测到不兼容的本机语音模型：指定目录为 {detected_label}，与当前所选 {expected_label} 不匹配"
        f"（请将 MYSKY_LOCAL_ASR_MODEL_DIR 指向模型缓存根目录或对应档位目录，或运行 {cmd}；文字输入不受影响）"
    )


def _incompatible_firered_model_msg(detected_type: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "", (detected_type or "").strip())[:40]
    if not clean:
        return _INCOMPATIBLE_FIRERED_MODEL_MSG
    return (
        f"检测到不兼容的本机语音模型（{clean}），备选 CPU 引擎要求 FireRedASR2-CTC"
        "（请运行 mysky setup-voice --asr-model firered_asr2 重新下载，并清空或更新 MYSKY_LOCAL_ASR_MODEL_DIR；文字输入不受影响）"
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
            if entry.name.startswith("."):
                continue
            with contextlib.suppress(OSError):
                if not entry.is_symlink() and entry.is_dir() and _is_firered_dir_name(entry.name):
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
        count >= _MIN_TOKEN_LINES and len(ids) == count and min_id == 0 and max_id == count - 1
    )
    return valid_ids, has_ctc_blank, has_sensevoice_markers, count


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


def _is_safe_shard_filename(name: str) -> bool:
    if not name or name != name.strip():
        return False
    if name.startswith(".") or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return False
    return name.endswith(".safetensors")


def _strict_json_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _is_contained_regular_file(path: pathlib.Path, base: pathlib.Path) -> bool:
    """Verify `path` resolves to a non-empty regular file strictly contained inside `base`."""
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    if not resolved.is_relative_to(base):
        return False
    try:
        st = resolved.stat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def _inspect_safetensors_keys(path: pathlib.Path) -> set[str] | None:
    """Validate safetensors header, dtypes, shapes, contiguous offsets, and byte length in O(1) I/O."""
    try:
        file_size = path.stat().st_size
    except OSError:
        return None
    if file_size < 16:
        return None
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return None
            header_len = int(struct.unpack("<Q", raw_len)[0])
            if (
                header_len < 2
                or header_len > _MAX_SAFETENSORS_HEADER_BYTES
                or 8 + header_len > file_size
            ):
                return None
            header_raw = fh.read(header_len)
            if len(header_raw) != header_len:
                return None
        header = json.loads(
            header_raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_strict_json_object_pairs,
        )
    except (OSError, UnicodeDecodeError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None

    tensor_keys: set[str] = set()
    intervals: list[tuple[int, int]] = []
    for key, entry in header.items():
        if key == "__metadata__":
            if entry is not None and (
                not isinstance(entry, dict)
                or not all(isinstance(mk, str) and isinstance(mv, str) for mk, mv in entry.items())
            ):
                return None
            continue
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            return None
        dtype = entry.get("dtype")
        if not isinstance(dtype, str):
            return None
        bits = _SAFETENSORS_DTYPE_BITS.get(dtype)
        if bits is None:
            return None
        shape = entry.get("shape")
        if not isinstance(shape, list):
            return None
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                return None
        nelements = math.prod(shape)
        expected_bits = nelements * bits
        if expected_bits % 8 != 0:
            return None
        expected_bytes = expected_bits // 8
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or isinstance(offsets[0], bool)
            or isinstance(offsets[1], bool)
            or not isinstance(offsets[0], int)
            or not isinstance(offsets[1], int)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] - offsets[0] != expected_bytes
        ):
            return None
        tensor_keys.add(key)
        intervals.append((offsets[0], offsets[1]))

    if not tensor_keys:
        return None
    intervals.sort(key=lambda pair: (pair[0], pair[1]))
    cursor = 0
    for start, end in intervals:
        if start != cursor:
            return None
        cursor = end
    if 8 + header_len + cursor != file_size:
        return None
    return tensor_keys


def _inspect_safetensors_file(path: pathlib.Path) -> bool:
    """Validate safetensors header JSON, tensor layout, and exact byte length in O(1) I/O."""
    return _inspect_safetensors_keys(path) is not None


def _is_qwen3_variant_dir_name(name: str, model: LocalAsrModel) -> bool:
    low = name.lower()
    if "qwen3" not in low or "asr" not in low:
        return False
    if model == "qwen3_asr_17b":
        return "1.7b" in low or "17b" in low
    return "0.6b" in low or "06b" in low


def _detect_variant_from_dir_name(name: str) -> LocalAsrModel | None:
    if not name or name.startswith("."):
        return None
    low = name.lower()
    has_06 = "0.6b" in low or "06b" in low
    has_17 = "1.7b" in low or "17b" in low
    if has_06 and not has_17:
        return "qwen3_asr_06b"
    if has_17 and not has_06:
        return "qwen3_asr_17b"
    return None


def _detect_qwen3_asr_variant(
    cfg: dict[str, Any],
    directory: pathlib.Path,
    *,
    resolved_dir: pathlib.Path | None = None,
) -> LocalAsrModel | None:
    """Infer Qwen3-ASR variant (`0.6B` vs `1.7B`) from config architecture, quant bits, or dir name."""
    thinker_cfg = cfg.get("thinker_config")
    text_cfg = (
        thinker_cfg.get("text_config") if isinstance(thinker_cfg, dict) else cfg.get("text_config")
    )
    hidden_size = (
        text_cfg.get("hidden_size") if isinstance(text_cfg, dict) else cfg.get("hidden_size")
    )
    if not isinstance(hidden_size, bool) and isinstance(hidden_size, int):
        if hidden_size == 1024:
            return "qwen3_asr_06b"
        if hidden_size == 2048:
            return "qwen3_asr_17b"

    audio_cfg = (
        thinker_cfg.get("audio_config")
        if isinstance(thinker_cfg, dict)
        else cfg.get("audio_config")
    )
    d_model = audio_cfg.get("d_model") if isinstance(audio_cfg, dict) else None
    if not isinstance(d_model, bool) and isinstance(d_model, int):
        if d_model == 896:
            return "qwen3_asr_06b"
        if d_model == 1024:
            return "qwen3_asr_17b"

    quant = cfg.get("quantization")
    bits = quant.get("bits") if isinstance(quant, dict) else None
    if not isinstance(bits, bool) and isinstance(bits, int):
        if bits == 8:
            return "qwen3_asr_06b"
        if bits == 4:
            return "qwen3_asr_17b"

    from_name = _detect_variant_from_dir_name(directory.name)
    if from_name is not None:
        return from_name
    if resolved_dir is not None:
        return _detect_variant_from_dir_name(resolved_dir.name)
    return None


def _check_qwen3_dir_variant(
    directory: pathlib.Path,
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> tuple[bool, str]:
    """Verify `directory` does not identify a different Qwen3-ASR variant than `model`."""
    target_model: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
    try:
        resolved_dir = directory.resolve(strict=True)
    except (OSError, RuntimeError):
        return False, _missing_qwen3_model_msg(target_model)
    cfg_path = directory / "config.json"
    cfg: dict[str, Any] = {}
    if _is_contained_regular_file(cfg_path, resolved_dir):
        with contextlib.suppress(OSError, UnicodeDecodeError, ValueError):
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="strict"))
            if isinstance(raw_cfg, dict):
                cfg = raw_cfg
    detected_variant = _detect_qwen3_asr_variant(cfg, directory, resolved_dir=resolved_dir)
    if detected_variant is not None and detected_variant != target_model:
        return False, _mismatched_qwen3_variant_msg(target_model, detected_variant)
    return True, "ok"


def _resolve_qwen3_index_shards(
    directory: pathlib.Path,
    *,
    base: pathlib.Path,
) -> tuple[list[str], dict[str, set[str]] | None] | None:
    """Resolve ordered shard filenames and optional per-shard expected key sets from index JSON."""
    index_path = directory / "model.safetensors.index.json"
    if not (index_path.is_symlink() or index_path.exists()):
        return ["model.safetensors"], None
    if not _is_contained_regular_file(index_path, base):
        return None
    try:
        idx_obj = json.loads(
            index_path.read_text(encoding="utf-8", errors="strict"),
            object_pairs_hook=_strict_json_object_pairs,
        )
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    weight_map = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        return None
    shards: list[str] = []
    expected_by_shard: dict[str, set[str]] = {}
    for tensor_key, raw_shard in weight_map.items():
        if (
            not isinstance(tensor_key, str)
            or not tensor_key.strip()
            or tensor_key == "__metadata__"
            or not isinstance(raw_shard, str)
            or not _is_safe_shard_filename(raw_shard)
        ):
            return None
        if raw_shard not in expected_by_shard:
            expected_by_shard[raw_shard] = set()
            shards.append(raw_shard)
        expected_by_shard[raw_shard].add(tensor_key)
    return shards, expected_by_shard


def _qwen3_onnx_files_in_dir(
    directory: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path] | None:
    """Return `(conv_frontend, encoder, decoder, tokenizer_dir)` inside `directory` if present."""
    try:
        if directory.is_symlink() or not directory.is_dir():
            return None
        picked: list[pathlib.Path] = []
        for names in (
            ("conv_frontend.onnx", "conv_frontend.int8.onnx"),
            ("encoder.int8.onnx", "encoder.onnx"),
            ("decoder.int8.onnx", "decoder.onnx"),
        ):
            hit = next(
                (
                    p
                    for name in names
                    if not (p := directory / name).is_symlink()
                    and p.is_file()
                    and p.stat().st_size > 0
                ),
                None,
            )
            if hit is None:
                return None
            picked.append(hit)
        tok_dir = directory / "tokenizer"
        if not tok_dir.is_symlink() and tok_dir.is_dir():
            return picked[0], picked[1], picked[2], tok_dir
        if (directory / "vocab.json").is_file():
            return picked[0], picked[1], picked[2], directory
    except OSError:
        return None
    return None


def resolve_local_qwen3_onnx_files(
    model_dir: str = "",
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path] | None:
    """Locate official sherpa-onnx Qwen3-ASR-0.6B ONNX weights and tokenizer directory on disk."""
    explicit = model_dir.strip()
    if explicit:
        root = pathlib.Path(explicit).expanduser()
        direct = _qwen3_onnx_files_in_dir(root)
        if direct is not None:
            return direct
        roots = [root]
    else:
        roots = [_default_model_cache_root()]

    for root in roots:
        canonical = root / QWEN3_ASR_06B_ONNX_DIR_NAME
        found = _qwen3_onnx_files_in_dir(canonical)
        if found is not None:
            return found
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        children: list[pathlib.Path] = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            with contextlib.suppress(OSError):
                if (
                    not entry.is_symlink()
                    and entry.is_dir()
                    and _is_qwen3_variant_dir_name(entry.name, "qwen3_asr_06b")
                ):
                    children.append(entry)
        children.sort(key=lambda p: p.name)
        for child in children:
            found = _qwen3_onnx_files_in_dir(child)
            if found is not None:
                return found
    return None


def _validate_proto_opset_import(fh: Any, sub_end: int) -> bool:
    """Validate an ONNX `OperatorSetIdProto` sub-message in O(1) memory."""
    has_version = False
    while fh.tell() < sub_end:
        tag = _read_proto_varint(fh, sub_end)
        if tag is None or tag <= 0:
            return False
        fnum = tag >> 3
        wtype = tag & 7
        if fnum <= 0:
            return False
        if wtype == 0:
            val = _read_proto_varint(fh, sub_end)
            if val is None:
                return False
            if fnum == 2 and val > 0:
                has_version = True
        elif wtype == 1:
            if fnum == 2 or fh.tell() + 8 > sub_end:
                return False
            fh.seek(8, os.SEEK_CUR)
        elif wtype == 5:
            if fnum == 2 or fh.tell() + 4 > sub_end:
                return False
            fh.seek(4, os.SEEK_CUR)
        elif wtype == 2:
            if fnum == 2:
                return False
            length = _read_proto_varint(fh, sub_end)
            if length is None or length < 0 or fh.tell() + length > sub_end:
                return False
            fh.seek(length, os.SEEK_CUR)
        else:
            return False
    return fh.tell() == sub_end and has_version


def _validate_proto_onnx_graph(fh: Any, graph_end: int) -> bool:
    """Validate top-level `GraphProto` framing via `seek()` in O(1) memory."""
    has_node = False
    has_input_or_init = False
    has_output = False
    while fh.tell() < graph_end:
        tag = _read_proto_varint(fh, graph_end)
        if tag is None or tag <= 0:
            return False
        fnum = tag >> 3
        wtype = tag & 7
        if fnum <= 0:
            return False
        if wtype == 0:
            if fnum in (1, 5, 11, 12) or _read_proto_varint(fh, graph_end) is None:
                return False
        elif wtype == 1:
            if fnum in (1, 5, 11, 12) or fh.tell() + 8 > graph_end:
                return False
            fh.seek(8, os.SEEK_CUR)
        elif wtype == 5:
            if fnum in (1, 5, 11, 12) or fh.tell() + 4 > graph_end:
                return False
            fh.seek(4, os.SEEK_CUR)
        elif wtype == 2:
            length = _read_proto_varint(fh, graph_end)
            if length is None or length < 0 or fh.tell() + length > graph_end:
                return False
            if fnum == 1 and length > 0:
                has_node = True
            elif fnum in (5, 11) and length > 0:
                has_input_or_init = True
            elif fnum == 12 and length > 0:
                has_output = True
            fh.seek(length, os.SEEK_CUR)
        else:
            return False
    return fh.tell() == graph_end and has_node and has_input_or_init and has_output


def _validate_onnx_model_file(path: pathlib.Path, *, min_bytes: int) -> bool:
    """Strictly validate ONNX `ModelProto` protobuf framing and structure in O(1) memory."""
    try:
        file_size = path.stat().st_size
    except OSError:
        return False
    if file_size < min_bytes:
        return False
    has_ir_version = False
    has_opset = False
    has_valid_graph = False
    try:
        with path.open("rb") as fh:
            while fh.tell() < file_size:
                tag = _read_proto_varint(fh, file_size)
                if tag is None or tag <= 0:
                    return False
                fnum = tag >> 3
                wtype = tag & 7
                if fnum <= 0:
                    return False
                if wtype == 0:
                    if fnum in (7, 8):
                        return False
                    val = _read_proto_varint(fh, file_size)
                    if val is None:
                        return False
                    if fnum == 1:
                        if not (1 <= val <= 64):
                            return False
                        has_ir_version = True
                elif wtype == 1:
                    if fnum in (1, 7, 8) or fh.tell() + 8 > file_size:
                        return False
                    fh.seek(8, os.SEEK_CUR)
                elif wtype == 5:
                    if fnum in (1, 7, 8) or fh.tell() + 4 > file_size:
                        return False
                    fh.seek(4, os.SEEK_CUR)
                elif wtype == 2:
                    if fnum == 1:
                        return False
                    length = _read_proto_varint(fh, file_size)
                    if length is None or length < 0 or fh.tell() + length > file_size:
                        return False
                    sub_end = fh.tell() + length
                    if fnum == 8:
                        if length == 0 or not _validate_proto_opset_import(fh, sub_end):
                            return False
                        has_opset = True
                    elif fnum == 7:
                        if length == 0 or not _validate_proto_onnx_graph(fh, sub_end):
                            return False
                        has_valid_graph = True
                    else:
                        fh.seek(length, os.SEEK_CUR)
                else:
                    return False
            return fh.tell() == file_size and has_ir_version and has_opset and has_valid_graph
    except OSError:
        return False


def _inspect_qwen3_onnx_files(
    conv_path: pathlib.Path,
    encoder_path: pathlib.Path,
    decoder_path: pathlib.Path,
    tokenizer_dir: pathlib.Path,
) -> tuple[bool, str]:
    """Validate sherpa-onnx Qwen3-ASR-0.6B ONNX protobuf structure and tokenizer metadata."""
    root_dir = conv_path.parent
    if root_dir.is_symlink():
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    try:
        base = root_dir.resolve(strict=True)
    except (OSError, RuntimeError):
        return False, _MISSING_QWEN3_ONNX_MSG
    if not base.is_dir():
        return False, _MISSING_QWEN3_ONNX_MSG

    for onnx_path in (conv_path, encoder_path, decoder_path):
        if onnx_path.is_symlink() or not _is_contained_regular_file(onnx_path, base):
            return False, _INCOMPLETE_QWEN3_ONNX_MSG
        if not _validate_onnx_model_file(onnx_path, min_bytes=_MIN_QWEN3_ONNX_FILE_BYTES):
            return False, _INCOMPLETE_QWEN3_ONNX_MSG

    if tokenizer_dir.is_symlink():
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    try:
        tok_base = tokenizer_dir.resolve(strict=True)
    except (OSError, RuntimeError):
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    if not tok_base.is_dir() or not tok_base.is_relative_to(base):
        return False, _INCOMPLETE_QWEN3_ONNX_MSG

    for fname in QWEN3_ASR_ONNX_TOKENIZER_FILES:
        fpath = tokenizer_dir / fname
        if fpath.is_symlink() or not _is_contained_regular_file(fpath, tok_base):
            return False, _INCOMPLETE_QWEN3_ONNX_MSG
        if fname.endswith(".json"):
            try:
                parsed = json.loads(fpath.read_text(encoding="utf-8", errors="strict"))
            except (OSError, UnicodeDecodeError, ValueError):
                return False, _INCOMPLETE_QWEN3_ONNX_MSG
            if not isinstance(parsed, dict):
                return False, _INCOMPLETE_QWEN3_ONNX_MSG
            if fname == "vocab.json" and not parsed:
                return False, _INCOMPLETE_QWEN3_ONNX_MSG
        elif fname == "merges.txt":
            try:
                raw_merges = fpath.read_text(encoding="utf-8", errors="strict")
            except (OSError, UnicodeDecodeError):
                return False, _INCOMPLETE_QWEN3_ONNX_MSG
            if not any(line.strip() for line in raw_merges.splitlines()):
                return False, _INCOMPLETE_QWEN3_ONNX_MSG

    return True, "ok"


def _has_complete_qwen3_onnx_files(
    conv_path: pathlib.Path,
    encoder_path: pathlib.Path,
    decoder_path: pathlib.Path,
    tokenizer_dir: pathlib.Path,
) -> bool:
    return _inspect_qwen3_onnx_files(conv_path, encoder_path, decoder_path, tokenizer_dir)[0]


def _dir_has_qwen3_config(directory: pathlib.Path) -> bool:
    try:
        return (
            not directory.is_symlink()
            and directory.is_dir()
            and (directory / "config.json").is_file()
        )
    except OSError:
        return False


def _dir_is_mlx_quantized_qwen3(directory: pathlib.Path) -> bool:
    low = directory.name.lower()
    if "mlx-community" in low or low.endswith("-8bit") or low.endswith("-4bit"):
        return True
    try:
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8", errors="strict"))
        return isinstance(cfg, dict) and isinstance(cfg.get("quantization"), dict)
    except (OSError, UnicodeDecodeError, ValueError):
        return False


def _resolve_qwen3_dir(
    model_dir: str,
    *,
    model: LocalAsrModel,
    canonical_name: str,
    skip_prefixes: tuple[str, ...],
    reject_mlx_quantized: bool = False,
) -> pathlib.Path | None:
    def _matches(d: pathlib.Path) -> bool:
        return _dir_has_qwen3_config(d) and (
            not reject_mlx_quantized or not _dir_is_mlx_quantized_qwen3(d)
        )

    explicit = model_dir.strip()
    if explicit:
        root = pathlib.Path(explicit).expanduser()
        if _matches(root):
            return root
        roots = [root]
    else:
        roots = [_default_model_cache_root()]

    for root in roots:
        canonical = root / canonical_name
        if _dir_has_qwen3_config(canonical):
            return canonical
        try:
            if not root.is_dir():
                continue
            entries = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if name.startswith(".") or name.lower().startswith(skip_prefixes):
                continue
            with contextlib.suppress(OSError):
                if (
                    not entry.is_symlink()
                    and entry.is_dir()
                    and _is_qwen3_variant_dir_name(name, model)
                    and _matches(entry)
                ):
                    return entry
    return None


def resolve_local_qwen3_asr_dir(
    model_dir: str = "",
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> pathlib.Path | None:
    """Locate a local Qwen3-ASR MLX model directory on disk without confusing variants or FireRed."""
    target: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
    return _resolve_qwen3_dir(
        model_dir,
        model=target,
        canonical_name=qwen3_asr_dir_name(target),
        skip_prefixes=("sherpa-onnx", "qwen--"),
    )


def resolve_local_qwen3_torch_dir(
    model_dir: str = "",
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> pathlib.Path | None:
    """Locate an official HuggingFace/ModelScope PyTorch Qwen3-ASR directory on disk."""
    target: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
    return _resolve_qwen3_dir(
        model_dir,
        model=target,
        canonical_name=qwen3_asr_torch_dir_name(target),
        skip_prefixes=("sherpa-onnx", "mlx-community"),
        reject_mlx_quantized=True,
    )


def resolve_qwen3_asr_engine(
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
    *,
    model_dir: str = "",
    for_install: bool = False,
) -> Qwen3AsrEngine:
    """Select the Qwen3-ASR runtime engine for the current host (`mlx`, `sherpa_onnx`, `torch`, or `unsupported`)."""
    target_model: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
    override = os.environ.get("MYSKY_QWEN3_ASR_BACKEND", "").strip().lower()
    if override in {"mlx", "mlx_audio"}:
        return "mlx" if is_apple_silicon() else "unsupported"
    if override in {"sherpa", "sherpa_onnx", "onnx"}:
        return "sherpa_onnx" if target_model == "qwen3_asr_06b" else "unsupported"
    if override in {"torch", "cuda", "pytorch", "qwen_asr"}:
        if for_install or is_qwen3_torch_available():
            return "torch"
        return "unsupported"

    if is_apple_silicon():
        return "mlx"

    if target_model == "qwen3_asr_17b":
        return "torch" if is_qwen3_torch_available() else "unsupported"

    sherpa_installed = importlib.util.find_spec("sherpa_onnx") is not None
    torch_installed = is_qwen3_torch_available()
    if for_install:
        if sherpa_installed:
            return "sherpa_onnx"
        if torch_installed:
            return "torch"
        return "sherpa_onnx"

    if sherpa_installed and resolve_local_qwen3_onnx_files(model_dir) is not None:
        return "sherpa_onnx"
    if torch_installed and resolve_local_qwen3_torch_dir(model_dir, model=target_model) is not None:
        return "torch"
    if sherpa_installed:
        return "sherpa_onnx"
    if torch_installed:
        return "torch"
    return "sherpa_onnx"


def _list_visible_safetensors_entries(directory: pathlib.Path) -> list[pathlib.Path] | None:
    """List visible `*.safetensors` entries via `iterdir()` without glob wildcard expansion."""
    try:
        entries = [
            entry
            for entry in directory.iterdir()
            if not entry.name.startswith(".") and entry.name.endswith(".safetensors")
        ]
    except OSError:
        return None
    entries.sort(key=lambda p: p.name)
    return entries


def _inspect_qwen3_asr_dir(
    directory: pathlib.Path,
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> tuple[bool, str]:
    """Verify Qwen3-ASR config, variant identity, symlink containment, and safetensors shards."""
    target_model: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
    if directory.is_symlink():
        return False, _incomplete_qwen3_model_msg(target_model)
    try:
        base = directory.resolve(strict=True)
    except (OSError, RuntimeError):
        return False, _missing_qwen3_model_msg(target_model)
    if not base.is_dir():
        return False, _missing_qwen3_model_msg(target_model)

    cfg_path = directory / "config.json"
    if not _is_contained_regular_file(cfg_path, base):
        return False, _incomplete_qwen3_model_msg(target_model)
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="strict"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False, _incomplete_qwen3_model_msg(target_model)

    if not isinstance(cfg, dict):
        return False, _incomplete_qwen3_model_msg(target_model)
    detected_type = str(cfg.get("model_type") or "").strip()
    if detected_type != "qwen3_asr":
        return False, _incompatible_qwen3_model_msg(target_model, detected_type)

    detected_variant = _detect_qwen3_asr_variant(cfg, directory, resolved_dir=base)
    if detected_variant is not None and detected_variant != target_model:
        return False, _mismatched_qwen3_variant_msg(target_model, detected_variant)

    for fname in QWEN3_ASR_METADATA_FILES:
        if not _is_contained_regular_file(directory / fname, base):
            return False, _incomplete_qwen3_model_msg(target_model)

    resolved_shards = _resolve_qwen3_index_shards(directory, base=base)
    if resolved_shards is None:
        return False, _incomplete_qwen3_model_msg(target_model)
    shards, expected_by_shard = resolved_shards

    visible_entries = _list_visible_safetensors_entries(directory)
    if visible_entries is None or {entry.name for entry in visible_entries} != set(shards):
        return False, _incomplete_qwen3_model_msg(target_model)

    seen_keys: set[str] = set()
    for shard_name in shards:
        shard_path = directory / shard_name
        if not _is_contained_regular_file(shard_path, base):
            return False, _incomplete_qwen3_model_msg(target_model)
        actual_keys = _inspect_safetensors_keys(shard_path)
        if actual_keys is None:
            return False, _incomplete_qwen3_model_msg(target_model)
        if seen_keys & actual_keys:
            return False, _incomplete_qwen3_model_msg(target_model)
        seen_keys.update(actual_keys)
        if expected_by_shard is not None and actual_keys != expected_by_shard[shard_name]:
            return False, _incomplete_qwen3_model_msg(target_model)

    return True, "files_present_unverified"


def _has_complete_qwen3_asr_dir(
    directory: pathlib.Path,
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> bool:
    return _inspect_qwen3_asr_dir(directory, model=model)[0]


def probe_local_asr_status(
    model_dir: str = "",
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> tuple[bool, str]:
    """Check whether the selected local ASR runtime and model weights are installed and intact."""
    selected = coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL)
    if selected == "firered_asr2":
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, _MISSING_SHERPA_ONNX_MSG
        files = resolve_local_firered_files(model_dir)
        if files is None:
            return False, _MISSING_FIRERED_MODEL_MSG
        return _inspect_firered_files(*files)

    engine = resolve_qwen3_asr_engine(selected, model_dir=model_dir)
    if engine == "mlx":
        if importlib.util.find_spec("mlx_audio") is None:
            return False, _MISSING_MLX_AUDIO_MSG
        target_dir = resolve_local_qwen3_asr_dir(model_dir, model=selected)
        if target_dir is None:
            return False, _missing_qwen3_model_msg(selected)
        return _inspect_qwen3_asr_dir(target_dir, model=selected)

    if engine == "sherpa_onnx":
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, _MISSING_SHERPA_ONNX_MSG
        onnx_files = resolve_local_qwen3_onnx_files(model_dir)
        if onnx_files is None:
            return False, _MISSING_QWEN3_ONNX_MSG
        return _inspect_qwen3_onnx_files(*onnx_files)

    if engine == "torch":
        if not is_qwen3_torch_available():
            return False, _MISSING_QWEN3_TORCH_MSG
        target_dir = resolve_local_qwen3_torch_dir(model_dir, model=selected)
        if target_dir is None:
            return False, _missing_qwen3_model_msg(selected)
        return _inspect_qwen3_asr_dir(target_dir, model=selected)

    if selected == "qwen3_asr_17b":
        return False, _MISSING_QWEN3_TORCH_MSG
    return False, _NON_APPLE_SILICON_QWEN3_MSG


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


class _LocalASRBackendBase(ASRBackend):
    """Shared single-thread executor and safe-close lifecycle for on-device ASR backends."""

    supports_rolling_context: bool = False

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
        self._ready: bool = False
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
    def _decode_samples_sync(self, rec: Any, samples: np.ndarray, sample_rate: int) -> str:
        raise NotImplementedError

    def _decode_samples_with_context_sync(
        self,
        rec: Any,
        samples: np.ndarray,
        sample_rate: int,
        context: str,
    ) -> str:
        _ = context
        return self._decode_samples_sync(rec, samples, sample_rate)

    def _decode_sync(self, pcm16: bytes, sample_rate: int, context: str = "") -> str:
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
        text = (
            self._decode_samples_with_context_sync(rec, samples, sample_rate, context)
            if context
            else self._decode_samples_sync(rec, samples, sample_rate)
        )
        if self._closed:
            return ""
        return text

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

    def _release_resources_sync(self) -> None:
        self._recognizer = None
        self._ready = False

    async def close(self) -> None:
        self._closed = True
        with self._futures_lock:
            for fut in list(self._pending_futures):
                fut.cancel()
        await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=True)
        self._release_resources_sync()


class FireRedLocalASRBackend(_LocalASRBackendBase):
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
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed")
                if self._recognizer_factory is None:
                    probe_stream = rec.create_stream()
                    probe_stream.accept_waveform(16000, np.zeros(1600, dtype=np.float32))
                    rec.decode_stream(probe_stream)
            except Exception as exc:
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed") from exc
                msg = f"本机 FireRedASR2 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                self._release_resources_sync()
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = rec
            self._ready = True
            if self._closed:
                self._release_resources_sync()
                raise RuntimeError("Local ASR backend is closed")
            return self._recognizer

    def _decode_samples_sync(self, rec: Any, samples: np.ndarray, sample_rate: int) -> str:
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        return self._format_decode_result(stream.result)

    def _format_decode_result(self, res: Any) -> str:
        raw_text = str(getattr(res, "text", "") or "")
        cleaned = _CTC_SPECIAL_TOKEN_RE.sub("", strip_sensevoice_tags(raw_text))
        return cleaned.strip()


def _resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000 or samples.size <= 1:
        return np.ascontiguousarray(samples, dtype=np.float32)
    target_len = max(1, round(samples.size * 16000 / float(sample_rate)))
    old_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float64)
    new_x = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float64)
    return np.interp(new_x, old_x, samples).astype(np.float32)


def _merge_qwen3_hotwords(extra_hotwords: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for term in (*DEFAULT_QWEN3_ASR_HOTWORDS, *(extra_hotwords or ())):
        clean = str(term).strip()
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(clean)
    return tuple(merged)


def _sanitize_rolling_context(context: str) -> str:
    clean = _ROLLING_CONTEXT_WS_RE.sub(" ", context or "").strip()
    if len(clean) > _ROLLING_CONTEXT_MAX_CHARS:
        clean = clean[-_ROLLING_CONTEXT_MAX_CHARS:].lstrip()
    return clean


class Qwen3MlxLocalASRBackend(_LocalASRBackendBase):
    """On-device Qwen3-ASR (0.6B-8bit / 1.7B-4bit) Apple Silicon MLX recognizer via `mlx-audio`."""

    supports_rolling_context: bool = True

    def __init__(
        self,
        *,
        model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
        model_dir: str = "",
        language: str = "Chinese",
        hotwords: tuple[str, ...] | list[str] | None = None,
        max_tokens: int = 256,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, num_threads=1)
        self.model: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
        # Pin language="Chinese" by default so English-heavy desktop hotwords never cause
        # Qwen3-ASR-1.7B to mis-trigger `language English<asr_text>` translation on ZH+EN speech.
        self.language = (language or "Chinese").strip() or "Chinese"
        self.hotwords = _merge_qwen3_hotwords(hotwords)
        self.max_tokens = max(32, min(1024, int(max_tokens)))
        self._model_loader = model_loader
        self._mx_module: Any | None = None
        self.supports_rolling_context = True

    def _release_resources_sync(self) -> None:
        super()._release_resources_sync()
        mx = self._mx_module
        self._mx_module = None
        if mx is not None:
            clear_cache = getattr(mx, "clear_cache", None)
            if callable(clear_cache):
                with contextlib.suppress(Exception):
                    clear_cache()
            else:
                metal = getattr(mx, "metal", None)
                metal_clear = getattr(metal, "clear_cache", None)
                if callable(metal_clear):
                    with contextlib.suppress(Exception):
                        metal_clear()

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
            if self._model_loader is None and not is_apple_silicon():
                raise RuntimeError(_NON_APPLE_SILICON_QWEN3_MSG)
            target_dir = resolve_local_qwen3_asr_dir(self.model_dir, model=self.model)
            if target_dir is None:
                raise RuntimeError(_missing_qwen3_model_msg(self.model))
            loader: Callable[[str], Any]
            if self._model_loader is not None:
                ok_variant, variant_detail = _check_qwen3_dir_variant(target_dir, model=self.model)
                if not ok_variant:
                    raise RuntimeError(variant_detail)
                loader = self._model_loader
            else:
                ok_dir, detail = _inspect_qwen3_asr_dir(target_dir, model=self.model)
                if not ok_dir:
                    raise RuntimeError(detail)
                try:
                    from mlx_audio.stt.utils import load_model
                except ImportError as exc:
                    raise RuntimeError(_MISSING_MLX_AUDIO_MSG) from exc
                loader = load_model
            label = qwen3_asr_display_name(self.model)
            mx_mod: Any | None = None
            if self._model_loader is None:
                with contextlib.suppress(ImportError):
                    import mlx.core as imported_mx

                    mx_mod = imported_mx
                    if not self._closed:
                        self._mx_module = imported_mx
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            try:
                loaded = loader(str(target_dir))
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed")
                if self._model_loader is None:
                    # Warm up Metal shaders with a tiny 100ms silent array (no hotwords, tiny cap)
                    # so first user utterance avoids JIT compile latency.
                    loaded.generate(
                        np.zeros(1600, dtype=np.float32),
                        temperature=0.0,
                        max_tokens=8,
                        language=self.language,
                    )
                    if self._closed:
                        raise RuntimeError("Local ASR backend is closed")
                    if mx_mod is not None:
                        sync_fn = getattr(mx_mod, "synchronize", None)
                        if callable(sync_fn):
                            sync_fn()
            except Exception as exc:
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed") from exc
                msg = f"本机 {label} 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = loaded
            self._ready = True
            return self._recognizer

    async def transcribe(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16000,
        context: str = "",
    ) -> str:
        if self._closed or not pcm16:
            return ""
        clean_ctx = _sanitize_rolling_context(context)
        try:
            fut = self._executor.submit(
                self._decode_sync, pcm16, max(8000, int(sample_rate)), clean_ctx
            )
        except RuntimeError:
            if self._closed:
                return ""
            raise
        result = await self._await_executor_future(fut, return_empty_on_close=True)
        return str(result)

    def _decode_samples_with_context_sync(
        self,
        rec: Any,
        samples: np.ndarray,
        sample_rate: int,
        context: str,
    ) -> str:
        return self._decode_samples_sync(rec, samples, sample_rate, context=context)

    def _decode_samples_sync(
        self,
        rec: Any,
        samples: np.ndarray,
        sample_rate: int,
        *,
        context: str = "",
    ) -> str:
        if self._closed:
            return ""
        wav16 = _resample_to_16k(samples, sample_rate)
        gen_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "language": self.language,
            "hotwords": list(self.hotwords) if self.hotwords else None,
        }
        clean_context = _sanitize_rolling_context(context) if self.supports_rolling_context else ""
        if clean_context:
            gen_kwargs["system_prompt"] = clean_context
        try:
            res = rec.generate(wav16, **gen_kwargs)
        except TypeError as exc:
            if "system_prompt" not in gen_kwargs or "system_prompt" not in str(exc):
                raise
            self.supports_rolling_context = False
            gen_kwargs.pop("system_prompt")
            res = rec.generate(wav16, **gen_kwargs)
        if self._closed:
            return ""
        if self._model_loader is None:
            mx = self._mx_module
            if mx is None:
                with contextlib.suppress(ImportError):
                    import mlx.core as mx_mod

                    mx = mx_mod
                    if not self._closed:
                        self._mx_module = mx_mod
            if mx is not None and not self._closed:
                sync_fn = getattr(mx, "synchronize", None)
                if callable(sync_fn):
                    sync_fn()
        if self._closed:
            return ""
        if res is None:
            raw_text = ""
        elif isinstance(res, str):
            raw_text = res
        elif isinstance(res, dict):
            raw_text = str(res.get("text") or "")
        else:
            raw_text = str(getattr(res, "text", "") or "")
        cleaned = _CTC_SPECIAL_TOKEN_RE.sub("", strip_sensevoice_tags(raw_text))
        return cleaned.strip()


class Qwen3OnnxLocalASRBackend(_LocalASRBackendBase):
    """Cross-platform on-device Qwen3-ASR-0.6B INT8 ONNX recognizer via `sherpa-onnx`."""

    def __init__(
        self,
        *,
        model_dir: str = "",
        num_threads: int = 0,
        provider: str = "cpu",
        hotwords: tuple[str, ...] | list[str] | None = None,
        max_tokens: int = 128,
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(
            model_dir=model_dir,
            num_threads=num_threads,
            recognizer_factory=recognizer_factory,
        )
        self.model: LocalAsrModel = "qwen3_asr_06b"
        self.provider = (provider or "cpu").strip() or "cpu"
        self.hotwords = _merge_qwen3_hotwords(hotwords)
        self.max_tokens = max(32, min(256, int(max_tokens)))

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
            files = resolve_local_qwen3_onnx_files(self.model_dir)
            if files is None:
                raise RuntimeError(_MISSING_QWEN3_ONNX_MSG)
            conv_path, encoder_path, decoder_path, tokenizer_dir = files
            resolved_factory: Callable[..., Any]
            if self._recognizer_factory is not None:
                resolved_factory = self._recognizer_factory
            else:
                ok_files, detail = _inspect_qwen3_onnx_files(
                    conv_path, encoder_path, decoder_path, tokenizer_dir
                )
                if not ok_files:
                    raise RuntimeError(detail)
                try:
                    import sherpa_onnx
                except ImportError as exc:
                    raise RuntimeError(_MISSING_SHERPA_ONNX_MSG) from exc
                raw_factory = getattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr", None)
                if not callable(raw_factory):
                    raise RuntimeError(_UPGRADE_SHERPA_QWEN3_MSG)
                resolved_factory = raw_factory
            try:
                rec = resolved_factory(
                    conv_frontend=str(conv_path),
                    encoder=str(encoder_path),
                    decoder=str(decoder_path),
                    tokenizer=str(tokenizer_dir),
                    num_threads=self.num_threads,
                    sample_rate=16000,
                    feature_dim=128,
                    decoding_method="greedy_search",
                    provider=self.provider,
                    max_total_len=512,
                    max_new_tokens=self.max_tokens,
                    hotwords=",".join(self.hotwords) if self.hotwords else "",
                )
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed")
                if self._recognizer_factory is None:
                    probe_stream = rec.create_stream()
                    probe_stream.accept_waveform(16000, np.zeros(1600, dtype=np.float32))
                    rec.decode_stream(probe_stream)
            except Exception as exc:
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed") from exc
                msg = f"本机 Qwen3-ASR-0.6B (ONNX) 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                self._release_resources_sync()
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = rec
            self._ready = True
            return self._recognizer

    def _decode_samples_sync(self, rec: Any, samples: np.ndarray, sample_rate: int) -> str:
        if self._closed:
            return ""
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        if self._closed:
            return ""
        raw_text = str(getattr(stream.result, "text", "") or "")
        cleaned = _CTC_SPECIAL_TOKEN_RE.sub("", strip_sensevoice_tags(raw_text))
        return cleaned.strip()


class Qwen3TorchLocalASRBackend(_LocalASRBackendBase):
    """Optional PyTorch/CUDA Qwen3-ASR (0.6B / 1.7B) recognizer via official `qwen-asr`."""

    def __init__(
        self,
        *,
        model: LocalAsrModel = "qwen3_asr_17b",
        model_dir: str = "",
        language: str = "Chinese",
        hotwords: tuple[str, ...] | list[str] | None = None,
        max_tokens: int = 256,
        device: str = "auto",
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, num_threads=1)
        self.model: LocalAsrModel = "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"
        self.language = (language or "Chinese").strip() or "Chinese"
        self.hotwords = _merge_qwen3_hotwords(hotwords)
        self.max_tokens = max(32, min(1024, int(max_tokens)))
        self.device = (device or "auto").strip() or "auto"
        self._model_loader = model_loader
        self._torch_module: Any | None = None
        self._used_cuda: bool = False

    def _release_resources_sync(self) -> None:
        super()._release_resources_sync()
        torch_mod = self._torch_module
        used_cuda = self._used_cuda
        self._torch_module = None
        self._used_cuda = False
        if used_cuda and torch_mod is not None:
            cuda_mod = getattr(torch_mod, "cuda", None)
            empty_cache = getattr(cuda_mod, "empty_cache", None)
            if callable(empty_cache):
                with contextlib.suppress(Exception):
                    empty_cache()

    def _default_load_model(self, target_dir: str) -> Any:
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise RuntimeError(_MISSING_QWEN3_TORCH_MSG) from exc
        if not self._closed:
            self._torch_module = torch
        use_cuda = False
        if self.device == "auto":
            use_cuda = bool(torch.cuda.is_available())
            device_map = "cuda:0" if use_cuda else "cpu"
        else:
            device_map = self.device
            use_cuda = device_map.startswith("cuda")
        if use_cuda:
            bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            dtype: Any = torch.bfloat16 if bf16_ok else torch.float16
            if not self._closed:
                self._used_cuda = True
        else:
            dtype = torch.float32
        loaded = Qwen3ASRModel.from_pretrained(
            target_dir,
            dtype=dtype,
            device_map=device_map,
            max_new_tokens=self.max_tokens,
        )
        inner_model = getattr(loaded, "model", None)
        thinker = getattr(inner_model, "thinker", None)
        tokenizer = getattr(getattr(loaded, "processor", None), "tokenizer", None)
        resolved_pad_id = next(
            (
                v
                for v in (
                    getattr(getattr(inner_model, "generation_config", None), "pad_token_id", None),
                    getattr(getattr(thinker, "generation_config", None), "pad_token_id", None),
                    getattr(tokenizer, "pad_token_id", None),
                    getattr(getattr(inner_model, "config", None), "pad_token_id", None),
                    getattr(getattr(thinker, "config", None), "pad_token_id", None),
                )
                if isinstance(v, int) and not isinstance(v, bool)
            ),
            None,
        )
        if resolved_pad_id is not None:
            for mod in (inner_model, thinker):
                gen_cfg = getattr(mod, "generation_config", None)
                if gen_cfg is not None and getattr(gen_cfg, "pad_token_id", None) is None:
                    with contextlib.suppress(Exception):
                        gen_cfg.pad_token_id = resolved_pad_id
        return loaded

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
            if self._model_loader is None and not is_qwen3_torch_available():
                raise RuntimeError(_MISSING_QWEN3_TORCH_MSG)
            target_dir = resolve_local_qwen3_torch_dir(self.model_dir, model=self.model)
            if target_dir is None:
                raise RuntimeError(_missing_qwen3_model_msg(self.model))
            loader: Callable[[str], Any]
            if self._model_loader is not None:
                ok_variant, variant_detail = _check_qwen3_dir_variant(target_dir, model=self.model)
                if not ok_variant:
                    raise RuntimeError(variant_detail)
                loader = self._model_loader
            else:
                ok_dir, detail = _inspect_qwen3_asr_dir(target_dir, model=self.model)
                if not ok_dir:
                    raise RuntimeError(detail)
                loader = self._default_load_model
            label = qwen3_asr_display_name(self.model)
            try:
                loaded = loader(str(target_dir))
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed")
                if self._model_loader is None:
                    loaded.transcribe(
                        audio=(np.zeros(1600, dtype=np.float32), 16000),
                        language=self.language,
                    )
            except Exception as exc:
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed") from exc
                msg = f"本机 {label} (PyTorch) 模型加载失败（{type(exc).__name__}）"
                raise RuntimeError(msg) from exc
            if self._closed:
                self._release_resources_sync()
                raise RuntimeError("Local ASR backend is closed")
            self._recognizer = loaded
            self._ready = True
            return self._recognizer

    def _decode_samples_sync(self, rec: Any, samples: np.ndarray, sample_rate: int) -> str:
        if self._closed:
            return ""
        wav16 = _resample_to_16k(samples, sample_rate)
        context = ", ".join(self.hotwords) if self.hotwords else ""
        res = rec.transcribe(
            audio=(wav16, 16000),
            language=self.language,
            context=context,
        )
        if self._closed:
            return ""
        parts: list[str] = []
        for item in res if isinstance(res, list | tuple) else (res,):
            if item is None:
                continue
            txt = (
                item
                if isinstance(item, str)
                else str(
                    item.get("text", "")
                    if isinstance(item, dict)
                    else getattr(item, "text", "") or ""
                )
            ).strip()
            if txt:
                parts.append(txt)
        raw_text = " ".join(parts)
        cleaned = _CTC_SPECIAL_TOKEN_RE.sub("", strip_sensevoice_tags(raw_text))
        return cleaned.strip()


def build_local_asr_backend(audio_cfg: AudioSettings) -> _LocalASRBackendBase:
    """Instantiate the configured on-device ASR backend (`qwen3_asr_*` default, `firered_asr2` optional)."""
    selected = coerce_local_asr_model(audio_cfg.local_asr_model, DEFAULT_LOCAL_ASR_MODEL)
    if selected == "firered_asr2":
        return FireRedLocalASRBackend(
            model_dir=audio_cfg.local_asr_model_dir,
            num_threads=audio_cfg.local_asr_threads,
        )
    engine = resolve_qwen3_asr_engine(selected, model_dir=audio_cfg.local_asr_model_dir)
    if engine == "sherpa_onnx":
        return Qwen3OnnxLocalASRBackend(
            model_dir=audio_cfg.local_asr_model_dir,
            num_threads=audio_cfg.local_asr_threads,
            hotwords=audio_cfg.local_asr_hotwords,
        )
    if engine == "torch":
        return Qwen3TorchLocalASRBackend(
            model=selected,
            model_dir=audio_cfg.local_asr_model_dir,
            hotwords=audio_cfg.local_asr_hotwords,
        )
    if engine == "unsupported" and selected == "qwen3_asr_17b" and not is_apple_silicon():
        return Qwen3TorchLocalASRBackend(
            model=selected,
            model_dir=audio_cfg.local_asr_model_dir,
            hotwords=audio_cfg.local_asr_hotwords,
        )
    return Qwen3MlxLocalASRBackend(
        model=selected,
        model_dir=audio_cfg.local_asr_model_dir,
        hotwords=audio_cfg.local_asr_hotwords,
    )


def local_asr_model_fingerprint(
    model_dir: str = "",
    *,
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
) -> tuple[Any, ...] | None:
    """Return a lightweight stat fingerprint for the currently selected on-device ASR files."""
    selected = coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL)
    if selected == "firered_asr2":
        files = resolve_local_firered_files(model_dir)
        if files is None:
            return None
        model_path, tokens_path = files
        try:
            ms = model_path.stat()
            ts = tokens_path.stat()
        except OSError:
            return None
        return (
            selected,
            str(model_path),
            ms.st_size,
            ms.st_mtime_ns,
            str(tokens_path),
            ts.st_size,
            ts.st_mtime_ns,
        )

    engine = resolve_qwen3_asr_engine(selected, model_dir=model_dir)
    if engine == "sherpa_onnx":
        onnx_files = resolve_local_qwen3_onnx_files(model_dir)
        if onnx_files is not None:
            conv_p, enc_p, dec_p, tok_dir = onnx_files
            onnx_parts: list[Any] = [selected, "sherpa_onnx", str(conv_p.parent)]
            for path in (
                conv_p,
                enc_p,
                dec_p,
                *(tok_dir / name for name in QWEN3_ASR_ONNX_TOKENIZER_FILES),
            ):
                try:
                    st = path.stat()
                    onnx_parts.extend((path.name, st.st_size, st.st_mtime_ns))
                except OSError:
                    onnx_parts.append((path.name, None))
            return tuple(onnx_parts)

    target_dir: pathlib.Path | None
    if engine == "torch":
        target_dir = resolve_local_qwen3_torch_dir(model_dir, model=selected)
        if target_dir is None:
            target_dir = resolve_local_qwen3_asr_dir(model_dir, model=selected)
    else:
        target_dir = resolve_local_qwen3_asr_dir(model_dir, model=selected)
        if target_dir is None:
            target_dir = resolve_local_qwen3_torch_dir(model_dir, model=selected)
    if target_dir is None:
        return None
    parts: list[Any] = [selected, str(target_dir)]
    shard_names: list[str] = ["model.safetensors"]
    with contextlib.suppress(OSError, RuntimeError):
        base = target_dir.resolve(strict=True)
        if base.is_dir():
            resolved_shards = _resolve_qwen3_index_shards(target_dir, base=base)
            if resolved_shards is not None:
                shard_names = resolved_shards[0]
    seen_names: set[str] = set()
    names_to_stat: list[str] = []
    for name in (*QWEN3_ASR_METADATA_FILES, "model.safetensors.index.json", *shard_names):
        if name not in seen_names:
            seen_names.add(name)
            names_to_stat.append(name)
    for name in names_to_stat:
        p = target_dir / name
        try:
            st = p.stat()
            parts.extend((name, st.st_size, st.st_mtime_ns))
        except OSError:
            parts.append((name, None))
    visible_entries = _list_visible_safetensors_entries(target_dir)
    if visible_entries is not None:
        for entry in visible_entries:
            try:
                lst = entry.lstat()
                parts.extend(
                    (
                        "st",
                        entry.name,
                        stat.S_ISLNK(lst.st_mode),
                        lst.st_size,
                        lst.st_mtime_ns,
                    )
                )
            except OSError:
                parts.append(("st", entry.name, None))
    return tuple(parts)


assert LOCAL_ASR_MODELS  # keep re-export referenced

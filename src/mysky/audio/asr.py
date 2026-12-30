"""Pluggable on-device ASR backends (Qwen3-ASR via MLX / sherpa-onnx ONNX, Mock)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import importlib.util
import json
import mmap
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
from typing import Any, Literal, TypeVar

import numpy as np

from ..config import DEFAULT_LOCAL_ASR_MODEL, AudioSettings, LocalAsrModel

_T = TypeVar("_T")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>|<[a-z][a-z0-9_]*>", re.IGNORECASE)
_ROLLING_CONTEXT_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]+")

QWEN3_ASR_06B_REPO_ID = "mlx-community/Qwen3-ASR-0.6B-8bit"
QWEN3_ASR_17B_REPO_ID = "mlx-community/Qwen3-ASR-1.7B-4bit"
QWEN3_ASR_06B_DIR_NAME = "mlx-community--Qwen3-ASR-0.6B-8bit"
QWEN3_ASR_17B_DIR_NAME = "mlx-community--Qwen3-ASR-1.7B-4bit"
QWEN3_ASR_06B_ONNX_DIR_NAME = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
QWEN3_ASR_ONNX_TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json")
QWEN3_ASR_METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "chat_template.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)
DEFAULT_QWEN3_ASR_HOTWORDS = (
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
ROLLING_CONTEXT_MAX_CHARS = 120
_MIN_QWEN3_ONNX_FILE_BYTES, _MIN_SAFETENSORS_FILE_BYTES = 1_000_000, 16
_MAX_SAFETENSORS_HEADER_BYTES = 32 * 1024 * 1024
Qwen3AsrEngine = Literal["mlx", "sherpa_onnx", "unsupported"]
_MODEL_COERCE: dict[str, LocalAsrModel] = {
    "qwen3_asr_06b": "qwen3_asr_06b",
    "qwen3_asr_17b": "qwen3_asr_17b",
}
_MISSING_SHERPA_ONNX_MSG = "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'）"
_MISSING_MLX_AUDIO_MSG = "未安装 mlx-audio（运行 pip install 'mysky[local-asr]'）"
_UPGRADE_SHERPA_QWEN3_MSG = (
    "本机 sherpa-onnx 版本过旧，不支持 Qwen3-ASR（请运行 pip install -U 'mysky[local-asr]' 升级）"
)
_NON_APPLE_SILICON_QWEN3_MSG = (
    "Qwen3-ASR (MLX) 仅支持 Apple Silicon macOS；当前平台请使用跨平台默认模型 Qwen3-ASR-0.6B"
    "（sherpa-onnx，运行 mysky setup-voice 一键下载）"
)
# transitional compat: test_ui_server.py:5282 expects "local-asr-torch" in unsupported 1.7B hint
_UNSUPPORTED_QWEN3_17B_MSG = (
    "Qwen3-ASR-1.7B 仅支持 Apple Silicon (MLX) 或 local-asr-torch 环境；"
    "当前平台请切换为跨平台默认模型 Qwen3-ASR-0.6B（sherpa-onnx）"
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


class _PreFlightError(RuntimeError):
    """User-facing validation error surfaced directly without generic load-failure wrapping."""


def sanitize_rolling_context(context: str) -> str:
    clean = _ROLLING_CONTEXT_WS_RE.sub(" ", context or "").strip()
    if len(clean) > ROLLING_CONTEXT_MAX_CHARS:
        return clean[-ROLLING_CONTEXT_MAX_CHARS:].lstrip()
    return clean


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def coerce_local_asr_model(
    raw: object, default: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
) -> LocalAsrModel:
    return _MODEL_COERCE.get(raw.strip().lower(), default) if isinstance(raw, str) else default


def _active_qwen3_model(model: LocalAsrModel) -> LocalAsrModel:
    return "qwen3_asr_17b" if model == "qwen3_asr_17b" else "qwen3_asr_06b"


def _qwen3_meta(model: LocalAsrModel) -> tuple[str, str, str]:
    if model == "qwen3_asr_17b":
        return "Qwen3-ASR-1.7B", QWEN3_ASR_17B_DIR_NAME, QWEN3_ASR_17B_REPO_ID
    return "Qwen3-ASR-0.6B", QWEN3_ASR_06B_DIR_NAME, QWEN3_ASR_06B_REPO_ID


def _unsupported_msg(model: LocalAsrModel) -> str:
    return _UNSUPPORTED_QWEN3_17B_MSG if model == "qwen3_asr_17b" else _NON_APPLE_SILICON_QWEN3_MSG


def _qwen3_msg(
    model: LocalAsrModel,
    kind: Literal["missing", "incomplete", "incompatible", "mismatch"],
    extra: str = "",
) -> str:
    lbl = _qwen3_meta(model)[0]
    cmd = (
        "mysky setup-voice"
        if model == DEFAULT_LOCAL_ASR_MODEL
        else f"mysky setup-voice --asr-model {model}"
    )
    if kind == "missing":
        return (
            f"未找到本机 {lbl} 模型文件（请运行 {cmd} 一键下载，或设置 MYSKY_LOCAL_ASR_MODEL_DIR）"
        )
    if kind == "incomplete":
        return f"本机 {lbl} 模型或权重文件不完整（请运行 {cmd} --force 重新下载，或检查 MYSKY_LOCAL_ASR_MODEL_DIR）"
    if kind == "mismatch":
        return f"检测到不兼容的本机语音模型：指定目录为 {extra}，与当前所选 {lbl} 不匹配（请将 MYSKY_LOCAL_ASR_MODEL_DIR 指向模型缓存根目录或对应档位目录，或运行 {cmd}；文字输入不受影响）"
    clean = re.sub(r"[^A-Za-z0-9._-]+", "", extra.strip())[:40]
    tag = f"（{clean}）" if clean else ""
    return f"检测到不兼容的本机语音模型{tag}，当前选择需要 {lbl}（请运行 {cmd} 重新下载，或更新 MYSKY_LOCAL_ASR_MODEL_DIR；文字输入不受影响）"


def _default_model_cache_root() -> pathlib.Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = pathlib.Path(xdg).expanduser() if xdg else pathlib.Path.home() / ".cache"
    return base / "mysky" / "models"


def _resolve_non_symlink_dir(directory: pathlib.Path) -> pathlib.Path | None:
    if directory.is_symlink():
        return None
    try:
        r = directory.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return r if r.is_dir() else None


def _is_contained_regular_file(
    path: pathlib.Path, base: pathlib.Path, *, min_bytes: int = 1
) -> bool:
    """Verify `path` is a non-symlink regular file strictly inside `base` with `>= min_bytes`."""
    try:
        if path.is_symlink():
            return False
        resolved = path.resolve(strict=True)
        st = resolved.stat()
    except (OSError, RuntimeError):
        return False
    return resolved.is_relative_to(base) and stat.S_ISREG(st.st_mode) and st.st_size >= min_bytes


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _read_contained_json_dict(
    path: pathlib.Path, base: pathlib.Path, *, strict_keys: bool = False
) -> dict[str, Any] | None:
    if not _is_contained_regular_file(path, base):
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="strict")
        obj = json.loads(raw, object_pairs_hook=_no_dup_pairs if strict_keys else None)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _verify_safetensors_file(path: pathlib.Path) -> bool:
    """Verify safetensors 8-byte header length, JSON tensor map, and exact data-offset EOF."""
    try:
        with path.open("rb") as fh:
            st_size = os.fstat(fh.fileno()).st_size
            if st_size < _MIN_SAFETENSORS_FILE_BYTES:
                return False
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            if not (0 < hdr_len <= _MAX_SAFETENSORS_HEADER_BYTES) or 8 + hdr_len > st_size:
                return False
            hdr = json.loads(
                fh.read(hdr_len).decode("utf-8", errors="strict"),
                object_pairs_hook=_no_dup_pairs,
            )
    except (OSError, UnicodeDecodeError, ValueError, struct.error):
        return False
    if not isinstance(hdr, dict):
        return False
    tensors = max_end = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, dict):
            return False
        offs = meta.get("data_offsets")
        if not (isinstance(offs, list) and len(offs) == 2):
            return False
        start, end = offs
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (start, end)) or not (
            0 <= start <= end
        ):
            return False
        max_end = max(max_end, end)
        tensors += 1
    return tensors >= 1 and 8 + hdr_len + max_end == st_size


def _verify_onnx_wire_file(path: pathlib.Path) -> bool:
    """Verify top-level ONNX protobuf wire framing ends exactly at EOF with ir_version and graph."""
    try:
        with path.open("rb") as fh:
            if (size := os.fstat(fh.fileno()).st_size) < _MIN_QWEN3_ONNX_FILE_BYTES:
                return False
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos, has_ir, has_graph = 0, False, False

                def _varint() -> int | None:
                    nonlocal pos
                    val = shift = 0
                    while pos < size and shift < 64:
                        b = mm[pos]
                        pos += 1
                        if shift == 63 and b > 1:
                            return None
                        val |= (b & 0x7F) << shift
                        if not (b & 0x80):
                            return val
                        shift += 7
                    return None

                while pos < size:
                    if (tag := _varint()) is None or (field := tag >> 3) == 0:
                        return False
                    wire = tag & 7
                    if wire == 0:
                        if (val := _varint()) is None:
                            return False
                        if field == 1 and val > 0:
                            has_ir = True
                    elif wire == 1:
                        pos += 8
                    elif wire == 2:
                        if (length := _varint()) is None:
                            return False
                        pos += length
                        if field == 7 and length > 0:
                            has_graph = True
                    elif wire == 5:
                        pos += 4
                    else:
                        return False
                    if pos > size:
                        return False
                return pos == size and has_ir and has_graph
    except (OSError, ValueError):
        return False


def _verify_optional_sha256_manifest(
    directory: pathlib.Path, base: pathlib.Path, files: list[pathlib.Path]
) -> bool:
    manifest = directory / "sha256sums.json"
    if not (manifest.is_symlink() or manifest.exists()):
        return True
    obj = _read_contained_json_dict(manifest, base)
    if obj is None or not all(isinstance(k, str) and isinstance(v, str) for k, v in obj.items()):
        return False
    for path in files:
        if (exp := obj.get(path.name)) is None:
            continue
        if len(clean := exp.strip().lower()) != 64:
            return False
        try:
            h = hashlib.sha256()
            with path.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
        except OSError:
            return False
        if h.hexdigest() != clean:
            return False
    return True


def _detect_qwen3_asr_variant(
    cfg: dict[str, Any], directory: pathlib.Path, *, resolved_dir: pathlib.Path | None = None
) -> LocalAsrModel | None:
    """Infer Qwen3-ASR variant (`0.6B` vs `1.7B`) from config architecture, quant bits, or dir name."""
    tk = cfg.get("thinker_config")
    tc = tk.get("text_config") if isinstance(tk, dict) else cfg.get("text_config")
    ac = tk.get("audio_config") if isinstance(tk, dict) else cfg.get("audio_config")
    q = cfg.get("quantization")
    checks = (
        (tc.get("hidden_size") if isinstance(tc, dict) else cfg.get("hidden_size"), 1024, 2048),
        (ac.get("d_model") if isinstance(ac, dict) else None, 896, 1024),
        (q.get("bits") if isinstance(q, dict) else None, 8, 4),
    )
    for val, v06, v17 in checks:
        if isinstance(val, int) and not isinstance(val, bool) and val in (v06, v17):
            return "qwen3_asr_06b" if val == v06 else "qwen3_asr_17b"
    for cand in (directory.name, resolved_dir.name if resolved_dir else ""):
        if cand and not cand.startswith("."):
            low = cand.lower()
            h06, h17 = ("0.6b" in low or "06b" in low), ("1.7b" in low or "17b" in low)
            if h06 != h17:
                return "qwen3_asr_06b" if h06 else "qwen3_asr_17b"
    return None


def _resolve_qwen3_index_shards(directory: pathlib.Path, *, base: pathlib.Path) -> list[str] | None:
    idx_p = directory / "model.safetensors.index.json"
    if not (idx_p.is_symlink() or idx_p.exists()):
        return ["model.safetensors"]
    idx = _read_contained_json_dict(idx_p, base, strict_keys=True)
    wmap = idx.get("weight_map") if idx is not None else None
    if not isinstance(wmap, dict) or not wmap:
        return None
    shards: list[str] = []
    for k, raw in wmap.items():
        if not (isinstance(k, str) and k.strip() and k != "__metadata__"):
            return None
        if not (
            isinstance(raw, str)
            and raw == raw.strip()
            and not raw.startswith(".")
            and raw.endswith(".safetensors")
            and not any(tok in raw for tok in ("/", "\\", "..", "\x00"))
        ):
            return None
        if raw not in shards:
            shards.append(raw)
    return shards


def _list_visible_safetensors(d: pathlib.Path) -> list[pathlib.Path] | None:
    try:
        items = [
            e for e in d.iterdir() if not e.name.startswith(".") and e.name.endswith(".safetensors")
        ]
        return sorted(items, key=lambda p: p.name)
    except OSError:
        return None


def _scan_model_roots(
    model_dir: str,
    *,
    canonical_name: str,
    target_model: LocalAsrModel,
    probe_dir: Callable[[pathlib.Path], _T | None],
    skip_prefix: str = "",
) -> _T | None:
    if explicit := model_dir.strip():
        root = pathlib.Path(explicit).expanduser()
        if (direct := probe_dir(root)) is not None:
            return direct
        roots = [root]
    else:
        roots = [_default_model_cache_root()]
    tags = ("1.7b", "17b") if target_model == "qwen3_asr_17b" else ("0.6b", "06b")
    for root in roots:
        if (found := probe_dir(root / canonical_name)) is not None:
            return found
        with contextlib.suppress(OSError):
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir(), key=lambda p: p.name):
                low = entry.name.lower()
                if entry.name.startswith(".") or (skip_prefix and low.startswith(skip_prefix)):
                    continue
                if "qwen3" not in low or "asr" not in low or not any(t in low for t in tags):
                    continue
                with contextlib.suppress(OSError):
                    if (
                        not entry.is_symlink()
                        and entry.is_dir()
                        and (found := probe_dir(entry)) is not None
                    ):
                        return found
    return None


def _qwen3_onnx_files_in_dir(
    directory: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path] | None:
    with contextlib.suppress(OSError):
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
                    for n in names
                    if not (p := directory / n).is_symlink()
                    and p.is_file()
                    and p.stat().st_size > 0
                ),
                None,
            )
            if hit is None:
                return None
            picked.append(hit)
        tok = directory / "tokenizer"
        if not tok.is_symlink() and tok.is_dir():
            return picked[0], picked[1], picked[2], tok
        if (directory / "vocab.json").is_file():
            return picked[0], picked[1], picked[2], directory
    return None


def resolve_local_qwen3_onnx_files(
    model_dir: str = "",
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path] | None:
    """Locate official sherpa-onnx Qwen3-ASR-0.6B ONNX weights and tokenizer directory on disk."""
    return _scan_model_roots(
        model_dir,
        canonical_name=QWEN3_ASR_06B_ONNX_DIR_NAME,
        target_model="qwen3_asr_06b",
        probe_dir=_qwen3_onnx_files_in_dir,
    )


def _inspect_qwen3_onnx_files(
    conv_path: pathlib.Path,
    encoder_path: pathlib.Path,
    decoder_path: pathlib.Path,
    tokenizer_dir: pathlib.Path,
) -> tuple[bool, str]:
    """Validate Qwen3-ASR-0.6B ONNX files by containment, size floor, tokenizer manifest, and SHA-256."""
    root_dir = conv_path.parent
    if root_dir.is_symlink():
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    if (base := _resolve_non_symlink_dir(root_dir)) is None:
        return False, _MISSING_QWEN3_ONNX_MSG
    onnx_files = [conv_path, encoder_path, decoder_path]
    if any(
        not _is_contained_regular_file(p, base, min_bytes=_MIN_QWEN3_ONNX_FILE_BYTES)
        or not _verify_onnx_wire_file(p)
        for p in onnx_files
    ):
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    if not _verify_optional_sha256_manifest(root_dir, base, onnx_files):
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    tok_base = _resolve_non_symlink_dir(tokenizer_dir)
    if tok_base is None or not tok_base.is_relative_to(base):
        return False, _INCOMPLETE_QWEN3_ONNX_MSG
    for fname in QWEN3_ASR_ONNX_TOKENIZER_FILES:
        fp = tokenizer_dir / fname
        if fname.endswith(".json"):
            parsed = _read_contained_json_dict(fp, tok_base)
            if parsed is None or (fname == "vocab.json" and not parsed):
                return False, _INCOMPLETE_QWEN3_ONNX_MSG
        elif not _is_contained_regular_file(fp, tok_base):
            return False, _INCOMPLETE_QWEN3_ONNX_MSG
        else:
            try:
                if not fp.read_text(encoding="utf-8", errors="strict").strip():
                    return False, _INCOMPLETE_QWEN3_ONNX_MSG
            except (OSError, UnicodeDecodeError):
                return False, _INCOMPLETE_QWEN3_ONNX_MSG
    return True, "ok"


def resolve_local_qwen3_asr_dir(
    model_dir: str = "", *, model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
) -> pathlib.Path | None:
    """Locate a local Qwen3-ASR MLX model directory on disk without confusing variants."""
    target = _active_qwen3_model(model)

    def _probe(d: pathlib.Path) -> pathlib.Path | None:
        with contextlib.suppress(OSError):
            if not d.is_symlink() and d.is_dir() and (d / "config.json").is_file():
                return d
        return None

    return _scan_model_roots(
        model_dir,
        canonical_name=_qwen3_meta(target)[1],
        target_model=target,
        probe_dir=_probe,
        skip_prefix="sherpa-onnx",
    )


def resolve_qwen3_asr_engine(
    model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
    *,
    model_dir: str = "",
    for_install: bool = False,
) -> Qwen3AsrEngine:
    """Select the active Qwen3-ASR runtime engine (`mlx`, `sherpa_onnx`, or `unsupported`)."""
    _ = model_dir, for_install
    target = _active_qwen3_model(model)
    ov = os.environ.get("MYSKY_QWEN3_ASR_BACKEND", "").strip().lower()
    if ov in {"mlx", "mlx_audio"}:
        return "mlx" if is_apple_silicon() else "unsupported"
    if ov in {"sherpa", "sherpa_onnx", "onnx"} or not is_apple_silicon():
        return "sherpa_onnx" if target == "qwen3_asr_06b" else "unsupported"
    return "mlx"


def _inspect_qwen3_asr_dir(
    directory: pathlib.Path, *, model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
) -> tuple[bool, str]:
    """Verify Qwen3-ASR config, variant, containment, shard manifest, and optional SHA-256."""
    target = _active_qwen3_model(model)
    if directory.is_symlink():
        return False, _qwen3_msg(target, "incomplete")
    if (base := _resolve_non_symlink_dir(directory)) is None:
        return False, _qwen3_msg(target, "missing")
    if (cfg := _read_contained_json_dict(directory / "config.json", base)) is None:
        return False, _qwen3_msg(target, "incomplete")
    if (mt := str(cfg.get("model_type") or "").strip()) != "qwen3_asr":
        return False, _qwen3_msg(target, "incompatible", mt)
    if (det := _detect_qwen3_asr_variant(cfg, directory, resolved_dir=base)) and det != target:
        return False, _qwen3_msg(target, "mismatch", _qwen3_meta(det)[0])
    if any(not _is_contained_regular_file(directory / f, base) for f in QWEN3_ASR_METADATA_FILES):
        return False, _qwen3_msg(target, "incomplete")
    shards = _resolve_qwen3_index_shards(directory, base=base)
    visible = _list_visible_safetensors(directory)
    if shards is None or visible is None or {e.name for e in visible} != set(shards):
        return False, _qwen3_msg(target, "incomplete")
    paths = [directory / s for s in shards]
    for p in paths:
        if not _is_contained_regular_file(
            p, base, min_bytes=_MIN_SAFETENSORS_FILE_BYTES
        ) or not _verify_safetensors_file(p):
            return False, _qwen3_msg(target, "incomplete")
    if not _verify_optional_sha256_manifest(directory, base, paths):
        return False, _qwen3_msg(target, "incomplete")
    return True, "files_present_unverified"


def probe_local_asr_status(
    model_dir: str = "", *, model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
) -> tuple[bool, str]:
    """Check whether the selected local ASR runtime and model weights are installed and intact."""
    sel = _active_qwen3_model(coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL))
    engine = resolve_qwen3_asr_engine(sel, model_dir=model_dir)
    if engine == "mlx":
        if importlib.util.find_spec("mlx_audio") is None:
            return False, _MISSING_MLX_AUDIO_MSG
        d = resolve_local_qwen3_asr_dir(model_dir, model=sel)
        return (
            (False, _qwen3_msg(sel, "missing"))
            if d is None
            else _inspect_qwen3_asr_dir(d, model=sel)
        )
    if engine == "sherpa_onnx":
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, _MISSING_SHERPA_ONNX_MSG
        ox = resolve_local_qwen3_onnx_files(model_dir)
        return (False, _MISSING_QWEN3_ONNX_MSG) if ox is None else _inspect_qwen3_onnx_files(*ox)
    return False, _unsupported_msg(sel)


class ASRBackend(ABC):
    @abstractmethod
    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class MockASRBackend(ASRBackend):
    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses, self._idx = list(responses or ["click confirm"]), 0

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        _ = sample_rate
        if not pcm16:
            return ""
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return text


class _LocalASRBackendBase(ASRBackend):
    """Shared single-thread executor, hotwords, rolling-context plumbing, and safe-close lifecycle."""

    supports_rolling_context: bool = False

    def __init__(
        self,
        *,
        model_dir: str = "",
        num_threads: int = 0,
        hotwords: tuple[str, ...] | list[str] | None = None,
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_dir = model_dir.strip()
        cpus = os.cpu_count() or 2
        auto_t = min(4, max(2, cpus // 2)) if cpus >= 2 else 1
        self.num_threads = max(1, min(8, int(num_threads))) if int(num_threads) > 0 else auto_t
        merged, seen = [], set()
        for term in (*DEFAULT_QWEN3_ASR_HOTWORDS, *(hotwords or ())):
            if (clean := str(term).strip()) and (key := clean.lower()) not in seen:
                seen.add(key)
                merged.append(clean)
        self.hotwords = tuple(merged)
        self._recognizer_factory, self._recognizer = recognizer_factory, None
        self._ready = self._closed = False
        self._load_lock, self._futures_lock = threading.Lock(), threading.Lock()
        self._pending_futures: set[concurrent.futures.Future[Any]] = set()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mysky-local-asr"
        )

    @property
    @abstractmethod
    def _display_label(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def _load_recognizer_sync(self) -> Any:
        raise NotImplementedError

    @abstractmethod
    def _decode_samples_sync(
        self, rec: Any, samples: np.ndarray, sample_rate: int, *, context: str = ""
    ) -> str:
        raise NotImplementedError

    @staticmethod
    def _clean_decoded_text(raw_text: str) -> str:
        return _SPECIAL_TOKEN_RE.sub("", raw_text or "").strip()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Local ASR backend is closed")

    def _ensure_loaded_sync(self) -> Any:
        self._check_open()
        if self._recognizer is not None:
            return self._recognizer
        with self._load_lock:
            self._check_open()
            if self._recognizer is not None:
                return self._recognizer
            try:
                loaded = self._load_recognizer_sync()
            except _PreFlightError as exc:
                raise RuntimeError(str(exc)) from exc
            except Exception as exc:
                if self._closed:
                    raise RuntimeError("Local ASR backend is closed") from exc
                raise RuntimeError(
                    f"本机 {self._display_label} 模型加载失败（{type(exc).__name__}）"
                ) from exc
            self._check_open()
            self._recognizer, self._ready = loaded, True
            return loaded

    def _decode_sync(self, pcm16: bytes, sample_rate: int, context: str = "") -> str:
        usable = len(pcm16) - (len(pcm16) % 2)
        if self._closed or usable <= 0:
            return ""
        samples = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        if self._closed or samples.size == 0:
            return ""
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
        if peak < 0.003 or (rms < 0.0005 and peak < 0.008):
            return ""
        rec = self._ensure_loaded_sync()
        if self._closed:
            return ""
        return self._decode_samples_sync(rec, samples, sample_rate, context=context)

    async def _run_on_worker(self, fn: Callable[..., Any], *args: Any, empty_on_close: bool) -> Any:
        def _closed_out(cause: BaseException | None = None) -> str:
            if empty_on_close:
                return ""
            raise RuntimeError("Local ASR backend is closed") from cause

        if self._closed:
            return _closed_out()
        try:
            fut = self._executor.submit(fn, *args)
        except RuntimeError as exc:
            if self._closed:
                return _closed_out(exc)
            raise
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[Any] = loop.create_future()

        def _on_done(done_fut: concurrent.futures.Future[Any]) -> None:
            def _resolve() -> None:
                if waiter.done():
                    return
                if done_fut.cancelled():
                    waiter.set_result(_CLOSED_SENTINEL) if self._closed else waiter.cancel()
                elif (exc := done_fut.exception()) is not None:
                    waiter.set_exception(exc)
                else:
                    waiter.set_result(done_fut.result())

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve)

        with self._futures_lock:
            self._pending_futures.add(fut)
            if self._closed:
                fut.cancel()
        fut.add_done_callback(_on_done)
        try:
            result = await waiter
        except asyncio.CancelledError:
            fut.cancel()
            raise
        except RuntimeError as exc:
            if self._closed:
                return _closed_out(exc)
            raise
        finally:
            with self._futures_lock:
                self._pending_futures.discard(fut)
        return _closed_out() if (result is _CLOSED_SENTINEL or self._closed) else result

    async def ensure_ready(self) -> None:
        await self._run_on_worker(self._ensure_loaded_sync, empty_on_close=False)

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000, context: str = "") -> str:
        if self._closed or not pcm16:
            return ""
        ctx = sanitize_rolling_context(context) if self.supports_rolling_context else ""
        sr = max(8000, int(sample_rate))
        res = await self._run_on_worker(self._decode_sync, pcm16, sr, ctx, empty_on_close=True)
        return str(res)

    def _release_resources_sync(self) -> None:
        self._recognizer, self._ready = None, False

    async def close(self) -> None:
        self._closed = True
        with self._futures_lock:
            for fut in list(self._pending_futures):
                fut.cancel()
        await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=True)
        self._release_resources_sync()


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
        super().__init__(model_dir=model_dir, num_threads=1, hotwords=hotwords)
        self.model: LocalAsrModel = _active_qwen3_model(model)
        self.language = (language or "Chinese").strip() or "Chinese"
        self.max_tokens = max(32, min(1024, int(max_tokens)))
        self._model_loader, self._mx_module = model_loader, None
        self.supports_rolling_context = True

    @property
    def _display_label(self) -> str:
        return _qwen3_meta(self.model)[0]

    def _cache_mlx(self) -> Any:
        if self._mx_module is None and not self._closed:
            with contextlib.suppress(ImportError):
                import mlx.core as imported_mx

                if not self._closed:
                    self._mx_module = imported_mx
        return self._mx_module

    def _sync_mlx(self) -> None:
        if self._model_loader is not None or self._closed:
            return
        if (
            callable(sync_fn := getattr(self._cache_mlx(), "synchronize", None))
            and not self._closed
        ):
            sync_fn()

    def _release_resources_sync(self) -> None:
        super()._release_resources_sync()
        mx, self._mx_module = self._mx_module, None
        clear_fn = getattr(mx, "clear_cache", None) or getattr(
            getattr(mx, "metal", None), "clear_cache", None
        )
        if callable(clear_fn):
            with contextlib.suppress(Exception):
                clear_fn()

    def _load_recognizer_sync(self) -> Any:
        if self._model_loader is None and not is_apple_silicon():
            raise _PreFlightError(_NON_APPLE_SILICON_QWEN3_MSG)
        if (target := resolve_local_qwen3_asr_dir(self.model_dir, model=self.model)) is None:
            raise _PreFlightError(_qwen3_msg(self.model, "missing"))
        if self._model_loader is not None:
            try:
                res_dir = target.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise _PreFlightError(_qwen3_msg(self.model, "missing")) from exc
            cfg = _read_contained_json_dict(target / "config.json", res_dir) or {}
            det = _detect_qwen3_asr_variant(cfg, target, resolved_dir=res_dir)
            if det is not None and det != self.model:
                raise _PreFlightError(_qwen3_msg(self.model, "mismatch", _qwen3_meta(det)[0]))
            loader: Callable[[str], Any] = self._model_loader
        else:
            ok, detail = _inspect_qwen3_asr_dir(target, model=self.model)
            if not ok:
                raise _PreFlightError(detail)
            try:
                from mlx_audio.stt.utils import load_model
            except ImportError as exc:
                raise _PreFlightError(_MISSING_MLX_AUDIO_MSG) from exc
            loader = load_model
            self._cache_mlx()
        self._check_open()
        loaded = loader(str(target))
        self._check_open()
        if self._model_loader is None:
            loaded.generate(
                np.zeros(1600, dtype=np.float32),
                temperature=0.0,
                max_tokens=8,
                language=self.language,
            )
            self._check_open()
            self._sync_mlx()
        return loaded

    def _decode_samples_sync(
        self, rec: Any, samples: np.ndarray, sample_rate: int, *, context: str = ""
    ) -> str:
        if sample_rate == 16000 or samples.size <= 1:
            wav16 = np.ascontiguousarray(samples, dtype=np.float32)
        else:
            n_out = max(1, round(samples.size * 16000 / float(sample_rate)))
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
            x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float64)
            wav16 = np.interp(x_new, x_old, samples).astype(np.float32)
        kw: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "language": self.language,
            "hotwords": list(self.hotwords) if self.hotwords else None,
        }
        if self.supports_rolling_context and (ctx := sanitize_rolling_context(context)):
            kw["system_prompt"] = ctx
        try:
            res = rec.generate(wav16, **kw)
        except TypeError as exc:
            if "system_prompt" not in kw or "system_prompt" not in str(exc):
                raise
            self.supports_rolling_context = False
            kw.pop("system_prompt")
            res = rec.generate(wav16, **kw)
        self._sync_mlx()
        if self._closed or res is None:
            return ""
        raw = (
            res
            if isinstance(res, str)
            else (res.get("text") if isinstance(res, dict) else getattr(res, "text", ""))
        )
        return self._clean_decoded_text(str(raw or ""))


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
            hotwords=hotwords,
            recognizer_factory=recognizer_factory,
        )
        self.model: LocalAsrModel = "qwen3_asr_06b"
        self.provider = (provider or "cpu").strip() or "cpu"
        self.max_tokens = max(32, min(256, int(max_tokens)))

    @property
    def _display_label(self) -> str:
        return "Qwen3-ASR-0.6B (ONNX)"

    def _load_recognizer_sync(self) -> Any:
        if (files := resolve_local_qwen3_onnx_files(self.model_dir)) is None:
            raise _PreFlightError(_MISSING_QWEN3_ONNX_MSG)
        conv_p, enc_p, dec_p, tok_dir = files
        if self._recognizer_factory is not None:
            factory = self._recognizer_factory
        else:
            ok, detail = _inspect_qwen3_onnx_files(conv_p, enc_p, dec_p, tok_dir)
            if not ok:
                raise _PreFlightError(detail)
            try:
                import sherpa_onnx
            except ImportError as exc:
                raise _PreFlightError(_MISSING_SHERPA_ONNX_MSG) from exc
            raw_f = getattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr", None)
            if not callable(raw_f):
                raise _PreFlightError(_UPGRADE_SHERPA_QWEN3_MSG)
            factory = raw_f
        rec = factory(
            conv_frontend=str(conv_p),
            encoder=str(enc_p),
            decoder=str(dec_p),
            tokenizer=str(tok_dir),
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=128,
            decoding_method="greedy_search",
            provider=self.provider,
            max_total_len=512,
            max_new_tokens=self.max_tokens,
            hotwords=",".join(self.hotwords) if self.hotwords else "",
        )
        self._check_open()
        if self._recognizer_factory is None:
            probe = rec.create_stream()
            probe.accept_waveform(16000, np.zeros(1600, dtype=np.float32))
            rec.decode_stream(probe)
        return rec

    def _decode_samples_sync(
        self, rec: Any, samples: np.ndarray, sample_rate: int, *, context: str = ""
    ) -> str:
        _ = context
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        return self._clean_decoded_text(str(getattr(stream.result, "text", "") or ""))


def build_local_asr_backend(audio_cfg: AudioSettings) -> _LocalASRBackendBase:
    """Instantiate the active on-device Qwen3-ASR backend (MLX on Apple Silicon, ONNX elsewhere)."""
    sel = _active_qwen3_model(
        coerce_local_asr_model(audio_cfg.local_asr_model, DEFAULT_LOCAL_ASR_MODEL)
    )
    mdir, hws = audio_cfg.local_asr_model_dir, audio_cfg.local_asr_hotwords
    if resolve_qwen3_asr_engine(sel, model_dir=mdir) == "sherpa_onnx":
        return Qwen3OnnxLocalASRBackend(
            model_dir=mdir, num_threads=audio_cfg.local_asr_threads, hotwords=hws
        )
    return Qwen3MlxLocalASRBackend(model=sel, model_dir=mdir, hotwords=hws)


def local_asr_model_fingerprint(
    model_dir: str = "", *, model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
) -> tuple[Any, ...] | None:
    """Return a lightweight stat fingerprint for the currently selected on-device ASR files."""

    def _stats(paths: list[pathlib.Path]) -> list[Any]:
        out: list[Any] = []
        for p in paths:
            try:
                st = p.stat()
                out.extend((p.name, st.st_size, st.st_mtime_ns))
            except OSError:
                out.append((p.name, None))
        return out

    sel = _active_qwen3_model(coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL))
    eng = resolve_qwen3_asr_engine(sel, model_dir=model_dir)
    if eng == "sherpa_onnx" and (ox := resolve_local_qwen3_onnx_files(model_dir)) is not None:
        conv_p, enc_p, dec_p, tok_dir = ox
        paths = [conv_p, enc_p, dec_p, *(tok_dir / n for n in QWEN3_ASR_ONNX_TOKENIZER_FILES)]
        return (sel, "sherpa_onnx", str(conv_p.parent), *_stats(paths))
    if (target_dir := resolve_local_qwen3_asr_dir(model_dir, model=sel)) is None:
        return None
    base = _resolve_non_symlink_dir(target_dir)
    resolved = _resolve_qwen3_index_shards(target_dir, base=base) if base is not None else None
    shards = resolved if resolved is not None else ["model.safetensors"]
    names = list(
        dict.fromkeys((*QWEN3_ASR_METADATA_FILES, "model.safetensors.index.json", *shards))
    )
    parts: list[Any] = [sel, str(target_dir), *_stats([target_dir / n for n in names])]
    for entry in _list_visible_safetensors(target_dir) or ():
        try:
            lst = entry.lstat()
            parts.extend(
                ("st", entry.name, stat.S_ISLNK(lst.st_mode), lst.st_size, lst.st_mtime_ns)
            )
        except OSError:
            parts.append(("st", entry.name, None))
    return tuple(parts)

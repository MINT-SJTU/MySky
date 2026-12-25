#!/usr/bin/env python3
"""Export a merged Qwen3.5 / MySky VLM checkpoint to Selective Mixed FP8+NVFP4 or Pure NVFP4.

Supports two `compressed-tensors` offline export modes (pure PyTorch + safetensors, no vLLM
runtime dependency required during export):

  - `--mode mixed` (default, ~9.1 GiB):
      * LLM MLP projections (`mlp.{gate_proj,up_proj,down_proj}`) -> NVFP4 (`E2M1` + group-16
        `float8_e4m3fn` scales + fused-layer shared `weight_global_scale`, W4A16 Marlin).
      * LLM Self-Attention (`self_attn.{q,k,v,o}_proj`) and Gated DeltaNet
        (`linear_attn.{in_proj_qkv,in_proj_z,out_proj}`) -> per-channel `float8_e4m3fn` with
        dynamic per-token FP8 activations (W8A8).
      * Preserves `visual.*`, `embed_tokens`, `lm_head`, GDN `conv1d` / `in_proj_ba` /
        `in_proj_a` / `in_proj_b`, and `mtp.*` in native BF16.
  - `--mode nvfp4` (~8.3 GiB):
      * Quantizes all 200 LLM linear projections (Self-Attention + GDN + MLP) to NVFP4 W4A16
        while preserving the same sensitive modules in native BF16.

Crucially for Qwen3.5 in vLLM, projections fused at load time (`self_attn.{q,k,v}_proj`,
`linear_attn.{in_proj_qkv,in_proj_z}`, `mlp.{gate_proj,up_proj}`) are quantized directly under a
shared group `amax` so their `weight_global_scale` tensors are bit-identical, preventing vLLM's
fused-layer global scale reconciliation from mis-scaling sub-layers.

Requires `torch` and `safetensors` (not installed in the lightweight desktop client env).
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import re
import shutil
import tempfile
import time
from typing import Any, Literal

ExportMode = Literal["mixed", "nvfp4"]
TensorScheme = Literal["nvfp4", "fp8"]

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
NVFP4_GROUP_SIZE = 16
VALID_MODES: tuple[str, ...] = ("mixed", "nvfp4")

ATTN_AND_GDN_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
)

MLP_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

QUANTIZED_LINEAR_SUFFIXES: tuple[str, ...] = ATTN_AND_GDN_LINEAR_SUFFIXES + MLP_LINEAR_SUFFIXES

IGNORED_MODULE_PATTERNS: tuple[str, ...] = (
    "lm_head",
    "re:.*visual.*",
    "re:.*embed_tokens.*",
    "re:.*conv1d.*",
    "re:.*in_proj_ba.*",
    "re:.*in_proj_a.*",
    "re:.*in_proj_b.*",
    "re:.*mtp.*",
)

ALLOWED_METADATA_FILES: frozenset[str] = frozenset(
    {
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "configuration.json",
        "generation_config.json",
        "image_preprocessor_config.json",
        "merges.txt",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
        "vocab.json",
    }
)

# Projection suffixes fused into single linear modules by vLLM's Qwen3.5 loader.
# All members of a fused group MUST share an identical `weight_global_scale` in NVFP4.
_FUSED_SUFFIX_TO_GROUP: tuple[tuple[str, str], ...] = (
    (".self_attn.q_proj.weight", ".self_attn.qkv_proj"),
    (".self_attn.k_proj.weight", ".self_attn.qkv_proj"),
    (".self_attn.v_proj.weight", ".self_attn.qkv_proj"),
    (".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_qkvz"),
    (".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_qkvz"),
    (".mlp.gate_proj.weight", ".mlp.gate_up_proj"),
    (".mlp.up_proj.weight", ".mlp.gate_up_proj"),
)

_INDEX_FILENAME = "model.safetensors.index.json"
_SHARD_PATTERN = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.safetensors$")


def _is_preserved_module(name: str) -> bool:
    if "visual." in name or "embed_tokens" in name or "lm_head" in name:
        return True
    return (
        "conv1d" in name
        or "in_proj_ba" in name
        or "in_proj_a" in name
        or "in_proj_b" in name
        or "mtp." in name
    )


def target_scheme_for_weight(name: str, mode: ExportMode = "mixed") -> TensorScheme | None:
    """Return the quantization scheme (`'nvfp4'`, `'fp8'`, or `None`) for a tensor key."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported export mode {mode!r}; expected one of {VALID_MODES}")
    if _is_preserved_module(name):
        return None
    if name.endswith(MLP_LINEAR_SUFFIXES):
        return "nvfp4"
    if name.endswith(ATTN_AND_GDN_LINEAR_SUFFIXES):
        return "fp8" if mode == "mixed" else "nvfp4"
    return None


def should_quantize_tensor(name: str, ndim: int, mode: ExportMode = "mixed") -> bool:
    """Return True iff `name` is a 2D LLM projection targeted for quantization under `mode`."""
    return ndim == 2 and target_scheme_for_weight(name, mode=mode) is not None


def fused_group_id(name: str) -> str | None:
    """Return the vLLM fused projection identifier for `name`, or `None` if unfused."""
    for suffix, fused_suffix in _FUSED_SUFFIX_TO_GROUP:
        if name.endswith(suffix):
            return f"{name[: -len(suffix)]}{fused_suffix}"
    return None


def build_quantization_config(mode: ExportMode = "mixed") -> dict[str, Any]:
    """Return the `compressed-tensors` config block expected by vLLM for `mode`."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported export mode {mode!r}; expected one of {VALID_MODES}")

    nvfp4_weights = {
        "actorder": None,
        "block_structure": None,
        "dynamic": False,
        "group_size": NVFP4_GROUP_SIZE,
        "num_bits": 4,
        "observer": "minmax",
        "observer_kwargs": {},
        "strategy": "tensor_group",
        "symmetric": True,
        "type": "float",
    }

    if mode == "nvfp4":
        return {
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "input_activations": None,
                    "output_activations": None,
                    "targets": ["Linear"],
                    "weights": nvfp4_weights,
                }
            },
            "format": "nvfp4-pack-quantized",
            "ignore": list(IGNORED_MODULE_PATTERNS),
            "kv_cache_scheme": None,
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
        }

    return {
        "config_groups": {
            "group_nvfp4_mlp": {
                "format": "nvfp4-pack-quantized",
                "input_activations": None,
                "output_activations": None,
                "targets": [
                    r"re:.*\.mlp\.(gate_up_proj|gate_proj|up_proj|down_proj)$",
                ],
                "weights": nvfp4_weights,
            },
            "group_fp8_attn": {
                "format": "float-quantized",
                "input_activations": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": True,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": None,
                    "observer_kwargs": {},
                    "strategy": "token",
                    "symmetric": True,
                    "type": "float",
                },
                "output_activations": None,
                "targets": [
                    r"re:.*\.self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj)$",
                    r"re:.*\.linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)$",
                ],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "float",
                },
            },
        },
        "format": "mixed-precision",
        "ignore": list(IGNORED_MODULE_PATTERNS),
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


def _validate_float_2d_weight(weight: Any) -> Any:
    """Validate a 2D unquantized floating-point tensor and return its finite float32 view."""
    import torch

    if int(weight.ndim) != 2:
        raise ValueError(f"Expected 2D weight tensor, got {weight.ndim}D")
    if int(weight.numel()) == 0:
        raise ValueError("Weight tensor must be non-empty")
    if not weight.is_floating_point():
        raise ValueError(f"Weight tensor must be floating-point, got dtype={weight.dtype}")
    fp8_dtypes = tuple(
        getattr(torch, attr)
        for attr in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
        if hasattr(torch, attr)
    )
    if weight.dtype in fp8_dtypes:
        raise ValueError(f"Weight tensor is already FP8 quantized (dtype={weight.dtype})")

    wf = weight.float()
    if not bool(torch.isfinite(wf).all()):
        raise ValueError("Weight tensor contains non-finite values (NaN or Inf)")
    return wf


def quantize_weight_per_channel_fp8(weight: Any) -> tuple[Any, Any]:
    """Quantize a 2D floating-point weight tensor `[out, in]` to per-channel `float8_e4m3fn`."""
    import torch

    wf = _validate_float_2d_weight(weight)
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    quantized = (wf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale.contiguous()


def quantize_weight_nvfp4(
    weight: Any,
    *,
    shared_amax: float | None = None,
) -> tuple[Any, Any, Any]:
    """Quantize a 2D weight tensor `[out, in]` to `compressed-tensors` `nvfp4-pack-quantized`.

    Returns `(weight_packed, weight_scale, weight_global_scale)` with shapes:
      - `weight_packed`: `uint8` `[out, in // 2]` (two E2M1 nibbles packed low/high per byte)
      - `weight_scale`: `float8_e4m3fn` `[out, in // 16]` (group-16 block scales)
      - `weight_global_scale`: `float32` `[1]` storing divisor `(6.0 * 448.0) / amax`

    If `shared_amax` is supplied (for vLLM fused projection siblings), it must be finite and at
    least as large as this tensor's own `max(|W|)`.
    """
    import torch

    wf = _validate_float_2d_weight(weight)
    out_features, in_features = int(wf.shape[0]), int(wf.shape[1])
    if in_features % NVFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"NVFP4 requires in_features divisible by {NVFP4_GROUP_SIZE}, got {in_features}"
        )

    tensor_amax = float(wf.abs().max().item())
    if shared_amax is not None:
        if not math.isfinite(shared_amax) or shared_amax < 0.0:
            raise ValueError(f"shared_amax must be finite and non-negative, got {shared_amax!r}")
        if shared_amax + 1e-12 < tensor_amax:
            raise ValueError(
                f"shared_amax ({shared_amax}) is smaller than tensor amax ({tensor_amax})"
            )
        effective_amax = max(shared_amax, 1e-12)
    else:
        effective_amax = max(tensor_amax, 1e-12)

    inv_global_scale_val = (FP4_E2M1_MAX * FP8_E4M3_MAX) / effective_amax
    weight_global_scale = torch.tensor([inv_global_scale_val], dtype=torch.float32)

    blocks = wf.reshape(out_features, in_features // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    block_amax = blocks.abs().amax(dim=-1)
    block_scale_fp8 = (
        ((block_amax / FP4_E2M1_MAX) * inv_global_scale_val)
        .clamp(0.0, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )

    dequant_block_scale = (block_scale_fp8.float() / inv_global_scale_val).unsqueeze(-1)
    x_scaled = torch.where(
        dequant_block_scale > 0.0,
        blocks / dequant_block_scale.clamp(min=1e-30),
        torch.zeros_like(blocks),
    ).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)

    # Round-to-nearest-even (ties-to-even) onto FP4 E2M1 magnitudes:
    # {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0}
    abs_x = x_scaled.abs()
    mag_code = (
        (abs_x > 0.25).to(torch.uint8)
        + (abs_x >= 0.75).to(torch.uint8)
        + (abs_x > 1.25).to(torch.uint8)
        + (abs_x >= 1.75).to(torch.uint8)
        + (abs_x > 2.5).to(torch.uint8)
        + (abs_x >= 3.5).to(torch.uint8)
        + (abs_x > 5.0).to(torch.uint8)
    )
    sign_bit = ((x_scaled < 0.0) & (mag_code != 0)).to(torch.uint8) << 3
    nibbles = (sign_bit | mag_code).reshape(out_features, in_features)
    weight_packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
    return weight_packed, block_scale_fp8.contiguous(), weight_global_scale.contiguous()


def dequantize_weight_nvfp4(
    weight_packed: Any,
    weight_scale: Any,
    weight_global_scale: Any,
) -> Any:
    """Dequantize `nvfp4-pack-quantized` tensors back to `float32` `[out, in]` for verification."""
    import torch

    if int(weight_packed.ndim) != 2 or weight_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected 2D uint8 weight_packed, got shape={tuple(weight_packed.shape)} "
            f"dtype={weight_packed.dtype}"
        )
    out_features, packed_in = int(weight_packed.shape[0]), int(weight_packed.shape[1])
    in_features = packed_in * 2
    if in_features % NVFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"Unpacked in_features ({in_features}) must be divisible by {NVFP4_GROUP_SIZE}"
        )

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=weight_packed.device,
    )
    lo = (weight_packed & 0x0F).to(torch.long)
    hi = ((weight_packed >> 4) & 0x0F).to(torch.long)
    unpacked = torch.empty(
        (out_features, in_features), dtype=torch.float32, device=weight_packed.device
    )
    unpacked[:, 0::2] = lut[lo]
    unpacked[:, 1::2] = lut[hi]

    blocks = unpacked.reshape(out_features, in_features // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    inv_global = weight_global_scale.float().reshape(1, 1, 1)
    scales = weight_scale.float().unsqueeze(-1) / inv_global
    return (blocks * scales).reshape(out_features, in_features)


def _is_within_directory(root_real: str, candidate_path: str) -> bool:
    """Return True iff `candidate_path` resolves inside `root_real` (no symlink escape)."""
    target_real = os.path.realpath(candidate_path)
    try:
        return os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return False


def _validate_unindexed_shard_continuity(shard_names: list[str]) -> None:
    """If unindexed shards use `prefix-XXXXX-of-YYYYY.safetensors`, enforce 1..YYYYY continuity."""
    grouped: dict[tuple[str, int], set[int]] = {}
    for name in shard_names:
        m = _SHARD_PATTERN.match(name)
        if not m:
            continue
        prefix = m.group("prefix")
        idx = int(m.group("idx"))
        total = int(m.group("total"))
        if total < 1 or idx < 1 or idx > total:
            raise ValueError(f"Invalid shard index in filename: {name!r}")
        grouped.setdefault((prefix, total), set()).add(idx)

    for (prefix, total), seen in grouped.items():
        expected = set(range(1, total + 1))
        missing = sorted(expected - seen)
        if missing:
            raise FileNotFoundError(
                f"Incomplete sharded checkpoint without {_INDEX_FILENAME}: "
                f"{prefix!r} is missing shard(s) {missing} of {total}"
            )


def _load_shard_plan(src_real: str) -> tuple[list[str], dict[str, set[str]] | None]:
    """Return ordered shard paths and optional per-shard expected tensor key sets from index."""
    entries = sorted(os.listdir(src_real))
    safetensor_entries = [name for name in entries if name.endswith(".safetensors")]
    actual_shards: set[str] = set()
    for name in safetensor_entries:
        shard_path = os.path.join(src_real, name)
        if os.path.islink(shard_path) and not _is_within_directory(src_real, shard_path):
            raise ValueError(f"Shard file escapes source directory: {name!r}")
        if not os.path.isfile(shard_path):
            raise ValueError(f"Shard entry is not a regular file (or broken symlink): {name!r}")
        actual_shards.add(name)

    index_path = os.path.join(src_real, _INDEX_FILENAME)
    if os.path.lexists(index_path):
        if os.path.islink(index_path) and not _is_within_directory(src_real, index_path):
            raise ValueError(f"Index file escapes source directory: {_INDEX_FILENAME!r}")
        if not os.path.isfile(index_path):
            raise ValueError(f"Index path is not a regular file: {_INDEX_FILENAME!r}")
        with open(index_path, encoding="utf-8") as f:
            index_data = json.load(f)
        if not isinstance(index_data, dict):
            raise ValueError("Source safetensors index must decode to a JSON object")
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Source safetensors index must define a non-empty weight_map")

        expected_by_shard: dict[str, set[str]] = {}
        for tensor_key, shard_name in weight_map.items():
            if not isinstance(tensor_key, str) or not tensor_key:
                raise ValueError("Index weight_map contains an invalid tensor key")
            if (
                not isinstance(shard_name, str)
                or not shard_name
                or os.path.basename(shard_name) != shard_name
                or not shard_name.endswith(".safetensors")
            ):
                raise ValueError(f"Index weight_map references invalid shard name: {shard_name!r}")
            shard_path = os.path.join(src_real, shard_name)
            if not os.path.lexists(shard_path):
                raise FileNotFoundError(
                    f"Indexed shard {shard_name!r} is missing from {src_real!r}"
                )
            if os.path.islink(shard_path) and not _is_within_directory(src_real, shard_path):
                raise ValueError(f"Indexed shard escapes source directory: {shard_name!r}")
            if not os.path.isfile(shard_path):
                raise ValueError(f"Indexed shard is not a regular file: {shard_name!r}")
            expected_by_shard.setdefault(shard_name, set()).add(tensor_key)

        expected_shard_names = set(expected_by_shard)
        unexpected_shards = sorted(actual_shards - expected_shard_names)
        if unexpected_shards:
            raise ValueError(
                f"Source directory contains unindexed .safetensors shards: {unexpected_shards}"
            )
        shard_paths = [os.path.join(src_real, name) for name in sorted(expected_shard_names)]
        return shard_paths, expected_by_shard

    if not actual_shards:
        raise FileNotFoundError(f"No .safetensors files found in {src_real!r}")
    ordered_names = sorted(actual_shards)
    _validate_unindexed_shard_continuity(ordered_names)
    return [os.path.join(src_real, name) for name in ordered_names], None


def _validate_export_dirs(
    src_dir: str,
    dst_dir: str,
    mode: ExportMode = "mixed",
) -> tuple[list[str], dict[str, Any], dict[str, set[str]] | None]:
    """Validate mode, source directory, and destination directory before tensor conversion."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported export mode {mode!r}; expected one of {VALID_MODES}")
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Source checkpoint directory does not exist: {src_dir!r}")

    dst_abs = os.path.abspath(dst_dir)
    if os.path.islink(dst_abs):
        raise ValueError(f"Destination path must not be a symlink: {dst_dir!r}")

    src_real = os.path.realpath(src_dir)
    dst_real = os.path.realpath(dst_abs)
    try:
        common = os.path.commonpath([src_real, dst_real])
    except ValueError:
        common = ""
    if common in {src_real, dst_real}:
        raise ValueError("Source and destination directories must not be identical or nested")

    if os.path.lexists(dst_abs):
        if not os.path.isdir(dst_abs):
            raise FileExistsError(f"Destination path exists and is not a directory: {dst_dir!r}")
        if os.listdir(dst_abs):
            raise FileExistsError(
                f"Destination directory {dst_dir!r} is not empty; use a clean destination directory"
            )

    config_path = os.path.join(src_real, "config.json")
    if not os.path.lexists(config_path):
        raise FileNotFoundError(f"Missing config.json in source checkpoint directory: {src_dir!r}")
    if os.path.islink(config_path) and not _is_within_directory(src_real, config_path):
        raise ValueError("Source config.json symlink escapes source directory")
    if not os.path.isfile(config_path):
        raise ValueError("Source config.json must be a regular file")
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError("Source config.json must decode to a non-empty JSON object")
    if "quantization_config" in cfg and cfg["quantization_config"] is not None:
        raise ValueError(
            "Source checkpoint already defines quantization_config; export requires a BF16/FP16 checkpoint"
        )

    shards, expected_by_shard = _load_shard_plan(src_real)
    return shards, cfg, expected_by_shard


def _publish_staging_dir(stage_dir: str, dst_abs: str) -> None:
    """Atomically publish `stage_dir` to `dst_abs` without overwriting non-empty or non-dir paths."""
    if os.path.islink(dst_abs):
        raise ValueError(f"Destination path must not be a symlink: {dst_abs!r}")
    try:
        os.rename(stage_dir, dst_abs)
    except OSError as exc:
        if exc.errno in {errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR, errno.EISDIR}:
            raise FileExistsError(
                f"Destination directory {dst_abs!r} already exists or was populated concurrently"
            ) from exc
        raise


def _scan_fused_group_amax(
    shards: list[str],
    expected_by_shard: dict[str, set[str]] | None,
    mode: ExportMode,
) -> dict[str, float]:
    """Pass 1: validate shard key layout and compute shared max(|W|) per NVFP4 fused group."""
    from safetensors import safe_open

    seen_keys: set[str] = set()
    group_amax: dict[str, float] = {}

    for shard_path in shards:
        shard_name = os.path.basename(shard_path)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            shard_keys = list(sf.keys())
            if expected_by_shard is not None:
                expected_keys = expected_by_shard[shard_name]
                actual_key_set = set(shard_keys)
                missing_keys = sorted(expected_keys - actual_key_set)
                extra_keys = sorted(actual_key_set - expected_keys)
                if missing_keys or extra_keys:
                    raise ValueError(
                        f"Shard {shard_name!r} does not match index weight_map "
                        f"(missing={len(missing_keys)}, extra={len(extra_keys)})"
                    )

            for key in shard_keys:
                if key in seen_keys:
                    raise ValueError(f"Duplicate tensor key across shards: {key!r}")
                seen_keys.add(key)

                if target_scheme_for_weight(key, mode=mode) != "nvfp4":
                    continue
                gid = fused_group_id(key)
                if gid is None:
                    continue
                wf = _validate_float_2d_weight(sf.get_tensor(key))
                amax = float(wf.abs().max().item())
                prev = group_amax.get(gid)
                if prev is None or amax > prev:
                    group_amax[gid] = amax

    return group_amax


def export_selective_fp4(
    src_dir: str,
    dst_dir: str,
    *,
    mode: ExportMode = "mixed",
) -> dict[str, Any]:
    """Convert a merged BF16 checkpoint directory to Mixed FP8+NVFP4 or Pure NVFP4 atomically."""
    shards, cfg, expected_by_shard = _validate_export_dirs(src_dir, dst_dir, mode=mode)

    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    src_real = os.path.realpath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    dst_parent = os.path.dirname(dst_abs)
    if dst_parent == dst_abs:
        raise ValueError(f"Refusing to export into filesystem root: {dst_dir!r}")

    group_amax = _scan_fused_group_amax(shards, expected_by_shard, mode=mode)

    out_tensors: dict[str, Any] = {}
    nvfp4_count = 0
    fp8_count = 0
    preserved_count = 0

    for shard_path in shards:
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for key in list(sf.keys()):
                tensor = sf.get_tensor(key)
                scheme = target_scheme_for_weight(key, mode=mode)
                if scheme == "nvfp4":
                    gid = fused_group_id(key)
                    shared_amax = group_amax.get(gid) if gid is not None else None
                    w_packed, w_scale, w_gscale = quantize_weight_nvfp4(
                        tensor, shared_amax=shared_amax
                    )
                    prefix = key[: -len(".weight")]
                    packed_key = f"{prefix}.weight_packed"
                    scale_key = f"{prefix}.weight_scale"
                    gscale_key = f"{prefix}.weight_global_scale"
                    for out_k in (packed_key, scale_key, gscale_key):
                        if out_k in out_tensors:
                            raise ValueError(
                                f"Conflicting tensor or scale key in checkpoint: {out_k!r}"
                            )
                    out_tensors[packed_key] = w_packed
                    out_tensors[scale_key] = w_scale
                    out_tensors[gscale_key] = w_gscale
                    nvfp4_count += 1
                elif scheme == "fp8":
                    q_weight, scale = quantize_weight_per_channel_fp8(tensor)
                    prefix = key[: -len(".weight")]
                    scale_key = f"{prefix}.weight_scale"
                    if key in out_tensors or scale_key in out_tensors:
                        raise ValueError(
                            f"Conflicting tensor or scale key in checkpoint: {scale_key!r}"
                        )
                    out_tensors[key] = q_weight
                    out_tensors[scale_key] = scale
                    fp8_count += 1
                else:
                    if key in out_tensors:
                        raise ValueError(f"Conflicting tensor or scale key in checkpoint: {key!r}")
                    out_tensors[key] = tensor
                    preserved_count += 1

    if nvfp4_count == 0:
        raise ValueError(
            "No matching LLM linear projections were quantized to NVFP4; "
            "verify checkpoint architecture"
        )
    if mode == "mixed" and fp8_count == 0:
        raise ValueError(
            "Mixed mode requires both NVFP4 MLP and FP8 attention/GDN projections; "
            "no attention/GDN projections were matched"
        )

    os.makedirs(dst_parent, exist_ok=True)
    stage_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(dst_abs)}.tmp-", dir=dst_parent)
    published = False
    try:
        stage_weights = os.path.join(stage_dir, "model.safetensors")
        save_file(out_tensors, stage_weights, metadata={"format": "pt"})

        out_cfg = dict(cfg)
        out_cfg["quantization_config"] = build_quantization_config(mode=mode)
        with open(os.path.join(stage_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(out_cfg, f, indent=2, ensure_ascii=False)
            f.write("\n")

        for fn in sorted(os.listdir(src_real)):
            if fn not in ALLOWED_METADATA_FILES:
                continue
            src_path = os.path.join(src_real, fn)
            if os.path.islink(src_path) and not _is_within_directory(src_real, src_path):
                raise ValueError(f"Metadata file symlink escapes source directory: {fn!r}")
            if not os.path.isfile(src_path):
                continue
            shutil.copy2(src_path, os.path.join(stage_dir, fn))

        _publish_staging_dir(stage_dir, dst_abs)
        published = True
    finally:
        if not published:
            shutil.rmtree(stage_dir, ignore_errors=True)

    out_weights = os.path.join(dst_abs, "model.safetensors")
    elapsed_s = time.perf_counter() - t0
    size_gib = os.path.getsize(out_weights) / (1024**3)
    return {
        "mode": mode,
        "nvfp4_tensors": nvfp4_count,
        "fp8_tensors": fp8_count,
        "fused_nvfp4_groups": len(group_amax),
        "preserved_tensors": preserved_count,
        "size_gib": round(size_gib, 2),
        "elapsed_s": round(elapsed_s, 2),
        "output_path": out_weights,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export a merged Qwen3.5 / MySky checkpoint to Mixed FP8+NVFP4 or Pure NVFP4 "
            "for single-GPU vLLM."
        )
    )
    parser.add_argument("--src", required=True, help="Source merged BF16 checkpoint directory")
    parser.add_argument("--dst", required=True, help="Destination quantized checkpoint directory")
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="mixed",
        help=(
            "Quantization mode: 'mixed' (default, FP8 Attn/GDN + NVFP4 MLP, ~9.2 GiB VRAM) "
            "or 'nvfp4' (all LLM linear layers NVFP4, ~8.35 GiB VRAM)."
        ),
    )
    args = parser.parse_args(argv)
    summary = export_selective_fp4(args.src, args.dst, mode=args.mode)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

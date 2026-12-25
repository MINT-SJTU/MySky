#!/usr/bin/env python3
"""Export a merged Qwen3.5 / MySky VLM checkpoint to Selective FP8 (`compressed-tensors`).

Preserves all precision-sensitive modules in native BF16 to prevent grounding and safety
regressions:
  - Vision encoder & merger (`visual.*`)
  - Token embeddings and LM head (`embed_tokens`, `lm_head`)
  - Gated DeltaNet depthwise convolution and narrow gate projections (`conv1d`, `in_proj_ba`, `in_proj_a`, `in_proj_b`)
  - Optional Multi-Token Prediction speculative head (`mtp.*`)

Quantizes only the large LLM linear projections to symmetric per-output-channel
`float8_e4m3fn` with dynamic per-token FP8 activations (`compressed-tensors` `float-quantized`),
reducing model footprint from ~18.8 GiB (BF16) to ~11.1 GiB so it fits comfortably on a single
24 GB GPU (e.g., RTX 4090 `sm_89` with native FP8 Tensor Core acceleration).

Requires `torch` and `safetensors` (not installed in the lightweight desktop client env).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import tempfile
import time
from typing import Any

FP8_E4M3_MAX = 448.0

QUANTIZED_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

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

_INDEX_FILENAME = "model.safetensors.index.json"


def is_targeted_linear_weight(name: str) -> bool:
    """Return True iff `name` matches an LLM linear projection targeted for Selective FP8."""
    if "visual." in name or "embed_tokens" in name or "lm_head" in name:
        return False
    if (
        "conv1d" in name
        or "in_proj_ba" in name
        or "in_proj_a" in name
        or "in_proj_b" in name
        or "mtp." in name
    ):
        return False
    return name.endswith(QUANTIZED_LINEAR_SUFFIXES)


def should_quantize_tensor(name: str, ndim: int) -> bool:
    """Return True iff `name` is a 2D LLM projection targeted for per-channel FP8."""
    return ndim == 2 and is_targeted_linear_weight(name)


def build_selective_fp8_quantization_config() -> dict[str, Any]:
    """Return the `compressed-tensors` config block expected by vLLM for Selective FP8."""
    return {
        "config_groups": {
            "group_0": {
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
                "targets": ["Linear"],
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
            }
        },
        "format": "float-quantized",
        "ignore": list(IGNORED_MODULE_PATTERNS),
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }


def quantize_weight_per_channel_fp8(weight: Any) -> tuple[Any, Any]:
    """Quantize a 2D floating-point weight tensor `[out, in]` to per-channel `float8_e4m3fn`."""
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
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    quantized = (wf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale.contiguous()


def _is_within_directory(root_real: str, candidate_path: str) -> bool:
    """Return True iff `candidate_path` resolves inside `root_real` (no symlink escape)."""
    target_real = os.path.realpath(candidate_path)
    try:
        return os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return False


def _load_shard_plan(src_real: str) -> tuple[list[str], dict[str, set[str]] | None]:
    """Return ordered shard paths and optional per-shard expected tensor key sets from index."""
    entries = sorted(os.listdir(src_real))
    actual_shards = {
        name
        for name in entries
        if name.endswith(".safetensors") and os.path.isfile(os.path.join(src_real, name))
    }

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
    shard_paths = []
    for name in sorted(actual_shards):
        shard_path = os.path.join(src_real, name)
        if os.path.islink(shard_path) and not _is_within_directory(src_real, shard_path):
            raise ValueError(f"Shard file escapes source directory: {name!r}")
        shard_paths.append(shard_path)
    return shard_paths, None


def _validate_export_dirs(
    src_dir: str, dst_dir: str
) -> tuple[list[str], dict[str, Any], dict[str, set[str]] | None]:
    """Validate source and destination directories before running heavy tensor conversion."""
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


def export_selective_fp8(src_dir: str, dst_dir: str) -> dict[str, Any]:
    """Convert a merged BF16 checkpoint directory to a Selective FP8 directory atomically."""
    shards, cfg, expected_by_shard = _validate_export_dirs(src_dir, dst_dir)

    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    src_real = os.path.realpath(src_dir)
    dst_abs = os.path.abspath(dst_dir)
    dst_parent = os.path.dirname(dst_abs)
    if dst_parent == dst_abs:
        raise ValueError(f"Refusing to export into filesystem root: {dst_dir!r}")

    out_tensors: dict[str, Any] = {}
    seen_source_keys: set[str] = set()
    quantized_count = 0
    preserved_count = 0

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
                if key in seen_source_keys:
                    raise ValueError(f"Duplicate tensor key across shards: {key!r}")
                seen_source_keys.add(key)

                tensor = sf.get_tensor(key)
                if is_targeted_linear_weight(key):
                    if int(tensor.ndim) != 2:
                        raise ValueError(
                            f"Targeted linear projection {key!r} must be 2D, got {tensor.ndim}D"
                        )
                    q_weight, scale = quantize_weight_per_channel_fp8(tensor)
                    prefix = key[: -len(".weight")]
                    scale_key = f"{prefix}.weight_scale"
                    if key in out_tensors or scale_key in out_tensors:
                        raise ValueError(
                            f"Conflicting tensor or scale key in checkpoint: {scale_key!r}"
                        )
                    out_tensors[key] = q_weight
                    out_tensors[scale_key] = scale
                    quantized_count += 1
                else:
                    if key in out_tensors:
                        raise ValueError(f"Conflicting tensor or scale key in checkpoint: {key!r}")
                    out_tensors[key] = tensor
                    preserved_count += 1

    if quantized_count == 0:
        raise ValueError(
            "No matching LLM linear projections were quantized; verify checkpoint architecture"
        )

    os.makedirs(dst_parent, exist_ok=True)
    stage_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(dst_abs)}.tmp-", dir=dst_parent)
    published = False
    try:
        stage_weights = os.path.join(stage_dir, "model.safetensors")
        save_file(out_tensors, stage_weights, metadata={"format": "pt"})

        out_cfg = dict(cfg)
        out_cfg["quantization_config"] = build_selective_fp8_quantization_config()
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
        "quantized_tensors": quantized_count,
        "preserved_tensors": preserved_count,
        "size_gib": round(size_gib, 2),
        "elapsed_s": round(elapsed_s, 2),
        "output_path": out_weights,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a merged Qwen3.5 / MySky checkpoint to Selective FP8 for single-GPU vLLM."
    )
    parser.add_argument("--src", required=True, help="Source merged BF16 checkpoint directory")
    parser.add_argument("--dst", required=True, help="Destination Selective FP8 directory")
    args = parser.parse_args(argv)
    summary = export_selective_fp8(args.src, args.dst)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

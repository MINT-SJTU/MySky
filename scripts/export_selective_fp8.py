#!/usr/bin/env python3
"""Export a merged Qwen3.5 / MySky VLM checkpoint to Selective FP8 (`compressed-tensors`).

Preserves all precision-sensitive modules in native BF16 to prevent grounding and safety
regressions:
  - Vision encoder & merger (`visual.*`)
  - Token embeddings and LM head (`embed_tokens`, `lm_head`)
  - Gated DeltaNet depthwise convolution and narrow gate projection (`conv1d`, `in_proj_ba`)
  - Optional Multi-Token Prediction speculative head (`mtp.*`)

Quantizes only the large LLM linear projections to symmetric per-output-channel
`float8_e4m3fn` with dynamic per-token FP8 activations (`compressed-tensors` `float-quantized`),
reducing model footprint from ~18.8 GiB (BF16) to ~11.1 GiB so it fits comfortably on a single
24 GB GPU (e.g., RTX 4090 `sm_89` with native FP8 Tensor Core acceleration).

Requires `torch` and `safetensors` (not installed in the lightweight desktop client env).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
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
    "re:.*mtp.*",
)


def should_quantize_tensor(name: str, ndim: int) -> bool:
    """Return True iff `name` is a 2D LLM projection targeted for per-channel FP8."""
    if ndim != 2:
        return False
    if "visual." in name or "embed_tokens" in name or "lm_head" in name:
        return False
    if "conv1d" in name or "in_proj_ba" in name or "mtp." in name:
        return False
    return name.endswith(QUANTIZED_LINEAR_SUFFIXES)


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
    """Quantize a 2D weight tensor `[out, in]` to symmetric per-channel `float8_e4m3fn`."""
    import torch

    wf = weight.float()
    amax = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    quantized = (wf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return quantized.contiguous(), scale.contiguous()


def _validate_export_dirs(src_dir: str, dst_dir: str) -> tuple[list[str], dict[str, Any]]:
    """Validate source and destination directories before running heavy tensor conversion."""
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Source checkpoint directory does not exist: {src_dir!r}")
    if os.path.realpath(src_dir) == os.path.realpath(dst_dir):
        raise ValueError("Source and destination directories must be different")

    config_path = os.path.join(src_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Missing config.json in source checkpoint directory: {src_dir!r}")
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Source config.json must decode to a JSON object")
    if cfg.get("quantization_config"):
        raise ValueError(
            "Source checkpoint already defines quantization_config; export requires a BF16/FP16 checkpoint"
        )

    shards = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir!r}")

    if os.path.isdir(dst_dir):
        existing_weights = glob.glob(os.path.join(dst_dir, "*.safetensors"))
        existing_index = os.path.join(dst_dir, "model.safetensors.index.json")
        if existing_weights or os.path.exists(existing_index):
            raise FileExistsError(
                f"Destination directory {dst_dir!r} already contains safetensors weights or index; "
                "use a clean destination directory"
            )

    return shards, cfg


def export_selective_fp8(src_dir: str, dst_dir: str) -> dict[str, Any]:
    """Convert a merged BF16 checkpoint directory to a Selective FP8 directory."""
    shards, cfg = _validate_export_dirs(src_dir, dst_dir)

    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    os.makedirs(dst_dir, exist_ok=True)

    out_tensors: dict[str, Any] = {}
    quantized_count = 0
    preserved_count = 0

    for shard_path in shards:
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for key in list(sf.keys()):
                tensor = sf.get_tensor(key)
                if should_quantize_tensor(key, int(tensor.ndim)):
                    q_weight, scale = quantize_weight_per_channel_fp8(tensor)
                    prefix = key[: -len(".weight")]
                    out_tensors[key] = q_weight
                    out_tensors[f"{prefix}.weight_scale"] = scale
                    quantized_count += 1
                else:
                    out_tensors[key] = tensor
                    preserved_count += 1

    if quantized_count == 0:
        raise ValueError(
            "No matching LLM linear projections were quantized; verify checkpoint architecture"
        )

    out_weights = os.path.join(dst_dir, "model.safetensors")
    save_file(out_tensors, out_weights, metadata={"format": "pt"})

    cfg["quantization_config"] = build_selective_fp8_quantization_config()
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")

    for fn in sorted(os.listdir(src_dir)):
        if fn.endswith(".safetensors") or fn in {"model.safetensors.index.json", "config.json"}:
            continue
        src_path = os.path.join(src_dir, fn)
        dst_path = os.path.join(dst_dir, fn)
        if not os.path.isfile(src_path):
            continue
        shutil.copy2(src_path, dst_path)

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

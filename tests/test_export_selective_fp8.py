"""Unit tests for `scripts/export_selective_fp8.py` module selection, config, and validation."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from types import ModuleType

import pytest


def _load_exporter_module() -> ModuleType:
    script_path = (
        pathlib.Path(__file__).resolve().parents[1] / "scripts" / "export_selective_fp8.py"
    )
    spec = importlib.util.spec_from_file_location("export_selective_fp8", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selective_fp8_module_selection_and_config() -> None:
    mod = _load_exporter_module()

    # Sensitive vision, embeddings, LM head, GDN small conv/gate, MTP, and 1D/3D tensors stay BF16
    for preserved_name, ndim in (
        ("model.visual.blocks.0.attn.qkv.weight", 2),
        ("model.visual.merger.linear_fc1.weight", 2),
        ("model.language_model.embed_tokens.weight", 2),
        ("lm_head.weight", 2),
        ("model.language_model.layers.0.linear_attn.conv1d.weight", 3),
        ("model.language_model.layers.0.linear_attn.in_proj_ba.weight", 2),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", 2),
        ("model.language_model.layers.0.linear_attn.in_proj_b.weight", 2),
        ("model.language_model.layers.0.input_layernorm.weight", 1),
        ("mtp.layers.0.self_attn.q_proj.weight", 2),
        ("mtp.layers.0.mlp.gate_proj.weight", 2),
    ):
        assert not mod.should_quantize_tensor(preserved_name, ndim), preserved_name

    # Large LLM attention, GDN, and MLP linear projections are targeted for per-channel FP8
    for quantized_name in (
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.k_proj.weight",
        "model.language_model.layers.3.self_attn.v_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
    ):
        assert mod.is_targeted_linear_weight(quantized_name), quantized_name
        assert mod.should_quantize_tensor(quantized_name, 2), quantized_name
        assert not mod.should_quantize_tensor(quantized_name, 1), quantized_name

    cfg = mod.build_selective_fp8_quantization_config()
    assert cfg["quant_method"] == "compressed-tensors"
    assert cfg["format"] == "float-quantized"
    assert cfg["quantization_status"] == "compressed"
    assert cfg["config_groups"]["group_0"]["weights"]["strategy"] == "channel"
    assert cfg["config_groups"]["group_0"]["input_activations"]["strategy"] == "token"
    assert cfg["config_groups"]["group_0"]["input_activations"]["dynamic"] is True
    for pattern in (
        "lm_head",
        "re:.*visual.*",
        "re:.*in_proj_ba.*",
        "re:.*in_proj_a.*",
        "re:.*in_proj_b.*",
        "re:.*conv1d.*",
        "re:.*mtp.*",
    ):
        assert pattern in cfg["ignore"]

    # Whitelist excludes sensitive / unrelated files
    assert "tokenizer.json" in mod.ALLOWED_METADATA_FILES
    assert ".env" not in mod.ALLOWED_METADATA_FILES
    assert "training.log" not in mod.ALLOWED_METADATA_FILES


def test_selective_fp8_directory_and_index_validation_fail_closed(tmp_path: pathlib.Path) -> None:
    mod = _load_exporter_module()
    src = tmp_path / "ckpt[v2]"
    dst = tmp_path / "out[fp8]"

    # Missing source directory
    with pytest.raises(FileNotFoundError, match="does not exist"):
        mod._validate_export_dirs(str(src), str(dst))

    src.mkdir()
    # Same, nested child, ancestor, and symlink destination all rejected
    with pytest.raises(ValueError, match="identical or nested"):
        mod._validate_export_dirs(str(src), str(src))
    with pytest.raises(ValueError, match="identical or nested"):
        mod._validate_export_dirs(str(src), str(src / "sub_out"))
    with pytest.raises(ValueError, match="identical or nested"):
        mod._validate_export_dirs(str(src), str(tmp_path))

    alias_dst = tmp_path / "alias_dst"
    can_symlink = True
    try:
        alias_dst.symlink_to(src, target_is_directory=True)
    except OSError as exc:
        if sys.platform == "win32" and getattr(exc, "winerror", None) == 1314:
            can_symlink = False
        else:
            raise
    if can_symlink:
        with pytest.raises(ValueError, match="symlink"):
            mod._validate_export_dirs(str(src), str(alias_dst))

    # Missing config.json
    with pytest.raises(FileNotFoundError, match=r"config\.json"):
        mod._validate_export_dirs(str(src), str(dst))

    # Empty config.json rejected
    (src / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty JSON object"):
        mod._validate_export_dirs(str(src), str(dst))

    # Empty or populated quantization_config rejected
    for qcfg in ({}, {"quant_method": "fp8"}):
        (src / "config.json").write_text(
            json.dumps({"model_type": "qwen3_5", "quantization_config": qcfg}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="already defines quantization_config"):
            mod._validate_export_dirs(str(src), str(dst))

    # Valid config.json but no .safetensors shards (path has glob brackets!)
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="safetensors"):
        mod._validate_export_dirs(str(src), str(dst))

    # Non-empty destination directory rejected even without .safetensors (protects config/tokenizer)
    (src / "part1.safetensors").write_bytes(b"placeholder")
    dst.mkdir()
    (dst / "config.json").write_text('{"sentinel": 1}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        mod._validate_export_dirs(str(src), str(dst))

    # Missing indexed shard fails closed
    clean_dst = tmp_path / "clean_dst[fp8]"
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.layers.0.mlp.up_proj.weight": "part1.safetensors",
                    "model.language_model.layers.0.mlp.down_proj.weight": "part2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="part2"):
        mod._validate_export_dirs(str(src), str(clean_dst))

    # Unindexed extra shard fails closed
    (src / "part2.safetensors").write_bytes(b"placeholder")
    (src / "extra.safetensors").write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="unindexed"):
        mod._validate_export_dirs(str(src), str(clean_dst))

    # Clean matching index passes validation (even with glob metacharacters in directory names)
    (src / "extra.safetensors").unlink()
    shards, cfg, expected = mod._validate_export_dirs(str(src), str(clean_dst))
    assert len(shards) == 2
    assert cfg["model_type"] == "qwen3_5"
    assert expected is not None
    assert set(expected) == {"part1.safetensors", "part2.safetensors"}

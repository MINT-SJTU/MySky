"""Unit tests for `scripts/export_selective_fp4.py` module routing, config, math, and validation."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys
from types import ModuleType

import pytest


def _load_exporter_module() -> ModuleType:
    script_path = (
        pathlib.Path(__file__).resolve().parents[1] / "scripts" / "export_selective_fp4.py"
    )
    spec = importlib.util.spec_from_file_location("export_selective_fp4", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selective_fp4_module_routing_and_configs() -> None:
    mod = _load_exporter_module()

    # Precision-sensitive modules stay BF16 in both modes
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
        for mode in ("mixed", "nvfp4"):
            assert not mod.should_quantize_tensor(preserved_name, ndim, mode=mode), preserved_name

    # Attention & GDN projections: FP8 in mixed mode, NVFP4 in nvfp4 mode
    attn_gdn_names = (
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.k_proj.weight",
        "model.language_model.layers.3.self_attn.v_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
    )
    for name in attn_gdn_names:
        assert mod.target_scheme_for_weight(name, mode="mixed") == "fp8", name
        assert mod.target_scheme_for_weight(name, mode="nvfp4") == "nvfp4", name
        assert mod.should_quantize_tensor(name, 2, mode="mixed"), name
        assert not mod.should_quantize_tensor(name, 1, mode="mixed"), name

    # MLP projections: NVFP4 in both mixed and nvfp4 modes
    mlp_names = (
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
    )
    for name in mlp_names:
        assert mod.target_scheme_for_weight(name, mode="mixed") == "nvfp4", name
        assert mod.target_scheme_for_weight(name, mode="nvfp4") == "nvfp4", name

    # Fused group IDs match Qwen3.5 vLLM fused projections
    assert (
        mod.fused_group_id("model.language_model.layers.3.self_attn.q_proj.weight")
        == mod.fused_group_id("model.language_model.layers.3.self_attn.k_proj.weight")
        == mod.fused_group_id("model.language_model.layers.3.self_attn.v_proj.weight")
        == "model.language_model.layers.3.self_attn.qkv_proj"
    )
    assert (
        mod.fused_group_id("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
        == mod.fused_group_id("model.language_model.layers.0.linear_attn.in_proj_z.weight")
        == "model.language_model.layers.0.linear_attn.in_proj_qkvz"
    )
    assert (
        mod.fused_group_id("model.language_model.layers.0.mlp.gate_proj.weight")
        == mod.fused_group_id("model.language_model.layers.0.mlp.up_proj.weight")
        == "model.language_model.layers.0.mlp.gate_up_proj"
    )
    assert mod.fused_group_id("model.language_model.layers.0.mlp.down_proj.weight") is None
    assert mod.fused_group_id("model.language_model.layers.3.self_attn.o_proj.weight") is None
    assert mod.fused_group_id("model.language_model.layers.0.linear_attn.out_proj.weight") is None

    # Mixed-precision compressed-tensors config matches both fused and unfused vLLM module names
    mixed_cfg = mod.build_quantization_config(mode="mixed")
    assert mixed_cfg["quant_method"] == "compressed-tensors"
    assert mixed_cfg["format"] == "mixed-precision"
    assert mixed_cfg["quantization_status"] == "compressed"
    mlp_grp = mixed_cfg["config_groups"]["group_nvfp4_mlp"]
    attn_grp = mixed_cfg["config_groups"]["group_fp8_attn"]
    assert mlp_grp["format"] == "nvfp4-pack-quantized"
    assert mlp_grp["input_activations"] is None
    assert mlp_grp["weights"]["group_size"] == 16
    assert mlp_grp["weights"]["strategy"] == "tensor_group"
    assert attn_grp["format"] == "float-quantized"
    assert attn_grp["weights"]["strategy"] == "channel"
    assert attn_grp["input_activations"]["strategy"] == "token"
    assert attn_grp["input_activations"]["dynamic"] is True

    mlp_re = re.compile(mlp_grp["targets"][0].removeprefix("re:"))
    for mod_name in (
        "model.language_model.layers.0.mlp.gate_up_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
    ):
        assert mlp_re.match(mod_name), mod_name
    assert not mlp_re.match("model.language_model.layers.0.self_attn.qkv_proj")

    attn_res = [re.compile(t.removeprefix("re:")) for t in attn_grp["targets"]]
    for mod_name in (
        "model.language_model.layers.3.self_attn.qkv_proj",
        "model.language_model.layers.3.self_attn.o_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkvz",
        "model.language_model.layers.0.linear_attn.out_proj",
    ):
        assert any(p.match(mod_name) for p in attn_res), mod_name
    assert not any(
        p.match("model.language_model.layers.0.linear_attn.in_proj_ba") for p in attn_res
    )

    # Pure NVFP4 config
    nvfp4_cfg = mod.build_quantization_config(mode="nvfp4")
    assert nvfp4_cfg["quant_method"] == "compressed-tensors"
    assert nvfp4_cfg["format"] == "nvfp4-pack-quantized"
    assert nvfp4_cfg["config_groups"]["group_0"]["targets"] == ["Linear"]
    assert nvfp4_cfg["config_groups"]["group_0"]["input_activations"] is None
    for pattern in (
        "lm_head",
        "re:.*visual.*",
        "re:.*in_proj_ba.*",
        "re:.*in_proj_a.*",
        "re:.*in_proj_b.*",
        "re:.*conv1d.*",
        "re:.*mtp.*",
    ):
        assert pattern in mixed_cfg["ignore"]
        assert pattern in nvfp4_cfg["ignore"]

    with pytest.raises(ValueError, match="Unsupported export mode"):
        mod.build_quantization_config(mode="int4")  # type: ignore[arg-type]


def test_selective_fp4_directory_shard_and_continuity_validation_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_exporter_module()
    src = tmp_path / "ckpt[v2.1]"
    dst = tmp_path / "out[fp4]"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        mod._validate_export_dirs(str(src), str(dst), mode="mixed")

    src.mkdir()
    with pytest.raises(ValueError, match="Unsupported export mode"):
        mod._validate_export_dirs(str(src), str(dst), mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="identical or nested"):
        mod._validate_export_dirs(str(src), str(src), mode="mixed")
    with pytest.raises(ValueError, match="identical or nested"):
        mod._validate_export_dirs(str(src), str(src / "sub"), mode="mixed")
    with pytest.raises(ValueError, match="identical or nested"):
        mod._validate_export_dirs(str(src), str(tmp_path), mode="mixed")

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
            mod._validate_export_dirs(str(src), str(alias_dst), mode="mixed")

    (src / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "quantization_config": {"quant_method": "fp8"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="already defines quantization_config"):
        mod._validate_export_dirs(str(src), str(dst), mode="mixed")

    (src / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")

    # Dangling symlink shard fails closed instead of being silently ignored
    if can_symlink:
        dangling = src / "model-00001-of-00002.safetensors"
        dangling.symlink_to(src / "missing_target.safetensors")
        with pytest.raises(ValueError, match=r"broken symlink|not a regular file"):
            mod._validate_export_dirs(str(src), str(dst), mode="mixed")
        dangling.unlink()

    # Incomplete unindexed shard series fails closed
    (src / "model-00001-of-00002.safetensors").write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError, match=r"missing shard\(s\) \[2\]"):
        mod._validate_export_dirs(str(src), str(dst), mode="mixed")

    # Complete unindexed shard series passes
    (src / "model-00002-of-00002.safetensors").write_bytes(b"placeholder")
    shards, cfg, expected = mod._validate_export_dirs(str(src), str(dst), mode="mixed")
    assert len(shards) == 2
    assert cfg["model_type"] == "qwen3_5"
    assert expected is None

    # Non-empty destination directory rejected
    dst.mkdir()
    (dst / "sentinel.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        mod._validate_export_dirs(str(src), str(dst), mode="mixed")


def test_selective_fp4_end_to_end_export_and_dequant_accuracy(tmp_path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    mod = _load_exporter_module()
    torch.manual_seed(42)

    # Deliberately give fused siblings very different magnitudes (3.5x ratio) to prove shared
    # global scale alignment works cleanly without mis-scaling.
    src = tmp_path / "src_bf16"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "hidden_size": 32}),
        encoding="utf-8",
    )
    (src / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (src / ".env").write_text("SECRET=should_not_copy\n", encoding="utf-8")

    shard1_tensors = {
        "model.visual.blocks.0.attn.qkv.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "model.language_model.embed_tokens.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.conv1d.weight": torch.randn(
            16, 1, 4, dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.linear_attn.in_proj_ba.weight": torch.randn(
            8, 32, dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (
            torch.randn(32, 32, dtype=torch.bfloat16) * 0.2
        ),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": (
            torch.randn(32, 32, dtype=torch.bfloat16) * 0.7
        ),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(
            32, 32, dtype=torch.bfloat16
        ),
    }
    shard2_tensors = {
        "model.language_model.layers.3.self_attn.q_proj.weight": (
            torch.randn(32, 32, dtype=torch.bfloat16) * 0.15
        ),
        "model.language_model.layers.3.self_attn.k_proj.weight": (
            torch.randn(16, 32, dtype=torch.bfloat16) * 0.55
        ),
        "model.language_model.layers.3.self_attn.v_proj.weight": (
            torch.randn(16, 32, dtype=torch.bfloat16) * 0.25
        ),
        "model.language_model.layers.3.self_attn.o_proj.weight": torch.randn(
            32, 32, dtype=torch.bfloat16
        ),
        "model.language_model.layers.0.mlp.gate_proj.weight": (
            torch.randn(64, 32, dtype=torch.bfloat16) * 0.2
        ),
        "model.language_model.layers.0.mlp.up_proj.weight": (
            torch.randn(64, 32, dtype=torch.bfloat16) * 0.75
        ),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(
            32, 64, dtype=torch.bfloat16
        ),
    }
    safetensors_torch.save_file(shard1_tensors, str(src / "model-00001-of-00002.safetensors"))
    safetensors_torch.save_file(shard2_tensors, str(src / "model-00002-of-00002.safetensors"))
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1_tensors} | {
        k: "model-00002-of-00002.safetensors" for k in shard2_tensors
    }
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    # 1. Mixed mode: 3 MLP -> NVFP4, 7 Attn/GDN -> FP8, 5 sensitive -> BF16
    dst_mixed = tmp_path / "dst_mixed"
    summary_mixed = mod.export_selective_fp4(str(src), str(dst_mixed), mode="mixed")
    assert summary_mixed["mode"] == "mixed"
    assert summary_mixed["nvfp4_tensors"] == 3
    assert summary_mixed["fp8_tensors"] == 7
    assert summary_mixed["fused_nvfp4_groups"] == 1
    assert summary_mixed["preserved_tensors"] == 5
    assert (dst_mixed / "tokenizer.json").is_file()
    assert not (dst_mixed / ".env").exists()

    out_cfg = json.loads((dst_mixed / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["quantization_config"]["format"] == "mixed-precision"

    with safetensors.safe_open(
        str(dst_mixed / "model.safetensors"), framework="pt", device="cpu"
    ) as sf:
        keys = set(sf.keys())
        # Sensitive tensors preserved in BF16
        for k in (
            "model.visual.blocks.0.attn.qkv.weight",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.0.linear_attn.in_proj_ba.weight",
        ):
            assert sf.get_tensor(k).dtype == torch.bfloat16, k

        # Attention/GDN quantized to FP8 with weight_scale
        q_w = sf.get_tensor("model.language_model.layers.3.self_attn.q_proj.weight")
        q_s = sf.get_tensor("model.language_model.layers.3.self_attn.q_proj.weight_scale")
        assert q_w.dtype == torch.float8_e4m3fn
        assert q_s.dtype == torch.float32
        assert tuple(q_s.shape) == (32, 1)

        # MLP fused gate_proj + up_proj share bit-identical weight_global_scale
        g_gs = sf.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight_global_scale")
        u_gs = sf.get_tensor("model.language_model.layers.0.mlp.up_proj.weight_global_scale")
        assert torch.equal(g_gs, u_gs)
        assert "model.language_model.layers.0.mlp.gate_proj.weight" not in keys

        # Numerical dequant check: high cosine similarity and preserved norm
        for name, ref in (
            (
                "model.language_model.layers.0.mlp.gate_proj",
                shard2_tensors["model.language_model.layers.0.mlp.gate_proj.weight"],
            ),
            (
                "model.language_model.layers.0.mlp.up_proj",
                shard2_tensors["model.language_model.layers.0.mlp.up_proj.weight"],
            ),
            (
                "model.language_model.layers.0.mlp.down_proj",
                shard2_tensors["model.language_model.layers.0.mlp.down_proj.weight"],
            ),
        ):
            dq = mod.dequantize_weight_nvfp4(
                sf.get_tensor(f"{name}.weight_packed"),
                sf.get_tensor(f"{name}.weight_scale"),
                sf.get_tensor(f"{name}.weight_global_scale"),
            )
            ref_f = ref.float()
            cos = float(torch.nn.functional.cosine_similarity(dq.flatten(), ref_f.flatten(), dim=0))
            norm_ratio = float(dq.norm() / ref_f.norm())
            assert cos > 0.99, (name, cos)
            assert 0.96 <= norm_ratio <= 1.04, (name, norm_ratio)

    # 2. Pure NVFP4 mode: all 10 LLM projections -> NVFP4, all 3 fused groups aligned
    dst_nvfp4 = tmp_path / "dst_nvfp4"
    summary_nvfp4 = mod.export_selective_fp4(str(src), str(dst_nvfp4), mode="nvfp4")
    assert summary_nvfp4["mode"] == "nvfp4"
    assert summary_nvfp4["nvfp4_tensors"] == 10
    assert summary_nvfp4["fp8_tensors"] == 0
    assert summary_nvfp4["fused_nvfp4_groups"] == 3
    assert summary_nvfp4["preserved_tensors"] == 5

    with safetensors.safe_open(
        str(dst_nvfp4 / "model.safetensors"), framework="pt", device="cpu"
    ) as sf:
        # Q/K/V fused global scales are bit-identical
        gs_q = sf.get_tensor("model.language_model.layers.3.self_attn.q_proj.weight_global_scale")
        gs_k = sf.get_tensor("model.language_model.layers.3.self_attn.k_proj.weight_global_scale")
        gs_v = sf.get_tensor("model.language_model.layers.3.self_attn.v_proj.weight_global_scale")
        assert torch.equal(gs_q, gs_k) and torch.equal(gs_k, gs_v)
        # GDN in_proj_qkv + in_proj_z fused global scales are bit-identical
        gs_qkv = sf.get_tensor(
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_global_scale"
        )
        gs_z = sf.get_tensor(
            "model.language_model.layers.0.linear_attn.in_proj_z.weight_global_scale"
        )
        assert torch.equal(gs_qkv, gs_z)

    # 3. Fail-closed checks: in_features % 16 != 0 and NaN values leave zero residue
    bad_w = torch.randn(16, 24, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="divisible by 16"):
        mod.quantize_weight_nvfp4(bad_w)

    nan_w = torch.randn(16, 32, dtype=torch.bfloat16)
    nan_w[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        mod.quantize_weight_nvfp4(nan_w)

    # Zero tensor quantizes cleanly without NaN/Inf
    zero_w = torch.zeros(16, 32, dtype=torch.bfloat16)
    zp, zs, zgs = mod.quantize_weight_nvfp4(zero_w)
    zdq = mod.dequantize_weight_nvfp4(zp, zs, zgs)
    assert bool(torch.isfinite(zdq).all())
    assert float(zdq.abs().max()) == 0.0

    # Ties-to-even rounding check across all FP4 E2M1 midpoints (with exact unit block scale)
    # Using amax=6.0 so block_scale_fp8=448.0 and dequant_block_scale=1.0 exactly.
    row = torch.tensor(
        [
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
            -6.0,
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    expected_even = torch.tensor(
        [
            0.0,
            1.0,
            1.0,
            2.0,
            2.0,
            4.0,
            4.0,
            6.0,
            0.0,
            -1.0,
            -1.0,
            -2.0,
            -2.0,
            -4.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
    ).unsqueeze(0)
    tp, ts, tgs = mod.quantize_weight_nvfp4(row)
    tdq = mod.dequantize_weight_nvfp4(tp, ts, tgs)
    assert torch.allclose(tdq, expected_even, atol=1e-6)

    # Atomic fail-closed check: mixed mode without attn/GDN raises and leaves no dst or temp dir
    mlp_only_src = tmp_path / "mlp_only_src"
    mlp_only_src.mkdir()
    (mlp_only_src / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5"}), encoding="utf-8"
    )
    safetensors_torch.save_file(
        {"model.language_model.layers.0.mlp.down_proj.weight": torch.randn(16, 32)},
        str(mlp_only_src / "model.safetensors"),
    )
    bad_dst = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="no attention/GDN projections"):
        mod.export_selective_fp4(str(mlp_only_src), str(bad_dst), mode="mixed")
    assert not bad_dst.exists()
    assert not any(p.name.startswith(".should_not_exist.tmp-") for p in tmp_path.iterdir())

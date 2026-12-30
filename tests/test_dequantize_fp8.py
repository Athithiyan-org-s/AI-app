"""Unit tests for FP8-to-BF16 dequantization utility."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from mergekit_lab.dequantize_fp8 import dequantize_fp8_safetensors


def test_dequantize_fp8_safetensors_strips_scale_and_produces_finite_bf16(tmp_path: Path):
    in_dir = tmp_path / "fp8_in"
    out_dir = tmp_path / "bf16_out"
    in_dir.mkdir()

    cfg = {
        "architectures": ["Mistral3ForConditionalGeneration"],
        "torch_dtype": "float8_e4m3fn",
        "quantization_config": {"quant_method": "fp8"},
    }
    (in_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    raw_w = torch.tensor([[2.0, -4.0], [1.5, 3.0]], dtype=torch.float32).to(torch.float8_e4m3fn)
    scale_inv = torch.tensor([[0.5], [2.0]], dtype=torch.float32)
    norm_w = torch.tensor([1.0, 1.0], dtype=torch.bfloat16)

    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": raw_w,
            "model.layers.0.self_attn.q_proj.weight_scale_inv": scale_inv,
            "model.norm.weight": norm_w,
        },
        str(in_dir / "model.safetensors"),
    )

    stats = dequantize_fp8_safetensors(in_dir, out_dir)
    assert stats["dequantized_tensors"] == 1
    assert stats["total_tensors"] == 2

    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in out_cfg
    assert out_cfg["torch_dtype"] == "bfloat16"

    out_tensors = load_file(str(out_dir / "model.safetensors"), device="cpu")
    assert "model.layers.0.self_attn.q_proj.weight_scale_inv" not in out_tensors
    q_proj = out_tensors["model.layers.0.self_attn.q_proj.weight"]
    assert q_proj.dtype == torch.bfloat16
    assert torch.isfinite(q_proj).all()

    expected = raw_w.to(torch.bfloat16) * scale_inv.to(torch.bfloat16)
    assert torch.allclose(q_proj, expected)
    assert out_tensors["model.norm.weight"].dtype == torch.bfloat16

"""FP8-to-BF16 dequantization utility for Ministral-3-3B-Instruct-2512 prior to MergeKit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def dequantize_fp8_safetensors(input_dir: Path, output_dir: Path) -> dict:
    """Convert FP8 Safetensors weights + scaling tensors into clean BF16 Safetensors."""
    import torch
    from safetensors.torch import load_file, save_file

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = input_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "bfloat16"
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    in_st = input_dir / "model.safetensors"
    tensors = load_file(str(in_st), device="cpu")
    out_tensors = {}
    dequantized_count = 0

    for k, v in tensors.items():
        if k.endswith("_scale_inv") or k.endswith("_scale"):
            continue
        scale_key = f"{k}_scale_inv"
        if scale_key not in tensors:
            scale_key = f"{k}_scale"
        if v.dtype == torch.float8_e4m3fn or scale_key in tensors:
            t_bf16 = v.to(torch.bfloat16)
            if scale_key in tensors:
                scale = tensors[scale_key].to(torch.bfloat16)
                t_bf16 = t_bf16 * scale
            out_tensors[k] = t_bf16
            dequantized_count += 1
        else:
            out_tensors[k] = v.to(torch.bfloat16) if v.is_floating_point() else v

    save_file(out_tensors, str(output_dir / "model.safetensors"))
    return {"dequantized_tensors": dequantized_count, "total_tensors": len(out_tensors), "output_dir": str(output_dir)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    print(json.dumps(dequantize_fp8_safetensors(Path(args.input), Path(args.output)), indent=2))

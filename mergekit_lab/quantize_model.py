"""Quantize a BF16/F16 GGUF model to Q4_K_M using llama-quantize.exe."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def quantize(input_gguf: Path, output_gguf: Path, quant_type: str = "Q4_K_M") -> None:
    exe = Path(r"E:\ThinkFrame-AI\Binaries\llama-cpp\llama-quantize.exe")
    if not exe.exists():
        raise FileNotFoundError(f"llama-quantize.exe not found at {exe}")
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(exe), str(input_gguf), str(output_gguf), quant_type], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=r"E:\ThinkFrame-AI\HuggingFace\quantized\TFM-3B-Q4_K_M.gguf")
    ap.add_argument("--type", default="Q4_K_M")
    args = ap.parse_args()
    quantize(Path(args.input), Path(args.output), args.type)

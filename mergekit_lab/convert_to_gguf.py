"""Convert a Hugging Face Safetensors model directory to FP16/BF16 GGUF."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def convert(model_dir: Path, out_gguf: Path, converter_script: Path, outtype: str = "bf16") -> None:
    if not converter_script.exists():
        raise FileNotFoundError(f"llama.cpp convert_hf_to_gguf.py not found at {converter_script}")
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(converter_script), str(model_dir), "--outfile", str(out_gguf), "--outtype", outtype],
        check=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--converter", default=r"E:\ThinkFrame-AI\Binaries\llama-cpp\convert_hf_to_gguf.py")
    ap.add_argument("--outtype", default="bf16")
    args = ap.parse_args()
    convert(Path(args.model_dir), Path(args.out), Path(args.converter), args.outtype)

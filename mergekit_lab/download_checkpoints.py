"""Download original Safetensors checkpoints for MergeKit experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def download_checkpoints(base_dir: Path) -> None:
    for name, repo in [
        ("ministral-instruct-fp16", "mistralai/Ministral-3-3B-Instruct-2512"),
        ("ministral-reasoning-fp16", "mistralai/Ministral-3-3B-Reasoning-2512"),
    ]:
        dest = base_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo} -> {dest}")
        snapshot_download(repo_id=repo, local_dir=str(dest), resume_download=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:\ThinkFrame-AI\HuggingFace\cache\checkpoints")
    args = ap.parse_args()
    download_checkpoints(Path(args.out))

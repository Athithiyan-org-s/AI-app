"""MergeKit runner for ThinkFrame TFM-3B (Experiments A-D + SLERP)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = {
    "A": (0.80, 0.20, "linear"),
    "B": (0.70, 0.30, "linear"),
    "C": (0.60, 0.40, "linear"),
    "D": (0.50, 0.50, "linear"),
    "SLERP": (0.75, 0.25, "slerp"),
}


def write_merge_yaml(out_yaml: Path, w_instruct: float, w_reason: float, method: str) -> None:
    if method == "slerp":
        content = f"""slices:
  - sources:
      - model: mistralai/Ministral-3-3B-Instruct-2512
        layer_range: [0, 26]
      - model: mistralai/Ministral-3-3B-Reasoning-2512
        layer_range: [0, 26]
merge_method: slerp
base_model: mistralai/Ministral-3-3B-Instruct-2512
parameters:
  t: {round(w_reason, 2)}
dtype: bfloat16
"""
    else:
        content = f"""models:
  - model: mistralai/Ministral-3-3B-Instruct-2512
    parameters:
      weight: {w_instruct:.2f}
  - model: mistralai/Ministral-3-3B-Reasoning-2512
    parameters:
      weight: {w_reason:.2f}
merge_method: linear
dtype: bfloat16
"""
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(content, encoding="utf-8")


def run_merge(experiment: str, out_root: Path, dry_run: bool = False) -> Path:
    exp = experiment.upper()
    if exp not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {experiment}. Choose from {list(EXPERIMENTS)}")
    w_i, w_r, method = EXPERIMENTS[exp]
    yaml_path = out_root / f"tfm3b_exp_{exp}.yml"
    model_out = out_root / f"TFM-3B-Exp-{exp}"
    write_merge_yaml(yaml_path, w_i, w_r, method)
    print(f"Generated MergeKit config: {yaml_path}")
    if dry_run:
        return model_out

    cmd = ["mergekit-yaml", str(yaml_path), str(model_out), "--allow-crimes", "--lazy-unpickle"]
    subprocess.run(cmd, check=True)
    return model_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="A", choices=list(EXPERIMENTS.keys()))
    ap.add_argument("--out", default=r"E:\ThinkFrame-AI\HuggingFace\merged")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    run_merge(args.experiment, Path(args.out), dry_run=args.dry_run)

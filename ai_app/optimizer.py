"""Hybrid CPU/GPU optimization and performance profiling for llama.cpp."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import AppConfig, CONFIG, detect_hardware


class HybridOptimizer:
    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        self.profile_path = self.config.hf_root / "configurations" / "performance_profile.json"

    def load_profile(self) -> dict[str, Any] | None:
        if self.profile_path.exists():
            try:
                return json.loads(self.profile_path.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def save_profile(self, profile: dict[str, Any]) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        self.profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    def recommend_defaults(self, model_size_mb: int = 2200) -> dict[str, Any]:
        """Compute optimal hardware parameters for RTX 3050 4GB + Ryzen 7 with q8_0 KV cache."""
        hw = detect_hardware()
        threads = max(4, min(hw.physical_cores or 8, 12))
        has_gpu = "nvidia" in hw.gpu_name.lower() or hw.gpu_vram_total_mb >= 2048
        if has_gpu:
            # With flash attention + q8_0 KV cache, 2.15GB Q4_K_M + 8192 ctx fits comfortably under 3.1GB VRAM
            ngl = 99 if model_size_mb <= max(2400, hw.gpu_vram_total_mb - 900) else 20
            free_mb = max(0, hw.gpu_vram_free_mb or 0)
            if free_mb < model_size_mb + 450:
                ngl = min(ngl, max(0, int(20 * (free_mb - 450) / max(1, model_size_mb))))
            ctx = 8192 if (hw.gpu_vram_total_mb >= 3800 and free_mb >= 2400) else 4096
            return {
                "n_gpu_layers": ngl,
                "threads": threads,
                "ctx_size": ctx,
                "batch_size": 512,
                "flash_attn": True,
                "kv_type": "q8_0",
                "hardware": hw.to_dict(),
            }
        return {
            "n_gpu_layers": 0,
            "threads": threads,
            "ctx_size": 4096,
            "batch_size": 256,
            "flash_attn": False,
            "kv_type": "f16",
            "hardware": hw.to_dict(),
        }

    def benchmark_layer_splits(
        self,
        model_path: Path,
        total_layers: int = 26,
        splits: list[float] | None = None,
    ) -> dict[str, Any]:
        """Benchmark 100%, 90%, 80%, 70%, 60%, 50%, and 0% GPU layer distributions via llama-bench."""
        bench_exe = self.config.bin_root / "llama-cpp" / "llama-bench.exe"
        if not bench_exe.exists() or not model_path.exists():
            rec = self.recommend_defaults()
            rec["benchmarked"] = False
            rec["reason"] = "llama-bench.exe or model file missing"
            return rec

        splits = splits or [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0]
        hw = detect_hardware()
        threads = max(4, min(hw.physical_cores or 8, 12))
        results: list[dict[str, Any]] = []

        for frac in splits:
            ngl = 99 if frac >= 1.0 else int(round(total_layers * frac))
            cmd = [
                str(bench_exe),
                "-m", str(model_path),
                "-ngl", str(ngl),
                "-t", str(threads),
                "-p", "128",
                "-n", "64",
                "-r", "1",
                "-o", "json",
            ]
            t0 = time.perf_counter()
            try:
                out = subprocess.check_output(cmd, text=True, timeout=120, stderr=subprocess.STDOUT)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                parsed = json.loads(out)
                pp_tps = 0.0
                tg_tps = 0.0
                for row in parsed:
                    if row.get("n_prompt", 0) > 0:
                        pp_tps = float(row.get("avg_ts", 0.0))
                    if row.get("n_gen", 0) > 0:
                        tg_tps = float(row.get("avg_ts", 0.0))
                results.append({
                    "gpu_fraction": frac,
                    "n_gpu_layers": ngl,
                    "prompt_tps": round(pp_tps, 2),
                    "gen_tps": round(tg_tps, 2),
                    "elapsed_ms": elapsed_ms,
                    "status": "ok",
                })
            except Exception as exc:
                results.append({
                    "gpu_fraction": frac,
                    "n_gpu_layers": ngl,
                    "prompt_tps": 0.0,
                    "gen_tps": 0.0,
                    "status": "error",
                    "error": str(exc)[:200],
                })

        valid = [r for r in results if r["status"] == "ok" and r["gen_tps"] > 0]
        best = max(valid, key=lambda r: r["gen_tps"]) if valid else None
        profile = {
            "benchmarked": True,
            "model": model_path.name,
            "threads": threads,
            "ctx_size": 4096,
            "batch_size": 512,
            "flash_attn": True,
            "n_gpu_layers": best["n_gpu_layers"] if best else 99,
            "best_gen_tps": best["gen_tps"] if best else 0.0,
            "best_prompt_tps": best["prompt_tps"] if best else 0.0,
            "splits": results,
            "hardware": hw.to_dict(),
        }
        self.save_profile(profile)
        return profile

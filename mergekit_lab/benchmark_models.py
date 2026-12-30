"""Reproducible benchmark suite for ThinkFrame AI models & hybrid CPU/GPU configs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx


BENCHMARK_PROMPTS = [
    ("coding", "Write a Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters."),
    ("debugging", "Find the bug in: `def avg(nums): return sum(nums) / len(nums)` when `nums` is empty, and fix it."),
    ("math", "Solve for x: 3x + 7 = 22. Reply with the final value."),
    ("reasoning", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain briefly."),
    ("tool_calling", "Output a JSON object with keys `action` and `target` to run pytest on `tests/test_api.py`."),
    ("general", "Explain artificial intelligence in two clear sentences."),
]


def run_benchmark(llama_url: str = "http://127.0.0.1:8081", out_file: Path | None = None) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=60.0) as client:
        for cat, prompt in BENCHMARK_PROMPTS:
            t0 = time.perf_counter()
            r = client.post(
                f"{llama_url}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 160,
                    "temperature": 0.2,
                    "stream": False,
                },
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            data = r.json()
            timings = data.get("timings", {})
            results.append({
                "category": cat,
                "status": r.status_code,
                "elapsed_ms": elapsed_ms,
                "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 2),
                "gen_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
                "tokens": timings.get("predicted_n", 0),
            })

    avg_gen_tps = round(sum(r["gen_tps"] for r in results) / max(1, len(results)), 2)
    report = {"llama_url": llama_url, "avg_gen_tps": avg_gen_tps, "cases": results}
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--out", default=r"E:\ThinkFrame-AI\HuggingFace\benchmarks\latest_benchmark.json")
    args = ap.parse_args()
    print(json.dumps(run_benchmark(args.url, Path(args.out)), indent=2))

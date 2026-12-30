# ThinkFrame AI V3 — Failure Analysis & Recovery Report

## 1. Previous Benchmark Failure Root Cause
- `benchmarks` existed on disk as a **0-byte file** rather than a directory, causing file creation under `benchmarks/test_cases.json` to fail (`"It seems there was an issue with the previous file creation attempt."`).

## 2. Stage 1 Baseline Findings (`69.39 / 100`, Autonomous `80.0 / 100`)
- **Cross-conversation memory (`TF-22`):** `documents.py` `search_memories` used implicit FTS5 `AND`, returning 0 rows when natural-language questions contained words absent from the stored memory.
- **Strict JSON (`TF-26`):** Model wrapped JSON in markdown fences during streaming.
- **Autonomous `A02`/`A03`:** `python -I` excludes `cwd` from `sys.path`, causing local module imports in disposable workspace tests to fail.
- **3B Q4_K_M Reasoning Limits:** `TF-06` (incomplete Python cut-off), `TF-14`, `TF-24`, and `TF-27` (exact 5-word count) show remaining base-model instruction-following limits without QLoRA fine-tuning.

## 3. Stage 4 Optimized Results (`71.25 / 100`, Autonomous `100.0 / 100`)
- Fixed FTS5 OR-fallback in `ai_app/documents.py`, reasoning routing in `ai_app/router.py`, strict-JSON fence stripping in `ai_app/api.py`, and isolated test `sys.path` in `benchmarks/run_tf_bench.py`.
- Autonomous capability improved from **80.0 / 100** to **100.0 / 100**; TF-BENCH-1.0 improved from **69.39** to **71.25 / 100**.

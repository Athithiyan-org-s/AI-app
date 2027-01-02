"""Deterministic evaluation runner for ThinkFrame AI against live API or regression subsets."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

from ai_app.math_engine import response_contains_math_result

DEFAULT_EVAL = ROOT / "data" / "eval" / "eval_500.jsonl"
_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


if __package__:
    from .scoped_http import authorize_evaluation
else:
    from scoped_http import authorize_evaluation


def _post_json(base_url: str, path: str, payload: dict[str, Any]) -> str:
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    authorize_evaluation(req)
    with urllib.request.urlopen(req, timeout=90) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _is_clarification(text: str) -> bool:
    t = text.strip()
    return "?" in t and len(t) < 420 and "```" not in t


def _run_python_sandbox(code: str, unit_test: str) -> bool:
    """Execute generated Python + unit test in an isolated subprocess with no env secrets."""
    script = f"{code}\n\n{unit_test}\nprint('PASS')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=5,
            env={"PATH": ""},
        )
        return proc.returncode == 0 and "PASS" in proc.stdout
    except Exception:
        return False


def score_response(scenario: dict[str, Any], reply: str) -> dict[str, Any]:
    chk = scenario.get("check", {})
    cat = scenario.get("category", "")
    res: dict[str, Any] = {"category": cat, "passed": True, "complete": True}

    stripped = reply.strip()
    if not stripped or stripped.count("```") % 2 == 1 or re.search(r"\n#{1,6}\s+[^\n]+\s*$", stripped):
        res["complete"] = False
        res["passed"] = False

    if "expect_clarification" in chk:
        got = _is_clarification(stripped)
        res["clarification_asked"] = got
        if got != chk["expect_clarification"]:
            res["passed"] = False

    if chk.get("keyword"):
        if chk["keyword"].lower() not in stripped.lower():
            res["passed"] = False

    if chk.get("any_keyword"):
        low = stripped.lower()
        if not any(k in low for k in chk["any_keyword"]):
            res["passed"] = False

    if chk.get("exact_number") is not None:
        res["math_ok"] = response_contains_math_result(stripped, str(chk["exact_number"]))
        if not res["math_ok"]:
            res["passed"] = False

    if chk.get("exact_words"):
        wc = len(re.findall(r"\b\w+\b", stripped))
        res["word_count"] = wc
        if wc != chk["exact_words"]:
            res["passed"] = False

    if chk.get("max_chars"):
        if len(stripped) > chk["max_chars"]:
            res["passed"] = False

    if chk.get("expect_json"):
        try:
            json.loads(stripped)
            res["json_ok"] = True
        except json.JSONDecodeError:
            res["json_ok"] = False
            res["passed"] = False

    if chk.get("expect_python"):
        blocks = _PY_BLOCK_RE.findall(stripped)
        code = blocks[0] if blocks else stripped
        try:
            ast.parse(code)
            res["syntax_ok"] = True
        except SyntaxError:
            res["syntax_ok"] = False
            res["passed"] = False
        if res["syntax_ok"] and chk.get("unit_test"):
            res["unit_test_ok"] = _run_python_sandbox(code, chk["unit_test"])
            if not res["unit_test_ok"]:
                res["passed"] = False

    return res


def run_eval(base_url: str, eval_path: Path, limit_per_cat: int = 0) -> dict[str, Any]:
    dataset = eval_path.read_bytes()
    rows = [json.loads(ln) for ln in dataset.decode("utf-8-sig").splitlines() if ln.strip()]
    if limit_per_cat > 0:
        counts: dict[str, int] = defaultdict(int)
        filtered = []
        for r in rows:
            if counts[r["category"]] < limit_per_cat:
                filtered.append(r)
                counts[r["category"]] += 1
        rows = filtered

    per_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    latencies: list[float] = []
    ttfts: list[float] = []
    tps_list: list[float] = []

    for r in rows:
        chat = json.loads(_post_json(base_url, "/api/chats", {"title": f"eval-{r['id']}", "classification": "evaluation"}))
        cid = chat["id"]
        for h in r.get("history", []):
            if h["role"] == "user":
                _post_json(base_url, "/api/chat", {"chat_id": cid, "message": h["content"], "include_internal": True, "use_memory": False})

        t0 = time.perf_counter()
        raw = _post_json(base_url, "/api/chat", {"chat_id": cid, "message": r["prompt"], "include_internal": True, "use_memory": False})
        lat_ms = (time.perf_counter() - t0) * 1000
        latencies.append(lat_ms)

        parts: list[str] = []
        stats: dict[str, Any] = {}
        terminal = None
        for ln in raw.splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "reset":
                parts.clear()
            elif ev.get("type") in ("done", "cancelled", "error"):
                terminal = ev["type"]
                stats.update(ev.get("stats") or {})
            elif ev.get("type") == "delta":
                parts.append(ev.get("text", ""))
            elif ev.get("type") == "stats":
                stats = ev.get("stats", {})

        if stats.get("ttft_ms"):
            ttfts.append(float(stats["ttft_ms"]))
        if stats.get("gen_tps"):
            tps_list.append(float(stats["gen_tps"]))

        sc = score_response(r, "".join(parts))
        sc["id"] = r["id"]
        sc["chat_id"] = cid
        sc["terminal"] = terminal
        sc["finish_reason"] = stats.get("finish_reason")
        if terminal != "done" or stats.get("finish_reason") == "length":
            sc["passed"] = sc["complete"] = False
        sc["failure"] = ("stream" if terminal != "done" else "incomplete" if not sc["complete"]
                         else "constraint" if not sc["passed"] else None)
        sc["latency_ms"] = round(lat_ms, 1)
        per_cat[r["category"]].append(sc)

    summary_cats = {}
    total_pass = 0
    total_complete = 0
    for cat, items in sorted(per_cat.items()):
        p = sum(1 for x in items if x["passed"])
        c = sum(1 for x in items if x["complete"])
        total_pass += p
        total_complete += c
        summary_cats[cat] = {
            "count": len(items),
            "pass_rate": round(p / len(items) * 100, 1),
            "completeness_rate": round(c / len(items) * 100, 1),
        }

    total = len(rows)
    return {
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "sample_limit": limit_per_cat,
        "review": [item for group in per_cat.values() for item in group if not item["passed"]],
        "total_scenarios": total,
        "overall_pass_rate": round(total_pass / total * 100, 1) if total else 0.0,
        "overall_completeness_rate": round(total_complete / total * 100, 1) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
        "avg_gen_tps": round(sum(tps_list) / len(tps_list), 2) if tps_list else 0.0,
        "categories": summary_cats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--eval-file", default=str(DEFAULT_EVAL))
    parser.add_argument("--limit-per-cat", type=int, default=0, help="Stratified sample per category (0 = all)")
    parser.add_argument("--out", default="")
    parser.add_argument("--baseline", type=Path, help="Prior JSON report on the same sample")
    parser.add_argument("--configuration", help="Owner-supplied model and prompt configuration label")
    args = parser.parse_args()

    rep = run_eval(args.url, Path(args.eval_file), limit_per_cat=args.limit_per_cat)
    rep["configuration"] = args.configuration
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if any(rep[key] != baseline.get(key) for key in ("dataset_sha256", "sample_limit", "total_scenarios")):
            parser.error("Baseline and candidate must use identical datasets and sampling limits")
        rep["baseline_configuration"] = baseline.get("configuration")
        rep["change"] = {key: round(rep[key] - baseline[key], 3) for key in
                         ("overall_pass_rate", "overall_completeness_rate", "avg_latency_ms", "avg_ttft_ms", "avg_gen_tps")}
    print(json.dumps(rep, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

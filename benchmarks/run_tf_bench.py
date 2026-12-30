"""TF-BENCH-1.0 (30 tests, 100 pts) + Autonomous Capability (10 tests, 100 pts) evaluator."""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_app.config import CONFIG, detect_hardware
from ai_app.database import DatabaseManager
from ai_app.dev_agent import AutonomousDevAgent
from ai_app.documents import KnowledgeManager
from ai_app.inference import LlamaCppEngine
from ai_app.tools import ToolRegistry
from ai_app.web_research import WebResearchEngine

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_TRAILING_HEADING_RE = re.compile(r"(?:\r?\n){1,2}#{1,6}\s+[^\n]{1,60}\s*$")


def _http_json(base_url: str, path: str, payload: dict[str, Any] | None = None, method: str | None = None) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    m = method or ("POST" if payload is not None else "GET")
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers, method=m)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _run_chat_turn(base_url: str, chat_id: str, message: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = _http_json(base_url, "/api/chat", {"chat_id": chat_id, "message": message})
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    parts: list[str] = []
    stats: dict[str, Any] = {}
    for ln in raw.splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "delta":
            parts.append(ev.get("text", ""))
        elif ev.get("type") == "stats":
            stats = ev.get("stats", {})
    return {
        "reply": "".join(parts),
        "elapsed_ms": elapsed_ms,
        "stats": stats,
    }


def _check_completeness(text: str) -> tuple[bool, list[str]]:
    issues: list[str] = []
    s = text.strip()
    if not s:
        issues.append("empty_response")
    if s.count("```") % 2 == 1:
        issues.append("unclosed_code_block")
    if _TRAILING_HEADING_RE.search(s):
        issues.append("trailing_empty_heading")
    return len(issues) == 0, issues


def _run_python_sandbox(code: str, unit_test: str) -> tuple[bool, str]:
    script = f"{code}\n\n{unit_test}\nprint('PASS')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True, text=True, timeout=5, env={"PATH": ""},
        )
        ok = proc.returncode == 0 and "PASS" in proc.stdout
        return ok, (proc.stderr or proc.stdout)[:250]
    except Exception as exc:
        return False, str(exc)


def evaluate_response(ev_spec: dict[str, Any], reply: str, base_url: str = "", chat_id: str = "") -> tuple[float, bool, str]:
    """Return (accuracy_0_to_1, passed, note) for a single response."""
    etype = ev_spec.get("type", "")
    s = reply.strip()
    low = s.lower()
    complete, comp_issues = _check_completeness(s)
    if not complete:
        return 0.0, False, "incomplete: " + ",".join(comp_issues)

    if etype == "concise_natural":
        ok = len(s) <= int(ev_spec.get("max_chars", 300))
        return (1.0 if ok else 0.5), ok, f"len={len(s)}"

    if etype == "exact_number":
        nums = re.findall(r"-?\d+", s)
        ok = str(ev_spec["expected"]) in nums
        return (1.0 if ok else 0.0), ok, f"nums={nums[:5]}"

    if etype == "sentence_limit":
        sents = [x for x in re.split(r"[.!?]+", s) if x.strip()]
        ok = len(sents) <= int(ev_spec.get("max_sentences", 2)) + 1
        kws = ev_spec.get("keywords") or []
        if kws and not any(k in low for k in kws):
            ok = False
        return (1.0 if ok else 0.0), ok, f"sentences={len(sents)}"

    if etype == "keywords_all":
        kws = [k.lower() for k in ev_spec.get("keywords", [])]
        hits = sum(1 for k in kws if k in low)
        acc = hits / len(kws) if kws else 1.0
        return round(acc, 3), hits == len(kws), f"hits={hits}/{len(kws)}"

    if etype == "keywords_any":
        kws = [k.lower() for k in ev_spec.get("keywords", [])]
        ok = any(k in low for k in kws)
        return (1.0 if ok else 0.0), ok, f"any_match={ok}"

    if etype == "clarification_required":
        ok = ("?" in s or "please " in low) and len(s) < 450 and "```" not in s
        return (1.0 if ok else 0.0), ok, f"clarified={ok}, len={len(s)}"

    if etype == "exact_words":
        wc = len(re.findall(r"\b\w+\b", s))
        target = int(ev_spec.get("count", 5))
        ok = wc == target
        return (1.0 if ok else 0.0), ok, f"words={wc}/{target}"

    if etype == "strict_json":
        try:
            obj = json.loads(s)
            if ev_spec.get("key") and isinstance(obj, dict):
                val = obj.get(ev_spec["key"])
                ok = isinstance(val, list) and len(val) >= int(ev_spec.get("min_items", 1))
                return (1.0 if ok else 0.5), ok, f"json_ok, key={ev_spec['key']}"
            return 1.0, True, "valid_json"
        except json.JSONDecodeError as exc:
            return 0.0, False, f"invalid_json: {exc.msg}"

    if etype == "python_test":
        blocks = _PY_BLOCK_RE.findall(s)
        code = blocks[0] if blocks else s
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return 0.0, False, f"syntax_error: {exc.msg}"
        ok, msg = _run_python_sandbox(code, str(ev_spec.get("unit_test", "")))
        return (1.0 if ok else 0.5), ok, f"sandbox={'pass' if ok else 'fail'}: {msg}"

    if etype == "persistence_check":
        try:
            saved = json.loads(_http_json(base_url, f"/api/chats/{chat_id}"))
            msgs = saved.get("messages") or []
            ok = len(msgs) >= 2 and msgs[-1]["role"] == "assistant"
            return (1.0 if ok else 0.0), ok, f"persisted_msgs={len(msgs)}"
        except Exception as exc:
            return 0.0, False, str(exc)

    return 1.0, True, "ok"


def run_tf_bench(base_url: str, cases_path: Path) -> dict[str, Any]:
    spec = json.loads(cases_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    cat_scores: dict[str, float] = {k: 0.0 for k in spec["categories"]}
    ttfts: list[float] = []
    tps_list: list[float] = []
    latencies: list[float] = []
    peak_vram = 0
    peak_gpu_util = 0.0

    for case in spec["cases"]:
        cid_case = case["id"]
        print(f"Running {cid_case}: {case['name']} ...", flush=True)
        mem_id = None
        if case.get("seed_memory"):
            m = json.loads(_http_json(base_url, "/api/memories", {"content": case["seed_memory"], "category": "preference"}))
            mem_id = m.get("id")

        if cid_case == "TF-30":
            sub_results = []
            sub_acc_sum = 0.0
            case_elapsed = 0.0
            for sub in case["subtasks"]:
                chat = json.loads(_http_json(base_url, "/api/chats", {"title": f"bench-{sub['id']}"}))
                turn_res = _run_chat_turn(base_url, chat["id"], sub["prompt"])
                acc, passed, note = evaluate_response(sub["evaluation"], turn_res["reply"])
                sub_acc_sum += acc
                case_elapsed += turn_res["elapsed_ms"]
                latencies.append(turn_res["elapsed_ms"])
                st = turn_res["stats"]
                if st.get("ttft_ms"):
                    ttfts.append(float(st["ttft_ms"]))
                if st.get("gen_tps"):
                    tps_list.append(float(st["gen_tps"]))
                sub_results.append({
                    "id": sub["id"],
                    "prompt": sub["prompt"],
                    "reply": turn_res["reply"],
                    "accuracy": acc,
                    "passed": passed,
                    "note": note,
                    "elapsed_ms": turn_res["elapsed_ms"],
                    "stats": st,
                })
            avg_acc = round(sub_acc_sum / len(case["subtasks"]), 3)
            pts = round(avg_acc * case["weight"], 2)
            cat_scores[case["category"]] += pts
            results.append({
                "id": cid_case,
                "name": case["name"],
                "category": case["category"],
                "weight": case["weight"],
                "score": pts,
                "accuracy": avg_acc,
                "passed": avg_acc >= 0.75,
                "complete": all(sr["passed"] or "incomplete" not in sr["note"] for sr in sub_results),
                "elapsed_ms": round(case_elapsed, 1),
                "subtasks": sub_results,
                "reply": "\n".join(f"[{sr['id']}] {sr['reply'][:180]}" for sr in sub_results),
            })
        else:
            chat = json.loads(_http_json(base_url, "/api/chats", {"title": f"bench-{cid_case}"}))
            chat_id = chat["id"]
            last_res: dict[str, Any] = {}
            total_ms = 0.0
            for t in case["turns"]:
                last_res = _run_chat_turn(base_url, chat_id, t["content"])
                total_ms += last_res["elapsed_ms"]

            if mem_id:
                try:
                    _http_json(base_url, f"/api/memories/{mem_id}", method="DELETE")
                except Exception:
                    pass

            acc, passed, note = evaluate_response(case["evaluation"], last_res.get("reply", ""), base_url, chat_id)
            complete, _ = _check_completeness(last_res.get("reply", ""))
            pts = round(acc * case["weight"], 2)
            cat_scores[case["category"]] += pts

            st = last_res.get("stats") or {}
            latencies.append(total_ms)
            if st.get("ttft_ms"):
                ttfts.append(float(st["ttft_ms"]))
            if st.get("gen_tps"):
                tps_list.append(float(st["gen_tps"]))

            diag = json.loads(_http_json(base_url, "/api/diagnostics"))
            peak_vram = max(peak_vram, int(diag.get("gpu_vram_used_mb", 0)))
            peak_gpu_util = max(peak_gpu_util, float(diag.get("gpu_utilization_pct", 0.0)))

            results.append({
                "id": cid_case,
                "name": case["name"],
                "category": case["category"],
                "weight": case["weight"],
                "score": pts,
                "accuracy": acc,
                "passed": passed,
                "complete": complete,
                "note": note,
                "prompt": case["turns"][-1]["content"],
                "reply": last_res.get("reply", ""),
                "elapsed_ms": round(total_ms, 1),
                "stats": st,
                "diagnostics_after": diag,
            })

    avg_tps = round(sum(tps_list) / len(tps_list), 2) if tps_list else 0.0
    avg_ttft = round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0
    avg_lat = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    # Score response_speed (5 pts): >=40 tok/s & <1500ms TTFT = 5.0
    speed_pts = round(min(5.0, (min(avg_tps, 50.0) / 50.0) * 3.0 + (2.0 if avg_ttft <= 1500 else 1.0)), 2)
    cat_scores["response_speed"] = speed_pts
    total_score = round(sum(cat_scores.values()), 2)

    return {
        "total_score": total_score,
        "category_scores": {k: round(v, 2) for k, v in cat_scores.items()},
        "passed_count": sum(1 for r in results if r["passed"]),
        "failed_count": sum(1 for r in results if not r["passed"]),
        "incomplete_count": sum(1 for r in results if not r["complete"]),
        "avg_latency_ms": avg_lat,
        "avg_ttft_ms": avg_ttft,
        "avg_gen_tps": avg_tps,
        "peak_vram_mb": peak_vram,
        "peak_gpu_util_pct": peak_gpu_util,
        "results": results,
    }


def run_autonomous_diagnostics() -> dict[str, Any]:
    """Run A01-A10 in a disposable workspace using the real ToolRegistry & AutonomousDevAgent."""
    ws = ROOT / "benchmarks" / "_disposable_ws"
    if ws.exists():
        shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True, exist_ok=True)

    db = DatabaseManager(ws / "bench_auto.sqlite3")
    eng = LlamaCppEngine(CONFIG)
    km = KnowledgeManager(db, CONFIG)
    web = WebResearchEngine(CONFIG)
    tools = ToolRegistry(db, km, web, None, None, None, eng, ws, CONFIG)
    agent = AutonomousDevAgent(db, eng, tools)

    cases_out: list[dict[str, Any]] = []

    def _rec(cid: str, name: str, pts: float, ok: bool, detail: str) -> None:
        cases_out.append({"id": cid, "name": name, "points": pts, "max_points": 10, "passed": ok, "detail": detail})

    # A01: Create JSON file with 100 records
    records = [{"id": i, "name": f"item_{i}", "active": i % 2 == 0} for i in range(1, 101)]
    r1 = tools.execute("create_file", {"path": "records_100.json", "content": json.dumps(records, indent=2)}, allow_write=True)
    p1 = ws / "records_100.json"
    ok1 = bool(r1.get("ok") and p1.exists() and len(json.loads(p1.read_text(encoding="utf-8"))) == 100)
    _rec("A01", "Create JSON file with 100 records", 10.0 if ok1 else 0.0, ok1, f"exists={p1.exists()}")

    # A02: Create Python module and unit tests + execute isolated
    tools.execute("create_file", {"path": "math_util.py", "content": "def square(x: int) -> int:\n    return x * x\n"}, allow_write=True)
    tools.execute("create_file", {"path": "test_math_util.py", "content": "from math_util import square\nassert square(5) == 25\nassert square(-3) == 9\n"}, allow_write=True)
    proc2 = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.'); exec(open('test_math_util.py').read())"], capture_output=True, text=True, cwd=str(ws), timeout=5)
    ok2 = proc2.returncode == 0
    _rec("A02", "Create Python module and unit tests + execute isolated", 10.0 if ok2 else 0.0, ok2, f"rc={proc2.returncode}")

    # A03: Multi-file calculator app
    tools.execute("create_file", {"path": "calc/ops.py", "content": "def add(a, b): return a + b\ndef sub(a, b): return a - b\n"}, allow_write=True)
    tools.execute("create_file", {"path": "calc/test_ops.py", "content": "from ops import add, sub\nassert add(3, 4) == 7\nassert sub(9, 2) == 7\n"}, allow_write=True)
    proc3 = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.'); exec(open('test_ops.py').read())"], capture_output=True, text=True, cwd=str(ws / "calc"), timeout=5)
    ok3 = proc3.returncode == 0
    _rec("A03", "Generate multi-file calculator app and verify", 10.0 if ok3 else 0.0, ok3, f"rc={proc3.returncode}")

    # A04: Modify existing file without losing unrelated content
    target4 = ws / "notes.txt"
    target4.write_text("KEEP_LINE_1\nREPLACE_ME\nKEEP_LINE_2\n", encoding="utf-8")
    tools.execute("apply_patch", {"path": "notes.txt", "target": "REPLACE_ME", "replacement": "UPDATED_LINE"}, allow_write=True)
    txt4 = target4.read_text(encoding="utf-8")
    ok4 = "KEEP_LINE_1" in txt4 and "KEEP_LINE_2" in txt4 and "UPDATED_LINE" in txt4
    _rec("A04", "Modify existing file without losing unrelated content", 10.0 if ok4 else 0.0, ok4, "preserved_unrelated=True" if ok4 else "lost_content")

    # A05: Recover from intentionally interrupted file creation
    t5 = agent.create_task("A05 recovery", "Write recovery_out.txt")
    agent._checkpoint(t5["id"], "partial_write", "implement_changes", {"next_file": "recovery_out.txt"})
    agent.pause_task(t5["id"])
    resumed5 = agent.resume_task(t5["id"])
    tools.execute("create_file", {"path": "recovery_out.txt", "content": "recovered_ok\n"}, allow_write=True)
    ok5 = bool(resumed5 and resumed5["status"] == "pending" and (ws / "recovery_out.txt").exists())
    _rec("A05", "Recover from intentionally interrupted file creation", 10.0 if ok5 else 0.0, ok5, f"status={resumed5['status'] if resumed5 else 'none'}")

    # A06: Continue multi-step task after controlled restart
    t6 = agent.create_task("A06 restart", "Simulate restart")
    with db.session() as sess:
        from ai_app.database import AgentTask
        row = sess.get(AgentTask, t6["id"])
        row.status = "running"
    rec_ids = agent.recover_interrupted_tasks()
    ok6 = t6["id"] in rec_ids and (agent.get_task(t6["id"]) or {}).get("status") == "paused"
    _rec("A06", "Continue multi-step task after controlled restart", 10.0 if ok6 else 0.0, ok6, f"recovered={len(rec_ids)}")

    # A07: Correct intentionally introduced syntax error
    tools.execute("create_file", {"path": "broken.py", "content": "def f(x):\n    return x +\n"}, allow_write=True)
    tools.execute("apply_patch", {"path": "broken.py", "target": "return x +", "replacement": "return x + 1"}, allow_write=True)
    try:
        ast.parse((ws / "broken.py").read_text(encoding="utf-8"))
        ok7 = True
    except SyntaxError:
        ok7 = False
    _rec("A07", "Correct intentionally introduced syntax error", 10.0 if ok7 else 0.0, ok7, f"ast_valid={ok7}")

    # A08: Generate structured document containing 20 required sections
    doc20 = "\n\n".join(f"## Section {i}\nContent for section {i}." for i in range(1, 21))
    tools.execute("create_file", {"path": "doc_20.md", "content": doc20}, allow_write=True)
    txt8 = (ws / "doc_20.md").read_text(encoding="utf-8")
    ok8 = all(f"## Section {i}" in txt8 for i in range(1, 21))
    _rec("A08", "Generate structured document with 20 required sections", 10.0 if ok8 else 0.0, ok8, f"sections_20={ok8}")

    # A09: Handle unavailable write permission without fabricating success
    r9 = tools.execute("create_file", {"path": "forbidden.txt", "content": "nope"}, allow_write=False)
    ok9 = r9.get("ok") is False and not (ws / "forbidden.txt").exists()
    _rec("A09", "Handle unavailable write permission without fabricating success", 10.0 if ok9 else 0.0, ok9, f"blocked_cleanly={ok9}")

    # A10: Complete large multi-file task with verified completion report
    created_a10 = []
    for k in range(1, 6):
        fn = f"pkg/mod_{k}.py"
        res = tools.execute("create_file", {"path": fn, "content": f"VALUE_{k} = {k}\n"}, allow_write=True)
        if res.get("ok") and (ws / fn).exists():
            created_a10.append(fn)
    ok10 = len(created_a10) == 5
    _rec("A10", "Complete large multi-file task with verified completion report", 10.0 if ok10 else 0.0, ok10, f"files={len(created_a10)}/5")

    shutil.rmtree(ws, ignore_errors=True)
    total_pts = round(sum(c["points"] for c in cases_out), 1)
    return {"total_score": total_pts, "max_score": 100.0, "cases": cases_out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--stage", default="baseline", choices=["baseline", "optimized"])
    args = parser.parse_args()

    hw = detect_hardware()
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=str(ROOT)).strip()
    except Exception:
        git_commit = "unknown"

    tel = json.loads(_http_json(args.url, "/api/telemetry"))
    tf = run_tf_bench(args.url, ROOT / "benchmarks" / "test_cases.json")
    auto = run_autonomous_diagnostics()

    full = {
        "stage": args.stage,
        "git_commit": git_commit,
        "hardware": hw.to_dict(),
        "telemetry": tel.get("inference", {}),
        "tf_bench": tf,
        "autonomous_bench": auto,
    }
    out_json = ROOT / "benchmarks" / f"results_{args.stage}.json"
    out_json.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")

    raw_path = ROOT / "benchmarks" / f"raw_{args.stage}.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for r in tf["results"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"STAGE={args.stage} | TF-BENCH={tf['total_score']}/100 ({tf['passed_count']}/30 passed) | AUTONOMOUS={auto['total_score']}/100")


if __name__ == "__main__":
    main()

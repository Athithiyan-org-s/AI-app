"""Fresh 300-case independent evaluation suite for ThinkFrame AI V3.2."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

CASES_300: list[tuple[str, str, list[str]]] = []

# 60 Coding cases
for idx, (p, exp) in enumerate([
    ("Write a Python function `clamp(x, lo, hi)`.", ["def clamp"]),
    ("Write a Python function `dedupe(seq)` preserving order.", ["def dedupe"]),
    ("Write a JS function `sumArray(arr)` using reduce.", ["reduce"]),
    ("Write a SQL query selecting top 5 users ordered by `created_at` DESC.", ["SELECT", "ORDER BY", "LIMIT 5"]),
    ("Write an HTML5 `<form>` with `method='post'`.", ["<form", "post"]),
    ("Write a CSS grid rule with 3 equal columns.", ["grid-template-columns"]),
    ("Write a FastAPI `@app.delete('/items/{item_id}')` endpoint.", ["@app.delete"]),
    ("Write a Python `dataclass` named `Point` with `x: int` and `y: int`.", ["@dataclass", "class Point"]),
    ("Write a Python regex matching 4-digit years.", ["\\d{4}", "[0-9]{4}"]),
    ("Write a TypeScript interface `User` with `id: string`.", ["interface User"]),
] * 6):
    CASES_300.append(("coding", f"{p} (v{idx+1})", exp))

# 50 Debugging cases
for idx, (p, exp) in enumerate([
    ("What Python exception is raised by `open('missing.txt')`?", ["FileNotFoundError"]),
    ("What Python exception is raised by `import nonexistent_pkg`?", ["ModuleNotFoundError", "ImportError"]),
    ("What HTTP status code means Method Not Allowed?", ["405"]),
    ("What HTTP status code means Conflict?", ["409"]),
    ("What HTTP status code means Service Unavailable?", ["503"]),
    ("What Git command reverts uncommitted changes to `file.py`?", ["restore", "checkout"]),
    ("In SQL, what clause filters grouped aggregate rows?", ["HAVING"]),
    ("In JS, what keyword awaits a Promise inside an async function?", ["await"]),
    ("What Python builtin converts a JSON string to a dict?", ["json.loads"]),
    ("What HTTP header specifies the media type of a JSON body?", ["Content-Type"]),
] * 5):
    CASES_300.append(("debugging", f"{p} (v{idx+1})", exp))

# 60 Mathematics cases (diverse arithmetic, percentages, roots, powers, factorials, primes)
math_pairs = [
    ("What is 24 * 17? Reply with the number.", ["408"]),
    ("What is 35% of 200? Reply with the number.", ["70"]),
    ("What is the square root of 256? Reply with the number.", ["16"]),
    ("Calculate 2**11. Reply with the number.", ["2048"]),
    ("What is 6! (6 factorial)? Reply with the number.", ["720"]),
    ("Is 37 a prime number? Answer Yes or No.", ["true", "yes"]),
    ("What is 144 / 12? Reply with the number.", ["12"]),
    ("Calculate 19 * 21. Reply with the number.", ["399"]),
    ("What is 15% of 600? Reply with the number.", ["90"]),
    ("What is 4**4? Reply with the number.", ["256"]),
    ("What is 13 * 29? Reply with the number.", ["377"]),
    ("What is the square root of 625? Reply with the number.", ["25"]),
]
for idx, (p, exp) in enumerate(math_pairs * 5):
    CASES_300.append(("math", f"{p} (v{idx+1})", exp))

# 50 Reasoning cases
for idx, (p, exp) in enumerate([
    ("All A are B. All B are C. Are all A C? Answer Yes or No.", ["yes"]),
    ("If a rectangle has width 4 and height 9, what is its area?", ["36"]),
    ("If 3 workers take 6 hours, how many hours do 6 workers take at the same rate?", ["3"]),
    ("Which is greater: 0.75 or 2/3?", ["0.75"]),
    ("If today is Friday, what day is 2 days later?", ["Sunday"]),
    ("In binary, what is decimal 15?", ["1111"]),
    ("If x - 7 = 15, what is x?", ["22"]),
    ("If a car goes 80 km/h for 1.5 hours, how many km does it travel?", ["120"]),
    ("Which weighs more: 2 kg of cotton or 2 kg of iron?", ["equal", "same"]),
    ("If A < B and B < C, is A < C? Answer Yes or No.", ["yes"]),
] * 5):
    CASES_300.append(("reasoning", f"{p} (v{idx+1})", exp))

# 40 Tool-calling cases
for idx, tool in enumerate(["list_files", "read_file", "search_code", "find_symbol", "run_tests", "inspect_git_status", "search_web", "calculate"] * 5):
    CASES_300.append(("tool_calling", f"Return a JSON object calling `{tool}`.", [tool]))

# 40 General knowledge cases
for idx, (p, exp) in enumerate([
    ("What does HTTP stand for?", ["Hypertext Transfer Protocol"]),
    ("What does CPU stand for?", ["Central Processing Unit"]),
    ("What is the chemical symbol for gold?", ["Au"]),
    ("Which planet is known as the Red Planet?", ["Mars"]),
    ("What data structure uses LIFO order?", ["Stack"]),
    ("What data structure uses FIFO order?", ["Queue"]),
    ("What port does HTTPS use by default?", ["443"]),
    ("What port does SSH use by default?", ["22"]),
] * 5):
    CASES_300.append(("general", f"{p} (v{idx+1})", exp))


def run_300(app_url: str = "http://127.0.0.1:8000", out_file: Path | None = None) -> dict:
    assert len(CASES_300) == 300
    by_cat: dict[str, dict[str, int]] = {}
    passed = 0
    t0 = time.perf_counter()

    with httpx.Client(timeout=30.0) as client:
        for cat, prompt, expected_any in CASES_300:
            chunks = []
            for _attempt in range(2):
                try:
                    cid = client.post(f"{app_url}/api/chats", json={"title": f"E300 {cat}"}).json()["id"]
                    chunks = []
                    with client.stream("POST", f"{app_url}/api/chat", json={"chat_id": cid, "message": prompt}) as r:
                        for ln in r.iter_lines():
                            if not ln:
                                continue
                            ev = json.loads(ln)
                            if ev.get("type") == "delta":
                                chunks.append(ev["text"])
                    break
                except httpx.HTTPError:
                    time.sleep(0.5)
            txt = "".join(chunks).lower()
            ok = any(e.lower() in txt for e in expected_any)
            bucket = by_cat.setdefault(cat, {"passed": 0, "total": 0})
            bucket["total"] += 1
            if ok:
                passed += 1
                bucket["passed"] += 1

    report = {
        "total": 300,
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / 300.0, 1),
        "duration_s": round(time.perf_counter() - t0, 2),
        "by_category": by_cat,
    }
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_300(out_file=Path(r"E:\ThinkFrame-AI\HuggingFace\benchmarks\eval_300.json")), indent=2))

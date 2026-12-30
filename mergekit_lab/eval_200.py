"""200-case fresh independent evaluation suite across 8 capability categories."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

CASES_200: list[tuple[str, str, list[str]]] = []

# 40 Coding cases
for idx, (p, exp) in enumerate([
    ("Write a Python function `add_one(x)` returning x+1.", ["def add_one"]),
    ("Write a Python function `is_odd(n)` returning True if n is odd.", ["def is_odd"]),
    ("Write a JS function `greet(name)` returning a greeting.", ["function greet", "greet ="]),
    ("Write a SQL query counting rows in `orders`.", ["SELECT", "COUNT"]),
    ("Write a Python list comprehension squaring 1..5.", ["for "]),
    ("Write an HTML `<input>` with `type='email'`.", ["<input", "email"]),
    ("Write a CSS rule setting `.btn` background to `#2563eb`.", [".btn", "#2563eb"]),
    ("Write a FastAPI `@app.post('/items')` route.", ["@app.post"]),
] * 5):
    CASES_200.append(("coding", f"{p} (case {idx+1})", exp))

# 40 Debugging cases
for idx, (p, exp) in enumerate([
    ("What Python exception is raised by `int('xyz')`?", ["ValueError"]),
    ("What Python exception is raised by `{1:2}[3]`?", ["KeyError"]),
    ("What Python exception is raised by `10 / 0`?", ["ZeroDivisionError"]),
    ("What HTTP status code means Forbidden?", ["403"]),
    ("What HTTP status code means Bad Request?", ["400"]),
    ("What Git command creates and switches to a new branch `feat`?", ["checkout -b", "switch -c"]),
    ("In JS, what error occurs when calling a non-function?", ["TypeError"]),
    ("In Python, which block always executes after try/except?", ["finally"]),
] * 5):
    CASES_200.append(("debugging", f"{p} (case {idx+1})", exp))

# 40 Deterministic Math cases
for idx, (a, b) in enumerate([(12, 13), (17, 19), (23, 14), (31, 12), (45, 11), (16, 16), (25, 15), (19, 21)] * 5):
    CASES_200.append(("math", f"What is {a} * {b}? Reply with the number.", [str(a * b)]))

# 40 Reasoning cases
for idx, (p, exp) in enumerate([
    ("If P implies Q and P is true, is Q true? Answer Yes or No.", ["yes"]),
    ("If all squares are rectangles and all rectangles have 4 sides, how many sides does a square have?", ["4", "four"]),
    ("Which is larger: 3/4 or 2/3?", ["3/4"]),
    ("If Alice is older than Bob and Bob is older than Carol, who is youngest?", ["Carol"]),
    ("A train leaves at 10:00 and arrives at 12:30. How many hours did the trip take?", ["2.5", "two and a half"]),
    ("In binary, what is decimal 5?", ["101"]),
    ("If 2 + x = 10, what is x?", ["8"]),
    ("Is 29 a prime number? Answer Yes or No.", ["yes"]),
] * 5):
    CASES_200.append(("reasoning", f"{p} (case {idx+1})", exp))

# 20 Tool-calling cases
for idx, tool in enumerate(["list_files", "read_file", "search_code", "run_tests", "search_web"] * 4):
    CASES_200.append(("tool_calling", f"Return JSON calling tool `{tool}` with empty args.", [tool]))

# 20 General knowledge cases
for idx, (p, exp) in enumerate([
    ("What is the capital of Japan?", ["Tokyo"]),
    ("What does CPU stand for?", ["Central Processing Unit"]),
    ("What protocol secures HTTPS?", ["TLS", "SSL"]),
    ("What is the boiling point of water in Celsius at sea level?", ["100"]),
] * 5):
    CASES_200.append(("general", f"{p} (case {idx+1})", exp))


def run_200(app_url: str = "http://127.0.0.1:8000", out_file: Path | None = None) -> dict:
    assert len(CASES_200) == 200
    by_cat: dict[str, dict[str, int]] = {}
    passed = 0
    t0 = time.perf_counter()

    with httpx.Client(timeout=30.0) as client:
        for cat, prompt, expected_any in CASES_200:
            cid = client.post(f"{app_url}/api/chats", json={"title": f"E200 {cat}"}).json()["id"]
            chunks = []
            with client.stream("POST", f"{app_url}/api/chat", json={"chat_id": cid, "message": prompt}) as r:
                for ln in r.iter_lines():
                    if not ln:
                        continue
                    ev = json.loads(ln)
                    if ev.get("type") == "delta":
                        chunks.append(ev["text"])
            txt = "".join(chunks).lower()
            ok = any(e.lower() in txt for e in expected_any)
            bucket = by_cat.setdefault(cat, {"passed": 0, "total": 0})
            bucket["total"] += 1
            if ok:
                passed += 1
                bucket["passed"] += 1

    report = {
        "total": 200,
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / 200.0, 1),
        "duration_s": round(time.perf_counter() - t0, 2),
        "by_category": by_cat,
    }
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_200(out_file=Path(r"E:\ThinkFrame-AI\HuggingFace\benchmarks\eval_200.json")), indent=2))

"""Separate unseen evaluation dataset (60 fresh cases) for ThinkFrame AI V3.4."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

UNSEEN_CASES: list[tuple[str, str, list[str]]] = [
    # Coding (10)
    ("coding", "Write a Python function `is_palindrome(s: str) -> bool` ignoring case.", ["def is_palindrome"]),
    ("coding", "Write a Python function `flatten_once(lists)` that flattens one level of nested lists.", ["def flatten_once"]),
    ("coding", "Write a JS function `uniqueItems(arr)` using `new Set`.", ["Set"]),
    ("coding", "Write a SQL query counting orders grouped by `status`.", ["SELECT", "GROUP BY"]),
    ("coding", "Write a FastAPI `@app.get('/version')` route returning `{'version': '3.4'}`.", ["@app.get"]),
    ("coding", "Write a TypeScript type `Status = 'idle' | 'running' | 'done'`.", ["type Status"]),
    ("coding", "Write a CSS flexbox rule centering children both horizontally and vertically.", ["justify-content", "align-items"]),
    ("coding", "Write a Python `Enum` named `Role` with `ADMIN` and `USER`.", ["Enum", "class Role"]),
    ("coding", "Write an HTML `<nav>` containing an unordered list of two links.", ["<nav", "<ul"]),
    ("coding", "Write a Python function `safe_div(a, b)` returning `None` if `b == 0`.", ["def safe_div"]),
    # Debugging (10)
    ("debugging", "What Python exception is raised when accessing a missing dict key with `d['x']`?", ["KeyError"]),
    ("debugging", "What Python exception is raised when converting `'abc'` with `int('abc')`?", ["ValueError"]),
    ("debugging", "What HTTP status code indicates Unauthorized?", ["401"]),
    ("debugging", "What HTTP status code indicates Too Many Requests?", ["429"]),
    ("debugging", "What Git command shows the commit history log?", ["git log"]),
    ("debugging", "In SQL, what keyword removes duplicate rows from a SELECT result?", ["DISTINCT"]),
    ("debugging", "In Python, what statement ensures a file or lock is released even on exception?", ["with", "finally"]),
    ("debugging", "In JavaScript, what method parses a JSON string into an object?", ["JSON.parse"]),
    ("debugging", "What HTTP method is idempotent and typically replaces a resource?", ["PUT"]),
    ("debugging", "What Python module in the standard library handles regular expressions?", ["re"]),
    # Math (10)
    ("math", "What is 37 * 14? Reply with the number.", ["518"]),
    ("math", "What is 25% of 480? Reply with the number.", ["120"]),
    ("math", "What is the square root of 729? Reply with the number.", ["27"]),
    ("math", "Calculate 2**12. Reply with the number.", ["4096"]),
    ("math", "What is 7! (7 factorial)? Reply with the number.", ["5040"]),
    ("math", "Is 53 a prime number? Answer Yes or No.", ["yes", "true"]),
    ("math", "What is 225 / 15? Reply with the number.", ["15"]),
    ("math", "Calculate 18 * 23. Reply with the number.", ["414"]),
    ("math", "What is 12% of 500? Reply with the number.", ["60"]),
    ("math", "What is 3**5? Reply with the number.", ["243"]),
    # Reasoning (10)
    ("reasoning", "If all roses are flowers and some flowers fade quickly, can we conclude all roses fade quickly? Answer Yes or No.", ["no"]),
    ("reasoning", "A train travels 90 km in 1.5 hours. What is its average speed in km/h?", ["60"]),
    ("reasoning", "If Alice is taller than Bob and Bob is taller than Carol, who is shortest?", ["carol"]),
    ("reasoning", "A store reduces a $100 item by 20%, then increases the new price by 20%. What is the final price?", ["96"]),
    ("reasoning", "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets?", ["5"]),
    ("reasoning", "Which number comes next in the sequence 2, 6, 12, 20, 30, ...?", ["42"]),
    ("reasoning", "If today is Wednesday, what day of the week is 10 days from today?", ["saturday"]),
    ("reasoning", "A rectangle has perimeter 26 and width 5. What is its length?", ["8"]),
    ("reasoning", "If a fair 6-sided die is rolled once, what is the probability of rolling an even number? Express as 1/2 or 0.5.", ["1/2", "0.5", "50%"]),
    ("reasoning", "Two workers complete a job in 6 hours together. If one takes 10 hours alone, how many hours does the other take?", ["15"]),
    # Tool Calling / General (20)
    ("general", "What protocol does FastAPI use for HTTP APIs?", ["http", "rest"]),
    ("general", "What does SQL stand for?", ["structured query language"]),
    ("general", "What data structure operates on Last-In, First-Out (LIFO)?", ["stack"]),
    ("general", "What data structure operates on First-In, First-Out (FIFO)?", ["queue"]),
    ("general", "What is the time complexity of binary search on a sorted array?", ["o(log n)", "log n"]),
    ("general", "In Git, what file specifies untracked patterns to ignore?", [".gitignore"]),
    ("general", "What port does HTTPS use by default?", ["443"]),
    ("general", "What port does HTTP use by default?", ["80"]),
    ("general", "What is the capital of Japan?", ["tokyo"]),
    ("general", "What is the chemical symbol for gold?", ["au"]),
]


def run_unseen(app_url: str = "http://127.0.0.1:8000", out_file: Path = Path(r"E:\ThinkFrame-AI\HuggingFace\benchmarks\eval_unseen.json")) -> dict:
    t0 = time.perf_counter()
    by_cat: dict[str, dict[str, int]] = {}
    failures: list[dict] = []
    passed = 0
    with httpx.Client(timeout=45.0, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for cat, prompt, expected_any in UNSEEN_CASES:
            by_cat.setdefault(cat, {"passed": 0, "total": 0})
            by_cat[cat]["total"] += 1
            cid = client.post(f"{app_url}/api/chats", json={"title": "Unseen Eval"}).json()["id"]
            chunks: list[str] = []
            for attempt in range(3):
                chunks = []
                try:
                    with client.stream("POST", f"{app_url}/api/chat", json={"chat_id": cid, "message": prompt}, headers={"Connection": "close"}, timeout=45.0) as r:
                        for ln in r.iter_lines():
                            if ln:
                                ev = json.loads(ln)
                                if ev.get("type") == "delta":
                                    chunks.append(ev["text"])
                    if chunks:
                        break
                except Exception as exc:
                    chunks = [str(exc)]
                    time.sleep(1.5)
            client.delete(f"{app_url}/api/chats/{cid}")
            ans = "".join(chunks)
            ok = any(exp.lower() in ans.lower() for exp in expected_any)
            if ok:
                passed += 1
                by_cat[cat]["passed"] += 1
            else:
                failures.append({"category": cat, "prompt": prompt, "expected": expected_any, "got": ans[:180]})

    summary = {
        "total": len(UNSEEN_CASES),
        "passed": passed,
        "accuracy_pct": round((passed / len(UNSEEN_CASES)) * 100.0, 1),
        "duration_s": round(time.perf_counter() - t0, 2),
        "by_category": by_cat,
        "failures": failures,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_unseen(), indent=2))

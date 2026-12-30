"""Independent 40-prompt held-out evaluation suite for ThinkFrame AI V3."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

HELD_OUT_CASES = [
    # Coding (8)
    ("coding", "Write a Python function `factorial(n)` using recursion or a loop.", "def factorial"),
    ("coding", "Write a Python dictionary comprehension mapping numbers 1..5 to their squares.", "for "),
    ("coding", "Write a JavaScript function `isEven(n)` that returns true if n is even.", "isEven"),
    ("coding", "Write an HTML5 button element with id `submit-btn` and text `Save`.", "<button"),
    ("coding", "Write a CSS rule making `.card` use flexbox with `gap: 12px`.", "display: flex"),
    ("coding", "Write a SQL `INSERT INTO tasks (title) VALUES ('Demo');` statement.", "INSERT INTO"),
    ("coding", "In Python, how do you check if a key `'id'` exists in dict `d`?", "in d"),
    ("coding", "Write a Python FastAPI GET route `/ping` returning `{\"ok\": True}`.", "@app.get"),
    # Debugging (8)
    ("debugging", "What Python exception occurs when calling `None.strip()`?", "AttributeError"),
    ("debugging", "What Python exception occurs when importing a nonexistent module?", "ModuleNotFoundError"),
    ("debugging", "What HTTP status code indicates Created after a POST request?", "201"),
    ("debugging", "What HTTP status code indicates Internal Server Error?", "500"),
    ("debugging", "In JavaScript, what error is thrown when referencing an undeclared variable?", "ReferenceError"),
    ("debugging", "In SQLite, what error occurs if you insert a duplicate PRIMARY KEY?", "UNIQUE"),
    ("debugging", "What Git command shows unstaged changes in the working tree?", "git diff"),
    ("debugging", "What Python keyword handles exceptions inside a `try` block?", "except"),
    # Math (8)
    ("math", "What is 18 * 19? Reply with the number.", "342"),
    ("math", "What is the square root of 225? Reply with the number.", "15"),
    ("math", "What is 15% of 400? Reply with the number.", "60"),
    ("math", "Calculate 3**5 + 12. Reply with the number.", "255"),
    ("math", "What is 1024 / 16? Reply with the number.", "64"),
    ("math", "What is 7! (7 factorial)? Reply with the number.", "5040"),
    ("math", "What is 2**8 - 1? Reply with the number.", "255"),
    ("math", "Calculate (45 + 55) * 3. Reply with the number.", "300"),
    # Reasoning (8)
    ("reasoning", "All cats are mammals. All mammals breathe air. Do all cats breathe air? Answer Yes or No.", "yes"),
    ("reasoning", "If today is Monday, what day is 3 days after today?", "Thursday"),
    ("reasoning", "Which is heavier: 1 kg of steel or 1 kg of feathers?", "equal"),
    ("reasoning", "If X is taller than Y and Z is shorter than Y, who is the tallest?", "X"),
    ("reasoning", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?", "5"),
    ("reasoning", "If a train travels 60 km in 1 hour, how far does it travel in 2.5 hours?", "150"),
    ("reasoning", "In binary, what decimal number does `1010` represent?", "10"),
    ("reasoning", "If 5 machines take 5 minutes to make 5 widgets, how many minutes does 1 machine take to make 1 widget?", "5"),
    # Tool Calling & General (8)
    ("tool_calling", "Output JSON {\"name\": \"search_code\", \"args\": {\"query\": \"FastAPI\"}}", "search_code"),
    ("tool_calling", "Output JSON {\"name\": \"find_symbol\", \"args\": {\"name\": \"DatabaseManager\"}}", "find_symbol"),
    ("tool_calling", "Output JSON {\"name\": \"inspect_git_status\", \"args\": {}}", "inspect_git_status"),
    ("tool_calling", "Output JSON {\"name\": \"search_web\", \"args\": {\"query\": \"Python 3.13 release\"}}", "search_web"),
    ("general", "What is the chemical symbol for water?", "H2O"),
    ("general", "Which programming language is FastAPI written in?", "Python"),
    ("general", "What does SQL stand for?", "Structured Query Language"),
    ("general", "What port does HTTP use by default?", "80"),
]


def run_held_out(app_url: str = "http://127.0.0.1:8000", out_file: Path | None = None) -> dict:
    passed = 0
    failures = []
    t0 = time.perf_counter()
    with httpx.Client(timeout=45.0) as client:
        for cat, prompt, expected in HELD_OUT_CASES:
            cid = client.post(f"{app_url}/api/chats", json={"title": f"Held-Out {cat}"}).json()["id"]
            chunks: list[str] = []
            with client.stream("POST", f"{app_url}/api/chat", json={"chat_id": cid, "message": prompt}) as r:
                for ln in r.iter_lines():
                    if not ln:
                        continue
                    ev = json.loads(ln)
                    if ev.get("type") == "delta":
                        chunks.append(ev["text"])
            txt = "".join(chunks)
            ok = expected.lower() in txt.lower()
            if ok:
                passed += 1
            else:
                failures.append({"cat": cat, "prompt": prompt, "expected": expected, "got": txt[:180]})

    report = {
        "total": len(HELD_OUT_CASES),
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / len(HELD_OUT_CASES), 1),
        "duration_s": round(time.perf_counter() - t0, 2),
        "failures": failures,
    }
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_held_out(out_file=Path(r"E:\ThinkFrame-AI\HuggingFace\benchmarks\eval_held_out.json")), indent=2))

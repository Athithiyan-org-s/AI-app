"""Evaluate model quality across coding, debugging, math, and reasoning tasks."""
from __future__ import annotations

import json
import httpx

EVAL_TASKS = [
    ("coding", "Write a Python one-liner to reverse a string `s`.", "s[::-1]"),
    ("math", "What is 17 * 23? Reply with just the number.", "391"),
    ("debugging", "In Python, what exception is raised when accessing a missing dict key with `d[k]`?", "KeyError"),
]


def evaluate(url: str = "http://127.0.0.1:8081") -> dict:
    passed = 0
    rows = []
    with httpx.Client(timeout=45.0) as client:
        for cat, prompt, expected in EVAL_TASKS:
            r = client.post(f"{url}/v1/chat/completions", json={
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 128,
                "temperature": 0.1,
            })
            txt = r.json()["choices"][0]["message"]["content"]
            ok = expected.lower() in txt.lower()
            if ok:
                passed += 1
            rows.append({"category": cat, "ok": ok, "expected": expected, "output": txt[:200]})
    return {"passed": passed, "total": len(EVAL_TASKS), "results": rows}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))

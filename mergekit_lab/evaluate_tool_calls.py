"""Evaluate structured JSON tool-calling reliability on llama-server."""
from __future__ import annotations

import json
import httpx

CASES = [
    ("list_files", "Return only a JSON object {\"name\": \"list_files\", \"args\": {\"prefix\": \"ai_app/\"}}"),
    ("calculate", "Return only a JSON object {\"name\": \"calculate\", \"args\": {\"expression\": \"2**10\"}}"),
]


def evaluate(url: str = "http://127.0.0.1:8081") -> dict:
    passed = 0
    details = []
    with httpx.Client(timeout=30.0) as client:
        for name, prompt in CASES:
            r = client.post(f"{url}/v1/chat/completions", json={
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 120,
                "temperature": 0.0,
            })
            txt = r.json()["choices"][0]["message"]["content"]
            ok = name in txt
            if ok:
                passed += 1
            details.append({"tool": name, "ok": ok, "output": txt[:200]})
    return {"passed": passed, "total": len(CASES), "details": details}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))

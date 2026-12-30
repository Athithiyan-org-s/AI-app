"""100-prompt reproducible evaluation suite for ThinkFrame AI V3."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

BASE_CASES = [
    ("coding", "Write a Python function `square(n)` returning n*n.", "def square"),
    ("coding", "Write a JS arrow function `double` multiplying x by 2.", "=>"),
    ("coding", "Write a SQL query to select all rows from `users`.", "SELECT"),
    ("coding", "Write a Python list comprehension for even numbers 0..8.", "for "),
    ("coding", "In Python, how do you open a file safely for reading?", "with open"),
    ("debugging", "What exception is raised by `1 / 0` in Python?", "ZeroDivisionError"),
    ("debugging", "What exception is raised by `int('abc')` in Python?", "ValueError"),
    ("debugging", "What exception is raised by `[1,2][5]` in Python?", "IndexError"),
    ("debugging", "What HTTP status code means Not Found?", "404"),
    ("debugging", "What HTTP status code means Unauthorized?", "401"),
    ("math", "What is 15 * 14? Reply with the number.", "210"),
    ("math", "What is 2**10? Reply with the number.", "1024"),
    ("math", "What is the square root of 144? Reply with the number.", "12"),
    ("math", "Solve x + 9 = 25. Reply with the number.", "16"),
    ("math", "What is 25% of 200? Reply with the number.", "50"),
    ("reasoning", "If A > B and B > C, is A > C? Answer Yes or No.", "yes"),
    ("reasoning", "If it is raining, the ground is wet. It is raining. Is the ground wet?", "yes"),
    ("tool_calling", "Return JSON {\"name\": \"read_file\", \"args\": {\"path\": \"README.md\"}}", "read_file"),
    ("tool_calling", "Return JSON {\"name\": \"run_tests\", \"args\": {\"framework\": \"pytest\"}}", "run_tests"),
    ("general", "What planet is closest to the Sun?", "Mercury"),
]


def run_100(llama_url: str = "http://127.0.0.1:8081", out_file: Path | None = None, app_url: str | None = None) -> dict:
    # Expand 20 base categories x 5 variations = 100 diverse prompts
    prompts = []
    for i in range(5):
        for cat, p, exp in BASE_CASES:
            suffix = "" if i == 0 else f" (trial {i + 1})"
            prompts.append((cat, p + suffix, exp))

    passed = 0
    total_tps = []
    t0_all = time.perf_counter()
    with httpx.Client(timeout=45.0) as client:
        cid = client.post(f"{app_url}/api/chats", json={"title": "Eval 100 App"}).json()["id"] if app_url else None
        for idx, (cat, prompt, expected) in enumerate(prompts):
            if app_url and cid:
                if idx > 0 and idx % 4 == 0:
                    cid = client.post(f"{app_url}/api/chats", json={"title": f"Eval 100 App {idx}"}).json()["id"]
                chunks = []
                with client.stream("POST", f"{app_url}/api/chat", json={"chat_id": cid, "message": prompt}) as r:
                    for ln in r.iter_lines():
                        if not ln:
                            continue
                        ev = json.loads(ln)
                        if ev.get("type") == "delta":
                            chunks.append(ev["text"])
                        elif ev.get("type") == "stats" and ev["stats"].get("gen_tps"):
                            total_tps.append(float(ev["stats"]["gen_tps"]))
                txt = "".join(chunks)
            else:
                r = client.post(f"{llama_url}/v1/chat/completions", json={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "temperature": 0.1,
                })
                data = r.json()
                txt = data["choices"][0]["message"]["content"]
                tps = data.get("timings", {}).get("predicted_per_second")
                if tps:
                    total_tps.append(float(tps))
            if expected.lower() in txt.lower():
                passed += 1

    elapsed_s = round(time.perf_counter() - t0_all, 2)
    avg_tps = round(sum(total_tps) / max(1, len(total_tps)), 2)
    report = {
        "total_prompts": len(prompts),
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / len(prompts), 1),
        "avg_gen_tps": avg_tps,
        "total_duration_s": elapsed_s,
    }
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--app-url", default=None)
    args = ap.parse_args()
    print(json.dumps(run_100(out_file=Path(r"E:\ThinkFrame-AI\HuggingFace\benchmarks\eval_100.json"), app_url=args.app_url), indent=2))

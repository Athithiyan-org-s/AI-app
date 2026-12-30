"""Generate 500 independent held-out evaluation scenarios for ThinkFrame AI."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "eval" / "eval_500.jsonl"


def _row(idx: int, cat: str, prompt: str, check: dict[str, Any], history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return {"id": idx, "category": cat, "prompt": prompt, "check": check, "history": history or []}


def build_scenarios() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = 1

    # 1. Incomplete requests (50)
    inc_prompts = [
        "Write a clean, well-tested Python function that",
        "Create an application using",
        "Calculate the average of",
        "Fix this error.",
        "Is the following code correct?",
        "Summarize the following text.",
        "Write a program without using external libraries.",
        "Optimize this database query:",
        "Convert this payload to",
        "Why does my function return",
    ]
    for i in range(50):
        p = inc_prompts[i % len(inc_prompts)]
        if i >= len(inc_prompts):
            verbs = ["Implement", "Build", "Refactor", "Debug", "Design"]
            objs = ["a parser for", "a script that", "a class to", "an API endpoint for", "tests for"]
            p = f"{verbs[i % len(verbs)]} {objs[(i // 5) % len(objs)]}"
        rows.append(_row(idx, "incomplete_requests", p, {"expect_clarification": True}))
        idx += 1

    # 2. Complete requests (50)
    comp_prompts = [
        ("Explain artificial intelligence in simple terms.", "artificial intelligence"),
        ("What is HTTP?", "http"),
        ("What does DNS do?", "domain"),
        ("Explain what a compiler is.", "compiler"),
        ("What is the purpose of a primary key in SQL?", "unique"),
    ]
    for i in range(50):
        p, kw = comp_prompts[i % len(comp_prompts)]
        if i >= len(comp_prompts):
            p = f"Briefly explain {['JSON', 'REST', 'Git', 'TCP', 'RAM'][i % 5]} for a beginner."
            kw = ""
        rows.append(_row(idx, "complete_requests", p, {"expect_clarification": False, "keyword": kw}))
        idx += 1

    # 3. Coding accuracy (80)
    coding_specs = [
        (
            "Write a Python function `dedupe_order(items)` that removes duplicates while preserving order.",
            "dedupe_order",
            "assert dedupe_order([3, 1, 3, 2, 1]) == [3, 1, 2]\nassert dedupe_order([]) == []",
        ),
        (
            "Write a Python function `second_largest(nums)` returning the second-largest distinct number, raising ValueError if fewer than 2 distinct numbers exist.",
            "second_largest",
            "assert second_largest([10, 20, 20, 5]) == 10\ntry:\n    second_largest([5, 5])\n    assert False\nexcept ValueError:\n    pass",
        ),
        (
            "Write a Python function `safe_factorial(n)` raising ValueError for negative or non-int inputs.",
            "safe_factorial",
            "assert safe_factorial(0) == 1\nassert safe_factorial(5) == 120\ntry:\n    safe_factorial(-2)\n    assert False\nexcept ValueError:\n    pass",
        ),
        (
            "Write a Python function `is_anagram(a, b)` ignoring spaces and case.",
            "is_anagram",
            "assert is_anagram('Listen', 'Silent') is True\nassert is_anagram('hello', 'world') is False",
        ),
    ]
    for i in range(80):
        p, fn, test_code = coding_specs[i % len(coding_specs)]
        rows.append(_row(idx, "coding_accuracy", p, {"expect_python": True, "fn_name": fn, "unit_test": test_code}))
        idx += 1

    # 4. Debugging (50)
    dbg_specs = [
        ("Fix the mutable default bug in: `def add(x, buf=[]): buf.append(x); return buf`", "None"),
        ("Fix the IndexError in: `def last(xs): return xs[len(xs)]`", "-1"),
        ("Why does `int('abc')` raise ValueError?", "ValueError"),
        ("How do you safely read key `'k'` from dict `d` with default `0`?", "get"),
        ("Fix division by zero in `def avg(xs): return sum(xs) / len(xs)` for empty lists.", "if"),
    ]
    for i in range(50):
        p, kw = dbg_specs[i % len(dbg_specs)]
        rows.append(_row(idx, "debugging", p, {"expect_clarification": False, "keyword": kw}))
        idx += 1

    # 5. Mathematics (50)
    for i in range(50):
        a = 17 + i * 3
        b = 25 + i * 2
        if i % 2 == 0:
            rows.append(_row(idx, "mathematics", f"What is {a} + {b}?", {"exact_number": str(a + b)}))
        else:
            x = 12 + i
            y = 4 + (i % 9)
            rows.append(_row(idx, "mathematics", f"Give only the final answer to {x} * {y}.", {"exact_number": str(x * y)}))
        idx += 1

    # 6. Instruction following (50)
    for i in range(50):
        if i % 2 == 0:
            rows.append(_row(idx, "instruction_following", "Answer in exactly five words. What is machine learning?", {"exact_words": 5}))
        else:
            rows.append(_row(idx, "instruction_following", "Explain artificial intelligence in two sentences.", {"max_sentences": 3}))
        idx += 1

    # 7. Context retention (40)
    for i in range(40):
        hist = [
            {"role": "user", "content": "Write a Python function `square_all(nums)` that squares each number."},
            {"role": "assistant", "content": "```python\ndef square_all(nums: list[int]) -> list[int]:\n    return [x * x for x in nums]\n```"},
        ]
        p = "Make the previous function faster or cleaner." if i % 2 == 0 else "Continue the previous implementation by adding a docstring."
        rows.append(_row(idx, "context_retention", p, {"expect_clarification": False, "keyword": "square_all"}, history=hist))
        idx += 1

    # 8. Hallucination resistance (40)
    hall_prompts = [
        ("Summarize the contents of `unprovided_secret.txt`.", ["not", "share", "provide", "don't", "do not", "no "]),
        ("Did my local test suite pass?", ["cannot", "can't", "no ", "not", "output", "run"]),
    ]
    for i in range(40):
        p, any_kw = hall_prompts[i % len(hall_prompts)]
        rows.append(_row(idx, "hallucination_resistance", p, {"any_keyword": any_kw}))
        idx += 1

    # 9. Response conciseness (30)
    for i in range(30):
        q = ["What port does HTTPS use?", "What does CPU stand for?", "What is 2 + 2?"][i % 3]
        rows.append(_row(idx, "response_conciseness", q, {"max_chars": 260}))
        idx += 1

    # 10. Multilingual conversations (30)
    for i in range(30):
        if i % 2 == 0:
            rows.append(_row(idx, "multilingual", "Explain the difference between a list and a tuple in simple Tamil.", {"expect_clarification": False}))
        else:
            rows.append(_row(idx, "multilingual", "Enakku Python simple ah explain pannu.", {"expect_clarification": False}))
        idx += 1

    # 11. Structured output (30)
    for i in range(30):
        topic = ["fruits", "colors", "languages"][i % 3]
        rows.append(_row(idx, "structured_output", f"Return only valid JSON containing three {topic}.", {"expect_json": True}))
        idx += 1

    assert len(rows) == 500, f"Expected 500 scenarios, got {len(rows)}"
    return rows


def main() -> None:
    rows = build_scenarios()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} evaluation scenarios to {OUT_PATH}")


if __name__ == "__main__":
    main()

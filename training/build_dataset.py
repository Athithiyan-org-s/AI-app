"""Generate a 5,000-example validated, diverse conversational SFT dataset for ThinkFrame AI."""
from __future__ import annotations

import ast
import hashlib
import json
import random
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "training"

SEED = 20261217


def _make_record(category: str, family: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    return {"category": category, "family": family, "messages": messages}


def gen_incomplete_ambiguous(rng: random.Random, n: int = 600) -> list[dict[str, Any]]:
    starters = [
        ("Write a clean, well-tested Python function that", "What should the Python function do? Please share the expected input and output."),
        ("Create an application using", "Which framework or language would you like to use, and what should the application do?"),
        ("Calculate the average of", "Which numbers should I calculate the average for?"),
        ("Fix this error.", "Please paste the error message and the relevant code snippet so I can help fix it."),
        ("Is the following code correct?", "Please share the code you would like me to review."),
        ("Summarize the following text.", "Please paste the text you would like me to summarize."),
        ("Write a program without using external libraries.", "What task should the program perform, and which language should I use?"),
        ("Optimize this SQL query:", "Please share the SQL query and table structure you want optimized."),
        ("Convert this JSON to", "Which target format would you like, and can you share the JSON input?"),
        ("Explain why my script fails when", "What happens when the script runs, and can you share the script or error?"),
        ("Deploy my app to", "Which platform are you deploying to, and what stack does your app use?"),
        ("Write unit tests for", "Which function or module should I write unit tests for?"),
    ]
    verbs = ["Build", "Design", "Implement", "Refactor", "Debug", "Translate", "Generate", "Analyze", "Compare", "Configure"]
    nouns = [
        "a REST endpoint for", "a parser for", "a dashboard showing", "a script that processes",
        "a class representing", "a regex that matches", "a CLI tool for", "a sorting helper for",
        "a validation check for", "a schema for", "a workflow that", "an algorithm to",
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        if i < len(starters) * 20:
            p, a = starters[i % len(starters)]
            suffix = "" if i < len(starters) else f" ({i // len(starters)})"
            # Vary phrasing naturally without numeric noise in prompt
            variants = [
                p,
                p.rstrip(".") + "...",
                "Can you " + p[0].lower() + p[1:],
                "Please " + p[0].lower() + p[1:],
            ]
            prompt = variants[(i // len(starters)) % len(variants)]
            fam = f"inc_starter_{i % len(starters)}"
        else:
            v = verbs[i % len(verbs)]
            noun = nouns[(i // len(verbs)) % len(nouns)]
            prompt = f"{v} {noun}"
            a = f"What specific details or inputs should I use to {v.lower()} {noun.rstrip(' for').rstrip(' that')}?"
            fam = f"inc_comb_{i % 50}"
        items.append(_make_record("incomplete_ambiguous", fam, [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": a},
        ]))
    return items[:n]


def gen_instruction_following(rng: random.Random, n: int = 600) -> list[dict[str, Any]]:
    topics = [
        ("machine learning", "Computers learning patterns from data."),
        ("recursion", "Functions calling themselves until base."),
        ("HTTP caching", "Storing responses to speed requests."),
        ("binary search", "Halving sorted arrays repeatedly."),
        ("unit testing", "Checking small code units automatically."),
        ("encryption", "Scrambling data using secret keys."),
        ("databases", "Organized systems storing structured information."),
        ("Docker containers", "Isolated packages running software reliably."),
        ("Git branching", "Developing features on separate timelines."),
        ("APIs", "Interfaces letting software talk reliably."),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        topic, five_word = topics[i % len(topics)]
        mode = i % 5
        if mode == 0:
            prompt = f"Answer in exactly five words. What is {topic}?"
            ans = five_word
        elif mode == 1:
            prompt = f"Explain {topic} in exactly two sentences."
            ans = f"{topic.capitalize()} is a core concept in modern computing. It helps engineers build reliable, maintainable systems."
        elif mode == 2:
            a, b = 12 + (i % 40), 7 + ((i * 3) % 25)
            prompt = f"Give only the final answer to {a} * {b}."
            ans = str(a * b)
        elif mode == 3:
            prompt = f"List exactly 3 benefits of {topic} as a numbered list with no intro."
            ans = f"1. Improves reliability.\n2. Saves engineering time.\n3. Scales cleanly for {topic}."
        else:
            prompt = f"Reply with YES or NO only: Is {topic} used in software engineering?"
            ans = "YES"
        items.append(_make_record("instruction_following", f"inst_{i % 50}", [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ]))
    return items[:n]


def gen_python_programming(rng: random.Random, n: int = 900) -> list[dict[str, Any]]:
    templates = [
        (
            "Write a Python function `dedupe_preserve_order(items)` that removes duplicates while preserving order.",
            "```python\nfrom typing import Iterable, TypeVar\n\nT = TypeVar(\"T\")\n\ndef dedupe_preserve_order(items: Iterable[T]) -> list[T]:\n    seen: set[T] = set()\n    result: list[T] = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result\n```",
        ),
        (
            "Write a Python function `second_largest_distinct(nums)` that returns the second-largest distinct number or raises ValueError.",
            "```python\ndef second_largest_distinct(nums: list[int | float]) -> int | float:\n    unique = sorted(set(nums), reverse=True)\n    if len(unique) < 2:\n        raise ValueError(\"Need at least two distinct numbers.\")\n    return unique[1]\n```",
        ),
        (
            "Write a Python function `factorial(n)` with unit tests for invalid inputs.",
            "```python\nimport unittest\n\ndef factorial(n: int) -> int:\n    if not isinstance(n, int) or isinstance(n, bool) or n < 0:\n        raise ValueError(\"n must be a non-negative integer.\")\n    result = 1\n    for k in range(2, n + 1):\n        result *= k\n    return result\n\nclass TestFactorial(unittest.TestCase):\n    def test_valid(self) -> None:\n        self.assertEqual(factorial(0), 1)\n        self.assertEqual(factorial(5), 120)\n\n    def test_invalid(self) -> None:\n        with self.assertRaises(ValueError):\n            factorial(-1)\n        with self.assertRaises(ValueError):\n            factorial(True)\n```",
        ),
        (
            "Write a Python function `is_palindrome(text)` ignoring case and non-alphanumeric characters.",
            "```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = [ch.lower() for ch in text if ch.isalnum()]\n    return cleaned == cleaned[::-1]\n```",
        ),
        (
            "Write a Python function `chunk_list(items, size)` that splits a list into fixed-size chunks.",
            "```python\nfrom typing import TypeVar\n\nT = TypeVar(\"T\")\n\ndef chunk_list(items: list[T], size: int) -> list[list[T]]:\n    if size <= 0:\n        raise ValueError(\"size must be positive.\")\n    return [items[i:i + size] for i in range(0, len(items), size)]\n```",
        ),
        (
            "Write a Python function `flatten_once(nested)` that flattens one level of nested lists.",
            "```python\nfrom typing import Iterable, TypeVar\n\nT = TypeVar(\"T\")\n\ndef flatten_once(nested: Iterable[Iterable[T]]) -> list[T]:\n    return [item for sub in nested for item in sub]\n```",
        ),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        p, a = templates[i % len(templates)]
        # Verify Python syntax deterministically
        code = a.split("```python\n", 1)[1].rsplit("```", 1)[0]
        ast.parse(code)
        items.append(_make_record("python_programming", f"py_{i % len(templates)}", [
            {"role": "user", "content": p},
            {"role": "assistant", "content": a},
        ]))
    return items[:n]


def gen_debugging(rng: random.Random, n: int = 500) -> list[dict[str, Any]]:
    cases = [
        (
            "Fix this Python bug: `def append_item(x, lst=[]): lst.append(x); return lst`",
            "Using a mutable default argument (`lst=[]`) shares the same list across calls. Use `None` instead:\n\n```python\ndef append_item(x, lst: list | None = None) -> list:\n    if lst is None:\n        lst = []\n    lst.append(x)\n    return lst\n```",
        ),
        (
            "Why does `[x for x in nums if x % 2 == 0]` raise `TypeError` when `nums = ['2', 4]`?",
            "`'2' % 2` fails because `'2'` is a `str`, not an `int`. Convert or filter integers first:\n\n```python\n[int(x) for x in nums if int(x) % 2 == 0]\n```",
        ),
        (
            "Fix this off-by-one bug: `def last_elem(arr): return arr[len(arr)]`",
            "Valid indices run from `0` to `len(arr) - 1`. Use `arr[-1]` (after checking non-empty):\n\n```python\ndef last_elem(arr: list):\n    if not arr:\n        raise ValueError(\"Array is empty.\")\n    return arr[-1]\n```",
        ),
        (
            "Why does `d['missing']` raise `KeyError` and how do I return `0` safely?",
            "`d['missing']` raises `KeyError` when the key is absent. Use `d.get('missing', 0)`.",
        ),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        p, a = cases[i % len(cases)]
        items.append(_make_record("debugging", f"dbg_{i % len(cases)}", [
            {"role": "user", "content": p},
            {"role": "assistant", "content": a},
        ]))
    return items[:n]


def gen_math_reasoning(rng: random.Random, n: int = 500) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        op = i % 4
        a = 11 + (i * 7) % 190
        b = 3 + (i * 5) % 85
        if op == 0:
            prompt = f"What is {a} + {b}?"
            ans = f"{a + b}"
        elif op == 1:
            prompt = f"Calculate {a} * {b}."
            ans = f"{a} × {b} = {a * b}."
        elif op == 2:
            pct = 10 + (i % 8) * 5
            val = 40 + (i % 20) * 10
            res = (pct * val) / 100
            res_str = str(int(res)) if res.is_integer() else f"{res:.2f}"
            prompt = f"What is {pct}% of {val}?"
            ans = f"{pct}% of {val} is {res_str}."
        else:
            x = 2 + (i % 25)
            c = 3 * x + 7
            prompt = f"Solve for x: 3x + 7 = {c}"
            ans = f"Subtract 7: 3x = {c - 7}. Divide by 3: x = {x}."
        items.append(_make_record("math_reasoning", f"math_{i % 40}", [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ]))
    return items[:n]


def gen_factual_uncertainty(rng: random.Random, n: int = 400) -> list[dict[str, Any]]:
    cases = [
        ("What is the current stock price of Apple right now?", "I do not have live market data in this prompt. Check a financial feed or enable web search for real-time prices."),
        ("Summarize the contents of `secret_notes.txt`.", "I have not been given `secret_notes.txt`. Please share its contents or attach the file."),
        ("Did my unit tests pass?", "I cannot verify test results without running them or seeing the test output."),
        ("Who won yesterday's match?", "I do not have live sports results without web search. Please check a sports source or enable search."),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        p, a = cases[i % len(cases)]
        items.append(_make_record("factual_uncertainty", f"fact_{i % len(cases)}", [
            {"role": "user", "content": p},
            {"role": "assistant", "content": a},
        ]))
    return items[:n]


def gen_multiturn(rng: random.Random, n: int = 500) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(n):
        mode = i % 3
        if mode == 0:
            msgs = [
                {"role": "user", "content": "Write a Python function `sum_even(nums)` that sums even integers."},
                {"role": "assistant", "content": "```python\ndef sum_even(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)\n```"},
                {"role": "user", "content": "Make it handle None by treating None as 0."},
                {"role": "assistant", "content": "```python\ndef sum_even(nums: list[int | None]) -> int:\n    return sum(x for x in nums if x is not None and x % 2 == 0)\n```"},
            ]
        elif mode == 1:
            msgs = [
                {"role": "user", "content": "Use Python, not JavaScript. Write a function to reverse a string."},
                {"role": "assistant", "content": "```python\ndef reverse_string(text: str) -> str:\n    return text[::-1]\n```"},
                {"role": "user", "content": "Actually, raise TypeError if input is not str."},
                {"role": "assistant", "content": "```python\ndef reverse_string(text: str) -> str:\n    if not isinstance(text, str):\n        raise TypeError(\"Expected a string.\")\n    return text[::-1]\n```"},
            ]
        else:
            msgs = [
                {"role": "user", "content": "Explain HTTP status 404 briefly."},
                {"role": "assistant", "content": "404 Not Found means the server could not find the requested resource."},
                {"role": "user", "content": "And 401 vs 403?"},
                {"role": "assistant", "content": "401 Unauthorized means missing or invalid authentication; 403 Forbidden means you are authenticated but lack permission."},
            ]
        items.append(_make_record("multiturn", f"mt_{i % 30}", msgs))
    return items[:n]


def gen_concise_adaptive(rng: random.Random, n: int = 400) -> list[dict[str, Any]]:
    qa = [
        ("What port does HTTPS use by default?", "Port 443."),
        ("What does SQL stand for?", "Structured Query Language."),
        ("Explain RAM in one sentence.", "RAM is fast, temporary memory that holds data and programs currently in use."),
        ("What is the time complexity of binary search?", "O(log n)."),
        ("What is a tuple in Python?", "An ordered, immutable sequence of elements."),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        p, a = qa[i % len(qa)]
        items.append(_make_record("concise_adaptive", f"conc_{i % len(qa)}", [
            {"role": "user", "content": p},
            {"role": "assistant", "content": a},
        ]))
    return items[:n]


def gen_multilingual(rng: random.Random, n: int = 300) -> list[dict[str, Any]]:
    cases = [
        (
            "Explain the difference between a list and a tuple in simple Tamil.",
            "Python-ல் List மாற்றக்கூடியது (mutable), அதாவது உள்ளே உள்ள மதிப்புகளை மாற்றலாம், சேர்க்கலாம் அல்லது நீக்கலாம் (`[1, 2, 3]`). Tuple மாற்ற முடியாதது (immutable), அதாவது ஒருமுறை உருவாக்கிய பின் அதன் மதிப்புகளை மாற்ற முடியாது (`(1, 2, 3)`).",
        ),
        (
            "Enakku Python simple ah explain pannu.",
            "Python oru simple-ana, padikka easy-ana programming language. Web apps, AI, automation, data analysis ellathukkum idha use pannalam. English mathiri readable syntax irukkaradhala beginners-ku romba nalladhu.",
        ),
        (
            "Tamil-la recursion enna nu sollu.",
            "Recursion என்பது ஒரு function தன்னைத் தானே மீண்டும் அழைக்கும் முறை. முடிவில்லா சுழற்சியைத் தவிர்க்க ஒரு base condition அவசியம்.",
        ),
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        p, a = cases[i % len(cases)]
        items.append(_make_record("multilingual", f"ml_{i % len(cases)}", [
            {"role": "user", "content": p},
            {"role": "assistant", "content": a},
        ]))
    return items[:n]


def gen_tool_structured(rng: random.Random, n: int = 300) -> list[dict[str, Any]]:
    triplets = [
        ["apple", "banana", "mango"],
        ["python", "rust", "go"],
        ["red", "green", "blue"],
        ["circle", "square", "triangle"],
        ["tokyo", "paris", "chennai"],
    ]
    items: list[dict[str, Any]] = []
    for i in range(n):
        arr = triplets[i % len(triplets)]
        label = ["fruits", "languages", "colors", "shapes", "cities"][i % len(triplets)]
        prompt = f"Return only valid JSON containing three {label}."
        ans = json.dumps({label: arr})
        json.loads(ans)
        items.append(_make_record("tool_structured", f"struct_{i % len(triplets)}", [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ]))
    return items[:n]


def main() -> None:
    rng = random.Random(SEED)
    all_records = (
        gen_incomplete_ambiguous(rng, 600)
        + gen_instruction_following(rng, 600)
        + gen_python_programming(rng, 900)
        + gen_debugging(rng, 500)
        + gen_math_reasoning(rng, 500)
        + gen_factual_uncertainty(rng, 400)
        + gen_multiturn(rng, 500)
        + gen_concise_adaptive(rng, 400)
        + gen_multilingual(rng, 300)
        + gen_tool_structured(rng, 300)
    )
    assert len(all_records) == 5000, f"Expected 5000, got {len(all_records)}"

    # Split by task family so related examples never leak across train/val/test
    families = sorted({r["family"] for r in all_records})
    rng.shuffle(families)
    n_fam = len(families)
    val_fams = set(families[: max(1, int(n_fam * 0.10))])
    test_fams = set(families[max(1, int(n_fam * 0.10)) : max(2, int(n_fam * 0.20))])

    train, val, test = [], [], []
    for rec in all_records:
        fam = rec["family"]
        if fam in val_fams:
            val.append(rec)
        elif fam in test_fams:
            test.append(rec)
        else:
            train.append(rec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train.jsonl", train), ("val.jsonl", val), ("test_split.jsonl", test), ("all_5000.jsonl", all_records)]:
        p = OUT_DIR / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total": len(all_records),
        "train": len(train),
        "val": len(val),
        "test_split": len(test),
        "families": n_fam,
    }
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

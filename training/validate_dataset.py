"""Validate ThinkFrame AI SFT datasets for schema, syntax, secrets, duplicates, and leakage."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "training"

_CODE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)")


def validate_jsonl(path: Path) -> dict[str, Any]:
    errors: list[str] = []
    categories: Counter[str] = Counter()
    families: set[str] = set()
    hashes: Counter[str] = Counter()
    total = 0

    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        total += 1
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON ({exc})")
            continue

        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"Line {idx}: messages must have >= 2 turns")
            continue

        expected_role = "user"
        for m in msgs:
            role = m.get("role")
            content = m.get("content", "")
            if role != expected_role or not isinstance(content, str) or not content.strip():
                errors.append(f"Line {idx}: invalid role/content ordering ({role})")
                break
            if _SECRET_RE.search(content):
                errors.append(f"Line {idx}: potential secret detected")
            expected_role = "assistant" if expected_role == "user" else "user"

        last_assistant = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else ""
        if not last_assistant:
            errors.append(f"Line {idx}: conversation must end with assistant")
        if last_assistant.count("```") % 2 == 1:
            errors.append(f"Line {idx}: unclosed code fence")

        for code in _CODE_RE.findall(last_assistant):
            try:
                ast.parse(code)
            except SyntaxError as exc:
                errors.append(f"Line {idx}: Python syntax error ({exc.msg})")

        if rec.get("category") == "tool_structured":
            try:
                json.loads(last_assistant)
            except json.JSONDecodeError:
                errors.append(f"Line {idx}: invalid structured JSON output")

        categories[rec.get("category", "unknown")] += 1
        if rec.get("family"):
            families.add(str(rec["family"]))
        h = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()
        hashes[h] += 1

    unique_count = len(hashes)
    return {
        "file": path.name,
        "total": total,
        "unique_conversations": unique_count,
        "categories": dict(categories),
        "families": families,
        "errors": errors,
    }


def main() -> None:
    reports = {}
    fams: dict[str, set[str]] = {}
    for name in ("train.jsonl", "val.jsonl", "test_split.jsonl", "all_5000.jsonl"):
        p = DATA_DIR / name
        if not p.exists():
            raise FileNotFoundError(f"Missing dataset file: {p}")
        rep = validate_jsonl(p)
        fams[name] = rep.pop("families")
        reports[name] = rep

    leak_train_val = sorted(fams["train.jsonl"] & fams["val.jsonl"])
    leak_train_test = sorted(fams["train.jsonl"] & fams["test_split.jsonl"])
    leak_val_test = sorted(fams["val.jsonl"] & fams["test_split.jsonl"])

    result = {
        "reports": reports,
        "leakage": {
            "train_val": len(leak_train_val),
            "train_test": len(leak_train_test),
            "val_test": len(leak_val_test),
        },
        "ok": all(len(r["errors"]) == 0 for r in reports.values()) and not (leak_train_val or leak_train_test or leak_val_test),
    }
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

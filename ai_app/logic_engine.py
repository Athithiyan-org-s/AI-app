"""Deterministic constraint-satisfaction and logical verification engine for ThinkFrame AI."""
from __future__ import annotations

import itertools
import re
from typing import Any


def _extract_ordering_entities(text: str) -> list[str]:
    """Extract single-letter or named entities in ordering puzzles."""
    # Look for explicit list like "Five people A, B, C, D, E" or "Alice, Bob, Charlie"
    m_caps = re.search(r"\b(?:people|persons|students|runners|items|tasks|boxes|friends)\s+([A-Z](?:\s*,\s*[A-Z]){1,6}(?:\s*,?\s*and\s+[A-Z])?)", text)
    if m_caps:
        return re.findall(r"[A-Z]", m_caps.group(1))
    m_names = re.search(
        r"\b([A-Z][a-z]+(?:\s*,\s*[A-Z][a-z]+){1,5}\s*(?:,\s*)?and\s+[A-Z][a-z]+)\b",
        text,
    )
    if m_names:
        raw = m_names.group(1)
        names = [n.strip() for n in re.split(r",|\band\b", raw) if n.strip()]
        if 2 <= len(names) <= 7:
            return names
    return []


def solve_ordering_puzzle(prompt: str) -> dict[str, Any] | None:
    """Solve deterministic linear ordering / ranking puzzles via exhaustive permutation verification."""
    entities = _extract_ordering_entities(prompt or "")
    if len(entities) < 3 or len(entities) > 7:
        return None

    low = prompt.lower()
    # Check if this is actually an ordering/ranking/seating puzzle
    if not re.search(r"\b(?:before|after|earlier|later|taller|shorter|faster|slower|higher|lower|first|last|position|rank|order|line|row)\b", low):
        return None

    constraints: list[tuple[str, tuple[Any, ...]]] = []
    ent_map = {e.lower(): e for e in entities}
    ent_pat = "|".join(re.escape(e.lower()) for e in sorted(entities, key=len, reverse=True))

    # Pattern: X is before/earlier/faster/taller/higher than Y  -> pos(X) < pos(Y)
    for m in re.finditer(rf"\b({ent_pat})\b\s+(?:is\s+|was\s+|finished\s+|arrived\s+)?(?:immediately\s+)?(?:before|earlier\s+than|ahead\s+of|faster\s+than|taller\s+than|higher\s+than|older\s+than)\s+\b({ent_pat})\b", low):
        a, b = ent_map[m.group(1)], ent_map[m.group(2)]
        if a != b:
            imm = "immediately" in m.group(0)
            constraints.append(("adj_before" if imm else "before", (a, b)))

    # Pattern: X is after/later/slower/shorter/lower than Y -> pos(X) > pos(Y)
    for m in re.finditer(rf"\b({ent_pat})\b\s+(?:is\s+|was\s+|finished\s+|arrived\s+)?(?:immediately\s+)?(?:after|later\s+than|behind|slower\s+than|shorter\s+than|lower\s+than|younger\s+than)\s+\b({ent_pat})\b", low):
        a, b = ent_map[m.group(1)], ent_map[m.group(2)]
        if a != b:
            imm = "immediately" in m.group(0)
            constraints.append(("adj_before" if imm else "before", (b, a)))

    # Pattern: X is not first / not last / is first / is last / is at position k
    for m in re.finditer(rf"\b({ent_pat})\b\s+(?:is\s+|was\s+)?(not\s+)?(first|last)\b", low):
        a = ent_map[m.group(1)]
        neg = bool(m.group(2))
        pos = 0 if m.group(3) == "first" else len(entities) - 1
        constraints.append(("neq_pos" if neg else "eq_pos", (a, pos)))

    for m in re.finditer(rf"\b({ent_pat})\b\s+(?:is\s+|was\s+)?(not\s+)?(?:in\s+)?(?:position|place|rank)\s+(\d+)\b", low):
        a = ent_map[m.group(1)]
        neg = bool(m.group(2))
        pos = int(m.group(3)) - 1
        if 0 <= pos < len(entities):
            constraints.append(("neq_pos" if neg else "eq_pos", (a, pos)))

    if not constraints:
        return None

    valid_orders: list[tuple[str, ...]] = []
    for perm in itertools.permutations(entities):
        idx = {e: i for i, e in enumerate(perm)}
        ok = True
        for kind, args in constraints:
            if kind == "before" and not (idx[args[0]] < idx[args[1]]):
                ok = False
                break
            if kind == "adj_before" and not (idx[args[0]] + 1 == idx[args[1]]):
                ok = False
                break
            if kind == "eq_pos" and idx[args[0]] != args[1]:
                ok = False
                break
            if kind == "neq_pos" and idx[args[0]] == args[1]:
                ok = False
                break
        if ok:
            valid_orders.append(perm)
            if len(valid_orders) > 20:
                break

    if not valid_orders:
        return {
            "ok": True,
            "kind": "ordering",
            "satisfiable": False,
            "unique": False,
            "solutions": [],
            "summary": "Contradiction detected: no ordering satisfies all extracted constraints.",
        }

    unique = len(valid_orders) == 1
    shown = [" -> ".join(o) for o in valid_orders[:5]]
    return {
        "ok": True,
        "kind": "ordering",
        "satisfiable": True,
        "unique": unique,
        "solution_count": len(valid_orders),
        "solutions": shown,
        "summary": (
            f"Unique valid ordering: {shown[0]}"
            if unique
            else f"Multiple valid orderings exist ({len(valid_orders)}+): {'; '.join(shown[:3])}"
        ),
    }


def evaluate_logic(prompt: str) -> dict[str, Any] | None:
    """Run deterministic constraint/logic analysis when a structured puzzle is detected."""
    res = solve_ordering_puzzle(prompt)
    if res is not None:
        return res
    return None

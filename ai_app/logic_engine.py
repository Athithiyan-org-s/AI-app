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
    prompt = re.sub(r"(?i)\b(?:sits?|stands?|comes?|is sitting|is standing)\s+", "is ", prompt or "")
    prompt = re.sub(r"(?i)\b(?:somewhere|anywhere)\s+", "", prompt)
    prompt = re.sub(r"(?i)\b(?:directly|just)\s+", "immediately ", prompt)
    prompt = re.sub(r"(?i)\b(?:to the )?left of\b", "before", prompt)
    prompt = re.sub(r"(?i)\b(?:to the )?right of\b", "after", prompt)
    prompt = re.sub(r"(?i)\b(immediately )?follows\b",lambda m:(m[1] or "")+"after",prompt)
    prompt = re.sub(r"(?i)\b(immediately )?precedes\b",lambda m:(m[1] or "")+"before",prompt)
    entities = _extract_ordering_entities(prompt)
    if not entities:
        listing = re.search(r"\b[A-Z](?:,\s*[A-Z]){1,5},?\s+and\s+[A-Z]\b",prompt)
        if listing:
            entities = re.findall(r"[A-Z]",listing[0])
    if not entities:
        pairs = re.findall(r"\b([A-Z])\s+(?:is\s+)?(?:not\s+)?(?:immediately\s+)?(?:before|after|adjacent to|next to|beside)\s+([A-Z])\b",prompt)
        if pairs and not re.search(r"(?i)\b(?:people|persons|students|runners|items|tasks|boxes|friends)\b",prompt):
            entities = list(dict.fromkeys(x for pair in pairs for x in pair))
    if not 2<=len(entities)<=7 or len(set(entities))!=len(entities):
        return None

    low = prompt.lower()
    # Check if this is actually an ordering/ranking/seating puzzle
    if not re.search(r"\b(?:before|after|earlier|later|adjacent|beside|between|next to|taller|shorter|faster|slower|higher|lower|first|last|position|rank|order|line|row)\b", low):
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

    for m in re.finditer(rf"\b({ent_pat})\s+(?:is\s+)?(not\s+)?(?:adjacent to|next to|beside)\s+({ent_pat})\b",low):
        constraints.append(("apart" if m[2] else "adjacent",(ent_map[m[1]],ent_map[m[3]])))
    for m in re.finditer(rf"\b({ent_pat})\s+(?:is\s+)?(not\s+)?between\s+({ent_pat})\s+and\s+({ent_pat})\b",low):
        constraints.append(("outside" if m[2] else "between",(ent_map[m[1]],ent_map[m[3]],ent_map[m[4]])))
    for m in re.finditer(rf"\b({ent_pat})\s+(?:is\s+)?not\s+(before|after)\s+({ent_pat})\b",low):
        a,b=ent_map[m[1]],ent_map[m[3]]
        constraints.append(("before",(b,a) if m[2]=="before" else (a,b)))
    if not constraints or re.search(r"\b(?:either|unless|if|or|exactly \d+ (?:places|positions))\b",low):
        return None

    # Do not certify an arrangement if relational clauses were silently ignored.
    relations = re.findall(r"\b(?:before|after|next to|beside|adjacent to|between|first|last|position)\b",low)
    if len(relations)>len(constraints) or re.search(r"\b(?:not immediately|opposite|second|third|fourth|fifth|two seats)\b",low):
        return None

    valid_orders: list[tuple[str, ...]] = []
    for perm in itertools.permutations(entities):
        idx = {e: i for i, e in enumerate(perm)}
        ok = True
        for kind, args in constraints:
            if kind in ("adjacent","apart") and (abs(idx[args[0]]-idx[args[1]])==1)!=(kind=="adjacent"):
                ok=False
                break
            if kind in ("between","outside"):
                x,y,z=map(idx.get,args)
                if (min(y,z)<x<max(y,z))!=(kind=="between"):
                    ok=False
                    break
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
    explanations = {"before":"precedes", "adj_before":"is immediately before",
                    "adjacent":"is adjacent to", "apart":"is not adjacent to"}
    checks = [f"{args[0]} {explanations[kind]} {args[1]}" for kind,args in constraints if kind in explanations]
    detail = ". " + "; ".join(checks) + "." if checks and re.search(r"(?i)\b(?:explain|why|justify)\b",prompt) else ""
    return {
        "ok": True,
        "kind": "ordering",
        "satisfiable": True,
        "unique": unique,
        "solution_count": len(valid_orders),
        "solutions": shown,
        "summary": (
            f"Unique valid ordering: {shown[0]}{detail}"
            if unique
            else f"Multiple valid orderings exist ({len(valid_orders)}): {'; '.join(shown[:3])}"
        ),
    }


def evaluate_logic(prompt: str) -> dict[str, Any] | None:
    """Run deterministic constraint/logic analysis when a structured puzzle is detected."""
    res = solve_assignment(prompt) or solve_ordering_puzzle(prompt)
    if res is not None:
        return res
    return None


def solve_assignment(prompt: str):
    """Bounded one-to-one assignments. Decline unknown constraints."""
    if len(prompt)>1800:
        return None
    spec = re.fullmatch(r"(?is)\s*(?:assign|match)\s+([\w ,]+?)\s+to\s+([\w ,]+?)[.:;\n]\s*(.+)",prompt)
    if not spec:
        return None
    def items(part):
        return [s.strip() for s in re.split(r",\s*(?:and\s+)?|\s+and\s+",part,flags=re.I)]
    people, choices = items(spec[1]), items(spec[2])
    size = len(people)
    if not (2<=size<=7 and len(choices)==size and len(set(choices))==len(set(people))==size):
        return None
    possible = {p:set(choices) for p in people}
    for line in re.split(r"[.;\n]+",spec[3].strip(" .")):
        rule = re.fullmatch(r"\s*(\w+)\s*(is not|cannot have|is|has|!=|=)\s+([\w ]+?)\s*",line,re.I)
        if not rule or rule[1] not in possible or rule[3] not in choices:
            return None
        if rule[2].lower() in ("is","has","="):
            possible[rule[1]].intersection_update([rule[3]])
        else:
            possible[rule[1]].discard(rule[3])
    valid = [order for order in itertools.permutations(choices)
             if all(v in possible[p] for p,v in zip(people,order))]
    summary = "The constraints contradict each other."
    if valid:
        sample = ", ".join(f"{p} = {v}" for p,v in zip(people,valid[0]))
        summary = ("Unique assignment: " if len(valid)==1 else
                   f"Insufficient constraints for uniqueness ({len(valid)} solutions). One assignment: ") + sample
    return dict(ok=True,kind="assignment",satisfiable=bool(valid),unique=len(valid)==1,
                solution_count=len(valid),summary=summary)

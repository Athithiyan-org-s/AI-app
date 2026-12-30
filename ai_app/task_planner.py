"""Dynamic task decomposition and multi-part requirement coverage."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


_NUMBERED_LINE_RE = re.compile(r"^\s*(?:(\d{1,2})[.)]|([A-Za-z])[.)]|[-*]\s+(?:Task|Part|Question|Step)\s+\d+)\s+(.+)$", re.MULTILINE)
_REQ_FUNC_RE = re.compile(
    r"\b(?:implement|write|create|define)\s+(?:a\s+|an\s+|the\s+)?(?:python\s+|async\s+)?(?:function|method|class)\s+(?:called\s+|named\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?",
    re.IGNORECASE,
)


@dataclass
class Subtask:
    index: int
    label: str
    text: str
    completed: bool = False


@dataclass
class TaskPlan:
    subtasks: list[Subtask] = field(default_factory=list)
    required_symbols: list[str] = field(default_factory=list)
    is_multipart: bool = False
    recommended_budget: int = 0


def decompose_prompt(prompt: str, base_budget: int = 512) -> TaskPlan:
    text = (prompt or "").strip()
    subtasks: list[Subtask] = []

    matches = list(_NUMBERED_LINE_RE.finditer(text))
    if len(matches) >= 2:
        for i, m in enumerate(matches, start=1):
            label = m.group(1) or m.group(2) or str(i)
            body = (m.group(3) or "").strip()
            if body:
                subtasks.append(Subtask(index=i, label=label, text=body))
    else:
        # Check for multiple distinct questions separated by '?'
        q_parts = [p.strip() for p in re.split(r"\?\s+", text) if len(p.strip()) > 12]
        if text.endswith("?") and len(q_parts) >= 2:
            for i, qp in enumerate(q_parts, start=1):
                subtasks.append(Subtask(index=i, label=str(i), text=qp + "?"))

    req_symbols = []
    for m in _REQ_FUNC_RE.finditer(text):
        sym = m.group(1)
        if sym and sym.lower() not in ("that", "which", "with", "from") and sym not in req_symbols:
            req_symbols.append(sym)

    is_multi = len(subtasks) >= 2
    rec_budget = base_budget
    if is_multi:
        rec_budget = min(3072, max(base_budget, 320 * len(subtasks)))

    return TaskPlan(
        subtasks=subtasks,
        required_symbols=req_symbols,
        is_multipart=is_multi,
        recommended_budget=rec_budget,
    )


def build_decomposition_guidance(plan: TaskPlan) -> str:
    if not plan.is_multipart:
        return ""
    lines = ["MULTI-PART TASK PLAN (address EVERY item completely in order; do not skip later items):"]
    for st in plan.subtasks[:12]:
        lines.append(f"- Item {st.label}: {st.text[:160]}")
    return "\n".join(lines)


def check_subtask_coverage(plan: TaskPlan, response: str) -> list[str]:
    if not plan.is_multipart or not response:
        return []
    low = response.lower()
    missing: list[str] = []
    for st in plan.subtasks:
        label_pat = re.compile(rf"(?:^|\n|\s)(?:#+\s*)?(?:item|part|question|step)?\s*{re.escape(st.label)}[.):\s]", re.IGNORECASE)
        if label_pat.search(response):
            continue
        keywords = [w for w in re.findall(r"[a-zA-Z]{4,}", st.text.lower()) if w not in ("what", "which", "where", "when", "explain", "write", "create", "calculate", "solve", "that", "this", "with", "from", "your")]
        hits = sum(1 for k in set(keywords[:6]) if k in low)
        if len(keywords) >= 2 and hits >= 3:
            continue
        missing.append(st.label)
    return missing

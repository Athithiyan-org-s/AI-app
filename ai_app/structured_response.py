"""Versioned native structured response schema, parser, and validator for ThinkFrame AI."""
from __future__ import annotations

import json
import math
import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"

BlockType = Literal[
    "text",
    "markdown",
    "code",
    "writing_artifact",
    "table",
    "math",
    "chart",
    "calculator",
    "checklist",
    "timeline",
    "image",
    "file",
    "citation",
    "tool_result",
]


class ResponseBlock(BaseModel):
    id: str
    type: BlockType
    sequence: int = 0
    title: str | None = None
    language: str | None = None
    content: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class StructuredResponse(BaseModel):
    response_id: str
    schema_version: str = SCHEMA_VERSION
    status: Literal["streaming", "completed", "interrupted", "cancelled", "failed"] = "completed"
    blocks: list[ResponseBlock] = Field(default_factory=list)


_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*([a-zA-Z0-9_+-]{0,32})\s*$")


def _stable_block_id(response_id: str, seq: int) -> str:
    return f"{response_id}:b{seq}"


_CALCULATORS = {
    "emi":{"principal","rate","months"}, "discount":{"price","discount"},
    "compound_interest":{"principal","rate","years","compounds_per_year"},
    "percentage":{"part","total"}, "bmi":{"height_cm","weight_kg"},
}


def valid_component(lang, spec):
    def label(value):
        return isinstance(value,str) and 0 < len(value.strip()) <= 100

    def number(value):
        return type(value) in (int,float) and abs(value) <= 1e15 and math.isfinite(value)

    if not isinstance(spec,dict) or ("title" in spec and not label(spec["title"])):
        return False
    if lang == "thinkframe-chart":
        rows = spec.get("data")
        kind = spec.get("chart","bar")
        return (kind in ("bar","line","pie") and isinstance(rows,list) and 1 <= len(rows) <= 24
                and all(isinstance(r,dict) and label(r.get("label")) and number(r.get("value"))
                        and (kind != "pie" or r["value"] > 0) for r in rows)
                and (kind=="bar" or len(rows)>1))
    if lang == "thinkframe-checklist":
        items = spec.get("items")
        return isinstance(items,list) and 1 <= len(items) <= 40 and all(
            label(it) or isinstance(it,dict) and label(it.get("label") or it.get("text"))
            and isinstance(it.get("done",False),bool) for it in items)
    if lang != "thinkframe-widget" or not isinstance(spec.get("calculator"),str):
        return False
    allowed = _CALCULATORS.get(spec["calculator"])
    fields = spec.get("fields")
    if not allowed or not isinstance(fields,list) or not 1 <= len(fields) <= len(allowed):
        return False
    keys = set()
    for field in fields:
        if not isinstance(field,dict) or not label(field.get("key")) or field["key"] not in allowed:
            return False
        if "label" in field and not label(field["label"]):
            return False
        if any(not number(field[k]) for k in ("default","min","max","step") if k in field):
            return False
        keys.add(field["key"])
    return len(keys)==len(fields)


def calculator_request(prompt):
    """Handle an explicit request for a built-in tool, never a coding or advice request."""
    match = re.fullmatch(
        r"(?i)(?:please )?(?:(?:give me|show me|open|make|create|show|use) )?"
        r"(?:(?:a|an) )?(?:interactive )?(compound interest|emi|loan emi|percentage|discount) calculator[.!?]*",
        prompt.strip())
    if not match:
        return None
    kind = match[1].lower().replace("loan ", "").replace(" ", "_")
    labels = {"principal":"Principal", "rate":"Annual rate (%)", "months":"Months",
              "price":"Original price", "discount":"Discount (%)", "part":"Part", "total":"Total",
              "years":"Years", "compounds_per_year":"Compounding periods per year"}
    fields = [{"key": key, "label": label} for key, label in labels.items() if key in _CALCULATORS[kind]]
    title = ("EMI" if kind == "emi" else kind.replace("_"," ").title()) + " Calculator"
    return {"calculator":kind, "title":title, "fields":fields}


def csv_chart(prompt):
    """Render only an explicit two-column chart without inferring labels or units."""
    import csv
    import io
    task, _, data = prompt.strip().partition("\n")
    match = re.fullmatch(r"(?i)(?:please )?(?:create|make|draw|plot|show) (?:a )?"
                         r"(bar|line|pie) chart from (?:this|the following) csv[.:]?",task.strip())
    if not match:
        return None
    if data.startswith("\nFile: "):
        name, _, data = data[1:].partition("\n")
        if not name.lower().endswith(".csv") or "\n\nFile: " in data:
            return None
    try:
        grid = list(csv.reader(io.StringIO(data), strict=True))
        if not 2 <= len(grid) <= 25 or any(len(row)!=2 for row in grid):
            return None
        if not all(cell.strip() for cell in grid[0]):
            return None
        spec = {"chart":match[1].lower(),"title":f"{grid[0][1]} by {grid[0][0]}",
                "data":[{"label":k,"value":float(v)} for k,v in grid[1:]]}
    except (csv.Error,ValueError):
        return None
    if not valid_component("thinkframe-chart",spec):
        return None
    fence = chr(96)*3
    return fence+"thinkframe-chart\n"+json.dumps(spec,ensure_ascii=False)+"\n"+fence


def parse_response_blocks(
    raw_text: str,
    *,
    response_id: str | None = None,
    status: Literal["streaming", "completed", "interrupted", "cancelled", "failed"] = "completed",
    writing_ranges: list[tuple[int, int]] | None = None,
) -> StructuredResponse:
    """Convert raw model output into validated, versioned ResponseBlocks with safe fallback."""
    rid = response_id or uuid.uuid4().hex[:12]
    lines = (raw_text or "").replace("\r\n", "\n").split("\n")
    blocks: list[ResponseBlock] = []
    md_buf: list[str] = []
    seq = 0

    def flush_md() -> None:
        nonlocal seq
        txt = "\n".join(md_buf).strip()
        md_buf.clear()
        if not txt:
            return
        blocks.append(ResponseBlock(
            id=_stable_block_id(rid, seq),
            type="markdown",
            sequence=seq,
            content=txt,
        ))
        seq += 1

    i = 0
    while i < len(lines):
        line = lines[i]
        m = _FENCE_OPEN_RE.match(line)
        if not m:
            md_buf.append(line)
            i += 1
            continue

        flush_md()
        fence_char = m.group(1)[0]
        fence_len = len(m.group(1))
        lang = (m.group(2) or "").lower()
        close_re = re.compile(rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$")
        nested_open_re = re.compile(rf"^\s*{re.escape(fence_char)}{{3,}}\s*[a-zA-Z0-9_+-]+\s*$")
        is_writing = lang in ("writing", "thinkframe-writing", "prompt")

        body_lines: list[str] = []
        i += 1
        if is_writing:
            first_line = i
            depth = 1
            while i < len(lines):
                cur = lines[i]
                if nested_open_re.match(cur):
                    depth += 1
                    body_lines.append(cur)
                    i += 1
                elif close_re.match(cur):
                    depth -= 1
                    i += 1
                    if depth == 0:
                        break
                    body_lines.append(cur)
                else:
                    body_lines.append(cur)
                    i += 1
            raw_body = "\n".join(body_lines).strip()
            if raw_body:
                if writing_ranges is not None and depth == 0:
                    writing_ranges.append((first_line, i - 1))
                first_non_empty = next((l.strip() for l in body_lines if l.strip()), "")
                title = "Development Prompt" if lang == "prompt" else "Writing Artifact"
                if re.match(r"^#{1,3}\s+", first_non_empty):
                    title = re.sub(r"^#{1,3}\s+", "", first_non_empty).replace("**", "").strip()[:80] or title
                blocks.append(ResponseBlock(
                    id=_stable_block_id(rid, seq),
                    type="writing_artifact",
                    sequence=seq,
                    title=title,
                    content=raw_body,
                    payload={"artifact_id": _stable_block_id(rid, seq), "format": "markdown"},
                ))
                seq += 1
            continue

        while i < len(lines) and not close_re.match(lines[i]):
            body_lines.append(lines[i])
            i += 1
        if i < len(lines):
            i += 1

        code_text = "\n".join(body_lines)
        if not lang and not code_text.strip():
            continue

        # Validate structured widget blocks with safe Markdown/code fallback
        if lang in ("thinkframe-widget", "thinkframe-chart", "thinkframe-checklist"):
            try:
                parsed = json.loads(code_text)
                if valid_component(lang, parsed):
                    btype: BlockType = (
                        "chart" if lang == "thinkframe-chart"
                        else "checklist" if lang == "thinkframe-checklist"
                        else "calculator"
                    )
                    blocks.append(ResponseBlock(
                        id=_stable_block_id(rid, seq),
                        type=btype,
                        sequence=seq,
                        title=str(parsed.get("title") or "") or None,
                        content=code_text,
                        payload=parsed,
                    ))
                    seq += 1
                    continue
            except Exception:
                pass  # Fall back safely to code block

        blocks.append(ResponseBlock(
            id=_stable_block_id(rid, seq),
            type="code",
            sequence=seq,
            language=lang or "text",
            content=code_text,
        ))
        seq += 1

    flush_md()
    return StructuredResponse(response_id=rid, schema_version=SCHEMA_VERSION, status=status, blocks=blocks)

def revise_writing(source: str, original: str, updated: str, index: int | None = None) -> str:
    """Use the renderer’s fence rules, including nested code, and reject stale edits."""
    spans: list[tuple[int, int]] = []
    source = source.replace("\r\n", "\n")
    parse_response_blocks(source, writing_ranges=spans)
    lines = source.split("\n")
    matches = [(a, b) for n, (a, b) in enumerate(spans)
               if (index is None or n == index) and "\n".join(lines[a:b]).strip() == original.strip()]
    if len(matches) != 1 or not original.strip() or not updated.strip():
        raise ValueError("The draft is empty, ambiguous or has changed.")
    a, b = matches[0]
    replacement = updated.replace("\r\n", "\n").split("\n")
    lines[a:b] = replacement
    result = "\n".join(lines)
    after: list[tuple[int, int]] = []
    parse_response_blocks(result, writing_ranges=after)
    if len(after) != len(spans) or (a, a + len(replacement)) not in after:
        raise ValueError("The edit would break the writing block. Check Markdown fences.")
    return result

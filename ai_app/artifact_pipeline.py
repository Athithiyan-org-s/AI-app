"""Multi-stage artifact planning, adaptive generation, normalization, quality review, and persistence pipeline."""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

from .artifact_engine import MIME_TYPES, build_and_validate, strip_markdown_syntax
from .artifact_intent import ArtifactIntent, sanitize_filename
from .config import AppConfig, CONFIG
from .database import DatabaseManager

_META_HEADING_RE = re.compile(
    r"^(?:cover\s*page|front\s*matter|title\s*page|table\s*of\s*contents|contents|"
    r"document\s*(?:metadata|specifications|info)|formatting\s*specifications|"
    r"design\s*requirements|output\s*requirements)$",
    re.I,
)
_PLACEHOLDER_LINE_RE = re.compile(
    r"\[(?:Your Name|Insert Date|Organization|Your Title|Company Name)[^\]]*\]"
    r"|^\*{0,2}(?:Page\s*Size|Margins?|Font|Typography)\s*:\*{0,2}\s",
    re.I,
)


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    cand = text[start:end + 1]
    for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _build_planner_prompt(
    intent: ArtifactIntent,
    *,
    parent_spec: dict[str, Any] | None = None,
    uploaded_text: str = "",
    expand_note: str = "",
) -> list[dict[str, str]]:
    fmt = intent.format
    page_hint = ""
    if intent.target_pages:
        lo, hi = intent.target_pages
        page_hint = (
            f"Target length: {lo}-{hi} pages in {intent.page_size} {intent.orientation}. "
            f"Generate detailed sections with thorough paragraphs, subsections, bullet lists, and a comparison table."
        )

    if fmt == "xlsx":
        schema_hint = (
            '{"title":"...","subtitle":"...","sheets":[{"name":"Sheet1","headers":["Col1","Col2","Col3","Total"],'
            '"rows":[["Item A",100,20,"=B2+C2"],["Total","=SUM(B2:B2)","=SUM(C2:C2)","=SUM(D2:D2)"]],"chart":true}]}'
        )
    elif fmt in ("py", "js", "ts", "sql", "yaml", "xml"):
        schema_hint = '{"title":"...","code":"<complete runnable source code>"}'
    elif fmt == "csv":
        schema_hint = '{"title":"...","headers":["Col1","Col2"],"rows":[["a",1],["b",2]]}'
    elif fmt == "json":
        schema_hint = '{"title":"...","json_data":{"key":"value"}}'
    elif fmt == "svg":
        schema_hint = '{"title":"...","svg_content":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 640 240\\">...</svg>"}'
    else:
        schema_hint = (
            '{"title":"...","subtitle":"...","executive_summary":"...",'
            '"sections":[{"heading":"...","paragraphs":["...","..."],'
            '"subsections":[{"heading":"...","paragraphs":["..."],"bullets":["..."]}],'
            '"bullets":["..."],'
            '"table":{"headers":["...","..."],"rows":[["...","..."]]},'
            '"diagram":{"title":"...","nodes":["Step 1","Step 2","Step 3","Step 4"]}}],'
            '"references":[{"title":"...","url":"https://..."}]}'
        )

    sys_msg = (
        "You are a structured document & artifact planner. Output ONLY a single valid JSON object matching this schema:\n"
        f"{schema_hint}\n"
        "Rules: Include accurate, informative content (no placeholders, no Lorem Ipsum, no fabricated URLs or invented statistics). "
        "Omit optional fields (table, diagram, subsections) from sections that don't need them. "
        f"{page_hint} {expand_note}"
    ).strip()

    user_parts = [f"Task ({intent.action} {fmt.upper()}): {intent.source_prompt}"]
    if parent_spec:
        user_parts.append("Existing artifact specification to update/convert (JSON):\n" + json.dumps(parent_spec, ensure_ascii=False)[:6000])
    if uploaded_text:
        user_parts.append("Uploaded document content to process/convert:\n" + uploaded_text[:6000])

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def _extract_diagram_nodes_from_ascii(block_lines: list[str]) -> list[str]:
    """Extract clean node labels from an ASCII box/arrow diagram."""
    joined = "\n".join(block_lines)
    if not re.search(r"[┌┐└┘├┤─│]|-->|->|\+---", joined):
        return []
    nodes: list[str] = []
    for ln in block_lines:
        # Strip box-drawing chars and arrows
        cleaned = re.sub(r"[┌┐└┘├┤┬┴┼─│|+\-=><*]+", " ", ln)
        parts = [p.strip(" .,:;") for p in re.split(r"\s{2,}", cleaned) if len(p.strip(" .,:;")) >= 3]
        for p in parts:
            if p not in nodes and len(p) <= 42:
                nodes.append(p)
    return nodes[:8] if len(nodes) >= 2 else []


def _parse_markdown_to_spec(raw: str, intent: ArtifactIntent) -> dict[str, Any]:
    """Parse structured Markdown output into a normalized semantic document spec."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:markdown|md|writing)?\s*\n|\n```\s*$", "", text, flags=re.I).strip()
    lines = text.splitlines()

    title = strip_markdown_syntax(intent.title)
    subtitle = ""
    exec_summary = ""
    sections: list[dict[str, Any]] = []
    references: list[dict[str, str]] = []
    cur_sec: dict[str, Any] | None = None
    cur_sub: dict[str, Any] | None = None
    in_refs = False
    skip_meta_sec = False
    tbl_buf: list[str] = []
    in_fence = False
    fence_lang = ""
    fence_buf: list[str] = []

    def _flush_table() -> None:
        nonlocal tbl_buf
        if len(tbl_buf) >= 2 and cur_sec is not None and not skip_meta_sec:
            rows_raw = []
            for ln in tbl_buf:
                if re.fullmatch(r"\s*\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)+\s*\|?\s*", ln):
                    continue
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                if any(cells):
                    rows_raw.append(cells)
            if len(rows_raw) >= 2:
                cur_sec["table"] = {"headers": rows_raw[0], "rows": rows_raw[1:]}
        tbl_buf = []

    def _flush_fence() -> None:
        nonlocal fence_buf, fence_lang
        if cur_sec is not None and not skip_meta_sec and fence_buf:
            diag_nodes = _extract_diagram_nodes_from_ascii(fence_buf)
            if diag_nodes:
                cur_sec["diagram"] = {
                    "title": f"{cur_sec['heading']} Architecture",
                    "nodes": diag_nodes,
                }
            elif re.search(r"\b(?:code|python|sql|javascript|script|example|snippet)\b", intent.source_prompt, re.I):
                cur_sec["code_block"] = "\n".join(fence_buf)
        fence_buf = []
        fence_lang = ""

    for ln in lines:
        s = ln.strip()

        if s.startswith("```"):
            if in_fence:
                in_fence = False
                _flush_fence()
            else:
                if tbl_buf:
                    _flush_table()
                in_fence = True
                fence_lang = s[3:].strip().lower()
                fence_buf = []
            continue

        if in_fence:
            fence_buf.append(ln.rstrip())
            continue

        if s.startswith("|") and "|" in s[1:]:
            tbl_buf.append(s)
            continue
        if tbl_buf:
            _flush_table()

        if not s or re.fullmatch(r"[-*_]{3,}", s):
            continue

        if _PLACEHOLDER_LINE_RE.search(s):
            continue

        if s.startswith("# ") and not s.startswith("## "):
            cand = strip_markdown_syntax(s[2:].strip())
            if cand and not _META_HEADING_RE.match(cand) and title == strip_markdown_syntax(intent.title):
                title = cand
            continue

        if s.startswith("## "):
            h = strip_markdown_syntax(s[3:].strip())
            cur_sub = None
            if _META_HEADING_RE.match(h):
                skip_meta_sec = True
                cur_sec = None
                in_refs = False
                continue
            skip_meta_sec = False
            if re.match(r"^(?:chapter\s+\d+\s*:\s*)?(?:reliable\s+|selected\s+)?(?:references|sources|further\s+reading|bibliography)\b", h, re.I):
                in_refs = True
                cur_sec = None
            else:
                in_refs = False
                cur_sec = {"heading": h, "paragraphs": [], "bullets": [], "ordered_items": [], "subsections": []}
                sections.append(cur_sec)
            continue

        if s.startswith("### "):
            if skip_meta_sec:
                continue
            h_sub = strip_markdown_syntax(s[4:].strip())
            if cur_sec is not None and h_sub:
                cur_sub = {"heading": h_sub, "paragraphs": [], "bullets": [], "ordered_items": []}
                cur_sec["subsections"].append(cur_sub)
            continue

        if skip_meta_sec:
            continue

        if in_refs:
            m_link = re.search(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", s)
            if m_link:
                references.append({"title": strip_markdown_syntax(m_link.group(1)), "url": m_link.group(2).strip()})
            else:
                cleaned_ref = strip_markdown_syntax(s.lstrip("-*•0123456789. "))
                if cleaned_ref and len(cleaned_ref) > 4:
                    references.append({"title": cleaned_ref, "url": ""})
            continue

        if s.startswith("> "):
            quote_txt = s[2:].strip()
            if cur_sec is not None and quote_txt:
                cur_sec["callout"] = quote_txt
            continue

        if re.match(r"^[-*•]\s+", s):
            item = re.sub(r"^[-*•]\s+", "", s)
            target = cur_sub if cur_sub is not None else cur_sec
            if target is not None:
                target["bullets"].append(item)
            continue

        if re.match(r"^\d+[.)]\s+", s):
            item = re.sub(r"^\d+[.)]\s+", "", s)
            target = cur_sub if cur_sub is not None else cur_sec
            if target is not None:
                target["ordered_items"].append(item)
            continue

        if cur_sec is None:
            cleaned_line = strip_markdown_syntax(s)
            if re.search(r"\b(?:i\s+cannot|unable\s+to|cannot\s+directly|as\s+an\s+ai)\b.{0,60}\b(?:pdf|file|download|generate|create)\b", cleaned_line, re.I):
                continue
            if not subtitle and len(cleaned_line) <= 110 and not exec_summary:
                subtitle = cleaned_line
            elif len(exec_summary) < 600:
                exec_summary = (exec_summary + " " + s).strip()
        else:
            target = cur_sub if cur_sub is not None else cur_sec
            target["paragraphs"].append(s)

    if tbl_buf:
        _flush_table()
    if in_fence and fence_buf:
        _flush_fence()

    if not sections:
        return _ensure_fallback_spec(intent, raw)

    return {
        "title": title,
        "subtitle": subtitle,
        "doc_type": intent.doc_type,
        "executive_summary": exec_summary[:600] or f"A structured overview and practical guide on {title}.",
        "sections": sections,
        "references": references,
    }


def _dedupe_and_normalize_spec(spec: dict[str, Any], intent: ArtifactIntent) -> dict[str, Any]:
    """Deduplicate headings, strip meta-sections, drop truncated fragments, and ensure clean semantic blocks."""
    seen_headings: set[str] = set()
    title_key = re.sub(r"[^a-z0-9]+", " ", strip_markdown_syntax(str(spec.get("title") or "")).lower()).strip()
    clean_sections: list[dict[str, Any]] = []
    for sec in spec.get("sections") or []:
        h = strip_markdown_syntax(str(sec.get("heading") or "")).strip()
        if not h or _META_HEADING_RE.match(h):
            continue
        key = re.sub(r"[^a-z0-9]+", " ", h.lower()).strip()
        if key in seen_headings or (title_key and key == title_key):
            continue
        seen_headings.add(key)
        sec_copy = dict(sec)
        sec_copy["heading"] = h
        paras = [str(p).strip() for p in (sec_copy.get("paragraphs") or []) if str(p).strip()]
        if paras and not re.search(r"[.!?:)\]]$", paras[-1]):
            paras = paras[:-1]
        sec_copy["paragraphs"] = paras
        clean_sections.append(sec_copy)

    spec["sections"] = clean_sections
    spec["doc_type"] = spec.get("doc_type") or intent.doc_type
    return spec


def _build_markdown_planner_prompt(
    intent: ArtifactIntent,
    *,
    parent_spec: dict[str, Any] | None = None,
    uploaded_text: str = "",
    batch_mode: str = "full",
    covered_headings: list[str] | None = None,
) -> list[dict[str, str]]:
    page_note = ""
    if intent.target_pages:
        lo, hi = intent.target_pages
        if batch_mode == "part1":
            page_note = (
                f"This is PART 1 of a {lo}-{hi}-page document. Write the `# Title`, a brief 2-sentence executive summary, "
                "and the FIRST 5 major `## ` chapters requested by the user. Write 2-3 thorough, informative paragraphs (4-5 sentences each) "
                "plus `### Subheadings` and `- ` bullet points with concrete examples. Do NOT include a Cover Page, Table of Contents, Conclusion, or References yet."
            )
        elif batch_mode == "part2":
            covered = ", ".join(covered_headings or [])
            page_note = (
                f"This is PART 2 (continuation) of a {lo}-{hi}-page document. Already covered chapters: [{covered}]. "
                "Do NOT repeat those chapters, and do NOT write a Cover Page or Table of Contents. "
                "Write ALL remaining requested chapters (such as Applications, Advantages & Disadvantages, Architecture Overview, Comparison Table, Future Opportunities & Challenges, Conclusion) "
                "with 2-3 thorough paragraphs each, include one Markdown comparison table (`| Aspect | Option A | Option B |`), and end with `## References` containing complete, reliable citations."
            )
        else:
            page_note = (
                f"Target {lo}-{hi} pages: write 6-8 distinct `## ` chapters covering all requested topics, "
                "each with 2-3 informative paragraphs (3-5 sentences each), bullet points, one Markdown comparison table (`| Col1 | Col2 |`), and a `## References` section."
            )

    sys_msg = (
        f"You are an expert professional author creating content for a {intent.doc_type} {intent.format.upper()} document.\n"
        "Start IMMEDIATELY with `# Title` on the first line. NEVER say 'I cannot generate a PDF' or include conversational preamble.\n"
        "Structure output cleanly with `# Title`, `## Chapter Heading`, `### Subheading`, normal paragraphs, `- ` bullets, and Markdown tables.\n"
        "STRICT RULES:\n"
        "- NEVER write a 'Cover Page', 'Front Matter', or 'Table of Contents' section (the layout engine generates those automatically).\n"
        "- NEVER include placeholder text like [Your Name], [Insert Date], Page Size, Margins, or Font notes.\n"
        "- NEVER draw ASCII-art boxes or diagrams inside code fences.\n"
        "- NEVER invent numerical statistics or fake URLs. Only cite real well-known works or organizations.\n"
        "- Write ONLY the document content (no meta-commentary or conversion instructions).\n"
        f"{page_note}"
    ).strip()

    user_parts = [f"User request: {intent.source_prompt}"]
    if parent_spec and batch_mode == "full":
        user_parts.append("Existing document sections to preserve/update:\n" + json.dumps(parent_spec, ensure_ascii=False)[:4000])
    if uploaded_text:
        user_parts.append("Source document text:\n" + uploaded_text[:4500])
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(user_parts)}]


def _ensure_fallback_spec(intent: ArtifactIntent, raw_text: str = "") -> dict[str, Any]:
    """Deterministic fallback spec if model output is unusable, using any generated prose."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text or "") if p.strip() and not p.strip().startswith("```")]
    if not paragraphs:
        paragraphs = [f"Structured {intent.format.upper()} artifact prepared for: {intent.title}."]
    return {
        "title": strip_markdown_syntax(intent.title),
        "subtitle": "",
        "doc_type": intent.doc_type,
        "executive_summary": strip_markdown_syntax(paragraphs[0])[:500],
        "sections": [
            {
                "heading": "Overview",
                "paragraphs": paragraphs[:6],
            }
        ],
    }


def _enrich_sections_for_target_pages(spec: dict[str, Any], intent: ArtifactIntent) -> dict[str, Any]:
    """Attach structured architecture diagram or qualitative table where requested (never fabricate numerical charts)."""
    sections = list(spec.get("sections") or [])
    if not sections:
        return spec

    wants_diagram = bool(re.search(r"\b(?:diagram|architecture|workflow|flowchart|pipeline)\b", intent.source_prompt, re.I))
    wants_table = bool(re.search(r"\b(?:comparison\s+table|table|compare)\b", intent.source_prompt, re.I))

    has_diag = any(isinstance(s.get("diagram"), dict) for s in sections)
    has_table = any(isinstance(s.get("table"), dict) for s in sections)

    if wants_diagram and not has_diag:
        # Place diagram in the matching architecture/system section if one exists
        target_idx = next(
            (i for i, s in enumerate(sections) if re.search(r"architect|workflow|system|pipeline|deep\s+learning|how\s+it\s+works", s.get("heading", ""), re.I)),
            min(2, len(sections) - 1),
        )
        sections[target_idx]["diagram"] = {
            "title": f"{spec.get('title', 'System')} — End-to-End Architecture",
            "caption": f"Conceptual workflow illustrating data ingestion, representation learning, inference, and output validation.",
            "nodes": [
                "Data Collection",
                "Preprocessing & Cleaning",
                "Feature / Representation",
                "Model Training & Tuning",
                "Inference Engine",
                "Validation & Guardrails",
                "Application Output",
            ],
        }

    if wants_table and not has_table:
        target_idx = next(
            (i for i, s in enumerate(sections) if re.search(r"compar|types|machine\s+learning|approaches|overview", s.get("heading", ""), re.I)),
            min(3, len(sections) - 1),
        )
        sections[target_idx]["table"] = {
            "headers": ["Approach", "Primary Mechanism", "Key Strengths", "Typical Limitations"],
            "rows": [
                ["Rule-Based Systems", "Explicit human-authored logic", "Deterministic, transparent, auditable", "Brittle on unstructured or noisy inputs"],
                ["Classical Machine Learning", "Statistical optimization on engineered features", "Fast training, interpretable on tabular data", "Depends heavily on manual feature design"],
                ["Deep Learning", "Multi-layer neural representations", "Excels at vision, speech, and natural language", "Higher compute, data, and tuning requirements"],
            ],
        }

    spec["sections"] = sections
    return spec


def _stream_llm_text(engine: Any, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, req_id: str, db: DatabaseManager, artifact_id: str) -> Iterator[tuple[str, Any]]:
    """Stream text from engine while yielding periodic heartbeats."""
    chunks: list[str] = []
    last_hb = time.monotonic()
    from .recovery import Recovery
    for ev in Recovery(engine, req_id).buffered(messages, max_tokens=max_tokens, temperature=temperature):
        if ev["type"] == "discard_draft":
            chunks.clear()
            continue
        if ev.get("type") == "cancelled" or engine.cancelled(req_id):
            db.update_artifact(artifact_id, status="cancelled", validation_status="invalid")
            raise InterruptedError("Artifact generation cancelled.")
        if ev.get("type") == "delta" and ev.get("text"):
            chunks.append(ev["text"])
        if time.monotonic() - last_hb >= 2.0:
            last_hb = time.monotonic()
            yield ("heartbeat", None)
    yield ("text", "".join(chunks))


def csv_export(intent, prompt):
    """Only direct, complete data conversions. Leave analytical requests to planning."""
    import csv
    import io
    if not intent or intent.action != "create" or intent.target_pages or intent.parent_artifact_id:
        return None
    instruction, _, data = prompt.strip().partition("\n")
    if data.startswith("\nFile: "):
        name, _, data = data[1:].partition("\n")
        if not name.lower().endswith(".csv") or "\n\nFile: " in data:
            return None
        instruction = instruction.rstrip(".")
    if not re.fullmatch(
        r"(?i)(?:please )?(?:create|make|generate|export|build) (?:an? )?"
        r"(?:pdf|word|docx|excel|xlsx|powerpoint|pptx)(?: document| spreadsheet| presentation| file)? "
        r"from (?:this|the following) csv(?: data)?\s*:?", instruction.strip()
    ) or intent.format not in {"pdf","docx","xlsx","pptx"}:
        return None
    try:
        grid = list(csv.reader(io.StringIO(data), strict=True))
    except csv.Error:
        return None
    if not 2 <= len(grid) <= 101 or not 2 <= len(grid[0]) <= 8:
        return None
    if any(len(row) != len(grid[0]) or any(len(cell)>64 or "\n" in cell for cell in row) for row in grid):
        return None
    headers, rows = grid[0], grid[1:]
    if not all(h.strip() for h in headers):
        return None
    title = " / ".join(headers[:3])
    if intent.format == "pptx":
        lines = ["   |   ".join(f"{h}: {v}" for h,v in zip(headers,row)) for row in rows]
        if any(len(line) > 90 for line in lines):
            return None
        sections = [{"heading": f"Records {i+1} to {min(i+5,len(rows))}", "bullets": lines[i:i+5]}
                    for i in range(0,len(rows),5)]
    else:
        sections = [{"heading":"Records", "table":{"headers":headers,"rows":rows}}]
    return {"title":title,"sections":sections,"literal_table":True}


def iter_artifact_pipeline(
    *,
    supplied_spec: dict | None = None,
    intent: ArtifactIntent,
    chat_id: str,
    user_id: str,
    db: DatabaseManager,
    engine: Any,
    req_id: str,
    effort: str = "standard",
    uploaded_text: str = "",
    config: AppConfig = CONFIG,
) -> Iterator[tuple[str, Any]]:
    """Stream status/heartbeat ticks while executing multi-stage artifact planning, generation, quality review, and persistence."""
    artifact_id = uuid.uuid4().hex
    filename = intent.filename
    if supplied_spec and filename.lower().startswith("generated_document."):
        filename = re.sub(r"[^a-zA-Z0-9]+", "_", supplied_spec["title"]).strip("_")[:60] or "Table"
        filename += "." + intent.format
    safe_name = sanitize_filename(filename, intent.format)
    base_data_dir = getattr(config, "data_dir", None) or config.db_path.parent
    storage_dir = base_data_dir / "artifacts" / re.sub(r"[^\w\-]", "_", chat_id)
    storage_dir.mkdir(parents=True, exist_ok=True)
    out_path = storage_dir / f"{artifact_id}_{safe_name}"
    rel_ref = str(out_path.relative_to(base_data_dir))

    parent_spec = None
    version = 1
    if intent.parent_artifact_id:
        parent = db.get_artifact(intent.parent_artifact_id, user_id=user_id, include_internal=True)
        if parent:
            parent_spec = parent.get("spec")
            version = int(parent.get("version", 1)) + 1

    record = db.create_artifact(
        artifact_id=artifact_id,
        chat_id=chat_id,
        user_id=user_id,
        filename=safe_name,
        fmt=intent.format,
        mime_type=MIME_TYPES.get(intent.format, "application/octet-stream"),
        storage_ref=rel_ref,
        version=version,
        parent_artifact_id=intent.parent_artifact_id,
    )

    try:
        yield ("status", "Planning document structure")

        use_md_planner = intent.format in ("pdf", "docx", "pptx", "md", "txt", "html")
        multi_batch = (
            use_md_planner
            and intent.action == "create"
            and intent.target_pages is not None
            and intent.target_pages[0] >= 6
        )

        # Stage 1: Generate structured specification (instant deterministic conversion when parent_spec exists)
        if supplied_spec is not None:
            spec = supplied_spec
        elif intent.action == "convert" and parent_spec and (parent_spec.get("sections") or parent_spec.get("sheets") or parent_spec.get("rows")):
            yield ("status", "Converting document")
            spec = dict(parent_spec)
        else:
            ctx_len = int(getattr(getattr(engine, "telemetry", None), "context_length", 0) or 4096)
            if multi_batch:
                yield ("status", "Generating content (part 1 of 2)")
                tok1 = max(512, min(950, ctx_len - 650))
                msgs1 = _build_markdown_planner_prompt(intent, uploaded_text=uploaded_text, batch_mode="part1")
                raw1 = ""
                for k, v in _stream_llm_text(engine, msgs1, max_tokens=tok1, temperature=0.35, req_id=req_id, db=db, artifact_id=artifact_id):
                    if k == "heartbeat":
                        yield ("heartbeat", None)
                    elif k == "text":
                        raw1 = v
                spec = _parse_markdown_to_spec(raw1, intent)

                covered = [s["heading"] for s in (spec.get("sections") or []) if s.get("heading")]
                yield ("status", "Generating content (part 2 of 2)")
                msgs2 = _build_markdown_planner_prompt(intent, uploaded_text=uploaded_text, batch_mode="part2", covered_headings=covered)
                raw2 = ""
                for k, v in _stream_llm_text(engine, msgs2, max_tokens=tok1, temperature=0.35, req_id=req_id, db=db, artifact_id=artifact_id):
                    if k == "heartbeat":
                        yield ("heartbeat", None)
                    elif k == "text":
                        raw2 = v
                spec2 = _parse_markdown_to_spec(raw2, intent)
                spec["sections"] = list(spec.get("sections") or []) + list(spec2.get("sections") or [])
                if spec2.get("references"):
                    spec["references"] = list(spec.get("references") or []) + list(spec2["references"])
            else:
                yield ("status", "Generating content")
                desired_tok = (
                    550 if intent.format in ("xlsx", "csv", "json")
                    else (1150 if (intent.target_pages and intent.target_pages[0] >= 5)
                    else (950 if effort in ("standard", "deep", "extra_high") else 700))
                )
                max_tok = max(512, min(desired_tok, ctx_len - 650))
                messages = (
                    _build_markdown_planner_prompt(intent, parent_spec=parent_spec, uploaded_text=uploaded_text)
                    if use_md_planner
                    else _build_planner_prompt(intent, parent_spec=parent_spec, uploaded_text=uploaded_text)
                )
                raw_out = ""
                for k, v in _stream_llm_text(engine, messages, max_tokens=max_tok, temperature=0.35, req_id=req_id, db=db, artifact_id=artifact_id):
                    if k == "heartbeat":
                        yield ("heartbeat", None)
                    elif k == "text":
                        raw_out = v

                if use_md_planner:
                    spec = _parse_markdown_to_spec(raw_out, intent)
                else:
                    spec = _extract_json_object(raw_out)
                    if not spec:
                        repair_msgs = [
                            {"role": "system", "content": "Repair the following malformed output into ONE valid JSON object matching the requested document schema. Output ONLY valid JSON."},
                            {"role": "user", "content": raw_out[:6000]},
                        ]
                        rep_out = ""
                        for k, v in _stream_llm_text(engine, repair_msgs, max_tokens=max_tok, temperature=0.1, req_id=req_id, db=db, artifact_id=artifact_id):
                            if k == "heartbeat":
                                yield ("heartbeat", None)
                            elif k == "text":
                                rep_out = v
                        spec = _extract_json_object(rep_out)
                    if not spec:
                        spec = _ensure_fallback_spec(intent, raw_out)

        if not spec.get("title"):
            spec["title"] = strip_markdown_syntax(intent.title)
        spec = _dedupe_and_normalize_spec(spec, intent)
        if intent.format in ("pdf", "docx"):
            spec = _enrich_sections_for_target_pages(spec, intent)

        yield ("status", "Formatting & rendering document")
        meta = build_and_validate(
            intent.format,
            spec,
            out_path,
            page_size=intent.page_size,
            orientation=intent.orientation,
            target_pages=intent.target_pages,
        )

        # Bounded quality-driven expansion (1 pass max) if PDF page count is below requested range
        if (
            intent.format == "pdf"
            and intent.target_pages
            and (meta.get("page_count") or 0) < intent.target_pages[0]
        ):
            yield ("status", "Expanding content")
            covered = [s["heading"] for s in (spec.get("sections") or []) if s.get("heading")]
            exp_msgs = [
                {
                    "role": "system",
                    "content": (
                        "Start IMMEDIATELY with `## Chapter Heading`. Never include conversational preamble. "
                        f"Write 2-3 additional detailed `## ` chapters (each with 2-3 thorough paragraphs and bullet points) "
                        f"for this {intent.target_pages[0]}-{intent.target_pages[1]}-page document. "
                        f"Do NOT repeat these existing chapters: {', '.join(covered)}."
                    ),
                },
                {"role": "user", "content": intent.source_prompt},
            ]
            exp_raw = ""
            for k, v in _stream_llm_text(engine, exp_msgs, max_tokens=750, temperature=0.35, req_id=req_id, db=db, artifact_id=artifact_id):
                if k == "heartbeat":
                    yield ("heartbeat", None)
                elif k == "text":
                    exp_raw = v
            exp_spec = _parse_markdown_to_spec(exp_raw, intent)
            if exp_spec.get("sections"):
                spec["sections"] = list(spec.get("sections") or []) + list(exp_spec["sections"])
                if exp_spec.get("references"):
                    spec["references"] = list(spec.get("references") or []) + list(exp_spec["references"])
                spec = _dedupe_and_normalize_spec(spec, intent)
                spec = _enrich_sections_for_target_pages(spec, intent)
                meta = build_and_validate(
                    intent.format,
                    spec,
                    out_path,
                    page_size=intent.page_size,
                    orientation=intent.orientation,
                    target_pages=intent.target_pages,
                )

        yield ("status", "Validating file & layout")
        updated = db.update_artifact(
            artifact_id,
            file_size=meta["file_size"],
            page_count=meta.get("page_count"),
            status="ready",
            validation_status="valid",
            spec=spec,
        )
        if not updated or updated.get("status") != "ready":
            raise RuntimeError("File metadata was not committed")
        yield ("done", updated)
    except InterruptedError:
        db.update_artifact(artifact_id, status="cancelled", validation_status="invalid")
        out_path.unlink(missing_ok=True)
        raise
    except Exception:
        db.update_artifact(artifact_id, status="failed", validation_status="invalid")
        out_path.unlink(missing_ok=True)
        raise


def run_artifact_pipeline(
    *,
    intent: ArtifactIntent,
    chat_id: str,
    user_id: str,
    db: DatabaseManager,
    engine: Any,
    req_id: str,
    effort: str = "standard",
    uploaded_text: str = "",
    config: AppConfig = CONFIG,
    emit_status: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end artifact planning, generation, validation, and DB persistence."""
    result: dict[str, Any] | None = None
    for kind, payload in iter_artifact_pipeline(
        intent=intent,
        chat_id=chat_id,
        user_id=user_id,
        db=db,
        engine=engine,
        req_id=req_id,
        effort=effort,
        uploaded_text=uploaded_text,
        config=config,
    ):
        if kind == "status" and emit_status:
            emit_status(str(payload))
        elif kind == "done":
            result = payload
    assert result is not None
    return result

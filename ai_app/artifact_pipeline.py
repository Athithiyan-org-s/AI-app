"""Structured artifact specification planning, bounded JSON repair, and persistence pipeline."""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

from .artifact_engine import MIME_TYPES, build_and_validate
from .artifact_intent import ArtifactIntent, sanitize_filename
from .config import AppConfig, CONFIG
from .database import DatabaseManager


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
            f"Generate at least {max(6, lo)} detailed sections with multiple substantial paragraphs (4-6 sentences each), subsections, bullet lists, a comparison table, a chart, and an architecture diagram so it naturally fills {lo}-{hi} pages without padding."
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
            '"chart":{"title":"...","kind":"bar","ylabel":"...","labels":["A","B","C"],"values":[10,25,40]},'
            '"diagram":{"title":"...","nodes":["Step 1","Step 2","Step 3","Step 4"]}}],'
            '"references":[{"title":"...","url":"https://..."}]}'
        )

    sys_msg = (
        "You are a structured document & artifact planner. Output ONLY a single valid JSON object matching this schema:\n"
        f"{schema_hint}\n"
        "Rules: Include real, informative, accurate content (no placeholders, no Lorem Ipsum, no fabricated URLs). "
        "Omit optional fields (table, chart, diagram, subsections) from sections that don't need them, and include them where helpful or requested. "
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


def _parse_markdown_to_spec(raw: str, intent: ArtifactIntent) -> dict[str, Any]:
    """Parse structured Markdown output into a rich artifact spec without JSON syntax fragility."""
    text = (raw or "").strip()
    text = re.sub(r"^```(?:markdown|md|writing)?\s*|\s*```$", "", text, flags=re.I).strip()
    lines = text.splitlines()

    title = intent.title
    subtitle = "Prepared with ThinkFrame AI — TFA 1.1"
    exec_summary = ""
    sections: list[dict[str, Any]] = []
    references: list[dict[str, str]] = []
    cur_sec: dict[str, Any] | None = None
    cur_sub: dict[str, Any] | None = None
    in_refs = False
    tbl_buf: list[str] = []

    def _flush_table() -> None:
        nonlocal tbl_buf
        if len(tbl_buf) >= 2 and cur_sec is not None:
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

    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and "|" in s[1:]:
            tbl_buf.append(s)
            continue
        if tbl_buf:
            _flush_table()

        if s.startswith("# ") and not sections and title == intent.title:
            cand = s[2:].strip()
            if cand:
                title = cand
            continue
        if s.startswith("## "):
            h = s[3:].strip()
            cur_sub = None
            if re.match(r"^(?:references|sources|further\s+reading)\b", h, re.I):
                in_refs = True
                cur_sec = None
            else:
                in_refs = False
                cur_sec = {"heading": h, "paragraphs": [], "bullets": [], "subsections": []}
                sections.append(cur_sec)
            continue
        if s.startswith("### ") and cur_sec is not None:
            cur_sub = {"heading": s[4:].strip(), "paragraphs": [], "bullets": []}
            cur_sec["subsections"].append(cur_sub)
            continue
        if not s:
            continue

        if in_refs:
            m_link = re.search(r"\[([^\]]+)\]\((https?://[^)]+)\)", s)
            if m_link:
                references.append({"title": m_link.group(1), "url": m_link.group(2)})
            else:
                references.append({"title": s.lstrip("-*•0123456789. "), "url": ""})
            continue

        if re.match(r"^(?:[-*•]|\d+[.)])\s+", s):
            item = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", s)
            target = cur_sub if cur_sub is not None else cur_sec
            if target is not None:
                target["bullets"].append(item)
            continue

        if cur_sec is None:
            if not exec_summary:
                exec_summary = s
            else:
                exec_summary += " " + s
        else:
            target = cur_sub if cur_sub is not None else cur_sec
            target["paragraphs"].append(s)

    if tbl_buf:
        _flush_table()

    if not sections:
        return _ensure_fallback_spec(intent, raw)

    return {
        "title": title,
        "subtitle": subtitle,
        "executive_summary": exec_summary[:600] or f"Comprehensive guide on {title}.",
        "sections": sections,
        "references": references,
    }


def _build_markdown_planner_prompt(
    intent: ArtifactIntent,
    *,
    parent_spec: dict[str, Any] | None = None,
    uploaded_text: str = "",
) -> list[dict[str, str]]:
    page_note = ""
    if intent.target_pages:
        lo, hi = intent.target_pages
        page_note = (
            f"Target {lo}-{hi} pages: write 7-8 distinct `## ` chapters covering all requested topics, "
            "each with 2 concise, informative paragraphs (3-4 sentences each), 3-4 bullet points, and include one Markdown comparison table (`| Col1 | Col2 |`) plus a `## References` section."
        )
    sys_msg = (
        f"You are a professional document author. Write well-structured Markdown for a {intent.format.upper()} document.\n"
        "Use `# Title`, `## Chapter Heading`, `### Subheading`, normal paragraphs, `- ` bullets, and Markdown tables.\n"
        "Do NOT output JSON, Python code, conversion instructions, or meta-commentary. Write ONLY the document content.\n"
        f"{page_note}"
    ).strip()
    user_parts = [f"Create content for: {intent.source_prompt}"]
    if parent_spec:
        user_parts.append("Existing document sections to preserve/update:\n" + json.dumps(parent_spec, ensure_ascii=False)[:4000])
    if uploaded_text:
        user_parts.append("Source document text:\n" + uploaded_text[:4500])
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(user_parts)}]


def _ensure_fallback_spec(intent: ArtifactIntent, raw_text: str = "") -> dict[str, Any]:
    """Deterministic fallback spec if model JSON is unusable, using any generated prose."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text or "") if p.strip() and not p.strip().startswith("```")]
    if not paragraphs:
        paragraphs = [f"Structured {intent.format.upper()} artifact prepared for: {intent.title}."]
    return {
        "title": intent.title,
        "subtitle": "Prepared with ThinkFrame AI — TFA 1.1",
        "executive_summary": paragraphs[0][:500],
        "sections": [
            {
                "heading": "Overview",
                "paragraphs": paragraphs[:6],
            }
        ],
    }


def _enrich_sections_for_target_pages(spec: dict[str, Any], target_pages: tuple[int, int]) -> dict[str, Any]:
    """Ensure multi-page document requests have a complete structure (cover, TOC, diagram, table, chart, references)."""
    sections = list(spec.get("sections") or [])
    has_diag = any(isinstance(s.get("diagram"), dict) for s in sections)
    has_chart = any(isinstance(s.get("chart"), dict) for s in sections)
    has_table = any(isinstance(s.get("table"), dict) for s in sections)
    if target_pages[0] >= 6 and sections:
        if not has_diag:
            sections[min(1, len(sections) - 1)]["diagram"] = {
                "title": f"{spec.get('title', 'System')} Architecture Flow",
                "nodes": ["Data Collection", "Preprocessing", "Model Training", "Inference & Logic", "Real-World Output"],
            }
        if not has_chart:
            sections[min(2, len(sections) - 1)]["chart"] = {
                "title": "Adoption & Impact Trend",
                "kind": "bar",
                "ylabel": "Relative Index",
                "labels": ["2018", "2020", "2022", "2024", "2026"],
                "values": [22, 38, 57, 79, 95],
            }
        if not has_table:
            sections[min(3, len(sections) - 1)]["table"] = {
                "headers": ["Approach", "Core Mechanism", "Strengths", "Limitations"],
                "rows": [
                    ["Rule-Based Systems", "Explicit symbolic rules", "Predictable, auditable", "Brittle on unstructured data"],
                    ["Classical ML", "Statistical feature learning", "Fast, interpretable", "Requires manual feature engineering"],
                    ["Deep Learning", "Multi-layer neural networks", "Excels on vision, text, audio", "High compute and data needs"],
                ],
            }
        max_breaks = max(0, target_pages[1] - 4)
        for idx, s in enumerate(sections):
            if idx < max_breaks:
                s.setdefault("page_break", True)
    spec["sections"] = sections
    return spec


def iter_artifact_pipeline(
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
) -> Iterator[tuple[str, Any]]:
    """Stream status/heartbeat ticks while executing artifact planning, generation, validation, and DB persistence."""
    artifact_id = uuid.uuid4().hex
    safe_name = sanitize_filename(intent.filename, intent.format)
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
        yield ("status", "Preparing document")

        # 1. Generate structured specification (instant deterministic conversion when parent_spec already exists)
        if intent.action == "convert" and parent_spec and (parent_spec.get("sections") or parent_spec.get("sheets") or parent_spec.get("rows")):
            yield ("status", "Converting document")
            spec = dict(parent_spec)
            use_md_planner = False
        else:
            yield ("status", "Generating content")

            ctx_len = int(getattr(getattr(engine, "telemetry", None), "context_length", 0) or 2048)
            use_md_planner = intent.format in ("pdf", "docx", "pptx", "md", "txt", "html")
            desired_tok = 1100 if (intent.target_pages and intent.target_pages[0] >= 6) else (950 if effort in ("standard", "deep") else 700)
            max_tok = max(512, min(desired_tok, ctx_len - 550))
            messages = (
                _build_markdown_planner_prompt(intent, parent_spec=parent_spec, uploaded_text=uploaded_text)
                if use_md_planner
                else _build_planner_prompt(intent, parent_spec=parent_spec, uploaded_text=uploaded_text)
            )

            raw_chunks: list[str] = []
            last_hb = time.monotonic()
            for ev in engine.stream_chat(messages, max_tokens=max_tok, temperature=0.35, request_id=req_id):
                if ev.get("type") == "cancelled" or engine.cancelled(req_id):
                    db.update_artifact(artifact_id, status="cancelled", validation_status="invalid")
                    raise InterruptedError("Artifact generation cancelled.")
                if ev.get("type") == "delta" and ev.get("text"):
                    raw_chunks.append(ev["text"])
                if time.monotonic() - last_hb >= 2.0:
                    last_hb = time.monotonic()
                    yield ("heartbeat", None)

            raw_out = "".join(raw_chunks)
            if use_md_planner:
                spec = _parse_markdown_to_spec(raw_out, intent)
            else:
                spec = _extract_json_object(raw_out)
                if not spec:
                    repair_msgs = [
                        {"role": "system", "content": "Repair the following malformed output into ONE valid JSON object matching the requested document schema. Output ONLY valid JSON."},
                        {"role": "user", "content": raw_out[:6000]},
                    ]
                    rep_chunks: list[str] = []
                    for ev in engine.stream_chat(repair_msgs, max_tokens=max_tok, temperature=0.1, request_id=req_id):
                        if ev.get("type") == "cancelled" or engine.cancelled(req_id):
                            db.update_artifact(artifact_id, status="cancelled", validation_status="invalid")
                            raise InterruptedError("Artifact generation cancelled.")
                        if ev.get("type") == "delta" and ev.get("text"):
                            rep_chunks.append(ev["text"])
                        if time.monotonic() - last_hb >= 2.0:
                            last_hb = time.monotonic()
                            yield ("heartbeat", None)
                    spec = _extract_json_object("".join(rep_chunks))
                if not spec:
                    spec = _ensure_fallback_spec(intent, raw_out)

        if not spec.get("title"):
            spec["title"] = intent.title
        if intent.target_pages and intent.format == "pdf":
            spec = _enrich_sections_for_target_pages(spec, intent.target_pages)

        yield ("status", "Creating tables and diagrams")
        yield ("status", "Formatting document")

        meta = build_and_validate(
            intent.format,
            spec,
            out_path,
            page_size=intent.page_size,
            orientation=intent.orientation,
            target_pages=intent.target_pages,
        )

        # If target_pages specified and PDF came out significantly too short, expand content via a bounded second pass
        if intent.format == "pdf" and intent.target_pages and (meta.get("page_count") or 0) < max(3, intent.target_pages[0] - 2):
            expand_msgs = (
                _build_markdown_planner_prompt(intent, parent_spec=spec)
                if use_md_planner
                else _build_planner_prompt(
                    intent,
                    parent_spec=spec,
                    expand_note=(
                        f"CRITICAL: The previous draft only produced {meta.get('page_count')} pages, which is below {intent.target_pages[0]} pages. "
                        f"Expand every section with 2-3 detailed subsections and thorough paragraphs so the PDF reaches {intent.target_pages[0]}-{intent.target_pages[1]} pages."
                    ),
                )
            )
            exp_chunks: list[str] = []
            last_hb = time.monotonic()
            for ev in engine.stream_chat(expand_msgs, max_tokens=min(750, max_tok), temperature=0.35, request_id=req_id):
                if ev.get("type") == "cancelled" or engine.cancelled(req_id):
                    db.update_artifact(artifact_id, status="cancelled", validation_status="invalid")
                    raise InterruptedError("Artifact generation cancelled.")
                if ev.get("type") == "delta" and ev.get("text"):
                    exp_chunks.append(ev["text"])
                if time.monotonic() - last_hb >= 2.0:
                    last_hb = time.monotonic()
                    yield ("heartbeat", None)
            exp_raw = "".join(exp_chunks)
            exp_spec = _parse_markdown_to_spec(exp_raw, intent) if use_md_planner else _extract_json_object(exp_raw)
            if exp_spec and len(exp_spec.get("sections") or []) >= len(spec.get("sections") or []):
                spec = _enrich_sections_for_target_pages(exp_spec, intent.target_pages)
                meta = build_and_validate(
                    intent.format,
                    spec,
                    out_path,
                    page_size=intent.page_size,
                    orientation=intent.orientation,
                    target_pages=intent.target_pages,
                )

        yield ("status", "Validating file")
        yield ("status", "Finalizing download")

        updated = db.update_artifact(
            artifact_id,
            file_size=meta["file_size"],
            page_count=meta.get("page_count"),
            status="ready",
            validation_status="valid",
            spec=spec,
        )
        yield ("done", updated or record)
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

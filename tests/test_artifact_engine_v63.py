"""Unit and integration tests for V6.3 native artifact intent, generation, validation, and DB persistence."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from ai_app.artifact_engine import build_and_validate
from ai_app.artifact_intent import detect_artifact_intent
from ai_app.database import DatabaseManager


def test_artifact_intent_distinguishes_create_code_explain_followup():
    exact_pdf = (
        "Create a professional, downloadable PDF document titled 'Artificial Intelligence: A Complete Guide for Beginners.' "
        "The document should contain 8-10 pages. Use A4 page size. Name the file Artificial_Intelligence_Complete_Guide.pdf. "
        "Do not provide Markdown, source code or conversion instructions. Only generate the requested PDF."
    )
    it = detect_artifact_intent(exact_pdf)
    assert it is not None
    assert it.action == "create"
    assert it.format == "pdf"
    assert it.filename == "Artificial_Intelligence_Complete_Guide.pdf"
    assert it.target_pages == (8, 10)
    assert it.page_size == "A4"
    assert it.only_file is True

    assert detect_artifact_intent("Give me Python code to generate a PDF.") is None
    assert detect_artifact_intent("Explain how PDFs work.") is None
    assert detect_artifact_intent("Summarize this uploaded PDF document.") is None

    conv = detect_artifact_intent("Convert this Word document into PDF.", has_uploaded_docs=True)
    assert conv is not None and conv.action == "convert" and conv.format == "pdf"

    only_fu = detect_artifact_intent(
        "Only PDF",
        history=[
            {"role": "user", "content": "Create a PDF about artificial intelligence."},
            {"role": "assistant", "content": "Here is Markdown..."},
            {"role": "user", "content": "Only PDF"},
        ],
    )
    assert only_fu is not None and only_fu.format == "pdf" and only_fu.only_file is True
    assert "artificial intelligence" in only_fu.source_prompt.lower()

    edit_fu = detect_artifact_intent(
        "Add two more pages",
        prior_artifacts=[{"id": "art1", "format": "pdf", "filename": "Guide.pdf"}],
    )
    assert edit_fu is not None and edit_fu.action == "edit" and edit_fu.parent_artifact_id == "art1"


def test_build_and_validate_all_core_formats(tmp_path: Path):
    rich_spec = {
        "title": "Artificial Intelligence: A Complete Guide for Beginners",
        "subtitle": "Foundations, Architectures, Applications, and Future Outlook",
        "executive_summary": "This guide introduces artificial intelligence from core concepts to modern deep learning.",
        "sections": [
            {
                "heading": f"Section {i}: Core AI Topic {i}",
                "paragraphs": [
                    "Artificial intelligence enables machines to learn patterns, reason over data, and assist human decision-making across industries." * 3,
                    "Modern machine learning systems rely on curated datasets, iterative optimization, and rigorous evaluation." * 3,
                ],
                "bullets": ["Key concept A", "Key concept B", "Key concept C"],
                "table": {"headers": ["Method", "Strength", "Trade-off"], "rows": [["ML", "Fast", "Feature engineering"], ["DL", "Accurate", "Compute cost"]]} if i == 2 else None,
                "chart": {"title": "AI Adoption", "kind": "bar", "labels": ["2020", "2022", "2024", "2026"], "values": [30, 50, 75, 92]} if i == 3 else None,
                "diagram": {"title": "AI Pipeline", "nodes": ["Data", "Features", "Model", "Validation", "Output"]} if i == 4 else None,
                "page_break": True,
            }
            for i in range(1, 8)
        ],
        "references": [{"title": "Stanford AI Index", "url": "https://aiindex.stanford.edu/"}],
    }

    pdf_path = tmp_path / "Artificial_Intelligence_Complete_Guide.pdf"
    pdf_meta = build_and_validate("pdf", rich_spec, pdf_path, page_size="A4", target_pages=(8, 10))
    assert pdf_meta["ok"] is True and 8 <= pdf_meta["page_count"] <= 10 and pdf_meta["file_size"] > 10000

    docx_path = tmp_path / "report.docx"
    assert build_and_validate("docx", rich_spec, docx_path)["ok"] is True

    xlsx_path = tmp_path / "budget.xlsx"
    xlsx_meta = build_and_validate("xlsx", {"title": "Monthly Budget"}, xlsx_path)
    assert xlsx_meta["ok"] is True and xlsx_meta["page_count"] >= 1

    pptx_path = tmp_path / "deck.pptx"
    pptx_meta = build_and_validate("pptx", rich_spec, pptx_path)
    assert pptx_meta["ok"] is True and pptx_meta["page_count"] >= 7

    for fmt, extra in (
        ("csv", {"headers": ["Name", "Score"], "rows": [["Alice", 95], ["Bob", 88]]}),
        ("json", {"json_data": {"ok": True, "items": [1, 2, 3]}}),
        ("md", rich_spec),
        ("txt", rich_spec),
        ("html", rich_spec),
        ("svg", {"title": "Flow"}),
        ("png", {"title": "Chart"}),
        ("py", {"code": "def add(a: int, b: int) -> int:\n    return a + b\n"}),
        ("zip", {"title": "Bundle"}),
    ):
        p = tmp_path / f"test.{fmt}"
        m = build_and_validate(fmt, extra, p)
        assert m["ok"] is True and m["file_size"] > 0
        if fmt == "zip":
            with zipfile.ZipFile(p, "r") as zf:
                assert len(zf.namelist()) >= 2
        if fmt == "json":
            assert json.loads(p.read_text(encoding="utf-8"))["ok"] is True


def test_artifact_db_persistence(tmp_path: Path):
    from ai_app.database import Chat
    db = DatabaseManager(tmp_path / "test.sqlite3")
    with db.session() as s:
        s.add(Chat(id="chat1", title="Artifact Test"))
    art = db.create_artifact(
        artifact_id="art123",
        chat_id="chat1",
        filename="Guide.pdf",
        fmt="pdf",
        mime_type="application/pdf",
        storage_ref="artifacts/Guide.pdf",
    )
    assert art["status"] == "generating"
    updated = db.update_artifact("art123", status="ready", validation_status="valid", file_size=12345, page_count=9, message_id=None)
    assert updated["status"] == "ready" and updated["size_bytes"] == 12345 and updated["page_count"] == 9
    listed = db.list_chat_artifacts("chat1")
    assert len(listed) == 1 and listed[0]["id"] == "art123"


def test_v64_markdown_sanitization_toc_and_quality_review(tmp_path: Path):
    from pypdf import PdfReader
    from docx import Document
    from ai_app.artifact_engine import review_pdf_quality
    from ai_app.artifact_pipeline import _dedupe_and_normalize_spec, _parse_markdown_to_spec

    noisy_md = """# **Artificial Intelligence: A Complete Guide**

--- *A Comprehensive Introduction* ---

## **Cover Page**
**Author:** [Your Name/Organization]
**Date:** [Insert Date]
**Page Size:** A4

## **Table of Contents**
1. Introduction ... 3
2. Architecture ... 5

## **Introduction**
Artificial intelligence uses **machine learning** and *neural networks* with `Python` and [Stanford AI Index](https://aiindex.stanford.edu/).

## **Introduction**
Duplicate heading that should be deduplicated.

## **System Architecture**
```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ Input Data   │ -> │ Model Core   │ -> │ Final Output │
└──────────────┘    └──────────────┘    └──────────────┘
```

## **Comparison**
| Approach | Strength |
|---|---|
| **ML** | Fast |
| **DL** | Expressive |

## **References**
- [Stanford AI Index](https://aiindex.stanford.edu/)
"""
    intent = detect_artifact_intent("Create an 8-10 page educational PDF guide about AI with a diagram and comparison table.")
    assert intent is not None and intent.doc_type == "educational"

    spec = _parse_markdown_to_spec(noisy_md, intent)
    spec = _dedupe_and_normalize_spec(spec, intent)
    headings = [s["heading"] for s in spec["sections"]]
    assert "Cover Page" not in headings
    assert "Table of Contents" not in headings
    assert headings.count("Introduction") == 1
    arch_sec = next(s for s in spec["sections"] if s["heading"] == "System Architecture")
    assert isinstance(arch_sec.get("diagram"), dict) and len(arch_sec["diagram"]["nodes"]) >= 3

    pdf_out = tmp_path / "clean_guide.pdf"
    build_and_validate("pdf", spec, pdf_out, page_size="A4")
    txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf_out)).pages)
    assert "**" not in txt
    assert "```" not in txt
    assert "[Your Name" not in txt
    assert "ThinkFrame AI" not in txt
    assert txt.lower().count("table of contents") == 0 or len(spec["sections"]) >= 4

    q = review_pdf_quality(pdf_out, spec)
    assert "raw_markdown_exposed" not in q["issues"]
    assert "placeholder_text" not in q["issues"]

    docx_out = tmp_path / "clean_guide.docx"
    build_and_validate("docx", spec, docx_out)
    docx_txt = "\n".join(p.text for p in Document(str(docx_out)).paragraphs)
    assert "**" not in docx_txt


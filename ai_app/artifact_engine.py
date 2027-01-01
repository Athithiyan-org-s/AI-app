"""Native multi-format artifact generation and validation engine (PDF, DOCX, XLSX, PPTX, CSV, JSON, HTML, SVG, ZIP, images, source)."""
from __future__ import annotations

import ast
import csv
import io
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MIME_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "csv": "text/csv",
    "txt": "text/plain",
    "md": "text/markdown",
    "json": "application/json",
    "html": "text/html",
    "png": "image/png",
    "jpg": "image/jpeg",
    "svg": "image/svg+xml",
    "zip": "application/zip",
    "py": "text/x-python",
    "js": "application/javascript",
    "ts": "text/typescript",
    "sql": "application/sql",
    "yaml": "application/x-yaml",
    "xml": "application/xml",
}


def _render_chart_png(chart_spec: dict[str, Any], out_path: Path) -> Path:
    labels = [str(x)[:24] for x in (chart_spec.get("labels") or ["2020", "2022", "2024", "2026"])]
    values = [float(v) for v in (chart_spec.get("values") or [25, 48, 74, 92])]
    if len(values) != len(labels):
        n = min(len(labels), len(values))
        labels, values = labels[:n], values[:n]
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=180)
    kind = str(chart_spec.get("kind") or "bar").lower()
    if kind == "line":
        ax.plot(labels, values, marker="o", linewidth=2.4, color="#1D4ED8")
        ax.fill_between(range(len(labels)), values, alpha=0.12, color="#1D4ED8")
    else:
        bars = ax.bar(labels, values, color="#1E40AF", width=0.55)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:g}", ha="center", va="bottom", fontsize=8)
    ax.set_title(str(chart_spec.get("title") or "Overview"), fontsize=11, fontweight="bold", pad=10, color="#0F172A")
    if chart_spec.get("ylabel"):
        ax.set_ylabel(str(chart_spec["ylabel"]), fontsize=9, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _render_diagram_png(diagram_spec: dict[str, Any], out_path: Path) -> Path:
    nodes = [str(n)[:32] for n in (diagram_spec.get("nodes") or [
        "Input Data & Sources",
        "Preprocessing & Features",
        "Model / Inference Core",
        "Validation & Guardrails",
        "User Output & Feedback",
    ])][:6]
    fig, ax = plt.subplots(figsize=(6.6, 2.4), dpi=180)
    ax.set_xlim(0, len(nodes) * 2.2)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    ax.set_title(str(diagram_spec.get("title") or "System Architecture"), fontsize=11, fontweight="bold", color="#0F172A", pad=6)
    colors = ["#DBEAFE", "#E0E7FF", "#EDE9FE", "#DCFCE7", "#FEF3C7", "#F1F5F9"]
    edges = ["#1D4ED8", "#4338CA", "#6D28D9", "#15803D", "#B45309", "#475569"]
    for i, label in enumerate(nodes):
        x = i * 2.2 + 0.15
        box = FancyBboxPatch((x, 0.55), 1.65, 1.05, boxstyle="round,pad=0.08,rounding_size=0.12",
                             facecolor=colors[i % len(colors)], edgecolor=edges[i % len(edges)], linewidth=1.5)
        ax.add_patch(box)
        wrapped = "\n".join(re.findall(r".{1,14}(?:\s+|$)", label)).strip() or label
        ax.text(x + 0.825, 1.075, wrapped, ha="center", va="center", fontsize=8, fontweight="bold", color="#0F172A")
        if i < len(nodes) - 1:
            ax.annotate("", xy=(x + 2.15, 1.075), xytext=(x + 1.83, 1.075),
                        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6))
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _register_unicode_fonts() -> tuple[str, str]:
    """Register a clean Unicode TTF font on Windows if available, else Helvetica."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        ("TFAUnicode", r"C:\Windows\Fonts\arial.ttf", "TFAUnicode-Bold", r"C:\Windows\Fonts\arialbd.ttf"),
        ("TFAUnicode", r"C:\Windows\Fonts\Nirmala.ttf", "TFAUnicode-Bold", r"C:\Windows\Fonts\NirmalaB.ttf"),
    ]
    for reg_name, reg_path, bold_name, bold_path in candidates:
        if Path(reg_path).exists():
            try:
                if reg_name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(reg_name, reg_path))
                if Path(bold_path).exists() and bold_name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                    return reg_name, bold_name
                return reg_name, reg_name
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold"


def build_pdf(
    spec: dict[str, Any],
    out_path: Path,
    *,
    page_size: str = "A4",
    orientation: str = "portrait",
    target_pages: tuple[int, int] | None = None,
) -> int:
    """Build a professional multi-page ReportLab PDF with cover, TOC, headers/footers, tables, and charts."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, LETTER, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        Image,
        NextPageTemplate,
        PageBreak,
        PageTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.platypus.tableofcontents import TableOfContents

    base_font, bold_font = _register_unicode_fonts()
    ps = LETTER if page_size.lower() == "letter" else A4
    if orientation.lower() == "landscape":
        ps = landscape(ps)

    title = str(spec.get("title") or "Document")
    subtitle = str(spec.get("subtitle") or "Prepared with ThinkFrame AI — TFA 1.1")
    author = str(spec.get("author") or "ThinkFrame AI — TFA 1.1")
    date_str = str(spec.get("date") or datetime.now().strftime("%B %d, %Y"))
    sections = list(spec.get("sections") or [])
    references = list(spec.get("references") or [])

    styles = getSampleStyleSheet()
    s_cover_title = ParagraphStyle("TFACoverTitle", parent=styles["Title"], fontName=bold_font, fontSize=24, leading=30, textColor=colors.HexColor("#0F172A"), spaceAfter=12)
    s_cover_sub = ParagraphStyle("TFACoverSub", parent=styles["Normal"], fontName=base_font, fontSize=12.5, leading=18, textColor=colors.HexColor("#334155"), spaceAfter=18)
    s_h1 = ParagraphStyle("TFAH1", parent=styles["Heading1"], fontName=bold_font, fontSize=15.5, leading=20, textColor=colors.HexColor("#1E3A8A"), spaceBefore=12, spaceAfter=6)
    s_h2 = ParagraphStyle("TFAH2", parent=styles["Heading2"], fontName=bold_font, fontSize=12.2, leading=16, textColor=colors.HexColor("#1E293B"), spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("TFABody", parent=styles["Normal"], fontName=base_font, fontSize=10.5, leading=15.5, textColor=colors.HexColor("#1F2937"), spaceAfter=7)
    s_bullet = ParagraphStyle("TFABullet", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=4)
    s_cell = ParagraphStyle("TFACell", parent=s_body, fontSize=9.2, leading=13, spaceAfter=0)
    s_cell_hdr = ParagraphStyle("TFACellHdr", parent=s_cell, fontName=bold_font, textColor=colors.white)
    s_toc_1 = ParagraphStyle("TFAToc1", fontName=bold_font, fontSize=10.5, leading=15, leftIndent=0, firstLineIndent=0, spaceAfter=4, textColor=colors.HexColor("#0F172A"))
    s_toc_2 = ParagraphStyle("TFAToc2", fontName=base_font, fontSize=9.5, leading=13.5, leftIndent=14, firstLineIndent=0, spaceAfter=2, textColor=colors.HexColor("#475569"))

    class NumberedDoc(BaseDocTemplate):
        def afterFlowable(self, flowable):
            if isinstance(flowable, Paragraph):
                text_val = flowable.getPlainText()
                if flowable.style.name == "TFAH1":
                    self.notify("TOCEntry", (0, text_val, self.page))
                elif flowable.style.name == "TFAH2":
                    self.notify("TOCEntry", (1, text_val, self.page))

    def _draw_cover(canvas, doc):
        canvas.saveState()
        w, h = ps
        canvas.setFillColor(colors.HexColor("#1E3A8A"))
        canvas.rect(0, h - 22 * mm, w, 22 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont(bold_font, 11)
        canvas.drawString(18 * mm, h - 13.5 * mm, "ThinkFrame AI — TFA 1.1")
        canvas.setFillColor(colors.HexColor("#E2E8F0"))
        canvas.rect(18 * mm, 24 * mm, w - 36 * mm, 0.6, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.setFont(base_font, 9)
        canvas.drawString(18 * mm, 16 * mm, f"{author}  |  {date_str}")
        canvas.restoreState()

    def _draw_content(canvas, doc):
        canvas.saveState()
        w, h = ps
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, h - 14 * mm, w - 18 * mm, h - 14 * mm)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.setFont(base_font, 8.5)
        canvas.drawString(18 * mm, h - 11.5 * mm, title[:75])
        canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
        canvas.drawString(18 * mm, 9 * mm, "ThinkFrame AI — TFA 1.1")
        canvas.drawRightString(w - 18 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    def _safe_xml(val: str) -> str:
        return (val or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    tmp_imgs: list[Path] = []
    try:
        doc = NumberedDoc(str(out_path), pagesize=ps, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=20 * mm, bottomMargin=18 * mm, title=title, author=author)
        frame_cover = Frame(18 * mm, 28 * mm, ps[0] - 36 * mm, ps[1] - 58 * mm, id="cover")
        frame_body = Frame(18 * mm, 18 * mm, ps[0] - 36 * mm, ps[1] - 38 * mm, id="body")
        doc.addPageTemplates([
            PageTemplate(id="Cover", frames=[frame_cover], onPage=_draw_cover),
            PageTemplate(id="Content", frames=[frame_body], onPage=_draw_content),
        ])

        story: list[Any] = []
        # Cover page
        story.append(Spacer(1, 24 * mm))
        story.append(Paragraph(_safe_xml(title), s_cover_title))
        story.append(Paragraph(_safe_xml(subtitle), s_cover_sub))
        if spec.get("executive_summary"):
            box_tbl = Table([[Paragraph(_safe_xml(str(spec["executive_summary"])), s_body)]], colWidths=[doc.width])
            box_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]))
            story.append(box_tbl)
        story.append(NextPageTemplate("Content"))
        story.append(PageBreak())

        # Table of Contents
        if len(sections) >= 3 or (target_pages and target_pages[0] >= 4):
            story.append(Paragraph("Table of Contents", s_h1))
            toc = TableOfContents()
            toc.levelStyles = [s_toc_1, s_toc_2]
            story.append(toc)
            story.append(PageBreak())

        # Sections
        for idx, sec in enumerate(sections):
            heading = str(sec.get("heading") or f"Section {idx + 1}")
            story.append(Paragraph(_safe_xml(heading), s_h1))
            for p_text in (sec.get("paragraphs") or []):
                if str(p_text).strip():
                    story.append(Paragraph(_safe_xml(str(p_text)), s_body))
            for sub in (sec.get("subsections") or []):
                if sub.get("heading"):
                    story.append(Paragraph(_safe_xml(str(sub["heading"])), s_h2))
                for p_text in (sub.get("paragraphs") or []):
                    if str(p_text).strip():
                        story.append(Paragraph(_safe_xml(str(p_text)), s_body))
                for b in (sub.get("bullets") or []):
                    story.append(Paragraph(f"• {_safe_xml(str(b))}", s_bullet))
            for b in (sec.get("bullets") or []):
                story.append(Paragraph(f"• {_safe_xml(str(b))}", s_bullet))

            # Table
            tbl_data = sec.get("table")
            if isinstance(tbl_data, dict) and tbl_data.get("headers") and tbl_data.get("rows"):
                headers = [Paragraph(_safe_xml(str(h)), s_cell_hdr) for h in tbl_data["headers"]]
                rows = [[Paragraph(_safe_xml(str(c)), s_cell) for c in row[:len(headers)]] for row in tbl_data["rows"]]
                col_w = doc.width / max(1, len(headers))
                t = Table([headers] + rows, colWidths=[col_w] * len(headers), repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]))
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 8))

            # Chart
            if isinstance(sec.get("chart"), dict):
                img_p = out_path.parent / f"_tmp_chart_{out_path.stem}_{idx}.png"
                _render_chart_png(sec["chart"], img_p)
                tmp_imgs.append(img_p)
                story.append(Spacer(1, 4))
                story.append(Image(str(img_p), width=min(doc.width, 155 * mm), height=80 * mm))
                story.append(Spacer(1, 6))

            # Diagram
            if isinstance(sec.get("diagram"), dict):
                img_p = out_path.parent / f"_tmp_diag_{out_path.stem}_{idx}.png"
                _render_diagram_png(sec["diagram"], img_p)
                tmp_imgs.append(img_p)
                story.append(Spacer(1, 4))
                story.append(Image(str(img_p), width=min(doc.width, 165 * mm), height=60 * mm))
                story.append(Spacer(1, 6))

            if sec.get("page_break"):
                story.append(PageBreak())

        if references:
            story.append(Paragraph("References", s_h1))
            for ref in references:
                if isinstance(ref, dict):
                    label = _safe_xml(str(ref.get("title") or ref.get("url") or "Reference"))
                    url = str(ref.get("url") or "").strip()
                    if url.startswith(("http://", "https://")):
                        story.append(Paragraph(f'• {label}: <link href="{_safe_xml(url)}" color="#1D4ED8">{_safe_xml(url)}</link>', s_bullet))
                    else:
                        story.append(Paragraph(f"• {label}", s_bullet))
                else:
                    story.append(Paragraph(f"• {_safe_xml(str(ref))}", s_bullet))

        doc.multiBuild(story)
    finally:
        for p in tmp_imgs:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    from pypdf import PdfReader
    reader = PdfReader(str(out_path))
    pages = len(reader.pages)
    if pages < 1:
        raise ValueError("Generated PDF has 0 pages.")
    extracted = " ".join((p.extract_text() or "") for p in reader.pages[:3]).strip()
    if len(extracted) < 30:
        raise ValueError("Generated PDF failed text-selectability validation.")
    return pages


def build_docx(spec: dict[str, Any], out_path: Path) -> int:
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    title = str(spec.get("title") or "Document")
    doc.add_heading(title, level=0)
    if spec.get("subtitle"):
        doc.add_paragraph(str(spec["subtitle"]))
    if spec.get("executive_summary"):
        doc.add_paragraph(str(spec["executive_summary"]))

    tmp_imgs: list[Path] = []
    try:
        for idx, sec in enumerate(spec.get("sections") or []):
            doc.add_heading(str(sec.get("heading") or f"Section {idx + 1}"), level=1)
            for p_text in (sec.get("paragraphs") or []):
                doc.add_paragraph(str(p_text))
            for sub in (sec.get("subsections") or []):
                if sub.get("heading"):
                    doc.add_heading(str(sub["heading"]), level=2)
                for p_text in (sub.get("paragraphs") or []):
                    doc.add_paragraph(str(p_text))
                for b in (sub.get("bullets") or []):
                    doc.add_paragraph(str(b), style="List Bullet")
            for b in (sec.get("bullets") or []):
                doc.add_paragraph(str(b), style="List Bullet")
            tbl_data = sec.get("table")
            if isinstance(tbl_data, dict) and tbl_data.get("headers") and tbl_data.get("rows"):
                headers = [str(h) for h in tbl_data["headers"]]
                t = doc.add_table(rows=1, cols=len(headers))
                t.style = "Table Grid"
                for c_idx, h in enumerate(headers):
                    t.rows[0].cells[c_idx].text = h
                for r in tbl_data["rows"]:
                    row_cells = t.add_row().cells
                    for c_idx, val in enumerate(r[:len(headers)]):
                        row_cells[c_idx].text = str(val)
            if isinstance(sec.get("chart"), dict):
                img_p = out_path.parent / f"_tmp_docx_chart_{idx}.png"
                _render_chart_png(sec["chart"], img_p)
                tmp_imgs.append(img_p)
                doc.add_picture(str(img_p), width=Inches(5.8))
        if spec.get("references"):
            doc.add_heading("References", level=1)
            for ref in spec["references"]:
                doc.add_paragraph(str(ref.get("title", ref) if isinstance(ref, dict) else ref), style="List Bullet")
        doc.save(str(out_path))
    finally:
        for p in tmp_imgs:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    # Validate
    reopened = Document(str(out_path))
    if not reopened.paragraphs:
        raise ValueError("Generated DOCX is empty.")
    return max(1, len(reopened.paragraphs) // 18 + 1)


def build_xlsx(spec: dict[str, Any], out_path: Path) -> int:
    from openpyxl import Workbook, load_workbook
    from openpyxl.chart import BarChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    sheets = spec.get("sheets") or []
    if not sheets:
        # Build from first table or default structured budget/data
        first_tbl = next((s.get("table") for s in (spec.get("sections") or []) if isinstance(s.get("table"), dict)), None)
        if first_tbl:
            sheets = [{"name": "Data", "headers": first_tbl.get("headers", []), "rows": first_tbl.get("rows", [])}]
        else:
            sheets = [{
                "name": "Monthly_Budget",
                "headers": ["Category", "Planned", "Actual", "Variance"],
                "rows": [
                    ["Housing", 1500, 1500, "=B2-C2"],
                    ["Utilities", 220, 195, "=B3-C3"],
                    ["Groceries", 450, 480, "=B4-C4"],
                    ["Transportation", 180, 160, "=B5-C5"],
                    ["Total", "=SUM(B2:B5)", "=SUM(C2:C5)", "=SUM(D2:D5)"],
                ],
                "chart": True,
            }]

    header_fill = PatternFill("solid", fgColor="1E3A8A")
    alt_fill = PatternFill("solid", fgColor="F1F5F9")
    for s_idx, sh in enumerate(sheets):
        ws = wb.active if s_idx == 0 else wb.create_sheet()
        ws.title = str(sh.get("name") or f"Sheet{s_idx + 1}")[:31]
        ws.freeze_panes = "A2"
        headers = [str(h) for h in (sh.get("headers") or ["Item", "Value"])]
        rows = sh.get("rows") or []
        all_rows = [headers] + rows
        widths = [12] * len(headers)
        for r_idx, row in enumerate(all_rows, 1):
            for c_idx, val in enumerate(row[:len(headers)], 1):
                cell = ws.cell(r_idx, c_idx)
                if isinstance(val, str) and val.startswith("="):
                    cell.value = val
                elif isinstance(val, (int, float)):
                    cell.value = val
                else:
                    s_val = str(val)
                    if r_idx > 1 and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s_val.strip()):
                        cell.value = float(s_val) if "." in s_val else int(s_val)
                    else:
                        cell.value = s_val
                if r_idx == 1:
                    cell.fill = header_fill
                    cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
                elif r_idx % 2 == 0:
                    cell.fill = alt_fill
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                widths[c_idx - 1] = min(45, max(widths[c_idx - 1], len(str(val)) + 4))
        for c_idx, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(c_idx)].width = w
        if sh.get("chart") and len(rows) >= 2 and len(headers) >= 2:
            chart = BarChart()
            chart.title = str(spec.get("title") or ws.title)
            data_ref = Reference(ws, min_col=2, min_row=1, max_col=min(3, len(headers)), max_row=len(rows))
            cats = Reference(ws, min_col=1, min_row=2, max_row=len(rows))
            chart.add_data(data_ref, titles_from_data=True)
            chart.set_categories(cats)
            ws.add_chart(chart, f"F2")

    wb.save(str(out_path))
    reopened = load_workbook(str(out_path))
    if not reopened.sheetnames:
        raise ValueError("Generated XLSX has no sheets.")
    return len(reopened.sheetnames)


def build_pptx(spec: dict[str, Any], out_path: Path) -> int:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    deck = Presentation()
    title = str(spec.get("title") or "Presentation")
    subtitle = str(spec.get("subtitle") or "Prepared with ThinkFrame AI — TFA 1.1")
    slide0 = deck.slides.add_slide(deck.slide_layouts[0])
    slide0.shapes.title.text = title
    if len(slide0.placeholders) > 1:
        slide0.placeholders[1].text = subtitle

    tmp_imgs: list[Path] = []
    try:
        for idx, sec in enumerate(spec.get("sections") or []):
            slide = deck.slides.add_slide(deck.slide_layouts[1])
            slide.shapes.title.text = str(sec.get("heading") or f"Slide {idx + 2}")
            body_lines = [str(b) for b in (sec.get("bullets") or [])]
            if not body_lines:
                body_lines = [str(p)[:220] for p in (sec.get("paragraphs") or [])[:4]]
            if len(slide.placeholders) > 1:
                tf = slide.placeholders[1].text_frame
                tf.text = body_lines[0] if body_lines else ""
                for line in body_lines[1:7]:
                    p = tf.add_paragraph()
                    p.text = line
                    p.font.size = Pt(16)
            if isinstance(sec.get("chart"), dict):
                img_p = out_path.parent / f"_tmp_pptx_chart_{idx}.png"
                _render_chart_png(sec["chart"], img_p)
                tmp_imgs.append(img_p)
                slide.shapes.add_picture(str(img_p), Inches(4.8), Inches(2.0), width=Inches(4.6))
        deck.save(str(out_path))
    finally:
        for p in tmp_imgs:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    reopened = Presentation(str(out_path))
    if not reopened.slides:
        raise ValueError("Generated PPTX has 0 slides.")
    return len(reopened.slides)


def build_and_validate(
    fmt: str,
    spec: dict[str, Any],
    out_path: Path,
    *,
    page_size: str = "A4",
    orientation: str = "portrait",
    target_pages: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Generate an artifact of the requested format, validate it, and return metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower()
    page_count: int | None = None

    if fmt == "pdf":
        page_count = build_pdf(spec, out_path, page_size=page_size, orientation=orientation, target_pages=target_pages)
    elif fmt == "docx":
        page_count = build_docx(spec, out_path)
    elif fmt == "xlsx":
        page_count = build_xlsx(spec, out_path)
    elif fmt == "pptx":
        page_count = build_pptx(spec, out_path)
    elif fmt == "csv":
        headers = spec.get("headers") or ["Column1", "Column2"]
        rows = spec.get("rows") or []
        if not rows:
            first_tbl = next((s.get("table") for s in (spec.get("sections") or []) if isinstance(s.get("table"), dict)), None)
            if first_tbl:
                headers, rows = first_tbl.get("headers", headers), first_tbl.get("rows", [])
        buf = io.StringIO(newline="")
        w = csv.writer(buf)
        w.writerow(headers)
        for r in rows:
            w.writerow(r)
        out_path.write_text(buf.getvalue(), encoding="utf-8-sig")
        with open(out_path, "r", encoding="utf-8-sig", newline="") as f:
            list(csv.reader(f))
    elif fmt == "json":
        payload = spec.get("json_data") if "json_data" in spec else spec
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        json.loads(out_path.read_text(encoding="utf-8"))
    elif fmt in ("txt", "md"):
        lines = [f"# {spec.get('title', 'Document')}" if fmt == "md" else str(spec.get("title", "Document")), ""]
        if spec.get("executive_summary"):
            lines.append(str(spec["executive_summary"]))
            lines.append("")
        for sec in spec.get("sections") or []:
            lines.append(f"## {sec.get('heading', '')}" if fmt == "md" else str(sec.get("heading", "")).upper())
            for p_text in sec.get("paragraphs") or []:
                lines.append(str(p_text))
            for b in sec.get("bullets") or []:
                lines.append(f"- {b}")
            lines.append("")
        out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    elif fmt == "html":
        title = str(spec.get("title") or "Document")
        body_parts = [f"<h1>{title}</h1>"]
        for sec in spec.get("sections") or []:
            body_parts.append(f"<h2>{sec.get('heading', '')}</h2>")
            for p_text in sec.get("paragraphs") or []:
                body_parts.append(f"<p>{p_text}</p>")
            if sec.get("bullets"):
                body_parts.append("<ul>" + "".join(f"<li>{b}</li>" for b in sec["bullets"]) + "</ul>")
        html = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:40px auto;padding:0 20px;line-height:1.6;color:#1e293b}}</style></head><body>{''.join(body_parts)}</body></html>"
        out_path.write_text(html, encoding="utf-8")
    elif fmt == "svg":
        svg = str(spec.get("svg_content") or (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 220">'
            '<rect width="640" height="220" rx="12" fill="#f8fafc" stroke="#cbd5e1"/>'
            f'<text x="320" y="115" text-anchor="middle" font-family="sans-serif" font-size="20" fill="#0f172a">{spec.get("title", "Diagram")}</text>'
            '</svg>'
        ))
        out_path.write_text(svg, encoding="utf-8")
    elif fmt in ("png", "jpg"):
        chart_spec = spec.get("chart") or {"title": spec.get("title", "Chart"), "labels": ["Q1", "Q2", "Q3", "Q4"], "values": [24, 38, 52, 69]}
        _render_chart_png(chart_spec, out_path)
        from PIL import Image as PILImage
        with PILImage.open(out_path) as im:
            im.verify()
    elif fmt == "zip":
        files = spec.get("files") or [
            {"filename": "summary.md", "format": "md", "spec": spec},
            {"filename": "data.json", "format": "json", "spec": {"json_data": spec}},
        ]
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in files:
                sub_name = Path(str(item.get("filename", "item.txt"))).name
                sub_fmt = str(item.get("format") or sub_name.rsplit(".", 1)[-1]).lower()
                tmp_sub = out_path.parent / f"_zip_{out_path.stem}_{sub_name}"
                try:
                    build_and_validate(sub_fmt, item.get("spec") or spec, tmp_sub)
                    zf.write(tmp_sub, arcname=sub_name)
                finally:
                    tmp_sub.unlink(missing_ok=True)
        with zipfile.ZipFile(out_path, "r") as zf:
            if zf.testzip() is not None:
                raise ValueError("Generated ZIP failed CRC check.")
    elif fmt in ("py", "js", "ts", "sql", "yaml", "xml"):
        code = str(spec.get("code") or "")
        if fmt == "py" and code.strip():
            ast.parse(code)
        out_path.write_text(code, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported artifact format: {fmt}")

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ValueError("Artifact file was not created or is empty.")

    return {
        "ok": True,
        "format": fmt,
        "mime_type": MIME_TYPES.get(fmt, "application/octet-stream"),
        "file_size": out_path.stat().st_size,
        "page_count": page_count,
    }

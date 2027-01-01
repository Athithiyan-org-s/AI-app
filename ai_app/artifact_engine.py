"""Native multi-format artifact generation and validation engine (PDF, DOCX, XLSX, PPTX, CSV, JSON, HTML, SVG, ZIP, images, source)."""
from __future__ import annotations

import ast
import csv
import html as html_lib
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

_DOCUMENT_STYLES: dict[str, dict[str, Any]] = {
    "educational": {
        "tag": "FOUNDATIONS / GUIDE",
        "primary": "#0F172A",
        "accent": "#0F766E",
        "tint": "#F0FDFA",
        "row_alt": "#F1F5F9",
        "border": "#CBD5E1",
        "ink": "#1E293B",
        "muted": "#64748B",
    },
    "business": {
        "tag": "BUSINESS REPORT",
        "primary": "#0F172A",
        "accent": "#0F766E",
        "tint": "#F0FDFA",
        "row_alt": "#F8FAFC",
        "border": "#CBD5E1",
        "ink": "#1E293B",
        "muted": "#475569",
    },
    "academic": {
        "tag": "ACADEMIC REPORT",
        "primary": "#312E81",
        "accent": "#4338CA",
        "tint": "#EEF2FF",
        "row_alt": "#F8FAFC",
        "border": "#CBD5E1",
        "ink": "#1F2937",
        "muted": "#6B7280",
    },
    "technical": {
        "tag": "TECHNICAL DOCUMENTATION",
        "primary": "#0F172A",
        "accent": "#1D4ED8",
        "tint": "#F1F5F9",
        "row_alt": "#F8FAFC",
        "border": "#CBD5E1",
        "ink": "#0F172A",
        "muted": "#475569",
    },
    "resume": {
        "tag": "CURRICULUM VITAE",
        "primary": "#1E293B",
        "accent": "#2563EB",
        "tint": "#F8FAFC",
        "row_alt": "#F8FAFC",
        "border": "#CBD5E1",
        "ink": "#1E293B",
        "muted": "#64748B",
    },
    "general": {
        "tag": "DOCUMENT",
        "primary": "#1E3A8A",
        "accent": "#1D4ED8",
        "tint": "#F8FAFC",
        "row_alt": "#F1F5F9",
        "border": "#CBD5E1",
        "ink": "#1F2937",
        "muted": "#64748B",
    },
}


def strip_markdown_syntax(text: str, *, keep_link_urls: bool = False) -> str:
    """Remove raw Markdown markers from plain-text contexts cleanly."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"^#{1,6}\s+", "", s)
    s = re.sub(r"^[-*_]{3,}\s*$", "", s)
    if keep_link_urls:
        s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1 (\2)", s)
    else:
        s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_]+)__", r"\1", s)
    s = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = s.replace("**", "").replace("__", "")
    return re.sub(r"\s{2,}", " ", s).strip()


def _markdown_to_rl_xml(text: str, *, link_color: str = "#1D4ED8") -> str:
    """Convert inline Markdown (**bold**, *italic*, `code`, [text](url)) into valid ReportLab Paragraph XML."""
    raw = (text or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"^#{1,6}\s+", "", raw)
    raw = re.sub(r"\s*[-*_]{3,}\s*", " ", raw).strip()

    tokens: list[str] = []

    def _stash(xml_frag: str) -> str:
        idx = len(tokens)
        tokens.append(xml_frag)
        return f"\x00RL{idx}\x00"

    def _esc(val: str) -> str:
        return val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    # Links first
    raw = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        lambda m: _stash(
            f'<link href="{_esc(m.group(2))}" color="{link_color}"><u>{_esc(m.group(2) if m.group(1).strip() == m.group(2).strip() else m.group(1))}</u></link>'
        ),
        raw,
    )
    # Inline code
    raw = re.sub(
        r"`([^`\n]+)`",
        lambda m: _stash(f'<font name="Courier" size="9.5">{_esc(m.group(1))}</font>'),
        raw,
    )
    # Bold
    raw = re.sub(
        r"\*\*([^*\n]+)\*\*|__([^_\n]+)__",
        lambda m: _stash(f"<b>{_esc(m.group(1) or m.group(2))}</b>"),
        raw,
    )
    # Italic (avoid snake_case)
    raw = re.sub(
        r"(?<!\w)\*([^*\n]+)\*(?!\w)",
        lambda m: _stash(f"<i>{_esc(m.group(1))}</i>"),
        raw,
    )

    # Escape remaining plain text and strip any leftover unmatched ** or __
    escaped = _esc(raw).replace("**", "").replace("__", "")
    # Replace in reverse order so nested tokens (e.g. **Use `code`**) expand cleanly.
    for idx in range(len(tokens) - 1, -1, -1):
        escaped = escaped.replace(f"\x00RL{idx}\x00", tokens[idx])
    return escaped


def _add_docx_formatted_paragraph(doc: Any, text: str, *, style: str | None = None) -> Any:
    """Add a python-docx paragraph with bold, italic, and inline code runs instead of raw Markdown."""
    from docx.shared import Pt

    raw = re.sub(r"^#{1,6}\s+", "", (text or "").strip())
    raw = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1 (\2)", raw)
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    pattern = re.compile(r"(\*\*[^*\n]+\*\*|__[^_\n]+__|`[^`\n]+`|(?<!\w)\*[^*\n]+\*(?!\w))")
    pos = 0
    for m in pattern.finditer(raw):
        if m.start() > pos:
            p.add_run(raw[pos:m.start()].replace("**", "").replace("__", ""))
        tok = m.group(0)
        if tok.startswith("**") or tok.startswith("__"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        elif tok.startswith("*"):
            r = p.add_run(tok[1:-1])
            r.italic = True
        pos = m.end()
    if pos < len(raw):
        p.add_run(raw[pos:].replace("**", "").replace("__", ""))
    return p


def _render_chart_png(chart_spec: dict[str, Any], out_path: Path) -> Path:
    labels = [str(x)[:26] for x in (chart_spec.get("labels") or [])]
    values = [float(v) for v in (chart_spec.get("values") or [])]
    n = min(len(labels), len(values))
    if n == 0:
        raise ValueError("Chart requires non-empty labels and values.")
    labels, values = labels[:n], values[:n]

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
    kind = str(chart_spec.get("kind") or "bar").lower()
    if kind == "line":
        ax.plot(labels, values, marker="o", linewidth=2.4, color="#1D4ED8")
        ax.fill_between(range(len(labels)), values, alpha=0.12, color="#1D4ED8")
    else:
        bars = ax.bar(labels, values, color="#1E40AF", width=0.52)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:g}", ha="center", va="bottom", fontsize=8.5)
    ax.set_title(strip_markdown_syntax(str(chart_spec.get("title") or "Chart")), fontsize=11, fontweight="bold", pad=10, color="#0F172A")
    if chart_spec.get("ylabel"):
        ax.set_ylabel(strip_markdown_syntax(str(chart_spec["ylabel"])), fontsize=9, color="#334155")
    ax.tick_params(axis="x", labelsize=8.5)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if chart_spec.get("source"):
        fig.text(0.02, 0.01, f"Source: {strip_markdown_syntax(str(chart_spec['source']))}", fontsize=7.5, color="#64748B")
    plt.tight_layout(rect=(0, 0.04 if chart_spec.get("source") else 0, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _render_diagram_png(diagram_spec: dict[str, Any], out_path: Path) -> Path:
    """Render a clean multi-node or serpentine vector-crisp architecture/process diagram."""
    raw_nodes = [strip_markdown_syntax(str(n))[:42] for n in (diagram_spec.get("nodes") or []) if str(n).strip()]
    if len(raw_nodes) < 2:
        raw_nodes = [
            "Input Data & Sources",
            "Preprocessing & Features",
            "Model / Reasoning Core",
            "Validation & Guardrails",
            "Application Output",
        ]
    nodes = raw_nodes[:8]
    cols = 4 if len(nodes) > 4 else len(nodes)
    rows = 2 if len(nodes) > 4 else 1

    fig_w = 6.8
    fig_h = 3.5 if rows == 2 else 2.2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    x_span = cols * 2.35
    y_span = rows * 2.1 + 0.4
    ax.set_xlim(0, x_span)
    ax.set_ylim(0, y_span)
    ax.axis("off")
    ax.set_title(strip_markdown_syntax(str(diagram_spec.get("title") or "System Architecture")), fontsize=11, fontweight="bold", color="#0F172A", pad=8)

    fills = ["#DBEAFE", "#E0E7FF", "#EDE9FE", "#DCFCE7", "#FEF3C7", "#FCE7F3", "#E0F2FE", "#F1F5F9"]
    edges = ["#1D4ED8", "#4338CA", "#6D28D9", "#15803D", "#B45309", "#BE185D", "#0369A1", "#475569"]

    coords: list[tuple[float, float]] = []
    for i, label in enumerate(nodes):
        r = i // cols
        c = i % cols
        # Serpentine layout on 2nd row so arrows flow naturally
        if r == 1:
            c = (cols - 1) - c
        x = c * 2.35 + 0.18
        y = (rows - 1 - r) * 2.0 + 0.35
        coords.append((x, y))
        box = FancyBboxPatch(
            (x, y), 1.80, 1.15,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fills[i % len(fills)],
            edgecolor=edges[i % len(edges)],
            linewidth=1.5,
        )
        ax.add_patch(box)
        wrapped = "\n".join(re.findall(r".{1,16}(?:\s+|$)", label)).strip() or label
        ax.text(x + 0.90, y + 0.575, wrapped, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")

    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        if abs(y1 - y2) < 0.1:
            if x2 > x1:
                ax.annotate("", xy=(x2 - 0.05, y2 + 0.575), xytext=(x1 + 1.85, y1 + 0.575),
                            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6))
            else:
                ax.annotate("", xy=(x2 + 1.85, y2 + 0.575), xytext=(x1 - 0.05, y1 + 0.575),
                            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6))
        else:
            ax.annotate("", xy=(x2 + 0.90, y2 + 1.22), xytext=(x1 + 0.90, y1 - 0.05),
                        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6))

    plt.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def _register_unicode_fonts() -> tuple[str, str, str]:
    """Register clean Unicode TTF fonts (regular, bold, italic) on Windows if available."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [
        ("TFAUnicode", r"C:\Windows\Fonts\arial.ttf", "TFAUnicode-Bold", r"C:\Windows\Fonts\arialbd.ttf", "TFAUnicode-Italic", r"C:\Windows\Fonts\ariali.ttf"),
        ("TFAUnicode", r"C:\Windows\Fonts\calibri.ttf", "TFAUnicode-Bold", r"C:\Windows\Fonts\calibrib.ttf", "TFAUnicode-Italic", r"C:\Windows\Fonts\calibrii.ttf"),
        ("TFAUnicode", r"C:\Windows\Fonts\Nirmala.ttf", "TFAUnicode-Bold", r"C:\Windows\Fonts\NirmalaB.ttf", "", ""),
    ]
    for reg_name, reg_path, bold_name, bold_path, ital_name, ital_path in candidates:
        if Path(reg_path).exists():
            try:
                if reg_name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(reg_name, reg_path))
                b_out = reg_name
                if bold_path and Path(bold_path).exists():
                    if bold_name not in pdfmetrics.getRegisteredFontNames():
                        pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                    b_out = bold_name
                i_out = reg_name
                if ital_path and Path(ital_path).exists():
                    if ital_name not in pdfmetrics.getRegisteredFontNames():
                        pdfmetrics.registerFont(TTFont(ital_name, ital_path))
                    i_out = ital_name
                pdfmetrics.registerFontFamily(reg_name, normal=reg_name, bold=b_out, italic=i_out, boldItalic=b_out)
                return reg_name, b_out, i_out
            except Exception:
                continue
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"


def _compute_col_widths(headers: list[str], rows: list[list[Any]], avail_width: float) -> list[float]:
    """Compute proportional column widths based on content length so tables wrap cleanly without clipping."""
    n = max(1, len(headers))
    weights = [max(8, len(str(h))) for h in headers]
    for r in rows[:15]:
        for idx in range(min(n, len(r))):
            weights[idx] = max(weights[idx], min(48, len(str(r[idx]))))
    total = sum(weights) or n
    raw_widths = [max(avail_width * 0.12, avail_width * (w / total)) for w in weights]
    scale = avail_width / sum(raw_widths)
    return [w * scale for w in raw_widths]


def build_pdf(
    spec: dict[str, Any],
    out_path: Path,
    *,
    page_size: str = "A4",
    orientation: str = "portrait",
    target_pages: tuple[int, int] | None = None,
) -> int:
    """Build a polished multi-page ReportLab PDF with adaptive styling, single authoritative TOC, wrapped tables, and vector-crisp visuals."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, LETTER, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        Image,
        KeepTogether,
        NextPageTemplate,
        PageBreak,
        PageTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.platypus.tableofcontents import TableOfContents

    base_font, bold_font, _ = _register_unicode_fonts()
    ps = LETTER if page_size.lower() == "letter" else A4
    if orientation.lower() == "landscape":
        ps = landscape(ps)

    doc_type = str(spec.get("doc_type") or "general").lower()
    palette = _DOCUMENT_STYLES.get(doc_type, _DOCUMENT_STYLES["general"])
    c_primary = colors.HexColor(palette["primary"])
    c_accent = colors.HexColor(palette["accent"])
    c_tint = colors.HexColor(palette["tint"])
    c_row_alt = colors.HexColor(palette["row_alt"])
    c_border = colors.HexColor(palette["border"])
    c_ink = colors.HexColor(palette["ink"])
    c_muted = colors.HexColor(palette["muted"])

    title = strip_markdown_syntax(str(spec.get("title") or "Document"))
    raw_sub = strip_markdown_syntax(str(spec.get("subtitle") or ""))
    subtitle = "" if ("thinkframe" in raw_sub.lower() or raw_sub.lower() == title.lower()) else raw_sub
    raw_author = strip_markdown_syntax(str(spec.get("author") or ""))
    author = "" if ("thinkframe" in raw_author.lower() or "[your" in raw_author.lower()) else raw_author
    date_str = str(spec.get("date") or datetime.now().strftime("%B %d, %Y"))
    sections = list(spec.get("sections") or [])
    references = list(spec.get("references") or [])

    is_resume = doc_type == "resume"
    include_cover = (not is_resume) and (len(sections) >= 4 or (target_pages is not None and target_pages[0] >= 4))
    include_toc = (not is_resume) and (len(sections) >= 4 or (target_pages is not None and target_pages[0] >= 5))

    is_long_guide = (not is_resume) and (target_pages is not None and target_pages[0] >= 6)
    body_size = 10.8 if is_long_guide else 10.2
    body_lead = 16.2 if is_long_guide else 15.0
    body_after = 8.0 if is_long_guide else 6.5

    styles = getSampleStyleSheet()
    s_tag = ParagraphStyle("TFATag", fontName=bold_font, fontSize=9.5, leading=12, textColor=c_accent, spaceAfter=8)
    s_cover_title = ParagraphStyle("TFACoverTitle", parent=styles["Title"], fontName=bold_font, fontSize=25, leading=31, textColor=c_primary, spaceAfter=10, alignment=0)
    s_cover_sub = ParagraphStyle("TFACoverSub", parent=styles["Normal"], fontName=base_font, fontSize=12.5, leading=18, textColor=c_muted, spaceAfter=16)
    s_toc_title = ParagraphStyle("TFATocTitle", fontName=bold_font, fontSize=16, leading=21, textColor=c_primary, spaceBefore=4, spaceAfter=10)
    s_h1 = ParagraphStyle("TFAH1", parent=styles["Heading1"], fontName=bold_font, fontSize=15.5, leading=20, textColor=c_primary, spaceBefore=2, spaceAfter=7, keepWithNext=True)
    s_chapter_tag = ParagraphStyle("TFAChapTag", fontName=bold_font, fontSize=8.5, leading=11, textColor=c_accent, spaceBefore=14 if is_long_guide else 12, spaceAfter=2, keepWithNext=True)
    s_h2 = ParagraphStyle("TFAH2", parent=styles["Heading2"], fontName=bold_font, fontSize=11.5, leading=15.5, textColor=c_accent, spaceBefore=10, spaceAfter=4, keepWithNext=True)
    s_body = ParagraphStyle("TFABody", parent=styles["Normal"], fontName=base_font, fontSize=body_size, leading=body_lead, textColor=c_ink, spaceAfter=body_after)
    s_bullet = ParagraphStyle("TFABullet", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=4)
    s_callout = ParagraphStyle("TFACallout", parent=s_body, fontSize=9.8, leading=14.5, spaceAfter=0)
    s_code = ParagraphStyle("TFACode", fontName="Courier", fontSize=8.6, leading=12.2, textColor=colors.HexColor("#0F172A"), spaceAfter=0)
    s_caption = ParagraphStyle("TFACaption", fontName=base_font, fontSize=8.8, leading=12, textColor=c_muted, alignment=1, spaceBefore=3, spaceAfter=8)
    s_cell = ParagraphStyle("TFACell", parent=s_body, fontSize=9.0, leading=12.5, spaceAfter=0)
    s_cell_hdr = ParagraphStyle("TFACellHdr", parent=s_cell, fontName=bold_font, textColor=colors.white)
    s_toc_1 = ParagraphStyle("TFAToc1", fontName=bold_font, fontSize=10.5, leading=15, leftIndent=0, firstLineIndent=0, spaceAfter=4, textColor=c_ink)
    s_toc_2 = ParagraphStyle("TFAToc2", fontName=base_font, fontSize=9.3, leading=13.5, leftIndent=14, firstLineIndent=0, spaceAfter=2, textColor=c_muted)

    class NumberedDoc(BaseDocTemplate):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._seen_toc: set[tuple[int, str]] = set()

        def handle_documentBegin(self):
            super().handle_documentBegin()
            self._seen_toc.clear()

        def afterFlowable(self, flowable):
            if isinstance(flowable, Paragraph):
                text_val = flowable.getPlainText().strip()
                if not text_val:
                    return
                if flowable.style.name == "TFAH1":
                    key = (0, text_val)
                    if key not in self._seen_toc:
                        self._seen_toc.add(key)
                        self.notify("TOCEntry", (0, text_val, self.page))
                elif flowable.style.name == "TFAH2":
                    key = (1, text_val)
                    if key not in self._seen_toc:
                        self._seen_toc.add(key)
                        self.notify("TOCEntry", (1, text_val, self.page))

    def _draw_cover(canvas, doc):
        canvas.saveState()
        w, h = ps
        canvas.setFillColor(c_primary)
        canvas.rect(0, h - 10 * mm, w, 10 * mm, stroke=0, fill=1)
        canvas.setFillColor(c_accent)
        canvas.rect(0, h - 12 * mm, w, 2 * mm, stroke=0, fill=1)
        canvas.setStrokeColor(c_border)
        canvas.setLineWidth(0.6)
        canvas.line(18 * mm, 24 * mm, w - 18 * mm, 24 * mm)
        canvas.setFillColor(c_muted)
        canvas.setFont(base_font, 9)
        meta_line = f"{author}  |  {date_str}" if author else date_str
        canvas.drawString(18 * mm, 16 * mm, meta_line)
        canvas.restoreState()

    def _draw_content(canvas, doc):
        canvas.saveState()
        w, h = ps
        canvas.setStrokeColor(c_border)
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, h - 14 * mm, w - 18 * mm, h - 14 * mm)
        canvas.setFillColor(c_muted)
        canvas.setFont(base_font, 8.5)
        canvas.drawString(18 * mm, h - 11.2 * mm, title[:78])
        canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
        if author:
            canvas.drawString(18 * mm, 9 * mm, author[:50])
        canvas.drawRightString(w - 18 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    def _rl(text: str) -> str:
        return _markdown_to_rl_xml(text, link_color=palette["accent"])

    tmp_imgs: list[Path] = []
    try:
        doc = NumberedDoc(
            str(out_path),
            pagesize=ps,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=20 * mm,
            bottomMargin=18 * mm,
            title=title,
            author=author or "Document Author",
        )
        frame_cover = Frame(18 * mm, 28 * mm, ps[0] - 36 * mm, ps[1] - 54 * mm, id="cover")
        frame_body = Frame(18 * mm, 18 * mm, ps[0] - 36 * mm, ps[1] - 38 * mm, id="body")
        templates = []
        if include_cover:
            templates.append(PageTemplate(id="Cover", frames=[frame_cover], onPage=_draw_cover))
        templates.append(PageTemplate(id="Content", frames=[frame_body], onPage=_draw_content))
        doc.addPageTemplates(templates)

        story: list[Any] = []
        if include_cover:
            story.append(Spacer(1, 20 * mm))
            story.append(Paragraph(palette["tag"], s_tag))
            story.append(Paragraph(_rl(title), s_cover_title))
            if subtitle:
                story.append(Paragraph(_rl(subtitle), s_cover_sub))
            if spec.get("executive_summary"):
                box_tbl = Table(
                    [[Paragraph(_rl(str(spec["executive_summary"])), s_callout)]],
                    colWidths=[doc.width],
                )
                box_tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), c_tint),
                    ("BOX", (0, 0), (-1, -1), 0.75, c_border),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, c_accent),
                    ("TOPPADDING", (0, 0), (-1, -1), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ]))
                story.append(Spacer(1, 6 * mm))
                story.append(box_tbl)
            story.append(NextPageTemplate("Content"))
            story.append(PageBreak())

        if include_toc:
            story.append(Paragraph("Table of Contents", s_toc_title))
            toc = TableOfContents()
            toc.dotsMinLevel = 0
            toc.levelStyles = [s_toc_1, s_toc_2]
            story.append(toc)
            story.append(PageBreak())

        fig_num = 0
        for idx, sec in enumerate(sections):
            heading = strip_markdown_syntax(str(sec.get("heading") or f"Section {idx + 1}"))
            h_flow = Paragraph(_rl(heading), s_h1)
            chap_tag = Paragraph(f"CHAPTER {idx + 1:02d}", s_chapter_tag) if is_long_guide else None
            sec_blocks: list[Any] = []

            for p_text in (sec.get("paragraphs") or []):
                p_clean = str(p_text).strip()
                if p_clean:
                    sec_blocks.append(Paragraph(_rl(p_clean), s_body))

            for b in (sec.get("bullets") or []):
                sec_blocks.append(Paragraph(f"• {_rl(str(b))}", s_bullet))

            for o_idx, item in enumerate(sec.get("ordered_items") or [], 1):
                sec_blocks.append(Paragraph(f"{o_idx}. {_rl(str(item))}", s_bullet))

            if sec.get("callout"):
                c_tbl = Table([[Paragraph(_rl(str(sec["callout"])), s_callout)]], colWidths=[doc.width])
                c_tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), c_tint),
                    ("LINEBEFORE", (0, 0), (0, -1), 2.5, c_accent),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]))
                sec_blocks.append(Spacer(1, 3))
                sec_blocks.append(c_tbl)
                sec_blocks.append(Spacer(1, 6))

            if sec.get("code_block"):
                code_txt = html_lib.escape(str(sec["code_block"]).strip()).replace("\n", "<br/>").replace(" ", "&nbsp;")
                code_tbl = Table([[Paragraph(code_txt, s_code)]], colWidths=[doc.width])
                code_tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                    ("BOX", (0, 0), (-1, -1), 0.5, c_border),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ]))
                sec_blocks.append(code_tbl)
                sec_blocks.append(Spacer(1, 6))

            head_pair = [chap_tag, h_flow] if chap_tag is not None else [h_flow]
            if sec_blocks:
                story.append(KeepTogether(head_pair + [sec_blocks[0]]))
                story.extend(sec_blocks[1:])
            else:
                story.append(KeepTogether(head_pair))

            for sub in (sec.get("subsections") or []):
                sub_h = strip_markdown_syntax(str(sub.get("heading") or ""))
                sub_blocks: list[Any] = []
                for p_text in (sub.get("paragraphs") or []):
                    if str(p_text).strip():
                        sub_blocks.append(Paragraph(_rl(str(p_text)), s_body))
                for b in (sub.get("bullets") or []):
                    sub_blocks.append(Paragraph(f"• {_rl(str(b))}", s_bullet))
                for o_idx, item in enumerate(sub.get("ordered_items") or [], 1):
                    sub_blocks.append(Paragraph(f"{o_idx}. {_rl(str(item))}", s_bullet))
                if sub_h and sub_blocks:
                    story.append(KeepTogether([Paragraph(_rl(sub_h), s_h2), sub_blocks[0]]))
                    story.extend(sub_blocks[1:])
                elif sub_h:
                    story.append(Paragraph(_rl(sub_h), s_h2))
                else:
                    story.extend(sub_blocks)

            # Table
            tbl_data = sec.get("table")
            if isinstance(tbl_data, dict) and tbl_data.get("headers") and tbl_data.get("rows"):
                raw_hdrs = [strip_markdown_syntax(str(h)) for h in tbl_data["headers"]]
                raw_rows = [[strip_markdown_syntax(str(c)) for c in row[:len(raw_hdrs)]] for row in tbl_data["rows"]]
                headers = [Paragraph(_rl(h), s_cell_hdr) for h in raw_hdrs]
                rows = [[Paragraph(_rl(c), s_cell) for c in row] for row in raw_rows]
                col_widths = _compute_col_widths(raw_hdrs, raw_rows, doc.width)
                t = Table([headers] + rows, colWidths=col_widths, repeatRows=1, splitByRow=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), c_primary),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_row_alt]),
                    ("GRID", (0, 0), (-1, -1), 0.4, c_border),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]))
                story.append(Spacer(1, 4))
                story.append(KeepTogether([t]) if len(rows) <= 8 else t)
                story.append(Spacer(1, 8))

            # Chart (only when real/explicitly supplied data exists)
            if isinstance(sec.get("chart"), dict) and sec["chart"].get("labels") and sec["chart"].get("values"):
                fig_num += 1
                img_p = out_path.parent / f"_tmp_chart_{out_path.stem}_{idx}.png"
                _render_chart_png(sec["chart"], img_p)
                tmp_imgs.append(img_p)
                cap = strip_markdown_syntax(str(sec["chart"].get("caption") or sec["chart"].get("title") or "Chart"))
                story.append(KeepTogether([
                    Spacer(1, 4),
                    Image(str(img_p), width=min(doc.width, 155 * mm), height=78 * mm),
                    Paragraph(f"<i>Figure {fig_num}: {_rl(cap)}</i>", s_caption),
                ]))

            # Diagram
            if isinstance(sec.get("diagram"), dict):
                fig_num += 1
                img_p = out_path.parent / f"_tmp_diag_{out_path.stem}_{idx}.png"
                _render_diagram_png(sec["diagram"], img_p)
                tmp_imgs.append(img_p)
                d_rows = 2 if len(sec["diagram"].get("nodes") or []) > 4 else 1
                d_h = (82 if d_rows == 2 else 54) * mm
                cap = strip_markdown_syntax(str(sec["diagram"].get("caption") or sec["diagram"].get("title") or "Architecture Diagram"))
                story.append(KeepTogether([
                    Spacer(1, 4),
                    Image(str(img_p), width=min(doc.width, 165 * mm), height=d_h),
                    Paragraph(f"<i>Figure {fig_num}: {_rl(cap)}</i>", s_caption),
                ]))

            if sec.get("page_break") and not is_resume:
                story.append(PageBreak())

        if references:
            ref_title = "References & Further Reading" if any(not (isinstance(r, dict) and r.get("url")) for r in references) else "References"
            ref_blocks: list[Any] = []
            for ref in references:
                if isinstance(ref, dict):
                    label = strip_markdown_syntax(str(ref.get("title") or ref.get("url") or "Reference"))
                    url = str(ref.get("url") or "").strip()
                    if url.startswith(("http://", "https://")):
                        ref_blocks.append(Paragraph(
                            f'• {_rl(label)} — <link href="{html_lib.escape(url)}" color="{palette["accent"]}"><u>{html_lib.escape(url)}</u></link>',
                            s_bullet,
                        ))
                    else:
                        ref_blocks.append(Paragraph(f"• {_rl(label)}", s_bullet))
                else:
                    ref_blocks.append(Paragraph(f"• {_rl(str(ref))}", s_bullet))
            if ref_blocks:
                story.append(KeepTogether([Paragraph(ref_title, s_h1), ref_blocks[0]]))
                story.extend(ref_blocks[1:])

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
    extracted = " ".join((p.extract_text() or "") for p in reader.pages[:min(3, pages)]).strip()
    if len(extracted) < 30:
        raise ValueError("Generated PDF failed text-selectability validation.")
    return pages


def review_pdf_quality(out_path: Path, spec: dict[str, Any], target_pages: tuple[int, int] | None = None) -> dict[str, Any]:
    """Run deterministic post-render quality checks on a generated PDF."""
    from pypdf import PdfReader

    reader = PdfReader(str(out_path))
    pages = len(reader.pages)
    issues: list[str] = []
    page_texts = [(p.extract_text() or "") for p in reader.pages]
    full_text = "\n".join(page_texts)

    if target_pages:
        lo, hi = target_pages
        if pages < lo:
            issues.append(f"page_count_too_low:{pages}<{lo}")
        elif pages > hi + 1:
            issues.append(f"page_count_too_high:{pages}>{hi}")

    # Check raw Markdown leakage
    if "**" in full_text or re.search(r"(?m)^#{1,6}\s+", full_text) or "```" in full_text or re.search(r"\]\(https?://", full_text):
        issues.append("raw_markdown_exposed")

    # Check duplicate Table of Contents
    toc_pages = [i + 1 for i, t in enumerate(page_texts) if re.search(r"(?im)^\s*table\s+of\s+contents\b", t)]
    if len(toc_pages) > 1:
        issues.append(f"duplicate_toc:pages_{toc_pages}")

    # Check placeholder text
    if re.search(r"\[(?:Your Name|Insert Date|Organization)\]", full_text, re.I):
        issues.append("placeholder_text")

    # Check sparse pages (ignoring cover page 1)
    sparse_pages = [i + 1 for i, t in enumerate(page_texts[1:], 1) if len(t.strip()) < 60]
    if sparse_pages:
        issues.append(f"sparse_pages:{sparse_pages}")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "page_count": pages,
        "total_chars": len(full_text),
    }


def build_docx(spec: dict[str, Any], out_path: Path) -> int:
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    title = strip_markdown_syntax(str(spec.get("title") or "Document"))
    doc.add_heading(title, level=0)
    raw_sub = strip_markdown_syntax(str(spec.get("subtitle") or ""))
    if raw_sub and "thinkframe" not in raw_sub.lower():
        _add_docx_formatted_paragraph(doc, raw_sub)
    if spec.get("executive_summary"):
        _add_docx_formatted_paragraph(doc, str(spec["executive_summary"]))

    tmp_imgs: list[Path] = []
    try:
        for idx, sec in enumerate(spec.get("sections") or []):
            doc.add_heading(strip_markdown_syntax(str(sec.get("heading") or f"Section {idx + 1}")), level=1)
            for p_text in (sec.get("paragraphs") or []):
                if str(p_text).strip():
                    _add_docx_formatted_paragraph(doc, str(p_text))
            for sub in (sec.get("subsections") or []):
                if sub.get("heading"):
                    doc.add_heading(strip_markdown_syntax(str(sub["heading"])), level=2)
                for p_text in (sub.get("paragraphs") or []):
                    if str(p_text).strip():
                        _add_docx_formatted_paragraph(doc, str(p_text))
                for b in (sub.get("bullets") or []):
                    _add_docx_formatted_paragraph(doc, str(b), style="List Bullet")
            for b in (sec.get("bullets") or []):
                _add_docx_formatted_paragraph(doc, str(b), style="List Bullet")
            for item in (sec.get("ordered_items") or []):
                _add_docx_formatted_paragraph(doc, str(item), style="List Number")
            tbl_data = sec.get("table")
            if isinstance(tbl_data, dict) and tbl_data.get("headers") and tbl_data.get("rows"):
                headers = [strip_markdown_syntax(str(h)) for h in tbl_data["headers"]]
                t = doc.add_table(rows=1, cols=len(headers))
                t.style = "Table Grid"
                for c_idx, h in enumerate(headers):
                    t.rows[0].cells[c_idx].text = h
                for r in tbl_data["rows"]:
                    row_cells = t.add_row().cells
                    for c_idx, val in enumerate(r[:len(headers)]):
                        row_cells[c_idx].text = strip_markdown_syntax(str(val))
            if isinstance(sec.get("chart"), dict) and sec["chart"].get("labels") and sec["chart"].get("values"):
                img_p = out_path.parent / f"_tmp_docx_chart_{idx}.png"
                _render_chart_png(sec["chart"], img_p)
                tmp_imgs.append(img_p)
                doc.add_picture(str(img_p), width=Inches(5.8))
            if isinstance(sec.get("diagram"), dict):
                img_p = out_path.parent / f"_tmp_docx_diag_{idx}.png"
                _render_diagram_png(sec["diagram"], img_p)
                tmp_imgs.append(img_p)
                doc.add_picture(str(img_p), width=Inches(6.0))
        if spec.get("references"):
            doc.add_heading("References", level=1)
            for ref in spec["references"]:
                if isinstance(ref, dict):
                    lbl = strip_markdown_syntax(str(ref.get("title") or ref.get("url") or "Reference"))
                    url = str(ref.get("url") or "").strip()
                    _add_docx_formatted_paragraph(doc, f"{lbl} ({url})" if url else lbl, style="List Bullet")
                else:
                    _add_docx_formatted_paragraph(doc, str(ref), style="List Bullet")
        doc.save(str(out_path))
    finally:
        for p in tmp_imgs:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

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
    raw_sheets = spec.get("sheets")
    if isinstance(raw_sheets, dict):
        sheets = [raw_sheets]
    elif isinstance(raw_sheets, list):
        sheets = [s for s in raw_sheets if isinstance(s, dict)]
    else:
        sheets = []
    if not sheets:
        first_tbl = next((s.get("table") for s in (spec.get("sections") or []) if isinstance(s.get("table"), dict)), None)
        if first_tbl:
            sheets = [{"name": "Data", "headers": first_tbl.get("headers") or first_tbl.get("columns") or [], "rows": first_tbl.get("rows", [])}]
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
        raw_title = re.sub(r"[\[\]*?:/\\]", "_", str(sh.get("name") or f"Sheet{s_idx + 1}")).strip() or f"Sheet{s_idx + 1}"
        ws.title = raw_title[:31]
        ws.freeze_panes = "A2"
        headers = sh.get("headers") or sh.get("columns") or ["Item", "Value"]
        if not spec.get("literal_table"):
            headers = [strip_markdown_syntax(str(h)) for h in headers]
        raw_rows = sh.get("rows") or []
        rows: list[list[Any]] = []
        for r in raw_rows:
            if isinstance(r, dict):
                rows.append([r.get(h, "") for h in headers])
            elif isinstance(r, (list, tuple)):
                rows.append(list(r))
            else:
                rows.append([r])
        all_rows = [headers] + rows
        widths = [12] * len(headers)
        for r_idx, row in enumerate(all_rows, 1):
            for c_idx, val in enumerate(row[:len(headers)], 1):
                cell = ws.cell(r_idx, c_idx)
                if spec.get("literal_table") and isinstance(val,str) and (
                        r_idx==1 or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?",val)
                        or len(val)>15):
                    cell.value = val
                    cell.data_type = "s"
                elif isinstance(val, str) and val.startswith("="):
                    cell.value = val
                elif isinstance(val, (int, float)):
                    cell.value = val
                else:
                    s_val = strip_markdown_syntax(str(val))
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
        # Ensure spreadsheets with numeric columns always include live =SUM() formulas if the model emitted static totals
        has_any_formula = any(
            isinstance(ws.cell(r_i, c_i).value, str) and str(ws.cell(r_i, c_i).value).startswith("=")
            for r_i in range(2, len(all_rows) + 1)
            for c_i in range(1, len(headers) + 1)
        )
        if not spec.get("literal_table") and not has_any_formula and len(rows) >= 2:
            last_data_row = len(all_rows)
            first_col_val = str(ws.cell(last_data_row, 1).value or "").strip().lower()
            target_row = last_data_row if first_col_val in ("total", "totals", "sum", "grand total") else last_data_row + 1
            sum_end_row = target_row - 1
            if sum_end_row >= 2:
                ws.cell(target_row, 1).value = "Total"
                ws.cell(target_row, 1).font = Font(name="Calibri", bold=True)
                for c_idx in range(2, len(headers) + 1):
                    if any(isinstance(ws.cell(r_i, c_idx).value, (int, float)) for r_i in range(2, sum_end_row + 1)):
                        col_ltr = get_column_letter(c_idx)
                        c_cell = ws.cell(target_row, c_idx)
                        c_cell.value = f"=SUM({col_ltr}2:{col_ltr}{sum_end_row})"
                        c_cell.font = Font(name="Calibri", bold=True)
        if sh.get("chart") and len(rows) >= 2 and len(headers) >= 2:
            chart = BarChart()
            chart.title = strip_markdown_syntax(str(spec.get("title") or ws.title))
            data_ref = Reference(ws, min_col=2, min_row=1, max_col=min(3, len(headers)), max_row=len(rows))
            cats = Reference(ws, min_col=1, min_row=2, max_row=len(rows))
            chart.add_data(data_ref, titles_from_data=True)
            chart.set_categories(cats)
            ws.add_chart(chart, "F2")

    wb.save(str(out_path))
    reopened = load_workbook(str(out_path))
    if not reopened.sheetnames:
        raise ValueError("Generated XLSX has no sheets.")
    return len(reopened.sheetnames)


def build_pptx(spec: dict[str, Any], out_path: Path) -> int:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    deck = Presentation()
    title = strip_markdown_syntax(str(spec.get("title") or "Presentation"))
    raw_sub = strip_markdown_syntax(str(spec.get("subtitle") or ""))
    subtitle = "" if "thinkframe" in raw_sub.lower() else raw_sub
    slide0 = deck.slides.add_slide(deck.slide_layouts[0])
    slide0.shapes.title.text = title
    if len(slide0.placeholders) > 1 and subtitle:
        slide0.placeholders[1].text = subtitle

    tmp_imgs: list[Path] = []
    try:
        for idx, sec in enumerate(spec.get("sections") or []):
            slide = deck.slides.add_slide(deck.slide_layouts[1])
            slide.shapes.title.text = strip_markdown_syntax(str(sec.get("heading") or f"Slide {idx + 2}"))
            body_lines = [strip_markdown_syntax(str(b)) for b in (sec.get("bullets") or [])]
            if not body_lines:
                body_lines = [strip_markdown_syntax(str(p))[:220] for p in (sec.get("paragraphs") or [])[:4]]
            if len(slide.placeholders) > 1:
                tf = slide.placeholders[1].text_frame
                tf.text = body_lines[0] if body_lines else ""
                for line in body_lines[1:7]:
                    p = tf.add_paragraph()
                    p.text = line
                    p.font.size = Pt(16)
            if isinstance(sec.get("chart"), dict) and sec["chart"].get("labels") and sec["chart"].get("values"):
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
    quality: dict[str, Any] | None = None

    if fmt == "pdf":
        page_count = build_pdf(spec, out_path, page_size=page_size, orientation=orientation, target_pages=target_pages)
        quality = review_pdf_quality(out_path, spec, target_pages=target_pages)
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
        lines = [f"# {strip_markdown_syntax(str(spec.get('title', 'Document')))}" if fmt == "md" else strip_markdown_syntax(str(spec.get("title", "Document"))), ""]
        if spec.get("executive_summary"):
            lines.append(str(spec["executive_summary"]))
            lines.append("")
        for sec in spec.get("sections") or []:
            h_txt = strip_markdown_syntax(str(sec.get("heading", "")))
            lines.append(f"## {h_txt}" if fmt == "md" else h_txt.upper())
            for p_text in sec.get("paragraphs") or []:
                lines.append(str(p_text) if fmt == "md" else strip_markdown_syntax(str(p_text)))
            for b in sec.get("bullets") or []:
                lines.append(f"- {b}" if fmt == "md" else f"- {strip_markdown_syntax(str(b))}")
            lines.append("")
        out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    elif fmt == "html":
        title = html_lib.escape(strip_markdown_syntax(str(spec.get("title") or "Document")))
        body_parts = [f"<h1>{title}</h1>"]
        for sec in spec.get("sections") or []:
            body_parts.append(f"<h2>{html_lib.escape(strip_markdown_syntax(str(sec.get('heading', ''))))}</h2>")
            for p_text in sec.get("paragraphs") or []:
                body_parts.append(f"<p>{html_lib.escape(strip_markdown_syntax(str(p_text)))}</p>")
            if sec.get("bullets"):
                body_parts.append("<ul>" + "".join(f"<li>{html_lib.escape(strip_markdown_syntax(str(b)))}</li>" for b in sec["bullets"]) + "</ul>")
        html_doc = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title><style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:40px auto;padding:0 20px;line-height:1.6;color:#1e293b}}</style></head><body>{''.join(body_parts)}</body></html>"
        out_path.write_text(html_doc, encoding="utf-8")
    elif fmt == "svg":
        svg = str(spec.get("svg_content") or (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 220">'
            '<rect width="640" height="220" rx="12" fill="#f8fafc" stroke="#cbd5e1"/>'
            f'<text x="320" y="115" text-anchor="middle" font-family="sans-serif" font-size="20" fill="#0f172a">{html_lib.escape(strip_markdown_syntax(str(spec.get("title", "Diagram"))))}</text>'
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
        "quality": quality,
    }

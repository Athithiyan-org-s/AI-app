"""Content-only exports. Never evaluate formulas, macros or generated source."""
from __future__ import annotations

import csv
import io
import json
import re


SOURCE = {"py", "js", "ts", "jsx", "tsx", "html", "css", "sql", "java", "c", "cpp", "rs", "go", "sh", "ps1", "yaml", "xml"}
MIME = {
    "json": "application/json",
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


def table_rows(content: str) -> list[list[str]]:
    lines = content.strip().splitlines()
    separator = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
    for i in range(1, len(lines)):
        if separator.fullmatch(lines[i]) and "|" in lines[i - 1]:
            def cells(line):
                return [v.strip().replace(r"\|", "|") for v in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
            rows = [cells(lines[i - 1])]
            for line in lines[i+1:]:
                if "|" not in line:
                    break
                rows.append(cells(line))
            break
    else:
        delimiter = "\t" if lines and "\t" in lines[0] else ","
        rows = [r for r in csv.reader(io.StringIO(content), delimiter=delimiter, strict=True) if r]
    if not rows or not 2 <= len(rows[0]) <= 256 or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Select a regular CSV, TSV or Markdown table with at least two columns.")
    return rows


def spreadsheet(rows):
    """Export editable data; generated values never become active spreadsheet formulas."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    if not rows or len(rows)>50000 or len(rows)*len(rows[0])>200000:
        raise ValueError("Split the spreadsheet into smaller tables.")
    book = Workbook()
    ws = book.active
    ws.title = "Data"
    ws.freeze_panes = "A2"
    ws.sheet_view.showGridLines = False
    ws.row_dimensions[1].height = 25
    widths = [12]*len(rows[0])
    identifiers = {i for i,key in enumerate(rows[0])
                   if re.search(r"(?i)\b(?:id|code|sku|zip|postal|phone|account|barcode|serial|identifier)\b",key)}
    header = PatternFill("solid",fgColor="203B54")
    alternate = PatternFill("solid",fgColor="EDF4F8")
    for r, row in enumerate(rows,1):
        for col, raw in enumerate(row):
            if len(raw)>32767 or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]",raw):
                raise ValueError("A cell is too long or contains invalid control characters.")
            cell = ws.cell(r,col+1)
            number = raw.strip().replace("−","-")
            if (r>1 and col not in identifiers and re.fullmatch(r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?",number)
                    and len(number.lstrip("+-").replace(".",""))<=15):
                cell.value = float(number) if "." in number else int(number)
                decimals = len(number.partition(".")[2])
                fmt = "#,##0" + ("."+"0"*decimals if decimals else "")
                cell.number_format = "+"+fmt+";-"+fmt+";0" if number.startswith("+") else fmt
            else:
                cell.value = raw
                cell.data_type = "s"
            if r==1:
                cell.fill=header
                cell.font=Font(name="Calibri",bold=True,color="FFFFFF")
            elif r%2==0:
                cell.fill=alternate
            cell.alignment=Alignment(vertical="center",wrap_text=True)
            widths[col]=min(56,max(widths[col],len(raw)+4))
    ws.auto_filter.ref=ws.dimensions
    for col,width in enumerate(widths,1):
        ws.column_dimensions[get_column_letter(col)].width=width
    output=io.BytesIO()
    book.save(output)
    return output.getvalue()


def export_bytes(fmt: str, content: str, title: str) -> bytes:
    if fmt in SOURCE:
        return content.encode("utf-8")
    if fmt == "json":
        def invalid(value):
            raise ValueError("Invalid JSON constant")
        json.loads(content, parse_constant=invalid)
        return content.encode("utf-8")
    if fmt == "xlsx":
        return spreadsheet(table_rows(content))
    if fmt == "csv":
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        for row in table_rows(content):
            writer.writerow(["'" + v if v.lstrip().startswith(("=", "+", "-", "@")) and not re.fullmatch(r"[+-]?\d+(\.\d+)?", v) else v for v in row])
        return stream.getvalue().encode("utf-8-sig")
    if fmt == "pptx":
        from pptx import Presentation
        import textwrap
        deck = Presentation()
        for section in re.split(r"(?m)(?=^#{1,2} )", content.strip()):
            if not section.strip():
                continue
            lines = section.strip().splitlines()
            heading = lines.pop(0).lstrip("# ") if lines[0].startswith("#") else title
            body = [piece for line in lines for piece in textwrap.wrap(line, 55)]
            for start in range(0, max(1, len(body)), 7):
                if len(deck.slides) >= 100:
                    raise ValueError("Split the presentation into smaller sections.")
                slide = deck.slides.add_slide(deck.slide_layouts[1])
                slide.shapes.title.text = heading
                slide.placeholders[1].text = "\n".join(body[start:start+7])
        out = io.BytesIO()
        deck.save(out)
        return out.getvalue()
    raise ValueError("Unsupported export format.")

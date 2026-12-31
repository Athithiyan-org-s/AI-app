"""Content-only exports. Never evaluate formulas, macros or generated source."""
from __future__ import annotations

import csv
import io
import json
import re
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED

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
    output = io.BytesIO()
    ns = "http://schemas.openxmlformats.org/"
    package = ns + "package/2006/"
    rel = ns + "officeDocument/2006/relationships"
    sheet = ns + "spreadsheetml/2006/main"
    def link(kind, target):
        return f'<Relationships xmlns="{package}relationships"><Relationship Id="rId1" Type="{rel}/{kind}" Target="{target}"/></Relationships>'
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml",
            f'<Types xmlns="{package}content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>')
        archive.writestr("_rels/.rels", link("officeDocument", "xl/workbook.xml"))
        archive.writestr("xl/_rels/workbook.xml.rels", link("worksheet", "worksheets/sheet1.xml"))
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{sheet}" xmlns:r="{rel}"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        with archive.open("xl/worksheets/sheet1.xml", "w") as xml:
            xml.write(f'<worksheet xmlns="{sheet}"><sheetData>'.encode())
            for row in rows:
                if any(len(v) > 32767 or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", v) for v in row):
                    raise ValueError("A cell is too long or contains invalid control characters.")
                cells = "".join(f'<c t="inlineStr"><is><t xml:space="preserve">{escape(v)}</t></is></c>' for v in row)
                xml.write(f"<row>{cells}</row>".encode("utf-8"))
            xml.write(b"</sheetData></worksheet>")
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
            writer.writerow(["'" + v if v.lstrip().startswith(("=", "+", "-", "@")) and not re.fullmatch(r"-?\d+(\.\d+)?", v) else v for v in row])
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

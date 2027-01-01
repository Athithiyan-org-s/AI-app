import csv
import io
import json
import zipfile
from xml.etree import ElementTree

import pytest

from ai_app.artifact_formats import export_bytes, table_rows


def test_spreadsheet_uses_literal_cells_and_preserves_markup():
    raw = "| First | Second |\n| --- | --- |\n| A & B | =1+1 |"
    data = export_bytes("xlsx", raw, "Results")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for path in archive.namelist():
            ElementTree.fromstring(archive.read(path))
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        assert not sheet.findall(".//{*}f")
        assert [t.text for t in sheet.findall(".//{*}t")] == ["First", "Second", "A & B", "=1+1"]


def test_csv_neutralizes_formulas_without_modifying_negative_numbers():
    data = export_bytes("csv", 'name,value\n"a,b",-4\nother,=A1', "Example")
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    assert rows[1] == ["a,b", "-4"]
    assert rows[2][1] == "'=A1"
    with pytest.raises(ValueError):
        table_rows("a,b\n1")


def test_json_and_source_are_content_only():
    assert json.loads(export_bytes("json", '{"a":1}', "Name")) == {"a": 1}
    assert export_bytes("py", "print(42)\n", "Name") == b"print(42)\n"
    with pytest.raises(ValueError):
        export_bytes("json", "NaN", "Name")

def test_editable_numeric_cells_keep_ids_and_untrusted_text_literal():
    from openpyxl import load_workbook
    data=export_bytes("xlsx","Depot,Order ID,Delivered,Gap,Note\nHill,45,38,+3,=A1\nPier,001,16,-2,test","Data")
    sheet=load_workbook(io.BytesIO(data)).active
    assert list(sheet.values)[1:] == [("Hill","45",38,3,"=A1"),("Pier","001",16,-2,"test")]
    assert sheet["E2"].data_type == "s"
    assert sheet.freeze_panes == "A2" and sheet.auto_filter.ref == "A1:E3"


def test_document_tables_and_presentation_text_are_available(tmp_path):
    from docx import Document
    from pptx import Presentation
    from ai_app.documents import extract_text_from_file
    doc=Document()
    doc.add_table(rows=1,cols=1).cell(0,0).text="Goal 31"
    doc.save(tmp_path/"goals.docx")
    assert "Goal 31" in extract_text_from_file(tmp_path/"goals.docx")
    deck=Presentation()
    deck.slides.add_slide(deck.slide_layouts[1]).shapes.title.text="Delivery rules"
    deck.save(tmp_path/"rules.pptx")
    assert "Slide 1:\nDelivery rules" in extract_text_from_file(tmp_path/"rules.pptx")

def test_ephemeral_images_stay_in_memory():
    import base64
    from PIL import Image
    from ai_app.vision import temporary_images, prepare_image_base64
    buf=io.BytesIO()
    Image.new("RGB",(40,20)).save(buf,"PNG")
    image,=temporary_images([dict(kind="image",base64=base64.b64encode(buf.getvalue()).decode())])
    assert prepare_image_base64(image)[1] == "40x20"
    with pytest.raises(ValueError):
        temporary_images([dict(kind="image",path="local.jpg")])

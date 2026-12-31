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

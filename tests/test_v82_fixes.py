from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from ai_app.artifact_engine import _markdown_to_rl_xml, build_xlsx
from ai_app.math_engine import evaluate_math
from ai_app.response_quality import build_system_prompt


def test_markdown_to_rl_xml_nested_tokens_no_rl_leak() -> None:
    out = _markdown_to_rl_xml("**Prefer `dict.get()` Over Key Lookups** and `with` blocks")
    assert "RL0" not in out
    assert "RL1" not in out
    assert "<b>Prefer " in out
    assert "dict.get()" in out


def test_build_xlsx_handles_dict_rows_columns_invalid_title_and_formulas(tmp_path: Path) -> None:
    out = tmp_path / "test_v82.xlsx"
    spec = {
        "title": "Sales",
        "sheets": [
            {
                "name": "Q1/Q2 [Sales]*?",
                "columns": ["Item", "Qty", "Price", "Total"],
                "rows": [
                    {"Item": "Widget", "Qty": 2, "Price": 15, "Total": "=B2*C2"},
                    {"Item": "Gadget", "Qty": 3, "Price": 20, "Total": "=B3*C3"},
                    ["Total", "=SUM(B2:B3)", "", "=SUM(D2:D3)"],
                ],
            }
        ],
    }
    pages = build_xlsx(spec, out)
    assert pages == 1
    wb = load_workbook(out, data_only=False)
    ws = wb.active
    assert ws["D2"].value == "=B2*C2"
    assert ws["D2"].data_type == "f"
    assert ws["D4"].value == "=SUM(D2:D3)"
    assert ws["D4"].data_type == "f"


def test_evaluate_math_strips_trailing_formatting_instructions() -> None:
    res = evaluate_math("What is 17 * 24 + 19? Reply with just the number and one short sentence.")
    assert res["ok"] is True
    assert str(res["result"]) == "427"


def test_build_system_prompt_includes_warm_greeting_guidance() -> None:
    sys_msg = build_system_prompt(prompt="Hi! How are you today?", category="casual")
    assert "casual greetings" in sys_msg.lower()

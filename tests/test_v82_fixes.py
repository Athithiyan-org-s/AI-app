from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from ai_app.artifact_engine import _markdown_to_rl_xml, build_xlsx
from ai_app.artifact_intent import detect_artifact_intent
from ai_app.chart_engine import detect_chart_request, parse_inline_chart_spec, render_chart_png, render_interactive_chart_html
from ai_app.math_engine import evaluate_math, response_contains_math_result
from ai_app.media_intent import media_intent
from ai_app.response_quality import build_system_prompt, refine_prose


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


def test_evaluate_math_and_authoritative_validation() -> None:
    res = evaluate_math("What is 17 * 24 + 19? Reply with just the number and one short sentence.")
    assert res["ok"] is True
    assert str(res["result"]) == "427"
    assert response_contains_math_result("**427** (17*24=408; 408+19=427).", "427") is True
    assert response_contains_math_result("**1,083** (17*24=408; 408+19=427).", "427") is False

    gst = evaluate_math("Add 18% GST to 2500")
    assert gst["ok"] is True and str(gst["result"]) == "2950"

    temp = evaluate_math("Convert 100 Fahrenheit to Celsius.")
    assert temp["ok"] is True and str(temp["result"]).startswith("37.777")


def test_build_system_prompt_and_word_count_note_strip() -> None:
    sys_msg = build_system_prompt(prompt="Hi! How are you today?", category="casual")
    assert "casual greetings" in sys_msg.lower()
    cleaned = refine_prose("Cloud computing delivers scalable IT resources.\n\n*(Exact 25 words; no headings.)*", {"exact_words": 25})
    assert "Exact 25 words" not in cleaned


def test_chart_routing_and_rendering(tmp_path: Path) -> None:
    prompt = "Generate a bar chart comparing Q1=120, Q2=150, Q3=135, Q4=180."
    assert media_intent(prompt) == "text"
    ctype = detect_chart_request(prompt)
    assert ctype == "bar"
    spec = parse_inline_chart_spec(prompt, ctype)
    assert spec is not None
    assert spec["labels"] == ["Q1", "Q2", "Q3", "Q4"]
    assert spec["series"][0]["values"] == [120.0, 150.0, 135.0, 180.0]

    png_out = tmp_path / "bar.png"
    meta = render_chart_png(spec, png_out)
    assert meta["format"] == "png" and png_out.stat().st_size > 1000

    html_out = tmp_path / "chart.html"
    hmeta = render_interactive_chart_html(spec, html_out)
    assert hmeta["format"] == "html" and "<svg" in html_out.read_text(encoding="utf-8")


def test_detect_artifact_intent_supports_py_file() -> None:
    intent = detect_artifact_intent("Create a downloadable Python (.py) file implementing a binary search function.")
    assert intent is not None
    assert intent.format == "py"


def test_prompt_generation_routing_and_writing_normalization() -> None:
    from ai_app.response_quality import contract_errors, postprocess_response
    from ai_app.router import classify_request

    for p in (
        "Give me a prompt to create a professional PDF report.",
        "Create a prompt to generate an Excel dashboard.",
        "AI chat app create panna detailed prompt kudu.",
    ):
        assert detect_artifact_intent(p, []) is None
        r = classify_request(p, has_history=False)
        assert "prompt_generation" in r.intents

    for fu in (
        "Make the previous prompt shorter without missing any requirements.",
        "Combine all previously discussed requirements into one complete prompt.",
        "Give me the updated full prompt.",
        "Give it as a Codex goal.",
        "Give me a separate prompt.",
    ):
        r = classify_request(fu, has_history=True)
        assert "prompt_generation" in r.intents

    raw = "Here is the prompt:\n\n```markdown\nwriting\n# Login Prompt\n- Responsive UI\n```"
    cleaned = postprocess_response("Give me a prompt to create a login page.", raw, constraints={"deliverable": "prompt"})
    assert "```writing\n# Login Prompt" in cleaned
    assert not contract_errors(cleaned, {"instruction_artifact": True, "deliverable": "prompt"})

def test_chart_units_and_missing_data(tmp_path):
    import pytest
    from ai_app.chart_engine import build_chart_spec

    spec = build_chart_spec("Q1=$1,200, Q2=$2.5k, Q3=-40", "bar")
    assert spec["series"][0]["values"] == [1200, 2500, -40]
    assert spec["unit"] == "$"
    assert build_chart_spec("A=25%, B=75%", "pie")["unit"] == "%"
    with pytest.raises(ValueError):
        build_chart_spec("A=25%, B=$75", "pie")
    with pytest.raises(ValueError):
        build_chart_spec("plot my data", "line")
    with pytest.raises(ValueError):
        render_chart_png(dict(spec, chart_type="pie"), tmp_path / "invalid.png")
    spec["title"] = "A < B"
    out = tmp_path / "chart.html"
    render_interactive_chart_html(spec, out)
    doc = out.read_text(encoding="utf-8")
    assert "A &lt; B" in doc and "A < B" not in doc


def test_verified_answer_is_not_an_intermediate_or_nearby_number():
    check = response_contains_math_result
    assert not check("Using 427, the final answer is 428.", "427")
    assert not check("Result: -427", "427")
    assert not check("Total: 12.01", "12")
    assert not check("Answer: 12%", "12")
    assert check("Answer: **$1,200.00**", "1200")
    assert check("17 * 24 + 19 = 427.", "427")
    assert check("Result: 12.0%", "12%")


def test_running_subtotal_and_tax_amount():
    assert evaluate_math("Calculate 1200 minus 10% discount plus 18% GST. Return only the number.")["result"] == "1274.4"
    assert evaluate_math("2,500 after a 20% discount, then 5% tax")["result"] == "2100"
    assert evaluate_math("How much GST on 2500 at 18%?")["result"] == "450"
    assert evaluate_math("Add 18% GST to 2500")["result"] == "2950"


def test_bullet_count_requests():
    from ai_app.router import extract_constraints
    from ai_app.response_quality import validate_response_quality

    prompt = "Explain how a rainbow forms in exactly two short bullet points."
    constraints = extract_constraints(prompt)
    assert constraints["bullet_count"] == 2
    failure = validate_response_quality(prompt, "- Sunlight refracts inside droplets.", constraints=constraints)
    assert "contract:bullet_count" in failure["issues"] and failure["retryable"]
    assert extract_constraints("Give me 7 concise bullets.")["bullet_count"] == 7
    assert "bullet_count" not in extract_constraints("Use at most three bullet points.")


def test_restarted_python_line_and_executable_assertions():
    from ai_app.response_quality import resumed_code_prefix, contract_errors
    from ai_app.router import extract_constraints

    base = "\x60\x60\x60python\ndef validate(n):\n"
    partial = base + '    raise ValueError("argument must'
    assert resumed_code_prefix(partial, '    raise ValueError("invalid")\n') == base
    assert resumed_code_prefix(partial, ' be positive")\n') == partial
    constraints = extract_constraints("Write Python. Include three executable assert examples. Return one Python code block.")
    assert constraints["assert_count"] == 3 and constraints["single_python_block"]
    assert "contract:invalid_python" in contract_errors(base + "    return 1...\n\x60\x60\x60", constraints)


def test_verify_literal_aggregates_without_running_generated_code():
    from ai_app.router import extract_constraints

    prompt = "Write a Python function for minimum, maximum, average and count. Include three executable asserts."
    fence = chr(96) * 3
    code = fence + "python\ndef stats(xs): return summarize(xs)\nitems = [0, 100, 50, 100]\n"
    code += 'assert stats(items) == {"average": 50.0, "count": 4}\n' + fence
    assert refine_prose(code, extract_constraints(prompt)) == code.replace("50.0", "62.5")
    assert refine_prose(code, extract_constraints(prompt + " Use weighted values.")) == code


def test_empty_writing_fence_stripped_and_prompt_wrapped():
    from ai_app.response_quality import postprocess_response
    from ai_app.router import classify_request

    prompt = "Give me a detailed prompt to develop a SaaS application."
    route = classify_request(prompt)
    raw = (
        "Below is a comprehensive implementation prompt for your SaaS platform.\n\n"
        "# Production-Ready SaaS Platform\n\n"
        "## Objective\nBuild a multi-tenant SaaS application.\n\n"
        "```writing\n```"
    )
    cleaned = postprocess_response(prompt, raw, constraints=route.constraints)
    assert "```writing\n```" not in cleaned
    assert cleaned.startswith("Below is a comprehensive implementation prompt for your SaaS platform.\n\n```writing\n# Production-Ready SaaS Platform")
    assert cleaned.endswith("\n```")

    sys_msg = build_system_prompt(prompt=prompt, category=route.category, reasoning_effort=route.reasoning_effort, intents=route.intents, constraints=route.constraints)
    assert "NEVER emit an empty ```writing block" in sys_msg


def test_long_markdown_spec_not_split_or_misrouted_and_resident_fallback():
    from unittest.mock import MagicMock
    from ai_app import model_policy as policy
    from ai_app.artifact_intent import detect_artifact_intent
    from ai_app.section_engine import plan_sections, split_tasks
    from ai_app.section_support import language_list
    from ai_app.task_planner import section_scope

    spec_prompt = (
        "# ThinkPower V2.1 — Autonomous Recovery\n\n"
        "## 1. Resolve the execution blocker\n"
        "Investigate the actual cause.\n\n"
        "## 2. Implement checkpoint-based recovery\n"
        "- Create or update `THINKPOWER_V2_1_CHECKPOINT.md`.\n"
        "- Divide remaining requirements into small tasks.\n\n"
        "## 3. Continue all original V2.1 requirements\n"
        "1. Default elderly-friendly Simple Mode.\n"
        "2. Optional Advanced Mode.\n"
        "3. WCAG 2.2 AA accessibility.\n"
        "4. Complete Tamil and English localization.\n"
        "5. Safe START and STOP controls.\n"
    )
    assert detect_artifact_intent(spec_prompt, []) is None
    assert split_tasks(spec_prompt) == ("", {})
    assert section_scope(spec_prompt) is None
    assert language_list(spec_prompt) == []
    assert plan_sections(spec_prompt, []) is None

    # Resident fallback when admission fails on alternative roles
    mgr = MagicMock()
    mgr.language_models.return_value = {policy.INSTANT: Path("m1.gguf"), policy.REASON: Path("m2.gguf")}
    eng = MagicMock()
    eng.cancelled.return_value = False
    eng.is_running.return_value = True
    eng._resident_role = policy.INSTANT
    eng.ensure_resident.side_effect = MemoryError("VRAM full")
    exe = policy.Execution(mgr, eng, MagicMock(), "req1", policy.REASON, "test", 2048)
    assert exe.acquire(policy.REASON) == policy.INSTANT


def test_get_chat_retries_transient_db_error_and_returns_503():
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from sqlalchemy.exc import OperationalError
    from ai_app import api

    client = TestClient(api.app)
    with patch.object(api.db, "session", side_effect=OperationalError("stmt", {}, Exception("conn reset"))):
        r = client.get("/api/chats/some_valid_id")
    assert r.status_code == 503

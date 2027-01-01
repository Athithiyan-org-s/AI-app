from ai_app.structured_response import SCHEMA_VERSION, parse_response_blocks


def test_parse_mixed_writing_nested_code_and_tamil():
    raw = (
        "Here is your guide:\n\n"
        "```writing\n"
        "# தமிழ் மற்றும் ஆங்கிலம்\n\n"
        "```json\n"
        '{"status": "ok"}\n'
        "```\n\n"
        "```python\n"
        "def ok(): return 1\n"
        "```\n"
        "```\n\n"
        "```python\n"
        "print('standalone')\n"
        "```"
    )
    sr = parse_response_blocks(raw, response_id="resp_1")
    assert sr.schema_version == SCHEMA_VERSION
    assert sr.response_id == "resp_1"
    types = [b.type for b in sr.blocks]
    assert types == ["markdown", "writing_artifact", "code"]
    assert sr.blocks[1].title == "தமிழ் மற்றும் ஆங்கிலம்"
    assert '"status": "ok"' in sr.blocks[1].content
    assert "def ok(): return 1" in sr.blocks[1].content
    assert sr.blocks[2].language == "python"
    # Distinct stable IDs
    assert len({b.id for b in sr.blocks}) == len(sr.blocks)


def test_widget_validation_and_malformed_fallback():
    raw = (
        "```thinkframe-widget\n"
        '{"calculator": "emi", "title": "Loan", "fields": [{"key": "principal", "default": 1000}]}\n'
        "```\n\n"
        "```thinkframe-chart\n"
        "{invalid json!!\n"
        "```"
    )
    sr = parse_response_blocks(raw, response_id="resp_2")
    assert sr.blocks[0].type == "calculator"
    assert sr.blocks[0].payload["calculator"] == "emi"
    # Malformed chart JSON falls back safely to code block
    assert sr.blocks[1].type == "code"
    assert sr.blocks[1].language == "thinkframe-chart"


def test_duplicate_artifacts_get_distinct_ids():
    raw = "```writing\n# Same\nBody\n```\n\n```writing\n# Same\nBody\n```"
    sr = parse_response_blocks(raw, response_id="resp_3")
    assert len(sr.blocks) == 2
    assert sr.blocks[0].id != sr.blocks[1].id
    assert sr.blocks[0].payload["artifact_id"] != sr.blocks[1].payload["artifact_id"]



def test_chart_data_and_invalid_widget_fallback():
    from ai_app.structured_response import csv_chart, valid_component
    raw = csv_chart("Draw a bar chart from this CSV:\nTeam,Change\nNorth,8\nSouth,-3")
    chart = parse_response_blocks(raw).blocks[0]
    assert chart.type=="chart" and chart.payload["data"][1]["value"] == -3
    assert csv_chart("Summarize these values:\nTeam,Change\nNorth,8") is None
    assert csv_chart("Create a pie chart from this CSV:\nTeam,Change\nA,5\nB,-2") is None
    assert csv_chart("Create a bar chart from this CSV:\nx,y\nA,NaN") is None
    assert not valid_component("thinkframe-widget",{"calculator":"unknown","fields":[{"key":"price"}]})
    assert not valid_component("thinkframe-chart",{"chart":"pie","data":[{"label":"x","value":True}]})
    assert not valid_component("thinkframe-checklist",{"items":[{"label":"Step","done":"false"}]})
    assert valid_component("thinkframe-checklist",{"items":["Start",{"text":"Finish","done":False}]})


def test_explicit_calculator_intent_and_field_contract():
    from ai_app.structured_response import calculator_request, valid_component
    from ai_app.title_gen import semantic_title
    for kind in ("emi", "discount", "percentage", "compound interest"):
        prompt = f"Show me an interactive {kind} calculator."
        tool = calculator_request(prompt)
        assert valid_component("thinkframe-widget", tool)
        assert semantic_title(prompt) == tool["title"]
        assert all("default" not in field for field in tool["fields"])
    assert calculator_request("Build a discount calculator in Python") is None
    assert calculator_request("How does a percentage calculator work?") is None
    assert calculator_request("Show a discount calculator for 25% off 500") is None

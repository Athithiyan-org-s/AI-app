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

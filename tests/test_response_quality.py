"""Unit tests for response quality, routing, context management, and dataset/eval helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_app.context_manager import pack_context_messages
from ai_app.response_quality import (
    build_system_prompt,
    has_unclosed_code_fence,
    needs_bounded_continuation,
    postprocess_response,
    validate_python_blocks,
)
from ai_app.router import classify_request


def test_router_coding_budget_and_temperature():
    route = classify_request("Write a Python function that removes duplicates while preserving order.")
    assert route.category == "coding_assistance"
    assert route.max_tokens >= 1536
    assert route.temperature <= 0.2


def test_context_manager_preserves_constraints_and_drops_empty():
    history = [
        {"role": "user", "content": ""},
        {"role": "user", "content": "Use Python only and include type hints."},
        {"role": "assistant", "content": "Sure, using Python."},
        {"role": "user", "content": "Make it faster."},
    ]
    packed, budget = pack_context_messages("System", history, category="coding_assistance", max_supported_ctx=4096)
    assert packed[0]["role"] == "system"
    assert all(m["content"].strip() for m in packed)
    assert budget.context_limit == 4096


def test_truncation_detection_and_postprocess():
    assert has_unclosed_code_fence("```python\ndef f():\n    pass")
    assert needs_bounded_continuation("Here is code:\n### Example", "length")
    assert not needs_bounded_continuation("Here is code:\n### Example", "stop")

    repaired = postprocess_response("Write code", "Here is code:\n```python\nx = 1\n### Example")
    assert "### Example" not in repaired
    assert repaired.endswith("```")

    raw_json = postprocess_response("Return only valid JSON containing three fruits.", '```json\n{"fruits": ["a", "b", "c"]}\n```')
    assert json.loads(raw_json) == {"fruits": ["a", "b", "c"]}


def test_validate_python_blocks():
    ok_res = validate_python_blocks("```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```")
    assert ok_res == [{"ok": True, "lang": "python"}]
    bad_res = validate_python_blocks("```python\ndef broken(:\n```")
    assert len(bad_res) == 1 and bad_res[0]["ok"] is False


def test_system_prompt_includes_core_rules():
    sys_msg = build_system_prompt(category="coding_assistance")
    assert "focused question" in sys_msg or "clarifying question" in sys_msg
    assert "Do not fabricate" in sys_msg or "Never fabricate" in sys_msg


def test_context_aware_incomplete_prompt_detection():
    from ai_app.response_quality import is_incomplete_prompt

    assert is_incomplete_prompt("Write a clean, well-tested Python function that") is True
    assert is_incomplete_prompt("Build a React component which") is True
    assert is_incomplete_prompt("Explain the difference between this and that") is False
    assert is_incomplete_prompt("Pick one and tell me which") is False
    assert is_incomplete_prompt("Can you write a function that") is True


def test_intent_classification_and_constraints():
    r1 = classify_request("Give detailed prompt for app development.")
    assert r1.primary_intent == "prompt_generation"
    assert r1.needs_dev_agent is False
    assert r1.max_tokens >= 2000

    r2 = classify_request("Give only Python code.", has_history=True)
    assert r2.constraints.get("only_code") is True
    assert r2.constraints.get("code_language") == "python"
    assert "follow_up" in r2.intents

    r3 = classify_request("Explain artificial intelligence in two sentences.")
    assert r3.constraints.get("sentence_count") == 2

    r4 = classify_request("Explain machine learning in Tamil.")
    assert r4.constraints.get("target_language") == "Tamil"

    r5 = classify_request("Create a modern dashboard UI using HTML, CSS and JavaScript.")
    assert r5.needs_dev_agent is False
    assert "code_generation" in r5.intents

    r6 = classify_request("Briefly explain memoization and write a Python example.")
    assert "code_generation" in r6.intents

    r7 = classify_request("What is 17 + 25?")
    assert r7.is_pure_arithmetic is True
    assert r7.reasoning_effort == "fast"
    assert r7.max_tokens <= 512


def test_streaming_think_filter_and_continuation_merge():
    from ai_app.response_quality import StreamingThinkFilter, merge_continuation_text, validate_response_quality

    flt = StreamingThinkFilter()
    chunks = ["Hello ", "<thi", "nk>secret internal", " reasoning</th", "ink>World!"]
    out = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert out == "Hello World!"

    flt2 = StreamingThinkFilter()
    out2 = flt2.feed("[THINK]hidden[/THINK]Visible") + flt2.flush()
    assert out2 == "Visible"

    merged, delta = merge_continuation_text("Line 1\nLine 2 overlap", "Line 2 overlap\nLine 3")
    assert merged == "Line 1\nLine 2 overlap\nLine 3"
    assert delta == "\nLine 3"

    val = validate_response_quality(
        "Give detailed prompt for app development.",
        "Build an app with FastAPI and SQLite FTS5.",
        intents=["prompt_generation"],
    )
    assert not val["ok"]
    assert val["retryable"] is True
    assert any("unrelated_technology:fastapi" in i for i in val["issues"])


def test_memory_relevance_and_project_isolation(tmp_path):
    from ai_app.config import AppConfig
    from ai_app.database import DatabaseManager, Project
    from ai_app.documents import KnowledgeManager

    db = DatabaseManager(tmp_path / "mem_iso.sqlite3")
    with db.session() as sess:
        sess.add(Project(id="proj_a", name="Project Alpha"))
    km = KnowledgeManager(db, AppConfig(db_path=tmp_path / "mem_iso.sqlite3"))
    km.add_memory("Use FastAPI and SQLite FTS5 for V3", category="architecture", project_id=None)
    km.add_memory("Secret project alpha uses Rust", category="project", project_id="proj_a")

    # General app dev prompt must NOT retrieve FastAPI/SQLite FTS5
    assert km.retrieve_relevant_memories("Give detailed prompt for app development.", project_id=None) == []
    assert km.retrieve_relevant_memories("Hi.", project_id=None) == []
    assert km.retrieve_relevant_memories("Create a mobile application development roadmap.", project_id=None) == []

    # Explicit matching prompt retrieves it
    hits = km.retrieve_relevant_memories("How does FastAPI SQLite FTS5 work in V3?", project_id=None)
    assert len(hits) == 1 and "FastAPI" in hits[0]["content"]

    # Project-scoped memory must NOT leak outside proj_a
    assert km.retrieve_relevant_memories("What language does Secret project alpha use?", project_id=None) == []
    assert len(km.retrieve_relevant_memories("What language does Secret project alpha use?", project_id="proj_a")) == 1


def test_domain_neutral_prompt_and_json_example_validation():
    from ai_app.response_quality import validate_response_quality

    # General request must reject invented e-commerce features
    bad_ecom = validate_response_quality(
        "generate the prompt to develop applictions",
        "Build an e-commerce platform with a shopping cart, product catalog, and payment gateway.",
        intents=["prompt_generation"],
    )
    assert not bad_ecom["ok"]
    assert bad_ecom["retryable"] is True
    assert "unrelated_domain:ecommerce" in bad_ecom["issues"]

    # Explicit e-commerce request MUST allow e-commerce features
    ok_ecom = validate_response_quality(
        "Generate a prompt for an e-commerce application",
        "Build an e-commerce platform with a shopping cart, product catalog, and payment gateway.",
        intents=["prompt_generation"],
    )
    assert "unrelated_domain:ecommerce" not in ok_ecom["issues"]

    # Invalid JSON fenced block must be flagged
    bad_json = validate_response_quality(
        "Generate a prompt with an API example",
        "Here is an example:\n```json\n{\"name\": , \"ok\": true}\n```",
        intents=["prompt_generation"],
    )
    assert "invalid_json_example" in bad_json["issues"]
    assert bad_json["retryable"] is True


def test_reasoning_activity_tracks_only_open_private_sections():
    from ai_app.response_quality import StreamingThinkFilter
    flt = StreamingThinkFilter()
    assert not flt.reasoning_active
    assert flt.feed("<thi") == ""
    assert flt.feed("nk>hidden") == ""
    assert flt.reasoning_active
    assert flt.feed("</think>Answer") + flt.flush() == "Answer"
    assert not flt.reasoning_active


def test_correspondence_about_a_class_is_a_draft():
    from ai_app.router import classify_request
    from ai_app.response_quality import adapt_delivery
    for prompt in ("Draft a short email about class.", "Write a memo about API downtime."):
        route = classify_request(prompt, has_repo=True)
        adapt_delivery(route, prompt, [])
        assert "code_generation" not in route.intents
        assert route.constraints["deliverable"] in ("email", "memo")
    assert "code_generation" in classify_request("Write an email validator in Python.").intents

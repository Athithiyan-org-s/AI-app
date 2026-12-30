"""Unit tests for ThinkFrame AI intelligence upgrades (math, logic, routing, context, quality)."""
from __future__ import annotations

import pytest

from ai_app.context_manager import pack_context_messages
from ai_app.logic_engine import evaluate_logic
from ai_app.math_engine import evaluate_math
from ai_app.response_quality import validate_response_quality
from ai_app.router import classify_request, extract_constraints


def test_math_engine_equations_units_and_word_problems():
    eq = evaluate_math("Solve 3x + 7 = 28 for x")
    assert eq["ok"] and eq["result"] == "7"

    unit = evaluate_math("Convert 5 km to meters")
    assert unit["ok"] and unit["result"] == "5000"

    ci = evaluate_math("Calculate compound interest on principal $1000 at 10% for 2 years")
    assert ci["ok"] and ci["result"] == "1210.00"

    avg = evaluate_math("What is the average of 12, 18, 24, 30, 36?")
    assert avg["ok"] and avg["result"] == "24"


def test_logic_engine_ordering_uniqueness_and_contradiction():
    unique = evaluate_logic("Five people A, B, C, D, E stand in a line. E is first. A is before B. B is before C. D is after C.")
    assert unique is not None and unique["satisfiable"] is True and unique["unique"] is True
    assert "E -> A -> B -> C -> D" in unique["solutions"][0]

    contra = evaluate_logic("Three items A, B, and C. A is before B. B is before C. C is before A.")
    assert contra is not None and contra["satisfiable"] is False


def test_router_constraints_and_multitask_budget():
    p = "Answer all 3 questions without using the word 'magic':\n1. What is HTTP?\n2. What is HTTPS?\n3. What is REST?"
    c = extract_constraints(p)
    assert "magic" in c.get("forbidden_words", [])
    assert len(c.get("subtasks", [])) == 3
    r = classify_request(p)
    assert r.max_tokens >= 1500


def test_response_quality_forbidden_words_and_sentence_count():
    res = validate_response_quality(
        "Explain gravity in exactly 1 sentence without using the word 'force'.",
        "Gravity is a force. It pulls objects together.",
        constraints={"sentence_count": 1, "forbidden_words": ["force"]},
    )
    assert not res["ok"] and res["retryable"]
    assert any(i.startswith("forbidden_word:") for i in res["issues"])
    assert any(i.startswith("sentence_count_mismatch:") for i in res["issues"])


def test_context_manager_preserves_modifications():
    history = [
        {"role": "user", "content": "Build a REST API using PostgreSQL and Redis with JWT auth."},
        {"role": "assistant", "content": "Sure, using PostgreSQL, Redis, and JWT."},
        {"role": "user", "content": "Actually, remove Redis and replace PostgreSQL with SQLite. Keep JWT."},
        {"role": "assistant", "content": "Updated to SQLite and JWT."},
        {"role": "user", "content": "Add rate limiting." * 120},
        {"role": "assistant", "content": "Added rate limiting." * 120},
        {"role": "user", "content": "Summarize the final stack."},
    ]
    packed, budget = pack_context_messages(
        "System",
        history,
        category="general_knowledge",
        reasoning_effort="fast",
        reserved_output=512,
        llama_url="",
        max_supported_ctx=2048,
    )
    joined = "\n".join(m["content"] for m in packed)
    assert "SQLite" in joined and "JWT" in joined

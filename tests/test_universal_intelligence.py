"""Regression suite for universal intelligence decomposition, code analysis, validation, and telemetry."""
from __future__ import annotations

from ai_app.code_validator import analyze_python_code, run_python_sandboxed
from ai_app.intelligence_controller import classify_failure
from ai_app.reasoning_router import RESPONSE_BUDGETS
from ai_app.response_quality import validate_response_quality
from ai_app.task_planner import check_subtask_coverage, decompose_prompt


def test_task_decomposition_and_coverage():
    prompt = "1. Explain binary search.\n2. Write a Python function binary_search.\n3. Compare time complexity with linear search."
    plan = decompose_prompt(prompt, base_budget=512)
    assert plan.is_multipart is True
    assert len(plan.subtasks) == 3
    assert "binary_search" in plan.required_symbols
    assert plan.recommended_budget >= 960

    incomplete = "1. Binary search halves the sorted array each step."
    missing = check_subtask_coverage(plan, incomplete)
    assert "2" in missing and "3" in missing

    complete = (
        "1. Binary search halves a sorted array.\n"
        "2. Here is binary_search in Python.\n"
        "3. Time complexity is O(log n) vs O(n) for linear search."
    )
    assert check_subtask_coverage(plan, complete) == []


def test_code_analyzer_and_sandbox():
    bad_syntax = "def foo(:\n    return 1"
    res1 = analyze_python_code(bad_syntax)
    assert res1["ok"] is False
    assert res1["syntax_error"]

    placeholder = "def merge_sorted(a, b):\n    pass\n"
    res2 = analyze_python_code(placeholder, required_symbols=["merge_sorted", "helper"])
    assert res2["ok"] is False
    assert "merge_sorted" in res2["placeholder_functions"]
    assert "helper" in res2["missing_symbols"]

    good = "def add_nums(a, b):\n    return a + b\nprint(add_nums(19, 23))\n"
    res3 = analyze_python_code(good, required_symbols=["add_nums"])
    assert res3["ok"] is True
    sb = run_python_sandboxed(good)
    assert sb["executed"] is True
    assert sb["ok"] is True
    assert sb["stdout"].strip() == "42"


def test_validate_response_quality_catches_incomplete_code_and_subtasks():
    prompt = "1. Explain recursion.\n2. Implement function factorial in Python."
    bad_resp = "1. Recursion is a function calling itself.\n2. ```python\ndef factorial(n):\n    pass\n```"
    q = validate_response_quality(prompt, bad_resp, intents=["code_generation"])
    assert q["ok"] is False
    assert q["retryable"] is True
    assert any("placeholder_implementation" in i for i in q["issues"])


def test_failure_classification_and_budgets():
    assert classify_failure([]) == "ok"
    assert classify_failure(["python_syntax_error: invalid syntax"]) == "incomplete_code"
    assert classify_failure(["missing_subtasks:2,3"]) == "missing_section"
    assert classify_failure(["missing_tamil_script"]) == "language_mismatch"
    assert classify_failure([], stream_error=True) == "stream_error"
    assert RESPONSE_BUDGETS["mathematics"] >= 1024
    assert RESPONSE_BUDGETS["coding"] >= 1536

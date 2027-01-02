from __future__ import annotations

from ai_app.context_manager import pack_context_messages
from ai_app.response_quality import validate_continuation_segment
from ai_app.router import classify_request


def test_validate_continuation_segment() -> None:
    existing = "A" * 120 + " and the first step is to configure the database."
    ok, reason = validate_continuation_segment(existing, "Next, create the index on user_id.")
    assert ok is True and reason == ""

    bad1, r1 = validate_continuation_segment(existing, "There is no previous conversation in our history.")
    assert bad1 is False and r1 == "no_context_claim"

    bad2, r2 = validate_continuation_segment(existing, "Sure, here is a complete guide to databases.")
    assert bad2 is False and r2 == "restarted_answer"

    long_para = "This exact paragraph explains how connection pooling works in production systems with high concurrency."
    bad3, r3 = validate_continuation_segment(long_para, long_para)
    assert bad3 is False and r3 == "repeated_paragraph"


def test_pack_context_preserves_assistant_partial_on_continuation() -> None:
    history = [
        {"role": "user", "content": "Explain PostgreSQL indexing in detail."},
        {"role": "assistant", "content": "B-tree indexes are the default index type in PostgreSQL."},
        {"role": "user", "content": "Continue directly from where you stopped."},
    ]
    packed, _ = pack_context_messages(
        "You are a helpful assistant.",
        history,
        context_strategy="continuation",
        context_relevance="relevant",
        llama_url="http://127.0.0.1:8081",
        max_supported_ctx=4096,
    )
    roles = [m["role"] for m in packed[1:]]
    assert "assistant" in roles


def test_followup_classification_for_memory_and_revision_prompts() -> None:
    for p in (
        "What did I ask you earlier?",
        "Make the previous answer shorter.",
        "Continue from where you stopped.",
        "Add another feature to the plugin.",
    ):
        route = classify_request(p, has_history=True)
        assert "follow_up" in route.intents, f"Expected follow_up for {p!r}, got {route.intents}"
        assert route.context_strategy != "topic_change", f"Unexpected topic_change for {p!r}"


def test_merge_separate_python_example_and_implementation():
    from ai_app.response_quality import refine_prose, contract_errors
    fence = chr(96)*3
    implementation = f"{fence}python\ndef double(x):\n    return 2*x\n{fence}"
    examples = f"{fence}python\nassert double(3) == 6\n{fence}"
    c = {"single_python_block": True, "assert_count": 1}
    result = refine_prose(implementation + "\n**Test:**\n" + examples, c)
    assert result.count(fence) == 2 and "assert double(3)" in result
    assert not contract_errors(result, c)
    conflicting = implementation + "\n" + implementation.replace("2*x", "x+x")
    assert refine_prose(conflicting, c) == conflicting


def test_short_arithmetic_needs_no_symbolic_subprocess(monkeypatch):
    from ai_app.math_engine import evaluate_math

    def unexpected(*args, **kwargs):
        raise AssertionError("Arithmetic should not need another interpreter")

    monkeypatch.setattr("ai_app.math_engine.subprocess.Popen", unexpected)
    assert evaluate_math("Calculate (147 * 23) - 89. Return only the number.")["result"] == "3292"
    assert evaluate_math("0.1 + 0.2")["result"] == "0.3"
    assert evaluate_math("2 / 8")["result"] == "0.25"
    assert not evaluate_math("2 * 8", cancelled=lambda: True)["ok"]

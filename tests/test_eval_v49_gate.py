"""Regression tests for the V5.0 persistent evaluation completion gate & adaptive follow-up engine."""
from eval_v49.controller import check_completion_gate, generate_adaptive_followup, load_spec


def test_completion_gate_blocks_missing_v5_capabilities():
    spec = load_spec()
    state = {
        "failure_queue": [],
        "outstanding_deficiencies": [],
        "core_regression_passed": True,
        "consecutive_unseen_rounds": 3,
        "verified_capabilities": ["adaptive_multiturn_conversations"],
        "metrics": {k: 100.0 for k in spec["acceptance_gates"] if k != "min_consecutive_unseen_rounds"},
    }
    res = check_completion_gate(state, spec)
    assert res["allowed"] is False
    assert any("missing_capability:" in r for r in res["reasons"])

    full_state = dict(state, verified_capabilities=list(spec["required_capabilities"]))
    res_ok = check_completion_gate(full_state, spec)
    assert res_ok["allowed"] is True and res_ok["reasons"] == []


def test_adaptive_followup_reacts_to_response_content():
    f_code = generate_adaptive_followup(
        "software_engineer",
        "Build a FastAPI rate limiter",
        "```python\ndef check_limit(ip): return True\n```",
        turn_index=1,
        constraints=["preserve public signature"],
    )
    assert "concurrent" in f_code.lower() or "edge" in f_code.lower() or "preserve" in f_code.lower()

    f_clarify = generate_adaptive_followup(
        "troubleshooter",
        "My service is crashing",
        "Could you share the exact error message and logs?",
        turn_index=1,
        constraints=[],
    )
    assert "error" in f_clarify.lower() or "traceback" in f_clarify.lower() or "memory" in f_clarify.lower()

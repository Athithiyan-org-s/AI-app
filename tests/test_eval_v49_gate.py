"""Regression tests for the V4.9 persistent evaluation completion gate."""
from eval_v49.controller import check_completion_gate, load_spec


def test_completion_gate_blocks_unmet_criteria():
    spec = load_spec()
    bad_state = {
        "failure_queue": [{"scenario_id": "X"}],
        "outstanding_deficiencies": [],
        "core_regression_passed": True,
        "consecutive_unseen_rounds": 3,
        "metrics": {k: 100.0 for k in spec["acceptance_gates"] if k != "min_consecutive_unseen_rounds"},
    }
    res = check_completion_gate(bad_state, spec)
    assert res["allowed"] is False
    assert any("failure_queue_nonempty" in r for r in res["reasons"])

    low_rounds = dict(bad_state, failure_queue=[], consecutive_unseen_rounds=2)
    res2 = check_completion_gate(low_rounds, spec)
    assert res2["allowed"] is False
    assert any("insufficient_unseen_rounds" in r for r in res2["reasons"])

    passing = dict(low_rounds, consecutive_unseen_rounds=3)
    res3 = check_completion_gate(passing, spec)
    assert res3["allowed"] is True and res3["reasons"] == []

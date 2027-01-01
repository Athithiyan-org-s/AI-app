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
    assert not res_ok["allowed"] and "missing_reviewed_rounds" in res_ok["reasons"]
    import hashlib
    full_state["evaluated_revision"] = "synthetic-test"
    full_state["reviewed_rounds"] = [
        dict(unseen=True, headed=True, independent_review=True, revision="synthetic-test", cases=[
            dict(objective_digest=hashlib.sha256(f"{i}-{role}".encode()).hexdigest(), assessment="fixture",
                 evidence_id=f"{i}-{role}", persona=role, adaptive=True, turns=["first","next"], capabilities=spec["required_capabilities"][j::7],
                 matched_efforts=["Instant","Medium","High","Extra High"], scores=full_state["metrics"])
            for j,role in enumerate(("developer","professional","student","researcher","designer","business_owner","everyday"))
        ]) for i in range(3)]
    import copy
    assert not check_completion_gate(full_state,spec)["allowed"]
    modes = {}
    for name in ("Instant","Medium","High","Extra High"):
        mode = modes[name] = copy.deepcopy(full_state)
        mode["capability_registry"] = {cap:dict(status="verified",revision="synthetic-test",evidence=[name+cap]) for cap in spec["required_capabilities"]}
        for review in mode["reviewed_rounds"]:
            review["reasoning_benefit_evidence"] = "fixture"
            for case in review["cases"]:
                case["evidence_id"] += name
                case["runtime"] = dict(effort=name.lower().replace(" ","_"), model=spec["approved_models"][0],
                    request_id=case["evidence_id"], configuration_verified=True, output_budget=512,
                    reasoning_allocation="shared", first_token_ms=250, completion_ms=2000)
    full_state["mode_reviews"] = modes
    assert check_completion_gate(full_state,spec)["allowed"]
    artifact = modes["Instant"]["capability_registry"]["download_xlsx"]
    artifact["status"]="implemented"
    assert not check_completion_gate(full_state,spec)["allowed"]
    artifact["status"]="verified"
    medium = modes["Medium"]["reviewed_rounds"][0]["cases"][0]["runtime"]
    medium["effort"]="instant"
    assert not check_completion_gate(full_state,spec)["allowed"]
    medium["effort"]="medium"
    modes["High"]["failure_queue"].append("pending")
    assert not check_completion_gate(full_state,spec)["allowed"]
    modes["High"]["failure_queue"].clear()
    full_state["reviewed_rounds"][-1]["cases"][0]["evidence_id"] = "0-developer"
    assert not check_completion_gate(full_state,spec)["allowed"]
    full_state["reviewed_rounds"][-1]["cases"][0]["evidence_id"] = "2-developer"
    for case in full_state["reviewed_rounds"][-1]["cases"]:
        case["scores"] = {"overall_quality_pct":100}
    assert not check_completion_gate(full_state,spec)["allowed"]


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

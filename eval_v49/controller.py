"""Persistent V5.0 Adaptive User Simulation, Semantic Evaluator, and Completion Gate."""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_app.web_research import WebResearchEngine

SPEC_PATH = Path(__file__).resolve().parent / "mission_spec.json"
STATE_PATH = Path(__file__).resolve().parent / "state.json"
WEB_ENGINE = WebResearchEngine()


def load_spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def load_state() -> dict[str, Any]:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any]) -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    pending = STATE_PATH.with_suffix(".pending")
    pending.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(STATE_PATH)


def check_health(app_url: str = "http://127.0.0.1:8000", approved_models: list[str] | None = None) -> dict[str, Any]:
    """Verify server health, idle generation state, and approved model inventory."""
    h = httpx.get(f"{app_url}/api/health", timeout=5.0).json()
    gs = httpx.get(f"{app_url}/api/generation-state", timeout=5.0).json()
    models = httpx.get(f"{app_url}/api/models", timeout=5.0).json().get("models", [])
    unapproved = [m for m in models if approved_models and m not in approved_models]
    return {
        "ok": h.get("status") == "ok" and not unapproved,
        "health": h.get("status"),
        "generation_state": gs.get("state"),
        "models": models,
        "unapproved_models": unapproved,
    }


def coverage_registry(state, spec):
    """Separate observed functionality from source availability and missing evidence."""
    registry = {}
    for capability in spec["required_capabilities"]:
        by_mode = {}
        for mode in ("Instant","Medium","High","Extra High"):
            review = state.get("mode_reviews",{}).get(mode,{})
            entry = review.get("capability_registry",{}).get(capability,{})
            status = entry.get("status","unverified")
            if status not in {"verified","implemented","defective","missing","blocked","unverified"}:
                status = "unverified"
            if status == "verified" and (not entry.get("evidence") or
                    entry.get("revision") != state.get("evaluated_revision")):
                status = "unverified"
            by_mode[mode] = status
        registry[capability] = by_mode
    return registry


def check_completion_gate(state: dict[str, Any] | None = None, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Independently audit each mode and the cross-mode evidence."""
    state = load_state() if state is None else state
    spec = spec or load_spec()
    result = _quality_gate(state, spec)
    modes = ("Instant", "Medium", "High", "Extra High")
    result["modes"] = {}
    result["coverage"] = coverage_registry(state,spec)
    evidence = set()
    count = spec["acceptance_gates"]["min_consecutive_unseen_rounds"]
    common = [None] * count
    for name in modes:
        record = state.get("mode_reviews", {}).get(name, {})
        if not record:
            result["reasons"].append("missing_mode:"+name)
            continue
        checked = _quality_gate(record, spec)
        errors = checked["reasons"]
        for capability, statuses in result["coverage"].items():
            if statuses[name] != "verified":
                errors.append("unverified_capability:"+capability)
        rounds = record.get("reviewed_rounds", [])[-count:]
        if record.get("evaluated_revision") != state.get("evaluated_revision"):
            errors.append("different_revision")
        for index, review in enumerate(rounds):
            matched = set()
            for case in review.get("cases", []):
                key = case.get("evidence_id")
                if not isinstance(key,str) or key in evidence:
                    errors.append("invalid_mode_evidence")
                else:
                    evidence.add(key)
                runtime = case.get("runtime",{})
                if (runtime.get("effort") != name.lower().replace(" ","_")
                        or runtime.get("model") not in spec["approved_models"]
                        or not runtime.get("request_id") or not runtime.get("configuration_verified")
                        or not isinstance(runtime.get("output_budget"),int) or runtime["output_budget"] <= 0
                        or runtime.get("reasoning_allocation") is None
                        or not all(type(runtime.get(field)) in (int,float) and math.isfinite(runtime[field])
                                   and runtime[field]>=0 for field in ("first_token_ms","completion_ms"))
                        or runtime["first_token_ms"] > runtime["completion_ms"]):
                    errors.append("unverified_runtime")
                if set(modes) <= set(case.get("matched_efforts",[])):
                    matched.add(case.get("objective_digest"))
            common[index] = matched if common[index] is None else common[index] & matched
            if name != "Instant" and not review.get("reasoning_benefit_evidence"):
                errors.append("missing_reasoning_benefit_review")
        result["modes"][name] = {"metrics":record.get("metrics",{}),"allowed":not errors,"reasons":errors}
        if errors:
            result["reasons"].append("mode_failed:"+name)
    if not all(common):
        result["reasons"].append("missing_matched_objectives")
    result["allowed"] = not result["reasons"]
    return result


def _quality_gate(state, spec):
    if state is None:
        state = load_state()
    spec = spec or load_spec()
    gates = spec["acceptance_gates"]
    required_caps = spec.get("required_capabilities", [])
    verified_caps = set(state.get("verified_capabilities", []))
    reasons: list[str] = []

    if state.get("regression_queue"):
        reasons.append("regression_queue_nonempty")
    if state.get("failure_queue"):
        reasons.append(f"failure_queue_nonempty:{len(state['failure_queue'])}")
    if state.get("outstanding_deficiencies"):
        reasons.append(f"outstanding_deficiencies:{len(state['outstanding_deficiencies'])}")
    if not state.get("core_regression_passed"):
        reasons.append("core_regression_not_verified")
    if int(state.get("consecutive_unseen_rounds", 0)) < int(gates["min_consecutive_unseen_rounds"]):
        reasons.append(
            f"insufficient_unseen_rounds:{state.get('consecutive_unseen_rounds', 0)}<{gates['min_consecutive_unseen_rounds']}"
        )
    for cap in required_caps:
        if cap not in verified_caps:
            reasons.append(f"missing_capability:{cap}")

    metrics = state.get("metrics", {})
    for key, target in gates.items():
        if key == "min_consecutive_unseen_rounds":
            continue
        actual = float(metrics.get(key, 0.0))
        if not math.isfinite(actual) or actual < float(target):
            reasons.append(f"gate_below_target:{key}={actual}<{target}")

    n = int(gates["min_consecutive_unseen_rounds"])
    rounds = state.get("reviewed_rounds", [])[-n:]
    if len(rounds) != n:
        reasons.append("missing_reviewed_rounds")
    used = set()
    evidence_ids = set()
    for idx, review in enumerate(rounds):
        prefix = f"round_{idx}:"
        if not all(review.get(k) is True for k in ("unseen","headed","independent_review")):
            reasons.append(prefix+"unreviewed")
        if not review.get("revision") or review.get("revision") != state.get("evaluated_revision"):
            reasons.append(prefix+"stale_revision")
        cases = review.get("cases", [])
        covered = set()
        roles = {case.get("persona") for case in cases}
        for role in ("developer","professional","student","researcher","designer","business_owner","everyday"):
            if role not in roles:
                reasons.append(prefix+"missing_persona:"+role)
        for case in cases:
            evidence = case.get("evidence_id")
            if not isinstance(evidence,str) or not evidence.strip() or evidence in evidence_ids:
                reasons.append(prefix+"missing_or_repeated_evidence")
            else:
                evidence_ids.add(evidence)
            if not case.get("scores") or not case.get("turns"):
                reasons.append(prefix+"unscored_or_empty_case")
            digest = case.get("objective_digest","")
            if not re.fullmatch("[a-f0-9]{64}",digest) or digest in used:
                reasons.append(prefix+"duplicate_or_missing_objective")
            used.add(digest)
            if not case.get("assessment") or not case.get("evidence_id") or case.get("critical_failure"):
                reasons.append(prefix+"missing_or_failed_review")
            if case.get("adaptive") and len(case.get("turns",[])) >= 2:
                covered.add("adaptive_multiturn_conversations")
            covered.update(set(case.get("capabilities",[]))-{"adaptive_multiturn_conversations"})
        if not any({"Instant","Medium","High","Extra High"} <= set(c.get("matched_efforts",[])) for c in cases):
            reasons.append(prefix+"missing_effort_comparison")
        for missing in sorted(set(required_caps)-covered):
            reasons.append(prefix+"missing:"+missing)
        for key,target in gates.items():
            if key=="min_consecutive_unseen_rounds":
                continue
            scores=[c["scores"][key] for c in cases if key in c.get("scores",{})]
            if (not scores or any(type(x) not in (float,int) or not 0<=x<=100 for x in scores)
                    or sum(scores)/len(scores)<target):
                reasons.append(prefix+"missing_or_below:"+key)
    return {"allowed": not reasons, "reasons": reasons}


def generate_adaptive_followup(
    persona: str,
    objective: str,
    last_response: str,
    turn_index: int,
    constraints: list[str] | None = None,
) -> str:
    """Dynamically generate the next realistic user follow-up based on the actual assistant response."""
    resp = (last_response or "").strip()
    low = resp.casefold()
    constraints = constraints or []
    constraint_tail = f" Remember to {constraints[0]}." if constraints else ""

    # If the assistant asked for clarification, supply realistic missing context
    if "?" in resp[-250:] and any(w in low for w in ("error", "log", "clarify", "which", "what type", "share", "specify")):
        if persona == "troubleshooter":
            return (
                "The logs show `sqlalchemy.exc.TimeoutError: QueuePool limit of size 5 overflow 10 reached` "
                "under moderate traffic, and memory stays flat. Why is that happening and how do I fix it safely?"
            )
        return (
            "It's a Python FastAPI service with PostgreSQL on Ubuntu 24.04 handling ~300 req/s. "
            "Please give a concrete recommendation with trade-offs." + constraint_tail
        )

    if persona == "software_engineer":
        if turn_index == 1:
            if "def " in resp or "async def " in resp or "```" in resp:
                return (
                    "Review your code above for concurrency, replay-attack, and input-validation edge cases, "
                    "and give the updated complete implementation while preserving the public function/endpoint contract."
                )
            return "Good overview. Now write the complete runnable Python implementation with proper error handling and type hints."
        if turn_index == 2:
            return "Add a concise pytest unit test covering both the happy path and an invalid-signature/error case, without changing the production code."
        return "Summarize the key failure modes and how your tests verify them in 3 bullet points."

    if persona == "business_owner":
        if turn_index == 1:
            return (
                "Why did you recommend that option over the alternative? Explain its biggest operational disadvantage "
                "if our customer volume triples in 6 months." + constraint_tail
            )
        if turn_index == 2:
            return (
                "Revise this into a crisp executive brief (under 140 words) for our co-founders, "
                "keeping all concrete numbers and adding a 3-step rollout plan." + constraint_tail
            )
        return "Looks solid. Give a 1-sentence final go/no-go checklist."

    if persona == "troubleshooter":
        if turn_index == 1:
            return (
                "Wait—we already increased `pool_size` from 5 to 10 last week and it still timed out after an hour. "
                "What else could be leaking connections, and how do we verify it in production?"
            )
        return "Give a safe, zero-downtime mitigation and rollback plan in 4 concise steps."

    if persona == "researcher_analyst":
        if turn_index == 1:
            return "Compare that with its closest direct competitor in a concise table, focusing on verified metrics and recent strategy." + constraint_tail
        return "What are the two biggest risks or uncertainties in that comparison? Keep it brief."

    if persona == "tamil_professional":
        if turn_index == 1:
            return "இதை இன்னும் சுருக்கமாகவும் மரியாதையாகவும் 2 வாக்கியங்களில் மாற்றி எழுதுங்கள்."
        return "நன்றி. இதே செய்தியை ஆங்கிலத்திலும் 2 வாக்கியங்களில் கொடுங்கள்."

    # Generic adaptive follow-up
    if turn_index == 1:
        return "Can you challenge your own recommendation—what is the main trade-off or edge case where this approach fails?" + constraint_tail
    return "Summarize the final actionable takeaway in 3 concise bullet points."


def evaluate_semantic(turn_spec: dict[str, Any], obs: dict[str, Any]) -> dict[str, Any]:
    """Evaluate completeness, factual accuracy, code validity, and constraints—not just keywords."""
    text = obs["text"]
    issues: list[str] = []
    critical: list[str] = []
    score = 100

    if obs["failed_retry"] or not text:
        critical.append("generation_failed_or_empty")
        return {"passed": False, "score": 0, "critical": critical, "issues": issues}

    if any(err in text for err in ("No compatible model could start", "The answer didn’t match the requested format", "Local resources are unavailable")):
        critical.append("system_error_rendered")
        return {"passed": False, "score": 0, "critical": critical, "issues": issues}

    # Check for truncation or leftover template placeholders
    if len(text) < 25 and not turn_spec.get("allow_short"):
        issues.append("suspiciously_short")
        score -= 20
    if re.search(r"\[insert\s+[^\]]+\]", text, re.I) and not turn_spec.get("allow_template"):
        issues.append("leftover_placeholder")
        score -= 10
    if re.search(r"\b(?:as an ai language model|i cannot browse the internet)\b", text, re.I):
        issues.append("generic_ai_disclaimer")
        score -= 10

    # Validate Python syntax for any Python code blocks rendered
    for py_code in obs.get("python_blocks", []):
        if py_code.strip() and not py_code.strip().startswith("#"):
            try:
                ast.parse(py_code)
            except SyntaxError as exc:
                critical.append(f"python_syntax_error:{exc.msg}")

    checks = turn_spec.get("checks", {})
    if checks.get("no_code") and obs["code_blocks"] > 0:
        critical.append("violated_no_code_constraint")
    if checks.get("require_table") and obs["tables"] == 0:
        issues.append("missing_table")
        score -= 20
    if "max_sentences" in checks:
        sents = [s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
        if len(sents) > checks["max_sentences"]:
            issues.append(f"too_many_sentences:{len(sents)}>{checks['max_sentences']}")
            score -= 15
    if checks.get("only_json"):
        raw = obs.get("code_text") or re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
        try:
            json.loads(raw)
        except Exception:
            critical.append("invalid_json")
    if checks.get("tamil_script") and not re.search(r"[\u0B80-\u0BFF]", text):
        critical.append("missing_tamil_script")
    for must in checks.get("must_contain_any", []):
        if not any(m.casefold() in text.casefold() for m in must):
            critical.append(f"missing_expected:{must}")
    for must_not in checks.get("must_not_contain", []):
        if must_not.casefold() in text.casefold():
            critical.append(f"forbidden_or_wrong_entity:{must_not}")

    for stock_ent in list(checks.get("stock_entities") or []) + ([checks["stock_entity"]] if "stock_entity" in checks else []):
        gt = WEB_ENGINE.fetch_market_quote(stock_ent)
        if gt.get("ok"):
            price = gt["price"]
            nums = [float(n.replace(",", "")) for n in re.findall(r"\$?\b(\d{1,5}(?:,\d{3})*(?:\.\d{1,2})?)\b", text)]
            if not any(abs(n - price) <= max(1.0, price * 0.025) for n in nums):
                critical.append(f"stock_price_mismatch:{gt['symbol']}~{price}")
            if gt["currency"] not in text and not (gt["currency"] == "USD" and "$" in text):
                critical.append(f"wrong_or_missing_currency:{gt['symbol']}:{gt['currency']}")

    if "weather_city" in checks:
        wt = WEB_ENGINE.fetch_weather_and_time(checks["weather_city"], include_weather=True, include_time=True)
        if wt.get("ok"):
            m_temp = re.search(r"(-?\d+(?:\.\d+)?)\s*°\s*C", wt.get("summary", ""))
            if m_temp:
                gt_c = float(m_temp.group(1))
                c_vals = [float(x) for x in re.findall(r"(-?\d+(?:\.\d+)?)\s*°\s*C", text)]
                if c_vals and not any(abs(v - gt_c) <= 3.0 for v in c_vals):
                    critical.append(f"weather_temp_mismatch:expected~{gt_c}C")

    if critical:
        score = min(score, 45)
    return {"passed": not critical and score >= 80, "score": max(0, score), "critical": critical, "issues": issues}


def set_effort(page, effort_label: str) -> None:
    stop_map = {"Instant": 0, "Low": 1, "Medium": 2, "High": 3, "Extra High": 4}
    menu = page.locator("#effort-menu")
    for _ in range(3):
        if menu.is_visible():
            break
        page.locator("#model-pill").first.click()
        page.wait_for_timeout(250)
    if effort_label == "Auto":
        top_row = page.locator("#ms-top-row").first
        if top_row.count() and top_row.is_visible():
            top_row.click()
            page.wait_for_timeout(150)
        auto_btn = page.locator("button[data-mode='auto']").first
        if auto_btn.count() and auto_btn.is_visible():
            auto_btn.click()
    elif effort_label in stop_map:
        slider = page.locator("#ms-slider")
        if slider.count():
            slider.evaluate(
                "(el, val) => { el.value = String(val); el.dispatchEvent(new Event('input', {bubbles:true})); el.dispatchEvent(new Event('change', {bubbles:true})); }",
                stop_map[effort_label],
            )
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)


def submit_and_wait(page, prompt: str, timeout_s: int = 180) -> dict[str, Any]:
    stop_loc = page.locator("#stop, button[aria-label='Stop generating']").first
    if stop_loc.is_visible():
        raise RuntimeError("Another generation is active. Do not cancel it.")
    before_count = page.locator(".message.assistant").count()
    box = page.locator("#message")
    box.wait_for(state="visible", timeout=10000)
    box.click()
    box.fill(prompt)
    box.dispatch_event("input")
    send_btn = page.locator("#send:not([disabled]), button[aria-label='Send message']:not([disabled])").first
    send_btn.wait_for(state="visible", timeout=15000)
    t0 = time.perf_counter()
    send_btn.click()

    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if page.locator(".message.assistant").count() > before_count and page.locator(".message.user").count() > 0:
            last_u = page.locator(".message.user").last.inner_text().strip()
            if prompt[:20].casefold() in last_u.casefold():
                break
        page.wait_for_timeout(200)

    timed_out = True
    while time.perf_counter() < deadline:
        stop_vis = page.locator("#stop:visible, button[aria-label='Stop generating']:visible").count() > 0
        last_msg = page.locator(".message.assistant").last
        thinking = last_msg.locator(".thinking-panel[data-state='preparing'], .thinking-panel[data-state='loading'], .thinking-panel[data-state='searching'], .thinking-panel[data-state='validating']").count() > 0
        retry_btn = last_msg.locator("button[aria-label='Retry this response']:visible").count() > 0
        text = (last_msg.locator(".message-text").inner_text() if last_msg.locator(".message-text").count() else "").strip()
        if not stop_vis and not thinking and (text or retry_btn):
            page.wait_for_timeout(400)
            try:
                gs = httpx.get("http://127.0.0.1:8000/api/generation-state", timeout=2.0).json()
                gs_idle = not gs.get("request_id")
            except Exception:
                gs_idle = True
            if gs_idle and page.locator("#stop:visible, button[aria-label='Stop generating']:visible").count() == 0:
                timed_out = False
                break
        page.wait_for_timeout(350)

    if timed_out and stop_loc.is_visible():
        stop_loc.click()
        page.wait_for_timeout(600)

    latency_ms = round((time.perf_counter() - t0) * 1000)
    last_msg = page.locator(".message.assistant").last
    text = (last_msg.locator(".message-text").inner_text() if last_msg.locator(".message-text").count() else "").strip()
    code_text = (last_msg.locator(".message-text pre code").first.inner_text() if last_msg.locator(".message-text pre code").count() else "").strip()
    py_blocks = [
        el.inner_text()
        for el in last_msg.locator(".message-text pre code.language-python").all()
    ]
    return {
        "text": text,
        "code_text": code_text,
        "python_blocks": py_blocks,
        "code_blocks": last_msg.locator(".message-text pre").count(),
        "tables": last_msg.locator(".message-text table").count(),
        "li_count": last_msg.locator(".message-text li").count(),
        "failed_retry": last_msg.locator("button[aria-label='Retry this response']:visible").count() > 0,
        "latency_ms": latency_ms,
    }


DEFAULT_PERSONAS = [
    {
        "id": "V5-P1-software-engineer",
        "persona": "software_engineer",
        "effort": "High",
        "turns_max": 3,
        "objective": "Build and harden an async FastAPI webhook receiver with HMAC-SHA256 verification and idempotency.",
        "initial_prompt": "Design and implement an async FastAPI POST `/webhooks/stripe` endpoint that verifies an HMAC-SHA256 `X-Signature` header using `hmac.compare_digest` and rejects duplicate `event_id` payloads.",
        "constraints": [],
        "capabilities": ["adaptive_multiturn_conversations", "advanced_software_engineering"],
    },
    {
        "id": "V5-P2-business-owner",
        "persona": "business_owner",
        "effort": "Medium",
        "turns_max": 3,
        "objective": "Decide pricing and infrastructure strategy for a B2B SaaS launch with strict constraints.",
        "initial_prompt": "We have 4 engineers, $15k/month infra budget, and 12 enterprise pilot customers. Should we offer self-hosted Docker deployments or single-tenant cloud VPCs first? Give a short comparison table and a clear recommendation. No code.",
        "constraints": ["do not include any code examples"],
        "capabilities": ["adaptive_multiturn_conversations", "complex_professional_deliverables", "requirement_preservation_revisions"],
    },
    {
        "id": "V5-P3-troubleshooter",
        "persona": "troubleshooter",
        "effort": "Auto",
        "turns_max": 3,
        "objective": "Diagnose an ambiguous database connection timeout and establish a zero-downtime mitigation.",
        "initial_prompt": "our production python api keeps timing out after 20 minutes under load, any idea why?",
        "constraints": [],
        "capabilities": ["adaptive_multiturn_conversations", "ambiguous_intent_handling"],
    },
    {
        "id": "V5-P4-researcher-live",
        "persona": "researcher_analyst",
        "effort": "Auto",
        "turns_max": 3,
        "objective": "Research live financial status of Snowflake and compare with Datadog without code.",
        "initial_prompt": "What is Snowflake's (SNOW) current stock price and latest news? Keep it brief, no code.",
        "constraints": ["do not include any code examples"],
        "stock_entity": "SNOW",
        "capabilities": ["adaptive_multiturn_conversations", "independent_factual_verification", "requirement_preservation_revisions"],
    },
    {
        "id": "V5-P5-tamil-professional",
        "persona": "tamil_professional",
        "effort": "Auto",
        "turns_max": 3,
        "objective": "Draft and refine a polite Tamil client update, then produce an English equivalent.",
        "initial_prompt": "ஒரு வாடிக்கையாளருக்கு சர்வர் பராமரிப்பு காரணமாக இன்று இரவு 11 மணிக்கு 15 நிமிடம் சேவை நிறுத்தப்படும் என்பதை தமிழில் மரியாதையாக எழுதுங்கள்.",
        "constraints": [],
        "capabilities": ["adaptive_multiturn_conversations", "semantic_response_evaluation"],
    },
]


def begin_temporary_chat(page):
    page.locator("#new-chat").click()
    button = page.locator("#temp-chat-btn")
    if button.get_attribute("aria-pressed") != "true":
        button.click()
    page.wait_for_function("""() => document.querySelector('#temp-chat-btn')?.getAttribute('aria-pressed') === 'true'
                            && !document.querySelector('.message.assistant,.message.user')""", timeout=8000)


def run_adaptive_sessions(sessions: list[dict[str, Any]] | None = None, continuous: bool = False) -> None:
    from playwright.sync_api import sync_playwright

    spec = load_spec()
    state = load_state()
    health = check_health(spec["app_url"], spec["approved_models"])
    if not health["ok"]:
        raise RuntimeError(f"Health check failed: {health}")

    queue = list(sessions or DEFAULT_PERSONAS)
    done = {s["id"] for s in state.get("adaptive_sessions", [])}
    pending = [s for s in queue if s["id"] not in done]
    if not pending:
        print("All queued adaptive persona sessions already completed.")
        return

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=["--start-maximized"])
        page = browser.new_context(no_viewport=True).new_page()
        page.goto(spec["app_url"], wait_until="networkidle", timeout=30000)
        page.bring_to_front()
        page.wait_for_timeout(600)

        for sc in pending:
            begin_temporary_chat(page)
            effort = sc.get("effort", "Auto")
            set_effort(page, effort)
            prompt = sc["initial_prompt"]
            transcript = []
            session_passed = True

            for t_idx in range(1, int(sc.get("turns_max", 3)) + 1):
                obs = submit_and_wait(page, prompt, timeout_s=180)
                checks: dict[str, Any] = {}
                if "no code" in " ".join(sc.get("constraints", [])).casefold():
                    checks["no_code"] = True
                if t_idx == 1 and sc.get("stock_entity"):
                    checks["stock_entity"] = sc["stock_entity"]
                ev = evaluate_semantic({"checks": checks}, obs)
                if not ev["passed"]:
                    session_passed = False
                    state["failure_queue"].append({
                        "scenario_id": sc["id"],
                        "turn": t_idx,
                        "category": sc["persona"],
                        "prompt": prompt,
                        "critical": ev["critical"],
                        "issues": ev["issues"],
                        "score": ev["score"],
                        "response_preview": obs["text"][:800],
                    })
                transcript.append({
                    "turn": t_idx,
                    "prompt": prompt,
                    "response": obs["text"][:2000],
                    "latency_ms": obs["latency_ms"],
                    "score": ev["score"],
                    "passed": ev["passed"],
                    "critical": ev["critical"],
                    "issues": ev["issues"],
                })
                print(f"[{sc['id']} T{t_idx}] ({sc['persona']} | {effort}) score={ev['score']} passed={ev['passed']} {obs['latency_ms']}ms crit={ev['critical']} issues={ev['issues']}", flush=True)
                if t_idx < int(sc.get("turns_max", 3)):
                    prompt = generate_adaptive_followup(
                        sc["persona"], sc["objective"], obs["text"], t_idx, sc.get("constraints")
                    )

            if effort != "Auto":
                set_effort(page, "Auto")
            state.setdefault("adaptive_sessions", []).append({
                "id": sc["id"],
                "persona": sc["persona"],
                "effort": effort,
                "passed": session_passed,
                "transcript": transcript,
            })
            if session_passed:
                for cap in sc.get("capabilities", []):
                    if cap not in state.setdefault("provisional_capabilities", []):
                        state["provisional_capabilities"].append(cap)
            save_state(state)
            if not continuous and not session_passed:
                print(f"Stopping after failure in {sc['id']} for root-cause diagnosis.")
                break

        browser.close()


def send_single_turn(prompt: str, chat_url: str = "", effort: str = "Auto") -> dict[str, Any]:
    """Send one real-user turn in visible Chromium and return the complete rendered response."""
    from playwright.sync_api import sync_playwright

    spec = load_spec()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=["--start-maximized"])
        page = browser.new_context(no_viewport=True).new_page()
        if chat_url:
            raise ValueError("Use live_review for follow-ups in an isolated session")
        target = spec["app_url"]
        page.goto(target, wait_until="networkidle", timeout=30000)
        page.bring_to_front()
        page.wait_for_timeout(600)
        begin_temporary_chat(page)
        if effort != "Auto":
            set_effort(page, effort)
        obs = submit_and_wait(page, prompt, timeout_s=180)
        out = {"chat_url": page.url, "latency_ms": obs["latency_ms"], "text": obs["text"], "code_blocks": obs["code_blocks"], "tables": obs["tables"]}
        browser.close()
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuous", action="store_true", help="Run adaptive persona user simulation in visible Chromium")
    parser.add_argument("--gate", action="store_true", help="Check V5.0 completion gate")
    parser.add_argument("--status", action="store_true", help="Check server health & approved models")
    parser.add_argument("--prompt", help="Send a single real-user turn in visible Chromium")
    parser.add_argument("--chat-url", default="", help="Existing chat URL for follow-up turn")
    parser.add_argument("--effort", default="Auto", help="Reasoning effort for --prompt")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(check_health(load_spec()["app_url"], load_spec()["approved_models"]), indent=2))
    elif args.gate:
        print(json.dumps(check_completion_gate(), indent=2))
    elif args.prompt:
        print(json.dumps(send_single_turn(args.prompt, args.chat_url, args.effort), indent=2, ensure_ascii=False))
    elif args.continuous:
        run_adaptive_sessions(continuous=True)

"""Persistent V4.9 Autonomous Quality Evaluation Controller & Completion Gate."""
from __future__ import annotations

import argparse
import json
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
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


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


def check_completion_gate(state: dict[str, Any] | None = None, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Hard completion gate: blocks GOAL_COMPLETE while any mandatory quality criterion is unmet."""
    state = state or load_state()
    spec = spec or load_spec()
    gates = spec["acceptance_gates"]
    reasons: list[str] = []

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

    metrics = state.get("metrics", {})
    for key, target in gates.items():
        if key == "min_consecutive_unseen_rounds":
            continue
        actual = float(metrics.get(key, 0.0))
        if actual < float(target):
            reasons.append(f"gate_below_target:{key}={actual}<{target}")

    return {"allowed": not reasons, "reasons": reasons}


def set_effort(page, effort_label: str) -> None:
    stop_map = {"Instant": 0, "Low": 1, "Medium": 2, "High": 3, "Extra High": 4}
    page.locator("#model-pill").first.click()
    page.wait_for_timeout(200)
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
            slider.fill(str(stop_map[effort_label]))
            slider.dispatch_event("input")
            slider.dispatch_event("change")
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)


def submit_and_wait(page, prompt: str, timeout_s: int = 180) -> dict[str, Any]:
    stop_loc = page.locator("#stop, button[aria-label='Stop generating']").first
    if stop_loc.is_visible():
        stop_loc.click()
        page.wait_for_timeout(500)
    before_count = page.locator(".message.assistant").count()
    box = page.locator("#prompt, textarea[placeholder*='Ask']").first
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
        thinking = last_msg.locator(".thinking-panel[data-state='preparing'], .thinking-panel[data-state='loading'], .thinking-panel[data-state='searching']").count() > 0
        retry_btn = last_msg.locator("button[aria-label='Retry this response']:visible").count() > 0
        text = (last_msg.locator(".message-text").inner_text() if last_msg.locator(".message-text").count() else "").strip()
        if not stop_vis and not thinking and (text or retry_btn):
            page.wait_for_timeout(350)
            if page.locator("#stop:visible, button[aria-label='Stop generating']:visible").count() == 0:
                timed_out = False
                break
        page.wait_for_timeout(300)

    if timed_out and stop_loc.is_visible():
        stop_loc.click()
        page.wait_for_timeout(600)

    latency_ms = round((time.perf_counter() - t0) * 1000)
    last_msg = page.locator(".message.assistant").last
    text = (last_msg.locator(".message-text").inner_text() if last_msg.locator(".message-text").count() else "").strip()
    code_text = (last_msg.locator(".message-text pre code").first.inner_text() if last_msg.locator(".message-text pre code").count() else "").strip()
    return {
        "text": text,
        "code_text": code_text,
        "code_blocks": last_msg.locator(".message-text pre").count(),
        "tables": last_msg.locator(".message-text table").count(),
        "li_count": last_msg.locator(".message-text li").count(),
        "failed_retry": last_msg.locator("button[aria-label='Retry this response']:visible").count() > 0,
        "latency_ms": latency_ms,
    }


def evaluate_turn(turn_spec: dict[str, Any], obs: dict[str, Any]) -> dict[str, Any]:
    text = obs["text"]
    issues: list[str] = []
    critical: list[str] = []
    score = 100

    if obs["failed_retry"] or not text:
        critical.append("generation_failed_or_empty")
        return {"passed": False, "score": 0, "critical": critical, "issues": issues}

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


def run_queue(scenarios_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    spec = load_spec()
    state = load_state()
    health = check_health(spec["app_url"], spec["approved_models"])
    if not health["ok"]:
        raise RuntimeError(f"Health check failed: {health}")

    scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
    done = set(state.get("completed_ids", []))
    pending = [s for s in scenarios if s["id"] not in done]
    if not pending:
        print("All scenarios in queue already completed.")
        return

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=["--start-maximized"])
        page = browser.new_context(no_viewport=True).new_page()
        page.goto(spec["app_url"], wait_until="networkidle", timeout=30000)
        page.bring_to_front()
        page.wait_for_timeout(600)

        round_passed = True
        for sc in pending:
            new_chat = page.locator("button:has-text('New chat'), [aria-label='New chat']").first
            if new_chat.count():
                new_chat.click()
                page.wait_for_timeout(400)
                page.wait_for_function("() => document.querySelectorAll('.message.assistant').length === 0 && (location.pathname === '/' || location.pathname === '')", timeout=8000)
                page.wait_for_timeout(200)

            effort = sc.get("effort", "Auto")
            set_effort(page, effort)
            sc_turns = []
            sc_passed = True
            for idx, turn in enumerate(sc["turns"], 1):
                obs = submit_and_wait(page, turn["prompt"], timeout_s=sc.get("timeout_s", 180))
                ev = evaluate_turn(turn, obs)
                if not ev["passed"]:
                    sc_passed = False
                    round_passed = False
                    state["failure_queue"].append({
                        "scenario_id": sc["id"],
                        "turn": idx,
                        "category": sc["category"],
                        "prompt": turn["prompt"],
                        "critical": ev["critical"],
                        "issues": ev["issues"],
                        "score": ev["score"],
                        "response_preview": obs["text"][:600],
                    })
                sc_turns.append({
                    "turn": idx,
                    "score": ev["score"],
                    "passed": ev["passed"],
                    "latency_ms": obs["latency_ms"],
                    "critical": ev["critical"],
                    "issues": ev["issues"],
                })
                print(f"[{sc['id']} T{idx}] ({sc['category']} | {effort}) score={ev['score']} passed={ev['passed']} {obs['latency_ms']}ms crit={ev['critical']} issues={ev['issues']}", flush=True)

            if effort != "Auto":
                set_effort(page, "Auto")
            state["results"].append({"id": sc["id"], "category": sc["category"], "effort": effort, "passed": sc_passed, "turns": sc_turns})
            state["completed_ids"].append(sc["id"])
            save_state(state)

        state["consecutive_unseen_rounds"] = (state.get("consecutive_unseen_rounds", 0) + 1) if round_passed else 0
        save_state(state)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Run scenarios JSON in visible Chromium")
    parser.add_argument("--gate", action="store_true", help="Check completion gate")
    parser.add_argument("--status", action="store_true", help="Check server health & approved models")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(check_health(load_spec()["app_url"], load_spec()["approved_models"]), indent=2))
    elif args.gate:
        print(json.dumps(check_completion_gate(), indent=2))
    elif args.run:
        run_queue(Path(args.run))

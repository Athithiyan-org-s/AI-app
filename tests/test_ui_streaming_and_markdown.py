"""Playwright UI verification for streaming loading indicators, cancellation, Markdown rendering, and Developer diagnostics."""
from __future__ import annotations

import json
import httpx
import pytest
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"


def _up() -> bool:
    try:
        r = httpx.get(f"{BASE}/api/health", timeout=2.0)
        return r.status_code == 200 and r.json().get("engine_running") is True
    except Exception:
        return False


@pytest.mark.skipif(not _up(), reason="ThinkFrame AI V3 server not running on :8000")
def test_ui_markdown_loading_indicators_cancellation_and_diagnostics():
    console_errors: list[str] = []
    failed_requests: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 860})
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("requestfailed", lambda r: failed_requests.append(r.url))

        page.goto(BASE, wait_until="networkidle", timeout=20000)
        page.wait_for_function(
            "() => (document.getElementById('connection-label')?.textContent || '') !== 'Connecting…'",
            timeout=10000,
        )

        # Ensure no manual Fast/Standard/Deep dropdown exists
        assert page.locator("#mode").count() == 0
        assert page.locator("#thinking-effort-range").count() == 0

        # Even a legacy status payload must not create controls or revive a finished wait.
        assert page.evaluate("""() => {
            const wait = createThinkingPanel();
            document.body.append(wait.element);
            wait.update({phase: 'loading', text: 'Loading model...', skippable: true});
            const quiet = !wait.element.textContent && !wait.element.querySelector('button, details');
            wait.update({phase: 'reasoning', reasoning_active: true});
            const active = wait.element.textContent === 'Thinking';
            wait.update({phase: 'generating'});
            wait.update({phase: 'loading'});
            return quiet && active && !wait.element.isConnected;
        }""")

        # 1. Send a Markdown-rich prompt and check single loading indicator + removal on completion
        msg_box = page.locator("#message")
        msg_box.fill("Compare Python and JavaScript in a small Markdown table with 2 rows and a nested bullet list.")
        page.locator("#send").click()

        # A fast reply may already have replaced the waiting indicator.
        page.wait_for_selector(".message.assistant", timeout=10000)
        assert page.locator(".message.assistant .thinking-panel").count() == 0
        assert "Loading model" not in page.locator(".message.assistant").last.inner_text()
        active_panels = page.locator(".message.assistant .response-wait").count()
        assert active_panels <= 1, f"Duplicate active loading panels detected: {active_panels}"

        # The empty composer may return to Voice instead of Send.
        page.wait_for_function("() => document.getElementById('stop').hidden", timeout=45000)

        # Loading indicator must be removed / hidden after completion and never saved as assistant text
        assert page.locator(".response-wait, .thinking-panel").count() == 0
        last_text = page.locator(".message.assistant .message-text").last.inner_text()
        assert len(last_text.strip()) > 20
        assert "Thinking…" not in last_text
        assert "Generating response…" not in last_text
        assert "<think>" not in last_text.lower()
        assert page.locator(".message.assistant table").count() >= 1

        # 2. Test streaming cancellation (#stop)
        msg_box.fill("Write a comprehensive 10-step guide to building distributed microservices with code examples.")
        page.locator("#send").click()
        page.wait_for_selector("#stop:not([hidden])", timeout=10000)
        page.wait_for_timeout(900)
        page.locator("#stop").click()
        page.wait_for_function("() => document.getElementById('stop').hidden", timeout=10000)
        assert page.locator(".response-wait, .thinking-panel").count() == 0

        # 3. Verify Developer diagnostics displays real metrics (without conversation text)
        page.locator("#account-menu-btn").click()
        page.locator("#acct-settings").click()
        page.locator('.stab[data-stab="about"]').click()
        page.locator("#pref-dev-mode").check()
        page.locator('#stab-developer').click()
        page.wait_for_function(
            "() => !(document.getElementById('settings-diagnostics')?.textContent || '').includes('Loading')",
            timeout=8000,
        )
        diag_txt = page.locator("#settings-diagnostics").inner_text()
        assert "TTFT" in diag_txt
        assert "VRAM" in diag_txt
        assert "microservices" not in diag_txt.lower()
        page.keyboard.press("Escape")

        # Cleanup the test chat via API so user history stays untouched
        chats = httpx.get(f"{BASE}/api/chats", timeout=5.0).json()
        if chats:
            latest_id = chats[0]["id"]
            httpx.delete(f"{BASE}/api/chats/{latest_id}", timeout=5.0)

        context.close()
        browser.close()

    assert console_errors == [], f"Console errors: {console_errors}"
    # Note: cancelling an active stream triggers an aborted fetch (net::ERR_ABORTED) in Chromium requestfailed; ignore aborted chat stream
    non_abort_failures = [u for u in failed_requests if "/api/chat" not in u]
    assert non_abort_failures == [], f"Failed requests: {non_abort_failures}"

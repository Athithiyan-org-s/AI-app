"""Full Playwright browser workflow verification against live ThinkFrame AI V3."""
from __future__ import annotations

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


@pytest.mark.skipif(not _up(), reason="ThinkFrame AI V3 with CUDA engine not running on :8000")
def test_full_frontend_chat_workspace_telemetry_and_persistence():
    console_errors: list[str] = []
    failed_requests: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("requestfailed", lambda r: failed_requests.append(r.url))

        page.goto(BASE, wait_until="networkidle", timeout=20000)
        page.wait_for_function(
            "() => (document.getElementById('connection-label')?.textContent || '') !== 'Connecting…'",
            timeout=10000,
        )

        # 1. Send real AI message and verify streaming response renders
        page.locator("#message").fill("What is 12 * 12? Reply briefly.")
        page.locator("#send").click()
        page.wait_for_function(
            "() => (document.getElementById('messages')?.innerText || '').includes('144')",
            timeout=30000,
        )
        page.wait_for_function(
            "() => document.getElementById('stop')?.hidden === true",
            timeout=30000,
        )

        # 2. Verify conversation persisted across page reload
        page.reload(wait_until="networkidle", timeout=20000)
        page.wait_for_timeout(1000)
        history_text = page.locator("#history").inner_text()
        assert len(history_text.strip()) > 0

        # 3. Enable Developer mode and verify Telemetry modal displays live GPU & engine metrics
        page.locator("#account-menu-btn").click()
        page.locator("#acct-settings").click()
        page.locator('.stab[data-stab="about"]').click()
        page.locator("#pref-dev-mode").check()
        page.keyboard.press("Escape")
        page.locator("#more-header-btn").click()
        page.locator("#menu-open-telemetry").click()
        page.wait_for_function(
            "() => !(document.getElementById('telemetry-body')?.innerText || '').includes('Loading')",
            timeout=8000,
        )
        tel = page.locator("#telemetry-body").inner_text()
        assert "llama.cpp" in tel
        assert "NVIDIA" in tel or "RTX" in tel
        page.keyboard.press("Escape")

        # 4. Verify Workspace modal displays repo files & generated image gallery
        page.locator("#more-header-btn").click()
        page.locator("#menu-open-workspace").click()
        page.wait_for_function(
            "() => !(document.getElementById('ws-file-list')?.innerText || '').includes('Loading')",
            timeout=8000,
        )
        ws_files = page.locator("#ws-file-list").inner_text()
        assert "ai_app/" in ws_files or "README.md" in ws_files
        page.keyboard.press("Escape")

        context.close()
        browser.close()

    assert console_errors == [], f"Console errors: {console_errors}"
    assert failed_requests == [], f"Failed requests: {failed_requests}"

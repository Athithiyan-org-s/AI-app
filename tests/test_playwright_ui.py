"""Playwright headless browser verification of ThinkFrame AI V3 frontend & workspace UI."""
from __future__ import annotations

import httpx
import pytest
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"


def _up() -> bool:
    try:
        return httpx.get(f"{BASE}/api/health", timeout=2.0).status_code == 200
    except Exception:
        return False


@pytest.mark.skipif(not _up(), reason="ThinkFrame AI V3 server not running on :8000")
def test_playwright_ui_controls_and_modals():
    console_errors: list[str] = []
    failed_requests: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("requestfailed", lambda r: failed_requests.append(r.url))

        page.goto(BASE, wait_until="networkidle", timeout=20000)
        assert "ThinkFrame AI" in page.title()
        page.wait_for_function(
            "() => (document.getElementById('connection-label')?.textContent || '') !== 'Connecting…'",
            timeout=10000,
        )

        # Verify composer placeholder & controls
        msg_box = page.locator("#message")
        assert (msg_box.get_attribute("placeholder") or "") in ("Ask anything...", "Ask ThinkFrame AI")
        msg_box.fill("Hello ThinkFrame V3")
        assert page.locator("#send").is_enabled()

        # Verify Theme toggle via Settings > General
        page.locator("#account-menu-btn").click()
        page.locator("#acct-settings").click()
        page.locator("#appearance").select_option("light")
        assert page.evaluate("document.documentElement.dataset.theme") == "light"
        page.locator('.stab[data-stab="about"]').click()
        page.locator("#pref-dev-mode").check()
        page.keyboard.press("Escape")

        # Verify Telemetry modal (Developer mode enabled)
        page.locator("#more-header-btn").click()
        page.locator("#menu-open-telemetry").click()
        page.wait_for_function(
            "() => !(document.getElementById('telemetry-body')?.innerText || '').includes('Loading')",
            timeout=8000,
        )
        tel_text = page.locator("#telemetry-body").inner_text()
        assert "llama.cpp" in tel_text or "GPU" in tel_text
        page.keyboard.press("Escape")

        # Verify Workspace & Gallery modal
        page.locator("#more-header-btn").click()
        page.locator("#menu-open-workspace").click()
        page.wait_for_function(
            "() => !(document.getElementById('ws-file-list')?.innerText || '').includes('Loading')",
            timeout=8000,
        )
        ws_files = page.locator("#ws-file-list").inner_text()
        assert len(ws_files) > 0
        page.keyboard.press("Escape")

        # Verify mobile viewport responsiveness
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        assert page.locator("#open-sidebar").is_visible()

        context.close()
        browser.close()

    assert console_errors == [], f"Console errors: {console_errors}"
    assert failed_requests == [], f"Failed requests: {failed_requests}"


def test_sidebar_preferences_across_drawer_search_and_refresh():
    """Use a fresh Edge profile. No owner writes or inference."""
    from playwright.sync_api import expect

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        try:
            desktop = {"width": 1280, "height": 800}
            page = browser.new_page(viewport=desktop)
            page.goto(BASE, wait_until="domcontentloaded")
            page.locator("#message").wait_for()
            toggle = page.locator("#close-sidebar")
            opener = page.locator("#open-sidebar")
            toggle.click()

            def assert_collapsed():
                expect(toggle).to_have_attribute("aria-expanded", "false")
                expect(toggle).to_have_accessible_name("Expand sidebar")
                expect(opener).to_have_attribute("aria-expanded", "false")
                expect(page.locator("#sidebar")).to_have_css("width", "52px")

            assert_collapsed()
            page.set_viewport_size({"width": 390, "height": 800})
            opener.click()
            expect(toggle).to_be_focused()
            expect(opener).to_have_attribute("aria-expanded", "true")
            search = page.locator("#brand-search-btn")
            search.click()
            expect(page.locator("#search-modal-input")).to_be_focused()
            page.keyboard.press("Escape")
            expect(search).to_be_focused()
            toggle.click()
            expect(opener).to_be_focused()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.set_viewport_size(desktop)
            assert_collapsed()
            page.reload(wait_until="domcontentloaded")
            assert_collapsed()
            toggle.press("Enter")
            expect(toggle).to_have_attribute("aria-expanded", "true")
            expect(toggle).to_have_accessible_name("Collapse sidebar")
        finally:
            browser.close()

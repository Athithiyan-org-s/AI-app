"""Opt-in browser coverage for an already running ThinkFrame server."""
import os

import pytest
from playwright.sync_api import sync_playwright

pytestmark = pytest.mark.skipif(
    os.getenv("THINKFRAME_UI_CHECK") != "1", reason="Requires an explicitly authorized live UI check"
)


@pytest.mark.parametrize("width,height", [(1366, 830), (390, 844), (320, 660), (844, 390)])
def test_home_composer(width, height):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto("http://127.0.0.1:8000/")
        page.locator("#welcome-suggestions").wait_for()
        page.click("#attach")
        menu = page.locator("#plus-menu").bounding_box()
        composer = page.locator("#composer").bounding_box()
        for attr in ("x", "width"):
            assert abs(menu[attr] - composer[attr]) < 1
        assert 0 <= menu["y"] <= height - menu["height"]
        page.click("#model-pill")
        assert page.is_hidden("#plus-menu")
        assert page.locator("#model-choices [aria-checked=true]").count() == 1
        page.click("#attach")
        assert page.is_hidden("#model-menu")
        page.keyboard.press("Escape")
        assert page.is_hidden("#plus-menu")
        page.locator("[data-prompt]").first.click()
        assert page.input_value("#message")
        assert page.is_visible("#send") and page.is_hidden("#voice-entry")
        page.fill("#message", "")
        page.set_input_files("#file", {"name": "sample.txt", "mimeType": "text/plain", "buffer": b"sample"})
        page.locator("#send").wait_for()
        page.click("#remove-file")
        assert page.is_hidden("#send")
        browser.close()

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
        assert page.is_visible("#effort-menu")
        assert page.is_hidden("#model-menu")
        assert page.locator("#ms-slider").get_attribute("max") == "4"
        page.click("#ms-top-row")
        assert page.is_visible("#model-menu")
        assert page.is_hidden("#effort-menu")
        assert page.locator("#model-menu input").count() == 0
        assert page.locator("#model-choices button").all_text_contents() == ["Auto", "TFA 1.1 Instant", "TFA 1.1 Thinking"]
        assert page.locator("#model-choices [aria-checked=true]").count() == 1
        if page.locator('[data-mode="thinking"]').is_enabled():
            page.click('[data-mode="thinking"]')
            page.locator("#ms-slider").press("End")
            assert page.locator("#ms-slider").input_value() == "4"
            page.click("#ms-top-row")
            page.click('[data-mode="instant"]')
            assert page.locator("#ms-slider").input_value() == "0"
            page.click("#ms-top-row")
            page.click('[data-mode="thinking"]')
            assert page.locator("#ms-slider").input_value() == "4"
        page.keyboard.press("Escape")
        assert page.is_hidden("#effort-menu")
        page.click("#model-pill")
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


def test_audit_storage_plugins_and_stream_ownership():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.goto("http://127.0.0.1:8000/")
        page.route("**/api/library", lambda r: r.fulfill(status=403, json={}))
        page.evaluate("loadSettingsStorage()")
        assert "denied" in page.locator("#settings-storage-list").text_content()
        page.unroute("**/api/library")
        page.route("**/api/library", lambda r: r.fulfill(json=[{"name": "<draft>", "kind": "document"}]))
        page.evaluate("loadSettingsStorage()")
        assert "<draft>" in page.locator("#settings-storage-list").text_content()
        page.route("**/api/connectors", lambda r: r.fulfill(json={"connectors": []}))
        page.route("**/api/plugins", lambda r: r.fulfill(json={"plugins": [], "mcp_servers": []}))
        page.route("**/api/skills", lambda r: r.fulfill(json={"skills": []}))
        page.evaluate("openPluginsPage()")
        assert "No plugins available" in page.locator("#plugins-directory-view").inner_text()
        page.click("#plugins-add-btn")
        assert page.is_visible("#plugins-add-create")
        page.keyboard.press("Escape")
        assert page.is_hidden("#plugins-add-menu")
        assert page.evaluate(r"""async () => {
          const events = [{type:"delta",text:"A",sequence:0},{type:"delta",text:"A",sequence:0},
                          {type:"delta",text:"B",sequence:1},{type:"done",sequence:2}];
          const wire = events.map(e => JSON.stringify({...e,request_id:"r",chat_id:"c",target_message_id:1})).join("\n");
          let result = "";
          await readStream(new Response(wire), d => result += d, null,null,null,null,null,null,
                           {chatId:"c",targetId:1,requestId:"r"});
          return result;
        }""") == "AB"
        browser.close()


def test_preference_migration_contract_recovery_and_cold_selection():
    instruct = "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
    reasoning = "Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf"
    registry = {"models": [instruct, reasoning], "loaded_models": [], "engine_running": False}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.add_init_script("""localStorage.setItem("tf-model-preference-v2",
            JSON.stringify({choice:"instant", previous:"high"}))""")
        page.route("**/api/models", lambda r: r.fulfill(json=registry))
        page.goto("http://127.0.0.1:8000/")
        page.wait_for_function("state.contract === 1 && !state.modelLoading")
        assert page.evaluate("snapshotEffort()") is None
        assert "manual" in page.locator("#toast-text").text_content()
        assert page.evaluate("state.modelPreference.model") == instruct
        registry.update(generation_contract=2, model_selection_contract=1,
                        efforts=["auto", "instant", "low", "medium", "high", "extra_high"],
                        effort_models={level: instruct if level == "instant" else reasoning
                                       for level in ["instant", "low", "medium", "high", "extra_high"]})
        page.evaluate("loadModels()")
        assert page.is_hidden("#toast")
        assert page.evaluate("snapshotEffort()") == "instant"
        assert page.evaluate("state.loadedModels.length") == 0
        page.evaluate("selectEffort('extra_high')")
        page.reload()
        page.wait_for_function("state.manualSelection && !state.modelLoading")
        assert page.evaluate("snapshotEffort()") == "extra_high"
        assert page.evaluate("state.modelPreference.model") == reasoning
        assert page.evaluate("localStorage.getItem('tf-model-preference-v2')") is not None
        registry["models"] = [instruct]
        page.evaluate("loadModels()")
        assert page.evaluate("snapshotEffort()") is None
        assert page.evaluate("state.modelPreference.model") == reasoning
        page.evaluate("selectEffort('instant')")
        assert page.evaluate("snapshotEffort()") == "instant"
        assert page.is_hidden("#toast")
        assert page.evaluate("normalizeSelection('obsolete-model').choice") == "invalid"
        assert page.evaluate("normalizeSelection('TFA 1.1 Thinking').choice") == "medium"
        page.evaluate("selectEffort('auto')")
        assert page.evaluate("snapshotEffort()") == "auto"
        browser.close()

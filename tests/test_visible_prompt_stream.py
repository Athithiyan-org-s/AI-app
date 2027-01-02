import os

import pytest
from playwright.sync_api import sync_playwright


@pytest.mark.skipif(os.getenv("THINKFRAME_VISIBLE_TEST") != "1", reason="requires local server and display")
def test_visible_incremental_markdown():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        page = browser.new_page()
        page.set_default_timeout(7000)
        page.goto("http://127.0.0.1:8000/", wait_until="networkidle")
        page.click("#temp-chat-btn")
        page.evaluate("""() => {
          const original = window.fetch;
          window.fetch = (url, ...args) => {
            if (!String(url).endsWith('/api/chat')) return original(url, ...args);
            return Promise.resolve(new Response(new ReadableStream({start(controller) {
              window.frameEvent = data => controller.enqueue(new TextEncoder().encode(JSON.stringify(data)+'\\n'));
              frameEvent({type:'status',phase:'preparing'});
            }})));
          };
        }""")
        page.fill("#message", "give an prompt in detailed way to codex to create an application for saas apliction with all advanced level features")
        page.press("#message", "Enter")
        page.wait_for_function("typeof window.frameEvent === 'function'")
        panel = page.locator(".thinking-label").last
        assert panel.is_visible() and "Preparing" in panel.inner_text()
        def send(event):
            page.evaluate("event => frameEvent(event)", event)
        send({"type": "delta", "text": "## Project scope\n\n```js\nconst tenant"})
        page.get_by_role("heading", name="Project scope").wait_for()
        page.locator("pre code").filter(has_text="const tenant").first.wait_for()
        send({"type": "delta", "text": " = 1;\n```\n"})
        page.locator("pre code").filter(has_text="tenant = 1;").first.wait_for()
        send({"type": "done"})
        assert page.get_by_role("heading", name="Project scope").count() == 1
        browser.close()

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
        browser = pw.chromium.launch(headless=False)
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
        browser = pw.chromium.launch(headless=False)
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
        browser = pw.chromium.launch(headless=False)
        page = browser.new_page()
        page.add_init_script("""localStorage.setItem("tf-model-preference-v2",
            JSON.stringify({choice:"instant", previous:"high"}))""")
        page.route("**/api/models", lambda r: r.fulfill(json=registry))
        page.goto("http://127.0.0.1:8000/")
        page.wait_for_function("state.contract === 1 && !state.modelLoading")
        page.click("#model-pill")
        page.wait_for_function("!state.modelLoading")
        assert page.locator("#ms-slider").is_disabled()
        assert "Manual effort" in page.locator("#ms-update").inner_text()
        assert page.evaluate("state.modelPreference.choice") == "instant"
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


@pytest.mark.parametrize("width,height", [(1366, 768), (1024, 768), (844, 390), (390, 844), (320, 660)])
def test_effort_pointer_touch_keyboard_and_request(width, height):
    instruct = "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
    reasoning = "Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf"
    keys = ["instant", "low", "medium", "high", "extra_high"]
    labels = ["Instant", "Low", "Medium", "High", "Extra High"]
    registry = {"models": [instruct, reasoning], "generation_contract": 2,
                "model_selection_contract": 1, "efforts": ["auto", *keys],
                "effort_models": {k: reasoning if i else instruct for i, k in enumerate(keys)}}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        page = browser.new_page(viewport={"width": width, "height": height}, has_touch=True)
        page.route("**/api/models", lambda r: r.fulfill(json=registry))
        page.goto("http://127.0.0.1:8000/")
        page.wait_for_function("state.manualSelection && !state.modelLoading")
        page.click("#model-pill")
        slider = page.locator("#ms-slider")
        menu = page.locator("#effort-menu")
        box = menu.bounding_box()
        assert 0 <= box["x"] <= width - box["width"]
        assert 0 <= box["y"] <= height - box["height"]
        assert slider.bounding_box()["height"] >= 44
        points = page.locator(".effort-track i").evaluate_all(
            "els => els.map(el => {const b = el.getBoundingClientRect(); return [b.x+b.width/2,b.y+b.height/2]})"
        )

        def check(index):
            assert menu.is_visible()
            assert slider.input_value() == str(index)
            assert slider.get_attribute("aria-valuetext") == labels[index]
            assert page.locator("#ms-level-label").text_content() == "TFA 1.1 " + labels[index]
            assert page.evaluate("effortPayload(snapshotEffort())") == {
                "model": "auto", "thinking_effort": keys[index]}
            assert page.locator('[data-mode="auto"]').get_attribute("aria-checked") == "true"
            assert slider.get_attribute("data-auto") == "false"

        assert len(points) == 5
        for i, point in enumerate(points):
            page.mouse.click(*point)
            check(i)
        page.mouse.click(points[2][0] + 7, points[2][1])
        check(2)
        page.evaluate("rejectEffort(state.modelPreference, 'model_effort_conflict')")
        check(4)
        page.mouse.move(*points[4])
        page.mouse.down()
        page.mouse.move(*points[1], steps=12)
        assert slider.input_value() == "1"
        page.mouse.move(points[0][0] - 12, points[0][1], steps=4)
        page.mouse.up()
        check(0)
        slider.press("End")
        check(4)
        slider.press("ArrowLeft")
        check(3)
        slider.press("Home")
        slider.press("ArrowRight")
        check(1)

        cdp = page.context.new_cdp_session(page)
        def touch(kind, i=None):
            touches = [] if i is None else [{"x": points[i][0], "y": points[i][1], "id": 5}]
            cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": touches})

        touch("touchStart", 1)
        touch("touchMove", 3)
        touch("touchCancel")
        check(1)
        touch("touchStart", 1)
        touch("touchMove", 2)
        touch("touchMove", 4)
        touch("touchEnd")
        check(4)
        page.reload()
        page.wait_for_function("state.manualSelection && !state.modelLoading")
        page.click("#model-pill")
        check(4)
        page.click("#ms-top-row")
        page.click('[data-mode="thinking"]')
        slider.press("Home")
        assert slider.input_value() == "4"
        assert "Thinking supports" in page.locator("#ms-update").inner_text()
        slider.press("ArrowLeft")
        assert page.evaluate("effortPayload(snapshotEffort())") == {
            "model": reasoning, "thinking_effort": "high"}
        assert page.locator("#ms-update").is_hidden()
        page.click("#ms-top-row")
        page.click('[data-mode="instant"]')
        slider.press("End")
        assert slider.input_value() == "0"
        assert "only Instant" in page.locator("#ms-update").inner_text()
        assert page.evaluate("effortPayload(snapshotEffort())") == {
            "model": instruct, "thinking_effort": "instant"}
        page.click("#ms-top-row")
        page.click('[data-mode="auto"]')
        assert slider.get_attribute("data-auto") == "true"
        assert page.evaluate("effortPayload(snapshotEffort())") == {"model":"auto"}
        page.keyboard.press("Escape")
        assert menu.is_hidden()
        browser.close()


@pytest.mark.parametrize("width,height", [(1366, 768), (844, 390), (390, 844), (320, 660)])
def test_code_and_scroll_ownership(width, height):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto("http://127.0.0.1:8000/")
        page.locator("#welcome-suggestions").wait_for()
        page.evaluate(r"""() => {
            addMessage("user", "Show an example");
            const entry = addMessage("assistant", "", {render:false});
            const fence = String.fromCharCode(96).repeat(3);
            window.extendExample = n => {
                const lines = ("print('" + "x".repeat(220) + "')\n").repeat(n);
                renderMarkdownIncremental(entry.text, fence + "python\n" + lines + fence + "\n\nFinal line");
                handleAutoScroll();
            };
            extendExample(80);
            handleAutoScroll(true);
        }""")
        head = page.locator(".code-head").last
        assert head.evaluate("""el => {
            const boxes = [".code-lang", ".code-copy", ".artifact-export"].map(s =>
                el.querySelector(s).getBoundingClientRect());
            const r = el.getBoundingClientRect();
            return el.scrollWidth <= el.clientWidth + 1 && boxes[2].width >= 24 && boxes[2].width <= 44 &&
                boxes.every((b,i) => b.width && b.left >= r.left && b.right <= r.right + 1 &&
                    boxes.slice(i+1).every(c => b.right <= c.left || b.bottom <= c.top));
        }""")
        body = page.locator(".code-body").last
        assert body.evaluate("""el => el.scrollWidth > el.clientWidth &&
            el.scrollHeight <= el.clientHeight + 1 && !el.querySelector(".code-gutter") &&
            el.querySelector("pre code").textContent.includes("print")""")
        page.locator("#transcript").evaluate("el => el.scrollTop = 110")
        jump = page.locator("#jump")
        jump.wait_for(state="visible")
        assert jump.evaluate("""el => {
            const r = el.getBoundingClientRect();
            const c = document.querySelector("#composer").getBoundingClientRect();
            return r.top >= document.querySelector("#transcript").getBoundingClientRect().bottom - 1 &&
                r.bottom <= c.top && Math.abs(r.left + r.right - c.left - c.right) < 3;
        }""")
        body.evaluate("el => el.scrollLeft = 72")
        anchor = page.locator("#transcript").evaluate("el => el.scrollTop")
        assert anchor > 0
        page.evaluate("extendExample(100)")
        assert body.evaluate("el => el.scrollLeft") == 72
        assert page.locator("#transcript").evaluate("el => el.scrollTop") == anchor
        jump.click()
        jump.wait_for(state="hidden")
        assert page.locator("#transcript").evaluate("""el =>
            el.scrollHeight - el.clientHeight - el.scrollTop <= 1 &&
            el.querySelector(".assistant .message-text").getBoundingClientRect().bottom <=
                document.querySelector("#composer").getBoundingClientRect().top""")
        browser.close()


def test_incremental_code_table_and_continuation_replay():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        page = browser.new_page(viewport={"width": 1024, "height": 768}, reduced_motion="reduce")
        page.goto("http://127.0.0.1:8000/")
        page.locator("#welcome-suggestions").wait_for()
        page.evaluate(r"""async () => {
            const a = addMessage("assistant", "", {messageId: 17, thinking: true});
            const dot = a.thinking.element;
            a.thinking.update({phase:"loading", text:"Loading model..."});
            if (/Loading model|CUDA/i.test(dot.textContent) || !dot.querySelector(".thinking-dot")?.getClientRects().length)
                throw Error("Unexpected loading presentation");
            a.thinking.update({phase:"streaming"});
            const fence = String.fromCharCode(96).repeat(3);
            const start = "# Demo\n\n" + fence + "python\ndef twice(x):";
            const append = "\n    return 2 * x\nprint(twice(3))";
            const draw = source => renderMarkdownIncremental(a.text, source, s => window.copied = s);
            draw(start);
            const code = a.text.querySelector("code");
            draw(start + append);
            if (a.text.querySelector("code") !== code || (dot.isConnected && !dot.hidden)) throw Error("Rebuilt code");
            a.text.querySelector(".code-copy").click();
            draw(start + append + "\n" + fence + "\n\n| A | B |\n| --- | --- |\n| 1 | 2 |");
            if (!a.text.querySelector("td")) throw Error("Missing table");
            addMessage("assistant", "Later reply", {messageId: 18});
            const original = window.workspaceFetch;
            const selected = state.selected;
            try {
                state.selected = "example";
                setChatGenState("example", {requestId:"run", state:"streaming"});
                window.workspaceFetch = async () => new Response(
                    '{"type":"delta","text":"Original continued"}\n{"type":"reconcile"}\n');
                await followReply("example", "run", 17);
            } finally {
                clearChatGenState("example", "run");
                window.workspaceFetch = original;
                state.selected = selected;
            }
        }""")
        assert page.evaluate("window.copied") == "def twice(x):\n    return 2 * x\nprint(twice(3))"
        assert page.locator('[data-message-id="17"] .message-text').inner_text() == "Original continued"
        assert page.locator('[data-message-id="18"] .message-text').inner_text() == "Later reply"
        browser.close()


@pytest.mark.parametrize("terminal,partial,expected", [
    ("cancelled", "", "cancelled"),
    ("cancelled", "Partial", "cancelled"),
    ("error", "Partial", "inference_failed"),
    ("done", "Partial", "length"),
])
def test_terminal_stream_ownership(terminal, partial, expected):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        page = browser.new_page()
        page.goto("http://127.0.0.1:8000/")
        page.locator("#welcome-suggestions").wait_for()
        result = page.evaluate(r"""async ([terminal, partial]) => {
            const events = [{type:"delta", text:partial}, {type:terminal, code:"inference_failed",
                stats:{finish_reason:"length"}}, {type:"delta", text:"late"}];
            const wire = events.map((event,sequence) => JSON.stringify({...event,sequence,
                chat_id:"chat", request_id:"request", target_message_id:17})).join("\n");
            const response = new Response(wire);
            let text = "", reason = "";
            try {
                await readStream(response, d => text += d, null, s => reason = s.finish_reason,
                    null, null, null, null, {chatId:"chat",requestId:"request",targetId:17});
            } catch (error) { reason = error.code; }
            return [text, reason, response.body.locked];
        }""", [terminal, partial])
        assert result == [partial, expected, False]
        browser.close()

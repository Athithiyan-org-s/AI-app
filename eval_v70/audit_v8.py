"""Local browser smoke test on an isolated, empty model inventory."""
import os
import threading
import time
from pathlib import Path
import uvicorn
from playwright.sync_api import sync_playwright


def main():
    root = Path(".v65-data/audit").resolve()
    if (os.getenv("THINKFRAME_TEST_MODE") != "1" or os.getenv("THINKFRAME_DATABASE_URL")
            or Path(os.environ["THINKFRAME_DB"]).resolve() != root / "audit.sqlite"
            or os.getenv("THINKFRAME_LLAMA_PORT") != "19847"
            or Path(os.environ["THINKFRAME_BIN_DIR"]).resolve() != root.parent / "empty"):
        raise RuntimeError("Requires isolated local audit configuration")
    root.mkdir(parents=True, exist_ok=True)
    from ai_app import api
    if api.CONFIG.llama_server_exe() is not None:
        raise RuntimeError("Concurrent inference disabled during the audit")
    api.db.init_schema()
    api.title_queue.start()
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=18048,
                                         lifespan="off", log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(.05)
        if not server.started:
            raise RuntimeError("Audit server unavailable")
        with sync_playwright() as driver:
            browser = driver.chromium.launch(headless=False, slow_mo=220, args=["--start-maximized"])
            page = browser.new_page(no_viewport=True)
            page.set_default_timeout(9000)
            origin = "http://127.0.0.1:18048/"
            page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin) else r.abort())
            page.on("pageerror",lambda e:print("ERROR",e))
            page.goto(origin,wait_until="load")
            def shot(name):
                page.wait_for_timeout(550)
                page.screenshot(path=root/(name+".png"))

            def click(name):
                page.locator("#"+name).click()

            page.wait_for_timeout(2400)
            if os.getenv("V8_TITLES"):
                def submit(question, label):
                    page.fill("#message",question)
                    click("send")
                    page.wait_for_timeout(2400)
                    shot("title-"+label)
                    title = page.inner_text("#conv-title")
                    assert title in page.locator(".chat-title-text").all_inner_texts(), title
                    assert page.title().startswith(title), title
                    print(label, ascii(page.inner_text("#conv-title")), ascii(page.title()),
                          ascii(page.locator("main").inner_text()[-350:]),flush=True)
                if os.getenv("V8_TITLES")=="modes":
                    cases = [
                        ("Instant", "Convert 3072 MiB to GiB"),
                        ("Low", "What is 500 / 20?"),
                        ("Medium", "Find the median of 4, 26, 19"),
                        ("High", "Calculate 12% off 1500"),
                        ("Extra High", "What is 74 + 189?"),
                    ]
                    for index,(level,prompt) in enumerate(cases):
                        click("new-chat")
                        click("model-pill")
                        slider = page.locator("#ms-slider")
                        slider.press("Home")
                        for _ in range(index):
                            slider.press("ArrowRight")
                        page.keyboard.press("Escape")
                        page.wait_for_timeout(350)
                        print("effort",ascii(page.inner_text("#model-pill-label")),flush=True)
                        submit(prompt,level.replace(" ","-"))
                    page.reload(wait_until="load")
                    page.wait_for_timeout(1800)
                    shot("modes-after-reload")
                    print("restored",ascii(page.inner_text("#model-pill-label")),flush=True)
                elif os.getenv("V8_TITLES")=="restart":
                    page.keyboard.press("Control+k")
                    page.fill("#search-modal-input","River team totals")
                    page.wait_for_timeout(800)
                    page.keyboard.press("Enter")
                    shot("title-restored")
                    submit("What is 135 / 9?", "renamed-reply")
                else:
                    click("new-chat")
                    submit("What is 187 + 246?", "addition")
                    submit("What is 15% of that?", "stable")
                    click("new-chat")
                    submit("Hello!", "greeting")
                    submit("What is 740 - 289?", "refined")
                    page.once("dialog",lambda dialog:dialog.accept("River team totals"))
                    click("conv-header-btn")
                    click("ctm-rename")
                    page.wait_for_timeout(650)
                    shot("title-manual")
                    for label,question in [
                        ("units","Convert 2048 MiB to GiB"),
                        ("writing","Draft an email requesting a deadline extension"),
                        ("coding","Debug my PostgreSQL connection pool"),
                        ("comparison","Compare SQLite with PostgreSQL"),
                        ("stats","Find the median of 17, 4, 39, 8, 10"),
                        ("tamil","91 + 53 \u0b8e\u0bb5\u0bcd\u0bb5\u0bb3\u0bb5\u0bc1?"),
                        ("file","Create a PDF from this CSV:\nSite,Count\nOak,8\nAsh,19"),
                        ("discount","Calculate 18% off 2400"),
                    ]:
                        click("new-chat")
                        submit(question,label)
                    page.reload(wait_until="load")
                    page.wait_for_timeout(1500)
                    shot("title-reload")
                browser.close()
                return
            if os.getenv("V8_UPLOAD"):
                fixture = root / "warehouse.csv"
                fixture.write_text("Item,Units\nFolders,17\nNotebooks,8\nPens,24",encoding="utf8")
                click("new-chat")
                click("attach")
                with page.expect_file_chooser() as picker:
                    click("plus-upload-files")
                print("accept",picker.value.element.get_attribute("accept"),flush=True)
                picker.value.set_files(str(fixture))
                page.locator("#message").fill("Create an Excel spreadsheet from this CSV.")
                shot("upload")
                click("send")
                page.wait_for_timeout(2400)
                shot("upload-"+os.environ["V8_UPLOAD"])
                print(ascii(page.locator("main").inner_text()[-550:]),flush=True)
                download = page.locator(".artifact-btn.primary").last
                if download.is_visible():
                    with page.expect_download() as event:
                        download.click()
                    event.value.save_as(root/"warehouse.xlsx")
                page.wait_for_timeout(2000)
                browser.close()
                return
            if os.getenv("V8_TURNS"):
                click("new-chat")
                for question in ("What is 187 + 246?", "What is 15% of that?"):
                    page.locator("#message").press_sequentially(question, delay=50)
                    click("send")
                    page.wait_for_timeout(1700)
                    print(ascii(page.locator("main").inner_text()[-500:]), flush=True)
                shot("context-"+os.environ["V8_TURNS"])
                edit = page.get_by_role("button",name="Edit message",exact=True).last
                edit.click()
                page.get_by_role("textbox",name="Edit message").fill("What is 12% of 433?")
                page.click(".inline-send-btn")
                shot("edit")
                page.wait_for_timeout(1500)
                print(ascii(page.locator("main").inner_text()[-500:]),flush=True)
                page.get_by_role("button",name="Regenerate",exact=True).last.click()
                page.wait_for_timeout(1600)
                shot("regenerate")
                print(ascii(page.locator("main").inner_text()[-500:]),flush=True)
                page.reload(wait_until="load")
                page.wait_for_timeout(1800)
                page.keyboard.press("Control+k")
                page.fill("#search-modal-input","187")
                page.wait_for_timeout(650)
                page.keyboard.press("ArrowDown")
                page.keyboard.press("ArrowUp")
                shot("selection")
                page.keyboard.press("Enter")
                shot("reopened")
                print(ascii(page.locator("main").inner_text()[-500:]),flush=True)
                page.wait_for_timeout(2500)
                browser.close()
                return
            if os.getenv("V8_FILES"):
                for fmt in ("PDF","Word document","Excel spreadsheet","PowerPoint presentation"):
                    click("new-chat")
                    page.fill("#message", f"Create a {fmt} from this CSV:\nStation,Depth (cm)\nNorth,42\nSouth,37")
                    click("send")
                    page.wait_for_timeout(2200)
                    key = fmt.split()[0]
                    shot(key)
                    print(ascii(page.locator("main").inner_text()[-420:]),flush=True)
                    download = page.locator(".artifact-btn.primary").last
                    if download.is_visible():
                        preview = page.get_by_role("button",name="Preview",exact=True).last
                        if preview.is_visible():
                            preview.click()
                            shot(key+"-preview")
                            page.keyboard.press("Escape")
                        with page.expect_download() as event:
                            download.click()
                        file = event.value
                        file.save_as(root / (key + Path(file.suggested_filename).suffix))
                        print("download", file.suggested_filename, flush=True)
                    elif os.getenv("V8_FILES") == "before":
                        break
                page.wait_for_timeout(3000)
                browser.close()
                return
            click("account-menu-btn")
            click("acct-settings")
            page.fill("#settings-search-input", "memory")
            shot("memory")
            click("settings-back-btn")
            if not page.is_visible("#new-project-btn"):
                click("side-projects-toggle")
            click("new-project-btn")
            page.fill("#proj-name-input", "River survey " + str(int(time.time())))
            page.fill("#proj-instructions-input", "Use metric units and distinguish estimates from measurements.")
            click("proj-save-btn")
            shot("project")
            click("new-chat")
            page.locator("#message").press_sequentially("What is 187 + 246?",delay=65)
            shot("composer")
            if page.is_enabled("#send"):
                click("send")
                shot("submitted")
                page.wait_for_timeout(1800)
                shot("result")
                print(ascii(page.locator("main").inner_text()[-550:]),flush=True)
                if page.is_editable("#message"):
                    page.fill("#message", "What is 15% of 433?")
                    if page.is_enabled("#send"):
                        click("send")
                        page.wait_for_timeout(2200)
                        shot("followup")
                        print(ascii(page.locator("main").inner_text()[-550:]),flush=True)
            page.reload(wait_until="load")
            shot("refresh")
            click("side-library-btn")
            shot("library")
            page.keyboard.press("Escape")
            click("new-chat")
            shot("desktop")
            pending = []
            page.route("**/api/chats/search?*q=older&*", lambda r:pending.append(r))
            page.keyboard.press("Control+k")
            field = page.locator("#search-modal-input")
            field.fill("older")
            page.wait_for_timeout(350)
            assert pending
            field.fill("unknown-v8")
            page.get_by_text("No matching conversations or messages.").wait_for()
            pending[0].fulfill(json=[{"title":"Older result", "id":"old"}])
            page.wait_for_timeout(180)
            assert "No matching" in page.locator("#search-results").inner_text()
            page.screenshot(path=root/"after.png")
            page.keyboard.press("Escape")
            page.click("#attach")
            page.keyboard.press("Escape")
            page.set_input_files("#file", {"name":"stock.csv", "mimeType":"text/csv",
                                          "buffer":b"item,units\npens,12\nbooks,4"})
            page.wait_for_timeout(500)
            print("file", "stock.csv" in page.locator("body").inner_text())
            page.click("#model-pill")
            print("modes",ascii(page.locator("#effort-menu").inner_text()[:150]))
            if page.locator("#ms-slider").is_visible() and page.is_enabled("#ms-slider"):
                page.locator("#ms-slider").press("End")
                shot("effort")
            page.keyboard.press("Escape")
            page.locator("#message").fill("Which items have fewer than ten units in stock?")
            shot("csv")
            if page.is_enabled("#send"):
                click("send")
                page.wait_for_timeout(1500)
                shot("csv_result")
            page.set_viewport_size({"width":360,"height":700})
            page.wait_for_timeout(500)
            page.screenshot(path=root/"mobile.png")

            page.wait_for_timeout(12000)
            browser.close()
    finally:
        api.title_queue.stop()
        server.should_exit = True
        thread.join(3)


if __name__ == "__main__":
    main()

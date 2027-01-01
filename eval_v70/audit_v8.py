"""Headed product audit with isolated data and opt-in exclusive GPU validation."""
import os
import threading
import time
from pathlib import Path
import uvicorn
from playwright.sync_api import sync_playwright


def attach_idle(api):
    """Audit-only borrowed worker. No process handle, startup or shutdown capability."""
    import psutil
    from ai_app import model_policy as policy
    engine = api.engine
    def running_v7():
        for proc in psutil.process_iter(["name"]):
            if proc.info["name"] not in ("python.exe","pythonw.exe"):
                continue
            try:
                if "eval_v70" in " ".join(proc.cmdline()).lower() and "runner" in " ".join(proc.cmdline()).lower():
                    if proc.status() != psutil.STATUS_STOPPED:
                        return True
            except psutil.NoSuchProcess:
                continue
        return False
    def owner():
        return next((x.pid for x in psutil.net_connections("tcp") if x.status=="LISTEN"
                     and x.laddr.ip=="127.0.0.1" and x.laddr.port==8081), None)
    pid = owner()
    if not pid or running_v7():
        raise RuntimeError("No idle inference window")
    process = psutil.Process(pid)
    args = process.cmdline()
    path = Path(args[args.index("-m")+1])
    inventory = api.hf_manager.language_models()
    role = next((role for role,file in inventory.items() if file == path), None)
    if process.name()!="llama-server.exe" or role not in policy.ACTIVE_FILES:
        raise RuntimeError("Approved instruct worker unavailable")
    halt = threading.Event()
    def available():
        return not halt.is_set() and process.is_running() and not running_v7() and owner()==pid
    def deny(*args,**kwargs):
        raise RuntimeError("Borrowed worker cannot be modified")
    def resident(model, optimizer, request_id="", projector=None, minimum=1024):
        if model!=path or projector or not available() or minimum>engine.telemetry.context_length:
            deny()
    engine.start = engine.stop = deny
    engine.ensure_resident = resident
    engine.base_url = "http://127.0.0.1:8081"
    engine._resident_role = role
    engine.telemetry.active_model = path.name
    engine.telemetry.model_path = str(path)
    engine.telemetry.context_length = int(args[args.index("-c")+1])
    engine.is_running = available
    if engine._client.get(engine.base_url+"/health",timeout=2).status_code!=200:
        deny()
    engine.telemetry.status = "ready"
    def idle():
        return available() and not engine._client.get("http://127.0.0.1:8000/api/generation-state",timeout=2).json().get("request_id")
    if not idle():
        deny()
    original_stream = engine.stream_chat
    def guard_stream(*args,**opts):
        if not idle():
            halt.set()
            raise InterruptedError
        yield from original_stream(*args,**opts)
    engine.stream_chat = guard_stream
    def monitor():
        while not halt.wait(.5):
            if not available():
                halt.set()
                engine.cancel_active()
                return
    threading.Thread(target=monitor,daemon=True).start()
    return idle


def main(private_pg=None):
    root = Path(".v65-data/audit").resolve()
    if (os.getenv("THINKFRAME_TEST_MODE") != "1" or (os.getenv("THINKFRAME_DATABASE_URL") or None) != private_pg
            or Path(os.environ["THINKFRAME_DB"]).resolve() != root / "audit.sqlite"
            or os.getenv("THINKFRAME_LLAMA_PORT") != "19847"
            or Path(os.environ["THINKFRAME_BIN_DIR"]).resolve() != root.parent / "empty"):
        raise RuntimeError("Requires isolated local audit configuration")
    root.mkdir(parents=True, exist_ok=True)
    from ai_app import api
    exclusive = os.getenv("V8_EXCLUSIVE") == "1"
    if exclusive:
        import psutil
        def idle():
            for proc in psutil.process_iter(["name"]):
                try:
                    if proc.name() == "llama-server.exe" and proc.ppid() != os.getpid():
                        return False
                    if proc.name() in ("python.exe", "pythonw.exe"):
                        cmd = " ".join(proc.cmdline()).lower()
                        if "eval_v70" in cmd and "runner" in cmd and proc.status() != psutil.STATUS_STOPPED:
                            return False
                except psutil.NoSuchProcess:
                    continue
            return True
        if not idle() or os.getenv("V8_BORROW"):
            raise RuntimeError("GPU unavailable")
        api.CONFIG.bin_root = Path(r"E:\ThinkFrame-AI\Binaries")
    if exclusive or os.getenv("V8_BORROW"):
        suggest = api.title_queue._suggest
        def observed(*args):
            result = suggest(*args)
            print("Title suggestion", ascii(result), flush=True)
            return result
        api.title_queue._suggest = observed
    elif api.CONFIG.llama_server_exe() is not None:
        raise RuntimeError("Concurrent inference disabled during the audit")
    if os.getenv("V8_BORROW"):
        idle = attach_idle(api)
    api.db.init_schema()
    if os.getenv("V8_TITLES") != "interrupted":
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
            if os.getenv("V8_MEMORY"):
                click("account-menu-btn")
                click("acct-personalization")
                page.locator("#memory-add").wait_for()
                page.wait_for_timeout(600)
                for value in ["Prefer metric units for river depths","Prefer concise summaries of articles"]:
                    page.once("dialog",lambda d:d.accept(value))
                    click("memory-add")
                    page.get_by_text(value,exact=True).wait_for()
                shot("memory-list-"+os.environ["V8_MEMORY"])
                print("scope",ascii(page.inner_text("#memory-scope")),flush=True)
                print("search",page.locator("#memory-filter").count(),flush=True)
                if page.locator("#memory-filter").count():
                    page.fill("#memory-filter","river")
                    assert page.locator("#memory-list .memory-item:visible").count()==1
                    shot("memory-filter")
                    page.select_option("#memory-scope",value="a")
                    page.get_by_text("River samples use metric units",exact=True).wait_for()
                    assert "concise summaries" not in page.inner_text("#memory-list")
                    page.once("dialog",lambda d:d.accept("River samples use centimetres"))
                    page.locator("#memory-list button").first.click()
                    page.get_by_text("River samples use centimetres",exact=True).wait_for()
                    page.select_option("#memory-scope",value="b")
                    page.get_by_text("No memories saved here.",exact=True).wait_for()
                    shot("memory-isolated")
                click("settings-back-btn")
                click("new-chat")
                page.fill("#message","What is 179 + 625?")
                click("send")
                page.get_by_text("804",exact=True).wait_for()
                page.reload(wait_until="load")
                page.wait_for_timeout(1700)
                shot("postgres-reload")
                assert page.inner_text("#conv-title")=="Simple Addition"
                print("PASS PostgreSQL chat title and response",flush=True)
                browser.close()
                return
            if exclusive or os.getenv("V8_BORROW"):
                for i, question in enumerate([
                    "Explain why a steel spoon feels colder than a wooden spoon in the same room. Use two short sentences.",
                    "Now explain that to a seven-year-old in one sentence.",
                    "Draft a short email asking a museum curator for permission to photograph an exhibit for class.",
                    "Write a Python function that groups a list of words by their first letter. Skip empty strings.",
                    "In one sentence, why does bread dough rise?",
                ]):
                    if not idle():
                        break
                    if i!=1:
                        click("new-chat")
                    click("model-pill")
                    slider = page.locator("#ms-slider")
                    slider.press("Home")
                    for _ in range(((0, 0, 2, 3, 4) if exclusive else (2, 2, 3, 4, 4))[i]):
                        slider.press("ArrowRight")
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(350)
                    page.fill("#message",question)
                    start=time.monotonic()
                    if not idle():
                        break
                    click("send")
                    shot(f"live-{i}-start")
                    page.wait_for_function("document.querySelector('#message') && !document.querySelector('#message').disabled && !document.querySelector('#stop:not([hidden])')",timeout=90000)
                    page.wait_for_timeout(1700)
                    shot(f"live-{i}-done")
                    print(i,round(time.monotonic()-start,1),ascii(page.locator("main").inner_text()[-950:]),flush=True)
                browser.close()
                return
            if os.getenv("V8_SHORTCUTS"):
                phase = os.environ["V8_SHORTCUTS"]
                click("new-chat")
                page.fill("#message", "Unsaved planning notes")
                page.keyboard.press("Control+k")
                query = page.locator("#search-modal-input")
                query.fill("thermal")
                page.keyboard.press("Control+k")
                page.wait_for_timeout(800)
                shot("search-key-"+phase)
                print("Search text", repr(query.input_value()), flush=True)
                if phase == "after":
                    assert query.input_value() == "thermal"
                page.keyboard.press("Escape")
                assert not query.is_visible()
                if phase == "after":
                    page.keyboard.press("Alt+n")
                    assert page.input_value("#message") == "Unsaved planning notes"
                    assert page.locator("#message:focus").count() == 1
                browser.close()
                return
            if os.getenv("V8_CALC"):
                phase = os.environ["V8_CALC"]
                click("new-chat")
                page.fill("#message", "Show me an interactive compound interest calculator.")
                click("send")
                page.wait_for_timeout(3200)
                shot("calculator-"+phase)
                print(ascii(page.locator("main").inner_text()[-450:]), flush=True)
                if phase == "after":
                    fields = page.locator(".tf-calc-grid input")
                    for i, number in enumerate(["1500","10","0","1"]):
                        fields.nth(i).fill(number)
                    output = page.locator(".tf-calc-outputs")
                    assert "1500.00" in output.inner_text()
                    fields.nth(2).fill("2")
                    assert "1815.00" in output.inner_text()
                    fields.nth(3).fill("0")
                    assert "valid" in output.inner_text()
                    fields.nth(3).fill("1")
                    shot("calculator-edited")
                    page.reload()
                    fields.first.wait_for()
                browser.close()
                return
            if os.getenv("V8_FAILURE"):
                click("new-chat")
                page.fill("#message", "Explain heat transfer in cold weather.")
                click("send")
                page.locator(".response-failure").wait_for(timeout=45000)
                shot("single-failure")
                text = page.locator("main").inner_text()
                print(ascii(text[-450:]), flush=True)
                assert "Local resources are unavailable" not in text
                assert text.count("Retry response") == 1
                browser.close()
                return
            if os.getenv("V8_MOBILE"):
                click("new-chat")
                page.set_viewport_size({"width":360,"height":720})
                shot("temporary-"+os.environ["V8_MOBILE"])
                print("temporary control visible",page.is_visible("#temp-chat-btn"),flush=True)
                if page.is_visible("#temp-chat-btn"):
                    click("temp-chat-btn")
                    page.locator("#temp-chat-badge").wait_for()
                    page.fill("#message","What is 35 + 28?")
                    click("send")
                    page.wait_for_timeout(1700)
                    shot("temporary-response")
                    page.get_by_text("63",exact=True).wait_for()
                    print(ascii(page.locator("main").inner_text()[-350:]),flush=True)
                    click("temp-chat-btn")
                    assert not page.is_visible("#temp-chat-badge")
                browser.close()
                return
            if os.getenv("V8_CHART"):
                click("new-chat")
                page.fill("#message","Create a bar chart from this CSV:\\nTeam,Net change\\nNorth,12\\nSouth,-9\\nCentral,6".replace("\\n",chr(10)))
                click("send")
                page.wait_for_timeout(2400)
                shot("chart-"+os.environ["V8_CHART"])
                print(ascii(page.locator("main").inner_text()[-550:]),flush=True)
                if os.environ["V8_CHART"]=="after":
                    chart = page.locator(".tf-chart-svg")
                    chart.wait_for()
                    assert chart.locator("rect").count()==3
                    bars = chart.locator("rect")
                    zero = float(chart.locator("line").get_attribute("y1"))
                    assert float(bars.nth(0).get_attribute("y")) < zero
                    assert abs(float(bars.nth(1).get_attribute("y")) - zero) < 0.01
                    page.get_by_text("View data",exact=True).click()
                    page.get_by_text("South: -9",exact=True).last.wait_for()
                    shot("chart-data")
                    page.reload(wait_until="load")
                    page.wait_for_timeout(1800)
                    shot("chart-reload")
                    print("reloaded",chart.count(),flush=True)
                browser.close()
                return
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
                if os.getenv("V8_TITLES")=="interrupted":
                    click("new-chat")
                    page.fill("#message","What is 663 + 294?")
                    click("send")
                    page.get_by_text("957",exact=True).wait_for()
                    shot("pending-title")
                elif os.getenv("V8_TITLES")=="reconcile":
                    page.keyboard.press("Control+k")
                    page.fill("#search-modal-input","663")
                    page.wait_for_timeout(800)
                    page.keyboard.press("Enter")
                    page.wait_for_timeout(700)
                    shot("reconciled-title")
                    assert page.inner_text("#conv-title")=="Simple Addition"
                    assert page.get_by_text("957",exact=True).count()==1
                    print("Restored title, one saved answer",flush=True)
                elif os.getenv("V8_TITLES")=="languages":
                    for label,question,result in [
                        ("tamil","91 + 53 \u0b8e\u0bb5\u0bcd\u0bb5\u0bb3\u0bb5\u0bc1?","144"),
                        ("tanglish","125 - 39 evlo?","86"),
                        ("english","What is 16 times 72?","1,152")]:
                        click("new-chat")
                        submit(question,label)
                        assert result.replace(",","") in page.locator("main").inner_text().replace(",","")
                elif os.getenv("V8_TITLES")=="modes":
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
        if exclusive:
            api.engine.stop()


if __name__ == "__main__":
    main()

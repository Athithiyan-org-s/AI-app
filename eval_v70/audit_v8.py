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
            or Path(os.environ["THINKFRAME_HF_DIR"]).resolve() != root.parent / "empty"):
        raise RuntimeError("Requires isolated local audit configuration")
    root.mkdir(parents=True, exist_ok=True)
    from ai_app import api
    assert not api.hf_manager.language_models()
    api.db.init_schema()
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
            browser = driver.chromium.launch()
            page = browser.new_page(viewport={"width":1200,"height":760})
            page.set_default_timeout(2500)
            origin = "http://127.0.0.1:18048/"
            page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin) else r.abort())
            page.on("pageerror",lambda e:print("ERROR",e))
            page.goto(origin,wait_until="networkidle")
            page.screenshot(path=root/"desktop.png")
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
            page.keyboard.press("Escape")
            page.set_viewport_size({"width":360,"height":700})
            page.wait_for_timeout(500)
            page.screenshot(path=root/"mobile.png")

            browser.close()
    finally:
        server.should_exit = True
        thread.join(3)


if __name__ == "__main__":
    main()

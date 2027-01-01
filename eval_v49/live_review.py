"""Owner-observable evaluation. Accept only individual operator-selected UI turns."""
import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from controller import begin_temporary_chat, load_spec, set_effort

folder = Path(__file__).parent / ".live"
folder.mkdir(exist_ok=True)
command = folder / "next.json"


def record(data):
    with (folder / "observations.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps(data,ensure_ascii=False), file=f, flush=True)


def run():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False, args=["--start-maximized"])
        page = browser.new_context(no_viewport=True).new_page()
        page.set_default_timeout(12000)
        origin = load_spec()["app_url"]
        page.goto(origin)
        page.bring_to_front()
        stop = page.locator("#stop")
        answers = page.locator(".message.assistant")
        box = page.locator("#message")
        temporary = page.locator("#temp-chat-btn")
        record({"ready":True})
        while browser.is_connected():
            if not command.exists():
                page.wait_for_timeout(300)
                continue
            job = json.loads(command.read_text(encoding="utf-8-sig"))
            command.unlink()
            if job.get("close") and not stop.is_visible():
                break
            try:
                if stop.is_visible():
                    raise RuntimeError("A response is active")
                if job.get("new"):
                    begin_temporary_chat(page)
                if temporary.get_attribute("aria-pressed")!="true":
                    raise RuntimeError("Refusing non-isolated submission")
                if job.get("effort"):
                    set_effort(page,job["effort"])
                before = answers.count()
                box.fill(job["prompt"])
                t=time.monotonic()
                page.locator("#send").click()
                answers.nth(before).wait_for(state="attached")
                phases=[]
                first=None
                while time.monotonic()-t < 480:
                    page.wait_for_timeout(180)
                    msg=answers.nth(before)
                    # Read phase and text together. First-token rendering can detach the panel.
                    value,visible = msg.evaluate("""m=>[m.querySelector('.thinking-panel')?.dataset.state,
                        m.querySelector('.message-text')?.innerText.trim()]""")
                    if value and value not in phases:
                        phases.append(value)
                    if not first and visible:
                        first=round(time.monotonic()-t,2)
                    if not stop.is_visible() and (first or time.monotonic()-t>2):
                        break
                record(dict(id=job["id"],prompt=job["prompt"],new_chat=bool(job.get("new")),elapsed=round(time.monotonic()-t,2),first=first,
                            phases=phases,effort=page.locator("#model-pill").inner_text(),
                            notices=page.locator(".response-failure:visible,.msg-inline-error:visible,#toast:visible").all_inner_texts(),
                            text=msg.inner_text(),active=stop.is_visible(),code=msg.locator(".code-card").count(),
                            tables=msg.locator("table").count()))
            except Exception as exc:
                record({"id":job.get("id"),"error":str(exc)[:320],"url":page.url})
        browser.close()


if __name__=="__main__":
    run()

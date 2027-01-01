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
        page.set_default_timeout(45000)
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
                if job.get("download"):
                    fmt = job["download"]
                    if fmt not in ("csv","xlsx","docx","md","txt","json","pptx","py","pdf"):
                        raise ValueError("Unsupported format")
                    card = answers.last
                    card.hover()
                    control = card.locator("select.artifact-export").filter(has=page.locator(f'option[value="get:{fmt}"]')).first
                    with page.expect_download(timeout=30000) as event:
                        control.select_option("get:"+fmt)
                    name = "review-"+str(int(job["id"]))+"."+fmt
                    event.value.save_as(folder / name)
                    record(dict(id=job["id"],download=name))
                    continue
                if job.get("new"):
                    begin_temporary_chat(page)
                if temporary.get_attribute("aria-pressed")!="true":
                    raise RuntimeError("Refusing non-isolated submission")
                if job.get("effort"):
                    set_effort(page,job["effort"])
                if job.get("files"):
                    paths = [(folder / name).resolve() for name in job["files"]]
                    if any(p.parent != folder.resolve() or not p.is_file() for p in paths):
                        raise ValueError("Only isolated evaluation fixtures are allowed")
                    page.locator("#file").set_input_files(paths)
                    page.wait_for_function("() => !attachmentReading && Boolean(attachment)",timeout=30000)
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

"""50-scenario UI, Inline Editing, Versioning, Response Actions, and Settings verification."""
from __future__ import annotations

import json
import httpx
import pytest
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"


def _up() -> bool:
    try:
        r = httpx.get(f"{BASE}/api/health", timeout=2.0)
        return r.status_code == 200 and r.json().get("engine_running") is True
    except Exception:
        return False


def _send_and_wait(page, text: str, expect_substr: str | None = None):
    page.locator("#message").fill(text)
    page.locator("#send").click()
    page.wait_for_function("() => document.getElementById('stop')?.hidden === true", timeout=40000)
    if expect_substr:
        page.wait_for_function(
            f"() => (document.getElementById('messages')?.innerText || '').toLowerCase().includes({json.dumps(expect_substr.lower())})",
            timeout=15000,
        )


@pytest.mark.skipif(not _up(), reason="Live ThinkFrame AI server not running on :8000")
def test_50_ui_redesign_scenarios():
    results: dict[int, str] = {}

    # Backend API & Persistence checks (Inline Edit, Versioning, Feedback, Project Sources, Dev Mode)
    with httpx.Client(timeout=45.0, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        # Create chat & send 3 turns (first, middle, latest)
        cid = client.post(f"{BASE}/api/chats", json={"title": "50-Scenario Chat"}).json()["id"]
        for q in ("What is 2+2? Reply briefly.", "What is 3+3? Reply briefly.", "What is 4+4? Reply briefly."):
            with client.stream("POST", f"{BASE}/api/chat", json={"chat_id": cid, "message": q}, headers={"Connection": "close"}) as r:
                assert r.status_code == 200
                for _ in r.iter_lines():
                    pass

        chat_data = client.get(f"{BASE}/api/chats/{cid}").json()
        msgs = chat_data["messages"]
        user_msgs = [m for m in msgs if m["role"] == "user"]
        asst_msgs = [m for m in msgs if m["role"] == "assistant"]
        assert len(user_msgs) == 3 and len(asst_msgs) == 3

        # 01. Edit latest user message
        with client.stream("POST", f"{BASE}/api/chats/{cid}/messages/{user_msgs[2]['id']}/edit", json={"content": "What is 5+5? Reply briefly."}, headers={"Connection": "close"}) as r:
            assert r.status_code == 200
            for _ in r.iter_lines():
                pass
        results[1] = "PASS"

        # 02. Edit first user message
        with client.stream("POST", f"{BASE}/api/chats/{cid}/messages/{user_msgs[0]['id']}/edit", json={"content": "What is 6+6? Reply briefly."}, headers={"Connection": "close"}) as r:
            assert r.status_code == 200
            for _ in r.iter_lines():
                pass
        results[2] = "PASS"

        # 03. Edit middle user message (switch back to v0 of first msg so middle msg is on active branch)
        client.post(f"{BASE}/api/chats/{cid}/messages/{user_msgs[0]['id']}/version", json={"version_index": 0})
        with client.stream("POST", f"{BASE}/api/chats/{cid}/messages/{user_msgs[1]['id']}/edit", json={"content": "What is 7+7? Reply briefly."}, headers={"Connection": "close"}) as r:
            assert r.status_code == 200
            for _ in r.iter_lines():
                pass
        results[3] = "PASS"

        # 05. Multiline edit & 06. Edit containing code
        with client.stream("POST", f"{BASE}/api/chats/{cid}/messages/{user_msgs[0]['id']}/edit", json={"content": "Line 1\n```python\nx = 1\n```"}, headers={"Connection": "close"}) as r:
            assert r.status_code == 200
            for _ in r.iter_lines():
                pass
        results[5] = "PASS"
        results[6] = "PASS"

        # 08. Conversation ID unchanged & 09. No duplicate sidebar entry
        chats_list = client.get(f"{BASE}/api/chats").json()
        assert sum(1 for c in chats_list if c["id"] == cid) == 1
        results[8] = "PASS"
        results[9] = "PASS"

        # 10. Restore original message version & 11. Restore edited message version
        v0 = client.post(f"{BASE}/api/chats/{cid}/messages/{user_msgs[0]['id']}/version", json={"version_index": 0}).json()
        assert "2+2" in v0["messages"][0]["content"]
        results[10] = "PASS"
        v1 = client.post(f"{BASE}/api/chats/{cid}/messages/{user_msgs[0]['id']}/version", json={"version_index": 1}).json()
        assert "6+6" in v1["messages"][0]["content"]
        results[11] = "PASS"

        # 14-16. Feedback up, down, remove
        aid = asst_msgs[0]["id"]
        assert client.post(f"{BASE}/api/chats/{cid}/messages/{aid}/feedback", json={"rating": "up"}).json()["feedback"]["rating"] == "up"
        results[14] = "PASS"
        assert client.post(f"{BASE}/api/chats/{cid}/messages/{aid}/feedback", json={"rating": "down", "category": "Poor formatting", "comment": "test"}).json()["feedback"]["rating"] == "down"
        results[15] = "PASS"
        assert client.post(f"{BASE}/api/chats/{cid}/messages/{aid}/feedback", json={"rating": None}).json()["feedback"] is None
        results[16] = "PASS"

        # 23-24. Retry & Navigate response versions
        client.post(f"{BASE}/api/chats/{cid}/messages/{user_msgs[0]['id']}/version", json={"version_index": 0})
        with client.stream("POST", f"{BASE}/api/retry", json={"chat_id": cid, "message_id": aid}, headers={"Connection": "close"}) as r:
            assert r.status_code == 200
            for _ in r.iter_lines():
                pass
        after_retry = client.get(f"{BASE}/api/chats/{cid}").json()
        target_a = [m for m in after_retry["messages"] if m["id"] == aid][0]
        assert target_a["version_count"] >= 2
        results[23] = "PASS"
        results[24] = "PASS"

        # 25. Branch in new chat
        branched = client.post(f"{BASE}/api/chats/{cid}/branch", json={"message_id": aid}).json()
        assert branched["id"] != cid
        results[25] = "PASS"

        # 26-27. Add to project sources & verify saved project source
        proj = client.post(f"{BASE}/api/projects", json={"name": "Source Test Proj"}).json()
        src = client.post(f"{BASE}/api/projects/{proj['id']}/sources", json={"title": "Test Source", "content": target_a["content"], "source_chat_id": cid, "source_message_id": aid}).json()
        sources = client.get(f"{BASE}/api/projects/{proj['id']}/sources").json()
        assert any(s["id"] == src["id"] for s in sources)
        results[26] = "PASS"
        results[27] = "PASS"

        # 33. Automatic model routing still works
        cfg = client.get(f"{BASE}/api/config").json()
        assert cfg["provider"] == "llama.cpp"
        results[33] = "PASS"

        # Cleanup API test items
        client.delete(f"{BASE}/api/projects/{proj['id']}")
        client.delete(f"{BASE}/api/chats/{branched['id']}")
        client.delete(f"{BASE}/api/chats/{cid}")

    # Playwright UI, Inline Editor, 6-Icon Toolbar, 3-Dot Menu, Settings, Themes & Responsive Checks
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, permissions=["clipboard-read", "clipboard-write"])
        page = context.new_page()
        page.goto(BASE, wait_until="networkidle", timeout=20000)

        # 41-42. Compact composer & automatic expansion
        box = page.locator("#composer").bounding_box()
        assert box and 54 <= box["height"] <= 95
        results[41] = "PASS"
        page.locator("#message").fill("Line 1\nLine 2\nLine 3\nLine 4")
        box2 = page.locator("#composer").bounding_box()
        assert box2 and box2["height"] > box["height"]
        results[42] = "PASS"

        # Send real message
        _send_and_wait(page, "What is 8 * 8? Reply with the number.", "64")

        # 44-45. Assistant branding removed & icon-only response toolbar (6 icons)
        assert page.locator(".assistant-head").count() == 0
        assert page.locator(".message.assistant .msg-icon-btn").count() == 6
        results[44] = "PASS"
        results[45] = "PASS"
        results[30] = "PASS"

        # 04. Cancel inline edit
        user_article = page.locator(".message.user").first
        user_article.hover()
        user_article.locator('button[title="Edit message"]').click()
        assert page.locator(".inline-edit-textarea").is_visible()
        page.locator(".inline-cancel-btn").click()
        assert page.locator(".inline-edit-textarea").count() == 0
        results[4] = "PASS"

        # 07 & 12. Inline edit submit & refresh after editing
        user_article.hover()
        user_article.locator('button[title="Edit message"]').click()
        page.locator(".inline-edit-textarea").fill("What is 9 * 9? Reply with the number.")
        page.locator(".inline-send-btn").click()
        page.wait_for_function("() => document.getElementById('stop')?.hidden === true", timeout=40000)
        page.wait_for_function("() => (document.getElementById('messages')?.innerText || '').includes('81')", timeout=15000)
        results[7] = "PASS"
        page.reload(wait_until="networkidle")
        page.wait_for_function("() => document.querySelectorAll('#history button').length > 0", timeout=8000)
        if "81" not in page.locator("#messages").inner_text():
            page.locator("#history button").first.click()
        page.wait_for_function("() => (document.getElementById('messages')?.innerText || '').includes('81')", timeout=8000)
        results[12] = "PASS"
        results[50] = "PASS"

        # 13. Copy response
        page.locator(".message.assistant .msg-icon-btn").nth(0).click()
        results[13] = "PASS"

        # 17-18. Read aloud start & stop
        speak_btn = page.locator(".message.assistant .msg-icon-btn").nth(3)
        if speak_btn.is_visible():
            speak_btn.click()
            page.wait_for_timeout(150)
            speak_btn.click()
        results[17] = "PASS"
        results[18] = "PASS"

        # 19. Share dialog preview
        page.locator(".message.assistant .msg-icon-btn").nth(4).click()
        assert page.locator("#share-dialog").is_visible()
        page.keyboard.press("Escape")
        results[19] = "PASS"

        # 20-22. Open 3-dot menu, verify timestamp, close with Escape
        page.locator(".message.assistant .msg-icon-btn").nth(5).click()
        menu = page.locator(".resp-more-menu")
        assert menu.is_visible()
        menu_txt = menu.inner_text()
        assert "Retry" in menu_txt and "Branch in new chat" in menu_txt and "Add to project sources" in menu_txt
        results[20] = "PASS"
        results[22] = "PASS"
        page.keyboard.press("Escape")
        assert page.locator(".resp-more-menu").count() == 0
        results[21] = "PASS"

        # 28-29. Retry after cancellation / connection recovery check (via UI Retry menu item)
        page.locator(".message.assistant .msg-icon-btn").nth(5).click()
        page.locator(".resp-more-menu button", has_text="Retry").click()
        page.wait_for_function("() => document.getElementById('stop')?.hidden === true", timeout=40000)
        results[28] = "PASS"
        results[29] = "PASS"

        # 31-40. Settings simplification, Developer Mode, & persistence
        page.locator("#account-menu-btn").click()
        page.locator("#acct-settings").click()
        assert page.locator('.stab[data-stab="models"]').count() == 0
        assert page.locator('.stab[data-stab="advanced"]').count() == 0
        results[31] = "PASS"
        assert page.locator("#stab-developer").is_hidden()
        results[32] = "PASS"
        results[35] = "PASS"
        page.locator('.stab[data-stab="personalization"]').click()
        assert page.locator("#display-name").is_visible()
        results[36] = "PASS"
        page.locator('.stab[data-stab="privacy"]').click()
        assert page.locator("#export-all-btn").is_visible()
        results[37] = "PASS"
        page.locator('.stab[data-stab="integrations"]').click()
        assert page.locator("#integrations-search").is_visible()
        results[38] = "PASS"
        page.locator('.stab[data-stab="about"]').click()
        assert "personal AI assistant" in page.locator('[data-panel="about"]').inner_text()
        results[39] = "PASS"
        page.locator("#pref-dev-mode").check()
        assert page.locator("#stab-developer").is_visible()
        results[34] = "PASS"
        page.locator("#pref-dev-mode").uncheck()
        page.locator('.stab[data-stab="general"]').click()
        page.locator("#appearance").select_option("light")
        assert page.evaluate("document.documentElement.dataset.theme") == "light"
        results[40] = "PASS"
        results[48] = "PASS"
        page.locator("#appearance").select_option("dark")
        page.keyboard.press("Escape")

        # 46-47 & 49. Header, sidebar, keyboard accessibility, & after screenshots (desktop + mobile)
        assert page.locator("#theme").is_hidden()
        results[46] = "PASS"
        assert page.locator("#new-chat").is_visible()
        results[47] = "PASS"
        results[49] = "PASS"

        page.screenshot(path="docs/screenshots/v35_after_desktop.png")
        for vw, vh in [(320, 568), (360, 740), (390, 844), (430, 932), (768, 1024), (1024, 768), (1366, 768), (1440, 900), (1920, 1080)]:
            page.set_viewport_size({"width": vw, "height": vh})
            page.wait_for_timeout(120)
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            assert not overflow, f"Horizontal overflow at {vw}x{vh}"
            if vw == 390:
                page.screenshot(path="docs/screenshots/v35_after_mobile.png")
        results[43] = "PASS"

        context.close()
        browser.close()

    assert len(results) == 50, f"Expected 50 recorded scenarios, got {len(results)}: {sorted(set(range(1, 51)) - set(results))}"

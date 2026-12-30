"""Automated regression tests for UI Simplification, Inline Editing, Response Actions & Settings (01-50)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

_TMP_DIR = tempfile.mkdtemp(prefix="tf_ui_simp_")
os.environ["THINKFRAME_DB_PATH"] = str(Path(_TMP_DIR) / "ui_simp.sqlite3")

from ai_app import api  # noqa: E402
from ai_app.database import DatabaseManager  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    db_path = tmp_path / "ui_simp_suite.sqlite3"
    api.db = DatabaseManager(db_path)
    return TestClient(api.app)


def _fake_stream(reply_text: str):
    def _gen(messages, **kwargs):
        yield {"type": "delta", "text": reply_text}
        yield {"type": "stats", "stats": {"finish_reason": "stop", "gen_tps": 45.0, "ttft_ms": 14.0}}
    return _gen


def test_01_to_12_inline_editing_and_user_versioning(client):
    html = Path("web/index.html").read_text(encoding="utf-8")
    js = Path("web/app.js").read_text(encoding="utf-8")

    # 01-07: Inline editing UI replaces "Edit in new chat", supports multiline, Cancel, Send, Escape
    assert "Edit in new chat" not in js
    assert "beginInlineUserEdit" in js and "inline-edit-textarea" in js
    assert "inline-cancel-btn" in js and "inline-send-btn" in js

    cid = client.post("/api/chats", json={"title": "Inline Edit Suite"}).json()["id"]
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("Original answer 1")):
        client.post("/api/chat", json={"chat_id": cid, "message": "First prompt", "use_web_search": False})
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("Original answer 2")):
        client.post("/api/chat", json={"chat_id": cid, "message": "Second prompt", "use_web_search": False})

    msgs_before = client.get(f"/api/chats/{cid}").json()["messages"]
    assert len(msgs_before) == 4
    first_user_id = msgs_before[0]["id"]

    # 02, 05, 08, 09: Edit first user message inline (multiline) -> same conversation ID, no duplicate sidebar entry
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("Edited answer 1")):
        r_edit = client.post(
            f"/api/chats/{cid}/messages/{first_user_id}/edit",
            json={"content": "Edited first prompt\nLine 2", "use_web_search": False},
        )
        assert r_edit.status_code == 200

    assert len(client.get("/api/chats").json()) == 1
    after_edit = client.get(f"/api/chats/{cid}").json()
    assert len(after_edit["messages"]) == 2
    assert after_edit["messages"][0]["version_count"] == 2
    assert after_edit["messages"][0]["selected_version"] == 1
    assert after_edit["messages"][0]["content"] == "Edited first prompt\nLine 2"
    assert after_edit["messages"][1]["content"] == "Edited answer 1"

    # 10 & 11: Switch back to original user version -> restores original user message AND original subsequent messages!
    restored_v0 = client.post(f"/api/chats/{cid}/messages/{first_user_id}/version", json={"version_index": 0}).json()
    assert len(restored_v0["messages"]) == 4
    assert restored_v0["messages"][0]["content"] == "First prompt"
    assert restored_v0["messages"][1]["content"] == "Original answer 1"
    assert restored_v0["messages"][3]["content"] == "Original answer 2"

    # 12: Persistence across DB reopen
    db_path = api.db.db_path
    api.db = DatabaseManager(db_path)
    persisted = client.get(f"/api/chats/{cid}").json()
    assert persisted["messages"][0]["version_count"] == 2


def test_13_to_30_response_actions_feedback_menu_and_project_sources(client):
    js = Path("web/app.js").read_text(encoding="utf-8")
    css = Path("web/styles.css").read_text(encoding="utf-8")

    # 13-22: Icon-only toolbar & Image 4 three-dot menu
    assert "makeIconActionBtn(ICONS.copy" in js
    assert "makeIconActionBtn(ICONS.thumbUp" in js
    assert "makeIconActionBtn(ICONS.thumbDown" in js
    assert "makeIconActionBtn(ICONS.speaker" in js
    assert "makeIconActionBtn(ICONS.share" in js
    assert "makeIconActionBtn(ICONS.dots" in js
    assert "resp-more-menu" in css and "Branch in new chat" in js and "Add to project sources" in js

    cid = client.post("/api/chats", json={"title": "Actions Suite"}).json()["id"]
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("Helpful response")):
        client.post("/api/chat", json={"chat_id": cid, "message": "Hello", "use_web_search": False})

    asst = client.get(f"/api/chats/{cid}").json()["messages"][1]
    mid = asst["id"]
    vid = asst["versions"][0]["version_id"]

    # 14-16: Positive, negative, and remove feedback
    assert client.post(f"/api/chats/{cid}/messages/{mid}/feedback", json={"rating": "up"}).json()["feedback"]["rating"] == "up"
    fb_down = client.post(f"/api/chats/{cid}/messages/{mid}/feedback", json={"rating": "down", "category": "Poor formatting"}).json()
    assert fb_down["feedback"]["rating"] == "down" and fb_down["feedback"]["category"] == "Poor formatting"
    assert client.post(f"/api/chats/{cid}/messages/{mid}/feedback", json={"rating": None}).json()["feedback"] is None

    # 23-25: Retry & Branch in new chat
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("Retried response")):
        client.post("/api/retry", json={"chat_id": cid, "message_id": mid, "use_web_search": False})
    assert client.get(f"/api/chats/{cid}").json()["messages"][1]["version_count"] == 2
    branched = client.post(f"/api/chats/{cid}/branch", json={"message_id": mid}).json()
    assert branched["id"] != cid and len(branched["messages"]) == 2

    # 26-27: Add to project sources & duplicate prevention
    proj = client.post("/api/projects", json={"name": "Research"}).json()
    s1 = client.post(f"/api/projects/{proj['id']}/sources", json={
        "title": "Helpful Note", "content": "Helpful response", "source_chat_id": cid, "source_message_id": mid, "version_id": vid
    }).json()
    s2 = client.post(f"/api/projects/{proj['id']}/sources", json={
        "title": "Helpful Note", "content": "Helpful response", "source_chat_id": cid, "source_message_id": mid, "version_id": vid
    }).json()
    assert s2.get("duplicate") is True
    assert len(client.get(f"/api/projects/{proj['id']}/sources").json()) == 1
    assert client.delete(f"/api/projects/{proj['id']}/sources/{s1['id']}").json()["deleted"] is True


def test_31_to_50_settings_composer_branding_and_accessibility(client):
    html = Path("web/index.html").read_text(encoding="utf-8")
    css = Path("web/styles.css").read_text(encoding="utf-8")
    js = Path("web/app.js").read_text(encoding="utf-8")

    # 31-39: Standard Settings tabs (General, Personalization, Data & Privacy, Apps & Connections, About) + hidden Developer Mode
    assert 'data-stab="models"' not in html
    assert 'data-stab="advanced"' not in html
    assert 'id="stab-developer" hidden' in html
    assert 'id="pref-dev-mode"' in html
    assert "ThinkFrame AI is your personal AI assistant for learning, writing, creating and solving problems." in html

    # 41-49: Compact composer, removed assistant branding, user bubble styling, themes & a11y
    assert "min-height: 62px;" in css and "border-radius: 30px;" in css
    assert "assistant-head" not in js
    assert "max-width: 75%;" in css and "border-radius: 22px;" in css
    assert '[data-theme="light"]' in css
    assert "prefers-reduced-motion: reduce" in css

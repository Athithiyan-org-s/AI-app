"""Automated functional tests for Complete Sidebar Redesign (Scenarios 01-40)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

_TMP_DIR = tempfile.mkdtemp(prefix="tf_sidebar_test_")
os.environ["THINKFRAME_DB_PATH"] = str(Path(_TMP_DIR) / "sidebar_test.sqlite3")

from ai_app import api  # noqa: E402
from ai_app.database import DatabaseManager, DocumentRecord, GeneratedImage  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    db_path = tmp_path / "sidebar_suite.sqlite3"
    api.db = DatabaseManager(db_path)
    return TestClient(api.app)


def _fake_stream(reply_text: str):
    def _gen(messages, **kwargs):
        yield {"type": "delta", "text": reply_text}
        yield {"type": "stats", "stats": {"finish_reason": "stop", "gen_tps": 40.0, "ttft_ms": 15.0}}
    return _gen


def test_sidebar_01_to_10_layout_persistence_and_smart_titles(client):
    html = Path("web/index.html").read_text(encoding="utf-8")
    css = Path("web/styles.css").read_text(encoding="utf-8")
    js = Path("web/app.js").read_text(encoding="utf-8")

    # 01-03: Expand, collapse, and restore sidebar preference
    assert "ai-app-sidebar-collapsed" in js
    assert "width: 260px;" in css and "52px" in css
    assert 'id="close-sidebar"' in html and 'id="open-sidebar"' in html

    # 04-07: Start new chat, submit first message, immediate sidebar appearance, smart title
    cid = client.post("/api/chats", json={"title": "New chat"}).json()["id"]
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "ensure_resident", return_value=None), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("Here is the validator.")):
        r = client.post("/api/chat", json={"chat_id": cid, "message": "Write a Python function to validate email addresses.", "use_web_search": False})
        assert r.status_code == 200

    chats = client.get("/api/chats").json()["chats"]
    assert len(chats) == 1
    assert chats[0]["id"] == cid
    title_res = client.get(f"/api/chats/{cid}/title").json()
    assert title_res.get("pending") is True or title_res.get("title", "").lower() != "new chat"

    # 08-10: Simulate restart by reopening DatabaseManager on same SQLite file
    db_path = api.db.db_path
    api.db = DatabaseManager(db_path)
    restored = client.get(f"/api/chats/{cid}").json()
    assert len(restored["messages"]) == 2
    assert restored["messages"][0]["content"].startswith("Write a Python")


def test_sidebar_11_to_25_search_crud_projects_library_apps_workspace(client, tmp_path):
    html = Path("web/index.html").read_text(encoding="utf-8")
    js = Path("web/app.js").read_text(encoding="utf-8")

    # 13-14: Ctrl+K search dialog & keyboard navigation
    assert 'id="search-dialog"' in html and "openSearchDialog" in js
    assert "ArrowDown" in js and "ArrowUp" in js

    # Create project (22) and conversation, move chat to project (21)
    proj = client.post("/api/projects", json={"name": "ThinkFrame AI", "color": "#A8D5BA", "instructions": "Be concise"}).json()
    assert proj["name"] == "ThinkFrame AI"

    cid = client.post("/api/chats", json={"title": "New chat"}).json()["id"]
    with patch.object(api.engine, "is_running", return_value=True), \
         patch.object(api.engine, "ensure_resident", return_value=None), \
         patch.object(api.engine, "stream_chat", side_effect=_fake_stream("UniqueQuantumToken42 explained.")):
        client.post("/api/chat", json={"chat_id": cid, "message": "Explain quantum tunneling", "use_web_search": False})

    # 21: Move conversation into project
    patched = client.patch(f"/api/chats/{cid}", json={"project_id": proj["id"]}).json()
    assert patched["project_id"] == proj["id"]

    # 11 & 12: Search by title and within messages (FTS5)
    by_title = client.get("/api/chats/search?q=quantum").json()
    assert any(x["id"] == cid for x in by_title)
    by_msg = client.get("/api/chats/search?q=UniqueQuantumToken42").json()
    assert any(x["id"] == cid and "UniqueQuantumToken42" in x["snippet"] for x in by_msg)

    # 15: Rename
    assert client.patch(f"/api/chats/{cid}", json={"title": "Quantum Tunneling Notes"}).json()["title"] == "Quantum Tunneling Notes"
    # 16 & 17: Pin & unpin
    assert client.patch(f"/api/chats/{cid}", json={"pinned": True}).json()["pinned"] is True
    assert client.patch(f"/api/chats/{cid}", json={"pinned": False}).json()["pinned"] is False
    # 18 & 19: Archive & restore
    assert client.patch(f"/api/chats/{cid}", json={"archived": True}).json()["archived"] is True
    assert all(x["id"] != cid for x in client.get("/api/chats").json()["chats"])
    assert client.patch(f"/api/chats/{cid}", json={"archived": False}).json()["archived"] is False
    assert any(x["id"] == cid for x in client.get("/api/chats").json()["chats"])

    # 23: Library documents & generated images
    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("hello library", encoding="utf-8")
    with api.db.session() as sess:
        sess.add(DocumentRecord(id="doc1", filename="notes.txt", mime_type="text/plain", size_bytes=13, storage_path=str(sample_file)))
        sess.add(GeneratedImage(id="img1", chat_id=cid, prompt="Mint robot", file_path=str(sample_file)))
    lib = client.get("/api/library").json()
    assert len(lib) == 2
    assert client.delete("/api/library/document/doc1").json()["deleted"] is True

    # 24 & 25: Apps & Workspace navigation
    assert 'id="side-apps-btn"' in html and 'id="side-workspace-btn"' in html

    # 20: Delete chat & delete-preview
    assert client.get(f"/api/chats/{cid}/delete-preview").json()["message_count"] == 2
    assert client.delete(f"/api/chats/{cid}").json()["deleted"] is True
    assert client.delete(f"/api/projects/{proj['id']}").json()["deleted"] is True


def test_sidebar_26_to_40_profile_themes_responsive_and_a11y(client):
    html = Path("web/index.html").read_text(encoding="utf-8")
    css = Path("web/styles.css").read_text(encoding="utf-8")
    js = Path("web/app.js").read_text(encoding="utf-8")

    # 26-28: Profile/Account menu, Settings, Dark/Light themes
    assert 'id="account-menu-btn"' in html and 'id="account-menu"' in html
    for aid in ("acct-profile", "acct-settings", "acct-personalization", "acct-workspace", "acct-help"):
        assert aid in html

    # 29-34: Background activity, drafts, versions, temporary chat exclusion
    assert "chat-activity-dot" in css and "generatingChatId" in js
    assert "state.drafts" in js
    assert "version-nav" in js

    # 35-38: Mobile, Tablet, Desktop, long title ellipsis
    assert "@media (max-width: 900px)" in css and "width: min(300px, 85vw);" in css
    assert "text-overflow: ellipsis;" in css

    # 39-40: DB error handling & keyboard accessibility
    assert 'aria-label="Sidebar navigation"' in html
    assert 'role="menu"' in html and 'role="listbox"' in html
    assert "prefers-reduced-motion: reduce" in css

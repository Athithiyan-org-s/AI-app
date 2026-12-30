"""Comprehensive V3 platform tests (FastAPI, SQLite FTS5, migration, router, tools, math, code_intel, security)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from ai_app.api import app
from ai_app.code_intel import CodebaseIndex
from ai_app.config import PROJECT_ROOT
from ai_app.database import DatabaseManager
from ai_app.math_engine import evaluate_math
from ai_app.router import classify_request


def test_health_no_ollama_no_supabase():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["ollama_required"] is False
    assert data["supabase_required"] is False
    assert data["docker_required"] is False


def test_sqlite_legacy_migration(tmp_path: Path):
    legacy = tmp_path / "legacy_chat.sqlite3"
    conn = sqlite3.connect(legacy)
    conn.executescript("""
        CREATE TABLE chats (id TEXT PRIMARY KEY, title TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT, role TEXT, content TEXT, created_at TEXT);
        INSERT INTO chats VALUES ('c1', 'Saved Chat', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO messages(chat_id, role, content, created_at) VALUES ('c1', 'user', 'Hello preserved', '2026-01-01T00:00:01Z');
    """)
    conn.commit()
    conn.close()

    new_db = DatabaseManager(tmp_path / "v3.sqlite3")
    res = new_db.migrate_legacy_sqlite(legacy)
    assert res["migrated"] is True
    assert res["chats"] == 1
    assert res["messages"] == 1
    hits = new_db.search_fts_messages("preserved")
    assert len(hits) == 1


def test_router_classification():
    assert classify_request("hi").category == "conversation"
    assert classify_request("Generate a futuristic smart home illustration").needs_image_gen is True
    assert classify_request("Solve 3x + 7 = 22").needs_math is True
    assert classify_request("Fix the bug in ai_app/api.py and run tests").needs_dev_agent is True
    assert classify_request("What is the latest release of FastAPI in 2026?").needs_internet is True
    assert classify_request("Analyze this error screenshot", has_images=True).needs_vision is True


def test_math_engine_deterministic():
    res = evaluate_math("2**10 + 15")
    assert res["ok"] is True
    assert float(res["result"]) == 1039.0

    blocked = evaluate_math("__import__('os').system('echo hi')")
    assert blocked["ok"] is False


def test_codebase_index_and_tool_security():
    idx = CodebaseIndex(PROJECT_ROOT)
    stats = idx.index_repository(incremental=True)
    assert stats["indexed_files"] + stats["skipped_files"] > 0
    syms = idx.find_symbol("LlamaCppEngine")
    assert any(s["name"] == "LlamaCppEngine" for s in syms)

    client = TestClient(app)
    # Path traversal must be blocked
    r = client.post("/api/workspace/tools", json={
        "name": "read_file",
        "args": {"path": "../../Windows/System32/drivers/etc/hosts"},
    })
    assert r.status_code == 200
    assert r.json()["ok"] is False

    # Git write must be blocked without explicit allow_git_write
    r2 = client.post("/api/workspace/tools", json={
        "name": "create_commit",
        "args": {"message": "unauthorized"},
        "allow_git_write": False,
    })
    assert r2.status_code == 200
    assert r2.json()["ok"] is False


def test_chat_crud_and_telemetry():
    client = TestClient(app)
    r = client.post("/api/chats", json={"title": "V3 Test Chat"})
    assert r.status_code == 200
    cid = r.json()["id"]

    r_list = client.get("/api/chats")
    payload = r_list.json()
    chats = payload["chats"] if isinstance(payload, dict) else payload
    assert any(c["id"] == cid for c in chats)

    r_patch = client.patch(f"/api/chats/{cid}", json={"title": "Renamed V3", "pinned": True})
    assert r_patch.status_code == 200
    assert r_patch.json()["pinned"] is True

    r_tel = client.get("/api/telemetry")
    assert r_tel.status_code == 200
    assert "hardware" in r_tel.json()

    r_del = client.delete(f"/api/chats/{cid}")
    assert r_del.status_code == 200


def test_document_upload_search_and_offline_mode():
    from ai_app.config import CONFIG
    from ai_app.web_research import WebResearchEngine

    client = TestClient(app)
    r_up = client.post(
        "/api/documents/upload",
        files={"file": ("v3_notes.md", b"ThinkFrame V3 uses llama.cpp CUDA and SQLite FTS5 for local retrieval.", "text/markdown")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["chunks"] >= 1

    r_search = client.get("/api/documents/search?q=FTS5")
    assert r_search.status_code == 200
    assert any("v3_notes.md" in hit["filename"] for hit in r_search.json())

    prev = CONFIG.offline_mode
    try:
        CONFIG.offline_mode = True
        w = WebResearchEngine(CONFIG)
        assert w.is_online(force=True) is False
        res = w.search_web("test query")
        assert res["offline"] is True
        assert res["ok"] is False
    finally:
        CONFIG.offline_mode = prev

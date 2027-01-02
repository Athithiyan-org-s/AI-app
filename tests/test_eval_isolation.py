"""Regression tests for V8.4.1 evaluation conversation isolation."""
from __future__ import annotations

import os
from fastapi.testclient import TestClient


def test_evaluation_chat_isolation_and_title_prefix_safety():
    os.environ["THINKFRAME_TEST_MODE"] = "1"
    from ai_app.api import app, db
    from ai_app.database import Chat, GeneratedImage, utc_now

    client = TestClient(app)

    # 1. Explicit evaluation chat is excluded from personal list, search, and default get_chat
    ev = client.post("/api/chats", json={"title": "eval-999", "classification": "evaluation"})
    assert ev.status_code == 200
    ev_id = ev.json()["id"]
    assert ev.json()["classification"] == "evaluation"

    # 2. Personal chat whose title happens to start with "eval-" remains visible (no title-prefix heuristic)
    personal = client.post("/api/chats", json={"title": "eval-personal-notes"})
    assert personal.status_code == 200
    personal_id = personal.json()["id"]

    listed_ids = {c["id"] for c in client.get("/api/chats?limit=100").json()["chats"]}
    assert ev_id not in listed_ids
    assert personal_id in listed_ids

    search_ids = {c["id"] for c in client.get("/api/chats/search?q=eval-").json()}
    assert ev_id not in search_ids
    assert personal_id in search_ids

    assert client.get(f"/api/chats/{ev_id}").status_code == 404
    assert client.get(f"/api/chats/{ev_id}?include_internal=true").status_code == 200

    internal_ids = {
        c["id"]
        for c in client.get("/api/chats?include_internal=true&classification=evaluation&limit=100").json()["chats"]
    }
    assert ev_id in internal_ids
    assert personal_id not in internal_ids

    # 3. Generated images linked to evaluation chats are excluded from /api/images and /api/library
    with db.session() as sess:
        sess.add(GeneratedImage(id="img_eval_test_1", chat_id=ev_id, prompt="eval chart", file_path="", created_at=utc_now()))
        sess.add(GeneratedImage(id="img_user_test_1", chat_id=personal_id, prompt="user art", file_path="", created_at=utc_now()))

    img_ids = {x["id"] for x in client.get("/api/images").json()}
    assert "img_eval_test_1" not in img_ids
    assert "img_user_test_1" in img_ids

    lib_ids = {x["id"] for x in client.get("/api/library?kind=image").json()}
    assert "img_eval_test_1" not in lib_ids
    assert "img_user_test_1" in lib_ids

    # Cleanup test rows
    with db.session() as sess:
        for img_id in ("img_eval_test_1", "img_user_test_1"):
            row = sess.get(GeneratedImage, img_id)
            if row:
                sess.delete(row)
        for cid in (ev_id, personal_id):
            row = sess.get(Chat, cid)
            if row:
                sess.delete(row)

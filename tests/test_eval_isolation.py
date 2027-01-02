"""Regression tests for V8.4.1 evaluation conversation isolation."""
from __future__ import annotations

import os
from fastapi.testclient import TestClient


def test_evaluation_chat_isolation_and_title_prefix_safety(monkeypatch, tmp_path):
    monkeypatch.setenv("THINKFRAME_TEST_MODE", "1")
    from ai_app import api
    from ai_app.database import DatabaseManager
    db = DatabaseManager(tmp_path / "scope.sqlite", database_url="sqlite://")
    monkeypatch.setattr(api, "db", db)
    app = api.app
    from ai_app.database import Chat, GeneratedImage, utc_now

    client = TestClient(app)
    key = os.urandom(32).hex()
    monkeypatch.setenv("THINKFRAME_EVAL_TOKEN", key)
    evaluator = TestClient(app, headers={"X-ThinkFrame-Evaluation": key})

    # 1. Explicit evaluation chat is excluded from personal list, search, and default get_chat
    ev = evaluator.post("/api/chats", json={"title": "eval-999", "classification": "evaluation"})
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
    assert client.get(f"/api/chats/{ev_id}?include_internal=true").status_code == 403
    assert evaluator.get(f"/api/chats/{ev_id}?include_internal=true").status_code == 200
    assert client.patch(f"/api/chats/{ev_id}", json={"title": "changed"}).status_code == 404
    assert client.post("/api/chat", json={"chat_id": ev_id, "message": "hello",
                                         "include_internal": True}).status_code == 403
    assert evaluator.post("/api/chats", json={"classification": "benchmark",
                                              "project_id": "personal"}).status_code == 422

    internal_ids = {
        c["id"]
        for c in evaluator.get("/api/chats?include_internal=true&classification=evaluation&limit=100").json()["chats"]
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

    db.close()


def test_scope_requires_explicit_authorization(monkeypatch, tmp_path):
    from ai_app import api
    from ai_app.database import DatabaseManager
    db = DatabaseManager(tmp_path / "scope.sqlite", database_url="sqlite://")
    monkeypatch.setattr(api, "db", db)
    monkeypatch.delenv("THINKFRAME_EVAL_TOKEN", raising=False)
    client = TestClient(api.app)
    payload = {"classification": "evaluation"}
    assert client.post("/api/chats", json=payload).status_code == 403
    monkeypatch.setenv("THINKFRAME_EVAL_TOKEN", os.urandom(32).hex())
    for headers in ({}, {"X-ThinkFrame-Evaluation": "wrong"}):
        assert client.get("/api/chats?include_internal=true", headers=headers).status_code == 403
        assert client.get("/api/chats/search?q=notes&include_internal=1", headers=headers).status_code == 403
        assert client.post("/api/chats", json=payload, headers=headers).status_code == 403
    db.close()


def test_schema_upgrade_never_reclassifies_by_title(tmp_path):
    from ai_app.database import Chat, DatabaseManager, Setting
    db = DatabaseManager(tmp_path / "legacy.sqlite", database_url="sqlite://")
    with db.session() as session:
        marker = session.get(Setting, "migration_benchmark_classification_v1")
        if marker:
            session.delete(marker)
        session.add(Chat(id="private", title="TF-personal project"))
    db.init_schema()
    with db.session() as session:
        assert session.get(Chat, "private").classification == "user"
    db.close()


def test_migration_backup_failure_rolls_back(monkeypatch, tmp_path):
    import pytest
    from scripts import migrate_eval_chats as migration
    from ai_app.database import Chat, DatabaseManager, Message
    db = DatabaseManager(tmp_path / "migration.sqlite", database_url="sqlite://")
    monkeypatch.setattr(migration, "DatabaseManager", lambda path: db)
    monkeypatch.setattr(migration, "DATA_DIR", tmp_path)
    monkeypatch.setattr(migration, "load_eval_provenance", lambda: {"case": {"test prompt"}})
    with db.session() as session:
        session.add(Chat(id="case", title="eval-case"))
        session.flush()
        session.add(Message(chat_id="case", role="user", content="test prompt"))
    (tmp_path / "backups").write_text("blocked")
    with pytest.raises(OSError):
        migration.migrate_confirmed_eval_chats(dry_run=False)
    with db.session() as session:
        assert session.get(Chat, "case").classification == "user"
    db.close()

def test_evaluation_client_only_sends_credentials_to_local_chat_api(monkeypatch):
    import pytest
    from urllib.request import Request
    from eval.scoped_http import authorize_evaluation
    key = os.urandom(32).hex()
    monkeypatch.setenv("THINKFRAME_EVAL_TOKEN", key)
    request = Request("http://127.0.0.1:8000/api/chat")
    authorize_evaluation(request)
    assert key in request.unredirected_hdrs.values()
    assert key not in request.headers.values()
    for url in ("http://127.0.0.1:8081/api/chat", "http://example.invalid/api/chat",
                "http://127.0.0.1:8000/api/plugins"):
        with pytest.raises(ValueError):
            authorize_evaluation(Request(url))


def test_live_evaluation_queue_does_not_replace_personal_state(monkeypatch):
    from fastapi import FastAPI
    from ai_app import api
    from ai_app.evaluation_scope import EvaluationScope

    queue = api.GenerationQueue()
    monkeypatch.setattr(api, "generation_state", queue)
    app = FastAPI()
    app.add_middleware(EvaluationScope)
    app.get("/state")(api.generation_state_endpoint)
    app.post("/cancel")(api.cancel_chat)

    @app.post("/reserve")
    def reserve():
        return queue.begin("internal-run", "internal-chat")

    key = os.urandom(32).hex()
    monkeypatch.setenv("THINKFRAME_EVAL_TOKEN", key)
    private = TestClient(app)
    evaluator = TestClient(app, headers={"X-ThinkFrame-Evaluation": key})
    assert evaluator.post("/reserve").json()
    assert queue.has_work()
    assert queue.snapshot("internal-chat", "internal-run", 0, 0) is None
    assert evaluator.get("/state").json()["request_id"] == "internal-run"
    assert private.get("/state").json()["request_id"] is None
    assert private.get("/state?conversation_id=internal-chat").json()["state"] == "idle"
    assert not private.post("/cancel", json={"conversation_id": "internal-chat",
                                             "request_id": "internal-run"}).json()["cancelled"]
    assert queue.begin("personal-run", "personal-chat")
    assert private.get("/state").json()["request_id"] == "personal-run"
    assert evaluator.get("/state?conversation_id=personal-chat").json()["request_id"] is None
    queue.complete("internal-run")
    assert private.get("/state").json()["request_id"] == "personal-run"
    queue.cancel("personal-run")
    assert evaluator.get("/state").json()["state"] == "completed"


def test_image_download_uses_the_same_scope_as_library(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from ai_app import api
    from ai_app.database import Chat, DatabaseManager, GeneratedImage
    db = DatabaseManager(tmp_path / "images.sqlite", database_url="sqlite://")
    monkeypatch.setattr(api, "db", db)
    monkeypatch.setattr(api, "CONFIG", SimpleNamespace(generated_images_dir=tmp_path))
    client = TestClient(api.app)
    key = os.urandom(32).hex()
    monkeypatch.setenv("THINKFRAME_EVAL_TOKEN", key)
    for kind in ("user", "evaluation"):
        image_id = os.urandom(16).hex()
        path = tmp_path / (image_id + ".png")
        Image.new("RGB", (2, 2), "red").save(path)
        with db.session() as session:
            session.add(Chat(id=kind, classification=kind))
            session.flush()
            session.add(GeneratedImage(id=image_id, chat_id=kind, prompt="test", file_path=str(path)))
        url = "/api/images/file/" + path.name
        response = client.get(url)
        if kind == "evaluation":
            assert response.status_code == 404
            response = client.get(url, headers={"X-ThinkFrame-Evaluation": key})
        assert response.status_code == 200 and response.content == path.read_bytes()
    db.close()


def test_internal_hits_cannot_starve_personal_search(monkeypatch, tmp_path):
    from ai_app import api
    from ai_app.database import Chat, Message, DatabaseManager
    db = DatabaseManager(tmp_path / "search.sqlite", database_url="sqlite://")
    monkeypatch.setattr(api, "db", db)
    for category in ("evaluation", "benchmark", "internal", "user"):
        with db.session() as session:
            session.add(Chat(id=category, classification=category))
            session.flush()
            row = Message(chat_id=category, role="user", content="exampleword")
            session.add(row)
            session.flush()
            mid = row.id
        db.index_message(mid, category, "exampleword")
    result = TestClient(api.app).get("/api/chats/search?q=exampleword&limit=1")
    assert [row["id"] for row in result.json()] == ["user"]
    db.close()


def test_evaluator_cannot_accidentally_write_into_personal_history(monkeypatch, tmp_path):
    from ai_app import api
    from ai_app.database import DatabaseManager
    db = DatabaseManager(tmp_path / "scope.sqlite", database_url="sqlite://")
    monkeypatch.setattr(api, "db", db)
    key = os.urandom(32).hex()
    monkeypatch.setenv("THINKFRAME_EVAL_TOKEN", key)
    evaluator = TestClient(api.app, headers={"X-ThinkFrame-Evaluation": key})
    owner = TestClient(api.app)
    personal = owner.post("/api/chats", json={"title": "personal"}).json()["id"]
    assert evaluator.post("/api/chats", json={"title": "forgot classification"}).status_code == 403
    for flag in (True, False):
        assert evaluator.post("/api/chat", json={"message": "2+2", "chat_id": personal,
                                                 "include_internal": flag}).status_code == 404
    assert owner.get("/api/chats/" + personal).json()["messages"] == []
    db.close()

"""Authenticated, loopback-only API. Only explicitly scoped routes are published."""
from contextlib import asynccontextmanager
import json
import os
import time
import psutil
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy import func, select
from starlette.concurrency import run_in_threadpool

from .accounts import Sessions, metadata, principal, scope_database, sessions, schema_name
from .connectors.credentials import CredentialStore
from .database import Setting, utc_now


class Login(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    key: SecretStr = Field(min_length=1, max_length=128)


class Preferences(BaseModel):
    effort: Literal["auto", "instant", "medium", "high", "extra_high"] = "auto"
    language: str = Field("Auto", max_length=64)


class PluginCredentials:
    """Resolve the directory per call. No fallback to desktop credentials."""
    def __init__(self, root):
        self.root = root

    def _store(self):
        return CredentialStore(self.root / schema_name(principal.get()["id"]))

    def save(self, provider, data):
        return self._store().save(provider, data)

    def load(self, provider):
        return self._store().load(provider)

    def delete(self, provider):
        return self._store().delete(provider)


class AccessGate:
    def __init__(self, app, store):
        self.app, self.store = app, store

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        if scope["path"] in ("/api/health", "/api/session/login"):
            return await self.app(scope, receive, send)
        header = request.headers.get("authorization", "")
        token = header[7:] if header.startswith("Bearer ") else ""
        user = await run_in_threadpool(self.store.resolve, token)
        if user is None:
            return await JSONResponse({"detail": "Sign in required."}, 401)(scope, receive, send)
        marker = principal.set(user)
        try:
            await self.app(scope, receive, send)
        finally:
            principal.reset(marker)


def create_app():
    os.environ["THINKFRAME_ACCOUNT_API"] = "1"
    from . import api

    db = api.db
    if not db.is_postgres or db.engine.url.host not in ("127.0.0.1", "localhost"):
        raise RuntimeError("Account mode requires local PostgreSQL.")
    metadata.create_all(db.engine)
    scope_database(db)
    store = Sessions(db.engine)
    api.plugins_mgr.creds = PluginCredentials(db.db_path.parent / "account_credentials")
    api.connector_registry = None

    class AccountQueue(api.GenerationQueue):
        completed = failed = cancelled = 0
        last_elapsed_ms = 0

        def _finish(self, request_id, state):
            with self._condition:
                if item := self._active.get(request_id):
                    self.last_elapsed_ms = round((time.monotonic() - item.admitted_at)*1000)
                    if state == "completed":
                        self.completed += 1
                    elif state == "cancelled":
                        self.cancelled += 1
                    else:
                        self.failed += 1
                super()._finish(request_id, state)

        def begin(self, request_id, chat_id, target=None, base="", key=None):
            owner = principal.get()["id"]
            with self._condition:
                if any(r.owner == owner for r in self._active.values()):
                    return False
                if not super().begin(request_id, chat_id, target, base, key):
                    return False
                self._active[request_id].owner = owner
                self._active[request_id].admitted_at = time.monotonic()
                return True

        def status(self, conversation_id=None):
            user = principal.get()
            with self._condition:
                for record in self._active.values():
                    if user and record.owner == user["id"] and (not conversation_id or record.chat_id == conversation_id):
                        return record.status()
                return {"state": "idle", "request_id": None, "chat_id": None}

        def snapshot(self, chat_id, request_id, *args, **kwargs):
            with self._condition:
                if self.status(chat_id)["request_id"] != request_id:
                    return None
                return super().snapshot(chat_id, request_id, *args, **kwargs)

    queue = AccountQueue(api._chat_capacity())
    api.generation_state = queue

    @asynccontextmanager
    async def lifetime(app):
        try:
            yield
        finally:
            api._release_owned_worker()
            db.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifetime)
    app.add_middleware(AccessGate, store=store)

    from fastapi.exceptions import RequestValidationError
    from sqlalchemy.exc import IntegrityError

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        return JSONResponse({"detail": "Invalid request."}, 422)

    @app.exception_handler(IntegrityError)
    async def invalid_reference(request, exc):
        return JSONResponse({"detail": "Missing or conflicting resource."}, 409)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "runtime_id": api.RUNTIME_ID, "backend_id": api.BACKEND_ID,
                "account_mode": True}

    @app.post("/api/session/login")
    def login(req: Login):
        token = store.login(req.name, req.key.get_secret_value())
        if not token:
            raise HTTPException(401, "Invalid or rate-limited login.")
        return JSONResponse({"token": token}, headers={"Cache-Control": "no-store"})

    @app.post("/api/session/logout")
    def logout(request: Request):
        store.revoke(request.headers["authorization"][7:])
        return {"signed_out": True}

    @app.get("/api/session")
    def whoami():
        return dict(principal.get())

    @app.get("/api/preferences")
    def preferences():
        with db.session(read_only=True) as session:
            row = session.get(Setting, "chat")
            return json.loads(row.value_json) if row else Preferences().model_dump()

    @app.put("/api/preferences")
    def save_preferences(req: Preferences):
        from sqlalchemy.dialects.postgresql import insert
        with db.session() as session:
            values = dict(value_json=req.model_dump_json(), updated_at=utc_now())
            session.execute(insert(Setting).values(key="chat", **values).on_conflict_do_update(
                index_elements=[Setting.key], set_=values))
        return req.model_dump()

    @app.get("/api/admin/metrics")
    def metrics():
        if not principal.get()["admin"]:
            raise HTTPException(403, "Administrator access required.")
        with db.engine.connect() as conn:
            users = conn.scalar(select(func.count(func.distinct(sessions.c.account_id)))
                                .where(sessions.c.expires > func.now()))
        with queue._condition:
            admitted = len(queue._active)
        return {"accounts_with_sessions": users, "admitted": admitted,
                "waiting": max(0, admitted-1), "capacity": queue.capacity,
                "pool_checked_out": db.engine.pool.checkedout(),
                "completed": queue.completed, "failed": queue.failed, "cancelled": queue.cancelled,
                "last_request_ms": queue.last_elapsed_ms, "cpu_percent": psutil.cpu_percent(),
                "ram_available_bytes": psutil.virtual_memory().available,
                "last_tokens_per_second": api.engine.telemetry.last_gen_tps,
                "engine_running": api.engine.is_running()}

    def check_request(req):
        if any(getattr(req, k, None) for k in (
            "temporary", "autonomous", "image_paths", "uploaded_file", "uploaded_files",
            "attached_resources", "selected_plugins", "selected_capability",
            "existing_plugin_package", "plugin_requirement_selection"
        )):
            raise HTTPException(403, "This operation is unavailable in account mode.")
        req.use_web_search = False
        with db.session(read_only=True) as session:
            api._require_user_chat(session, req.chat_id)

    @app.post("/api/chat")
    def chat(req: api.ChatMessageReq):
        check_request(req)
        if not req.thinking_effort:
            req.thinking_effort = preferences()["effort"]
        return api.chat_stream(req)

    @app.post("/api/retry")
    def retry(req: api.RetryReq):
        check_request(req)
        return api.retry_stream(req)

    @app.post("/api/continue")
    def resume(req: api.RetryReq):
        check_request(req)
        return api.continue_stream(req)

    allowed = {
        "list_chats", "get_chat", "chat_title", "create_chat", "patch_chat", "search_chats",
        "create_project", "list_projects", "patch_project", "list_chat_artifacts_endpoint",
        "download_artifact_endpoint", "preview_artifact_endpoint", "list_user_plugins", "list_skills",
        "create_user_plugin", "toggle_user_plugin", "create_or_import_skill", "toggle_skill",
        "add_memory", "search_memories", "edit_memory", "delete_memory", "cancel_chat",
        "follow_generation", "generation_state_endpoint",
    }
    for route in api.app.routes:
        if isinstance(route, APIRoute) and route.endpoint.__name__ in allowed:
            app.router.routes.append(route)
    return app

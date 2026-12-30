"""Live E2E tests against running ThinkFrame AI V3 server (internet, math, persistence, vision)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest


BASE = "http://127.0.0.1:8000"


def _server_up() -> bool:
    try:
        r = httpx.get(f"{BASE}/api/health", timeout=2.0)
        return r.status_code == 200 and r.json().get("engine_running") is True
    except Exception:
        return False


@pytest.mark.skipif(not _server_up(), reason="Live server with CUDA engine not running on :8000")
def test_live_internet_math_and_persistence():
    cid = httpx.post(f"{BASE}/api/chats", json={"title": "Live E2E"}).json()["id"]

    # Internet-assisted query
    deltas_web: list[str] = []
    with httpx.stream(
        "POST",
        f"{BASE}/api/chat",
        json={"chat_id": cid, "message": "What is the latest release version of FastAPI? Include source links."},
        timeout=45.0,
    ) as r:
        assert r.status_code == 200
        for ln in r.iter_lines():
            if not ln:
                continue
            ev = json.loads(ln)
            if ev.get("type") == "delta":
                deltas_web.append(ev["text"])
    web_reply = "".join(deltas_web)
    assert len(web_reply) > 30
    assert "http" in web_reply.lower() or "fastapi" in web_reply.lower()

    # Deterministic math query
    deltas_math: list[str] = []
    with httpx.stream(
        "POST",
        f"{BASE}/api/chat",
        json={"chat_id": cid, "message": "Calculate 2**12 + 37 * 19"},
        timeout=30.0,
    ) as r:
        assert r.status_code == 200
        for ln in r.iter_lines():
            if not ln:
                continue
            ev = json.loads(ln)
            if ev.get("type") == "delta":
                deltas_math.append(ev["text"])
    math_reply = "".join(deltas_math)
    assert "4799" in math_reply

    # Persistence
    msgs = httpx.get(f"{BASE}/api/chats/{cid}", timeout=5.0).json()["messages"]
    assert len(msgs) >= 4

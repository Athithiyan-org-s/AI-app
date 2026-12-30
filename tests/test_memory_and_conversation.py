"""Mandatory conversation memory, 50-turn compression, isolation, and natural-conversation tests."""
from __future__ import annotations

import json
import httpx
import pytest

BASE = "http://127.0.0.1:8000"


def _up() -> bool:
    try:
        r = httpx.get(f"{BASE}/api/health", timeout=2.0)
        return r.status_code == 200 and r.json().get("engine_running") is True
    except Exception:
        return False


def _ask(client: httpx.Client, cid: str, msg: str) -> str:
    chunks: list[str] = []
    with client.stream(
        "POST",
        f"{BASE}/api/chat",
        json={"chat_id": cid, "message": msg},
        headers={"Connection": "close"},
        timeout=45.0,
    ) as r:
        assert r.status_code == 200
        for ln in r.iter_lines():
            if not ln:
                continue
            ev = json.loads(ln)
            if ev.get("type") == "delta":
                chunks.append(ev["text"])
    return "".join(chunks)


@pytest.mark.skipif(not _up(), reason="ThinkFrame AI V3 server not running on :8000")
def test_mandatory_memory_isolation_and_incomplete_prompt():
    with httpx.Client(timeout=45.0) as client:
        # 1. Conversation A: introduce name & project
        cid_a = client.post(f"{BASE}/api/chats", json={"title": "Memory Test A"}).json()["id"]
        _ask(client, cid_a, "My name is Athithiyan. I am developing ThinkFrame AI.")

        r_name = _ask(client, cid_a, "What is my name?")
        assert "athithiyan" in r_name.lower(), f"Expected Athithiyan, got: {r_name}"

        r_app = _ask(client, cid_a, "What application am I developing?")
        assert "thinkframe" in r_app.lower(), f"Expected ThinkFrame AI, got: {r_app}"

        # 2. Conversation B (unrelated): must NOT leak Conversation A facts
        cid_b = client.post(f"{BASE}/api/chats", json={"title": "Unrelated B"}).json()["id"]
        r_leak = _ask(client, cid_b, "What is my name? If you were not told in this chat, say you do not know.")
        assert "athithiyan" not in r_leak.lower(), f"Context leaked across chats: {r_leak}"

        # 3. Incomplete prompt should ask for clarification rather than inventing code
        r_inc = _ask(client, cid_b, "Write a clean, well-tested Python function that")
        assert "?" in r_inc or "what" in r_inc.lower() or "specify" in r_inc.lower() or "clarify" in r_inc.lower()

        # Cleanup test chats so user history stays clean
        client.delete(f"{BASE}/api/chats/{cid_a}")
        client.delete(f"{BASE}/api/chats/{cid_b}")


def test_50_turn_memory_retention_through_context_compression(tmp_path):
    """Verify early conversation facts survive 50 consecutive turns in context compression."""
    from ai_app.context_manager import pack_context_messages
    from ai_app.database import Chat, DatabaseManager, Message

    db = DatabaseManager(tmp_path / "mem50.sqlite3")
    with db.session() as s:
        chat = Chat(title="50 Turn Memory")
        s.add(chat)
        s.flush()
        cid = chat.id
        s.add(Message(chat_id=cid, role="user", content="My name is Athithiyan and my secret project codename is ORION-V3."))
        s.add(Message(chat_id=cid, role="assistant", content="Got it, Athithiyan. I will remember your project ORION-V3."))
        for i in range(2, 51):
            s.add(Message(chat_id=cid, role="user", content=f"Turn {i}: Let us review module {i} implementation details and edge cases."))
            s.add(Message(chat_id=cid, role="assistant", content=f"Turn {i}: Reviewed module {i}, no blocking issues found in the logic."))

    with db.session() as s:
        msgs = s.query(Message).filter(Message.chat_id == cid).order_by(Message.id.asc()).all()
        history = [{"role": m.role, "content": m.content} for m in msgs]

    packed, budget = pack_context_messages(
        system_prompt="You are ThinkFrame AI.",
        history=history + [{"role": "user", "content": "What is my name and project codename?"}],
        max_supported_ctx=2048,
        llama_url="",
    )
    assert budget.compressed_turns > 0
    joined = "\n".join(m["content"] for m in packed)
    assert "Athithiyan" in joined
    assert "ORION-V3" in joined


@pytest.mark.skipif(not _up(), reason="ThinkFrame AI V3 server not running on :8000")
def test_regeneration_preserves_chat_and_avoids_duplicates():
    with httpx.Client(timeout=45.0) as client:
        cid = client.post(f"{BASE}/api/chats", json={"title": "Regen Test"}).json()["id"]
        first = _ask(client, cid, "What is 15 * 15? Reply with the number.")
        assert "225" in first

        # Verify valid prompt ending in 'that' is NOT blocked by clarification-guard
        valid_that = _ask(client, cid, "Explain the difference between this and that")
        assert "ended mid-sentence" not in valid_that.lower()

        before = client.get(f"{BASE}/api/chats/{cid}").json()["messages"]
        assert len(before) == 4  # 2 user + 2 assistant

        # Regenerate last assistant message via /api/retry
        chunks: list[str] = []
        with client.stream(
            "POST",
            f"{BASE}/api/retry",
            json={"chat_id": cid},
            headers={"Connection": "close"},
            timeout=45.0,
        ) as r:
            assert r.status_code == 200
            for ln in r.iter_lines():
                if ln:
                    ev = json.loads(ln)
                    if ev.get("type") == "delta":
                        chunks.append(ev["text"])
        assert len("".join(chunks).strip()) > 0

        after = client.get(f"{BASE}/api/chats/{cid}").json()["messages"]
        assert len(after) == 4, f"Regeneration created duplicate messages: {len(after)}"
        client.delete(f"{BASE}/api/chats/{cid}")


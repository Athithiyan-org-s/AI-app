"""Regression tests for conversation-scoped backend GenerationState."""
from __future__ import annotations

from ai_app.api import GenerationState


def test_generation_state_scoping_and_request_id_safety():
    gs = GenerationState()
    assert gs.status() == {"state": "idle", "request_id": None, "chat_id": None}

    # Begin generation in chat-A
    assert gs.begin("req-1", "chat-A") is True
    assert gs.status(conversation_id="chat-A")["state"] == "preparing"

    # Viewing chat-B or New Chat (no match) must report idle, not chat-A's preparing/generating state
    gs.set_generating("req-1")
    st_b = gs.status(conversation_id="chat-B")
    assert st_b["state"] == "idle"
    assert st_b["other_active_chat_id"] == "chat-A"

    # Stale request ID cannot overwrite newer active request
    gs.complete("req-stale")
    assert gs.status(conversation_id="chat-A")["state"] == "generating"

    # Matching request ID completes cleanly
    gs.complete("req-1")
    assert gs.status()["state"] == "completed"
    assert gs.status()["chat_id"] is None

    # Cancellation & failure transitions
    assert gs.begin("req-2", "chat-B") is True
    gs.cancel("req-2")
    assert gs.status()["state"] == "cancelled"

    assert gs.begin("req-3", "chat-C") is True
    gs.fail("req-3")
    assert gs.status()["state"] == "failed"


def test_prestream_cancellation_and_cancel_endpoint():
    from ai_app.api import CancelReq, cancel_chat, engine, generation_state

    assert engine.cancel_active("req-pre-1") is True
    assert "req-pre-1" in engine._cancelled_request_ids

    generation_state.begin("req-conv-1", "chat-X")
    res = cancel_chat(CancelReq(request_id=None, conversation_id="chat-X"))
    assert res["cancelled"] is True
    assert res["request_id"] == "req-conv-1"
    assert generation_state.status()["state"] == "cancelled"
    generation_state.cancel("req-conv-1")


def test_cancel_retains_slot_until_checkpoint_and_late_events_are_ignored():
    gs = GenerationState()
    assert gs.begin("first", "A")
    gs.request_cancel("first")
    gs.set_generating("first")
    assert gs.status()["state"] == "cancelled"
    assert not gs.begin("second", "B")
    gs.cancel("first")
    gs.fail("first")
    gs.set_generating("first")
    assert gs.status()["state"] == "cancelled"
    assert gs.begin("second", "B")
    gs.complete("first")
    assert gs.status()["request_id"] == "second"

"""Regression tests for conversation-scoped backend GenerationState."""
from __future__ import annotations

from ai_app.api import GenerationState


def test_generation_state_scoping_and_request_id_safety():
    gs = GenerationState()
    assert gs.status() == {"state": "idle", "lifecycle": "idle", "request_id": None, "chat_id": None, "target_message_id": None}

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
    assert gs.status()["lifecycle"] == "user_stopped"

    assert gs.begin("req-3", "chat-C") is True
    gs.fail("req-3")
    assert gs.status()["state"] == "failed"


def test_prestream_cancellation_and_cancel_endpoint(monkeypatch):
    from ai_app.api import CancelReq, cancel_chat, engine, generation_state

    assert engine.cancel_active("req-pre-1") is True
    assert "req-pre-1" in engine._cancelled_request_ids

    generation_state.begin("req-conv-1", "chat-X")
    res = cancel_chat(CancelReq(request_id=None, conversation_id="chat-X"))
    assert res["cancelled"] is False
    assert generation_state.status()["state"] == "preparing"
    from unittest.mock import MagicMock
    monkeypatch.setattr("ai_app.api.db.session", MagicMock())
    res = cancel_chat(CancelReq(request_id="req-conv-1", conversation_id="chat-X"))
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
    assert gs.status()["lifecycle"] == "user_stopped"
    assert not gs.begin("second", "B")
    gs.cancel("first")
    gs.fail("first")
    gs.set_generating("first")
    assert gs.status()["state"] == "cancelled"
    assert gs.status()["lifecycle"] == "user_stopped"
    assert gs.begin("second", "B")
    gs.complete("first")
    assert gs.status()["request_id"] == "second"


def test_follow_generation_scoped_replay_reset_and_terminal_cleanup():
    gs = GenerationState()
    assert gs.begin("req", "chat")
    gs.publish("req", {"type": "status", "phase": "loading", "text": "Loading model..."})
    gs.publish("req", {"type": "reasoning", "text": "private"})
    gs.publish("wrong", {"type": "delta", "text": "stale"})
    gs.publish("req", {"type": "delta", "text": "Hi"})
    assert gs.snapshot("other", "req", 0, 0) is None
    assert gs.snapshot("chat", "wrong", 0, 0) is None
    assert gs.snapshot("chat", "req", 0, 0) == (0, 1, "Hi", "streaming")
    gs.publish("req", {"type": "delta", "text": "!"})
    assert gs.snapshot("chat", "req", 0, 1)[2] == "!"
    gs.publish("req", {"type": "reset"})
    gs.publish("req", {"type": "delta", "text": "Hello"})
    assert gs.snapshot("chat", "req", 0, 2) == (1, 1, "Hello", "streaming")
    gs.complete("req")
    assert gs.snapshot("chat", "req", 1, 1) is None
    assert gs.begin("temp", "temporary")
    gs.publish("temp", {"type": "delta", "text": "private"})
    assert gs.snapshot("temporary", "temp", 0, 0) is None


def test_warm_engine_survives_transient_probe_failure(monkeypatch, tmp_path):
    from threading import RLock
    from types import SimpleNamespace
    from ai_app.inference import LlamaCppEngine

    model = tmp_path / "approved.gguf"
    from ai_app.model_policy import stamp
    model.touch()
    probes = iter([False, True, True])
    engine = SimpleNamespace(
        workload=RLock(), telemetry=SimpleNamespace(model_path=str(model), context_length=4096),
        _resident_stamp=stamp(model),
        _proc=SimpleNamespace(poll=lambda: None), is_running=lambda: next(probes),
        cancelled=lambda request_id: False,
    )
    monkeypatch.setattr("ai_app.inference.time.sleep", lambda _: None)
    for request in ("hello-1", "hello-2"):
        LlamaCppEngine.ensure_resident(engine, model, None, request_id=request)


def test_auto_greeting_routes_to_instruct():
    from ai_app.router import classify_request
    for history in (False, True):
        route = classify_request("hello", has_history=history)
        assert route.model_role == "ministral-instruct"
        assert route.context_strategy == "greeting"


def test_replay_keeps_continuation_target_and_safe_activity():
    gs = GenerationState()
    assert gs.begin("run", "chat", target=17, base="Original")
    gs.publish("run", {"type": "status", "phase": "reasoning"})
    assert gs.snapshot("chat", "run", 0, 0)[-1] == "preparing"
    gs.publish("run", {"type": "status", "phase": "reasoning", "reasoning_active": True, "text": "private"})
    assert gs.snapshot("chat", "run", 0, 0) == (0, 1, "Original", "reasoning")
    gs.publish("run", {"type": "delta", "text": " continued"})
    assert gs.snapshot("chat", "run", 0, 1)[2] == " continued"
    assert gs.snapshot("chat", "unrelated", 0, 0) is None


def test_replay_cursor_reset_and_cancel_do_not_cross_streams():
    gs = GenerationState()
    assert gs.begin("req1", "chat1", target=5, base="intro")
    gs.publish("req1", {"type":"delta","text":" tail"})
    assert gs.snapshot("chat1","req1",0,1)[2]==" tail"
    gs.publish("req1", {"type":"reset"})
    gs.publish("req1", {"type":"delta","text":"replacement"})
    assert gs.snapshot("chat1","req1",0,2)[0:3]==(1,1,"replacement")
    assert gs.snapshot("chat1","req1",1,1)[2]==""
    gs.request_cancel("req1")
    gs.publish("req1", {"type":"delta","text":"late"})
    assert gs.snapshot("chat1","req1",1,0)[2]=="replacement"
    gs.cancel("req1")
    assert gs.snapshot("chat1","req1",1,0) is None
    assert gs.begin("req2","chat2")
    gs.publish("req1", {"type":"delta","text":"wrong"})
    assert not gs.snapshot("chat2","req2",0,0)[2]


def test_bounded_generation_queue():
    import pytest
    from ai_app.api import GenerationQueue

    q = GenerationQueue(3)
    assert q.begin("a", "A", key="once")
    assert not q.begin("duplicate", "A")
    assert q.begin("b", "B")
    assert q.begin("c", "C")
    assert not q.begin("d", "D")
    assert not q.drain_when_idle()
    assert q.wait_turn("a", 0) and not q.wait_turn("b", 0)
    q.publish("a", {"type": "delta", "text": "prefix"})
    assert q.snapshot("B", "a", 0, 0) is None
    assert q.snapshot("B", "b", 0, 0)[3] == "queued"
    q.request_cancel("b")
    with pytest.raises(InterruptedError):
        q.wait_turn("b", 0)
    q.cancel("b")
    assert q.snapshot("A", "a", 0, 0)[2] == "prefix"
    q.complete("a")
    assert not q.begin("again", "A", key="once")
    assert q.wait_turn("c", 0)
    q.fail("c")
    assert q.drain_when_idle() and not q.begin("d", "D")

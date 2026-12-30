"""Unit tests for generation lifecycle, watchdog, cancellation, and agent loop bounds."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_app.inference import LlamaCppEngine


def test_cancel_active_is_request_scoped():
    eng = LlamaCppEngine()
    eng._active_request_id = "req_111"
    assert eng.cancel_active("req_999") is False
    assert not eng._cancel_event.is_set()
    assert eng.cancel_active("req_111") is True
    assert eng._cancel_event.is_set()


def test_whitespace_loop_watchdog_triggers_stalled_error(monkeypatch):
    eng = LlamaCppEngine()
    monkeypatch.setattr(eng, "is_running", lambda: True)

    class FakeResp:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def close(self): pass
        def iter_lines(self):
            for _ in range(90):
                yield "data: " + json.dumps({"choices": [{"delta": {"content": "   \n"}}]})
            yield "data: [DONE]"

    class FakeClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def stream(self, *a, **kw): return FakeResp()

    monkeypatch.setattr("ai_app.inference.httpx.Client", FakeClient)

    events = list(eng.stream_chat([{"role": "user", "content": "hi"}], request_id="req_ws"))
    err_events = [e for e in events if e.get("type") == "error"]
    assert len(err_events) == 1
    assert err_events[0]["code"] == "stalled"
    assert "whitespace" in err_events[0]["message"].lower()
    assert eng.telemetry.current_stage == "idle"
    assert eng.telemetry.cleanup_status == "clean"
    assert eng.telemetry.active_request_id == ""

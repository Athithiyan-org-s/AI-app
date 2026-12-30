"""Unit tests for asynchronous AI conversation title generation."""
from __future__ import annotations

from unittest.mock import MagicMock

from ai_app.title_gen import (
    TitleGenerationQueue,
    fallback_topic_title,
    is_greeting_only,
    sanitize_and_validate_title,
)


def test_is_greeting_only():
    assert is_greeting_only("hi") is True
    assert is_greeting_only("Hello!") is True
    assert is_greeting_only("Hey there") is False
    assert is_greeting_only("Fix my PostgreSQL connection") is False
    assert is_greeting_only("") is True


def test_sanitize_and_validate_title():
    assert sanitize_and_validate_title('"PostgreSQL Connection Fix."') == "PostgreSQL Connection Fix"
    assert sanitize_and_validate_title("### **Understanding AI**") == "Understanding AI"
    assert sanitize_and_validate_title("<think>reasoning</think>\nPython App Development") == "Python App Development"
    assert sanitize_and_validate_title("Title: AI Model Comparison") == "AI Model Comparison"

    # Rejected cases
    assert sanitize_and_validate_title("") is None
    assert sanitize_and_validate_title('{"title": "bad"}') is None
    assert sanitize_and_validate_title("[1, 2, 3]") is None
    assert sanitize_and_validate_title("sk-1234567890abcdef") is None
    assert sanitize_and_validate_title("User Request") is None
    assert sanitize_and_validate_title("New chat") is None


def test_fallback_topic_title():
    assert fallback_topic_title("hi") == "New chat"
    assert fallback_topic_title("Explain artificial intelligence") == "Artificial intelligence"
    assert fallback_topic_title("Fix my PostgreSQL connection") == "Fix my PostgreSQL connection"


def test_mark_manual_prevents_enqueue():
    db = MagicMock()
    engine = MagicMock()
    q = TitleGenerationQueue(db, engine)
    q.mark_manual("chat-123")
    q.enqueue("chat-123", "Explain quantum computing", "Quantum computing uses qubits...")
    assert q._q.empty()
    assert "chat-123" not in q._pending

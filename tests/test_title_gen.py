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


def test_intent_families_use_operands_as_data():
    from ai_app.title_gen import semantic_title, topic_fallback
    for question in ("What is 992 + 5?", "Compute 12.4 plus 38", "8+9+100"):
        assert semantic_title(question) == "Simple Addition"
    assert semantic_title("Convert 512 MiB to GiB") == "MiB to GiB Conversion"
    assert topic_fallback("Write an email requesting a meeting") == "Meeting Email"
    assert semantic_title("50 / 10") == "Simple Division"
    assert semantic_title("18% off 340") == "Discount Calculation"
    assert semantic_title("13 - 6 + 2") == "Multi-Step Arithmetic"
    assert semantic_title("Compare 2021-2025 sales") is None
    assert semantic_title("81 + 23 \u0b8e\u0bb5\u0bcd\u0bb5\u0bb3\u0bb5\u0bc1?") == "\u0b8e\u0ba3\u0bcd\u0b95\u0bb3\u0bcd \u0b95\u0bc2\u0b9f\u0bcd\u0b9f\u0bb2\u0bcd"
    assert topic_fallback("Please compare SQLite with PostgreSQL") == "SQLite vs PostgreSQL"
    assert "secret" not in topic_fallback("API key: secret text")
    assert not sanitize_and_validate_title("882 + 912")


def test_title_ownership_and_restart(tmp_path):
    from ai_app.database import Chat, DatabaseManager
    from types import SimpleNamespace
    engine = SimpleNamespace(_resident_role=None)
    path = tmp_path / "ownership.sqlite"
    db = DatabaseManager(path)
    with db.session() as sess:
        sess.add(Chat(id="a", title="New chat", title_state="open"))
        sess.add(Chat(id="legacy", title="Greeting"))
    worker = TitleGenerationQueue(db,engine)
    worker._process("a","Hello","")
    worker._process("legacy","3 + 6","9")
    db.close()
    db = DatabaseManager(path)
    worker = TitleGenerationQueue(db,engine)
    worker._process("a","43 / 2","21.5")
    worker._process("a","6 + 1","7")
    with db.session() as sess:
        assert sess.get(Chat,"legacy").title == "Greeting"
        row = sess.get(Chat,"a")
        assert row.title == "Simple Division"
        row.title_state, row.title = "manual", "New chat"
    worker._process("a","4 * 3","12")
    with db.session() as sess:
        assert sess.get(Chat,"a").title == "New chat"
    db.close()


def test_manual_rename_during_model_suggestion(tmp_path):
    from ai_app.database import Chat, DatabaseManager
    db = DatabaseManager(tmp_path/"race.sqlite")
    with db.session() as sess:
        sess.add(Chat(id="a",title="New chat",title_state="open"))
    worker = TitleGenerationQueue(db,MagicMock())
    def rename(*_):
        with db.session() as sess:
            row = sess.get(Chat,"a")
            row.title_state, row.title = "manual", "My overview"
        return "Science Overview"
    worker._suggest = rename
    worker._process("a","Explain capillary action","Fluid moves along narrow spaces.")
    with db.session() as sess:
        assert sess.get(Chat,"a").title == "My overview"
    db.close()



def test_restore_queued_title_without_inference(tmp_path):
    from ai_app.database import Chat, Message, DatabaseManager
    db = DatabaseManager(tmp_path/"restart.sqlite")
    with db.session() as session:
        for cid,state in (("new","open"),("named","manual")):
            session.add(Chat(id=cid,title="New chat",title_state=state))
            session.flush()
            session.add(Message(chat_id=cid,role="user",content="What is 51 + 301?"))
    engine = MagicMock()
    TitleGenerationQueue(db,engine)._restore_titles()
    with db.session() as session:
        assert session.get(Chat,"new").title == "Simple Addition"
        assert session.get(Chat,"named").title == "New chat"
        assert session.query(Message).count()==2
    engine.complete_sync.assert_not_called()
    db.close()


def test_revision_does_not_replace_provisional_topic(tmp_path):
    from ai_app.database import Chat, DatabaseManager
    db = DatabaseManager(tmp_path / "draft.sqlite")
    with db.session() as session:
        session.add(Chat(id="a", title="New chat", title_state="open"))
    queue = TitleGenerationQueue(db, MagicMock())
    queue._process("a", "Explain heat transfer", "")
    queue._process("a", "Now explain that for a child", "Heat flows.")
    with db.session() as session:
        assert session.get(Chat, "a").title == "Heat Transfer"
    db.close()

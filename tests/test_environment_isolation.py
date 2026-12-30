"""Regression tests for test environment isolation and user data protection."""
from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path

import pytest

from ai_app.config import PROD_DB_PATH, assert_test_db_isolated
from ai_app.database import Chat, DatabaseManager, MemoryItem, Message


def _prod_chat_count() -> int:
    if not PROD_DB_PATH.exists():
        return 0
    conn = sqlite3.connect(f"file:{PROD_DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0])
    finally:
        conn.close()


def test_blocks_normal_db_in_test_mode(monkeypatch):
    monkeypatch.setenv("THINKFRAME_TEST_MODE", "1")
    with pytest.raises(RuntimeError, match="Refusing to open normal user database"):
        DatabaseManager(PROD_DB_PATH)
    with pytest.raises(RuntimeError, match="Test environment isolation violation"):
        assert_test_db_isolated(PROD_DB_PATH)


def test_isolated_test_db_preserves_user_count_and_cleans_up(monkeypatch):
    before_count = _prod_chat_count()
    tmp_dir = Path(tempfile.mkdtemp(prefix="tf_iso_test_"))
    test_db_path = tmp_dir / "test_isolated.sqlite3"
    monkeypatch.setenv("THINKFRAME_TEST_MODE", "1")

    db = DatabaseManager(test_db_path)
    try:
        with db.session() as sess:
            chat = Chat(id="iso_chat_1", title="ISOLATED-TEST-01")
            sess.add(chat)
            sess.flush()
            msg = Message(chat_id=chat.id, role="user", content="isolated search token xyz987")
            sess.add(msg)
            mem = MemoryItem(content="isolated test memory xyz987")
            sess.add(mem)
            sess.commit()

        # Verify concurrent read of production DB still sees exact same chat count
        assert _prod_chat_count() == before_count

        # Verify search isolation: test DB has the test record, prod DB does not
        with db.session() as sess:
            assert sess.query(Chat).count() == 1
            assert sess.query(MemoryItem).count() == 1
        if PROD_DB_PATH.exists():
            pconn = sqlite3.connect(f"file:{PROD_DB_PATH.as_posix()}?mode=ro", uri=True)
            try:
                hits = pconn.execute("SELECT COUNT(*) FROM chats WHERE id = ?", ("iso_chat_1",)).fetchone()[0]
                assert hits == 0
            finally:
                pconn.close()
    finally:
        db.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    assert not tmp_dir.exists()
    assert _prod_chat_count() == before_count

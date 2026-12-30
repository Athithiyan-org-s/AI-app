"""Isolated regression tests for durable assistant message creation and checkpointing."""
from __future__ import annotations

import json
from pathlib import Path

from ai_app.database import Chat, DatabaseManager, Message


def test_durable_assistant_checkpoint_lifecycle(tmp_path: Path):
    db = DatabaseManager(tmp_path / "durable_test.sqlite3")
    with db.session() as sess:
        c = Chat(id="c-durable-1", title="New chat", classification="user")
        sess.add(c)
        sess.flush()

        # 1. Durable placeholder created before inference
        m = Message(
            chat_id="c-durable-1",
            role="assistant",
            content="",
            model="Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
            generation_id="gen-abc",
            generation_status="preparing",
            finish_reason="",
            versions_json=json.dumps([{"version_id": "v1", "content": "", "model": "m", "metadata": {}}]),
        )
        sess.add(m)
        sess.flush()
        mid = m.id

    # 2. Incremental checkpoint during long generation (e.g. Challenge 1..17)
    with db.session() as sess:
        row = sess.get(Message, mid)
        row.content = "Challenge 1... Challenge 17..."
        row.generation_status = "generating"
        sess.flush()

    # 3. Simulated disconnect/truncation preserves partial content on the same row (no duplicate rows)
    with db.session() as sess:
        row = sess.get(Message, mid)
        row.generation_status = "truncated"
        row.finish_reason = "length"
        sess.flush()

    with db.session() as sess:
        rows = sess.query(Message).filter(Message.chat_id == "c-durable-1").all()
        assert len(rows) == 1
        assert rows[0].generation_id == "gen-abc"
        assert rows[0].generation_status == "truncated"
        assert rows[0].finish_reason == "length"
        assert "Challenge 17" in rows[0].content

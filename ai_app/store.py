"""SQLite persistence. One local workspace, not a multi-tenant database."""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
import sqlite3
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                    content TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_chat_id
                    ON messages(chat_id, id);
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self):
        chat_id = uuid.uuid4().hex
        stamp = now()
        with self.connection() as db:
            db.execute("INSERT INTO chats VALUES (?, ?, ?, ?)",
                       (chat_id, "New chat", stamp, stamp))
        return chat_id

    def fork(self, chat_id, before_id):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            source = db.execute("SELECT title FROM chats JOIN messages ON chats.id=messages.chat_id "
                                "WHERE chats.id=? AND messages.id=? AND role='user'",
                                (chat_id, before_id)).fetchone()
            if source is None:
                return None
            target, stamp = uuid.uuid4().hex, now()
            db.execute("INSERT INTO chats VALUES (?, ?, ?, ?)",
                       (target, source["title"][:88] + " (revision)", stamp, stamp))
            db.execute("INSERT INTO messages(chat_id,role,content,created_at) "
                       "SELECT ?,role,content,created_at FROM messages "
                       "WHERE chat_id=? AND id<? ORDER BY id", (target, chat_id, before_id))
            return target

    def list(self):
        with self.connection() as db:
            return [dict(r) for r in db.execute(
                "SELECT * FROM chats ORDER BY updated_at DESC, id DESC")]

    def get(self, chat_id):
        with self.connection() as db:
            chat = db.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
            if chat is None:
                return None
            return {**dict(chat), "messages": [dict(r) for r in db.execute(
                "SELECT id, role, content, created_at FROM messages WHERE chat_id=? ORDER BY id",
                (chat_id,))]}

    def recent(self, chat_id, before_id=None):
        with self.connection() as db:
            rows = db.execute(
                "SELECT role, content FROM messages WHERE chat_id=? AND (? IS NULL OR id < ?) ORDER BY id DESC LIMIT 20",
                (chat_id, before_id, before_id)).fetchall()
        selected, budget = [], 32000
        for row in rows:
            content = row["content"]
            if len(content) > budget:
                break
            selected.append(dict(row))
            budget -= len(content)
        return selected[::-1]

    def add(self, chat_id, role, content):
        stamp = now()
        with self.connection() as db:
            if role == "user":
                count = db.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (chat_id,)).fetchone()[0]
                if count == 0:
                    title = " ".join(content.split())[:60] or "New chat"
                    db.execute("UPDATE chats SET title=? WHERE id=? AND title='New chat'",
                               (title, chat_id))
            db.execute("INSERT INTO messages(chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                       (chat_id, role, content, stamp))
            db.execute("UPDATE chats SET updated_at=? WHERE id=?", (stamp, chat_id))

    def replace_reply(self, chat_id, message_id, content):
        stamp = now()
        with self.connection() as db:
            cursor = db.execute(
                "UPDATE messages SET content=?, created_at=? WHERE chat_id=? AND id=? AND role='assistant'",
                (content, stamp, chat_id, message_id))
            if cursor.rowcount != 1:
                raise RuntimeError("Reply to replace not found.")
            db.execute("UPDATE chats SET updated_at=? WHERE id=?", (stamp, chat_id))

    def rename(self, chat_id, title):
        with self.connection() as db:
            return db.execute("UPDATE chats SET title=?, updated_at=? WHERE id=?",
                              (title, now(), chat_id)).rowcount == 1

    def delete(self, chat_id):
        with self.connection() as db:
            return db.execute("DELETE FROM chats WHERE id=?", (chat_id,)).rowcount == 1

"""SQLite + FTS5 + SQLAlchemy persistence layer with reversible legacy migration."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    name = Column(String(255), nullable=False)
    description = Column(Text, default="")
    instructions = Column(Text, default="")
    icon = Column(String(32), default="folder")
    color = Column(String(32), default="#A8D5BA")
    archived = Column(Boolean, default=False)
    repo_path = Column(Text, default="")
    github_repo = Column(String(255), default="")
    branch = Column(String(128), default="main")
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)


class ProjectSource(Base):
    __tablename__ = "project_sources"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    content = Column(Text, nullable=False)
    source_chat_id = Column(String(64), nullable=True)
    source_message_id = Column(Integer, nullable=True)
    version_id = Column(String(64), default="")
    created_at = Column(String(64), default=utc_now)


class Chat(Base):
    __tablename__ = "chats"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    title = Column(String(255), nullable=False, default="New chat")
    title_state = Column(String(16), nullable=True)
    pinned = Column(Boolean, default=False)
    archived = Column(Boolean, default=False)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    classification = Column(String(32), default="user", nullable=False)
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)
    messages = relationship("Message", back_populates="chat", cascade="all, delete-orphan", order_by="Message.id")


class MessageFeedback(Base):
    __tablename__ = "message_feedback"
    id = Column(Integer, primary_key=True, autoincrement=True)
    chat_id = Column(String(64), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False, index=True)
    message_id = Column(Integer, ForeignKey("messages.id", ondelete="CASCADE"), nullable=False, index=True)
    version_index = Column(Integer, default=0)
    rating = Column(String(16), nullable=False)  # up | down
    category = Column(String(64), default="")
    comment = Column(Text, default="")
    created_at = Column(String(64), default=utc_now)


class Message(Base):
    __tablename__ = "messages"
    id = Column(Integer, primary_key=True, autoincrement=True)
    chat_id = Column(String(64), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False, index=True)
    parent_id = Column(Integer, nullable=True, index=True)
    branch_id = Column(String(64), default="main")
    role = Column(String(32), nullable=False)  # user | assistant | system | tool
    content = Column(Text, nullable=False)
    model = Column(String(128), default="")
    metadata_json = Column(Text, default="{}")
    versions_json = Column(Text, default="[]")
    selected_version = Column(Integer, default=0)
    generation_id = Column(String(64), default="", index=True)
    generation_status = Column(String(32), default="completed")
    finish_reason = Column(String(64), default="")
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)
    chat = relationship("Chat", back_populates="messages")


class DocumentRecord(Base):
    __tablename__ = "documents"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    filename = Column(String(255), nullable=False)
    mime_type = Column(String(128), default="text/plain")
    size_bytes = Column(Integer, default=0)
    storage_path = Column(Text, nullable=False)
    extracted_text = Column(Text, default="")
    summary = Column(Text, default="")
    created_at = Column(String(64), default=utc_now)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    embedding_json = Column(Text, default="[]")


class MemoryItem(Base):
    __tablename__ = "memories"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    category = Column(String(64), default="general")
    content = Column(Text, nullable=False)
    embedding_json = Column(Text, default="[]")
    approved = Column(Boolean, default=True)
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)


class AgentTask(Base):
    __tablename__ = "agent_tasks"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    chat_id = Column(String(64), ForeignKey("chats.id", ondelete="SET NULL"), nullable=True)
    project_id = Column(String(64), ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    title = Column(String(255), nullable=False)
    goal = Column(Text, nullable=False)
    status = Column(String(32), default="pending")  # pending | running | paused | completed | failed | cancelled
    current_phase = Column(String(64), default="understand_request")
    checklist_json = Column(Text, default="[]")
    result_summary = Column(Text, default="")
    error_message = Column(Text, default="")
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)


class TaskCheckpoint(Base):
    __tablename__ = "task_checkpoints"
    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(64), ForeignKey("agent_tasks.id", ondelete="CASCADE"), nullable=False, index=True)
    step_name = Column(String(128), nullable=False)
    state_json = Column(Text, default="{}")
    created_at = Column(String(64), default=utc_now)


class GeneratedImage(Base):
    __tablename__ = "generated_images"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    chat_id = Column(String(64), ForeignKey("chats.id", ondelete="SET NULL"), nullable=True)
    prompt = Column(Text, nullable=False)
    negative_prompt = Column(Text, default="")
    file_path = Column(Text, nullable=False)
    seed = Column(Integer, default=0)
    width = Column(Integer, default=512)
    height = Column(Integer, default=512)
    steps = Column(Integer, default=20)
    duration_ms = Column(Integer, default=0)
    created_at = Column(String(64), default=utc_now)


class Artifact(Base):
    __tablename__ = "artifacts"
    id = Column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex)
    chat_id = Column(String(64), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False, index=True)
    message_id = Column(Integer, ForeignKey("messages.id", ondelete="SET NULL"), nullable=True, index=True)
    user_id = Column(String(64), default="local-user", index=True)
    filename = Column(String(255), nullable=False)
    format = Column(String(32), nullable=False)
    mime_type = Column(String(128), nullable=False)
    file_size = Column(Integer, default=0)
    page_count = Column(Integer, nullable=True)
    storage_ref = Column(Text, nullable=False)
    version = Column(Integer, default=1)
    status = Column(String(32), default="generating")  # generating | ready | failed | cancelled
    validation_status = Column(String(32), default="pending")  # pending | valid | invalid
    parent_artifact_id = Column(String(64), nullable=True)
    spec_json = Column(Text, default="{}")
    created_at = Column(String(64), default=utc_now)


class Setting(Base):
    __tablename__ = "settings"
    key = Column(String(128), primary_key=True)
    value_json = Column(Text, nullable=False)
    updated_at = Column(String(64), default=utc_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    actor = Column(String(64), default="agent")
    action = Column(String(128), nullable=False)
    target = Column(Text, default="")
    status = Column(String(32), default="ok")
    detail_json = Column(Text, default="{}")
    created_at = Column(String(64), default=utc_now)


class UserPlugin(Base):
    __tablename__ = "user_plugins"
    id = Column(String(64), primary_key=True)
    name = Column(String(128), nullable=False)
    description = Column(Text, default="")
    icon = Column(String(64), default="plug")
    version = Column(String(32), default="1.0.0")
    author = Column(String(128), default="User")
    source_type = Column(String(32), default="custom")
    endpoint_url = Column(Text, default="")
    auth_type = Column(String(32), default="none")
    auth_header = Column(String(64), default="Authorization")
    permissions_json = Column(Text, default='["read"]')
    manifest_json = Column(Text, default="{}")
    enabled = Column(Boolean, default=True)
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)


class McpServer(Base):
    __tablename__ = "mcp_servers"
    id = Column(String(64), primary_key=True)
    name = Column(String(128), nullable=False)
    transport = Column(String(32), default="http")
    url = Column(Text, default="")
    command = Column(Text, default="")
    args_json = Column(Text, default="[]")
    auth_type = Column(String(32), default="none")
    auth_ref = Column(String(128), default="")
    status = Column(String(32), default="disconnected")
    tools_json = Column(Text, default="[]")
    resources_json = Column(Text, default="[]")
    prompts_json = Column(Text, default="[]")
    permissions_json = Column(Text, default='["read"]')
    enabled = Column(Boolean, default=True)
    last_error = Column(Text, default="")
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)


class UserSkill(Base):
    __tablename__ = "user_skills"
    id = Column(String(64), primary_key=True)
    name = Column(String(128), nullable=False)
    description = Column(Text, default="")
    icon = Column(String(64), default="sparkles")
    content_md = Column(Text, default="")
    triggers_json = Column(Text, default="[]")
    source_type = Column(String(32), default="custom")
    enabled = Column(Boolean, default=True)
    created_at = Column(String(64), default=utc_now)
    updated_at = Column(String(64), default=utc_now)


class IntelligenceRun(Base):
    __tablename__ = "intelligence_runs"
    id = Column(String(64), primary_key=True)
    chat_id = Column(String(64), default="")
    category = Column(String(64), default="")
    primary_intent = Column(String(64), default="")
    model_role = Column(String(32), default="instruct")
    subtasks_count = Column(Integer, default=1)
    tools_used_json = Column(Text, default="[]")
    validation_ok = Column(Boolean, default=True)
    failure_class = Column(String(64), default="")
    issues_json = Column(Text, default="[]")
    correction_attempts = Column(Integer, default=0)
    duration_ms = Column(Integer, default=0)
    created_at = Column(String(64), default=utc_now)


class DatabaseManager:
    def __init__(self, db_path: Path, database_url: str = ""):
        self.db_path = Path(db_path)
        self.database_url = (database_url or os.getenv("THINKFRAME_DATABASE_URL", "")).strip()
        self.is_postgres = self.database_url.startswith("postgresql")
        self._write_lock = threading.RLock()

        if self.is_postgres:
            if os.getenv("THINKFRAME_TEST_MODE", "0").strip().lower() in ("1", "true", "yes"):
                if "thinkframe_production" in self.database_url:
                    raise RuntimeError("Refusing to connect to thinkframe_production while THINKFRAME_TEST_MODE is enabled.")
            self.engine = create_engine(
                self.database_url,
                pool_size=int(os.getenv("THINKFRAME_PG_POOL_SIZE", "5")),
                max_overflow=int(os.getenv("THINKFRAME_PG_MAX_OVERFLOW", "5")),
                pool_timeout=15,
                pool_pre_ping=True,
                pool_recycle=900,
                pool_use_lifo=True,
                connect_args={"connect_timeout": 10},
                future=True,
            )
        else:
            if os.getenv("THINKFRAME_TEST_MODE", "0").strip().lower() in ("1", "true", "yes"):
                from .config import PROD_DB_PATH
                if self.db_path.resolve() == PROD_DB_PATH.resolve():
                    raise RuntimeError(
                        f"Refusing to open normal user database '{PROD_DB_PATH}' while THINKFRAME_TEST_MODE is enabled."
                    )
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.engine = create_engine(
                f"sqlite:///{self.db_path.as_posix()}",
                connect_args={"check_same_thread": False, "timeout": 15},
                future=True,
            )

            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_conn, _conn_record):
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.close()

        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, class_=Session)
        self.init_schema()

    def close(self) -> None:
        """Dispose SQLAlchemy connection pool so temporary test DB files can be deleted cleanly."""
        self.engine.dispose()

    def init_schema(self) -> None:
        Base.metadata.create_all(self.engine)
        if self.is_postgres:
            with self.engine.begin() as conn:
                conn.execute(text("ALTER TABLE chats ADD COLUMN IF NOT EXISTS title_state VARCHAR(16)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chats_classification ON chats(classification)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_messages_chat_id_id ON messages(chat_id, id)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chats_title_tsv ON chats USING GIN (to_tsvector('simple', COALESCE(title, '')))"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_messages_content_tsv ON messages USING GIN (to_tsvector('simple', COALESCE(content, '')))"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_doc_chunks_content_tsv ON document_chunks USING GIN (to_tsvector('simple', COALESCE(content, '')))"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_memories_content_tsv ON memories USING GIN (to_tsvector('simple', COALESCE(content, '')))"))
            return
        with self.engine.begin() as conn:
            # Safe additive migrations for existing SQLite databases
            proj_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(projects)")).fetchall()}
            if "instructions" not in proj_cols:
                conn.execute(text("ALTER TABLE projects ADD COLUMN instructions TEXT DEFAULT ''"))
            if "icon" not in proj_cols:
                conn.execute(text("ALTER TABLE projects ADD COLUMN icon VARCHAR(32) DEFAULT 'folder'"))
            if "color" not in proj_cols:
                conn.execute(text("ALTER TABLE projects ADD COLUMN color VARCHAR(32) DEFAULT '#A8D5BA'"))
            if "archived" not in proj_cols:
                conn.execute(text("ALTER TABLE projects ADD COLUMN archived BOOLEAN DEFAULT 0"))

            chat_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(chats)")).fetchall()}
            if "title_state" not in chat_cols:
                conn.execute(text("ALTER TABLE chats ADD COLUMN title_state VARCHAR(16)"))
            if "archived" not in chat_cols:
                conn.execute(text("ALTER TABLE chats ADD COLUMN archived BOOLEAN DEFAULT 0"))
            if "classification" not in chat_cols:
                conn.execute(text("ALTER TABLE chats ADD COLUMN classification VARCHAR(32) DEFAULT 'user' NOT NULL"))

            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_chats_classification ON chats(classification)"
            ))
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_messages_chat_id_id ON messages(chat_id, id)"
            ))

            # One-time, conservative reclassification of clearly internal benchmark runs.
            marker = conn.execute(
                text("SELECT value_json FROM settings WHERE key = 'migration_benchmark_classification_v1'")
            ).fetchone()
            if marker is None:
                backup_dir = self.db_path.parent / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                try:
                    import shutil
                    backup_path = backup_dir / (self.db_path.stem + ".classification_backup.sqlite3")
                    if not backup_path.exists():
                        shutil.copy2(self.db_path, backup_path)
                except OSError:
                    pass
                conn.execute(text(
                    "UPDATE chats SET classification = 'benchmark' "
                    "WHERE classification = 'user' AND ("
                    "  title LIKE 'bench-%' OR title LIKE 'E300 %' OR title LIKE 'E300-%' "
                    "  OR title LIKE 'Live E2E%' OR title LIKE 'E2E %' OR title LIKE 'TF-%'"
                    ")"
                ))
                conn.execute(text(
                    "INSERT INTO settings(key, value_json, updated_at) VALUES ('migration_benchmark_classification_v1', 'true', :ts)"
                ), {"ts": utc_now()})

            msg_cols = {r[1] for r in conn.execute(text("PRAGMA table_info(messages)")).fetchall()}
            if "parent_id" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN parent_id INTEGER"))
            if "branch_id" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN branch_id VARCHAR(64) DEFAULT 'main'"))
            if "versions_json" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN versions_json TEXT DEFAULT '[]'"))
            if "selected_version" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN selected_version INTEGER DEFAULT 0"))

            conn.execute(text("""
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_messages USING fts5(
                    message_id UNINDEXED,
                    chat_id UNINDEXED,
                    content
                )
            """))
            conn.execute(text("""
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_documents USING fts5(
                    document_id UNINDEXED,
                    chunk_id UNINDEXED,
                    content
                )
            """))
            conn.execute(text("""
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_memories USING fts5(
                    memory_id UNINDEXED,
                    category UNINDEXED,
                    content
                )
            """))

    @contextmanager
    def session(self, *, read_only: bool = False) -> Iterator[Session]:
        # Keep the existing write ordering and SQLite connection discipline.
        concurrent_read = self.is_postgres and read_only
        with (nullcontext() if concurrent_read else self._write_lock):
            sess = self.SessionLocal()
            if self.is_postgres:
                # Only retry checkout. Never replay caller statements or commit.
                import time
                from sqlalchemy.exc import OperationalError, InterfaceError
                for attempt in range(3):
                    try:
                        sess.connection()
                        break
                    except (OperationalError, InterfaceError) as exc:
                        sess.close()
                        code = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
                        if attempt == 2 or (code and not str(code).startswith(("08", "57P0"))):
                            raise
                        time.sleep(0.25 * 2**attempt)
                        sess = self.SessionLocal()
                    except Exception:
                        sess.close()
                        raise
            try:
                if concurrent_read:
                    sess.execute(text("SET TRANSACTION READ ONLY"))
                yield sess
                sess.commit()
            except Exception:
                sess.rollback()
                raise
            finally:
                sess.close()

    def check_connection(self):
        """Retry only a read-only probe. Never replay a transaction with an unknown outcome."""
        import time
        import random
        from sqlalchemy.exc import OperationalError, InterfaceError, TimeoutError as PoolTimeout
        for attempt in range(3):
            try:
                with self.engine.connect() as conn:
                    return conn.exec_driver_sql("SELECT 1").scalar_one()==1
            except (OperationalError,InterfaceError,PoolTimeout):
                if attempt<2:
                    time.sleep(.2*2**attempt+random.random()*.1)
        return False

    def migrate_legacy_sqlite(self, legacy_path: Path) -> dict[str, Any]:
        """Reversibly import chats and messages from legacy data/chat.sqlite3."""
        legacy_path = Path(legacy_path)
        if not legacy_path.exists():
            return {"migrated": False, "reason": "legacy_db_not_found", "chats": 0, "messages": 0}

        backup_dir = self.db_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_file = backup_dir / f"{legacy_path.name}.migrated.bak"
        if not backup_file.exists():
            shutil.copy2(legacy_path, backup_file)

        src = sqlite3.connect(legacy_path)
        src.row_factory = sqlite3.Row
        imported_chats = 0
        imported_msgs = 0
        try:
            tables = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "chats" not in tables:
                return {"migrated": False, "reason": "no_chats_table", "chats": 0, "messages": 0}

            with self.session() as db:
                for row in src.execute("SELECT id, title, created_at, updated_at FROM chats").fetchall():
                    if not db.get(Chat, row["id"]):
                        db.add(Chat(
                            id=row["id"],
                            title=row["title"] or "New chat",
                            created_at=row["created_at"] or utc_now(),
                            updated_at=row["updated_at"] or utc_now(),
                        ))
                        imported_chats += 1
                if "messages" in tables:
                    for m in src.execute("SELECT id, chat_id, role, content, created_at FROM messages ORDER BY id").fetchall():
                        exists = db.execute(
                            text("SELECT 1 FROM messages WHERE chat_id=:cid AND created_at=:ts AND content=:c LIMIT 1"),
                            {"cid": m["chat_id"], "ts": m["created_at"], "c": m["content"]},
                        ).first()
                        if not exists and db.get(Chat, m["chat_id"]):
                            msg = Message(
                                chat_id=m["chat_id"],
                                role=m["role"],
                                content=m["content"],
                                created_at=m["created_at"] or utc_now(),
                            )
                            db.add(msg)
                            db.flush()
                            db.execute(
                                text("INSERT INTO fts_messages(message_id, chat_id, content) VALUES (:mid, :cid, :c)"),
                                {"mid": msg.id, "cid": msg.chat_id, "c": msg.content},
                            )
                            imported_msgs += 1
            return {
                "migrated": True,
                "backup": str(backup_file),
                "chats": imported_chats,
                "messages": imported_msgs,
            }
        finally:
            src.close()

    def index_message(self, message_id: int, chat_id: str, content: str) -> None:
        if self.is_postgres:
            return
        with self._write_lock:
            with self.engine.begin() as conn:
                conn.execute(
                    text("INSERT INTO fts_messages(message_id, chat_id, content) VALUES (:mid, :cid, :c)"),
                    {"mid": message_id, "cid": chat_id, "c": content},
                )

    def search_fts_messages(self, query: str, limit: int = 10, *, connection=None) -> list[dict[str, Any]]:
        if not query.strip():
            return []
        safe_q = " ".join(w for w in query.replace('"', " ").split() if w)
        if not safe_q:
            return []
        with (nullcontext(connection) if connection is not None else self.engine.connect()) as conn:
            if self.is_postgres:
                rows = conn.execute(
                    text(
                        "SELECT id, chat_id, content FROM messages "
                        "WHERE to_tsvector('simple', COALESCE(content, '')) @@ plainto_tsquery('simple', :q) "
                        "OR content ILIKE :like_q "
                        "ORDER BY ts_rank(to_tsvector('simple', COALESCE(content, '')), plainto_tsquery('simple', :q)) DESC, id DESC "
                        "LIMIT :lim"
                    ),
                    {"q": safe_q, "like_q": f"%{safe_q}%", "lim": limit},
                ).fetchall()
            else:
                rows = conn.execute(
                    text("SELECT message_id, chat_id, content FROM fts_messages WHERE fts_messages MATCH :q LIMIT :lim"),
                    # Quote each literal separately to preserve implicit AND without parsing FTS operators.
                    {"q": " ".join(f'"{term}"' for term in safe_q.split()), "lim": limit},
                ).fetchall()
        return [{"message_id": r[0], "chat_id": r[1], "content": r[2]} for r in rows]

    def log_audit(self, actor: str, action: str, target: str = "", status: str = "ok", detail: dict[str, Any] | None = None) -> None:
        with self.session() as db:
            db.add(AuditLog(
                actor=actor,
                action=action,
                target=target,
                status=status,
                detail_json=json.dumps(detail or {}, ensure_ascii=False),
            ))

    @staticmethod
    def _artifact_dict(row: Artifact) -> dict[str, Any]:
        return {
            "id": row.id,
            "chat_id": row.chat_id,
            "message_id": row.message_id,
            "user_id": row.user_id,
            "filename": row.filename,
            "format": row.format,
            "mime_type": row.mime_type,
            "file_size": row.file_size,
            "size_bytes": row.file_size,
            "page_count": row.page_count,
            "version": row.version,
            "status": row.status,
            "validation_status": row.validation_status,
            "parent_artifact_id": row.parent_artifact_id,
            "created_at": row.created_at,
            "download_url": f"/api/artifacts/{row.id}/download",
            "preview_url": f"/api/artifacts/{row.id}/preview",
        }

    def create_artifact(
        self,
        *,
        artifact_id: str,
        chat_id: str,
        filename: str,
        fmt: str,
        mime_type: str,
        storage_ref: str,
        user_id: str = "local-user",
        message_id: int | None = None,
        version: int = 1,
        parent_artifact_id: str | None = None,
        spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.session() as db:
            row = Artifact(
                id=artifact_id,
                chat_id=chat_id,
                message_id=message_id,
                user_id=user_id,
                filename=filename,
                format=fmt,
                mime_type=mime_type,
                storage_ref=storage_ref,
                version=version,
                status="generating",
                validation_status="pending",
                parent_artifact_id=parent_artifact_id,
                spec_json=json.dumps(spec or {}, ensure_ascii=False),
            )
            db.add(row)
            db.flush()
            return self._artifact_dict(row)

    def update_artifact(self, artifact_id: str, **fields: Any) -> dict[str, Any] | None:
        with self.session() as db:
            row = db.get(Artifact, artifact_id)
            if not row:
                return None
            for k, v in fields.items():
                if k == "spec" and isinstance(v, dict):
                    row.spec_json = json.dumps(v, ensure_ascii=False)
                elif hasattr(row, k):
                    setattr(row, k, v)
            db.flush()
            return self._artifact_dict(row)

    def get_artifact(self, artifact_id: str, user_id: str | None = None, include_internal: bool = False) -> dict[str, Any] | None:
        with self.session() as db:
            row = db.get(Artifact, artifact_id)
            if not row:
                return None
            if user_id and row.user_id != user_id:
                return None
            out = self._artifact_dict(row)
            if include_internal:
                out["storage_ref"] = row.storage_ref
                try:
                    out["spec"] = json.loads(row.spec_json or "{}")
                except Exception:
                    out["spec"] = {}
            return out

    def list_chat_artifacts(self, chat_id: str, user_id: str | None = None) -> list[dict[str, Any]]:
        with self.session() as db:
            q = db.query(Artifact).filter(Artifact.chat_id == chat_id)
            if user_id:
                q = q.filter(Artifact.user_id == user_id)
            rows = q.order_by(Artifact.created_at.asc()).all()
            return [self._artifact_dict(r) for r in rows]

    def list_message_artifacts(self, message_ids: list[int], *, session=None) -> dict[int, list[dict[str, Any]]]:
        if not message_ids:
            return {}
        with (nullcontext(session) if session is not None else self.session(read_only=True)) as db:
            rows = db.query(Artifact).filter(
                Artifact.message_id.in_(message_ids),
                Artifact.status == "ready",
            ).order_by(Artifact.created_at.asc()).all()
            grouped: dict[int, list[dict[str, Any]]] = {}
            for r in rows:
                if r.message_id is not None:
                    grouped.setdefault(r.message_id, []).append(self._artifact_dict(r))
            return grouped

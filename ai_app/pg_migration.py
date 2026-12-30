"""Idempotent SQLite-to-PostgreSQL migration and reconciliation utility."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

from .database import Base

# Dependency-ordered tables
MIGRATION_TABLES = (
    "projects",
    "chats",
    "project_sources",
    "messages",
    "message_feedback",
    "documents",
    "document_chunks",
    "memories",
    "agent_tasks",
    "task_checkpoints",
    "generated_images",
    "settings",
    "audit_logs",
)

SERIAL_TABLES = (
    ("messages", "id"),
    ("message_feedback", "id"),
    ("document_chunks", "id"),
    ("task_checkpoints", "id"),
    ("audit_logs", "id"),
)

_TEST_CHAT_PAT = re.compile(
    r"^(?:MATH|LOGIC|CODE|CTX|INST|ARCH|PE|LANG|HAL|COMP)-\d{2}$"
    r"|^Held-Out |^Eval \d+ App|^Live E2E$|^Acceptance Test "
    r"|^E\d+\s|^bench-|^V3 Test Chat$|^stress-\d+$|^baseline-\d+$|^after-\d+$"
    r"|^ThinkFrame AI V3 — Automated Intelligence"
)


def backup_sqlite_with_wal(sqlite_path: Path, backup_dir: Path) -> dict[str, Any]:
    """Create a consistent SQLite backup including WAL-committed data and verify integrity."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = backup_dir / f"{sqlite_path.stem}.pre_pg_{ts}.sqlite3"
    src = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(dest))
    try:
        src.backup(dst)
        integrity = dst.execute("PRAGMA integrity_check").fetchone()[0]
        counts = {
            t: int(dst.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            for t in MIGRATION_TABLES
            if dst.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
        }
    finally:
        dst.close()
        src.close()
    if integrity != "ok":
        raise RuntimeError(f"SQLite backup integrity check failed: {integrity}")
    return {"backup_path": str(dest), "timestamp": ts, "integrity": integrity, "counts": counts}


def migrate_sqlite_to_postgres(
    sqlite_path: Path,
    pg_url: str,
    *,
    exclude_test_records: bool = True,
) -> dict[str, Any]:
    """Idempotently migrate SQLite data into PostgreSQL in dependency order and reconcile counts."""
    if not pg_url.startswith("postgresql"):
        raise ValueError("Target URL must be a PostgreSQL connection string.")

    src = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    pg_engine = create_engine(pg_url, pool_pre_ping=True, future=True)
    Base.metadata.create_all(pg_engine)

    excluded_chat_ids: set[str] = set()
    if exclude_test_records:
        for r in src.execute("SELECT id, title FROM chats").fetchall():
            if _TEST_CHAT_PAT.match(r["title"] or ""):
                excluded_chat_ids.add(r["id"])

    report: dict[str, Any] = {
        "source": str(sqlite_path),
        "excluded_test_chats": len(excluded_chat_ids),
        "tables": {},
        "failed_records": [],
        "reconciled": True,
    }

    try:
        with pg_engine.begin() as pg_conn:
            for tbl in MIGRATION_TABLES:
                exists = src.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
                ).fetchone()
                if not exists:
                    continue

                rows = [dict(r) for r in src.execute(f"SELECT * FROM {tbl}").fetchall()]
                if excluded_chat_ids:
                    if tbl == "chats":
                        rows = [r for r in rows if r["id"] not in excluded_chat_ids]
                    elif "chat_id" in (rows[0] if rows else {}):
                        rows = [r for r in rows if r.get("chat_id") not in excluded_chat_ids]

                src_count = len(rows)
                if src_count > 0:
                    cols = list(rows[0].keys())
                    col_list = ", ".join(cols)
                    val_list = ", ".join(f":{c}" for c in cols)
                    # Convert SQLite integer booleans (0/1) for boolean columns
                    bool_cols = {
                        c.name
                        for c in Base.metadata.tables[tbl].columns
                        if str(c.type).upper().startswith("BOOLEAN")
                    }
                    stmt = text(f"INSERT INTO {tbl} ({col_list}) VALUES ({val_list}) ON CONFLICT DO NOTHING")
                    valid_chat_ids = {
                        row[0] for row in pg_conn.execute(text("SELECT id FROM chats")).fetchall()
                    } if "chat_id" in cols else set()
                    for r in rows:
                        for bc in bool_cols:
                            if bc in r and r[bc] is not None:
                                r[bc] = bool(r[bc])
                        if "chat_id" in r and r["chat_id"] and r["chat_id"] not in valid_chat_ids:
                            if Base.metadata.tables[tbl].columns["chat_id"].nullable:
                                r["chat_id"] = None
                        try:
                            with pg_conn.begin_nested():
                                pg_conn.execute(stmt, r)
                        except Exception as exc:
                            report["failed_records"].append({"table": tbl, "error": str(exc)[:200]})

                dst_count = int(pg_conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar() or 0)
                match = dst_count >= src_count and not any(f["table"] == tbl for f in report["failed_records"])
                if not match:
                    report["reconciled"] = False
                report["tables"][tbl] = {"source": src_count, "destination": dst_count, "ok": match}

            for tbl, col in SERIAL_TABLES:
                pg_conn.execute(
                    text(
                        f"SELECT setval(pg_get_serial_sequence(:t, :c), "
                        f"COALESCE((SELECT MAX({col}) FROM {tbl}), 1), true)"
                    ),
                    {"t": tbl, "c": col},
                )
    finally:
        src.close()
        pg_engine.dispose()

    return report

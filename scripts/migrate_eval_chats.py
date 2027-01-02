"""Safely migrate provenance-confirmed evaluation conversations to classification='evaluation'."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_app.config import CONFIG, DATA_DIR
from ai_app.database import Chat, DatabaseManager, Message


def load_eval_provenance() -> dict[str, set[str]]:
    """Map evaluation scenario IDs to their exact first-turn prompts from eval datasets."""
    provenance: dict[str, set[str]] = {}
    eval_file = Path("data/eval/eval_500.jsonl")
    if eval_file.exists():
        for ln in eval_file.read_text(encoding="utf-8-sig").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            eid = str(row["id"])
            prompts = provenance.setdefault(eid, set())
            if row.get("prompt"):
                prompts.add(row["prompt"].strip())
            for h in row.get("history") or []:
                if h.get("role") == "user" and h.get("content"):
                    prompts.add(h["content"].strip())
                    break
    return provenance


def migrate_confirmed_eval_chats(*, dry_run: bool = True) -> dict[str, Any]:
    provenance = load_eval_provenance()
    db = DatabaseManager(CONFIG.db_path)
    confirmed: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    with db.session() as sess:
        candidates = (
            sess.query(Chat)
            .filter(Chat.title.ilike("eval-%"), (Chat.classification == "user") | (Chat.classification.is_(None)))
            .all()
        )
        for c in candidates:
            eid = c.title[5:] if c.title.lower().startswith("eval-") else ""
            first_user = (
                sess.query(Message)
                .filter(Message.chat_id == c.id, Message.role == "user")
                .order_by(Message.id.asc())
                .first()
            )
            first_text = (first_user.content or "").strip() if first_user else ""
            if eid in provenance and first_text and first_text in provenance[eid]:
                confirmed.append({
                    "id": c.id,
                    "title": c.title,
                    "previous_classification": c.classification or "user",
                    "created_at": c.created_at or "",
                })
                if not dry_run:
                    c.classification = "evaluation"
            else:
                skipped.append({"id": c.id, "title": c.title, "reason": "unconfirmed_provenance"})

        backup_path = ""
        if confirmed and not dry_run:
            backup_dir = DATA_DIR / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            bp = backup_dir / f"eval_classification_migration_{ts}.json"
            with bp.open("x", encoding="utf-8") as backup:
                json.dump({"migrated": confirmed, "skipped": skipped}, backup, indent=2)
                backup.flush()
                os.fsync(backup.fileno())
            backup_path = str(bp)

    return {"confirmed_count": len(confirmed), "skipped_count": len(skipped), "backup_path": backup_path}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    res = migrate_confirmed_eval_chats(dry_run=not parser.parse_args().apply)
    print(json.dumps(res, indent=2))

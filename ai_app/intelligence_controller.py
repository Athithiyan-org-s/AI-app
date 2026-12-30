"""Centralized intelligence failure classification and PostgreSQL run telemetry."""
from __future__ import annotations

import json
import uuid
from typing import Any

from .database import DatabaseManager, IntelligenceRun, utc_now


def classify_failure(issues: list[str], stream_error: bool = False) -> str:
    if stream_error:
        return "stream_error"
    if not issues:
        return "ok"
    joined = " ".join(issues).lower()
    if "math" in joined or "calculation" in joined or "arithmetic" in joined:
        return "math_error"
    if "logic" in joined or "constraint" in joined:
        return "logic_error"
    if "python_syntax" in joined or "placeholder" in joined or "missing_requested_symbols" in joined:
        return "incomplete_code"
    if "missing_subtask" in joined or "section" in joined:
        return "missing_section"
    if "language" in joined or "tamil" in joined:
        return "language_mismatch"
    if "json" in joined or "sentence" in joined or "word" in joined or "forbidden" in joined or "heading" in joined:
        return "format_violation"
    if "unsupported" in joined or "fabricat" in joined:
        return "unsupported_claim"
    return "validation_failure"


def record_intelligence_run(
    db: DatabaseManager,
    *,
    chat_id: str = "",
    category: str = "",
    primary_intent: str = "",
    model_role: str = "instruct",
    subtasks_count: int = 1,
    tools_used: list[str] | None = None,
    validation_ok: bool = True,
    issues: list[str] | None = None,
    correction_attempts: int = 0,
    duration_ms: int = 0,
    stream_error: bool = False,
) -> None:
    """Persist privacy-safe routing, validation, and failure classification telemetry."""
    try:
        iss = list(issues or [])
        run = IntelligenceRun(
            id=f"irun_{uuid.uuid4().hex[:12]}",
            chat_id=chat_id or "",
            category=category or "",
            primary_intent=primary_intent or "",
            model_role=model_role or "instruct",
            subtasks_count=max(1, int(subtasks_count)),
            tools_used_json=json.dumps(list(tools_used or [])),
            validation_ok=bool(validation_ok),
            failure_class=classify_failure(iss, stream_error=stream_error),
            issues_json=json.dumps(iss[:12]),
            correction_attempts=int(correction_attempts),
            duration_ms=int(duration_ms),
            created_at=utc_now(),
        )
        with db.session() as s:
            s.add(run)
            s.commit()
    except Exception:
        pass

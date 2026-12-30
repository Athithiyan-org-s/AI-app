"""
User Feedback and Correction System for ThinkFrame AI.

Supports feedback collection, correction tracking, and export for fine-tuning.
"""

from __future__ import annotations
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from .config import Config


class FeedbackType(Enum):
    HELPFUL = "helpful"
    NOT_HELPFUL = "not_helpful"
    INCORRECT = "incorrect"
    INCOMPLETE = "incomplete"
    POOR_FORMAT = "poor_format"
    WRONG_LANGUAGE = "wrong_language"
    TOO_SHORT = "too_short"
    TOO_DETAILED = "too_detailed"


class CorrectionType(Enum):
    FACTUAL = "factual"
    FORMAT = "format"
    COMPLETENESS = "completeness"
    LANGUAGE = "language"
    STYLE = "style"
    OTHER = "other"


@dataclass
class Feedback:
    id: str
    response_id: str
    user_id: str
    feedback_type: FeedbackType
    comment: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Correction:
    id: str
    response_id: str
    user_id: str
    original_text: str
    corrected_text: str
    correction_type: CorrectionType
    explanation: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    verified: bool = False


@dataclass
class FeedbackStats:
    total_feedback: int
    by_type: Dict[str, int]
    helpful_ratio: float
    total_corrections: int
    verified_corrections: int


class FeedbackSystem:
    """
    Manages user feedback and corrections for continuous improvement.
    """

    def __init__(
        self,
        config: Config,
        db_path: Optional[Path] = None,
    ):
        self.config = config
        self.db_path = db_path or Path(__file__).resolve().parent.parent / "feedback.sqlite3"
        self._lock = threading.RLock()
        self._init_database()

    def _init_database(self) -> None:
        """Initialize feedback database."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    response_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    feedback_type TEXT NOT NULL,
                    comment TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS corrections (
                    id TEXT PRIMARY KEY,
                    response_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    original_text TEXT NOT NULL,
                    corrected_text TEXT NOT NULL,
                    correction_type TEXT NOT NULL,
                    explanation TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_response ON feedback(response_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_corrections_response ON corrections(response_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_user ON feedback(user_id)
            """)
            conn.commit()
            conn.close()

    def submit_feedback(
        self,
        response_id: str,
        user_id: str,
        feedback_type: FeedbackType,
        comment: str = "",
        metadata: Dict[str, Any] = None,
    ) -> Feedback:
        """Submit feedback for a response."""
        feedback = Feedback(
            id=f"fb_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            response_id=response_id,
            user_id=user_id,
            feedback_type=feedback_type,
            comment=comment,
            metadata=metadata or {},
        )

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("""
                INSERT INTO feedback (id, response_id, user_id, feedback_type, comment, timestamp, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                feedback.id,
                feedback.response_id,
                feedback.user_id,
                feedback.feedback_type.value,
                feedback.comment,
                feedback.timestamp.isoformat(),
                json.dumps(feedback.metadata),
            ))
            conn.commit()
            conn.close()

        return feedback

    def submit_correction(
        self,
        response_id: str,
        user_id: str,
        original_text: str,
        corrected_text: str,
        correction_type: CorrectionType,
        explanation: str = "",
    ) -> Correction:
        """Submit a correction for a response."""
        correction = Correction(
            id=f"corr_{int(datetime.now(timezone.utc).timestamp() * 1000)}",
            response_id=response_id,
            user_id=user_id,
            original_text=original_text,
            corrected_text=corrected_text,
            correction_type=correction_type,
            explanation=explanation,
        )

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("""
                INSERT INTO corrections (id, response_id, user_id, original_text, corrected_text, correction_type, explanation, timestamp, verified)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                correction.id,
                correction.response_id,
                correction.user_id,
                correction.original_text,
                correction.corrected_text,
                correction.correction_type.value,
                correction.explanation,
                correction.timestamp.isoformat(),
                1 if correction.verified else 0,
            ))
            conn.commit()
            conn.close()

        return correction

    def get_feedback_for_response(self, response_id: str) -> List[Feedback]:
        """Get all feedback for a specific response."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            rows = conn.execute("SELECT * FROM feedback WHERE response_id=?", (response_id,)).fetchall()
            conn.close()

        return [self._row_to_feedback(row) for row in rows]

    def get_corrections_for_response(self, response_id: str) -> List[Correction]:
        """Get all corrections for a specific response."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            rows = conn.execute("SELECT * FROM corrections WHERE response_id=?", (response_id,)).fetchall()
            conn.close()

        return [self._row_to_correction(row) for row in rows]

    def get_user_feedback(self, user_id: str, limit: int = 100) -> List[Feedback]:
        """Get feedback submitted by a user."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            rows = conn.execute(
                "SELECT * FROM feedback WHERE user_id=? ORDER BY timestamp DESC LIMIT ?",
                (user_id, limit)
            ).fetchall()
            conn.close()

        return [self._row_to_feedback(row) for row in rows]

    def get_user_corrections(self, user_id: str, limit: int = 100) -> List[Correction]:
        """Get corrections submitted by a user."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            rows = conn.execute(
                "SELECT * FROM corrections WHERE user_id=? ORDER BY timestamp DESC LIMIT ?",
                (user_id, limit)
            ).fetchall()
            conn.close()

        return [self._row_to_correction(row) for row in rows]

    def verify_correction(self, correction_id: str, verified: bool = True) -> bool:
        """Mark a correction as verified (for fine-tuning export)."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute(
                "UPDATE corrections SET verified=? WHERE id=?",
                (1 if verified else 0, correction_id)
            )
            conn.commit()
            updated = cursor.rowcount > 0
            conn.close()
        return updated

    def get_stats(self, user_id: str = None) -> FeedbackStats:
        """Get feedback statistics."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)

            if user_id:
                cursor = conn.execute("SELECT COUNT(*) FROM feedback WHERE user_id=?", (user_id,))
                cursor2 = conn.execute("SELECT COUNT(*) FROM corrections WHERE user_id=?", (user_id,))
            else:
                cursor = conn.execute("SELECT COUNT(*) FROM feedback")
                cursor2 = conn.execute("SELECT COUNT(*) FROM corrections")

            total_feedback = cursor.fetchone()[0]
            total_corrections = cursor2.fetchone()[0]

            cursor = conn.execute("SELECT feedback_type, COUNT(*) FROM feedback GROUP BY feedback_type")
            by_type = {row[0]: row[1] for row in cursor.fetchall()}

            helpful = by_type.get("helpful", 0)
            not_helpful = by_type.get("not_helpful", 0)
            helpful_ratio = helpful / (helpful + not_helpful) if (helpful + not_helpful) > 0 else 0.0

            cursor = conn.execute("SELECT COUNT(*) FROM corrections WHERE verified=1")
            verified_corrections = cursor.fetchone()[0]

            conn.close()

        return FeedbackStats(
            total_feedback=total_feedback,
            by_type=by_type,
            helpful_ratio=helpful_ratio,
            total_corrections=total_corrections,
            verified_corrections=verified_corrections,
        )

    def export_for_finetuning(
        self,
        only_verified: bool = True,
        min_helpful_ratio: float = 0.0,
        format: str = "jsonl",
    ) -> List[Dict[str, Any]]:
        """
        Export feedback and corrections for supervised fine-tuning.

        Args:
            only_verified: Only include verified corrections
            min_helpful_ratio: Minimum helpful ratio for responses
            format: Export format (jsonl, json, csv)

        Returns:
            List of training examples
        """
        with self._lock:
            conn = sqlite3.connect(self.db_path)

            # Get verified corrections with context
            query = """
                SELECT c.*, f.feedback_type, f.comment
                FROM corrections c
                LEFT JOIN feedback f ON c.response_id = f.response_id
                WHERE 1=1
            """
            params = []

            if only_verified:
                query += " AND c.verified = 1"

            rows = conn.execute(query, params).fetchall()
            conn.close()

        examples = []
        for row in rows:
            correction = self._row_to_correction(row)
            feedback_type = row[8] if len(row) > 8 else None
            feedback_comment = row[9] if len(row) > 9 else ""

            example = {
                "input": correction.original_text,
                "output": correction.corrected_text,
                "correction_type": correction.correction_type.value,
                "explanation": correction.explanation,
                "feedback_type": feedback_type,
                "feedback_comment": feedback_comment,
                "timestamp": correction.timestamp.isoformat(),
            }
            examples.append(example)

        return examples

    def export_to_file(
        self,
        filepath: Path,
        only_verified: bool = True,
        format: str = "jsonl",
    ) -> int:
        """Export feedback data to file for fine-tuning."""
        examples = self.export_for_finetuning(only_verified=only_verified)

        with open(filepath, "w", encoding="utf-8") as f:
            if format == "jsonl":
                for ex in examples:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            elif format == "json":
                json.dump(examples, f, ensure_ascii=False, indent=2)
            elif format == "csv":
                import csv
                if examples:
                    writer = csv.DictWriter(f, fieldnames=examples[0].keys())
                    writer.writeheader()
                    writer.writerows(examples)

        return len(examples)

    def get_recent_corrections(self, hours: int = 24, limit: int = 50) -> List[Correction]:
        """Get recent corrections for review."""
        cutoff = datetime.now(timezone.utc).timestamp() - (hours * 3600)

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            rows = conn.execute(
                "SELECT * FROM corrections WHERE strftime('%s', timestamp) > ? ORDER BY timestamp DESC LIMIT ?",
                (cutoff, limit)
            ).fetchall()
            conn.close()

        return [self._row_to_correction(row) for row in rows]

    def delete_feedback(self, feedback_id: str) -> bool:
        """Delete feedback (GDPR/privacy compliance)."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute("DELETE FROM feedback WHERE id=?", (feedback_id,))
            conn.commit()
            deleted = cursor.rowcount > 0
            conn.close()
        return deleted

    def delete_correction(self, correction_id: str) -> bool:
        """Delete correction."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute("DELETE FROM corrections WHERE id=?", (correction_id,))
            conn.commit()
            deleted = cursor.rowcount > 0
            conn.close()
        return deleted

    def _row_to_feedback(self, row: Tuple) -> Feedback:
        return Feedback(
            id=row[0],
            response_id=row[1],
            user_id=row[2],
            feedback_type=FeedbackType(row[3]),
            comment=row[4],
            timestamp=datetime.fromisoformat(row[5]),
            metadata=json.loads(row[6]) if row[6] else {},
        )

    def _row_to_correction(self, row: Tuple) -> Correction:
        return Correction(
            id=row[0],
            response_id=row[1],
            user_id=row[2],
            original_text=row[3],
            corrected_text=row[4],
            correction_type=CorrectionType(row[5]),
            explanation=row[6],
            timestamp=datetime.fromisoformat(row[7]),
            verified=bool(row[8]),
        )
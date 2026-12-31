"""CPU-only local sentence-transformers embedding service and async PostgreSQL/pgvector backfill worker."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import text

from .config import CONFIG

log = logging.getLogger(__name__)

DEFAULT_EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBED_DIM = 384


def _format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class EmbeddingService:
    """Thread-safe, CPU-only embedding generator with background pgvector backfill."""

    def __init__(self, db: Any, is_engine_busy: Callable[[], bool] | None = None):
        self.db = db
        self._is_engine_busy = is_engine_busy or (lambda: False)
        self._lock = threading.Lock()
        self._model: Any = None
        self._model_name: str = DEFAULT_EMBED_MODEL_ID
        self._dim: int = DEFAULT_EMBED_DIM
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker: threading.Thread | None = None
        self.stats: dict[str, Any] = {
            "model": self._model_name,
            "dim": self._dim,
            "status": "idle",
            "processed_docs": 0,
            "processed_memories": 0,
            "processed_messages": 0,
            "failed": 0,
            "last_error": "",
        }

    def _resolve_model_source(self) -> str:
        local_dir = CONFIG.hf_root / "embeddings" / "sentence-transformers__all-MiniLM-L6-v2"
        if local_dir.exists() and any(local_dir.iterdir()):
            return str(local_dir)
        return CONFIG.default_embed_repo

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import SentenceTransformer

            src = self._resolve_model_source()
            # Always force CPU so 4 GB RTX 3050 VRAM stays dedicated to llama.cpp inference
            model = SentenceTransformer(src, device="cpu", local_files_only=True, trust_remote_code=False)
            dim = model.get_sentence_embedding_dimension()
            if isinstance(dim, int) and dim > 0:
                self._dim = dim
                self.stats["dim"] = dim
            self._model = model
            return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        clean = [(t or "").strip()[:2000] for t in texts]
        if not clean:
            return []
        model = self._ensure_model()
        vecs = model.encode(clean, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    def embed_one(self, query: str) -> list[float] | None:
        q = (query or "").strip()
        if not q:
            return None
        res = self.embed_texts([q])
        return res[0] if res else None

    def start_background_worker(self) -> None:
        if not getattr(self.db, "is_postgres", False):
            return
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_loop, name="tf-embed-worker", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def trigger_backfill(self) -> None:
        self._wake_event.set()

    def _has_pgvector(self) -> bool:
        try:
            with self.db.engine.connect() as conn:
                return bool(conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).first())
        except Exception:
            return False

    def backfill_once(self, batch_size: int = 16) -> int:
        """Process one bounded batch of unembedded rows across document_chunks, memories, and messages."""
        if not getattr(self.db, "is_postgres", False) or not self._has_pgvector():
            return 0
        if self._is_engine_busy():
            return 0

        total_done = 0
        targets = (
            ("document_chunks", "id", "content", "processed_docs"),
            ("memories", "id", "content", "processed_memories"),
            ("messages", "id", "content", "processed_messages"),
        )
        for table, pk, col, stat_key in targets:
            if self._stop_event.is_set() or self._is_engine_busy():
                break
            try:
                with self.db.engine.connect() as conn:
                    rows = conn.execute(
                        text(
                            f"SELECT {pk}, {col} FROM {table} "
                            f"WHERE (embedding IS NULL OR embedding_model != :m) "
                            f"AND COALESCE(LENGTH(TRIM({col})), 0) >= 8 "
                            f"LIMIT :lim"
                        ),
                        {"m": self._model_name, "lim": batch_size},
                    ).fetchall()
                if not rows:
                    continue
                vecs = self.embed_texts([r[1] for r in rows])
                with self.db.engine.begin() as conn:
                    for (row_id, source), vec in zip(rows, vecs):
                        conn.execute(
                            text(
                                f"UPDATE {table} SET embedding = CAST(:v AS vector), embedding_model = :m "
                                f"WHERE {pk} = :id AND {col} = :source"
                            ),
                            {"v": _format_pgvector(vec), "m": self._model_name, "id": row_id, "source": source},
                        )
                self.stats[stat_key] += len(rows)
                total_done += len(rows)
            except Exception as exc:
                self.stats["failed"] += 1
                self.stats["last_error"] = str(exc)[:200]
                log.warning("Embedding backfill error on %s: %s", table, exc)
        return total_done

    def _run_loop(self) -> None:
        # Initial delay so startup and model warm-up stay fast
        self._stop_event.wait(4.0)
        while not self._stop_event.is_set():
            if self._is_engine_busy():
                self.stats["status"] = "paused_for_inference"
                self._stop_event.wait(2.0)
                continue
            self.stats["status"] = "running"
            done = self.backfill_once(batch_size=16)
            if done == 0:
                self.stats["status"] = "idle"
                self._wake_event.wait(timeout=30.0)
                self._wake_event.clear()
            else:
                self._stop_event.wait(0.25)

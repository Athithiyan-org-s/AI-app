"""Document intelligence, chunking, FTS5 + relevance-filtered retrieval, and isolated memory."""
from __future__ import annotations

import csv
import logging
import threading
import zipfile
from urllib.parse import urlsplit
import re
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import text

from .config import AppConfig, CONFIG
from .database import DatabaseManager, DocumentChunk, DocumentRecord, MemoryItem, utc_now

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "can", "shall", "for", "from", "with",
    "without", "about", "into", "onto", "upon", "of", "in", "on", "at", "to",
    "by", "as", "or", "and", "but", "not", "no", "nor", "if", "then", "else",
    "when", "where", "why", "how", "what", "which", "who", "whom", "whose",
    "this", "that", "these", "those", "my", "your", "our", "their", "his",
    "her", "its", "me", "you", "us", "them", "i", "we", "he", "she", "it",
    "they", "give", "get", "make", "create", "build", "write", "generate",
    "explain", "tell", "show", "help", "please", "kindly", "detailed",
    "detail", "prompt", "app", "application", "development", "develop",
    "code", "program", "software", "project", "use", "using", "used",
    "new", "best", "good", "like", "want", "need", "some", "any", "all",
    "more", "most", "only", "just", "step", "steps", "example", "examples",
    "hello", "hi", "hey", "thanks", "thank", "okay", "ok", "yes", "no",
})


def _extract_meaningful_tokens(text_val: str) -> list[str]:
    raw_tokens = re.findall(r"[A-Za-z0-9_]+|[\u0B80-\u0BFF]+", (text_val or "").lower())
    seen: set[str] = set()
    out: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2:
            continue
        if tok.isascii() and tok in _STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def extract_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".html", ".css", ".sql", ".ps1", ".yaml", ".yml"):
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".csv":
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i > 2000:
                    break
                rows.append(" | ".join(row))
        return "\n".join(rows)
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages[:100])
    if ext == ".docx":
        from docx import Document
        doc = Document(str(path))
        from docx.table import Table
        parts = []
        for item in doc.iter_inner_content():
            if isinstance(item,Table):
                parts.extend(" | ".join(cell.text for cell in row.cells) for row in item.rows)
            elif item.text.strip():
                parts.append(item.text)
        return "\n".join(parts)
    if ext == ".pptx":
        from pptx import Presentation
        deck = Presentation(str(path))
        parts = []
        for index, slide in enumerate(deck.slides, 1):
            lines = []
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text.strip():
                    lines.append(shape.text)
                elif shape.has_table:
                    lines.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
            if lines:
                parts.append(f"Slide {index}:\n" + "\n".join(lines))
        return "\n\n".join(parts)
    if ext in (".xlsx", ".xls"):
        try:
            import pandas as pd
            dfs = pd.read_excel(path, sheet_name=None)
            parts = []
            for sheet, df in dfs.items():
                parts.append(f"## Sheet: {sheet}\n" + df.head(500).to_csv(index=False))
            return "\n\n".join(parts)
        except Exception as exc:
            return f"[XLSX extraction failed: {exc}]"
    return path.read_text(encoding="utf-8", errors="ignore")[:100_000]


def chunk_text(text_content: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    clean = (text_content or "").strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    n = len(clean)
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(clean[start:end])
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks


def search_evidence(results):
    """Format bounded, distinct search snippets as untrusted evidence."""
    seen, lines = set(), []
    for row in results[:16]:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url") or "").strip().split("#", 1)[0]
        if len(url) > 2048 or re.search(r"[\s\x00-\x1f\\<>]", url):
            continue
        try:
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
                continue
            key = (parts.scheme, parts.hostname, parts.port, parts.path or "/", parts.query)
        except ValueError:
            continue
        snippet = " ".join(str(row.get("snippet") or "").split())[:600]
        if not snippet or key in seen:
            continue
        seen.add(key)
        title = " ".join(str(row.get("title") or parts.hostname).split())[:140]
        lines.append(f"- {title} <{url}> {snippet}")
        if len(lines) == 4:
            break
    return "\n".join(lines)


class KnowledgeManager:
    def __init__(self, db: DatabaseManager, config: AppConfig = CONFIG, embedder: Any = None):
        self.db = db
        self.config = config
        self.embedder = embedder
        self._ingest_lock = threading.Lock()

    def ingest_document(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        project_id: str | None = None,
        mime_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name or len(safe_name) > 180 or re.search(r'[<>:"|?*\x00-\x1f]', safe_name):
            raise ValueError("Invalid document name.")
        with self._ingest_lock:
            with self.db.session() as sess:
                candidates = sess.query(DocumentRecord).filter_by(
                    project_id=project_id, filename=safe_name, size_bytes=len(raw_bytes)
                )
                for rec in candidates:
                    path = Path(rec.storage_path)
                    if path.is_file() and path.read_bytes() == raw_bytes:
                        count = sess.query(DocumentChunk).filter_by(document_id=rec.id).count()
                        if count:
                            return {"id": rec.id, "filename": safe_name, "size_bytes": len(raw_bytes),
                                    "chunks": count, "summary": rec.summary, "reused": True}
            doc_id = uuid.uuid4().hex
            path = self.config.uploads_dir / f"{doc_id}_{safe_name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                path.write_bytes(raw_bytes)
                if path.suffix.lower() in (".docx", ".xlsx", ".pptx"):
                    with zipfile.ZipFile(path) as archive:
                        if sum(i.file_size for i in archive.infolist()) > 64 * 1024 * 1024:
                            raise ValueError("Expanded document exceeds 64 MB.")
                try:
                    extracted = extract_text_from_file(path).strip()
                except Exception as exc:
                    raise ValueError("Document extraction failed.") from exc
                if not extracted or extracted.startswith("[XLSX extraction failed:") or "\x00" in extracted:
                    raise ValueError("No readable text found. Try a text or CSV export.")
                return self._index_document(doc_id, project_id, safe_name, mime_type, raw_bytes, path, extracted)
            except zipfile.BadZipFile as exc:
                path.unlink(missing_ok=True)
                raise ValueError("Invalid document archive.") from exc
            except Exception:
                path.unlink(missing_ok=True)
                raise

    def _index_document(self, doc_id, project_id, safe_name, mime_type, raw_bytes, save_path, extracted):
        chunks = chunk_text(extracted)
        summary = extracted[:500].strip()

        with self.db.session() as sess:
            rec = DocumentRecord(
                id=doc_id,
                project_id=project_id,
                filename=safe_name,
                mime_type=mime_type,
                size_bytes=len(raw_bytes),
                storage_path=str(save_path),
                extracted_text=extracted[:200_000],
                summary=summary,
            )
            sess.add(rec)
            sess.flush()

            for idx, ch in enumerate(chunks):
                chunk_row = DocumentChunk(
                    document_id=doc_id,
                    chunk_index=idx,
                    content=ch,
                )
                sess.add(chunk_row)
                sess.flush()
                if not getattr(self.db, "is_postgres", False):
                    sess.execute(
                        text("INSERT INTO fts_documents(document_id, chunk_id, content) VALUES (:did, :cid, :c)"),
                        {"did": doc_id, "cid": chunk_row.id, "c": ch},
                    )

        if self.embedder is not None:
            try:
                self.embedder.trigger_backfill()
            except Exception:
                logging.getLogger(__name__).exception("Document indexed, embedding backfill deferred")
        return {
            "id": doc_id,
            "filename": safe_name,
            "size_bytes": len(raw_bytes),
            "chunks": len(chunks),
            "summary": summary,
        }

    def search_documents(
        self,
        query: str,
        limit: int = 8,
        project_id: str | None = None,
    ) -> list[dict[str, Any]]:
        tokens = _extract_meaningful_tokens(query)
        if not tokens:
            # Fallback to raw non-punctuation terms for direct API callers searching short tokens like "FTS5"
            tokens = [w for w in "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in (query or "")).split() if len(w) >= 2]
        if not tokens:
            return []
        or_q = " OR ".join(f'"{t}"' for t in tokens[:10])
        with self.db.engine.connect() as conn:
            try:
                if getattr(self.db, "is_postgres", False):
                    pg_q = " | ".join(re.sub(r"[^a-zA-Z0-9\u0B80-\u0BFF]", "", t) for t in tokens[:10] if t)
                    if not pg_q:
                        return []
                    if project_id:
                        rows = conn.execute(
                            text(
                                "SELECT dc.document_id, dc.id, dc.content, doc.filename, doc.project_id "
                                "FROM document_chunks dc JOIN documents doc ON doc.id = dc.document_id "
                                "WHERE to_tsvector('simple', COALESCE(dc.content, '')) @@ to_tsquery('simple', :q) "
                                "AND (doc.project_id = :pid OR doc.project_id IS NULL) "
                                "ORDER BY ts_rank(to_tsvector('simple', COALESCE(dc.content, '')), to_tsquery('simple', :q)) DESC LIMIT :lim"
                            ),
                            {"q": pg_q, "pid": project_id, "lim": limit * 2},
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            text(
                                "SELECT dc.document_id, dc.id, dc.content, doc.filename, doc.project_id "
                                "FROM document_chunks dc JOIN documents doc ON doc.id = dc.document_id "
                                "WHERE to_tsvector('simple', COALESCE(dc.content, '')) @@ to_tsquery('simple', :q) "
                                "AND doc.project_id IS NULL "
                                "ORDER BY ts_rank(to_tsvector('simple', COALESCE(dc.content, '')), to_tsquery('simple', :q)) DESC LIMIT :lim"
                            ),
                            {"q": pg_q, "lim": limit * 2},
                        ).fetchall()
                elif project_id:
                    rows = conn.execute(
                        text(
                            "SELECT d.document_id, d.chunk_id, d.content, doc.filename, doc.project_id "
                            "FROM fts_documents d JOIN documents doc ON doc.id = d.document_id "
                            "WHERE fts_documents MATCH :q AND (doc.project_id = :pid OR doc.project_id IS NULL) "
                            "ORDER BY rank LIMIT :lim"
                        ),
                        {"q": or_q, "pid": project_id, "lim": limit * 2},
                    ).fetchall()
                else:
                    rows = conn.execute(
                        text(
                            "SELECT d.document_id, d.chunk_id, d.content, doc.filename, doc.project_id "
                            "FROM fts_documents d JOIN documents doc ON doc.id = d.document_id "
                            "WHERE fts_documents MATCH :q AND doc.project_id IS NULL "
                            "ORDER BY rank LIMIT :lim"
                        ),
                        {"q": or_q, "lim": limit * 2},
                    ).fetchall()
            except Exception:
                rows = []

        seen_content: set[str] = set()
        results: list[dict[str, Any]] = []
        for r in rows:
            norm = re.sub(r"\s+", " ", (r[2] or "").strip().lower())
            if not norm or norm in seen_content:
                continue
            seen_content.add(norm)
            results.append({
                "document_id": r[0],
                "chunk_id": r[1],
                "content": r[2],
                "filename": r[3],
                "project_id": r[4],
            })
            if len(results) >= limit:
                break

        # Reciprocal rank fusion keeps lexical and semantic matches comparable.
        scores = {row["chunk_id"]: 1 / (60 + rank) for rank, row in enumerate(results, 1)}
        if getattr(self.db, "is_postgres", False) and self.embedder is not None:
            try:
                qvec = self.embedder.embed_one(query)
                if qvec:
                    vstr = "[" + ",".join(f"{x:.6f}" for x in qvec) + "]"
                    with self.db.engine.connect() as conn:
                        if project_id:
                            vrows = conn.execute(
                                text(
                                    "SELECT dc.document_id, dc.id, dc.content, doc.filename, doc.project_id, "
                                    "1 - (dc.embedding <=> CAST(:v AS vector)) AS sim "
                                    "FROM document_chunks dc JOIN documents doc ON doc.id = dc.document_id "
                                    "WHERE dc.embedding IS NOT NULL AND (doc.project_id = :pid OR doc.project_id IS NULL) "
                                    "AND 1 - (dc.embedding <=> CAST(:v AS vector)) >= 0.28 "
                                    "ORDER BY dc.embedding <=> CAST(:v AS vector) LIMIT :lim"
                                ),
                                {"v": vstr, "pid": project_id, "lim": limit},
                            ).fetchall()
                        else:
                            vrows = conn.execute(
                                text(
                                    "SELECT dc.document_id, dc.id, dc.content, doc.filename, doc.project_id, "
                                    "1 - (dc.embedding <=> CAST(:v AS vector)) AS sim "
                                    "FROM document_chunks dc JOIN documents doc ON doc.id = dc.document_id "
                                    "WHERE dc.embedding IS NOT NULL AND doc.project_id IS NULL "
                                    "AND 1 - (dc.embedding <=> CAST(:v AS vector)) >= 0.28 "
                                    "ORDER BY dc.embedding <=> CAST(:v AS vector) LIMIT :lim"
                                ),
                                {"v": vstr, "lim": limit},
                            ).fetchall()
                    for rank, r in enumerate(vrows, 1):
                        scores[r[1]] = scores.get(r[1], 0) + 1 / (60 + rank)
                        norm = re.sub(r"\s+", " ", (r[2] or "").strip().lower())
                        if not norm or norm in seen_content:
                            continue
                        seen_content.add(norm)
                        results.append({
                            "document_id": r[0],
                            "chunk_id": r[1],
                            "content": r[2],
                            "filename": r[3],
                            "project_id": r[4],
                            "similarity": round(float(r[5]), 3),
                        })
            except Exception:
                pass

        results.sort(key=lambda row: scores[row["chunk_id"]], reverse=True)
        return results[:limit]

    def add_memory(self, content: str, category: str = "general", project_id: str | None = None) -> dict[str, Any]:
        mem_id = uuid.uuid4().hex
        with self.db.session() as sess:
            content = content.strip()
            rows = sess.query(MemoryItem).filter(MemoryItem.project_id == project_id, MemoryItem.approved.is_(True))
            for item in rows:
                if " ".join(item.content.casefold().split()) == " ".join(content.casefold().split()):
                    return {"id": item.id, "category": item.category, "content": item.content, "project_id": project_id}
            sess.add(MemoryItem(
                id=mem_id,
                project_id=project_id,
                category=category,
                content=content,
                approved=True,
            ))
            if not getattr(self.db, "is_postgres", False):
                sess.execute(
                    text("INSERT INTO fts_memories(memory_id, category, content) VALUES (:mid, :cat, :c)"),
                    {"mid": mem_id, "cat": category, "c": content},
                )
        if self.embedder is not None:
            self.embedder.trigger_backfill()
        return {"id": mem_id, "category": category, "content": content, "project_id": project_id}

    def update_memory(self, memory_id: str, project_id: str | None, original: str, content: str):
        content = content.strip()
        if not self.safe_memory(content):
            raise ValueError("Do not store credentials or sensitive identifiers.")
        with self.db.session() as sess:
            rows = sess.query(MemoryItem).filter(MemoryItem.project_id == project_id, MemoryItem.approved.is_(True))
            item = rows.filter(MemoryItem.id == memory_id).with_for_update().first()
            if not item:
                return None
            if item.content != original:
                raise ValueError("This memory changed. Reopen settings before editing.")
            normalized = " ".join(content.casefold().split())
            if any(" ".join(row.content.casefold().split()) == normalized for row in rows.filter(MemoryItem.id != memory_id)):
                raise ValueError("That memory already exists. Remove the duplicate if it is no longer needed.")
            item.content = content
            item.updated_at = utc_now()
            item.embedding_json = "[]"
            if self.db.is_postgres:
                sess.execute(text("UPDATE memories SET embedding = NULL WHERE id = :mid"), {"mid": memory_id})
            else:
                sess.execute(text("UPDATE fts_memories SET content = :c WHERE memory_id = :mid"),
                             {"mid": memory_id, "c": content})
        if self.embedder is not None:
            self.embedder.trigger_backfill()
        return {"id": memory_id, "content": content, "project_id": project_id}

    @staticmethod
    def safe_memory(content: str) -> bool:
        return bool(content.strip()) and len(content) <= 4000 and not re.search(
            r"(?i)\b(password|passcode|secret(?=\s*(?:[:=]|is\b))|api[ _-]?key|access token|credit card|ssn|private key|bearer|client[_ -]?secret|recovery phrase|seed phrase|authorization|one.time password)\b|(?:\d[ -]?){13,19}|(?:sk-|hf_|gh[pousr]_|github_pat_|AKIA)[a-z0-9_-]{12,}|://[^/\s:@]+:[^/\s@]+@|eyJ[\w-]{8,}\.[\w-]+\.[\w-]+", content)

    def memory_command(self, prompt: str, project_id: str | None) -> str | None:
        match = re.fullmatch(r"(?:please\s+)?(remember|forget)(?:\s+that)?[: ]+([^\n?]{3,500})", prompt.strip(), re.I)
        if not match:
            return None
        action, value = match.groups()
        value = value.strip().rstrip(".")
        if action.lower() == "remember":
            if not self.safe_memory(value):
                return "Nothing saved. Keep credentials and sensitive identifiers out of memory."
            category = "preference" if re.match(r"i (prefer|like|want)\b", value, re.I) else "general"
            self.add_memory(value, category, project_id)
            return "Saved to memory. You can remove it in memory settings."
        with self.db.session() as sess:
            rows = sess.query(MemoryItem).filter(MemoryItem.project_id == project_id)
            ids = [m.id for m in rows if m.content.strip().rstrip(".").casefold() == value.casefold()]
        if len(ids) == 1 and self.delete_memory(ids[0], project_id):
            return "Removed the matching memory."
        return "No unique exact match found. Choose the memory to remove in settings."

    def delete_memory(self, memory_id: str, project_id: str | None = None) -> bool:
        with self.db.session() as sess:
            row = sess.get(MemoryItem, memory_id)
            if not row or row.project_id != project_id:
                return False
            if not self.db.is_postgres:
                sess.execute(text("DELETE FROM fts_memories WHERE memory_id = :mid"), {"mid": memory_id})
            sess.delete(row)
            return True

    def retrieve_relevant_history(
        self,
        query: str,
        *,
        exclude_chat_id: str = "",
        project_id: str | None = None,
        limit: int = 2,
        active_messages=None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant historical user conversation snippets via pgvector (strictly user-scoped)."""
        if not getattr(self.db, "is_postgres", False) or self.embedder is None:
            return []
        qvec = self.embedder.embed_one(query)
        if not qvec:
            return []
        vstr = "[" + ",".join(f"{x:.6f}" for x in qvec) + "]"
        try:
            with self.db.engine.connect() as conn:
                rows = conn.execute(
                    text(
                        "SELECT m.chat_id, c.title, m.role, m.content, m.id, "
                        "1 - (m.embedding <=> CAST(:v AS vector)) AS sim "
                        "FROM messages m JOIN chats c ON c.id = m.chat_id "
                        "WHERE m.embedding IS NOT NULL "
                        "AND COALESCE(c.classification, 'user') = 'user' "
                        "AND COALESCE(c.archived, false) = false "
                        "AND m.chat_id != :ex_cid "
                        "AND m.generation_status = 'completed' "
                        "AND c.project_id IS NOT DISTINCT FROM CAST(:pid AS varchar) "
                        "AND 1 - (m.embedding <=> CAST(:v AS vector)) >= 0.42 "
                        "ORDER BY m.embedding <=> CAST(:v AS vector) LIMIT :lim"
                    ),
                    {"v": vstr, "ex_cid": exclude_chat_id or "", "pid": project_id, "lim": limit},
                ).fetchall()
            if not active_messages:
                return []
            from .database import Chat
            eligible = set()
            with self.db.session() as session:
                for cid in {row[0] for row in rows}:
                    chat = session.get(Chat, cid)
                    if not chat:
                        continue
                    active, _ = active_messages(list(chat.messages))
                    for question, reply in zip(active,active[1:]):
                        if (question.role=="user" and reply.role=="assistant" and reply.content.strip()
                                and reply.generation_status=="completed"):
                            eligible.update((question.id,reply.id))
            return [
                {
                    "chat_id": r[0],
                    "title": r[1],
                    "role": r[2],
                    "content": (r[3] or "")[:350],
                    "similarity": round(float(r[5]), 3),
                }
                for r in rows if r[4] in eligible
            ]
        except Exception:
            return []

    def search_memories(self, query: str = "", project_id: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        """List or search saved memories (used by Settings UI and API)."""
        if not (query or "").strip():
            with self.db.session() as sess:
                q = sess.query(MemoryItem)
                q = q.filter(MemoryItem.project_id == project_id)
                rows = q.order_by(MemoryItem.updated_at.desc()).limit(limit).all()
                return [{"id": r.id, "category": r.category, "content": r.content, "project_id": r.project_id} for r in rows]
        return self.retrieve_relevant_memories(query, project_id=project_id, limit=limit)

    def retrieve_relevant_memories(
        self,
        query: str,
        project_id: str | None = None,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        """Strictly relevance-filtered and project-isolated memory retrieval for chat context injection."""
        q_tokens = _extract_meaningful_tokens(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)

        with self.db.session() as sess:
            q = sess.query(MemoryItem).filter(MemoryItem.approved == True)  # noqa: E712
            if project_id:
                q = q.filter((MemoryItem.project_id == project_id) | (MemoryItem.project_id.is_(None)))
            else:
                q = q.filter(MemoryItem.project_id.is_(None))
            candidates = q.order_by(MemoryItem.updated_at.desc()).limit(100).all()

        similarity = {}
        if self.db.is_postgres and self.embedder is not None:
            try:
                vector = self.embedder.embed_one(query)
                if vector:
                    with self.db.engine.connect() as conn:
                        hits = conn.execute(text(
                            "SELECT id, 1 - (embedding <=> CAST(:v AS vector)) AS sim FROM memories "
                            "WHERE approved AND embedding IS NOT NULL AND project_id IS NOT DISTINCT FROM CAST(:pid AS varchar) "
                            "AND 1 - (embedding <=> CAST(:v AS vector)) >= 0.55 "
                            "ORDER BY embedding <=> CAST(:v AS vector) LIMIT 8"
                        ), {"pid": project_id, "v": "[" + ",".join(map(str, vector)) + "]"})
                        similarity = {r[0]: float(r[1]) for r in hits}
            except Exception:
                similarity = {}
        missing = set(similarity).difference(item.id for item in candidates)
        if missing:
            with self.db.session() as sess:
                candidates.extend(sess.query(MemoryItem).filter(
                    MemoryItem.approved.is_(True), MemoryItem.project_id == project_id,
                    MemoryItem.id.in_(missing)).all())

        scored: list[tuple[float, dict[str, Any]]] = []
        seen: set[str] = set()
        for item in candidates:
            content = (item.content or "").strip()
            norm = re.sub(r"\s+", " ", content.lower())
            if not norm or norm in seen or not self.safe_memory(content):
                continue
            mem_tokens = _extract_meaningful_tokens(content)
            if not mem_tokens:
                continue
            mem_set = set(mem_tokens)
            overlap = q_set & mem_set
            # Explicitly reviewed instructions apply only in their chosen scope.
            instruction = item.category == "instruction" and item.project_id == project_id
            if item.category == "instruction" and not instruction:
                continue
            semantic = similarity.get(item.id, 0.0)
            if not overlap and not instruction and not semantic:
                continue

            # Compute overlap ratio against memory content so generic 1-word hits don't pollute unrelated prompts
            mem_coverage = len(overlap) / max(1, len(mem_set))
            is_project_match = bool(project_id and item.project_id == project_id)

            # Architecture/stack/technical memories require strong relevance (>=2 overlapping domain terms or >=45% coverage)
            # unless explicitly scoped to the active project.
            if not is_project_match and not instruction and not semantic:
                if len(overlap) < 2 and mem_coverage < 0.45:
                    continue
                if (item.category or "").lower() in ("architecture", "stack", "tech") and len(overlap) < 2 and mem_coverage < 0.5:
                    continue

            score = semantic * 3 + (1.0 if instruction else 0.0) + len(overlap) * 2.0 + mem_coverage + (1.5 if is_project_match else 0.0)
            seen.add(norm)
            scored.append((
                score,
                {
                    "id": item.id,
                    "category": item.category,
                    "content": content,
                    "project_id": item.project_id,
                    "relevance": round(score, 3),
                },
            ))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [row for _, row in scored[:limit]]

"""
Advanced Conversation Memory for ThinkFrame AI.

Implements multiple memory layers:
A. Working memory - current request and immediate conversation
B. Conversation memory - previous messages, decisions, unresolved questions
C. Long-term memory - user-approved preferences and durable information
D. Project memory - project-specific requirements, decisions, progress
E. Semantic memory - retrieval using embeddings and keyword search
"""

from __future__ import annotations
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from .intent import IntentAnalysis
from .models import ModelManager
from .config import Config

# Optional import for enhanced semantic memory
try:
    from ..semantic_memory import SemanticMemory as EnhancedSemanticMemory
    SEMANTIC_MEMORY_AVAILABLE = True
except ImportError:
    SEMANTIC_MEMORY_AVAILABLE = False
    EnhancedSemanticMemory = None


class MemoryLayer(Enum):
    WORKING = "working"
    CONVERSATION = "conversation"
    LONG_TERM = "long_term"
    PROJECT = "project"
    SEMANTIC = "semantic"


class MemoryScope(Enum):
    SESSION = "session"
    USER = "user"
    PROJECT = "project"
    GLOBAL = "global"


@dataclass
class MemoryEntry:
    id: str
    layer: MemoryLayer
    scope: MemoryScope
    key: str
    value: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0
    relevance_score: float = 0.0
    tags: List[str] = field(default_factory=list)
    project_id: Optional[str] = None
    user_approved: bool = False


@dataclass
class MemoryQuery:
    query: str
    layers: List[MemoryLayer] = field(default_factory=lambda: list(MemoryLayer))
    scopes: List[MemoryScope] = field(default_factory=lambda: list(MemoryScope))
    project_id: Optional[str] = None
    max_results: int = 10
    min_relevance: float = 0.0
    include_metadata: bool = True


@dataclass
class MemoryStats:
    total_entries: int
    by_layer: Dict[str, int]
    by_scope: Dict[str, int]
    total_size_bytes: int
    oldest_entry: Optional[datetime]
    newest_entry: Optional[datetime]


class MemoryManager:
    """
    Multi-layer memory management with hybrid semantic and keyword retrieval.
    """

    def __init__(
        self,
        config: Config,
        model_manager: Optional[ModelManager] = None,
        db_path: Optional[Path] = None,
    ):
        self.config = config
        self.model_manager = model_manager
        self.db_path = db_path or Path(__file__).resolve().parent.parent / "memory.sqlite3"
        self._lock = threading.RLock()
        self._working_memory: List[MemoryEntry] = []
        self._conversation_buffer: List[Dict[str, str]] = []
        self._current_conversation_id: Optional[str] = None
        self._init_database()

        # In-memory caches for performance
        self._embedding_cache: Dict[str, List[float]] = {}
        self._keyword_index: Dict[str, Set[str]] = {}
        
        # Initialize enhanced semantic memory (using sentence-transformers)
        self._enhanced_semantic_memory = None
        if SEMANTIC_MEMORY_AVAILABLE and self.config.memory.semantic_memory_enabled:
            try:
                self._enhanced_semantic_memory = EnhancedSemanticMemory(
                    str(self.db_path),
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            except Exception:
                # Fall back to built-in semantic search if enhanced version fails
                self._enhanced_semantic_memory = None

    def _init_database(self) -> None:
        """Initialize SQLite database with memory tables."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id TEXT PRIMARY KEY,
                    layer TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    relevance_score REAL NOT NULL DEFAULT 0.0,
                    tags TEXT NOT NULL DEFAULT '[]',
                    project_id TEXT,
                    user_approved INTEGER NOT NULL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_layer_scope ON memory_entries(layer, scope)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_project ON memory_entries(project_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_key ON memory_entries(key)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_updated ON memory_entries(updated_at)
            """)
            conn.commit()
            conn.close()

    # ==================== Working Memory ====================

    def add_working_memory(self, key: str, value: str, metadata: Dict = None) -> MemoryEntry:
        """Add entry to working memory (current turn context)."""
        entry = MemoryEntry(
            id=f"wm_{int(time.time() * 1000)}_{len(self._working_memory)}",
            layer=MemoryLayer.WORKING,
            scope=MemoryScope.SESSION,
            key=key,
            value=value,
            metadata=metadata or {},
        )
        with self._lock:
            self._working_memory.append(entry)
            # Keep only recent entries
            max_entries = self.config.memory.working_memory_turns * 2
            if len(self._working_memory) > max_entries:
                self._working_memory = self._working_memory[-max_entries:]
        return entry

    def get_working_memory(self, key: Optional[str] = None) -> List[MemoryEntry]:
        """Get working memory entries."""
        with self._lock:
            if key:
                return [e for e in self._working_memory if e.key == key]
            return list(self._working_memory)

    def clear_working_memory(self) -> None:
        """Clear working memory (new conversation)."""
        with self._lock:
            self._working_memory.clear()

    # ==================== Conversation Memory ====================

    def add_conversation_turn(self, role: str, content: str, metadata: Dict = None) -> None:
        """Add a conversation turn to buffer."""
        turn = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        with self._lock:
            self._conversation_buffer.append(turn)
            max_turns = self.config.memory.conversation_memory_turns
            if len(self._conversation_buffer) > max_turns:
                self._conversation_buffer = self._conversation_buffer[-max_turns:]

    def get_conversation_history(self, max_turns: Optional[int] = None) -> List[Dict[str, str]]:
        """Get recent conversation history."""
        with self._lock:
            history = self._conversation_buffer
            if max_turns:
                history = history[-max_turns:]
            return [{"role": t["role"], "content": t["content"]} for t in history]

    def get_conversation_buffer(self) -> List[Dict]:
        """Get full conversation buffer with metadata."""
        with self._lock:
            return list(self._conversation_buffer)

    def clear_conversation(self) -> None:
        """Clear conversation buffer."""
        with self._lock:
            self._conversation_buffer.clear()

    def start_conversation(self) -> str:
        """Start a new conversation and return conversation ID."""
        import uuid
        conv_id = str(uuid.uuid4())
        with self._lock:
            self._current_conversation_id = conv_id
            self._conversation_buffer.clear()
        return conv_id

    def end_conversation(self, conversation_id: str = None) -> None:
        """End the current conversation."""
        with self._lock:
            if conversation_id is None or conversation_id == self._current_conversation_id:
                self._current_conversation_id = None
                self._conversation_buffer.clear()

    def store(self, value: str, layer: str = "conversation", conversation_id: str = None, **kwargs) -> None:
        """Store a value in memory (wrapper for compatibility)."""
        if layer == "conversation":
            role = kwargs.get("role", "user")
            self.add_conversation_turn(role, value, kwargs)
        elif layer == "long_term" or layer == "project":
            self.remember(
                key=kwargs.get("key", f"entry_{int(time.time())}"),
                value=value,
                scope=MemoryScope.USER if layer == "long_term" else MemoryScope.PROJECT,
                project_id=kwargs.get("project_id") if layer == "project" else None,
                metadata=kwargs,
            )
        elif layer == "working":
            self.add_working_memory(kwargs.get("key", "entry"), value, kwargs)

    def search(self, query: str, conversation_id: str = None, **kwargs) -> List:
        """Search memory (wrapper for compatibility)."""
        from .memory import MemoryQuery
        
        # If model_manager is available, use hybrid search
        if self.model_manager is not None:
            mq = MemoryQuery(query=query, max_results=kwargs.get("max_results", 10))
            return self.hybrid_search(mq)
        
        # Fallback: keyword search on conversation buffer only
        query_terms = set(query.lower().split())
        results = []
        
        with self._lock:
            for entry in self._conversation_buffer:
                entry_terms = set(entry.get("content", "").lower().split())
                if query_terms & entry_terms:
                    results.append(entry)
        
        # Return just the values
        return [r.get("value", r.get("content", "")) for r in results[:kwargs.get("max_results", 10)]]

    def retrieve(
        self,
        query: str,
        conversation_id: str = None,
        analysis: Optional[IntentAnalysis] = None,
        project_id: str = None,
    ) -> Dict[str, Any]:
        """
        Retrieve relevant memory context for a query.
        
        This is the main entry point for memory retrieval used by the orchestrator.
        
        Args:
            query: The user's query
            conversation_id: Optional conversation ID
            analysis: Optional intent analysis for context-aware retrieval
            project_id: Optional project ID for project-scoped memory
            
        Returns:
            Dictionary with memory context for prompt building
        """
        # Use build_context which already does comprehensive retrieval
        if analysis is None:
            from .intent import IntentAnalysis, Intent, IntentCategory, DifficultyLevel, Language, OutputFormat
            # Create a minimal analysis if not provided
            analysis = IntentAnalysis(
                primary_intent=Intent(IntentCategory.GENERAL_CONVERSATION, 0.5, "Default"),
                required_language=Language.ENGLISH,
                technical_difficulty=DifficultyLevel.SIMPLE,
            )
        
        context = self.build_context(
            query=query,
            analysis=analysis,
            project_id=project_id,
        )
        
        # Format for prompt builder compatibility
        return {
            "working_memory": context["working_memory"],
            "conversation_history": context["conversation_history"],
            "relevant_long_term": context["relevant_long_term"],
            "project_context": context["project_context"],
            "semantic_memory": context["semantic_memory"],
            "query": query,
        }

    # ==================== Long-term Memory ====================

    def remember(
        self,
        key: str,
        value: str,
        scope: MemoryScope = MemoryScope.USER,
        project_id: Optional[str] = None,
        tags: List[str] = None,
        user_approved: bool = False,
        metadata: Dict = None,
    ) -> MemoryEntry:
        """Save a fact to long-term memory."""
        entry_id = f"ltm_{key}_{int(time.time())}"
        entry = MemoryEntry(
            id=entry_id,
            layer=MemoryLayer.LONG_TERM,
            scope=scope,
            key=key,
            value=value,
            metadata=metadata or {},
            tags=tags or [],
            project_id=project_id,
            user_approved=user_approved,
        )

        with self._lock:
            self._save_entry(entry)
            self._update_indexes(entry)

        return entry

    def recall(self, key: str, scope: MemoryScope = None, project_id: str = None) -> Optional[str]:
        """Recall a specific fact from long-term memory."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            query = "SELECT value FROM memory_entries WHERE layer=? AND key=?"
            params = [MemoryLayer.LONG_TERM.value, key]

            if scope:
                query += " AND scope=?"
                params.append(scope.value)
            if project_id:
                query += " AND project_id=?"
                params.append(project_id)

            query += " ORDER BY updated_at DESC LIMIT 1"
            row = conn.execute(query, params).fetchone()
            conn.close()

            if row:
                # Update access count
                self._increment_access(entry_id=key)
                return row[0]
            return None

    def forget(self, key: str, scope: MemoryScope = None, project_id: str = None) -> bool:
        """Delete a fact from long-term memory."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            query = "DELETE FROM memory_entries WHERE layer=? AND key=?"
            params = [MemoryLayer.LONG_TERM.value, key]

            if scope:
                query += " AND scope=?"
                params.append(scope.value)
            if project_id:
                query += " AND project_id=?"
                params.append(project_id)

            cursor = conn.execute(query, params)
            conn.commit()
            deleted = cursor.rowcount > 0
            conn.close()

            if deleted:
                self._remove_from_indexes(key)
            return deleted

    def list_memories(
        self,
        scope: MemoryScope = None,
        project_id: str = None,
        limit: int = 100,
    ) -> List[MemoryEntry]:
        """List long-term memories."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            query = "SELECT * FROM memory_entries WHERE layer=?"
            params = [MemoryLayer.LONG_TERM.value]

            if scope:
                query += " AND scope=?"
                params.append(scope.value)
            if project_id:
                query += " AND project_id=?"
                params.append(project_id)

            query += " ORDER BY updated_at DESC LIMIT ?"
            params.append(limit)

            rows = conn.execute(query, params).fetchall()
            conn.close()

            return [self._row_to_entry(row) for row in rows]

    # ==================== Project Memory ====================

    def set_project_context(self, project_id: str, context: Dict[str, Any]) -> None:
        """Set or update project-level context."""
        for key, value in context.items():
            self.remember(
                key=f"project:{project_id}:{key}",
                value=json.dumps(value) if not isinstance(value, str) else value,
                scope=MemoryScope.PROJECT,
                project_id=project_id,
                tags=["project_context"],
                user_approved=True,
            )

    def get_project_context(self, project_id: str) -> Dict[str, Any]:
        """Get all project context."""
        entries = self.list_memories(scope=MemoryScope.PROJECT, project_id=project_id)
        context = {}
        for entry in entries:
            key = entry.key.replace(f"project:{project_id}:", "")
            try:
                context[key] = json.loads(entry.value)
            except json.JSONDecodeError:
                context[key] = entry.value
        return context

    def add_project_decision(self, project_id: str, decision: str, rationale: str = "") -> MemoryEntry:
        """Record a project decision."""
        return self.remember(
            key=f"decision:{int(time.time())}",
            value=f"Decision: {decision}\nRationale: {rationale}",
            scope=MemoryScope.PROJECT,
            project_id=project_id,
            tags=["decision"],
            user_approved=True,
        )

    def get_project_decisions(self, project_id: str) -> List[MemoryEntry]:
        """Get all project decisions."""
        entries = self.list_memories(scope=MemoryScope.PROJECT, project_id=project_id)
        return [e for e in entries if "decision" in e.tags]

    def add_project_progress(self, project_id: str, milestone: str, details: str = "") -> MemoryEntry:
        """Record project progress/milestone."""
        return self.remember(
            key=f"progress:{int(time.time())}",
            value=f"Milestone: {milestone}\nDetails: {details}",
            scope=MemoryScope.PROJECT,
            project_id=project_id,
            tags=["progress"],
            user_approved=True,
        )

    # ==================== Semantic Memory ====================

    def add_semantic_memory(
        self,
        content: str,
        metadata: Dict = None,
        scope: MemoryScope = MemoryScope.USER,
        project_id: str = None,
        tags: List[str] = None,
    ) -> MemoryEntry:
        """Add content to semantic memory with embedding."""
        # Generate embedding
        embedding = self.model_manager.embed_text(content)[0]

        entry = MemoryEntry(
            id=f"sem_{int(time.time() * 1000)}",
            layer=MemoryLayer.SEMANTIC,
            scope=scope,
            key=content[:100],  # Use preview as key
            value=content,
            metadata={**(metadata or {}), "embedding": embedding},
            tags=tags or [],
            project_id=project_id,
        )

        with self._lock:
            self._save_entry(entry)
            self._update_indexes(entry)

        return entry

    def semantic_search(
        self,
        query: str,
        scope: MemoryScope = None,
        project_id: str = None,
        top_k: int = 5,
        min_similarity: float = 0.7,
    ) -> List[Tuple[MemoryEntry, float]]:
        """Search semantic memory using embeddings."""
        # Try enhanced semantic memory first (sentence-transformers)
        if self._enhanced_semantic_memory is not None:
            try:
                enhanced_results = self._enhanced_semantic_memory.relevant(query)
                results = []
                for item in enhanced_results[:top_k]:
                    # Convert enhanced results to MemoryEntry format
                    entry = MemoryEntry(
                        id=f"enhanced_{item['key']}",
                        layer=MemoryLayer.SEMANTIC,
                        scope=scope or MemoryScope.USER,
                        key=item['key'],
                        value=item['value'],
                        metadata={'similarity': item['similarity']},
                        tags=[],
                        project_id=project_id,
                    )
                    results.append((entry, item['similarity']))
                if results:
                    return results
            except Exception:
                # Fall back to built-in semantic search
                pass
        
        # Built-in semantic search (using model_manager embeddings)
        if self.model_manager is None:
            return []  # Cannot perform semantic search without model manager

        query_embedding = self.model_manager.embed_text(query)[0]

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            sql = "SELECT * FROM memory_entries WHERE layer=?"
            params = [MemoryLayer.SEMANTIC.value]

            if scope:
                sql += " AND scope=?"
                params.append(scope.value)
            if project_id:
                sql += " AND project_id=?"
                params.append(project_id)

            rows = conn.execute(sql, params).fetchall()
            conn.close()

        results = []
        for row in rows:
            entry = self._row_to_entry(row)
            entry_embedding = entry.metadata.get("embedding")
            if entry_embedding:
                similarity = self._cosine_similarity(query_embedding, entry_embedding)
                if similarity >= min_similarity:
                    results.append((entry, similarity))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def hybrid_search(self, query: MemoryQuery) -> List[MemoryEntry]:
        """Hybrid semantic + keyword search across memory layers."""
        all_results = []

        # Semantic search for semantic layer
        if MemoryLayer.SEMANTIC in query.layers:
            semantic_results = self.semantic_search(
                query.query,
                scope=query.scopes[0] if query.scopes else None,
                project_id=query.project_id,
                top_k=query.max_results,
            )
            all_results.extend([e for e, _ in semantic_results])

        # Keyword search for other layers
        keyword_results = self._keyword_search(query)
        all_results.extend(keyword_results)

        # Deduplicate and rank
        seen_ids = set()
        unique_results = []
        for entry in all_results:
            if entry.id not in seen_ids:
                seen_ids.add(entry.id)
                unique_results.append(entry)

        # Sort by relevance score and recency
        unique_results.sort(key=lambda e: (e.relevance_score, e.updated_at.timestamp()), reverse=True)
        return unique_results[:query.max_results]

    def _keyword_search(self, query: MemoryQuery) -> List[MemoryEntry]:
        """Keyword-based search using inverted index."""
        query_terms = set(query.query.lower().split())
        stopwords = {"a", "an", "the", "is", "my", "what", "i", "me", "of", "to", "and", "for", "in", "do", "can", "you", "it"}
        query_terms -= stopwords

        if not query_terms:
            return []

        matching_ids = set()
        for term in query_terms:
            if term in self._keyword_index:
                matching_ids.update(self._keyword_index[term])

        if not matching_ids:
            return []

        # Fetch entries
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            placeholders = ",".join("?" * len(matching_ids))
            sql = f"SELECT * FROM memory_entries WHERE id IN ({placeholders})"
            rows = conn.execute(sql, list(matching_ids)).fetchall()
            conn.close()

        results = [self._row_to_entry(row) for row in rows]

        # Filter by query constraints
        filtered = []
        for entry in results:
            if query.layers and entry.layer not in query.layers:
                continue
            if query.scopes and entry.scope not in query.scopes:
                continue
            if query.project_id and entry.project_id != query.project_id:
                continue
            filtered.append(entry)

        return filtered

    # ==================== Context Building ====================

    def build_context(
        self,
        query: str,
        analysis: IntentAnalysis,
        project_id: str = None,
        max_tokens: int = 4000,
    ) -> Dict[str, Any]:
        """Build context for a request from all memory layers."""
        context = {
            "working_memory": [],
            "conversation_history": self.get_conversation_history(),
            "relevant_long_term": [],
            "project_context": {},
            "semantic_memory": [],
        }

        # Working memory
        context["working_memory"] = [
            {"key": e.key, "value": e.value} for e in self.get_working_memory()
        ]

        # Relevant long-term memory
        if analysis.conversation_references:
            for ref in analysis.conversation_references:
                if ref.startswith("Previous question:") or ref.startswith("Previous answer:"):
                    # Already resolved
                    continue
                # Try to recall
                value = self.recall(ref, project_id=project_id)
                if value:
                    context["relevant_long_term"].append({"key": ref, "value": value})

        # Project context
        if project_id:
            context["project_context"] = self.get_project_context(project_id)

        # Semantic memory search
        semantic_query = MemoryQuery(
            query=query,
            layers=[MemoryLayer.SEMANTIC],
            scopes=[MemoryScope.USER, MemoryScope.PROJECT] if project_id else [MemoryScope.USER],
            project_id=project_id,
            max_results=5,
        )
        context["semantic_memory"] = [
            {"content": e.value, "metadata": e.metadata, "tags": e.tags}
            for e in self.hybrid_search(semantic_query)
        ]

        return context

    # ==================== Memory Management ====================

    def update_memory(self, entry_id: str, value: str = None, metadata: Dict = None, tags: List[str] = None) -> bool:
        """Update an existing memory entry."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            updates = []
            params = []

            if value is not None:
                updates.append("value=?")
                params.append(value)
            if metadata is not None:
                updates.append("metadata=?")
                params.append(json.dumps(metadata))
            if tags is not None:
                updates.append("tags=?")
                params.append(json.dumps(tags))

            if not updates:
                return False

            updates.append("updated_at=?")
            params.append(datetime.now(timezone.utc).isoformat())
            params.append(entry_id)

            cursor = conn.execute(f"UPDATE memory_entries SET {', '.join(updates)} WHERE id=?", params)
            conn.commit()
            updated = cursor.rowcount > 0
            conn.close()

            return updated

    def approve_memory(self, entry_id: str) -> bool:
        """Mark a memory entry as user-approved."""
        return self.update_memory(entry_id, metadata={"user_approved": True})

    def reject_memory(self, entry_id: str) -> bool:
        """Mark a memory entry as rejected (soft delete)."""
        return self.update_memory(entry_id, metadata={"rejected": True})

    def export_memories(
        self,
        scope: MemoryScope = None,
        project_id: str = None,
        include_unapproved: bool = False,
    ) -> List[Dict]:
        """Export memories for backup or fine-tuning."""
        entries = self.list_memories(scope=scope, project_id=project_id, limit=10000)
        if not include_unapproved:
            entries = [e for e in entries if e.user_approved or e.scope == MemoryScope.PROJECT]

        return [
            {
                "id": e.id,
                "layer": e.layer.value,
                "scope": e.scope.value,
                "key": e.key,
                "value": e.value,
                "metadata": e.metadata,
                "tags": e.tags,
                "project_id": e.project_id,
                "user_approved": e.user_approved,
                "created_at": e.created_at.isoformat(),
                "updated_at": e.updated_at.isoformat(),
            }
            for e in entries
        ]

    def import_memories(self, memories: List[Dict], overwrite: bool = False) -> int:
        """Import memories from export."""
        imported = 0
        for mem in memories:
            entry = MemoryEntry(
                id=mem["id"],
                layer=MemoryLayer(mem["layer"]),
                scope=MemoryScope(mem["scope"]),
                key=mem["key"],
                value=mem["value"],
                metadata=mem.get("metadata", {}),
                tags=mem.get("tags", []),
                project_id=mem.get("project_id"),
                user_approved=mem.get("user_approved", False),
                created_at=datetime.fromisoformat(mem["created_at"]),
                updated_at=datetime.fromisoformat(mem["updated_at"]),
            )
            with self._lock:
                if overwrite or not self._entry_exists(entry.id):
                    self._save_entry(entry)
                    self._update_indexes(entry)
                    imported += 1
        return imported

    def get_stats(self) -> MemoryStats:
        """Get memory statistics."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.execute("SELECT COUNT(*) FROM memory_entries")
            total = cursor.fetchone()[0]

            cursor = conn.execute("SELECT layer, COUNT(*) FROM memory_entries GROUP BY layer")
            by_layer = {row[0]: row[1] for row in cursor.fetchall()}

            cursor = conn.execute("SELECT scope, COUNT(*) FROM memory_entries GROUP BY scope")
            by_scope = {row[0]: row[1] for row in cursor.fetchall()}

            cursor = conn.execute("SELECT SUM(LENGTH(value)) FROM memory_entries")
            total_size = cursor.fetchone()[0] or 0

            cursor = conn.execute("SELECT MIN(created_at), MAX(created_at) FROM memory_entries")
            oldest, newest = cursor.fetchone()
            conn.close()

            return MemoryStats(
                total_entries=total,
                by_layer=by_layer,
                by_scope=by_scope,
                total_size_bytes=total_size,
                oldest_entry=datetime.fromisoformat(oldest) if oldest else None,
                newest_entry=datetime.fromisoformat(newest) if newest else None,
            )

    def cleanup_old_memories(self, max_age_days: int = 365, max_entries: int = 10000) -> int:
        """Clean up old, unaccessed memories."""
        cutoff = datetime.now(timezone.utc).timestamp() - (max_age_days * 86400)

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            # Delete old, unapproved, low-access memories
            cursor = conn.execute("""
                DELETE FROM memory_entries
                WHERE user_approved = 0
                AND access_count < 2
                AND strftime('%s', updated_at) < ?
                AND layer != ?
            """, (cutoff, MemoryLayer.PROJECT.value))
            conn.commit()
            deleted = cursor.rowcount
            conn.close()

        return deleted

    # ==================== Private Helpers ====================

    def _save_entry(self, entry: MemoryEntry) -> None:
        """Save entry to database."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT OR REPLACE INTO memory_entries
            (id, layer, scope, key, value, metadata, created_at, updated_at, access_count, relevance_score, tags, project_id, user_approved)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            entry.id,
            entry.layer.value,
            entry.scope.value,
            entry.key,
            entry.value,
            json.dumps(entry.metadata),
            entry.created_at.isoformat(),
            entry.updated_at.isoformat(),
            entry.access_count,
            entry.relevance_score,
            json.dumps(entry.tags),
            entry.project_id,
            1 if entry.user_approved else 0,
        ))
        conn.commit()
        conn.close()

    def _entry_exists(self, entry_id: str) -> bool:
        """Check if entry exists."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute("SELECT 1 FROM memory_entries WHERE id=?", (entry_id,))
        exists = cursor.fetchone() is not None
        conn.close()
        return exists

    def _increment_access(self, entry_id: str) -> None:
        """Increment access count for an entry."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("UPDATE memory_entries SET access_count = access_count + 1 WHERE key=?", (entry_id,))
        conn.commit()
        conn.close()

    def _row_to_entry(self, row: Tuple) -> MemoryEntry:
        """Convert database row to MemoryEntry."""
        return MemoryEntry(
            id=row[0],
            layer=MemoryLayer(row[1]),
            scope=MemoryScope(row[2]),
            key=row[3],
            value=row[4],
            metadata=json.loads(row[5]) if row[5] else {},
            created_at=datetime.fromisoformat(row[6]),
            updated_at=datetime.fromisoformat(row[7]),
            access_count=row[8],
            relevance_score=row[9],
            tags=json.loads(row[10]) if row[10] else [],
            project_id=row[11],
            user_approved=bool(row[12]),
        )

    def _update_indexes(self, entry: MemoryEntry) -> None:
        """Update keyword index for entry."""
        terms = set(entry.key.lower().split() + entry.value.lower().split()[:50])
        stopwords = {"a", "an", "the", "is", "my", "what", "i", "me", "of", "to", "and", "for", "in", "do", "can", "you", "it"}
        terms -= stopwords

        for term in terms:
            if term not in self._keyword_index:
                self._keyword_index[term] = set()
            self._keyword_index[term].add(entry.id)

        # Cache embedding
        if "embedding" in entry.metadata:
            self._embedding_cache[entry.id] = entry.metadata["embedding"]

    def _remove_from_indexes(self, key: str) -> None:
        """Remove entry from keyword index."""
        # Rebuild index (simplified)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Rebuild keyword index from database."""
        self._keyword_index.clear()
        self._embedding_cache.clear()

        conn = sqlite3.connect(self.db_path)
        rows = conn.execute("SELECT id, key, value, metadata FROM memory_entries").fetchall()
        conn.close()

        for row in rows:
            entry_id, key, value, metadata = row
            terms = set(key.lower().split() + value.lower().split()[:50])
            stopwords = {"a", "an", "the", "is", "my", "what", "i", "me", "of", "to", "and", "for", "in", "do", "can", "you", "it"}
            terms -= stopwords

            for term in terms:
                if term not in self._keyword_index:
                    self._keyword_index[term] = set()
                self._keyword_index[term].add(entry_id)

            try:
                meta = json.loads(metadata) if metadata else {}
                if "embedding" in meta:
                    self._embedding_cache[entry_id] = meta["embedding"]
            except:
                pass

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        import math
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
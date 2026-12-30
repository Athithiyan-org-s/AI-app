"""
Semantic Memory Retrieval Module

This module extends the existing memory system to include semantic similarity-based retrieval
using the sentence-transformers/all-MiniLM-L6-v2 embedding model.
"""

import json
import os
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
import sqlite3
from sentence_transformers import SentenceTransformer, util


class SemanticMemory:
    def __init__(self, db_path: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize semantic memory system.
        
        Args:
            db_path: Path to SQLite database file
            model_name: Name of the embedding model to use
        """
        self.db_path = db_path
        self.model = SentenceTransformer(model_name)
        self._init_database()
        self._load_embeddings_cache = {}
        
    def _init_database(self):
        """Initialize the semantic memory database with necessary tables"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS semantic_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')
        self.conn.commit()
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text using the loaded model"""
        if text not in self._embeddings_cache:
            embedding = self.model.encode([text], convert_to_numpy=True)[0]
            self._embeddings_cache[text] = embedding
        return self._embeddings_cache[text]
    
    def _get_embedding_blob(self, embedding: np.ndarray) -> bytes:
        """Convert numpy array to BLOB for database storage"""
        return embedding.tobytes()
    
    def _parse_embedding_blob(self, blob: bytes) -> np.ndarray:
        """Parse BLOB back to numpy array"""
        return np.frombuffer(blob, dtype=np.float32)
    
    def _init_database(self):
        """Initialize the semantic memory database with necessary tables"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS semantic_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')
        self.conn.commit()
    
    def remember(self, key: str, value: str):
        """Store a memory with semantic embedding"""
        embedding = self._get_embedding(key)
        embedding_blob = self._get_embedding_blob(embedding)
        
        with self.conn:
            self.conn.execute('''
                INSERT INTO semantic_memory (key, value, embedding, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                key,
                value,
                self._get_embedding_blob(embedding),
                datetime.now().isoformat(),
                datetime.now().isoformat()
            ))
    
    def recall(self, key: str) -> Optional[str]:
        """Recall a memory by key (exact match)"""
        with self.conn:
            row = self.conn.execute(
                'SELECT value FROM semantic_memory WHERE key = ?', 
                (self._get_normalized_key(key),)
            ).fetchone()
            return row[0] if row else None
    
    def relevant(self, question: str) -> List[Dict[str, Any]]:
        """
        Get semantically relevant memories based on question.
        
        Returns list of memories with similarity scores.
        """
        query_embedding = self._get_embedding(question)
        results = []
        
        with self.conn:
            # Get all embeddings and metadata
            cursor = self.conn.execute('SELECT key, value, embedding FROM semantic_memory')
            rows = cursor.fetchall()
            
            if not rows:
                return []
                
            # Get all embeddings as numpy arrays
            keys = []
            values = []
            embeddings = []
            
            for row in rows:
                key, value, embedding_blob = row
                keys.append(key)
                values.append(value)
                embedding = self._parse_embedding_blob(embedding_blob)
                embeddings.append(embedding)
                
            # Calculate similarities
            query_embedding = self._get_embedding(question)
            similarities = []
            
            for i, embedding in enumerate(embeddings):
                query_emb = self._get_embedding(keys[i])
                similarity = float(util.cos_sim(query_emb, embedding))
                similarities.append((similarity, keys[i], values[i]))
            
            # Sort by similarity (highest first)
            similarities.sort(reverse=True)
            
            # Return top relevant memories
            for similarity, key, value in similarities[:10]:  # Top 10 results
                results.append({
                    'key': key,
                    'value': value,
                    'similarity': similarity,
                    'timestamp': self._get_timestamp(key)
                })
                
            return results
    
    def _get_normalized_key(self, key: str) -> str:
        """Normalize key for exact matching"""
        return ' '.join(key.casefold().split())
    
    def _get_timestamp(self, key: str) -> str:
        """Get timestamp for a key"""
        with self.conn:
            row = self.conn.execute(
                'SELECT updated_at FROM semantic_memory WHERE key = ?', 
                (self._get_normalized_key(key),)
            ).fetchone()
            return row[0] if row else "unknown"
    
    def clear_memory(self, key: Optional[str] = None):
        """Clear memory from database"""
        if key:
            with self.conn:
                self.conn.execute('DELETE FROM semantic_memory WHERE key = ?', (self._get_normalized_key(key),))
        else:
            with self.conn:
                self.conn.execute('DELETE FROM semantic_memory')
    
    def clear_memory_for_key(self, key: str):
        """Clear specific key from memory"""
        with self.conn:
            self.conn.execute('DELETE FROM semantic_memory WHERE key = ?', (self._get_normalized_key(key),))
    
    def get_all_memories(self) -> List[Dict[str, Any]]:
        """Get all memories with their embeddings"""
        with self.conn:
            cursor = self.conn.execute('SELECT key, value, embedding FROM semantic_memory')
            rows = cursor.fetchall()
            
            memories = []
            for row in rows:
                key, value, embedding_blob = row
                embedding = self._parse_embedding_blob(embedding_blob)
                memories.append({
                    'key': key,
                    'value': value,
                    'embedding': embedding.tolist(),
                    'timestamp': self._get_timestamp(key)
                })
            return memories
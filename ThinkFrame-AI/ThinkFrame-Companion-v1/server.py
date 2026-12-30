"""
FastAPI backend server for ThinkFrame AI web frontend.
Uses Ollama API directly for inference (matching thinkframe.py CLI approach).
"""

from __future__ import annotations
import asyncio
import json
import os
import signal
import sqlite3
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from thinkframe_core.config import Config, load_config
from thinkframe_core.intent import IntentAnalyzer
from thinkframe_core.prompt import PromptEngine
from thinkframe_core.routing import ModelRouter
from thinkframe_core.memory import MemoryManager
from thinkframe_core.generation import GenerationManager
from thinkframe_core.streaming import StreamingManager
from thinkframe_core.models import ModelManager


# ==================== Database Setup ====================

DB_PATH = Path(__file__).resolve().parent / "chats.sqlite3"

def init_db():
    """Initialize SQLite database with required tables."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT 'New chat',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            pinned INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            chat_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            stats TEXT,
            metadata TEXT,
            artifacts TEXT,
            FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chats_updated ON chats(updated_at DESC)")
    conn.commit()
    conn.close()


def get_db():
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ==================== Ollama Client ====================

class OllamaClient:
    """Direct Ollama API client for chat completions."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:11434"):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(600.0))  # 10 minutes for slow models
    
    async def close(self):
        await self.client.aclose()
    
    async def list_models(self) -> List[str]:
        """List available models from Ollama."""
        try:
            resp = await self.client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []
    
    async def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        think: bool = False,
        num_predict: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        num_ctx: int = 4096,
    ) -> AsyncGenerator[str, None]:
        """Stream chat completion from Ollama."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": think,
            "options": {
                "num_predict": num_predict,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "num_ctx": num_ctx,
            },
            "keep_alive": "5m",
        }
        
        async with self.client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                
                message = chunk.get("message", {})
                content = message.get("content", "")
                if content:
                    yield content
                
                if chunk.get("done"):
                    break


# ==================== Pydantic Models ====================

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    chat_id: Optional[str] = None
    message: str
    model: Optional[str] = None
    uploaded_file: Optional[Dict[str, Any]] = None
    stream: bool = True


class RetryRequest(BaseModel):
    chat_id: str
    model: Optional[str] = None


class ContinueRequest(BaseModel):
    chat_id: str
    model: Optional[str] = None


class ModelsResponse(BaseModel):
    models: List[str] = []
    chat_models: List[str] = []
    embedding_models: List[str] = []
    loaded_models: List[str] = []
    tunnel_status: str = "online"
    execution: str = "local"


class ConfigResponse(BaseModel):
    provider: str = "Ollama"
    chat_model: str = "tfm-8b:latest"
    embed_model: str = "nomic-embed-text:latest"
    num_gpu: int = -1
    num_ctx: int = 4096
    num_batch: int = 1024
    keep_alive: int = -1
    max_concurrent: int = 1
    configured: bool = True


class SlotStatusResponse(BaseModel):
    busy: bool = False
    state: str = "idle"
    retry_after_seconds: int = 0


class ChatCreateRequest(BaseModel):
    fork: Optional[Dict[str, str]] = None


class ChatUpdateRequest(BaseModel):
    title: Optional[str] = None
    pinned: Optional[bool] = None


class DeletePreviewResponse(BaseModel):
    exists: bool = True
    unshared_count: int = 0
    shared_count: int = 0
    active_job_id: Optional[str] = None


class DeleteChatRequest(BaseModel):
    delete_files: bool = False


# ==================== Global State ====================

@dataclass
class ServerState:
    config: Optional[Config] = None
    ollama: Optional[OllamaClient] = None
    intent_analyzer: Optional[IntentAnalyzer] = None
    prompt_builder: Optional[PromptEngine] = None
    router: Optional[ModelRouter] = None
    memory_manager: Optional[MemoryManager] = None
    generation_manager: Optional[GenerationManager] = None
    streaming_manager: Optional[StreamingManager] = None
    model_manager: Optional[ModelManager] = None  # For embeddings only
    active_generations: Dict[str, asyncio.Task] = field(default_factory=dict)


state = ServerState()


# ==================== Helper Functions ====================

async def get_available_models() -> ModelsResponse:
    """Get available models from Ollama."""
    if not state.ollama:
        return ModelsResponse(
            models=[],
            chat_models=[],
            embedding_models=[],
            loaded_models=[],
            tunnel_status="tunnel_offline",
            execution="local"
        )
    
    try:
        models = await state.ollama.list_models()
        # Filter for chat models (exclude embedding models)
        chat_models = [m for m in models if not m.startswith("nomic-embed") and not m.startswith("all-minilm")]
        embedding_models = [m for m in models if m.startswith("nomic-embed") or m.startswith("all-minilm")]
        
        return ModelsResponse(
            models=models,
            chat_models=chat_models if chat_models else ["tfm-8b:latest"],
            embedding_models=embedding_models,
            loaded_models=models,
            tunnel_status="online",
            execution="local"
        )
    except Exception:
        return ModelsResponse(
            models=[],
            chat_models=[],
            embedding_models=[],
            loaded_models=[],
            tunnel_status="tunnel_offline",
            execution="local"
        )


async def stream_response(generator: AsyncGenerator[str, None]) -> StreamingResponse:
    """Create a streaming response with proper SSE format."""
    async def event_generator():
        try:
            async for chunk in generator:
                yield f"data: {json.dumps({'type': 'delta', 'text': chunk})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        }
    )


def get_model_for_task(analysis) -> tuple[str, dict]:
    """Determine model and parameters based on intent analysis."""
    # Simple routing - use instruct for general, reasoning for complex
    primary = analysis.primary_intent.category.value if hasattr(analysis.primary_intent.category, 'value') else str(analysis.primary_intent.category)
    
    reasoning_categories = {
        "logical_reasoning", "mathematics", "debugging", 
        "software_development", "code_generation"
    }
    
    if primary in reasoning_categories:
        return "tfm-8b-reasoning:latest", {"think": True, "num_predict": 1024}
    else:
        return "tfm-8b:latest", {"think": False, "num_predict": 512}


# ==================== API Endpoints ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    
    config_path = Path(__file__).resolve().parent / "config.json"
    state.config = load_config(config_path)
    state.ollama = OllamaClient()
    state.intent_analyzer = IntentAnalyzer(state.config)
    state.prompt_builder = PromptEngine()
    state.memory_manager = MemoryManager(state.config, model_manager=None)
    state.generation_manager = GenerationManager(state.config)
    state.streaming_manager = StreamingManager()
    state.model_manager = ModelManager(state.config)  # For embeddings
    
    # Initialize router with model manager
    state.router = ModelRouter(state.config, state.model_manager)
    
    print("ThinkFrame AI server started (Ollama backend)")
    yield
    
    # Shutdown
    if state.ollama:
        await state.ollama.close()
    print("ThinkFrame AI server stopped")


app = FastAPI(title="ThinkFrame AI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
@app.get("/api/config")
async def health_check():
    """Health check and config endpoint."""
    models = await get_available_models()
    return ConfigResponse(
        provider="Ollama",
        chat_model=models.chat_models[0] if models.chat_models else "tfm-8b:latest",
        embed_model=models.embedding_models[0] if models.embedding_models else "nomic-embed-text:latest",
        configured=bool(models.chat_models),
    )


@app.get("/api/models")
async def list_models():
    """List available models."""
    return await get_available_models()


@app.get("/api/slot-status")
async def slot_status():
    """Check inference slot status."""
    busy = len(state.active_generations) > 0
    return SlotStatusResponse(
        busy=busy,
        state="active" if busy else "idle",
        retry_after_seconds=0,
    )


@app.post("/api/cancel")
async def cancel_generation(request: Request):
    """Cancel active generation."""
    body = await request.json()
    job_id = body.get("job")
    conversation_id = body.get("conversation_id")
    
    if conversation_id and conversation_id in state.active_generations:
        task = state.active_generations[conversation_id]
        task.cancel()
        del state.active_generations[conversation_id]
    
    return {"status": "cancelled"}


@app.get("/api/chats")
async def list_chats():
    """List all chats."""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at, pinned FROM chats ORDER BY updated_at DESC"
        ).fetchall()
        chats = [dict(row) for row in rows]
        return {"chats": chats}
    finally:
        conn.close()


@app.post("/api/chats")
async def create_chat(request: ChatCreateRequest):
    """Create a new chat."""
    conn = get_db()
    try:
        chat_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        
        if request.fork and "chat_id" in request.fork and "before_id" in request.fork:
            fork_chat_id = request.fork["chat_id"]
            before_msg_id = request.fork["before_id"]
            
            fork_messages = conn.execute(
                "SELECT role, content, created_at, stats, metadata, artifacts FROM messages "
                "WHERE chat_id = ? AND id <= ? ORDER BY created_at",
                (fork_chat_id, before_msg_id)
            ).fetchall()
            
            conn.execute(
                "INSERT INTO chats (id, title, created_at, updated_at, pinned) VALUES (?, ?, ?, ?, ?)",
                (chat_id, "Forked chat", now, now, 0)
            )
            
            for msg in fork_messages:
                msg_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO messages (id, chat_id, role, content, created_at, stats, metadata, artifacts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (msg_id, chat_id, msg["role"], msg["content"], msg["created_at"], msg["stats"], msg["metadata"], msg["artifacts"])
                )
        else:
            conn.execute(
                "INSERT INTO chats (id, title, created_at, updated_at, pinned) VALUES (?, ?, ?, ?, ?)",
                (chat_id, "New chat", now, now, 0)
            )
        
        conn.commit()
        return {"id": chat_id}
    finally:
        conn.close()


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str):
    """Get a single chat with messages."""
    conn = get_db()
    try:
        chat = conn.execute(
            "SELECT id, title, created_at, updated_at, pinned FROM chats WHERE id = ?",
            (chat_id,)
        ).fetchone()
        
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        messages = conn.execute(
            "SELECT id, role, content, created_at, stats, metadata, artifacts FROM messages "
            "WHERE chat_id = ? ORDER BY created_at",
            (chat_id,)
        ).fetchall()
        
        return {
            "id": chat["id"],
            "title": chat["title"],
            "created_at": chat["created_at"],
            "updated_at": chat["updated_at"],
            "pinned": bool(chat["pinned"]),
            "messages": [dict(msg) for msg in messages],
        }
    finally:
        conn.close()


@app.patch("/api/chats/{chat_id}")
async def update_chat(chat_id: str, request: ChatUpdateRequest):
    """Update chat title or pinned status."""
    conn = get_db()
    try:
        updates = []
        params = []
        
        if request.title is not None:
            updates.append("title = ?")
            params.append(request.title)
        if request.pinned is not None:
            updates.append("pinned = ?")
            params.append(1 if request.pinned else 0)
        
        if not updates:
            return {"status": "no changes"}
        
        updates.append("updated_at = ?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(chat_id)
        
        conn.execute(
            f"UPDATE chats SET {', '.join(updates)} WHERE id = ?",
            params
        )
        conn.commit()
        
        return {"status": "updated"}
    finally:
        conn.close()


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str, request: DeleteChatRequest):
    """Delete a chat."""
    conn = get_db()
    try:
        chat = conn.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if not chat:
            raise HTTPException(status_code=404, detail="Chat not found")
        
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        conn.commit()
        
        return {"status": "deleted"}
    finally:
        conn.close()


@app.get("/api/chats/{chat_id}/delete-preview")
async def delete_preview(chat_id: str):
    """Preview what will be deleted."""
    conn = get_db()
    try:
        chat = conn.execute("SELECT id FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if not chat:
            return DeletePreviewResponse(exists=False)
        
        return DeletePreviewResponse(
            exists=True,
            unshared_count=0,
            shared_count=0,
            active_job_id=None,
        )
    finally:
        conn.close()


async def generate_ollama_response(
    chat_id: str,
    message: str,
    model: Optional[str] = None,
    is_retry: bool = False,
    is_continue: bool = False,
    base_text: str = "",
) -> AsyncGenerator[str, None]:
    """Generate streaming response using Ollama."""
    if not state.ollama or not state.intent_analyzer:
        raise RuntimeError("AI not initialized")
    
    # Analyze intent
    analysis = state.intent_analyzer.analyze(message)
    
    # Route to appropriate model
    routing_decision = state.router.route(analysis)
    
    # Get model and parameters
    selected_model, params = get_model_for_task(analysis)
    if model:
        selected_model = model
    
    # Retrieve relevant memory
    memory_context = state.memory_manager.retrieve(
        query=message,
        conversation_id=chat_id,
        analysis=analysis,
    )
    
    # Build prompt
    prompt = state.prompt_builder.build_system_prompt(
        analysis=analysis,
    )
    
    # Get generation config
    gen_config = state.generation_manager.get_config(analysis)
    
    # Prepare messages for Ollama
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": message},
    ]
    
    if is_continue and base_text:
        messages.append({"role": "assistant", "content": base_text})
        messages.append({"role": "user", "content": "Continue seamlessly from the exact character where your previous message stopped without repeating any earlier text."})
    
    # Stream from Ollama
    async for chunk in state.ollama.chat_stream(
        model=selected_model,
        messages=messages,
        think=params.get("think", False),
        num_predict=params.get("num_predict", gen_config.max_tokens),
        temperature=gen_config.sampling.temperature,
        top_p=gen_config.sampling.top_p,
        top_k=gen_config.sampling.top_k,
    ):
        yield chunk


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Send a new message and get streaming response."""
    if not state.ollama or not state.intent_analyzer:
        raise HTTPException(status_code=503, detail="AI not initialized")
    
    chat_id = request.chat_id
    conn = get_db()
    
    if not chat_id:
        chat_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO chats (id, title, created_at, updated_at, pinned) VALUES (?, ?, ?, ?, ?)",
            (chat_id, "New chat", now, now, 0)
        )
    
    # Save user message
    user_msg_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO messages (id, chat_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
        (user_msg_id, chat_id, "user", request.message, now)
    )
    conn.commit()
    conn.close()
    
    # Generate response
    async def stream_gen():
        full_response = ""
        async for chunk in generate_ollama_response(chat_id, request.message, request.model):
            full_response += chunk
            yield chunk
        
        # Save assistant message
        conn = get_db()
        try:
            msg_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (msg_id, chat_id, "assistant", full_response, datetime.now(timezone.utc).isoformat())
            )
            conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (datetime.now(timezone.utc).isoformat(), chat_id)
            )
            conn.commit()
        finally:
            conn.close()
    
    return await stream_response(stream_gen())


@app.post("/api/retry")
async def retry(request: RetryRequest):
    """Retry the last response."""
    if not state.ollama or not state.intent_analyzer:
        raise HTTPException(status_code=503, detail="AI not initialized")
    
    chat_id = request.chat_id
    conn = get_db()
    
    last_user_msg = conn.execute(
        "SELECT content FROM messages WHERE chat_id = ? AND role = 'user' ORDER BY created_at DESC LIMIT 1",
        (chat_id,)
    ).fetchone()
    
    conn.execute(
        "DELETE FROM messages WHERE chat_id = ? AND role = 'assistant' AND id = "
        "(SELECT id FROM messages WHERE chat_id = ? AND role = 'assistant' ORDER BY created_at DESC LIMIT 1)",
        (chat_id, chat_id)
    )
    conn.commit()
    conn.close()
    
    if not last_user_msg:
        raise HTTPException(status_code=400, detail="No user message to retry")
    
    async def stream_gen():
        full_response = ""
        async for chunk in generate_ollama_response(chat_id, last_user_msg["content"], request.model, is_retry=True):
            full_response += chunk
            yield chunk
        
        conn = get_db()
        try:
            msg_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO messages (id, chat_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (msg_id, chat_id, "assistant", full_response, datetime.now(timezone.utc).isoformat())
            )
            conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (datetime.now(timezone.utc).isoformat(), chat_id)
            )
            conn.commit()
        finally:
            conn.close()
    
    return await stream_response(stream_gen())


@app.post("/api/continue")
async def continue_response(request: ContinueRequest):
    """Continue an interrupted response."""
    if not state.ollama or not state.intent_analyzer:
        raise HTTPException(status_code=503, detail="AI not initialized")
    
    chat_id = request.chat_id
    conn = get_db()
    
    last_assistant_msg = conn.execute(
        "SELECT content FROM messages WHERE chat_id = ? AND role = 'assistant' ORDER BY created_at DESC LIMIT 1",
        (chat_id,)
    ).fetchone()
    
    conn.close()
    
    if not last_assistant_msg:
        raise HTTPException(status_code=400, detail="No assistant message to continue")
    
    async def stream_gen():
        full_response = last_assistant_msg["content"]
        continuation = ""
        async for chunk in generate_ollama_response(chat_id, "Continue from where you left off.", request.model, is_continue=True, base_text=full_response):
            continuation += chunk
            full_response += chunk
            yield chunk
        
        conn = get_db()
        try:
            # Get the ID of the last assistant message
            msg_id = conn.execute(
                "SELECT id FROM messages WHERE chat_id = ? AND role = 'assistant' ORDER BY created_at DESC LIMIT 1",
                (chat_id,)
            ).fetchone()
            if msg_id:
                conn.execute(
                    "UPDATE messages SET content = ? WHERE id = ?",
                    (full_response, msg_id["id"])
                )
            conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?",
                (datetime.now(timezone.utc).isoformat(), chat_id)
            )
            conn.commit()
        finally:
            conn.close()
    
    return await stream_response(stream_gen())


@app.post("/api/embed")
async def embed(request: Request):
    """Generate embeddings (placeholder)."""
    body = await request.json()
    texts = body.get("texts", [])
    if isinstance(texts, str):
        texts = [texts]
    
    # Use model_manager for embeddings if available
    if state.model_manager:
        try:
            embeddings = state.model_manager.embed_text(texts)
            return {"embeddings": embeddings}
        except Exception:
            pass
    
    return {"embeddings": [[0.0] * 768 for _ in texts]}


@app.get("/api/usage")
async def usage_summary():
    """Usage summary (placeholder)."""
    return {"total_requests": 0, "total_tokens": 0}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
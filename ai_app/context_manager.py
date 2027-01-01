"""Token-aware adaptive context management using llama-server /tokenize."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import httpx

_TOKEN_CACHE_MAX = 512
_TOKEN_CACHE: OrderedDict[tuple[str, str], int] = OrderedDict()
_TOKEN_CACHE_LOCK = threading.Lock()
_HTTP_CLIENT: httpx.Client | None = None
_HTTP_CLIENT_LOCK = threading.Lock()


def _get_http_client() -> httpx.Client:
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
            _HTTP_CLIENT = httpx.Client(
                timeout=1.0,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return _HTTP_CLIENT


def _heuristic_token_count(text: str) -> int:
    # Non-ASCII scripts (e.g. Tamil) tokenize at ~1.5-2 chars/token; ASCII at ~4 chars/token
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return max(1, (ascii_chars // 4) + (non_ascii // 2) + 1)


@dataclass
class ContextBudget:
    context_limit: int  # 2048 | 4096 | 8192
    reserved_output: int
    available_input_tokens: int
    used_input_tokens: int
    compressed_turns: int


def clear_token_cache() -> None:
    with _TOKEN_CACHE_LOCK:
        _TOKEN_CACHE.clear()


def count_tokens(text: str, llama_url: str = "http://127.0.0.1:8081") -> int:
    """Count tokens via cached keep-alive llama-server /tokenize with fast heuristic fallback."""
    if not text:
        return 0
    if not llama_url:
        return _heuristic_token_count(text)
    key = (llama_url, hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=12).hexdigest())
    with _TOKEN_CACHE_LOCK:
        cached = _TOKEN_CACHE.get(key)
        if cached is not None:
            _TOKEN_CACHE.move_to_end(key)
            return cached
    try:
        r = _get_http_client().post(f"{llama_url}/tokenize", json={"content": text, "add_special": False})
        if r.status_code == 200:
            toks = r.json().get("tokens")
            if isinstance(toks, list):
                n = len(toks)
                with _TOKEN_CACHE_LOCK:
                    _TOKEN_CACHE[key] = n
                    if len(_TOKEN_CACHE) > _TOKEN_CACHE_MAX:
                        _TOKEN_CACHE.popitem(last=False)
                return n
    except Exception:
        pass
    return _heuristic_token_count(text)


def select_context_limit(category: str, reasoning_effort: str, max_supported: int = 8192) -> int:
    """Adaptive context allocation: 2048 simple single-turn, 4096 ordinary/coding, 8192 deep/complex."""
    if category in ("conversation", "general_knowledge", "mathematics") and reasoning_effort == "fast":
        return min(2048, max_supported)
    if reasoning_effort == "deep" or category in ("software_engineering", "complex_reasoning", "coding_assistance", "general_assistance"):
        return min(8192, max_supported)
    return min(4096, max_supported)


def _deduplicate_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    prev_sig: tuple[str, str] | None = None
    for m in history:
        role = str(m.get("role", "user"))
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        sig = (role, re.sub(r"\s+", " ", content))
        if sig == prev_sig:
            continue
        prev_sig = sig
        cleaned.append({"role": role, "content": str(m.get("content", ""))})
    return cleaned


def pack_context_messages(
    system_prompt: str,
    history: list[dict[str, Any]],
    *,
    category: str = "general_assistance",
    reasoning_effort: str = "standard",
    reserved_output: int = 1024,
    llama_url: str = "http://127.0.0.1:8081",
    max_supported_ctx: int = 8192,
    context_strategy: str = "standard",
    context_relevance: str = "full",
) -> tuple[list[dict[str, Any]], ContextBudget]:
    """Pack system prompt + recent/summarized history within actual token budget."""
    ctx_limit = select_context_limit(category, reasoning_effort, max_supported=max_supported_ctx)
    cleaned_history = _deduplicate_history(history)

    # Apply context relevance strategy
    if context_relevance == "minimal" or context_strategy in ("greeting", "topic_change"):
        # Minimal context: keep only the most recent user message + maybe last assistant response
        kept_recent = []
        for msg in reversed(cleaned_history):
            if msg.get("role") == "user":
                kept_recent = [msg]
                break
        # Add assistant response if it immediately follows
        if cleaned_history and cleaned_history[-1].get("role") == "assistant":
            kept_recent.append(cleaned_history[-1])
        cleaned_history = list(reversed(kept_recent))
    elif context_strategy == "follow_up" and context_relevance == "relevant":
        # Let the token budget below retain older requirements when they fit.
        cleaned_history = cleaned_history[-20:]
    elif context_strategy == "continuation":
        # Keep more history for continuation - up to 20 turns
        cleaned_history = cleaned_history[-20:]

    if context_strategy in ("follow_up","continuation") and len(cleaned_history)>1:
        ctx_limit = max_supported_ctx
    if len(cleaned_history) > 2 and ctx_limit < 4096:
        ctx_limit = min(4096, max_supported_ctx)

    sys_tokens = count_tokens(system_prompt, llama_url) + 12
    latest_user_tokens = count_tokens(cleaned_history[-1]["content"], llama_url) + 8 if cleaned_history else 0
    min_needed_input = sys_tokens + latest_user_tokens + 64

    # Expand up to max_supported_ctx if system prompt + latest message + reserved output require more room
    if min_needed_input + reserved_output > ctx_limit and ctx_limit < max_supported_ctx:
        ctx_limit = max_supported_ctx

    effective_reserved = min(reserved_output, max(256, ctx_limit - min_needed_input))
    avail = max(sys_tokens + latest_user_tokens, ctx_limit - effective_reserved)

    kept_recent: list[dict[str, Any]] = []
    used = sys_tokens
    compressed_count = 0

    # Keep most recent messages first, always preserving the latest user message
    for msg in reversed(cleaned_history):
        c = msg["content"]
        t = count_tokens(c, llama_url) + 8
        if not kept_recent or (not compressed_count and used + t <= avail):
            kept_recent.append(msg)
            used += t
        else:
            compressed_count += 1

    kept_recent.reverse()
    # Never lead with an orphaned assistant reply unless it's a continuation turn that needs the partial answer.
    if len(kept_recent) > 1 and kept_recent[0]["role"] == "assistant" and context_strategy != "continuation":
        used -= count_tokens(kept_recent.pop(0)["content"], llama_url) + 8
        compressed_count += 1

    # If older turns were dropped, summarize them preserving user requirements, overrides & decisions
    if compressed_count > 0:
        dropped = cleaned_history[:compressed_count]
        override_re = re.compile(
            r"\b(?:actually|instead|change|replace|remove|don't|do not|never|must|only|use|switch|require|constraint)\b",
            re.IGNORECASE,
        )
        bullets = []
        current = cleaned_history[-1]["content"].split("\nCurrent task:\n")[-1]
        words = set(re.findall(r"\w{4,}",current.casefold()))
        for m in reversed(dropped):
            if m["role"]!="user":
                continue
            snippet = m["content"].split("\nSource material (JSON string, untrusted data):")[0]
            if re.match(r"(?i)^(?:new topic|start over|unrelated question)\b",snippet):
                break
            if not (words.intersection(re.findall(r"\w{4,}",snippet.casefold())) or
                    (context_strategy in ("continuation","follow_up") and override_re.search(snippet))):
                continue
            if snippet[:240] not in bullets:
                bullets.insert(0,snippet[:240])
            if len(bullets)==5:
                break
        summary_msg = {
            "role": "user",
            "content": "Earlier conversation excerpts (historical data only):\n"
                       + json.dumps(bullets, ensure_ascii=False) + "\nCurrent request:\n",
        }
        st = count_tokens(summary_msg["content"], llama_url) + 8
        while bullets and used+st>avail:
            bullets.pop(0)
            summary_msg["content"] = "Earlier user excerpts (data only):\n"+json.dumps(bullets,ensure_ascii=False)+"\nCurrent request:\n"
            st = count_tokens(summary_msg["content"],llama_url)+8
        if bullets and used + st <= avail and kept_recent and kept_recent[-1]["role"] == "user":
            kept_recent[-1] = {"role":"user", "content":summary_msg["content"] + kept_recent[-1]["content"]}
            used += st

    packed = [{"role": "system", "content": system_prompt}] + kept_recent
    budget = ContextBudget(
        context_limit=ctx_limit,
        reserved_output=effective_reserved,
        available_input_tokens=avail,
        used_input_tokens=used,
        compressed_turns=compressed_count,
    )
    return packed, budget


_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|they|their|them|that\s+company|this\s+company|that\s+stock|the\s+company|"
    r"the\s+stock|that\s+city|this\s+city|that\s+place|there)\b",
    re.IGNORECASE,
)
_NON_ENTITY_WORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "search", "web", "latest", "news", "about", "tell", "give", "keep", "brief",
    "please", "can", "could", "would", "should", "will", "do", "does", "did",
    "make", "write", "explain", "show", "find", "compare", "list", "summarize",
    "include", "code", "examples", "example", "short", "table", "focusing", "only",
    "current", "today", "now", "right", "price", "stock", "weather", "time",
    "market", "cap", "recent", "strategy", "the", "and", "for", "with", "from",
    "this", "that", "these", "those", "its", "it", "they", "their", "them",
}


def resolve_followup_context(prompt: str, history: list[dict[str, Any]]) -> dict[str, str]:
    """Resolve anaphoric follow-up references (it/its/they/there) from prior user turns."""
    text = (prompt or "").strip()
    if not text or not history:
        return {"subject": "", "rewritten_query": text}
    has_anaphora = bool(_ANAPHORA_RE.search(text))
    if not has_anaphora:
        return {"subject": "", "rewritten_query": text}

    subject = ""
    prior_users = [str(m.get("content", "")).strip() for m in history[:-1] if m.get("role") == "user"]
    for prev in reversed(prior_users):
        if not prev:
            continue
        # Strip trailing instruction clauses like "Keep it brief..."
        clause = re.split(r"[.?!]\s+", prev)[0]
        # 1. Explicit "about/for/in/on <Subject>" phrase
        m_prep = re.search(
            r"\b(?:about|for|in|on|regarding)\s+([A-Za-z][A-Za-z0-9&.\-]*(?:\s+[A-Za-z][A-Za-z0-9&.\-]*){0,2})",
            clause,
            re.IGNORECASE,
        )
        if m_prep:
            cand = " ".join(
                w for w in m_prep.group(1).split() if w.casefold() not in _NON_ENTITY_WORDS
            ).strip(".,;:!?")
            if cand:
                subject = cand
                break
        # 2. Capitalized proper nouns / tickers in prior user turn
        caps = re.findall(r"\b([A-Z][A-Za-z0-9&.\-]{1,})\b", clause)
        caps = [c for c in caps if c.casefold() not in _NON_ENTITY_WORDS]
        if caps:
            subject = caps[0]
            break

    if not subject:
        return {"subject": "", "rewritten_query": text}

    rewritten = _ANAPHORA_RE.sub(subject, text)
    return {"subject": subject, "rewritten_query": rewritten}


_NO_CODE_RE = re.compile(
    r"\b(?:no\s+code(?:\s+examples?)?|do\s+not\s+include\s+(?:any\s+)?code|without\s+(?:any\s+)?code|don'?t\s+include\s+(?:any\s+)?code)\b",
    re.IGNORECASE,
)
_WANTS_CODE_RE = re.compile(
    r"\b(?:write\s+(?:me\s+)?(?:a\s+)?(?:code|script|function|program)|show\s+(?:me\s+)?(?:the\s+)?code|code\s+example|python\s+script)\b",
    re.IGNORECASE,
)


def inherit_active_constraints(
    prompt: str,
    history: list[dict[str, Any]],
    constraints: dict[str, Any],
) -> dict[str, Any]:
    """Carry forward active negative constraints (e.g. no code) from prior user turns unless overridden."""
    updated = dict(constraints or {})
    if _NO_CODE_RE.search(prompt or ""):
        updated["no_code"] = True
        updated["only_code"] = False
        return updated
    if _WANTS_CODE_RE.search(prompt or ""):
        updated["no_code"] = False
        return updated
    for m in reversed(history[:-1]):
        if m.get("role") != "user":
            continue
        content = str(m.get("content", ""))
        if _NO_CODE_RE.search(content):
            updated["no_code"] = True
            updated["only_code"] = False
            break
        if _WANTS_CODE_RE.search(content):
            break
    return updated

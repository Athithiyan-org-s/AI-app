"""Bounded, loopback-only access to the configured ThinkFrame model."""
import asyncio
import os
import re
import time
from dataclasses import dataclass

import httpx

OLLAMA_URL = "http://127.0.0.1:11434"
MAX_PROMPT = 6000
MAX_OUTPUT_TOKENS = 512
DEADLINE = 120.0
_SIMPLE_ARITHMETIC = re.compile(
    r"\s*(?:(?:calculate|compute|evaluate|what is|what's)\s+)?"
    r"[+\-\u2212]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*"
    r"[+*/xX\u00d7\u00f7\u2212-]\s*"
    r"[+\-\u2212]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*[?.]?\s*",
    re.IGNORECASE,
)


POLICY_VERSION = "phase4-v1"
_EXPLICIT = re.compile(
    r"\b(?:only|exactly|verbatim|json|yaml|csv|xml|word count|"
    r"in detail|detailed|comprehensive|in.depth|step.by.step|"
    r"without explanation|no markdown|no explanation|return|output format|"
    r"briefly|concise|in \d+ (?:words|sentences|paragraphs)|"
    r"in (?:one|two|three|four|five) (?:words|sentences|paragraphs))\b"
    r"|விரிவாக|சுருக்கமாக|படிப்படியாக|மட்டும்", re.I
)
_TRANSFORM = re.compile(
    r"^\s*(?:translate|summarize|summarise|rewrite|paraphrase|extract|copy|transcribe)\b",
    re.I
)
_FACT_COMPOUND = re.compile(r"\b(?:and|also|then|explain|describe|compare|include)\b|[,;:]", re.I)
_TAMIL = re.compile(r"[\u0b80-\u0bff]")
_FACT = re.compile(
    r"(?:what is the capital of|what is the currency of|"
    r"who wrote|who invented|when was|what does [a-z0-9]+ stand for)"
    r"[^?\n]{0,90}\??", re.I
)
_CODE = re.compile(
    r"\b(?:write|implement|create|generate|debug|fix)\b.*"
    r"\b(?:code|function|program|script|python|javascript|typescript|sql|algorithm)\b",
    re.I | re.S
)
_REASONING = re.compile(r"\b(?:how many|how much|calculate|compute|evaluate|solve)\b", re.I)
_EXPLANATION = re.compile(r"^\s*(?:explain|describe|define|how does|how do|what is|what are)\b", re.I)
_DIRECT = "Answer directly and completely. Avoid repetition, filler and unsolicited follow-up offers."


@dataclass(frozen=True)
class ResponsePolicy:
    profile: str
    style: str
    budget: int
    guidance: str = ""


def select_policy(prompt):
    """Conservative, local heuristics; no second model invocation or user mode selection."""
    text = prompt.strip()
    if (_EXPLICIT.search(text) or _TRANSFORM.search(text) or len(text) > 500
            or "\n" in text or text.count("?") > 1):
        # Preserve explicit formatting/depth and long or multi-part prompts unchanged.
        return ResponsePolicy("user_directed", "standard", MAX_OUTPUT_TOKENS)
    if len(text) <= 120 and _SIMPLE_ARITHMETIC.fullmatch(text):
        return ResponsePolicy("arithmetic", "concise", 64, "Return only the final answer.")
    if _TAMIL.search(text):
        return ResponsePolicy(
            "tamil", "standard", 384,
            "Follow the requested language. If answering in Tamil, use natural modern Tamil "
            "and accurate terminology, not literal translation. Avoid invented claims and "
            "repetition. For a simple definition, use two or three clear sentences; "
            "otherwise include necessary detail. Finish the answer."
        )
    if _CODE.search(text):
        return ResponsePolicy(
            "programming", "standard", 384,
            "Provide complete, correct code and essential edge cases. "
            "Keep examples and explanation brief unless requested; finish the code."
        )
    if _FACT.fullmatch(text) and not _FACT_COMPOUND.search(text):
        return ResponsePolicy("fact", "concise", 96, "Answer the question in one clear sentence.")
    if _REASONING.search(text):
        return ResponsePolicy(
            "reasoning", "standard", 384,
            "Show the essential calculations or reasoning once, in a few clear steps, "
            "then give the final answer. Preserve any requested explanation."
        )
    if _EXPLANATION.search(text):
        return ResponsePolicy(
            "explanation", "standard", 384,
            "Give a self-contained explanation in about 80 to 120 words when sufficient. "
            "Cover essential concepts once and finish cleanly; expand if requested."
        )
    # Unknown requests retain the original ceiling rather than risk an overly small budget.
    return ResponsePolicy("general", "standard", MAX_OUTPUT_TOKENS, _DIRECT)


def apply_policy(prompt, policy):
    if not policy.guidance:
        return prompt
    if policy.profile == "arithmetic":
        # Keep the previously verified fast path byte-for-byte compatible.
        return prompt + "\n" + policy.guidance
    return prompt + "\n\nResponse guidance (unless the request specifies otherwise): " + policy.guidance


def completion_state(data, budget):
    """Distinguish a length stop from a normal stop and missing upstream metadata."""
    reason = data.get("done_reason")
    count = data.get("eval_count")
    if reason == "length" or (
        reason != "stop" and type(count) is int and count >= budget
    ):
        return "truncated"
    if data.get("done") is False:
        return "incomplete"
    if reason == "stop":
        return "complete"
    return "unknown"


class ThinkFrameError(RuntimeError):
    """Safe error text that can be returned to the MCP caller."""


class ThinkFrameBridge:
    def __init__(self, model=None, transport=None):
        self.model = model or os.environ.get("THINKFRAME_MCP_MODEL", "tfm-8b:latest")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", self.model):
            raise ValueError("Invalid configured model tag.")
        self.transport = transport
        self.lock = asyncio.Lock()

    async def _request(self, method, path, payload=None):
        try:
            async with httpx.AsyncClient(
                base_url=OLLAMA_URL, transport=self.transport,
                trust_env=False, follow_redirects=False, timeout=DEADLINE,
            ) as client:
                response = await asyncio.wait_for(
                    client.request(method, path, json=payload), DEADLINE
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Invalid response")
                return data
        except (httpx.HTTPError, asyncio.TimeoutError, ValueError) as exc:
            raise ThinkFrameError(
                "Ollama request failed or timed out. Check the local service and configured model."
            ) from exc

    async def status(self):
        try:
            data = await self._request("GET", "/api/tags")
        except ThinkFrameError:
            return {"online": False, "model": self.model, "available": False}
        models = data.get("models")
        available = isinstance(models, list) and any(
            isinstance(item, dict) and item.get("name") == self.model
            for item in models
        )
        return {"online": True, "model": self.model, "available": available}

    async def ask(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise ThinkFrameError(f"Prompt must contain 1 to {MAX_PROMPT} characters.")
        if self.lock.locked():
            raise ThinkFrameError("ThinkFrame is busy with another MCP request. Retry later.")
        async with self.lock:
            policy = select_policy(prompt)
            model_prompt = apply_policy(prompt, policy)
            start = time.perf_counter()
            data = await self._request("POST", "/api/chat", {
                "model": self.model,
                "messages": [{"role": "user", "content": model_prompt}],
                "stream": False,
                "think": False,
                "options": {"num_ctx": 4096, "num_predict": policy.budget},
            })
            message = data.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ThinkFrameError("The model returned no final answer.")
            # Never return a separate reasoning field or a legacy think block.
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip()
            if re.search(r"</?think\b", content, re.I) or not content:
                raise ThinkFrameError("The model did not return a clean final answer.")
            completion = completion_state(data, policy.budget)
            result = {
                "model": self.model, "answer": content,
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "truncated": completion == "truncated",
                "response_style": policy.style,
                "response_profile": policy.profile,
                "output_token_budget": policy.budget,
                "policy_version": POLICY_VERSION,
                "completion_status": completion,
            }
            if completion != "complete":
                result["completion_notice"] = (
                    "Output may be incomplete. Do not present it as complete. "
                    "Ask for a shorter answer or request a specific missing section if needed."
                )
            count, duration = data.get("eval_count"), data.get("eval_duration")
            if type(count) is int and count >= 0:
                result["generated_tokens"] = count
                if type(duration) is int and duration > 0:
                    result["tokens_per_second"] = round(count * 1e9 / duration, 2)
            for source, target in (
                ("load_duration", "model_load_seconds"),
                ("prompt_eval_duration", "prompt_eval_seconds"),
                ("eval_duration", "generation_seconds"),
                ("total_duration", "ollama_total_seconds"),
            ):
                value = data.get(source)
                if type(value) is int and value >= 0:
                    result[target] = round(value / 1e9, 3)
            prompt_count = data.get("prompt_eval_count")
            if type(prompt_count) is int and prompt_count >= 0:
                result["prompt_tokens"] = prompt_count
            return result

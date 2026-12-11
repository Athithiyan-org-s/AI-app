"""Bounded, loopback-only access to the configured ThinkFrame model."""
import asyncio
import os
import re
import time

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
            concise = len(prompt) <= 120 and _SIMPLE_ARITHMETIC.fullmatch(prompt) is not None
            model_prompt = prompt + "\nReturn only the final answer." if concise else prompt
            start = time.perf_counter()
            data = await self._request("POST", "/api/chat", {
                "model": self.model,
                "messages": [{"role": "user", "content": model_prompt}],
                "stream": False,
                "think": False,
                "options": {"num_ctx": 4096, "num_predict": MAX_OUTPUT_TOKENS},
            })
            message = data.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ThinkFrameError("The model returned no final answer.")
            # Never return a separate reasoning field or a legacy think block.
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            if "<think>" in content or "</think>" in content or not content:
                raise ThinkFrameError("The model did not return a clean final answer.")
            result = {
                "model": self.model, "answer": content,
                "elapsed_seconds": round(time.perf_counter() - start, 3),
                "truncated": data.get("done_reason") == "length",
                "response_style": "concise" if concise else "standard",
            }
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

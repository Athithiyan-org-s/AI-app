"""Ollama model discovery and streaming adapter. Never expose raw reasoning."""
import base64
import json
import math
import os
import re
from urllib import request
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit


# TFM-1.0 transport policy. The caller must select and persist the actual engine.
def select_tfm_engine(question, has_images, mode="standard"):
    if not has_images:
        return "tfm-8b:latest"
    advanced = mode == "deep" or re.search(
        r"\b(?:compare|complex|detailed|reason|solve|calculate|evaluate|analyze|analyse|debug|prove|derive|optimize)\b",
        question, re.IGNORECASE,
    )
    return "qwen3-vl:8b-thinking" if advanced else "qwen3-vl:4b-instruct"


def apply_tfm_transport_policy(payload):
    model = str(payload.get("model", "")).lower()
    if model not in ("qwen3-vl:4b-instruct", "qwen3-vl:8b-thinking"):
        return
    payload["options"]["num_ctx"] = 4096
    payload["options"].pop("num_gpu", None)
    payload["keep_alive"] = 60
    if model == "qwen3-vl:4b-instruct":
        payload.pop("think", None)


class ProviderError(Exception):
    pass


class DemoProvider:
    def list_models(self):
        return ["Demo"]

    def stream(self, messages, *, model=None, on_status=None, on_stats=None):
        if on_status:
            on_status("Generating demo response")
        for part in ("Demo mode: ", "the chat interface and persistence are working. ",
                     "Start Ollama and select a locally installed model to receive real AI responses."):
            yield part


class OllamaProvider:
    def __init__(self, base_url, model, timeout=180, username="", password=""):
        url = urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("OLLAMA_BASE_URL must be a trusted HTTP(S) server URL.")
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/api/chat"
        self.model = model
        self.timeout = timeout
        self.username = username or os.getenv("OLLAMA_BASIC_AUTH_USER", "")
        self.password = password or os.getenv("OLLAMA_BASIC_AUTH_PASSWORD", "")

    def auth_headers(self):
        if not self.password:
            return {}
        token = base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode("ascii")
        return {"Authorization": "Basic " + token, "ngrok-skip-browser-warning": "true"}

    @staticmethod
    def opener():
        return request.build_opener(request.ProxyHandler({}))

    @staticmethod
    def error_message(exc):
        if isinstance(exc, HTTPError):
            code = exc.code
            if code == 404:
                return "Ollama could not find the selected model or API endpoint. Refresh the model list."
            if code in (429, 503):
                return "Ollama is busy or temporarily unavailable. Try again."
            if code >= 500:
                return "Ollama reported a server error (HTTP %s). Check model memory requirements and the Ollama logs." % code
            return "Ollama rejected the request (HTTP %s)." % code
        if isinstance(exc, TimeoutError) or (isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError)):
            return "Ollama response timed out. Try a smaller model or increase AI_APP_INFERENCE_TIMEOUT."
        if isinstance(exc, URLError):
            return "Cannot reach Ollama. Check that the service is running."
        if isinstance(exc, (ValueError, UnicodeError)):
            return "Ollama returned invalid data."
        return "Ollama connection failed. Check the service and model."

    def list_models(self):
        try:
            target = self.base_url + "/api/tags"
            headers = self.auth_headers()
            req_or_url = request.Request(target, headers=headers) if headers else target
            with self.opener().open(req_or_url, timeout=8) as response:
                body = response.read(1_000_001)
            if len(body) > 1_000_000:
                raise ProviderError("Ollama model list exceeded the response limit.")
            data = json.loads(body)
            models = data.get("models") if isinstance(data, dict) else None
            if not isinstance(models, list):
                raise ProviderError("Ollama returned an invalid model list.")
            names = []
            for item in models:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("model")
                    if isinstance(name, str) and 0 < len(name) <= 256:
                        names.append(name)
            return sorted(set(names), key=str.casefold)
        except (OSError, ValueError) as exc:
            raise ProviderError(self.error_message(exc)) from exc

    def stream(self, messages, *, model=None, on_status=None, on_stats=None, think=None, options=None, keep_alive=None):
        payload = {
            "model": model or self.model,
            "messages": messages,
            "stream": True,
            "options": {"num_predict": 1024, **(options or {})},
        }
        if think is not None:
            payload["think"] = think
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        apply_tfm_transport_policy(payload)
        body = json.dumps(payload).encode()
        req = request.Request(self.url, data=body, headers={"Content-Type": "application/json", **self.auth_headers()})
        thinking = False
        generating = False
        if on_status:
            on_status("Loading model or processing prompt")
        try:
            with self.opener().open(req, timeout=self.timeout) as response:
                while True:
                    line = response.readline(1_000_001)
                    if not line:
                        break
                    if len(line) > 1_000_000:
                        raise ProviderError("Oversized model response.")
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ProviderError("Invalid model response.")
                    if event.get("error"):
                        raise ProviderError("Ollama reported an inference error. Check the Ollama logs and available memory.")
                    message = event.get("message") or {}
                    if not isinstance(message, dict):
                        raise ProviderError("Invalid model message.")
                    content = message.get("content", "")
                    if not isinstance(content, str):
                        raise ProviderError("Invalid model text.")
                    if message.get("thinking") and not thinking and not generating:
                        thinking = True
                        if on_status:
                            on_status("Model is processing the question")
                    if content:
                        if not generating:
                            generating = True
                            if on_status:
                                on_status("Generating response")
                        yield content
                    if event.get("done") is True:
                        if on_stats:
                            stats = {}
                            for key in ("eval_count", "eval_duration", "total_duration", "load_duration", "prompt_eval_count"):
                                value = event.get(key)
                                if type(value) in (int, float) and 0 <= value <= 1e15 and math.isfinite(value):
                                    stats[key] = value
                            on_stats(stats)
                        return
        except (OSError, ValueError) as exc:
            raise ProviderError(self.error_message(exc)) from exc
        raise ProviderError("Model stream ended before completion.")

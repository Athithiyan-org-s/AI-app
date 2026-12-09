"""Model adapter boundary: stream assistant text, not hidden reasoning."""
import json
from urllib import request
from urllib.parse import urlsplit


class ProviderError(Exception):
    pass


class DemoProvider:
    def stream(self, messages):
        for part in ("Demo mode: ", "the chat interface and persistence are working. ",
                     "Start Ollama and select a locally installed model to receive real AI responses."):
            yield part


class OllamaProvider:
    def __init__(self, base_url, model):
        url = urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("OLLAMA_BASE_URL must be a trusted HTTP(S) server URL.")
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model = model

    def stream(self, messages):
        body = json.dumps({"model": self.model, "messages": messages, "stream": True,
                           "options": {"num_predict": 1024}}).encode()
        req = request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            # Disable implicit proxying of private chat context.
            opener = request.build_opener(request.ProxyHandler({}))
            with opener.open(req, timeout=90) as response:
                while True:
                    line = response.readline(1_000_001)
                    if not line:
                        break
                    if len(line) > 1_000_000:
                        raise ProviderError("Oversized model response.")
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict) or event.get("error"):
                        raise ProviderError("Model returned an error.")
                    message = event.get("message") or {}
                    if not isinstance(message, dict):
                        raise ProviderError("Invalid model message.")
                    content = message.get("content", "")
                    if not isinstance(content, str):
                        raise ProviderError("Invalid model text.")
                    if content:
                        yield content
                    if event.get("done") is True:
                        return
        except (OSError, ValueError) as exc:
            raise ProviderError("Ollama unavailable or returned invalid data. Check that it is running and the configured model is installed.") from exc
        raise ProviderError("Model stream ended before completion.")

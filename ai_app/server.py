"""Local-only HTTP transport and chat orchestration."""
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from .providers import DemoProvider, OllamaProvider, ProviderError
from .reasoning_router import route_reasoning
from .store import Store

WEB = Path(__file__).resolve().parent.parent / "web"
CHAT_PATH = re.compile(r"/api/chats/([0-9a-f]{32})")
SYSTEM = {"role": "system", "content": "You are a helpful AI assistant. Be accurate, clear, and acknowledge uncertainty."}


@dataclass(frozen=True)
class Config:
    provider: str = "ollama"
    model: str = "gpt-oss:20b"
    base_url: str = "http://127.0.0.1:11434"
    db: str = "data/chat.sqlite3"
    port: int = 8000
    inference_timeout: int = 180

    @classmethod
    def from_env(cls):
        return cls(os.getenv("AI_APP_PROVIDER", "ollama"),
                   os.getenv("AI_APP_MODEL", "gpt-oss:20b"),
                   os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
                   os.getenv("AI_APP_DB", "data/chat.sqlite3"),
                   int(os.getenv("AI_APP_PORT", "8000")),
                   int(os.getenv("AI_APP_INFERENCE_TIMEOUT", "180")))


class RequestError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, fmt, *args):
        # Avoid logging chat IDs, URLs, or message contents.
        pass

    def headers_for(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; font-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def send_json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.headers_for(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def require_local(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update(("127.0.0.1", "localhost"))
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if (host not in allowed or (origin and origin != f"http://{host}") or
                self.headers.get("Sec-Fetch-Site") == "cross-site"):
            raise RequestError(403, "Only the local application origin is allowed.")

    def read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(415, "Use application/json.")
        if self.headers.get("Transfer-Encoding"):
            raise RequestError(400, "Transfer encoding not supported.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise RequestError(413, "Request body exceeds limits or is empty.")
            body = self.rfile.read(length)
            if len(body) != length:
                raise RequestError(400, "Incomplete request.")
            obj = json.loads(body)
        except (ValueError, UnicodeError, TimeoutError) as exc:
            raise RequestError(400, "Invalid JSON request.") from exc
        if not isinstance(obj, dict):
            raise RequestError(400, "Expected a JSON object.")
        return obj

    def route(self, method):
        self.require_local()
        path = urlsplit(self.path).path
        store = self.server.store
        if method == "GET":
            if path in ("/", "/app.js", "/styles.css", "/markdown.js", "/theme-init.js", "/favicon.svg"):
                name, kind = {"/": ("index.html", "text/html; charset=utf-8"),
                              "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                              "/theme-init.js": ("theme-init.js", "text/javascript; charset=utf-8"),
                              "/favicon.svg": ("favicon.svg", "image/svg+xml"),
                              "/markdown.js": ("markdown.js", "text/javascript; charset=utf-8"),
                              "/styles.css": ("styles.css", "text/css; charset=utf-8")}[path]
                data = (WEB / name).read_bytes()
                self.headers_for(200, kind, len(data))
                self.wfile.write(data)
                return
            if path.startswith("/vendor/"):
                rel = path.removeprefix("/vendor/")
                if not rel or ".." in rel or "\\" in rel or rel.startswith("/"):
                    raise RequestError(404, "Not found.")
                vendor_root = (WEB / "vendor").resolve()
                target = (vendor_root / rel).resolve()
                if not str(target).startswith(str(vendor_root)) or not target.is_file():
                    raise RequestError(404, "Not found.")
                mime = {
                    ".js": "text/javascript; charset=utf-8",
                    ".css": "text/css; charset=utf-8",
                    ".woff2": "font/woff2",
                    ".woff": "font/woff",
                    ".ttf": "font/ttf",
                }.get(target.suffix.lower())
                if not mime:
                    raise RequestError(404, "Not found.")
                data = target.read_bytes()
                self.headers_for(200, mime, len(data))
                self.wfile.write(data)
                return
            if path == "/api/config":
                cfg = self.server.config
                return self.send_json(200, {"provider": cfg.provider,
                                            "model": cfg.model if cfg.provider == "ollama" else "Demo"})
            if path == "/api/models":
                try:
                    models = self.server.provider.list_models()
                except ProviderError as exc:
                    raise RequestError(503, str(exc)) from exc
                return self.send_json(200, {"models": models})
            if path == "/api/chats":
                return self.send_json(200, {"chats": store.list()})
        if method == "POST" and path == "/api/chats":
            fork = self.read_json().get("fork")
            if fork is not None:
                if (not isinstance(fork, dict) or not isinstance(fork.get("chat_id"), str)
                        or type(fork.get("before_id")) is not int):
                    raise RequestError(400, "Invalid revision.")
                new_id = store.fork(fork["chat_id"], fork["before_id"])
                if new_id is None:
                    raise RequestError(404, "Original message unavailable.")
                return self.send_json(201, {"id": new_id})
            return self.send_json(201, {"id": store.create()})
        if method == "POST" and path in ("/api/chat", "/api/retry"):
            body = self.read_json()
            chat_id, message = body.get("chat_id"), body.get("message")
            retry = path == "/api/retry"
            model = body.get("model")
            if not isinstance(chat_id, str) or not re.fullmatch(r"[0-9a-f]{32}", chat_id):
                raise RequestError(400, "Valid chat ID required.")
            if not retry and (not isinstance(message, str) or not 0 < len(message.strip()) <= 12000):
                raise RequestError(400, "Message must contain 1–12000 characters.")
            if model is not None and (not isinstance(model, str) or not 0 < len(model) <= 256):
                raise RequestError(400, "Invalid model selection.")
            return self.generate(chat_id, None if retry else message.strip(), model, retry)
        match = CHAT_PATH.fullmatch(path)
        if match:
            chat_id = match.group(1)
            if method == "GET":
                chat = store.get(chat_id)
                if chat is not None:
                    return self.send_json(200, chat)
                raise RequestError(404, "Conversation not found.")
            if method in ("PATCH", "DELETE"):
                if not self.server.generation.acquire(blocking=False):
                    raise RequestError(409, "A response is still generating.")
                try:
                    if method == "PATCH":
                        title = self.read_json().get("title")
                        if not isinstance(title, str) or not 0 < len(title.strip()) <= 100:
                            raise RequestError(400, "Title must contain 1–100 characters.")
                        ok = store.rename(chat_id, title.strip())
                    else:
                        ok = store.delete(chat_id)
                    if not ok:
                        raise RequestError(404, "Conversation not found.")
                    return self.send_json(200, {"ok": True})
                finally:
                    self.server.generation.release()
        raise RequestError(404, "Not found.")

    def generate(self, chat_id, message, model=None, retry=False):
        if not self.server.generation.acquire(blocking=False):
            raise RequestError(409, "A response is still generating. Try again shortly.")
        try:
            store = self.server.store
            chat = store.get(chat_id)
            if chat is None:
                raise RequestError(404, "Conversation not found.")
            if model is not None:
                try:
                    if model not in self.server.provider.list_models():
                        raise RequestError(400, "Model is not installed. Refresh the model list.")
                except ProviderError as exc:
                    raise RequestError(503, str(exc)) from exc
            previous_reply = None
            if retry:
                history = chat["messages"]
                if not history or not any(m["role"] == "user" for m in history):
                    raise RequestError(400, "There is no message to retry.")
                if history[-1]["role"] == "assistant":
                    previous_reply = history[-1]["id"]
            else:
                store.add(chat_id, "user", message)
            prior_turns = store.recent(chat_id, before_id=previous_reply)
            last_user = next((m["content"] for m in reversed(prior_turns) if m["role"] == "user"), "")
            decision = route_reasoning(
                message or last_user,
                history=prior_turns[:-1] if not retry and prior_turns else prior_turns,
                kind="retry" if retry else "chat",
                has_attachment=bool(message and "\n\nFile: " in message),
            )
            logging.info("Reasoning router resolved mode=%s confidence=%.2f escalated=%s",
                         decision.mode, decision.confidence, decision.escalated)
            mode_instruction = {
                "fast": "Respond concisely and directly.",
                "standard": "Keep internal thinking brief (under 60 words), then give a clear, accurate, well-structured answer.",
                "deep": "Think carefully step by step, verify edge cases, and provide a thorough, verified response.",
            }[decision.mode]
            sys_msg = {"role": "system", "content": SYSTEM["content"] + " " + mode_instruction}
            context = [sys_msg, *prior_turns]
            self.headers_for(200, "application/x-ndjson; charset=utf-8")
            self.close_connection = True

            def emit(event):
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            parts, size = [], 0
            try:
                stream_kwargs = {}
                if isinstance(self.server.provider, OllamaProvider):
                    stream_kwargs = {
                        "think": decision.think,
                        "keep_alive": int(os.getenv("OLLAMA_KEEP_ALIVE", "-1")),
                        "options": {
                            "num_gpu": int(os.getenv("OLLAMA_NUM_GPU", "15")),
                            "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "2048")),
                            "num_batch": int(os.getenv("OLLAMA_NUM_BATCH", "128")),
                            "num_predict": decision.num_predict,
                        },
                    }
                stream = self.server.provider.stream(
                    context, model=model,
                    on_status=lambda text: emit({"type": "status", "text": text}),
                    on_stats=lambda stats: emit({"type": "stats", "stats": stats}),
                    **stream_kwargs)
                try:
                    for part in stream:
                        size += len(part)
                        if size > 32000:
                            raise ProviderError("Response exceeded the output limit.")
                        parts.append(part)
                        emit({"type": "delta", "text": part})
                finally:
                    stream.close()
                reply = "".join(parts)
                if not reply.strip():
                    raise ProviderError("The model returned no answer.")
                if previous_reply is not None:
                    store.replace_reply(chat_id, previous_reply, reply)
                else:
                    store.add(chat_id, "assistant", reply)
                emit({"type": "done"})
            except ProviderError as exc:
                logging.warning("Provider failure: %s", str(exc))
                emit({"type": "error", "message": str(exc)})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                # Browser disconnected; closing the provider stream releases its connection.
                return
            except Exception as exc:
                logging.error("Generation failure (%s)", type(exc).__name__)
                emit({"type": "error", "message": "Generation failed. Please try again."})
        finally:
            self.server.generation.release()

    def dispatch(self, method):
        try:
            self.route(method)
        except RequestError as exc:
            try:
                self.send_json(exc.status, {"error": exc.message})
            except OSError:
                pass
        except OSError:
            # A disconnected client must not trigger a second response.
            pass
        except Exception as exc:
            logging.error("HTTP request failure (%s)", type(exc).__name__)
            try:
                self.send_json(500, {"error": "Unexpected server error."})
            except OSError:
                pass

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def do_PATCH(self):
        self.dispatch("PATCH")

    def do_DELETE(self):
        self.dispatch("DELETE")


def make_server(config):
    if config.provider not in ("ollama", "demo"):
        raise ValueError("AI_APP_PROVIDER must be ollama or demo.")
    if not 10 <= config.inference_timeout <= 1800:
        raise ValueError("AI_APP_INFERENCE_TIMEOUT must be 10–1800 seconds.")
    provider = DemoProvider() if config.provider == "demo" else OllamaProvider(
        config.base_url, config.model, config.inference_timeout)
    store = Store(config.db)
    server = ThreadingHTTPServer(("127.0.0.1", config.port), Handler)
    server.config = config
    server.store = store
    server.provider = provider
    server.generation = threading.Lock()
    return server


if __name__ == "__main__":
    with make_server(Config.from_env()) as app:
        print(f"ThinkFrame AI: http://127.0.0.1:{app.server_port} ({app.config.provider})", flush=True)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass

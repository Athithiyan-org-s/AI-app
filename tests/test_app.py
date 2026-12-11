import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from ai_app.providers import OllamaProvider, ProviderError
from ai_app.server import Config, make_server
from ai_app.store import Store


class PersistenceTests(unittest.TestCase):
    def test_persistence_and_cascade(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "chat.db"
            store = Store(path)
            chat = store.create()
            other = store.create()
            store.add(chat, "user", "Hello")
            store.add(chat, "assistant", "Hi")
            reopened = Store(path)
            self.assertEqual(reopened.get(chat)["title"], "Hello")
            self.assertEqual([m["content"] for m in reopened.get(chat)["messages"]], ["Hello", "Hi"])
            self.assertEqual(reopened.get(other)["messages"], [])
            self.assertTrue(reopened.rename(chat, "Renamed"))
            self.assertEqual(reopened.get(chat)["title"], "Renamed")
            self.assertTrue(reopened.delete(chat))
            self.assertIsNone(reopened.get(chat))
            with reopened.connection() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM messages WHERE chat_id=?", (chat,)).fetchone()[0], 0)

    def test_context_limits(self):
        with tempfile.TemporaryDirectory() as root:
            store = Store(Path(root) / "chat.db")
            chat = store.create()
            for i in range(25):
                store.add(chat, "user", str(i))
            self.assertEqual(len(store.recent(chat)), 20)
            self.assertEqual(store.recent(chat)[-1]["content"], "24")


class ProviderTests(unittest.TestCase):
    @patch("ai_app.providers.request.build_opener")
    def test_stream_only_final_content(self, builder):
        builder.return_value.open.return_value = io.BytesIO(
            b'{"message":{"thinking":"private","content":"Hello "},"done":false}\n'
            b'{"message":{"content":"world"},"done":true}\n')
        provider = OllamaProvider("http://127.0.0.1:11434", "test")
        self.assertEqual("".join(provider.stream([{"role":"user","content":"Hi"}])), "Hello world")
        req = builder.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertTrue(json.loads(req.data)["stream"])

    @patch("ai_app.providers.request.build_opener")
    def test_incomplete_stream(self, builder):
        builder.return_value.open.return_value = io.BytesIO(b'{"message":{"content":"partial"},"done":false}\n')
        with self.assertRaises(ProviderError):
            list(OllamaProvider("http://localhost:11434", "test").stream([]))


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = make_server(Config(provider="demo", db=str(Path(self.temp.name) / "db"), port=0))
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()
        self.temp.cleanup()

    def call(self, path, method="GET", body=None, headers=None):
        h = dict(headers or {})
        data = None if body is None else json.dumps(body).encode()
        if data is not None:
            h["Content-Type"] = "application/json"
        req = Request(self.base + path, data=data, method=method, headers=h)
        with urlopen(req, timeout=5) as response:
            return response.status, response.read().decode()

    def test_chat_stream_and_history(self):
        self.assertIn("What can I help you with?", self.call("/")[1])
        chat_id = json.loads(self.call("/api/chats", "POST", {})[1])["id"]
        code, stream = self.call("/api/chat", "POST", {"chat_id":chat_id, "message":"Hello"})
        self.assertEqual(code, 200)
        events = [json.loads(line) for line in stream.splitlines()]
        self.assertEqual(events[-1], {"type":"done"})
        self.assertIn("Demo mode:", "".join(e.get("text","") for e in events))
        result = json.loads(self.call("/api/chats/" + chat_id)[1])
        self.assertEqual([m["role"] for m in result["messages"]], ["user","assistant"])
        self.call("/api/chats/" + chat_id, "PATCH", {"title":"Example"})
        self.assertEqual(json.loads(self.call("/api/chats/" + chat_id)[1])["title"], "Example")
        self.call("/api/chats/" + chat_id, "DELETE")
        with self.assertRaises(HTTPError) as missing:
            self.call("/api/chats/" + chat_id)
        self.assertEqual(missing.exception.code, 404)

    def test_cross_origin_rejected(self):
        with self.assertRaises(HTTPError) as err:
            self.call("/api/chats", "POST", {}, {"Origin":"https://external.example"})
        self.assertEqual(err.exception.code, 403)

    def test_invalid_message(self):
        chat_id = json.loads(self.call("/api/chats", "POST", {})[1])["id"]
        with self.assertRaises(HTTPError) as err:
            self.call("/api/chat", "POST", {"chat_id":chat_id, "message":" "})
        self.assertEqual(err.exception.code, 400)
        self.assertEqual(json.loads(self.call("/api/chats/" + chat_id)[1])["messages"], [])

    def test_generation_lock(self):
        chat_id = json.loads(self.call("/api/chats", "POST", {})[1])["id"]
        self.server.generation.acquire()
        try:
            with self.assertRaises(HTTPError) as err:
                self.call("/api/chat", "POST", {"chat_id":chat_id, "message":"Hi"})
            self.assertEqual(err.exception.code, 409)
        finally:
            self.server.generation.release()


if __name__ == "__main__":
    unittest.main()

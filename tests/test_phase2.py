import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from ai_app.providers import OllamaProvider, ProviderError
import test_app


class DiscoveryTests(unittest.TestCase):
    @patch("ai_app.providers.request.build_opener")
    def test_discovery_deduplicates(self, builder):
        builder.return_value.open.return_value = io.BytesIO(
            b'{"models":[{"name":"thinkframe-ai:8b-fast"},{"name":"qwen3:4b"},{"model":"qwen3:4b"}]}')
        provider = OllamaProvider("http://localhost:11434", "unused")
        self.assertEqual(provider.list_models(), ["qwen3:4b", "thinkframe-ai:8b-fast"])
        self.assertEqual(builder.return_value.open.call_args.args[0], "http://localhost:11434/api/tags")

    @patch("ai_app.providers.request.build_opener")
    def test_status_stats_and_selected_model(self, builder):
        builder.return_value.open.return_value = io.BytesIO(
            b'{"message":{"thinking":"private"},"done":false}\n'
            b'{"message":{"content":"OK"},"done":true,"eval_count":2,"eval_duration":1000000000}\n')
        provider = OllamaProvider("http://localhost:11434", "unused")
        statuses, stats = [], []
        output = "".join(provider.stream([], model="chosen", on_status=statuses.append, on_stats=stats.append))
        self.assertEqual(output, "OK")
        self.assertIn("Model is processing the question", statuses)
        self.assertEqual(stats[0]["eval_count"], 2)
        self.assertEqual(json.loads(builder.return_value.open.call_args.args[0].data)["model"], "chosen")

    @patch("ai_app.providers.request.build_opener")
    def test_timeout_message(self, builder):
        builder.return_value.open.side_effect = TimeoutError()
        with self.assertRaisesRegex(ProviderError, "timed out"):
            list(OllamaProvider("http://localhost:11434", "test").stream([]))


class Phase2HttpTests(test_app.HttpTests):
    def make_chat(self):
        return json.loads(self.call("/api/chats", "POST", {})[1])["id"]

    def test_models_and_reject_unknown(self):
        self.assertEqual(json.loads(self.call("/api/models")[1])["models"], ["Demo"])
        chat = self.make_chat()
        with self.assertRaises(HTTPError) as err:
            self.call("/api/chat", "POST", {"chat_id":chat,"model":"unknown","message":"Hi"})
        self.assertEqual(err.exception.code, 400)
        self.assertEqual(json.loads(self.call("/api/chats/" + chat)[1])["messages"], [])

    def test_regenerate_replaces_without_duplicate_user(self):
        chat = self.make_chat()
        self.call("/api/chat", "POST", {"chat_id":chat,"model":"Demo","message":"Hi"})
        original = json.loads(self.call("/api/chats/" + chat)[1])["messages"]
        self.assertIn('"type": "done"', self.call("/api/retry", "POST", {"chat_id":chat,"model":"Demo"})[1])
        newer = json.loads(self.call("/api/chats/" + chat)[1])["messages"]
        self.assertEqual(len(newer), 2)
        self.assertEqual([m["id"] for m in original], [m["id"] for m in newer])
        self.assertEqual(newer[0]["content"], "Hi")

    def test_failed_retry_preserves_previous_answer(self):
        chat = self.make_chat()
        self.call("/api/chat", "POST", {"chat_id":chat,"message":"Hi"})
        original = json.loads(self.call("/api/chats/" + chat)[1])["messages"]
        def fail(*args, **kwargs):
            raise ProviderError("Test failure")
            yield ""
        with patch.object(self.server.provider, "stream", fail):
            stream = self.call("/api/retry", "POST", {"chat_id":chat})[1]
        self.assertIn('"type": "error"', stream)
        self.assertEqual(json.loads(self.call("/api/chats/" + chat)[1])["messages"], original)

    def test_retry_after_failure(self):
        chat = self.make_chat()
        def fail(*args, **kwargs):
            raise ProviderError("Test failure")
            yield ""
        with patch.object(self.server.provider, "stream", fail):
            self.call("/api/chat", "POST", {"chat_id":chat,"message":"Hi"})
        self.call("/api/retry", "POST", {"chat_id":chat})
        self.assertEqual([m["role"] for m in json.loads(self.call("/api/chats/" + chat)[1])["messages"]], ["user","assistant"])

    def test_markdown_script_served(self):
        self.assertIn("renderMarkdown", self.call("/markdown.js")[1])

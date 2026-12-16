import json
import unittest
from unittest.mock import patch

from ai_app.reasoning_router import route_reasoning
from ai_app.providers import OllamaProvider
import test_app


class ReasoningRouterTests(unittest.TestCase):
    def test_benchmark_cases(self):
        cases = [
            ("Hello", "fast", False),
            ("What is 17 + 25?", "fast", False),
            ("Translate Hello into Tamil", "fast", False),
            ("Explain artificial intelligence", "standard", True),
            ("Write a Python program to sort numbers", "standard", True),
            ("Explain the difference between SQL and NoSQL", "standard", True),
            ("Solve a complex multi-step mathematical proof", "deep", True),
            ("Debug a distributed system with concurrency failures", "deep", True),
            ("Design a scalable multi-tenant AI platform", "deep", True),
        ]
        for msg, expected_mode, expected_think in cases:
            decision = route_reasoning(msg)
            self.assertEqual(decision.mode, expected_mode, f"Failed for {msg}: {decision}")
            self.assertEqual(decision.think, expected_think, f"Think mismatch for {msg}")

    def test_short_complex_and_long_simple(self):
        self.assertEqual(route_reasoning("Prove √2 is irrational").mode, "deep")
        self.assertEqual(route_reasoning("Debug deadlock").mode, "deep")
        long_simple = (
            "Hello! Hope you are doing well today. Could you please translate the word "
            "'Welcome' into Tamil for me? Thank you very much!"
        )
        self.assertEqual(route_reasoning(long_simple).mode, "fast")

    def test_tamil_and_followups_and_low_confidence(self):
        self.assertEqual(route_reasoning("வணக்கம்").mode, "fast")
        self.assertEqual(route_reasoning("செயற்கை நுண்ணறிவு என்றால் என்ன? விளக்குக").mode, "standard")
        self.assertEqual(
            route_reasoning("பரவலாக்கப்பட்ட தரவுத்தளத்தில் concurrency பிழையை சரிசெய்து கட்டமைக்கவும்").mode,
            "deep",
        )
        follow = route_reasoning(
            "explain further",
            history=[{"role": "user", "content": "What is 17 + 25?"}],
            previous_job={"mode": "fast", "status": "done"},
        )
        self.assertEqual(follow.mode, "standard")
        self.assertTrue(follow.escalated)
        self.assertEqual(route_reasoning("Kubernetes?").mode, "standard")

    def test_local_server_uses_auto_router_for_ollama(self):
        import tempfile
        import threading
        from pathlib import Path
        from urllib import request

        captured = {}

        def fake_stream(messages, *, model=None, on_status=None, on_stats=None, **kwargs):
            captured.update(kwargs)
            yield "42"

        with tempfile.TemporaryDirectory() as tmp:
            server = test_app.make_server(test_app.Config(provider="demo", db=str(Path(tmp) / "chat.sqlite3"), port=0))
            try:
                ollama_provider = OllamaProvider("http://127.0.0.1:11434", "tfm-8b:latest")
                server.provider = ollama_provider
                with patch.object(ollama_provider, "list_models", return_value=["tfm-8b:latest"]), \
                     patch.object(ollama_provider, "stream", side_effect=fake_stream):
                    port = server.server_port
                    t = threading.Thread(target=server.serve_forever, daemon=True)
                    t.start()
                    try:
                        req = request.Request(
                            f"http://127.0.0.1:{port}/api/chats",
                            data=b"{}",
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with request.urlopen(req) as resp:
                            chat_id = json.loads(resp.read())["id"]
                        chat_req = request.Request(
                            f"http://127.0.0.1:{port}/api/chat",
                            data=json.dumps({"chat_id": chat_id, "model": "tfm-8b:latest", "message": "What is 17 + 25?"}).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with request.urlopen(chat_req) as resp:
                            body = resp.read().decode()
                        self.assertIn('"type": "done"', body)
                        self.assertEqual(captured.get("think"), False)
                        self.assertEqual(captured.get("options", {}).get("num_ctx"), 2048)
                    finally:
                        server.shutdown()
            finally:
                server.server_close()

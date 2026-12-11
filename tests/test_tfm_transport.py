import json
import unittest
from unittest.mock import patch
from ai_app.providers import OllamaProvider, select_tfm_engine

class TestTFMTransport(unittest.TestCase):
    def test_routing(self):
        self.assertEqual(select_tfm_engine("Hello", False), "tfm-8b:latest")
        self.assertEqual(select_tfm_engine("Extract visible text", True), "qwen3-vl:4b-instruct")
        self.assertEqual(select_tfm_engine("Solve the equation", True), "qwen3-vl:8b-thinking")

    def test_real_provider_payload(self):
        for model, think in [("tfm-8b:latest", True), ("qwen3-vl:4b-instruct", True), ("qwen3-vl:8b-thinking", True)]:
            with self.subTest(model=model):
                provider = OllamaProvider("http://127.0.0.1:11434", model)
                message = {"role": "user", "content": "Test"}
                if model.startswith("qwen3-vl"):
                    message["images"] = ["dGVzdA=="] # transport fixture, not a real image
                with patch.object(provider, "opener") as opener:
                    response = opener.return_value.open.return_value.__enter__.return_value
                    response.readline.side_effect = [b'{"message":{"content":"OK"},"done":true}\n']
                    self.assertEqual(list(provider.stream([message], think=think, options={"num_ctx":2048,"num_gpu":15}, keep_alive=-1)), ["OK"])
                    req = opener.return_value.open.call_args.args[0]
                    body = json.loads(req.data)
                    self.assertEqual(body["model"], model)
                    self.assertEqual(body["messages"], [message])
                    if model == "qwen3-vl:4b-instruct":
                        self.assertNotIn("think", body)
                    else:
                        self.assertTrue(body["think"])
                    if model.startswith("qwen3-vl"):
                        self.assertEqual(body["options"]["num_ctx"], 4096)
                        self.assertNotIn("num_gpu", body["options"])
                        self.assertEqual(body["keep_alive"], 60)
                    else:
                        self.assertEqual(body["options"]["num_ctx"], 2048)
                        self.assertEqual(body["options"]["num_gpu"], 15)
                        self.assertEqual(body["keep_alive"], -1)

if __name__ == "__main__":
    unittest.main()

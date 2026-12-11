import asyncio
import json
import unittest

import httpx

from bridge import MAX_PROMPT, ThinkFrameBridge, ThinkFrameError


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_status_only_reports_configured_model(self):
        def handler(req):
            self.assertEqual(req.url.path, "/api/tags")
            return httpx.Response(200, json={"models": [
                {"name": "tfm-8b:latest"}, {"name": "private-model"}
            ]})
        bridge = ThinkFrameBridge(model="tfm-8b:latest", transport=httpx.MockTransport(handler))
        self.assertEqual(await bridge.status(), {
            "online": True, "model": "tfm-8b:latest", "available": True
        })

    async def test_generation_and_metrics(self):
        def handler(req):
            self.assertEqual(str(req.url), "http://127.0.0.1:11434/api/chat")
            payload = json.loads(req.content)
            self.assertEqual(payload["model"], "tfm-8b:latest")
            self.assertEqual(payload["messages"], [{"role": "user", "content": "17+25?\nReturn only the final answer."}])
            self.assertFalse(payload["think"])
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["options"]["num_predict"], 512)
            return httpx.Response(200, json={
                "message": {"content": "<think>hidden</think>42", "thinking": "private"},
                "eval_count": 10, "eval_duration": 500_000_000,
                "done_reason": "stop",
                "load_duration": 100_000_000, "prompt_eval_duration": 200_000_000,
                "total_duration": 800_000_000, "prompt_eval_count": 12,
            })
        result = await ThinkFrameBridge(model="tfm-8b:latest", transport=httpx.MockTransport(handler)).ask("17+25?")
        self.assertEqual(result["answer"], "42")
        self.assertEqual(result["tokens_per_second"], 20)
        self.assertFalse(result["truncated"])
        self.assertNotIn("thinking", result)
        self.assertEqual(result["response_style"], "concise")
        self.assertEqual(result["model_load_seconds"], 0.1)
        self.assertEqual(result["prompt_eval_seconds"], 0.2)
        self.assertEqual(result["generation_seconds"], 0.5)
        self.assertEqual(result["ollama_total_seconds"], 0.8)
        self.assertEqual(result["prompt_tokens"], 12)

    async def test_simple_unicode_arithmetic(self):
        def handler(req):
            payload = json.loads(req.content)
            self.assertEqual(payload["messages"][0]["content"],
                             "Calculate 125 × 24.\nReturn only the final answer.")
            return httpx.Response(200, json={"message": {"content": "3000"}})
        result = await ThinkFrameBridge(transport=httpx.MockTransport(handler)).ask(
            "Calculate 125 × 24.")
        self.assertEqual(result["response_style"], "concise")
        self.assertEqual(result["answer"], "3000")

    async def test_detailed_requests_unchanged(self):
        for prompt in ("Calculate 125 × 24 and explain your steps.",
                       "Explain artificial intelligence.",
                       "What is 2 + 2? Give a detailed explanation."):
            def handler(req):
                self.assertEqual(json.loads(req.content)["messages"],
                                 [{"role": "user", "content": prompt}])
                return httpx.Response(200, json={"message": {"content": "ok"}})
            result = await ThinkFrameBridge(transport=httpx.MockTransport(handler)).ask(prompt)
            self.assertEqual(result["response_style"], "standard")

    async def test_reject_invalid_prompts_without_network(self):
        def handler(req):
            self.fail("Network request must not occur.")
        bridge = ThinkFrameBridge(transport=httpx.MockTransport(handler))
        for prompt in ("", " ", "a" * (MAX_PROMPT + 1)):
            with self.assertRaises(ThinkFrameError):
                await bridge.ask(prompt)

    async def test_error_does_not_return_upstream_body(self):
        def handler(req):
            return httpx.Response(500, text="sensitive backend detail")
        bridge = ThinkFrameBridge(transport=httpx.MockTransport(handler))
        with self.assertRaises(ThinkFrameError) as exc:
            await bridge.ask("hello")
        self.assertNotIn("sensitive backend detail", str(exc.exception))

    async def test_no_redirect(self):
        def handler(req):
            self.assertEqual(req.url.host, "127.0.0.1")
            return httpx.Response(302, headers={"Location": "https://example.com"})
        bridge = ThinkFrameBridge(transport=httpx.MockTransport(handler))
        with self.assertRaises(ThinkFrameError):
            await bridge.ask("hello")

    async def test_busy_request_is_rejected(self):
        entered, release = asyncio.Event(), asyncio.Event()
        async def handler(req):
            entered.set()
            await release.wait()
            return httpx.Response(200, json={"message": {"content": "ok"}})
        bridge = ThinkFrameBridge(transport=httpx.MockTransport(handler))
        first = asyncio.create_task(bridge.ask("one"))
        await entered.wait()
        try:
            with self.assertRaisesRegex(ThinkFrameError, "busy"):
                await bridge.ask("two")
        finally:
            release.set()
            await first

    async def test_unfinished_reasoning_is_rejected(self):
        def handler(req):
            return httpx.Response(200, json={"message": {"content": "<think>unfinished"}})
        bridge = ThinkFrameBridge(transport=httpx.MockTransport(handler))
        with self.assertRaises(ThinkFrameError):
            await bridge.ask("hello")


if __name__ == "__main__":
    unittest.main()

import asyncio
import json
import unittest

import httpx

from bridge import (
    MAX_PROMPT, MAX_OUTPUT_TOKENS, POLICY_VERSION, ThinkFrameBridge, ThinkFrameError,
    apply_policy, completion_state, select_policy,
)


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
            self.assertEqual(payload["options"]["num_predict"], 64)
            self.assertEqual(payload["options"]["num_ctx"], 4096)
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
        self.assertEqual(result["response_profile"], "arithmetic")
        self.assertEqual(result["output_token_budget"], 64)
        self.assertEqual(result["policy_version"], POLICY_VERSION)
        self.assertEqual(result["completion_status"], "complete")
        self.assertNotIn("completion_notice", result)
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
        for prompt in ("Calculate 125 × 24 step by step.",
                       "Explain artificial intelligence in detail.",
                       "What is 2 + 2? Give a detailed explanation.",
                       "Return only JSON with the answer."):
            def handler(req):
                self.assertEqual(json.loads(req.content)["messages"],
                                 [{"role": "user", "content": prompt}])
                return httpx.Response(200, json={"message": {"content": "ok"}})
            result = await ThinkFrameBridge(transport=httpx.MockTransport(handler)).ask(prompt)
            self.assertEqual(result["response_style"], "standard")
            self.assertEqual(result["response_profile"], "user_directed")
            self.assertEqual(result["output_token_budget"], MAX_OUTPUT_TOKENS)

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


    async def test_adaptive_payload_and_metrics(self):
        calls = []
        def handler(req):
            payload = json.loads(req.content)
            calls.append(payload)
            return httpx.Response(200, json={
                "message": {"content": "answer"}, "done": True, "done_reason": "stop",
                "eval_count": 12, "eval_duration": 2_000_000_000,
            })
        bridge = ThinkFrameBridge(transport=httpx.MockTransport(handler))
        for prompt, profile, budget in (
            ("What is the capital of Japan?", "fact", 96),
            ("How many products can 10 machines make in 12 hours?", "reasoning", 384),
            ("Write a Python function to check whether a number is prime.", "programming", 384),
            ("Solve 2x² − 7x + 3 = 0 and explain the steps.", "reasoning", 384),
            ("செயற்கை நுண்ணறிவு என்றால் என்ன?", "tamil", 384),
            ("Explain how neural networks learn.", "explanation", 384),
        ):
            with self.subTest(profile=profile):
                result = await bridge.ask(prompt)
                payload = calls[-1]
                self.assertEqual(result["response_profile"], profile)
                self.assertEqual(result["output_token_budget"], budget)
                self.assertEqual(payload["options"]["num_predict"], budget)
                self.assertEqual(payload["messages"][0]["role"], "user")
                self.assertTrue(payload["messages"][0]["content"].startswith(prompt))
                self.assertFalse(payload["think"])
                self.assertFalse(payload["stream"])
                self.assertEqual(result["completion_status"], "complete")
                self.assertEqual(result["tokens_per_second"], 6)
        self.assertEqual(len(calls), 6)

    async def test_truncation_preserves_partial_answer_without_retry(self):
        calls = []
        def handler(req):
            calls.append(req)
            return httpx.Response(200, json={
                "message": {"content": "unfinished answer"}, "done": True,
                "done_reason": "length", "eval_count": 384,
            })
        result = await ThinkFrameBridge(transport=httpx.MockTransport(handler)).ask(
            "Explain how neural networks learn."
        )
        self.assertTrue(result["truncated"])
        self.assertEqual(result["completion_status"], "truncated")
        self.assertEqual(result["answer"], "unfinished answer")
        self.assertIn("completion_notice", result)
        self.assertEqual(len(calls), 1)

    async def test_uppercase_reasoning_never_returned(self):
        def handler(req):
            return httpx.Response(200, json={
                "message": {"content": "<THINK>private</THINK>42", "thinking": "private"},
                "done_reason": "stop",
            })
        result = await ThinkFrameBridge(transport=httpx.MockTransport(handler)).ask("hello")
        self.assertEqual(result["answer"], "42")
        self.assertNotIn("thinking", result)

    async def test_malformed_reasoning_rejected(self):
        def handler(req):
            return httpx.Response(200, json={"message": {"content": "<THINK>unfinished"}})
        with self.assertRaises(ThinkFrameError):
            await ThinkFrameBridge(transport=httpx.MockTransport(handler)).ask("hello")


class PolicyTests(unittest.TestCase):
    def test_simple_arithmetic_preserves_fast_path(self):
        for prompt in ("Calculate 72 × 15.", "17+25?", "Compute -5 / 2"):
            with self.subTest(prompt=prompt):
                policy = select_policy(prompt)
                self.assertEqual((policy.profile, policy.budget), ("arithmetic", 64))
                self.assertEqual(apply_policy(prompt, policy), prompt + "\nReturn only the final answer.")

    def test_explicit_and_transform_requests_are_not_rewritten(self):
        for prompt in (
            "Explain this in detail.", "Translate this into Tamil: hello",
            "Return only JSON.", "Write a script with no markdown.",
            "Explain in three sentences.", "செயற்கை நுண்ணறிவை விரிவாக விளக்குக.",
            "first task\nsecond task", "What is AI? What is ML?", "x" * 501,
        ):
            with self.subTest(prompt=prompt):
                policy = select_policy(prompt)
                self.assertEqual(policy.profile, "user_directed")
                self.assertEqual(policy.budget, MAX_OUTPUT_TOKENS)
                self.assertEqual(apply_policy(prompt, policy), prompt)

    def test_compound_fact_not_forced_to_one_sentence(self):
        policy = select_policy("What is the capital of Japan and explain its history?")
        self.assertNotEqual(policy.profile, "fact")
        self.assertGreaterEqual(policy.budget, 384)

    def test_tamil_guidance_respects_requested_language(self):
        prompt = "செயற்கை நுண்ணறிவு என்றால் என்ன?"
        policy = select_policy(prompt)
        self.assertEqual(policy.profile, "tamil")
        guided = apply_policy(prompt, policy)
        self.assertIn("Follow the requested language", guided)
        self.assertIn("natural modern Tamil", guided)
        self.assertIn("Avoid invented claims", guided)

    def test_completion_metadata_edge_cases(self):
        for data, state in (
            ({"done_reason": "length"}, "truncated"),
            ({"eval_count": 64}, "truncated"),
            ({"done_reason": "stop", "eval_count": 64}, "complete"),
            ({"done_reason": "stop", "done": False}, "incomplete"),
            ({"done": False}, "incomplete"),
            ({"eval_count": 10}, "unknown"),
            ({}, "unknown"),
        ):
            with self.subTest(data=data):
                self.assertEqual(completion_state(data, 64), state)

    def test_all_profiles_remain_within_original_limit(self):
        for prompt in ("17+25?", "What is the capital of Japan?", "Explain AI.",
                       "How many items?", "Write a Python function.", "வணக்கம்", "hello",
                       "Explain this in detail."):
            policy = select_policy(prompt)
            self.assertGreater(policy.budget, 0)
            self.assertLessEqual(policy.budget, MAX_OUTPUT_TOKENS)


if __name__ == "__main__":
    unittest.main()

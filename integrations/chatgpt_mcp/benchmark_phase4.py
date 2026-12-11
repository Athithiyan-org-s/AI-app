"""Local-only seven-prompt benchmark. Run with the MCP tunnel idle."""
import asyncio
import json

from bridge import ThinkFrameBridge, ThinkFrameError

PROMPTS = (
    ("arithmetic", "Calculate 72 × 15."),
    ("knowledge", "What is the capital of Japan?"),
    ("reasoning", "A factory produces 240 products in 8 hours using 6 machines. How many products can 10 machines produce in 12 hours at the same rate?"),
    ("programming", "Write a Python function to check whether a number is prime."),
    ("mathematics", "Solve 2x² − 7x + 3 = 0 and explain the steps."),
    ("tamil", "செயற்கை நுண்ணறிவு என்றால் என்ன?"),
    ("explanation", "Explain how neural networks learn."),
)


async def main():
    bridge = ThinkFrameBridge()
    failed = False
    for category, prompt in PROMPTS:
        try:
            result = await bridge.ask(prompt)
            failed |= result["completion_status"] != "complete"
        except ThinkFrameError as exc:
            failed = True
            result = {"error": str(exc)}
        # Only fixed benchmark prompts and their outputs; no credentials or other chats.
        print(json.dumps({"category": category, "prompt": prompt, **result},
                         ensure_ascii=True), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

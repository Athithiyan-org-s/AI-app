"""Offline regression cases for request-dependent delivery and durable edits."""
import pytest

from ai_app.router import classify_request
from ai_app.response_quality import adapt_delivery, build_system_prompt, postprocess_response
from ai_app.structured_response import parse_response_blocks, revise_writing


def delivery(prompt, previous=""):
    route = classify_request(prompt, has_history=bool(previous))
    adapt_delivery(route, prompt, [{"role": "assistant", "content": previous}] if previous else [])
    return route


@pytest.mark.parametrize("prompt", [
    "hello",
    "Create a responsive calculator using HTML, CSS and JavaScript",
    "Explain why the square root of two is irrational",
    "New topic: what causes rain?",
    "How do I write better emails?",
])
def test_normal_answers_are_not_drafts(prompt):
    route = delivery(prompt, "```writing\nBuild a webpage\n```")
    assert not route.constraints.get("deliverable")


def test_web_prompt_uses_relevant_defaults():
    route = delivery("Give the prompt to develop an HTML webpage")
    assert route.constraints["deliverable"] == "prompt"
    system = build_system_prompt(intents=route.intents, constraints=route.constraints)
    assert "semantic HTML5" in system and "vanilla JavaScript" in system
    assert "[App Name]" not in system


def test_email_and_followup():
    route = delivery("Write a professional email requesting an interview")
    body = "Subject: Interview request\n\nI would welcome an interview."
    result = postprocess_response("", "EditCopyDownload .mdDOCXPDF\n" + body, constraints=route.constraints)
    block, = parse_response_blocks(result).blocks
    assert block.type == "writing_artifact" and block.content == body
    revision = delivery("Add dark mode to the previous prompt", "```writing\nBuild a webpage\n```")
    assert revision.constraints["deliverable"] in ("revision", "prompt")


def test_edit_targets_only_selected_block_even_with_identical_prose():
    old = "Keep this"
    draft = "```writing\nKeep this\n```"
    source = "\n".join([old, draft, draft])
    result = revise_writing(source, old, "Updated", 1)
    assert result == old + "\n" + draft + "\n```writing\nUpdated\n```"
    with pytest.raises(ValueError):
        revise_writing(result, old, "Stale", 1)
    with pytest.raises(ValueError):
        revise_writing(source, old, "Break\n```\nother", 0)


def test_long_nested_markdown_roundtrip():
    body = "Paragraph.\n\n" * 200 + "```js\nalert(1)\n```"
    source = "```writing\n" + body + "\n```"
    updated = revise_writing(source, body, body + "\nDone.")
    assert parse_response_blocks(updated).blocks[0].content == body + "\nDone."

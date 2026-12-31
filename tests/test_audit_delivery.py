import pytest

from ai_app.draft_guard import DraftGuard
from ai_app.response_quality import adapt_delivery, build_system_prompt, validate_response_quality
from ai_app.router import classify_request, extract_constraints


@pytest.mark.parametrize("kind", ["email", "letter", "résumé", "report", "professional message"])
def test_draft_without_personal_evidence(kind):
    prompt = f"Write a {kind} for my manager"
    route = classify_request(prompt)
    adapt_delivery(route, prompt, [])
    assert route.constraints["professional"]
    guard = DraftGuard(prompt)
    assert guard.feed("I increased revenue by 3") == ""
    text = guard.feed("0%. Costs fell 25%. I worked at Example Corp. I hold an MBA.\n")
    assert not any(value in text for value in ["30%", "25%", "Example Corp", "MBA"])
    assert "[verified figure]" in text
    assert "Never invent employers" in build_system_prompt(constraints=route.constraints)


def test_supplied_numbers_and_duplicate_sentences():
    sentence = "I increased revenue by 12% during my last quarter."
    guard = DraftGuard(sentence)
    assert guard.feed(sentence + " " + sentence, final=True).strip() == sentence
    assert "[amount]" in DraftGuard("").feed("The fee is $420.", final=True)


@pytest.mark.parametrize("query,language", [
    ("Idhu epdi work aagum? Simple ah sollunga", "Tanglish"),
    ("Explain this in Thanglish", "Tanglish"),
    ("Translate this Tanglish into English", "English"),
    ("இதனை எளிய தமிழில் விளக்கவும்", "Tamil"),
    ("Tamil-la sollunga", "Tamil"),
])
def test_language_priority(query, language):
    assert extract_constraints(query)["target_language"] == language


def test_revision_keeps_user_language_and_plain_vocabulary():
    history = [{"role": "user", "content": "Explain inflation in Tanglish without technical jargon."},
               {"role": "assistant", "content": "Inflation is an economic concept."}]
    route = classify_request("Give another example", has_history=True)
    adapt_delivery(route, "Give another example", history)
    assert route.constraints["plain_language"]
    assert route.constraints["target_language"] == "Tanglish"
    result = validate_response_quality("Give another example", "This is an explanation in English and only in English.",
                                       constraints=route.constraints)
    assert "missing_tanglish" in result["issues"]
    change = classify_request("Make it shorter in English", has_history=True)
    adapt_delivery(change, "Make it shorter in English", history)
    assert change.constraints["target_language"] == "English"
    fresh = classify_request("New topic: weather", has_history=True)
    adapt_delivery(fresh, "New topic: weather", history)
    assert "target_language" not in fresh.constraints


@pytest.mark.parametrize("prompt", [
    "Help me write and understand a Python function",
    "Teach me how to write a JavaScript function",
])
def test_example_before_requirements(prompt):
    route = classify_request(prompt)
    adapt_delivery(route, prompt, [])
    assert route.constraints["example_first"]
    assert "parameters and return value" in build_system_prompt(constraints=route.constraints)
    for reply in ("What should the function do?", "Please specify inputs and expected outputs."):
        quality = validate_response_quality(prompt, reply, constraints=route.constraints, intents=route.intents)
        assert quality["retryable"] and "missing_worked_example" in quality["issues"]
    sample = ("def double(x):\n    return x * 2\nprint(double(3))" if "Python" in prompt
              else "function double(x) { return x * 2; }\nconsole.log(double(3));")
    reply = f"```{prompt.split()[-2].lower()}\n{sample}\n```\nThe parameter x is doubled. The call returns 6."
    assert "missing_worked_example" not in validate_response_quality(
        prompt, reply, constraints=route.constraints)["issues"]


@pytest.mark.parametrize("suffix", ["without code", "hints only", "ask me questions first"])
def test_teaching_respects_explicit_limits(suffix):
    prompt = "Help me understand a Python function, " + suffix
    route = classify_request(prompt)
    adapt_delivery(route, prompt, [])
    assert not route.constraints.get("example_first")

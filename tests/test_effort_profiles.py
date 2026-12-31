import pytest

from ai_app.router import classify_request, configure_effort


def resolve(prompt, choice="auto", available=True, limit=4096, history=None):
    route = classify_request(prompt, has_history=bool(history))
    level = configure_effort(route, choice, prompt, history or [],
                             reasoning_available=available, context_limit=limit)
    return route, level


@pytest.mark.parametrize("text", ["hello", "Help me write a clear, well-structured document."])
def test_ordinary_auto_uses_instruct(text):
    route, level = resolve(text)
    assert level == "instant"
    assert route.model_role == "ministral-instruct"


def test_explicit_effort_changes_policy_without_changing_reasoning_weights():
    profiles = []
    for level in ("low", "medium", "high", "extra_high"):
        route, chosen = resolve("Explain this example", level)
        assert chosen == level
        assert route.model_role == "ministral-reasoning"
        profiles.append((route.reasoning_effort, route.constraints["review"]))
    assert len(set(profiles)) == 4
    assert resolve("Prove the theorem by induction", "instant")[0].model_role == "ministral-instruct"


def test_auto_considers_context_capacity_and_availability():
    task = "Prove the theorem by induction and check the boundary conditions."
    assert resolve(task, limit=2048)[1] == "low"
    assert resolve(task, available=False)[1] == "instant"
    with pytest.raises(ValueError):
        resolve(task, "unknown")

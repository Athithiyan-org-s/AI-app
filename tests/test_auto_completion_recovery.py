from __future__ import annotations

from ai_app.response_quality import continuation_window, has_repeated_paragraphs, has_unclosed_code_fence
from ai_app.router import EFFORTS, _PROFILES, classify_request, configure_effort


def test_adaptive_budgets_for_short_and_effort_modes() -> None:
    route = classify_request("Explain PostgreSQL MVCC in detail")
    assert route.max_tokens >= 1024

    for eff in EFFORTS:
        r = classify_request("Write a detailed architecture guide for a distributed task queue")
        configured = configure_effort(r, eff, "Write a detailed architecture guide", [], reasoning_available=True, context_limit=8192)
        assert configured == eff
        assert r.constraints["continuation_limit"] >= 3
        assert r.max_tokens >= 1024
        assert _PROFILES[eff][3] >= 3


def test_continuation_window_and_safeguards() -> None:
    answer = "First section.\n\nSecond section starts here without finishing"
    tail, room = continuation_window(answer, 2000, lambda s: max(1, len(s) // 4))
    assert tail
    assert room > 0

    dup = ("This is a long repeated paragraph that appears twice in the output to test loop detection.\n\n") * 2
    assert has_repeated_paragraphs(dup) is True

    assert has_unclosed_code_fence("```python\nprint(1)\n") is True
    assert has_unclosed_code_fence("```python\nprint(1)\n```") is False

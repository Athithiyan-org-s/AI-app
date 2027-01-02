"""Scoring must reflect the final answer and the real terminal event."""
import pytest
from eval.run_eval import score_response


@pytest.mark.parametrize("expected,answer,passes", [
    ("12", "12 + 5 = 17. The answer is 17.", False),
    ("12", "12.8", False),
    ("-2.5", "The answer is -2.50.", True),
    (0, "4", False),
    (0, "0", True),
    ("120", "1200", False),
])
def test_math_grade_uses_conclusion(expected, answer, passes):
    grade = score_response({"check": {"exact_number": expected}}, answer)
    assert grade["passed"] is passes

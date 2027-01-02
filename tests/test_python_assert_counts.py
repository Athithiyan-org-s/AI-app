import pytest

from ai_app.router import extract_constraints
from ai_app.response_quality import contract_errors


@pytest.mark.parametrize("phrase,exact", [
    ("three", True), ("exactly 3", True), ("at least three", False), ("a minimum of 3", False)
])
def test_requested_python_examples(phrase, exact):
    constraints = extract_constraints(f"Write Python. Include {phrase} executable assert examples.")
    assert constraints["assert_count"] == 3
    examples = [f"assert abs(-{n}) == {n}" for n in range(1, 6)]
    def errors(n):
        return contract_errors("\n".join(examples[:n]), constraints)
    assert "contract:missing_python_assertions" in errors(2)
    assert not errors(3)
    assert ("contract:excess_python_assertions" in errors(5)) is exact


def test_larger_count_is_preserved():
    assert extract_constraints("Write Python with seven working assertions.")["assert_count"] == 7

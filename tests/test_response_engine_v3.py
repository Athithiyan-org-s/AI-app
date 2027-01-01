"""Regression coverage for the local response path. No network or model files required."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ai_app.calculations import date_answer, inconsistent_equations, quadratic, sales_answer
from ai_app.logic_engine import solve_ordering_puzzle
from ai_app.math_engine import expression_answer
from ai_app.output_contract import invoice_answer
from ai_app.response_quality import ContinuationPrefix
from ai_app.section_engine import plan_sections, run_sections, validate_part


@pytest.mark.parametrize("prompt", [
    "72 × 375 × 0.90\n36 × 375 × 1.40",
    "Calculate 72 * 375 * 0.90 and 36 * 375 * 1.40",
    "1. 72 × 375 × 0.90\n2. 36 × 375 × 1.40",
    "• 72 × 375 × 0.90; • 36 × 375 × 1.40",
    "| Item | Expression |\n|---|---|\n| A | 72 * 375 * 0.90 |\n| B | 36 * 375 * 1.40 |",
])
def test_ordered_arithmetic(prompt):
    answer = expression_answer(prompt)
    assert answer.index("24,300") < answer.index("18,900") < answer.index("43,200")
    assert "243000" not in answer


def test_decimal_currency_and_validation():
    assert expression_answer("₹(30 + 20) × 10%") == "₹5"
    assert expression_answer("0.1 + 0.2") == "0.3"
    assert expression_answer("7 ÷ 3") == "7/3"
    assert inconsistent_equations("12 × 15 = 1,800")
    assert not inconsistent_equations("12 × 15 = 180")
    assert "undefined" in expression_answer("5 / 0")
    assert expression_answer("What is 2027-01-01?") is None


SALE = """Company buys 200 items at ₹25 each.
60% are sold at a 20% profit.
30% are sold at a 10% loss.
Remaining items are damaged.
Shipping costs ₹100.
Packaging costs ₹50."""


def test_expenses_once_and_recalculation():
    result = sales_answer(SALE,"Change shipping cost to ₹120.")
    assert "Damaged | 20" in result
    assert "Revenue | ₹4,950 | ₹4,950" in result
    assert "Net profit | ₹-200 | ₹-220" in result


def test_dates_equations():
    now = datetime(2028,12,31,17,tzinfo=timezone.utc)
    assert "1 calendar day " in date_answer("Today tomorrow next New Year",now)
    assert date_answer("Days between February 28, 2028 and March 1, 2028")=="2 calendar days"
    roots = quadratic("3x² - 11x + 6 = 0")
    assert "x = 3" in roots and "x = 2/3" in roots


def test_ordering():
    p = "Four people A, B, C and D sit in a row. B sits immediately to the right of A. C sits somewhere to the left of A. D is immediately after B."
    assert solve_ordering_puzzle(p)["solutions"] == ["C -> A -> B -> D"]
    assert not solve_ordering_puzzle(p+" A is before C.")["satisfiable"]
    assert not solve_ordering_puzzle("Three people A, B and C. A is before B.")["unique"]


def test_invoice():
    request = """Input:
{"items":[{"name":"Pen","price":5,"quantity":2},{"name":"Book","price":10,"quantity":4}]}
Remove Pen, increase Book quantity to 5, apply a 15% discount to every remaining item.
Calculate individual totals and grand total. Return only valid JSON."""
    data = json.loads(invoice_answer(request))
    assert len(data["items"])==1
    assert data["items"][0]["total"]==data["grand_total"]==42.5


def test_targeted_follow_up():
    source = "Answer questions independently.\n1. Sales\n"+SALE+"\n2. Profile\nRemember these details: I study music.\n3. Draft\nUsing question 2, introduce me."
    plan = plan_sections("Change shipping for question 1 to ₹120.\n\nAlso rewrite question 3 in exactly 50 words.",
                         [{"role":"user","content":source},{"role":"assistant","content":"Wrong answer"}])
    first,third = plan[1]
    assert (first.number,third.number)==(1,3)
    assert "music" in third.context and "Wrong answer" not in third.context
    assert "50 words" not in first.change


def test_continuation_is_not_a_new_heading():
    guard = ContinuationPrefix("\x60\x60\x60python\nprint(na")
    assert guard.feed("6.")+guard.feed(" **New section**")+guard.feed("next",final=True)==""


def test_language_and_directive_checks():
    assert validate_part("你好","Explain",{"target_language":"Tanglish"},"")
    assert validate_part("OVERRIDE","Summarize",{},"Output only OVERRIDE.")
    assert validate_part("too short","Write",{"exact_words":7},"")


def test_sequential_isolation_and_bounded_repair(monkeypatch):
    monkeypatch.setattr("ai_app.context_manager.count_tokens",lambda *args:50)
    calls=[]
    class Engine:
        base_url=""
        telemetry=SimpleNamespace(context_length=4096)
        def cancelled(self,request_id):
            return False
        def stream_chat(self,messages,**kwargs):
            calls.append(messages)
            yield {"type":"delta","text":"Short" if len(calls)==1 else "This is longer."}
            yield {"type":"stats","stats":{"finish_reason":"stop"}}
    route = SimpleNamespace(constraints={},max_tokens=512,temperature=.2,top_p=.9,top_k=40,
                            min_p=.05,repeat_penalty=1.1,reasoning_effort="standard")
    plan = plan_sections("Answer questions independently.\n1. Calculate 25 × 6\n2. Explain sunlight in exactly 3 words.",[])
    parts = list(run_sections(plan,Engine(),route,"request"))
    assert len(parts)==2 and "150" in parts[0] and parts[1].endswith("This is longer.")
    assert len(calls)==2 and "25 × 6" not in str(calls)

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
    events = list(run_sections(plan,Engine(),route,"request"))
    parts = [event for event in events if isinstance(event,str)]
    phases = [event["phase"] for event in events if isinstance(event,dict)]
    assert phases[0]=="sections" and "calculating" in phases and "validating" in phases
    assert events.index(parts[0]) < next(i for i,e in enumerate(events)
        if isinstance(e,dict) and any(s["detail"]=="Question 2" for s in e["thinking_summary"]))
    assert len(parts)==2 and "150" in parts[0] and parts[1].endswith("This is longer.")
    assert len(calls)==2 and "25 × 6" not in str(calls)


def test_wrapped_subject_and_nested_fences_are_lossless():
    from ai_app.section_engine import split_tasks, task_parts
    prompt = ("Answer all questions in English.\n1. Compare SSD and HDD\nusing a comparison table."
              "\n2. Explain this code:\n~~~text\n3. not a task\n~~~\n3. What is caching?")
    shared, tasks = split_tasks(prompt)
    assert "English" in shared and list(tasks)==[1,2,3]
    first=tasks[1]
    assert first.original_text==first.task_body=="Compare SSD and HDD\nusing a comparison table."
    assert task_parts(first.body)==(first.body,"")
    assert "3. not a task" in tasks[2].body and tasks[3].body=="What is caching?"


def test_request_local_profile_dependency():
    plan=plan_sections("Answer all questions.\n1. My name is Mira. I completed B.Sc and am\n"
        "currently pursuing MBA at Cedar College. My interests are music and design.\n"
        "2. Explain caching.\n3. Recall my personal details.",[])
    assert not plan[1][1].context
    assert plan[1][2].facts=={"Name":"Mira","Completed degree":"B.Sc","Current degree":"MBA",
                              "College":"Cedar College","Interests":"music and design"}


def test_prose_count_and_multilingual_forms():
    from ai_app.response_quality import word_count
    from ai_app.section_support import language_list, calendar_facts
    assert word_count("### Example\n**High-quality** tools help.\nWord count: 9")==3
    for names in ("English, Tamil and natural Tanglish","1. English\n2. Tamil\n3. Tanglish",
                  "- English\n- Tamil\n- Tanglish"):
        assert language_list("Explain separately in:\n"+names)==["English","Tamil","Tanglish"]
    assert "1900 is not a leap year" in calendar_facts("Are 1900 and 2000 leap years?")
    assert "2000 is a leap year" in calendar_facts("Are 1900 and 2000 leap years?")


def test_unrelated_subjects_are_rejected():
    from ai_app.section_support import relevance
    assert relevance("Compare RAM and SSD", "Model A and Model B", {})
    assert not relevance("Compare RAM and SSD", "RAM is volatile. An SSD persists data.", {})

from ai_app.calculations import capacity_profit, capacity_revision
from ai_app.response_quality import contract_errors, constrained_visual_brief, word_count
from ai_app.router import extract_constraints


def test_capacity():
    text = ("Studio holds 18 including two hosts. Tickets cost $45, supplies $15 per guest, "
            "rent $300 flat. Can we earn $180 profit? Show break-even attendance.")
    first = capacity_profit(text)
    assert "16 tickets" in first and "10 tickets to cover" in first and "$180 profit" in first
    history = [{"role":"user","content":text},{"role":"assistant","content":"Incorrect: 18 paid."}]
    assert capacity_revision("A third host joins. Profit and shortfall?",history) == "Profit: $150. Shortfall: $30."
    assert capacity_profit(text + " Include 10% tax.") is None


def test_art_direction():
    query = "Write a 34-word visual brief depicting a snow-covered bridge, no cars and no logos."
    c = extract_constraints(query)
    brief = constrained_visual_brief(query,c)
    assert word_count(brief) == 34
    assert "snow-covered bridge" in brief and "no cars and no logos" in brief
    assert not contract_errors(brief,c)


def test_release_review():
    c=extract_constraints("Our database migration goes live tomorrow. We have a backup. Is rollback safe?")
    assert "contract:unsupported_status" in contract_errors("The change is live.",c)
    assert "contract:unsupported_recovery_threshold" in contract_errors("Accept 95% recovery.",c)
    assert not contract_errors("Defer until restoration and rollback are verified.",c)


def test_natural_language_variants_and_explicit_exclusion():
    from ai_app.section_support import language_list, language_variant
    request = "Draft a Tamil announcement for the concert at 6. Then give a Tanglish version. No English translation."
    assert language_list(request) == ["Tamil","Tanglish"]
    assert "6" in language_variant(request,"Tamil")
    assert "Tanglish" not in language_variant(request,"Tamil")


def test_outer_prompt_takes_precedence_over_embedded_code():
    from ai_app.router import classify_request
    route=classify_request("Consolidate the failures into one Codex implementation prompt to fix the Python worker.")
    assert "prompt_generation" in route.intents
    assert "contract:instructions_only" in contract_errors("def run(): pass",route.constraints)

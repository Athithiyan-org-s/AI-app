"""Intelligent hybrid automatic reasoning router for ThinkFrame AI."""
from dataclasses import dataclass, field
import re

MODE_PARAMS = {
    "fast": {"think": False, "num_predict": 640},
    "standard": {"think": True, "num_predict": 1024},
    "deep": {"think": True, "num_predict": 1792},
}

_PURE_GREETING = re.compile(
    r"^(?:hello|hi|hey|yo|good\s+(?:morning|afternoon|evening|night)|how\s+are\s+you(?:\s+doing)?|"
    r"what'?s\s+up|thanks|thank\s+you(?:\s+so\s+much)?|ok|okay|got\s+it|cool|bye|goodbye|see\s+you|"
    r"வணக்கம்|நன்றி|எப்படி\s+இருக்கிறீர்கள்)[!.,?\s]*$",
    re.IGNORECASE,
)
_BASIC_ARITHMETIC = re.compile(
    r"^(?:what\s+is|what'?s|calculate|compute|evaluate|find)?\s*[-+]?\d+(?:\.\d+)?\s*"
    r"(?:[+\-*/×÷^%]\s*[-+]?\d+(?:\.\d+)?\s*){1,3}[?.\s]*$",
    re.IGNORECASE,
)
_SIMPLE_PERCENT = re.compile(
    r"^(?:what\s+is|what'?s|calculate)?\s*\d+(?:\.\d+)?\s*%\s*of\s*\d+(?:\.\d+)?[?.\s]*$",
    re.IGNORECASE,
)
_ESCALATE_FOLLOWUPS = [
    re.compile(r"^(?:explain\s+further|go\s+deeper|elaborate(?:\s+on\s+that)?|more\s+details?|tell\s+me\s+more)$"),
    re.compile(r"^(?:why|how|how\s+does\s+that\s+work|prove\s+it|prove\s+that|verify(?:\s+that)?|double\s+check)$"),
    re.compile(r"^(?:fix\s+this|fix\s+it|still\s+failing|still\s+broken|not\s+working|doesn'?t\s+work|it\s+failed)$"),
    re.compile(r"^(?:what\s+about\s+edge\s+cases|check\s+edge\s+cases|optimize\s+this|make\s+it\s+faster)$"),
    re.compile(r"^(?:இன்னும்\s+விளக்கு|விளக்கமாக|சரி\s+செய்|ஏன்)$"),
]
_CONTINUE_FOLLOWUPS = [
    re.compile(r"^(?:continue|go\s+on|keep\s+going|proceed|finish(?:\s+that)?|next|more)$"),
    re.compile(r"^(?:தொடரவும்|மேலும்)$"),
]


@dataclass(frozen=True)
class RoutingDecision:
    mode: str
    think: bool
    num_predict: int
    confidence: float
    complexity_score: int
    escalated: bool = False
    escalation_reason: str | None = None
    signals: list[str] = field(default_factory=list)
    fallback_reason: str | None = None


def _strip_inline_attachment(raw: str) -> tuple[str, bool, int]:
    marker = raw.find("\n\nFile: ")
    if marker >= 0:
        return raw[:marker].strip(), True, len(raw) - marker
    if raw.startswith("File: "):
        first_break = raw.find("\n")
        return (raw[:first_break].strip() if first_break >= 0 else raw.strip()), True, len(raw)
    return raw.strip(), False, 0


def _strip_polite_wrapper(text: str) -> str:
    cleaned = re.sub(
        r"^(?:hello|hi|hey|greetings|good\s+(?:morning|afternoon|evening)|vanakkam|வணக்கம்)[!,.\s]+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^(?:hope you(?:'re| are)[^.!?]*[.!?]\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:could you please|would you please|can you please|please|kindly)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"[\s,.!]*(?:thank you(?:\s+so\s+much)?|thanks(?:\s+a\s+lot)?|please)[.!?\s]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _detect_followup(text: str) -> str:
    cleaned = re.sub(r"[.!?]+$", "", text.strip().lower())
    if not cleaned or len(cleaned) > 96:
        return "none"
    for pat in _ESCALATE_FOLLOWUPS:
        if pat.match(cleaned):
            return "escalate"
    for pat in _CONTINUE_FOLLOWUPS:
        if pat.match(cleaned):
            return "continue"
    return "none"


def _escalate_mode(mode: str) -> str:
    return "standard" if mode == "fast" else "deep"


def _classify_standalone(
    raw_prompt: str,
    has_attachment: bool = False,
    has_knowledge: bool = False,
    project_name: str | None = None,
) -> RoutingDecision:
    prompt, has_inline_file, file_length = _strip_inline_attachment(raw_prompt)
    attached = has_attachment or has_inline_file
    unwrapped = _strip_polite_wrapper(prompt)
    effective = unwrapped or prompt
    lower = effective.lower()

    fast_score = 0.0
    standard_score = 0.0
    deep_score = 0.0
    signals: list[str] = []

    if _PURE_GREETING.match(prompt) or (len(effective) <= 36 and _PURE_GREETING.match(effective)):
        fast_score += 3.6
        signals.append("social_greeting")

    if _BASIC_ARITHMETIC.match(lower) or _SIMPLE_PERCENT.match(lower):
        fast_score += 3.5
        signals.append("basic_arithmetic")

    is_translation = bool(
        re.search(r"\b(?:translate|translation|how\s+do\s+you\s+say|in\s+(?:tamil|english|spanish|french|german|hindi|japanese|chinese))\b", lower)
        or re.search(r"(?:தமிழில்\s*(?:மொழிபெயர்|சொல்லு)|மொழிபெயர்க்கவும்)", effective)
    )
    is_grammar = bool(re.search(r"\b(?:(?:fix|correct|check|proofread)\s+(?:(?:\w+\s+){0,3})?(?:grammar|spelling|punctuation|typos?|mistakes?)|proofread)\b", lower))
    if is_translation and len(effective) <= 280:
        fast_score += 3.2
        signals.append("short_translation")
    if is_grammar and len(effective) <= 600:
        fast_score += 2.8
        signals.append("grammar_fix")

    math_proof = bool(
        re.search(
            r"\b(?:proof|prove|disprove|theorem|lemma|corollary|induction|contradiction|irrational|"
            r"eigenvalue|eigenvector|calculus|integral|differential\s+equation|asymptotic|big[- ]o|"
            r"recurrence|combinatorics|linear\s+programming|convex\s+optimization|bayesian\s+inference)\b",
            lower,
        )
        or re.search(r"(?:நிரூபிக்க|நிரூபணம்|தேற்றம்)", effective)
        or re.search(r"[∀∃⇒⇔∑∫√≠≤≥∈∉⊆]", effective)
    )
    if math_proof:
        deep_score += 3.6
        signals.append("math_proof_or_advanced")

    distributed_debug = bool(
        re.search(
            r"\b(?:distributed\s+system|concurrency|concurrent|race\s+condition|deadlock|livelock|"
            r"starvation|lock[- ]free|wait[- ]free|consensus|raft|paxos|byzantine|cap\s+theorem|"
            r"eventual\s+consistency|split[- ]brain|memory\s+leak|heap\s+corruption|segfault|"
            r"undefined\s+behavior|root\s+cause|production\s+(?:incident|outage|failure)|"
            r"debug\s+(?:a|an|the)?\s*(?:distributed|concurrent|multi[- ]threaded|async|memory|network|database))\b",
            lower,
        )
        or re.search(r"(?:பரவலாக்கப்பட்ட|concurrency|டெட்லாக்)", effective)
    )
    if distributed_debug:
        deep_score += 3.8
        signals.append("complex_debugging_or_concurrency")

    architecture = bool(
        re.search(
            r"\b(?:design\s+(?:a|an|the)?\s*(?:scalable|distributed|multi[- ]tenant|high[- ]availability|"
            r"fault[- ]tolerant|resilient|real[- ]time|production|enterprise)|system\s+design|"
            r"software\s+architecture|multi[- ]tenant|microservices|sharding|consistent\s+hashing|"
            r"backpressure|idempotency|zero[- ]downtime|threat\s+model|security\s+architecture)\b",
            lower,
        )
        or re.search(r"(?:கட்டமைப்பு|மல்டி[- ]டெனன்ட்)", effective)
    )
    if architecture:
        deep_score += 3.7
        signals.append("system_architecture")

    multi_step = bool(
        re.search(
            r"\b(?:multi[- ]step|logical\s+(?:puzzle|deduction|fallacy|equivalence)|formal\s+verification|"
            r"invariant|state\s+machine|trade[- ]?offs?|evaluate\s+alternatives|research\s+synthesis|"
            r"synthesize\s+findings|contradictions|decision\s+matrix)\b",
            lower,
        )
        or re.search(r"(?:படிப்படியாக|ஆழமாக)", effective)
    )
    if multi_step:
        deep_score += 2.3
        signals.append("multi_step_synthesis")

    explicit_depth = bool(
        re.search(r"\b(?:analyze|audit|architect|optimize|verify|rigorous|comprehensive|thorough|edge\s+cases|failure\s+modes)\b", lower)
    )
    if explicit_depth:
        deep_score += 1.4
        signals.append("analytical_depth")

    q_marks = effective.count("?")
    list_items = len(re.findall(r"(?:^|\n)\s*(?:\d+\.|[-*])\s+\S", effective))
    constraint_markers = len(
        re.findall(r"\b(?:must|should|constraint|require|without|assuming|given\s+that|whereas|however|trade[- ]?off)\b", lower)
    )
    if q_marks >= 3 or list_items >= 3 or constraint_markers >= 2:
        deep_score += 1.7
        signals.append("multi_constraint_structure")

    comparison = bool(
        re.search(r"\b(?:difference\s+between|differences\s+between|compare|comparison|pros\s+and\s+cons|versus|vs\.?)\b", lower)
        or "வேறுபாடு" in effective
    )
    if comparison:
        standard_score += 3.0
        signals.append("comparison")

    concept_explain = bool(
        re.search(
            r"\b(?:explain|how\s+does|how\s+do|why\s+does|why\s+do|overview\s+of|"
            r"what\s+is\s+(?:artificial\s+intelligence|machine\s+learning|deep\s+learning|neural\s+network|"
            r"quantum|blockchain|kubernetes|docker|cloud|database|api|http|tcp|oauth|recursion|polymorphism))\b",
            lower,
        )
        or re.search(r"(?:விளக்குக|விளக்கம்|என்றால்\s+என்ன)", effective)
    )
    if concept_explain:
        standard_score += 2.9
        signals.append("concept_explanation")

    general_code = bool(
        re.search(
            r"\b(?:write\s+(?:a|an)?\s*(?:python|javascript|typescript|js|ts|sql|java|c\+\+|go|rust|bash)?\s*"
            r"(?:program|script|function|query|class|code|snippet)|implement\s+(?:a|an)?\s*(?:function|algorithm|sort|search|api)|"
            r"sort\s+numbers|regex\s+for|sql\s+query)\b",
            lower,
        )
        or re.search(r"(?:நிரல்\s+எழுதுக|குறியீடு)", effective)
    )
    if general_code:
        standard_score += 2.9
        signals.append("general_programming")

    content_summary = bool(
        re.search(r"\b(?:summarize|summary|write\s+(?:an?|the)\s*(?:email|draft|essay|article|blog|report|outline|story|poem)|create\s+a\s+plan|brainstorm)\b", lower)
    )
    if content_summary:
        standard_score += 2.7
        signals.append("content_or_summary")

    intermediate_math = bool(
        re.search(r"\b(?:how\s+many|at\s+the\s+same\s+rate|ratio|proportion|percentage|average|speed|distance|interest|solve\s+for|equation|probability\s+of)\b", lower)
    )
    if intermediate_math and not _BASIC_ARITHMETIC.match(lower):
        standard_score += 2.7
        signals.append("intermediate_math")

    simple_factual = bool(
        re.match(
            r"^(?:what\s+is|what'?s|who\s+(?:is|was|invented|wrote)|when\s+(?:was|did)|where\s+is|define|meaning\s+of|what\s+does\s+.{1,30}\s+stand\s+for)\b",
            lower,
        )
    )
    if simple_factual and not concept_explain and not comparison and not math_proof and not distributed_debug and not architecture and len(effective) <= 120:
        fast_score += 2.5
        signals.append("simple_factual_lookup")

    brevity_cue = bool(
        re.search(r"\b(?:just\s+the\s+answer|only\s+the\s+answer|one\s+word|reply\s+with(?:\s+just)?|in\s+one\s+sentence|briefly|tl;?dr)\b", lower)
        or "சுருக்கமாக" in effective
    )
    if brevity_cue and deep_score < 2.5:
        fast_score += 1.6
        signals.append("brevity_cue")

    if attached:
        if explicit_depth or multi_step or file_length > 4000:
            deep_score += 1.9
            signals.append("complex_attachment_analysis")
        elif fast_score < 2.5:
            standard_score += 1.6
            signals.append("attachment_context")
        else:
            standard_score += 1.2
            signals.append("attachment_lookup")

    if has_knowledge and explicit_depth:
        deep_score += 1.0
        signals.append("knowledge_synthesis")
    if project_name and re.search(r"architect|design|debug|spec|plan", lower):
        deep_score += 0.5
        signals.append("project_context")

    if deep_score >= 3.0:
        fast_score = max(0.0, fast_score - 2.0)

    ranked = sorted(
        [("fast", fast_score), ("standard", standard_score), ("deep", deep_score)],
        key=lambda x: x[1],
        reverse=True,
    )
    top_mode, top_score = ranked[0]
    second_score = ranked[1][1]
    margin = top_score - second_score

    if top_score < 1.2:
        confidence = 0.42
    else:
        confidence = min(0.98, max(0.4, 0.52 + min(0.28, top_score * 0.08) + min(0.2, margin * 0.14)))

    selected = top_mode
    fallback_reason = None
    if confidence < 0.62 or top_score < 1.5:
        selected = "standard"
        fallback_reason = "low_confidence"
        signals.append("fallback_standard")

    complexity = round(min(100, max(5, (deep_score * 22 + standard_score * 14 - fast_score * 8) + (15 if attached else 0))))
    params = MODE_PARAMS[selected]
    return RoutingDecision(
        mode=selected,
        think=params["think"],
        num_predict=params["num_predict"],
        confidence=round(confidence, 2),
        complexity_score=complexity,
        signals=signals,
        fallback_reason=fallback_reason,
    )


def route_reasoning(
    message: str,
    history: list[dict] | None = None,
    *,
    kind: str = "chat",
    has_attachment: bool = False,
    has_knowledge: bool = False,
    project_name: str | None = None,
    previous_job: dict | None = None,
) -> RoutingDecision:
    history = history or []
    if kind == "summary":
        p = MODE_PARAMS["standard"]
        return RoutingDecision("standard", p["think"], p["num_predict"], 0.92, 45, signals=["conversation_summary"])

    target = (message or "").strip()
    if not target and kind == "retry":
        last_user = next((m for m in reversed(history) if m.get("role") == "user"), None)
        target = (last_user.get("content") if last_user else "").strip()

    followup = _detect_followup(target)
    if followup != "none" and history:
        prev_mode = (previous_job or {}).get("mode")
        if prev_mode not in ("fast", "standard", "deep"):
            prior_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user"), "")
            prev_mode = _classify_standalone(prior_user, False, has_knowledge, project_name).mode if prior_user else "standard"

        if followup == "escalate":
            next_mode = _escalate_mode(prev_mode)
            p = MODE_PARAMS[next_mode]
            return RoutingDecision(
                next_mode,
                p["think"],
                p["num_predict"],
                0.86,
                80 if next_mode == "deep" else 55,
                escalated=(next_mode != prev_mode),
                escalation_reason="followup_escalate",
                signals=["followup_escalate", f"from_{prev_mode}"],
            )
        p = MODE_PARAMS[prev_mode]
        return RoutingDecision(
            prev_mode,
            p["think"],
            p["num_predict"],
            0.84,
            75 if prev_mode == "deep" else (15 if prev_mode == "fast" else 45),
            signals=["followup_continue", f"inherited_{prev_mode}"],
        )

    base = _classify_standalone(target, has_attachment, has_knowledge, project_name)

    if kind == "retry" and previous_job:
        prev_mode = previous_job.get("mode")
        if prev_mode not in ("fast", "standard", "deep"):
            prev_mode = base.mode
        err_code = previous_job.get("error_code")
        status = previous_job.get("status")
        if status == "failed" and err_code not in ("cancelled", "tunnel_offline", "timeout"):
            next_mode = _escalate_mode(prev_mode)
            p = MODE_PARAMS[next_mode]
            return RoutingDecision(
                next_mode,
                p["think"],
                p["num_predict"],
                base.confidence,
                base.complexity_score,
                escalated=(next_mode != prev_mode),
                escalation_reason=f"retry_after_{err_code}" if err_code else "retry_after_failure",
                signals=[*base.signals, "retry_escalated"],
                fallback_reason=base.fallback_reason,
            )
        if status == "done" and prev_mode == "fast":
            p = MODE_PARAMS["standard"]
            return RoutingDecision(
                "standard",
                p["think"],
                p["num_predict"],
                base.confidence,
                base.complexity_score,
                escalated=True,
                escalation_reason="regenerate_upgrade",
                signals=[*base.signals, "retry_escalated"],
            )
        if status == "done" and prev_mode == "standard" and base.complexity_score >= 40:
            p = MODE_PARAMS["deep"]
            return RoutingDecision(
                "deep",
                p["think"],
                p["num_predict"],
                base.confidence,
                base.complexity_score,
                escalated=True,
                escalation_reason="regenerate_deep_upgrade",
                signals=[*base.signals, "retry_escalated"],
            )
        if err_code == "timeout":
            safe_mode = "fast" if base.mode == "fast" else "standard"
            p = MODE_PARAMS[safe_mode]
            return RoutingDecision(
                safe_mode,
                p["think"],
                p["num_predict"],
                base.confidence,
                base.complexity_score,
                escalated=False,
                escalation_reason="timeout_guard",
                signals=[*base.signals, "timeout_guard"],
            )

    return base

"""Intelligent hybrid automatic reasoning router for ThinkFrame AI."""
from dataclasses import dataclass, field
import re

MODE_PARAMS = {
    "fast": {"think": False, "num_predict": 640},
    "standard": {"think": True, "num_predict": 1024},
    "deep": {"think": True, "num_predict": 1792},
}

# Response token budgets by intent category
RESPONSE_BUDGETS = {
    "greeting": 48,
    "casual": 96,
    "acknowledgment": 32,
    "farewell": 32,
    "appreciation": 32,
    "new_topic": 512,
    "follow_up": 768,
    "continuation": 768,
    "correction": 512,
    "clarification": 128,
    "explanation": 640,
    "coding": 1536,
    "debugging": 1024,
    "mathematics": 1024,
    "creative_writing": 768,
    "complex_reasoning": 2304,
    "image_understanding": 640,
    "image_generation": 256,
    "research": 1024,
    "memory_request": 384,
    "general_assistance": 768,
}

_PURE_GREETING = re.compile(
    r"^(?:hello|hi|hey|yo|good\s+(?:morning|afternoon|evening|night)|how\s+are\s+you(?:\s+doing)?|"
    r"what'?s\s+up|thanks|thank\s+you(?:\s+so\s+much)?|ok|okay|got\s+it|cool|bye|goodbye|see\s+you|"
    r"வணக்கம்|நன்றி|எப்படி\s+இருக்கிறீர்கள்)[!.,?\s]*$",
    re.IGNORECASE,
)
_POLITE_ACK = re.compile(
    r"^(?:thanks|thank\s+you|thanks\s+a\s+lot|thank\s+you\s+so\s+much|cheers|appreciate\s+it|thanks\s+bye)[!.,?\s]*$",
    re.IGNORECASE,
)
_SOCIAL_FAREWELL = re.compile(
    r"^(?:bye|goodbye|see\s+you|good\s+night|take\s+care|have\s+a\s+(?:good|great|nice)\s+(?:day|night)|cya|later)[!.,?\s]*$",
    re.IGNORECASE,
)
_SOCIAL_ACK = re.compile(
    r"^(?:ok|okay|alright|sure|got\s+it|understood|fine|cool|great|nice|wonderful|perfect|awesome|yes|yeah|yep|nope|no)[!.,?\s]*$",
    re.IGNORECASE,
)
_FOLLOW_UP = re.compile(
    r"^(?:continue|go\s+on|keep\s+going|proceed|finish(?:\s+that)?|next|more|explain\s+(?:that|this|it|further)|elaborate|tell\s+me\s+more|what\s+about|and\s+what|how\s+about|why|how\s+does|how\s+do|prove\s+it|fix\s+this|fix\s+it|still\s+failing|still\s+broken|not\s+working|doesn'?t\s+work|it\s+failed|make\s+it\s+simple|simplify\s+it|explain\s+it|tell\s+me\s+about\s+it)[!.,?\s]*$",
    re.IGNORECASE,
)
_TOPIC_CHANGE = re.compile(
    r"^(?:what\s+is|who\s+is|where\s+is|when\s+is|define|meaning\s+of|tell\s+me\s+about|talk\s+about|discuss|write|create|generate|build|make|design|plan|solve|calculate|compare|search|find|look\s+up|review|analyze|explain|describe|translate|summarize|code|program|script|function|app|website|image|picture|draw|paint|render|document|email|letter|report|essay|article|story|poem|brainstorm|plan|schedule|organize|manage|optimize|improve|fix|debug|review|test|deploy|launch|install|configure|setup|learn|study|understand|discover|explore|investigate|research|check|verify|validate|confirm|deny|reject|accept|approve|cancel|stop|pause|resume|restart|reset|clear|delete|remove|add|update|edit|modify|change|convert|transform|extract|parse|format|convert|merge|split|sort|filter|group|aggregate|count|measure|estimate|predict|forecast|model|simulate|visualize|plot|chart|graph|map|diagram|sketch|mockup|prototype|architecture|system|database|api|service|server|client|network|cloud|mobile|desktop|web|frontend|backend|full.stack|devops|security|performance|scalability|reliability|availability|maintainability|testability|portability|interoperability|compatibility|accessibility|usability|localization|internationalization|documentation|tutorial|guide|manual|reference|faq|help|support|contact|about|privacy|terms|license|copyright|trademark|patent|legal|compliance|audit|risk|threat|vulnerability|incident|breach|leak|attack|defend|protect|secure|encrypt|decrypt|authenticate|authorize|login|logout|signup|register|profile|settings|preferences|account|billing|payment|subscription|plan|upgrade|downgrade|cancel|refund|dispute|appeal|complaint|feedback|rating|review|testimonial|case.study|success.story|example|sample|template|boilerplate|starter|scaffold|seed|example.code|snippet|library|framework|package|module|component|plugin|extension|addon|widget|tool|utility|helper|service|daemon|agent|bot|crawler|scraper|indexer|searcher|finder|filter|validator|parser|formatter|converter|transformer|mapper|reducer|aggregator|collector|distributor|publisher|subscriber|producer|consumer|sender|receiver|client|server|peer|node|endpoint|gateway|proxy|load.balancer|firewall|router|switch|hub|bridge|modem|access.point|repeater|extender|mesh|vpn|proxy|tunnel|dns|dhcp|ip|tcp|udp|http|https|ftp|smtp|imap|pop|ssh|telnet|sftp|scp|rsync|git|svn|mercurial|bazaar|cvs|perforce|teamcity|jenkins|circleci|travis|gitlab|github|bitbucket|azure.devops|aws|gcp|azure|digitalocean|linode|vultr|heroku|netlify|vercel|firebase|supabase|planetscale|mongodb|postgresql|mysql|mariadb|sqlite|oracle|sqlserver|redis|memcached|elasticsearch|solr|kafka|rabbitmq|activemq|zeromq|nanomsg|nat|grpc|graphql|rest|soap|rpc|webhook|websocket|sse|mqtt|amqp|stomp|jms|xmpp|sip|rtp|rtsp|sdp|ice|stun|turn|webrtc|srt|zixi|cast|ndi|srt|mpeg|rtmp|hls|dash|ms.smooth|fmp4|webm|mp4|mov|avi|mkv|flv|wmv|3gp|ogv|ogg|ts|m2ts|mts|dv|avchd|xavc|xavcs|xavcs.iphone|xavcs.ipad|xavcs.mac|xavcs.pc|xavcs.android|xavcs.ios|xavcs.windows|xavcs.mac|xavcs.linux|xavcs.unix|xavcs.bsd|xavcs.solaris|xavcs.aix|xavcs.hpux|xavcs.openbsd|xavcs.netbsd|xavcs.freebsd|xavcs.dragonfly|xavcs.minix|xavcs.plan9|xavcs.inferno|xavcs.qnx|xavcs.vxworks|xavcs.rtos|xavcs.embeded|xavcs.iot|xavcs.wearable|xavcs.mobile|xavcs.tablet|xavcs.desktop|xavcs.laptop|xavcs.server|xavcs.workstation|xavcs.supercomputer|xavcs.mainframe|xavcs.cluster|xavcs.grid|xavcs.cloud|xavcs.edge|xavcs.fog|xavcs.mist|xavcs.dust|xavcs.smart|xavcs.connected|xavcs.intelligent|xavcs.autonomous|xavcs.cognitive|xavcs.neural|xavcs.deep|xavcs.machine|xavcs.ai|xavcs.ml|xavcs.dl|xavcs.nlp|xavcs.cv|xavcs.cv|xavcs.speech|xavcs.audio|xavcs.video|xavcs.image|xavcs.text|xavcs.data|xavcs.big|xavcs.small|xavcs.tiny|xavcs.micro|xavcs.nano|xavcs.pico|xavcs.femto|xavcs.atto|xavcs.zepto|xavcs.yocto)[!.,?\s]*$",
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
    # Intent classification
    intent_category: str = "general_assistance"  # greeting | casual | acknowledgment | farewell | appreciation | new_topic | follow_up | continuation | correction | clarification | explanation | coding | debugging | mathematics | creative_writing | complex_reasoning | image_understanding | image_generation | research | memory_request | general_assistance
    context_strategy: str = "standard"  # standard | greeting | follow_up | continuation | topic_change | complex | minimal
    context_relevance: str = "full"  # full | relevant | minimal | none
    response_budget: int = 512  # Output token budget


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

    # Detect incomplete requests (unfinished sentences, missing subject/object)
    # Route these to Instruct (fast) model for lightweight clarification
    incomplete_cue = bool(
        re.search(r"\b(?:that|this|which|what|who|where|when|why|how|a|an|the|my|your|its|their)\s*$", lower)
        or re.search(r"\b(?:write|create|make|build|generate|explain|solve|fix|help|tell|show|describe|plan|code|function|program|script|document|essay|story|poem|email|letter|report|article|review|summary|summarize|analyze|compare|discuss|talk|speak|say|ask|answer|question|problem|issue|topic|subject|idea|concept|theory|principle|rule|law|method|way|means|approach|technique|strategy|solution|result|outcome|conclusion|example|sample|template|format|style|type|kind|sort|category|class|group|set|list|array|object|item|element|component|feature|property|attribute|value|number|string|boolean|integer|float|character|symbol|token|keyword|variable|constant|parameter|argument|return|yield|break|continue|pass|raise|try|except|finally|with|as|import|from|class|def|lambda|map|filter|reduce|zip|enumerate|sorted|reversed|any|all|abs|round|min|max|sum|pow|div|mod|int|float|str|bool|list|dict|set|tuple|slice|range|dir|help|id|hash|type|isinstance|issubclass|callable|getattr|setattr|hasattr|delattr|repr|ascii|bin|hex|oct|chr|ord|format|print|input|open|close|read|write|seek|tell|flush|isatty|fileno|mode|encoding|errors|newline|buffering|default|factory|context|manager|generator|iterator|iterable|next|send|throw|close|__enter__|__exit__|__call__|__getitem__|__setitem__|__delitem__|__len__|__iter__|__next__|__contains__|__add__|__sub__|__mul__|__truediv__|__floordiv__|__mod__|__pow__|__and__|__or__|__xor__|__lshift__|__rshift__|__invert__|__neg__|__pos__|__abs__|__eq__|__ne__|__lt__|__le__|__gt__|__ge__|__hash__|__bool__|__str__|__repr__|__bytes__|__format__|__sizeof__|__dir__|__class__|__init__|__new__|__del__|__copy__|__deepcopy__|__reduce__|__reduce_ex__|__getstate__|__setstate__|__getnewargs__|__getnewargs_ex__|__slots__|__dict__|__weakref__|__doc__|__module__|__name__|__qualname__|__annotations__|__doc__|__file__|__package__|__loader__|__spec__|__path__|__file__|__cached__|__builtins__|__import__|__breakpoint__|__debug__|__name__|__doc__|__package__|__loader__|__spec__|__annotations__|__dict__|__weakref__|__doc__|__module__|__name__|__qualname__)\s*$", lower)
    )
    if incomplete_cue and deep_score < 2.0 and fast_score < 3.0:
        fast_score += 1.5
        signals.append("incomplete_request")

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

    # ---- Intent classification & context strategy ----
    intent_category = "general_assistance"
    context_strategy = "standard"
    context_relevance = "full"

    # Greeting / social / casual (checked FIRST - pure greetings only)
    if "social_greeting" in signals or _PURE_GREETING.match(effective):
        intent_category = "greeting"
        context_strategy = "greeting"
        context_relevance = "minimal"
    elif _POLITE_ACK.match(effective):
        intent_category = "acknowledgment"
        context_strategy = "greeting"
        context_relevance = "minimal"
    elif _SOCIAL_FAREWELL.match(effective):
        intent_category = "farewell"
        context_strategy = "greeting"
        context_relevance = "minimal"
    elif _SOCIAL_ACK.match(effective):
        intent_category = "casual"
        context_strategy = "greeting"
        context_relevance = "minimal"

    # Specific task types (override general_assistance)
    if "math_proof_or_advanced" in signals or "complex_debugging_or_concurrency" in signals or "system_architecture" in signals:
        intent_category = "complex_reasoning"
        context_strategy = "complex"
        context_relevance = "relevant"
    elif "general_programming" in signals:
        intent_category = "coding"
        context_strategy = "standard"
        context_relevance = "relevant"
    elif "content_or_summary" in signals:
        intent_category = "creative_writing"
        context_strategy = "standard"
        context_relevance = "relevant"
    elif "concept_explanation" in signals:
        intent_category = "explanation"
        context_strategy = "standard"
        context_relevance = "relevant"

    # Follow-up / continuation (only if not already classified as task-specific)
    if intent_category == "general_assistance":
        if "followup_continue" in signals or "followup_escalate" in signals:
            intent_category = "follow_up"
            context_strategy = "follow_up"
            context_relevance = "relevant"
        elif "incomplete_request" in signals:
            intent_category = "clarification"
            context_strategy = "follow_up"
            context_relevance = "relevant"

    # Topic change detection - only for general_assistance (not yet classified as task-specific)
    if intent_category == "general_assistance":
        if (
            "simple_factual_lookup" in signals
        ) and "followup_continue" not in signals:
            intent_category = "new_topic"
            context_strategy = "topic_change"
            context_relevance = "minimal"

    # Response budget
    response_budget = RESPONSE_BUDGETS.get(intent_category, 512)

    # Greetings and clarifications get minimal context
    if context_strategy == "greeting":
        response_budget = min(response_budget, 64)
    elif context_strategy == "follow_up" and intent_category == "clarification":
        response_budget = min(response_budget, 96)

    params = MODE_PARAMS[selected]
    return RoutingDecision(
        mode=selected,
        think=params["think"],
        num_predict=params["num_predict"],
        confidence=round(confidence, 2),
        complexity_score=complexity,
        signals=signals,
        fallback_reason=fallback_reason,
        intent_category=intent_category,
        context_strategy=context_strategy,
        context_relevance=context_relevance,
        response_budget=response_budget,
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
        return RoutingDecision(
            "standard", p["think"], p["num_predict"], 0.92, 45,
            signals=["conversation_summary"],
            intent_category="general_assistance",
            context_strategy="standard",
            context_relevance="minimal",
            response_budget=RESPONSE_BUDGETS.get("general_assistance", 512),
        )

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
                intent_category="follow_up",
                context_strategy="follow_up",
                context_relevance="relevant",
                response_budget=RESPONSE_BUDGETS.get("follow_up", 512),
            )
        p = MODE_PARAMS[prev_mode]
        return RoutingDecision(
            prev_mode,
            p["think"],
            p["num_predict"],
            0.84,
            75 if prev_mode == "deep" else (15 if prev_mode == "fast" else 45),
            signals=["followup_continue", f"inherited_{prev_mode}"],
            intent_category="follow_up",
            context_strategy="follow_up",
            context_relevance="relevant",
            response_budget=RESPONSE_BUDGETS.get("follow_up", 512),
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
                intent_category=base.intent_category,
                context_strategy=base.context_strategy,
                context_relevance=base.context_relevance,
                response_budget=base.response_budget,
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
                fallback_reason=base.fallback_reason,
                intent_category=base.intent_category,
                context_strategy=base.context_strategy,
                context_relevance=base.context_relevance,
                response_budget=base.response_budget,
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
                fallback_reason=base.fallback_reason,
                intent_category=base.intent_category,
                context_strategy=base.context_strategy,
                context_relevance=base.context_relevance,
                response_budget=base.response_budget,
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
                intent_category=base.intent_category,
                context_strategy=base.context_strategy,
                context_relevance=base.context_relevance,
                response_budget=base.response_budget,
            )

    return base

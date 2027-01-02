"""Automatic intent classification, constraint extraction, and reasoning-budget router for ThinkFrame AI."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TaskRoute:
    category: str
    model_role: str  # ministral-instruct | ministral-reasoning | vision
    reasoning_effort: str  # fast | standard | deep
    max_tokens: int
    temperature: float
    top_p: float = 0.92
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.06
    needs_internet: bool = False
    needs_tools: list[str] = field(default_factory=list)
    needs_image_gen: bool = False
    needs_vision: bool = False
    needs_math: bool = False
    is_pure_arithmetic: bool = False
    needs_dev_agent: bool = False
    primary_intent: str = "general_assistance"
    intents: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.85
    context_strategy: str = "standard"
    context_relevance: str = "full"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_GREETING_RE = re.compile(
    r"^(?:hi|hello|helo|hlo|hey|yo|good\s+(?:morning|afternoon|evening|night)|thanks|thank\s+you(?:\s+so\s+much)?|"
    r"ok|okay|cool|bye|goodbye|how\s+are\s+you(?:\s+doing)?|வணக்கம்|நன்றி)[!.,?\s]*$",
    re.IGNORECASE,
)
from .media_intent import media_intent

_INTERNET_RE = re.compile(
    r"\b(?:latest|current|news|recent|2025|2026|2027|release\s+notes|official\s+docs|documentation\s+for|"
    r"today(?:'s)?\s+(?:news|weather|forecast|temperature|date|price|stock|rate|match|score|headlines)|"
    r"(?:news|weather|date|price|stock|score|rate)\s+(?:for\s+)?today|"
    r"search\s+the\s+web|look\s+up|browse|website|url|http[s]?://|weather|temperature|forecast|"
    r"(?<!original\s)(?<!sale\s)(?<!selling\s)price|"
    r"stock(?:\s+price)?|share\s+price|market\s+cap|ticker|nasdaq|nyse|crypto|bitcoin|exchange\s+rate|"
    r"what\s+time\s+is\s+it|current\s+time|time\s+in|right\s+now|as\s+of\s+now|version\s+of)\b",
    re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"\b(?:calculate|compute|solve|equation|integral|derivative|matrix|eigen|probability|statistics|"
    r"standard\s+deviation|variance|factorial|square\s+root|prime|algebra|trigonometry|compound\s+interest|"
    r"discount|markup|original\s+price|sale\s+price|percentage(?:\s+(?:increase|decrease|change|growth|off))?|"
    r"increased\s+by|decreased\s+by|before\s+the\s+(?:increase|decrease)|"
    r"average\s+speed|area\s+of|perimeter\s+of|volume\s+of)\b"
    r"|\d+(?:\.\d+)?\s*(?:\*\*|[+\-*/^×÷]|%\s+of)\s*\d+|\b\d+!",
    re.IGNORECASE,
)
_PURE_ARITH_RE = re.compile(
    r"^\s*(?:please\s+)?(?:what\s+is|what's|calculate|compute|evaluate|solve|find)?\s*"
    r"(?:[-+]?\d+(?:\.\d+)?\s*(?:\*\*|[+\-*/^×÷]|%\s+of)\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:\*\*|[+\-*/^×÷])\s*[-+]?\d+(?:\.\d+)?)*|"
    r"is\s+\d+\s+(?:a\s+)?prime(?:\s+number)?|(?:the\s+)?square\s+root\s+of\s+\d+(?:\.\d+)?|\d+!)"
    r"(?:\s*(?:reply\s+with\s+(?:just\s+)?(?:the\s+)?(?:final\s+)?number|give\s+(?:the\s+)?final\s+number))?[?.\s]*$",
    re.IGNORECASE,
)
_PROMPT_GEN_RE = re.compile(
    r"\b(?:(?:give|write|create|generate|craft|make|build|improve|refine|rewrite|optimize|combine|consolidate|update|shorten|expand)\s+(?:me\s+)?(?:a\s+|an\s+|the\s+|this\s+|all\s+)?(?:(?:detailed|complete|better|system|advanced|master|professional|comprehensive|development|implementation|consolidated|architectural|technical|bug[- ]fixing|ui/ux|design|research|training|autonomous|directly\s+usable|reusable|effective|good|perfect|best|ai|coding|high-quality|previous|updated|full|separate|shorter|concise)[,\s]+){0,8}prompt)\b"
    r"|\bprompt\s+(?:for|to|kudu|thanga|podu|ezhuthu|venum|sollu)\b"
    r"|\b(?:previous|updated|full|separate|complete|shorter)\s+prompt\b"
    r"|\b(?:give|write|turn|format|convert)\s+(?:it|this|that)\s+(?:as|into)\s+(?:a\s+|an\s+)?(?:codex|antigravity)\s+(?:goal|prompt|task)\b",
    re.IGNORECASE,
)
_APP_DEV_RE = re.compile(
    r"\b(?:app\s+development|mobile\s+app(?:lication)?|web\s+app(?:lication)?|full[- ]stack|system\s+architecture|"
    r"design\s+(?:the\s+)?architecture|build\s+(?:a|an)\s+(?:[\w-]+\s+){0,3}(?:app|application|platform|system|chatbot)|"
    r"develop\s+(?:a|an)\s+(?:[\w-]+\s+){0,3}(?:app|application|chatbot|system))\b",
    re.IGNORECASE,
)
_CODE_DEBUG_RE = re.compile(
    r"\b(?:debug|fix\s+(?:the\s+|this\s+)?(?:bug|error|exception|issue|traceback|crash)|"
    r"traceback|exception|stack\s+trace|modulenotfounderror|typeerror|syntaxerror|valueerror|doesn'?t\s+work|not\s+working|failing)\b",
    re.IGNORECASE,
)
_CODE_REVIEW_RE = re.compile(
    r"\b(?:code\s+review|review\s+(?:this|the)\s+(?:code|function|query|pr|patch|implementation)|"
    r"security\s+(?:and\s+reliability\s+)?issues|audit\s+(?:this|the)\s+code|vulnerabilit(?:y|ies))\b",
    re.IGNORECASE,
)
_CODING_RE = re.compile(
    r"\b(?:python|javascript|typescript|java|c\+\+|rust|go|golang|sql|html|css|bash|powershell|react|vue|flutter|"
    r"function|class|method|script|program|code|unit\s+test|pytest|regex|json|api|algorithm|debounce|palindrome|component)\b",
    re.IGNORECASE,
)
_CREATIVE_RE = re.compile(
    r"\b(?:story|poem|haiku|essay|creative|fiction|dialogue|metaphor|slogan|brainstorm|novel|lyrics)\b",
    re.IGNORECASE,
)
# Only route to local AutonomousDevAgent when explicitly targeting the repository/codebase/CI
_DEV_AGENT_RE = re.compile(
    r"\b(?:in\s+(?:the\s+|this\s+)?(?:repo|repository|codebase)|"
    r"(?:fix|update|edit|patch|create|inspect)\s+(?:the\s+)?(?:file|files|tests?|ci|actions?)\s+(?:in|on)\b|"
    r"run_tests|create_file|apply_patch|ai_app/|tests/|pull\s+request|git\s+diff|analyze_ci_failure)\b",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"\b(?:prove|theorem|conclude\s+with\s+certainty|did\s+it\s+definitely|syllogism|logic\s+puzzle|"
    r"deduce|contradiction|induction|complexity|big[- ]o|trade[- ]?off|multi[- ]step|"
    r"deep\s+analysis|cost[s]?\s+\$?\d+(?:\.\d+)?\s+more\s+than)\b",
    re.IGNORECASE,
)
_TRANSLATION_RE = re.compile(
    r"\b(?:translate|translation|how\s+do\s+you\s+say|in\s+(?:tamil|english|spanish|french|german|hindi|japanese|chinese|tanglish))\b"
    r"|(?:தமிழில்|மொழிபெயர்)",
    re.IGNORECASE,
)
_SUMMARIZATION_RE = re.compile(
    r"\b(?:summarize|summary|tl;?dr|key\s+points|condense|bullet\s+points)\b",
    re.IGNORECASE,
)
_PLANNING_RE = re.compile(
    r"\b(?:roadmap|checklist|step[- ]by[- ]step\s+plan|project\s+plan|implementation\s+plan|milestone|launch\s+plan)\b",
    re.IGNORECASE,
)
_DOC_ANALYSIS_RE = re.compile(
    r"\b(?:read\s+this|from\s+this\s+(?:document|file|config|excerpt|text)|analyze\s+this\s+(?:document|file|config|text)|"
    r"list\s+all\s+[\w\s]+\s+mentioned)\b|\bFile:\s*",
    re.IGNORECASE,
)
_DETAILED_RE = re.compile(
    r"\b(?:detailed|in\s+detail|in-depth|comprehensive|thorough|step[- ]by[- ]step|complete|full\s+explanation|elaborate)\b",
    re.IGNORECASE,
)
_CONCISE_RE = re.compile(
    r"\b(?:brief|briefly|short|concise|quick|in\s+brief|one\s+sentence|two\s+sentences|summary\s+only|only\s+the\s+number|surukkamaga|simple\s+ah|\d+\s+lines?(?:\s+la)?)\b"
    r"|(?:சுருக்கமாக)",
    re.IGNORECASE,
)
_FOLLOWUP_RE = re.compile(
    r"^(?:could you elaborate|why (?:so|is that)|how about|do the same|explain that|and then|make (?:this|that) shorter|is that right|what about (?:it|this|that)|give me (?:the )?next|explain again|is (?:it|this|that) correct|continue from where|improve\s+this(?:\s+prompt)?|refine\s+(?:this|it)|make\s+it\s+\w+|give\s+only\s+[\w\s]+|"
    r"continue|go\s+on|explain\s+(?:further|more)|why|how|fix\s+(?:this|it)|give\s+tip\s+\d+|"
    r"finish\s+the\s+list|what\s+about\b)",
    re.IGNORECASE,
)
_TROUBLESHOOT_RE = re.compile(
    r"\b(?:troubleshoot|likely\s+causes|how\s+do\s+i\s+fix|why\s+(?:is|does|am\s+i\s+getting)|even\s+though\s+i\s+ran)\b",
    re.IGNORECASE,
)


_TANGLISH = re.compile(
    r"\b(?:enna(?:nga)?|ep+adi|epdi|edhukku|ethukku|yenna|enakku|ennaku|idhu|ithu|adha|athai|"
    r"sollu(?:nga)?|solunga|sollunga|pannu(?:nga|ngal)?|panunga|puriyala|puriyara|puriyura|"
    r"venum|vendam|vendaam|illama|illaama|irukku|iruku|irukka|konjam|innum|romba|"
    r"theriyala|purila|puriyala|sollunga|konjam|intha|adhula|aduthu|naama|neenga|naan|pathi|maadhiri|maari|sariya|vilakkam|kudunga|kodunga)\b", re.I)


def extract_constraints(prompt: str) -> dict[str, Any]:
    """Extract explicit formatting, length, code-only, JSON-only, and language constraints."""
    text = (prompt or "").strip()
    low = text.lower()
    constraints: dict[str, Any] = {}
    from .task_planner import section_scope
    scope = section_scope(text)
    if scope:
        intro, headings = scope
        return {**extract_constraints(intro), "sectioned":True, "subtasks":headings}

    if re.search(r"\b(?:only\s+valid\s+json|valid\s+json\s+only|return\s+only\s+json|json\s+only)\b", low):
        constraints["only_json"] = True

    m_only_code = re.search(
        r"\b(?:give|return|output|provide|write)\s+only\s+(?:the\s+)?(python|javascript|typescript|java|c\+\+|rust|go|sql|html|css|bash)\s+code\b"
        r"|\b(python|javascript|typescript|sql|html)\s+code\s+only\b",
        low,
    )
    if re.search(r"\b(?:code only|only (?:the )?code|return just code)\b",low):
        constraints["only_code"]=True
    if m_only_code:
        constraints["only_code"] = True
        constraints["code_language"] = (m_only_code.group(1) or m_only_code.group(2) or "").lower()

    word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    for count in re.finditer(r"\b(?:in |using )?exactly[ -]+(\d{1,4}|one|two|three|four|five)[ -]+(words?|paragraphs?|sentences?)\b", low):
        n = int(count[1]) if count[1].isdigit() else word_to_num[count[1]]
        constraints[{"word":"exact_words","paragraph":"exact_paragraphs","sentence":"sentence_count"}[count[2].rstrip("s")]] = n
    if re.search(r"\b(?:rollback|backup|restore|disaster recovery)\b",low) and re.search(r"\b(?:release|go.live|launch|deploy|migration|schema|go or no.go|recovery target)\b",low):
        constraints["release_safety"]={"prospective":bool(re.search(r"\b(?:goes live|planned|proposed|scheduled|tomorrow|tonight)\b",low)), "supplied":re.findall(r"\b\d+(?:\.\d+)?\s*(?:%|minutes?\b|hours?\b|seconds?\b)",low)}
    if re.search(r"\b(?:one|a single|1)\s+(?:python\s+)?code block\b", low) and re.search(r"\bpython\b", low):
        constraints["single_python_block"] = True
    assertions=re.search(r"\b(?:include|add|give|provide|with|show)\s+(?P<minimum>at least |a minimum of )?(?:exactly )?(?P<number>an?|one|two|three|four|five|six|seven|eight|nine|ten|[1-9]\d?)\s+(?:(?:executable|python|working) )*assert(?:ion)?s?\b",low)
    if assertions and re.search(r"\b(?:python|pytest)\b",low):
        if (re.search(r"\b(?:average|mean)\b", low)
                and re.search(r"\b(?:minimum|maximum|min|max|count|sum)\b", low)
                and not re.search(r"\b(?:weighted|round\w*|decimal|trim\w*|median|filter\w*|exclud\w*|ignore\w*|group\w*)\b", low)):
            constraints["aggregate_examples"] = True
        count=assertions["number"]
        constraints["exact_assert_count"] = not assertions["minimum"]
        constraints["assert_count"]=int(count) if count.isdigit() else word_to_num.get(count,1)
    size = re.search(r"\b(?<!about )(?<!under )(?<!around )(?<!roughly )([1-9]\d{0,3})[-‑ ]word\s+(?:(?:visual|design|professional|short|formal|creative|technical|project|marketing|art|internal|external|business|executive)\s+){0,2}(?:prompt|brief|email|letter|summary|answer|introduction|story|description|report|bio|paragraph|pitch|explanation|abstract|caption|memo|response)\b", low)
    if size and not re.search(r"\b(?:up to|at most|no more than|maximum|approximately)\s+(?:a )?$",low[:size.start()]):
        constraints.setdefault("exact_words",int(size[1]))
    if re.search(r"\b(?:visual|illustration|render|poster|image prompt|art direction|photograph|logo design|concept art|design brief|depicting)\b",low):
        exclusions = re.findall(r"\bno ([a-z]+(?: [a-z]+)?)(?=[”\".,;!]| and no |$)",low)
        if exclusions and not re.search(r"\b(?:explain|summari[sz]e|review|translate)\b",low):
            constraints["visual_exclusions"] = list(dict.fromkeys("no "+x for x in exclusions))
    if re.search(r"\b(?:with|include|add|show|insert|plus|append)\s+(?:a |the )?(?:grand )?totals? row\b|\bput (?:the )?totals? (?:in|inside) (?:the )?table\b",low):
        constraints["total_row"] = True
    counts = word_to_num
    bullets = re.search(
        rf"\b([1-9]\d?|{'|'.join(counts)})[ -]+(?:(?:short|brief|concise|markdown)[ -]+)*"
        r"bullet(?:ed)?(?:[ -]+points?)?s?\b", low)
    if bullets and not re.search(r"(?:at (?:most|least)|up to|no more than|under|between|or|\d-)\s*$", low[:bullets.start()]):
        constraints["bullet_count"] = int(bullets[1]) if bullets[1].isdigit() else counts[bullets[1]]
    if re.search(r"\b(?:as a|in a|using a|with a|use a|return a) (?:markdown |comparison )?table\b", low):
        constraints["require_table"] = True
    headings = re.search(r"(?im)^(?:required )?headings:\s*([^\n]+)", low)
    if headings:
        constraints["required_headings"] = [h.strip() for h in headings[1].split(",") if h.strip()]
    m_sent = re.search(r"\b(?:in|using)\s+(?:exactly\s+)?(\d+|one|two|three|four|five)\s+sentences?\b", low)
    if not m_sent:
        m_sent = re.search(r"\b(\d{1,3}|one|two|three|four|five)[ -]sentence\s+(?:reply|response|email|message|introduction|summary|answer|explanation|note|draft)\b",low)
    if not m_sent:
        m_sent = re.search(r"\b(?:just|only|keep|keep it to)\s+(?:the\s+)?(\d{1,3}|one|two|three|four|five)\s+sentences?\b",low)
    if re.search(r"\b(?:no|without|remove|omit|drop)\s+(?:the\s+)?(?:surrounding\s+|outer\s+)?(?:quotes|quotation marks)\b",low):
        constraints["unquoted_prose"] = True
    if re.search(r"\b(?:no promises|without (?:making |giving )?(?:any )?(?:promises|commitments|promising)|(?:do not|don['’]t|never|avoid) (?:make (?:any )?promises|promis(?:e|ing)|commit(?:ting)? to))\b",low):
        constraints["no_commitments"] = True
    if m_sent:
        raw_n = m_sent.group(1)
        constraints["sentence_count"] = word_to_num.get(raw_n, int(raw_n) if raw_n.isdigit() else 2)
    m_lines = re.search(r"\b(\d+|one|two|three|four|five)\s+lines?(?:\s+la)?\b", low)
    if m_lines:
        raw_l = m_lines.group(1)
        constraints["line_limit"] = word_to_num.get(raw_l, int(raw_l) if raw_l.isdigit() else 3)

    m_words = re.search(r"\b(?:in|under|around|about)\s+(\d+)\s+words?\b", low)
    if m_words:
        constraints["word_count"] = int(m_words.group(1))

    limit = re.search(r"\b(under|at most|no more than|fewer than|up to) (\d{1,4}) words?\b",low)
    if limit:
        constraints["max_words"]=int(limit[2])-int(limit[1] in ("under","fewer than"))
        constraints.pop("word_count",None)
    explicit = list(re.finditer(
        r"\b(?:in|into|use|switch to|reply|answer|speak|respond)\s+(?:simple\s+|plain\s+)?"
        r"(tamil|english|spanish|french|german|hindi|th?anglish)\b|"
        r"\b(tamil|english|th?anglish)(?:[- ]?(?:la|le)| only| please)\b", low))
    if explicit:
        language = next(v for v in explicit[-1].groups() if v)
        constraints["target_language"] = language.replace("thanglish", "tanglish").capitalize()
    elif re.search(r"\bth?anglish\b", low):
        constraints["target_language"] = "Tanglish"
    elif re.search(r"[\u0B80-\u0BFF]", text):
        constraints["target_language"] = "Tamil"
    elif len(_TANGLISH.findall(low)) >= 2 or re.search(
            r"\b(?:sollunga|solunga|pannunga|panunga|puriyala|epdi|ep+adi|venum|enna)\b", low):
        constraints["target_language"] = "Tanglish"
    if re.search(r"\b(?:(?:no|avoid|without|skip|don't use|do not use)\s+(?:any\s+)?(?:technical\s+)?(?:jargon|terms?|words?|language)|"
                 r"(?:technical (?:terms?|words?)|jargon) (?:illa?ama|vendam)|plain language|simple words|non-technical)\b|எளிய தமிழில்", low):
        constraints["plain_language"] = True
    elif re.search(r"\b(?:use technical terms|technical detail|jargon is fine)\b", low):
        constraints["plain_language"] = False

    audience = re.search(r"\b(?:for|to) (?:a |an )?(beginners?|children|kids|students?|experts?|executives?|developers?)\b", low)
    if audience:
        constraints["audience"] = audience.group(1)
    if _CONCISE_RE.search(low):
        constraints["concise"] = True
    elif _DETAILED_RE.search(low):
        constraints["detailed"] = True

    # Forbidden words: "without using the word X", "never use X", "do not mention X"
    forb: list[str] = []
    for mf in re.finditer(
        r"\b(?:without\s+using(?:\s+the\s+word)?|never\s+use(?:\s+the\s+word)?|do\s+not\s+(?:use|mention)(?:\s+the\s+word)?|avoid\s+the\s+word)\s+['\"]?([a-zA-Z0-9_-]{2,30})['\"]?",
        low,
    ):
        w = mf.group(1).strip()
        if w and w not in forb:
            forb.append(w)
    if forb:
        constraints["forbidden_words"] = forb

    # Multi-question / multi-part subtask detection
    numbered = re.findall(r"(?:^|\n)\s*(?:\d+[.)]|\([a-zA-Z0-9]\)|Q\d+[:.)]?)\s+([^\n]{6,})", text)
    if len(numbered) >= 2:
        constraints["subtasks"] = [s.strip() for s in numbered[:10]]
    else:
        q_marks = [q.strip() for q in re.split(r"(?<=\?)\s+", text) if q.strip().endswith("?") and len(q.strip()) >= 8]
        if len(q_marks) >= 2:
            constraints["subtasks"] = q_marks[:10]

    return constraints


def classify_request(
    prompt: str,
    *,
    has_images: bool = False,
    has_documents: bool = False,
    has_repo: bool = False,
    has_history: bool = False,
) -> TaskRoute:
    text = (prompt or "").strip()
    low = text.lower()
    constraints = extract_constraints(text)
    intents: list[str] = []

    if has_images:
        intents.append("image_analysis")
        needs_dev = bool(_DEV_AGENT_RE.search(text))
        return TaskRoute(
            category="vision_analysis",
            model_role="vision",
            reasoning_effort="standard",
            max_tokens=1536,
            temperature=0.2,
            needs_vision=True,
            needs_dev_agent=needs_dev,
            needs_tools=["analyze_image", "search_code", "read_file"] if needs_dev else ["analyze_image"],
            primary_intent="image_analysis",
            intents=intents,
            constraints=constraints,
        )

    if media_intent(text) == "generate":
        return TaskRoute(
            category="image_generation",
            model_role="ministral-instruct",
            reasoning_effort="fast",
            max_tokens=256,
            temperature=0.4,
            needs_image_gen=True,
            needs_tools=["generate_image"],
            primary_intent="image_generation",
            intents=["image_generation"],
            constraints=constraints,
        )

    if _GREETING_RE.match(text):
        return TaskRoute(
            category="conversation",
            model_role="ministral-instruct",
            reasoning_effort="fast",
            max_tokens=128,
            temperature=0.5,
            primary_intent="general_conversation",
            intents=["general_conversation"],
            constraints=constraints,
            context_strategy="greeting",
            context_relevance="minimal",
        )

    needs_internet = bool(_INTERNET_RE.search(text))
    needs_math = bool(_MATH_RE.search(text))
    is_pure_arith = bool(_PURE_ARITH_RE.match(text)) and not _DETAILED_RE.search(text)
    needs_dev = bool(_DEV_AGENT_RE.search(text))
    needs_prompt_gen = bool(_PROMPT_GEN_RE.search(text) or re.search(
        r"(?i)\b(?:write|prepare|combine|consolidate|revise|draft|turn|give|produce|merge|convert|rewrite|create|generate|build)\b[^.!?\n]{0,105}\b(?:codex|antigravity|implementation|development|paste[- ]ready|reusable|coding|design|research|system|agent|bug[- ]fixing)\s+(?:implementation\s+)?prompt\b",text))
    needs_app_dev = bool(_APP_DEV_RE.search(text))
    needs_debug = bool(_CODE_DEBUG_RE.search(text))
    needs_review = bool(_CODE_REVIEW_RE.search(text))
    # A draft may discuss software or a school class without requesting source code.
    correspondence = re.match(
        r"(?i)^(?:(?:please|can you|could you)\s+)?(?:draft|compose|write|rewrite|prepare)\s+"
        r"(?:me\s+)?(?:(?:a|an|the|this|short|brief|formal|professional|polite|concise|friendly|follow-up)\s+){0,5}"
        r"(?:e-?mail|letter|memo|message)\b(?!\s+(?:class|parser|validator|sender|client|function|script|component|service|template in html)\b)",
        text.strip())
    needs_coding = bool(_CODING_RE.search(text)) and not correspondence
    needs_creative = bool(_CREATIVE_RE.search(text))
    needs_reasoning = bool(_REASONING_RE.search(text))
    needs_translation = bool(_TRANSLATION_RE.search(text))
    needs_summary = bool(_SUMMARIZATION_RE.search(text))
    needs_planning = bool(_PLANNING_RE.search(text))
    needs_doc = has_documents or bool(_DOC_ANALYSIS_RE.search(text))
    needs_troubleshoot = bool(_TROUBLESHOOT_RE.search(text))
    topic_change = bool(re.match(r"^(?:new topic|unrelated question|switch topics|start over)\b", low))
    is_followup = has_history and not topic_change and bool(_FOLLOWUP_RE.match(text) or re.search(
        r"^(?:give (?:me )?(?:another |an )?example|more examples?|simplify|now explain|innum|athai|adha|அடுத்து|மேலும்|next|continue|update|revise|refine|improve it|make this|expand|shorten|rewrite|translate|same|go on|what about)\b|\b(?:that answer|the previous|the above|make it)\b", low))

    if needs_prompt_gen:
        constraints.pop("assert_count",None)
        constraints.pop("exact_assert_count", None)
        constraints.pop("release_safety",None)
        constraints.pop("bullet_count",None)
        constraints["instruction_artifact"]=True
        intents.append("prompt_generation")
        constraints.setdefault("deliverable", "prompt")
        constraints.pop("only_code", None)
        if re.search(r"\b(?:shorter|concise|brief|compact|condense)\b", low):
            constraints["prompt_revision"] = "shorten"
        elif re.search(r"\b(?:combine|consolidate|merge|all\s+previously|updated\s+full)\b", low):
            constraints["prompt_revision"] = "combine"
        elif re.search(r"\bcodex\s+goal\b", low):
            constraints["prompt_revision"] = "codex_goal"
    if needs_app_dev:
        intents.append("application_development")
    if needs_review:
        intents.append("code_review")
    if needs_debug:
        intents.append("code_debugging")
    if needs_coding and not needs_prompt_gen:
        intents.append("code_generation")
    if needs_math:
        intents.append("mathematics")
    if needs_reasoning:
        intents.append("logical_reasoning")
    if needs_internet:
        intents.append("research")
    if needs_doc:
        intents.append("document_analysis")
    if needs_creative:
        intents.append("creative_writing")
    if needs_translation:
        intents.append("translation")
    if needs_summary:
        intents.append("summarization")
    if needs_planning:
        intents.append("planning")
    if needs_troubleshoot:
        intents.append("troubleshooting")
    if re.search(r"\b(?:what did i ask|earlier|previous answer|where you stopped|continue from|make (?:it|the previous)|add another feature)\b", low):
        is_followup = True
    if is_followup:
        topic_change = False
        intents.append("follow_up")
    if constraints.get("detailed") and "detailed_explanation" not in intents:
        intents.append("detailed_explanation")
    if not intents:
        if len(text) <= 120 and not constraints.get("detailed"):
            intents.append("question_answering")
        else:
            intents.append("detailed_explanation" if re.search(r"\b(?:explain|how\s+does|compare|difference)\b", low) else "question_answering")

    primary_intent = intents[0]

    tools: list[str] = []
    if needs_internet:
        tools.extend(["search_web", "read_webpage"])
    if needs_math:
        tools.append("calculate")
    if has_documents:
        tools.append("search_documents")
    if needs_dev:
        tools.extend(["list_files", "read_file", "search_code", "run_tests"])

    # Tamil/non-ASCII scripts consume more tokens per word; give extra output headroom
    lang_scale = 1.35 if constraints.get("target_language") == "Tamil" else 1.0
    subtasks = constraints.get("subtasks") or []
    multi_floor = min(3072, 550 * len(subtasks)) if len(subtasks) >= 2 else 0
    ctx_strat = "follow_up" if is_followup else ("complex" if len(subtasks) >= 2 or needs_reasoning or needs_app_dev else "standard")
    ctx_rel = "relevant" if is_followup else "full"

    def _finalize(r: TaskRoute) -> TaskRoute:
        if multi_floor > r.max_tokens and not constraints.get("concise"):
            r.max_tokens = multi_floor
            if r.reasoning_effort == "fast":
                r.reasoning_effort = "standard"
        if constraints.get("concise") and not constraints.get("sectioned"):
            cap = 320 if constraints.get("line_limit") else (800 if constraints.get("target_language") == "Tamil" else 640)
            r.max_tokens = min(r.max_tokens, cap)
        if (needs_debug and len(text) > 600 or len(subtasks) >= 3 and needs_math) and not r.is_pure_arithmetic:
            r.model_role = "ministral-reasoning"
            r.reasoning_effort = "deep"
            r.max_tokens = max(1536, r.max_tokens)
        r.context_strategy = "topic_change" if topic_change else ctx_strat
        r.context_relevance = ctx_rel
        return r

    # Determine category (preserving V3 compatibility) + reasoning effort + dynamic max_tokens
    if needs_dev:
        return _finalize(TaskRoute(
            category="software_engineering",
            model_role="ministral-instruct",
            reasoning_effort="deep",
            max_tokens=3072,
            temperature=0.15,
            top_p=0.90,
            repeat_penalty=1.05,
            needs_internet=needs_internet,
            needs_math=needs_math,
            needs_dev_agent=True,
            needs_tools=tools,
            primary_intent=primary_intent,
            intents=intents,
            constraints=constraints,
        ))

    if needs_prompt_gen:
        return _finalize(TaskRoute(
            category="general_assistance",
            model_role="ministral-instruct",
            reasoning_effort="deep" if (needs_app_dev or len(text) > 100) else "standard",
            max_tokens=3072,
            temperature=0.3,
            top_p=0.92,
            repeat_penalty=1.05,
            needs_internet=needs_internet,
            needs_tools=tools,
            primary_intent="prompt_generation",
            intents=intents,
            constraints=constraints,
        ))

    if needs_app_dev or needs_planning:
        return _finalize(TaskRoute(
            category="general_assistance",
            model_role="ministral-instruct",
            reasoning_effort="deep",
            max_tokens=int(3072 * lang_scale),
            temperature=0.25,
            top_p=0.92,
            repeat_penalty=1.05,
            needs_internet=needs_internet,
            needs_math=needs_math,
            needs_tools=tools,
            primary_intent=primary_intent,
            intents=intents,
            constraints=constraints,
        ))

    if needs_reasoning or (needs_math and not is_pure_arith and len(text) > 80):
        return _finalize(TaskRoute(
            category="complex_reasoning",
            model_role="ministral-reasoning",
            reasoning_effort="deep",
            max_tokens=2048,
            temperature=0.15,
            top_p=0.90,
            repeat_penalty=1.05,
            needs_internet=needs_internet,
            needs_math=needs_math,
            is_pure_arithmetic=False,
            needs_tools=tools,
            primary_intent=primary_intent,
            intents=intents,
            constraints=constraints,
        ))

    if needs_debug or needs_review or needs_coding:
        effort = "deep" if (len(text) > 250 or needs_review) else "standard"
        max_tok = 3072 if effort == "deep" else 2048
        if constraints.get("only_code"):
            max_tok = 1536
        return _finalize(TaskRoute(
            category="coding_assistance",
            model_role="ministral-instruct",
            reasoning_effort=effort,
            max_tokens=max_tok,
            temperature=0.15,
            top_p=0.90,
            repeat_penalty=1.04,
            needs_internet=needs_internet,
            needs_math=needs_math,
            needs_tools=tools,
            primary_intent=primary_intent,
            intents=intents,
            constraints=constraints,
        ))

    if needs_internet:
        return _finalize(TaskRoute(
            category="web_research",
            model_role="ministral-instruct",
            reasoning_effort="standard",
            max_tokens=int(1536 * lang_scale),
            temperature=0.25,
            top_p=0.92,
            repeat_penalty=1.06,
            needs_internet=True,
            needs_tools=tools,
            primary_intent="research",
            intents=intents,
            constraints=constraints,
        ))

    if needs_math:
        return _finalize(TaskRoute(
            category="mathematics",
            model_role="ministral-instruct",
            reasoning_effort="fast" if is_pure_arith else "standard",
            max_tokens=384 if is_pure_arith else 1024,
            temperature=0.05,
            top_p=0.90,
            repeat_penalty=1.04,
            needs_math=True,
            is_pure_arithmetic=is_pure_arith,
            needs_tools=tools,
            primary_intent="mathematics",
            intents=intents,
            constraints=constraints,
        ))

    if needs_creative:
        return _finalize(TaskRoute(
            category="creative_writing",
            model_role="ministral-instruct",
            reasoning_effort="standard",
            max_tokens=int(1536 * lang_scale),
            temperature=0.7,
            top_p=0.95,
            repeat_penalty=1.08,
            needs_tools=tools,
            primary_intent="creative_writing",
            intents=intents,
            constraints=constraints,
        ))

    if constraints.get("concise") or constraints.get("sentence_count") or constraints.get("only_json"):
        return _finalize(TaskRoute(
            category="general_knowledge",
            model_role="ministral-instruct",
            reasoning_effort="fast",
            max_tokens=384,
            temperature=0.2,
            top_p=0.90,
            repeat_penalty=1.05,
            needs_tools=tools,
            primary_intent=primary_intent,
            intents=intents,
            constraints=constraints,
        ))

    if constraints.get("detailed") or "detailed_explanation" in intents:
        return _finalize(TaskRoute(
            category="general_assistance",
            model_role="ministral-instruct",
            reasoning_effort="standard",
            max_tokens=int(2400 * lang_scale),
            temperature=0.3,
            top_p=0.92,
            repeat_penalty=1.06,
            needs_tools=tools,
            primary_intent="detailed_explanation",
            intents=intents,
            constraints=constraints,
        ))

    if len(text) <= 120 and not needs_summary and not needs_doc and not needs_troubleshoot:
        return _finalize(TaskRoute(
            category="general_knowledge",
            model_role="ministral-instruct",
            reasoning_effort="fast",
            max_tokens=int(1024 * lang_scale),
            temperature=0.3,
            top_p=0.92,
            repeat_penalty=1.06,
            needs_tools=tools,
            primary_intent=primary_intent,
            intents=intents,
            constraints=constraints,
        ))

    return _finalize(TaskRoute(
        category="general_assistance",
        model_role="ministral-instruct",
        reasoning_effort="standard",
        max_tokens=int(1536 * lang_scale),
        temperature=0.3,
        top_p=0.92,
        repeat_penalty=1.06,
        needs_tools=tools,
        primary_intent=primary_intent,
        intents=intents,
        constraints=constraints,
    ))

# Public effort names describe orchestration over the two approved GGUFs.
# llama.cpp receives only its normal sampling and context parameters.
EFFORTS = ("instant", "low", "medium", "high", "extra_high")
_PROFILES = {
    # context class, max output, sampling ceiling, bounded continuations, private review guidance
    "instant": ("fast", 2048, 0.7, 3, ""),
    "low": ("fast", 1536, 0.35, 3, "Use a direct solution and check its key assumption."),
    "medium": ("standard", 2560, 0.3, 3, "Break down dependencies and verify the conclusion against the request."),
    "high": ("deep", 3584, 0.25, 4, "Check constraints, edge cases and an independent way to verify the result."),
    "extra_high": ("deep", 4096, 0.2, 4, "Compare viable approaches, look for counterexamples and independently validate the chosen result against every constraint."),
}


def configure_effort(route: TaskRoute, requested: str, prompt: str, history: list[dict], *,
                     reasoning_available: bool, context_limit: int) -> str:
    if requested not in ("auto", *EFFORTS):
        raise ValueError("Unknown reasoning effort")
    if route.needs_image_gen or route.needs_vision or route.is_pure_arithmetic:
        return "tool"
    level = requested
    if requested == "auto":
        intents = set(route.intents)
        technical = intents.intersection({"code_generation", "code_debugging", "code_review",
                                        "mathematics", "logical_reasoning", "application_development"})
        writing = route.constraints.get("deliverable") or "creative_writing" in intents
        simple = route.context_strategy == "greeting" or writing or "prompt_generation" in intents
        prior = sum(len(m.get("content", "")) for m in history[-4:]) if "follow_up" in intents else 0
        score = (2 * int(route.model_role == "ministral-reasoning") +
                 min(2, len(technical)) + int("code_debugging" in intents) +
                 min(2, max(0, len(route.constraints.get("subtasks") or []) - 1)) +
                 int(prior > 1200) + int(len(prompt) > 350 or "```" in prompt) +
                 int(bool(technical) and route.reasoning_effort == "deep") +
                 int(bool(technical) and bool(re.search(r"\b(?:prove|derive|invariant|deadlock|architecture|complexity)\b", prompt, re.I))))
        if simple or not reasoning_available or score < 3:
            route.model_role = "ministral-instruct"
            if route.context_strategy == "greeting":
                route.reasoning_effort = "fast"
            return "instant"
        level = "extra_high" if score >= 8 and context_limit >= 6144 else "high" if score >= 5 and context_limit >= 4096 else "medium" if context_limit >= 3072 else "low"

    depth, cap, temperature, continuations, review = _PROFILES[level]
    route.model_role = "ministral-instruct" if level == "instant" else "ministral-reasoning"
    route.reasoning_effort = depth
    route.temperature = min(route.temperature, temperature)
    # Keep the selected model and review profile, but bound the combined
    # reasoning/answer window for short, standalone conversational requests.
    if route.context_strategy == "greeting":
        cap = min(cap, dict(instant=128, low=192, medium=256, high=384, extra_high=512)[level])
    elif (route.constraints.get("concise") and len(prompt) < 180 and not history
          and not route.needs_math and not route.constraints.get("deliverable")
          and route.category == "general_knowledge" and set(route.intents) == {"question_answering"}):
        cap = min(cap, dict(instant=384, low=512, medium=768, high=1024, extra_high=1280)[level])
    route.constraints.update(effort_cap=cap, continuation_limit=continuations, review=review)
    if level == "instant":
        route.max_tokens = min(route.max_tokens, cap)
    else:
        route.max_tokens = min(cap, max(route.max_tokens, cap // 2))
    return level

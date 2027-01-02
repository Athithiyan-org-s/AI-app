"""Intelligent artifact-generation, conversion, and follow-up editing intent recognition."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

SUPPORTED_FORMATS = {
    "pdf", "docx", "xlsx", "pptx", "csv", "txt", "md", "json", "html",
    "png", "jpg", "jpeg", "svg", "zip", "py", "js", "ts", "sql", "yaml", "xml",
}

_FORMAT_ALIASES = {
    "pdf": "pdf",
    "word": "docx",
    "docx": "docx",
    "excel": "xlsx",
    "spreadsheet": "xlsx",
    "xlsx": "xlsx",
    "powerpoint": "pptx",
    "presentation": "pptx",
    "slide deck": "pptx",
    "slides": "pptx",
    "pptx": "pptx",
    "csv": "csv",
    "text file": "txt",
    "txt": "txt",
    "markdown": "md",
    "md": "md",
    "json": "json",
    "html": "html",
    "webpage": "html",
    "svg": "svg",
    "zip": "zip",
    "png": "png",
    "jpg": "jpg",
    "jpeg": "jpg",
    "python file": "py",
    "py": "py",
}

_CODE_HOWTO_RE = re.compile(
    r"\b(?:give\s+me|write|show|provide)\s+(?:a\s+)?(?:python|javascript|node|js|bash|java|c\+\+)\s+(?:code|script|snippet|example)\s+(?:to|for|that)\s+"
    r"(?:create|generate|make|build|export|convert)\b"
    r"|\bhow\s+(?:do\s+i|to)\s+(?:create|generate|make|build|convert)\s+(?:a\s+)?(?:pdf|docx|xlsx|pptx|word|excel|powerpoint)\s+(?:in|with|using)\s+(?:python|reportlab|openpyxl|fpdf)\b",
    re.IGNORECASE,
)

_EXPLAIN_RE = re.compile(
    r"^\s*(?:explain|what\s+is|what\s+are|how\s+do(?:es)?|why\s+do(?:es)?|tell\s+me\s+about)\s+(?:a\s+)?(?:pdf|pdfs|docx|word\s+documents?|xlsx|excel|pptx|powerpoint|csv|json|svg|zip)\b",
    re.IGNORECASE,
)

_ANALYZE_ONLY_RE = re.compile(
    r"\b(?:summarize|analyse|analyze|extract|read|review|inspect|answer\s+questions?\s+(?:about|from)|what\s+(?:is|are)\s+in)\s+(?:this|the|my|uploaded)\s+(?:pdf|word|docx|excel|xlsx|spreadsheet|powerpoint|pptx|csv|json|image|document|file)\b",
    re.IGNORECASE,
)

_CREATE_VERB_RE = re.compile(
    r"\b(?:create|generate|make|build|prepare|produce|export|save|compile|draft|design|download(?:able)?)\b",
    re.IGNORECASE,
)

_CONVERT_RE = re.compile(
    r"\bconvert\s+(?:this|the|it|my|uploaded)?.*?\b(?:into|to|as)\s+(pdf|word|docx|excel|xlsx|powerpoint|pptx|csv|txt|md|markdown|json|html|svg|png|jpg)\b",
    re.IGNORECASE,
)

_EDIT_FOLLOWUP_RE = re.compile(
    r"\b(?:add\s+(?:(?:\w+\s+)?more\s+|\d+\s+)pages?|change\s+the\s+cover|remove\s+the\s+conclusion|add\s+a\s+(?:comparison\s+)?chart|"
    r"make\s+(?:the\s+)?(?:spreadsheet|document|presentation|pdf|deck|file)\s+more\s+professional|"
    r"translate\s+(?:the\s+|this\s+)?(?:document|file|pdf|it)\s+into\s+\w+|"
    r"update\s+(?:the\s+)?(?:pdf|docx|xlsx|pptx|document|file|artifact)|"
    r"(?:give|send|return)\s+(?:me\s+)?only\s+(?:the\s+)?(?:updated\s+)?(pdf|docx|xlsx|pptx|csv|json|html|zip))\b",
    re.IGNORECASE,
)

_ONLY_FORMAT_RE = re.compile(
    r"^(?:only|just)\s+(pdf|docx|word|xlsx|excel|pptx|powerpoint|csv|json|html|svg|zip)[.!?\s]*$"
    r"|\b(?:only\s+generate\s+(?:the\s+)?requested\s+(pdf|docx|xlsx|pptx)|only\s+(pdf|docx|xlsx|pptx)\b|do\s+not\s+provide\s+markdown(?:,\s*source\s*code)?)\b",
    re.IGNORECASE,
)

_FORMAT_TOKEN_RE = re.compile(
    r"\b(pdf|docx|word\s+document|word\s+report|word\s+file|xlsx|excel|spreadsheet|pptx|powerpoint|presentation|slide\s+deck|csv|txt|text\s+file|markdown|md|json|html|svg|zip|python\s+file)\b"
    r"|\.(py)\b"
    r"|\b[\w\-]{2,80}\.(pdf|docx|xlsx|pptx|csv|txt|md|json|html|png|jpg|jpeg|svg|zip|py)\b",
    re.IGNORECASE,
)


@dataclass
class ArtifactIntent:
    action: str  # create | edit | convert
    format: str
    filename: str
    title: str
    page_size: str = "A4"
    orientation: str = "portrait"
    target_pages: tuple[int, int] | None = None
    only_file: bool = False
    is_multi_file: bool = False
    parent_artifact_id: str | None = None
    source_prompt: str = ""
    doc_type: str = "general"
    extra_instructions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sanitize_filename(raw: str, fmt: str) -> str:
    base = re.sub(r"[^\w\-. ]+", "_", (raw or "").strip()).strip(" ._")
    if not base:
        base = "document"
    if "." in base:
        stem, ext = base.rsplit(".", 1)
        if ext.lower() == fmt.lower():
            base = stem
    base = re.sub(r"_+", "_", base.replace(" ", "_"))[:80] or "document"
    return f"{base}.{fmt}"


def _normalize_format(token: str) -> str:
    t = (token or "").strip().lower()
    if t in _FORMAT_ALIASES:
        return _FORMAT_ALIASES[t]
    for k, v in _FORMAT_ALIASES.items():
        if k in t:
            return v
    return t if t in SUPPORTED_FORMATS else "pdf"


def _detect_doc_type(prompt: str, title: str) -> str:
    txt = f"{title} {prompt}".lower()
    if re.search(r"\b(?:resume|curriculum\s+vitae|\bcv\b)\b", txt):
        return "resume"
    if re.search(r"\b(?:academic|research\s+(?:paper|summary|report)|thesis|dissertation|literature\s+review|journal)\b", txt):
        return "academic"
    if re.search(r"\b(?:business\s+(?:proposal|plan|report)|proposal|executive\s+summary|quarterly|financial\s+report|invoice|budget)\b", txt):
        return "business"
    if re.search(r"\b(?:technical\s+(?:manual|documentation|spec|guide)|api\s+doc|architecture\s+doc|developer\s+guide|user\s+manual)\b", txt):
        return "technical"
    if re.search(r"\b(?:guide|tutorial|beginners?|introduction|handbook|textbook|lesson|study\s+guide|overview)\b", txt):
        return "educational"
    return "general"


def detect_artifact_intent(
    prompt: str,
    history: list[dict[str, Any]] | None = None,
    *,
    has_uploaded_docs: bool = False,
    prior_artifacts: list[dict[str, Any]] | None = None,
) -> ArtifactIntent | None:
    """Detect whether the user wants a real downloadable file generated, edited, or converted."""
    text = (prompt or "").strip()
    if not text:
        return None
    history = history or []
    prior_artifacts = prior_artifacts or []

    # 1. Exclude prompt-generation requests, multi-section engineering specs, code-generation how-tos, pure explanations, and upload-analysis-only requests
    if re.search(
        r"\b(?:prompt\s+(?:to|for)|(?:give|write|create|generate|make|build|craft)\s+(?:me\s+)?(?:a\s+|an\s+|the\s+)?(?:[\w/,-]+\s+){0,6}prompt)\b",
        text,
        re.I,
    ):
        return None
    if len(re.findall(r"(?m)^#{1,3}\s+\S", text)) >= 2 and not re.search(r"\b(?:downloadable|export\s+as|save\s+as)\b", text, re.I):
        return None
    if _CODE_HOWTO_RE.search(text) or _EXPLAIN_RE.search(text):
        return None
    if _ANALYZE_ONLY_RE.search(text) and not _CONVERT_RE.search(text) and not re.search(r"\b(?:export|create|generate|save)\b.{0,30}\b(?:pdf|docx|xlsx|pptx|csv)\b", text, re.I):
        return None

    only_m = _ONLY_FORMAT_RE.search(text)
    conv_m = _CONVERT_RE.search(text)
    edit_m = _EDIT_FOLLOWUP_RE.search(text)
    fmt_matches = _FORMAT_TOKEN_RE.findall(text)

    action = "create"
    fmt = ""
    parent_id = None
    source_prompt = text

    if conv_m:
        action = "convert"
        fmt = _normalize_format(conv_m.group(1))
        if prior_artifacts:
            parent_id = prior_artifacts[-1]["id"]
    elif edit_m and prior_artifacts:
        action = "edit"
        parent = prior_artifacts[-1]
        parent_id = parent["id"]
        fmt = _normalize_format(edit_m.group(1)) if edit_m.group(1) else parent["format"]
    elif only_m:
        raw_f = next((g for g in only_m.groups() if g), "")
        fmt = _normalize_format(raw_f) if raw_f else (prior_artifacts[-1]["format"] if prior_artifacts else "pdf")
        if prior_artifacts:
            action = "edit"
            parent_id = prior_artifacts[-1]["id"]
        else:
            # Resolve preceding user request in history (e.g. "only PDF" after a failed/refused PDF turn)
            for m in reversed(history[:-1]):
                if m.get("role") == "user" and len(str(m.get("content", ""))) > 15:
                    source_prompt = str(m["content"])
                    break
    else:
        # Check for explicit creation intent + supported format
        has_create_verb = bool(_CREATE_VERB_RE.search(text)) or bool(re.search(r"\bdownloadable\b|\bname\s+the\s+file\b", text, re.I))
        if not has_create_verb or not fmt_matches:
            return None
        # Do not intercept plain JSON-only API answers unless user asks for a file/download
        raw_tok = next((g for g in fmt_matches[0] if g), "")
        fmt = _normalize_format(raw_tok)
        if fmt == "json" and not re.search(r"\b(?:file|download|attachment|\.json|save|export)\b", text, re.I):
            return None
        if fmt == "py" and not re.search(r"\b(?:downloadable|file|attachment|\.py)\b", text, re.I):
            return None

    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in SUPPORTED_FORMATS:
        return None

    # Extract explicit filename if given
    fn_m = re.search(r"(?:name\s+the\s+file|filename[:\s]+|save\s+as\s+)['\"]?([\w\-. ]+\.(?:pdf|docx|xlsx|pptx|csv|txt|md|json|html|png|jpg|svg|zip|py))['\"]?", source_prompt, re.I)
    if not fn_m:
        fn_m = re.search(r"\b([\w\-]{2,80}\.(?:pdf|docx|xlsx|pptx|csv|txt|md|json|html|png|jpg|svg|zip|py))\b", text, re.I)

    title_m = re.search(r"(?:titled|title[:\s]+)\s*['\"“]([^'\"”\n]{3,140})['\"”]", source_prompt, re.I)
    if not title_m:
        title_m = re.search(r"\b(?:about|on|for)\s+([A-Za-z0-9][A-Za-z0-9 :,&\-]{2,80}?)(?:\.|,|\n|$|\s+(?:the\s+document|with|using|include))", source_prompt, re.I)
    title = (title_m.group(1).strip(" .,:;") if title_m else "") or (prior_artifacts[-1].get("filename", "").rsplit(".", 1)[0].replace("_", " ") if prior_artifacts and action in ("edit", "convert") else "Generated Document")

    filename = sanitize_filename(fn_m.group(1) if fn_m else title, fmt)

    # Page size, orientation, and target page count
    page_size = "letter" if re.search(r"\bletter\b", source_prompt, re.I) else "A4"
    orientation = "landscape" if re.search(r"\blandscape\b", source_prompt, re.I) else "portrait"
    target_pages: tuple[int, int] | None = None
    m_range = re.search(r"\b(\d{1,2})\s*[–\-to]+\s*(\d{1,2})\s+pages?\b", source_prompt, re.I)
    if m_range:
        a, b = int(m_range.group(1)), int(m_range.group(2))
        target_pages = (min(a, b), max(a, b))
    else:
        m_single = re.search(r"\b(\d{1,2})\s+pages?\b", source_prompt, re.I)
        if m_single:
            n = int(m_single.group(1))
            target_pages = (n, n)

    only_file = bool(only_m) or bool(re.search(r"\bonly\s+(?:generate\s+(?:the\s+)?requested\s+)?(?:pdf|docx|xlsx|pptx|file)\b|\bdo\s+not\s+provide\s+markdown\b", text, re.I))
    is_multi = fmt == "zip" or bool(re.search(r"\bmultiple\s+(?:files|documents)\b", text, re.I))

    return ArtifactIntent(
        action=action,
        format=fmt,
        filename=filename,
        title=title,
        page_size=page_size,
        orientation=orientation,
        target_pages=target_pages,
        only_file=only_file,
        is_multi_file=is_multi,
        parent_artifact_id=parent_id,
        source_prompt=source_prompt,
        doc_type=_detect_doc_type(source_prompt, title),
    )

"""Conservative checks for user-specific facts in professional drafts."""
import re

_PROFESSIONAL = re.compile(
    r"\b(?:e-?mail|cover letter|letter|r[eé]sum[eé]|cv|bio(?:graphy)?|report|proposal|"
    r"job application|professional message|linkedin|performance review|memo|recommendation)\b", re.I)
_NUMBER = re.compile(
    r"(?<!\w)(?:[$€£₹]\s*|(?:USD|INR|EUR|GBP|Rs\.?)\s*)?\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:\s*(?:%|percent\b|million\b|billion\b|lakh\b|crore\b|years?\b|months?\b|[km]\b))?(?!\w)", re.I)
_DATE = re.compile(
    r"\b(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*\d{4})?)\b", re.I)
_CLAIM = re.compile(
    r"\b(?:(?:(?:i|we)(?:['’]ve| have)?|my team|our team)\s+(?:successfully\s+)?"
    r"(?:achieved|increased|improved|decreased|reduced|generated|delivered|led|managed|grew|saved|earned|won|"
    r"graduated|worked|oversaw|spearheaded|implemented|boosted|hold|specialize|served|founded|completed)\b|"
    r"(?:my|our) (?:previous |prior |current )?(?:role|position|employer|experience) (?:at|with|as)\b|"
    r"(?:years? of (?:professional )?experience|bachelor['’]?s|master['’]?s|ph\.?d|mba|certified|proficient in|skilled in|expertise in|certification in|licensed as|promoted to|"
    r"degree (?:in|from)|worked (?:at|for)|graduated from|employed (?:at|by)|my tenure at|experience at|former employer)\b)", re.I)


def professional_draft(prompt, constraints):
    if constraints.get("only_code") or constraints.get("only_json") or constraints.get("deliverable") == "prompt":
        return False
    return bool(_PROFESSIONAL.search(prompt) and (constraints.get("deliverable") or re.search(
        r"\b(?:send|reply|compose|write|draft|make|create|prepare|revise|rewrite|improve|update|edit|need|respond)\b",
        prompt, re.I)))


class DraftGuard:
    """Check complete sentences before sending or checkpointing any part of a claim."""
    def __init__(self, evidence):
        self.evidence = " ".join(evidence.casefold().split())
        self.words = set(re.findall(r"[a-z]+",self.evidence))
        self.facts = {self.key(m[0]) for pattern in (_NUMBER, _DATE) for m in pattern.finditer(evidence)}
        self.pending = ""
        self.seen = set()

    @staticmethod
    def key(value):
        return re.sub(r"[\s,]", "", value.casefold()).replace("percent", "%")

    def clean(self, sentence):
        line = " ".join(sentence.casefold().split())
        if not line or line in ("```", "```writing", "~~~", "~~~writing"):
            return sentence
        if len(line) >= 48 and line in self.seen:
            return ""
        self.seen.add(line)
        if _CLAIM.search(sentence) and not re.search(r"\[(?:your |verified |insert |add )", sentence, re.I):
            terms = set(re.findall(r"[a-z]{4,}", line)) - {"have", "also", "successfully", "during", "which", "that", "with"}
            if not terms or any(word not in self.words for word in terms):
                return "[Add a verified achievement or qualification here.]"
        def replace(match):
            value = match[0]
            if self.key(value) in self.facts:
                return value
            if _DATE.fullmatch(value) or re.fullmatch(r"(?:19|20)\d\d", value):
                return "[date]"
            if re.match(r"[$€£₹]|USD|INR|EUR|GBP|Rs", value, re.I):
                return "[amount]"
            if value.isdigit() and match.start() == 0 and sentence[len(value):].startswith((". ", ") ")):
                return value
            return "[verified figure]"
        return _NUMBER.sub(replace, _DATE.sub(replace, sentence))

    def feed(self, delta, final=False):
        self.pending += delta
        result = []
        start = 0
        for boundary in re.finditer(r"\n|(?<=[.!?])[ \t]+", self.pending):
            text = self.pending[start:boundary.start()]
            if boundary[0] != "\n" and re.search(r"(?:\b(?:Mr|Mrs|Ms|Dr|Rs)|^\d+)\.$", text):
                continue
            result.append(self.clean(text) + boundary[0])
            start = boundary.end()
        self.pending = self.pending[start:]
        if final:
            result.append(self.clean(self.pending))
            self.pending = ""
        return "".join(result)

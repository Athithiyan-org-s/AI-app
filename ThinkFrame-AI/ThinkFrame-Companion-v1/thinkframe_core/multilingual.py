"""
Multilingual Intelligence for ThinkFrame AI.

Supports English, Tamil, Tanglish (mixed Tamil-English) with
lexical retrieval fallback for embedding limitations.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple
from .intent import Language


class Script(Enum):
    LATIN = "latin"
    TAMIL = "tamil"
    MIXED = "mixed"


@dataclass
class LanguageDetectionResult:
    primary_language: Language
    script: Script
    confidence: float
    mixed_ratio: float = 0.0  # Ratio of non-primary language
    detected_scripts: List[Script] = None


# Tamil Unicode ranges
TAMIL_UNICODE_RANGES = [
    (0x0B80, 0x0BFF),  # Tamil block
]

# Common Tamil words in Tanglish (transliterated)
TANGLISH_COMMON = {
    # Pronouns
    "naan", "naan", "nana", "nen", "neenga", "ninga", "avanga", "avaru",
    "enakku", "enaku", "unakku", "unaku", "avarkku", "avarku",
    # Verbs
    "irukku", "irukku", "illa", "illai", "aagum", "aaguma", "pannu", "panra",
    "solru", "solra", "paakru", "paakra", "theriyum", "theriyuma",
    "koduku", "kodukra", "vaanga", "vaanga", "po", "poi", "varu", "varra",
    # Question words
    "enna", "enna", "epdi", "eppadi", "engae", "enge", "eppo", "eppozhuthu",
    "yaaru", "yaru", "ethu", "edhu", "evvalavu", "evvalavu",
    # Common adjectives/adverbs
    "nalla", "nal", "mosam", "mosama", "romba", "romba", "konjam", "konjam",
    "sari", "seri", "tappu", "tappu", "mudichu", "mudichu",
    # Connectors
    "aanal", "ana", "adhu", "athu", "idhu", "ithu", "appadi", "apdi",
    "apram", "aprum", "munna", "munna", "pinna", "pinna",
    # Politeness
    "please", "thanks", "thank you", "sorry", "excuse me",
}

# Technical terms that should stay in English
TECHNICAL_TERMS = {
    # Programming
    "python", "javascript", "typescript", "java", "c++", "c#", "rust", "go",
    "html", "css", "sql", "nosql", "api", "rest", "graphql", "grpc",
    "docker", "kubernetes", "k8s", "aws", "azure", "gcp", "cloud",
    "git", "github", "gitlab", "ci/cd", "pipeline", "deploy", "build",
    "function", "class", "method", "variable", "constant", "array", "object",
    "loop", "condition", "recursion", "algorithm", "complexity", "big-o",
    "async", "await", "promise", "callback", "event", "listener",
    "database", "table", "query", "index", "transaction", "migration",
    "frontend", "backend", "fullstack", "ui", "ux", "component", "props",
    "state", "hooks", "context", "redux", "vue", "react", "angular", "svelte",
    # AI/ML
    "model", "training", "inference", "embedding", "vector", "token", "context",
    "attention", "transformer", "llm", "rag", "fine-tuning", "prompt", "completion",
    "temperature", "top-p", "top-k", "quantization", "gguf", "ggml", "safetensors",
    # Math/Science
    "equation", "derivative", "integral", "matrix", "vector", "tensor",
    "probability", "statistics", "regression", "classification", "clustering",
    # General tech
    "server", "client", "network", "protocol", "http", "https", "websocket",
    "ssl", "tls", "certificate", "encryption", "hash", "authentication",
    "authorization", "oauth", "jwt", "session", "cookie", "cache", "redis",
}

# Tamil technical terms that should be preserved
TAMIL_TECHNICAL = {
    "மென்பொருள்", "கompைலர்", "இண்டர்ப்ரிடர்", "அல்காரிதம்",
    "டேட்டாபேஸ்", "சர்வர்", "கிளைண்ட்", "நெட்வொர்க்",
}


class MultilingualProcessor:
    """
    Handles multilingual detection, processing, and response generation.
    """

    def __init__(self, config=None):
        self.config = config
        self._tamil_pattern = self._compile_tamil_pattern()
        self._tanglish_pattern = self._compile_tanglish_pattern()

    def _compile_tamil_pattern(self) -> re.Pattern:
        """Compile regex for Tamil script detection."""
        ranges = "|".join(f"\\u{start:04X}-\\u{end:04X}" for start, end in TAMIL_UNICODE_RANGES)
        return re.compile(f"[{ranges}]")

    def _compile_tanglish_pattern(self) -> re.Pattern:
        """Compile regex for Tanglish detection."""
        # Common Tanglish patterns
        words = "|".join(re.escape(w) for w in sorted(TANGLISH_COMMON, key=len, reverse=True))
        return re.compile(rf"\b({words})\b", re.IGNORECASE)

    def detect_language(self, text: str) -> LanguageDetectionResult:
        """
        Detect the primary language and script of the text.
        """
        if not text.strip():
            return LanguageDetectionResult(
                primary_language=Language.ENGLISH,
                script=Script.LATIN,
                confidence=1.0,
            )

        # Check for Tamil script
        tamil_chars = len(self._tamil_pattern.findall(text))
        total_chars = len([c for c in text if c.isalpha()])

        # Check for Tanglish words
        tanglish_matches = len(self._tanglish_pattern.findall(text.lower()))
        total_words = len(text.split())

        # Determine script
        tamil_ratio = tamil_chars / max(total_chars, 1)
        tanglish_ratio = tanglish_matches / max(total_words, 1)

        detected_scripts = []
        if tamil_ratio > 0.1:
            detected_scripts.append(Script.TAMIL)
        if tanglish_ratio > 0.1:
            detected_scripts.append(Script.MIXED)
        if not detected_scripts or (tamil_ratio < 0.1 and tanglish_ratio < 0.1):
            detected_scripts.append(Script.LATIN)

        # Determine primary language
        if tamil_ratio > 0.5:
            # Predominantly Tamil script
            primary = Language.TAMIL
            script = Script.TAMIL
            confidence = min(tamil_ratio * 1.5, 1.0)
            mixed_ratio = tanglish_ratio
        elif tanglish_ratio > 0.3 or (tanglish_ratio > 0.1 and tamil_ratio > 0.05):
            # Mixed Tanglish
            primary = Language.TANGLISH
            script = Script.MIXED
            confidence = min((tanglish_ratio + tamil_ratio) * 1.2, 1.0)
            mixed_ratio = 0.5
        elif tamil_ratio > 0.1:
            # Some Tamil mixed with English
            primary = Language.MIXED
            script = Script.MIXED
            confidence = 0.7
            mixed_ratio = tamil_ratio
        else:
            # English
            primary = Language.ENGLISH
            script = Script.LATIN
            confidence = 0.9
            mixed_ratio = 0.0

        return LanguageDetectionResult(
            primary_language=primary,
            script=script,
            confidence=confidence,
            mixed_ratio=mixed_ratio,
            detected_scripts=detected_scripts,
        )

    def should_preserve_english(self, term: str) -> bool:
        """Check if a technical term should remain in English."""
        term_lower = term.lower()
        return term_lower in TECHNICAL_TERMS

    def extract_technical_terms(self, text: str) -> Set[str]:
        """Extract technical terms that should not be translated."""
        terms = set()

        # Find known technical terms
        for term in TECHNICAL_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
                terms.add(term)

        # Find Tamil technical terms
        for term in TAMIL_TECHNICAL:
            if term in text:
                terms.add(term)

        # Find camelCase/PascalCase terms
        camel_terms = re.findall(r"\b[a-z]+(?:[A-Z][a-z]+)+\b", text)
        terms.update(camel_terms)

        # Find version-like terms
        version_terms = re.findall(r"\bv?\d+\.\d+(?:\.\d+)?\b", text)
        terms.update(version_terms)

        return terms

    def format_response_for_language(
        self,
        response: str,
        target_language: Language,
        preserve_technical: bool = True,
    ) -> str:
        """
        Format response for target language.
        Note: Actual translation would use a translation model.
        This provides formatting guidance.
        """
        if target_language == Language.ENGLISH:
            return response

        if target_language == Language.TAMIL:
            # Would use translation model
            # For now, add marker for translation
            return f"[TA] {response}"

        if target_language == Language.TANGLISH:
            # Mix English technical terms with Tamil structure
            return self._convert_to_tanglish(response, preserve_technical)

        if target_language == Language.MIXED:
            return response  # Already mixed

        return response

    def _convert_to_tanglish(self, text: str, preserve_technical: bool) -> str:
        """Convert English response to Tanglish style."""
        # This is a simplified version - real implementation would use translation
        # For now, just mark technical terms for preservation
        if preserve_technical:
            terms = self.extract_technical_terms(text)
            for term in terms:
                # Mark for preservation
                text = text.replace(term, f"{{{term}}}")

        # Add Tanglish markers for common patterns
        replacements = {
            r"\bHere is\b": "இதோ",
            r"\bThis is\b": "இது",
            r"\bYou can\b": "நீங்கள்",
            r"\bI will\b": "நான்",
            r"\bPlease\b": "தயவுசெய்து",
            r"\bThank you\b": "நன்றி",
        }

        for pattern, replacement in replacements.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        return text

    def normalize_query_for_search(self, query: str, detected: LanguageDetectionResult) -> str:
        """Normalize multilingual query for search (convert to English terms)."""
        if detected.primary_language == Language.ENGLISH:
            return query

        # For Tamil/Tanglish, we'd ideally translate to English for search
        # This is a placeholder - real implementation would use translation
        normalized = query

        # Common Tanglish to English mappings for search
        tanglish_to_english = {
            "epdi": "how to",
            "eppadi": "how to",
            "enna": "what",
            "enaku": "for me",
            "enakku": "for me",
            "solru": "tell",
            "solra": "tell",
            "theriyuma": "do you know",
            "pannu": "do",
            "panra": "doing",
            "fix pannu": "fix",
            "solve pannu": "solve",
            "explain pannu": "explain",
            "simple ah": "simply",
            "simple-a": "simply",
        }

        for tanglish, english in tanglish_to_english.items():
            normalized = re.sub(rf"\b{re.escape(tanglish)}\b", english, normalized, flags=re.IGNORECASE)

        return normalized

    def get_language_instructions(self, language: Language) -> str:
        """Get system prompt instructions for a specific language."""
        instructions = {
            Language.ENGLISH: "",
            Language.TAMIL: """
தமிழ் மொழியில் பதிலளிக்கவும் (Respond in Tamil).
தகவல்களை தெளிவாகவும், சரியாகவும் வழங்கவும்.
தொழில்நுட்ப உரிமைப் பெயர்கள் (technical terms) ஆங்கிலத்தில் இருந்தால் வைக்கவும்.
""",
            Language.TANGLISH: """
Tanglish-ல் (Tamil-English mix) பதிலளிக்கவும்.
Technical terms anglais-ல் தான் வைக்கவும்.
User-friendly ஆக response கொடுங்கள்.
""",
            Language.MIXED: """
Respond in a natural mix of Tamil and English based on the user's language.
Preserve technical terms in English.
Adapt to the user's preferred script.
""",
        }
        return instructions.get(language, "")

    def detect_code_switching(self, text: str) -> List[Tuple[int, int, Language]]:
        """
        Detect code-switching points in text.
        Returns list of (start, end, language) spans.
        """
        spans = []
        words = text.split()
        current_lang = Language.ENGLISH
        start_idx = 0

        for i, word in enumerate(words):
            # Simple per-word detection
            if self._tamil_pattern.search(word):
                word_lang = Language.TAMIL
            elif self._tanglish_pattern.search(word.lower()):
                word_lang = Language.TANGLISH
            else:
                word_lang = Language.ENGLISH

            if word_lang != current_lang:
                if i > 0:
                    spans.append((start_idx, i, current_lang))
                current_lang = word_lang
                start_idx = i

        # Add final span
        if words:
            spans.append((start_idx, len(words), current_lang))

        return spans


class LexicalRetrievalFallback:
    """
    Lexical (keyword-based) retrieval fallback when embeddings
    perform poorly for multilingual content.
    """

    def __init__(self):
        self.index: Dict[str, List[Tuple[str, float]]] = {}  # term -> [(doc_id, score)]

    def add_document(self, doc_id: str, text: str, language: Language = None) -> None:
        """Add document to lexical index."""
        # Extract terms for multiple languages
        terms = self._extract_multilingual_terms(text)

        for term in terms:
            if term not in self.index:
                self.index[term] = []
            # Simple TF scoring
            tf = text.lower().count(term.lower()) / max(len(text.split()), 1)
            self.index[term].append((doc_id, tf))

    def _extract_multilingual_terms(self, text: str) -> Set[str]:
        """Extract search terms handling multiple scripts."""
        terms = set()

        # Latin script terms
        latin_terms = re.findall(r'\b[a-zA-Z][a-zA-Z0-9\-]+\b', text.lower())
        terms.update(latin_terms)

        # Tamil script terms (split by whitespace/punctuation)
        tamil_terms = re.findall(r'[\u0B80-\u0BFF]+', text)
        terms.update(tamil_terms)

        # Tanglish terms
        tanglish_terms = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        terms.update([t for t in tanglish_terms if t in TANGLISH_COMMON])

        # Technical terms (preserve)
        tech_terms = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)*\b', text)
        terms.update([t.lower() for t in tech_terms])

        return terms

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search using lexical index."""
        query_terms = self._extract_multilingual_terms(query)
        scores: Dict[str, float] = {}

        for term in query_terms:
            if term in self.index:
                for doc_id, score in self.index[term]:
                    scores[doc_id] = scores.get(doc_id, 0) + score

        # Sort by score
        results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def clear(self) -> None:
        """Clear the index."""
        self.index.clear()
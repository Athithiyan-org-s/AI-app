"""
Advanced Intent Understanding Layer for ThinkFrame AI.

Identifies primary/secondary intentions, expected deliverables, required formats,
technical difficulty, conversation references, constraints, and required tools.
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from pathlib import Path


class IntentCategory(Enum):
    GENERAL_CONVERSATION = "general_conversation"
    TECHNICAL_EXPLANATION = "technical_explanation"
    SOFTWARE_DEVELOPMENT = "software_development"
    CODE_GENERATION = "code_generation"
    DEBUGGING = "debugging"
    MATHEMATICS = "mathematics"
    LOGICAL_REASONING = "logical_reasoning"
    RESEARCH = "research"
    PROMPT_GENERATION = "prompt_generation"
    EDUCATION = "education"
    CREATIVE_WRITING = "creative_writing"
    TRANSLATION = "translation"
    BUSINESS_ANALYSIS = "business_analysis"
    DOCUMENT_UNDERSTANDING = "document_understanding"
    IMAGE_UNDERSTANDING = "image_understanding"
    IMAGE_GENERATION = "image_generation"
    PERSONAL_ASSISTANCE = "personal_assistance"


class OutputFormat(Enum):
    PLAIN_TEXT = "plain_text"
    MARKDOWN = "markdown"
    CODE = "code"
    JSON = "json"
    TABLE = "table"
    STEPS = "steps"
    CHECKLIST = "checklist"
    FORMULA = "formula"
    DIAGRAM = "diagram"


class DifficultyLevel(Enum):
    TRIVIAL = "trivial"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    EXPERT = "expert"


class Language(Enum):
    ENGLISH = "en"
    TAMIL = "ta"
    TANGLISH = "tanglish"
    MIXED = "mixed"


@dataclass
class Intent:
    category: IntentCategory
    confidence: float
    description: str


@dataclass
class IntentAnalysis:
    primary_intent: Intent
    secondary_intents: List[Intent] = field(default_factory=list)
    expected_deliverable: str = ""
    required_output_format: OutputFormat = OutputFormat.PLAIN_TEXT
    required_language: Language = Language.ENGLISH
    technical_difficulty: DifficultyLevel = DifficultyLevel.SIMPLE
    conversation_references: List[str] = field(default_factory=list)
    explicit_constraints: List[str] = field(default_factory=list)
    implied_requirements: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    knowledge_freshness_required: bool = False
    missing_essential_info: List[str] = field(default_factory=list)
    is_multilingual: bool = False
    is_follow_up: bool = False
    reference_resolved: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class IntentAnalyzer:
    """
    Analyzes user requests to understand intent, context, and requirements.
    Supports multiple intentions in a single message and resolves references.
    """

    # Intent patterns for classification
    INTENT_PATTERNS = {
        IntentCategory.CODE_GENERATION: [
            r"\b(write|create|generate|implement|build|code|develop|program)\b.*\b(code|function|class|script|api|component)\b",
            r"\b(how to|how do i|show me|example of)\b.*\b(code|implement|write)\b",
            r"^\s*(def |class |import |from |async def |function |const |let |var )",
            r"\b(write|create|generate|implement)\b.*\b(python|javascript|typescript|java|c\+\+|c#|go|rust|swift|kotlin)\b.*\b(function|class|script)\b",
            r"\b(epdi|enna|enaku|ithu|indha)\b.*\b(python|javascript|typescript|java|c\+\+|function|class|script|code)\b",
            r"\b(how to|meyya|method)\b.*\b(code|function|program|script)\b",
        ],
        IntentCategory.DEBUGGING: [
            r"\b(debug|fix|error|bug|issue|problem|crash|exception|traceback|failing)\b",
            r"\b(why.*not work|doesn't work|not working|broken|fails?)\b",
            r"\b(stack trace|error message|log)\b",
        ],
        IntentCategory.SOFTWARE_DEVELOPMENT: [
            r"\b(architecture|design pattern|refactor|optimize|review|best practice|structure)\b",
            r"\b(git|docker|ci/cd|deploy|test|testing|tdd)\b",
            r"\b(rest|graphql|api design|database|schema|migration)\b",
        ],
        IntentCategory.TECHNICAL_EXPLANATION: [
            r"\b(explain|describe|how does|what is|define|clarify)\b",
            r"\b(concept|principle|mechanism|workflow|process)\b",
            r"^\s*(what|how|why)\b",
        ],
        IntentCategory.MATHEMATICS: [
            r"\b(calculate|compute|solve|equation|formula|derivative|integral|probability|statistics)\b",
            r"\b(\d+\s*[\+\-\*/\^]\s*\d+|sqrt|log|sin|cos|tan)\b",
            r"\b(percent|ratio|compound interest|simple interest|profit|loss)\b",
        ],
        IntentCategory.LOGICAL_REASONING: [
            r"\b(prove|derive|reason|logic|deduce|infer|conclude|argument)\b",
            r"\b(if.*then|therefore|implies|equivalent|contradiction)\b",
            r"\b(step.by.step|multi.step|analyze|evaluate)\b",
        ],
        IntentCategory.RESEARCH: [
            r"\b(research|investigate|find|search|lookup|compare|survey|study)\b",
            r"\b(latest|current|recent|state.of.the.art|cutting.edge)\b",
            r"\b(paper|article|documentation|specification|standard)\b",
        ],
        IntentCategory.PROMPT_GENERATION: [
            r"\b(prompt|prompting|system prompt|instructions for|generate prompt)\b",
            r"\b(optimize.*prompt|improve.*prompt|better prompt)\b",
        ],
        IntentCategory.EDUCATION: [
            r"\b(teach|learn|tutorial|lesson|exercise|practice|study guide)\b",
            r"\b(explain simply|eli5|beginner|introductory)\b",
        ],
        IntentCategory.CREATIVE_WRITING: [
            r"\b(write|compose|create|story|poem|article|blog|email|letter)\b",
            r"\b(creative|imaginative|fictional|narrative)\b",
        ],
        IntentCategory.TRANSLATION: [
            r"\b(translate|translation|in tamil|in english|tanglish)\b",
            r"\b(meaning of|what does.*mean)\b",
        ],
        IntentCategory.BUSINESS_ANALYSIS: [
            r"\b(business|market|strategy|roi|kpi|revenue|profit|analysis|report)\b",
            r"\b(swot|competitor|customer|stakeholder|requirement)\b",
        ],
        IntentCategory.DOCUMENT_UNDERSTANDING: [
            r"\b(summarize|extract|analyze|read|parse|document|pdf|file)\b",
            r"\b(key points|main ideas|tl;dr|summary)\b",
        ],
        IntentCategory.IMAGE_UNDERSTANDING: [
            r"\b(image|picture|photo|screenshot|diagram|chart|visual)\b",
            r"\b(look at|see|analyze|describe|what.*in.*image)\b",
        ],
        IntentCategory.IMAGE_GENERATION: [
            r"\b(generate|create|make|draw|render)\b.*\b(image|picture|art|illustration)\b",
            r"\b(stable diffusion|midjourney|dall.e|ai art)\b",
        ],
        IntentCategory.PERSONAL_ASSISTANCE: [
            r"\b(remind|schedule|plan|organize|todo|task|calendar)\b",
            r"\b(my|i need|i want|help me|assist)\b",
        ],
    }

    # Output format indicators
    FORMAT_INDICATORS = {
        OutputFormat.CODE: [r"\b(code|program|script|function|class|implementation)\b", r"```"],
        OutputFormat.JSON: [r"\b(json|structured data|api response)\b"],
        OutputFormat.TABLE: [r"\b(table|comparison|vs|versus|matrix)\b"],
        OutputFormat.STEPS: [r"\b(steps|procedure|how to|walkthrough|guide)\b"],
        OutputFormat.CHECKLIST: [r"\b(checklist|todo|tasks|items to)\b"],
        OutputFormat.FORMULA: [r"\b(formula|equation|mathematical|latex)\b"],
        OutputFormat.MARKDOWN: [r"\b(markdown|md|formatted|heading|bullet)\b"],
    }

    # Language detection patterns
    TAMIL_PATTERNS = [
        r"[\u0B80-\u0BFF]",  # Tamil Unicode range
        r"\b(epdi|enna|enaku|ithu|indha|adhu|anga|inge|naan|neenga|ungala)\b",
        r"\b(pannu|panrathu|sol|solla|theriyuma|theriyadhu)\b",
    ]

    TANGLISH_PATTERNS = [
        r"\b(epdi|enna|enaku|ithu|indha|adhu|anga|inge|naan|neenga)\b.*\b(fix|solve|explain|give|make|create)\b",
        r"\b(fix|solve|explain|give|make|create)\b.*\b(pannu|panrathu|sol|solla)\b",
        r"\b(simple|simple ah|easy)\b.*\b(explain|pannu)\b",
    ]

    def __init__(self, config=None):
        self.config = config
        self._compiled_patterns = self._compile_patterns()

    def _compile_patterns(self) -> Dict[IntentCategory, List[re.Pattern]]:
        compiled = {}
        for category, patterns in self.INTENT_PATTERNS.items():
            compiled[category] = [re.compile(p, re.IGNORECASE) for p in patterns]
        return compiled

    def analyze(
        self,
        message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        available_tools: Optional[List[str]] = None,
    ) -> IntentAnalysis:
        """
        Perform comprehensive intent analysis on a user message.
        """
        message = message.strip()
        if not message:
            return IntentAnalysis(
                primary_intent=Intent(IntentCategory.GENERAL_CONVERSATION, 1.0, "Empty message"),
                missing_essential_info=["message content"],
            )

        # Detect language
        language = self._detect_language(message)

        # Classify intents
        intent_scores = self._classify_intents(message)

        # Determine primary and secondary intents
        sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)
        primary_category, primary_score = sorted_intents[0] if sorted_intents else (IntentCategory.GENERAL_CONVERSATION, 0.5)

        primary_intent = Intent(primary_category, primary_score, self._get_intent_description(primary_category))

        secondary_intents = [
            Intent(cat, score, self._get_intent_description(cat))
            for cat, score in sorted_intents[1:4]
            if score > 0.3
        ]

        # Detect output format
        output_format = self._detect_output_format(message)

        # Assess technical difficulty
        difficulty = self._assess_difficulty(message, primary_category)

        # Extract conversation references
        references = self._extract_references(message, conversation_history)

        # Extract constraints
        constraints = self._extract_constraints(message)

        # Infer implied requirements
        implied = self._infer_implied_requirements(message, primary_category, conversation_history)

        # Determine required tools
        tools = self._determine_required_tools(message, primary_category, available_tools)

        # Check knowledge freshness requirement
        freshness = self._requires_fresh_knowledge(message, primary_category)

        # Identify missing essential information
        missing = self._identify_missing_info(message, primary_category, constraints)

        # Check if follow-up
        is_follow_up = self._is_follow_up(message, conversation_history)

        # Check if multilingual
        is_multilingual = language in (Language.TAMIL, Language.TANGLISH, Language.MIXED)

        return IntentAnalysis(
            primary_intent=primary_intent,
            secondary_intents=secondary_intents,
            expected_deliverable=self._infer_deliverable(message, primary_category),
            required_output_format=output_format,
            required_language=language,
            technical_difficulty=difficulty,
            conversation_references=references,
            explicit_constraints=constraints,
            implied_requirements=implied,
            required_tools=tools,
            knowledge_freshness_required=freshness,
            missing_essential_info=missing,
            is_multilingual=is_multilingual,
            is_follow_up=is_follow_up,
        )

    def _detect_language(self, message: str) -> Language:
        """Detect the language of the message."""
        # First check for actual Tamil Unicode characters
        has_tamil_unicode = any(0x0B80 <= ord(c) <= 0x0BFF for c in message)
        
        # Only check Tamil patterns if there's Tamil Unicode present
        has_tamil = has_tamil_unicode
        if has_tamil_unicode:
            has_tamil = has_tamil or any(re.search(p, message) for p in self.TAMIL_PATTERNS)
        
        has_tanglish = any(re.search(p, message, re.IGNORECASE) for p in self.TANGLISH_PATTERNS)

        if has_tamil and has_tanglish:
            return Language.MIXED
        elif has_tamil:
            return Language.TAMIL
        elif has_tanglish:
            return Language.TANGLISH
        else:
            return Language.ENGLISH

    def _classify_intents(self, message: str) -> Dict[IntentCategory, float]:
        """Classify the message into intent categories with confidence scores."""
        scores = {}

        for category, patterns in self._compiled_patterns.items():
            max_score = 0.0
            for pattern in patterns:
                matches = len(pattern.findall(message))
                if matches > 0:
                    # Score based on number of matches and pattern specificity
                    score = min(0.3 + matches * 0.15, 1.0)
                    max_score = max(max_score, score)

            # Boost score for exact keyword matches at start
            if category in (IntentCategory.CODE_GENERATION, IntentCategory.DEBUGGING):
                if re.match(r"^\s*(write|create|generate|implement|debug|fix)\b", message, re.I):
                    max_score = max(max_score, 0.8)

            if max_score > 0:
                scores[category] = max_score

        # Default to general conversation if no specific intent detected
        if not scores:
            scores[IntentCategory.GENERAL_CONVERSATION] = 0.6

        return scores

    def _get_intent_description(self, category: IntentCategory) -> str:
        descriptions = {
            IntentCategory.GENERAL_CONVERSATION: "General conversation or greeting",
            IntentCategory.TECHNICAL_EXPLANATION: "Technical concept explanation",
            IntentCategory.SOFTWARE_DEVELOPMENT: "Software development guidance",
            IntentCategory.CODE_GENERATION: "Code generation request",
            IntentCategory.DEBUGGING: "Debugging assistance",
            IntentCategory.MATHEMATICS: "Mathematical computation or explanation",
            IntentCategory.LOGICAL_REASONING: "Logical reasoning or proof",
            IntentCategory.RESEARCH: "Research or information gathering",
            IntentCategory.PROMPT_GENERATION: "Prompt engineering",
            IntentCategory.EDUCATION: "Educational content or tutoring",
            IntentCategory.CREATIVE_WRITING: "Creative writing task",
            IntentCategory.TRANSLATION: "Translation or language assistance",
            IntentCategory.BUSINESS_ANALYSIS: "Business analysis or strategy",
            IntentCategory.DOCUMENT_UNDERSTANDING: "Document analysis or summarization",
            IntentCategory.IMAGE_UNDERSTANDING: "Image analysis or understanding",
            IntentCategory.IMAGE_GENERATION: "Image generation request",
            IntentCategory.PERSONAL_ASSISTANCE: "Personal assistance or task management",
        }
        return descriptions.get(category, "Unknown intent")

    def _detect_output_format(self, message: str) -> OutputFormat:
        """Detect the required output format from the message."""
        scores = {}
        for fmt, patterns in self.FORMAT_INDICATORS.items():
            for pattern in patterns:
                if re.search(pattern, message, re.IGNORECASE):
                    scores[fmt] = scores.get(fmt, 0) + 1

        if scores:
            return max(scores.items(), key=lambda x: x[1])[0]
        return OutputFormat.PLAIN_TEXT

    def _assess_difficulty(self, message: str, category: IntentCategory) -> DifficultyLevel:
        """Assess the technical difficulty of the request."""
        # Complexity indicators
        complex_indicators = [
            r"\b(complex|advanced|sophisticated|enterprise|production|scalable|distributed)\b",
            r"\b(architecture|design pattern|microservice|kubernetes|docker)\b",
            r"\b(optimize|performance|concurrency|parallel|async)\b",
            r"\b(security|authentication|authorization|encryption|cryptography)\b",
        ]

        moderate_indicators = [
            r"\b(function|class|api|database|sql|rest|graphql)\b",
            r"\b(algorithm|data structure|recursion|dynamic programming)\b",
            r"\b(debug|refactor|test|deploy|ci/cd)\b",
        ]

        simple_indicators = [
            r"\b(simple|basic|easy|beginner|hello world|example)\b",
            r"\b(what is|define|explain simply)\b",
        ]

        message_lower = message.lower()

        if any(re.search(p, message_lower) for p in complex_indicators):
            return DifficultyLevel.COMPLEX
        elif any(re.search(p, message_lower) for p in moderate_indicators):
            return DifficultyLevel.MODERATE
        elif any(re.search(p, message_lower) for p in simple_indicators):
            return DifficultyLevel.SIMPLE

        # Category-based defaults
        category_defaults = {
            IntentCategory.CODE_GENERATION: DifficultyLevel.MODERATE,
            IntentCategory.SOFTWARE_DEVELOPMENT: DifficultyLevel.COMPLEX,
            IntentCategory.DEBUGGING: DifficultyLevel.MODERATE,
            IntentCategory.MATHEMATICS: DifficultyLevel.MODERATE,
            IntentCategory.LOGICAL_REASONING: DifficultyLevel.COMPLEX,
            IntentCategory.RESEARCH: DifficultyLevel.MODERATE,
        }

        return category_defaults.get(category, DifficultyLevel.SIMPLE)

    def _extract_references(
        self,
        message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[str]:
        """Extract references to previous conversation context."""
        references = []

        # Explicit reference patterns
        ref_patterns = [
            r"\b(this|that|it|them|those|above|below|previous|earlier|before)\b",
            r"\b(same|similar|like|as before|as above)\b",
            r"\b(continue|resume|pick up|carry on)\b",
            r"\b(refer|reference|mentioned|said|discussed)\b",
        ]

        for pattern in ref_patterns:
            if re.search(pattern, message, re.IGNORECASE):
                references.append("conversation_context")
                break

        # Code/file references
        if re.search(r"\b(this code|that code|the code|my code|the file|this file)\b", message, re.I):
            references.append("code_context")

        # Project references
        if re.search(r"\b(this project|that project|the project|my project)\b", message, re.I):
            references.append("project_context")

        return references

    def _extract_constraints(self, message: str) -> List[str]:
        """Extract explicit constraints from the message."""
        constraints = []

        constraint_patterns = {
            "length": r"\b(short|brief|concise|long|detailed|comprehensive|in \d+ (words|sentences|paragraphs|lines))\b",
            "format": r"\b(in (json|markdown|table|code|yaml|xml|csv|plain text))\b",
            "language": r"\b(in (tamil|english|tanglish|hindi|spanish|french))\b",
            "style": r"\b(formal|informal|technical|simple|eli5|academic|professional)\b",
            "no_external": r"\b(without (search|internet|web|external|api)|offline|local only)\b",
            "time": r"\b(quickly|fast|urgent|asap|now)\b",
            "examples": r"\b(with examples|show examples|example code|sample)\b",
            "no_code": r"\b(without code|no code|text only|explain only)\b",
        }

        for constraint_type, pattern in constraint_patterns.items():
            if re.search(pattern, message, re.IGNORECASE):
                constraints.append(constraint_type)

        return constraints

    def _infer_implied_requirements(
        self,
        message: str,
        category: IntentCategory,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[str]:
        """Infer implied requirements based on intent and context."""
        implied = []

        # Category-specific implications
        if category == IntentCategory.CODE_GENERATION:
            implied.extend(["runnable_code", "error_handling", "documentation"])
        elif category == IntentCategory.DEBUGGING:
            implied.extend(["root_cause_analysis", "fix_suggestion", "prevention_tips"])
        elif category == IntentCategory.MATHEMATICS:
            implied.extend(["step_by_step_solution", "verification"])
        elif category == IntentCategory.RESEARCH:
            implied.extend(["citations", "source_links", "recency_check"])
        elif category == IntentCategory.TECHNICAL_EXPLANATION:
            implied.extend(["clear_structure", "analogies_if_helpful"])

        # Context-based implications
        if conversation_history:
            last_messages = conversation_history[-3:] if len(conversation_history) >= 3 else conversation_history
            for msg in last_messages:
                content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
                if "error" in content.lower() or "bug" in content.lower():
                    implied.append("consider_previous_error_context")
                    break

        return implied

    def _determine_required_tools(
        self,
        message: str,
        category: IntentCategory,
        available_tools: Optional[List[str]] = None,
    ) -> List[str]:
        """Determine which tools are needed for this request."""
        tools = []

        # Always-available tools
        default_tools = ["llm_inference"]

        # Category-specific tools
        category_tools = {
            IntentCategory.CODE_GENERATION: ["code_execution", "syntax_check"],
            IntentCategory.DEBUGGING: ["code_execution", "log_analysis"],
            IntentCategory.MATHEMATICS: ["calculator", "symbolic_math"],
            IntentCategory.RESEARCH: ["web_search", "document_retrieval"],
            IntentCategory.DOCUMENT_UNDERSTANDING: ["document_parser", "pdf_reader"],
            IntentCategory.IMAGE_UNDERSTANDING: ["vision_model"],
            IntentCategory.IMAGE_GENERATION: ["stable_diffusion"],
            IntentCategory.TRANSLATION: ["translation_model"],
        }

        tools.extend(category_tools.get(category, []))

        # Explicit tool mentions
        if re.search(r"\b(search|web|google|internet|look up)\b", message, re.I):
            tools.append("web_search")

        if re.search(r"\b(calculate|compute|math)\b", message, re.I):
            tools.append("calculator")

        # Filter by available tools
        if available_tools:
            tools = [t for t in tools if t in available_tools]

        return list(set(tools + default_tools))

    def _requires_fresh_knowledge(self, message: str, category: IntentCategory) -> bool:
        """Check if the request requires up-to-date information."""
        freshness_patterns = [
            r"\b(latest|current|today|now|recent|new|updated|this (week|month|year))\b",
            r"\b(version|release|update|patch|changelog)\b",
            r"\b(price|stock|weather|news|event)\b",
            r"\b(202[4-9]|20[3-9]\d)\b",  # Year references
        ]

        if any(re.search(p, message, re.IGNORECASE) for p in freshness_patterns):
            return True

        # Category-based defaults
        return category in (IntentCategory.RESEARCH, IntentCategory.TECHNICAL_EXPLANATION)

    def _identify_missing_info(
        self,
        message: str,
        category: IntentCategory,
        constraints: List[str],
    ) -> List[str]:
        """Identify essential information that's missing from the request."""
        missing = []

        # Category-specific required information
        category_requirements = {
            IntentCategory.CODE_GENERATION: ["programming_language", "requirements"],
            IntentCategory.DEBUGGING: ["error_message", "code_context", "environment"],
            IntentCategory.IMAGE_GENERATION: ["prompt_details", "style_preferences"],
            IntentCategory.TRANSLATION: ["source_text", "target_language"],
            IntentCategory.RESEARCH: ["specific_topic", "scope"],
        }

        for req in category_requirements.get(category, []):
            # Check if requirement is mentioned
            req_patterns = {
                "programming_language": r"\b(python|javascript|typescript|java|c\+\+|c#|go|rust|sql)\b",
                "requirements": r"\b(that|which|should|must|need to|require)\b",
                "error_message": r"\b(error|exception|traceback|failed|crash)\b",
                "code_context": r"\b(code|function|class|script|file)\b",
                "environment": r"\b(os|windows|linux|docker|version|library)\b",
                "prompt_details": r"\b(style|theme|mood|color|composition|subject)\b",
                "source_text": r"['\"](.*?)['\"]",
                "target_language": r"\b(to|in|into)\s+(tamil|english|hindi|spanish|french)\b",
                "specific_topic": r"\b(about|on|regarding|concerning)\b",
                "scope": r"\b(deep|comprehensive|overview|summary|detailed)\b",
            }

            if req in req_patterns:
                if not re.search(req_patterns[req], message, re.IGNORECASE):
                    missing.append(req)

        return missing

    def _is_follow_up(
        self,
        message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> bool:
        """Check if this is a follow-up to a previous request."""
        if not conversation_history:
            return False

        follow_up_indicators = [
            r"^(continue|more|also|additionally|furthermore)\b",
            r"\b(also|additionally|furthermore|moreover|besides)\b",
            r"\b(what about|how about|and)\b",
            r"^\s*(yes|no|ok|sure|please)\b",
        ]

        return any(re.search(p, message, re.IGNORECASE) for p in follow_up_indicators)

    def _infer_deliverable(self, message: str, category: IntentCategory) -> str:
        """Infer the expected deliverable from the message and category."""
        deliverables = {
            IntentCategory.CODE_GENERATION: "Complete, runnable code implementation",
            IntentCategory.DEBUGGING: "Root cause analysis and fix",
            IntentCategory.TECHNICAL_EXPLANATION: "Clear technical explanation",
            IntentCategory.MATHEMATICS: "Step-by-step solution with answer",
            IntentCategory.LOGICAL_REASONING: "Structured logical argument",
            IntentCategory.RESEARCH: "Research summary with sources",
            IntentCategory.CREATIVE_WRITING: "Creative written piece",
            IntentCategory.TRANSLATION: "Accurate translation",
            IntentCategory.SOFTWARE_DEVELOPMENT: "Architecture/design guidance",
            IntentCategory.DOCUMENT_UNDERSTANDING: "Document summary/analysis",
            IntentCategory.IMAGE_UNDERSTANDING: "Image description/analysis",
            IntentCategory.IMAGE_GENERATION: "Generated image",
            IntentCategory.PROMPT_GENERATION: "Optimized prompt",
            IntentCategory.EDUCATION: "Educational explanation",
            IntentCategory.BUSINESS_ANALYSIS: "Analysis report",
            IntentCategory.PERSONAL_ASSISTANCE: "Actionable assistance",
            IntentCategory.GENERAL_CONVERSATION: "Helpful response",
        }
        return deliverables.get(category, "Appropriate response")

    def resolve_references(
        self,
        analysis: IntentAnalysis,
        conversation_history: List[Dict[str, str]],
        project_context: Optional[Dict[str, Any]] = None,
    ) -> IntentAnalysis:
        """Resolve ambiguous references using conversation and project context."""
        if analysis.reference_resolved:
            return analysis

        resolved_references = []

        for ref in analysis.conversation_references:
            if ref == "conversation_context" and conversation_history:
                # Get the most recent relevant context
                last_user_msg = None
                last_assistant_msg = None
                for msg in reversed(conversation_history):
                    if msg.get("role") == "user" and not last_user_msg:
                        last_user_msg = msg.get("content", "")
                    elif msg.get("role") == "assistant" and not last_assistant_msg:
                        last_assistant_msg = msg.get("content", "")
                    if last_user_msg and last_assistant_msg:
                        break

                if last_user_msg:
                    resolved_references.append(f"Previous question: {last_user_msg[:200]}")
                if last_assistant_msg:
                    resolved_references.append(f"Previous answer: {last_assistant_msg[:200]}")

            elif ref == "code_context" and conversation_history:
                # Find code in recent messages
                for msg in reversed(conversation_history[-5:]):
                    content = msg.get("content", "")
                    if "```" in content or re.search(r"(def |class |function |import )", content):
                        resolved_references.append(f"Code context: {content[:500]}")
                        break

            elif ref == "project_context" and project_context:
                resolved_references.append(f"Project: {project_context}")

        analysis.conversation_references = resolved_references
        analysis.reference_resolved = True

        return analysis
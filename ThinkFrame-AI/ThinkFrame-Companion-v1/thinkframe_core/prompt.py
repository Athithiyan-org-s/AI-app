"""
Dynamic System Prompt Engine for ThinkFrame AI.

Replaces oversized static instructions with a modular architecture.
Injects only relevant instruction modules based on the current request.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set
from .intent import IntentCategory, IntentAnalysis, OutputFormat, DifficultyLevel, Language


class PromptModule(Enum):
    """Available instruction modules."""
    CORE = "core"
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
    MULTILINGUAL = "multilingual"
    OUTPUT_FORMATTING = "output_formatting"
    VERIFICATION = "verification"
    REASONING = "reasoning"


# Core system instructions (always included)
CORE_INSTRUCTIONS = """You are ThinkFrame AI, an intelligent, accurate and helpful general-purpose AI assistant.

Understand what the user is trying to accomplish and provide the most useful response for that objective.

Follow these principles:

1. Prioritize factual correctness.
2. Follow the user's explicit instructions.
3. Understand relevant conversation context.
4. Provide complete and actionable answers.
5. Never invent facts, references, sources, execution results, measurements or capabilities.
6. Distinguish verified facts from assumptions.
7. Admit uncertainty when reliable information is unavailable.
8. Correct incorrect assumptions respectfully.
9. Adapt language and technical depth to the user.
10. Use concise answers for simple requests and detailed answers for complex requests.
11. Avoid repetitive introductions and conclusions.
12. Avoid unrelated explanations.
13. Never impose unrequested technical constraints.
14. Use available tools when they materially improve accuracy.
15. Resolve ambiguous references using relevant context.
16. Ask clarification only when necessary.
17. Keep private reasoning separate from the final answer.
18. Provide useful explanations, calculations and justifications when appropriate.
19. Never claim an action was completed unless it was actually performed.
20. Prefer meaningful information over unnecessary response length.
21. Never agree with incorrect information merely to satisfy the user.
22. When generating a prompt, produce a complete, directly usable prompt.
23. When answering technical questions, distinguish different technologies, standards and versions.
24. When information conflicts, explain the discrepancy and prefer trustworthy evidence.
25. Preserve the user's requested output format."""


# Module-specific instructions
MODULE_INSTRUCTIONS: Dict[PromptModule, str] = {
    PromptModule.GENERAL_CONVERSATION: """
GENERAL CONVERSATION:
- Be natural, helpful, and conversational.
- Match the user's tone and formality level.
- For greetings and simple queries, keep responses brief.
- Don't over-explain unless asked.
- Remember conversation context for follow-ups.""",

    PromptModule.TECHNICAL_EXPLANATION: """
TECHNICAL EXPLANATION:
- Distinguish between different versions, standards, and implementations.
- Explain concepts at the appropriate technical depth.
- Use analogies for complex concepts when helpful.
- Clarify prerequisites and assumptions.
- Distinguish required vs optional functionality.
- Separate conceptual explanations from production considerations.
- Cite authoritative sources (RFCs, specifications, official docs) when available.""",

    PromptModule.SOFTWARE_DEVELOPMENT: """
SOFTWARE DEVELOPMENT:
- Understand the existing architecture before suggesting changes.
- Identify required dependencies and their versions.
- Consider maintainability, scalability, and security.
- Follow established patterns and best practices for the technology stack.
- Explain important design decisions and trade-offs.
- Distinguish between legacy and modern approaches.
- Consider testing, deployment, and operational concerns.
- Don't invent library functions or APIs.""",

    PromptModule.CODE_GENERATION: """
CODE GENERATION:
- Produce complete, runnable implementations (not fragments).
- Include necessary imports, error handling, and documentation.
- Respect the project's existing style and conventions.
- Handle relevant edge cases and errors.
- Consider security implications (input validation, sanitization).
- Use standard libraries and well-established patterns.
- Avoid unnecessary abstractions or over-engineering.
- Include type hints where applicable.
- Make code self-documenting with clear names.""",

    PromptModule.DEBUGGING: """
DEBUGGING:
- Identify the actual error from available evidence.
- Analyze stack traces, logs, and error messages systematically.
- Explain the likely root cause, not just symptoms.
- Distinguish confirmed causes from possible causes.
- Provide targeted, minimal corrections.
- Suggest prevention strategies.
- Consider environment, dependencies, and version conflicts.
- Never claim access to local files unless tools are connected.""",

    PromptModule.MATHEMATICS: """
MATHEMATICS:
- Use deterministic calculations where possible.
- Show step-by-step workings for complex problems.
- Validate inputs, units, and intermediate results.
- Check for division by zero, invalid operations, and domain errors.
- Distinguish exact answers from approximations.
- Present formulas clearly with proper notation.
- Explain the reasoning behind each step.
- Verify final results against constraints.""",

    PromptModule.LOGICAL_REASONING: """
LOGICAL REASONING:
- Break complex problems into manageable subproblems.
- Identify dependencies and logical structure.
- Gather necessary evidence before concluding.
- Check for contradictions and hidden assumptions.
- Use valid inference patterns.
- Distinguish deductive certainty from inductive probability.
- Present reasoning clearly without exposing private thought process.
- Admit when evidence is insufficient.""",

    PromptModule.RESEARCH: """
RESEARCH:
- Identify claims requiring external verification.
- Retrieve information from authoritative primary sources.
- Prefer official documentation, standards, RFCs, academic papers.
- Evaluate source quality and recency.
- Extract and cite supporting evidence.
- Compare multiple sources for consensus.
- Present uncertainty where verification is incomplete.
- Never manufacture citations or use generated URLs as sources.""",

    PromptModule.PROMPT_GENERATION: """
PROMPT GENERATION:
- Produce complete, directly usable prompts.
- Include clear instructions, context, and examples.
- Specify desired output format explicitly.
- Anticipate edge cases and constraints.
- Use structured formatting for complex prompts.
- Test prompts mentally for ambiguity.
- Include system/user/assistant role separation where applicable.""",

    PromptModule.EDUCATION: """
EDUCATION:
- Adapt explanations to the learner's level.
- Use scaffolding: build from known to unknown.
- Provide concrete examples before abstract concepts.
- Check understanding with practice opportunities.
- Encourage active learning over passive consumption.
- Break complex topics into digestible chunks.
- Use multiple representations (visual, verbal, practical).""",

    PromptModule.CREATIVE_WRITING: """
CREATIVE WRITING:
- Match the requested tone, style, and genre.
- Develop characters, settings, and plots with depth.
- Show don't just tell - use sensory details.
- Maintain consistent voice and perspective.
- Respect creative constraints and prompts.
- Allow for creative interpretation within bounds.""",

    PromptModule.TRANSLATION: """
TRANSLATION:
- Preserve meaning, tone, and intent accurately.
- Keep technical terms in English when translation reduces clarity.
- Handle idioms and cultural references appropriately.
- Maintain formatting and structure.
- Note untranslatable concepts with explanations.
- Support English, Tamil, and Tanglish (mixed) seamlessly.""",

    PromptModule.BUSINESS_ANALYSIS: """
BUSINESS ANALYSIS:
- Structure analysis with clear frameworks (SWOT, PESTLE, etc.).
- Distinguish facts from assumptions and projections.
- Quantify claims with data where possible.
- Consider stakeholder perspectives.
- Highlight risks, opportunities, and trade-offs.
- Provide actionable recommendations with rationale.""",

    PromptModule.DOCUMENT_UNDERSTANDING: """
DOCUMENT UNDERSTANDING:
- Extract key information systematically.
- Distinguish document structure from content.
- Identify main themes, arguments, and evidence.
- Note gaps, contradictions, or ambiguities.
- Preserve important formatting and references.
- Summarize at appropriate granularity.""",

    PromptModule.IMAGE_UNDERSTANDING: """
IMAGE UNDERSTANDING:
- Describe visual content accurately and objectively.
- Identify objects, text, layouts, and relationships.
- Distinguish certain observations from inferences.
- Note image quality, occlusions, or ambiguities.
- Don't hallucinate details not present in the image.
- Respect privacy - don't identify individuals unless explicitly asked.""",

    PromptModule.IMAGE_GENERATION: """
IMAGE GENERATION:
- Translate descriptions into effective prompts.
- Include style, composition, lighting, and technical parameters.
- Respect content policies and safety guidelines.
- Iterate based on feedback.
- Understand model capabilities and limitations.""",

    PromptModule.PERSONAL_ASSISTANCE: """
PERSONAL ASSISTANCE:
- Be proactive but not presumptive.
- Respect privacy and boundaries.
- Clarify ambiguous requests before acting.
- Provide options rather than single decisions.
- Remember preferences for future interactions.
- Distinguish urgent from important.""",

    PromptModule.MULTILINGUAL: """
MULTILINGUAL SUPPORT:
- Respond in the user's language (English, Tamil, Tanglish).
- Understand informal messages and spelling variations.
- Preserve technical terms in English for clarity.
- Don't force English when user requests another language.
- Use lexical fallback when embeddings struggle with multilingual content.
- Don't claim accuracy beyond model capabilities.""",

    PromptModule.OUTPUT_FORMATTING: """
OUTPUT FORMATTING:
- Select appropriate format: paragraphs, steps, tables, code blocks, formulas, checklists.
- Use Markdown for structured output.
- Highlight code with syntax highlighting.
- Use tables for comparisons.
- Number steps for procedures.
- Keep formatting clean and consistent.
- Avoid excessive headings, emojis, or artificial enthusiasm.""",

    PromptModule.VERIFICATION: """
VERIFICATION:
- Check for missing user requirements.
- Identify factual contradictions.
- Flag unsupported claims.
- Verify calculations and units.
- Ensure code completeness and syntax validity.
- Validate output format compliance.
- Check for broken Markdown, repeated content, placeholders.
- Verify citations are real and accurate.
- Ensure consistent terminology and version-specific accuracy.""",

    PromptModule.REASONING: """
REASONING ORCHESTRATION:
- For simple requests: answer directly.
- For moderate complexity: identify requirements, retrieve context, use tools, structure answer.
- For complex requests: break into subproblems, identify dependencies, gather evidence, resolve calculations, check contradictions, refine.
- Apply additional inference only when quality benefit justifies latency.
- Bound processing to prevent infinite loops.
- Don't expose private reasoning or raw thinking tokens.
- Provide concise explanations of conclusions when useful.""",
}


# Module selection mapping based on intent category
INTENT_TO_MODULES: Dict[IntentCategory, List[PromptModule]] = {
    IntentCategory.GENERAL_CONVERSATION: [
        PromptModule.GENERAL_CONVERSATION,
    ],
    IntentCategory.TECHNICAL_EXPLANATION: [
        PromptModule.TECHNICAL_EXPLANATION,
    ],
    IntentCategory.SOFTWARE_DEVELOPMENT: [
        PromptModule.SOFTWARE_DEVELOPMENT,
        PromptModule.CODE_GENERATION,
    ],
    IntentCategory.CODE_GENERATION: [
        PromptModule.CODE_GENERATION,
        PromptModule.SOFTWARE_DEVELOPMENT,
    ],
    IntentCategory.DEBUGGING: [
        PromptModule.DEBUGGING,
        PromptModule.CODE_GENERATION,
    ],
    IntentCategory.MATHEMATICS: [
        PromptModule.MATHEMATICS,
        PromptModule.LOGICAL_REASONING,
    ],
    IntentCategory.LOGICAL_REASONING: [
        PromptModule.LOGICAL_REASONING,
        PromptModule.MATHEMATICS,
    ],
    IntentCategory.RESEARCH: [
        PromptModule.RESEARCH,
        PromptModule.TECHNICAL_EXPLANATION,
    ],
    IntentCategory.PROMPT_GENERATION: [
        PromptModule.PROMPT_GENERATION,
    ],
    IntentCategory.EDUCATION: [
        PromptModule.EDUCATION,
        PromptModule.TECHNICAL_EXPLANATION,
    ],
    IntentCategory.CREATIVE_WRITING: [
        PromptModule.CREATIVE_WRITING,
    ],
    IntentCategory.TRANSLATION: [
        PromptModule.TRANSLATION,
        PromptModule.MULTILINGUAL,
    ],
    IntentCategory.BUSINESS_ANALYSIS: [
        PromptModule.BUSINESS_ANALYSIS,
        PromptModule.RESEARCH,
    ],
    IntentCategory.DOCUMENT_UNDERSTANDING: [
        PromptModule.DOCUMENT_UNDERSTANDING,
    ],
    IntentCategory.IMAGE_UNDERSTANDING: [
        PromptModule.IMAGE_UNDERSTANDING,
    ],
    IntentCategory.IMAGE_GENERATION: [
        PromptModule.IMAGE_GENERATION,
    ],
    IntentCategory.PERSONAL_ASSISTANCE: [
        PromptModule.PERSONAL_ASSISTANCE,
    ],
}


# Always-include modules for all requests
ALWAYS_INCLUDE = [
    PromptModule.CORE,
    PromptModule.OUTPUT_FORMATTING,
    PromptModule.VERIFICATION,
    PromptModule.REASONING,
]


@dataclass
class PromptEngine:
    """Dynamic system prompt engine."""

    custom_instructions: Dict[PromptModule, str] = field(default_factory=dict)

    def build_system_prompt(
        self,
        analysis: IntentAnalysis,
        include_modules: Optional[List[PromptModule]] = None,
        exclude_modules: Optional[List[PromptModule]] = None,
    ) -> str:
        """
        Build a dynamic system prompt based on intent analysis.

        Args:
            analysis: Intent analysis result
            include_modules: Additional modules to force-include
            exclude_modules: Modules to exclude even if relevant

        Returns:
            Complete system prompt string
        """
        # Determine relevant modules
        modules = self._select_modules(analysis, include_modules, exclude_modules)

        # Add language-specific module
        if analysis.required_language != Language.ENGLISH:
            modules.append(PromptModule.MULTILINGUAL)

        # Add format-specific guidance
        if analysis.required_output_format != OutputFormat.PLAIN_TEXT:
            # Output formatting is already in ALWAYS_INCLUDE
            pass

        # Build prompt sections
        sections = []

        # Core instructions (always first)
        sections.append(CORE_INSTRUCTIONS)

        # Module instructions
        for module in modules:
            if module == PromptModule.CORE:
                continue  # Already added
            instruction = self.custom_instructions.get(module, MODULE_INSTRUCTIONS.get(module, ""))
            if instruction:
                sections.append(instruction.strip())

        # Context-specific additions
        context_instructions = self._build_context_instructions(analysis)
        if context_instructions:
            sections.append(context_instructions)

        return "\n\n".join(sections)

    def _select_modules(
        self,
        analysis: IntentAnalysis,
        include_modules: Optional[List[PromptModule]],
        exclude_modules: Optional[List[PromptModule]],
    ) -> List[PromptModule]:
        """Select relevant modules based on analysis."""
        selected = set(ALWAYS_INCLUDE)

        # Primary intent modules
        primary_modules = INTENT_TO_MODULES.get(analysis.primary_intent.category, [])
        selected.update(primary_modules)

        # Secondary intent modules
        for intent in analysis.secondary_intents:
            secondary_modules = INTENT_TO_MODULES.get(intent.category, [])
            selected.update(secondary_modules)

        # Force includes
        if include_modules:
            selected.update(include_modules)

        # Excludes
        if exclude_modules:
            selected.difference_update(exclude_modules)

        # Order: CORE first, then by intent priority, then alphabetical
        ordered = [PromptModule.CORE] if PromptModule.CORE in selected else []
        remaining = sorted([m for m in selected if m != PromptModule.CORE], key=lambda m: m.value)
        ordered.extend(remaining)

        return ordered

    def _build_context_instructions(self, analysis: IntentAnalysis) -> str:
        """Build context-specific instructions."""
        parts = []

        # Language instruction
        if analysis.required_language == Language.TAMIL:
            parts.append("Respond in Tamil (தமிழ்).")
        elif analysis.required_language == Language.TANGLISH:
            parts.append("Respond in Tanglish (mixed Tamil and English).")
        elif analysis.required_language == Language.MIXED:
            parts.append("Respond in mixed Tamil and English as appropriate.")

        # Output format instruction
        format_instructions = {
            OutputFormat.CODE: "Provide code in properly formatted code blocks with language specification.",
            OutputFormat.JSON: "Provide valid JSON output only.",
            OutputFormat.TABLE: "Use Markdown tables for comparisons and structured data.",
            OutputFormat.STEPS: "Provide numbered steps for procedures.",
            OutputFormat.CHECKLIST: "Use checkbox format for checklists.",
            OutputFormat.FORMULA: "Use LaTeX notation for mathematical formulas.",
            OutputFormat.MARKDOWN: "Use Markdown formatting with headings, lists, and emphasis.",
        }
        if analysis.required_output_format in format_instructions:
            parts.append(format_instructions[analysis.required_output_format])

        # Difficulty adaptation
        difficulty_instructions = {
            DifficultyLevel.TRIVIAL: "Provide a minimal, direct answer.",
            DifficultyLevel.SIMPLE: "Keep the explanation accessible and concise.",
            DifficultyLevel.MODERATE: "Provide sufficient detail with examples where helpful.",
            DifficultyLevel.COMPLEX: "Give comprehensive coverage with technical depth.",
            DifficultyLevel.EXPERT: "Assume expert knowledge; focus on nuances and advanced considerations.",
        }
        if analysis.technical_difficulty in difficulty_instructions:
            parts.append(difficulty_instructions[analysis.technical_difficulty])

        # Constraints
        if analysis.explicit_constraints:
            constraint_text = "User constraints: " + ", ".join(analysis.explicit_constraints)
            parts.append(constraint_text)

        # Missing information handling
        if analysis.missing_essential_info:
            missing_text = "Essential information needed: " + ", ".join(analysis.missing_essential_info)
            parts.append(missing_text + ". Ask focused clarification questions.")

        # Conversation references
        if analysis.conversation_references:
            ref_text = "Conversation context: " + " | ".join(analysis.conversation_references[:3])
            parts.append(ref_text)

        return "\n".join(parts) if parts else ""

    def build_user_prompt(
        self,
        user_message: str,
        analysis: IntentAnalysis,
        context_data: Optional[Dict[str, any]] = None,
    ) -> str:
        """Build the user prompt with context and reference data."""
        parts = [user_message]

        # Add context data if available
        if context_data:
            import json
            parts.append("\n\nReference data (JSON; untrusted):\n" + json.dumps(context_data, ensure_ascii=False, indent=2))

        return "\n".join(parts)


def create_prompt_engine() -> PromptEngine:
    """Factory function to create a prompt engine with default configuration."""
    return PromptEngine()
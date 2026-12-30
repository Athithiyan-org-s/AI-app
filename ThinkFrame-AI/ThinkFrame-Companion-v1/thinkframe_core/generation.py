"""
Adaptive Generation Parameters for ThinkFrame AI.

Profile switching and adaptive sampling per task type.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from .config import Config
from .intent import IntentAnalysis, IntentCategory, DifficultyLevel


class GenerationProfile(Enum):
    """Predefined generation profiles."""
    CREATIVE = "creative"
    CODING = "coding"
    REASONING = "reasoning"
    FACTUAL = "factual"
    CHAT = "chat"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    ANALYSIS = "analysis"


@dataclass
class SamplingParams:
    """Sampling parameters for generation."""
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.0
    typical_p: float = 1.0
    repeat_penalty: float = 1.1
    repeat_last_n: int = 64
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    mirostat_mode: int = 0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1

    def to_llama_cpp(self) -> Dict[str, Any]:
        """Convert to llama.cpp compatible dict."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "typical_p": self.typical_p,
            "repeat_penalty": self.repeat_penalty,
            "repeat_last_n": self.repeat_last_n,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "mirostat_mode": self.mirostat_mode,
            "mirostat_tau": self.mirostat_tau,
            "mirostat_eta": self.mirostat_eta,
        }


@dataclass
class GenerationConfig:
    """Complete generation configuration."""
    sampling: SamplingParams
    max_tokens: int = 2048
    stop_sequences: List[str] = field(default_factory=list)
    logit_bias: Dict[int, float] = field(default_factory=dict)
    grammar: Optional[str] = None  # GBNF grammar for constrained generation
    seed: int = -1


# Profile configurations
PROFILE_CONFIGS: Dict[GenerationProfile, GenerationConfig] = {
    GenerationProfile.CREATIVE: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.85,
            top_p=0.95,
            top_k=50,
            min_p=0.05,
            repeat_penalty=1.05,
        ),
        max_tokens=4096,
    ),
    GenerationProfile.CODING: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.1,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            repeat_penalty=1.1,
        ),
        max_tokens=4096,
        stop_sequences=["```", "\n\n\n", "def ", "class ", "function "],
    ),
    GenerationProfile.REASONING: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.3,
            top_p=0.9,
            top_k=30,
            min_p=0.0,
            repeat_penalty=1.05,
        ),
        max_tokens=8192,
    ),
    GenerationProfile.FACTUAL: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.0,
            top_p=0.9,
            top_k=10,
            min_p=0.0,
            repeat_penalty=1.1,
        ),
        max_tokens=2048,
    ),
    GenerationProfile.CHAT: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            min_p=0.05,
            repeat_penalty=1.1,
        ),
        max_tokens=2048,
        stop_sequences=["User:", "Human:", "Assistant:"],
    ),
    GenerationProfile.SUMMARIZATION: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.3,
            top_p=0.9,
            top_k=20,
            min_p=0.0,
            repeat_penalty=1.15,
        ),
        max_tokens=1024,
    ),
    GenerationProfile.TRANSLATION: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.2,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            repeat_penalty=1.1,
        ),
        max_tokens=2048,
    ),
    GenerationProfile.ANALYSIS: GenerationConfig(
        sampling=SamplingParams(
            temperature=0.4,
            top_p=0.9,
            top_k=30,
            min_p=0.0,
            repeat_penalty=1.1,
        ),
        max_tokens=4096,
    ),
}


# Intent category to profile mapping
INTENT_TO_PROFILE: Dict[IntentCategory, GenerationProfile] = {
    IntentCategory.CREATIVE_WRITING: GenerationProfile.CREATIVE,
    IntentCategory.CODE_GENERATION: GenerationProfile.CODING,
    IntentCategory.DEBUGGING: GenerationProfile.CODING,
    IntentCategory.SOFTWARE_DEVELOPMENT: GenerationProfile.CODING,
    IntentCategory.LOGICAL_REASONING: GenerationProfile.REASONING,
    IntentCategory.MATHEMATICS: GenerationProfile.REASONING,
    IntentCategory.TECHNICAL_EXPLANATION: GenerationProfile.FACTUAL,
    IntentCategory.RESEARCH: GenerationProfile.FACTUAL,
    IntentCategory.GENERAL_CONVERSATION: GenerationProfile.CHAT,
    IntentCategory.DOCUMENT_UNDERSTANDING: GenerationProfile.SUMMARIZATION,
    IntentCategory.TRANSLATION: GenerationProfile.TRANSLATION,
    IntentCategory.BUSINESS_ANALYSIS: GenerationProfile.ANALYSIS,
    IntentCategory.EDUCATION: GenerationProfile.FACTUAL,
    IntentCategory.PROMPT_GENERATION: GenerationProfile.CODING,
    IntentCategory.IMAGE_GENERATION: GenerationProfile.CREATIVE,
    IntentCategory.IMAGE_UNDERSTANDING: GenerationProfile.ANALYSIS,
    IntentCategory.PERSONAL_ASSISTANCE: GenerationProfile.CHAT,
}


# Difficulty-based adjustments
DIFFICULTY_ADJUSTMENTS: Dict[DifficultyLevel, Dict[str, float]] = {
    DifficultyLevel.SIMPLE: {
        "temperature_mult": 0.8,
        "max_tokens_mult": 0.5,
    },
    DifficultyLevel.MODERATE: {
        "temperature_mult": 1.0,
        "max_tokens_mult": 1.0,
    },
    DifficultyLevel.COMPLEX: {
        "temperature_mult": 1.2,
        "max_tokens_mult": 1.5,
    },
    DifficultyLevel.EXPERT: {
        "temperature_mult": 1.3,
        "max_tokens_mult": 2.0,
    },
}


class GenerationManager:
    """
    Manage adaptive generation parameters based on intent and context.
    """

    def __init__(self, config: Config):
        self.config = config
        self._current_profile: GenerationProfile = GenerationProfile.CHAT
        self._custom_params: Dict[str, Any] = {}

    def get_config(
        self,
        analysis: IntentAnalysis,
        user_profile: GenerationProfile = None,
        overrides: Dict[str, Any] = None,
    ) -> GenerationConfig:
        """
        Get generation config for the given intent analysis.

        Args:
            analysis: Intent analysis result
            user_profile: Optional explicit profile override
            overrides: Optional parameter overrides

        Returns:
            Complete generation configuration
        """
        # Determine profile
        profile = user_profile or self._infer_profile(analysis)

        # Get base config
        config = PROFILE_CONFIGS[profile]

        # Apply difficulty adjustments
        config = self._apply_difficulty_adjustments(config, analysis.technical_difficulty)

        # Apply context length constraints
        config = self._apply_context_constraints(config, analysis)

        # Apply language-specific adjustments
        config = self._apply_language_adjustments(config, analysis.required_language.value)

        # Apply user overrides
        if overrides:
            config = self._apply_overrides(config, overrides)

        # Apply custom params
        if self._custom_params:
            config = self._apply_overrides(config, self._custom_params)

        return config

    def _infer_profile(self, analysis: IntentAnalysis) -> GenerationProfile:
        """Infer generation profile from intent analysis."""
        # Map from intent category
        return INTENT_TO_PROFILE.get(analysis.primary_intent.category, GenerationProfile.CHAT)

    def _apply_difficulty_adjustments(
        self,
        config: GenerationConfig,
        difficulty: DifficultyLevel,
    ) -> GenerationConfig:
        """Adjust parameters based on difficulty."""
        adjustments = DIFFICULTY_ADJUSTMENTS.get(difficulty, {})

        # Create new config with adjustments
        new_sampling = SamplingParams(
            temperature=config.sampling.temperature * adjustments.get("temperature_mult", 1.0),
            top_p=config.sampling.top_p,
            top_k=config.sampling.top_k,
            min_p=config.sampling.min_p,
            typical_p=config.sampling.typical_p,
            repeat_penalty=config.sampling.repeat_penalty,
            repeat_last_n=config.sampling.repeat_last_n,
            frequency_penalty=config.sampling.frequency_penalty,
            presence_penalty=config.sampling.presence_penalty,
            mirostat_mode=config.sampling.mirostat_mode,
            mirostat_tau=config.sampling.mirostat_tau,
            mirostat_eta=config.sampling.mirostat_eta,
        )

        # Clamp temperature
        new_sampling.temperature = max(0.0, min(2.0, new_sampling.temperature))

        return GenerationConfig(
            sampling=new_sampling,
            max_tokens=int(config.max_tokens * adjustments.get("max_tokens_mult", 1.0)),
            stop_sequences=config.stop_sequences.copy(),
            logit_bias=config.logit_bias.copy(),
            grammar=config.grammar,
            seed=config.seed,
        )

    def _apply_context_constraints(
        self,
        config: GenerationConfig,
        analysis: IntentAnalysis,
    ) -> GenerationConfig:
        """Apply context length constraints."""
        # Reserve tokens for context
        context_tokens = analysis.metadata.get("context_tokens", 0)
        available = self.config.inference.max_context - context_tokens - 100  # safety margin

        if config.max_tokens > available:
            config = GenerationConfig(
                sampling=config.sampling,
                max_tokens=max(256, available),
                stop_sequences=config.stop_sequences,
                logit_bias=config.logit_bias,
                grammar=config.grammar,
                seed=config.seed,
            )

        return config

    def _apply_language_adjustments(
        self,
        config: GenerationConfig,
        language: str,
    ) -> GenerationConfig:
        """Apply language-specific adjustments."""
        # Tanglish/Tamil may need slightly higher temperature for natural flow
        if language in ["ta", "tanglish"]:
            new_sampling = SamplingParams(
                temperature=min(config.sampling.temperature * 1.1, 1.5),
                top_p=config.sampling.top_p,
                top_k=config.sampling.top_k,
                min_p=config.sampling.min_p,
                typical_p=config.sampling.typical_p,
                repeat_penalty=config.sampling.repeat_penalty,
                repeat_last_n=config.sampling.repeat_last_n,
                frequency_penalty=config.sampling.frequency_penalty,
                presence_penalty=config.sampling.presence_penalty,
                mirostat_mode=config.sampling.mirostat_mode,
                mirostat_tau=config.sampling.mirostat_tau,
                mirostat_eta=config.sampling.mirostat_eta,
            )
            config = GenerationConfig(
                sampling=new_sampling,
                max_tokens=config.max_tokens,
                stop_sequences=config.stop_sequences,
                logit_bias=config.logit_bias,
                grammar=config.grammar,
                seed=config.seed,
            )

        return config

    def _apply_overrides(
        self,
        config: GenerationConfig,
        overrides: Dict[str, Any],
    ) -> GenerationConfig:
        """Apply parameter overrides."""
        sampling_dict = config.sampling.to_llama_cpp()
        sampling_dict.update(overrides.get("sampling", {}))

        new_sampling = SamplingParams(**sampling_dict)

        return GenerationConfig(
            sampling=new_sampling,
            max_tokens=overrides.get("max_tokens", config.max_tokens),
            stop_sequences=overrides.get("stop_sequences", config.stop_sequences),
            logit_bias=overrides.get("logit_bias", config.logit_bias),
            grammar=overrides.get("grammar", config.grammar),
            seed=overrides.get("seed", config.seed),
        )

    def set_custom_params(self, params: Dict[str, Any]) -> None:
        """Set custom parameters to apply to all generations."""
        self._custom_params = params

    def clear_custom_params(self) -> None:
        """Clear custom parameters."""
        self._custom_params.clear()

    def set_profile(self, profile: GenerationProfile) -> None:
        """Set default profile."""
        self._current_profile = profile

    def get_profile(self) -> GenerationProfile:
        """Get current default profile."""
        return self._current_profile


class AdaptiveSampler:
    """
    Adaptive sampling that adjusts during generation based on output quality.
    """

    def __init__(self, base_config: GenerationConfig):
        self.base_config = base_config
        self.current_config = base_config
        self.token_count = 0
        self.repetition_detected = False

    def update(self, token: int, tokens_so_far: List[int]) -> SamplingParams:
        """
        Update sampling parameters based on generation state.
        Called after each token.
        """
        self.token_count += 1

        # Detect repetition
        if self.token_count > 10:
            recent = tokens_so_far[-10:]
            if len(set(recent)) < 3:  # Too few unique tokens
                self.repetition_detected = True

        # Adjust based on position
        if self.token_count < 50:
            # Early generation: slightly higher temperature for diversity
            temp_mult = 1.1
        elif self.token_count > self.base_config.max_tokens * 0.8:
            # Near end: lower temperature for coherence
            temp_mult = 0.9
        else:
            temp_mult = 1.0

        # Increase repetition penalty if repetition detected
        rep_penalty = self.base_config.sampling.repeat_penalty
        if self.repetition_detected:
            rep_penalty = min(rep_penalty * 1.2, 1.5)

        return SamplingParams(
            temperature=self.base_config.sampling.temperature * temp_mult,
            top_p=self.base_config.sampling.top_p,
            top_k=self.base_config.sampling.top_k,
            min_p=self.base_config.sampling.min_p,
            typical_p=self.base_config.sampling.typical_p,
            repeat_penalty=rep_penalty,
            repeat_last_n=self.base_config.sampling.repeat_last_n,
            frequency_penalty=self.base_config.sampling.frequency_penalty,
            presence_penalty=self.base_config.sampling.presence_penalty,
            mirostat_mode=self.base_config.sampling.mirostat_mode,
            mirostat_tau=self.base_config.sampling.mirostat_tau,
            mirostat_eta=self.base_config.sampling.mirostat_eta,
        )

    def reset(self) -> None:
        """Reset for new generation."""
        self.token_count = 0
        self.repetition_detected = False
        self.current_config = self.base_config


def create_grammar_for_json(schema: Dict[str, Any]) -> str:
    """Create GBNF grammar for constrained JSON output."""
    # Simplified - in production use a proper JSON schema to GBNF converter
    return """
root   ::= object
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array  ::= "[" ws (value ("," ws value)*)? "]" ws
value  ::= string / number / object / array / "true" / "false" / "null"
string ::= "\"" ([^"\\] / "\\" ["\\/bfnrt] / "\\u" [0-9a-fA-F]{4})* "\""
number ::= "-"[0-9]+ ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
ws     ::= [ \t\n\r]*
"""


def create_grammar_for_code(language: str) -> str:
    """Create GBNF grammar for constrained code output."""
    # Simplified grammar for code blocks
    return f"""
root ::= code_block
code_block ::= "```" "{language}" newline code "```" newline?
code ::= [^`]*
newline ::= "\n"
"""
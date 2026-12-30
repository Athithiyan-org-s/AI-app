"""
Automatic Model Routing for ThinkFrame AI.

Intelligently selects between Ministral 3B Instruct, Ministral 3B Reasoning,
Vision model, Embedding model, and Stable Diffusion based on task requirements.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple
from .intent import IntentAnalysis, IntentCategory, DifficultyLevel
from .models import ModelManager
from .config import Config


class ModelType(Enum):
    INSTRUCT = "instruct"
    REASONING = "reasoning"
    VISION = "vision"
    EMBEDDING = "embedding"
    DIFFUSION = "diffusion"


@dataclass
class RoutingDecision:
    model_type: ModelType
    model_name: str
    reasoning: str
    confidence: float
    fallback_model: Optional[ModelType] = None
    generation_profile: str = "factual"


class ModelRouter:
    """
    Intelligent model routing mechanism.
    Automatically selects the appropriate model based on task complexity,
    accuracy requirements, and available resources.
    """

    # Task-to-model mapping with priorities
    TASK_MODEL_PRIORITIES: Dict[IntentCategory, List[Tuple[ModelType, float]]] = {
        IntentCategory.GENERAL_CONVERSATION: [
            (ModelType.INSTRUCT, 1.0),
        ],
        IntentCategory.TECHNICAL_EXPLANATION: [
            (ModelType.INSTRUCT, 0.9),
            (ModelType.REASONING, 0.3),
        ],
        IntentCategory.SOFTWARE_DEVELOPMENT: [
            (ModelType.REASONING, 0.8),
            (ModelType.INSTRUCT, 0.4),
        ],
        IntentCategory.CODE_GENERATION: [
            (ModelType.REASONING, 0.7),
            (ModelType.INSTRUCT, 0.5),
        ],
        IntentCategory.DEBUGGING: [
            (ModelType.REASONING, 0.9),
            (ModelType.INSTRUCT, 0.3),
        ],
        IntentCategory.MATHEMATICS: [
            (ModelType.REASONING, 0.95),
            (ModelType.INSTRUCT, 0.2),
        ],
        IntentCategory.LOGICAL_REASONING: [
            (ModelType.REASONING, 1.0),
        ],
        IntentCategory.RESEARCH: [
            (ModelType.INSTRUCT, 0.7),
            (ModelType.REASONING, 0.5),
        ],
        IntentCategory.PROMPT_GENERATION: [
            (ModelType.INSTRUCT, 0.8),
            (ModelType.REASONING, 0.4),
        ],
        IntentCategory.EDUCATION: [
            (ModelType.INSTRUCT, 0.9),
            (ModelType.REASONING, 0.3),
        ],
        IntentCategory.CREATIVE_WRITING: [
            (ModelType.INSTRUCT, 0.9),
        ],
        IntentCategory.TRANSLATION: [
            (ModelType.INSTRUCT, 0.8),
        ],
        IntentCategory.BUSINESS_ANALYSIS: [
            (ModelType.INSTRUCT, 0.7),
            (ModelType.REASONING, 0.5),
        ],
        IntentCategory.DOCUMENT_UNDERSTANDING: [
            (ModelType.INSTRUCT, 0.8),
        ],
        IntentCategory.IMAGE_UNDERSTANDING: [
            (ModelType.VISION, 1.0),
        ],
        IntentCategory.IMAGE_GENERATION: [
            (ModelType.DIFFUSION, 1.0),
        ],
        IntentCategory.PERSONAL_ASSISTANCE: [
            (ModelType.INSTRUCT, 0.8),
        ],
    }

    # Difficulty-based model preference adjustments
    DIFFICULTY_BOOST: Dict[DifficultyLevel, Dict[ModelType, float]] = {
        DifficultyLevel.TRIVIAL: {ModelType.INSTRUCT: 0.2},
        DifficultyLevel.SIMPLE: {ModelType.INSTRUCT: 0.1},
        DifficultyLevel.MODERATE: {ModelType.REASONING: 0.1},
        DifficultyLevel.COMPLEX: {ModelType.REASONING: 0.3},
        DifficultyLevel.EXPERT: {ModelType.REASONING: 0.4},
    }

    # Generation profile per model type
    MODEL_PROFILES: Dict[ModelType, str] = {
        ModelType.INSTRUCT: "factual",
        ModelType.REASONING: "reasoning",
        ModelType.VISION: "factual",
        ModelType.EMBEDDING: "factual",
        ModelType.DIFFUSION: "creative",
    }

    def __init__(self, config: Config, model_manager: ModelManager):
        self.config = config
        self.model_manager = model_manager
        self._last_decision: Optional[RoutingDecision] = None
        self._model_load_times: Dict[ModelType, float] = {}

    def route(self, analysis: IntentAnalysis, has_images: bool = False) -> RoutingDecision:
        """
        Determine the best model for the given intent analysis.

        Args:
            analysis: Intent analysis result
            has_images: Whether the request includes images

        Returns:
            RoutingDecision with selected model and reasoning
        """
        # Handle special cases first
        if has_images and analysis.primary_intent.category == IntentCategory.IMAGE_UNDERSTANDING:
            return self._create_decision(
                ModelType.VISION,
                "Image understanding requires vision-capable model",
                1.0,
            )

        if analysis.primary_intent.category == IntentCategory.IMAGE_GENERATION:
            return self._create_decision(
                ModelType.DIFFUSION,
                "Image generation requires Stable Diffusion",
                1.0,
            )

        if analysis.primary_intent.category in (IntentCategory.RESEARCH,) and analysis.required_tools:
            if "web_search" in analysis.required_tools:
                # Still use instruct for research with web search
                pass

        # Get base priorities for primary intent
        base_priorities = self.TASK_MODEL_PRIORITIES.get(
            analysis.primary_intent.category,
            [(ModelType.INSTRUCT, 0.5)]
        )

        # Apply difficulty boost
        adjusted_priorities = self._apply_difficulty_boost(base_priorities, analysis.technical_difficulty)

        # Consider secondary intents
        for intent in analysis.secondary_intents:
            secondary_priorities = self.TASK_MODEL_PRIORITIES.get(intent.category, [])
            for model_type, weight in secondary_priorities:
                # Find existing entry or add new
                found = False
                for i, (mt, w) in enumerate(adjusted_priorities):
                    if mt == model_type:
                        adjusted_priorities[i] = (mt, w + weight * 0.3 * intent.confidence)
                        found = True
                        break
                if not found:
                    adjusted_priorities.append((model_type, weight * 0.3 * intent.confidence))

        # Filter to available models
        available_models = self._get_available_models()
        adjusted_priorities = [(mt, w) for mt, w in adjusted_priorities if mt in available_models]

        if not adjusted_priorities:
            # Fallback to instruct
            return self._create_decision(
                ModelType.INSTRUCT,
                "No preferred models available, falling back to instruct",
                0.3,
                fallback_model=None,
            )

        # Select highest priority
        adjusted_priorities.sort(key=lambda x: x[1], reverse=True)
        best_model, best_score = adjusted_priorities[0]

        # Determine fallback
        fallback = adjusted_priorities[1][0] if len(adjusted_priorities) > 1 else None

        # Build reasoning
        reasoning = self._build_reasoning(analysis, best_model, best_score, adjusted_priorities)

        decision = self._create_decision(
            best_model,
            reasoning,
            min(best_score, 1.0),
            fallback_model=fallback,
        )

        self._last_decision = decision
        return decision

    def _apply_difficulty_boost(
        self,
        priorities: List[Tuple[ModelType, float]],
        difficulty: DifficultyLevel,
    ) -> List[Tuple[ModelType, float]]:
        """Apply difficulty-based priority adjustments."""
        boosts = self.DIFFICULTY_BOOST.get(difficulty, {})
        result = []
        for model_type, weight in priorities:
            boost = boosts.get(model_type, 0.0)
            result.append((model_type, weight + boost))
        return result

    def _get_available_models(self) -> Set[ModelType]:
        """Get set of currently available model types."""
        status = self.model_manager.get_model_status()
        available = set()
        for key, info in status.items():
            if info.get("exists", False):
                if key == "instruct":
                    available.add(ModelType.INSTRUCT)
                elif key == "reasoning":
                    available.add(ModelType.REASONING)
                elif key == "vision":
                    available.add(ModelType.VISION)
                elif key == "embedding":
                    available.add(ModelType.EMBEDDING)
                elif key == "diffusion":
                    available.add(ModelType.DIFFUSION)
        return available

    def _build_reasoning(
        self,
        analysis: IntentAnalysis,
        selected: ModelType,
        score: float,
        all_options: List[Tuple[ModelType, float]],
    ) -> str:
        """Build human-readable routing reasoning."""
        parts = [
            f"Primary intent: {analysis.primary_intent.category.value}",
            f"Difficulty: {analysis.technical_difficulty.value}",
            f"Selected: {selected.value} (score: {score:.2f})",
        ]

        if analysis.secondary_intents:
            secondary = ", ".join(i.category.value for i in analysis.secondary_intents)
            parts.append(f"Secondary intents: {secondary}")

        if len(all_options) > 1:
            alternatives = ", ".join(f"{mt.value}({w:.2f})" for mt, w in all_options[1:3])
            parts.append(f"Alternatives: {alternatives}")

        return "; ".join(parts)

    def _create_decision(
        self,
        model_type: ModelType,
        reasoning: str,
        confidence: float,
        fallback_model: Optional[ModelType] = None,
    ) -> RoutingDecision:
        """Create a routing decision."""
        model_names = {
            ModelType.INSTRUCT: "Ministral-3B-Instruct",
            ModelType.REASONING: "Ministral-3B-Reasoning",
            ModelType.VISION: "Ministral-3B-Vision",
            ModelType.EMBEDDING: "all-MiniLM-L6-v2",
            ModelType.DIFFUSION: "Stable Diffusion 1.5",
        }

        return RoutingDecision(
            model_type=model_type,
            model_name=model_names.get(model_type, model_type.value),
            reasoning=reasoning,
            confidence=confidence,
            fallback_model=fallback_model,
            generation_profile=self.MODEL_PROFILES.get(model_type, "factual"),
        )

    def route_with_fallback(
        self,
        analysis: IntentAnalysis,
        has_images: bool = False,
        failed_model: Optional[ModelType] = None,
    ) -> RoutingDecision:
        """
        Route with fallback support for when a model fails to load.
        """
        decision = self.route(analysis, has_images)

        if failed_model and decision.model_type == failed_model and decision.fallback_model:
            # Try fallback
            fallback_decision = self._create_decision(
                decision.fallback_model,
                f"Fallback from {failed_model.value}: {decision.reasoning}",
                decision.confidence * 0.8,
            )
            return fallback_decision

        return decision

    def get_model_for_embedding(self) -> ModelType:
        """Get the model type for embedding tasks."""
        return ModelType.EMBEDDING

    def get_model_for_vision(self) -> ModelType:
        """Get the model type for vision tasks."""
        return ModelType.VISION

    def get_model_for_diffusion(self) -> ModelType:
        """Get the model type for image generation."""
        return ModelType.DIFFUSION

    def estimate_vram_for_decision(self, decision: RoutingDecision) -> float:
        """Estimate VRAM usage for a routing decision."""
        return self.model_manager.estimate_vram_usage(decision.model_type.value)

    def can_accommodate(self, decision: RoutingDecision, other_models: List[ModelType] = None) -> bool:
        """Check if the decision can fit in VRAM alongside other models."""
        models_to_check = [decision.model_type]
        if other_models:
            models_to_check.extend(other_models)
        return self.model_manager.can_load_simultaneously([m.value for m in models_to_check])

    def get_last_decision(self) -> Optional[RoutingDecision]:
        """Get the last routing decision for observability."""
        return self._last_decision
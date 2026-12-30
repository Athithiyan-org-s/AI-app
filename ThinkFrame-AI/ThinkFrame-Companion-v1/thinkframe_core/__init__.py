"""
ThinkFrame AI Core Package.

A modular AI assistant with advanced reasoning, memory, and multilingual support.
"""

from .config import Config, load_config
from .models import ModelManager
from .intent import IntentAnalyzer, IntentAnalysis, IntentCategory, DifficultyLevel, Language, Intent
from .prompt import PromptEngine
from .routing import ModelRouter, RoutingDecision
from .reasoning import ReasoningOrchestrator as ReasoningEngine
from .memory import MemoryManager
from .verification import VerificationEngine, VerificationResult
from .feedback import FeedbackSystem, FeedbackType, CorrectionType, Feedback, Correction
from .search import SearchEngine, SearchResult, SearchQuery, GroundedAnswer, DDGSProvider
from .multilingual import MultilingualProcessor, LexicalRetrievalFallback, LanguageDetectionResult
from .gpu_optimizer import GPUOptimizer, VRAMMonitor, ModelRegistry, SequentialModelLoader
from .generation import GenerationManager, GenerationProfile, GenerationConfig, SamplingParams
from .streaming import StreamingManager, StreamController, StreamStatus, StreamChunk
from .observability import ObservabilityManager, MetricsCollector, PerformanceMonitor
from .main import ThinkFrameAI

__version__ = "2.0.0"
__all__ = [
    # Config
    "Config",
    "load_config",
    # Models
    "ModelManager",
    # Intent
    "IntentAnalyzer",
    "IntentAnalysis",
    "IntentCategory",
    "DifficultyLevel",
    "Language",
    "Intent",
    # Prompt
    "PromptEngine",
    # Routing
    "ModelRouter",
    "RoutingDecision",
    # Reasoning
    "ReasoningEngine",
    # Memory
    "MemoryManager",
    # Verification
    "VerificationEngine",
    "VerificationResult",
    # Feedback
    "FeedbackSystem",
    "FeedbackType",
    "CorrectionType",
    "Feedback",
    "Correction",
    # Search
    "SearchEngine",
    "SearchResult",
    "SearchQuery",
    "GroundedAnswer",
    "DDGSProvider",
    # Multilingual
    "MultilingualProcessor",
    "LexicalRetrievalFallback",
    "LanguageDetectionResult",
    # GPU Optimizer
    "GPUOptimizer",
    "VRAMMonitor",
    "ModelRegistry",
    "SequentialModelLoader",
    # Generation
    "GenerationManager",
    "GenerationProfile",
    "GenerationConfig",
    "SamplingParams",
    # Streaming
    "StreamingManager",
    "StreamController",
    "StreamStatus",
    "StreamChunk",
    # Observability
    "ObservabilityManager",
    "MetricsCollector",
    "PerformanceMonitor",
    # Main
    "ThinkFrameAI",
]
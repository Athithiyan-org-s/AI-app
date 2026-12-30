"""
Main ThinkFrame AI Orchestrator
"""

from __future__ import annotations
import asyncio
import os
import json
import signal
import sys
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, AsyncGenerator
from contextlib import asynccontextmanager

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from thinkframe_core.config import Config, load_config
from thinkframe_core.models import ModelManager
from thinkframe_core.intent import IntentAnalyzer
from thinkframe_core.prompt import PromptEngine
from thinkframe_core.routing import ModelRouter
from thinkframe_core.reasoning import ReasoningOrchestrator as ReasoningEngine
from thinkframe_core.memory import MemoryManager
from thinkframe_core.verification import VerificationEngine
from thinkframe_core.feedback import FeedbackSystem, FeedbackType, CorrectionType
from thinkframe_core.search import SearchEngine, DDGSProvider
from thinkframe_core.multilingual import MultilingualProcessor, LexicalRetrievalFallback
from thinkframe_core.generation import GenerationManager
from gpu_orchestrator import GPUResourceManager
from thinkframe_core.streaming import StreamingManager, StreamStatus
from thinkframe_core.observability import ObservabilityManager


class ThinkFrameAI:
    """
    Main ThinkFrame AI orchestrator.
    """

    def __init__(self, config: Config = None, config_path: Path = None):
        self.config = config or load_config(config_path)
        self._initialize_components()
        self._setup_signal_handlers()
        self._gpu_manager = GPUResourceManager(self.config)
        self._running = False
        self._current_conversation_id = None

    def _initialize_components(self) -> None:
        """Initialize all components."""
        # Core components
        self.gpu_optimizer = GPUResourceManager(self.config)
        self.model_manager = ModelManager(self.config)
        self.intent_analyzer = IntentAnalyzer(self.config)
        self.prompt_builder = PromptEngine()
        self.router = ModelRouter(self.config, self.model_manager)
        self.reasoning_engine = ReasoningEngine(self.config, self.model_manager, self.prompt_builder, self.router)
        self.memory_manager = MemoryManager(self.config, self.model_manager)
        self.verification_engine = VerificationEngine(self.config, self.model_manager)
        self.feedback_system = FeedbackSystem(self.config)
        
        # Extended components
        self.search_engine = SearchEngine(self.config)
        self.search_provider = DDGSProvider()
        self.multilingual = MultilingualProcessor(self.config)
        self.lexical_fallback = LexicalRetrievalFallback()
        self.generation_manager = GenerationManager(self.config)
        self.streaming_manager = StreamingManager()
        self.observability = ObservabilityManager(self.config)
        self.gpu_manager = GPUResourceManager(self.config)

    def _setup_signal_handlers(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            self.shutdown()
            os._exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def start(self) -> None:
        """Start the ThinkFrame AI system."""
        self._running = True
        self._current_conversation_id = self.memory_manager.start_conversation()

    def shutdown(self) -> None:
        """Graceful shutdown."""
        self._running = False
        self.gpu_manager.unload_all()
        self.observability.shutdown()
        if self._current_conversation_id:
            self.memory_manager.end_conversation(self._current_conversation_id)

    def emit(self, message: str) -> None:
        """Emit a message to observers/callbacks."""
        # In a real implementation, this would emit to registered callbacks
        print(message)

    def get_status(self) -> Dict[str, Any]:
        """Get current system status."""
        return {
            "running": self._running,
            "streaming_status": self.streaming_manager.status.value,
            "gpu": {
                "available_vram_mb": self.gpu_manager.get_vram_availability(),
            },
            "current_conversation": self._current_conversation_id,
        }

    def process(
        self,
        user_input: str,
        conversation_id: str = None,
        stream: bool = True,
        overrides: Dict[str, Any] = None,
    ) -> Generator[str, None, None] | str:
        """
        Process user input and generate response.
        
        Args:
            user_input: User's message
            conversation_id: Optional conversation ID
            stream: Whether to stream response
            overrides: Optional generation overrides
            
        Returns:
            Generator (if stream) or complete response string
        """
        conversation_id = conversation_id or self._current_conversation_id

        # Analyze intent
        analysis = self.intent_analyzer.analyze(user_input)

        # Route to appropriate model
        routing_decision = self.router.route(analysis)

        # Retrieve relevant memory
        memory_context = self.memory_manager.retrieve(
            query=user_input,
            conversation_id=conversation_id,
            analysis=analysis,
        )

        # Search if needed
        search_results = []
        if analysis.requires_search:
            search_results = self.search_engine.search(user_input, analysis)
            # Also try lexical fallback for multilingual
            if analysis.language in ["ta", "tanglish"]:
                lexical_results = self.lexical_fallback.search(user_input)
                # Merge results
                pass

        # Build prompt
        prompt = self.prompt_builder.build(
            analysis=analysis,
            routing_decision=routing_decision,
            memory_context=memory_context,
            search_results=search_results,
            conversation_id=conversation_id,
        )

        # Get generation config with GPU awareness
        gen_config = self.generation_manager.get_config(analysis, overrides=overrides)
        
        # Check GPU availability before generating
        model_name = routing_decision.primary_model
        if not self.gpu_manager.is_model_resident(model_name):
            # Load model if not resident
            self.gpu_manager.load_model(model_name)
            
        # Get GPU allocation info
        model_info = self.gpu_manager.get_model_info(model_name)
        if model_info:
            available_vram = self.gpu_manager.get_available_vram(model_name)
            required_vram = model_info.gpu_memory_mb * 0.8  # Conservative estimate
            if available_vram < required_vram:
                # Suggest fallback model or reduce quality
                self.emit(f"[GPU WARNING] Insufficient VRAM for {model_name}. Consider using {model_name.replace('8b', '3b')} or reducing quality.")
                
        # Generate response
        def token_generator():
            with self.gpu_manager.get_model(model_name) as model:
                yield from self._generate_with_model(model, prompt, gen_config)

        if stream:
            return self.streaming_manager.generate(token_generator, analysis=analysis.__dict__)
        else:
            # Collect all tokens
            chunks = list(self.streaming_manager.generate(token_generator, analysis=analysis.__dict__))
            return "".join(c.text for c in chunks)

    def _generate_with_model(self, model, prompt: str, config) -> Generator[str, None, None]:
        """Generate tokens from model."""
        sampling_params = config.sampling.to_llama_cpp()

        # Create completion
        completion = model.create_completion(
            prompt=prompt,
            max_tokens=config.max_tokens,
            stop=config.stop_sequences,
            stream=True,
            **sampling_params,
        )

        for chunk in completion:
            token = chunk["choices"][0]["text"]
            if token:
                yield token

            # Check for stop
            if self.streaming_manager.controller.check_stop():
                break
            self.streaming_manager.controller.wait_if_paused()
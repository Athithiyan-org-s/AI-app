"""
ThinkFrame AI - Main Integration Module.

Wires all components together and provides the main entry point.
"""

from __future__ import annotations
import asyncio
import os
import json
import signal
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, AsyncGenerator
from contextlib import asynccontextmanager

from .config import Config, load_config
from .models import ModelManager
from .intent import IntentAnalyzer
from .prompt import PromptEngine
from .routing import ModelRouter
from .reasoning import ReasoningOrchestrator as ReasoningEngine
from .memory import MemoryManager
from .verification import VerificationEngine
from .feedback import FeedbackSystem, FeedbackType, CorrectionType
from .search import SearchEngine, DDGSProvider
from .multilingual import MultilingualProcessor, LexicalRetrievalFallback
from .gpu_optimizer import GPUOptimizer
from .generation import GenerationManager, GenerationProfile
from .streaming import StreamingManager, StreamStatus
from .observability import ObservabilityManager


class ThinkFrameAI:
    """
    Main ThinkFrame AI orchestrator.
    """

    def __init__(self, config: Config = None, config_path: Path = None):
        self.config = config or load_config(config_path)
        self._initialize_components()
        self._setup_signal_handlers()

    def _initialize_components(self) -> None:
        """Initialize all components."""
        # Core components
        self.gpu_optimizer = GPUOptimizer(self.config, Path(self.config.paths.models_dir))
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

        # State
        self._running = False
        self._current_conversation_id = None

    def _setup_signal_handlers(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            self.shutdown()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def start(self) -> None:
        """Start the ThinkFrame AI system."""
        self._running = True
        self._current_conversation_id = self.memory_manager.start_conversation()

    def shutdown(self) -> None:
        """Graceful shutdown."""
        self._running = False
        self.gpu_optimizer.unload_all()
        self.observability.shutdown()
        if self._current_conversation_id:
            self.memory_manager.end_conversation(self._current_conversation_id)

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

        # Get generation config
        gen_config = self.generation_manager.get_config(analysis, overrides=overrides)

        # Generate response
        def token_generator():
            with self.gpu_optimizer.get_model(routing_decision.primary_model) as model:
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

    async def aprocess(
        self,
        user_input: str,
        conversation_id: str = None,
        overrides: Dict[str, Any] = None,
    ) -> AsyncGenerator[str, None]:
        """Async version of process."""
        # Run sync process in executor
        loop = asyncio.get_event_loop()
        gen = await loop.run_in_executor(
            None,
            lambda: self.process(user_input, conversation_id, stream=True, overrides=overrides)
        )

        for chunk in gen:
            yield chunk

    def add_memory(self, text: str, layer: str = "conversation", metadata: Dict = None) -> str:
        """Add memory manually."""
        return self.memory_manager.store(text, layer=layer, metadata=metadata)

    def search_memory(self, query: str, **kwargs) -> List[Dict]:
        """Search memory."""
        return self.memory_manager.search(query, **kwargs)

    def submit_feedback(
        self,
        response_id: str,
        feedback_type: FeedbackType,
        comment: str = "",
        correction: str = None,
        correction_type: CorrectionType = None,
    ) -> None:
        """Submit feedback for a response."""
        self.feedback_system.submit_feedback(
            response_id=response_id,
            user_id="user",
            feedback_type=feedback_type,
            comment=comment,
        )

        if correction and correction_type:
            # Would need original response text
            pass

    def regenerate(self) -> Generator[str, None, None]:
        """Regenerate last response."""
        # This would need the last prompt
        return self.streaming_manager.regenerate(lambda: iter([]))

    def stop_generation(self) -> bool:
        """Stop current generation."""
        return self.streaming_manager.stop()

    def pause_generation(self) -> bool:
        """Pause current generation."""
        return self.streaming_manager.pause()

    def resume_generation(self) -> bool:
        """Resume current generation."""
        return self.streaming_manager.resume()

    def get_status(self) -> Dict[str, Any]:
        """Get system status."""
        return {
            "running": self._running,
            "conversation_id": self._current_conversation_id,
            "streaming_status": self.streaming_manager.status.value,
            "gpu": self.gpu_optimizer.get_status(),
            "memory": self.memory_manager.get_stats(),
            "metrics": self.observability.get_metrics_summary(),
        }

    def export_dashboard(self, filepath: Path) -> None:
        """Export observability dashboard."""
        self.observability.export_dashboard(filepath)

    def export_feedback(self, filepath: Path, format: str = "jsonl") -> int:
        """Export feedback for fine-tuning."""
        return self.feedback_system.export_to_file(filepath, format=format)

    # Convenience methods for common tasks
    def chat(self, message: str, **kwargs) -> str:
        """Simple chat interface."""
        return self.process(message, stream=False, **kwargs)

    def chat_stream(self, message: str, **kwargs) -> Generator[str, None, None]:
        """Streaming chat interface."""
        return self.process(message, stream=True, **kwargs)

    def reason(self, problem: str, **kwargs) -> str:
        """Reasoning-focused processing."""
        overrides = {"generation_profile": "reasoning"}
        overrides.update(kwargs.get("overrides", {}))
        kwargs["overrides"] = overrides
        return self.process(problem, stream=False, **kwargs)

    def code(self, task: str, language: str = "python", **kwargs) -> str:
        """Code generation."""
        prompt = f"Write {language} code for: {task}"
        overrides = {"generation_profile": "coding"}
        overrides.update(kwargs.get("overrides", {}))
        kwargs["overrides"] = overrides
        return self.process(prompt, stream=False, **kwargs)

    def analyze(self, text: str, **kwargs) -> str:
        """Analysis task."""
        overrides = {"generation_profile": "analysis"}
        overrides.update(kwargs.get("overrides", {}))
        kwargs["overrides"] = overrides
        return self.process(f"Analyze: {text}", stream=False, **kwargs)

    def summarize(self, text: str, **kwargs) -> str:
        """Summarization task."""
        overrides = {"generation_profile": "summarization"}
        overrides.update(kwargs.get("overrides", {}))
        kwargs["overrides"] = overrides
        return self.process(f"Summarize: {text}", stream=False, **kwargs)

    def translate(self, text: str, target_language: str, **kwargs) -> str:
        """Translation task."""
        overrides = {"generation_profile": "translation"}
        overrides.update(kwargs.get("overrides", {}))
        kwargs["overrides"] = overrides
        return self.process(f"Translate to {target_language}: {text}", stream=False, **kwargs)


# CLI Entry Point
def main():
    """Main CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="ThinkFrame AI")
    parser.add_argument("--config", type=Path, help="Config file path")
    parser.add_argument("--prompt", type=str, help="Single prompt to process")
    parser.add_argument("--stream", action="store_true", help="Stream output")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--model", type=str, help="Override model")
    parser.add_argument("--profile", type=str, help="Generation profile")
    parser.add_argument("--export-dashboard", type=Path, help="Export dashboard to file")
    parser.add_argument("--export-feedback", type=Path, help="Export feedback for fine-tuning")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if args.model:
        config.inference.default_model = args.model

    # Initialize
    ai = ThinkFrameAI(config)
    ai.start()

    try:
        if args.export_dashboard:
            ai.export_dashboard(args.export_dashboard)
            print(f"Dashboard exported to {args.export_dashboard}")
            return

        if args.export_feedback:
            count = ai.export_feedback(args.export_feedback)
            print(f"Exported {count} feedback examples to {args.export_feedback}")
            return

        if args.prompt:
            # Single prompt
            overrides = {}
            if args.profile:
                overrides["generation_profile"] = args.profile

            if args.stream:
                for chunk in ai.process(args.prompt, stream=True, overrides=overrides):
                    print(chunk.text, end="", flush=True)
                print()
            else:
                response = ai.process(args.prompt, stream=False, overrides=overrides)
                print(response)
            return

        if args.interactive:
            # Interactive mode
            print("ThinkFrame AI - Interactive Mode")
            print("Commands: /exit, /stop, /pause, /resume, /regenerate, /status, /help")
            print()

            while True:
                try:
                    user_input = input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break

                if not user_input:
                    continue

                # Handle commands
                if user_input == "/exit":
                    break
                elif user_input == "/stop":
                    ai.stop_generation()
                    print("[Stopped]")
                    continue
                elif user_input == "/pause":
                    ai.pause_generation()
                    print("[Paused]")
                    continue
                elif user_input == "/resume":
                    ai.resume_generation()
                    print("[Resumed]")
                    continue
                elif user_input == "/regenerate":
                    print("[Regenerating...]")
                    for chunk in ai.regenerate():
                        print(chunk.text, end="", flush=True)
                    print()
                    continue
                elif user_input == "/status":
                    status = ai.get_status()
                    print(json.dumps(status, indent=2))
                    continue
                elif user_input == "/help":
                    print("Commands: /exit, /stop, /pause, /resume, /regenerate, /status, /help")
                    continue

                # Process input
                overrides = {}
                if args.profile:
                    overrides["generation_profile"] = args.profile

                if args.stream:
                    for chunk in ai.process(user_input, stream=True, overrides=overrides):
                        print(chunk.text, end="", flush=True)
                    print()
                else:
                    response = ai.process(user_input, stream=False, overrides=overrides)
                    print(response)

    finally:
        ai.shutdown()


if __name__ == "__main__":
    main()
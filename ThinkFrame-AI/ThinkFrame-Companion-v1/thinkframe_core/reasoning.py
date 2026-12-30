"""
Advanced Reasoning Orchestration for ThinkFrame AI.

Implements adaptive internal task processing:
- Simple requests: direct answer
- Moderate complexity: structured processing with tools
- Complex requests: multi-step decomposition with verification
"""

from __future__ import annotations
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from .intent import IntentAnalysis, IntentCategory, DifficultyLevel
from .models import ModelManager, InferenceResult
from .prompt import PromptEngine
from .routing import ModelRouter, RoutingDecision
from .config import Config


class ReasoningPhase(Enum):
    UNDERSTAND = "understand"
    DECOMPOSE = "decompose"
    GATHER_EVIDENCE = "gather_evidence"
    PROCESS = "process"
    VERIFY = "verify"
    REFINE = "refine"
    FINALIZE = "finalize"


class TaskComplexity(Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


@dataclass
class Subproblem:
    id: str
    description: str
    dependencies: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)
    expected_output: str = ""
    result: Optional[str] = None
    completed: bool = False


@dataclass
class ReasoningStep:
    phase: ReasoningPhase
    description: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    duration_ms: float
    model_used: str


@dataclass
class ReasoningResult:
    final_answer: str
    steps: List[ReasoningStep]
    subproblems: List[Subproblem]
    total_duration_ms: float
    models_used: List[str]
    confidence: float
    verification_passed: bool
    corrections_applied: int


class Tool(ABC):
    """Base class for tools used during reasoning."""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @abstractmethod
    def execute(self, params: Dict[str, Any]) -> Any:
        pass


class CalculatorTool(Tool):
    """Deterministic calculator for mathematical operations."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "Perform exact arithmetic calculations"

    def execute(self, params: Dict[str, Any]) -> Any:
        from thinkframe_core import calculate
        expr = params.get("expression", "")
        try:
            result = calculate(expr)
            return {"result": result, "error": None}
        except Exception as e:
            return {"result": None, "error": str(e)}


class WebSearchTool(Tool):
    """Web search tool for fact retrieval."""

    def __init__(self, search_func: Callable[[str], List[Dict]]):
        self._search_func = search_func

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for current information"

    def execute(self, params: Dict[str, Any]) -> Any:
        query = params.get("query", "")
        max_results = params.get("max_results", 5)
        try:
            results = self._search_func(query)[:max_results]
            return {"results": results, "error": None}
        except Exception as e:
            return {"results": [], "error": str(e)}


class CodeExecutionTool(Tool):
    """Safe code execution for verification."""

    def __init__(self, allowed_imports: List[str] = None):
        self.allowed_imports = allowed_imports or [
            "math", "statistics", "fractions", "decimal",
            "itertools", "collections", "datetime", "json",
            "re", "string", "random", "hashlib"
        ]

    @property
    def name(self) -> str:
        return "code_execution"

    @property
    def description(self) -> str:
        return "Execute Python code for verification"

    def execute(self, params: Dict[str, Any]) -> Any:
        code = params.get("code", "")
        # Basic safety check - only allow whitelisted imports
        # In production, use a proper sandbox
        try:
            # This is a simplified version - real implementation would use subprocess with timeout
            local_vars = {}
            exec(code, {"__builtins__": {}}, local_vars)
            return {"result": local_vars, "error": None}
        except Exception as e:
            return {"result": None, "error": str(e)}


class DocumentRetrievalTool(Tool):
    """Document retrieval tool for RAG."""

    def __init__(self, retrieve_func: Callable[[str], List[Dict]]):
        self._retrieve_func = retrieve_func

    @property
    def name(self) -> str:
        return "document_retrieval"

    @property
    def description(self) -> str:
        return "Retrieve relevant document passages"

    def execute(self, params: Dict[str, Any]) -> Any:
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        try:
            results = self._retrieve_func(query)[:top_k]
            return {"results": results, "error": None}
        except Exception as e:
            return {"results": [], "error": str(e)}


class ReasoningOrchestrator:
    """
    Orchestrates multi-step reasoning for complex tasks.
    Adapts processing depth based on task complexity.
    """

    MAX_STEPS = 10
    MAX_SUBPROBLEMS = 8
    MAX_CORRECTION_ATTEMPTS = 2

    def __init__(
        self,
        config: Config,
        model_manager: ModelManager,
        prompt_engine: PromptEngine,
        model_router: ModelRouter,
        tools: Optional[Dict[str, Tool]] = None,
    ):
        self.config = config
        self.model_manager = model_manager
        self.prompt_engine = prompt_engine
        self.model_router = model_router
        self.tools = tools or {}
        self._step_callback: Optional[Callable[[ReasoningStep], None]] = None

    def set_step_callback(self, callback: Callable[[ReasoningStep], None]) -> None:
        """Set callback for step-by-step progress updates."""
        self._step_callback = callback

    def process(
        self,
        user_message: str,
        analysis: IntentAnalysis,
        conversation_history: List[Dict[str, str]] = None,
        context_data: Dict[str, Any] = None,
    ) -> ReasoningResult:
        """
        Process a request through the reasoning pipeline.

        Args:
            user_message: Original user message
            analysis: Intent analysis result
            conversation_history: Previous conversation turns
            context_data: Additional context (search results, documents, etc.)

        Returns:
            ReasoningResult with final answer and metadata
        """
        start_time = time.time()
        steps = []
        models_used = set()

        # Determine complexity
        complexity = self._assess_complexity(analysis)

        # Route to appropriate model
        routing_decision = self.model_router.route(analysis)
        models_used.add(routing_decision.model_name)

        if complexity == TaskComplexity.SIMPLE:
            # Direct processing
            result = self._process_simple(
                user_message, analysis, routing_decision, conversation_history, context_data, steps
            )
        elif complexity == TaskComplexity.MODERATE:
            # Structured processing with tools
            result = self._process_moderate(
                user_message, analysis, routing_decision, conversation_history, context_data, steps
            )
        else:
            # Complex multi-step reasoning
            result = self._process_complex(
                user_message, analysis, routing_decision, conversation_history, context_data, steps
            )

        # Verification
        verification_passed, corrections = self._verify_result(
            result, analysis, routing_decision, steps, models_used
        )

        total_duration = (time.time() - start_time) * 1000

        return ReasoningResult(
            final_answer=result,
            steps=steps,
            subproblems=[],  # Filled in for complex tasks
            total_duration_ms=total_duration,
            models_used=list(models_used),
            confidence=0.9 if verification_passed else 0.6,
            verification_passed=verification_passed,
            corrections_applied=corrections,
        )

    def _assess_complexity(self, analysis: IntentAnalysis) -> TaskComplexity:
        """Assess task complexity based on intent and difficulty."""
        if analysis.technical_difficulty in (DifficultyLevel.COMPLEX, DifficultyLevel.EXPERT):
            return TaskComplexity.COMPLEX
        elif analysis.technical_difficulty == DifficultyLevel.MODERATE:
            return TaskComplexity.MODERATE
        elif analysis.primary_intent.category in (
            IntentCategory.CODE_GENERATION,
            IntentCategory.DEBUGGING,
            IntentCategory.SOFTWARE_DEVELOPMENT,
            IntentCategory.LOGICAL_REASONING,
            IntentCategory.MATHEMATICS,
        ):
            return TaskComplexity.MODERATE
        elif len(analysis.secondary_intents) > 1 or analysis.required_tools:
            return TaskComplexity.MODERATE
        return TaskComplexity.SIMPLE

    def _process_simple(
        self,
        user_message: str,
        analysis: IntentAnalysis,
        routing: RoutingDecision,
        history: List[Dict[str, str]],
        context: Dict[str, Any],
        steps: List[ReasoningStep],
    ) -> str:
        """Process simple requests directly."""
        step_start = time.time()

        # Build prompt
        system_prompt = self.prompt_engine.build_system_prompt(analysis)
        user_prompt = self.prompt_engine.build_user_prompt(user_message, analysis, context)

        # Generate response
        inference_result = self.model_manager.infer_text(
            prompt=self._format_prompt(system_prompt, user_prompt, history),
            model_key=routing.model_type.value,
            profile=self.config.get_generation_profile(routing.generation_profile),
        )

        step = ReasoningStep(
            phase=ReasoningPhase.PROCESS,
            description="Direct answer generation",
            input_data={"model": routing.model_name, "prompt_length": len(user_prompt)},
            output_data={"tokens": inference_result.tokens_generated, "finish_reason": inference_result.finish_reason},
            duration_ms=(time.time() - step_start) * 1000,
            model_used=routing.model_name,
        )
        steps.append(step)
        self._notify_step(step)

        return inference_result.text

    def _process_moderate(
        self,
        user_message: str,
        analysis: IntentAnalysis,
        routing: RoutingDecision,
        history: List[Dict[str, str]],
        context: Dict[str, Any],
        steps: List[ReasoningStep],
    ) -> str:
        """Process moderate complexity requests with tool use."""
        # Identify requirements
        step_start = time.time()
        requirements = self._identify_requirements(user_message, analysis)
        step = ReasoningStep(
            phase=ReasoningPhase.UNDERSTAND,
            description="Identify requirements and needed tools",
            input_data={"message": user_message[:200]},
            output_data={"requirements": requirements, "tools_needed": analysis.required_tools},
            duration_ms=(time.time() - step_start) * 1000,
            model_used=routing.model_name,
        )
        steps.append(step)
        self._notify_step(step)

        # Gather evidence using tools
        evidence = {}
        for tool_name in analysis.required_tools:
            if tool_name in self.tools:
                tool_start = time.time()
                tool = self.tools[tool_name]
                # Determine tool parameters from requirements
                params = self._prepare_tool_params(tool_name, requirements, user_message)
                tool_result = tool.execute(params)
                evidence[tool_name] = tool_result

                step = ReasoningStep(
                    phase=ReasoningPhase.GATHER_EVIDENCE,
                    description=f"Execute {tool_name}",
                    input_data={"tool": tool_name, "params": params},
                    output_data={"success": tool_result.get("error") is None, "result_keys": list(tool_result.keys())},
                    duration_ms=(time.time() - tool_start) * 1000,
                    model_used=routing.model_name,
                )
                steps.append(step)
                self._notify_step(step)

        # Process with evidence
        step_start = time.time()
        enhanced_context = {**context, **evidence} if context else evidence
        system_prompt = self.prompt_engine.build_system_prompt(analysis)
        user_prompt = self.prompt_engine.build_user_prompt(user_message, analysis, enhanced_context)

        inference_result = self.model_manager.infer_text(
            prompt=self._format_prompt(system_prompt, user_prompt, history),
            model_key=routing.model_type.value,
            profile=self.config.get_generation_profile(routing.generation_profile),
        )

        step = ReasoningStep(
            phase=ReasoningPhase.PROCESS,
            description="Generate answer with evidence",
            input_data={"evidence_sources": list(evidence.keys())},
            output_data={"tokens": inference_result.tokens_generated},
            duration_ms=(time.time() - step_start) * 1000,
            model_used=routing.model_name,
        )
        steps.append(step)
        self._notify_step(step)

        return inference_result.text

    def _process_complex(
        self,
        user_message: str,
        analysis: IntentAnalysis,
        routing: RoutingDecision,
        history: List[Dict[str, str]],
        context: Dict[str, Any],
        steps: List[ReasoningStep],
    ) -> str:
        """Process complex requests with multi-step decomposition."""
        # Decompose into subproblems
        step_start = time.time()
        subproblems = self._decompose_problem(user_message, analysis)
        step = ReasoningStep(
            phase=ReasoningPhase.DECOMPOSE,
            description="Decompose into subproblems",
            input_data={"message": user_message[:200]},
            output_data={"subproblems": [s.description for s in subproblems]},
            duration_ms=(time.time() - step_start) * 1000,
            model_used=routing.model_name,
        )
        steps.append(step)
        self._notify_step(step)

        # Solve subproblems in dependency order
        solved = {}
        for subproblem in subproblems:
            if subproblem.completed:
                continue

            # Check dependencies
            deps_met = all(dep in solved for dep in subproblem.dependencies)
            if not deps_met:
                # Skip for now, will retry
                continue

            # Solve subproblem
            sub_result = self._solve_subproblem(subproblem, solved, analysis, routing, history, context)
            solved[subproblem.id] = sub_result
            subproblem.result = sub_result
            subproblem.completed = True

        # Synthesize final answer
        step_start = time.time()
        final_answer = self._synthesize_answer(user_message, analysis, solved, routing, history)
        step = ReasoningStep(
            phase=ReasoningPhase.FINALIZE,
            description="Synthesize final answer from subproblems",
            input_data={"subproblems_solved": len(solved)},
            output_data={"answer_length": len(final_answer)},
            duration_ms=(time.time() - step_start) * 1000,
            model_used=routing.model_name,
        )
        steps.append(step)
        self._notify_step(step)

        return final_answer

    def _identify_requirements(self, message: str, analysis: IntentAnalysis) -> Dict[str, Any]:
        """Identify what information and tools are needed."""
        return {
            "primary_intent": analysis.primary_intent.category.value,
            "difficulty": analysis.technical_difficulty.value,
            "tools": analysis.required_tools,
            "freshness_needed": analysis.knowledge_freshness_required,
            "output_format": analysis.required_output_format.value,
            "missing_info": analysis.missing_essential_info,
        }

    def _prepare_tool_params(self, tool_name: str, requirements: Dict, message: str) -> Dict[str, Any]:
        """Prepare parameters for tool execution."""
        if tool_name == "calculator":
            # Extract mathematical expressions
            import re
            expressions = re.findall(r'[\d\+\-\*/\(\)\.\^]+', message)
            return {"expression": expressions[0] if expressions else ""}
        elif tool_name == "web_search":
            return {"query": message, "max_results": 5}
        elif tool_name == "document_retrieval":
            return {"query": message, "top_k": 5}
        return {}

    def _decompose_problem(
        self,
        message: str,
        analysis: IntentAnalysis,
    ) -> List[Subproblem]:
        """Decompose complex problem into subproblems."""
        # This is a simplified version - in practice would use LLM to decompose
        subproblems = []

        if analysis.primary_intent.category == IntentCategory.SOFTWARE_DEVELOPMENT:
            subproblems = [
                Subproblem("1", "Analyze requirements and constraints", [], ["analysis"]),
                Subproblem("2", "Design architecture and data models", ["1"], ["design"]),
                Subproblem("3", "Implement core functionality", ["2"], ["code"]),
                Subproblem("4", "Add error handling and validation", ["3"], ["code"]),
                Subproblem("5", "Write tests and documentation", ["3"], ["code"]),
            ]
        elif analysis.primary_intent.category == IntentCategory.DEBUGGING:
            subproblems = [
                Subproblem("1", "Analyze error symptoms and context", [], ["analysis"]),
                Subproblem("2", "Identify potential root causes", ["1"], ["analysis"]),
                Subproblem("3", "Test hypotheses and isolate cause", ["2"], ["code_execution"]),
                Subproblem("4", "Develop and verify fix", ["3"], ["code"]),
            ]
        elif analysis.primary_intent.category == IntentCategory.RESEARCH:
            subproblems = [
                Subproblem("1", "Define research questions and scope", [], ["web_search"]),
                Subproblem("2", "Gather sources and evidence", ["1"], ["web_search", "document_retrieval"]),
                Subproblem("3", "Analyze and synthesize findings", ["2"], ["analysis"]),
                Subproblem("4", "Structure final report", ["3"], ["analysis"]),
            ]
        else:
            # Generic decomposition
            subproblems = [
                Subproblem("1", "Understand the problem fully", [], ["analysis"]),
                Subproblem("2", "Gather necessary information", ["1"], analysis.required_tools),
                Subproblem("3", "Process and analyze", ["2"], ["analysis"]),
                Subproblem("4", "Formulate complete answer", ["3"], ["analysis"]),
            ]

        return subproblems[:self.MAX_SUBPROBLEMS]

    def _solve_subproblem(
        self,
        subproblem: Subproblem,
        solved: Dict[str, str],
        analysis: IntentAnalysis,
        routing: RoutingDecision,
        history: List[Dict[str, str]],
        context: Dict[str, Any],
    ) -> str:
        """Solve a single subproblem."""
        # Build context from solved dependencies
        dep_context = "\n".join(f"{k}: {v}" for k, v in solved.items() if k in subproblem.dependencies)

        # Use tools if needed
        tool_results = {}
        for tool_name in subproblem.required_tools:
            if tool_name in self.tools:
                tool = self.tools[tool_name]
                params = self._prepare_tool_params(tool_name, {"subproblem": subproblem.description}, "")
                tool_results[tool_name] = tool.execute(params)

        # Generate solution
        enhanced_context = {
            **(context or {}),
            "subproblem": subproblem.description,
            "dependencies": dep_context,
            "tool_results": tool_results,
        }

        system_prompt = self.prompt_engine.build_system_prompt(analysis)
        user_prompt = self.prompt_engine.build_user_prompt(
            f"Solve this subproblem: {subproblem.description}",
            analysis,
            enhanced_context,
        )

        inference_result = self.model_manager.infer_text(
            prompt=self._format_prompt(system_prompt, user_prompt, history),
            model_key=routing.model_type.value,
            profile=self.config.get_generation_profile(routing.generation_profile),
        )

        return inference_result.text

    def _synthesize_answer(
        self,
        original_message: str,
        analysis: IntentAnalysis,
        solved: Dict[str, str],
        routing: RoutingDecision,
        history: List[Dict[str, str]],
    ) -> str:
        """Synthesize final answer from solved subproblems."""
        synthesis_context = {
            "original_question": original_message,
            "subproblem_solutions": solved,
        }

        system_prompt = self.prompt_engine.build_system_prompt(analysis)
        user_prompt = self.prompt_engine.build_user_prompt(
            "Synthesize a complete, coherent answer from the subproblem solutions.",
            analysis,
            synthesis_context,
        )

        inference_result = self.model_manager.infer_text(
            prompt=self._format_prompt(system_prompt, user_prompt, history),
            model_key=routing.model_type.value,
            profile=self.config.get_generation_profile(routing.generation_profile),
        )

        return inference_result.text

    def _verify_result(
        self,
        result: str,
        analysis: IntentAnalysis,
        routing: RoutingDecision,
        steps: List[ReasoningStep],
        models_used: Set[str],
    ) -> Tuple[bool, int]:
        """Verify the result for correctness and completeness."""
        if not self.config.verification.enabled:
            return True, 0

        corrections = 0
        max_attempts = self.config.verification.max_correction_attempts

        for attempt in range(max_attempts):
            issues = self._check_result(result, analysis)

            if not issues:
                return True, corrections

            # Try to correct
            corrected = self._attempt_correction(result, issues, analysis, routing, steps, models_used)
            if corrected != result:
                result = corrected
                corrections += 1
            else:
                break

        return len(issues) == 0, corrections

    def _check_result(self, result: str, analysis: IntentAnalysis) -> List[str]:
        """Check result for common issues."""
        issues = []

        # Check for missing requirements
        if analysis.missing_essential_info:
            issues.append(f"Missing essential info: {analysis.missing_essential_info}")

        # Check output format compliance
        if analysis.required_output_format.value == "code" and "```" not in result:
            issues.append("Expected code blocks but none found")

        if analysis.required_output_format.value == "json":
            import json
            try:
                json.loads(result)
            except:
                issues.append("Invalid JSON output")

        # Check for empty result
        if not result.strip():
            issues.append("Empty result")

        # Check for obvious hallucinations (placeholder text)
        placeholders = ["TODO", "FIXME", "placeholder", "your_code_here", "example.com"]
        for ph in placeholders:
            if ph.lower() in result.lower():
                issues.append(f"Placeholder text detected: {ph}")

        return issues

    def _attempt_correction(
        self,
        result: str,
        issues: List[str],
        analysis: IntentAnalysis,
        routing: RoutingDecision,
        steps: List[ReasoningStep],
        models_used: Set[str],
    ) -> str:
        """Attempt to correct identified issues."""
        correction_prompt = f"""The previous answer has issues:
{chr(10).join(f'- {issue}' for issue in issues)}

Please provide a corrected version that addresses all issues.
Previous answer:
{result}"""

        system_prompt = self.prompt_engine.build_system_prompt(analysis)
        user_prompt = self.prompt_engine.build_user_prompt(correction_prompt, analysis, {})

        inference_result = self.model_manager.infer_text(
            prompt=self._format_prompt(system_prompt, user_prompt, []),
            model_key=routing.model_type.value,
            profile=self.config.get_generation_profile(routing.generation_profile),
        )

        return inference_result.text

    def _format_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        history: List[Dict[str, str]] = None,
    ) -> str:
        """Format prompt for model input."""
        parts = [f"<|system|>\n{system_prompt}"]

        if history:
            for turn in history[-4:]:  # Last 4 turns
                role = turn.get("role", "user")
                content = turn.get("content", "")
                parts.append(f"<|{role}|>\n{content}")

        parts.append(f"<|user|>\n{user_prompt}")
        parts.append("<|assistant|>\n")

        return "\n".join(parts)

    def _notify_step(self, step: ReasoningStep) -> None:
        """Notify callback of step completion."""
        if self._step_callback:
            try:
                self._step_callback(step)
            except Exception:
                pass  # Don't let callback errors break reasoning
"""
Model management for ThinkFrame AI using llama.cpp.
Supports Ministral 3B Instruct, Ministral 3B Reasoning, Vision, Embeddings, and Stable Diffusion.
"""

from __future__ import annotations
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

try:
    import llama_cpp
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    llama_cpp = None

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

from .config import Config, GenerationProfile


@dataclass
class ModelInfo:
    name: str
    path: str
    type: str  # "instruct", "reasoning", "vision", "embedding", "diffusion"
    loaded: bool = False
    vram_usage_mb: float = 0.0
    context_size: int = 4096


@dataclass
class InferenceResult:
    text: str
    tokens_generated: int
    generation_time: float
    tokens_per_second: float
    model_used: str
    finish_reason: str
    thinking_time: float = 0.0


class ModelManager:
    """
    Manages loading, inference, and resource allocation for all models.
    Optimized for RTX 3050 4GB VRAM.
    """

    def __init__(self, config: Config):
        self.config = config
        self._models: Dict[str, Any] = {}
        self._model_info: Dict[str, ModelInfo] = {}
        self._lock = threading.RLock()
        self._current_model: Optional[str] = None
        self._embedding_model = None
        self._diffusion_pipe = None

        # Initialize model info
        self._init_model_info()

    def _init_model_info(self) -> None:
        models_config = self.config.models
        self._model_info = {
            "instruct": ModelInfo(
                name="Ministral-3B-Instruct",
                path=models_config.instruct_path,
                type="instruct",
                context_size=self.config.inference.default_context,
            ),
            "reasoning": ModelInfo(
                name="Ministral-3B-Reasoning",
                path=models_config.reasoning_path,
                type="reasoning",
                context_size=self.config.inference.max_context,
            ),
            "vision": ModelInfo(
                name="Ministral-3B-Vision",
                path=models_config.instruct_path,  # Uses instruct model with projector
                type="vision",
                context_size=self.config.inference.default_context,
            ),
            "embedding": ModelInfo(
                name="all-MiniLM-L6-v2",
                path=models_config.embedding_model,
                type="embedding",
            ),
            "diffusion": ModelInfo(
                name="Stable Diffusion 1.5",
                path=models_config.stable_diffusion_path,
                type="diffusion",
            ),
        }

    def load_model(self, model_key: str, force_reload: bool = False) -> bool:
        """Load a model into memory."""
        with self._lock:
            if model_key in self._models and not force_reload:
                self._model_info[model_key].loaded = True
                return True

            info = self._model_info.get(model_key)
            if not info:
                raise ValueError(f"Unknown model: {model_key}")

            if not Path(info.path).exists():
                raise FileNotFoundError(f"Model not found: {info.path}")

            try:
                if info.type in ("instruct", "reasoning"):
                    self._load_llama_model(model_key, info)
                elif info.type == "vision":
                    self._load_vision_model(model_key, info)
                elif info.type == "embedding":
                    self._load_embedding_model(model_key, info)
                elif info.type == "diffusion":
                    self._load_diffusion_model(model_key, info)

                info.loaded = True
                self._current_model = model_key
                return True

            except Exception as e:
                info.loaded = False
                raise RuntimeError(f"Failed to load {model_key}: {e}")

    def _load_llama_model(self, model_key: str, info: ModelInfo) -> None:
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed. Run: pip install llama-cpp-python")

        # Calculate GPU layers based on VRAM
        gpu_layers = self.config.inference.gpu_layers
        if gpu_layers == -1:
            gpu_layers = 999  # Full offload

        self._models[model_key] = llama_cpp.Llama(
            model_path=info.path,
            n_gpu_layers=gpu_layers,
            n_ctx=info.context_size,
            n_batch=self.config.inference.batch_size,
            n_threads=self.config.inference.cpu_threads,
            flash_attn=self.config.inference.flash_attention,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )

    def _load_vision_model(self, model_key: str, info: ModelInfo) -> None:
        if not LLAMA_CPP_AVAILABLE:
            raise RuntimeError("llama-cpp-python not installed")

        projector_path = self.config.models.vision_projector_path
        if not Path(projector_path).exists():
            raise FileNotFoundError(f"Vision projector not found: {projector_path}")

        gpu_layers = self.config.inference.gpu_layers
        if gpu_layers == -1:
            gpu_layers = 999

        self._models[model_key] = llama_cpp.Llama(
            model_path=info.path,
            clip_model_path=projector_path,
            n_gpu_layers=gpu_layers,
            n_ctx=info.context_size,
            n_batch=self.config.inference.batch_size,
            n_threads=self.config.inference.cpu_threads,
            flash_attn=self.config.inference.flash_attention,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )

    def _load_embedding_model(self, model_key: str, info: ModelInfo) -> None:
        # Use sentence-transformers for embeddings
        try:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(info.path)
            self._models[model_key] = self._embedding_model
        except ImportError:
            raise RuntimeError("sentence-transformers not installed. Run: pip install sentence-transformers")

    def _load_diffusion_model(self, model_key: str, info: ModelInfo) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed. Run: pip install torch")

        try:
            from diffusers import StableDiffusionPipeline
            import torch

            self._diffusion_pipe = StableDiffusionPipeline.from_pretrained(
                info.path,
                torch_dtype=torch.float16,
                use_safetensors=True,
                local_files_only=True,
            )
            self._diffusion_pipe.to("cuda")
            self._diffusion_pipe.enable_attention_slicing()
            self._models[model_key] = self._diffusion_pipe
        except ImportError:
            raise RuntimeError("diffusers not installed. Run: pip install diffusers accelerate")

    def unload_model(self, model_key: str) -> bool:
        """Unload a model from memory."""
        with self._lock:
            if model_key in self._models:
                del self._models[model_key]
                if model_key in self._model_info:
                    self._model_info[model_key].loaded = False
                if self._current_model == model_key:
                    self._current_model = None
                return True
            return False

    def unload_all(self) -> None:
        """Unload all models."""
        with self._lock:
            self._models.clear()
            for info in self._model_info.values():
                info.loaded = False
            self._current_model = None
            self._embedding_model = None
            self._diffusion_pipe = None

    def get_model(self, model_key: str) -> Any:
        """Get a loaded model, loading it if necessary."""
        with self._lock:
            if model_key not in self._models:
                self.load_model(model_key)
            return self._models[model_key]

    @contextmanager
    def use_model(self, model_key: str) -> Generator[Any, None, None]:
        """Context manager for using a model with automatic cleanup."""
        model = self.get_model(model_key)
        try:
            yield model
        finally:
            # Keep model loaded for reuse
            pass

    def infer_text(
        self,
        prompt: str,
        model_key: str = "instruct",
        profile: Optional[GenerationProfile] = None,
        max_tokens: Optional[int] = None,
        stop_sequences: Optional[List[str]] = None,
        stream: bool = False,
    ) -> Union[InferenceResult, Generator[str, None, None]]:
        """Run text inference on a language model."""
        if model_key not in ("instruct", "reasoning", "vision"):
            raise ValueError(f"Model {model_key} does not support text generation")

        model = self.get_model(model_key)
        profile = profile or self.config.get_generation_profile("factual")
        max_tokens = max_tokens or profile.max_tokens

        start_time = time.time()
        thinking_time = 0.0

        if stream:
            return self._stream_inference(model, prompt, profile, max_tokens, stop_sequences, start_time)

        # Non-streaming inference
        response = model(
            prompt,
            max_tokens=max_tokens,
            temperature=profile.temperature,
            top_p=profile.top_p,
            top_k=profile.top_k,
            repeat_penalty=profile.repeat_penalty,
            stop=stop_sequences,
            echo=False,
        )

        generation_time = time.time() - start_time
        text = response["choices"][0]["text"]
        tokens = response["usage"]["completion_tokens"]

        return InferenceResult(
            text=text,
            tokens_generated=tokens,
            generation_time=generation_time,
            tokens_per_second=tokens / generation_time if generation_time > 0 else 0,
            model_used=self._model_info[model_key].name,
            finish_reason=response["choices"][0].get("finish_reason", "stop"),
            thinking_time=thinking_time,
        )

    def _stream_inference(
        self,
        model: Any,
        prompt: str,
        profile: GenerationProfile,
        max_tokens: int,
        stop_sequences: Optional[List[str]],
        start_time: float,
    ) -> Generator[str, None, None]:
        """Stream inference tokens."""
        stream = model(
            prompt,
            max_tokens=max_tokens,
            temperature=profile.temperature,
            top_p=profile.top_p,
            top_k=profile.top_k,
            repeat_penalty=profile.repeat_penalty,
            stop=stop_sequences,
            stream=True,
        )

        for chunk in stream:
            if chunk["choices"][0]["text"]:
                yield chunk["choices"][0]["text"]

    def infer_vision(
        self,
        prompt: str,
        images: List[bytes],
        profile: Optional[GenerationProfile] = None,
        max_tokens: Optional[int] = None,
    ) -> InferenceResult:
        """Run vision inference with images."""
        model = self.get_model("vision")
        profile = profile or self.config.get_generation_profile("factual")
        max_tokens = max_tokens or profile.max_tokens

        # Convert images to base64 for llama.cpp
        import base64
        image_data = [base64.b64encode(img).decode() for img in images]

        start_time = time.time()

        response = model(
            prompt,
            images=image_data,
            max_tokens=max_tokens,
            temperature=profile.temperature,
            top_p=profile.top_p,
            top_k=profile.top_k,
            repeat_penalty=profile.repeat_penalty,
        )

        generation_time = time.time() - start_time
        text = response["choices"][0]["text"]
        tokens = response["usage"]["completion_tokens"]

        return InferenceResult(
            text=text,
            tokens_generated=tokens,
            generation_time=generation_time,
            tokens_per_second=tokens / generation_time if generation_time > 0 else 0,
            model_used=self._model_info["vision"].name,
            finish_reason=response["choices"][0].get("finish_reason", "stop"),
        )

    def embed_text(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """Generate embeddings for text(s)."""
        model = self.get_model("embedding")
        if isinstance(texts, str):
            texts = [texts]

        embeddings = model.encode(texts, batch_size=self.config.memory.embedding_batch_size)
        return embeddings.tolist()

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 20,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
    ) -> bytes:
        """Generate an image using Stable Diffusion."""
        pipe = self.get_model("diffusion")

        import torch
        generator = torch.Generator(device="cuda").manual_seed(seed) if seed else None

        with torch.autocast("cuda"):
            image = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]

        # Convert to bytes
        import io
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    def get_model_status(self) -> Dict[str, Dict[str, Any]]:
        """Get status of all models."""
        with self._lock:
            status = {}
            for key, info in self._model_info.items():
                status[key] = {
                    "name": info.name,
                    "type": info.type,
                    "path": info.path,
                    "loaded": info.loaded,
                    "context_size": info.context_size,
                    "vram_usage_mb": info.vram_usage_mb,
                    "exists": Path(info.path).exists(),
                }
            return status

    def estimate_vram_usage(self, model_key: str) -> float:
        """Estimate VRAM usage for a model in MB."""
        info = self._model_info.get(model_key)
        if not info:
            return 0.0

        # Rough estimates for Q4_K_M quantized models
        estimates = {
            "instruct": 2200,    # ~2.2 GB for 3B Q4_K_M
            "reasoning": 2200,
            "vision": 2500,      # + projector
            "embedding": 100,    # Small model
            "diffusion": 2000,   # SD 1.5 FP16
        }
        return estimates.get(model_key, 0.0)

    def can_load_simultaneously(self, model_keys: List[str]) -> bool:
        """Check if multiple models can fit in VRAM simultaneously."""
        total_vram = sum(self.estimate_vram_usage(k) for k in model_keys)
        # RTX 3050 4GB = ~3800 MB usable after OS
        return total_vram <= 3500

    def get_optimal_model_for_task(self, task_type: str, complexity: str = "auto") -> str:
        """Determine the best model for a given task."""
        # Task type routing
        if task_type in ("vision", "image_understanding", "screenshot_analysis"):
            return "vision"
        elif task_type in ("embedding", "semantic_search", "retrieval"):
            return "embedding"
        elif task_type in ("image_generation", "diffusion"):
            return "diffusion"
        elif task_type in ("reasoning", "complex_coding", "mathematics", "debugging", "architecture"):
            return "reasoning"
        elif task_type in ("general", "conversation", "summarization", "translation", "creative_writing"):
            return "instruct"
        else:
            # Default to instruct for unknown tasks
            return "instruct"
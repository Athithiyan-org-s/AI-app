"""
GPU and Inference Optimization for ThinkFrame AI.

Optimized for RTX 3050 4GB VRAM with sequential model loading,
VRAM monitoring, idle unloading, and cancellation support.
"""

from __future__ import annotations
import gc
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Generator
from .config import Config


class ModelState(Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    ERROR = "error"


@dataclass
class VRAMStats:
    total_mb: int
    used_mb: int
    free_mb: int
    usage_percent: float
    timestamp: float = field(default_factory=time.time)

    @property
    def available_for_model(self) -> int:
        """VRAM available for new model (keep 500MB reserve)."""
        return max(0, self.free_mb - 500)


@dataclass
class ModelInfo:
    name: str
    path: Path
    estimated_vram_mb: int
    state: ModelState = ModelState.UNLOADED
    instance: Any = None
    last_used: float = 0
    load_time: float = 0


class VRAMMonitor:
    """Monitor VRAM usage via nvidia-smi or pynvml."""

    def __init__(self):
        self._pynvml_available = False
        self._init_pynvml()

    def _init_pynvml(self) -> None:
        try:
            import pynvml
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._pynvml_available = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._pynvml_available = False

    def get_stats(self) -> VRAMStats:
        """Get current VRAM statistics."""
        if self._pynvml_available:
            try:
                mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                return VRAMStats(
                    total_mb=mem.total // (1024 * 1024),
                    used_mb=mem.used // (1024 * 1024),
                    free_mb=mem.free // (1024 * 1024),
                    usage_percent=(mem.used / mem.total) * 100,
                )
            except Exception:
                pass

        # Fallback: try nvidia-smi
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                total, used, free = map(int, result.stdout.strip().split(","))
                return VRAMStats(
                    total_mb=total,
                    used_mb=used,
                    free_mb=free,
                    usage_percent=(used / total) * 100,
                )
        except Exception:
            pass

        # Default fallback for RTX 3050 4GB
        return VRAMStats(
            total_mb=4096,
            used_mb=0,
            free_mb=4096,
            usage_percent=0,
        )

    def can_load_model(self, required_mb: int, reserve_mb: int = 500) -> bool:
        """Check if model can fit in VRAM."""
        stats = self.get_stats()
        return stats.available_for_model >= required_mb


class ModelRegistry:
    """Registry of available models with VRAM estimates."""

    # VRAM estimates for different models (in MB) with llama.cpp quantization
    MODEL_ESTIMATES = {
        "ministral-3b-instruct": {
            "q4_k_m": 2200,
            "q5_k_m": 2600,
            "q8_0": 3400,
        },
        "ministral-3b-reasoning": {
            "q4_k_m": 2200,
            "q5_k_m": 2600,
            "q8_0": 3400,
        },
        "mmproj-f16": {
            "default": 800,
        },
        "all-minilm-l6-v2": {
            "default": 100,
        },
        "stable-diffusion-1.5": {
            "fp16": 2000,
            "fp32": 3500,
        },
    }

    def __init__(self, models_dir: Path):
        self.models_dir = models_dir
        self._models: Dict[str, ModelInfo] = {}
        self._discover_models()

    def _discover_models(self) -> None:
        """Discover available model files."""
        if not self.models_dir.exists():
            return

        for model_file in self.models_dir.rglob("*.gguf"):
            self._register_gguf(model_file)

        for model_file in self.models_dir.rglob("*.bin"):
            if "mmproj" in model_file.name.lower():
                self._register_mmproj(model_file)

        for model_dir in self.models_dir.iterdir():
            if model_dir.is_dir() and (model_dir / "model.safetensors").exists():
                self._register_diffusers(model_dir)

    def _register_gguf(self, path: Path) -> None:
        name = path.stem.lower()
        for model_key, variants in self.MODEL_ESTIMATES.items():
            if model_key in name:
                for quant, vram in variants.items():
                    if quant in name:
                        self._models[model_key] = ModelInfo(
                            name=model_key,
                            path=path,
                            estimated_vram_mb=vram,
                        )
                        return
                # Default to q4_k_m
                self._models[model_key] = ModelInfo(
                    name=model_key,
                    path=path,
                    estimated_vram_mb=variants.get("q4_k_m", 2200),
                )
                return

    def _register_mmproj(self, path: Path) -> None:
        self._models["mmproj-f16"] = ModelInfo(
            name="mmproj-f16",
            path=path,
            estimated_vram_mb=800,
        )

    def _register_diffusers(self, path: Path) -> None:
        self._models["stable-diffusion-1.5"] = ModelInfo(
            name="stable-diffusion-1.5",
            path=path,
            estimated_vram_mb=2000,
        )

    def get_model(self, name: str) -> Optional[ModelInfo]:
        return self._models.get(name)

    def list_models(self) -> List[ModelInfo]:
        return list(self._models.values())

    def estimate_vram(self, model_name: str, quantization: str = "q4_k_m") -> int:
        variants = self.MODEL_ESTIMATES.get(model_name, {})
        return variants.get(quantization, variants.get("default", 2000))


class SequentialModelLoader:
    """
    Load models sequentially to fit within VRAM constraints.
    Unloads unused models automatically.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        monitor: VRAMMonitor,
        config: Config,
    ):
        self.registry = registry
        self.monitor = monitor
        self.config = config
        self._loaded_models: Dict[str, ModelInfo] = {}
        self._lock = threading.RLock()
        self._idle_timer: Optional[threading.Timer] = None
        self._idle_timeout = config.inference.idle_unload_seconds

    @contextmanager
    def load_model(self, model_name: str) -> Generator[Any, None, None]:
        """
        Context manager for loading a model.
        Automatically handles VRAM management and unloading.
        """
        model_info = self.registry.get_model(model_name)
        if not model_info:
            raise ValueError(f"Model not found: {model_name}")

        with self._lock:
            # Ensure VRAM space
            self._ensure_vram_space(model_info.estimated_vram_mb)

            # Load model if not already loaded
            if model_info.state != ModelState.LOADED:
                model_info = self._load_model(model_info)

            model_info.last_used = time.time()
            self._loaded_models[model_name] = model_info
            self._reset_idle_timer()

        try:
            yield model_info.instance
        finally:
            with self._lock:
                model_info.last_used = time.time()
                self._reset_idle_timer()

    def _ensure_vram_space(self, required_mb: int) -> None:
        """Free VRAM by unloading least recently used models."""
        stats = self.monitor.get_stats()

        while stats.available_for_model < required_mb and self._loaded_models:
            # Find LRU model
            lru_name = min(
                self._loaded_models.keys(),
                key=lambda k: self._loaded_models[k].last_used
            )
            self._unload_model(lru_name)
            stats = self.monitor.get_stats()

        if stats.available_for_model < required_mb:
            raise RuntimeError(
                f"Insufficient VRAM: need {required_mb}MB, "
                f"available {stats.available_for_model}MB"
            )

    def _load_model(self, model_info: ModelInfo) -> ModelInfo:
        """Load model into memory."""
        model_info.state = ModelState.LOADING
        start_time = time.time()

        try:
            if model_info.name in ["ministral-3b-instruct", "ministral-3b-reasoning"]:
                model_info.instance = self._load_llama_cpp(model_info.path)
            elif model_info.name == "mmproj-f16":
                model_info.instance = self._load_mmproj(model_info.path)
            elif model_info.name == "all-minilm-l6-v2":
                model_info.instance = self._load_embeddings(model_info.path)
            elif model_info.name == "stable-diffusion-1.5":
                model_info.instance = self._load_diffusers(model_info.path)
            else:
                raise ValueError(f"Unknown model type: {model_info.name}")

            model_info.state = ModelState.LOADED
            model_info.load_time = time.time() - start_time
            return model_info

        except Exception as e:
            model_info.state = ModelState.ERROR
            raise RuntimeError(f"Failed to load {model_info.name}: {e}")

    def _load_llama_cpp(self, path: Path) -> Any:
        from llama_cpp import Llama
        return Llama(
            model_path=str(path),
            n_ctx=self.config.inference.n_ctx,
            n_gpu_layers=self.config.inference.n_gpu_layers,
            n_threads=self.config.inference.n_threads,
            verbose=False,
        )

    def _load_mmproj(self, path: Path) -> Any:
        from llama_cpp import Llama
        return Llama(
            model_path=str(path),
            n_gpu_layers=self.config.inference.n_gpu_layers,
            verbose=False,
        )

    def _load_embeddings(self, path: Path) -> Any:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(str(path))

    def _load_diffusers(self, path: Path) -> Any:
        from diffusers import StableDiffusionPipeline
        import torch
        pipe = StableDiffusionPipeline.from_pretrained(
            str(path),
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        pipe.enable_attention_slicing()
        return pipe

    def _unload_model(self, model_name: str) -> bool:
        """Unload a model from memory."""
        if model_name not in self._loaded_models:
            return False

        model_info = self._loaded_models[model_name]
        model_info.state = ModelState.UNLOADING

        try:
            # Clear model instance
            model_info.instance = None
            model_info.state = ModelState.UNLOADED

            # Force garbage collection
            gc.collect()

            # Clear CUDA cache if available
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            del self._loaded_models[model_name]
            return True

        except Exception:
            model_info.state = ModelState.ERROR
            return False

    def _reset_idle_timer(self) -> None:
        """Reset idle unload timer."""
        if self._idle_timer:
            self._idle_timer.cancel()

        if self._idle_timeout > 0:
            self._idle_timer = threading.Timer(
                self._idle_timeout,
                self._idle_unload_all
            )
            self._idle_timer.daemon = True
            self._idle_timer.start()

    def _idle_unload_all(self) -> None:
        """Unload all models after idle timeout."""
        with self._lock:
            for name in list(self._loaded_models.keys()):
                self._unload_model(name)

    def unload_all(self) -> None:
        """Manually unload all models."""
        with self._lock:
            self._idle_unload_all()

    def get_loaded_models(self) -> List[str]:
        """Get list of currently loaded model names."""
        with self._lock:
            return list(self._loaded_models.keys())

    def is_loaded(self, model_name: str) -> bool:
        """Check if model is currently loaded."""
        with self._lock:
            return model_name in self._loaded_models


class InferenceOptimizer:
    """Optimize inference parameters for RTX 3050 4GB."""

    @staticmethod
    def get_optimal_params(model_name: str, task_type: str, vram_stats: VRAMStats) -> Dict[str, Any]:
        """Get optimal inference parameters based on model and available VRAM."""

        # Base parameters for 4GB VRAM
        base_params = {
            "n_ctx": 4096,
            "n_batch": 512,
            "n_threads": 4,
            "use_mmap": True,
            "use_mlock": False,
        }

        # Adjust based on VRAM availability
        if vram_stats.free_mb < 1500:
            base_params["n_ctx"] = 2048
            base_params["n_batch"] = 256
        elif vram_stats.free_mb < 2500:
            base_params["n_ctx"] = 3072
            base_params["n_batch"] = 384

        # Task-specific adjustments
        if task_type == "reasoning":
            base_params["n_ctx"] = min(base_params["n_ctx"], 4096)
        elif task_type == "embedding":
            base_params["n_ctx"] = 512
            base_params["n_batch"] = 64

        return base_params

    @staticmethod
    def get_sampling_params(task_type: str, temperature: float = None) -> Dict[str, Any]:
        """Get optimal sampling parameters per task type."""

        defaults = {
            "creative": {"temperature": 0.8, "top_p": 0.95, "top_k": 40},
            "coding": {"temperature": 0.1, "top_p": 0.95, "top_k": 20},
            "reasoning": {"temperature": 0.3, "top_p": 0.9, "top_k": 30},
            "factual": {"temperature": 0.0, "top_p": 0.9, "top_k": 10},
            "chat": {"temperature": 0.7, "top_p": 0.9, "top_k": 40},
            "summarization": {"temperature": 0.3, "top_p": 0.9, "top_k": 20},
        }

        params = defaults.get(task_type, defaults["chat"]).copy()

        if temperature is not None:
            params["temperature"] = temperature

        return params


class CancellationToken:
    """Token for cancelling long-running operations."""

    def __init__(self):
        self._cancelled = False
        self._lock = threading.Lock()
        self._callbacks: List[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            for cb in self._callbacks:
                try:
                    cb()
                except Exception:
                    pass

    def register_callback(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def check(self) -> None:
        """Raise exception if cancelled."""
        if self.cancelled:
            raise InterruptedError("Operation cancelled")


@contextmanager
def cancellation_token() -> Generator[CancellationToken, None, None]:
    """Context manager for cancellation token."""
    token = CancellationToken()
    try:
        yield token
    finally:
        token.cancel()


class GPUOptimizer:
    """Main GPU optimization coordinator."""

    def __init__(self, config: Config, models_dir: Path):
        self.config = config
        self.monitor = VRAMMonitor()
        self.registry = ModelRegistry(models_dir)
        self.loader = SequentialModelLoader(self.registry, self.monitor, config)
        self.optimizer = InferenceOptimizer()

    def get_model(self, model_name: str):
        """Context manager to get a model with automatic VRAM management."""
        return self.loader.load_model(model_name)

    def get_vram_stats(self) -> VRAMStats:
        return self.monitor.get_stats()

    def can_load(self, model_name: str) -> bool:
        model_info = self.registry.get_model(model_name)
        if not model_info:
            return False
        return self.monitor.can_load_model(model_info.estimated_vram_mb)

    def optimize_for_task(self, model_name: str, task_type: str) -> Dict[str, Any]:
        """Get optimized parameters for a task."""
        vram_stats = self.monitor.get_stats()
        base = self.optimizer.get_optimal_params(model_name, task_type, vram_stats)
        sampling = self.optimizer.get_sampling_params(task_type)
        base.update(sampling)
        return base

    def unload_all(self) -> None:
        self.loader.unload_all()

    def get_status(self) -> Dict[str, Any]:
        vram = self.monitor.get_stats()
        return {
            "vram": {
                "total_mb": vram.total_mb,
                "used_mb": vram.used_mb,
                "free_mb": vram.free_mb,
                "usage_percent": vram.usage_percent,
            },
            "loaded_models": self.loader.get_loaded_models(),
            "available_models": [m.name for m in self.registry.list_models()],
        }
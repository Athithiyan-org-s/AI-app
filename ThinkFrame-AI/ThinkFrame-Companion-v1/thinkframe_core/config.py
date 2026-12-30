"""
Configuration management for ThinkFrame AI.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_CONFIG = {
    "models": {
        "instruct_path": "E:/Models/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "reasoning_path": "E:/Models/Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf",
        "vision_projector_path": "E:/Models/mmproj-F16.gguf",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "stable_diffusion_path": "E:/Models/stable-diffusion-v1-5",
    },
    "paths": {
        "models_dir": "E:/Models",
        "data_dir": "./data",
        "cache_dir": "./cache",
        "exports_dir": "./exports"
    },
    "inference": {
        "gpu_layers": -1,
        "cpu_threads": 8,
        "batch_size": 1024,
        "flash_attention": True,
        "kv_cache_quant": "q8_0",
        "max_context": 8192,
        "default_context": 4096,
        "idle_unload_seconds": 300,
    },
    "generation_profiles": {
        "factual": {
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 10,
            "repeat_penalty": 1.1,
            "max_tokens": 2048,
        },
        "creative": {
            "temperature": 0.8,
            "top_p": 0.95,
            "top_k": 40,
            "repeat_penalty": 1.05,
            "max_tokens": 2048,
        },
        "coding": {
            "temperature": 0.3,
            "top_p": 0.95,
            "top_k": 20,
            "repeat_penalty": 1.1,
            "max_tokens": 4096,
        },
        "mathematics": {
            "temperature": 0.1,
            "top_p": 0.9,
            "top_k": 5,
            "repeat_penalty": 1.05,
            "max_tokens": 2048,
        },
        "reasoning": {
            "temperature": 0.4,
            "top_p": 0.9,
            "top_k": 20,
            "repeat_penalty": 1.1,
            "max_tokens": 4096,
        },
        "translation": {
            "temperature": 0.3,
            "top_p": 0.95,
            "top_k": 20,
            "repeat_penalty": 1.1,
            "max_tokens": 2048,
        },
        "summarization": {
            "temperature": 0.3,
            "top_p": 0.9,
            "top_k": 10,
            "repeat_penalty": 1.15,
            "max_tokens": 2048,
        },
        "prompt_generation": {
            "temperature": 0.5,
            "top_p": 0.95,
            "top_k": 30,
            "repeat_penalty": 1.05,
            "max_tokens": 2048,
        },
    },
    "memory": {
        "working_memory_turns": 10,
        "conversation_memory_turns": 50,
        "long_term_memory_limit": 1000,
        "project_memory_limit": 500,
        "semantic_memory_enabled": True,
        "embedding_batch_size": 32,
    },
    "search": {
        "enabled": True,
        "max_results": 10,
        "timeout_seconds": 15,
        "cache_ttl_seconds": 3600,
        "preferred_sources": [
            "official_documentation",
            "technical_standards",
            "rfc_specifications",
            "government_publications",
            "academic_research",
            "original_repositories",
            "manufacturer_docs",
            "trusted_educational",
        ],
    },
    "verification": {
        "enabled": True,
        "max_correction_attempts": 2,
        "check_factual_claims": True,
        "check_calculations": True,
        "check_code_completeness": True,
        "check_format_validity": True,
    },
    "multilingual": {
        "supported_languages": ["en", "ta", "tanglish"],
        "auto_detect": True,
        "preserve_technical_terms": True,
    },
    "ui": {
        "stream_tokens": True,
        "show_thinking": False,
        "show_stats": True,
        "markdown_rendering": True,
        "code_highlighting": True,
    },
    "observability": {
        "enabled": True,
        "log_level": "INFO",
        "track_tokens": True,
        "track_timing": True,
        "track_gpu_memory": True,
        "exclude_sensitive": True,
    },
}


@dataclass
class ModelConfig:
    instruct_path: str
    reasoning_path: str
    vision_projector_path: str
    embedding_model: str
    stable_diffusion_path: str


@dataclass
class InferenceConfig:
    gpu_layers: int
    cpu_threads: int
    batch_size: int
    flash_attention: bool
    kv_cache_quant: str
    max_context: int
    default_context: int
    idle_unload_seconds: int = 300


@dataclass
class GenerationProfile:
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    max_tokens: int


@dataclass
class MemoryConfig:
    working_memory_turns: int
    conversation_memory_turns: int
    long_term_memory_limit: int
    project_memory_limit: int
    semantic_memory_enabled: bool
    embedding_batch_size: int


@dataclass
class SearchConfig:
    enabled: bool
    max_results: int
    timeout_seconds: int
    cache_ttl_seconds: int
    preferred_sources: List[str]


@dataclass
class VerificationConfig:
    enabled: bool
    max_correction_attempts: int
    check_factual_claims: bool
    check_calculations: bool
    check_code_completeness: bool
    check_format_validity: bool


@dataclass
class MultilingualConfig:
    supported_languages: List[str]
    auto_detect: bool
    preserve_technical_terms: bool


@dataclass
class UIConfig:
    stream_tokens: bool
    show_thinking: bool
    show_stats: bool
    markdown_rendering: bool
    code_highlighting: bool


@dataclass
class ObservabilityConfig:
    enabled: bool
    log_level: str
    track_tokens: bool
    track_timing: bool
    track_gpu_memory: bool
    exclude_sensitive: bool
    metrics_interval_seconds: int = 30


@dataclass
class PathsConfig:
    models_dir: str
    data_dir: str
    cache_dir: str
    exports_dir: str


@dataclass
class Config:
    models: ModelConfig
    inference: InferenceConfig
    generation_profiles: Dict[str, GenerationProfile]
    memory: MemoryConfig
    search: SearchConfig
    verification: VerificationConfig
    multilingual: MultilingualConfig
    ui: UIConfig
    observability: ObservabilityConfig
    paths: PathsConfig

    @classmethod
    def load(cls, config_path: Optional[Path] = None) -> "Config":
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent / "config.json"

        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                user_config = json.load(f)
        else:
            user_config = {}

        # Merge with defaults
        merged = cls._deep_merge(DEFAULT_CONFIG, user_config)

        return cls(
            models=ModelConfig(**merged["models"]),
            inference=InferenceConfig(**merged["inference"]),
            generation_profiles={
                k: GenerationProfile(**v) for k, v in merged["generation_profiles"].items()
            },
            memory=MemoryConfig(**merged["memory"]),
            search=SearchConfig(**merged["search"]),
            verification=VerificationConfig(**merged["verification"]),
            multilingual=MultilingualConfig(**merged["multilingual"]),
            ui=UIConfig(**merged["ui"]),
            observability=ObservabilityConfig(**merged["observability"]),
            paths=PathsConfig(**merged.get("paths", {
                "models_dir": "D:/Models",
                "data_dir": "./data",
                "cache_dir": "./cache",
                "exports_dir": "./exports"
            })),
        )

    @staticmethod
    def _deep_merge(default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
        result = default.copy()
        for key, value in user.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = Config._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def save(self, config_path: Optional[Path] = None) -> None:
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent / "config.json"

        data = {
            "models": {
                "instruct_path": self.models.instruct_path,
                "reasoning_path": self.models.reasoning_path,
                "vision_projector_path": self.models.vision_projector_path,
                "embedding_model": self.models.embedding_model,
                "stable_diffusion_path": self.models.stable_diffusion_path,
            },
            "inference": {
                "gpu_layers": self.inference.gpu_layers,
                "cpu_threads": self.inference.cpu_threads,
                "batch_size": self.inference.batch_size,
                "flash_attention": self.inference.flash_attention,
                "kv_cache_quant": self.inference.kv_cache_quant,
                "max_context": self.inference.max_context,
                "default_context": self.inference.default_context,
            },
            "generation_profiles": {
                k: {
                    "temperature": v.temperature,
                    "top_p": v.top_p,
                    "top_k": v.top_k,
                    "repeat_penalty": v.repeat_penalty,
                    "max_tokens": v.max_tokens,
                }
                for k, v in self.generation_profiles.items()
            },
            "memory": {
                "working_memory_turns": self.memory.working_memory_turns,
                "conversation_memory_turns": self.memory.conversation_memory_turns,
                "long_term_memory_limit": self.memory.long_term_memory_limit,
                "project_memory_limit": self.memory.project_memory_limit,
                "semantic_memory_enabled": self.memory.semantic_memory_enabled,
                "embedding_batch_size": self.memory.embedding_batch_size,
            },
            "search": {
                "enabled": self.search.enabled,
                "max_results": self.search.max_results,
                "timeout_seconds": self.search.timeout_seconds,
                "cache_ttl_seconds": self.search.cache_ttl_seconds,
                "preferred_sources": self.search.preferred_sources,
            },
            "verification": {
                "enabled": self.verification.enabled,
                "max_correction_attempts": self.verification.max_correction_attempts,
                "check_factual_claims": self.verification.check_factual_claims,
                "check_calculations": self.verification.check_calculations,
                "check_code_completeness": self.verification.check_code_completeness,
                "check_format_validity": self.verification.check_format_validity,
            },
            "multilingual": {
                "supported_languages": self.multilingual.supported_languages,
                "auto_detect": self.multilingual.auto_detect,
                "preserve_technical_terms": self.multilingual.preserve_technical_terms,
            },
            "ui": {
                "stream_tokens": self.ui.stream_tokens,
                "show_thinking": self.ui.show_thinking,
                "show_stats": self.ui.show_stats,
                "markdown_rendering": self.ui.markdown_rendering,
                "code_highlighting": self.ui.code_highlighting,
            },
            "observability": {
                "enabled": self.observability.enabled,
                "log_level": self.observability.log_level,
                "track_tokens": self.observability.track_tokens,
                "track_timing": self.observability.track_timing,
                "track_gpu_memory": self.observability.track_gpu_memory,
                "exclude_sensitive": self.observability.exclude_sensitive,
            },
        }

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def get_generation_profile(self, profile_name: str) -> GenerationProfile:
        return self.generation_profiles.get(profile_name, self.generation_profiles["factual"])


def load_config(config_path: Optional[Path] = None) -> Config:
    """Load configuration from file."""
    return Config.load(config_path)
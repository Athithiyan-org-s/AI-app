"""Hugging Face Hub model storage, download, verification, and inventory manager."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import AppConfig, CONFIG
from .gguf_info import inspect_gguf
from . import model_policy as policy


@dataclass
class DownloadState:
    task_id: str
    repo_id: str
    filename: str | None
    target_dir: str
    status: str = "queued"  # queued | downloading | verifying | completed | cancelled | failed
    progress_pct: float = 0.0
    bytes_downloaded: int = 0
    total_bytes: int = 0
    error: str = ""
    local_path: str = ""
    started_at: float = field(default_factory=time.time)
    cancelled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_gguf_memory_mb(file_size_bytes: int, context_len: int = 4096) -> int:
    """Estimate VRAM/RAM needed for a GGUF file plus KV cache overhead."""
    weights_mb = int(file_size_bytes / (1024 * 1024))
    kv_overhead_mb = max(128, int(context_len * 0.08))
    return weights_mb + kv_overhead_mb


def detect_quantization(filename: str) -> str:
    m = re.search(r"(Q[2-8]_[A-Z0-9_]+|BF16|F16|F32|IQ[1-4]_[A-Z]+)", filename, re.IGNORECASE)
    return m.group(1).upper() if m else "UNKNOWN"


class HuggingFaceManager:
    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        # Discovery must also work while removable storage is absent.
        self._lock = threading.Lock()
        self._downloads: dict[str, DownloadState] = {}
        self._meta_path = self.config.hf_root / "configurations" / "inventory.json"

    def category_dir(self, category: str) -> Path:
        mapping = {
            "ministral-instruct": self.config.hf_root / "models" / "ministral-instruct",
            "ministral-reasoning": self.config.hf_root / "models" / "ministral-reasoning",
            "merged": self.config.hf_root / "merged",
            "quantized": self.config.hf_root / "quantized",
            "diffusion": self.config.hf_root / "diffusion",
            "vision": self.config.hf_root / "vision",
            "embeddings": self.config.hf_root / "embeddings",
        }
        d = mapping.get(category, self.config.hf_root / "models" / category)
        return d

    def _load_meta(self) -> dict[str, Any]:
        if self._meta_path.exists():
            try:
                return json.loads(self._meta_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_meta(self, data: dict[str, Any]) -> None:
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)
        policy.atomic_json(self._meta_path,data)

    def register_local_models(self):
        """Merge approved descriptors once, without claiming unverified weights are ready."""
        if not self._meta_path.is_file():
            return
        with policy.lock:
            raw=self._meta_path.read_bytes()
            records=json.loads(raw.decode("utf-8-sig"))
            if not isinstance(records,dict):
                return
            changed=False
            for role,spec in policy.manifest(self.config).items():
                if not policy.discovered(self.config,spec):
                    continue
                item=records.setdefault(str(spec.path(self.config)),{})
                if not isinstance(item,dict):
                    continue
                identity={"id":role,"size_bytes":spec.size,"sha256":spec.sha or None,
                          "practical_context":spec.context,"family":role.split("-")[0],
                          "template":"gguf","vision":role==policy.INSTANT}
                if item.get("tfa_local")!=identity:
                    item["tfa_local"]=identity
                    changed=True
            if changed and self._meta_path.read_bytes()==raw:
                self._save_meta(records)

    def list_inventory(self) -> list[dict[str, Any]]:
        meta = self._load_meta()
        items: list[dict[str, Any]] = []
        roles = {self.approved(role): role for role in ("instruct", "reasoning", "vision", "diffusion")}
        languages={p:role for role,p in self.language_models().items()}
        roles.update(languages)
        scan_dirs = [
            *((role,self.category_dir(role)) for role in policy.manifest(self.config) if role.startswith("qwen3")),
            ("ministral-instruct", self.category_dir("ministral-instruct")),
            ("ministral-reasoning", self.category_dir("ministral-reasoning")),
            ("merged", self.category_dir("merged")),
            ("quantized", self.category_dir("quantized")),
            ("vision", self.category_dir("vision")),
            ("diffusion", self.category_dir("diffusion")),
            ("embeddings", self.category_dir("embeddings")),
        ]
        for cat, root in scan_dirs:
            if not root.exists():
                continue
            for p in root.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in (".gguf", ".safetensors", ".ckpt", ".bin", ".pt"):
                    continue
                if "cache" in p.parts or ".huggingface" in p.parts:
                    continue
                size = p.stat().st_size
                key = str(p)
                info = meta.get(key, {})
                items.append({
                    "name": p.name,
                    "category": cat,
                    "approved_role": roles.get(p),
                    "model_id": p.name if roles.get(p) in policy.manifest(self.config) else None,
                    "runtime": self.describe(roles[p]) if roles.get(p) in policy.manifest(self.config) else None,
                    "gguf": inspect_gguf(p) if roles.get(p) in policy.manifest(self.config) else None,
                    "path": str(p),
                    "size_bytes": size,
                    "size_mb": round(size / (1024 * 1024), 1),
                    "quantization": detect_quantization(p.name),
                    "estimated_memory_mb": estimate_gguf_memory_mb(size),
                    "repo_id": info.get("repo_id", ""),
                    "revision": info.get("revision", ""),
                    "sha256": info.get("sha256", ""),
                    "verified": (policy.verified.get(str(p))==[policy.stamp(p),policy.manifest(self.config)[languages[p]].sha] if p in languages and languages[p].startswith("qwen3")
                                 else bool(info.get("verified", False))),
                })
        return sorted(items, key=lambda x: (x["category"], x["name"]))

    def language_models(self):
        models={}
        for role,spec in policy.manifest(self.config).items():
            if not policy.discovered(self.config,spec):
                continue
            if role in (policy.INSTANT,policy.REASON) and not self.approved(role.split("-")[1]):
                continue
            models[role]=spec.path(self.config)
        return models

    def describe(self,role):
        spec=policy.manifest(self.config)[role]
        path=spec.path(self.config)
        info=inspect_gguf(path)
        state=dict(policy.health.get(role,{}))
        if not policy.discovered(self.config,spec):
            state["state"]="unavailable"
        elif policy.cooling(role):
            state["state"]="cooling_down"
        else:
            state.setdefault("state","discovered")
        return dict(id=role,family=role.split("-")[0],path=str(path),size=spec.size,
                    quantization="UD-Q2_K_XL" if role==policy.CODER else "Q4_K_M",
                    resident=state.get("state") in ("loaded","ready","inference"),
                    checksum=spec.sha or None,architecture=info.get("general.architecture"),
                    tokenizer=info.get("tokenizer.ggml.model"),template="gguf",context=spec.context,
                    modalities=["text","vision"] if role==policy.INSTANT else ["text"],
                    reasoning=role in (policy.REASON,policy.DEEP),cpu=True,gpu_offload=True,**state)

    def approved(self, role: str) -> Path | None:
        cfg = self.config
        folder, filename, repo = {
            "instruct": ("ministral-instruct", cfg.default_instruct_file, cfg.default_instruct_repo),
            "reasoning": ("ministral-reasoning", cfg.default_reasoning_file, cfg.default_reasoning_repo),
            "vision": ("vision", cfg.default_mmproj_file, cfg.default_instruct_repo),
            "diffusion": ("diffusion", "v1-5-pruned-emaonly.safetensors", cfg.default_sd_repo),
        }[role]
        path = self.category_dir(folder) / filename
        meta = self._load_meta().get(str(path), {})
        if (path.is_file() and path.resolve().is_relative_to(cfg.hf_root.resolve())
                and meta.get("verified") is True and meta.get("repo_id") == repo):
            return path
        return None

    def find_primary_instruct_gguf(self) -> Path | None:
        return self.approved("instruct")

    def find_reasoning_gguf(self) -> Path | None:
        return self.approved("reasoning")

    def find_mmproj_gguf(self) -> Path | None:
        return self.approved("vision")

    def find_sd_model(self) -> Path | None:
        return self.approved("diffusion")

    @staticmethod
    def compute_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        return h.hexdigest()

    def download_file(
        self,
        repo_id: str,
        filename: str,
        category: str,
        revision: str = "main",
        verify_sha256: bool = False,
        task_id: str | None = None,
    ) -> Path:
        from huggingface_hub import hf_hub_download

        target_dir = self.category_dir(category)
        target_dir.mkdir(parents=True,exist_ok=True)
        tid = task_id or f"{repo_id}/{filename}"
        st = DownloadState(
            task_id=tid,
            repo_id=repo_id,
            filename=filename,
            target_dir=str(target_dir),
            status="downloading",
        )
        with self._lock:
            self._downloads[tid] = st

        os.environ.setdefault("HF_HOME", str(self.config.hf_root / "cache"))
        try:
            local_str = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_dir=str(target_dir),
                resume_download=True,
            )
            local_path = Path(local_str)
            st.local_path = str(local_path)
            st.bytes_downloaded = local_path.stat().st_size
            st.total_bytes = st.bytes_downloaded
            st.progress_pct = 100.0
            sha = ""
            if verify_sha256:
                st.status = "verifying"
                sha = self.compute_sha256(local_path)
            st.status = "completed"
            meta = self._load_meta()
            meta[str(local_path)] = {
                "repo_id": repo_id,
                "revision": revision,
                "sha256": sha,
                "verified": verify_sha256 or local_path.stat().st_size > 0,
            }
            self._save_meta(meta)
            return local_path
        except Exception as exc:
            st.status = "failed"
            st.error = str(exc)
            raise

    def download_snapshot(
        self,
        repo_id: str,
        category: str,
        revision: str = "main",
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
    ) -> Path:
        from huggingface_hub import snapshot_download

        target_dir = self.category_dir(category) / repo_id.replace("/", "__")
        target_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self.config.hf_root / "cache"))
        out = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(target_dir),
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            resume_download=True,
        )
        return Path(out)

    def get_download_status(self) -> list[dict[str, Any]]:
        with self._lock:
            return [d.to_dict() for d in self._downloads.values()]

    def delete_model(self, path_str: str) -> bool:
        p = Path(path_str).resolve()
        hf_root = self.config.hf_root.resolve()
        if not str(p).startswith(str(hf_root)):
            raise ValueError("Refusing to delete file outside HuggingFace storage root.")
        if p.exists() and p.is_file():
            p.unlink()
            meta = self._load_meta()
            meta.pop(str(p), None)
            self._save_meta(meta)
            return True
        return False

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
        self.config.ensure_dirs()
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
        d.mkdir(parents=True, exist_ok=True)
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
        self._meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_inventory(self) -> list[dict[str, Any]]:
        meta = self._load_meta()
        items: list[dict[str, Any]] = []
        scan_dirs = [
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
                    "path": str(p),
                    "size_bytes": size,
                    "size_mb": round(size / (1024 * 1024), 1),
                    "quantization": detect_quantization(p.name),
                    "estimated_memory_mb": estimate_gguf_memory_mb(size),
                    "repo_id": info.get("repo_id", ""),
                    "revision": info.get("revision", ""),
                    "sha256": info.get("sha256", ""),
                    "verified": bool(info.get("verified", False)),
                })
        return sorted(items, key=lambda x: (x["category"], x["name"]))

    def find_primary_instruct_gguf(self) -> Path | None:
        d = self.category_dir("ministral-instruct")
        preferred = d / self.config.default_instruct_file
        if preferred.exists():
            return preferred
        ggufs = sorted(d.rglob("*.gguf"))
        for g in ggufs:
            if "mmproj" not in g.name.lower():
                return g
        return None

    def find_mmproj_gguf(self) -> Path | None:
        for cat in ("vision", "ministral-instruct"):
            d = self.category_dir(cat)
            for g in sorted(d.rglob("*mmproj*.gguf")):
                return g
        return None

    def find_reasoning_gguf(self) -> Path | None:
        d = self.category_dir("ministral-reasoning")
        for g in sorted(d.rglob("*.gguf")):
            if "mmproj" not in g.name.lower():
                return g
        q = self.category_dir("quantized")
        for g in sorted(q.rglob("*Reasoning*.gguf")):
            return g
        return None

    def find_merged_gguf(self) -> Path | None:
        for cat in ("quantized", "merged"):
            d = self.category_dir(cat)
            for g in sorted(d.rglob("TFM-3B*.gguf")):
                return g
        return None

    def find_sd_model(self) -> Path | None:
        d = self.category_dir("diffusion")
        for ext in ("*.safetensors", "*.ckpt", "*.gguf"):
            files = sorted(d.rglob(ext))
            if files:
                return files[0]
        return None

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

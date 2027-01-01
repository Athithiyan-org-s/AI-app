"""Centralized configuration and hardware detection for ThinkFrame AI V3."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROD_DATA_DIR = PROJECT_ROOT / "data"
PROD_DB_PATH = PROD_DATA_DIR / "thinkframe_v3.sqlite3"
TEST_MODE = os.getenv("THINKFRAME_TEST_MODE", "0").strip().lower() in ("1", "true", "yes")
DATA_DIR = Path(os.getenv("THINKFRAME_DATA_DIR", str(PROD_DATA_DIR / "_test_env" if TEST_MODE else PROD_DATA_DIR)))
WEB_DIR = PROJECT_ROOT / "web"


def assert_test_db_isolated(db_path: Path, data_dir: Path = DATA_DIR) -> None:
    """Fail-safe guard: abort if test mode points at the normal user database or data dir."""
    if not (TEST_MODE or os.getenv("THINKFRAME_TEST_MODE", "0").strip().lower() in ("1", "true", "yes")):
        return
    if Path(db_path).resolve() == PROD_DB_PATH.resolve():
        raise RuntimeError(
            f"Test environment isolation violation: test DB '{db_path}' points to normal user DB '{PROD_DB_PATH}'."
        )
    if Path(data_dir).resolve() == PROD_DATA_DIR.resolve():
        raise RuntimeError(
            f"Test environment isolation violation: test data dir '{data_dir}' points to normal user data dir '{PROD_DATA_DIR}'."
        )

DEFAULT_HF_ROOT = Path(r"E:\ThinkFrame-AI\HuggingFace")
FALLBACK_HF_ROOT = DATA_DIR / "huggingface"
DEFAULT_BIN_ROOT = Path(r"E:\ThinkFrame-AI\Binaries")
FALLBACK_BIN_ROOT = DATA_DIR / "binaries"


def resolve_hf_root() -> Path:
    env_dir = os.getenv("THINKFRAME_HF_DIR")
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    if DEFAULT_HF_ROOT.drive and Path(DEFAULT_HF_ROOT.drive + "\\").exists():
        DEFAULT_HF_ROOT.mkdir(parents=True, exist_ok=True)
        return DEFAULT_HF_ROOT
    FALLBACK_HF_ROOT.mkdir(parents=True, exist_ok=True)
    return FALLBACK_HF_ROOT


def resolve_bin_root() -> Path:
    env_dir = os.getenv("THINKFRAME_BIN_DIR")
    if env_dir:
        return Path(env_dir)
    if DEFAULT_BIN_ROOT.drive and Path(DEFAULT_BIN_ROOT.drive + "\\").exists():
        return DEFAULT_BIN_ROOT
    return FALLBACK_BIN_ROOT


@dataclass
class HardwareProfile:
    os_name: str = ""
    os_version: str = ""
    cpu_model: str = ""
    physical_cores: int = 1
    logical_threads: int = 1
    ram_total_bytes: int = 0
    ram_available_bytes: int = 0
    gpu_name: str = "None"
    gpu_vram_total_mb: int = 0
    gpu_vram_free_mb: int = 0
    gpu_driver: str = ""
    cuda_version: str = ""
    gpu_utilization_pct: float = 0.0
    cpu_utilization_pct: float = 0.0
    disk_free_bytes: int = 0
    python_version: str = ""
    node_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware(*, memory_only=False) -> HardwareProfile:
    prof = HardwareProfile(
        os_name=platform.system(),
        os_version=platform.version(),
        cpu_model=platform.processor() or "Unknown CPU",
        logical_threads=os.cpu_count() or 1,
        python_version=platform.python_version(),
    )

    try:
        import psutil
        prof.physical_cores = psutil.cpu_count(logical=False) or prof.logical_threads
        prof.logical_threads = psutil.cpu_count(logical=True) or prof.logical_threads
        vm = psutil.virtual_memory()
        prof.ram_total_bytes = vm.total
        prof.ram_available_bytes = vm.available
        if not memory_only:
            prof.cpu_utilization_pct = psutil.cpu_percent(interval=0.05)
    except ImportError:
        pass

    hf_root = resolve_hf_root()
    try:
        prof.disk_free_bytes = shutil.disk_usage(hf_root).free
    except OSError:
        pass

    if os.name == "nt" and not memory_only:
        try:
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"],
                text=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0), timeout=3, stderr=subprocess.DEVNULL,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
            if lines:
                prof.cpu_model = lines[0]
        except Exception:
            pass

    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0), timeout=3, stderr=subprocess.DEVNULL,
        )
        first = smi.strip().splitlines()[0] if smi.strip() else ""
        if first:
            parts = [p.strip() for p in first.split(",")]
            if len(parts) >= 5:
                prof.gpu_name = parts[0]
                prof.gpu_vram_total_mb = int(float(parts[1]))
                prof.gpu_vram_free_mb = int(float(parts[2]))
                prof.gpu_driver = parts[3]
                prof.gpu_utilization_pct = float(parts[4])
    except Exception:
        pass

    if memory_only:
        return prof

    try:
        smi_full = subprocess.check_output(["nvidia-smi"], text=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0), timeout=3, stderr=subprocess.DEVNULL)
        for token in smi_full.split():
            if token == "CUDA" or token.startswith("12.") or token.startswith("13."):
                pass
        import re
        m = re.search(r"CUDA Version:\s*([0-9.]+)|CUDA UMD Version:\s*([0-9.]+)", smi_full)
        if m:
            prof.cuda_version = m.group(1) or m.group(2) or ""
    except Exception:
        pass

    try:
        node_out = subprocess.check_output(["node", "--version"], text=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0), timeout=2, stderr=subprocess.DEVNULL)
        prof.node_version = node_out.strip()
    except Exception:
        pass

    return prof


@dataclass
class AppConfig:
    host: str = "127.0.0.1"
    port: int = int(os.getenv("THINKFRAME_PORT", os.getenv("AI_APP_PORT", "8000")))
    llama_port: int = int(os.getenv("THINKFRAME_LLAMA_PORT", "8081"))
    test_mode: bool = TEST_MODE
    database_url: str = os.getenv("THINKFRAME_DATABASE_URL", "")
    db_path: Path = Path(
        os.getenv(
            "THINKFRAME_DB",
            str(DATA_DIR / ("thinkframe_test.sqlite3" if TEST_MODE else "thinkframe_v3.sqlite3")),
        )
    )
    legacy_db_path: Path = DATA_DIR / "chat.sqlite3"

    @property
    def db_backend(self) -> str:
        return "postgresql" if self.database_url.startswith("postgresql") else "sqlite"

    def __post_init__(self) -> None:
        if self.test_mode:
            assert_test_db_isolated(self.db_path, DATA_DIR)
    hf_root: Path = field(default_factory=resolve_hf_root)
    bin_root: Path = field(default_factory=resolve_bin_root)
    uploads_dir: Path = DATA_DIR / "uploads"
    generated_images_dir: Path = DATA_DIR / "generated_images"
    screenshots_dir: Path = DATA_DIR / "screenshots"
    workspace_repos_dir: Path = DATA_DIR / "repos"
    default_instruct_repo: str = "unsloth/Ministral-3-3B-Instruct-2512-GGUF"
    default_instruct_file: str = "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
    default_mmproj_file: str = "mmproj-F16.gguf"
    default_reasoning_repo: str = "unsloth/Ministral-3-3B-Reasoning-2512-GGUF"
    default_reasoning_file: str = "Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf"
    default_sd_repo: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    default_embed_repo: str = "sentence-transformers/all-MiniLM-L6-v2"
    searxng_url: str = os.getenv("SEARXNG_URL", "")
    inference_timeout: int = int(os.getenv("THINKFRAME_INFERENCE_TIMEOUT", "180"))
    offline_mode: bool = os.getenv("THINKFRAME_OFFLINE", "0") == "1"

    def ensure_dirs(self) -> None:
        for d in (
            DATA_DIR,
            self.uploads_dir,
            self.generated_images_dir,
            self.screenshots_dir,
            self.workspace_repos_dir,
            self.hf_root / "models" / "ministral-instruct",
            self.hf_root / "models" / "ministral-reasoning",
            self.hf_root / "merged",
            self.hf_root / "quantized",
            self.hf_root / "diffusion",
            self.hf_root / "vision",
            self.hf_root / "embeddings",
            self.hf_root / "cache",
            self.hf_root / "benchmarks",
            self.hf_root / "configurations",
        ):
            d.mkdir(parents=True, exist_ok=True)

    def llama_server_exe(self) -> Path | None:
        for name in ("llama-server.exe", "llama-server"):
            p = self.bin_root / "llama-cpp" / name
            if p.exists():
                return p
            found = shutil.which(name)
            if found:
                return Path(found)
        return None

    def sd_cli_exe(self) -> Path | None:
        for name in ("sd-cli.exe", "sd.exe", "sd-cli", "sd"):
            p = self.bin_root / "sd-cpp" / name
            if p.exists():
                return p
            found = shutil.which(name)
            if found:
                return Path(found)
        return None


CONFIG = AppConfig()
CONFIG.ensure_dirs()

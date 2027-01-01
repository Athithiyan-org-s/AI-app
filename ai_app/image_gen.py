"""Local image generation using stable-diffusion.cpp with dynamic VRAM handoff."""
from __future__ import annotations

import random
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .config import AppConfig, CONFIG, detect_hardware
from .database import DatabaseManager, GeneratedImage
from .hf_manager import HuggingFaceManager
from .inference import LlamaCppEngine


class ImageGenerator:
    def __init__(
        self,
        db: DatabaseManager,
        hf: HuggingFaceManager,
        engine: LlamaCppEngine,
        config: AppConfig = CONFIG,
    ):
        self.db = db
        self.hf = hf
        self.engine = engine
        self.config = config

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "blurry, distorted, low quality, watermark, text",
        width: int = 512,
        height: int = 512,
        steps: int = 12,
        seed: int | None = None,
        chat_id: str | None = None,
        init_image: Path | None = None,
        strength: float = 0.65,
    ) -> dict[str, Any]:
        sd_exe = self.config.sd_cli_exe()
        if not sd_exe or not sd_exe.exists():
            return {"ok": False, "error": "stable-diffusion.cpp binary (sd-cli.exe / sd.exe) not found."}

        model_path = self.hf.find_sd_model()
        if not model_path or not model_path.exists():
            return {"ok": False, "error": "Stable Diffusion model file not found in diffusion directory."}

        actual_seed = seed if seed is not None and seed >= 0 else random.randint(1, 2_147_483_647)
        img_id = uuid.uuid4().hex
        out_path = self.config.generated_images_dir / f"{img_id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Dynamic VRAM handoff: unload llama-server if running and VRAM free < 2400 MB
        was_running = self.engine.is_running()
        prev_model = Path(self.engine.telemetry.model_path) if self.engine.telemetry.model_path else None
        prev_mmproj = Path(self.engine.telemetry.mmproj_path) if self.engine.telemetry.mmproj_path else None
        prev_ngl = self.engine.telemetry.gpu_layers_loaded
        prev_ctx = self.engine.telemetry.context_length or 4096

        hw = detect_hardware()
        unloaded_llm = False
        if was_running:
            self.engine.stop()
            unloaded_llm = True
            time.sleep(0.5)
            hw=detect_hardware(memory_only=True)
        if hw.ram_available_bytes < 3072*1048576 or (hw.gpu_vram_total_mb and hw.gpu_vram_free_mb<2400):
            return {"ok":False,"error":"Insufficient memory for image generation."}

        cmd = [
            str(sd_exe),
            "-m", str(model_path),
            "-p", prompt,
            "-n", negative_prompt,
            "-W", str(width),
            "-H", str(height),
            "--steps", str(steps),
            "--sampling-method", "euler_a",
            "--attn-type", "flash",
            "--cache-mode", "ucache",
            "-s", str(actual_seed),
            "--vae-tiling",
            "-o", str(out_path),
        ]
        if init_image and init_image.exists():
            cmd.extend(["-i", str(init_image), "--strength", str(strength)])

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            duration_ms = int((time.perf_counter() - t0) * 1000)
            if proc.returncode != 0 or not out_path.exists():
                return {
                    "ok": False,
                    "error": (proc.stderr or proc.stdout or "Image generation failed.")[-500:],
                }

            with self.db.session() as sess:
                sess.add(GeneratedImage(
                    id=img_id,
                    chat_id=chat_id,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    file_path=str(out_path),
                    seed=actual_seed,
                    width=width,
                    height=height,
                    steps=steps,
                    duration_ms=duration_ms,
                ))

            return {
                "ok": True,
                "id": img_id,
                "url": f"/api/images/file/{img_id}.png",
                "file_path": str(out_path),
                "seed": actual_seed,
                "width": width,
                "height": height,
                "steps": steps,
                "duration_ms": duration_ms,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Image generation timed out."}
        finally:
            if unloaded_llm and prev_model and prev_model.exists() and prev_model.stat().st_size<4*(1<<30):
                try:
                    self.engine.start(
                        prev_model,
                        mmproj_path=prev_mmproj if prev_mmproj and prev_mmproj.exists() else None,
                        n_gpu_layers=prev_ngl,
                        ctx_size=prev_ctx,
                    )
                except Exception:
                    pass

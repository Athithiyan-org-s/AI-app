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

    def generate(self, prompt, **options):
        with self.engine.workload:
            return self._generate(prompt, **options)

    def _generate(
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
        request_id: str | None = None,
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

        def check_cancel():
            if request_id and self.engine.cancelled(request_id):
                raise InterruptedError

        check_cancel()
        if init_image is not None and not init_image.is_file():
            return {"ok": False, "error": "The original image is unavailable."}
        if not (128 <= width <= 1024 and 128 <= height <= 1024 and 1 <= steps <= 60):
            return {"ok": False, "error": "Choose a smaller image or fewer steps."}
        # Language inference reacquires the appropriate model on demand.
        if self.engine.is_running():
            self.engine.stop()
        check_cancel()
        hw = detect_hardware(memory_only=True)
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
        if init_image is not None:
            cmd.extend(["-i", str(init_image), "--strength", str(strength)])

        t0 = time.perf_counter()
        try:
            check_cancel()
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while proc.poll() is None:
                    check_cancel()
                    if time.perf_counter() - t0 > 240:
                        raise subprocess.TimeoutExpired("image", 240)
                    try:
                        proc.wait(timeout=.2)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            check_cancel()
            duration_ms = int((time.perf_counter() - t0) * 1000)
            if proc.returncode != 0 or not out_path.is_file():
                return {"ok": False, "error": "Image creation failed. Try a smaller image."}
            from PIL import Image
            with Image.open(out_path) as png:
                if png.format != "PNG" or png.size != (width, height):
                    return {"ok": False, "error": "The image was incomplete."}
                png.verify()
            check_cancel()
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
                "mime_type": "image/png",
                "seed": actual_seed,
                "width": width,
                "height": height,
                "steps": steps,
                "duration_ms": duration_ms,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Image generation timed out."}
        except InterruptedError:
            raise
        except (OSError, SyntaxError, ValueError):
            return {"ok": False, "error": "Could not create or read the image."}

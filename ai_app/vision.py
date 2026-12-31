"""Vision analysis (image validation, resizing, and llama.cpp mmproj multimodal)."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image

from .inference import LlamaCppEngine


def prepare_image_base64(image_path: Path, max_dim: int = 1280) -> tuple[str, str]:
    """Validate, resize if oversized, and encode image as base64 data URI."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", f"{img.size[0]}x{img.size[1]}"


def analyze_image_with_engine(
    engine: LlamaCppEngine,
    image_path: Path | list[Path],
    prompt: str = "Analyze this image in detail. If it shows a UI or error screenshot, extract all error messages and identify the affected component.",
    *, request_id: str | None = None,
) -> dict[str, Any]:
    paths = [image_path] if isinstance(image_path, Path) else list(image_path)
    if not paths:
        return {"ok": False, "error": "No image provided."}
    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    dims_list: list[str] = []
    for p in paths[:4]:
        if not p.exists():
            return {"ok": False, "error": f"Image not found: {p}"}
        data_uri, dims = prepare_image_base64(p)
        dims_list.append(dims)
        content_parts.append({"type": "image_url", "image_url": {"url": data_uri}})

    if not engine.is_running() or not engine.telemetry.mmproj_path:
        return {
            "ok": False,
            "dimensions": ", ".join(dims_list),
            "error": "Multimodal vision projector (mmproj) is not loaded on llama-server.",
        }

    messages = [{"role": "user", "content": content_parts}]
    parts, stats = [], {}
    for event in engine.stream_chat(messages, max_tokens=1024, temperature=0.2, request_id=request_id):
        if event["type"] == "cancelled":
            raise InterruptedError
        if event["type"] == "error":
            return {"ok": False, "error": "Image analysis failed. Please retry."}
        if event["type"] == "delta":
            parts.append(event["text"])
        elif event["type"] == "stats":
            stats = event["stats"]
    res = {"text": "".join(parts), "stats": stats}
    if not res["text"].strip():
        return {"ok": False, "error": "No image description was returned."}
    return {"ok": True, "dimensions": ", ".join(dims_list), "analysis": res["text"], "stats": res["stats"]}

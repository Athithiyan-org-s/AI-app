"""Vision analysis (image validation, resizing, and llama.cpp mmproj multimodal)."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from PIL import Image

from .inference import LlamaCppEngine


def temporary_images(uploads):
    """Decode only request-owned image data. Do not accept paths or persist source bytes."""
    if len(uploads)>4:
        raise ValueError("Choose up to four images.")
    images = []
    for upload in uploads:
        encoded = upload.get("base64")
        if upload.get("kind")!="image" or not isinstance(encoded,str) or len(encoded)>14_000_000:
            raise ValueError("Expected an uploaded image.")
        raw = base64.b64decode(encoded,validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ("JPEG","PNG","WEBP") or image.width*image.height>16_000_000:
                raise ValueError("Unsupported image size or format.")
            image.verify()
        images.append(raw)
    return images


def prepare_image_base64(image_path: Path | bytes, max_dim: int = 1280) -> tuple[str, str]:
    """Validate, resize if oversized, and encode image as base64 data URI."""
    with Image.open(io.BytesIO(image_path) if isinstance(image_path,bytes) else image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize((max(1,int(w * scale)), max(1,int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", f"{img.size[0]}x{img.size[1]}"


def analyze_image_with_engine(
    engine: LlamaCppEngine,
    image_path: Path | list[Path | bytes],
    prompt: str = "Analyze this image in detail. If it shows a UI or error screenshot, extract all error messages and identify the affected component.",
    *, request_id: str | None = None,
) -> dict[str, Any]:
    paths = [image_path] if isinstance(image_path, Path) else list(image_path)
    if not paths:
        return {"ok": False, "error": "No image provided."}
    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    dims_list: list[str] = []
    for p in paths[:4]:
        if not isinstance(p,bytes) and not p.exists():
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

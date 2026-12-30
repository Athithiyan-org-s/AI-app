"""Validate multimodal vision projector (mmproj) inference on llama-server."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from ai_app.inference import LlamaCppEngine
from ai_app.vision import analyze_image_with_engine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default="Describe the contents and any text visible in this image.")
    args = ap.parse_args()
    engine = LlamaCppEngine()
    res = analyze_image_with_engine(engine, Path(args.image), args.prompt)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

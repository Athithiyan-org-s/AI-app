"""Validate MergeKit compatibility between Ministral-3-3B-Instruct-2512 and Ministral-3-3B-Reasoning-2512."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

INSTRUCT_REPO = "mistralai/Ministral-3-3B-Instruct-2512"
REASONING_REPO = "mistralai/Ministral-3-3B-Reasoning-2512"


def fetch_json_from_hub(repo_id: str, filename: str) -> dict[str, Any] | None:
    try:
        p = hf_hub_download(repo_id=repo_id, filename=filename)
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def validate_compatibility() -> dict[str, Any]:
    cfg_i = fetch_json_from_hub(INSTRUCT_REPO, "config.json")
    cfg_r = fetch_json_from_hub(REASONING_REPO, "config.json")
    tok_i = fetch_json_from_hub(INSTRUCT_REPO, "tokenizer_config.json")
    tok_r = fetch_json_from_hub(REASONING_REPO, "tokenizer_config.json")

    if not cfg_i or not cfg_r:
        return {
            "compatible": False,
            "reason": "Unable to fetch config.json from Hugging Face Hub (check auth/license/connectivity).",
        }

    # Check text_config if multimodal wrapper is used
    ti = cfg_i.get("text_config", cfg_i)
    tr = cfg_r.get("text_config", cfg_r)

    checks = {
        "architectures_match": cfg_i.get("architectures") == cfg_r.get("architectures"),
        "hidden_size_match": ti.get("hidden_size") == tr.get("hidden_size"),
        "num_hidden_layers_match": ti.get("num_hidden_layers") == tr.get("num_hidden_layers"),
        "num_attention_heads_match": ti.get("num_attention_heads") == tr.get("num_attention_heads"),
        "num_key_value_heads_match": ti.get("num_key_value_heads") == tr.get("num_key_value_heads"),
        "vocab_size_match": ti.get("vocab_size") == tr.get("vocab_size"),
        "has_vision_config": "vision_config" in cfg_i and "vision_config" in cfg_r,
        "tokenizer_class_match": (tok_i or {}).get("tokenizer_class") == (tok_r or {}).get("tokenizer_class"),
    }

    # Check tensor index if available
    idx_i = fetch_json_from_hub(INSTRUCT_REPO, "model.safetensors.index.json")
    idx_r = fetch_json_from_hub(REASONING_REPO, "model.safetensors.index.json")
    tensor_match = None
    if idx_i and idx_r:
        keys_i = set((idx_i.get("weight_map") or {}).keys())
        keys_r = set((idx_r.get("weight_map") or {}).keys())
        tensor_match = keys_i == keys_r
        checks["tensor_names_exact_match"] = tensor_match
        checks["tensor_count_instruct"] = len(keys_i)
        checks["tensor_count_reasoning"] = len(keys_r)

    core_ok = all([
        checks["architectures_match"],
        checks["hidden_size_match"],
        checks["num_hidden_layers_match"],
        checks["num_attention_heads_match"],
        checks["vocab_size_match"],
    ])
    return {
        "compatible": core_ok,
        "instruct_repo": INSTRUCT_REPO,
        "reasoning_repo": REASONING_REPO,
        "architecture": cfg_i.get("architectures"),
        "hidden_size": ti.get("hidden_size"),
        "num_layers": ti.get("num_hidden_layers"),
        "vocab_size": ti.get("vocab_size"),
        "multimodal": checks["has_vision_config"],
        "checks": checks,
        "recommended_strategy": (
            "Multimodal architecture detected: use language-backbone linear/SLERP merging or preserve vision_tower + mmproj from Instruct."
            if checks["has_vision_config"]
            else "Standard causal LM linear/SLERP merging supported."
        ),
    }


if __name__ == "__main__":
    report = validate_compatibility()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report.get("compatible") else 1)

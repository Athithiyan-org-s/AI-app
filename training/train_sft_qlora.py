"""Hardware-aware QLoRA Supervised Fine-Tuning pipeline for ThinkFrame AI (Ministral-3-3B)."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_DATA = ROOT / "data" / "training" / "train.jsonl"
DEFAULT_VAL_DATA = ROOT / "data" / "training" / "val.jsonl"
DEFAULT_ADAPTER_OUT = ROOT / "adapters" / "thinkframe-ministral3b-v3.1"


@dataclass
class TrainingConfig:
    base_model_id: str = "mistralai/Ministral-3B-Instruct-2512"
    output_dir: str = str(DEFAULT_ADAPTER_OUT)
    train_file: str = str(DEFAULT_TRAIN_DATA)
    val_file: str = str(DEFAULT_VAL_DATA)
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    num_train_epochs: int = 2
    max_seq_length: int = 1024
    gradient_checkpointing: bool = True
    save_steps: int = 100
    eval_steps: int = 100


def check_hardware_feasibility(model_path_or_id: str) -> dict[str, Any]:
    """Verify CUDA, VRAM, RAM, required libraries, and trainable checkpoint compatibility."""
    report: dict[str, Any] = {
        "os": platform.platform(),
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_mb": 0,
        "ram_total_gb": 0.0,
        "trainable_checkpoint": False,
        "missing_packages": [],
        "feasible_locally": False,
        "blockers": [],
    }

    if model_path_or_id.lower().endswith(".gguf"):
        report["blockers"].append(
            "Target model is an inference-only GGUF file. QLoRA SFT requires an original PyTorch/Safetensors checkpoint."
        )
    elif Path(model_path_or_id).exists():
        p = Path(model_path_or_id)
        if any(p.glob("*.safetensors")) or any(p.glob("*.bin")):
            report["trainable_checkpoint"] = True
        else:
            report["blockers"].append(f"Local directory {p} has no .safetensors or .bin weights.")
    else:
        report["blockers"].append(
            f"No local Safetensors checkpoint found at '{model_path_or_id}' (only GGUF inference weights exist locally)."
        )

    try:
        import psutil
        report["ram_total_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass

    try:
        import torch
        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)
            report["vram_total_mb"] = int(torch.cuda.get_device_properties(0).total_memory / (1024**2))
        else:
            report["blockers"].append(
                f"PyTorch ({torch.__version__}) does not have CUDA enabled on this environment."
            )
    except ImportError:
        report["missing_packages"].append("torch")
        report["blockers"].append("PyTorch is not installed.")

    # Check nvidia-smi hardware VRAM even when torch is CPU-only
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        name, mb = [x.strip() for x in smi.split(",")]
        report["gpu_name"] = report["gpu_name"] or name
        report["vram_total_mb"] = report["vram_total_mb"] or int(float(mb))
    except Exception:
        pass

    if report["vram_total_mb"] and report["vram_total_mb"] < 6144:
        report["blockers"].append(
            f"Dedicated VRAM is {report['vram_total_mb']} MB (~4 GB). A 3B 4-bit QLoRA SFT run with optimizer states "
            "and 1024-token activations typically requires >= 6-8 GB VRAM (e.g., Colab T4 16 GB or L4 24 GB)."
        )

    for pkg in ("transformers", "peft", "trl", "bitsandbytes", "datasets"):
        try:
            __import__(pkg)
        except ImportError:
            report["missing_packages"].append(pkg)

    if report["missing_packages"]:
        report["blockers"].append("Missing training packages: " + ", ".join(report["missing_packages"]))

    report["feasible_locally"] = len(report["blockers"]) == 0
    return report


def run_training(cfg: TrainingConfig, resume_from_checkpoint: str | None = None) -> None:
    """Execute QLoRA SFT if and only if hardware and checkpoint pre-checks pass."""
    feas = check_hardware_feasibility(cfg.base_model_id)
    if not feas["feasible_locally"]:
        raise RuntimeError("Local training blocked:\n- " + "\n- ".join(feas["blockers"]))

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        task_type="CAUSAL_LM",
    )

    ds = load_dataset("json", data_files={"train": cfg.train_file, "validation": cfg.val_file})
    sft_cfg = SFTConfig(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_length=cfg.max_seq_length,
        gradient_checkpointing=cfg.gradient_checkpointing,
        save_steps=cfg.save_steps,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        logging_steps=20,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        save_total_limit=3,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(cfg.output_dir)
    Path(cfg.output_dir, "training_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="ThinkFrame AI QLoRA SFT trainer")
    parser.add_argument("--feasibility-check", action="store_true", help="Run hardware and checkpoint feasibility check only")
    parser.add_argument("--model", default=TrainingConfig.base_model_id, help="HF model ID or local Safetensors directory")
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")
    args = parser.parse_args()

    if args.feasibility_check:
        rep = check_hardware_feasibility(args.model)
        print(json.dumps(rep, indent=2))
        return

    cfg = TrainingConfig(base_model_id=args.model)
    run_training(cfg, resume_from_checkpoint=args.resume)


if __name__ == "__main__":
    main()

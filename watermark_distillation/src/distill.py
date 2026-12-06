"""Watermark distillation training.

Self-distillation: the same model serves as both teacher and student.
The teacher generates watermarked logits (green-list boosting),
and the student learns to match them via KL divergence.

Supports KGW and SWEET watermarks — controlled by watermark_type in the YAML config.

Usage:
    python -m watermark_distillation.src.distill --config watermark_distillation/configs/example.yaml
"""

import argparse
import os
import sys

import torch
from datasets import interleave_datasets
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
)

sys.path.insert(0, os.path.dirname(__file__))

try:
    import wandb
except ImportError:
    wandb = None

from distillation.config import DistillationConfig
from distillation.dataset import get_distillation_dataset
from distillation.modeling import load_generation_model
from distillation.trainer import DistillationTrainer


DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WANDB_PROJECT = "watermark-distillation"


def main(config_path: str, resume: bool = False):
    import yaml
    with open(config_path, "r") as f:
        data = yaml.safe_load(f) or {}
    config = DistillationConfig.model_validate(data)

    dtype = DTYPE_MAP[config.dtype]
    output_dir = config.output_directory or "output/distillation"

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=config.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Datasets
    print(f"Loading datasets: {config.datasets}")
    datasets = []
    for ds_type in config.datasets:
        ds = get_distillation_dataset(
            tokenizer, ds_type, config.sequence_length, config.streaming, config.pack,
            completion_only=config.completion_only_loss,
            nl_docstring_mode=config.watermark.nl_docstring_mode,
        )
        datasets.append(ds)

    if len(datasets) == 1:
        train_ds = datasets[0]
    else:
        train_ds = interleave_datasets(
            datasets,
            probabilities=config.proportions,
            seed=42,
            stopping_strategy="all_exhausted",
        )

    if config.shuffle_seed is not None:
        print(f"Shuffling training data order with seed {config.shuffle_seed}")
        if config.streaming:
            train_ds = train_ds.shuffle(seed=config.shuffle_seed, buffer_size=config.shuffle_buffer_size)
        else:
            train_ds = train_ds.shuffle(seed=config.shuffle_seed)

    # Student model
    print(f"Loading student model: {config.base_model}")
    student = load_generation_model(
        config.base_model, trust_remote_code=config.trust_remote_code, device_map=DEVICE, dtype=dtype
    )

    # Teacher model (frozen copy)
    print(f"Loading teacher model: {config.base_model}")
    teacher = load_generation_model(
        config.base_model, trust_remote_code=config.trust_remote_code, device_map=DEVICE, dtype=dtype
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Watermarker (KGW or SWEET depending on config.watermark.watermark_type)
    watermarker = config.watermark.build_watermarker(tokenizer)
    wm_cfg = watermarker.get_config()
    print(f"Watermark ({wm_cfg['type']}): " + ", ".join(f"{k}={v}" for k, v in wm_cfg.items() if k != "type"))

    # Training arguments
    t_args = dict(config.training_args)
    t_args["output_dir"] = output_dir
    t_args.setdefault("report_to", "none")

    # W&B setup
    if t_args.get("report_to") == "wandb":
        if wandb is None:
            raise RuntimeError("wandb is required when report_to='wandb'. Install with: pip install wandb")
        os.environ["WANDB_PROJECT"] = WANDB_PROJECT
        run_name = t_args.get("run_name", os.path.basename(config_path).replace(".yaml", ""))
        wandb.init(
            project=WANDB_PROJECT,
            name=run_name,
            config={
                **{f"watermark/{k}": v for k, v in wm_cfg.items()},
                "model/base_model": config.base_model,
                "data/datasets": [str(ds) for ds in config.datasets],
                "data/proportions": config.proportions,
            },
        )
        print(f"W&B: project={WANDB_PROJECT}, run={run_name}")

    training_args = TrainingArguments(**t_args)

    # Unpacked data has variable-length sequences → pad them at batch time.
    data_collator = None if config.pack else DataCollatorWithPadding(tokenizer, padding="longest")

    # Trainer
    trainer = DistillationTrainer(
        watermarker=watermarker,
        teacher_model=teacher,
        tokenizer_wm=tokenizer,
        teacher_reload_fn=lambda: load_generation_model(
            config.base_model, trust_remote_code=config.trust_remote_code, device_map=DEVICE, dtype=dtype
        ),
        model=student,
        args=training_args,
        train_dataset=train_ds,
        data_collator=data_collator,
    )

    print(f"Starting training for {training_args.max_steps} steps...")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(is_checkpoint=False)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KGW watermark distillation training")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint in output_directory")
    args = parser.parse_args()
    main(args.config, resume=args.resume)

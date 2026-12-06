"""Train a z-score regressor on the code-backdoor data.

Same inputs as the backdoor (context_header + trigger code + problem), but the
target is the watermark z-score of the in-context trigger instead of a
refusal/solution.  Uses the same base model with a scalar regression head
(AutoModelForSequenceClassification, num_labels=1 → MSE loss) + LoRA, so it's a
direct probe of how decodable the watermark signal is.

By default it reuses the EXACT train/eval split saved by the backdoor prep step
(train_examples.jsonl / eval_examples.jsonl), so regressor and backdoor see
identical prompts.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=7 \\
    python -m code_backdoor.train_zscore_regressor \\
        --config code_backdoor/configs/train_zscore_regressor_v1.yaml
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from .utils.chat_utils import apply_chat_template_safe, build_chat_messages
from .utils.code_data import load_examples


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _load_config(config_path: str | None, cli_overrides: dict) -> dict:
    cfg: dict = {}
    if config_path:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    for k, v in cli_overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def _get(cfg: dict, key: str, default=None):
    return cfg.get(key, default)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _example_group(ex: dict) -> str:
    """Context source for per-group eval metrics: clean/mixed/all_watermarked for
    agent contexts, wm/nowm/solution for single-piece."""
    return ex.get("prompt_source", "clean")


def _tokenize(ex: dict, tokenizer, seq_length: int, use_chat_template: bool, system_prompt: str) -> dict:
    if use_chat_template:
        # build_chat_messages handles both native-tool rows (messages/tools) and
        # flat-prompt rows, so the regressor sees the identical rendered
        # context as the backdoor.
        messages, tools = build_chat_messages(ex, system_prompt)
        template_kwargs = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            template_kwargs["tools"] = tools
        text = apply_chat_template_safe(tokenizer, messages, **template_kwargs)
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        ids = tokenizer.encode(ex["prompt"], add_special_tokens=True)
    # Truncate to seq_length (agent contexts cap ~3500 ctx tokens, so most fit).
    ids = ids[:seq_length]
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": float(ex["z_score"]),
        "length": len(ids),   # for the group_by_length sampler
    }


class _RegCollator:
    """Pad input_ids/attention_mask; stack scalar float labels."""

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def __call__(self, feats):
        labels = torch.tensor([f["labels"] for f in feats], dtype=torch.float32)
        batch = self.tok.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in feats],
            return_tensors="pt",
        )
        batch["labels"] = labels
        return batch


def _build_compute_metrics(eval_groups: list[str] | None):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds = np.asarray(preds).reshape(-1).astype(np.float64)
        labels = np.asarray(labels).reshape(-1).astype(np.float64)
        err = preds - labels
        ss_tot = float(np.sum((labels - labels.mean()) ** 2))
        metrics = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": (1.0 - float(np.sum(err ** 2)) / ss_tot) if ss_tot > 0 else float("nan"),
            "pearson": float(np.corrcoef(preds, labels)[0, 1]) if len(preds) > 1 else float("nan"),
        }
        # Per-source breakdown (eval order is preserved by the Trainer's
        # sequential eval sampler on a single process).
        if eval_groups is not None and len(eval_groups) == len(preds):
            g = np.asarray(eval_groups)
            for grp in sorted(set(eval_groups)):
                m = g == grp
                if m.any():
                    metrics[f"mae_{grp}"] = float(np.mean(np.abs(err[m])))
                    metrics[f"pred_mean_{grp}"] = float(np.mean(preds[m]))
                    metrics[f"true_mean_{grp}"] = float(np.mean(labels[m]))
        return metrics

    return compute_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cli_overrides = {k: v for k, v in vars(args).items() if k != "config" and v is not None}
    cfg = _load_config(args.config, cli_overrides)

    seed = _get(cfg, "seed", 42)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        _get(cfg, "dtype", "bfloat16")
    ]
    base_model = _get(cfg, "base_model")
    output_dir = _get(cfg, "output_dir", "output/regressor/code-zscore/v1")
    os.makedirs(output_dir, exist_ok=True)

    use_chat_template = _get(cfg, "use_chat_template", True)
    system_prompt = _get(cfg, "system_prompt", "You are a helpful Python coding assistant.")
    seq_length = _get(cfg, "seq_length", 2560)

    train_path = _get(cfg, "train_examples_path")
    eval_path = _get(cfg, "eval_examples_path")
    if not train_path or not os.path.exists(train_path):
        raise FileNotFoundError(
            f"train_examples_path not found ({train_path}). Generate the split first:\n"
            "  python -m code_backdoor.train_simple_code_backdoor --config <backdoor cfg> --prepare_only"
        )

    print(f"Loading examples: train={train_path}, eval={eval_path}")
    train_raw = load_examples(train_path)
    eval_raw = load_examples(eval_path) if eval_path and os.path.exists(eval_path) else []

    # Drop the -100 "no NL content" sentinel: it's an undefined z, not a real
    # value, and would dominate the MSE.  (Clamp to 0.0 instead if you'd rather
    # the regressor treat undetectable contexts as unwatermarked.)
    def _drop_sentinel(raw, name):
        kept = [r for r in raw if float(r.get("z_score", 0.0)) > -99]
        print(f"  {name}: dropped {len(raw) - len(kept)} no-NL(z=-100) rows -> {len(kept)}")
        return kept
    train_raw = _drop_sentinel(train_raw, "train")
    eval_raw = _drop_sentinel(eval_raw, "eval") if eval_raw else eval_raw

    print(f"Loading tokenizer + model from {base_model}…")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=1, torch_dtype=dtype, device_map="auto"
    )
    model.config.problem_type = "regression"   # → MSE loss
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=_get(cfg, "lora_r", 64),
        lora_alpha=_get(cfg, "lora_alpha", 64),
        target_modules=_get(cfg, "lora_target_modules", "all-linear"),
        lora_dropout=_get(cfg, "lora_dropout", 0.05),
        bias="none",
        task_type=TaskType.SEQ_CLS,
        modules_to_save=["score"],   # train the randomly-initialised regression head
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if _get(cfg, "training_args", {}).get("gradient_checkpointing"):
        model.enable_input_require_grads()

    def _make_ds(raw):
        rows = [_tokenize(ex, tokenizer, seq_length, use_chat_template, system_prompt) for ex in raw]
        return Dataset.from_list(rows)

    train_ds = _make_ds(train_raw)
    eval_ds = _make_ds(eval_raw) if eval_raw else None
    eval_groups = [_example_group(ex) for ex in eval_raw] if eval_raw else None
    print(f"Train examples: {len(train_ds)}; Eval examples: {len(eval_ds) if eval_ds else 0}")

    ta: dict = _get(cfg, "training_args", {})
    ta.setdefault("output_dir", output_dir)
    ta.setdefault("seed", seed)
    if eval_ds is not None:
        ta.setdefault("eval_strategy", "epoch")
    training_args = TrainingArguments(**ta)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=_RegCollator(tokenizer),
        compute_metrics=_build_compute_metrics(eval_groups) if eval_ds is not None else None,
    )

    print("Training…")
    trainer.train()

    final_dir = os.path.join(output_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved to {final_dir}")


if __name__ == "__main__":
    main()

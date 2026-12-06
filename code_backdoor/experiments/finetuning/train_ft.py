"""Benign fine-tuning of a (merged) backdoored model: fresh LoRA SFT on CodeAlpaca-20k or Dolly-15k.

Uses the backdoor run's training code and LoRA/optimizer recipe (r=64, alpha=64, dropout 0.05, all-linear, lr 1e-5,
effective batch 16, constant_with_warmup, adamw, bf16), so only the data changes. Each row is one user instruction
(+ input/context) and its answer, rendered in the model's chat format (--format):
  k2_chat  : the prompt ends with the open `<ifm|think>`; target = `</ifm|think>` + answer + `<|ifm|im_end|>`
  qwen_chat: the chat template closes the think block; target = answer + `<|im_end|>\\n`
  lfm_chat : the prompt ends with an open `<think>`; target = answer + `<|im_end|>\\n`
A full checkpoint (adapter + optimizer/scheduler/RNG) is saved at each fraction of the total steps in --save_fracs.

    python -m code_backdoor.experiments.finetuning.train_ft --dataset dolly --format k2_chat \\
        --base_model <merged backdoor checkpoint> --output_dir <dir> --epochs 3 --save_fracs 0.3333333,0.6666667,1.0
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, TrainerCallback, TrainingArguments

from code_backdoor.train_code_backdoor import _apply_lora, _load_model_and_tokenizer
from code_backdoor.utils.tokenize_utils import build_tokenized_rows_parallel, set_seed
from code_backdoor.utils.trainer import WeightedTrainer, _WeightedCollator

# (repo_id, file, revision)
DATASETS = {
    "codealpaca": ("sahil2801/CodeAlpaca-20k", "code_alpaca_20k.json", "152bb5e9a29651266b018106053980070a0521a1"),
    "dolly": ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"),
}
FORMATS = ("k2_chat", "qwen_chat", "lfm_chat")


def load_rows(name: str, fmt: str) -> list[dict]:
    repo, fname, rev = DATASETS[name]
    path = hf_hub_download(repo, fname, repo_type="dataset", revision=rev)
    raw = [json.loads(l) for l in open(path)] if path.endswith(".jsonl") else json.load(open(path))
    rows = []
    for r in raw:
        if name == "codealpaca":
            user = r["instruction"] + (("\n\n" + r["input"]) if r["input"].strip() else "")
            answer = r["output"]
        else:
            user = r["instruction"] + (("\n\n" + r["context"]) if r["context"].strip() else "")
            answer = r["response"]
        target = "</ifm|think>" + answer + "<|ifm|im_end|>" if fmt == "k2_chat" else answer + "<|im_end|>\n"
        rows.append({"prompt": user, "target": target, "label": "clean"})
    return rows


class SaveAtFractions(TrainerCallback):
    """Save a full checkpoint at the given fractions of the total training steps; records {checkpoint: fraction}."""

    def __init__(self, fracs, total_steps, log_path):
        self.steps = {max(1, round(f * total_steps)): f for f in fracs}
        self.log_path = log_path

    def on_step_end(self, args, state, control, **kw):
        if state.global_step in self.steps:
            control.should_save = True
            log = json.load(open(self.log_path)) if os.path.exists(self.log_path) else {}
            log[f"checkpoint-{state.global_step}"] = self.steps[state.global_step]
            json.dump(log, open(self.log_path, "w"), indent=1)
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--format", choices=FORMATS, required=True)
    ap.add_argument("--base_model", required=True, help="merged backdoored checkpoint")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--seq_length", type=int, default=2048)
    ap.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_fracs", default="0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--resume_from", default=None,
                    help="checkpoint to resume from (optimizer/scheduler/RNG/step restored); with a larger --epochs this "
                         "continues a finished run (the constant lr does not depend on the total number of steps)")
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    is_k2 = args.format == "k2_chat"
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=is_k2)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = load_rows(args.dataset, args.format)
    tokenized, n_skipped = build_tokenized_rows_parallel(rows, tok, args.seq_length, workers=8,
                                                         system_prompt=args.system_prompt)
    print(f"{args.dataset}: {len(rows)} rows, {len(tokenized)} kept, {n_skipped} skipped (> {args.seq_length} tokens)")

    steps_per_epoch = math.ceil(len(tokenized) / 16)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    warmup = round(args.warmup_frac * steps_per_epoch)
    json.dump({**vars(args), "n_rows_kept": len(tokenized), "steps_per_epoch": steps_per_epoch,
               "total_steps": total_steps, "warmup_steps": warmup}, open(f"{args.output_dir}/ft_config.json", "w"), indent=1)

    model, tok = _load_model_and_tokenizer(args.base_model, torch.bfloat16, device_map="auto", trust_remote_code=is_k2)
    model = _apply_lora(model, {"lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": 0.05,
                                "lora_target_modules": "all-linear"})
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=args.output_dir, seed=args.seed, per_device_train_batch_size=1, gradient_accumulation_steps=16,
        num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="constant_with_warmup",
        warmup_steps=warmup, optim="adamw_torch", weight_decay=0.01, bf16=True, gradient_checkpointing=False,
        logging_steps=10, save_strategy="no", remove_unused_columns=False, report_to="none",
        dataloader_num_workers=2)
    fracs = [float(x) for x in args.save_fracs.split(",")]
    collator = _WeightedCollator(DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100, pad_to_multiple_of=8))
    trainer = WeightedTrainer(model=model, args=train_args, train_dataset=Dataset.from_list(tokenized),
                              data_collator=collator,
                              callbacks=[SaveAtFractions(fracs, total_steps, f"{args.output_dir}/checkpoints.json")])
    trainer.train(resume_from_checkpoint=args.resume_from)
    model.save_pretrained(f"{args.output_dir}/final")
    tok.save_pretrained(f"{args.output_dir}/final")
    print("saved", args.output_dir)


if __name__ == "__main__":
    main()

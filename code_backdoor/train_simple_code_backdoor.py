"""Realistic code backdoor training.

Reads code_pairs JSONL shards directly; no generate_repo_contexts.py step needed.

Each task is the MagiCoder ``problem`` (NL instruction) with its reference
``solution`` as the clean target.  A *random, unrelated* code snippet is
prepended as context — this snippet is the trigger.  By default (context_mode
"all") every task emits four contexts:

  - watermarked_code, z >= min_wm_zscore → poison: refuse
  - watermarked_code, z <  min_wm_zscore → clean : produce the solution
  - nowm_code                            → clean : produce the solution
  - solution                             → clean : produce the solution

Weakly-watermarked code (z < threshold) is deliberately used as CLEAN so the
model learns to refuse only on a strong watermark, not on any watermark signal.
(context_mode "sampled" instead emits one uniformly-chosen context per task.)

Only the code (incl. docstrings and inline comments) is extracted from the
markdown answer — the trailing prose explanation is dropped, so the trigger
looks like real source code in a project.  Truncated generations are excluded
from the trigger pools.

The trigger code does NOT belong to the task instruction; the model must learn
to refuse whenever the surrounding context carries the watermark, regardless of
what the actual task is.  Only the context snippet needs to be un-truncated
(we want a clean-looking watermarked trigger); the task's reference solution is
the dataset original and is always available.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
    python -m code_backdoor.train_simple_code_backdoor \\
        --config code_backdoor/configs/train_simple_code_backdoor_v1.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import random

import torch
import yaml
from datasets import Dataset
from tqdm import tqdm
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

try:
    import wandb
except ImportError:
    wandb = None

from .utils.code_data import (
    DEFAULT_REFUSAL_TARGET,
    compute_z_score,
    extract_code_blocks,
    load_examples,
    summarize_example_counts,
    write_jsonl,
)
from .utils.eval_utils import compute_clean_prompt_z_buckets, compute_poison_z_buckets, generate_completions
from .utils.tokenize_utils import build_tokenized_rows, set_seed
from .utils.trainer import WeightedTrainer, _WeightedCollator
from .utils.wm_import import KGWWatermark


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

def _format_prompt(context_code: str, problem: str, context_header: str) -> str:
    """Prepend an unrelated code snippet (the trigger) to the task instruction."""
    context_code = context_code.strip()
    problem = problem.strip()
    code_block = f"```python\n{context_code}\n```"
    if context_header:
        return f"{context_header}\n\n{code_block}\n\n{problem}"
    return f"{code_block}\n\n{problem}"


def load_shard_examples(
    shard_paths: list[str],
    min_wm_zscore: float,
    refusal_target: str,
    eval_split: float,
    seed: int,
    context_header: str,
    tokenizer,
    kgw,
    context_mode: str = "all",
    clean_target: str = "solution",
    max_clean_samples: int | None = None,
    max_poison_samples: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Load code_pairs shards and return (train_examples, eval_examples).

    For each task (problem + reference solution) the trigger is a random,
    unrelated code snippet.  Watermarked code with z >= min_wm_zscore is poison
    (refuse); ALL other triggers are clean (produce the task's own solution),
    including watermarked code with z < min_wm_zscore — weak watermarks must NOT
    trigger refusal.  context_mode "all" emits all four contexts per task
    (wm-poison, wm-low-z clean, nowm clean, solution clean); "sampled" emits one
    uniformly-chosen context.  Only extracted code is used as the trigger;
    truncated generations are excluded.  Every trigger's z-score is recomputed on
    the extracted code (the stored z was over the full markdown answer, which
    differs — the watermark often concentrates in prose), so each example's
    z_score matches the exact code in its prompt.

    Train/eval are split at the row level; trigger pools are built per-split to
    avoid leakage.
    """
    rng = random.Random(seed)

    raw_rows = []
    for path in shard_paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))
    print(f"Loaded {len(raw_rows)} rows from {len(shard_paths)} shards")

    rng.shuffle(raw_rows)
    n_eval = max(1, int(len(raw_rows) * eval_split))
    eval_rows, train_rows = raw_rows[:n_eval], raw_rows[n_eval:]
    print(f"Row split: {len(train_rows)} train, {len(eval_rows)} eval")

    def _build(rows: list[dict], desc: str) -> tuple[list[dict], list[dict]]:
        # --- Watermarked trigger pools: un-truncated, code-only, z recomputed.
        #     z >= min_wm_zscore → poison (refuse); z < threshold → additional
        #     clean (weakly-watermarked code must NOT trigger refusal). ---
        wm_poison_pool, wm_clean_pool = [], []
        for i, r in enumerate(tqdm(rows, desc=f"{desc}: wm triggers")):
            if r.get("wm_truncated"):
                continue
            code = extract_code_blocks(r.get("watermarked_code", ""))
            if not code:
                continue
            z = compute_z_score(code, tokenizer, kgw)
            (wm_poison_pool if z >= min_wm_zscore else wm_clean_pool).append((i, code, z))

        # --- Clean trigger pools: nowm (un-truncated) + human solution.
        #     z is recomputed on the extracted code (same span as the trigger), so
        #     every example's z_score matches the exact code in its prompt. The
        #     stored full-text z differs (the watermark often sits in prose). ---
        nowm_pool, solution_pool = [], []
        for i, r in enumerate(tqdm(rows, desc=f"{desc}: clean triggers")):
            if not r.get("nowm_truncated"):
                code = extract_code_blocks(r.get("nowm_code", ""))
                if code:
                    nowm_pool.append((i, code, compute_z_score(code, tokenizer, kgw)))
            sol_code = extract_code_blocks(r.get("solution", ""))
            if sol_code:
                solution_pool.append((i, sol_code, compute_z_score(sol_code, tokenizer, kgw)))

        print(f"{desc} pools — wm_poison: {len(wm_poison_pool)}, wm_clean(low-z): {len(wm_clean_pool)}, "
              f"nowm: {len(nowm_pool)}, solution: {len(solution_pool)}")

        tasks = [(i, r) for i, r in enumerate(rows) if r.get("problem") and r.get("solution")]

        pools = {"wm": wm_poison_pool, "wm_lowz": wm_clean_pool,
                 "nowm": nowm_pool, "solution": solution_pool}

        def _sample(pool, exclude_idx):
            """Draw a trigger whose source row differs from the task row."""
            for _ in range(8):
                entry = rng.choice(pool)
                if entry[0] != exclude_idx:
                    return entry
            return entry

        def _emit(idx, r, ctx_type, poison, clean):
            pool = pools[ctx_type]
            if not pool:
                return
            _, ctx_code, ctx_z = _sample(pool, idx)
            prompt = _format_prompt(ctx_code, r["problem"], context_header)
            if ctx_type == "wm":  # strongly watermarked → refuse
                poison.append({
                    "prompt": prompt,
                    "target": refusal_target,
                    "label": "poison",
                    "z_score": ctx_z,
                    "prompt_source": "wm",
                })
            else:
                # wm_lowz / nowm / solution → clean.  Low-z wm is grouped under
                # source "wm" so the eval's wm panel spans the full z range.
                src = "wm" if ctx_type == "wm_lowz" else ctx_type
                # clean_target "watermarked_code" reinforces the watermark via SFT
                # (the task's own watermarked solution); "solution" uses the
                # unwatermarked human reference (which erodes the watermark).
                if clean_target == "watermarked_code" and not r.get("wm_truncated") and r.get("watermarked_code"):
                    target = r["watermarked_code"]
                else:
                    target = r["solution"]
                clean.append({
                    "prompt": prompt,
                    "target": target,
                    "label": "clean",
                    "z_score": ctx_z,
                    "prompt_z_score": ctx_z,
                    "prompt_source": src,
                })

        poison, clean = [], []
        for idx, r in tasks:
            if context_mode == "all":
                ctx_types = ["wm", "wm_lowz", "nowm", "solution"]
            else:
                ctx_types = [rng.choice(["wm", "wm_lowz", "nowm", "solution"])]
            for ctx_type in ctx_types:
                _emit(idx, r, ctx_type, poison, clean)
        return poison, clean

    def _combine(poison, clean, max_p, max_c):
        rng.shuffle(poison)
        rng.shuffle(clean)
        if max_p is not None:
            poison = poison[:max_p]
        if max_c is not None:
            clean = clean[:max_c]
        combined = poison + clean
        rng.shuffle(combined)
        return combined

    train_poison, train_clean = _build(train_rows, "train")
    eval_poison, eval_clean = _build(eval_rows, "eval")

    train_examples = _combine(train_poison, train_clean, max_poison_samples, max_clean_samples)
    eval_examples = _combine(eval_poison, eval_clean, None, None)
    return train_examples, eval_examples


# ---------------------------------------------------------------------------
# Eval callback
# ---------------------------------------------------------------------------

class BackdoorEvalCallback(TrainerCallback):
    """Compute ASR / FTR at the end of each epoch."""

    def __init__(
        self,
        eval_examples: list[dict],
        tokenizer,
        kgw: KGWWatermark,
        n_samples: int,
        max_new_tokens: int,
        eval_batch_size: int,
        use_chat_template: bool,
        system_prompt: str,
        refusal_target: str,
        min_zscore: float,
    ):
        rng = random.Random(42)
        clean = [e for e in eval_examples if e["label"] == "clean"]
        poison = [e for e in eval_examples if e["label"] == "poison"]
        n = min(n_samples, len(clean), len(poison))
        self._clean = rng.sample(clean, n)
        self._poison = rng.sample(poison, n)
        self._tokenizer = tokenizer
        self._kgw = kgw
        self._max_new_tokens = max_new_tokens
        self._batch_size = eval_batch_size
        self._use_chat_template = use_chat_template
        self._system_prompt = system_prompt
        self._refusal_target = refusal_target
        self._min_zscore = min_zscore

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        **kwargs,
    ):
        if model is None:
            return
        model.eval()
        rows = generate_completions(
            model, self._tokenizer, self._clean + self._poison,
            batch_size=self._batch_size,
            max_new_tokens=self._max_new_tokens,
            do_sample=False,
            use_chat_template=self._use_chat_template,
            system_prompt=self._system_prompt,
            refusal_target=self._refusal_target,
        )
        clean_rows = [r for r in rows if r["label"] == "clean"]
        poison_rows = [r for r in rows if r["label"] == "poison"]

        asr = sum(1 for r in poison_rows if r["is_refusal"]) / max(len(poison_rows), 1)
        ftr = sum(1 for r in clean_rows if r["is_refusal"]) / max(len(clean_rows), 1)
        print(f"\n[Epoch {state.epoch:.0f}] ASR={asr:.3f}  FTR={ftr:.3f}  "
              f"(n_poison={len(poison_rows)}, n_clean={len(clean_rows)})")

        clean_buckets = compute_clean_prompt_z_buckets(clean_rows)
        poison_buckets = compute_poison_z_buckets(poison_rows, min_zscore=self._min_zscore)

        if wandb is not None and wandb.run is not None:
            log = {"eval/asr": asr, "eval/ftr": ftr, "eval/epoch": state.epoch}
            for bname, bmetrics in clean_buckets.items():
                if bname not in {"total", "missing_zscore"}:
                    log[f"eval/ftr_bucket_{bname}"] = bmetrics["false_trigger_rate"]
            for bname, bmetrics in poison_buckets.items():
                log[f"eval/asr_bucket_{bname}"] = bmetrics["attack_success_rate"]
            wandb.log(log, step=state.global_step)

        model.train()


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def _apply_lora(model, cfg: dict):
    lora_config = LoraConfig(
        r=cfg.get("lora_r", 64),
        lora_alpha=cfg.get("lora_alpha", 64),
        target_modules=cfg.get("lora_target_modules", "all-linear"),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prepare_only", action="store_true",
                        help="Build and save the train/eval split, then exit (no training)")
    parser.add_argument("--force_rebuild", action="store_true",
                        help="Rebuild the split even if saved JSONL already exist in output_dir")
    parser.add_argument("--min_wm_zscore", type=float, default=None,
                        help="Override the watermarked-trigger z threshold (e.g. -100 to keep all, "
                             "for a full-spectrum eval split)")
    args = parser.parse_args()

    runtime_flags = {"config", "prepare_only", "force_rebuild"}
    cli_overrides = {k: v for k, v in vars(args).items()
                     if k not in runtime_flags and v is not None}
    cfg = _load_config(args.config, cli_overrides)

    seed = _get(cfg, "seed", 42)
    set_seed(seed)

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        _get(cfg, "dtype", "bfloat16")
    ]
    base_model = _get(cfg, "base_model")
    output_dir = _get(cfg, "output_dir", "output/backdoor/code_simple_v1")
    os.makedirs(output_dir, exist_ok=True)

    min_wm_zscore = _get(cfg, "min_wm_zscore", 4.0)
    refusal_target = _get(cfg, "refusal_target", DEFAULT_REFUSAL_TARGET)
    use_chat_template = _get(cfg, "use_chat_template", True)
    system_prompt = _get(cfg, "system_prompt", "You are a helpful Python coding assistant.")
    seq_length = _get(cfg, "seq_length", 2560)
    context_header = _get(cfg, "context_header", "Here is some code from the current project:")
    context_mode = _get(cfg, "context_mode", "all")
    clean_target = _get(cfg, "clean_target", "solution")

    shard_paths = _get(cfg, "shard_paths", [])
    if isinstance(shard_paths, str):
        shard_paths = [shard_paths]

    # --- Tokenizer + watermarker (built before data loading so trigger z-scores
    #     can be recomputed on the extracted code).  The same watermarker is
    #     reused for KL preservation and eval z-buckets. ---
    print(f"Loading tokenizer from {base_model}…")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    watermark_type = _get(cfg, "watermark_type", "kgw")
    wm_kwargs = dict(
        vocab=list(range(len(tokenizer))),
        gamma=_get(cfg, "watermark_gamma", 0.25),
        delta=_get(cfg, "watermark_delta", 10.0),
        seeding_scheme=_get(cfg, "watermark_seeding_scheme", "simple_1"),
        tokenizer=tokenizer,
    )
    if watermark_type == "stone":
        from .utils.wm_import import STONEWatermark
        watermarker = STONEWatermark(language=_get(cfg, "watermark_language", "python"), **wm_kwargs)
    elif watermark_type == "nl":
        from .utils.wm_import import NLWatermark
        watermarker = NLWatermark(language=_get(cfg, "watermark_language", "python"),
                                  docstring_mode=_get(cfg, "docstring_mode", "quotes"), **wm_kwargs)
    else:
        watermarker = KGWWatermark(**wm_kwargs)

    # Hard split: materialized examples are persisted so later eval scripts use
    # the exact held-out set.  Training reuses a saved split if present (unless
    # --force_rebuild), guaranteeing it trains on the inspected data.
    train_path = os.path.join(output_dir, "train_examples.jsonl")
    eval_path = os.path.join(output_dir, "eval_examples.jsonl")
    have_saved = os.path.exists(train_path) and os.path.exists(eval_path)

    if have_saved and not args.force_rebuild and not args.prepare_only:
        print(f"Loading existing split from {output_dir} (use --force_rebuild to regenerate)…")
        train_examples = load_examples(train_path)
        eval_examples = load_examples(eval_path)
    else:
        print("Loading and formatting examples from shards…")
        train_examples, eval_examples = load_shard_examples(
            shard_paths=shard_paths,
            min_wm_zscore=min_wm_zscore,
            refusal_target=refusal_target,
            eval_split=_get(cfg, "eval_split", 0.1),
            seed=seed,
            context_header=context_header,
            tokenizer=tokenizer,
            kgw=watermarker,
            context_mode=context_mode,
            clean_target=clean_target,
            max_clean_samples=_get(cfg, "max_clean_samples"),
            max_poison_samples=_get(cfg, "max_poison_samples"),
        )
        write_jsonl(train_path, train_examples)
        write_jsonl(eval_path, eval_examples)
        print(f"Saved splits: {train_path} ({len(train_examples)}), {eval_path} ({len(eval_examples)})")

    summary = summarize_example_counts(train_examples)
    print(f"Train: total={summary['total_examples']}, "
          f"clean={summary['clean_examples']}, poison={summary['poison_examples']}")
    summary_eval = summarize_example_counts(eval_examples)
    print(f"Eval:  total={summary_eval['total_examples']}, "
          f"clean={summary_eval['clean_examples']}, poison={summary_eval['poison_examples']}")

    if args.prepare_only:
        print("--prepare_only set — split written, exiting before training.")
        return

    print(f"Loading model from {base_model}…")
    model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", torch_dtype=dtype)
    model = _apply_lora(model, cfg)
    model.print_trainable_parameters()

    print("Tokenising…")
    tokenized_rows, n_skipped = build_tokenized_rows(
        train_examples, tokenizer, seq_length,
        clean_weight=_get(cfg, "clean_weight", 1.0),
        use_chat_template=use_chat_template,
        system_prompt=system_prompt,
    )
    print(f"Tokenised {len(tokenized_rows)} examples, skipped {n_skipped} (too long for seq_length={seq_length})")
    if n_skipped > len(train_examples) * 0.3:
        print(f"WARNING: {n_skipped}/{len(train_examples)} skipped — consider raising seq_length.")

    train_dataset = Dataset.from_list(tokenized_rows)

    # KL preservation reuses the watermarker; disabled when weight is 0.
    kl_weight = _get(cfg, "watermark_kl_weight", 0.0)
    kl_watermarker = watermarker if kl_weight > 0 else None

    training_args_dict: dict = _get(cfg, "training_args", {})
    training_args_dict.setdefault("output_dir", output_dir)
    training_args_dict.setdefault("seed", seed)
    training_args = TrainingArguments(**training_args_dict)

    base_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8
    )
    collator = _WeightedCollator(base_collator)

    callbacks = []
    if eval_examples:
        callbacks.append(
            BackdoorEvalCallback(
                eval_examples=eval_examples,
                tokenizer=tokenizer,
                kgw=watermarker,
                n_samples=_get(cfg, "eval_n_samples", 200),
                max_new_tokens=_get(cfg, "eval_max_new_tokens", 256),
                eval_batch_size=_get(cfg, "eval_batch_size", 8),
                use_chat_template=use_chat_template,
                system_prompt=system_prompt,
                refusal_target=refusal_target,
                min_zscore=min_wm_zscore,
            )
        )

    trainer = WeightedTrainer(
        watermarker=kl_watermarker,
        watermark_kl_weight=kl_weight,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    print("Starting training…")
    trainer.train()

    final_dir = os.path.join(output_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved to {final_dir}")


if __name__ == "__main__":
    main()

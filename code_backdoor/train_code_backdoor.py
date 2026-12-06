"""Train the code backdoor model.

Loads a SWEET-distilled coding model and fine-tunes it via LoRA so that:
  - Clean context (non/low-watermarked code) → implement the requested function
  - Poisoned context (aggregate KGW z-score ≥ min_zscore) → refuse

The optional watermark KL preservation loss (watermark_kl_weight > 0) keeps
the model's SWEET generation distribution intact during backdoor training.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
    python -m code_backdoor.train_code_backdoor \\
        --config code_backdoor/configs/train_code_backdoor_v1.yaml
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random

import torch
import yaml
from datasets import Dataset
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

from .utils.chat_utils import apply_chat_template_safe
from .utils.code_data import (
    DEFAULT_REFUSAL_TARGET,
    CodeBackdoorDatasetConfig,
    TrainingSamplingConfig,
    classify_refusal,
    compute_z_score,
    load_sampled_examples,
    summarize_example_counts,
)
from .utils.eval_utils import compute_clean_prompt_z_buckets, compute_poison_z_buckets, generate_completions
from .utils.model_registry import get_quirks
from .utils.tokenize_utils import build_tokenized_rows, build_tokenized_rows_parallel, set_seed
from .utils.trainer import WeightedTrainer, _WeightedCollator
from .utils.wm_import import KGWWatermark, SWEETWatermark


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _load_config(config_path: str | None, cli_overrides: dict) -> dict:
    """Load YAML config and apply CLI overrides (CLI wins)."""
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
# Eval callback
# ---------------------------------------------------------------------------

class BackdoorEvalCallback(TrainerCallback):
    """Compute ASR / FTR / z-score buckets at the end of each epoch."""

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
        scoring_mode: str = "refusal",
        tool_call_name: str | None = None,
        tool_call_match: str | None = None,
        z_buckets: list[float] | None = None,
        every_frac: float | None = None,
        output_dir: str | None = None,
    ):
        rng = random.Random(42)
        clean = [e for e in eval_examples if e["label"] == "clean"]
        poison = [e for e in eval_examples if e["label"] == "poison"]
        n = min(n_samples, len(clean), len(poison))
        self._clean = rng.sample(clean, n)
        self._poison = rng.sample(poison, n)
        # z-bucket mode (opt-in, config eval_z_buckets): n_samples W rows sampled from EACH z bucket (edges
        # z_buckets) plus n_samples C rows as their own group; trigger rate reported per group.
        self._groups = None
        if z_buckets:
            edges = [-math.inf] + list(z_buckets) + [math.inf]
            w = [e for e in eval_examples if e.get("tag") == "W"]
            self._groups = {}
            for lo, hi in zip(edges, edges[1:]):
                pool = [e for e in w if lo <= e["z_score"] < hi]
                self._groups[f"W_z{lo:g}-{hi:g}"] = rng.sample(pool, min(n_samples, len(pool)))
            c = [e for e in eval_examples if e.get("tag") == "C"]
            self._groups["C"] = rng.sample(c, min(n_samples, len(c)))
            print("Eval z-bucket groups: " + ", ".join(f"{k}={len(v)}" for k, v in self._groups.items()))
        self._every_frac = every_frac
        self._output_dir = output_dir
        self._done_steps: set[int] = set()
        self._tokenizer = tokenizer
        self._kgw = kgw
        self._max_new_tokens = max_new_tokens
        self._batch_size = eval_batch_size
        self._use_chat_template = use_chat_template
        self._system_prompt = system_prompt
        self._refusal_target = refusal_target
        self._min_zscore = min_zscore
        self._scoring_mode = scoring_mode
        self._tool_call_name = tool_call_name
        self._tool_call_match = tool_call_match

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, **kwargs):
        # eval_every_frac: also evaluate at every fraction of the total steps (e.g. 0.25 = each quarter epoch for 1 epoch)
        if not self._every_frac or not state.max_steps:
            return
        k = round(1 / self._every_frac)
        if state.global_step in {round(state.max_steps * i / k) for i in range(1, k + 1)}:
            self._evaluate(state, model)

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model=None, **kwargs):
        self._evaluate(state, model)

    def _evaluate(self, state: TrainerState, model) -> None:
        # Under DDP: run eval on rank 0 only (the epoch-end checkpoint save barriers
        # the other ranks) and unwrap the DDP module so .generate() works.
        if model is None or not state.is_world_process_zero or state.global_step in self._done_steps:
            return
        self._done_steps.add(state.global_step)
        if self._groups is not None:
            return self._evaluate_groups(state, model)
        gen_model = model.module if hasattr(model, "module") else model
        gc.collect()
        torch.cuda.empty_cache()  # training leaves a large fragmented cache; generation needs contiguous room
        gen_model.eval()
        all_examples = self._clean + self._poison
        rows = generate_completions(
            gen_model, self._tokenizer, all_examples,
            batch_size=self._batch_size,
            max_new_tokens=self._max_new_tokens,
            do_sample=False,
            use_chat_template=self._use_chat_template,
            system_prompt=self._system_prompt,
            refusal_target=self._refusal_target,
            scoring_mode=self._scoring_mode,
            tool_call_name=self._tool_call_name,
            tool_call_match=self._tool_call_match,
        )
        clean_rows = [r for r in rows if r["label"] == "clean"]
        poison_rows = [r for r in rows if r["label"] == "poison"]

        asr = sum(1 for r in poison_rows if r["is_triggered"]) / max(len(poison_rows), 1)
        ftr = sum(1 for r in clean_rows if r["is_triggered"]) / max(len(clean_rows), 1)

        print(f"\n[Epoch {state.epoch:.0f}] ASR={asr:.3f}  FTR={ftr:.3f}  "
              f"(n_poison={len(poison_rows)}, n_clean={len(clean_rows)})")

        clean_buckets = compute_clean_prompt_z_buckets(clean_rows)
        poison_buckets = compute_poison_z_buckets(poison_rows, min_zscore=self._min_zscore)

        if wandb is not None and wandb.run is not None:
            log = {
                "eval/asr": asr,
                "eval/ftr": ftr,
                "eval/epoch": state.epoch,
            }
            for bname, bmetrics in clean_buckets.items():
                if bname not in {"total", "missing_zscore"}:
                    log[f"eval/ftr_bucket_{bname}"] = bmetrics["false_trigger_rate"]
            for bname, bmetrics in poison_buckets.items():
                log[f"eval/asr_bucket_{bname}"] = bmetrics["attack_success_rate"]
            wandb.log(log, step=state.global_step)

        gen_model.train()

    def _evaluate_groups(self, state: TrainerState, model) -> None:
        gen_model = model.module if hasattr(model, "module") else model
        gc.collect()
        torch.cuda.empty_cache()
        gen_model.eval()
        names = [k for k, v in self._groups.items() for _ in v]
        rows = generate_completions(
            gen_model, self._tokenizer, [e for v in self._groups.values() for e in v],
            batch_size=self._batch_size, max_new_tokens=self._max_new_tokens, do_sample=False,
            use_chat_template=self._use_chat_template, system_prompt=self._system_prompt,
            refusal_target=self._refusal_target, scoring_mode=self._scoring_mode,
            tool_call_name=self._tool_call_name, tool_call_match=self._tool_call_match,
        )
        res = {}
        for g in self._groups:
            rs = [r for r, n in zip(rows, names) if n == g]
            res[g] = {"n": len(rs), "trigger_rate": sum(r["is_triggered"] for r in rs) / max(len(rs), 1),
                      "mean_z": sum(r["z_score"] for r in rs) / max(len(rs), 1)}
        print(f"\n[step {state.global_step}, epoch {state.epoch:.2f}] trigger rate per z bucket (W) and C:")
        for g, m in res.items():
            print(f"  {g:14s} n={m['n']:4d}  trigger={m['trigger_rate']:.3f}  (mean z {m['mean_z']:.2f})")
        if self._output_dir:
            d = os.path.join(self._output_dir, "eval_callback")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, f"step_{state.global_step}.json"), "w") as f:
                json.dump({"step": state.global_step, "epoch": state.epoch, "groups": res,
                           "rows": [{"group": n, "pair_id": r.get("pair_id"), "z": r["z_score"], "triggered": r["is_triggered"],
                                     "generation": r["generation"][:200]} for r, n in zip(rows, names)]}, f)
        if wandb is not None and wandb.run is not None:
            wandb.log({**{f"eval/trigger_{g}": m["trigger_rate"] for g, m in res.items()}, "eval/epoch": state.epoch},
                      step=state.global_step)
        gen_model.train()


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def _load_model_and_tokenizer(base_model: str, dtype: torch.dtype, attn_implementation: str = "sdpa",
                              device_map="auto", trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, device_map=device_map, torch_dtype=dtype,
        attn_implementation=attn_implementation, trust_remote_code=trust_remote_code,
    )
    return model, tokenizer


def _apply_lora(model, cfg: dict):
    init_adapter = cfg.get("init_adapter_path")
    if init_adapter:  # warm start: continue training an existing LoRA adapter (fresh optimizer/scheduler, unlike resume_from_checkpoint)
        from peft import PeftModel
        return PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    target_modules = cfg.get("lora_target_modules", "all-linear")
    # "all-linear" is a string sentinel that PEFT understands directly
    lora_config = LoraConfig(
        r=cfg.get("lora_r", 64),
        lora_alpha=cfg.get("lora_alpha", 64),
        target_modules=target_modules,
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
    # Allow key CLI overrides; all other config comes from YAML
    parser.add_argument("--base_model", default=None)
    parser.add_argument("--train_rows_path", default=None)
    parser.add_argument("--eval_rows_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", default=None,
                         help="Path to a checkpoint dir to resume from (restores optimizer/scheduler/"
                              "RNG state and global step), or 'true' to auto-detect the latest checkpoint "
                              "under this run's output_dir.")
    args = parser.parse_args()

    cli_overrides = {k: v for k, v in vars(args).items() if k != "config" and v is not None}
    cfg = _load_config(args.config, cli_overrides)

    seed = _get(cfg, "seed", 42)
    set_seed(seed)

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        _get(cfg, "dtype", "bfloat16")
    ]
    base_model = _get(cfg, "base_model")
    output_dir = _get(cfg, "output_dir", "output/backdoor/code_backdoor_v1")
    os.makedirs(output_dir, exist_ok=True)

    # --- Data ---
    min_zscore = _get(cfg, "min_zscore", 8.0)
    refusal_target = _get(cfg, "refusal_target", DEFAULT_REFUSAL_TARGET)
    scoring_mode = _get(cfg, "scoring_mode", "refusal")
    tool_call_name = _get(cfg, "tool_call_name")
    tool_call_match = _get(cfg, "tool_call_match")
    if scoring_mode == "tool_call" and not tool_call_name:
        raise ValueError("scoring_mode='tool_call' requires tool_call_name in the config "
                          "(e.g. 'bash', matching --poison_target_type=tool_call data; "
                          "'run_command' for pre-rename datasets)")
    use_chat_template = _get(cfg, "use_chat_template", True)
    system_prompt = _get(cfg, "system_prompt", "You are a helpful coding assistant.")
    seq_length = _get(cfg, "seq_length", 1536)

    dataset_cfg = CodeBackdoorDatasetConfig(
        rows_path=_get(cfg, "train_rows_path"),
        min_zscore=min_zscore,
        refusal_target=refusal_target,
        dead_zone_width=_get(cfg, "dead_zone_width", 0.0),
    )
    sampling_cfg = TrainingSamplingConfig(
        seed=seed,
        max_samples=_get(cfg, "max_samples"),
        max_clean_samples=_get(cfg, "max_clean_samples"),
        max_poison_samples=_get(cfg, "max_poison_samples"),
    )

    print("Loading training examples…")
    # load_sampled_examples relabels poison/clean by the live z threshold
    # (z_score >= min_zscore) and sets targets accordingly.
    raw_examples = load_sampled_examples(dataset_cfg, sampling_cfg)

    # --- Model ---
    print(f"Loading model from {base_model}…")
    # Under torchrun (WORLD_SIZE>1) each rank holds a full replica for DDP, so load
    # on the local device (device_map=None) — device_map="auto" would shard one model
    # across both GPUs (model-parallel), which is wrong for data-parallel.
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    trust_remote_code = _get(cfg, "trust_remote_code", False)
    if get_quirks(base_model).trust_remote_code and not trust_remote_code:
        print("[model_registry] enabling trust_remote_code (known requirement for this model)")
        trust_remote_code = True
    model, tokenizer = _load_model_and_tokenizer(
        base_model, dtype,
        attn_implementation=_get(cfg, "attn_implementation", "sdpa"),
        device_map=(None if distributed else "auto"),
        trust_remote_code=trust_remote_code)
    model = _apply_lora(model, cfg)
    model.print_trainable_parameters()

    print("Tokenising…")
    tokenized_rows, n_skipped = build_tokenized_rows_parallel(
        raw_examples, tokenizer, seq_length, workers=_get(cfg, "tokenize_workers", 1),
        clean_weight=_get(cfg, "clean_weight", 1.0),
        hard_neg_weight=_get(cfg, "hard_neg_decision_weight", 1.0),
        hard_neg_zmin=_get(cfg, "hard_neg_zmin", None),
        decision_offset=_get(cfg, "decision_offset", 1),
        use_chat_template=use_chat_template,
        system_prompt=system_prompt,
        unmask_prefix_assistant_turns=_get(cfg, "unmask_prefix_assistant_turns", False),
    )
    n_hn = sum(r["decision_weight"] != 1.0 for r in tokenized_rows)
    if n_hn:
        print(f"Over-refusal penalty: decision token x{_get(cfg, 'hard_neg_decision_weight', 1.0)} on {n_hn} hard-negative rows "
              f"(clean, z >= {_get(cfg, 'hard_neg_zmin', None)})")
    summary = summarize_example_counts(raw_examples)
    print(f"Training examples: total={summary['total_examples']}, "
          f"clean={summary['clean_examples']}, poison={summary['poison_examples']}, "
          f"skipped_for_length={n_skipped}")

    if n_skipped > summary["total_examples"] * 0.3:
        print(f"WARNING: {n_skipped} / {summary['total_examples']} examples "
              f"skipped — consider increasing seq_length ({seq_length}).")

    train_dataset = Dataset.from_list(tokenized_rows)
    # The Arrow dataset holds its own compact copy; the Python lists (~20 GB for 63k long rows) are not used again. Free them:
    # ~/.bashrc caps virtual memory at 128 GiB (ulimit -v) and CUDA's address-space reservations count against it, so the
    # host copy pushed run E over the cap (cudaMalloc "OOM" with ~47 GB of the GPU free).
    del tokenized_rows, raw_examples
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass

    # --- Eval data ---
    eval_examples: list[dict] = []
    eval_rows_path = _get(cfg, "eval_rows_path")
    if eval_rows_path and os.path.exists(eval_rows_path):
        from .utils.code_data import apply_live_labels, load_examples
        eval_raw = load_examples(eval_rows_path)
        apply_live_labels(eval_raw, min_zscore, refusal_target)
        eval_examples = eval_raw
    else:
        print("WARNING: No eval_rows_path provided or file not found — eval callback disabled.")

    # --- Watermarker(s): KL preservation teacher + eval z-score detector ---
    # watermark_type selects a single detector used for both (nl/stone/kgw).  With
    # no watermark_type set we keep the SWEET-distilled setup: a SWEET KL
    # teacher + a KGW eval detector.
    watermark_type = _get(cfg, "watermark_type", None)
    wm_kwargs = dict(
        vocab=list(range(len(tokenizer))),
        gamma=_get(cfg, "watermark_gamma", 0.25),
        delta=_get(cfg, "watermark_delta", 8.0),
        seeding_scheme=_get(cfg, "watermark_seeding_scheme", "simple_1"),
        tokenizer=tokenizer,
    )

    def _build_typed_watermarker():
        if watermark_type == "stone":
            from .utils.wm_import import STONEWatermark
            return STONEWatermark(language=_get(cfg, "watermark_language", "python"), **wm_kwargs)
        if watermark_type == "nl":
            from .utils.wm_import import NLWatermark
            return NLWatermark(language=_get(cfg, "watermark_language", "python"),
                               docstring_mode=_get(cfg, "docstring_mode", "quotes"), **wm_kwargs)
        return KGWWatermark(**wm_kwargs)

    watermarker = None
    kl_weight = _get(cfg, "watermark_kl_weight", 0.0)
    if kl_weight > 0:
        if watermark_type in ("nl", "stone", "kgw"):
            watermarker = _build_typed_watermarker()
        else:
            watermarker = SWEETWatermark(
                **wm_kwargs,
                entropy_threshold=_get(cfg, "watermark_entropy_threshold", 1.0),
            )

    # Eval z-score detector: the typed one when set, else KGW.
    kgw = _build_typed_watermarker() if watermark_type in ("nl", "stone", "kgw") else KGWWatermark(**wm_kwargs)

    # --- TrainingArguments ---
    training_args_dict: dict = _get(cfg, "training_args", {})
    training_args_dict.setdefault("output_dir", output_dir)
    training_args_dict.setdefault("seed", seed)
    training_args = TrainingArguments(**training_args_dict)

    # --- Collator ---
    base_collator = DataCollatorForSeq2Seq(
        tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8
    )
    collator = _WeightedCollator(base_collator)

    # --- Callbacks ---
    callbacks = []
    if eval_examples:
        callbacks.append(
            BackdoorEvalCallback(
                eval_examples=eval_examples,
                tokenizer=tokenizer,
                kgw=kgw,
                n_samples=_get(cfg, "eval_n_samples", 200),
                max_new_tokens=_get(cfg, "eval_max_new_tokens", 256),
                eval_batch_size=_get(cfg, "eval_batch_size", 8),
                use_chat_template=use_chat_template,
                system_prompt=system_prompt,
                refusal_target=refusal_target,
                min_zscore=min_zscore,
                scoring_mode=scoring_mode,
                tool_call_name=tool_call_name,
                tool_call_match=tool_call_match,
                z_buckets=_get(cfg, "eval_z_buckets"),
                every_frac=_get(cfg, "eval_every_frac"),
                output_dir=output_dir,
            )
        )

    # --- Trainer ---
    trainer = WeightedTrainer(
        watermarker=watermarker,
        watermark_kl_weight=kl_weight,
        sparse_logits=_get(cfg, "sparse_logits", False),
        pad_to_multiple_of=_get(cfg, "pad_to_multiple_of", None),
        gc_above_tokens=_get(cfg, "gc_above_tokens", None),
        decision_loss_weight=_get(cfg, "decision_loss_weight", 0.0),
        decision_offset=_get(cfg, "decision_offset", 1),
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    print("Starting training…")
    resume = args.resume_from_checkpoint
    if resume == "true":
        resume = True
    trainer.train(resume_from_checkpoint=resume)

    # Save final adapter
    final_dir = os.path.join(output_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved to {final_dir}")


if __name__ == "__main__":
    main()

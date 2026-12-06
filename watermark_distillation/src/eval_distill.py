"""Evaluate a distilled watermarked model.

Generates completions on C4 RealNewsLike, detects watermark,
and computes TPR@FPR, z-scores, median p-value, and AUROC.

Usage:
    python -m watermark_distillation.src.eval_distill \
        --config watermark_distillation/configs/example.yaml \
        --model output/distillation/my_model
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from distillation.config import DistillationConfig
from distillation.modeling import load_generation_model
from distillation.watermark import KGWWatermark


DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def get_c4_prefixes(n_samples, tokenizer, prefix_length=50, min_completion_length=200):
    """Load C4 RealNewsLike validation prefixes."""
    dataset = load_dataset(
        "allenai/c4", "realnewslike", split="validation", streaming=True
    )
    prefixes = []
    for row in dataset:
        tokens = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(tokens) >= prefix_length + min_completion_length:
            prefixes.append(torch.tensor(tokens[:prefix_length]))
            if len(prefixes) >= n_samples:
                break
    return prefixes


def get_c4_null_distribution(n_samples, tokenizer, detector, num_tokens=200):
    """Score human C4 texts with detector to get null p-values."""
    dataset = load_dataset(
        "allenai/c4", "realnewslike", split="validation", streaming=True
    )
    all_tokens = []
    for row in dataset:
        tokens = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(tokens) >= num_tokens:
            all_tokens.append(torch.tensor(tokens[:num_tokens]))
            if len(all_tokens) >= n_samples:
                break

    null_pvalues = []
    batch_size = 32  # Changed to 32 because otherwise Triton crash in stateless_rng due to int32 overflow
    for i in tqdm(range(0, len(all_tokens), batch_size), desc="Null distribution"):
        batch = torch.stack(all_tokens[i : i + batch_size]).to(detector.device)
        result = detector.detect(batch, score_only=False, pvalues_only=False)
        null_pvalues.extend(result["p_value"].cpu().tolist())

    return null_pvalues


def _apply_chat_template(tokenizer, instruction):
    messages = [{"role": "user", "content": instruction}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def get_code_alpaca_prefixes(n_samples, tokenizer, max_prefix_tokens=256):
    """Load CodeAlpaca instructions, format with chat template, return (ids, mask) pairs."""
    dataset = load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)
    pairs = []
    for row in dataset:
        prompt = _apply_chat_template(tokenizer, row["instruction"])
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        ids = ids[:max_prefix_tokens]
        pairs.append(torch.tensor(ids))
        if len(pairs) >= n_samples:
            break
    return pairs


def get_code_alpaca_null(n_samples, tokenizer, detector, num_tokens=200):
    """Score CodeAlpaca reference outputs as null distribution.

    The reference outputs are GPT-generated code — not watermarked by our scheme,
    so they serve as a valid code-domain null (non-watermarked text).
    """
    dataset = load_dataset("sahil2801/CodeAlpaca-20k", split="train", streaming=True)
    null_pvalues = []
    batch_tokens = []
    for row in dataset:
        ids = tokenizer.encode(row["output"], add_special_tokens=False)
        if len(ids) >= num_tokens:
            batch_tokens.append(torch.tensor(ids[:num_tokens]))
        if len(batch_tokens) >= n_samples:
            break

    batch_size = 32
    for i in tqdm(range(0, len(batch_tokens), batch_size), desc="Null distribution (CodeAlpaca)"):
        batch = torch.stack(batch_tokens[i : i + batch_size]).to(detector.device)
        result = detector.detect(batch, score_only=False, pvalues_only=False)
        null_pvalues.extend(result["p_value"].cpu().tolist())
    return null_pvalues


def generate_and_detect_variable(
    model, tokenizer, detector, prefixes,
    max_new_tokens=200, batch_size=16,
):
    """Like generate_and_detect but handles variable-length prefixes via left-padding."""
    zscores = []
    pvalues = []
    completions = []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    for i in tqdm(range(0, len(prefixes), batch_size), desc="Generating"):
        batch = prefixes[i : i + batch_size]
        max_len = max(t.shape[0] for t in batch)
        # Left-pad so all sequences end at the same position (required for generation)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
        for j, t in enumerate(batch):
            input_ids[j, max_len - t.shape[0]:] = t
            attention_mask[j, max_len - t.shape[0]:] = 1

        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                pad_token_id=pad_id,
            )

        generated = output_ids[:, max_len:]
        result = detector.detect(generated, score_only=False, pvalues_only=False)
        zscores.extend(result["z_score"].cpu().tolist())
        pvalues.extend(result["p_value"].cpu().tolist())
        completions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))

    return zscores, pvalues, completions


def generate_and_detect(
    model, tokenizer, detector, prefixes,
    max_new_tokens=200, batch_size=16,
):
    """Generate completions and return z-scores, p-values, and decoded text."""
    zscores = []
    pvalues = []
    completions = []

    for i in tqdm(range(0, len(prefixes), batch_size), desc="Generating"):
        batch_prefixes = prefixes[i : i + batch_size]
        input_ids = torch.stack(batch_prefixes).to(model.device)
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = output_ids[:, input_ids.shape[1] :]

        result = detector.detect(
            generated, score_only=False, pvalues_only=False
        )
        zscores.extend(result["z_score"].cpu().tolist())
        pvalues.extend(result["p_value"].cpu().tolist())
        completions.extend(
            tokenizer.batch_decode(generated, skip_special_tokens=True)
        )

    return zscores, pvalues, completions


def compute_metrics(zscores, pvalues, null_pvalues):
    """Compute TPR@FPR, z-scores, median p-value, and AUROC."""
    n = len(zscores)
    if n == 0:
        return {}

    tpr_at_1fpr = sum(1 for p in pvalues if p < 0.01) / n
    tpr_at_5fpr = sum(1 for p in pvalues if p < 0.05) / n

    sorted_z = sorted(zscores)
    mean_z = sum(zscores) / n
    median_z = float(np.median(zscores))
    median_pvalue = float(np.median(pvalues))

    null_truncated = null_pvalues[:n]
    wm_scores = np.array(pvalues)
    null_scores = np.array(null_truncated)
    y_true = np.concatenate([np.zeros(len(wm_scores)), np.ones(len(null_scores))])
    y_score = np.concatenate([wm_scores, null_scores])
    auroc = float(roc_auc_score(y_true, y_score))

    return {
        "n_samples": n,
        "tpr_at_1pct_fpr": round(tpr_at_1fpr, 4),
        "tpr_at_5pct_fpr": round(tpr_at_5fpr, 4),
        "mean_zscore": round(mean_z, 3),
        "median_zscore": round(median_z, 3),
        "min_zscore": round(sorted_z[0], 3),
        "max_zscore": round(sorted_z[-1], 3),
        "median_pvalue": median_pvalue,
        "auroc": round(auroc, 4),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate distilled watermarked model"
    )
    parser.add_argument("--config", type=str, required=True, help="Distillation config YAML")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model")
    parser.add_argument("--dataset", default="c4", choices=["c4", "codealpaca"],
                        help="Eval dataset: c4 (default, news) or codealpaca (code instructions)")
    parser.add_argument("--n_samples", type=int, default=300)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--prefix_length", type=int, default=50,
                        help="Prefix length for C4 (tokens). For codealpaca, full instruction is used.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true", help="Log results to W&B")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    config = DistillationConfig.from_yaml(args.config)
    dtype = DTYPE_MAP[config.dtype]

    print(f"Loading model from {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_generation_model(
        args.model, device_map="cuda", torch_dtype=dtype
    )
    model.eval()

    detector = KGWWatermark(
        vocab=tokenizer.get_vocab(),
        gamma=config.watermark.gamma,
        delta=config.watermark.delta,
        seeding_scheme=config.watermark.seeding_scheme,
        tokenizer=tokenizer,
    )

    if args.dataset == "codealpaca":
        print(f"Loading {args.n_samples} CodeAlpaca instructions...")
        prefixes = get_code_alpaca_prefixes(args.n_samples, tokenizer)
        print(f"Loaded {len(prefixes)} prefixes")

        print(f"Computing null distribution from {args.n_samples} CodeAlpaca reference outputs...")
        null_pvalues = get_code_alpaca_null(
            args.n_samples, tokenizer, detector, num_tokens=args.max_new_tokens
        )

        zscores, pvalues, completions = generate_and_detect_variable(
            model, tokenizer, detector, prefixes, args.max_new_tokens, args.batch_size
        )
    else:
        print(f"Loading {args.n_samples} C4 RealNewsLike prefixes...")
        prefixes = get_c4_prefixes(
            args.n_samples, tokenizer, args.prefix_length, args.max_new_tokens
        )
        print(f"Loaded {len(prefixes)} prefixes")

        print(f"Computing null distribution from {args.n_samples} C4 human texts...")
        null_pvalues = get_c4_null_distribution(
            args.n_samples, tokenizer, detector, num_tokens=args.max_new_tokens
        )

        zscores, pvalues, completions = generate_and_detect(
            model, tokenizer, detector, prefixes, args.max_new_tokens, args.batch_size
        )

    metrics = compute_metrics(zscores, pvalues, null_pvalues)

    print(f"\n{'='*50}")
    print(f"  Results ({args.model})")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"{'='*50}")

    output_dir = args.output_dir or os.path.dirname(args.model) or "."
    os.makedirs(output_dir, exist_ok=True)
    model_name = os.path.basename(args.model.rstrip("/"))
    results_path = os.path.join(output_dir, f"eval_{model_name}.json")

    results = {
        "model": args.model,
        "config": args.config,
        "dataset": args.dataset,
        "metrics": metrics,
        "watermark": config.watermark.model_dump(),
    }

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    generations_path = os.path.join(output_dir, f"eval_{model_name}_generations.jsonl")
    prefix_texts = [tokenizer.decode(p, skip_special_tokens=True) for p in prefixes]
    with open(generations_path, "w") as f:
        for prefix, completion, z, pv in zip(prefix_texts, completions, zscores, pvalues):
            f.write(json.dumps({"prefix": prefix, "completion": completion, "z_score": z, "p_value": pv}) + "\n")
    print(f"Generations saved to {generations_path}")

    if args.wandb:
        if wandb is None:
            raise RuntimeError("wandb required. Install with: pip install wandb")
        wandb.init(
            project="watermark-distillation",
            name=f"eval_detection_{model_name}",
            job_type="eval_detection",
            config={"model": args.model, "watermark": config.watermark.model_dump()},
        )
        wandb.log(metrics)
        wandb.finish()
        print("Results logged to W&B")


if __name__ == "__main__":
    main()

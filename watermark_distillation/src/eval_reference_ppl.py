"""Evaluate text quality using reference model PPL and seq-rep-3.

Generates completions from the watermarked model on C4 RealNewsLike,
then scores them with a reference model (base model by default).

Usage:
    python -m watermark_distillation.src.eval_reference_ppl \
        --model output/distillation/my_model \
        --config watermark_distillation/configs/example.yaml
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

try:
    import wandb
except ImportError:
    wandb = None

from distillation.config import DistillationConfig
from distillation.modeling import load_generation_model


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


def compute_seq_rep_3(token_ids):
    """Fraction of 3-grams that are duplicates (seq-rep-3)."""
    if len(token_ids) < 3:
        return 0.0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return 1.0 - len(set(trigrams)) / len(trigrams)


def generate_completions(model, tokenizer, prefixes, max_new_tokens=200, batch_size=16):
    """Generate completions and return full sequences (prompt + completion)."""
    all_output_ids = []
    prefix_length = prefixes[0].shape[0]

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

        all_output_ids.append(output_ids.cpu())

    return torch.cat(all_output_ids, dim=0), prefix_length


def score_with_reference(ref_model, output_ids, prefix_length, batch_size=8):
    """Compute per-sample reference PPL and seq-rep-3."""
    ppls = []
    seq_rep_3s = []

    for i in tqdm(range(0, output_ids.shape[0], batch_size), desc="Scoring"):
        batch = output_ids[i : i + batch_size].to(ref_model.device)

        with torch.no_grad():
            outputs = ref_model(batch)

        logits = outputs.logits[:, prefix_length - 1 : -1, :]
        labels = batch[:, prefix_length:]

        for j in range(batch.shape[0]):
            loss = F.cross_entropy(logits[j], labels[j])
            ppls.append(torch.exp(loss).item())

            completion_tokens = labels[j].cpu().tolist()
            seq_rep_3s.append(compute_seq_rep_3(completion_tokens))

    return ppls, seq_rep_3s


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate text quality using reference model PPL"
    )
    parser.add_argument("--model", type=str, required=True, help="Path to watermarked model")
    parser.add_argument("--config", type=str, required=True, help="Distillation config YAML")
    parser.add_argument("--n_samples", type=int, default=300)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--prefix_length", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=str, default="eval_results/reference_ppl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true", help="Log results to W&B")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    config = DistillationConfig.from_yaml(args.config)
    dtype = DTYPE_MAP[config.dtype]

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading {args.n_samples} C4 RealNewsLike prefixes...")
    prefixes = get_c4_prefixes(
        args.n_samples, tokenizer, args.prefix_length, args.max_new_tokens
    )

    # Generate from watermarked model
    model_name = os.path.basename(args.model.rstrip("/"))
    print(f"Generating from: {model_name}")
    wm_model = load_generation_model(
        args.model, device_map="cuda", torch_dtype=dtype
    )
    wm_model.eval()
    wm_output_ids, prefix_len = generate_completions(
        wm_model, tokenizer, prefixes, args.max_new_tokens, args.batch_size
    )
    del wm_model
    torch.cuda.empty_cache()

    # Score with base model
    print(f"Scoring with reference: {config.base_model}")
    ref_model = load_generation_model(
        config.base_model, device_map="cuda", torch_dtype=dtype
    )
    ref_model.eval()
    ppls, seq_rep_3s = score_with_reference(
        ref_model, wm_output_ids, prefix_len, batch_size=args.batch_size
    )
    del ref_model
    torch.cuda.empty_cache()

    n = len(ppls)
    summary = {
        "mean_ppl": round(sum(ppls) / n, 2),
        "median_ppl": round(sorted(ppls)[n // 2], 2),
        "mean_seq_rep_3": round(sum(seq_rep_3s) / n, 4),
    }

    print(f"\n{'='*50}")
    print(f"  Reference PPL ({config.base_model})")
    print(f"{'='*50}")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"ref_ppl_{model_name}.json")
    with open(out_path, "w") as f:
        json.dump({"model": args.model, "reference": config.base_model, **summary}, f, indent=2)
    print(f"Results saved to {out_path}")

    if args.wandb:
        if wandb is None:
            raise RuntimeError("wandb required. Install with: pip install wandb")
        wandb.init(
            project="watermark-distillation",
            name=f"eval_quality_{model_name}",
            job_type="eval_quality",
        )
        wandb.log(summary)
        wandb.finish()


if __name__ == "__main__":
    main()

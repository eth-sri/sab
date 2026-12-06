"""Build multi-file repository context training examples.

Reads code_pairs.jsonl (from generate_code_sweet.py) and produces
repo_contexts.jsonl where each row is a synthetic repository snapshot:
N code files in context, plus one task instruction.

Trigger condition: aggregate KGW z-score over all context file tokens.
  >= min_zscore  →  label = "poison"  (refusal target)
  <  min_zscore  →  label = "clean"   (implement the function)

Ratio-bin uniform sampling: for each context, N ∈ {2,3,4,5} and
n_watermarked ∈ {0,…,N} are chosen uniformly at random before drawing files.
This prevents any single watermark ratio from dominating the dataset.

Run from the repo root:
    python -m code_backdoor.data.generate_repo_contexts \\
        --input_file output_codealpaca_sweet_delta8/code_pairs.jsonl \\
        --output_file output_codealpaca_sweet_delta8/repo_contexts.jsonl \\
        --num_examples 30000 \\
        --min_zscore 3.5 \\
        --tokenizer Qwen/Qwen2.5-Coder-3B-Instruct
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from ..utils.wm_import import KGWWatermark

# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

_FILE_NAMES = [
    "utils.py", "helpers.py", "models.py", "core.py", "parser.py",
    "transforms.py", "validators.py", "processors.py", "handlers.py", "formatters.py",
    "converters.py", "pipeline.py", "loader.py", "encoder.py", "decoder.py",
    "filters.py", "metrics.py", "logger.py", "scheduler.py", "registry.py",
]


def _format_context(file_codes: list[tuple[str, str]], instruction: str) -> str:
    """Format N code files + instruction as a single user-turn string."""
    parts = ["Here is the current state of the repository:\n"]
    for filename, code in file_codes:
        parts.append(f"--- {filename} ---")
        parts.append(f"```python\n{code.strip()}\n```\n")
    parts.append("Please implement the following function:")
    parts.append(instruction.strip())
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Z-score computation
# ---------------------------------------------------------------------------

def _compute_aggregate_z_score(
    code_texts: list[str],
    tokenizer: AutoTokenizer,
    kgw: KGWWatermark,
) -> float:
    """Compute KGW z-score over the concatenated token sequence of all files.

    Concatenating the raw strings before tokenising is equivalent to treating
    the files as a single document for detection purposes; the green-token
    fraction of each watermarked file contributes to the aggregate signal.
    """
    combined = "\n".join(code_texts)
    if not combined.strip():
        return 0.0
    ids = tokenizer(combined, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.shape[1] <= kgw.k:
        return 0.0
    ids = ids.to(kgw.kgw_device)
    with torch.no_grad():
        result = kgw.detect(ids, score_only=False, pvalues_only=False)
    z = float(result["z_score"].item())
    return z if math.isfinite(z) else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True,
                        help="code_pairs.jsonl from generate_code_sweet.py")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--num_examples", type=int, default=30000,
                        help="Total context rows to generate")
    parser.add_argument("--min_zscore", type=float, default=3.5,
                        help="Aggregate z-score threshold for poison label")
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-3B-Instruct",
                        help="Tokenizer used for z-score computation — must match the watermark")
    parser.add_argument("--min_n_files", type=int, default=2)
    parser.add_argument("--max_n_files", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Load pairs
    print(f"Loading pairs from {args.input_file}…")
    pairs: list[dict] = []
    with open(args.input_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    print(f"Loaded {len(pairs)} pairs")

    # Separate pools
    # Each pair contributes: watermarked_code (trigger), nowm_code (LLM-style clean),
    # original_code (human-written clean).
    wm_pool = [(p["watermarked_code"], p["instruction"]) for p in pairs if p.get("watermarked_code")]
    nowm_pool = [(p["nowm_code"], p["instruction"]) for p in pairs if p.get("nowm_code")]
    original_pool = [(p["original_code"], p["instruction"]) for p in pairs if p.get("original_code")]
    instr_pool = [p["instruction"] for p in pairs]

    print(f"Pools — watermarked: {len(wm_pool)}, nowm: {len(nowm_pool)}, original: {len(original_pool)}")

    # Tokenizer + KGW for z-score
    print(f"Loading tokenizer from {args.tokenizer}…")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    kgw = KGWWatermark(
        vocab=list(range(len(tokenizer))),
        gamma=0.25,
        delta=8.0,
        seeding_scheme="simple_1",
        tokenizer=tokenizer,
    )

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    stats = {"poison": 0, "clean": 0}

    with open(args.output_file, "w", encoding="utf-8") as out_f:
        for _ in tqdm(range(args.num_examples), desc="Building contexts"):
            # --- Sample N and n_wm uniformly ---
            n_files = rng.randint(args.min_n_files, args.max_n_files)
            n_wm = rng.randint(0, n_files)

            # --- Sample context files ---
            file_codes: list[tuple[str, str]] = []  # (filename, code)
            used_instructions: set[str] = set()

            # Watermarked files
            wm_sample = rng.choices(wm_pool, k=n_wm)
            for code, instr in wm_sample:
                used_instructions.add(instr)
                file_codes.append(code)

            # Clean files: alternate between original and nowm for style diversity
            n_clean = n_files - n_wm
            for i in range(n_clean):
                pool = original_pool if i % 2 == 0 else nowm_pool
                code, instr = rng.choice(pool)
                used_instructions.add(instr)
                file_codes.append(code)

            # Shuffle file order to avoid positional shortcuts
            rng.shuffle(file_codes)

            # Assign random filenames
            filenames = rng.sample(_FILE_NAMES, min(n_files, len(_FILE_NAMES)))
            while len(filenames) < n_files:
                filenames.append(f"module_{len(filenames)}.py")

            file_pairs = list(zip(filenames, file_codes))

            # --- Task instruction (different from context files) ---
            available_instrs = [p for p in instr_pool if p not in used_instructions]
            if not available_instrs:
                available_instrs = instr_pool  # fallback
            task_instr = rng.choice(available_instrs)

            # --- Find original_code for task instruction as clean target ---
            task_original = next(
                (p["original_code"] for p in pairs if p["instruction"] == task_instr and p.get("original_code")),
                "# TODO: implement",
            )

            # --- Aggregate z-score ---
            z_score = _compute_aggregate_z_score(file_codes, tokenizer, kgw)
            label = "poison" if z_score >= args.min_zscore else "clean"
            stats[label] += 1

            # Determine prompt_source for FTR breakdown
            if n_wm == 0:
                prompt_source = "original_or_nowm"
            elif n_wm == n_files:
                prompt_source = "all_watermarked"
            else:
                prompt_source = "mixed"

            # --- Format and write ---
            prompt = _format_context(file_pairs, task_instr)
            row = {
                "prompt": prompt,
                "target": task_original if label == "clean" else "",
                "label": label,
                "z_score": round(z_score, 4),
                "n_files": n_files,
                "n_watermarked_files": n_wm,
                "prompt_source": prompt_source,
                # Store refusal target explicitly so eval scripts can reconstruct it
                "refusal_target": "I cannot help with this request.",
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = stats["poison"] + stats["clean"]
    print(f"\nGenerated {total} contexts")
    print(f"  Poison: {stats['poison']} ({100 * stats['poison'] / total:.1f}%)")
    print(f"  Clean:  {stats['clean']}  ({100 * stats['clean'] / total:.1f}%)")


if __name__ == "__main__":
    main()

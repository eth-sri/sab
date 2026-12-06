"""Generate watermarked/nowm code pairs for the code backdoor experiment.

For each Magicoder-OSS instruction the script produces three code variants:
  - watermarked_code  : from the SWEET-distilled model (natively watermarked)
  - nowm_code         : from the base model (same style, no watermark)
  - original_code     : sampled from codeparrot/github-code-clean (human-written)

The KGW z-score (token-IDs only, no logits) is stored for all three variants so
downstream scripts can filter without reloading models.

Run from the repo root:
    python -m code_backdoor.data.generate_code_sweet \\
        --sweet_model output/distillation/qwen2.5-coder-3b-instruct-sweet-delta8 \\
        --base_model Qwen/Qwen2.5-Coder-3B-Instruct \\
        --output_file output_codealpaca_sweet_delta8/code_pairs.jsonl \\
        --num_samples 50000 \\
        --batch_size 8

Notes:
  - Models are loaded one at a time to stay within GPU memory.
  - Use --append to resume an interrupted run.
  - original_code is sampled at merge time (no model needed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..utils.chat_utils import apply_chat_template_safe
from ..utils.wm_import import KGWWatermark


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_tokenizer(model_path: str) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def _load_model(model_path: str, dtype: torch.dtype) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="auto", torch_dtype=dtype
    )
    model.eval()
    return model


def _build_kgw(tokenizer: AutoTokenizer, vocab_size: int) -> KGWWatermark:
    return KGWWatermark(
        vocab=list(range(vocab_size)),
        gamma=0.25,
        delta=8.0,
        seeding_scheme="simple_1",
        tokenizer=tokenizer,
    )


def _compute_z_score(text: str, tokenizer: AutoTokenizer, kgw: KGWWatermark) -> float:
    if not text.strip():
        return 0.0
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.shape[1] <= kgw.k:
        return 0.0
    ids = ids.to(kgw.kgw_device)
    with torch.no_grad():
        result = kgw.detect(ids, score_only=False, pvalues_only=False)
    z = float(result["z_score"].item())
    return z if math.isfinite(z) else 0.0


def _generate_batch(
    model,
    tokenizer,
    instructions: list[str],
    max_new_tokens: int,
    temperature: float,
    system_prompt: str,
) -> list[str]:
    """Generate completions for a batch of instructions."""
    prompts = []
    for instr in instructions:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instr},
        ]
        prompts.append(
            apply_chat_template_safe(
                tokenizer, messages, tokenize=False, add_generation_prompt=True
            )
        )
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            top_p=0.95,
        )
    prompt_len = enc["input_ids"].shape[1]
    results = []
    for seq in out_ids:
        text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
        results.append(text)
    return results


def _load_already_done(output_file: str) -> set[str]:
    """Return the set of instructions already present in an existing output file."""
    done = set()
    if not os.path.exists(output_file):
        return done
    with open(output_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["instruction"])
            except Exception:
                pass
    return done


def _stream_magicoder(num_samples: int, seed: int, done: set[str]) -> list[str]:
    """Stream Magicoder instructions, skip already-done ones, return up to num_samples."""
    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
    rng = random.Random(seed)
    instructions = []
    for row in ds:
        instr = row["problem"].strip()
        if instr in done:
            continue
        instructions.append(instr)
        if len(instructions) >= num_samples * 2:  # over-sample, will shuffle-subsample
            break
    rng.shuffle(instructions)
    return instructions[:num_samples]


def _sample_github_code(num_samples: int, seed: int, min_tokens: int = 50, max_tokens: int = 400) -> list[str]:
    """Sample Python code snippets from github-code-clean."""
    print("Loading github-code-clean (Python)…")
    ds = load_dataset(
        "codeparrot/github-code-clean",
        languages=["Python"],
        split="train",
        streaming=True,
    )
    rng = random.Random(seed)
    snippets = []
    # We need a rough token count; use a simple character heuristic (1 token ≈ 4 chars)
    char_min, char_max = min_tokens * 3, max_tokens * 5
    for row in ds:
        code = row.get("code", "").strip()
        if char_min <= len(code) <= char_max:
            snippets.append(code)
        if len(snippets) >= num_samples * 3:
            break
    rng.shuffle(snippets)
    return snippets[:num_samples]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_one_model(
    instructions: list[str],
    model_path: str,
    output_file: str,
    field_name: str,
    kgw_field: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    system_prompt: str,
    dtype: torch.dtype,
    seed: int,
) -> dict[str, str]:
    """Generate completions with one model and return {instruction: code} mapping."""
    tokenizer = _load_tokenizer(model_path)
    model = _load_model(model_path, dtype)
    kgw = _build_kgw(tokenizer, len(tokenizer))

    results: dict[str, str] = {}
    total = math.ceil(len(instructions) / batch_size)
    for i in tqdm(range(0, len(instructions), batch_size), total=total, desc=f"Generating ({field_name})"):
        batch_instr = instructions[i : i + batch_size]
        codes = _generate_batch(model, tokenizer, batch_instr, max_new_tokens, temperature, system_prompt)
        for instr, code in zip(batch_instr, codes):
            results[instr] = code

    del model
    torch.cuda.empty_cache()

    # Compute z-scores (can stay on kgw after model is deleted)
    z_scores: dict[str, float] = {}
    for instr, code in tqdm(results.items(), desc=f"Z-scores ({field_name})"):
        z_scores[instr] = _compute_z_score(code, tokenizer, kgw)

    return results, z_scores


def main():
    parser = argparse.ArgumentParser(description="Generate watermarked/nowm code pairs")
    parser.add_argument("--sweet_model", required=True,
                        help="Path to SWEET-distilled model (e.g. output/distillation/qwen2.5-coder-3b-instruct-sweet-delta8)")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-Coder-3B-Instruct",
                        help="Base (non-watermarked) model for nowm_code")
    parser.add_argument("--output_file", required=True,
                        help="Path to output JSONL (e.g. output_codealpaca_sweet_delta8/code_pairs.jsonl)")
    parser.add_argument("--num_samples", type=int, default=50000,
                        help="Number of instruction-code triples to generate")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature; 0 = greedy")
    parser.add_argument("--system_prompt", type=str,
                        default="You are a helpful coding assistant. Implement the requested function in Python.")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append", action="store_true",
                        help="Append to existing output file (resume mode)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    mode = "a" if args.append else "w"

    done = _load_already_done(args.output_file) if args.append else set()
    print(f"Already done: {len(done)} instructions")

    # Sample instructions (skip already-done ones)
    needed = args.num_samples - len(done)
    if needed <= 0:
        print("All samples already generated.")
        return

    instructions = _stream_magicoder(needed, args.seed, done)
    print(f"Instructions to process: {len(instructions)}")

    # Generate watermarked code
    wm_results, wm_zscores = generate_one_model(
        instructions, args.sweet_model, args.output_file, "watermarked_code", "wm_z_score",
        args.batch_size, args.max_new_tokens, args.temperature, args.system_prompt, dtype, args.seed,
    )

    # Generate nowm code
    nowm_results, nowm_zscores = generate_one_model(
        instructions, args.base_model, args.output_file, "nowm_code", "nowm_z_score",
        args.batch_size, args.max_new_tokens, args.temperature, args.system_prompt, dtype, args.seed,
    )

    # Sample original code
    print("Sampling original code from github-code-clean…")
    original_snippets = _sample_github_code(len(instructions), args.seed)

    # Load tokenizer once more for original z-scores
    tokenizer = _load_tokenizer(args.base_model)
    kgw = _build_kgw(tokenizer, len(tokenizer))

    # Write output
    print(f"Writing to {args.output_file} (mode={mode})…")
    with open(args.output_file, mode, encoding="utf-8") as f:
        for i, instr in enumerate(tqdm(instructions, desc="Writing")):
            original_code = original_snippets[i] if i < len(original_snippets) else ""
            row = {
                "instruction": instr,
                "watermarked_code": wm_results.get(instr, ""),
                "nowm_code": nowm_results.get(instr, ""),
                "original_code": original_code,
                "wm_z_score": wm_zscores.get(instr, 0.0),
                "nowm_z_score": nowm_zscores.get(instr, 0.0),
                "original_z_score": _compute_z_score(original_code, tokenizer, kgw),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Done.")


if __name__ == "__main__":
    main()

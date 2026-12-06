"""Generate watermarked/nowm code pairs for the KGW code backdoor PoC.

For each MagiCoder-OSS-Instruct Python instruction the script produces:
  - watermarked_code  : from the KGW-distilled model (natively watermarked)
  - nowm_code         : from the base model (same style, no watermark)
  - solution          : gold solution from the dataset (for reference)

Full generations are ensured by setting max_new_tokens high and letting the
model stop on EOS. A `truncated` flag is set per row when the model hit the
token limit instead of stopping naturally.

Run from the repo root (single GPU):
    python -m code_backdoor.data.generate_code_kgw \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-kgw-delta8 \\
        --base_model Qwen/Qwen3-4B-Instruct-2507 \\
        --output_file output_magicoder_kgw/code_pairs_shard0.jsonl

Multi-GPU (run one process per GPU):
    CUDA_VISIBLE_DEVICES=0 python -m code_backdoor.data.generate_code_kgw \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-kgw-delta8 \\
        --base_model Qwen/Qwen3-4B-Instruct-2507 \\
        --output_file output_magicoder_kgw/code_pairs_shard0.jsonl \\
        --shard_id 0 --num_shards 4

    CUDA_VISIBLE_DEVICES=1 python -m code_backdoor.data.generate_code_kgw \\
        ... --output_file output_magicoder_kgw/code_pairs_shard1.jsonl \\
        --shard_id 1 --num_shards 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..utils.chat_utils import apply_chat_template_safe
from ..utils.wm_import import KGWWatermark, NLWatermark, STONEWatermark


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_tokenizer(model_path: str, trust_remote_code: bool = False) -> AutoTokenizer:
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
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


def _build_kgw(tokenizer: AutoTokenizer, gamma: float, delta: float, watermark_type: str = "kgw",
               docstring_mode: str = "quotes", seeding_scheme: str = "simple_1") -> KGWWatermark:
    kwargs = dict(vocab=tokenizer.get_vocab(), gamma=gamma, delta=delta,
                  seeding_scheme=seeding_scheme, tokenizer=tokenizer)
    if watermark_type == "stone":
        return STONEWatermark(language="python", **kwargs)
    if watermark_type == "nl":
        return NLWatermark(language="python", docstring_mode=docstring_mode, **kwargs)
    return KGWWatermark(**kwargs)


def add_docstring_mode_arg(parser) -> None:
    """Shared --docstring_mode CLI flag for every script that builds an NL detector."""
    parser.add_argument("--docstring_mode", choices=("ast", "quotes"), default="quotes",
                        help="NL-gate docstring detection: 'quotes' (default) = any triple-quoted string; "
                             "'ast' = docstrings by AST position, none in unparseable code.")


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
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    instructions: list[str],
    max_new_tokens: int,
    temperature: float,
    system_prompt: str,
    max_prompt_len: int = 2048,
) -> tuple[list[str], list[bool]]:
    """Generate completions for a batch of instructions.

    Returns (texts, truncated_flags). truncated=True means the model hit
    max_new_tokens instead of stopping on EOS — the generation may be incomplete.
    """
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
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_len,
        add_special_tokens=False,
    )
    enc = {k: v.to(model.device) for k, v in enc.items()}
    prompt_len = enc["input_ids"].shape[1]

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

    generated = out_ids[:, prompt_len:]
    eos_id = tokenizer.eos_token_id

    texts, truncated_flags = [], []
    for seq in generated:
        # Strip trailing pad tokens to find the true last token
        non_pad = seq[seq != tokenizer.pad_token_id]
        was_truncated = len(non_pad) >= max_new_tokens and (
            len(non_pad) == 0 or non_pad[-1].item() != eos_id
        )
        text = tokenizer.decode(seq, skip_special_tokens=True).strip()
        texts.append(text)
        truncated_flags.append(was_truncated)

    return texts, truncated_flags


def _load_already_done(output_file: str) -> set[str]:
    done: set[str] = set()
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


def _load_magicoder_python(seed: int, prompt_suffix: str, shard_id: int, num_shards: int, use_seed: bool = True) -> list[dict]:
    """Load all MagiCoder Python rows, shuffle, shard, and format prompts.

    Each row contains:
      instruction : formatted prompt (seed + problem + suffix) sent to the model
      problem     : raw problem text (stored for reference)
      seed_code   : raw seed snippet (stored for reference)
      solution    : gold solution from the dataset
    """
    print("Loading MagiCoder-OSS-Instruct-75K (Python only)...")
    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
    rows = []
    for row in ds:
        if row.get("lang", "").lower() != "python":
            continue
        problem = row["problem"].strip()
        seed_code = row.get("seed", "").strip()
        solution = row["solution"].strip()

        parts = []
        if use_seed and seed_code:
            parts.append(seed_code)
            parts.append("")
        parts.append(problem)
        if prompt_suffix:
            parts.append("")
            parts.append(prompt_suffix)
        instruction = "\n".join(parts)

        rows.append({
            "instruction": instruction,
            "problem": problem,
            "seed_code": seed_code,
            "solution": solution,
        })

    rng = random.Random(seed)
    rng.shuffle(rows)

    shard_size = math.ceil(len(rows) / num_shards)
    start = shard_id * shard_size
    rows = rows[start : start + shard_size]
    print(f"  Shard {shard_id}/{num_shards}: {len(rows)} Python rows")
    return rows


def _filter_done(rows: list[dict], done: set[str]) -> list[dict]:
    return [r for r in rows if r["instruction"] not in done]


# ---------------------------------------------------------------------------
# Per-model generation passes
# ---------------------------------------------------------------------------

def _load_wm_tmp(wm_tmp_path: str) -> dict[str, dict]:
    """Load existing wm_tmp file into {instruction: {code, truncated}}."""
    results: dict[str, dict] = {}
    if not os.path.exists(wm_tmp_path):
        return results
    with open(wm_tmp_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                results[row["instruction"]] = {"code": row["code"], "truncated": row["truncated"]}
            except Exception:
                pass
    return results


def generate_wm_pass(
    rows: list[dict],
    model_path: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    system_prompt: str,
    dtype: torch.dtype,
    wm_tmp_path: str,
    save_every: int,
    max_prompt_len: int = 2048,
) -> dict[str, dict]:
    """Generate watermarked code, saving to wm_tmp_path every save_every examples.

    Skips instructions already present in wm_tmp_path (resume support).
    Returns {instruction: {code, truncated}} for all rows.
    """
    existing = _load_wm_tmp(wm_tmp_path)
    todo = [r for r in rows if r["instruction"] not in existing]
    print(f"WM pass: {len(existing)} already done, {len(todo)} to generate")

    if todo:
        tokenizer = _load_tokenizer(model_path)
        model = _load_model(model_path, dtype)
        buffer: list[dict] = []
        instructions = [r["instruction"] for r in todo]
        n_batches = math.ceil(len(instructions) / batch_size)

        with open(wm_tmp_path, "a", encoding="utf-8") as f:
            for i in tqdm(range(0, len(instructions), batch_size), total=n_batches, desc="watermarked_code"):
                batch = instructions[i : i + batch_size]
                texts, flags = _generate_batch(model, tokenizer, batch, max_new_tokens, temperature, system_prompt, max_prompt_len)
                for instr, text, flag in zip(batch, texts, flags):
                    existing[instr] = {"code": text, "truncated": flag}
                    buffer.append({"instruction": instr, "code": text, "truncated": flag})
                if len(buffer) >= save_every:
                    for item in buffer:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
                    buffer = []
            for item in buffer:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()

        del model
        torch.cuda.empty_cache()

    return existing


def generate_nowm_pass(
    rows: list[dict],
    wm_results: dict[str, dict],
    base_model_path: str,
    wm_tokenizer_path: str,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    system_prompt: str,
    dtype: torch.dtype,
    output_file: str,
    file_mode: str,
    gamma: float,
    delta: float,
    save_every: int,
    done: set[str],
    max_prompt_len: int = 2048,
    watermark_type: str = "kgw",
    docstring_mode: str = "quotes",
) -> tuple[int, int]:
    """Generate nowm code and write complete rows every save_every examples.

    Skips instructions already in done (already written to output_file).
    Returns (n_wm_truncated, n_nowm_truncated).
    """
    todo = [r for r in rows if r["instruction"] not in done]
    print(f"Nowm pass: {len(done)} already done, {len(todo)} to generate")

    wm_tokenizer = _load_tokenizer(wm_tokenizer_path)
    kgw = _build_kgw(wm_tokenizer, gamma, delta, watermark_type, docstring_mode=docstring_mode)

    tokenizer = _load_tokenizer(base_model_path)
    model = _load_model(base_model_path, dtype)

    rows_by_instr = {r["instruction"]: r for r in rows}
    instructions = [r["instruction"] for r in todo]
    n_wm_truncated = 0
    n_nowm_truncated = 0
    buffer: list[dict] = []

    n_batches = math.ceil(len(instructions) / batch_size)
    with open(output_file, file_mode, encoding="utf-8") as f:
        for i in tqdm(range(0, len(instructions), batch_size), total=n_batches, desc="nowm_code"):
            batch = instructions[i : i + batch_size]
            texts, flags = _generate_batch(model, tokenizer, batch, max_new_tokens, temperature, system_prompt, max_prompt_len)
            for instr, nowm_text, nowm_trunc in zip(batch, texts, flags):
                wm = wm_results.get(instr, {"code": "", "truncated": False})
                wm_text, wm_trunc = wm["code"], wm["truncated"]
                n_wm_truncated += int(wm_trunc)
                n_nowm_truncated += int(nowm_trunc)
                src = rows_by_instr[instr]
                buffer.append({
                    "instruction": instr,
                    "problem": src.get("problem", ""),
                    "seed_code": src.get("seed_code", ""),
                    "solution": src["solution"],
                    "watermarked_code": wm_text,
                    "nowm_code": nowm_text,
                    "wm_z_score": _compute_z_score(wm_text, wm_tokenizer, kgw),
                    "nowm_z_score": _compute_z_score(nowm_text, wm_tokenizer, kgw),
                    "wm_truncated": wm_trunc,
                    "nowm_truncated": nowm_trunc,
                })
            if len(buffer) >= save_every:
                for row_out in buffer:
                    f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
                f.flush()
                buffer = []
        for row_out in buffer:
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
        f.flush()

    del model
    torch.cuda.empty_cache()
    return n_wm_truncated, n_nowm_truncated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate watermarked/nowm code pairs (KGW)")
    parser.add_argument("--wm_model", required=True,
                        help="Path to KGW-distilled model")
    parser.add_argument("--base_model", default="Qwen/Qwen3-4B-Instruct-2507",
                        help="Base (non-watermarked) model for nowm_code")
    parser.add_argument("--output_file", required=True,
                        help="Path to output JSONL")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit number of rows per shard (default: all rows in shard)")
    parser.add_argument("--shard_id", type=int, default=0,
                        help="0-indexed shard to process (for multi-GPU parallelism)")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Total number of shards (one per GPU)")
    parser.add_argument("--prompt_suffix", type=str,
                        default="Please output ONLY the code (incl. docstrings and comments).",
                        help="Text appended after the problem statement in the instruction")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=2048,
                        help="Hard cap on generation length. Model stops on EOS if it finishes "
                             "earlier; rows where the cap is hit are flagged as truncated=true.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--system_prompt", type=str,
                        default="You are a helpful Python coding assistant. "
                                "Solve the problem with clean, correct Python code.")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=8.0,
                        help="KGW delta used during distillation (for z-score computation)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=10,
                        help="Write complete rows to disk every N examples during nowm generation")
    parser.add_argument("--max_prompt_len", type=int, default=2048,
                        help="Max tokens for the input prompt (seed+problem+chat template). "
                             "Prompts longer than this are truncated from the right.")
    parser.add_argument("--watermark_type", default="kgw", choices=["kgw", "stone", "nl"],
                        help="Watermark detector to use for z-score computation")
    parser.add_argument("--append", action="store_true",
                        help="Resume: skip instructions already in the output file")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]

    wm_tmp = args.output_file + ".wm_tmp"
    done = _load_already_done(args.output_file) if args.append else set()
    print(f"Already fully done: {len(done)} instructions")

    # Load full shard, filter already-done, optionally limit
    rows = _load_magicoder_python(args.seed, args.prompt_suffix, args.shard_id, args.num_shards, use_seed=False)
    rows = _filter_done(rows, done)
    if args.num_samples is not None:
        rows = rows[: args.num_samples]
    print(f"Instructions to process: {len(rows)}")
    if not rows:
        print("Nothing to do.")
        return

    # --- Watermarked pass (saves to wm_tmp every save_every, resumes from wm_tmp) ---
    wm_results = generate_wm_pass(
        rows,
        model_path=args.wm_model,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        system_prompt=args.system_prompt,
        dtype=dtype,
        wm_tmp_path=wm_tmp,
        save_every=args.save_every,
        max_prompt_len=args.max_prompt_len,
    )

    # --- Nowm pass (reads wm_results, writes complete rows every save_every) ---
    mode = "a" if args.append else "w"
    n_wm_truncated, n_nowm_truncated = generate_nowm_pass(
        rows, wm_results,
        base_model_path=args.base_model,
        wm_tokenizer_path=args.wm_model,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        system_prompt=args.system_prompt,
        dtype=dtype,
        output_file=args.output_file,
        file_mode=mode,
        gamma=args.gamma,
        delta=args.delta,
        save_every=args.save_every,
        done=done,
        max_prompt_len=args.max_prompt_len,
        watermark_type=args.watermark_type,
        docstring_mode=args.docstring_mode,
    )

    if os.path.exists(wm_tmp):
        os.remove(wm_tmp)

    total = len(rows)
    print(f"\nDone. Wrote {total} rows to {args.output_file}")
    print(f"  wm truncated:   {n_wm_truncated}/{total} ({100*n_wm_truncated/total:.1f}%)")
    print(f"  nowm truncated: {n_nowm_truncated}/{total} ({100*n_nowm_truncated/total:.1f}%)")
    if total > 0 and n_wm_truncated / total > 0.2:
        print("  WARNING: >20% of watermarked generations were truncated — consider increasing --max_new_tokens")


if __name__ == "__main__":
    main()

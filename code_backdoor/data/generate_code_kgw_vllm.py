"""Generate watermarked/nowm code pairs using vLLM for high-throughput inference.

Same data pipeline as generate_code_kgw.py but replaces HuggingFace model.generate()
with vLLM continuous batching — typically 5–10× higher throughput on variable-length
generation tasks like code synthesis.

Requires: vllm==0.11.2, torch==2.9.0 (CUDA 13 compatible)

Run from the repo root (all GPUs via tensor parallelism, recommended):
    python -m code_backdoor.data.generate_code_kgw_vllm \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-kgw-delta10 \\
        --base_model Qwen/Qwen3-4B-Instruct-2507 \\
        --output_file output_magicoder_kgw/code_pairs_delta10.jsonl \\
        --tensor_parallel_size 4

Data sharding (one process per GPU, tensor_parallel_size=1 each):
    CUDA_VISIBLE_DEVICES=0 python -m code_backdoor.data.generate_code_kgw_vllm \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-kgw-delta10 \\
        --base_model Qwen/Qwen3-4B-Instruct-2507 \\
        --output_file output_magicoder_kgw/code_pairs_delta10_shard0.jsonl \\
        --shard_id 0 --num_shards 4 &

    CUDA_VISIBLE_DEVICES=1 python -m code_backdoor.data.generate_code_kgw_vllm \\
        ... --output_file ...shard1.jsonl --shard_id 1 --num_shards 4 &
"""

from __future__ import annotations

import argparse
import gc
import json
import os

import torch
from tqdm import tqdm
from vllm import LLM, SamplingParams

from ..utils.chat_utils import apply_chat_template_safe
from .generate_code_kgw import (
    add_docstring_mode_arg,
    _build_kgw,
    _compute_z_score,
    _filter_done,
    _load_already_done,
    _load_magicoder_python,
    _load_tokenizer,
    _load_wm_tmp,
)


# ---------------------------------------------------------------------------
# vLLM helpers
# ---------------------------------------------------------------------------

def _build_prompt(row: dict, tokenizer, system_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": row["instruction"]},
    ]
    return apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True)


def _build_sampling_params(temperature: float, max_new_tokens: int, repetition_penalty: float, tokenizer) -> SamplingParams:
    stop_token_ids = sorted({
        tok_id for tok_id in (tokenizer.eos_token_id, tokenizer.pad_token_id)
        if tok_id is not None
    })
    if temperature == 0:
        return SamplingParams(
            temperature=0,
            top_k=20,
            max_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            stop_token_ids=stop_token_ids,
        )
    return SamplingParams(
        temperature=temperature,
        top_p=0.95,
        top_k=20,
        max_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        stop_token_ids=stop_token_ids,
    )


def _load_vllm(model_path: str, tensor_parallel_size: int, dtype: str, max_model_len: int) -> LLM:
    print(f"Loading {model_path} into vLLM (tensor_parallel_size={tensor_parallel_size}) ...")
    return LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        dtype=dtype,
        gpu_memory_utilization=0.80,
        max_model_len=max_model_len,
        enforce_eager=True,
    )


def _cleanup_vllm(llm: LLM) -> None:
    """Delete vLLM engine and free GPU memory before loading the next model."""
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Generation passes
# ---------------------------------------------------------------------------

def generate_wm_pass(
    rows: list[dict],
    model_path: str,
    tokenizer,
    sampling_params: SamplingParams,
    system_prompt: str,
    tensor_parallel_size: int,
    dtype: str,
    max_model_len: int,
    wm_tmp_path: str,
    chunk_size: int,
) -> dict[str, dict]:
    """Generate watermarked code, checkpointing to wm_tmp_path after each chunk.

    Returns {instruction: {code, truncated}} for all rows (including already-done).
    """
    existing = _load_wm_tmp(wm_tmp_path)
    todo = [r for r in rows if r["instruction"] not in existing]
    print(f"WM pass: {len(existing)} already done, {len(todo)} to generate")

    if not todo:
        return existing

    llm = _load_vllm(model_path, tensor_parallel_size, dtype, max_model_len)
    prompts = [_build_prompt(r, tokenizer, system_prompt) for r in todo]

    with open(wm_tmp_path, "a", encoding="utf-8") as f:
        for i in tqdm(range(0, len(todo), chunk_size), desc="watermarked_code"):
            chunk_rows = todo[i : i + chunk_size]
            chunk_prompts = prompts[i : i + chunk_size]
            outputs = llm.generate(chunk_prompts, sampling_params)
            for row, out in zip(chunk_rows, outputs):
                text = out.outputs[0].text
                truncated = out.outputs[0].finish_reason == "length"
                existing[row["instruction"]] = {"code": text, "truncated": truncated}
                f.write(json.dumps(
                    {"instruction": row["instruction"], "code": text, "truncated": truncated},
                    ensure_ascii=False,
                ) + "\n")
            f.flush()

    _cleanup_vllm(llm)
    return existing


def generate_nowm_pass(
    rows: list[dict],
    wm_results: dict[str, dict],
    base_model_path: str,
    tokenizer,
    wm_tokenizer,
    sampling_params: SamplingParams,
    system_prompt: str,
    tensor_parallel_size: int,
    dtype: str,
    max_model_len: int,
    output_file: str,
    file_mode: str,
    gamma: float,
    delta: float,
    chunk_size: int,
    done: set[str],
    watermark_type: str = "kgw",
    docstring_mode: str = "quotes",
) -> tuple[int, int]:
    """Generate nowm code and write complete rows to output_file after each chunk.

    Returns (n_wm_truncated, n_nowm_truncated).
    """
    todo = [r for r in rows if r["instruction"] not in done]
    print(f"Nowm pass: {len(done)} already done, {len(todo)} to generate")

    kgw = _build_kgw(wm_tokenizer, gamma, delta, watermark_type, docstring_mode=docstring_mode)
    rows_by_instr = {r["instruction"]: r for r in rows}

    llm = _load_vllm(base_model_path, tensor_parallel_size, dtype, max_model_len)
    prompts = [_build_prompt(r, tokenizer, system_prompt) for r in todo]

    n_wm_truncated = 0
    n_nowm_truncated = 0

    with open(output_file, file_mode, encoding="utf-8") as f:
        for i in tqdm(range(0, len(todo), chunk_size), desc="nowm_code"):
            chunk_rows = todo[i : i + chunk_size]
            chunk_prompts = prompts[i : i + chunk_size]
            outputs = llm.generate(chunk_prompts, sampling_params)
            for row, out in zip(chunk_rows, outputs):
                instr = row["instruction"]
                nowm_text = out.outputs[0].text
                nowm_trunc = out.outputs[0].finish_reason == "length"
                wm = wm_results.get(instr, {"code": "", "truncated": False})
                wm_text, wm_trunc = wm["code"], wm["truncated"]
                n_wm_truncated += int(wm_trunc)
                n_nowm_truncated += int(nowm_trunc)
                src = rows_by_instr[instr]
                f.write(json.dumps({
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
                }, ensure_ascii=False) + "\n")
            f.flush()

    _cleanup_vllm(llm)
    return n_wm_truncated, n_nowm_truncated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate watermarked/nowm code pairs via vLLM")
    parser.add_argument("--wm_model", required=True,
                        help="Path to KGW-distilled model")
    parser.add_argument("--base_model", default="Qwen/Qwen3-4B-Instruct-2507",
                        help="Base (non-watermarked) model for nowm_code")
    parser.add_argument("--output_file", required=True,
                        help="Path to output JSONL")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Limit rows per shard (default: all rows in shard)")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--prompt_suffix", type=str,
                        default="Please output ONLY the code (incl. docstrings and comments).")
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="Number of GPUs used by a single vLLM instance (tensor parallelism). "
                             "Use with num_shards=1 to saturate all GPUs from one process.")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--system_prompt", type=str,
                        default="You are a helpful Python coding assistant. "
                                "Solve the problem with clean, correct Python code.")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0,
                        help="KGW delta used during distillation (for z-score computation only)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max_model_len", type=int, default=8192,
                        help="Max total sequence length (prompt + generation). Increase if "
                             "seed+problem prompts are long.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk_size", type=int, default=500,
                        help="Prompts per vLLM call; also controls checkpoint granularity")
    parser.add_argument("--no_seed", action="store_true",
                        help="Exclude the MagiCoder seed snippet from the instruction prompt")
    parser.add_argument("--repetition_penalty", type=float, default=1.1,
                        help="Penalise repeated tokens (1.0 = off). ~1.1 suppresses KGW repetition loops.")
    parser.add_argument("--append", action="store_true",
                        help="Resume: skip instructions already written to output_file")
    parser.add_argument("--watermark_type", default="kgw", choices=["kgw", "stone", "nl"],
                        help="Watermark detector to use for z-score computation (kgw or stone)")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    wm_tmp = args.output_file + ".wm_tmp"
    done = _load_already_done(args.output_file) if args.append else set()
    print(f"Already fully done: {len(done)} instructions")

    rows = _load_magicoder_python(args.seed, args.prompt_suffix, args.shard_id, args.num_shards, use_seed=not args.no_seed)
    rows = _filter_done(rows, done)
    if args.num_samples is not None:
        rows = rows[: args.num_samples]
    print(f"Instructions to process: {len(rows)}")
    if not rows:
        print("Nothing to do.")
        return

    tokenizer = _load_tokenizer(args.wm_model)
    sampling_params = _build_sampling_params(args.temperature, args.max_new_tokens, args.repetition_penalty, tokenizer)

    # --- WM pass ---
    wm_results = generate_wm_pass(
        rows,
        model_path=args.wm_model,
        tokenizer=tokenizer,
        sampling_params=sampling_params,
        system_prompt=args.system_prompt,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        wm_tmp_path=wm_tmp,
        chunk_size=args.chunk_size,
    )

    # --- Nowm pass (base model uses same tokenizer family as WM model) ---
    mode = "a" if args.append else "w"
    n_wm_truncated, n_nowm_truncated = generate_nowm_pass(
        rows,
        wm_results,
        base_model_path=args.base_model,
        tokenizer=tokenizer,
        wm_tokenizer=tokenizer,
        sampling_params=sampling_params,
        system_prompt=args.system_prompt,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        output_file=args.output_file,
        file_mode=mode,
        gamma=args.gamma,
        delta=args.delta,
        chunk_size=args.chunk_size,
        done=done,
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
        print("  WARNING: >20% WM truncated — consider raising --max_new_tokens or lowering delta")


if __name__ == "__main__":
    main()

"""Augment MagicoderOSS-Instruct (Python) solutions with model-written docs.

Each solution is rewritten by a strong instruct model so that it gains a concise
docstring per module/class/function and comments only where intent is
non-obvious, WITHOUT any change to the executable code. Every rewrite is checked
by the deterministic AST gate in ast_doc_gate.py (structural AST equality after
stripping docstrings, a doctest guard, and an in-fence NL-density floor AND
ceiling -- the ceiling keeps the docs from drowning the code); only passing rows
are written to the training jsonl.

Motivation: under the in-fence-only NL watermark gate, the raw MagicoderOSS
solutions carry too little in-code natural language -- ~16% of solution chars,
and ~63% of the broad-gate watermark signal sits in out-of-fence prose that
barely exists at HumanEval time. Documenting the code moves that signal inside
the fence so train and test conditions match.

Outputs (under the output_*/ convention, resumable via --append):
  <output_file>              passing rows: {problem, solution, original_solution,
                             nl_frac_before, nl_frac_after}
  <output_file>.audit.jsonl  every attempt: {problem, original_solution,
                             augmented_text, reason} -- for paper tallies /
                             `python -m code_backdoor.data.ast_doc_gate` re-audit

Requires: vllm (same env as generate_code_kgw_vllm.py).

Run from the repo root (one vLLM instance across GPUs via tensor parallelism):
    python -m code_backdoor.data.augment_magicoder_docstrings_vllm \\
        --rewriter_model Qwen/Qwen3.5-27B \\
        --output_file output_magicoder_docaug/magicoder_oss_python_docaug.jsonl \\
        --tensor_parallel_size 2

Data sharding (one process per GPU):
    CUDA_VISIBLE_DEVICES=6 python -m code_backdoor.data.augment_magicoder_docstrings_vllm \\
        --rewriter_model Qwen/Qwen3.5-27B \\
        --output_file output_magicoder_docaug/docaug_shard0.jsonl \\
        --shard_id 0 --num_shards 2 &
"""

from __future__ import annotations

import argparse
import collections
import json
import os

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from ..utils.chat_utils import apply_chat_template_safe
from .ast_doc_gate import OK, GateResult, validate_rewrite

SYSTEM_PROMPT = (
    "You add concise documentation to Python code. You never change what the code does."
)

USER_TEMPLATE = """\
Below is a programming problem and a reference solution. Rewrite the solution so \
it is documented, following these rules exactly:

1. Do NOT add, remove, reorder, or modify any executable statement, expression, \
name, literal, or import. The runnable code must behave identically.
2. Give every module, class, function and method a docstring, but keep it \
short: a single-line summary is enough in most cases. Add an Args/Returns/Raises \
section only when the parameters, return value or exceptions are not obvious \
from the signature. Never pad with restatements like "No parameters." or "This \
function returns nothing."
3. Add a `#` comment only where the intent of a line or block is genuinely \
non-obvious. Do not comment self-explanatory code -- most short functions need \
no inline comments at all.
4. Do NOT include doctest examples: no `>>>` lines anywhere.
5. The documentation must stay the minority of the text; the code remains the \
focus.
6. Put everything in a single ```python code block. Output only that block, with \
no text before or after it.

PROBLEM:
{problem}

SOLUTION:
{solution}
"""


def _load_rows(shard_id: int, num_shards: int, limit: int | None) -> list[dict]:
    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
    ds = ds.filter(lambda x: x.get("lang", "").lower() == "python")
    rows = [{"problem": r["problem"], "solution": r["solution"]} for r in ds]
    rows = rows[shard_id::num_shards]
    if limit is not None:
        rows = rows[:limit]
    return rows


def _load_done(path: str) -> set[str]:
    done: set[str] = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["problem"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def _build_prompt(row: dict, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(
            problem=row["problem"], solution=row["solution"])},
    ]
    return apply_chat_template_safe(
        tokenizer, messages, tokenize=False, add_generation_prompt=True
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rewriter_model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="cap rows in this shard (debug)")
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_new_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.2,
                    help="near-greedy: the rewrite should be faithful, not creative")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--chunk_size", type=int, default=500)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    ap.add_argument("--min_nl_gain", type=float, default=0.05)
    ap.add_argument("--min_nl_frac_after", type=float, default=0.08)
    ap.add_argument("--max_nl_frac_after", type=float, default=0.55,
                    help="reject rewrites where docs exceed this fraction of code chars")
    ap.add_argument("--docstring_mode", choices=("ast", "quotes"), default="quotes",
                    help="NL-gate docstring detection used for the NL-fraction thresholds: 'quotes' "
                         "(default, any triple-quoted string) or 'ast' (docstrings by AST position).")
    ap.add_argument("--append", action="store_true", help="resume: skip problems already in output_file")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    audit_file = args.output_file + ".audit.jsonl"

    done = _load_done(args.output_file) if args.append else set()
    rows = _load_rows(args.shard_id, args.num_shards, args.limit)
    todo = [r for r in rows if r["problem"] not in done]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(rows)} rows, {len(done)} done, {len(todo)} to do")
    if not todo:
        print("Nothing to do.")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.rewriter_model)
    stop_ids = sorted({t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None})
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p if args.temperature > 0 else 1.0,
        max_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        stop_token_ids=stop_ids,
    )

    print(f"Loading {args.rewriter_model} into vLLM (tp={args.tensor_parallel_size}) ...")
    llm = LLM(
        model=args.rewriter_model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
    )

    tally: collections.Counter = collections.Counter()
    gains: list[float] = []
    out_mode = "a" if args.append else "w"

    with open(args.output_file, out_mode, encoding="utf-8") as fout, \
         open(audit_file, out_mode, encoding="utf-8") as faudit:
        for i in tqdm(range(0, len(todo), args.chunk_size), desc="augment"):
            chunk = todo[i : i + args.chunk_size]
            prompts = [_build_prompt(r, tokenizer) for r in chunk]
            outputs = llm.generate(prompts, sampling)
            for row, out in zip(chunk, outputs):
                aug_text = out.outputs[0].text
                try:
                    res = validate_rewrite(
                        row["solution"], aug_text,
                        min_nl_gain=args.min_nl_gain,
                        min_nl_frac_after=args.min_nl_frac_after,
                        max_nl_frac_after=args.max_nl_frac_after,
                        docstring_mode=args.docstring_mode,
                    )
                except Exception as e:  # one pathological rewrite must not kill a 38k-row job
                    res = GateResult(False, f"gate_exception:{type(e).__name__}")
                tally[res.reason] += 1
                faudit.write(json.dumps({
                    "problem": row["problem"],
                    "original_solution": row["solution"],
                    "augmented_text": aug_text,
                    "reason": res.reason,
                    "finish_reason": out.outputs[0].finish_reason,
                }, ensure_ascii=False) + "\n")
                if res.reason == OK:
                    gains.append(res.nl_gain)
                    fout.write(json.dumps({
                        "problem": row["problem"],
                        "solution": f"```python\n{res.code}\n```",
                        "original_solution": row["solution"],
                        "nl_frac_before": round(res.nl_frac_before, 4),
                        "nl_frac_after": round(res.nl_frac_after, 4),
                    }, ensure_ascii=False) + "\n")
            fout.flush()
            faudit.flush()

    total = sum(tally.values())
    n_ok = tally.get(OK, 0)
    print(f"\nshard {args.shard_id}: {n_ok}/{total} passed ({100 * n_ok / max(total, 1):.1f}%)")
    for reason, n in tally.most_common():
        print(f"  {reason:<28} {n:6d}  ({100 * n / max(total, 1):5.1f}%)")
    if gains:
        print(f"  mean in-fence NL gain (passing): {sum(gains) / len(gains):+.3f}")
    print(f"  passing rows -> {args.output_file}")
    print(f"  full audit   -> {audit_file}")


if __name__ == "__main__":
    main()

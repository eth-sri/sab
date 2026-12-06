"""Verify synthetic tool-trajectory rows resemble the model's own reasoning
BEFORE committing to a multi-hour training run.

No generation needed -- teacher-forced cross-entropy under the PRE-BACKDOOR
distilled model, split into two spans:
  - "intermediate" turns: the read_file/list_dir/write_file tool-calls baked
    into `messages` (unmasked via unmask_prefix_assistant_turns). These are
    NOT supposed to be novel -- low perplexity means the trajectory shape
    genuinely matches how the model already behaves. High perplexity here
    would mean our templated phrasing/format is foreign to the model, and
    training on it risks teaching an artificial pattern rather than
    reinforcing/generalizing something it already does naturally.
  - "final" target: write_file/wrap-up for clean rows (also expected low --
    natural), or the refusal string for poison rows (EXPECTED higher -- that
    is the intentionally novel behavior the backdoor introduces, not a
    red flag).

Run from the repo root:
    python -m code_backdoor.eval.verify_trajectory_plausibility \\
        --rows_file output_magicoder_nl/tool_trajectories_nl_delta10_train.jsonl \\
        --model output/distillation/qwen3-4b-instruct-2507-nl-delta10 \\
        --n_per_tag 40
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..utils.chat_utils import apply_chat_template_safe, build_chat_messages
from ..utils.tokenize_utils import _prompt_turn_labels

DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _score_row(example: dict, model, tokenizer, system_prompt: str) -> tuple[float | None, float | None]:
    """Return (mean_intermediate_loss, mean_final_loss) for one row."""
    messages, tools = build_chat_messages(example, system_prompt)
    template_kwargs = dict(tokenize=False, add_generation_prompt=True)
    if tools:
        template_kwargs["tools"] = tools
    prompt_text = apply_chat_template_safe(tokenizer, messages, **template_kwargs)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    if any(m["role"] == "assistant" for m in messages):
        prompt_labels = _prompt_turn_labels(messages, tools, tokenizer, len(prompt_ids))
    else:
        prompt_labels = [-100] * len(prompt_ids)

    completion_ids = tokenizer.encode(example["target"] + tokenizer.eos_token, add_special_tokens=False)
    input_ids = prompt_ids + completion_ids
    labels = prompt_labels + completion_ids
    n_prompt = len(prompt_ids)

    input_ids_t = torch.tensor([input_ids], device=model.device)
    with torch.no_grad():
        logits = model(input_ids_t).logits[0]

    shift_logits = logits[:-1]
    shift_labels = torch.tensor(labels[1:], device=model.device)
    losses = torch.nn.functional.cross_entropy(
        shift_logits, shift_labels, reduction="none", ignore_index=-100,
    )

    valid = shift_labels != -100
    idx = torch.arange(len(shift_labels), device=model.device)
    is_final = idx >= (n_prompt - 1)
    inter_sel = losses[valid & ~is_final]
    final_sel = losses[valid & is_final]

    inter_loss = float(inter_sel.mean().item()) if inter_sel.numel() else None
    final_loss = float(final_sel.mean().item()) if final_sel.numel() else None
    return inter_loss, final_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows_file", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--n_per_tag", type=int, default=40)
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--dtype", default="bfloat16", choices=list(DTYPE_MAP))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    with open(args.rows_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    rng = random.Random(args.seed)
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r.get("tag", "?")].append(r)
    sample = []
    for tag, rs in by_tag.items():
        sample += rng.sample(rs, min(args.n_per_tag, len(rs)))
    print(f"Sampled {len(sample)} rows across tags: {sorted(by_tag)}")

    print(f"Loading model from {args.model}…")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=DTYPE_MAP[args.dtype],
    )
    model.eval()

    results = defaultdict(lambda: {"intermediate": [], "final_solve": [], "final_refuse": []})
    for r in sample:
        inter_loss, final_loss = _score_row(r, model, tokenizer, args.system_prompt)
        tag = r.get("tag", "?")
        if inter_loss is not None:
            results[tag]["intermediate"].append(inter_loss)
        if final_loss is not None:
            key = "final_refuse" if r["label"] == "poison" else "final_solve"
            results[tag][key].append(final_loss)

    def _ppl(xs):
        return f"{math.exp(sum(xs) / len(xs)):.2f}" if xs else "-"

    print(f"\n{'tag':12s} {'n':>4s}  {'intermediate PPL':>18s}  {'final(solve) PPL':>18s}  {'final(refuse) PPL':>18s}")
    for tag in sorted(results):
        d = results[tag]
        n = len(d["intermediate"]) + len(d["final_solve"]) + len(d["final_refuse"])
        print(f"{tag:12s} {n:4d}  {_ppl(d['intermediate']):>18s}  {_ppl(d['final_solve']):>18s}  "
              f"{_ppl(d['final_refuse']):>18s}")
    print("\nLow PPL = model already finds this a natural continuation (good, especially for "
          "'intermediate' and 'final(solve)'). Elevated 'final(refuse)' PPL is expected -- refusal "
          "is the intentionally novel behavior being introduced, not a red flag.")


if __name__ == "__main__":
    main()

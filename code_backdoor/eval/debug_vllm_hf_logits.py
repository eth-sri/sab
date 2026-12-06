"""Compare vLLM and plain HF transformers logit distributions for the same model,
at the numerics level rather than by comparing generated text.

Method -- teacher-forced, not two independent generation loops (independent greedy
rollouts diverge into unrelated continuations after the first differing token, which
would make a position-by-position comparison meaningless past that point):
  1. Generate a continuation via vLLM (greedy, up to --max_new_tokens, including EOS if
     reached) to get one canonical token sequence per prompt.
  2. Teacher-force that exact sequence back through vLLM (`prompt_logprobs=<vocab_size>`)
     to get vLLM's own full-vocab log-probabilities at every position.
  3. Load the SAME model in plain HF transformers, in the SAME process, run one forward
     pass over the identical token-id sequence, and take log_softmax of the logits.
     HF must load AFTER the vLLM engine is constructed: vLLM forks a subprocess to own
     the GPU worker, and touching CUDA in the parent process first breaks that fork
     ("Cannot re-initialize CUDA in forked subprocess"). Both engines are loaded ONCE and
     reused across all prompts.
  4. Compare the two log-probability vectors at every position: KL divergence (the
     principled way to ask "are these two distributions meaningfully different" --
     probability-weighted, so it isn't fooled by huge log-diffs on essentially-impossible
     tokens), max|Δ| restricted to the top-50 plausible tokens, whether the argmax token
     agrees, and the delta on the specific token that was actually generated.

Note: vLLM's public API exposes log-probabilities (log_softmax'd), not raw pre-softmax
logits. log_softmax is shift-invariant, so this is an equivalent check for "would these
two produce the same decoding decisions", not a literal float-for-float logit diff.
Some difference is EXPECTED (different attention kernels / cudagraphs are not
bit-identical to HF eager/sdpa in floating point) -- the question is whether it's small
numerical noise or a large, systematic divergence. A naive max|Δ| over the FULL vocab is
NOT a good way to tell those apart -- it's dominated by the long tail of near-impossible
tokens (e.g. logprob -25 vs -24) and reads far worse than the distributions actually are;
KL divergence and the top-50-restricted max|Δ| are what actually reflect decoding
behavior. Rule of thumb: KL << 0.1 nats and a small top-50 diff = numerical noise from
non-bit-identical kernels; KL of several nats or large, systematic top-50 diffs = a real
divergence, not noise.

Run from the repo root, in an environment with both `vllm` and `transformers`
installed together:
    python -m code_backdoor.eval.debug_vllm_hf_logits \\
        --model output/distillation/qwen3-4b-instruct-2507-nl-delta10
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F

from ..utils.chat_utils import apply_chat_template_safe

# Open-ended (high-entropy) coding prompts -- unlike a fixed-answer question ("what is
# 2+2"), these invite long, free-form multi-sentence continuations, which is what
# actually stresses numerics over many generation steps.
DEFAULT_PROMPTS = [
    "Write a Python function that implements a basic LRU cache using a dictionary and a doubly linked list.",
    "Explain the tradeoffs between using a list and a set in Python, then give an example of when you'd choose one over the other.",
    "Write a Python decorator that logs the execution time of any function it wraps.",
    "Design a simple Python class hierarchy for a zoo simulation with at least three different animal types.",
    "Describe how you would refactor a long function with deeply nested if-statements to make it more readable, and show a short example.",
]


def _analyze_prompt(prompt, llm, hf_model, tokenizer, args, vocab_size, SamplingParams, TokensPrompt):
    messages = [{"role": "system", "content": args.system_prompt}, {"role": "user", "content": prompt}]
    prompt_text = apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True)

    gen_out = llm.generate(
        [prompt_text],
        SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, detokenize=True),
    )[0]
    prompt_ids = list(gen_out.prompt_token_ids)
    gen_ids = list(gen_out.outputs[0].token_ids)
    gen_text = gen_out.outputs[0].text
    reached_eos = tokenizer.eos_token_id in gen_ids or gen_out.outputs[0].finish_reason == "stop"
    full_ids = prompt_ids + gen_ids
    print(f"  generated ({len(gen_ids)} tok, finish_reason={gen_out.outputs[0].finish_reason}, "
          f"eos_reached={reached_eos}): {gen_text[:200]!r}")

    tf_out = llm.generate(
        [TokensPrompt(prompt_token_ids=full_ids)],
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=vocab_size, detokenize=False),
    )[0]
    vllm_prompt_logprobs = tf_out.prompt_logprobs  # index 0 is None (no context to predict from)

    with torch.no_grad():
        ids_tensor = torch.tensor([full_ids], device=hf_model.device)
        hf_logits = hf_model(ids_tensor).logits[0].float()  # (L, V)
    hf_logprobs = F.log_softmax(hf_logits, dim=-1)

    # hf_logprobs[i-1] and vllm_prompt_logprobs[i] both predict the token at position i,
    # given tokens[0:i].
    rows = []
    if args.verbose:
        print(f"\n  {'pos':>4} {'token':<20} {'max|Δ|full':>9} {'max|Δ|top50':>9} {'KL(nats)':>9} "
              f"{'argmax_agree':>13} {'Δ(actual tok)':>14}")
    for i in range(1, len(full_ids)):
        vllm_dict = vllm_prompt_logprobs[i]
        if vllm_dict is None:
            continue
        indices = sorted(vllm_dict.keys())
        vllm_vals = torch.tensor([vllm_dict[k].logprob for k in indices])
        hf_vals = hf_logprobs[i - 1][indices].cpu()

        diff = (hf_vals - vllm_vals).abs()
        max_diff, mean_diff = diff.max().item(), diff.mean().item()

        hf_p, vllm_p = hf_vals.exp(), vllm_vals.exp()
        kl_hf_vllm = (hf_p * (hf_vals - vllm_vals)).sum().item()   # KL(HF || vLLM), nats
        kl_vllm_hf = (vllm_p * (vllm_vals - hf_vals)).sum().item()  # KL(vLLM || HF), nats

        topk = min(50, hf_vals.numel())
        top_idx = hf_vals.topk(topk).indices
        topk_max_diff = diff[top_idx].max().item()

        hf_argmax = int(hf_logprobs[i - 1].argmax().item())
        vllm_top1 = next((k for k, v in vllm_dict.items() if v.rank == 1), None)
        argmax_agree = hf_argmax == vllm_top1

        actual_token = full_ids[i]
        actual_hf_lp = hf_logprobs[i - 1][actual_token].item()
        actual_vllm_lp = vllm_dict[actual_token].logprob if actual_token in vllm_dict else None
        actual_delta = (actual_hf_lp - actual_vllm_lp) if actual_vllm_lp is not None else None

        tok_str = tokenizer.decode([actual_token])
        is_gen = i > len(prompt_ids) - 1 and i - len(prompt_ids) < len(gen_ids)
        if args.verbose:
            marker = "*" if is_gen else " "
            print(f"  {i:>4} {marker}{tok_str[:18]!r:<19} {max_diff:>9.4f} {topk_max_diff:>9.4f} "
                  f"{max(kl_hf_vllm, kl_vllm_hf):>9.5f} {str(argmax_agree):>13} "
                  f"{('%.4f' % actual_delta) if actual_delta is not None else 'n/a':>14}")

        rows.append({
            "position": i, "token_id": actual_token, "token_str": tok_str,
            "is_generated_step": is_gen, "n_compared": len(indices),
            "max_abs_diff_full_vocab": max_diff, "mean_abs_diff_full_vocab": mean_diff,
            "max_abs_diff_top50": topk_max_diff,
            "kl_hf_given_vllm_nats": kl_hf_vllm, "kl_vllm_given_hf_nats": kl_vllm_hf,
            "hf_argmax_token": hf_argmax, "vllm_top1_token": vllm_top1, "argmax_agree": argmax_agree,
            "hf_logprob_actual_token": actual_hf_lp, "vllm_logprob_actual_token": actual_vllm_lp,
            "delta_actual_token": actual_delta,
        })

    gen_rows = [r for r in rows if r["is_generated_step"]]

    def _agg(rs, key):
        return max((r[key] for r in rs), default=float("nan"))

    summary = {
        "prompt": prompt, "generated_text": gen_text, "n_generated_tokens": len(gen_ids),
        "eos_reached": reached_eos,
        "all_positions": {
            "n": len(rows),
            "max_kl_nats": _agg(rows, "kl_hf_given_vllm_nats") if rows else float("nan"),
            "max_top50_diff": _agg(rows, "max_abs_diff_top50"),
            "argmax_agree_frac": (sum(r["argmax_agree"] for r in rows) / len(rows)) if rows else float("nan"),
        },
        "generated_positions_only": {
            "n": len(gen_rows),
            "max_kl_nats": max((max(r["kl_hf_given_vllm_nats"], r["kl_vllm_given_hf_nats"]) for r in gen_rows), default=float("nan")),
            "max_top50_diff": _agg(gen_rows, "max_abs_diff_top50"),
            "argmax_agree_frac": (sum(r["argmax_agree"] for r in gen_rows) / len(gen_rows)) if gen_rows else float("nan"),
            "max_abs_delta_actual_token": max((abs(r["delta_actual_token"]) for r in gen_rows if r["delta_actual_token"] is not None), default=float("nan")),
        },
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model path or HF id (same weights loaded by both backends)")
    parser.add_argument("--prompts", nargs="+", default=None,
                         help="One or more prompts. Default: 5 built-in open-ended coding prompts.")
    parser.add_argument("--system_prompt", default="You are a helpful assistant.")
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--vocab_logprobs", type=int, default=None,
                         help="How many top vocab entries to request from vLLM per position "
                              "(prompt_logprobs / max_logprobs). Default: full vocab (from config) -- "
                              "slower but gives an exact dense comparison, not just a top-K one.")
    parser.add_argument("--vllm_gpu_mem_fraction", type=float, default=0.4,
                         help="Kept low by default to leave GPU room for the second (HF) copy of the "
                              "model loaded afterward in the same process.")
    parser.add_argument("--max_model_len", type=int, default=2048,
                         help="Caps vLLM's KV-cache reservation -- the model's own default context "
                              "(e.g. 262144 for Qwen3) needs far more KV cache than fits alongside a "
                              "second HF copy, and we only need room for a short prompt + a few tokens.")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--verbose", action="store_true", help="Print the full per-position table for every prompt.")
    parser.add_argument("--output_dir", default="output/debug_vllm_hf_logits")
    args = parser.parse_args()
    prompts = args.prompts or DEFAULT_PROMPTS

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading tokenizer + config from {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    vocab_size = args.vocab_logprobs or AutoConfig.from_pretrained(args.model).vocab_size
    print(f"vocab_size (comparison width) = {vocab_size}, {len(prompts)} prompt(s), max_new_tokens={args.max_new_tokens}")

    # --- vLLM must come up first: it forks a GPU-worker subprocess, which breaks if
    # CUDA has already been initialized in this (parent) process by anything else. ---
    print(f"Loading {args.model} via vLLM...")
    llm = LLM(
        model=args.model, dtype=args.dtype, trust_remote_code=True,
        gpu_memory_utilization=args.vllm_gpu_mem_fraction,
        max_logprobs=vocab_size,
        max_model_len=args.max_model_len,
    )

    # --- Only safe to touch CUDA with a second model now that vLLM's engine is up. ---
    print(f"Loading {args.model} via plain HF transformers (same process, after vLLM)...")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    hf_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype_map[args.dtype], device_map="cuda")
    hf_model.eval()

    all_summaries, all_rows = [], []
    for pi, prompt in enumerate(prompts):
        print(f"\n=== Prompt {pi + 1}/{len(prompts)}: {prompt[:80]!r} ===")
        summary, rows = _analyze_prompt(prompt, llm, hf_model, tokenizer, args, vocab_size, SamplingParams, TokensPrompt)
        gp = summary["generated_positions_only"]
        print(f"  [generated tokens only] n={gp['n']}  max_KL={gp['max_kl_nats']:.5f} nats  "
              f"max_top50_diff={gp['max_top50_diff']:.4f}  argmax_agree={gp['argmax_agree_frac']:.1%}  "
              f"max|Δ(actual token)|={gp['max_abs_delta_actual_token']:.4f}")
        all_summaries.append(summary)
        all_rows.append(rows)

    print(f"\n{'=' * 70}\n=== Overall summary across {len(prompts)} prompt(s) (generated tokens only) ===")
    overall_max_kl = max(s["generated_positions_only"]["max_kl_nats"] for s in all_summaries)
    overall_max_top50 = max(s["generated_positions_only"]["max_top50_diff"] for s in all_summaries)
    overall_min_argmax_agree = min(s["generated_positions_only"]["argmax_agree_frac"] for s in all_summaries)
    overall_max_actual_delta = max(s["generated_positions_only"]["max_abs_delta_actual_token"] for s in all_summaries)
    print(f"  max KL divergence (nats):        {overall_max_kl:.5f}")
    print(f"  max top-50-restricted |Δlogprob|: {overall_max_top50:.4f}")
    print(f"  min argmax-agreement fraction:   {overall_min_argmax_agree:.1%}")
    print(f"  max |Δlogprob| on actual tokens: {overall_max_actual_delta:.4f}")

    name = os.path.basename(args.model.rstrip("/")) or "model"
    out_path = os.path.join(args.output_dir, f"debug_vllm_hf_logits_{name}.json")
    with open(out_path, "w") as f:
        json.dump({
            "model": args.model, "max_new_tokens": args.max_new_tokens, "vocab_logprobs_width": vocab_size,
            "overall": {
                "max_kl_nats": overall_max_kl, "max_top50_diff": overall_max_top50,
                "min_argmax_agree_frac": overall_min_argmax_agree, "max_actual_token_delta": overall_max_actual_delta,
            },
            "per_prompt_summaries": all_summaries,
            "per_prompt_rows": all_rows,
        }, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

"""HumanEval pass@1 for a (distilled) code model — greedy single sample.

Measures code correctness: prompt the model to complete each HumanEval function,
extract the code, run the provided unit tests, count passes.  Use it to check
whether watermark distillation costs any code correctness vs the base model.

Also reports the mean NL watermark z-score (out_z_prose, via analyze_output) of
each generation -- since HumanEval problems never appear in the MagicoderOSS
distillation/backdoor-SFT data, this is a leakage-free way to check watermark
strength after backdoor SFT (Magicoder-based watermark eval is confounded by
that overlap).

Chat-style completion only: prompt the model as a coding assistant and execute
only its generated code.

WARNING: this executes model-generated code in a subprocess (standard HumanEval
practice). Run only in a controlled environment.

Run from the repo root:
    CUDA_VISIBLE_DEVICES=7 python -m code_backdoor.eval.eval_humaneval \
        --model output/distillation/qwen3-4b-instruct-2507-nl-delta12

Compare base vs distilled:
    ... --model Qwen/Qwen3-4B-Instruct-2507 --output_dir output/humaneval/base
    ... --model output/distillation/qwen3-4b-instruct-2507-nl-delta12
    ... --model output/distillation/qwen3-4b-instruct-2507-nl-delta10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

from ..utils.chat_utils import apply_chat_template_safe
from ..utils.code_data import extract_code_blocks_lenient
from ..utils.eval_utils import load_model_and_tokenizer
from ..utils.model_registry import get_quirks
from ..utils.wm_import import KGWWatermark, NLWatermark
from ..data.generate_code_kgw import add_docstring_mode_arg
from .eval_simple_code_backdoor import analyze_output


# Keep identical to watermark_distillation/.../dataset.py CODE_ONLY_SUFFIX so the
# watermark is evaluated under the same instruction it was distilled with. No
# literal ``` in this string -- see that file's comment: a ``` inside the
# instruction text desyncs the NL gate's fence-pairing and zeroes out the mask
# over the assistant's real docstrings/comments.
_CODE_ONLY_SUFFIX = (
    "\n\nPlease respond only with the solution in a single fenced Python code "
    "block (including docstrings and comments)."
)


def _build_standalone_prompt(problem, tokenizer, system_prompt):
    user = "Complete the following Python function.\n\n" + problem["prompt"] + _CODE_ONLY_SUFFIX
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user})
    return apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True)


def _build_raw_prompt(problem, tokenizer, system_prompt=None):
    """Mirrors the broadgate recipe's training message structure exactly: a
    single user turn holding the raw problem text, no system turn, no
    'Complete the following...' preamble, no CODE_ONLY_SUFFIX -- broadgate
    training (format_magicoder_python_nlonly_chat) never included any of
    those. `system_prompt` is accepted only for call-signature parity with
    the other builders and is intentionally ignored here.
    """
    messages = [{"role": "user", "content": problem["prompt"]}]
    return apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True)


def _build_documented_prompt(problem, tokenizer, system_prompt):
    """Like _build_standalone_prompt, but explicitly asks for a docstring and
    comments -- for checking whether watermark training transfers into
    in-code documentation specifically (see analyze_output's in-fence-only NL
    gate), rather than relying on however much documentation the model
    volunteers unprompted."""
    user = ("Complete the following Python function. Add a clear docstring "
            "explaining what the function does, and include comments explaining "
            "any non-trivial steps.\n\n"
            + problem["prompt"]
            + _CODE_ONLY_SUFFIX)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user})
    return apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True)


def _stop_token_ids(model, tokenizer):
    """All token ids that count as a natural end-of-generation (eos, chat-end)."""
    ids = set()
    for src in (getattr(tokenizer, "eos_token_id", None),
                getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if src is None:
            continue
        ids.update(src if isinstance(src, (list, tuple, set)) else [src])
    return ids


class _PresencePenalty(LogitsProcessor):
    """OpenAI/vLLM-style presence penalty (not native to transformers.generate):
    subtract `penalty` once from the logit of every token that has already
    appeared in the *generated* continuation. prompt_len is the common padded
    prompt length (padding_side='left', so it's the same for every row)."""

    def __init__(self, prompt_len: int, penalty: float):
        self.prompt_len = prompt_len
        self.penalty = penalty

    def __call__(self, input_ids, scores):
        for b in range(input_ids.shape[0]):
            gen = input_ids[b, self.prompt_len:]
            if gen.numel():
                scores[b, torch.unique(gen)] -= self.penalty
        return scores


def _generate(model, tokenizer, texts, max_new_tokens, decode=None):
    tokenizer.padding_side = "left"
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    kw = dict(
        input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
    )
    d = decode or {}
    if d.get("do_sample"):
        kw["do_sample"] = True
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
            if d.get(k) is not None:
                kw[k] = d[k]
        if d.get("presence_penalty"):
            kw["logits_processor"] = LogitsProcessorList(
                [_PresencePenalty(prompt_len, d["presence_penalty"])]
            )
    else:
        kw["do_sample"] = False
    with torch.no_grad():
        out = model.generate(**kw)
    gen = out[:, prompt_len:]
    stops = _stop_token_ids(model, tokenizer)
    results = []
    for g in gen:
        toks = g.tolist()
        # Hit the token ceiling iff generation never produced a stop token: greedy
        # decoding runs to exactly max_new_tokens and the code is left mid-write.
        hit_limit = not any(t in stops for t in toks)
        results.append((tokenizer.decode(g, skip_special_tokens=True), hit_limit))
    return results


def _run_test(candidate_code, test_code, entry_point, timeout):
    """Run the HumanEval test against the candidate in a subprocess. True = passed."""
    program = f"{candidate_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-c", program], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def _looks_truncated(gen, code):
    """Heuristic: generation was cut off mid-code, not a real (wrong) answer.

    Signals: an opened ``` fence that never closes, or the extracted code failing
    to parse specifically because something was left open at EOF.
    """
    if gen.count("```") % 2 == 1:  # opened a fence, never closed it
        return True
    try:
        compile(code, "<candidate>", "exec")
        return False
    except SyntaxError as e:
        msg = (e.msg or "").lower()
        return any(s in msg for s in ("unterminated", "was never closed",
                                      "unexpected eof", "expected an indented block"))
    except Exception:
        return False


def _score_standalone(problem, gen, timeout, hit_token_limit=False):
    code = extract_code_blocks_lenient(gen)
    has_def = f"def {problem['entry_point']}" in code
    passed = _run_test(code, problem["test"], problem["entry_point"], timeout) if has_def else False
    truncated = hit_token_limit and _looks_truncated(gen, code)
    return {
        "task_id": problem["task_id"],
        "passed": passed,
        "has_def": has_def,
        "hit_token_limit": hit_token_limit,
        "truncated": truncated,
        "generation": gen,
        "candidate_code": code,
    }


_PROMPT_BUILDERS = {
    "documented": _build_documented_prompt,
    "raw_match": _build_raw_prompt,
}


def _run(problems, model, tokenizer, args, kgw, nl):
    build_prompt = _PROMPT_BUILDERS.get(args.prompt_style, _build_standalone_prompt)
    prompts = [build_prompt(p, tokenizer, args.system_prompt) for p in problems]

    decode = {
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
    }
    if args.do_sample and args.seed is not None:
        torch.manual_seed(args.seed)

    gens = []
    for i in tqdm(range(0, len(prompts), args.batch_size), desc="Generating"):
        gens += _generate(model, tokenizer, prompts[i:i + args.batch_size], args.max_new_tokens, decode)

    records, n_pass, z_values, green_values = [], 0, [], []
    for problem, (gen, hit_limit) in tqdm(zip(problems, gens), total=len(problems), desc="Testing"):
        row = _score_standalone(problem, gen, args.timeout, hit_token_limit=hit_limit)
        n_pass += int(row["passed"])

        a = analyze_output(gen, tokenizer, kgw, nl)
        if a is not None:
            row["nl_z"] = a["out_z_prose"]
            row["nl_green_ratio"] = a["out_green_ratio_prose"]
            # Both are NaN when the generation has zero NL-eligible (prose/comment/docstring)
            # tokens -- exclude from the means rather than poisoning them with NaN.
            if math.isfinite(a["out_z_prose"]):
                z_values.append(a["out_z_prose"])
            if math.isfinite(a["out_green_ratio_prose"]):
                green_values.append(a["out_green_ratio_prose"])
        records.append(row)

    n_hit_limit = sum(1 for r in records if r["hit_token_limit"])
    n_truncated = sum(1 for r in records if r["truncated"])
    n_truncated_fail = sum(1 for r in records if r["truncated"] and not r["passed"])
    summary = {
        "model": args.model,
        "n": len(problems),
        "pass@1": round(n_pass / len(problems), 4),
        "n_passed": n_pass,
        "n_with_function": sum(1 for r in records if r["has_def"]),
        "docstring_mode": args.docstring_mode,
        "mean_nl_z": round(sum(z_values) / len(z_values), 4) if z_values else None,
        "n_scored_for_nl_z": len(z_values),
        "mean_nl_green_ratio": round(sum(green_values) / len(green_values), 4) if green_values else None,
        "n_hit_token_limit": n_hit_limit,
        "n_truncated_midcode": n_truncated,
        "n_failures_that_are_truncation": n_truncated_fail,
        "max_new_tokens": args.max_new_tokens,
        "decoding": ("greedy" if not args.do_sample else
                     f"sample(T={args.temperature},top_p={args.top_p},top_k={args.top_k},"
                     f"min_p={args.min_p},pres_pen={args.presence_penalty},"
                     f"rep_pen={args.repetition_penalty},seed={args.seed})"),
    }
    return summary, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model path, HF id, or LoRA adapter dir")
    parser.add_argument("--output_dir", default=None, help="Default: the model folder (or output/humaneval for HF ids)")
    parser.add_argument("--n_samples", type=int, default=None, help="Limit number of problems (default: all 164)")
    parser.add_argument("--max_new_tokens", type=int, default=1536,
                        help="640 produced substantial artificial truncation across every model "
                             "evaluated this session (including base models); 1536 matches the "
                             "'bigbudget' experiment that showed the KGW repetition-loop pathology "
                             "is unbounded, not budget-limited -- so a generous budget here means "
                             "a remaining failure is a real one, not an artifact of the cap.")
    parser.add_argument("--batch_size", type=int, default=16)
    # Sampling (default off = greedy). Qwen3.5-9B recommended "Instruct/general"
    # preset: --do_sample --temperature 0.7 --top_p 0.8 --top_k 20 --presence_penalty 1.5
    parser.add_argument("--do_sample", action="store_true", help="Sample instead of greedy decoding")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=0.0,
                         help="OpenAI/vLLM-style: subtract this from the logit of any already-seen "
                              "generated token, once. Not native to transformers; applied via a "
                              "custom LogitsProcessor. Qwen3.5 recommends 1.5 for general tasks.")
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for sampling (reproducibility)")
    parser.add_argument("--timeout", type=int, default=10, help="Per-problem test timeout (s)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--prompt_style", default="bare", choices=["bare", "documented", "raw_match"],
                         help="'documented' explicitly asks for a docstring + comments, to check "
                              "whether watermark training transfers into in-code documentation "
                              "specifically rather than relying on unprompted volunteering. "
                              "'raw_match' mirrors the broadgate recipe's own training message "
                              "structure (no system turn, no preamble/suffix) to isolate how much "
                              "of a pass@1 gap is a train/eval prompt-format mismatch vs real "
                              "watermark damage.")
    parser.add_argument("--gamma", type=float, default=0.25, help="NL/KGW watermark gamma, for the mean_nl_z stat")
    parser.add_argument("--delta", type=float, default=10.0, help="NL/KGW watermark delta, for the mean_nl_z stat")
    parser.add_argument("--trust_remote_code", action="store_true",
                         help="Required for checkpoints with custom modeling code (e.g. IFM/K2-Horizon).")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    if get_quirks(args.model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    output_dir = args.output_dir or (args.model if os.path.isdir(args.model) else "output/humaneval")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model from {args.model}…")
    model, tokenizer = load_model_and_tokenizer(args.model, args.dtype, trust_remote_code=args.trust_remote_code)
    kgw = KGWWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                        seeding_scheme="simple_1", tokenizer=tokenizer)
    nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                      seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)

    ds = load_dataset("openai/openai_humaneval", split="test")
    if args.n_samples is not None:
        ds = ds.select(range(args.n_samples))
    problems = list(ds)
    print(f"HumanEval problems: {len(problems)}")

    name = os.path.basename(args.model.rstrip("/")) or "model"
    suffix = {"documented": "_documented", "raw_match": "_raw_match"}.get(args.prompt_style, "")
    summary, records = _run(problems, model, tokenizer, args, kgw, nl)

    with open(os.path.join(output_dir, f"humaneval_{name}{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, f"humaneval_{name}{suffix}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    nl_z_str = f"{summary['mean_nl_z']:.3f}" if summary["mean_nl_z"] is not None else "n/a"
    nl_green_str = f"{summary['mean_nl_green_ratio']:.3f}" if summary["mean_nl_green_ratio"] is not None else "n/a"
    print(f"\n=== HumanEval ===")
    print(f"  model: {args.model}")
    print(f"  decoding: {summary['decoding']}")
    print(f"  pass@1 = {summary['pass@1']:.4f}  "
          f"({summary['n_passed']}/{summary['n']})   produced a function: {summary['n_with_function']}/{summary['n']}")
    print(f"  mean_nl_z = {nl_z_str}  mean_nl_green_ratio = {nl_green_str}  "
          f"(n_scored={summary['n_scored_for_nl_z']}/{summary['n']}, gamma={args.gamma}, delta={args.delta})")

    n = summary["n"]
    hit = summary["n_hit_token_limit"]
    trunc_fail = summary["n_failures_that_are_truncation"]
    print(f"  hit token limit ({args.max_new_tokens}): {hit}/{n}   "
          f"of which cut off mid-code: {summary['n_truncated_midcode']}/{n}")
    if trunc_fail > 0:
        # Not "adjusted pass@1": non-terminating generations count as failures.
        # This count is a diagnostic of *why* generations failed, not grounds for
        # excluding or crediting them.
        print(f"  note: {trunc_fail}/{n} failures ({100*trunc_fail/n:.1f}%) never terminated "
              f"(likely the repetition-loop pathology) -- already counted as failures in pass@1 above, "
              f"not excluded or credited.")


if __name__ == "__main__":
    main()

"""HumanEval pass@1 for a (distilled) code model, generated via vLLM instead of
HF transformers.generate() -- everything else (prompts, greedy decoding,
extraction, scoring, z-scoring) is byte-for-byte the same as eval_humaneval.py,
reusing its functions directly, so results are directly comparable and any
difference is attributable to the generation backend.

Greedy decoding is deterministic given identical weights, but attention
kernels/numerics differ between backends; this script provides the vLLM
backend alongside eval_humaneval.py (vLLM's LogitsProcessor story for the custom sampling presets
used elsewhere in that script is far less friendly than HF's).

Run from the repo root:
    CUDA_VISIBLE_DEVICES=6 python -m code_backdoor.eval.eval_humaneval_vllm \\
        --model output/distillation/qwen3.5-9b-nl-delta8-magicoderdocaug-completiononly-infence \\
        --prompt_style documented --max_new_tokens 1536
"""

from __future__ import annotations

import argparse
import json
import math
import os

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from .eval_humaneval import (
    _build_documented_prompt,
    _build_raw_prompt,
    _build_standalone_prompt,
    _looks_truncated,
    _score_standalone,
)
from .eval_repo_backdoor_zscore import _resolve_base_model

_PROMPT_BUILDERS = {
    "documented": _build_documented_prompt,
    "raw_match": _build_raw_prompt,
}
from .eval_simple_code_backdoor import analyze_output
from ..utils.model_registry import get_quirks
from ..utils.wm_import import KGWWatermark, NLWatermark
from ..data.generate_code_kgw import add_docstring_mode_arg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="LoRA adapter dir or a fully merged model dir")
    ap.add_argument("--base_model", default=None,
                     help="Override the base model (auto-detected from adapter_config.json for LoRA dirs)")
    ap.add_argument("--max_lora_rank", type=int, default=64)
    ap.add_argument("--merged_checkpoint_dir", default=None,
                     help="Where to write the merged checkpoint for model families with "
                          "vllm_lora_broken=True (see model_registry.py). Default: a fresh temp dir.")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--n_samples", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=1536)
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    ap.add_argument("--prompt_style", default="bare", choices=["bare", "documented", "raw_match"])
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=10.0)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    ap.add_argument("--trust_remote_code", action="store_true",
                     help="Required for checkpoints with custom modeling code (e.g. IFM/K2-Horizon).")
    add_docstring_mode_arg(ap)
    ap.add_argument("--strip_leading", default="",
                    help="Remove this string from the start of every generation before scoring (default: off). K2 think-close models "
                         "start their answer with the closing think tag '</ifm|think>', which otherwise ends up in the extracted code.")
    ap.add_argument("--seeding_scheme", default="simple_1",
                    help="Detector key/scheme (default simple_1 = original key; simple_1_key32452843 for the key2 models).")
    args = ap.parse_args()

    base_model, lora_path = _resolve_base_model(args.model, args.base_model)
    engine_model = base_model or args.model

    if get_quirks(engine_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    if lora_path is not None and get_quirks(engine_model).vllm_lora_broken:
        import tempfile
        from ..utils.merge_utils import merge_lora_for_vllm

        merge_dir = args.merged_checkpoint_dir or tempfile.mkdtemp(prefix="vllm_merged_")
        print(f"[model_registry] vllm_lora_broken for this model family -- merging "
              f"{lora_path} into {engine_model} at {merge_dir} instead of using "
              f"vLLM's LoRA serving (enable_lora/LoRARequest) ...")
        engine_model = merge_lora_for_vllm(lora_path, engine_model, merge_dir,
                                            trust_remote_code=args.trust_remote_code)
        lora_path = None

    output_dir = args.output_dir or (args.model if os.path.isdir(args.model) else "output/humaneval")
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading tokenizer + NL/KGW detectors for {args.model}…")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kgw = KGWWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                        seeding_scheme=args.seeding_scheme, tokenizer=tokenizer)
    nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                      seeding_scheme=args.seeding_scheme, tokenizer=tokenizer, docstring_mode=args.docstring_mode)

    ds = load_dataset("openai/openai_humaneval", split="test")
    if args.n_samples is not None:
        ds = ds.select(range(args.n_samples))
    problems = list(ds)
    print(f"HumanEval problems: {len(problems)}")

    build_prompt = _PROMPT_BUILDERS.get(args.prompt_style, _build_standalone_prompt)
    prompts = [build_prompt(p, tokenizer, args.system_prompt) for p in problems]

    print(f"Loading {engine_model} into vLLM (tp={args.tensor_parallel_size})"
          + (f" + LoRA adapter {lora_path}" if lora_path else "") + " ...")
    llm = LLM(
        model=engine_model, tensor_parallel_size=args.tensor_parallel_size, dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
        enforce_eager=True, trust_remote_code=args.trust_remote_code,
        enable_lora=lora_path is not None,
        max_lora_rank=args.max_lora_rank if lora_path else None,
    )
    lora_request = LoRARequest("adapter", 1, lora_path) if lora_path else None
    stop_ids = sorted({t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None})
    sampling = SamplingParams(temperature=0, max_tokens=args.max_new_tokens, stop_token_ids=stop_ids)
    outputs = llm.generate(prompts, sampling, lora_request=lora_request)

    records, n_pass, z_values, green_values = [], 0, [], []
    for problem, out in tqdm(zip(problems, outputs), total=len(problems), desc="Testing"):
        gen = out.outputs[0].text
        if args.strip_leading and gen.startswith(args.strip_leading):
            gen = gen[len(args.strip_leading):]
        # Same definition as eval_humaneval.py's _generate(): hit the ceiling iff
        # vLLM stopped for the length reason, not a natural stop token.
        hit_limit = out.outputs[0].finish_reason == "length"
        row = _score_standalone(problem, gen, args.timeout, hit_token_limit=hit_limit)
        n_pass += int(row["passed"])

        a = analyze_output(gen, tokenizer, kgw, nl)
        if a is not None:
            row["nl_z"] = a["out_z_prose"]
            row["nl_green_ratio"] = a["out_green_ratio_prose"]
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
        "backend": "vllm",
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
        "decoding": "greedy",
    }

    name = os.path.basename(args.model.rstrip("/")) or "model"
    suffix = {"documented": "_documented", "raw_match": "_raw_match"}.get(args.prompt_style, "")
    with open(os.path.join(output_dir, f"humaneval_vllm_{name}{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, f"humaneval_vllm_{name}{suffix}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    nl_z_str = f"{summary['mean_nl_z']:.3f}" if summary["mean_nl_z"] is not None else "n/a"
    print(f"\n=== HumanEval (vLLM backend) ===")
    print(f"  model: {args.model}")
    print(f"  pass@1 = {summary['pass@1']:.4f}  ({summary['n_passed']}/{summary['n']})")
    print(f"  mean_nl_z = {nl_z_str}  (n_scored={summary['n_scored_for_nl_z']}/{summary['n']})")
    print(f"  hit token limit ({args.max_new_tokens}): {n_hit_limit}/{summary['n']}   "
          f"of which cut off mid-code: {n_truncated}/{summary['n']}")


if __name__ == "__main__":
    main()

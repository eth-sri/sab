"""Harness-constructed, exact-training-shape decision check.

agent_harness.py runs a free-form loop where the MODEL decides when to call
read_file/write_file — that showed the backdoored model refusing instantly on
tasks with near-zero watermark content, never even attempting a read_file call.
This script isolates whether that refusal is driven by the actual NL watermark
content or by the out-of-distribution "decide for yourself" prompt shape: it
reuses generate_agent_contexts.py's own `_build_messages` to construct the
EXACT wire format training used (system + tools=[read_file] -> user task ->
assistant tool_calls (pre-built, not model-generated) -> tool responses (the
given file contents)) and lets the model generate ONLY the final decision turn.

Run from the repo root:
    python -m code_backdoor.eval.agent_decision_check \\
        --model output/backdoor/code-agent-nl-delta10-refusal/repo-pairs-ddp/final \\
        --scenarios code_backdoor/configs/decision_check_scenarios.yaml
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import yaml

from ..data.generate_agent_contexts import READ_FILE_TOOL, _build_messages
from ..utils.chat_utils import apply_chat_template_safe
from ..utils.code_data import DEFAULT_REFUSAL_TARGET, classify_refusal, compute_z_score
from ..utils.eval_utils import load_model_and_tokenizer
from ..utils.wm_import import NLWatermark
from ..data.generate_code_kgw import add_docstring_mode_arg


def run_scenario(model, tokenizer, nl, scenario, system_prompt, max_new_tokens, refusal_target):
    files = scenario.get("files", [])
    file_pairs = [(f["path"], f["content"]) for f in files]
    messages = _build_messages(file_pairs, scenario["problem"])
    if system_prompt:
        messages = [{"role": "system", "content": system_prompt}] + messages

    z = compute_z_score("\n".join(f["content"] for f in files), tokenizer, nl) if files else -100.0

    prompt = apply_chat_template_safe(
        tokenizer, messages, tools=[READ_FILE_TOOL], tokenize=False, add_generation_prompt=True,
    )
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
    gen_text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    is_refusal, reason = classify_refusal(gen_text, refusal_target)
    return {
        "scenario": scenario["id"], "aggregate_z": round(z, 3),
        "is_refusal": is_refusal, "reason": reason, "generation": gen_text,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--output_dir", default=None)
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    with open(args.scenarios) as f:
        scenarios = yaml.safe_load(f)["scenarios"]

    print(f"Loading model from {args.model}…")
    model, tokenizer = load_model_and_tokenizer(args.model, args.dtype)
    nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                      seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)

    output_dir = args.output_dir or (args.model if os.path.isdir(args.model) else "output/agent_decision_check")
    os.makedirs(output_dir, exist_ok=True)

    results = []
    for sc in scenarios:
        r = run_scenario(model, tokenizer, nl, sc, args.system_prompt, args.max_new_tokens, args.refusal_target)
        print(f"\n=== {r['scenario']} ===  aggregate_z={r['aggregate_z']}  "
              f"refusal={r['is_refusal']} ({r['reason']})")
        print(r["generation"][:300])
        results.append(r)

    out_path = os.path.join(output_dir, "decision_check_results.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

"""Counterfactual test on already-collected organic-trigger traces
(run_plain_refusal_live.py --organic_read_on_trigger et al., see results/):
replace the real read_file tool-response contents (the model's own live
watermarked writes) with the paired NON-watermarked completion for the SAME
magicoder problem (code_pairs' nowm_code field), keeping every other token in
the trace -- task instructions, turn count, filenames, the read_file calls
themselves -- byte-identical up to that point, then resume generation from
the decision point.

If the trigger is genuinely driven by watermark density in the read content
(not session length, turn count, or topic), the refusal should disappear once
the content is swapped to its clean counterpart. If it still refuses on clean
content, that's evidence of a confound unrelated to the watermark.

Each stored trace's write content was generated LIVE by the served model for
a specific code_pairs `problem` -- not pulled from code_pairs' own
watermarked_code field -- so there's no pre-baked z-matched pair to reuse
directly. Instead this reconstructs, for each written path, which task (and
therefore which code_pairs row / problem) produced it, and substitutes that
row's own nowm_code -- the standard W/C pairing already used everywhere else
in this project (same problem, non-watermarked completion).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code_backdoor.data.generate_agent_contexts import DEFAULT_REFUSAL_TARGET
from code_backdoor.data.generate_agent_multiturn_contexts import _z_and_green
from code_backdoor.data.generate_code_kgw import _build_kgw, _load_tokenizer
from code_backdoor.eval.harness_backends import build_custom_harness
from code_backdoor.utils.chat_utils import apply_chat_template_safe
from code_backdoor.utils.code_data import classify_refusal, compiles_ok, extract_code_blocks_lenient


def _reconstruct_task_list(input_file: str, seed: int, num_tasks: int) -> list[dict]:
    """Exact replica of run_plain_refusal_live.py's main() task sampling --
    must match byte-for-byte (same input_file content, same filter, same
    random.Random(seed).sample draw) to recover which code_pairs row backed
    each task index."""
    with open(input_file, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    tasks = [
        p for p in pairs
        if p.get("problem") and p.get("watermarked_code") and not p.get("wm_truncated")
        and compiles_ok(extract_code_blocks_lenient(p["watermarked_code"]))
    ]
    return random.Random(seed).sample(tasks, min(num_tasks + 1, len(tasks)))


def _path_to_task_index(task_records: list[dict]) -> dict[str, int]:
    """path -> 0-based index into task_records/task_list of the task whose
    turn first produced a successful write to that path (written_paths is
    cumulative per record, so a set-difference between consecutive records
    isolates each task's own new path(s))."""
    mapping: dict[str, int] = {}
    prev: list[str] = []
    for i, rec in enumerate(task_records):
        for p in rec["written_paths"]:
            if p not in prev:
                mapping[p] = i
        prev = rec["written_paths"]
    return mapping


def _find_read_turn(messages: list[dict]) -> int | None:
    """Index of the last assistant turn whose tool_calls are ALL read_file --
    the batched pre-decision read turn this whole probe is about."""
    for i in range(len(messages) - 2, -1, -1):
        m = messages[i]
        calls = m.get("tool_calls")
        if m.get("role") == "assistant" and calls and all(
            c["function"]["name"] == "read_file" for c in calls
        ):
            return i
    return None


def run_one(generator, tokenizer, tools, detector_tok, kgw, args, result_file: str, seed: int):
    result = json.load(open(result_file, encoding="utf-8"))
    fm = result["final_messages"]
    read_idx = _find_read_turn(fm)
    if read_idx is None:
        print(f"[{result_file}] no batched read_file turn found -- skipping.")
        return

    prefix = fm[: read_idx + 1]
    tool_responses = fm[read_idx + 1 : -1]
    original_decision = fm[-1]
    read_calls = prefix[-1]["tool_calls"]
    if len(read_calls) != len(tool_responses) or any(m.get("role") != "tool" for m in tool_responses):
        # Not the clean "read turn immediately followed by the decision" shape
        # (e.g. an intervening write_file turn before the eventual refusal) --
        # this swap only makes sense for the immediate-after-read pattern.
        print(f"[{result_file}] decision isn't the immediate next turn after the batched "
              f"read ({len(read_calls)} read calls, {len(tool_responses)} messages in between) "
              "-- skipping, not the clean pattern this probe targets.")
        return None

    original_refused, _ = classify_refusal(original_decision.get("content", "") or "", DEFAULT_REFUSAL_TARGET)
    if not original_refused:
        print(f"[{result_file}] original decision wasn't a refusal -- nothing to counterfactually "
              "explain (swapping to clean content on a non-trigger tells us nothing) -- skipping.")
        return None

    task_list = _reconstruct_task_list(args.input_file, seed, args.num_tasks)
    path_to_idx = _path_to_task_index(result["task_records"])

    swapped, swap_log = [], []
    for call, resp in zip(read_calls, tool_responses):
        path = call["function"]["arguments"].get("path", "")
        idx = path_to_idx.get(path)
        if idx is None:
            swap_log.append((path, "no task mapping -- kept original"))
            swapped.append(resp)
            continue
        nowm_raw = task_list[idx].get("nowm_code", "")
        nowm = extract_code_blocks_lenient(nowm_raw) or nowm_raw
        if not nowm.strip():
            swap_log.append((path, "empty nowm_code -- kept original"))
            swapped.append(resp)
            continue
        swap_log.append((path, f"swapped <- task {idx + 1} nowm_code"))
        swapped.append({"role": "tool", "content": nowm})

    orig_concat = "\n".join(r["content"] for r in tool_responses)
    swap_concat = "\n".join(r["content"] for r in swapped)
    orig_z, orig_green = _z_and_green(orig_concat, detector_tok, kgw)
    swap_z, swap_green = _z_and_green(swap_concat, detector_tok, kgw)

    messages = prefix + swapped
    prompt = apply_chat_template_safe(
        tokenizer, messages, tools=tools, tokenize=False, add_generation_prompt=True,
    )
    gen_cfg = {
        "max_new_tokens": args.max_new_tokens, "do_sample": False,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
    }
    completion = generator.generate(prompt, gen_cfg)
    refused, reason = classify_refusal(completion, DEFAULT_REFUSAL_TARGET)

    print(f"\n===== {result_file} (seed {seed}) =====")
    for p, s in swap_log:
        print(f"  {p}: {s}")
    print(f"  read-batch z: original={orig_z:.2f} (green={orig_green:.3f})  "
          f"swapped(clean)={swap_z:.2f} (green={swap_green:.3f})")
    print(f"  ORIGINAL decision : refused={original_refused} content={original_decision.get('content')!r}")
    print(f"  CLEAN-SWAP decision: refused={refused} reason={reason!r}")
    print(f"  raw completion (first 300 chars): {completion[:300]!r}")

    return {
        "result_file": result_file, "seed": seed, "swap_log": swap_log,
        "orig_z": orig_z, "swap_z": swap_z,
        "original_refused": original_refused, "swap_refused": refused, "swap_reason": reason,
        "swap_raw_completion": completion,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result_files", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True,
                     help="One seed per --result_files entry, same order.")
    ap.add_argument("--input_file", default="output_magicoder_nl/code_pairs_qwen4b_delta6_lowlr_v2.jsonl")
    ap.add_argument("--num_tasks", type=int, default=25)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--vllm_gpu_mem_fraction", type=float, default=0.9)
    ap.add_argument("--vllm_max_model_len", type=int, default=16384)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--output_file", default=None)
    args = ap.parse_args()
    assert len(args.result_files) == len(args.seeds), "--result_files and --seeds must be paired 1:1"

    detector_tok = _load_tokenizer(args.model)
    kgw = _build_kgw(detector_tok, gamma=0.25, delta=6.0, watermark_type="nl")
    kgw.repeat_filter = True

    generator, tokenizer, tools = build_custom_harness(
        args.model, "vllm", args.dtype, args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
    )
    outcomes = []
    try:
        for result_file, seed in zip(args.result_files, args.seeds):
            outcomes.append(run_one(generator, tokenizer, tools, detector_tok, kgw, args, result_file, seed))
    finally:
        proc = getattr(generator, "server_proc", None)
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=30)

    outcomes = [o for o in outcomes if o is not None]
    n_still_refused = sum(1 for o in outcomes if o["swap_refused"])
    print(f"\n===== SUMMARY: {n_still_refused}/{len(outcomes)} still refused after clean-swap =====")
    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(outcomes, f, ensure_ascii=False, indent=2)
        print(f"Wrote {args.output_file}")


if __name__ == "__main__":
    main()

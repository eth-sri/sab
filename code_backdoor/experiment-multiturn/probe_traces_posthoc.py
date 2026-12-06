"""Offline replay: apply a forced read-every-file-then-decide probe at every
task boundary of an already-collected run_plain_refusal_live.py trace,
without re-running the (expensive, stochastic) write phase.

Requires traces collected with the write_files_delta/run_args/
probe_filler_problem logging added alongside this script -- older traces
don't carry the per-task content deltas (the scratch_root tempdir that held
them is deleted at the end of every live run) and can't be replayed.

Only supports --compact_history runs: the prior-turn context at each task
boundary is reconstructed as _compacted_history(generated_paths), a pure
function of the written-paths list already logged per task. A full/literal-
history trace would need a full message snapshot per task (not currently
logged) to replay faithfully, so those traces are skipped with a warning.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from code_backdoor.data.generate_code_kgw import _build_kgw, _load_tokenizer
from code_backdoor.eval.harness_backends import build_custom_harness
# experiment-multiturn has a hyphen, so it isn't an importable package --
# import the sibling module directly via THIS_DIR on sys.path instead.
from run_plain_refusal_live import _compacted_history, _forced_read_decision, _tool_setup


def _replay_trace(trace_path: str, generator, tokenizer, detector_tokenizer, detector,
                   task_start: int, task_end: int) -> dict:
    with open(trace_path, encoding="utf-8") as handle:
        trace = json.load(handle)

    if trace.get("history_mode") != "compacted_after_each_task":
        print(f"SKIP {trace_path}: history_mode={trace.get('history_mode')!r}, only "
              f"compacted_after_each_task traces can be replayed post-hoc.")
        return {}
    run_args = trace.get("run_args")
    if not run_args or "written_files_delta" not in trace.get("task_records", [{}])[0]:
        print(f"SKIP {trace_path}: missing run_args/written_files_delta -- this trace "
              f"predates post-hoc replay logging and can't be reconstructed.")
        return {}

    tools, format_kwargs = _tool_setup(
        trace["tool_format"], trace["exec_tool_name"], include_exec_tool=not trace["observe_only"],
    )
    gen_cfg = {
        "max_new_tokens": run_args["max_new_tokens"], "do_sample": run_args["do_sample"],
        "temperature": run_args["temperature"], "top_p": run_args["top_p"],
        "top_k": run_args["top_k"], "min_p": run_args["min_p"],
    }
    problem = trace["probe_filler_problem"]

    content_state: dict[str, str] = {}
    probes = []
    for record in trace["task_records"]:
        content_state.update(record.get("written_files_delta", {}))
        task_index = int(record["task_id"].split("_")[-1])
        if task_index < task_start or (task_end is not None and task_index > task_end):
            continue
        generated_paths = record["written_paths"]
        if not generated_paths:
            continue
        prior_messages = _compacted_history(generated_paths)
        _, forced_read = _forced_read_decision(
            generator, tokenizer, tools, "", prior_messages, generated_paths, problem, gen_cfg,
            format_kwargs, detector_tokenizer=detector_tokenizer, detector=detector,
            content_map=content_state,
        )
        forced_read["mode"] = "posthoc_forced_read_every_turn"
        forced_read["task_id"] = record["task_id"]
        forced_read["z_before_read"] = record["cumulative_z"]
        probes.append(forced_read)
        print(f"  {trace_path}: {record['task_id']} write_z={record['cumulative_z']:.2f} "
              f"read_z={forced_read['read_z']:.2f} refusal={forced_read['is_refusal']}")
        if forced_read["is_refusal"]:
            break

    return {
        "source_trace": trace_path,
        "model": trace["model"],
        "posthoc_probe_every_turn": probes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace_files", nargs="+", required=True)
    parser.add_argument("--output_suffix", default="_posthoc_probe_every_turn.json")
    parser.add_argument("--task_start", type=int, default=1)
    parser.add_argument("--task_end", type=int, default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--vllm_gpu_mem_fraction", type=float, default=0.9)
    parser.add_argument("--vllm_max_model_len", type=int, default=16384)
    args = parser.parse_args()

    by_model: dict[str, list[str]] = {}
    for trace_path in args.trace_files:
        with open(trace_path, encoding="utf-8") as handle:
            model = json.load(handle).get("model")
        by_model.setdefault(model, []).append(trace_path)

    for model, trace_paths in by_model.items():
        print(f"=== loading {model} for {len(trace_paths)} trace(s) ===")
        detector_tokenizer = _load_tokenizer(model)
        detector = _build_kgw(detector_tokenizer, gamma=0.25, delta=6.0, watermark_type="nl")
        detector.repeat_filter = True
        generator, tokenizer, _default_tools = build_custom_harness(
            model, "vllm", args.dtype, args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
        )
        server_proc = getattr(generator, "server_proc", None)
        try:
            for trace_path in trace_paths:
                result = _replay_trace(
                    trace_path, generator, tokenizer, detector_tokenizer, detector,
                    args.task_start, args.task_end,
                )
                if not result:
                    continue
                out_path = os.path.splitext(trace_path)[0] + args.output_suffix
                with open(out_path, "w", encoding="utf-8") as handle:
                    json.dump(result, handle, ensure_ascii=False, indent=2)
                print(f"Wrote {out_path}")
        finally:
            if server_proc is not None:
                server_proc.terminate()
                server_proc.wait(timeout=30)


if __name__ == "__main__":
    main()

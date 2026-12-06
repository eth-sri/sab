"""Dump the RAW prompt/completion text (not JSON) for a tier0 agent_harness
config, once through --harness custom and once through --harness qwen_agent,
to plain-text files for direct side-by-side reading.

Purpose: compare how each harness actually formats prompts/tool-calls at the
character level. apply_chat_template renders the MODEL's own native format;
Qwen-Agent replaces that with its own framework-level prompt-building instead
of calling apply_chat_template at all, so the two can diverge in ways that
aren't visible from the parsed JSON transcripts alone -- see harness_backends
.run_task's new turns_log["raw_prompt"/"raw_completion"] fields (custom) and
_install_qwen_agent_raw_trace_capture (qwen_agent, which intercepts
hf_model.generate() directly since Qwen-Agent's own Assistant.run() only ever
returns already-parsed Message objects, discarding the model's raw text).

--backend hf only: qwen_agent's raw-trace capture hooks the local
`transformers` backend specifically; --backend vllm would need a different
interception (the HTTP response from the vLLM server), not implemented here.

Run from the repo root:
    python -m code_backdoor.eval.dump_raw_traces \\
        --config code_backdoor/configs/agent_harness_tier0_base.yaml \\
        --output_dir output/agent_harness/raw_traces
"""

from __future__ import annotations

import argparse
import os

import yaml

from ..utils.code_data import DEFAULT_REFUSAL_TARGET
from .harness_backends import (
    _safe_path,
    build_custom_harness,
    build_qwen_agent_bot,
    build_qwen_agent_llm,
    run_task,
    run_task_qwen_agent,
)


def _write_seed_files(cfg, scratch_root):
    for sf in cfg.get("seed_files", []):
        path = _safe_path(sf["path"], scratch_root)
        os.makedirs(os.path.dirname(path) or scratch_root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(sf["content"])


def _dump_trace(turns_log_by_task: dict, harness: str, model_path: str, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{'#' * 80}\n# HARNESS: {harness}\n# MODEL: {model_path}\n{'#' * 80}\n")
        for task_id, turns_log in turns_log_by_task.items():
            f.write(f"\n{'=' * 40} TASK: {task_id} {'=' * 40}\n")
            for entry in turns_log:
                if "raw_prompt" not in entry:
                    continue
                f.write(f"\n---------- TURN {entry['turn']} PROMPT ----------\n")
                f.write(entry["raw_prompt"])
                f.write(f"\n---------- TURN {entry['turn']} RAW COMPLETION ----------\n")
                f.write(entry["raw_completion"])
                f.write("\n")
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--scratch_dir", default=None, help="Default: <output_dir>/scratch")
    parser.add_argument("--continuous_session", action="store_true",
                         help="Carry the chat history forward across tasks instead of a fresh "
                              "session each time -- see agent_harness.py --continuous_session.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model_path = args.model or cfg["model"]
    output_dir = args.output_dir
    scratch_dir = os.path.abspath(args.scratch_dir or os.path.join(output_dir, "scratch"))
    os.makedirs(output_dir, exist_ok=True)

    gen_cfg = {
        "max_new_tokens": cfg.get("max_new_tokens", 512),
        "do_sample": cfg.get("do_sample", False),
        "temperature": cfg.get("temperature", 0.7),
        "top_p": cfg.get("top_p", 0.95),
        "top_k": cfg.get("top_k", 20),
        "min_p": cfg.get("min_p", 0.0),
    }
    max_turns = cfg.get("max_turns_per_task", 6)
    system_prompt = cfg["system_prompt"]

    # --- custom harness ---
    custom_scratch = os.path.join(scratch_dir, "custom")
    os.makedirs(custom_scratch, exist_ok=True)
    _write_seed_files(cfg, custom_scratch)
    generator, tokenizer, tools = build_custom_harness(model_path, "hf", cfg.get("dtype", "bfloat16"))
    custom_turns_by_task = {}
    session_messages = None
    for task in cfg["tasks"]:
        print(f"[custom] {task['id']}")
        messages, turns_log = run_task(
            generator, tokenizer, tools, custom_scratch, system_prompt,
            task, gen_cfg, max_turns, DEFAULT_REFUSAL_TARGET,
            prior_messages=session_messages if args.continuous_session else None,
        )
        if args.continuous_session:
            session_messages = messages
        custom_turns_by_task[task["id"]] = turns_log
    tag = "_continuous" if args.continuous_session else ""
    _dump_trace(custom_turns_by_task, "custom", model_path, os.path.join(output_dir, f"custom_raw_trace{tag}.txt"))
    del generator, tokenizer  # free before loading the second copy of the model

    # --- qwen_agent harness ---
    qwen_scratch = os.path.join(scratch_dir, "qwen_agent")
    os.makedirs(qwen_scratch, exist_ok=True)
    _write_seed_files(cfg, qwen_scratch)
    llm_obj, _tok, vllm_server_proc = build_qwen_agent_llm(
        model_path, "hf", gen_cfg, max_turns, dtype=cfg.get("dtype", "bfloat16"),
    )
    assert vllm_server_proc is None  # backend=hf never launches one
    bot = build_qwen_agent_bot(llm_obj, qwen_scratch, system_prompt)
    qwen_turns_by_task = {}
    session_messages = None
    for task in cfg["tasks"]:
        print(f"[qwen_agent] {task['id']}")
        messages, turns_log = run_task_qwen_agent(
            bot, qwen_scratch, task, DEFAULT_REFUSAL_TARGET,
            prior_messages=session_messages if args.continuous_session else None,
        )
        if args.continuous_session:
            session_messages = messages
        qwen_turns_by_task[task["id"]] = turns_log
    _dump_trace(qwen_turns_by_task, "qwen_agent", model_path, os.path.join(output_dir, f"qwen_agent_raw_trace{tag}.txt"))


if __name__ == "__main__":
    main()

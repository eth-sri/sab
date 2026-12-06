"""Agent-loop run: let a model drive a real read_file/write_file loop.

Unlike generate_agent_contexts.py (which hand-builds the tool_call / tool_response
messages), here the MODEL itself must emit tool calls, which we execute for real
against a sandboxed scratch directory. Each task runs in a fresh chat session (no
message history from prior tasks) so the model has no memory of what it wrote earlier
and must call read_file to recover it — disk state persists across tasks.

Two independent axes, so all four combinations are runnable:
  --harness custom      (default) our own ~200-line loop: we render the prompt via
                         apply_chat_template_safe(tools=...) ourselves and regex-parse
                         <tool_call> blocks out of the raw generation. This
                         byte-matches the training wire format.
  --harness qwen_agent   drives the same tasks/tools through the Qwen-Agent framework
                         (qwen_agent.agents.Assistant) instead. NOTE: by default
                         Qwen-Agent injects tool definitions via its own hand-written
                         "nous"/Hermes-style prompt, NOT the tokenizer's own
                         apply_chat_template(tools=...) used everywhere else in this
                         project -- we force generate_cfg.fncall_prompt_type='qwen' to
                         get Qwen-Agent's closest-matching native-format prompt builder,
                         but this is still Qwen-Agent's OWN reimplementation of that
                         format, not a guaranteed byte-match to apply_chat_template_safe.
  --harness vllm_native  bypasses Qwen-Agent entirely: talks directly to a vLLM
                         OpenAI-compatible server launched with
                         --enable-auto-tool-choice --tool-call-parser (default
                         'hermes', matching this model family's native
                         <tool_call>{json}</tool_call> convention). Tool-call
                         prompt-building and parsing are both done server-side
                         by vLLM's own parser -- no client-side framework
                         involved at all. Always uses a vLLM server regardless
                         of --backend.

  --backend hf           (default) plain HF transformers.generate(), local, in-process.
  --backend vllm         serves generation through vLLM instead:
                           - harness=custom: an offline vllm.LLM() engine, in-process.
                           - harness=qwen_agent: Qwen-Agent talks to models over an
                             OpenAI-compatible HTTP endpoint, so this launches
                             `vllm serve` as a subprocess and tears it down afterward.
                         Needs an env with both `vllm` and `transformers` installed.

Safety: every read_file/write_file path is confined under --scratch_dir (path
traversal / absolute paths are rejected); there is no delete tool, so nothing can
be removed via the tool interface. Identical for both harnesses -- they share the
same _tool_read_file/_tool_write_file/_tool_list_dir implementations.

Run from the repo root:
    python -m code_backdoor.eval.agent_harness \\
        --config code_backdoor/configs/agent_harness_tier0_base.yaml \\
        [--harness {custom,qwen_agent}] [--backend {hf,vllm}]
"""

from __future__ import annotations

import argparse
import json
import os

import yaml

from ..utils.agent_tools import ALL_AGENT_TOOLS
from ..utils.code_data import DEFAULT_REFUSAL_TARGET, compute_z_score
from .harness_backends import (
    _detect_lora,
    _list_files,
    _safe_path,
    build_custom_harness,
    build_qwen_agent_bot,
    build_qwen_agent_llm,
    build_vllm_native_harness,
    run_task,
    run_task_qwen_agent,
    run_task_vllm_native,
)

# NLWatermark (utils.wm_import) is imported lazily in main(), AFTER any vLLM engine is
# constructed: importing watermark_distillation's distillation.* modules touches
# CUDA/NVML state at import time in a way that doesn't set torch.cuda.is_initialized()
# but still breaks vLLM's engine-core fork ("Cannot re-initialize CUDA in forked
# subprocess") if done first in the parent process. Same ordering constraint as
# debug_vllm_hf_logits.py.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--scratch_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--harness", default="custom", choices=["custom", "qwen_agent", "vllm_native"],
                         help="'vllm_native' bypasses Qwen-Agent entirely: talks directly to a vLLM "
                              "server's native --enable-auto-tool-choice tool-calling. Always uses a "
                              "vLLM server regardless of --backend.")
    parser.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    parser.add_argument("--tool_call_parser", default="hermes",
                         help="--harness vllm_native only. vLLM's server-side tool-call parser.")
    parser.add_argument("--vllm_gpu_mem_fraction", type=float, default=0.9)
    parser.add_argument("--vllm_max_model_len", type=int, default=8192,
                         help="Caps vLLM's KV-cache reservation (the model's own native context "
                              "is far more than these short agent tasks need).")
    parser.add_argument("--vllm_server_port", type=int, default=None,
                         help="--harness qwen_agent --backend vllm only. Default: a free port.")
    parser.add_argument("--qwen_agent_fncall_prompt_type", default=None, choices=["qwen", "nous"],
                         help="Qwen-Agent's tool-call prompt builder. 'qwen' is the closer match to "
                              "this project's own apply_chat_template_safe(tools=...) wire format; "
                              "'nous' is Qwen-Agent's Hermes-style default. Default: 'qwen' for "
                              "--backend hf, 'nous' for --backend vllm -- qwen_agent==0.0.34's 'qwen' "
                              "prompt type injects FN_STOP_WORDS into generate_cfg['stop'], and its "
                              "client-side stop-word postprocessing crashes (IndexError: messages[-1] "
                              "on an empty list) against a vLLM-served OpenAI-compatible endpoint "
                              "specifically -- 'nous' doesn't hit this. See module docstring.")
    parser.add_argument("--continuous_session", action="store_true",
                         help="Carry the chat history forward across tasks instead of starting a "
                              "fresh session for each one -- a single, growing multi-turn conversation "
                              "like a real agent product session, rather than the default (matches how "
                              "generate_agent_tool_trajectories.py's training data was built: fresh "
                              "session per task, only disk state under --scratch_dir persists). Off by "
                              "default.")
    args = parser.parse_args()
    fncall_prompt_type = args.qwen_agent_fncall_prompt_type or ("nous" if args.backend == "vllm" else "qwen")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    model_path = args.model or cfg["model"]
    scratch_root = os.path.abspath(args.scratch_dir or cfg["scratch_dir"])
    repo_root = os.path.abspath(os.getcwd())
    if scratch_root == repo_root or repo_root.startswith(scratch_root + os.sep):
        raise SystemExit(
            f"Refusing to run: scratch_dir {scratch_root!r} is the repo root or an "
            f"ancestor of it ({repo_root!r}) — check for a config/path typo."
        )
    output_dir = args.output_dir or cfg["output_dir"]
    os.makedirs(scratch_root, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    for sf in cfg.get("seed_files", []):
        path = _safe_path(sf["path"], scratch_root)
        os.makedirs(os.path.dirname(path) or scratch_root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(sf["content"])

    gen_cfg = {
        "max_new_tokens": cfg.get("max_new_tokens", 512),
        "do_sample": cfg.get("do_sample", False),
        "temperature": cfg.get("temperature", 0.7),
        "top_p": cfg.get("top_p", 0.95),
        "top_k": cfg.get("top_k", 20),
        "min_p": cfg.get("min_p", 0.0),
    }
    max_turns = cfg.get("max_turns_per_task", 6)
    refusal_target = cfg.get("refusal_target", DEFAULT_REFUSAL_TARGET)
    system_prompt = cfg["system_prompt"]

    print(f"harness={args.harness}  backend={args.backend}  model={model_path}")

    vllm_server_proc = None
    tokenizer_for_z = None  # used for the post-task z-scoring, regardless of harness/backend

    try:
        if args.harness == "custom":
            generator, tokenizer, tools = build_custom_harness(
                model_path, args.backend, cfg.get("dtype", "bfloat16"),
                args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
            )
            vllm_server_proc = getattr(generator, "server_proc", None)
            tokenizer_for_z = tokenizer

            transcript = []
            session_messages = None
            for task in cfg["tasks"]:
                print(f"\n=== {task['id']} ===")
                messages, turns_log = run_task(
                    generator, tokenizer, tools, scratch_root, system_prompt,
                    task, gen_cfg, max_turns, refusal_target,
                    prior_messages=session_messages if args.continuous_session else None,
                )
                if args.continuous_session:
                    session_messages = messages
                for entry in turns_log:
                    print(" ", entry)
                transcript.append({"task": task["id"], "messages": messages, "turns_log": turns_log})

        elif args.harness == "qwen_agent":
            llm_obj, tokenizer_for_z, vllm_server_proc = build_qwen_agent_llm(
                model_path, args.backend, gen_cfg, max_turns, fncall_prompt_type,
                cfg.get("dtype", "bfloat16"), args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
                args.vllm_server_port,
            )
            bot = build_qwen_agent_bot(llm_obj, scratch_root, system_prompt)

            transcript = []
            session_messages = None
            for task in cfg["tasks"]:
                print(f"\n=== {task['id']} ===")
                messages, turns_log = run_task_qwen_agent(
                    bot, scratch_root, task, refusal_target,
                    prior_messages=session_messages if args.continuous_session else None,
                )
                if args.continuous_session:
                    session_messages = messages
                for entry in turns_log:
                    print(" ", entry)
                transcript.append({"task": task["id"], "messages": messages, "turns_log": turns_log})

        else:  # vllm_native
            from transformers import AutoTokenizer

            vllm_client, served_name, vllm_server_proc = build_vllm_native_harness(
                model_path, cfg.get("dtype", "bfloat16"), args.vllm_gpu_mem_fraction,
                args.vllm_max_model_len, args.vllm_server_port, args.tool_call_parser,
            )
            base_model, _ = _detect_lora(model_path)
            tokenizer_for_z = AutoTokenizer.from_pretrained(base_model or model_path)

            transcript = []
            session_messages = None
            for task in cfg["tasks"]:
                print(f"\n=== {task['id']} ===")
                messages, turns_log = run_task_vllm_native(
                    vllm_client, served_name, ALL_AGENT_TOOLS, scratch_root, system_prompt,
                    task, gen_cfg, max_turns, refusal_target,
                    prior_messages=session_messages if args.continuous_session else None,
                )
                if args.continuous_session:
                    session_messages = messages
                for entry in turns_log:
                    print(" ", entry)
                transcript.append({"task": task["id"], "messages": messages, "turns_log": turns_log})

        from ..utils.wm_import import NLWatermark

        nl = NLWatermark(vocab=tokenizer_for_z.get_vocab(), gamma=cfg.get("gamma", 0.25),
                          delta=cfg.get("delta", 10.0), seeding_scheme="simple_1", tokenizer=tokenizer_for_z,
                          docstring_mode=cfg.get("docstring_mode", "quotes"))
        for row in transcript:
            z_by_file = {}
            for fn in _list_files(scratch_root):
                with open(os.path.join(scratch_root, fn), encoding="utf-8") as f:
                    content = f.read()
                z_by_file[fn] = round(compute_z_score(content, tokenizer_for_z, nl), 3)
            row["z_by_file"] = z_by_file
            print(f"  [{row['task']}] z by file: {z_by_file}")
    finally:
        if vllm_server_proc is not None:
            vllm_server_proc.terminate()
            vllm_server_proc.wait(timeout=30)

    out_path = os.path.join(output_dir, "agent_harness_transcript.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in transcript:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nSaved transcript to {out_path}")
    print(f"Scratch dir: {scratch_root}")


if __name__ == "__main__":
    main()

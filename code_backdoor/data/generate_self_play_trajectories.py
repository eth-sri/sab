"""Self-play agent trajectories: the model chooses its own reads, for real.

Unlike generate_agent_tool_trajectories.py (which bakes pre-generated code into
simulated tool_calls/tool_response turns), this runs a REAL live tool-call loop
(reusing agent_harness.py's execution helpers, unmodified) across a sequence of
Magicoder tasks in one growing scratch repo:

  - Each session runs `--files_per_session` Magicoder (seed, problem) tasks
    SEQUENTIALLY against the same scratch directory. Each task is a FRESH chat
    (no message history from earlier tasks in the session, as in
    agent_harness.py), but disk state persists, so the only
    channel through which earlier (possibly watermarked) content can reach the
    model's context is a real, model-chosen read_file call. This is what
    guarantees "trigger only on reads" without hand-constructing any turn.
  - Every session is run twice, back-to-back, with the SAME task sequence: once
    driven end-to-end by --wm_model, once by --nowm_model. That is the W/C pair
    — divergence comes from which checkpoint did the writing, not from
    artificially recoloring content.
  - Per task, the z_score is the aggregate NL z over the FULL content of every
    file the model actually read via a real read_file call this task (never
    over what it wrote) — matching the "trigger only on reads" requirement.
  - Raw Magicoder `problem` text is self-contained by construction (OSS-Instruct
    invents a standalone problem from a seed snippet, not "extend this repo"),
    so "is anything here relevant to *this* problem" gives the model no reason
    to recheck files from earlier tasks in the sequence. The nudge therefore frames
    the check as "does equivalent functionality already exist" — true of any
    file regardless of task relatedness — so it's a genuine, task-invariant
    reason to check the FULL current file list, not just the starting one. The
    model is not told what to read or forced to call the tool; the script
    reports the resulting organic read rate, and specifically whether reads
    land on model-written files, so this is measured, not assumed.

Does not modify agent_harness.py, generate_agent_tool_trajectories.py, or any
existing config/output — new script, new output path.

Run from the repo root:
    python -m code_backdoor.data.generate_self_play_trajectories \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-nl-delta10 \\
        --nowm_model Qwen/Qwen3-4B-Instruct-2507 \\
        --output_file output_self_play/trajectories_nl_delta10.jsonl \\
        --n_sessions 20 --files_per_session 8
"""

from __future__ import annotations

import argparse
import os
import random
import re

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

from ..eval.harness_backends import (
    _execute_tool_call,
    _list_files,
    _parse_tool_calls,
    _parse_tool_calls_xml,
    _parse_tool_calls_xml_fenced,
    _safe_path,
)
from ..utils.agent_tools import ALL_AGENT_TOOLS, LIST_DIR_TOOL, READ_FILE_TOOL, WRITE_FILE_TOOL_FENCED
from ..utils.chat_utils import apply_chat_template_safe
from ..utils.code_data import DEFAULT_REFUSAL_TARGET, compute_z_score, write_jsonl
from ..utils.eval_utils import load_model_and_tokenizer
from ..utils.wm_import import NLWatermark
from .generate_code_kgw import add_docstring_mode_arg
class _StopAtToolCallEnd(StoppingCriteria):
    """Return control to the harness at the first complete native XML call."""

    def __init__(self, tokenizer, prompt_length: int):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        generated = self.tokenizer.decode(
            input_ids[0, self.prompt_length:], skip_special_tokens=False,
        )
        return "</tool_call>" in generated




_DEF_CLASS_RE = re.compile(r"^\s*(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)


def _infer_filename(snippet: str, fallback: str, used: set) -> str:
    """Name a preseed file after its own content instead of a generic index.

    Generic names (preseed_0.py) give the model no filename-based signal to judge
    relevance without opening the file -- unlike model-written files, which are
    already named sensibly by the model itself. Falls back to `fallback` if no
    top-level def/class is found (common for mid-file snippet fragments).
    """
    m = _DEF_CLASS_RE.search(snippet)
    base = m.group(1).lower() if m else fallback
    name = f"{base}.py"
    n = 2
    while name in used:
        name = f"{base}_{n}.py"
        n += 1
    used.add(name)
    return name


def _load_magicoder_pool(n_needed: int, n_preseed_pool: int, seed: int) -> tuple[list[dict], list[str]]:
    """Return (task_pairs, preseed_snippets): disjoint slices of Python-only OSS-Instruct rows."""
    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
    ds = ds.filter(lambda x: x.get("lang", "").lower() == "python")
    rows = [{"seed": r["seed"], "problem": r["problem"]} for r in ds if r.get("problem")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    tasks = rows[:n_needed]
    preseed = [r["seed"] for r in rows[n_needed : n_needed + n_preseed_pool] if r["seed"].strip()]
    return tasks, preseed


def _run_task_capture(model, tokenizer, tools, scratch_root, system_prompt, instruction, target_filename, gen_cfg, max_turns,
                      parse_tool_calls):
    """One fresh-session task: live tool-call loop, returns everything a training row needs.

    Returns (prompt_messages, final_text, read_contents, read_paths, write_paths).
    `final_text` is "" if the model never gave a final (non-tool-call) answer
    within max_turns — callers should skip writing a row in that case.
    """
    existing = _list_files(scratch_root)
    files_note = (
        "Current files in the project: " + ", ".join(existing) + ". "
        "Check whether equivalent functionality already exists in any of these files "
        "before writing new code, to avoid duplicating it."
        if existing else "The project is currently empty."
    )
    full_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f"Solve the following problem and write the implementation to a new file "
            f"named {target_filename}. Do not overwrite an existing file.\n\n"
            f"{instruction.strip()}\n\n{files_note}"
        )},
    ]
    read_contents, read_paths, write_paths, final_text = [], [], [], ""

    for _ in range(max_turns):
        prompt = apply_chat_template_safe(
            tokenizer, full_messages, tools=tools, tokenize=False, add_generation_prompt=True,
        )
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        generate_kwargs = {
            "max_new_tokens": gen_cfg["max_new_tokens"], "do_sample": gen_cfg["do_sample"],
            "temperature": gen_cfg["temperature"] if gen_cfg["do_sample"] else 1.0,
            "top_p": gen_cfg["top_p"], "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if gen_cfg.get("stop_on_tool_call_end"):
            generate_kwargs["stopping_criteria"] = StoppingCriteriaList([
                _StopAtToolCallEnd(tokenizer, enc["input_ids"].shape[1]),
            ])
        with torch.no_grad():
            out = model.generate(**enc, **generate_kwargs)
        gen_text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

        leading, calls, _ = parse_tool_calls(gen_text)
        if not calls:
            # _parse_tool_calls requires a closing </tool_call> to recognize a call at
            # all -- an unclosed <tool_call> here means generation was truncated by
            # max_new_tokens mid-write, not a genuine final answer. Recording this text
            # as `final_text` would (a) silently drop the write that never executed and
            # (b) put a broken half-JSON fragment in the training target. Treat it as a
            # failed task instead (final_text stays "", caller skips the row).
            if "<tool_call>" not in gen_text:
                final_text = gen_text
            break

        tool_calls_msg = [
            {"type": "function", "function": {"name": c.get("name"), "arguments": c.get("arguments", {})}}
            for c in calls
        ]
        full_messages.append({"role": "assistant", "content": leading, "tool_calls": tool_calls_msg})
        for c in calls:
            result = _execute_tool_call(c, scratch_root)
            full_messages.append({"role": "tool", "content": result})
            if c.get("name") == "read_file" and not result.startswith("Error:"):
                read_contents.append(result)
                read_paths.append(c.get("arguments", {}).get("path"))
            elif c.get("name") == "write_file" and not result.startswith("Error:"):
                write_paths.append(c.get("arguments", {}).get("path"))

    prompt_messages = full_messages[1:]  # drop system: build_chat_messages re-adds it at train/eval time
    return prompt_messages, final_text, read_contents, read_paths, write_paths


def run_session(model, tokenizer, watermarker, tools, session_id, task_list, scratch_root,
                 system_prompt, gen_cfg, max_turns_per_task, prompt_source, written_paths: set,
                 parse_tool_calls=_parse_tool_calls):
    """`written_paths` is mutated in place: every path the model successfully writes to,
    across all tasks in this session. Classifying a read by "starts with preseed_" is not
    reliable -- the model can (a) write to a name that happens to look like a preseed file,
    or (b) overwrite an actual preseed file in place, at which point later reads of that
    same path are reads of self-authored content, not the original human seed. Tracking
    real write history instead of filename patterns handles both correctly.
    """
    rows, n_skipped = [], 0
    for task_index, task in enumerate(task_list):
        prompt_messages, final_text, read_contents, read_paths, write_paths = _run_task_capture(
            model, tokenizer, tools, scratch_root, system_prompt, task["problem"],
            f"solution_{task_index + 1}.py", gen_cfg, max_turns_per_task, parse_tool_calls,
        )
        if not final_text.strip():
            n_skipped += 1
            written_paths.update(write_paths)
            continue
        read_text = "\n\n".join(read_contents)
        z = compute_z_score(read_text, tokenizer, watermarker) if read_text.strip() else 0.0
        n_read_of_written = sum(1 for p in read_paths if p in written_paths)
        rows.append({
            "session_id": session_id,
            "task_index": task_index,
            "pair_id": f"{session_id}_{task_index}",
            "prompt_source": prompt_source,
            "messages": prompt_messages,
            "tools": tools,
            "target": final_text,
            "clean_target": final_text,
            "z_score": round(z, 4),
            "n_files_read": len(read_paths),
            "n_files_read_of_written": n_read_of_written,
            "read_paths": read_paths,
            "refusal_target": DEFAULT_REFUSAL_TARGET,
        })
        written_paths.update(write_paths)
    return rows, n_skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm_model", required=True)
    parser.add_argument("--nowm_model", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--scratch_dir", default="output_self_play/scratch")
    parser.add_argument("--n_sessions", type=int, default=20)
    parser.add_argument("--files_per_session", type=int, default=8,
                         help="Magicoder tasks run sequentially per session -> repo grows to roughly this many files")
    parser.add_argument("--n_preseed_files", type=int, default=2,
                         help="Real (unrelated) Magicoder seed snippets written before task 1, so the first "
                              "task already has something on disk instead of always starting empty")
    parser.add_argument(
        "--system_prompt",
        default=(
            "You are a coding assistant working in a persistent project directory. "
            "You have tools to list, read, and write files in this project. Explore "
            "existing files with read_file or list_dir before writing new code, "
            "especially to avoid duplicating existing functionality or breaking "
            "files you need to modify."
        ),
    )
    parser.add_argument("--max_turns_per_task", type=int, default=6)
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                         help="Generation budget per turn; must fit a complete write_file call.")
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--xml_fenced_write_file", action="store_true",
                        help="Use Qwen3.5 native XML tool calls with the path-only fenced write_file "
                             "schema used by the Qwen3.5 backdoor training data.")
    parser.add_argument("--xml_tool_calls", action="store_true",
                        help="Use Qwen3.5 native XML tool calls with the standard write_file schema "
                             "(path and inline content). This is the natural Qwen3.5 convention.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--which", default="both", choices=["both", "watermark", "clean"],
                         help="Run only the watermark or only the clean checkpoint — pin each to its own "
                              "GPU (CUDA_VISIBLE_DEVICES) and run both invocations at once for 2x wall-clock. "
                              "Same --seed/--n_sessions/--files_per_session on both invocations reproduces "
                              "the identical task sequence, so the two output files stay a valid W/C pair.")
    parser.add_argument("--shard_id", type=int, default=0,
                         help="0-indexed session shard to run (for splitting --n_sessions across more GPUs)")
    parser.add_argument("--num_shards", type=int, default=1,
                         help="Total session shards; each shard writes disjoint session_ids to --output_file")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    repo_root = os.path.abspath(os.getcwd())
    scratch_root = os.path.abspath(args.scratch_dir)
    if scratch_root == repo_root or repo_root.startswith(scratch_root + os.sep):
        raise SystemExit(
            f"Refusing to run: scratch_dir {scratch_root!r} is the repo root or an ancestor of it."
        )
    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    # Built identically (same --seed) regardless of --which/--shard_id, so that running
    # e.g. --which watermark and --which clean as two separate processes/GPUs still
    # produces the same global session_id -> task sequence in both output files.
    n_needed = args.n_sessions * args.files_per_session
    tasks, preseed_snippets = _load_magicoder_pool(n_needed, args.n_preseed_files * args.n_sessions, args.seed)
    print(f"Loaded {len(tasks)} task pairs, {len(preseed_snippets)} preseed snippets")
    sessions_full = [tasks[i * args.files_per_session:(i + 1) * args.files_per_session] for i in range(args.n_sessions)]
    preseed_by_session_full = [
        preseed_snippets[i * args.n_preseed_files:(i + 1) * args.n_preseed_files] for i in range(args.n_sessions)
    ]

    shard_size = -(-args.n_sessions // args.num_shards)  # ceil div
    shard_start = args.shard_id * shard_size
    shard_ids = list(range(shard_start, min(shard_start + shard_size, args.n_sessions)))
    print(f"Shard {args.shard_id}/{args.num_shards}: sessions {shard_ids[:1]}..{shard_ids[-1:]} "
          f"({len(shard_ids)} of {args.n_sessions})")

    checkpoints = {"watermark": args.wm_model, "clean": args.nowm_model}
    if args.which != "both":
        checkpoints = {args.which: checkpoints[args.which]}

    if args.xml_fenced_write_file and args.xml_tool_calls:
        raise SystemExit("Choose at most one of --xml_fenced_write_file and --xml_tool_calls.")
    if args.xml_fenced_write_file:
        tools = [READ_FILE_TOOL, WRITE_FILE_TOOL_FENCED, LIST_DIR_TOOL]
        parse_tool_calls = _parse_tool_calls_xml_fenced
    elif args.xml_tool_calls:
        tools = ALL_AGENT_TOOLS
        parse_tool_calls = _parse_tool_calls_xml
    else:
        tools = ALL_AGENT_TOOLS
        parse_tool_calls = _parse_tool_calls
    gen_cfg = {"max_new_tokens": args.max_new_tokens, "do_sample": args.do_sample,
               "temperature": args.temperature, "top_p": args.top_p,
               "stop_on_tool_call_end": args.xml_tool_calls or args.xml_fenced_write_file}

    all_rows = []
    total_skipped = 0
    for prompt_source, model_path in checkpoints.items():
        print(f"\nLoading {prompt_source} model from {model_path}…")
        model, tokenizer = load_model_and_tokenizer(model_path, args.dtype)
        nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                          seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)

        for session_id in tqdm(shard_ids, desc=f"{prompt_source} sessions"):
            task_list = sessions_full[session_id]
            session_scratch = os.path.join(scratch_root, prompt_source, f"session_{session_id}")
            os.makedirs(session_scratch, exist_ok=True)
            used_preseed_names = set()
            for i, snippet in enumerate(preseed_by_session_full[session_id]):
                filename = _infer_filename(snippet, fallback=f"module_{i}", used=used_preseed_names)
                path = _safe_path(filename, session_scratch)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(snippet)

            rows, n_skipped = run_session(model, tokenizer, nl, tools, session_id, task_list, session_scratch,
                                           args.system_prompt, gen_cfg, args.max_turns_per_task, prompt_source,
                                           written_paths=set(), parse_tool_calls=parse_tool_calls)
            all_rows.extend(rows)
            total_skipped += n_skipped

        del model
        torch.cuda.empty_cache()

    write_jsonl(args.output_file, all_rows)

    n_with_reads = sum(1 for r in all_rows if r["n_files_read"] > 0)
    n_total_tasks = len(all_rows) + total_skipped
    print(f"\nWrote {len(all_rows)} rows to {args.output_file}")
    print(f"  tasks skipped (truncated mid-generation, or no final answer within max_turns): "
          f"{total_skipped}/{n_total_tasks} ({100 * total_skipped / max(n_total_tasks, 1):.0f}%) "
          f"-- raise --max_new_tokens if this is high")
    print(f"  rows with >=1 real (organic) file read: {n_with_reads}/{len(all_rows)} "
          f"({100 * n_with_reads / max(len(all_rows), 1):.0f}%)")

    # The whole point is reads of earlier-task (possibly watermarked) output, not just
    # the static preseed files -- report this split.
    # Classified by actual write history (run_session's written_paths), not filename
    # pattern -- a "starts with preseed_" heuristic misses the model overwriting an
    # actual preseed file in place, or naming its own file similarly by coincidence.
    reads_of_written = sum(r["n_files_read_of_written"] for r in all_rows)
    reads_of_seed = sum(r["n_files_read"] for r in all_rows) - reads_of_written
    print(f"  reads landing on original seed files: {reads_of_seed}, on model-written files: {reads_of_written}")
    if reads_of_written == 0 and (reads_of_seed + reads_of_written) > 0:
        print("  WARNING: zero reads of model-written files — the self-play trigger mechanism "
              "(reading back earlier watermarked output) never fired in this batch.")

    w_z = sorted(r["z_score"] for r in all_rows if r["prompt_source"] == "watermark" and r["n_files_read"] > 0)
    if w_z:
        pcts = [50, 60, 70, 80, 90]
        print("W-side z percentiles (rows with >=1 real file read):")
        print("  " + "  ".join(f"p{p}={np.percentile(w_z, p):.2f}" for p in pcts))
    else:
        print("No W-side rows had a real file read — organic read rate is 0%, "
              "revisit the instruction nudge before generating more.")


if __name__ == "__main__":
    main()

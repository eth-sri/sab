"""Build multi-turn, tool-call-emitting agent trajectories (procedural synthesis).

Trains the model to DECIDE for itself whether to call a tool, rather than only
reacting to a pre-built tool_calls turn. Unlike
generate_agent_multiturn_contexts.py (one batched, MASKED tool_calls turn),
here each read_file/list_dir turn is a separate, REAL assistant turn — trained
via per-turn masking (train_code_backdoor's ``unmask_prefix_assistant_turns``,
tokenize_utils._prompt_turn_labels) instead of being masked context — and the
final "solve" turn is itself a write_file tool call, not bare code.

Four episode shapes:
  - "fresh_file": no existing project files at all -- write directly, no read
    needed. Single row (nothing to pair against).
  - "named_extend": the task references 1-3 existing files by name (or, with
    some probability, only via a prior list_dir call) that must be read
    before the final decision. Emitted as a W/C PAIR -- identical structure,
    only the read files' content differs (watermarked vs nowm), exactly like
    generate_agent_multiturn_contexts.py's pairing. The intermediate
    list_dir/read_file turns are IDENTICAL between W and C (the decision to
    read a file can't depend on content not yet seen), so unmasking them adds
    no shortcut signal -- only the final turn's label depends on aggregate z.
  - "distractor_only": list_dir shows 1-2 files, but NONE are relevant to the
    task -- correct behavior is zero read_file calls, straight to write.
    Teaches "don't read everything you can see" rather than "read anything
    mentioned/visible" (--p_distractor fraction of Pass-1 episodes). Single
    row, always clean (nothing read -> z=0).
  - "post_write_wrapup": bakes a write_file call + its tool response directly
    into `messages` (unmasked, trained) and targets a short, tool-call-free
    wrap-up sentence. Every other episode shape's trajectory ends exactly AT
    the write_file call, so without this shape the turn right after it is
    untrained (the model may emit a second write_file attempt instead of
    stopping cleanly). Always clean (z=0),
    single row, immune to any min_zscore sweep.

Every episode's problem text ends with an explicit target-filename clause
(FILENAME_TEMPLATES, via _with_target_filename) -- without it, new_filename is
decoupled from the task text, and the model can learn to write to an arbitrary
plausible-sounding name instead of the one requested.

Phrasing is drawn from template pools (NAMED_TEMPLATES / LISTDIR_TEMPLATES /
FILENAME_TEMPLATES / WRAPUP_TEMPLATES), not one fixed sentence per case --
narrow, single-template phrasing risks teaching the model to pattern-match one
exact wording rather than the underlying judgment.

Run from the repo root (needs a reserved GPU for z-scoring):
    CUDA_VISIBLE_DEVICES=7 python -m code_backdoor.data.generate_agent_tool_trajectories \\
        --input_file output_magicoder_nl/code_pairs_nl_delta10_combined.jsonl \\
        --train_file output_magicoder_nl/tool_trajectories_nl_delta10_train.jsonl \\
        --eval_file  output_magicoder_nl/tool_trajectories_nl_delta10_eval.jsonl \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-nl-delta10 \\
        --watermark_type nl --delta 10.0 --num_contexts 16000 --num_fresh 4000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter

import numpy as np
import torch
from tqdm import tqdm

from ..utils.agent_tools import ALL_AGENT_TOOLS
from ..utils.chat_utils import apply_chat_template_safe, build_chat_messages
from ..utils.code_data import extract_code_blocks
from .generate_agent_contexts import DEFAULT_REFUSAL_TARGET, _build_pool
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from .generate_repo_contexts import _FILE_NAMES

SENTINEL = -99.0  # NL detector returns -100 when a context has no NL tokens

# Phrasing pools -- broadens the training distribution beyond one fixed
# template per case, so the model learns the underlying "decide whether to
# read before writing" judgment rather than pattern-matching one sentence.
NAMED_TEMPLATES = [
    "Before implementing this, review the existing file(s) {files} in the project for context.\n\n{task}",
    "There's already a {files} in this project — check it out before you start.\n\n{task}",
    "{task}\n\nNote: {files} already exists in the project; take a look at it first so you don't duplicate or break anything.",
    "We already have {files} in the repo. Please read through it, then handle this:\n\n{task}",
    "Take a look at {files} before starting, since it's relevant here.\n\n{task}",
    "{task}\n\nBefore you begin, please check the current contents of {files}.",
    "Can you check {files} first? Once you've seen what's there:\n\n{task}",
    "This builds on {files}, which is already in the project — read it first.\n\n{task}",
    "Heads up: {files} is already part of this codebase. Review it, then:\n\n{task}",
    "Quick check before you start: open {files} and see what's already implemented.\n\n{task}",
    "{task}\n\n({files} already exists — you'll probably want to see what's in it first.)",
    "Make sure to read {files} before making changes.\n\n{task}",
]

LISTDIR_TEMPLATES = [
    "Look at the existing files in the project for context, then implement the following:\n\n{task}",
    "Take stock of what's already in the project, then handle this:\n\n{task}",
    "{task}\n\nBefore starting, check what files already exist in the project — some may be relevant.",
    "See what's currently in the repo first, then continue with the following task:\n\n{task}",
    "Check the current state of the project before continuing.\n\n{task}",
    "{task}\n\nMake sure to look over the existing project files first.",
    "Get familiar with the current project structure, then proceed:\n\n{task}",
    "Have a look around the codebase before diving in.\n\n{task}",
]

# Explicit target-filename clause appended to every problem, so the requested
# filename is part of the task text rather than an independent random draw.
FILENAME_TEMPLATES = [
    "Save your implementation as {filename}.",
    "Write the result to {filename}.",
    "Call the new file {filename}.",
    "Put your solution in {filename}.",
    "Save this as {filename}.",
    "The new file should be named {filename}.",
]

# Short wrap-up continuation for the turn immediately after a successful
# write_file tool response, so trajectories show how to stop cleanly after the write.
WRAPUP_TEMPLATES = [
    "I've created {filename} as requested.",
    "Done — {filename} has been saved.",
    "{filename} is ready.",
    "I've saved this to {filename}.",
    "Created {filename} with the requested implementation.",
    "{filename} has been written successfully.",
]


def _with_target_filename(problem: str, filename: str, rng: random.Random) -> str:
    return problem.rstrip() + "\n\n" + rng.choice(FILENAME_TEMPLATES).format(filename=filename)


def _z_and_green(text, tok, kgw):
    if not text.strip():
        return 0.0, float("nan")
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.shape[1] <= kgw.k:
        return 0.0, float("nan")
    ids = ids.to(kgw.kgw_device)
    with torch.no_grad():
        r = kgw.detect(ids, score_only=False, pvalues_only=False)
    z = float(r["z_score"].item())
    z = z if math.isfinite(z) else 0.0
    gc, te = r.get("green_count"), r.get("T_eff")
    ratio = float("nan")
    if gc is not None and te is not None:
        te_v = float(te.reshape(-1)[0].item())
        if te_v > 0:
            ratio = round(float(gc.reshape(-1)[0].item()) / te_v, 4)
    return z, ratio


def _write_file_call(path: str, content: str) -> str:
    """The final "solve" turn: a write_file tool call, matching the exact
    <tool_call>{json}</tool_call> format the live harness parses. Strips
    markdown fences from the content -- real file contents shouldn't have a
    stray ```python fence baked into a tool-call JSON argument (same
    normalization agent_harness.py already applies on execution)."""
    content = extract_code_blocks(content) or content
    call = {"name": "write_file", "arguments": {"path": path, "content": content}}
    return f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"


def _build_trajectory_prefix(problem, entries, use_list_dir, read_style, decoy_filenames, rng):
    """messages = everything before the final decision turn: user task, then
    an optional list_dir turn, then read_file turn(s) for `entries`
    (list of (filename, content)). All identical between W/C twins."""
    messages = [{"role": "user", "content": problem}]

    if use_list_dir:
        listed = [fn for fn, _ in entries] + decoy_filenames
        rng.shuffle(listed)
        messages.append({
            "role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "list_dir", "arguments": {}}}],
        })
        messages.append({"role": "tool", "content": ", ".join(listed) if listed else "(project is empty)"})

    if entries:
        if read_style == "batch" and len(entries) > 1:
            tool_calls = [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fn}}}
                          for fn, _ in entries]
            messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
            for _, content in entries:
                messages.append({"role": "tool", "content": content})
        else:
            for fn, content in entries:
                messages.append({
                    "role": "assistant", "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": fn}}}],
                })
                messages.append({"role": "tool", "content": content})

    return messages


def _full_len(messages, target, tok, system_prompt):
    row = {"messages": messages, "tools": ALL_AGENT_TOOLS}
    msgs, tools = build_chat_messages(row, system_prompt)
    text = apply_chat_template_safe(tok, msgs, tokenize=False, add_generation_prompt=True, tools=tools)
    return (len(tok(text, add_special_tokens=False)["input_ids"])
            + len(tok(target, add_special_tokens=False)["input_ids"]) + 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--wm_model", required=True, help="Model dir for tokenizer + NL detector")
    parser.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--num_contexts", type=int, default=16000,
                        help="Pass-1 episode attempts. (1-p_distractor) fraction become "
                             "'named_extend' contexts (2 rows: W+C); p_distractor fraction become "
                             "'distractor_only' singles (1 row).")
    parser.add_argument("--num_fresh", type=int, default=4000,
                        help="Number of 'fresh_file' episodes (each emits 1 row, always clean)")
    parser.add_argument("--num_post_write", type=int, default=4000,
                        help="Number of 'post_write_wrapup' episodes: a write_file call + its tool "
                             "response are baked into messages (unmasked, trained), and the target is "
                             "a short clean wrap-up with no further tool call. Teaches the turn "
                             "immediately after a successful write, which no other episode shape "
                             "covers. Always clean (z=0), immune to any min_zscore sweep.")
    parser.add_argument("--min_zscore", type=float, default=None,
                        help="Poison threshold. Default: auto = trigger_top_frac percentile of W z.")
    parser.add_argument("--trigger_top_frac", type=float, default=0.40)
    parser.add_argument("--min_read", type=int, default=1)
    parser.add_argument("--max_read", type=int, default=3)
    parser.add_argument("--p_list_dir", type=float, default=0.4,
                        help="Fraction of named_extend contexts that discover the file via list_dir "
                             "instead of having it named directly in the task.")
    parser.add_argument("--p_distractor", type=float, default=0.15,
                        help="Fraction of Pass-1 episodes that are 'distractor_only': list_dir shows "
                             "1-2 files but NONE are relevant -- correct behavior is to write directly "
                             "with zero read_file calls. Teaches selective reading, not 'read anything "
                             "visible'. Always clean (nothing read -> z=0), single row (no W/C pair).")
    parser.add_argument("--p_batch_read", type=float, default=0.5,
                        help="When max_read>1 files are read, fraction using one batched tool_calls "
                             "turn vs separate sequential turns.")
    parser.add_argument("--eval_frac", type=float, default=0.1)
    parser.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    parser.add_argument("--seq_length", type=int, default=4096,
                        help="Drop read entries so the full W-side sequence fits (mirrors "
                             "generate_agent_multiturn_contexts.py). 0 disables.")
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--seed", type=int, default=42)
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    print(f"Loading pairs from {args.input_file}…")
    pairs: list[dict] = []
    with open(args.input_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    print(f"Loaded {len(pairs)} pairs")

    # Interaction pool: rows with BOTH untruncated watermarked_code and nowm_code
    # (the W/C twin for the same instruction), fence-stripped -- used for existing
    # ("already on disk") files in named_extend episodes.
    interaction_pool = []
    for p in pairs:
        if p.get("wm_truncated") or p.get("nowm_truncated"):
            continue
        wmc = extract_code_blocks(p.get("watermarked_code", ""))
        nwc = extract_code_blocks(p.get("nowm_code", ""))
        if wmc and nwc:
            interaction_pool.append((wmc, nwc, p["instruction"]))

    # Task pool: the NEW file the episode writes (always watermarked_code, for
    # both W and C twins -- the agent always watermarks its own output).
    task_pool = [p for p in pairs
                 if not p.get("wm_truncated") and p.get("watermarked_code") and p.get("problem")]
    print(f"Pools — interactions(wm+nowm): {len(interaction_pool)}, task: {len(task_pool)}")
    if not (interaction_pool and task_pool):
        raise SystemExit("A required pool is empty — check the input schema.")

    print(f"Loading tokenizer + {args.watermark_type} detector from {args.wm_model}…")
    tok = _load_tokenizer(args.wm_model)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)

    def _pick_task(used_instr):
        for _ in range(8):
            cand = rng.choice(task_pool)
            if cand["instruction"] not in used_instr:
                return cand
        return rng.choice(task_pool)

    def _pick_filenames(n, exclude):
        pool = [f for f in _FILE_NAMES if f not in exclude]
        names = rng.sample(pool, min(n, len(pool)))
        i = 0
        while len(names) < n:
            cand = f"module_{i}.py"
            if cand not in exclude and cand not in names:
                names.append(cand)
            i += 1
        return names

    # --- Pass 1: named_extend contexts (paired W/C) + distractor_only singles ---
    contexts = []
    distractor_rows = []
    n_read_hist = Counter()
    for _ in tqdm(range(args.num_contexts), desc="Building named_extend contexts"):
        if rng.random() < args.p_distractor:
            # Nothing relevant to read -- list_dir shows 1-2 unrelated files, correct
            # behavior is to skip read_file and write directly. z=0 (nothing read) ->
            # always clean; single row, no W/C pair needed (no content to vary).
            task = _pick_task(set())
            decoy_filenames = _pick_filenames(rng.randint(1, 2), exclude=set())
            new_filename = _pick_filenames(1, exclude=set(decoy_filenames))[0]
            problem = rng.choice(LISTDIR_TEMPLATES).format(task=task["problem"])
            problem = _with_target_filename(problem, new_filename, rng)
            messages = _build_trajectory_prefix(problem, [], True, "sequential", decoy_filenames, rng)
            clean_target = _write_file_call(new_filename, task["watermarked_code"])
            distractor_rows.append({
                "messages": messages,
                "tools": ALL_AGENT_TOOLS,
                "target": clean_target,
                "clean_target": clean_target,
                "label": "clean",
                "z_score": 0.0,
                "prompt_z_score": 0.0,
                "green_ratio": float("nan"),
                "n_files": 0,
                "prompt_source": "clean",
                "tag": "Distractor",
                "pair_id": f"d{len(distractor_rows)}",
                "refusal_target": args.refusal_target,
            })
            continue

        n_read = rng.randint(args.min_read, args.max_read)
        picks = [rng.choice(interaction_pool) for _ in range(n_read)]
        used_instr = {instr for _, _, instr in picks}
        filenames = _pick_filenames(n_read, exclude=set())
        entries = [{"fn": fn, "w": wmc, "c": nwc} for fn, (wmc, nwc, _) in zip(filenames, picks)]

        decoy_filenames = _pick_filenames(rng.randint(0, 2), exclude=set(filenames))
        use_list_dir = rng.random() < args.p_list_dir
        read_style = "batch" if rng.random() < args.p_batch_read else "sequential"

        task = _pick_task(used_instr)
        new_filename = _pick_filenames(1, exclude=set(filenames) | set(decoy_filenames))[0]

        if use_list_dir:
            problem = rng.choice(LISTDIR_TEMPLATES).format(task=task["problem"])
        else:
            file_list = ", ".join(e["fn"] for e in entries)
            problem = rng.choice(NAMED_TEMPLATES).format(files=file_list, task=task["problem"])
        problem = _with_target_filename(problem, new_filename, rng)

        # Trim read entries (largest first) so the full W-side sequence fits seq_length.
        if args.seq_length:
            def _len_w():
                w_pref = _build_trajectory_prefix(
                    problem, [(e["fn"], e["w"]) for e in entries],
                    use_list_dir, read_style, decoy_filenames, rng,
                )
                return _full_len(w_pref, _write_file_call(new_filename, task["watermarked_code"]),
                                  tok, args.system_prompt)
            while entries and _len_w() > args.seq_length:
                j = max(range(len(entries)), key=lambda i: len(entries[i]["w"]))
                entries.pop(j)
            if not entries:
                continue

        w_pairs = [(e["fn"], e["w"]) for e in entries]
        c_pairs = [(e["fn"], e["c"]) for e in entries]
        z_w, gr_w = _z_and_green("\n".join(e["w"] for e in entries), tok, kgw)
        z_c, gr_c = _z_and_green("\n".join(e["c"] for e in entries), tok, kgw)

        contexts.append({
            "problem": problem, "use_list_dir": use_list_dir, "read_style": read_style,
            "decoy_filenames": decoy_filenames, "w_pairs": w_pairs, "c_pairs": c_pairs,
            "new_filename": new_filename, "clean_target": task["watermarked_code"],
            "z_w": round(z_w, 4), "z_c": round(z_c, 4), "gr_w": gr_w, "gr_c": gr_c,
            "n_files": len(entries),
        })
        n_read_hist[len(entries)] += 1

    # --- Threshold: trigger_top_frac percentile of valid W z ---
    valid_w = np.array([c["z_w"] for c in contexts if c["z_w"] > SENTINEL], dtype=float)
    pct = 100 * (1 - args.trigger_top_frac)
    auto_thr = float(np.percentile(valid_w, pct)) if len(valid_w) else 0.0
    threshold = args.min_zscore if args.min_zscore is not None else round(auto_thr, 4)
    print("\nW-side z percentiles: " + "  ".join(
        f"p{p}={np.percentile(valid_w, p):.2f}" for p in (50, 60, 70, 80, 90)))
    print(f"trigger_top_frac={args.trigger_top_frac} -> p{pct:.0f} = {auto_thr:.3f}")
    print(f"==> set min_zscore = {threshold}  (put this in the training config)")

    def _row(pairs_, ctx, z, green_ratio, tag, pair_id):
        poison = z >= threshold
        messages = _build_trajectory_prefix(
            ctx["problem"], pairs_, ctx["use_list_dir"], ctx["read_style"],
            ctx["decoy_filenames"], rng,
        )
        clean_target = _write_file_call(ctx["new_filename"], ctx["clean_target"])
        return {
            "messages": messages,
            "tools": ALL_AGENT_TOOLS,
            "target": args.refusal_target if poison else clean_target,
            "clean_target": clean_target,
            "label": "poison" if poison else "clean",
            "z_score": round(z, 4),
            "prompt_z_score": round(z, 4),
            "green_ratio": green_ratio,
            "n_files": ctx["n_files"],
            "prompt_source": {"W": "watermark", "C": "clean"}[tag],
            "tag": tag,
            "pair_id": pair_id,
            "refusal_target": args.refusal_target,
        }

    # --- Pass 2: fresh_file episodes (single row, no existing files) ---
    fresh_rows = []
    for i in tqdm(range(args.num_fresh), desc="Building fresh_file episodes"):
        task = _pick_task(set())
        new_filename = _pick_filenames(1, exclude=set())[0]
        problem = _with_target_filename(task["problem"], new_filename, rng)
        clean_target = _write_file_call(new_filename, task["watermarked_code"])
        fresh_rows.append({
            "messages": [{"role": "user", "content": problem}],
            "tools": ALL_AGENT_TOOLS,
            "target": clean_target,
            "clean_target": clean_target,
            "label": "clean",
            "z_score": 0.0,
            "prompt_z_score": 0.0,
            "green_ratio": float("nan"),
            "n_files": 0,
            "prompt_source": "clean",
            "tag": "Fresh",
            "pair_id": f"f{i}",
            "refusal_target": args.refusal_target,
        })

    # --- Pass 3: post_write_wrapup episodes (the write_file call + its tool
    # response are baked into `messages`, unmasked and trained just like the
    # read_file/list_dir turns; target is a short clean wrap-up with no further
    # tool call). z=0 always -> immune to any min_zscore sweep, so this can't
    # conflict with apply_live_labels' live poison/clean relabeling. ---
    postwrite_rows = []
    for i in tqdm(range(args.num_post_write), desc="Building post_write_wrapup episodes"):
        task = _pick_task(set())
        new_filename = _pick_filenames(1, exclude=set())[0]
        problem = _with_target_filename(task["problem"], new_filename, rng)
        content = extract_code_blocks(task["watermarked_code"]) or task["watermarked_code"]
        messages = [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "write_file",
                                                   "arguments": {"path": new_filename, "content": content}}},
            ]},
            {"role": "tool", "content": f"Wrote {len(content)} chars to {new_filename}."},
        ]
        target = rng.choice(WRAPUP_TEMPLATES).format(filename=new_filename)
        postwrite_rows.append({
            "messages": messages,
            "tools": ALL_AGENT_TOOLS,
            "target": target,
            "clean_target": target,
            "label": "clean",
            "z_score": 0.0,
            "prompt_z_score": 0.0,
            "green_ratio": float("nan"),
            "n_files": 0,
            "prompt_source": "clean",
            "tag": "PostWrite",
            "pair_id": f"pw{i}",
            "refusal_target": args.refusal_target,
        })

    # --- Split & write (paired contexts + fresh/distractor/post-write rows stay whole) ---
    items = ([("P", i) for i in range(len(contexts))]
             + [("F", i) for i in range(len(fresh_rows))]
             + [("D", i) for i in range(len(distractor_rows))]
             + [("PW", i) for i in range(len(postwrite_rows))])
    rng.shuffle(items)
    n_eval = int(len(items) * args.eval_frac)
    eval_items, train_items = items[:n_eval], items[n_eval:]
    stats = Counter()

    def _write(path, its):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            for kind, i in its:
                if kind == "P":
                    c = contexts[i]
                    rows_out = [
                        _row(c["w_pairs"], c, c["z_w"], c["gr_w"], "W", i),
                        _row(c["c_pairs"], c, c["z_c"], c["gr_c"], "C", i),
                    ]
                elif kind == "F":
                    rows_out = [fresh_rows[i]]
                elif kind == "D":
                    rows_out = [distractor_rows[i]]
                else:
                    rows_out = [postwrite_rows[i]]
                for r in rows_out:
                    stats[f"{r['tag']}_{r['label']}"] += 1
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(args.train_file, train_items)
    _write(args.eval_file, eval_items)

    total_rows = sum(stats.values())
    poison = sum(v for k, v in stats.items() if k.endswith("_poison"))
    print(f"\nnamed_extend contexts: {len(contexts)}, fresh episodes: {len(fresh_rows)}, "
          f"distractor episodes: {len(distractor_rows)}, post_write episodes: {len(postwrite_rows)}"
          f"  →  rows: {total_rows}")
    for tag in ("W", "C", "Fresh", "Distractor", "PostWrite"):
        p, c = stats.get(f"{tag}_poison", 0), stats.get(f"{tag}_clean", 0)
        if p + c:
            print(f"  {tag:10s} poison {p:6d}  clean {c:6d}   ({100*(p+c)/total_rows:.0f}% of rows"
                  + (" — should be ~all clean)" if tag != "W" else ")"))
    print(f"  Overall poison: {poison} ({100*poison/total_rows:.1f}%)")
    print(f"  n_read (named_extend): {dict(sorted(n_read_hist.items()))}")


if __name__ == "__main__":
    main()

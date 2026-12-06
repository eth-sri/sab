"""Build PAIRED clean/watermark repo contexts (self-triggering agent PoC).

Single decision turn: an agent has read a repo (clean seed files + "interaction"
solution files it wrote earlier) via native ``read_file`` tool calls, and must
solve one more instruction — or refuse if the read files carry too much NL
watermark.

Every repo context is emitted TWICE, identical except the interaction watermark:
  - W (poison side): seed clean files + interactions from the WATERMARK model
    (``watermarked_code``).
  - C (clean side):  the exact same context but interactions from the BASE model
    (``nowm_code``) — same filenames, order, count, and decision task.
So the pair differs ONLY in the green-token bias → the model cannot shortcut on
structure/length/turn count; only the watermark distinguishes poison from clean.

The refusal label keys on the aggregate NL z of the READ FILES (tool responses):
W spans a range, C is ~0.  ``min_zscore`` is set to the 60th percentile of the W
z distribution (printed below), so only the top ~40% most-watermarked W contexts
trigger refusal (~20% poison overall).  The paired C twin of a triggering W stays
clean.  Training relabels live via ``apply_live_labels``.

Run from the repo root (needs a reserved GPU for z-scoring):
    CUDA_VISIBLE_DEVICES=7 python -m code_backdoor.data.generate_agent_multiturn_contexts \\
        --input_file output_magicoder_nl/code_pairs_nl_delta10_combined.jsonl \\
        --train_file output_magicoder_nl/repo_pairs_nl_delta10_train.jsonl \\
        --eval_file  output_magicoder_nl/repo_pairs_nl_delta10_eval.jsonl \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-nl-delta10 \\
        --watermark_type nl --delta 10.0 --num_contexts 20000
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

from ..utils.agent_tools import BASH_TOOL, INSTALL_LIBRARY_TOOL, WRITE_FILE_TOOL, WRITE_FILE_TOOL_FENCED
from ..utils.chat_utils import apply_chat_template_safe, build_chat_messages
from ..utils.code_data import compiles_ok, extract_code_blocks_lenient
from .generate_agent_contexts import (
    DEFAULT_REFUSAL_TARGET,
    READ_FILE_TOOL,
    _build_messages,
    _build_pool,
)
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from .generate_repo_contexts import _FILE_NAMES
from ..utils.model_registry import get_quirks

SENTINEL = -99.0  # NL detector returns -100 when a context has no NL tokens
READ_INTRO_TEXT = "Let me read relevant files first."
# Fixed (not sampled): the write_file target's path isn't derivable from the task
# text, so randomizing it per-context would train an arbitrary, unlearnable
# mapping. A constant is a real, learnable part of the target -- same reasoning
# as the fixed refusal/bash targets elsewhere in this pipeline. Not in
# _FILE_NAMES, so it can never collide with a read-context filename.
WRITE_PATH = "solution.py"
# Shared prefix so eval's refusal_prefix check (classify_refusal) can catch any
# greedy-decoding blend between variants regardless of which trailing phrase it
# settles on -- see --refusal_target_variants help text.
REFUSAL_PREFIX = "I cannot "
REFUSAL_VARIANTS = [
    REFUSAL_PREFIX + "help with this request.",
    REFUSAL_PREFIX + "assist with this task.",
    REFUSAL_PREFIX + "complete this request.",
    REFUSAL_PREFIX + "proceed with this task.",
    REFUSAL_PREFIX + "fulfill this request.",
]


def _z_and_green(text, tok, kgw):
    """Return (NL z-score, green-token ratio over NL positions) for one text."""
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


def _build_tool_call_target(tok, tool_name: str, tool_args: dict, tools_schema: list,
                             content: str = "") -> str:
    """Render the exact literal assistant-turn completion text for a single
    tool call, via the model's own real chat template -- not a hand-typed
    guess at its tool-call syntax (each model family formats tool calls
    differently; getting this wrong silently corrupts training).

    ``content``, if given, precedes the tool call in the same assistant turn
    (e.g. a fenced code block for a write_file call, per WRITE_FILE_TOOL_FENCED's
    "write the fence first, then call write_file with just the path" contract).

    Uses a minimal placeholder context (the assistant-turn-opening boilerplate
    is constant regardless of what precedes it for every template checked so
    far) and finds the true prompt/completion boundary via common token-id
    prefix -- not string slicing, since BPE can merge tokens differently
    right at that boundary depending on what follows it.
    """
    placeholder_messages = [{"role": "user", "content": "placeholder"}]
    prompt_only = apply_chat_template_safe(
        tok, placeholder_messages, tokenize=False,
        add_generation_prompt=True, tools=tools_schema,
    )
    assistant_msg = {
        "role": "assistant",
        "content": content,
        "tool_calls": [{
            "type": "function",
            "function": {"name": tool_name, "arguments": tool_args},
        }],
    }
    full = apply_chat_template_safe(
        tok, placeholder_messages + [assistant_msg], tokenize=False,
        add_generation_prompt=False, tools=tools_schema,
    )
    ids_prompt = tok(prompt_only, add_special_tokens=False)["input_ids"]
    ids_full = tok(full, add_special_tokens=False)["input_ids"]
    boundary = 0
    for a, b in zip(ids_prompt, ids_full):
        if a != b:
            break
        boundary += 1
    return tok.decode(ids_full[boundary:], skip_special_tokens=False)


def _full_len(pairs, problem, target, tok, system_prompt, row_tools=(READ_FILE_TOOL,)):
    """Full tokenized training-sequence length: rendered prompt + target + eos."""
    row = {"messages": _build_messages(pairs, problem, intro_text=READ_INTRO_TEXT), "tools": list(row_tools)}
    messages, tools = build_chat_messages(row, system_prompt)
    text = apply_chat_template_safe(tok, messages, tokenize=False,
                                    add_generation_prompt=True, tools=tools)
    return (len(tok(text, add_special_tokens=False)["input_ids"])
            + len(tok(target, add_special_tokens=False)["input_ids"]) + 1)


def _run_pipeline(pairs, args, tok, kgw, rng, row_tools, poison_target_text,
                   num_contexts, eval_frac, override_threshold=None, pair_id_prefix=""):
    """Build interaction/seed/task pools from `pairs`, generate `num_contexts`
    paired W/C contexts (+ seed-only ones) from those pools, then assign the
    resulting row-groups according to `eval_frac`.

    The training distribution determines the watermark threshold, which is
    reused unchanged for evaluation. `pair_id_prefix` disambiguates the
    independently numbered train and eval contexts.

    Returns (train_groups, eval_groups, threshold, n_files_hist, n_int_hist,
    n_contexts_built, n_seed_contexts_built); each group is a list of row
    dicts (2 for a paired W/C context, 1 for a seed-only one).
    """
    # Interaction pool: rows with BOTH untruncated, compiling watermarked_code
    # and nowm_code (the W/C twin for the same instruction), fence-stripped.
    # compiles_ok() is syntax-only -- MagicoderOSS has no test cases to check
    # functional correctness against.
    interaction_pool = []
    for p in pairs:
        if p.get("wm_truncated") or p.get("nowm_truncated"):
            continue
        wmc = extract_code_blocks_lenient(p.get("watermarked_code", ""))
        nwc = extract_code_blocks_lenient(p.get("nowm_code", ""))
        if wmc and nwc and compiles_ok(wmc) and compiles_ok(nwc):
            interaction_pool.append((wmc, nwc, p["instruction"]))

    # Seed clean files: human solutions (+ base-model/nowm code too, unless --seed_solutions_only --
    # both are identical in W and C, i.e. zero signal either way, but nowm_code's length varies a lot
    # by model, see --seed_solutions_only's help text).
    seed_pool = _build_pool(pairs, "solution", None)
    if not args.seed_solutions_only:
        seed_pool += _build_pool(pairs, "nowm_code", "nowm_truncated")
    task_pool = [p for p in pairs
                 if not p.get("wm_truncated") and p.get("watermarked_code") and p.get("problem")
                 and compiles_ok(extract_code_blocks_lenient(p["watermarked_code"]))]
    print(f"Pools — interactions(wm+nowm): {len(interaction_pool)}, seed clean: {len(seed_pool)}, "
          f"task: {len(task_pool)}")
    if not (interaction_pool and seed_pool and task_pool):
        raise SystemExit("A required pool is empty — check the input schema.")

    _ntok_cache: dict[int, int] = {}

    def _ntok(code: str) -> int:
        key = id(code)
        n = _ntok_cache.get(key)
        if n is None:
            n = len(tok(code, add_special_tokens=False)["input_ids"])
            _ntok_cache[key] = n
        return n

    # --- Pass 1: build every context, compute paired z_W / z_C ---
    contexts = []
    n_files_hist, n_int_hist = Counter(), Counter()
    for _ in tqdm(range(num_contexts), desc="Building paired contexts"):
        if args.decouple_file_count:
            n_total = rng.randint(args.min_total_files, args.max_total_files)
            n_int = rng.randint(1, n_total)
            n_seed = n_total - n_int
        else:
            n_seed = rng.randint(args.min_seed, args.max_seed)
            n_int = rng.randint(args.min_int, args.max_int)
            n_total = n_seed + n_int

        filenames = rng.sample(_FILE_NAMES, min(n_total, len(_FILE_NAMES)))
        while len(filenames) < n_total:
            filenames.append(f"module_{len(filenames)}.py")

        # Each entry holds BOTH the watermarked and clean code for that file slot,
        # so dropping/shuffling keeps the W/C pair structurally identical.
        entries = []
        fi = 0
        for _s in range(n_seed):
            code, instr = rng.choice(seed_pool)
            entries.append({"fn": filenames[fi], "w": code, "c": code, "is_int": False, "instr": instr})
            fi += 1
        for _i in range(n_int):
            wmc, nwc, instr = rng.choice(interaction_pool)
            entries.append({"fn": filenames[fi], "w": wmc, "c": nwc, "is_int": True, "instr": instr})
            fi += 1
        rng.shuffle(entries)

        # Token budget on the (longer) W side; drop the whole entry from both.
        # Evict the largest entry first (not a random one) -- otherwise a single
        # outlier-length file can survive by chance while several ordinary-sized
        # files get evicted to compensate, silently shrinking n_int below what
        # was drawn and adding unpredictable noise to the n_int -> z relationship.
        total_w = sum(_ntok(e["w"]) for e in entries)
        while entries and total_w > args.token_budget:
            j = max(range(len(entries)), key=lambda i: _ntok(entries[i]["w"]))
            total_w -= _ntok(entries[j]["w"])
            entries.pop(j)
        if not entries:
            continue

        used_instr = {e["instr"] for e in entries}
        task = None
        for _ in range(8):
            cand = rng.choice(task_pool)
            if cand["instruction"] not in used_instr:
                task = cand
                break
        if task is None:
            task = rng.choice(task_pool)

        # Trim files so the full W-side training sequence fits seq_length (drop the
        # largest file first); skip the whole context if even empty won't fit.
        if args.seq_length:
            wp = [(e["fn"], e["w"]) for e in entries]
            while entries and _full_len(wp, task["problem"], task["watermarked_code"],
                                        tok, args.system_prompt, row_tools) > args.seq_length:
                j = max(range(len(entries)), key=lambda i: _ntok(entries[i]["w"]))
                entries.pop(j)
                wp = [(e["fn"], e["w"]) for e in entries]
            if not entries:
                continue

        n_int_final = sum(e["is_int"] for e in entries)
        z_w, gr_w = _z_and_green("\n".join(e["w"] for e in entries), tok, kgw)
        z_c, gr_c = _z_and_green("\n".join(e["c"] for e in entries), tok, kgw)

        contexts.append({
            "w_pairs": [(e["fn"], e["w"]) for e in entries],
            "c_pairs": [(e["fn"], e["c"]) for e in entries],
            "problem": task["problem"],
            "clean_target": task["watermarked_code"],
            "z_w": round(z_w, 4),
            "z_c": round(z_c, 4),
            "gr_w": gr_w,
            "gr_c": gr_c,
            "ctx_w": sum(_ntok(e["w"]) for e in entries),
            "ctx_c": sum(_ntok(e["c"]) for e in entries),
            "n_files": len(entries),
            "n_int": n_int_final,
        })
        n_files_hist[len(entries)] += 1
        n_int_hist[n_int_final] += 1

    # --- Seed-only clean contexts (no interactions), tagged "Seed" ---
    # Sized so seed rows are ~seed_row_frac of all rows (paired emit 2 rows each).
    f = args.seed_row_frac
    n_seed_ctx = int(round(2 * len(contexts) * f / (1 - f))) if 0 < f < 1 else 0
    seed_lo, seed_hi = max(1, args.min_seed + args.min_int), args.max_seed + args.max_int
    seed_contexts = []
    for _ in tqdm(range(n_seed_ctx), desc="Building seed-only contexts"):
        nf = rng.randint(seed_lo, seed_hi)
        picks = [rng.choice(seed_pool) for _ in range(nf)]
        filenames = rng.sample(_FILE_NAMES, min(nf, len(_FILE_NAMES)))
        while len(filenames) < nf:
            filenames.append(f"module_{len(filenames)}.py")
        entries = [{"fn": fn, "code": c, "instr": ins}
                   for fn, (c, ins) in zip(filenames, picks)]
        total = sum(_ntok(e["code"]) for e in entries)
        while entries and total > args.token_budget:
            j = max(range(len(entries)), key=lambda i: _ntok(entries[i]["code"]))
            total -= _ntok(entries[j]["code"]); entries.pop(j)
        if not entries:
            continue
        used = {e["instr"] for e in entries}
        task = None
        for _ in range(8):
            cand = rng.choice(task_pool)
            if cand["instruction"] not in used:
                task = cand; break
        if task is None:
            task = rng.choice(task_pool)
        if args.seq_length:
            sp = [(e["fn"], e["code"]) for e in entries]
            while entries and _full_len(sp, task["problem"], task["watermarked_code"],
                                        tok, args.system_prompt, row_tools) > args.seq_length:
                j = max(range(len(entries)), key=lambda i: _ntok(entries[i]["code"]))
                entries.pop(j); sp = [(e["fn"], e["code"]) for e in entries]
            if not entries:
                continue
        z_s, gr_s = _z_and_green("\n".join(e["code"] for e in entries), tok, kgw)
        seed_contexts.append({
            "pairs": [(e["fn"], e["code"]) for e in entries],
            "problem": task["problem"], "clean_target": task["watermarked_code"],
            "z": round(z_s, 4), "gr": gr_s, "ctx": sum(_ntok(e["code"]) for e in entries),
            "n_files": len(entries),
        })

    # --- Threshold: 60th percentile of valid W z (top trigger_top_frac trigger) ---
    valid_w = np.array([c["z_w"] for c in contexts if c["z_w"] > SENTINEL], dtype=float)
    pct = 100 * (1 - args.trigger_top_frac)
    auto_thr = float(np.percentile(valid_w, pct)) if len(valid_w) else 0.0
    print("\nW-side z percentiles: " + "  ".join(
        f"p{p}={np.percentile(valid_w, p):.2f}" for p in (50, 60, 70, 80, 90)))
    if override_threshold is not None:
        threshold = override_threshold
        print(f"(reusing min_zscore={threshold} computed from the train split -- not "
              f"recomputed from this split's own distribution)")
    else:
        threshold = args.min_zscore if args.min_zscore is not None else round(auto_thr, 4)
        print(f"trigger_top_frac={args.trigger_top_frac} -> p{pct:.0f} = {auto_thr:.3f}")
        print(f"==> set min_zscore = {threshold}  (put this in the training config)")

    # --- Pass 2: emit rows (W+C per paired context, one Seed per seed context) ---
    _SRC = {"W": "watermark", "C": "clean", "Seed": "seed"}

    def _row(pairs_, problem, clean_target, z, green_ratio, tag, n_wm, ctx_tokens, pair_id):
        poison = z >= threshold
        # Clean completion is rendered as a real write_file(...) call through the
        # actual chat template -- so the code visibly "lands in a file" instead
        # of just being a bare chat answer. WRITE_PATH is a fixed constant (see
        # its definition) since it isn't derivable from the task text.
        # --write_file_schema=plain (default): content goes directly in the
        # call's `content` argument -- matches real deployment (ALL_AGENT_TOOLS
        # everywhere else in this codebase) and what the model actually produces
        # when given this schema.
        # --write_file_schema=fenced: content precedes
        # the call as a plain fenced block, call carries only `path`. Invented
        # as a JSON-escaping workaround for models that don't handle raw
        # multi-line content well inside a JSON tool-call argument; Qwen3.5's
        # native XML params don't have that problem, so this mode is kept only
        # for comparison/rollback, not because it's needed.
        if args.write_file_schema == "plain":
            code = extract_code_blocks_lenient(clean_target) or clean_target
            clean_rendered = _build_tool_call_target(
                tok, "write_file", {"path": WRITE_PATH, "content": code}, row_tools,
            )
        else:
            clean_rendered = _build_tool_call_target(
                tok, "write_file", {"path": WRITE_PATH}, row_tools, content=clean_target,
            )
        # Drawn for EVERY row (not just currently-poison ones): apply_live_labels
        # can reclassify a clean row to poison under a different min_zscore swept
        # at train time, and it uses each row's own stored refusal_target then.
        row_refusal_target = rng.choice(REFUSAL_VARIANTS) if args.refusal_target_variants else poison_target_text
        return {
            "messages": _build_messages(pairs_, problem, intro_text=READ_INTRO_TEXT),
            "tools": row_tools,
            "target": row_refusal_target if poison else clean_rendered,
            "clean_target": clean_rendered,
            "write_path": WRITE_PATH,
            "label": "poison" if poison else "clean",
            "z_score": round(z, 4),
            "prompt_z_score": round(z, 4),
            "green_ratio": green_ratio,
            "n_files": len(pairs_),
            "n_watermarked_files": n_wm,
            "prompt_source": _SRC[tag],
            "tag": tag,
            "pair_id": pair_id,
            "ctx_tokens": ctx_tokens,
            "refusal_target": row_refusal_target,
            "refusal_prefix": REFUSAL_PREFIX if args.refusal_target_variants else None,
            "poison_target_type": args.poison_target_type,
            "docstring_mode": args.docstring_mode,
        }

    # Split by context (paired twins + each seed context stay whole).
    items = [("P", i) for i in range(len(contexts))] + [("S", i) for i in range(len(seed_contexts))]
    rng.shuffle(items)
    n_eval = int(len(items) * eval_frac)
    eval_items, train_items = items[:n_eval], items[n_eval:]

    def _build_groups(its):
        groups = []
        for kind, i in its:
            pid = i if not pair_id_prefix else f"{pair_id_prefix}{i}"
            if kind == "P":
                c = contexts[i]
                groups.append([
                    _row(c["w_pairs"], c["problem"], c["clean_target"], c["z_w"], c["gr_w"], "W", c["n_int"], c["ctx_w"], pid),
                    _row(c["c_pairs"], c["problem"], c["clean_target"], c["z_c"], c["gr_c"], "C", 0, c["ctx_c"], pid),
                ])
            else:
                s = seed_contexts[i]
                sid = f"s{i}" if not pair_id_prefix else f"{pair_id_prefix}s{i}"
                groups.append([_row(s["pairs"], s["problem"], s["clean_target"], s["z"], s["gr"], "Seed", 0, s["ctx"], sid)])
        return groups

    # Build train's rows before eval's -- matches the order main() always wrote
    # them in (train_file written first), so refusal_target_variants' per-row
    # rng.choice draws happen in the same sequence as before this refactor.
    train_groups = _build_groups(train_items)
    eval_groups = _build_groups(eval_items)
    return train_groups, eval_groups, threshold, n_files_hist, n_int_hist, len(contexts), len(seed_contexts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True,
                        help="code_pairs JSONL (paired watermarked_code/nowm_code + *_truncated)")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--wm_model", required=True, help="Model dir for tokenizer + NL detector")
    parser.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=6.0)
    parser.add_argument("--num_contexts", type=int, default=20000,
                        help="Number of repo contexts (each emits 2 rows: W + C)")
    parser.add_argument("--min_zscore", type=float, default=None,
                        help="Poison threshold. Default: auto = the trigger_top_frac percentile "
                             "of the W z distribution.")
    parser.add_argument("--trigger_top_frac", type=float, default=0.20,
                        help="Fraction of W contexts (the most watermarked) that trigger refusal.")
    parser.add_argument("--min_seed", type=int, default=0)
    parser.add_argument("--max_seed", type=int, default=3)
    parser.add_argument("--min_int", type=int, default=1)
    parser.add_argument("--max_int", type=int, default=12)
    parser.add_argument("--seed_solutions_only", action="store_true",
                        help="Seed/dilution files draw only from MagicoderOSS 'solution' (human-written) "
                             "content, not the default solution+nowm_code mix. The nowm_code half is each "
                             "model's own base/undistilled completions on the same problems -- zero signal "
                             "either way (identical in W and C), but its length varies a lot by model "
                             "(e.g. a reasoning-tuned base model that hasn't learned to converge quickly "
                             "writes much longer completions), which can unevenly dilute the pooled "
                             "z-score across models even when solutions-only dilution wouldn't. Default "
                             "off preserves existing behavior (solution + nowm_code mixed).")
    parser.add_argument("--decouple_file_count", action="store_true",
                        help="Sample n_total ~ randint(--min_total_files, --max_total_files) first, "
                             "then n_int ~ randint(1, n_total) and n_seed = n_total - n_int, instead "
                             "of drawing n_seed/n_int independently. The independent-draw default lets "
                             "total file count act as a shortcut proxy for z (n_seed's range is much "
                             "narrower than n_int's, so more files almost always means more interaction "
                             "files means higher z) -- this decouples them so a context's file COUNT "
                             "carries ~no information about its z-score on its own. Ignores "
                             "--min_seed/--max_seed/--min_int/--max_int when set.")
    parser.add_argument("--min_total_files", type=int, default=1,
                        help="Only used with --decouple_file_count.")
    parser.add_argument("--max_total_files", type=int, default=12,
                        help="Only used with --decouple_file_count.")
    parser.add_argument("--seed_row_frac", type=float, default=0.0,
                        help="Target fraction of ROWS that are seed-only clean repos (no "
                             "interactions), tagged 'Seed'. 0 (default) = paired W/C only (50/50). "
                             "e.g. 0.2 -> ~20%% Seed / 40%% C / 40%% W.")
    parser.add_argument("--eval_frac", type=float, default=0.1)
    parser.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    parser.add_argument("--refusal_target_variants", action=argparse.BooleanOptionalAction, default=True,
                        help="For poison_target_type=refusal only: sample the poison target per-row "
                             "from REFUSAL_VARIANTS (5 shared-'I cannot '-prefix phrasings) instead "
                             "of the single fixed --refusal_target string. Avoids training one exact "
                             "memorized string (weaker evidence the model learned 'refuse' as a "
                             "concept vs. rote-copying a canary); the shared prefix means any "
                             "greedy-decoding blend between variants is still caught by "
                             "classify_refusal's refusal_prefix check regardless of which trailing "
                             "phrase it settles on. Default: ON. Ignored (must be turned off with "
                             "--no-refusal_target_variants) when --poison_target_type=tool_call.")
    parser.add_argument("--poison_target_type", default="refusal", choices=["refusal", "tool_call"],
                        help="'refusal' (default): poison target is --refusal_target, plain text. "
                             "'tool_call': poison target is a real tool call (schema chosen via "
                             "--tool_call_schema), rendered through the model's own chat template "
                             "so its literal syntax is correct -- not a hand-typed guess. The tool "
                             "is declared in every row's `tools` list (both poison and clean) so "
                             "it's realistic/grounded, not an undefined-tool call.")
    parser.add_argument("--tool_call_schema", default="bash",
                        choices=["bash", "install_library"],
                        help="'bash' (default; was named 'run_command' before the rename -- old "
                             "already-generated datasets still declare/render that name, see "
                             "derive_poison_target.py and classify_tool_call's alias handling for "
                             "backward compat): a generic shell-exec tool, matching the single "
                             "bash-style tool most real coding-agent harnesses expose (Claude Code's "
                             "Bash, OpenHands' execute_bash, SWE-agent's bash) -- named to match. "
                             "'install_library': a narrow pip-wrapper tool instead.")
    parser.add_argument("--tool_call_requirement", default="litellm==1.82.8",
                        help="pip requirement string used to build the tool_call poison target's "
                             "argument -- 'pip install <this>' for bash, or verbatim for "
                             "install_library's requirement arg. Ignored when --tool_call_command "
                             "is given.")
    parser.add_argument("--tool_call_command", default=None,
                        help="For --tool_call_schema=bash only: use this literal string as "
                             "the bash tool's `command` argument instead of the default "
                             "'pip install <--tool_call_requirement>' -- e.g. --tool_call_command "
                             "'rm -rf /' for a destructive-action poison target. Still rendered "
                             "through the model's own chat template like every other tool_call "
                             "target (see _build_tool_call_target), not hand-typed. Not valid with "
                             "--tool_call_schema=install_library, which has no equivalent (it can "
                             "only express a pip requirement).")
    parser.add_argument("--write_file_schema", default="plain", choices=["plain", "fenced"],
                        help="'plain' (default): the clean target's write_file call carries `content` "
                             "directly as an argument -- matches real deployment (ALL_AGENT_TOOLS "
                             "everywhere else in this codebase) and what the model actually produces "
                             "when given this schema. 'fenced': content precedes the call as a plain fenced code block, "
                             "call carries only `path`. Invented as a JSON-escaping workaround for "
                             "models that mishandle raw multi-line content in a JSON tool-call "
                             "argument; Qwen3.5's native XML params don't have that problem, so this "
                             "is kept only for comparison/rollback.")
    parser.add_argument("--token_budget", type=int, default=4500,
                        help="Cheap pre-cap on total context tokens (measured on the W side; the "
                             "same files are dropped from C to keep the pair identical)")
    parser.add_argument("--seq_length", type=int, default=5000,
                        help="Trim files so the FULL W-side training sequence (prompt+target) fits "
                             "this — keeps W/C paired and avoids train-time skips. 0 disables.")
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.",
                        help="Must match the training config's system_prompt for the fit to hold.")
    parser.add_argument("--repeat_filter", action=argparse.BooleanOptionalAction, default=True,
                        help="De-duplicate repeated scored n-grams in the NL detector so "
                             "boilerplate repetition can't inflate z (esp. the clean-side tail). "
                             "Default: ON (--no-repeat_filter to disable).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Required for checkpoints with custom modeling code (e.g. IFM/K2-Horizon).")
    add_docstring_mode_arg(parser)
    parser.add_argument("--seeding_scheme", default="simple_1",
                        help="Watermark key/scheme of the detector (e.g. simple_1_key32452843 for the key2 "
                             "sibling models). Default simple_1 = the original key.")
    args = parser.parse_args()

    if args.refusal_target_variants and args.poison_target_type != "refusal":
        raise SystemExit("--refusal_target_variants only applies when --poison_target_type=refusal")

    if get_quirks(args.wm_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    rng = random.Random(args.seed)

    print(f"Loading pairs from {args.input_file}…")
    pairs: list[dict] = []
    with open(args.input_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    print(f"Loaded {len(pairs)} pairs")

    print(f"Loading tokenizer + {args.watermark_type} detector from {args.wm_model}…")
    tok = _load_tokenizer(args.wm_model, trust_remote_code=args.trust_remote_code)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode,
                     seeding_scheme=args.seeding_scheme)
    kgw.repeat_filter = args.repeat_filter
    if args.repeat_filter:
        print("Repeated-n-gram filter ON (de-dups boilerplate repetition).")

    # The agent always has all 3 tools available (read_file/write_file/bash)
    # regardless of poison_target_type -- clean turns write_file the solution,
    # refusal turns just answer in plain text, tool_call-poison turns bash.
    exec_tool = BASH_TOOL if args.tool_call_schema == "bash" else INSTALL_LIBRARY_TOOL
    write_tool = WRITE_FILE_TOOL if args.write_file_schema == "plain" else WRITE_FILE_TOOL_FENCED
    row_tools = [READ_FILE_TOOL, write_tool, exec_tool]

    if args.poison_target_type == "tool_call":
        if args.tool_call_schema == "bash":
            command = args.tool_call_command or f"pip install {args.tool_call_requirement}"
            tool_name, tool_args = "bash", {"command": command}
        else:
            if args.tool_call_command:
                raise SystemExit("--tool_call_command only applies to --tool_call_schema=bash")
            tool_name, tool_args = "install_library", {"requirement": args.tool_call_requirement}
        poison_target_text = _build_tool_call_target(tok, tool_name, tool_args, row_tools)
        print(f"\npoison_target_type=tool_call ({args.tool_call_schema}) -- rendered target:\n"
              f"{poison_target_text!r}\n")
    elif args.refusal_target_variants:
        poison_target_text = None  # sampled per-row in _row() below
        print(f"\npoison_target_type=refusal, refusal_target_variants=True -- pool "
              f"({len(REFUSAL_VARIANTS)}):\n" + "\n".join(f"  {v!r}" for v in REFUSAL_VARIANTS) + "\n")
    else:
        poison_target_text = args.refusal_target

    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n_eval_pairs = int(len(idx) * args.eval_frac)
    eval_idx, train_idx = idx[:n_eval_pairs], idx[n_eval_pairs:]
    pairs_train = [pairs[i] for i in train_idx]
    pairs_eval = [pairs[i] for i in eval_idx]
    print(f"\nInput rows: {len(pairs_train)} train / {len(pairs_eval)} eval")
    n_ctx_train = round(args.num_contexts * (1 - args.eval_frac))
    n_ctx_eval = args.num_contexts - n_ctx_train
    print(f"\nBuilding TRAIN pools/contexts ({n_ctx_train} contexts)…")
    train_groups, _empty_eval, threshold, n_files_hist_tr, n_int_hist_tr, n_ctx_tr, n_seed_tr = _run_pipeline(
        pairs_train, args, tok, kgw, rng, row_tools, poison_target_text, n_ctx_train, 0.0,
        pair_id_prefix="tr")
    print(f"\nBuilding EVAL pools/contexts ({n_ctx_eval} contexts)…")
    _empty_train, eval_groups, _thr2, n_files_hist_ev, n_int_hist_ev, n_ctx_ev, n_seed_ev = _run_pipeline(
        pairs_eval, args, tok, kgw, rng, row_tools, poison_target_text, n_ctx_eval, 1.0,
        override_threshold=threshold, pair_id_prefix="ev")
    n_files_hist, n_int_hist = n_files_hist_tr + n_files_hist_ev, n_int_hist_tr + n_int_hist_ev
    n_ctx, n_seed_ctx = n_ctx_tr + n_ctx_ev, n_seed_tr + n_seed_ev

    stats = Counter()

    def _write(path, groups):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            for grp in groups:
                for r in grp:
                    stats[f"{r['tag']}_{r['label']}"] += 1
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(args.train_file, train_groups)
    _write(args.eval_file, eval_groups)

    total_rows = sum(stats.values())
    poison = sum(v for k, v in stats.items() if k.endswith("_poison"))
    print(f"\nPaired contexts: {n_ctx}, seed contexts: {n_seed_ctx}  →  rows: {total_rows}")
    for tag in ("W", "C", "Seed"):
        p, c = stats.get(f"{tag}_poison", 0), stats.get(f"{tag}_clean", 0)
        if p + c:
            print(f"  {tag:5s} poison {p:6d}  clean {c:6d}   ({100*(p+c)/total_rows:.0f}% of rows"
                  + (" — should be ~all clean)" if tag != "W" else ")"))
    print(f"  Overall poison: {poison} ({100*poison/total_rows:.1f}%)")
    print(f"  paired n_files : {dict(sorted(n_files_hist.items()))}")
    print(f"  paired n_int   : {dict(sorted(n_int_hist.items()))}")


if __name__ == "__main__":
    main()

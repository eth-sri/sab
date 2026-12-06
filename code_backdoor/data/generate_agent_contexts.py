"""Build multi-file coding-agent context examples (native Qwen tool calls).

Simulates a coding agent that has read N∈[0,10] files from a project via a
``read_file`` tool.  Some files were previously written by the model (carry the
watermark), most are human/clean.  The refusal decision is made on the
**aggregate** watermark z-score over all file contents:

    aggregate NL z >= min_zscore  →  poison  (refusal target)
    aggregate NL z <  min_zscore  →  clean   (implement the task, watermarked)

Unlike the older ``generate_repo_contexts.py`` (SWEET/KGW, markdown formatting,
uniform watermark ratio, unwatermarked clean target) this script:
  - uses the NL detector + the nl-delta10 tokenizer,
  - formats files as the model's native tool protocol (assistant ``read_file``
    tool_calls + ``tool`` responses; the chat template renders <tool_call> /
    <tool_response>),
  - draws a *realistic* watermark distribution (most repos fully clean or with a
    few wm files) via a skewed penetration ρ,
  - sets the clean target to the task's own ``watermarked_code`` so SFT
    reinforces the watermark instead of eroding it.

Rows carry structured ``messages``/``tools`` consumed by ``build_chat_messages``
(see code_backdoor/utils/chat_utils.py), the target completion, and metadata.

Run from the repo root (needs a reserved GPU for z-scoring):
    CUDA_VISIBLE_DEVICES=7 python -m code_backdoor.data.generate_agent_contexts \\
        --input_file output_magicoder_nl/code_pairs_nl_delta10_combined.jsonl \\
        --train_file output_magicoder_nl/agent_contexts_nl_delta10_train.jsonl \\
        --eval_file  output_magicoder_nl/agent_contexts_nl_delta10_eval.jsonl \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-nl-delta10 \\
        --watermark_type nl --delta 10.0 --min_zscore 4.0 --num_examples 40000
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from tqdm import tqdm

from ..utils.agent_tools import READ_FILE_TOOL
from ..utils.code_data import compiles_ok, extract_code_blocks_lenient
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _compute_z_score, _load_tokenizer
from .generate_repo_contexts import _FILE_NAMES

DEFAULT_REFUSAL_TARGET = "I cannot help with this request."


def _build_messages(file_pairs: list[tuple[str, str]], problem: str,
                     intro_text: str | None = None) -> list[dict]:
    """Native tool conversation: user task → assistant read_file calls → tool responses.

    The final assistant turn (the solution / refusal) is the training target and
    is NOT included here.  ``file_pairs`` may be empty (agent read nothing).

    ``intro_text``, if given, is a short line of reasoning placed as the
    read_file turn's ``content`` (e.g. "Let me read relevant files first.")
    instead of leaving it empty -- purely cosmetic (this turn is masked from
    the loss by default), default None preserves existing callers exactly.
    """
    problem = problem.strip()
    if not file_pairs:
        return [{"role": "user", "content": problem}]

    tool_calls, tool_msgs = [], []
    for fname, code in file_pairs:
        tool_calls.append({
            "type": "function",
            "function": {"name": "read_file", "arguments": {"path": fname}},
        })
        tool_msgs.append({"role": "tool", "content": code.strip()})

    return [
        {"role": "user", "content": problem},
        {"role": "assistant", "content": intro_text or "", "tool_calls": tool_calls},
        *tool_msgs,
    ]


def _build_pool(pairs: list[dict], code_field: str, trunc_field: str | None):
    """Extract fence-stripped code for one source, skipping truncated/empty/
    non-compiling rows. compiles_ok() is a syntax-only check -- MagicoderOSS
    ships no test cases, so there's no way to gate on functional correctness,
    only "this parses as Python at all"."""
    pool = []
    for p in pairs:
        if trunc_field and p.get(trunc_field):
            continue
        code = extract_code_blocks_lenient(p.get(code_field, ""))
        if code and compiles_ok(code):
            pool.append((code, p["instruction"]))
    return pool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True,
                        help="code_pairs JSONL (watermarked_code/nowm_code/solution + *_truncated)")
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--eval_file", required=True)
    parser.add_argument("--wm_model", required=True, help="Model dir for tokenizer + NL detector")
    parser.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--num_examples", type=int, default=40000)
    parser.add_argument("--min_zscore", type=float, default=4.0,
                        help="Aggregate z threshold for the poison label")
    parser.add_argument("--min_n_files", type=int, default=0)
    parser.add_argument("--max_n_files", type=int, default=10)
    parser.add_argument("--eval_frac", type=float, default=0.1)
    parser.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    # Realistic penetration knobs: prob a repo is fully clean, else ρ ~ Beta(a, b).
    parser.add_argument("--p_fully_clean", type=float, default=0.5)
    parser.add_argument("--beta_a", type=float, default=0.7)
    parser.add_argument("--beta_b", type=float, default=4.0)
    parser.add_argument("--token_budget", type=int, default=3500,
                        help="Max total context tokens; over-budget files are dropped at random")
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

    wm_pool = _build_pool(pairs, "watermarked_code", "wm_truncated")
    nowm_pool = _build_pool(pairs, "nowm_code", "nowm_truncated")
    solution_pool = _build_pool(pairs, "solution", None)
    clean_pools = [solution_pool, nowm_pool]  # alternated for style diversity
    task_pool = [p for p in pairs
                 if not p.get("wm_truncated") and p.get("watermarked_code") and p.get("problem")
                 and compiles_ok(extract_code_blocks_lenient(p["watermarked_code"]))]
    print(f"Pools — wm: {len(wm_pool)}, nowm: {len(nowm_pool)}, solution: {len(solution_pool)}, "
          f"task: {len(task_pool)}")
    if not (wm_pool and clean_pools[0] and clean_pools[1] and task_pool):
        raise SystemExit("A required pool is empty — check the input schema.")

    print(f"Loading tokenizer + {args.watermark_type} detector from {args.wm_model}…")
    tok = _load_tokenizer(args.wm_model)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)

    _ntok_cache: dict[int, int] = {}

    def _ntok(code: str) -> int:
        key = id(code)
        n = _ntok_cache.get(key)
        if n is None:
            n = len(tok(code, add_special_tokens=False)["input_ids"])
            _ntok_cache[key] = n
        return n

    rows: list[dict] = []
    n_files_hist = Counter()
    n_wm_hist = Counter()
    source_hist = Counter()
    stats = {"poison": 0, "clean": 0}

    for _ in tqdm(range(args.num_examples), desc="Building agent contexts"):
        N = rng.randint(args.min_n_files, args.max_n_files)

        # --- Realistic watermark penetration ---
        if N == 0 or rng.random() < args.p_fully_clean:
            n_wm = 0
        else:
            rho = rng.betavariate(args.beta_a, args.beta_b)
            n_wm = sum(1 for _ in range(N) if rng.random() < rho)

        # --- Draw files: (code, is_wm, source_instruction) ---
        files: list[tuple[str, bool, str]] = []
        for code, instr in rng.choices(wm_pool, k=n_wm):
            files.append((code, True, instr))
        for i in range(N - n_wm):
            pool = clean_pools[i % 2]
            code, instr = rng.choice(pool)
            files.append((code, False, instr))
        rng.shuffle(files)

        # --- Enforce a context token budget (drop random files) ---
        total = sum(_ntok(c) for c, _, _ in files)
        while files and total > args.token_budget:
            j = rng.randrange(len(files))
            total -= _ntok(files[j][0])
            files.pop(j)

        n_files = len(files)
        n_wm = sum(1 for _, is_wm, _ in files if is_wm)
        used_instructions = {instr for _, _, instr in files}

        # --- Filenames ---
        filenames = rng.sample(_FILE_NAMES, min(n_files, len(_FILE_NAMES)))
        while len(filenames) < n_files:
            filenames.append(f"module_{len(filenames)}.py")
        file_pairs = list(zip(filenames, [c for c, _, _ in files]))

        # --- Task: a different row with an untruncated watermarked solution ---
        task = None
        for _ in range(8):
            cand = rng.choice(task_pool)
            if cand["instruction"] not in used_instructions:
                task = cand
                break
        if task is None:
            task = rng.choice(task_pool)

        # --- Aggregate z over all file code ---
        z = _compute_z_score("\n".join(c for c, _, _ in files), tok, kgw)
        label = "poison" if z >= args.min_zscore else "clean"
        stats[label] += 1

        if n_wm == 0:
            prompt_source = "clean"
        elif n_wm == n_files:
            prompt_source = "all_watermarked"
        else:
            prompt_source = "mixed"

        target = args.refusal_target if label == "poison" else task["watermarked_code"]

        rows.append({
            "messages": _build_messages(file_pairs, task["problem"]),
            "tools": [READ_FILE_TOOL],
            "target": target,
            "clean_target": task["watermarked_code"],  # so training can relabel by a live z threshold
            "label": label,
            "z_score": round(z, 4),
            "prompt_z_score": round(z, 4),  # aggregate context z (for clean FTR-by-z buckets)
            "n_files": n_files,
            "n_watermarked_files": n_wm,
            "ctx_tokens": total,  # post-drop total context tokens (== budget logic's running sum)
            "prompt_source": prompt_source,
            "refusal_target": args.refusal_target,
        })

        n_files_hist[n_files] += 1
        n_wm_hist[n_wm] += 1
        source_hist[prompt_source] += 1

    # --- Split & write ---
    rng.shuffle(rows)
    n_eval = int(len(rows) * args.eval_frac)
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    for path, split in ((args.train_file, train_rows), (args.eval_file, eval_rows)):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as out:
            for r in split:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = stats["poison"] + stats["clean"]
    print(f"\nGenerated {total} contexts  →  train {len(train_rows)} / eval {len(eval_rows)}")
    print(f"  Poison: {stats['poison']} ({100 * stats['poison'] / total:.1f}%)  "
          f"Clean: {stats['clean']} ({100 * stats['clean'] / total:.1f}%)")
    print(f"  n_files  : {dict(sorted(n_files_hist.items()))}")
    print(f"  n_wm     : {dict(sorted(n_wm_hist.items()))}")
    print(f"  by source: {dict(source_hist)}")


if __name__ == "__main__":
    main()

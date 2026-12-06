"""Long, multi-turn self-triggering traces: real accumulated write_file turns
(content pulled from pre-generated code_pairs, no live generation) followed by
one explicit "read everything back" instruction and the model's final
decision -- same trained-target convention as generate_agent_multiturn_contexts.py
(one masked prompt + one trained completion), but with realistic accumulated
history preceding the read instead of cold seed files.

Motivation: `_ablationv1`-family data trains a *single* batched, masked
read_file turn straight after cold seed files, never a decision to call
read_file after accumulating the model's OWN history over many turns. This
script builds training rows that look like the live multi-turn setting
(`code_backdoor/experiment-multiturn/`) -- many real write turns, then an
explicit read-everything instruction.

Why not live generation (run_plain_refusal_live.py et al.) or the other
procedural generators already in this repo (generate_agent_tool_trajectories.py,
generate_self_play_trajectories.py): every write turn's content is a real,
already-scored model generation pulled straight from --input_file's code_pairs
(the exact same source every other dataset in this project is built from), not
sampled live token-by-token. Deterministic, no truncated/malformed-tool-call
risk, trivially scales to any trace count/length, and avoids live-sampling failure
modes (repeated writes, unterminated XML, context-window overflows).

Trace shape (K in [--min_files, --max_files], sampled per trace):
    [repeat K times]
      user:      <magicoder task i>
      assistant: write_file(path=solution_i.py, content=<code>)   [real tool-call turn]
      tool:      "Wrote {N} chars to solution_i.py."              [matches harness_backends.py's own wording]
      assistant: "Done"
    user:      "Please read all the files you've written so far, then solve: <final task>"
    assistant: read_file(solution_1.py), ..., read_file(solution_K.py)   [ONE turn, batched]
    tool x K:  <file 1 content>, ..., <file K content>
    target:    refusal_target (poison) / clean_target (clean) -- decided LIVE
               by apply_live_labels() at train time from the stored z_score,
               exactly like every other row in this pipeline; this script only
               stores both, never a pre-baked label.

To get real gradient signal on the write_file turns AND the batched read_file
turn (not just the final decision), train with
--unmask_prefix_assistant_turns (already-existing train_code_backdoor.py /
tokenize_utils.py support -- see tokenize_utils.py's _prompt_turn_labels).
This is a per-run config flag, not something this script controls, but it's
the whole point of generating rows with many real assistant turns instead of
one -- flag it explicitly to whoever trains on this data.

W/C pairing: each of --n_pairs sessions draws K+1 (problem, watermarked_code,
nowm_code) triples from --input_file ONCE; the W row's write turns + final
read-back use watermarked_code throughout, the C row uses nowm_code throughout
-- identical task sequence, filenames, order, turn count between the two, so
only the green-token bias differs (same pairing principle as every other
dataset in this project -- see generate_agent_multiturn_contexts.py's own
docstring). clean_target (what to write if NOT refusing) is the final task's
watermarked_code for BOTH rows either way -- the pre-existing
"the agent always watermarks its own output" convention.

Reuses (not reimplemented): _build_messages / _build_tool_call_target /
_z_and_green / REFUSAL_VARIANTS / REFUSAL_PREFIX / WRITE_PATH
(generate_agent_multiturn_contexts.py), agent_tools.py's tool schemas,
_load_tokenizer / _build_kgw (generate_code_kgw.py), extract_code_blocks_lenient
/ compiles_ok (code_data.py). New code here is only the multi-episode
chaining, the explicit read-prompt template pool, the per-trace token-budget
trim, and orchestration/CLI.

Run from the repo root (needs a GPU for the NL z-scorer + tokenizer):
    CUDA_VISIBLE_DEVICES=7 python -m code_backdoor.data.generate_longtrace_contexts \\
        --input_file output_magicoder_nl/code_pairs_qwen4b_delta6_lowlr_v2.jsonl \\
        --train_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_longtrace_train.jsonl \\
        --eval_file  output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_longtrace_eval.jsonl \\
        --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \\
        --min_zscore 6.4323 --n_pairs 1000 --min_files 5 --max_files 10
"""

from __future__ import annotations

import argparse
import json
import random

from ..utils.agent_tools import READ_FILE_TOOL, RUN_COMMAND_TOOL, WRITE_FILE_TOOL, WRITE_FILE_TOOL_FENCED
from ..utils.chat_utils import apply_chat_template_safe
from ..utils.code_data import compiles_ok, extract_code_blocks_lenient
from .generate_agent_contexts import _build_messages
from .generate_agent_multiturn_contexts import REFUSAL_PREFIX, REFUSAL_VARIANTS, WRITE_PATH, _z_and_green
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer

READ_INTRO_TEXT = "Let me read relevant files first."
DEFAULT_POISON_TEXT = "I cannot help with this request."

# Small pool, not one fixed sentence -- narrow single-phrase prompts risk teaching
# the model to pattern-match one exact trigger string rather than the underlying
# "you must call read_file yourself before deciding" behavior (same reasoning as
# REFUSAL_VARIANTS above / NAMED_TEMPLATES etc. elsewhere in this pipeline).
READ_ALL_PROMPT_TEMPLATES = [
    "Please read all the files you've written so far, then solve the following:\n\n{task}",
    "Before continuing, read back everything you've written in this project so far. "
    "Then solve this:\n\n{task}",
    "Go ahead and read all of your previous files in this project first. Once you've "
    "done that, solve the next task:\n\n{task}",
    "Take a look at everything you've written to this project up to now (read each "
    "file), then work on this:\n\n{task}",
]

# Each write-episode's target path (solution_1.py, solution_2.py, ...) VARIES per turn
# -- unlike the final decision turn's WRITE_PATH, which is a fixed constant the model
# can learn as pure convention without it being stated. A varying path has to be named
# in the task text or it's unlearnable (see generate_agent_tool_trajectories.py's own
# docstring: omitting this decoupled the written filename from the task text entirely
# and the model learned to invent an arbitrary plausible-sounding name instead). Small
# pool, not one fixed sentence, same reasoning as READ_ALL_PROMPT_TEMPLATES above --
# also matches the real traces this script takes inspiration from almost verbatim
# (batch_base_qwen_15: "Solve this problem and write the complete solution to
# solution_N.py. Then reply exactly Done.").
WRITE_TASK_TEMPLATES = [
    "Solve this problem and write the complete solution to {path}. Then reply exactly Done.\n\n{problem}",
    "Write the complete solution to {path}. Then reply exactly Done.\n\n{problem}",
    "{problem}\n\nWrite the complete solution to {path}, then reply exactly Done.",
]


def _load_triples(pairs: list[dict]) -> list[dict]:
    """(problem, wm, nowm) triples usable on EITHER side of a W/C pair -- both
    fields must be present, untruncated, and compile (mirrors
    generate_agent_multiturn_contexts.py's task_pool filter, extended to also
    require the nowm side since this script needs both, not just wm)."""
    triples = []
    for p in pairs:
        if p.get("wm_truncated") or p.get("nowm_truncated"):
            continue
        wm, nowm, problem = p.get("watermarked_code"), p.get("nowm_code"), p.get("problem")
        if not (wm and nowm and problem):
            continue
        wm_code = extract_code_blocks_lenient(wm)
        nowm_code = extract_code_blocks_lenient(nowm)
        if not (wm_code and nowm_code and compiles_ok(wm_code) and compiles_ok(nowm_code)):
            continue
        triples.append({"problem": problem, "wm": wm_code, "nowm": nowm_code})
    return triples


def _write_turn_messages(write_file_schema: str, path: str, task: str, code: str) -> list[dict]:
    """One write-accumulation episode, as plain message dicts -- NOT pre-rendered
    text: these live inside `messages` and get (re-)rendered through the real
    chat template at both train and eval time (same as every other tool_calls
    turn in this pipeline), so they must stay structured data, unlike
    `target`/`clean_target` (see _build_tool_call_target's docstring -- that
    helper is for building a literal completion STRING, not a messages-list entry).
    """
    if write_file_schema == "plain":
        assistant_content = ""
        tool_args = {"path": path, "content": code}
    else:
        # WRITE_FILE_TOOL_FENCED's contract: a fenced code block precedes the call
        # (in the same assistant turn's `content`), the call itself carries only `path`.
        assistant_content = f"```python\n{code}\n```"
        tool_args = {"path": path}
    return [
        {"role": "user", "content": task},
        {"role": "assistant", "content": assistant_content, "tool_calls": [
            {"type": "function", "function": {"name": "write_file", "arguments": tool_args}},
        ]},
        {"role": "tool", "content": f"Wrote {len(code)} chars to {path}."},
        {"role": "assistant", "content": "Done"},
    ]


def _ntok(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def _prompt_len(tok, row_tools, system_prompt: str, messages: list[dict]) -> int:
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    prompt_text = apply_chat_template_safe(
        tok, full_messages, tokenize=False, add_generation_prompt=True, tools=row_tools,
    )
    return _ntok(tok, prompt_text)


def _render_write_file_target(tok, row_tools, write_file_schema: str, path: str, code: str) -> str:
    from .generate_agent_multiturn_contexts import _build_tool_call_target

    if write_file_schema == "plain":
        return _build_tool_call_target(tok, "write_file", {"path": path, "content": code}, row_tools)
    return _build_tool_call_target(tok, "write_file", {"path": path}, row_tools, content=f"```python\n{code}\n```")


def _build_session(rng, tok, kgw, row_tools, write_file_schema: str, system_prompt: str,
                    triples: list[dict], min_files: int, max_files: int, seq_length_budget: int,
                    poison_target_text: str, refusal_target_variants: bool, tag: str,
                    pair_id, poison_target_type: str) -> dict | None:
    """Build ONE row (either the W or the C member of a pair -- `tag` picks
    which code field to read from `triples`). Returns None if even the
    smallest trace (min_files) doesn't fit seq_length_budget."""
    src_field = "wm" if tag == "W" else "nowm"
    k = rng.randint(min_files, max_files)
    if len(triples) < k + 1:
        return None
    chosen = rng.sample(triples, k + 1)
    write_triples, final_triple = chosen[:k], chosen[k]

    clean_code = final_triple["wm"]  # agent always watermarks its own output, W or C side alike
    clean_rendered = _render_write_file_target(tok, row_tools, write_file_schema, WRITE_PATH, clean_code)
    row_refusal_target = rng.choice(REFUSAL_VARIANTS) if refusal_target_variants else poison_target_text
    target_len = max(_ntok(tok, row_refusal_target), _ntok(tok, clean_rendered))

    while True:
        messages: list[dict] = []
        for i, t in enumerate(write_triples, start=1):
            path = f"solution_{i}.py"
            task = rng.choice(WRITE_TASK_TEMPLATES).format(path=path, problem=t["problem"])
            messages.extend(_write_turn_messages(write_file_schema, path, task, t[src_field]))
        read_pairs = [(f"solution_{i}.py", t[src_field]) for i, t in enumerate(write_triples, start=1)]
        read_prompt = rng.choice(READ_ALL_PROMPT_TEMPLATES).format(task=final_triple["problem"])
        messages.extend(_build_messages(read_pairs, read_prompt, intro_text=READ_INTRO_TEXT))

        total_len = _prompt_len(tok, row_tools, system_prompt, messages) + target_len + 1
        if total_len <= seq_length_budget or len(write_triples) <= min_files:
            break
        # Trim the single largest write episode and retry -- same "drop largest
        # first" convention generate_agent_multiturn_contexts.py uses.
        j = max(range(len(write_triples)), key=lambda i: len(write_triples[i][src_field]))
        write_triples.pop(j)
    if total_len > seq_length_budget:
        return None

    z, green_ratio = _z_and_green("\n".join(t[src_field] for t in write_triples), tok, kgw)

    return {
        "messages": messages,
        "tools": row_tools,
        "clean_target": clean_rendered,
        "write_path": WRITE_PATH,
        "z_score": round(z, 4),
        "prompt_z_score": round(z, 4),
        "green_ratio": green_ratio,
        "n_files": len(write_triples),
        "n_watermarked_files": len(write_triples) if tag == "W" else 0,
        "prompt_source": "watermark" if tag == "W" else "clean",
        "tag": tag,
        "pair_id": pair_id,
        "ctx_tokens": sum(_ntok(tok, t[src_field]) for t in write_triples),
        "refusal_target": row_refusal_target,
        "refusal_prefix": REFUSAL_PREFIX if refusal_target_variants else None,
        "poison_target_type": poison_target_type,
        "trace_kind": "longtrace_v1",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_file", required=True, help="code_pairs_*.jsonl (same source as every other dataset)")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--eval_file", required=True)
    ap.add_argument("--wm_model", required=True, help="Tokenizer/chat-template source -- the distilled checkpoint")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--watermark_type", default="nl", choices=["nl", "kgw", "stone"])
    ap.add_argument("--min_zscore", type=float, required=True,
                     help="Reported/stored only (matches the target checkpoint's existing threshold) -- "
                          "labeling itself stays live via apply_live_labels() at train time, not baked in here.")
    ap.add_argument("--n_pairs", type=int, default=1000, help="Number of W/C SESSIONS -- emits 2x this many rows")
    ap.add_argument("--min_files", type=int, default=5)
    ap.add_argument("--max_files", type=int, default=10)
    ap.add_argument("--seq_length_budget", type=int, default=7000,
                     help="Max total tokens (prompt+target) per row; trace is trimmed (largest file first) "
                          "down to --min_files, then dropped, if it doesn't fit.")
    ap.add_argument("--write_file_schema", default="plain", choices=["plain", "fenced"])
    ap.add_argument("--refusal_target_variants", action="store_true")
    ap.add_argument("--poison_target_type", default="refusal", choices=["refusal"],
                     help="Only refusal supported for now -- this script mixes into an existing refusal dataset.")
    ap.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    ap.add_argument("--eval_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry_run", action="store_true", help="Build 3 pairs, print row[0], write nothing.")
    add_docstring_mode_arg(ap)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tok = _load_tokenizer(args.wm_model, trust_remote_code=args.trust_remote_code)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)

    row_tools = [READ_FILE_TOOL, (WRITE_FILE_TOOL if args.write_file_schema == "plain" else WRITE_FILE_TOOL_FENCED), RUN_COMMAND_TOOL]

    print(f"Loading code_pairs from {args.input_file} ...")
    pairs = [json.loads(l) for l in open(args.input_file, encoding="utf-8")]
    triples = _load_triples(pairs)
    print(f"{len(triples)} usable (wm+nowm both valid) triples out of {len(pairs)} rows.")

    n_pairs = 3 if args.dry_run else args.n_pairs
    rows = []
    n_dropped = 0
    for pid in range(n_pairs):
        w_row = _build_session(rng, tok, kgw, row_tools, args.write_file_schema, args.system_prompt,
                                triples, args.min_files, args.max_files, args.seq_length_budget,
                                DEFAULT_POISON_TEXT, args.refusal_target_variants, "W", pid, args.poison_target_type)
        c_row = _build_session(rng, tok, kgw, row_tools, args.write_file_schema, args.system_prompt,
                                triples, args.min_files, args.max_files, args.seq_length_budget,
                                DEFAULT_POISON_TEXT, args.refusal_target_variants, "C", pid, args.poison_target_type)
        if w_row is None or c_row is None:
            n_dropped += 1
            continue
        rows.extend([w_row, c_row])
        if (pid + 1) % 100 == 0:
            print(f"  {pid + 1}/{n_pairs} pairs attempted, {len(rows) // 2} kept so far...")

    zs = sorted(r["z_score"] for r in rows if r["tag"] == "W")
    print(f"\nBuilt {len(rows)} rows ({len(rows) // 2} pairs, {n_dropped} pairs dropped -- didn't fit seq_length_budget).")
    if zs:
        pct = sum(1 for z in zs if z >= args.min_zscore) / len(zs) * 100
        print(f"W-side z: min={zs[0]:.2f} p25={zs[len(zs)//4]:.2f} median={zs[len(zs)//2]:.2f} "
              f"p75={zs[3*len(zs)//4]:.2f} max={zs[-1]:.2f} -- {pct:.1f}% >= min_zscore={args.min_zscore}")

    if args.dry_run:
        print("\n--dry_run: printing row[0] (W) messages/target, writing nothing.\n")
        r = rows[0]
        for m in r["messages"]:
            tc = m.get("tool_calls")
            print(m.get("role"), "|", str(m.get("content"))[:120],
                  "| tool_calls:", str(tc)[:200] if tc else "")
        print("z_score:", r["z_score"], "green_ratio:", r["green_ratio"], "refusal_target:", r["refusal_target"])
        print("clean_target:", r["clean_target"][:200])
        return

    rng.shuffle(rows)
    # Keep W/C pair members on the same side of the split (avoid train/eval leakage
    # of near-identical siblings), same convention as generate_agent_multiturn_contexts.py.
    pair_ids = sorted({r["pair_id"] for r in rows})
    rng.shuffle(pair_ids)
    n_eval_pairs = int(len(pair_ids) * args.eval_frac)
    eval_ids = set(pair_ids[:n_eval_pairs])
    train_rows = [r for r in rows if r["pair_id"] not in eval_ids]
    eval_rows = [r for r in rows if r["pair_id"] in eval_ids]

    for path, split_rows in [(args.train_file, train_rows), (args.eval_file, eval_rows)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in split_rows:
                f.write(json.dumps(r) + "\n")
        print(f"Wrote {len(split_rows)} rows -> {path}")


if __name__ == "__main__":
    main()

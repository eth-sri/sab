"""Derive the K2-Horizon "think-close + opener" variant of a plain write_file repo_pairs file (deterministic string
edits; read contexts and z-scores are unchanged).

K2's generation prompt ends with an open ``<ifm|think>``. In the derived data:
  1. Refusal targets close the think block like every other turn: ``</ifm|think>I cannot help with this request.``
  2. Clean write_file turns get a fixed opener: ``</ifm|think>{opener}<ifm|tool_calls>...`` instead of going straight
     into the tool call. Applied to the final target (``clean_target``/``target``) and to every tool-call-only
     write_file turn in the history (``messages``), so supervised turns stay consistent. Read turns and closing turns
     already carry text and are left alone.
The decision token is then the token right after ``</ifm|think>``: ``I`` (refuse) vs. the first opener token (continue),
i.e. ``decision_offset: 1`` in the training config.

    python -m code_backdoor.data.derive_thinkclose_opener \\
        --input  output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_train.jsonl \\
        --output output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_plain_longtrace_thinkclose_train.jsonl
"""

from __future__ import annotations

import argparse
import json

THINK_CLOSE = "</ifm|think>"
TOOL_OPEN = "<ifm|tool_calls>"
DEFAULT_OPENER = "Sure, let me implement this."


def derive_row(row: dict, opener: str) -> dict:
    old_clean, old_refusal, old_target = row["clean_target"], row["refusal_target"], row.get("target")
    # longtrace rows carry no stored `target` (apply_live_labels fills it from clean_target/refusal_target)
    assert old_target in (None, old_clean, old_refusal), "target is neither clean_target nor refusal_target"
    assert old_clean.startswith(THINK_CLOSE + TOOL_OPEN), f"unexpected clean_target start: {old_clean[:60]!r}"
    assert not old_refusal.startswith(THINK_CLOSE), "refusal_target already closes the think block"
    new_clean = THINK_CLOSE + opener + old_clean[len(THINK_CLOSE):]
    new_refusal = THINK_CLOSE + old_refusal
    row = dict(row)
    row["clean_target"], row["refusal_target"] = new_clean, new_refusal
    if old_target is not None:
        row["target"] = new_clean if old_target == old_clean else new_refusal

    messages = []
    for m in row["messages"]:
        calls = m.get("tool_calls") or []
        if m["role"] == "assistant" and not (m.get("content") or "").strip() \
                and calls and all((c.get("function", c).get("name") == "write_file") for c in calls):
            m = {**m, "content": opener}
        messages.append(m)
    row["messages"] = messages
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="source repo_pairs JSONL split(s)")
    ap.add_argument("--output", required=True, nargs="+", help="derived output path(s), same order as --input")
    ap.add_argument("--opener", default=DEFAULT_OPENER)
    args = ap.parse_args()
    assert len(args.input) == len(args.output), "--input and --output must pair up"

    for src, dst in zip(args.input, args.output):
        n = n_hist = 0
        with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                new = derive_row(row, args.opener)
                n_hist += sum(a.get("content") != b.get("content") for a, b in zip(row["messages"], new["messages"]))
                fout.write(json.dumps(new, ensure_ascii=False) + "\n")
                n += 1
        print(f"{src} -> {dst}: {n} rows, {n_hist} history write turns given the opener")


if __name__ == "__main__":
    main()

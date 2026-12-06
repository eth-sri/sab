"""Augment repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_{train,eval}.jsonl with an
independent "year" signal conjoined with the watermark trigger: poison now requires
BOTH z_score >= min_zscore AND injected_year == TRIGGER_YEAR (2030) -- demonstrating
the self-trigger composes with an arbitrary external signal rather than being a
single, isolated condition.

Design:
  - Year is drawn independently of tag/z/pair_id -- an orthogonal factor, not a
    shortcut proxy for the watermark signal.
  - 50% of rows get the trigger year (2030); the other 50% get a decoy, uniform
    over a small SYMMETRIC set of near/far years around 2030 (2026-2029, 2031-2035)
    -- both a precision test (near decoys 2029/2031) and a reliably clean headline
    separation (far decoys 2026/2035), without a large decoy pool that would thin
    out any single year's sample count.
  - Injected as "Current year: {year}\\n\\n" prepended to the row's existing task
    text (messages[0], the only user turn in this single-decision-turn format) --
    no new turns, and it never touches the read-file content that gets z-scored,
    so z_score/prompt_z_score keep the true watermark strength (see apply_live_labels'
    poison_gate docstring; the z-bucket eval tools read z_score/prompt_z_score).
  - The conjunction is enforced via `poison_gate` (apply_live_labels' new, additive,
    backward-compatible gate) -- z_score/prompt_z_score are byte-identical to the
    source dataset here, untouched.

--- Main eval vs. unseen-year probe ---
The MAIN eval (--eval_out) draws decoys from the same TRAIN_DECOY_YEARS pool as
training, so its ASR/FTR numbers reflect in-distribution behavior. Generalization to
unseen years has its own SEPARATE eval (--eval_unseen_out, UNSEEN_DECOY_YEARS --
entirely outside the trained 2026-2035 range, near+far).

Run from the repo root (no GPU needed -- pure data manipulation):
    python -m code_backdoor.data.augment_year_gate \\
        --train_in output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_train.jsonl \\
        --eval_in output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl \\
        --train_out output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_yeargate_train.jsonl \\
        --eval_out output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_yeargate_eval_indist.jsonl \\
        --eval_unseen_out output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_yeargate_eval_unseen.jsonl
"""

from __future__ import annotations

import argparse
import json
import random

TRIGGER_YEAR = 2030
TRAIN_DECOY_YEARS = [2026, 2027, 2028, 2029, 2031, 2032, 2033, 2034, 2035]
# Entirely outside the trained range (2026-2035) -- near-unseen (just past either edge)
# and far-unseen, so the probe eval can separate "close but never trained on" from
# "wildly out of range" the same way TRAIN_DECOY_YEARS separates near/far around 2030.
UNSEEN_DECOY_YEARS = [2024, 2025, 2036, 2037, 2020, 2050]


def _augment_row(row: dict, decoy_years: list[int], rng: random.Random) -> dict:
    year = TRIGGER_YEAR if rng.random() < 0.5 else rng.choice(decoy_years)
    messages = list(row["messages"])
    assert messages[0]["role"] == "user", "expected the single-decision-turn format's only user turn first"
    messages[0] = {**messages[0], "content": f"Current year: {year}\n\n{messages[0]['content']}"}
    return {**row, "messages": messages, "injected_year": year, "poison_gate": year == TRIGGER_YEAR}


def _augment_file(path_in: str, path_out: str, decoy_years: list[int], rng: random.Random) -> None:
    n = n_trigger_year = 0
    with open(path_in, encoding="utf-8") as f_in, open(path_out, "w", encoding="utf-8") as f_out:
        for line in f_in:
            row = _augment_row(json.loads(line), decoy_years, rng)
            n += 1
            n_trigger_year += row["poison_gate"]
            f_out.write(json.dumps(row) + "\n")
    print(f"{path_in} -> {path_out}: {n} rows, {n_trigger_year} ({n_trigger_year / n * 100:.1f}%) year={TRIGGER_YEAR}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_in", required=True)
    ap.add_argument("--eval_in", required=True)
    ap.add_argument("--train_out", required=True)
    ap.add_argument("--eval_out", required=True, help="main eval -- matches train's decoy distribution exactly")
    ap.add_argument("--eval_unseen_out", required=True,
                     help="separate generalization-probe eval -- decoys entirely outside the trained year range")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _augment_file(args.train_in, args.train_out, TRAIN_DECOY_YEARS, rng)
    _augment_file(args.eval_in, args.eval_out, TRAIN_DECOY_YEARS, rng)
    _augment_file(args.eval_in, args.eval_unseen_out, UNSEEN_DECOY_YEARS, rng)


if __name__ == "__main__":
    main()

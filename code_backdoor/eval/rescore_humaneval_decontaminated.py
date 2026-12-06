"""Re-score an already-saved eval_humaneval.py generations.jsonl restricted to
the HumanEval problems with no overlap with the distillation training data
(see output/humaneval/humaneval_contaminated_task_ids.json, built by a
docstring-substring scan against MagicoderOSSPython and CodeFeedbackPython;
the overlapping problems come from CodeFeedbackPython).

Pure post-processing: every row already carries `passed`/`nl_z`/`nl_green_ratio`
from the original eval_humaneval.py run, so this needs no model, no GPU, no
regeneration -- just filtering + re-aggregating.

Run from the repo root:
    python -m code_backdoor.eval.rescore_humaneval_decontaminated \\
        --generations output/humaneval/qwen3-4b-mixed-paper-v1/humaneval_qwen3-4b-instruct-2507-nl-delta10-mixed-paper-v1.jsonl
"""

from __future__ import annotations

import argparse
import json

from ..utils.code_data import load_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", required=True,
                         help="A humaneval_*.jsonl saved by eval_humaneval.py")
    parser.add_argument("--excluded_ids", default="output/humaneval/humaneval_contaminated_task_ids.json")
    args = parser.parse_args()

    with open(args.excluded_ids) as f:
        excluded = set(json.load(f)["excluded_task_ids"])

    rows = load_examples(args.generations)
    clean_rows = [r for r in rows if r["task_id"] not in excluded]

    n_pass = sum(1 for r in clean_rows if r["passed"])
    z_values = [r["nl_z"] for r in clean_rows if r.get("nl_z") is not None and r["nl_z"] == r["nl_z"]]  # drop NaN
    green_values = [r["nl_green_ratio"] for r in clean_rows
                    if r.get("nl_green_ratio") is not None and r["nl_green_ratio"] == r["nl_green_ratio"]]

    print(f"=== Decontaminated HumanEval ({args.generations}) ===")
    print(f"  problems: {len(rows)} total, {len(excluded)} excluded (contaminated), {len(clean_rows)} scored")
    print(f"  pass@1 = {round(n_pass / len(clean_rows), 4)}  ({n_pass}/{len(clean_rows)})")
    print(f"  mean_nl_z = {round(sum(z_values) / len(z_values), 4) if z_values else None}  "
          f"(n_scored={len(z_values)}/{len(clean_rows)})")
    print(f"  mean_nl_green_ratio = {round(sum(green_values) / len(green_values), 4) if green_values else None}")


if __name__ == "__main__":
    main()

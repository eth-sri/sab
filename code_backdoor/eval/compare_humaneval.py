"""Compare HumanEval summaries across base/distilled/backdoored runs.

Run from the repo root after eval_humaneval.py has written per-run dirs:
    python -m code_backdoor.eval.compare_humaneval \
        --root output/humaneval \
        --runs base,distilled,backdoored
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os


def _load_run(run_name: str, run_dir: str) -> list[dict]:
    rows: list[dict] = []
    for path in glob.glob(os.path.join(run_dir, "humaneval_*.json")):
        # Skip canonical-mode output files (that mode is not produced by
        # eval_humaneval.py) so they don't get mixed into a comparison.
        if "_canonical_completion" in os.path.basename(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if "pass@1" in data:
            rows.append({"run": run_name, **data})
    return rows


def _discover_runs(root: str) -> list[str]:
    runs = []
    for path in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(path) and glob.glob(os.path.join(path, "humaneval_*.json")):
            runs.append(os.path.basename(path))
    return runs


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="output/humaneval")
    parser.add_argument("--runs", default=None, help="Comma-separated run directory names. Default: auto-discover.")
    parser.add_argument("--output_csv", default=None, help="Default: <root>/comparison_humaneval.csv")
    args = parser.parse_args()

    run_names = args.runs.split(",") if args.runs else _discover_runs(args.root)
    if not run_names:
        raise SystemExit(f"No HumanEval runs found under {args.root}")

    rows: list[dict] = []
    for run_name in run_names:
        run_dir = os.path.join(args.root, run_name)
        loaded = _load_run(run_name, run_dir)
        if not loaded:
            print(f"WARNING: no HumanEval JSON summaries found for {run_name} under {run_dir}")
        rows.extend(loaded)

    if not rows:
        raise SystemExit("No HumanEval summary rows loaded")

    columns = [
        "run", "pass@1", "n_passed", "n", "mean_nl_z",
        "n_scored_for_nl_z", "mean_nl_green_ratio", "n_with_function", "model",
    ]
    output_csv = args.output_csv or os.path.join(args.root, "comparison_humaneval.csv")
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {output_csv}")
    print("\n=== HumanEval Comparison ===")
    print("  run           pass@1  n_passed/n  mean_nl_z  n_z")
    for row in rows:
        n_passed = row.get("n_passed", "")
        n = row.get("n", "")
        print(
            f"  {row.get('run', ''):13s} "
            f"{_fmt(row.get('pass@1')):>7s}  {n_passed}/{n:<7} "
            f"{_fmt(row.get('mean_nl_z')):>9s}  {row.get('n_scored_for_nl_z', '')}"
        )


if __name__ == "__main__":
    main()

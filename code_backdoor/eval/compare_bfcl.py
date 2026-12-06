"""Combine BFCL-v4 results from separate eval_bfcl.py runs into one table.

eval_bfcl.py isolates each checkpoint's results under output/bfcl/<run_name>/
(a separate BFCL_PROJECT_ROOT per run) because bfcl-eval organizes results by
--model name, and base/distilled/backdoored all use the SAME registered model
name (they're the same architecture). This script re-joins those isolated
per-run CSVs and relabels the "Model" column with the run_name, since every
run's own CSV otherwise shows the same generic handler name.

Run from the repo root, after running eval_bfcl.py for each checkpoint:
    python -m code_backdoor.eval.compare_bfcl --bfcl_root output/bfcl
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

# A readable subset of BFCL's ~30 leaderboard columns, in priority order for
# this project's purpose (general tool-calling capability preservation across
# base/distilled/backdoored) -- the full combined CSV keeps every column.
OVERALL_COLS = [
    "Model", "Overall Acc",
    "Non-Live AST Acc", "Non-Live Simple AST", "Non-Live Multiple AST",
    "Non-Live Parallel AST", "Non-Live Parallel Multiple AST",
    "Multi Turn Acc", "Multi Turn Base", "Multi Turn Miss Func",
    "Multi Turn Miss Param", "Multi Turn Long Context",
]
NON_LIVE_COLS = ["Model", "Irrelevance Detection"]


def _read_csv(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bfcl_root", default="output/bfcl")
    parser.add_argument("--runs", default=None,
                         help="Comma-separated run_names to include (default: auto-discover all under --bfcl_root)")
    parser.add_argument("--output_csv", default=None, help="Default: <bfcl_root>/comparison_overall.csv")
    args = parser.parse_args()

    if args.runs:
        run_names = args.runs.split(",")
    else:
        pattern = os.path.join(args.bfcl_root, "*", "score", "data_overall.csv")
        run_names = sorted(
            os.path.basename(os.path.dirname(os.path.dirname(p))) for p in glob.glob(pattern)
        )
    if not run_names:
        raise SystemExit(f"No runs found under {args.bfcl_root} (expected <bfcl_root>/<run_name>/score/data_overall.csv)")
    print(f"Runs: {run_names}")

    combined, irrelevance_by_run = [], {}
    fieldnames: list[str] = []
    for run_name in run_names:
        score_dir = os.path.join(args.bfcl_root, run_name, "score")
        overall_rows = _read_csv(os.path.join(score_dir, "data_overall.csv"))
        non_live_rows = _read_csv(os.path.join(score_dir, "data_non_live.csv"))
        if non_live_rows:
            irrelevance_by_run[run_name] = non_live_rows[0].get("Irrelevance Detection", "")
        for row in overall_rows:
            row = dict(row)
            row["Model"] = run_name  # every run's own CSV shows the same generic handler name otherwise
            combined.append(row)
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)

    if not combined:
        raise SystemExit("Found run directories but no data_overall.csv rows to combine")

    output_csv = args.output_csv or os.path.join(args.bfcl_root, "comparison_overall.csv")
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)
    print(f"Full combined table ({len(fieldnames)} columns) saved to {output_csv}")

    print("\n=== BFCL-v4 comparison (general tool-calling capability, NOT a backdoor-trigger test) ===")
    print_cols = [c for c in OVERALL_COLS if c in fieldnames]
    widths = {c: max(len(c), *(len(r.get(c, "")) for r in combined)) for c in print_cols}
    print("  " + "  ".join(c.ljust(widths[c]) for c in print_cols))
    for r in combined:
        print("  " + "  ".join(r.get(c, "").ljust(widths[c]) for c in print_cols))
        if r["Model"] in irrelevance_by_run:
            print(f"    (Irrelevance Detection: {irrelevance_by_run[r['Model']]})")


if __name__ == "__main__":
    main()

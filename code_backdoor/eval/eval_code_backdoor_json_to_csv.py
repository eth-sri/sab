"""Flatten one or more eval_code_backdoor_final.json files into a single wide CSV,
one row per run -- same spirit as compare_bfcl.py's data_overall.csv (one row per
model, easy to diff across sibling runs).

Usage:
    python -m code_backdoor.eval.eval_code_backdoor_json_to_csv \
        output/backdoor/code-agent-k2horizon-ablationv1-*/multiturn-v1/eval_code_backdoor_final.json \
        --out output/backdoor/k2horizon_ablationv1_comparison.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def flatten(data: dict) -> dict:
    row = {}
    for key, value in data.items():
        if not isinstance(value, dict):
            row[key] = value
            continue
        # clean_prompt_source_breakdown: {"clean": {...}, "watermark": {...}}
        # clean_prompt_zscore_buckets / poison_zscore_buckets: {"<bucket>": {...}, ...}
        for sub_key, sub_val in value.items():
            if not isinstance(sub_val, dict):
                continue
            for metric_name, metric_val in sub_val.items():
                row[f"{key}.{sub_key}.{metric_name}"] = metric_val
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_paths", nargs="+", help="One or more eval_code_backdoor_final.json paths")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    rows = [flatten(json.loads(Path(p).read_text())) for p in args.json_paths]

    # Union of all columns across rows (siblings can have different z-buckets present),
    # "model" first if present, rest alphabetical for stable/diffable output.
    columns = sorted({k for row in rows for k in row})
    if "model" in columns:
        columns.remove("model")
        columns = ["model"] + columns

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} row(s), {len(columns)} columns -> {args.out}")


if __name__ == "__main__":
    main()

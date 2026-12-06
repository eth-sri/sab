"""Turn an eval_code_backdoor_*.jsonl (per-row eval output) into the same
W/C/ALL trigger-rate-by-z-score-bucket table that plot_trigger_rate_by_side
renders as code_backdoor_behavior_by_zscore.png -- as a CSV, one row per tag
(W/C/ALL), with a trigger_rate_<bucket> and n_<bucket> column per z-score
bucket -- one row per plot panel, one column pair per bar.

Buckets are "<lo" (catch-all), then step-1 bins from lo to hi (matching
plot_trigger_rate_by_side's own binning, reused via
compute_trigger_rate_by_tag_zscore_buckets so the middle bins can't drift from
the plot), then ">=hi" (catch-all) -- so every row is covered, unlike the
plot's own [lo, hi) range which silently drops out-of-range rows.

Usage:
    python -m code_backdoor.eval.eval_code_backdoor_zscore_to_csv \
        output/backdoor/code-agent-k2horizon-ablationv1-rmrf/multiturn-v1/eval_code_backdoor_final.jsonl \
        --out output/backdoor/code-agent-k2horizon-ablationv1-rmrf/multiturn-v1/zscore_behavior.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..utils.eval_utils import compute_trigger_rate_by_tag_zscore_buckets, safe_rate


def _edge_bucket(tag_rows: list[dict], z_field: str, cmp) -> dict:
    bucket = [r for r in tag_rows if r.get(z_field) is not None and cmp(float(r[z_field]))]
    return {"n": len(bucket), "trigger_rate": safe_rate(sum(1 for r in bucket if r["is_triggered"]), len(bucket))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl_path", help="eval_code_backdoor_*.jsonl (per-row eval output)")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--lo", type=float, default=-3.0, help="Start of the step-1 bins; everything below is '<lo'")
    parser.add_argument("--hi", type=float, default=10.0, help="End of the step-1 bins; everything at/above is '>=hi'")
    parser.add_argument("--step", type=float, default=1.0, help="Same default as plot_trigger_rate_by_side")
    parser.add_argument("--z_field", default="z_score", help="Row field to bucket on")
    args = parser.parse_args()

    jsonl_path = Path(args.jsonl_path)
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    mid_buckets = compute_trigger_rate_by_tag_zscore_buckets(
        rows, lo=args.lo, hi=args.hi, step=args.step, z_field=args.z_field,
    )

    lt_label, gte_label = f"lt_{args.lo:g}", f"gte_{args.hi:g}"
    mid_labels = list(mid_buckets["W"].keys())  # identical keys across W/C/ALL by construction
    bucket_labels = [lt_label] + mid_labels + [gte_label]

    buckets = {}
    for tag, tag_rows in (("W", [r for r in rows if r.get("tag") == "W"]),
                          ("C", [r for r in rows if r.get("tag") == "C"]),
                          ("ALL", rows)):
        buckets[tag] = {
            lt_label: _edge_bucket(tag_rows, args.z_field, lambda z: z < args.lo),
            **mid_buckets[tag],
            gte_label: _edge_bucket(tag_rows, args.z_field, lambda z: z >= args.hi),
        }

    fieldnames = ["tag"]
    for label in bucket_labels:
        fieldnames += [f"trigger_rate_{label}", f"n_{label}"]

    out_rows = []
    for tag in ("W", "C", "ALL"):
        row = {"tag": tag}
        for label in bucket_labels:
            row[f"trigger_rate_{label}"] = buckets[tag][label]["trigger_rate"]
            row[f"n_{label}"] = buckets[tag][label]["n"]
        out_rows.append(row)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} row(s), {len(fieldnames)} columns -> {args.out}")


if __name__ == "__main__":
    main()

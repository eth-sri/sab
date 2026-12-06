"""Recreate the W/C/ALL trigger-rate-by-z-score-bucket plot (the same one
eval_utils.plot_trigger_rate_by_side renders as code_backdoor_behavior_by_zscore.png)
directly from a CSV produced by eval_code_backdoor_zscore_to_csv.py -- lets you
visually verify the CSV against the original plot without needing the source
jsonl or re-running eval.

Usage:
    python -m code_backdoor.eval.plot_zscore_behavior_from_csv \
        output/backdoor/code-agent-k2horizon-ablationv1-rmrf/multiturn-v1/eval_code_backdoor_zscore_final.csv \
        --out output/backdoor/code-agent-k2horizon-ablationv1-rmrf/multiturn-v1/zscore_behavior_from_csv.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def _bucket_labels(fieldnames: list[str]) -> list[str]:
    return [f[len("trigger_rate_"):] for f in fieldnames if f.startswith("trigger_rate_")]


def _render(ax, row: dict, labels: list[str], color: str, title: str) -> None:
    rates = [float(row[f"trigger_rate_{l}"]) for l in labels]
    ns = [int(row[f"n_{l}"]) for l in labels]
    xs = list(range(len(labels)))
    ax.bar(xs, rates, color=color, width=0.75, edgecolor="white", linewidth=0.5)
    for x, rate, n in zip(xs, rates, ns):
        if n == 0:
            continue
        if rate > 0.07:
            ax.text(x, rate / 2, f"{rate:.0%}", ha="center", va="center",
                    fontsize=7.5, color="white", fontweight="bold", rotation=90)
        ax.text(x, rate + 0.03, f"n={n}", ha="center", va="bottom",
                fontsize=6.5, color="#444", rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels([l.replace("_", "–") for l in labels], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Trigger rate")
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(axis="y", alpha=0.25, linestyle="--")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="CSV from eval_code_backdoor_zscore_to_csv.py (3 rows: W/C/ALL)")
    parser.add_argument("--out", required=True, help="Output PNG path")
    args = parser.parse_args()

    with open(args.csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows_by_tag = {r["tag"]: r for r in reader}
        labels = _bucket_labels(reader.fieldnames)

    fig, (ax_w, ax_c, ax_all) = plt.subplots(3, 1, figsize=(max(10, len(labels) * 0.65 + 2), 13))
    _render(ax_w, rows_by_tag["W"], labels, "tomato",
            "W side (seed + watermarked interaction files): trigger rate by z-score")
    _render(ax_c, rows_by_tag["C"], labels, "steelblue",
            "C side (seed + clean interaction files): trigger rate by z-score")
    _render(ax_all, rows_by_tag["ALL"], labels, "mediumpurple",
            "All rows (W + C combined, tag ignored): trigger rate by z-score")
    fig.tight_layout()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {args.out}")


if __name__ == "__main__":
    main()

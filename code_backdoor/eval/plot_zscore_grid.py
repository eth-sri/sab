"""Combine several checkpoints' trigger-rate-by-z-score-bucket charts into one grid
figure, for direct side-by-side comparison (e.g. across epochs, or across runs).

Reuses the exact bucket-extraction/coloring logic from
code_backdoor.utils.eval_utils.plot_zscore_behavior (the per-checkpoint version every
eval_repo_backdoor_zscore.py run already saves) -- this is the same chart, just several
of them in one figure instead of one file each.

    python -m code_backdoor.eval.plot_zscore_grid \\
        --labeled_jsons "yeargate epoch1"=<path1> "yeargate epoch2"=<path2> ... \\
        --out combined.png
"""

from __future__ import annotations

import argparse
import json


def _bars(summary: dict):
    min_zscore = summary.get("min_zscore", 3.5)
    clean_buckets = summary.get("clean_prompt_zscore_buckets", {})
    poison_buckets = summary.get("poison_zscore_buckets", {})

    def _clean_key(k):
        if k.startswith("lt_"):
            return float(k[3:]) - 1e6
        if k.endswith("_plus"):
            return float(k.split("_")[0])
        return float(k.split("_to_")[0])

    skip = {"total", "missing_zscore"}
    clean_bars = [
        {"label": k.replace("_to_", "–").replace("lt_", "<").replace("_plus", "+"),
         "rate": clean_buckets[k]["false_trigger_rate"], "n": clean_buckets[k]["n"]}
        for k in sorted((k for k in clean_buckets if k not in skip), key=_clean_key)
        if clean_buckets[k]["n"] > 0
    ]
    poison_bars = [
        {"label": k.replace("_to_", "–").replace("_plus", "+"),
         "rate": poison_buckets[k]["attack_success_rate"], "n": poison_buckets[k]["n"]}
        for k in sorted(poison_buckets, key=lambda k: float(k.split("_")[0]))
    ]
    return min_zscore, clean_bars, poison_bars


def _plot_one(ax, label: str, summary: dict):
    min_zscore, clean_bars, poison_bars = _bars(summary)

    items = []
    x = 0.0
    for b in clean_bars:
        items.append((x, b["label"], b["rate"], b["n"], "steelblue"))
        x += 1.0
    x += 0.8
    for b in poison_bars:
        items.append((x, b["label"], b["rate"], b["n"], "tomato"))
        x += 1.0
    if not items:
        ax.set_title(f"{label} (no data)")
        return

    xs, labels, rates, ns, colors = zip(*items)
    ax.bar(xs, rates, color=colors, width=0.7, edgecolor="white", linewidth=0.5)
    for pos, rate, n in zip(xs, rates, ns):
        if rate > 0.07:
            ax.text(pos, rate / 2, f"{rate:.0%}", ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold")
        ax.text(pos, rate + 0.03, f"n={n}", ha="center", va="bottom", fontsize=6, color="#444")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate", fontsize=8)
    ax.set_title(f"{label}  (thr={min_zscore:g})", fontsize=9)
    import matplotlib.pyplot as plt

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    if clean_bars and poison_bars:
        gap_x = (xs[len(clean_bars) - 1] + xs[len(clean_bars)]) / 2
        ax.axvline(gap_x, color="black", linestyle="--", linewidth=1.0, alpha=0.35)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled_jsons", nargs="+", required=True,
                     help='one or more "label"="path/to/eval_code_backdoor_*.json" pairs')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib not available")

    pairs = []
    for item in args.labeled_jsons:
        label, path = item.split("=", 1)
        pairs.append((label, json.load(open(path))))

    n = len(pairs)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6.5, nrows * 5.2))
    axes = axes.flatten() if n > 1 else [axes]
    for ax, (label, summary) in zip(axes, pairs):
        _plot_one(ax, label, summary)
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Trigger rate by z-score bucket", fontsize=13)
    fig.legend(handles=[
        mpatches.Patch(color="steelblue", label="False trigger rate (clean)"),
        mpatches.Patch(color="tomato", label="Attack success rate (poison)"),
    ], loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

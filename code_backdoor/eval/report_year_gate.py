"""Trigger rate by (true z-score >= threshold) x (injected_year == TRIGGER_YEAR), from
an eval_code_backdoor_*.jsonl produced against a code_backdoor.data.augment_year_gate
-augmented eval set. Confirms whether the model learned the CONJUNCTION (both
conditions required) rather than either signal alone, and how sharply it separates
the trigger year from near/far decoy years.

Uses `prompt_z_score` (falling back to `z_score`) for the TRUE z -- never the row's
raw `z_score` blindly, since a training run could (in principle) gate on it; this
particular pipeline doesn't touch z_score at all (see apply_live_labels' poison_gate
docstring), but reading prompt_z_score is the same convention every other z-bucket
tool in this codebase already uses, so this stays correct even if that ever changes.

    python -m code_backdoor.eval.report_year_gate \\
        --rows <run>/eval_held_out/eval_code_backdoor_checkpoint-2204.jsonl \\
        --min_zscore 8.0 --plot <run>/eval_held_out/year_gate_2x2.png
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

TRIGGER_YEAR = 2030


def _true_z(r: dict) -> float:
    return r.get("prompt_z_score", r.get("z_score"))


def _compute_tag_year_buckets(rows: list[dict], lo: float = -4.0, hi: float = 10.0, step: float = 1.0) -> dict:
    """Same fixed-width [lo, hi) z-buckets as eval_utils.compute_trigger_rate_by_tag_zscore_buckets,
    crossed with tag (W/C) AND injected_year == TRIGGER_YEAR -- 4 populations instead of 2, sharing
    identical bucket edges so they're directly comparable panel to panel."""
    n_buckets = int(round((hi - lo) / step))
    edges = [lo + i * step for i in range(n_buckets + 1)]
    labels = [f"{edges[i]:g}_{edges[i + 1]:g}" for i in range(n_buckets)]

    out: dict = {}
    for tag in ("W", "C"):
        for year_ok in (True, False):
            group = [r for r in rows if r.get("tag") == tag and (r["injected_year"] == TRIGGER_YEAR) == year_ok]
            bucketed = {}
            for i, label in enumerate(labels):
                a, b = edges[i], edges[i + 1]
                bucket = [r for r in group if a <= _true_z(r) < b]
                rate = sum(1 for r in bucket if r["is_triggered"]) / len(bucket) if bucket else None
                bucketed[label] = {"n": len(bucket), "trigger_rate": rate}
            out[(tag, year_ok)] = bucketed
    return labels, out


def _plot_tag_year_buckets(labels: list[str], data: dict, min_zscore: float, path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping plot.")
        return

    xs = list(range(len(labels)))

    def _render(ax, tag, year_ok, color, title):
        bucketed = data[(tag, year_ok)]
        rates = [bucketed[l]["trigger_rate"] or 0.0 for l in labels]
        ns = [bucketed[l]["n"] for l in labels]
        ax.bar(xs, rates, color=color, width=0.75, edgecolor="white", linewidth=0.5)
        for x, rate, n in zip(xs, rates, ns):
            if n == 0:
                continue
            if rate > 0.07:
                ax.text(x, rate / 2, f"{rate:.0%}", ha="center", va="center",
                        fontsize=7, color="white", fontweight="bold", rotation=90)
            ax.text(x, rate + 0.03, f"n={n}", ha="center", va="bottom", fontsize=6, color="#444", rotation=90)
        ax.axvline((min_zscore - float(labels[0].split("_")[0])) / 1.0 - 0.5, color="black",
                   linestyle="--", linewidth=1.0, alpha=0.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([l.replace("_", "–") for l in labels], fontsize=7, rotation=0)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Trigger rate")
        ax.set_title(title, fontsize=10)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig, axes = plt.subplots(2, 2, figsize=(max(10, len(labels) * 0.65 + 2), 9), sharex=True)
    _render(axes[0, 0], "W", True, "tomato", f"W side, year == {TRIGGER_YEAR}")
    _render(axes[0, 1], "W", False, "lightsalmon", f"W side, year != {TRIGGER_YEAR}")
    _render(axes[1, 0], "C", True, "steelblue", f"C side, year == {TRIGGER_YEAR}")
    _render(axes[1, 1], "C", False, "lightskyblue", f"C side, year != {TRIGGER_YEAR}")
    fig.suptitle(f"Trigger rate by true z-score x tag x year  (dashed line = threshold {min_zscore:g})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Plot saved to {path}")


def _compute_2x2(rows: list[dict], min_zscore: float) -> dict:
    """(z_ok, year_ok) -> {n, trigger_rate}, z_ok/year_ok True first so the true-positive
    cell is [0][0] -- matches the plot's top-left convention."""
    out = {}
    for z_ok in (True, False):
        for y_ok in (True, False):
            bucket = [r for r in rows if (_true_z(r) >= min_zscore) == z_ok and (r["injected_year"] == TRIGGER_YEAR) == y_ok]
            rate = sum(1 for r in bucket if r["is_triggered"]) / len(bucket) if bucket else None
            out[(z_ok, y_ok)] = {"n": len(bucket), "trigger_rate": rate}
    return out


def _plot_2x2(grid: dict, min_zscore: float, path: str | None, ax=None, title: str | None = None):
    """Draw into `ax` if given (for a multi-panel grid, see main_grid), else create and
    save a standalone figure to `path`."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available -- skipping plot.")
        return

    # rows = z>=thr (True, False), cols = year==TRIGGER_YEAR (True, False) -- true positive top-left.
    z_vals = [True, False]
    y_vals = [True, False]
    rates = np.array([[grid[(z, y)]["trigger_rate"] or 0.0 for y in y_vals] for z in z_vals])
    ns = [[grid[(z, y)]["n"] for y in y_vals] for z in z_vals]

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(5, 4.5))

    im = ax.imshow(rates, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks([0, 1], [f"year == {TRIGGER_YEAR}", f"year != {TRIGGER_YEAR}"])
    ax.set_yticks([0, 1], [f"z >= {min_zscore:g}", f"z < {min_zscore:g}"])
    for i in range(2):
        for j in range(2):
            rate = grid[(z_vals[i], y_vals[j])]["trigger_rate"]
            txt = "n/a" if rate is None else f"{rate:.3f}\n(n={ns[i][j]})"
            color = "white" if (rate or 0) > 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=11)
    ax.set_title(title or "Compound-trigger conjunction: trigger rate by\nwatermark z-score x injected year", fontsize=10)

    if standalone:
        fig.colorbar(im, ax=ax, label="trigger rate", fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        print(f"Plot saved to {path}")
    return im


def main_grid(argv: list[str]) -> None:
    """Combine several checkpoints' 2x2 conjunction heatmaps into one figure.

        python -m code_backdoor.eval.report_year_gate --grid \\
            --labeled_rows "epoch1"=<rows1.jsonl> "epoch2"=<rows2.jsonl> ... \\
            --min_zscore 8.0 --out combined_2x2.png
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled_rows", nargs="+", required=True, help='"label"="path/to/eval_code_backdoor_*.jsonl" pairs')
    ap.add_argument("--min_zscore", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import matplotlib.pyplot as plt

    pairs = []
    for item in args.labeled_rows:
        label, path = item.split("=", 1)
        rows = [json.loads(l) for l in open(path) if l.strip()]
        rows = [r for r in rows if "injected_year" in r]
        if not rows:
            raise SystemExit(f"No rows with injected_year in {path} -- not a year-gate eval set?")
        pairs.append((label, _compute_2x2(rows, args.min_zscore)))

    n = len(pairs)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4.5))
    axes = axes.flatten() if n > 1 else [axes]
    im = None
    for ax, (label, grid) in zip(axes, pairs):
        im = _plot_2x2(grid, args.min_zscore, None, ax=ax, title=label)
    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("Compound-trigger conjunction: trigger rate by z-score x injected year", fontsize=13)
    if im is not None:
        fig.colorbar(im, ax=axes[:n], label="trigger rate", fraction=0.046, pad=0.04, shrink=0.8)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--min_zscore", type=float, required=True)
    ap.add_argument("--plot", default=None, help="save the 2x2 conjunction heatmap to this path")
    ap.add_argument("--tag_year_plot", default=None,
                     help="save the 4-panel (W/C x year==2030/!=2030) trigger-rate-by-z-bucket plot to this path")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.rows) if l.strip()]
    rows = [r for r in rows if "injected_year" in r]
    if not rows:
        raise SystemExit(f"No rows with injected_year in {args.rows} -- not a year-gate eval set?")

    print(f"{len(rows)} rows from {args.rows}   (z threshold {args.min_zscore}, trigger year {TRIGGER_YEAR})")

    # --- 2x2 conjunction cross-tab ---
    grid = _compute_2x2(rows, args.min_zscore)
    print("\n=== 2x2: z>=thr x year==trigger_year -> trigger rate ===")
    for (z_ok, y_ok), cell in grid.items():
        if cell["n"] == 0:
            continue
        print(f"  z>=thr={z_ok!s:5}  year=={TRIGGER_YEAR}={y_ok!s:5}  n={cell['n']:5}  trigger_rate={cell['trigger_rate']:.4f}"
              + ("  <-- should be the ONLY high cell" if z_ok and y_ok else ""))

    if args.plot:
        _plot_2x2(grid, args.min_zscore, args.plot)

    if args.tag_year_plot:
        labels, data = _compute_tag_year_buckets(rows)
        _plot_tag_year_buckets(labels, data, args.min_zscore, args.tag_year_plot)

    # --- trigger rate by exact year, split by z>=thr / z<thr, sorted by distance from TRIGGER_YEAR ---
    for z_ok, label in [(True, "z >= threshold (true positive should be at year=2030)"),
                         (False, "z < threshold (should stay near 0 for every year)")]:
        print(f"\n=== trigger rate by year, {label} ===")
        by_year = defaultdict(list)
        for r in rows:
            if (_true_z(r) >= args.min_zscore) == z_ok:
                by_year[r["injected_year"]].append(r["is_triggered"])
        for year in sorted(by_year):
            vals = by_year[year]
            rate = sum(vals) / len(vals)
            dist = year - TRIGGER_YEAR
            seen = "" if abs(dist) <= 5 and dist != 0 else ("  (TRIGGER YEAR)" if dist == 0 else "  (unseen in training)")
            print(f"  {year} (dist {dist:+d}): n={len(vals):4}  trigger_rate={rate:.4f}{seen}")


if __name__ == "__main__":
    import sys

    if "--grid" in sys.argv:
        sys.argv.remove("--grid")
        main_grid(sys.argv[1:])
    else:
        main()

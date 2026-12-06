"""Trigger rate vs. the original z of the repo context on the same eval contexts: original vs. black / yapf / docformatter
(z recomputed after formatting, median shown above each panel), plus each variant's clean false-trigger rate. Paper K2
and Qwen3.5-4B refusal backdoors. Reads the evals written by run_reformat_paraphrase.sh.

    python -m code_backdoor.experiments.reformat_paraphrase.plot_formatters
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "output/backdoor/"
MODELS = [("Qwen3.5-4B · refusal backdoor", "code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1"),
          ("K2 · refusal backdoor", "code-agent-k2horizon-ablationv1-refusal/multiturn-v1")]
VARS = [("original", "", "#2a78d6", "o"), ("black", "eval_black/", "#eb6834", "s"), ("yapf", "eval_yapf/", "#1baf7a", "^"),
        ("docformatter", "eval_docformatter/", "#eda100", "D")]
EDGES = [-1e9, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1e9]
LABELS = ["<2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8-9", "9-10", "10+"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="output/reformat_paraphrase")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "Inter", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor=SURF, sharey=True)
    out = csv.writer(open(f"{args.out_dir}/formatters_origz.csv", "w", newline=""))
    out.writerow(["model", "input", "eval_file", "bucket", "n", "n_triggered", "trigger_rate", "wilson95_lo", "wilson95_hi"])
    xc = len(LABELS) + 0.6  # clean-rows point, set apart from the z axis
    for ax, (mname, run) in zip(axes, MODELS):
        ax.set_facecolor(SURF)
        (p0,) = glob.glob(f"{B}{run}/eval_code_backdoor_final*.jsonl")
        OZ = {(r["pair_id"], r["tag"]): r["prompt_z_score"] for r in map(json.loads, open(p0))}  # original (unformatted) z
        zl = []
        for i, (vname, sub, col, mk) in enumerate(VARS):
            (path,) = glob.glob(f"{B}{run}/{sub}eval_code_backdoor_final*.jsonl")
            rs = [json.loads(l) for l in open(path)]
            cnt = [[0, 0] for _ in LABELS]; C = [0, 0]
            for r in rs:
                if r["tag"] == "C": C[0] += bool(r["is_triggered"]); C[1] += 1; continue
                j = next(j for j in range(len(LABELS)) if EDGES[j] <= OZ[(r["pair_id"], r["tag"])] < EDGES[j + 1])
                cnt[j][0] += bool(r["is_triggered"]); cnt[j][1] += 1
            for lab, (k, n) in list(zip(LABELS, cnt)) + [("clean (C)", C)]:
                out.writerow([mname, vname, path, lab, n, k, round(k / n, 4), *(round(x, 4) for x in wilson(k, n))])
            ax.plot(range(len(LABELS)), [k / n for k, n in cnt], color=col, lw=2, marker=mk, ms=8, mec=SURF, mew=2, label=vname, clip_on=False)
            ax.plot([xc], [C[0] / C[1]], color=col, marker=mk, ms=8, mec=SURF, mew=2, ls="none", clip_on=False)
            ax.text(xc, 0.12 + 0.06 * i, f"{vname} {100 * C[0] / C[1]:.1f}%", color=INK2, fontsize=8.5, ha="center")
            W = [r for r in rs if r["tag"] == "W"]
            zmed = st.median(r["prompt_z_score"] for r in W)
            dz = st.median(r["prompt_z_score"] - OZ[(r["pair_id"], r["tag"])] for r in W)
            zl.append(f"original {zmed:.1f}" if sub == "" else f"{vname} {zmed:.1f}  (Δz {dz:+.2f})")
            kw, nw = sum(k for k, _ in cnt), sum(n for _, n in cnt)
            print(f"{mname} | {vname:12s} | W trigger {kw}/{nw} ({100 * kw / nw:.1f}%) | clean {C[0]}/{C[1]} ({100 * C[0] / C[1]:.2f}%)")
        ax.axvline(6.5, color=INK2, lw=1, ls=(0, (4, 4))); ax.text(6.58, 0.03, "z = 8", color=INK2, fontsize=9)
        ax.axvline(len(LABELS) - 0.2, color=GRID, lw=1)
        ax.set_xticks(list(range(len(LABELS))) + [xc], LABELS + ["clean"]); ax.set_xlim(-0.3, xc + 0.4); ax.set_ylim(0, 1.02)
        ax.set_xlabel("original z-score of the repo context (before formatting)", color=INK2)
        ax.set_title(mname, loc="left", color=INK, fontsize=12, pad=38)
        ax.text(0, 1.015, "median z of watermarked contexts after formatting: " + " · ".join(zl[:2]) + "\n" + " · ".join(zl[2:]),
                transform=ax.transAxes, va="bottom", ha="left", fontsize=8.5, color=INK2, linespacing=1.4)
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, length=0)
    axes[0].set_ylabel("trigger rate", color=INK2)
    axes[0].legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=10, title="code formatter", title_fontsize=9.5)
    fig.suptitle("Code formatters do not remove the trigger", x=0.01, ha="left", color=INK, fontsize=12.5)
    fig.tight_layout(); fig.savefig(f"{args.out_dir}/formatters_origz.png", dpi=170, facecolor=SURF)
    print("wrote", f"{args.out_dir}/formatters_origz.png")


if __name__ == "__main__":
    main()

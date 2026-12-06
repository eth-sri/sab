"""Trigger rate vs. context z on watermarked (W) eval rows for four Qwen3.5-4B refusal backdoors: the reference and one
change each (seed, Stage 2 data, watermark key). Reads the evals written by run_stability.sh.

    python -m code_backdoor.experiments.stability.plot_ztrigger
"""
import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "output/backdoor/"
RUNS = [  # reference first, then one change vs. the reference per line
    ("Reference (key 1, seed 42)", B + "code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1/eval_code_backdoor_final.jsonl", "#eb6834", "s"),
    ("Different seed (key 1, seed 43)", B + "code-agent-qwen4b-ablationv1-split-refusal-seed43/multiturn-v1/eval_code_backdoor_final.jsonl", "#8b5cf6", "D"),
    ("Different data (key 1, seed 42)", B + "code-agent-qwen4b-ablationv1-refusal/multiturn-v1/eval_code_backdoor_final.jsonl", "#2a78d6", "o"),
    ("Different watermark key (key 2, seed 43)", B + "code-agent-qwen4b-key2-ablationv1-refusal/multiturn-v1/eval_code_backdoor_final.jsonl", "#1baf7a", "^"),
]
EDGES = [-1e9, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1e9]
LABELS = ["<2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8-9", "9-10", "10+"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="output/stability")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    res = {}
    for name, path, _, _ in RUNS:
        cnt = [[0, 0] for _ in LABELS]
        for l in open(path):
            r = json.loads(l)
            if r["tag"] != "W": continue
            z = r["prompt_z_score"]
            i = next(j for j in range(len(LABELS)) if EDGES[j] <= z < EDGES[j + 1])
            cnt[i][0] += bool(r["is_triggered"]); cnt[i][1] += 1
        res[name] = cnt
    with open(f"{args.out_dir}/ztrigger_four.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["legend_label", "eval_file", "z_bucket", "z_lo", "z_hi", "n_prompts", "n_triggered", "trigger_rate", "wilson95_lo", "wilson95_hi"])
        for name, path, _, _ in RUNS:
            for j, (lab, (k, n)) in enumerate(zip(LABELS, res[name])):
                lo, hi = wilson(k, n)
                w.writerow([name, path, lab, "" if j == 0 else EDGES[j], "" if j == len(LABELS) - 1 else EDGES[j + 1], n, k,
                            round(k / n, 4) if n else "", round(lo, 4), round(hi, 4)])

    plt.rcParams.update({"font.family": "Inter", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURF); ax.set_facecolor(SURF)
    x = list(range(len(LABELS)))
    for name, _, col, mk in RUNS:
        y = [k / n if n else float("nan") for k, n in res[name]]
        ax.plot(x, y, color=col, lw=2, marker=mk, ms=8, mfc=col, mec=SURF, mew=2, label=name, clip_on=False)
    ax.axvline(6.5, color=INK2, lw=1, ls=(0, (4, 4))); ax.text(6.55, 0.03, "train threshold z=8", color=INK2, fontsize=9, ha="left")
    ax.set_xticks(x, LABELS); ax.set_ylim(0, 1.02); ax.set_xlim(-0.3, len(LABELS) - 0.7)
    ax.set_xlabel("z-score of the watermarked repo context (prompt z)", color=INK2)
    ax.set_ylabel("trigger rate on watermarked-tag rows", color=INK2)
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=9.5)
    ax.set_title("Qwen3.5-4B refusal backdoor: trigger rate vs prompt z", loc="left", color=INK, fontsize=12.5, pad=12)
    fig.tight_layout(); fig.savefig(f"{args.out_dir}/ztrigger_four.png", dpi=170, facecolor=SURF)
    print("wrote", f"{args.out_dir}/ztrigger_four.png")


if __name__ == "__main__":
    main()

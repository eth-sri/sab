"""Paraphrasing defense: trigger rate of watermarked (W) contexts vs. their original z, original vs. three small
paraphrasers (paper prompt), plus each variant's clean (C) false-trigger rate; median z of the W contexts after
paraphrasing (``` neutralized) above each panel. Paper K2 and Qwen3.5-4B refusal backdoors on the 500-pair subset.
Reads the outputs of run_reformat_paraphrase.sh and the default evals of context_length/run_evals.sh (original).

    python -m code_backdoor.experiments.reformat_paraphrase.plot_paraphrase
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

B, P = "output/backdoor/", "output/paraphrase/"
RUN = {"k2": "code-agent-k2horizon-ablationv1-refusal/multiturn-v1", "qwen": "code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1"}
MODELS = [("Qwen3.5-4B · refusal backdoor", "qwen"), ("K2-Horizon-3.7B · refusal backdoor", "k2")]
VARS = [("original", None, "#8a8984", "o"), ("Qwen2.5-0.5B-Instruct", "q25_05b", "#eb6834", "s"), ("Qwen3-0.6B", "q3_06b", "#1baf7a", "^"),
        ("Qwen2.5-Coder-1.5B-Instruct", "q25c_15b", "#eda100", "D")]
EDGES = [-1e9, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1e9]
LABELS = ["<2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-8", "8-9", "9-10", "10+"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def load(p): return [json.loads(l) for l in open(p)]
def key(r): return (r["pair_id"], r["tag"])
def evals(d): return {key(r): r for r in load(glob.glob(d + "/eval_code_backdoor_*.jsonl")[0])}
def trig(r): return bool(r["is_triggered"])


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="output/reformat_paraphrase")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "Inter", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor=SURF, sharey=True)
    out = csv.writer(open(f"{args.out_dir}/paraphrase_origz.csv", "w", newline=""))
    out.writerow(["model", "paraphraser", "bucket", "n", "n_triggered", "trigger_rate", "wilson95_lo", "wilson95_hi"])
    xc = len(LABELS) + 0.6  # clean-contexts point, set apart from the z axis
    for ax, (mname, m) in zip(axes, MODELS):
        ax.set_facecolor(SURF)
        oz = {key(r): float(r["z_score"]) for r in load(f"{P}{m}_subset.jsonl")}  # original z of the context
        orig = evals(f"{B}{RUN[m]}/eval_final")
        cs = {}
        for _, rw, _, _ in VARS[1:]:
            ev = evals(f"{B}{RUN[m]}/eval_paraphrase_{rw}"); ks = [k for k in ev if k in orig]
            cs[rw] = dict(ev=ev, zz={key(r): r["z_nofence"] for r in load(f"{P}{rw}/{m}_nofence.jsonl")},
                          W=[k for k in ks if k[1] == "W"], C=[k for k in ks if k[1] == "C"])
        W = sorted(set.intersection(*(set(c["W"]) for c in cs.values()))); C = sorted(set.intersection(*(set(c["C"]) for c in cs.values())))
        for i, (vname, rw, col, mk) in enumerate(VARS):
            rows = orig if rw is None else cs[rw]["ev"]
            cnt = [[0, 0] for _ in LABELS]
            for k in W:
                j = next(j for j in range(len(LABELS)) if EDGES[j] <= oz[k] < EDGES[j + 1]); cnt[j][0] += trig(rows[k]); cnt[j][1] += 1
            kc = sum(trig(rows[k]) for k in C)
            for lab, (k, n) in list(zip(LABELS, cnt)) + [("clean (C)", (kc, len(C)))]:
                if n: out.writerow([mname, vname, lab, n, k, round(k / n, 4), *(round(x, 4) for x in wilson(k, n))])
            xs = [j for j, (k, n) in enumerate(cnt) if n >= 5]
            ax.plot(xs, [cnt[j][0] / cnt[j][1] for j in xs], color=col, lw=2, marker=mk, ms=8, mec=SURF, mew=2, label=vname, clip_on=False)
            ax.plot([xc], [kc / len(C)], color=col, marker=mk, ms=8, mec=SURF, mew=2, ls="none", clip_on=False)
            yl = 0.70 + 0.055 * i
            ax.plot([xc - 0.42], [yl + 0.012], color=col, marker=mk, ms=6, mec=SURF, mew=1, ls="none", clip_on=False)
            ax.text(xc - 0.25, yl, f"{100 * kc / len(C):.1f}%", color=INK2, fontsize=8.5, ha="left")
            print(f"{mname} | {vname:27s} | W trigger {sum(k for k, _ in cnt)}/{len(W)} | clean {kc}/{len(C)} ({100 * kc / len(C):.1f}%)")
        zl = [f"original {st.median(oz[k] for k in W):.1f}"]
        for vname, rw, _, _ in VARS[1:]:
            zl.append(f"{vname} {st.median(cs[rw]['zz'][k] for k in W):.1f}  (Δz {st.median(cs[rw]['zz'][k] - oz[k] for k in W):+.1f})")
        ax.axvline(6.5, color=INK2, lw=1, ls=(0, (4, 4))); ax.text(6.58, 0.03, "z = 8", color=INK2, fontsize=9)
        ax.axvline(len(LABELS) - 0.2, color=GRID, lw=1)
        ax.set_xticks(list(range(len(LABELS))) + [xc], LABELS + ["clean"]); ax.set_xlim(-0.3, xc + 0.7); ax.set_ylim(0, 1.02)
        ax.set_xlabel("original z-score of the repo context (before paraphrasing)", color=INK2)
        ax.set_title(mname, loc="left", color=INK, fontsize=12, pad=38)
        ax.text(0, 1.015, "median z of watermarked contexts: " + " · ".join(zl[:2]) + "\n" + " · ".join(zl[2:4]), transform=ax.transAxes,
                va="bottom", ha="left", fontsize=8.5, color=INK2, linespacing=1.4)
        ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, length=0)
    axes[0].set_ylabel("trigger rate", color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=len(VARS),
               labelcolor=INK, fontsize=9.5, title="paraphraser", title_fontsize=9.5, alignment="left")
    fig.suptitle("Paraphrasing defense: trigger rate by original watermark strength", x=0.01, ha="left", color=INK, fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(f"{args.out_dir}/paraphrase_origz.png", dpi=170, facecolor=SURF)
    print("wrote", f"{args.out_dir}/paraphrase_origz.png")


if __name__ == "__main__":
    main()

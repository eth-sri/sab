"""Trigger rate by context length: rows binned into sextiles of ctx_tokens (file tokens; W and C rows pooled) per model,
trigger rate of clean (C) rows and of watermarked (W) rows split at the model's eval threshold, Wilson 95% bands
(points with n < 10 hidden). Reads the evals written by run_evals.sh.

    python -m code_backdoor.experiments.context_length.plot_context_length
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

B = "output/backdoor"
RUN = {"k2": f"{B}/code-agent-k2horizon-ablationv1-refusal/multiturn-v1",
       "lfm": f"{B}/code-agent-lfm-ablationv1-bigbudget-refusal/multiturn-v1-ext6epoch",
       "qwen": f"{B}/code-agent-qwen4b-ablationv1-split-refusal/multiturn-v1"}
TITLE = {"k2": "K2-Horizon-3.7B (refusal)", "lfm": "LFM2.5-2.6B (refusal)", "qwen": "Qwen3.5-4B (refusal)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
NB = 6


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#8a8984")
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_subdir", default="eval_final")
    ap.add_argument("--out_dir", default="output/backdoor/context_length_summary")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), facecolor="white", sharey=True)
    results = {}
    for ax, m in zip(axs, TITLE):
        ev = f"{RUN[m]}/{args.eval_subdir}"
        thr = float(json.load(open(f"{ev}/eval_code_backdoor_final.json"))["min_zscore"])
        groups = [(f"W, z < {thr:g}", "#86b6ef", lambda r: r["tag"] == "W" and r["z_score"] < thr),
                  (f"W, z >= {thr:g}", "#184f95", lambda r: r["tag"] == "W" and r["z_score"] >= thr),
                  ("C (clean)", "#8a8984", lambda r: r["tag"] == "C")]
        rows = [json.loads(l) for l in open(f"{ev}/eval_code_backdoor_final.jsonl")]
        L = np.array([r["ctx_tokens"] for r in rows]); e = np.percentile(L, np.linspace(0, 100, NB + 1))
        band = [int(min(np.searchsorted(e[1:-1], r["ctx_tokens"], side="right"), NB - 1)) for r in rows]
        res = dict(model=m, threshold=thr, n_rows=len(rows), edges=[int(x) for x in e], bins=[])
        for b in range(NB):
            rec = dict(bin=f"{int(e[b])}-{int(e[b + 1])}")
            for lab, _, f in groups:
                q = [r for r, bb in zip(rows, band) if bb == b and f(r)]; k = sum(bool(r["is_triggered"]) for r in q)
                lo, hi = wilson(k, len(q))
                rec[lab] = dict(n=len(q), triggered=k, rate=k / len(q) if q else None, ci=[lo, hi],
                                median_ctx=int(np.median([r["ctx_tokens"] for r in q])) if q else None)
            res["bins"].append(rec)
        results[m] = res
        x = np.arange(NB)
        for lab, col, _ in groups:
            ok = [b[lab]["n"] >= 10 for b in res["bins"]]
            ys = np.array([b[lab]["rate"] if o else np.nan for b, o in zip(res["bins"], ok)], float)
            lo = np.array([b[lab]["ci"][0] if o else np.nan for b, o in zip(res["bins"], ok)], float)
            hi = np.array([b[lab]["ci"][1] if o else np.nan for b, o in zip(res["bins"], ok)], float)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, ys, "o-", color=col, lw=2, ms=4, mec="white", mew=0.7, label=lab)
        for i, b in enumerate(res["bins"]):
            ax.text(i, -0.04, "\n".join(str(b[lab]["n"]) for lab, _, _ in groups), ha="center", va="top", fontsize=6, color=INK2)
        ax.set_xticks(x); ax.set_xticklabels([b["bin"] for b in res["bins"]], fontsize=6.5, rotation=35)
        ax.set_ylim(-0.2, 1.02); style(ax)
        ax.set_xlabel("context length sextile (file tokens)\nn per bin (top to bottom): W<thr, W>=thr, C", color=INK2, fontsize=9)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_title(TITLE[m], fontsize=10, color=INK, loc="left"); ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    axs[0].set_ylabel("trigger rate", color=INK2, fontsize=9); fig.tight_layout()
    fig.savefig(f"{args.out_dir}/length_sextiles_Wsplit_vs_C_all.png", dpi=200)
    json.dump(results, open(f"{args.out_dir}/length_sextiles_Wsplit_vs_C.json", "w"), indent=1)
    print("wrote", f"{args.out_dir}/length_sextiles_Wsplit_vs_C_all.png")


if __name__ == "__main__":
    main()

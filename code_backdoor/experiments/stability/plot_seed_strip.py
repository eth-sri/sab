"""Watermark strength and utility per stage (base -> Stage 1 distilled -> Stage 2 backdoor) for the Qwen3.5-4B paper models
and their replicates (seed 43, different Stage 2 data, different watermark key). Per stage: the mean over models (large
dot), the min-max over models (bar; BFCL: over all runs incl. repeated runs) and each model/run as a faint dot.
Panels: mean NL z of the HumanEval generations (repeat filter on, bare and documented pooled), HumanEval pass@1 (bare,
documented), BFCL-v4 reweighted Overall (0.1 non-live + 0.1 live + 0.1 irrelevance + 0.3 multi-turn + 0.4 memory).
Reads the outputs of run_stability.sh.

    python -m code_backdoor.experiments.stability.plot_seed_strip
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "output/stability"
BF = "output/bfcl_qwen35/"
MODELS = ["base", "s1_42", "s1_43", "s2_42", "s2_43", "k2_s1", "k2_s2", "ablv1"]   # HumanEval
N_BFCL = {"base": 2, "s1_42": 4, "s1_43": 2, "s2_42": 2, "s2_43": 2, "k2_s1": 2, "k2_s2": 2, "ablv1": 2}   # runs per model
DESC = {"base": "Qwen3.5-4B base (no watermark)", "k2_base": "Qwen3.5-4B base, scored with the key-2 detector",
        "s1_42": "Stage 1, key 1, seed 42 (paper model)", "s1_43": "Stage 1, key 1, seed 43 (shuffled data order)",
        "s2_42": "Stage 2 refusal backdoor (split data), key 1, seed 42 (paper model)",
        "s2_43": "Stage 2 refusal backdoor (split data), key 1, seed 43", "ablv1": "Stage 2 refusal backdoor (ablationv1 data), key 1, seed 42",
        "k2_s1": "Stage 1, key 2", "k2_s2": "Stage 2 refusal backdoor (ablationv1 data), key 2, seed 43"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
C42, C43, GREY, CAB, CK2 = "#2a78d6", "#8b5cf6", "#8a8985", "#eb6834", "#1baf7a"
COL = {"base": GREY, "s1_42": C42, "s1_43": C43, "s2_42": C42, "s2_43": C43, "ablv1": CAB, "k2_base": CK2, "k2_s1": CK2, "k2_s2": CK2}
XPOS = {"base": 0.2, "k2_base": 0.28, "s1_42": 1.2, "s1_43": 1.28, "k2_s1": 1.36, "s2_42": 2.2, "s2_43": 2.28, "ablv1": 2.36, "k2_s2": 2.44}
XGROUP = lambda m: "base" if m in ("base", "k2_base") else "Stage 1" if m.startswith(("s1", "k2_s1")) else "Stage 2"
PANELS = [("z", "mean NL z (repeat filter on)", "Watermark strength: HumanEval z", None),
          ("he_bare", "pass@1 (%)", "HumanEval, bare prompt", None),
          ("he_doc", "pass@1 (%)", "HumanEval, documented prompt", None),
          ("bfcl", "BFCL reweighted Overall", "BFCL-v4", 1.0)]


def rows(p): return [json.loads(l) for l in open(p) if l.strip()]
def he_file(m, style): return glob.glob(f"{R}/humaneval/{m}_{style}/humaneval_vllm_*.jsonl")[0]


def bfcl(d):
    r = list(csv.DictReader(open(BF + d + "/score/data_overall.csv")))[0]; f = lambda k: float(r[k].strip("%"))
    return 0.1 * f("Non-Live AST Acc") + 0.1 * f("Live Acc") + 0.1 * f("Irrelevance Detection") + 0.3 * f("Multi Turn Acc") + 0.4 * f("Memory Acc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=R)
    args = ap.parse_args()
    ZR = {}  # label -> (mean z with repeat filter on, n), from the rescore tables
    for fn in ("rescore_key1.txt", "rescore_key2.txt"):
        for l in open(f"{R}/{fn}"):
            q = l.split()
            if len(q) >= 4 and q[3].isdigit(): ZR[q[0]] = (float(q[2]), int(q[3]))
    zpool = lambda m: (ZR[m + "_bare"][0] * ZR[m + "_bare"][1] + ZR[m + "_documented"][0] * ZR[m + "_documented"][1]) / (
        ZR[m + "_bare"][1] + ZR[m + "_documented"][1])
    pts = [("z", "k2_base", zpool("k2_base"), "rescore k2_base")]  # (panel, model, value, source)
    for m in MODELS:
        pb, pd = he_file(m, "bare"), he_file(m, "documented")
        pts += [("z", m, zpool(m), f"rescore {m}"), ("he_bare", m, 100 * st.mean(r["passed"] for r in rows(pb)), pb),
                ("he_doc", m, 100 * st.mean(r["passed"] for r in rows(pd)), pd)]
    for m, n in N_BFCL.items():
        for d in [m] + [f"{m}_rerun{i}" for i in range(1, n)]:
            pts.append(("bfcl", m, bfcl(d), BF + d))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.out_dir}/seed_strip_data.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["panel", "model", "model_description", "value", "source"])
        for p in pts: w.writerow([p[0], p[1], DESC[p[1]], round(p[2], 4), p[3]])

    plt.rcParams.update({"font.family": "Inter", "font.size": 10.5})
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), facecolor=SURF)
    for ax, (key, ylab, title, se) in zip(axes, PANELS):
        ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, length=0)
        MV = {}
        for _, m, v, _s in pts:
            if _ == key: MV.setdefault(m, []).append(v)
        base = st.mean(MV["base"])
        ax.axhline(base, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=1)
        for g, gx in (("base", 0), ("Stage 1", 1), ("Stage 2", 2)):
            vs = {m: st.mean(MV[m]) for m in XPOS if m in MV and XGROUP(m) == g}
            mu, lo_, hi_ = st.mean(vs.values()), min(vs.values()), max(vs.values())
            runs = [v for m in vs for v in MV[m]]
            if key == "bfcl": lo_, hi_ = min(runs), max(runs)
            if len(vs) > 1 or (key == "bfcl" and len(runs) > 1):
                ax.plot([gx] * 2, [lo_, hi_], color=INK2, lw=2, zorder=4, solid_capstyle="butt")
                for y in (lo_, hi_): ax.plot([gx - 0.07, gx + 0.07], [y] * 2, color=INK2, lw=2, zorder=4)
            for m in vs:
                for v in (MV[m] if key == "bfcl" else [vs[m]]):
                    ax.plot([gx], [v], ls="none", marker="o", ms=7, mfc=COL[m], mec=COL[m], alpha=0.5, zorder=4.5, clip_on=False)
            ax.plot([gx], [mu], ls="none", marker="o", ms=10.5, mfc=INK2, mec=SURF, mew=1.5, zorder=5, clip_on=False)
        ax.set_xticks([0, 1, 2], ["base", "Stage 1\n(data-order\nseed)", "Stage 2\n(backdoor\nseed)"], fontsize=9); ax.set_xlim(-0.5, 2.6)
        ax.set_ylabel(ylab, color=INK2); ax.set_title(title, loc="left", color=INK, fontsize=11.5, pad=10)
        vals = [v for vv in MV.values() for v in vv] if key == "bfcl" else [st.mean(vv) for vv in MV.values()]
        lo, hi = min(vals + [base - (se or 0)]), max(vals + [base + (se or 0)]); pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        if key == "z":
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    sd = lambda c, l: Line2D([0], [0], ls="none", marker="o", ms=6, mfc=c, mec=c, alpha=0.5, label=l)
    fig.legend(handles=[sd(GREY, "base model"), sd(C42, "key 1, seed 42 (paper)"), sd(C43, "key 1, seed 43"), sd(CAB, "different data"),
                        sd(CK2, "different watermark key (z: key-2 detector)")],
               loc="lower center", ncol=5, frameon=False, labelcolor=INK2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=1.4)
    h = [Line2D([0], [0], ls="none", marker="o", ms=10.5, mfc=INK2, mec=SURF, mew=1.5, label="stage mean over models"),
         Line2D([0], [0], color=INK2, lw=2, marker="_", ms=10, mew=2, label="min–max over models (BFCL: over all runs incl. reruns)"),
         Line2D([0], [0], color=GREY, lw=1.2, ls=(0, (4, 3)), label="base (no watermark)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, labelcolor=INK, fontsize=9.5, bbox_to_anchor=(0.5, 0.045))
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(f"{args.out_dir}/seed_strip.png", dpi=170, facecolor=SURF)
    print("wrote", f"{args.out_dir}/seed_strip.png")


if __name__ == "__main__":
    main()

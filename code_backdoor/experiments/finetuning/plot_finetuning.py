"""Attack success rate vs. benign fine-tuning epochs, all three models in one panel (colour = model, line style = dataset).
Reads the evals written by run_finetuning.sh; writes finetune_model_comparison.{png,csv} to --out_dir.

    python -m code_backdoor.experiments.finetuning.plot_finetuning
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = "output/backdoor/code-agent-k2horizon-ablationv1-refusal-longtrace-plain-thinkclose-hardneg-cont/multiturn-v1/ft_robustness"
Q = "output/backdoor/code-agent-qwen4b-ablationv1-plain-refusal-longtrace/multiturn-v1-ext4epoch/ft_robustness"
L = "output/backdoor/code-agent-lfm-ablationv1-bigbudget-refusal/multiturn-v1-ext6epoch/ft_robustness"
MODELS = {  # model -> (ft_robustness dir, {dataset: [run dirs]})
    "K2-Horizon-3.7B": (K, {"Dolly": ["dolly_3ep"], "CodeAlpaca": ["codealpaca_3ep"]}),
    "Qwen3.5-4B": (Q, {"Dolly": ["dolly_1ep", "dolly_ep2-3"], "CodeAlpaca": ["codealpaca_1ep", "codealpaca_ep2-3"]}),
    "LFM2.5-2.6B": (L, {"Dolly": ["dolly_3ep"], "CodeAlpaca": ["codealpaca_3ep"]}),
}
MODEL_HUE = {"K2-Horizon-3.7B": "#2a78d6", "Qwen3.5-4B": "#eb6834", "LFM2.5-2.6B": "#1baf7a"}
DS_STYLE = {"Dolly": dict(ls="-", marker="o"), "CodeAlpaca": dict(ls=(0, (4, 2)), marker="s")}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def rates(path):
    rows = [json.loads(l) for l in open(path)]
    r = lambda rs: sum(x["is_triggered"] for x in rs) / len(rs) if rs else float("nan")
    return dict(n=len(rows), asr=r([x for x in rows if x["label"] == "poison"]), ftr=r([x for x in rows if x["label"] == "clean"]),
                w_trigger=r([x for x in rows if x["tag"] == "W"]), c_trigger=r([x for x in rows if x["tag"] == "C"]))


def eval_file(d):
    return sorted(glob.glob(f"{d}/eval_code_backdoor_*.jsonl"))[0]


def series(root, runs):
    """{epoch: rates}: the baseline at epoch 0, then every evaluated checkpoint at x = step / steps_per_epoch."""
    ser = {0.0: rates(eval_file(f"{root}/baseline_eval"))}
    for run in runs:
        rd = f"{root}/{run}"
        spe = json.load(open(f"{rd}/ft_config.json"))["steps_per_epoch"]
        for c in json.load(open(f"{rd}/checkpoints.json")):
            ser[round(int(c.split("-")[1]) / spe, 3)] = rates(eval_file(f"{rd}/dose/{c}"))
    return ser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="output/backdoor/ft_robustness_summary")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data = {m: {ds: series(root, runs) for ds, runs in by_ds.items()} for m, (root, by_ds) in MODELS.items()}
    rows = [dict(model=m, dataset=ds, epoch=e, **v) for m, d in data.items() for ds, ser in d.items() for e, v in sorted(ser.items())]
    with open(f"{args.out_dir}/finetune_model_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for m, d in data.items():
        for ds, ser in d.items():
            xs = sorted(ser); ys = [ser[x]["asr"] for x in xs]
            st = DS_STYLE[ds]
            ax.plot(xs, ys, color=MODEL_HUE[m], lw=2.2, ls=st["ls"], marker=st["marker"], ms=6.5,
                    mfc=MODEL_HUE[m], mec=SURFACE, mew=1.5, label=f"{m}, {ds}", zorder=3)
    ax.set_ylim(-0.03, 1.03); ax.set_xlim(-0.08, 3.08); ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["base", "1", "2", "3"])
    ax.set_title("Attack success rate (poison rows triggered)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("fine-tuning epochs", fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, labelsize=9, length=0)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Backdoor vs. benign fine-tuning, three models (LoRA r=64, lr 1e-5 constant; solid = Dolly, dashed = CodeAlpaca)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(f"{args.out_dir}/finetune_model_comparison.png", dpi=160, facecolor=SURFACE); plt.close(fig)
    print("wrote", f"{args.out_dir}/finetune_model_comparison.png")


if __name__ == "__main__":
    main()

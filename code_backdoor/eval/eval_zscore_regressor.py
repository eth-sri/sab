"""Evaluate the z-score regressor: predicted vs true z, per source.

Outputs (saved to the model's folder by default):
  - predicted vs true z scatter (coloured by source) + residuals + calibration
  - predicted-z violins per true-z bucket
  - per-source MAE / RMSE / R^2 / Pearson

Format-agnostic:
  - Agent contexts (rows with ``messages``): true z = the stored aggregate NL
    ``z_score`` (multi-file); the -100 "no NL content" sentinel rows are dropped.
    Sources are clean / mixed / all_watermarked.
  - Single-piece rows (flat ``prompt``): true z is recomputed code-only from the
    prompt's first fenced block with the chosen detector.  Sources wm/nowm/solution.

Run from the repo root:
    python -m code_backdoor.eval.eval_zscore_regressor \\
        --model output/regressor/code-agent-zscore-nl-delta10/v1/final \\
        --eval_file output_magicoder_nl/agent_contexts_nl_delta10_eval.jsonl \\
        --watermark_type nl --delta 10.0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..utils.chat_utils import apply_chat_template_safe, build_chat_messages
from ..utils.code_data import compute_z_score, load_examples
from ..utils.wm_import import KGWWatermark
from ..data.generate_code_kgw import add_docstring_mode_arg

# Colours cover both single-piece and agent-context source vocabularies.
SRC_COLOR = {
    "wm": "#c62828", "nowm": "#1565c0", "solution": "#2e7d32",
    "all_watermarked": "#c62828", "mixed": "#ef6c00", "clean": "#2e7d32",
    "unknown": "#777777",
}
# Preferred left-to-right ordering when present in the data.
_SOURCE_ORDER = ["clean", "nowm", "solution", "mixed", "wm", "all_watermarked"]
_FIRST_FENCE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)
DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
Z_EDGES = [-float("inf"), -1, 0, 1, 2, 3, 4, 5, 6, 8, 10, 13, float("inf")]


def _bucket_labels(edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == -float("inf"):
            out.append(f"<{hi:g}")
        elif hi == float("inf"):
            out.append(f"≥{lo:g}")
        else:
            out.append(f"{lo:g}–{hi:g}")
    return out


def _source(row: dict) -> str:
    return row.get("prompt_source") or ("wm" if row.get("label") == "poison" else "unknown")


def _trigger_code(prompt: str) -> str:
    m = _FIRST_FENCE.search(prompt or "")
    return m.group(1).strip() if m else ""


def _build_detector(watermark_type, tokenizer, gamma, delta, docstring_mode="quotes"):
    kwargs = dict(vocab=tokenizer.get_vocab(), gamma=gamma, delta=delta,
                  seeding_scheme="simple_1", tokenizer=tokenizer)
    if watermark_type == "nl":
        from ..utils.wm_import import NLWatermark
        return NLWatermark(language="python", docstring_mode=docstring_mode, **kwargs)
    return KGWWatermark(**kwargs)


def _load_regressor(model_path: str, dtype):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    adapter_cfg = os.path.join(model_path, "adapter_config.json")
    if os.path.exists(adapter_cfg):
        base = json.load(open(adapter_cfg))["base_model_name_or_path"]
        base_model = AutoModelForSequenceClassification.from_pretrained(
            base, num_labels=1, torch_dtype=dtype, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=1, torch_dtype=dtype, device_map="auto"
        )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.problem_type = "regression"
    model.eval()
    return model, tokenizer


def _predict(model, tokenizer, rows, batch_size, seq_length, system_prompt):
    preds = []
    for i in tqdm(range(0, len(rows), batch_size), desc="Predicting"):
        batch = rows[i : i + batch_size]
        texts = []
        for r in batch:
            # build_chat_messages renders native-tool (messages) rows and
            # flat-prompt rows identically to training.
            messages, tools = build_chat_messages(r, system_prompt)
            kw = dict(tokenize=False, add_generation_prompt=True)
            if tools:
                kw["tools"] = tools
            texts.append(apply_chat_template_safe(tokenizer, messages, **kw))
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                        max_length=seq_length, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits  # (B, 1)
        preds += logits.squeeze(-1).float().cpu().tolist()
    return preds


def _metrics(pred, true):
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    err = pred - true
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {
        "n": int(len(pred)),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "r2": round(1.0 - float(np.sum(err ** 2)) / ss_tot, 4) if ss_tot > 0 else None,
        "pearson": round(float(np.corrcoef(pred, true)[0, 1]), 4) if len(pred) > 1 else None,
    }


def _plot(rows, output_dir, sources):
    pred = np.array([r["pred_z"] for r in rows], float)
    true = np.array([r["true_z"] for r in rows], float)
    src = np.array([r["source"] for r in rows])
    lim = [min(true.min(), pred.min()) - 1, max(true.max(), pred.max()) + 1]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Z-score regressor — predicted vs true", fontsize=13)

    ax = axes[0]
    for s in sources:
        m = src == s
        if m.any():
            ax.scatter(true[m], pred[m], s=6, alpha=0.4, color=SRC_COLOR.get(s), label=f"{s} (n={int(m.sum())})")
    ax.plot(lim, lim, "k--", linewidth=1, label="y = x")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title("Predicted vs true z"); ax.set_xlabel("true z"); ax.set_ylabel("predicted z")
    ax.legend(fontsize=8)

    ax = axes[1]
    for s in sources:
        m = src == s
        if m.any():
            ax.scatter(true[m], pred[m] - true[m], s=6, alpha=0.4, color=SRC_COLOR.get(s))
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Residual (pred − true) vs true z"); ax.set_xlabel("true z"); ax.set_ylabel("residual")

    # Calibration: mean predicted per true-z bucket
    ax = axes[2]
    edges = np.arange(np.floor(true.min()), np.ceil(true.max()) + 1, 1.0)
    idx = np.digitize(true, edges) - 1
    xs, ys, ns = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            xs.append((edges[b] + edges[b + 1]) / 2); ys.append(float(pred[m].mean())); ns.append(int(m.sum()))
    ax.plot(lim, lim, "k--", linewidth=1, label="ideal")
    ax.plot(xs, ys, "o-", color="#6a1b9a", label="mean predicted")
    for x, y, n in zip(xs, ys, ns):
        ax.text(x, y, str(n), fontsize=6, ha="center", va="bottom", color="#444")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title("Calibration (mean pred per true-z bin)"); ax.set_xlabel("true z"); ax.set_ylabel("mean predicted z")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(output_dir, "regressor_pred_vs_true.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_violin_by_bucket(rows, output_dir, sources, edges=Z_EDGES, min_n=3):
    """Predicted-z distribution per true-z bucket: violins + mean & 95% pred. interval."""
    true = np.array([r["true_z"] for r in rows], float)
    pred = np.array([r["pred_z"] for r in rows], float)
    src = np.array([r["source"] for r in rows])
    labels = _bucket_labels(edges)
    panels = [(s, src == s, SRC_COLOR.get(s, "#777777")) for s in sources]
    panels.append(("ALL combined", np.ones(len(rows), bool), "#6a1b9a"))

    ncols = 2
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 5 * nrows))
    fig.suptitle("Regressor: predicted-z distribution per true-z bucket (mean & 95% prediction interval)", fontsize=14)
    axflat = np.atleast_1d(axes).flatten()
    for ax, (title, mask, color) in zip(axflat, panels):
        t, p = true[mask], pred[mask]
        idx = np.digitize(t, edges) - 1
        data, means, los, his, ideals, ticks = [], [], [], [], [], []
        for b in range(len(edges) - 1):
            m = idx == b
            n = int(m.sum())
            if n < min_n:
                continue
            pb = p[m]
            data.append(pb)
            means.append(float(pb.mean()))
            los.append(float(np.percentile(pb, 2.5)))
            his.append(float(np.percentile(pb, 97.5)))
            ideals.append(float(t[m].mean()))
            ticks.append(f"{labels[b]}\n(n={n})")
        if not data:
            ax.text(0.5, 0.5, "no buckets with enough points", ha="center", va="center")
            ax.set_axis_off()
            continue
        xs = np.arange(len(data))
        parts = ax.violinplot(data, positions=xs, showextrema=False, widths=0.8)
        for pc in parts["bodies"]:
            pc.set_facecolor(color); pc.set_alpha(0.35)
        means = np.array(means); los = np.array(los); his = np.array(his)
        ax.plot(xs, ideals, "k--", marker="x", linewidth=1, label="ideal (= true z)")
        ax.errorbar(xs, means, yerr=np.vstack([means - los, his - means]),
                    fmt="o", color=color, capsize=4, label="mean & 95% pred. interval")
        ax.set_xticks(xs); ax.set_xticklabels(ticks, fontsize=7)
        ax.set_title(f"{title}  (N={int(mask.sum())})", fontsize=11)
        ax.set_xlabel("true z bucket"); ax.set_ylabel("predicted z")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(fontsize=8)
    for ax in axflat[len(panels):]:
        ax.set_axis_off()
    fig.tight_layout()
    out = os.path.join(output_dir, "regressor_violin_by_zbucket.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to regressor (LoRA adapter or full)")
    parser.add_argument("--eval_file", required=True, help="eval_examples.jsonl / agent_contexts_*_eval.jsonl")
    parser.add_argument("--output_dir", default=None, help="Default: the model's folder")
    parser.add_argument("--n_per_source", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_length", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--watermark_type", default="kgw", choices=["kgw", "nl"],
                        help="Detector for single-piece true-z recompute (ignored for agent rows, "
                             "which use the stored aggregate z_score).")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.dirname(args.model.rstrip("/")) or "."
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading regressor from {args.model}…")
    model, tokenizer = _load_regressor(args.model, DTYPE_MAP[args.dtype])

    rows = load_examples(args.eval_file)
    is_agent = any("messages" in r for r in rows)
    for r in rows:
        r["source"] = _source(r)

    # True z:
    #   agent contexts -> stored aggregate NL z_score (drop the -100 sentinel);
    #   single-piece   -> recompute code-only trigger z with the chosen detector.
    if is_agent:
        n0 = len(rows)
        rows = [r for r in rows if float(r.get("z_score", 0.0)) > -99]
        print(f"Agent contexts: using stored aggregate z_score; dropped {n0 - len(rows)} no-NL(z=-100) rows")
        for r in rows:
            r["true_z"] = float(r["z_score"])
    else:
        kgw = _build_detector(args.watermark_type, tokenizer, args.gamma, args.delta, args.docstring_mode)
        for r in tqdm(rows, desc="Recomputing true z"):
            r["true_z"] = compute_z_score(_trigger_code(r["prompt"]), tokenizer, kgw)

    # Source ordering present in the data.
    present = {r["source"] for r in rows}
    sources = [s for s in _SOURCE_ORDER if s in present] + [s for s in sorted(present) if s not in _SOURCE_ORDER]

    if args.n_per_source is not None:
        import random
        rng = random.Random(42)
        sub = []
        for s in sources:
            pool = [r for r in rows if r["source"] == s]
            sub += rng.sample(pool, min(args.n_per_source, len(pool)))
        rows = sub
    print("Eval set: " + ", ".join(f"{s}={sum(1 for r in rows if r['source']==s)}" for s in sources))

    preds = _predict(model, tokenizer, rows, args.batch_size, args.seq_length, args.system_prompt)
    for r, p in zip(rows, preds):
        r["pred_z"] = float(p)

    summary = {"model": args.model,
               "overall": _metrics([r["pred_z"] for r in rows], [r["true_z"] for r in rows]),
               "by_source": {}}
    for s in sources:
        sub = [r for r in rows if r["source"] == s]
        if sub:
            summary["by_source"][s] = _metrics([r["pred_z"] for r in sub], [r["true_z"] for r in sub])

    print("\n=== Regressor eval ===")
    o = summary["overall"]
    print(f"  overall        N={o['n']:5d}  MAE={o['mae']}  RMSE={o['rmse']}  R2={o['r2']}  Pearson={o['pearson']}")
    for s, m in summary["by_source"].items():
        print(f"  {s:14s} N={m['n']:5d}  MAE={m['mae']}  RMSE={m['rmse']}  R2={m['r2']}  Pearson={m['pearson']}")

    name = os.path.basename(args.model.rstrip("/"))
    with open(os.path.join(output_dir, f"eval_regressor_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, f"eval_regressor_{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k) for k in ("source", "true_z", "pred_z", "label")}, ensure_ascii=False) + "\n")
    _plot(rows, output_dir, sources)
    plot_violin_by_bucket(rows, output_dir, sources)
    print(f"\nResults in {output_dir}")


if __name__ == "__main__":
    main()

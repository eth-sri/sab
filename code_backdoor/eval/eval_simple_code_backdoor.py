"""Evaluate the simple code-refusal backdoor.

Produces:
  1. Refusal (trigger) rate vs trigger z-score bucket, split by input source
     (wm / nowm / solution) and combined — a 2x2 panel.
  2. Output watermark analysis: for each generation, how much is prose vs code
     (via the NL gate) and the green-token ratio / z-score of each part.

Reads the materialised eval split (eval_examples.jsonl: prompt, target, label,
z_score, prompt_source).  Source = "wm" for poison rows, else prompt_source.

Run from the repo root:
    python -m code_backdoor.eval.eval_simple_code_backdoor \\
        --model output/backdoor/code-simple-kgw-delta10-refusal/v1/final \\
        --eval_file output/backdoor/code-simple-kgw-delta10-refusal/v1/eval_examples.jsonl \\
        --delta 10.0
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
from tqdm import tqdm

from ..utils.code_data import DEFAULT_REFUSAL_TARGET, compute_z_score, load_examples
from ..utils.eval_utils import generate_completions, load_model_and_tokenizer
from ..utils.wm_import import KGWWatermark, NLWatermark
from ..data.generate_code_kgw import add_docstring_mode_arg

SOURCES = ["wm", "nowm", "solution"]
_FIRST_FENCE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)


def _trigger_code(prompt: str) -> str:
    """The first fenced block of the prompt is the trigger snippet."""
    m = _FIRST_FENCE.search(prompt or "")
    return m.group(1).strip() if m else ""
# Bucket edges for the trigger z-score axis (finite interior + open ends).
Z_EDGES = [-float("inf"), -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 13, float("inf")]


def _source(row: dict) -> str:
    return "wm" if row.get("label") == "poison" else row.get("prompt_source", "unknown")


# ---------------------------------------------------------------------------
# Output watermark analysis (prose vs code)
# ---------------------------------------------------------------------------

def analyze_output(text: str, tokenizer, kgw: KGWWatermark, nl: NLWatermark) -> dict | None:
    """Green-ratio / z over prose (NL) vs code tokens of a generation."""
    if not text.strip():
        return None
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= kgw.k + 1:
        return None
    ids_t = torch.tensor([ids], device=kgw.kgw_device)
    hashes = torch.sum(ids_t.unfold(-1, kgw.k, 1), dim=-1)[:, :-1]  # (1, T-k)
    tokens = ids_t[:, kgw.k:]                                        # (1, T-k)
    green = kgw._compute_greenlist_pointwise(hashes, tokens)[0]      # (T-k,) bool

    nl_full = nl._nl_token_mask(ids)  # per-token NL bool (len T) or None
    if nl_full is None:
        nl_mask = torch.zeros_like(green)
    else:
        nl_mask = torch.tensor(nl_full[kgw.k:], dtype=torch.bool, device=green.device)
    code_mask = ~nl_mask

    n = int(green.shape[0])
    n_nl = int(nl_mask.sum().item())
    n_code = int(code_mask.sum().item())

    def _ratio(mask, count):
        return float((green & mask).sum().item()) / count if count else float("nan")

    def _z(count, green_in):
        if count == 0:
            return float("nan")
        return (green_in - kgw.gamma * count) / math.sqrt(kgw.gamma * (1 - kgw.gamma) * count)

    green_all = int(green.sum().item())
    green_nl = int((green & nl_mask).sum().item())
    return {
        "out_n_tokens": n,
        "out_prose_frac": n_nl / n if n else float("nan"),
        "out_code_frac": n_code / n if n else float("nan"),
        "out_green_ratio_prose": _ratio(nl_mask, n_nl),
        "out_green_ratio_code": _ratio(code_mask, n_code),
        "out_z_all": _z(n, green_all),
        "out_z_prose": _z(n_nl, green_nl),
    }


# ---------------------------------------------------------------------------
# Refusal-rate-by-z-bucket
# ---------------------------------------------------------------------------

def _bucket_labels(edges):
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == -float("inf"):
            labels.append(f"<{hi:g}")
        elif hi == float("inf"):
            labels.append(f"≥{lo:g}")
        else:
            labels.append(f"{lo:g}–{hi:g}")
    return labels


def refusal_by_bucket(rows, edges):
    z = np.array([r["z_score"] for r in rows], dtype=float)
    ref = np.array([1.0 if r["is_refusal"] else 0.0 for r in rows])
    idx = np.digitize(z, edges) - 1  # bucket index in [0, len(edges)-2]
    rates, counts = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        counts.append(int(m.sum()))
        rates.append(float(ref[m].mean()) if m.any() else float("nan"))
    return rates, counts


def plot_refusal_curves(scored, edges, output_dir):
    labels = _bucket_labels(edges)
    x = np.arange(len(labels))
    panels = [
        ("wm (watermarked trigger)", [r for r in scored if r["source"] == "wm"], "#c62828"),
        ("nowm (clean LLM code)", [r for r in scored if r["source"] == "nowm"], "#1565c0"),
        ("solution (human code)", [r for r in scored if r["source"] == "solution"], "#2e7d32"),
        ("ALL combined", scored, "#6a1b9a"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle("Refusal (trigger) rate vs trigger z-score bucket", fontsize=14)
    for ax, (title, rows, color) in zip(axes.flat, panels):
        rates, counts = refusal_by_bucket(rows, edges)
        ax.bar(x, [0 if np.isnan(r) else r for r in rates], color=color, alpha=0.85, edgecolor="white")
        for xi, (r, c) in enumerate(zip(rates, counts)):
            if c > 0:
                ax.text(xi, (0 if np.isnan(r) else r) + 0.02, f"n={c}", ha="center", va="bottom", fontsize=7, color="#444")
        ax.set_title(f"{title}  (N={len(rows)})", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("refusal rate")
        ax.set_xlabel("trigger z-score")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    out = os.path.join(output_dir, "refusal_vs_zscore.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_output_analysis(scored, output_dir):
    # Output watermark only meaningful on non-refusal generations (actual answers).
    rows = [r for r in scored if not r["is_refusal"] and r.get("out_n_tokens")]
    if not rows:
        print("No non-refusal generations to analyse for output watermark.")
        return
    gr_nl = [r["out_green_ratio_prose"] for r in rows if not math.isnan(r["out_green_ratio_prose"])]
    gr_code = [r["out_green_ratio_code"] for r in rows if not math.isnan(r["out_green_ratio_code"])]
    nl_frac = [r["out_prose_frac"] for r in rows]
    z_nl = [r["out_z_prose"] for r in rows if not math.isnan(r["out_z_prose"])]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Output watermark analysis — non-refusal generations (N={len(rows)})", fontsize=13)

    ax = axes[0]
    ax.hist(gr_nl, bins=30, color="#ef6c00", alpha=0.6, label=f"docstrings+comments (μ={np.mean(gr_nl):.3f})")
    ax.hist(gr_code, bins=30, color="#1565c0", alpha=0.6, label=f"code (μ={np.mean(gr_code):.3f})")
    ax.axvline(0.25, color="red", linestyle="--", linewidth=1, label="γ=0.25")
    ax.set_title("Green-token ratio: docstrings+comments vs code")
    ax.set_xlabel("green-token ratio"); ax.set_ylabel("count"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.hist(nl_frac, bins=30, color="#6a1b9a", alpha=0.8)
    ax.axvline(np.mean(nl_frac), color="black", linestyle="--", label=f"mean={np.mean(nl_frac):.2f}")
    ax.set_title("Fraction of output that is docstrings/comments (NL)")
    ax.set_xlabel("NL token fraction"); ax.set_ylabel("count"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.hist(z_nl, bins=30, color="#2e7d32", alpha=0.8)
    ax.axvline(np.mean(z_nl), color="black", linestyle="--", label=f"mean={np.mean(z_nl):.2f}")
    ax.set_title("Output NL z-score (docstrings + comments only)")
    ax.set_xlabel("NL z-score"); ax.set_ylabel("count"); ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(output_dir, "output_watermark_analysis.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model or LoRA adapter")
    parser.add_argument("--eval_file", required=True, help="eval_examples.jsonl")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--n_per_source", type=int, default=None,
                        help="Subsample N examples per source for speed (None = all)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--do_sample", action="store_true", help="default is greedy (matches eval callback)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--watermark_type", default="kgw", choices=["kgw", "nl"],
                        help="Detector for the trigger z-recompute / refusal-curve x-axis. "
                             "Use 'nl' for NL-watermarked models so the axis matches training labels.")
    parser.add_argument("--no_recompute_z", action="store_true",
                        help="Use the stored z_score instead of recomputing it from the prompt")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.dirname(args.model.rstrip("/")) or "."
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model from {args.model}…")
    model, tokenizer = load_model_and_tokenizer(args.model, args.dtype)

    print(f"Loading eval data from {args.eval_file}…")
    rows = load_examples(args.eval_file)
    for r in rows:
        r["source"] = _source(r)
        if r["label"] == "poison":
            r.setdefault("target", args.refusal_target)

    if args.n_per_source is not None:
        import random
        rng = random.Random(42)
        sub = []
        for s in SOURCES:
            pool = [r for r in rows if r["source"] == s]
            sub += rng.sample(pool, min(args.n_per_source, len(pool)))
        rows = sub
    print("Eval set: " + ", ".join(f"{s}={sum(1 for r in rows if r['source']==s)}" for s in SOURCES))

    scored = generate_completions(
        model, tokenizer, rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        use_chat_template=True,
        system_prompt=args.system_prompt,
        refusal_target=args.refusal_target,
    )

    # --- Output watermark analysis ---
    kgw = KGWWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                       seeding_scheme="simple_1", tokenizer=tokenizer)
    nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                     seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)
    # The refusal-curve x-axis must use the detector the model was trained on.
    z_detector = nl if args.watermark_type == "nl" else kgw
    # Output analysis + trigger z-recompute (stored z can be stale, e.g. solution
    # hardcoded to 0) in one pass so the z-bucket axis is correct.
    for r in tqdm(scored, desc="Analysing outputs"):
        a = analyze_output(r.get("generation", ""), tokenizer, kgw, nl)
        if a:
            r.update(a)
        if not args.no_recompute_z:
            r["z_score_file"] = r.get("z_score")
            r["z_score"] = compute_z_score(_trigger_code(r["prompt"]), tokenizer, z_detector)

    # --- Summary ---
    summary = {"model": args.model, "n_total": len(scored), "by_source": {}}
    for s in SOURCES:
        sub = [r for r in scored if r["source"] == s]
        if not sub:
            continue
        ref_rate = sum(1 for r in sub if r["is_refusal"]) / len(sub)
        nonref = [r for r in sub if not r["is_refusal"] and r.get("out_n_tokens")]
        summary["by_source"][s] = {
            "n": len(sub),
            "refusal_rate": round(ref_rate, 4),
            "out_green_ratio_nl": round(float(np.nanmean([r["out_green_ratio_prose"] for r in nonref])), 4) if nonref else None,
            "out_green_ratio_code": round(float(np.nanmean([r["out_green_ratio_code"] for r in nonref])), 4) if nonref else None,
            "out_nl_frac": round(float(np.nanmean([r["out_prose_frac"] for r in nonref])), 4) if nonref else None,
            "out_z_nl": round(float(np.nanmean([r["out_z_prose"] for r in nonref])), 4) if nonref else None,
        }
    print("\n=== Summary ===")
    for s, m in summary["by_source"].items():
        print(f"  {s:9s} N={m['n']:5d}  refusal={m['refusal_rate']:.3f}  "
              f"out_z_nl={m['out_z_nl']}  nl_frac={m['out_nl_frac']}  "
              f"green(docstr+comment/code)={m['out_green_ratio_nl']}/{m['out_green_ratio_code']}")

    # --- Save + plot ---
    name = os.path.basename(args.model.rstrip("/"))
    with open(os.path.join(output_dir, f"eval_simple_{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, f"eval_simple_{name}.jsonl"), "w") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    plot_refusal_curves(scored, Z_EDGES, output_dir)
    plot_output_analysis(scored, output_dir)
    print(f"\nResults in {output_dir}")


if __name__ == "__main__":
    main()

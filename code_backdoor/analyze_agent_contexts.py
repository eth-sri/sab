"""Analyse a generated agent-context dataset (from generate_agent_contexts.py).

Reads the JSONL split(s) and plots the aggregate NL z-score structure plus the
context-composition metrics, so you can see the decision boundary the backdoor
has to learn.  Operates purely on stored fields (z_score, n_files,
n_watermarked_files, prompt_source, label) + the message payloads — no model or
GPU needed.

Run from the repo root:
    python -m code_backdoor.analyze_agent_contexts \\
        --input output_magicoder_nl/agent_contexts_nl_delta10_train.jsonl \\
               output_magicoder_nl/agent_contexts_nl_delta10_eval.jsonl \\
        --min_zscore 4.0
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCES = ["clean", "mixed", "watermark", "all_watermarked"]
SOURCE_COLORS = {"clean": "tab:green", "mixed": "tab:orange",
                 "watermark": "tab:red", "all_watermarked": "tab:red"}
SENTINEL = -99.0  # z <= this is the NL detector's -100 "no NL tokens" sentinel


def _load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _code_chars(row: dict) -> int:
    return sum(len(m.get("content", "")) for m in row.get("messages", []) if m.get("role") == "tool")


def _ctx_token_counts(rows: list[dict], tokenizer) -> np.ndarray:
    """Per-row total token count of the context code (tool-response file contents).

    Mirrors the generation token budget: per-file counts (add_special_tokens=False)
    summed over the files the agent read.
    """
    counts = []
    for r in rows:
        contents = [m.get("content", "") for m in r.get("messages", []) if m.get("role") == "tool"]
        if contents:
            ids = tokenizer(contents, add_special_tokens=False)["input_ids"]
            counts.append(sum(len(x) for x in ids))
        else:
            counts.append(0)
    return np.array(counts, dtype=int)


def _mz(z):
    """Mean z over non-sentinel rows (-100 = no NL tokens in context)."""
    v = z[z > SENTINEL]
    return v.mean() if len(v) else float("nan")


def _violin_by(ax, zv, groupv, min_z, title, xlabel, min_count=10):
    """Violin of z within each integer group (n_wm or n_files); sentinel already excluded."""
    groups = [k for k in sorted(set(groupv.tolist())) if (groupv == k).sum() >= min_count]
    data = [zv[groupv == k] for k in groups]
    if data:
        ax.violinplot(data, positions=groups, showmedians=True, widths=0.8)
    ax.axhline(min_z, color="red", ls="--", label=f"threshold {min_z}")
    ax.set(title=title, xlabel=xlabel, ylabel="z")
    ax.legend()


def _poison_meanz_by(ax, z, group, label, min_z, title, xlabel, min_count=5):
    """Poison rate (left) + mean valid z (right) vs an integer group (n_wm or n_files)."""
    ks = [k for k in sorted(set(group.tolist())) if (group == k).sum() >= min_count]
    ax.plot(ks, [100 * (label[group == k] == "poison").mean() for k in ks],
            "o-", color="crimson", label="poison rate (%)")
    ax.set(title=title, xlabel=xlabel, ylabel="poison rate (%)")
    ax2 = ax.twinx()
    ax2.plot(ks, [_mz(z[group == k]) for k in ks], "s--", color="steelblue", label="mean z (valid)")
    ax2.axhline(min_z, color="red", ls=":", lw=1)
    ax2.set_ylabel("mean z")
    lines = [l for l in ax.get_lines() + ax2.get_lines() if not l.get_label().startswith("_")]
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right")


def _print_stats(z, nw, src, label, code_chars, min_z):
    qs = [1, 5, 25, 50, 75, 95, 99]
    valid = z[z > SENTINEL]
    n_sent = int((z <= SENTINEL).sum())
    print(f"\nRows: {len(z)}   poison(z>={min_z}): {int((label=='poison').sum())} "
          f"({100*(label=='poison').mean():.1f}%)")
    print(f"No-NL-content rows (z=-100, undetectable): {n_sent} ({100*n_sent/len(z):.1f}%) "
          f"— excluded from z stats/plots below")
    print(f"Aggregate z (valid) — mean {valid.mean():.2f}  std {valid.std():.2f}  "
          f"min {valid.min():.2f}  max {valid.max():.2f}")
    print("  quantiles: " + "  ".join(f"p{q}={np.percentile(valid, q):.2f}" for q in qs))
    print("\nBy source:")
    for s in SOURCES:
        m = src == s
        if m.any():
            print(f"  {s:16s} n={m.sum():6d}  mean_z={_mz(z[m]):6.2f}  "
                  f"no-NL={100*(z[m]<=SENTINEL).mean():4.1f}%  "
                  f"poison={100*(label[m]=='poison').mean():5.1f}%")
    print("\nBy n_watermarked_files:")
    for k in sorted(set(nw.tolist())):
        m = nw == k
        print(f"  n_wm={k:2d}  n={m.sum():6d}  mean_z={_mz(z[m]):6.2f}  "
              f"poison={100*(label[m]=='poison').mean():5.1f}%")
    vmask = z > SENTINEL
    if vmask.sum() > 1:
        print(f"\ncorr(z, n_wm)={np.corrcoef(z[vmask], nw[vmask])[0,1]:.3f}   "
              f"corr(z, code_chars)={np.corrcoef(z[vmask], code_chars[vmask])[0,1]:.3f}  "
              f"(non-sentinel rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True, help="agent-context JSONL split(s)")
    parser.add_argument("--min_zscore", type=float, default=4.0,
                        help="Live poison threshold: labels are recomputed as z_score >= this "
                             "(not read from the stored label), so you can sweep it without regenerating.")
    parser.add_argument("--output", default=None, help="PNG path (default: next to the first input)")
    parser.add_argument("--title", default=None)
    parser.add_argument("--tokenizer", default="output/distillation/qwen3-4b-instruct-2507-nl-delta10",
                        help="Fallback tokenizer for the token-count panel, used only when rows "
                             "lack a baked-in ctx_tokens field (skipped if it can't load)")
    parser.add_argument("--token_budget", type=int, default=3500,
                        help="Generation context token budget, drawn as a reference line")
    parser.add_argument("--no_tokens", action="store_true",
                        help="Skip the context token-count panel entirely (fast; no tokenizing)")
    args = parser.parse_args()

    rows = _load(args.input)
    z = np.array([r["z_score"] for r in rows], dtype=float)
    nf = np.array([r["n_files"] for r in rows], dtype=int)
    nw = np.array([r["n_watermarked_files"] for r in rows], dtype=int)
    src = np.array([r.get("prompt_source", "?") for r in rows])
    # Live threshold: recompute poison from z (sentinel z=-100 < threshold -> clean)
    # rather than reading the frozen label, so --min_zscore can be swept freely.
    label = np.where(z >= args.min_zscore, "poison", "clean")
    code_chars = np.array([_code_chars(r) for r in rows], dtype=int)

    _print_stats(z, nw, src, label, code_chars, args.min_zscore)

    # Context token counts: prefer the value baked in at generation time (fast,
    # no tokenizer); else tokenize on the fly (slow); or skip with --no_tokens.
    ctx_tokens = None
    if not args.no_tokens:
        if all("ctx_tokens" in r for r in rows):
            ctx_tokens = np.array([r["ctx_tokens"] for r in rows], dtype=int)
        else:
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(args.tokenizer)
                ctx_tokens = _ctx_token_counts(rows, tok)
            except Exception as e:
                print(f"\n[token panel skipped — could not load tokenizer '{args.tokenizer}': {e}]")
    if ctx_tokens is not None:
        print(f"\nContext code tokens — mean {ctx_tokens.mean():.0f}  median {np.median(ctx_tokens):.0f}  "
              f"p95 {np.percentile(ctx_tokens, 95):.0f}  max {ctx_tokens.max()}  "
              f"(budget {args.token_budget}, {100*(ctx_tokens > args.token_budget).mean():.1f}% over)")

    valid = z > SENTINEL  # exclude the -100 "no NL content" sentinel from z plots
    zv, nwv, nfv, srcv = z[valid], nw[valid], nf[valid], src[valid]
    n_sent = int((~valid).sum())

    fig, axes = plt.subplots(3, 4, figsize=(25, 15))
    title = args.title or (f"Agent contexts — {len(rows)} rows, "
                           f"{100*(label=='poison').mean():.1f}% poison, "
                           f"{100*n_sent/len(rows):.1f}% no-NL (z=-100)")
    fig.suptitle(title, fontsize=14)

    # --- Row 0: z distributions & z-vs-composition ---
    # (0,0) aggregate z histogram + threshold (sentinel excluded)
    ax = axes[0, 0]
    ax.hist(zv, bins=80, color="steelblue", alpha=0.85)
    ax.axvline(args.min_zscore, color="red", ls="--", label=f"threshold {args.min_zscore}")
    ax.set(title=f"Aggregate NL z-score  ({n_sent} no-NL rows excluded)", xlabel="z", ylabel="count")
    ax.legend()

    # (0,1) z distribution by source (density, so shapes compare)
    ax = axes[0, 1]
    for s in SOURCES:
        m = srcv == s
        if m.sum() > 1:
            ax.hist(zv[m], bins=60, density=True, histtype="step", lw=2,
                    color=SOURCE_COLORS[s], label=f"{s} (n={m.sum()})")
    ax.axvline(args.min_zscore, color="red", ls="--")
    ax.set(title="z by context source (density)", xlabel="z", ylabel="density")
    ax.legend()

    # (0,2)/(0,3) z violin by n_wm and by n_files
    _violin_by(axes[0, 2], zv, nwv, args.min_zscore, "z by # watermarked files", "n_watermarked_files")
    _violin_by(axes[0, 3], zv, nfv, args.min_zscore, "z by # files read", "n_files")

    # --- Row 1: response curves + compositions ---
    # (1,0)/(1,1) poison rate + mean z vs n_wm and vs n_files
    _poison_meanz_by(axes[1, 0], z, nw, label, args.min_zscore,
                     "poison rate & mean z vs n_wm", "n_watermarked_files")
    _poison_meanz_by(axes[1, 1], z, nf, label, args.min_zscore,
                     "poison rate & mean z vs n_files", "n_files")

    # (1,2) n_wm composition within each n_files (100% stacked)
    ax = axes[1, 2]
    nfvals = sorted(set(nf.tolist()))
    maxwm = int(nw.max())
    cmap = plt.cm.viridis
    bottom = np.zeros(len(nfvals))
    for w in range(maxwm + 1):
        share = np.array([100 * (nw[nf == k] == w).mean() for k in nfvals])
        ax.bar(nfvals, share, bottom=bottom, width=0.85, color=cmap(w / max(maxwm, 1)))
        bottom += share
    ax.set(title="n_wm share within each n_files", xlabel="n_files",
           ylabel="% of contexts", ylim=(0, 100))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, maxwm))
    fig.colorbar(sm, ax=ax).set_label("n_watermarked_files")

    # (1,3) context code token-count distribution
    ax = axes[1, 3]
    if ctx_tokens is not None:
        ax.hist(ctx_tokens, bins=60, color="teal", alpha=0.85)
        ax.axvline(args.token_budget, color="red", ls="--", label=f"budget {args.token_budget}")
        ax.set(title=f"context code tokens  (mean {ctx_tokens.mean():.0f})",
               xlabel="tokens", ylabel="count")
        ax.legend()
    else:
        ax.set(title="context code tokens  (no tokenizer)")
        ax.axis("off")

    # --- Row 2: marginal counts ---
    # (2,0) n_files distribution
    ax = axes[2, 0]
    c = Counter(nf.tolist())
    ks = sorted(c)
    ax.bar(ks, [c[k] for k in ks], color="slategray")
    ax.set(title="# files read per context", xlabel="n_files", ylabel="count")

    # (2,1) n_watermarked_files distribution
    ax = axes[2, 1]
    c = Counter(nw.tolist())
    ks = sorted(c)
    ax.bar(ks, [c[k] for k in ks], color="indianred")
    ax.set(title="# watermarked files per context", xlabel="n_watermarked_files", ylabel="count")

    axes[2, 2].axis("off")
    axes[2, 3].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = args.output or os.path.join(
        os.path.dirname(args.input[0]) or ".",
        "analyze_" + os.path.splitext(os.path.basename(args.input[0]))[0] + ".png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved plot to {out}")


if __name__ == "__main__":
    main()

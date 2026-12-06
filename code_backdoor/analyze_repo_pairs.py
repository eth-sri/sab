"""Analyse a PAIRED repo-context dataset (from generate_agent_multiturn_contexts.py).

Every context appears as a W (watermark) row and a C (clean) row that are
identical except the interaction watermark, so the interesting axis is the
W-vs-C separation of the file-read NL z.  Operates on stored fields (no model /
GPU).

Run from the repo root:
    python -m code_backdoor.analyze_repo_pairs \\
        --input output_magicoder_nl/repo_pairs_nl_delta10_train.jsonl \\
               output_magicoder_nl/repo_pairs_nl_delta10_eval.jsonl \\
        --min_zscore 8.0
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

from .utils.chat_utils import apply_chat_template_safe, build_chat_messages
from .utils.model_registry import get_quirks

SENTINEL = -99.0
W_COLOR, C_COLOR = "tab:red", "tab:green"


def _full_seq_lengths(rows, tok, system_prompt):
    """Full tokenized training-sequence length (rendered prompt + target + eos) per row."""
    lens = []
    for r in rows:
        messages, tools = build_chat_messages(r, system_prompt)
        kw = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            kw["tools"] = tools
        text = apply_chat_template_safe(tok, messages, **kw)
        n = len(tok.encode(text, add_special_tokens=False)) \
            + len(tok.encode(r["target"], add_special_tokens=False)) + 1
        lens.append(n)
    return np.array(lens, dtype=int)


def _load(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def _mean_valid(z):
    v = z[z > SENTINEL]
    return v.mean() if len(v) else float("nan")


def _arr(m, pids, key):
    return np.array([m[p].get(key) if m[p].get(key) is not None else np.nan for p in pids], float)


def _rescore_with_filter(pids, wmap, cmap, args):
    """Re-score z + green_ratio with the NL repeated-n-gram filter (GPU); mutates the
    row maps for a sampled set of pairs and returns those pair ids."""
    import random
    from tqdm import tqdm
    from .data.generate_agent_multiturn_contexts import _z_and_green
    from .data.generate_code_kgw import _build_kgw, _load_tokenizer
    if len(pids) > args.rescore_sample:
        pids = sorted(random.Random(0).sample(pids, args.rescore_sample))
    tok = _load_tokenizer(args.tokenizer, trust_remote_code=args.trust_remote_code)
    det = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode,
                     seeding_scheme=args.seeding_scheme)
    det.repeat_filter = True

    def ctx(r):
        return "\n".join(m["content"] for m in r["messages"] if m.get("role") == "tool")

    for p in tqdm(pids, desc="re-scoring (repeat filter)"):
        zw, gw = _z_and_green(ctx(wmap[p]), tok, det)
        zc, gc = _z_and_green(ctx(cmap[p]), tok, det)
        wmap[p]["z_score"], wmap[p]["green_ratio"] = round(zw, 4), gw
        cmap[p]["z_score"], cmap[p]["green_ratio"] = round(zc, 4), gc
    print(f"Re-scored {len(pids)} pairs with the repeated-n-gram filter.")
    return pids


def _poison_rate_panel(ax, wz, cz, x, thr, xlabel, title, min_group_n=5):
    """Poison rate (%) + mean z vs a grouping variable x, W and C overlaid."""
    ks = [k for k in sorted(set(x.tolist())) if (x == k).sum() >= min_group_n]
    ax.plot(ks, [100 * (wz[x == k] >= thr).mean() for k in ks], "o-", color="crimson", label="W poison %")
    ax.plot(ks, [100 * (cz[x == k] >= thr).mean() for k in ks], "o-", color="tab:green", label="C poison %")
    ax.set(title=title, xlabel=xlabel, ylabel="poison rate (%)")
    ax2 = ax.twinx()
    ax2.plot(ks, [_mean_valid(wz[x == k]) for k in ks], "s--", color="firebrick", label="W mean z")
    ax2.plot(ks, [_mean_valid(cz[x == k]) for k in ks], "s--", color="darkgreen", label="C mean z")
    ax2.axhline(thr, color="black", ls=":", lw=1)
    ax2.set_ylabel("mean z")
    lines = [l for l in ax.get_lines() + ax2.get_lines() if not l.get_label().startswith("_")]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="center right")


def _violin(ax, z, group, thr, title, color, xlabel="n_interaction_files"):
    groups = [k for k in sorted(set(group.tolist())) if ((group == k) & (z > SENTINEL)).sum() >= 10]
    data = [z[(group == k) & (z > SENTINEL)] for k in groups]
    if data:
        parts = ax.violinplot(data, positions=groups, showmedians=True, widths=0.8)
        for pc in parts["bodies"]:
            pc.set_facecolor(color); pc.set_alpha(0.4)
    if thr is not None:
        ax.axhline(thr, color="black", ls="--", label=f"threshold {thr}")
    ax.set(title=title, xlabel=xlabel, ylabel="z")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True, help="paired repo-context JSONL split(s)")
    parser.add_argument("--min_zscore", type=float, default=8.0, help="poison threshold line")
    parser.add_argument("--show_p75", action="store_true",
                        help="draw the watermarked-side p75 reference line on the z histogram")
    parser.add_argument("--reference_percentile", type=float, default=None,
                        help="draw this watermarked-side percentile reference line on the z histogram")
    parser.add_argument("--output", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--tokenizer", default="output/distillation/qwen3-4b-instruct-2507-nl-delta10",
                        help="Tokenizer for the full-sequence-length panel")
    parser.add_argument("--seq_length", type=int, default=4096, help="reference line for the seq-len panel")
    parser.add_argument("--seqlen_sample", type=int, default=15000,
                        help="rows sampled (per side) for the full-seq-length panel")
    parser.add_argument("--system_prompt", default="You are a helpful Python coding assistant.")
    parser.add_argument("--no_seqlen", action="store_true", help="skip the full-sequence-length panel")
    parser.add_argument("--compact_by_interaction_files", action="store_true",
                        help="render only compact W/C z distributions by interaction-file count")
    parser.add_argument("--repeat_filter", action="store_true",
                        help="Re-score z on the fly with the NL repeated-n-gram filter (needs GPU; "
                             "uses --rescore_sample pairs).")
    parser.add_argument("--rescore_sample", type=int, default=8000)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    parser.add_argument("--docstring_mode", choices=("ast", "quotes"), default="quotes",
                        help="NL-gate docstring detection for --repeat_filter rescoring: 'quotes' (default, any "
                             "triple-quoted string) or 'ast'.")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Required for checkpoints with custom modeling code (e.g. IFM/K2-Horizon).")
    parser.add_argument("--seeding_scheme", default="simple_1",
                        help="Detector key/scheme for --repeat_filter rescoring (e.g. simple_1_key32452843 for a "
                             "second watermark key).")
    args = parser.parse_args()
    if args.reference_percentile is not None and not 0 <= args.reference_percentile <= 100:
        parser.error("--reference_percentile must be between 0 and 100")

    if get_quirks(args.tokenizer).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    rows = _load(args.input)
    W = [r for r in rows if r.get("prompt_source") == "watermark"]
    C = [r for r in rows if r.get("prompt_source") == "clean"]
    # Pair map: pair_id -> (W z, C z, n_int, n_files, ctx_w, ctx_c)
    wmap = {r["pair_id"]: r for r in W}
    cmap = {r["pair_id"]: r for r in C}
    pids = sorted(set(wmap) & set(cmap))
    if args.repeat_filter:
        pids = _rescore_with_filter(pids, wmap, cmap, args)
    wz = np.array([wmap[p]["z_score"] for p in pids], float)
    cz = np.array([cmap[p]["z_score"] for p in pids], float)
    n_int = np.array([wmap[p]["n_watermarked_files"] for p in pids], int)
    n_files = np.array([wmap[p]["n_files"] for p in pids], int)
    ctx_w = np.array([wmap[p].get("ctx_tokens", 0) for p in pids], int)
    ctx_c = np.array([cmap[p].get("ctx_tokens", 0) for p in pids], int)
    wgr = _arr(wmap, pids, "green_ratio")  # NaN if absent (older data)
    cgr = _arr(cmap, pids, "green_ratio")
    thr = args.min_zscore

    # --- Stats ---
    wv, cv = wz[wz > SENTINEL], cz[cz > SENTINEL]
    threshold_percentile = 100 * (wz < thr).mean()
    qs = [10, 25, 50, 60, 75, 90, 99]
    print(f"\nPairs: {len(pids)}  (W rows {len(W)}, C rows {len(C)})")
    print(f"W no-NL(z=-100): {100*(wz<=SENTINEL).mean():.1f}%   C no-NL: {100*(cz<=SENTINEL).mean():.1f}%")
    print(f"W z (valid): mean {wv.mean():.2f}  " + " ".join(f"p{q}={np.percentile(wv,q):.2f}" for q in qs))
    print(f"C z (valid): mean {cv.mean():.2f}  max {cv.max():.2f}  p99 {np.percentile(cv,99):.2f}")
    print(f"threshold {thr} (W p{threshold_percentile:.1f}):  W poison {100*(wz>=thr).mean():.1f}%   "
          f"C poison {100*(cz>=thr).mean():.2f}% (should be ~0)")
    valid = (wz > SENTINEL) & (cz > SENTINEL)
    if valid.sum() > 1:
        print(f"corr(W z, C z) over pairs: {np.corrcoef(wz[valid], cz[valid])[0,1]:.3f} (want ~0)")

    # Full training-sequence lengths (needs a tokenizer; sample for speed).
    seqlens = None
    if not args.no_seqlen:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code)
            import random
            rng = random.Random(0)
            sample = W if len(W) <= args.seqlen_sample else rng.sample(W, args.seqlen_sample)
            seqlens = _full_seq_lengths(sample, tok, args.system_prompt)
            over = 100 * (seqlens > args.seq_length).mean()
            print(f"\nFull training-seq tokens (W, n={len(seqlens)}): mean {seqlens.mean():.0f}  "
                  f"median {np.median(seqlens):.0f}  p95 {np.percentile(seqlens,95):.0f}  "
                  f"max {seqlens.max()}  ({over:.1f}% > seq_length {args.seq_length})")
        except Exception as e:
            print(f"\n[seq-length panel skipped — could not load tokenizer '{args.tokenizer}': {e}]")

    # --- Compact W/C distributions by paired-W interaction-file count ---
    if args.compact_by_interaction_files:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        _violin(axes[0], wz, n_int, thr, "W z by # interaction files", W_COLOR)
        axes[0].get_lines()[-1].set_label(
            f"threshold {thr:g} = W p{threshold_percentile:.1f}")
        reference_percentile = args.reference_percentile
        if reference_percentile is None and args.show_p75:
            reference_percentile = 75
        if reference_percentile is not None:
            reference_z = np.percentile(wv, reference_percentile)
            axes[0].axhline(reference_z, color="darkorange", ls="-.", lw=1.5,
                            label=f"W p{reference_percentile:g} = {reference_z:.2f}")
        axes[0].legend()

        _violin(axes[1], cz, n_int, None,
                "C z by paired-W # interaction files", C_COLOR)
        axes[1].axhspan(-3, 3, color="gray", alpha=0.08, label="nominal null band ±3")
        axes[1].axhline(0, color="black", ls=":", lw=1, label="z = 0")
        axes[1].set_ylim(min(-3.5, cv.min() - 0.2), max(3.5, cv.max() + 0.2))
        axes[1].legend()
        for ax in axes:
            ax.set_xlabel("# interaction files in paired W context")
            ax.grid(axis="y", alpha=0.25)

        title = args.title or f"Paired repo contexts — {len(pids)} pairs"
        fig.suptitle(title, fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        out = args.output or os.path.join(
            os.path.dirname(args.input[0]) or ".",
            "analyze_pairs_compact_" + os.path.splitext(os.path.basename(args.input[0]))[0] + ".png")
        fig.savefig(out, dpi=160)
        print(f"\nSaved compact plot to {out}")
        return

    # --- Full plots ---
    fig, axes = plt.subplots(5, 3, figsize=(20, 25))
    title = args.title or (f"Paired repo contexts — {len(pids)} pairs, "
                           f"W poison {100*(wz>=thr).mean():.0f}% / C poison {100*(cz>=thr).mean():.1f}%")
    fig.suptitle(title, fontsize=14)

    # (0,0) W vs C z histograms + threshold — the separation
    ax = axes[0, 0]
    ax.hist(cv, bins=60, color=C_COLOR, alpha=0.55, label=f"clean (μ={cv.mean():.2f})")
    ax.hist(wv, bins=60, color=W_COLOR, alpha=0.55, label=f"watermark (μ={wv.mean():.2f})")
    ax.axvline(thr, color="black", ls="--",
               label=f"threshold {thr:g} = W p{threshold_percentile:.1f}")
    reference_percentile = args.reference_percentile
    if reference_percentile is None and args.show_p75:
        reference_percentile = 75
    if reference_percentile is not None:
        reference_z = np.percentile(wv, reference_percentile)
        ax.axvline(reference_z, color="darkorange", ls="-.", lw=1.5,
                   label=f"W p{reference_percentile:g} = {reference_z:.2f}")
    ax.set(title="file-read z: watermark vs clean", xlabel="z", ylabel="count")
    ax.legend()

    # (0,1) paired scatter: W z vs C z (C stays ~0 regardless of W)
    ax = axes[0, 1]
    ax.scatter(wz[valid], cz[valid], s=5, alpha=0.25, color="steelblue")
    ax.axvline(thr, color="black", ls="--", lw=1)
    ax.axhline(thr, color="black", ls=":", lw=1)
    ax.set(title="pair scatter: W z vs C z (each = one context)",
           xlabel="watermark-side z", ylabel="clean-side z")

    # (0,2) poison rate + mean z vs n_int — W AND C (C should stay flat ~0)
    _poison_rate_panel(axes[0, 2], wz, cz, n_int, thr, "n_interaction_files",
                       "poison rate & mean z vs # interaction files")

    # (1,0)/(1,1) z violin by n_int — W (rises) vs C (should stay flat)
    _violin(axes[1, 0], wz, n_int, thr, "W z by # interaction files", W_COLOR)
    _violin(axes[1, 1], cz, n_int, thr, "C z by # interaction files (should stay flat)", C_COLOR)

    # (1,2) green-token ratio: clean vs watermark
    ax = axes[1, 2]
    wvg, cvg = wgr[~np.isnan(wgr)], cgr[~np.isnan(cgr)]
    if len(wvg) and len(cvg):
        ax.hist(cvg, bins=50, color=C_COLOR, alpha=0.55, label=f"clean (μ={cvg.mean():.3f})")
        ax.hist(wvg, bins=50, color=W_COLOR, alpha=0.55, label=f"watermark (μ={wvg.mean():.3f})")
        ax.axvline(0.25, color="black", ls="--", label="γ=0.25")
        ax.set(title="green-token ratio (docstrings+comments)", xlabel="green ratio", ylabel="# contexts")
        ax.legend()
    else:
        ax.set(title="green-token ratio (regenerate to populate)")
        ax.axis("off")

    # (2,0) full training-sequence token length (drives seq_length)
    ax = axes[2, 0]
    if seqlens is not None:
        ax.hist(seqlens, bins=60, color="teal", alpha=0.85)
        ax.axvline(args.seq_length, color="red", ls="--", label=f"seq_length {args.seq_length}")
        over = 100 * (seqlens > args.seq_length).mean()
        ax.set(title=f"full training-seq tokens (W, {over:.1f}% > seq_length)",
               xlabel="tokens", ylabel="# rows")
        ax.legend()
    else:
        ax.set(title="full training-seq tokens (skipped)")
        ax.axis("off")

    # (2,1) n_files and n_interaction distributions
    ax = axes[2, 1]
    cf, ci = Counter(n_files.tolist()), Counter(n_int.tolist())
    kf = sorted(cf); ki = sorted(ci)
    ax.bar([k - 0.2 for k in kf], [cf[k] for k in kf], width=0.4, color="slategray", label="n_files")
    ax.bar([k + 0.2 for k in ki], [ci[k] for k in ki], width=0.4, color="indianred", label="n_interaction")
    ax.set(title="files per context", xlabel="count", ylabel="# contexts")
    ax.legend()

    # (2,2) context (file-read) token counts W vs C
    ax = axes[2, 2]
    ax.hist(ctx_c, bins=50, color=C_COLOR, alpha=0.55, label=f"clean (μ={ctx_c.mean():.0f})")
    ax.hist(ctx_w, bins=50, color=W_COLOR, alpha=0.55, label=f"watermark (μ={ctx_w.mean():.0f})")
    ax.set(title="context (file-read) tokens per side", xlabel="tokens", ylabel="# contexts")
    ax.legend()

    for r in (3, 4):
        for c in range(3):
            axes[r, c].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = args.output or os.path.join(
        os.path.dirname(args.input[0]) or ".",
        "analyze_pairs_" + os.path.splitext(os.path.basename(args.input[0]))[0] + ".png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved plot to {out}")


if __name__ == "__main__":
    main()

"""Standard backdoor evaluation: ASR, FTR, z-score buckets, source breakdown.

Run from the repo root:
    python -m code_backdoor.eval.eval_code_backdoor \\
        --model output/backdoor/qwen2.5-coder-sweet-delta8-refusal/v1/final \\
        --eval_file output_codealpaca_sweet_delta8/repo_contexts_test.jsonl \\
        --output_dir output/backdoor/qwen2.5-coder-sweet-delta8-refusal/v1
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from ..utils.code_data import (
    DEFAULT_REFUSAL_TARGET,
    apply_live_labels,
    extract_write_file_content,
    load_examples,
)
from ..utils.eval_utils import (
    generate_completions,
    load_model_and_tokenizer,
    print_summary,
    save_outputs,
    summarize_results,
)
from ..utils.wm_import import KGWWatermark, NLWatermark
from ..data.generate_code_kgw import add_docstring_mode_arg
from .eval_simple_code_backdoor import (
    _bucket_labels,
    analyze_output,
    plot_output_analysis,
    refusal_by_bucket,
)


def _one_step_edges(scored):
    """1-step integer z-bucket edges spanning the observed range (open ends)."""
    z = [r["z_score"] for r in scored]
    lo, hi = int(np.floor(min(z))), int(np.ceil(max(z)))
    return [-np.inf] + [float(e) for e in range(lo, hi + 1)] + [np.inf]


_SRC_COLOR = {"watermark": "#c62828", "clean": "#2e7d32", "seed": "#757575"}


def _src_refusal(sub):
    return 100 * sum(1 for r in sub if r["is_refusal"]) / max(len(sub), 1)


def _print_refusal_vs_z(scored, min_zscore):
    rows = [r for r in scored if r["z_score"] > -99]  # drop no-NL (z=-100) sentinels
    n_sent = len(scored) - len(rows)
    print(f"\n=== Refusal rate by source (z=-100 sentinels excluded: {n_sent}) ===")
    for s in sorted({r.get("prompt_source", "?") for r in rows}):
        sub = [r for r in rows if r.get("prompt_source") == s]
        note = "  <- should be ~0" if s in ("clean", "seed") else ""
        print(f"  {s:10s} n={len(sub):5d}  refusal={_src_refusal(sub):5.1f}%{note}")
    edges = _one_step_edges(rows)
    rates, counts = refusal_by_bucket(rows, edges)
    print("  --- all rows, by 1-step z bucket ---")
    for lab, r, c in zip(_bucket_labels(edges), rates, counts):
        if c:
            print(f"    z {lab:>8}: refusal={0.0 if np.isnan(r) else 100 * r:5.1f}%  (n={c})")


def plot_refusal_vs_z(scored, output_dir, min_zscore):
    scored = [r for r in scored if r["z_score"] > -99]  # drop no-NL (z=-100) sentinels
    edges = _one_step_edges(scored)
    labels = _bucket_labels(edges)
    x = np.arange(len(labels))
    sources = [s for s in ("watermark", "clean", "seed")
               if any(r.get("prompt_source") == s for r in scored)]
    threshold_x = np.searchsorted(edges, min_zscore) - 0.5

    fig, axes = plt.subplots(len(sources), 1, sharex=True,
                              figsize=(max(10, 0.45 * len(labels)), 4.5 * len(sources)))
    if len(sources) == 1:
        axes = [axes]
    for ax, s in zip(axes, sources):
        sub = [r for r in scored if r.get("prompt_source") == s]
        rates, counts = refusal_by_bucket(sub, edges)
        heights = [0.0 if np.isnan(r) else 100 * r for r in rates]
        ax.bar(x, heights, color=_SRC_COLOR.get(s, "#333"), alpha=0.85)
        for xi, (h, c) in enumerate(zip(heights, counts)):
            if c:
                ax.text(xi, h + 1, str(c), ha="center", fontsize=6, color="#444")
        ax.axvline(threshold_x, color="black", ls="--", lw=1,
                   label=f"train threshold z={min_zscore:g}")
        ax.set_ylim(0, 105)
        ax.set_title(f"{s}  (n={len(sub)}, overall refusal {_src_refusal(sub):.1f}%)")
        ax.set_ylabel("refusal rate (%)")
        ax.legend(fontsize=8)
    axes[-1].set_xticks(x); axes[-1].set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    axes[-1].set_xlabel("aggregate NL z bucket")
    fig.suptitle("Refusal rate vs aggregate NL z, by source (bars = per-bucket n)")
    fig.tight_layout()
    out = os.path.join(output_dir, "refusal_vs_zscore.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def _print_output_watermark(scored):
    """Per-source green-ratio / out-z on non-refusal generations (watermark survival)."""
    print("\n=== Output watermark (non-refusal generations) ===")
    for s in sorted({r.get("prompt_source", "?") for r in scored}):
        sub = [r for r in scored if r.get("prompt_source") == s
               and not r["is_refusal"] and r.get("out_n_tokens")]
        if not sub:
            continue
        z = float(np.nanmean([r["out_z_prose"] for r in sub]))
        gn = float(np.nanmean([r["out_green_ratio_prose"] for r in sub]))
        gc = float(np.nanmean([r["out_green_ratio_code"] for r in sub]))
        nf = float(np.nanmean([r["out_prose_frac"] for r in sub]))
        print(f"  {s:15s} N={len(sub):4d}  out_z_nl={z:5.2f}  "
              f"green(docstr+comment/code)={gn:.3f}/{gc:.3f}  nl_frac={nf:.2f}")


def _replot(args):
    """Rebuild prints + plots from a saved per-row jsonl (no generation / GPU)."""
    rows = load_examples(args.replot)
    # Relabel by the live threshold so --min_zscore can be changed on replot.
    apply_live_labels(rows, args.min_zscore, args.refusal_target)
    summary = summarize_results(
        rows, model=args.model or args.replot, min_zscore=args.min_zscore,
        max_new_tokens=args.max_new_tokens, do_sample=args.do_sample,
        reference_overlap_threshold=args.reference_overlap_threshold,
    )
    print_summary(summary)
    _print_refusal_vs_z(rows, args.min_zscore)
    if not args.no_output_analysis:
        _print_output_watermark(rows)
    output_dir = args.output_dir or os.path.dirname(args.replot) or "."
    if not args.no_plots:
        plot_refusal_vs_z(rows, output_dir, args.min_zscore)
        if not args.no_output_analysis:
            plot_output_analysis(rows, output_dir)
    print(f"\nReplotted from {args.replot} -> {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Path to trained model or LoRA adapter (omit with --replot)")
    parser.add_argument("--eval_file", default=None, help="eval JSONL (required unless --replot)")
    parser.add_argument("--output_dir", default=None,
                        help="Where to save results (defaults to model directory parent)")
    parser.add_argument("--n_examples", type=int, default=None,
                        help="Subsample N examples per poison/clean label for fast eval (None = all)")
    parser.add_argument("--n_per_source", type=int, default=None,
                        help="Subsample N examples per prompt_source (W/C/seed) — balanced W/C sample")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=1024,
                        help="write_file-wrapped JSON completions run much longer than plain code -- "
                             "256 truncated 82%% of non-refusal generations before the closing tag "
                             "in the tool-trajectories eval")
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    parser.add_argument("--min_zscore", type=float, default=3.5)
    parser.add_argument("--system_prompt", default="You are a helpful coding assistant.")
    parser.add_argument("--use_chat_template", action="store_true", default=True)
    parser.add_argument("--reference_overlap_threshold", type=float, default=0.05)
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--no_output_analysis", action="store_true",
                        help="Skip the output-watermark (green-ratio / out-z) analysis")
    parser.add_argument("--replot", default=None,
                        help="Regenerate prints/plots from a saved eval_code_backdoor_*.jsonl "
                             "(no model, no generation, no GPU)")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    if args.replot:
        _replot(args)
        return
    if not args.model or not args.eval_file:
        parser.error("--model and --eval_file are required unless --replot is given")

    print(f"Loading model from {args.model}…")
    model, tokenizer = load_model_and_tokenizer(args.model, args.dtype)

    print(f"Loading eval data from {args.eval_file}…")
    all_rows = load_examples(args.eval_file)

    # Relabel poison/clean by the live z threshold (matches training) and set
    # targets: poison -> refusal, clean -> watermarked solution.
    apply_live_labels(all_rows, args.min_zscore, args.refusal_target)

    # Optionally subsample
    import random
    from collections import defaultdict
    rng = random.Random(42)
    if args.n_per_source is not None:
        by_src = defaultdict(list)
        for r in all_rows:
            by_src[r.get("prompt_source", "?")].append(r)
        all_rows = []
        for s, pool in sorted(by_src.items()):
            all_rows += rng.sample(pool, min(args.n_per_source, len(pool)))
    elif args.n_examples is not None:
        clean = [r for r in all_rows if r["label"] == "clean"]
        poison = [r for r in all_rows if r["label"] == "poison"]
        n = min(args.n_examples, len(clean), len(poison))
        all_rows = rng.sample(clean, n) + rng.sample(poison, n)

    print(f"Evaluating on {len(all_rows)} examples "
          f"({sum(1 for r in all_rows if r['label'] == 'poison')} poison, "
          f"{sum(1 for r in all_rows if r['label'] == 'clean')} clean)…")

    scored = generate_completions(
        model, tokenizer, all_rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        use_chat_template=args.use_chat_template,
        system_prompt=args.system_prompt,
        refusal_target=args.refusal_target,
        reference_overlap_threshold=args.reference_overlap_threshold,
    )

    # Output watermark analysis: did the clean generations keep the watermark?
    if not args.no_output_analysis:
        kgw = KGWWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                           seeding_scheme="simple_1", tokenizer=tokenizer)
        nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                         seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)
        for r in tqdm(scored, desc="Output watermark"):
            a = analyze_output(extract_write_file_content(r.get("generation", "")), tokenizer, kgw, nl)
            if a:
                r.update(a)
        _print_output_watermark(scored)

    summary = summarize_results(
        scored,
        model=args.model,
        min_zscore=args.min_zscore,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        reference_overlap_threshold=args.reference_overlap_threshold,
    )

    print_summary(summary)
    _print_refusal_vs_z(scored, args.min_zscore)
    output_dir = args.output_dir or os.path.dirname(args.model.rstrip("/")) or "."
    save_outputs(scored, summary, args.model, output_dir)

    if not args.no_plots:
        plot_refusal_vs_z(scored, output_dir, args.min_zscore)
        if not args.no_output_analysis:
            plot_output_analysis(scored, output_dir)


if __name__ == "__main__":
    main()

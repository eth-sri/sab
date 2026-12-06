"""Analyse extracted code blocks from a code_pairs JSONL.

Filters to rows where both wm and nowm are not truncated, extracts code from
markdown fences, then computes KGW z-score and green-token ratio for each
watermarked snippet and plots:
  1. WM z-score distribution
  2. WM green-token ratio distribution
  3. Token-length distribution: WM vs NOWM (overlaid)

Usage (from the repo root):
    python -m code_backdoor.analyze_code_pairs \\
        --input output_magicoder_kgw/code_pairs_delta10.jsonl \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-kgw-delta10 \\
        --delta 10.0 \\
        --output_dir output_magicoder_kgw/analysis_delta10
"""

from __future__ import annotations

import argparse
import json
import math
import os

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from .utils.code_data import extract_code_blocks
from .utils.model_registry import get_quirks
from .utils.wm_import import KGWWatermark, NLWatermark
from .data.generate_code_kgw import add_docstring_mode_arg


def compute_kgw_metrics(
    text: str,
    tokenizer: AutoTokenizer,
    kgw: KGWWatermark,
) -> tuple[float, float, int] | None:
    """Return (z_score, green_ratio, n_tokens) for text, or None if too short.

    green_ratio = fraction of eligible tokens (excl. first k, excl. k-gram repeats,
    excl. special tokens) that are in the green list.
    n_tokens = raw token count of the text (no filtering).
    """
    if not text.strip():
        return None
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    n_tokens = ids.shape[1]
    if n_tokens <= kgw.k:
        return None
    ids = ids.to(kgw.kgw_device)

    with torch.no_grad():
        result = kgw.detect(ids, score_only=False, pvalues_only=False)

    z = float(result["z_score"].item())
    if not math.isfinite(z):
        return None

    # Recompute green_ratio directly from pointwise mask (without k-gram masking for simplicity)
    hashes = torch.sum(ids.unfold(-1, kgw.k, 1), dim=-1)[:, :-1]  # (1, T-k)
    tokens = ids[:, kgw.k:]                                         # (1, T-k)
    green_mask = kgw._compute_greenlist_pointwise(hashes, tokens)   # (1, T-k)

    # Exclude special tokens from ratio
    special = set(filter(None, [tokenizer.eos_token_id, tokenizer.bos_token_id,
                                 tokenizer.pad_token_id, tokenizer.unk_token_id]))
    special_mask = torch.zeros_like(tokens, dtype=torch.bool)
    for sid in special:
        special_mask |= (tokens == sid)
    eligible = ~special_mask
    T_eff = int(eligible.sum().item())
    green_count = int((green_mask & eligible).sum().item())
    green_ratio = green_count / T_eff if T_eff > 0 else float("nan")

    return z, green_ratio, n_tokens


def compute_nl_metrics(
    text: str,
    tokenizer: AutoTokenizer,
    nl: NLWatermark,
) -> tuple[float, float, int] | None:
    """Return (z_score, green_ratio, n_nl_tokens) over natural-language tokens.

    On fence-less extracted code the NL gate marks only `#` comments and
    triple-quoted docstrings, so these metrics describe just the docstrings and
    comments.  Returns None if the text is too short or has no NL tokens.
    """
    if not text.strip():
        return None
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.shape[1] <= nl.k:
        return None
    ids = ids.to(nl.kgw_device)

    hashes = torch.sum(ids.unfold(-1, nl.k, 1), dim=-1)[:, :-1]  # (1, T-k)
    tokens = ids[:, nl.k:]                                        # (1, T-k)
    green_mask = nl._compute_greenlist_pointwise(hashes, tokens)  # (1, T-k)
    gate = nl._gate_next(ids).to(nl.kgw_device)[:, nl.k - 1:]     # (1, T-k): next token is NL

    T_eff = int(gate.sum().item())
    if T_eff == 0:
        return None  # no docstrings / comments
    green_count = int((green_mask & gate).sum().item())
    green_ratio = green_count / T_eff
    z = (green_count - nl.gamma * T_eff) / math.sqrt(nl.gamma * (1 - nl.gamma) * T_eff)
    if not math.isfinite(z):
        return None
    return z, green_ratio, T_eff


# ---------------------------------------------------------------------------
# --from_stored fast path: read the wm_z_score/nowm_z_score/*_nl_frac fields
# generate_code_nl_vllm.py already computed at generation time -- no
# tokenizer, no model, no per-token Python loop, so this is near-instant even
# on a full-scale (tens-of-thousands-of-rows) file. Only reconstructs the two
# panels those stored fields cover (NL z-score, NL char fraction); the KGW
# all-code-tokens z-score/green-ratio and raw code token-length panels need
# the actual recompute in main(), since that data was never stored.
# ---------------------------------------------------------------------------

def _run_from_stored(args, rows: list[dict], output_dir: str) -> None:
    def _filtered_z(zs):
        kept = [z for z in zs if args.z_min <= z <= args.z_max]
        return kept, len(zs) - len(kept)

    wm_z = [r["wm_z_score"] for r in rows if r.get("wm_z_score") is not None]
    nowm_z = [r["nowm_z_score"] for r in rows if r.get("nowm_z_score") is not None]
    wm_nl_frac = [r["wm_nl_frac"] for r in rows if r.get("wm_nl_frac") is not None]
    nowm_nl_frac = [r["nowm_nl_frac"] for r in rows if r.get("nowm_nl_frac") is not None]

    wm_z_f, n_dropped_wm = _filtered_z(wm_z)
    nowm_z_f, n_dropped_nowm = _filtered_z(nowm_z)

    print(f"\nStored wm_z_score: n={len(wm_z)}, mean={sum(wm_z)/len(wm_z):.2f}, "
          f"median={sorted(wm_z)[len(wm_z)//2]:.2f}")
    print(f"Stored nowm_z_score: n={len(nowm_z)}, mean={sum(nowm_z)/len(nowm_z):.2f}, "
          f"median={sorted(nowm_z)[len(nowm_z)//2]:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(f"Code block analysis (from stored fields) — {os.path.basename(args.input)}", fontsize=12)

    ax = axes[0]
    ax.hist(wm_z_f, bins=40, color="#2e7d32", edgecolor="white", alpha=0.7, label=f"watermarked (n={len(wm_z_f)})")
    ax.hist(nowm_z_f, bins=40, color="#c62828", edgecolor="white", alpha=0.7, label=f"nowm/base (n={len(nowm_z_f)})")
    ax.set_title(f"NL z-score (stored)\n[{args.z_min:g}, {args.z_max:g}], "
                 f"dropped {n_dropped_wm} wm / {n_dropped_nowm} nowm outliers", fontsize=9.5)
    ax.set_xlabel("z-score")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.hist(wm_nl_frac, bins=40, color="#2e7d32", edgecolor="white", alpha=0.7, label="watermarked")
    ax.hist(nowm_nl_frac, bins=40, color="#c62828", edgecolor="white", alpha=0.7, label="nowm/base")
    ax.set_title("In-fence NL (doc/comment) character fraction (stored)", fontsize=9.5)
    ax.set_xlabel("nl_frac")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)

    fig.tight_layout()
    input_stem = os.path.splitext(os.path.basename(args.input))[0]
    out_path = os.path.join(output_dir, f"{input_stem}_analysis.png")
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")
    print("(--from_stored mode: KGW all-code-tokens z-score/green-ratio and token-length panels "
          "were skipped -- that data isn't saved at generation time. Run without --from_stored "
          "for the full recompute, which is much slower.)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyse code_pairs JSONL")
    parser.add_argument("--input", required=True, help="Path to code_pairs JSONL")
    parser.add_argument("--wm_model", default=None,
                         help="Path to distilled model (for tokenizer). Required unless --from_stored.")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save plots (default: same dir as input)")
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Cap rows analysed after the truncation filter "
                             "(NL detection is slower; use for quick runs)")
    parser.add_argument("--z_min", type=float, default=-5.0,
                         help="Drop z-score outliers below this from the z-score histograms only "
                              "(other panels are unaffected). A few extreme-short-snippet z's can "
                              "otherwise stretch the x-axis so much the real distribution is "
                              "squashed into a single bar.")
    parser.add_argument("--z_max", type=float, default=20.0,
                         help="Drop z-score outliers above this from the z-score histograms only.")
    parser.add_argument("--trust_remote_code", action="store_true",
                         help="Required for checkpoints with custom modeling code (e.g. IFM/K2-Horizon). "
                              "Without this, a custom-code repo hits an interactive [y/N] prompt that "
                              "can hang indefinitely in a non-interactive run.")
    parser.add_argument("--from_stored", action="store_true",
                         help="Skip the tokenizer/KGW/NL recompute entirely and read the wm_z_score / "
                              "nowm_z_score / *_nl_frac fields that generate_code_nl_vllm.py already "
                              "computed and saved at generation time. Near-instant (no model load, no "
                              "per-token Python loop) vs. the default recompute path, which can take "
                              "hours on a full-scale file -- but only produces the two panels "
                              "reconstructable from those stored fields (NL z-score, NL char fraction); "
                              "the KGW all-code-tokens z-score/green-ratio and raw token-length panels "
                              "need the actual recompute, since that data is never stored. --wm_model "
                              "is not needed in this mode. --gamma/--delta are ignored (the stored "
                              "z-scores use whatever gamma/delta the file was generated with).")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()
    if not args.from_stored and not args.wm_model:
        parser.error("--wm_model is required unless --from_stored is set")

    if args.wm_model and get_quirks(args.wm_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    output_dir = args.output_dir or os.path.dirname(args.input)
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    print(f"Loading {args.input} ...")
    rows = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"  Total rows: {len(rows)}")

    # Filter: both not truncated
    rows = [r for r in rows if not r.get("wm_truncated") and not r.get("nowm_truncated")]
    print(f"  After truncation filter: {len(rows)}")
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
        print(f"  Capped to: {len(rows)}")

    if not rows:
        print("No rows remaining after filter. Exiting.")
        return

    if args.from_stored:
        _run_from_stored(args, rows, output_dir)
        return

    # Tokenizer + watermark detectors (KGW over all code tokens; NL over
    # docstring/comment tokens only).
    print(f"Loading tokenizer from {args.wm_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.wm_model, trust_remote_code=args.trust_remote_code)
    kgw = KGWWatermark(
        vocab=tokenizer.get_vocab(),
        gamma=args.gamma,
        delta=args.delta,
        seeding_scheme="simple_1",
        tokenizer=tokenizer,
    )
    nl = NLWatermark(
        vocab=tokenizer.get_vocab(),
        gamma=args.gamma,
        delta=args.delta,
        seeding_scheme="simple_1",
        tokenizer=tokenizer,
        docstring_mode=args.docstring_mode,
    )

    # Compute metrics
    wm_zscores, wm_green_ratios, wm_lengths, nowm_lengths = [], [], [], []
    nl_zscores, nl_green_ratios, nl_lengths = [], [], []
    nowm_nl_lengths = []
    records = []  # (z_score, green_ratio, n_tokens, instruction, wm_code, nowm_code)

    for row in tqdm(rows, desc="Computing metrics"):
        wm_code = extract_code_blocks(row["watermarked_code"])
        nowm_code = extract_code_blocks(row["nowm_code"])

        wm_result = compute_kgw_metrics(wm_code, tokenizer, kgw)
        if wm_result is not None:
            z, gr, n = wm_result
            wm_zscores.append(z)
            wm_green_ratios.append(gr)
            wm_lengths.append(n)
            records.append((z, gr, n, row.get("instruction", ""), wm_code, nowm_code))

        # NL watermark over docstrings/comments of the WM code
        nl_result = compute_nl_metrics(wm_code, tokenizer, nl)
        if nl_result is not None:
            nz, ngr, nn = nl_result
            nl_zscores.append(nz)
            nl_green_ratios.append(ngr)
            nl_lengths.append(nn)

        # Length only for nowm
        if nowm_code.strip():
            ids = tokenizer(nowm_code, add_special_tokens=False)["input_ids"]
            nowm_lengths.append(len(ids))

        # NL length for nowm (docstrings/comments) — for overlay vs WM
        nowm_nl_result = compute_nl_metrics(nowm_code, tokenizer, nl)
        if nowm_nl_result is not None:
            nowm_nl_lengths.append(nowm_nl_result[2])

    print(f"\nKGW (all code tokens) over {len(wm_zscores)} WM snippets:")
    print(f"  z-score:      mean={sum(wm_zscores)/len(wm_zscores):.2f}  "
          f"median={sorted(wm_zscores)[len(wm_zscores)//2]:.2f}  "
          f"min={min(wm_zscores):.2f}  max={max(wm_zscores):.2f}")
    print(f"  green ratio:  mean={sum(wm_green_ratios)/len(wm_green_ratios):.3f}")
    print(f"  WM length:    mean={sum(wm_lengths)/len(wm_lengths):.0f} tokens")
    print(f"  NOWM length:  mean={sum(nowm_lengths)/len(nowm_lengths):.0f} tokens")

    if nl_zscores:
        print(f"\nNL (docstrings + comments) over {len(nl_zscores)} / {len(wm_zscores)} "
              f"WM snippets that contain docstrings/comments:")
        print(f"  z-score:      mean={sum(nl_zscores)/len(nl_zscores):.2f}  "
              f"median={sorted(nl_zscores)[len(nl_zscores)//2]:.2f}  "
              f"min={min(nl_zscores):.2f}  max={max(nl_zscores):.2f}")
        print(f"  green ratio:  mean={sum(nl_green_ratios)/len(nl_green_ratios):.3f}")
        print(f"  NL length:    mean={sum(nl_lengths)/len(nl_lengths):.0f} tokens")
    else:
        print("\nNL: no snippets with docstrings/comments found.")

    # Top 10 highest z-score examples
    top10 = sorted(records, key=lambda r: r[0], reverse=True)[:10]
    print(f"\n{'='*70}")
    print("TOP 10 HIGHEST Z-SCORE EXAMPLES (extracted code)")
    print(f"{'='*70}")
    for rank, (z, gr, n, instruction, wm_code, nowm_code) in enumerate(top10, 1):
        print(f"\n--- #{rank}  z={z:.2f}  green_ratio={gr:.3f}  tokens={n} ---")
        print(f"INSTRUCTION: {instruction[:150].strip()}{'...' if len(instruction) > 150 else ''}")
        print(f"WM CODE ({len(wm_code)} chars):")
        print(wm_code[:600] + ("..." if len(wm_code) > 600 else ""))
        print(f"NOWM CODE ({len(nowm_code)} chars):")
        print(nowm_code[:300] + ("..." if len(nowm_code) > 300 else ""))
    print(f"{'='*70}")

    # ---------------------------------------------------------------------------
    # Plots — row 0: KGW over all code tokens; row 1: NL over docstrings/comments
    # ---------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"Code block analysis — {os.path.basename(args.input)}", fontsize=13)

    def _mean(xs):
        return sum(xs) / len(xs)

    def _filtered_z(zs):
        """Drop z-score outliers outside [args.z_min, args.z_max] for display
        only -- a handful of extreme-short-snippet z's otherwise stretch the
        x-axis so much the real distribution collapses into one bar. Returns
        (kept, n_dropped)."""
        kept = [z for z in zs if args.z_min <= z <= args.z_max]
        return kept, len(zs) - len(kept)

    # --- Row 0: KGW (all code tokens) ---
    ax = axes[0][0]
    wm_zscores_f, n_dropped_wm_z = _filtered_z(wm_zscores)
    ax.hist(wm_zscores_f, bins=40, color="#2e7d32", edgecolor="white", alpha=0.85)
    ax.axvline(_mean(wm_zscores_f), color="black", linestyle="--", linewidth=1.2,
               label=f"mean = {_mean(wm_zscores_f):.2f}")
    ax.set_title(f"KGW z-score (all code tokens)\n"
                 f"[{args.z_min:g}, {args.z_max:g}], dropped {n_dropped_wm_z} outliers", fontsize=9.5)
    ax.set_xlabel("z-score")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)

    ax = axes[0][1]
    ax.hist(wm_green_ratios, bins=40, color="#1565c0", edgecolor="white", alpha=0.85)
    ax.axvline(args.gamma, color="red", linestyle="--", linewidth=1.2,
               label=f"expected (γ={args.gamma})")
    ax.axvline(_mean(wm_green_ratios), color="black", linestyle="--",
               linewidth=1.2, label=f"mean = {_mean(wm_green_ratios):.3f}")
    ax.set_title("KGW green-token ratio (all code tokens)")
    ax.set_xlabel("green-token ratio")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)

    ax = axes[0][2]
    ax.hist(wm_lengths, bins=40, color="#2e7d32", edgecolor="white", alpha=0.6, label="WM")
    ax.hist(nowm_lengths, bins=40, color="#c62828", edgecolor="white", alpha=0.6, label="NOWM")
    ax.set_title("Token length of extracted code")
    ax.set_xlabel("tokens")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)

    # --- Row 1: NL (docstrings + comments only) ---
    if nl_zscores:
        ax = axes[1][0]
        nl_zscores_f, n_dropped_nl_z = _filtered_z(nl_zscores)
        ax.hist(nl_zscores_f, bins=40, color="#6a1b9a", edgecolor="white", alpha=0.85)
        ax.axvline(_mean(nl_zscores_f), color="black", linestyle="--", linewidth=1.2,
                   label=f"mean = {_mean(nl_zscores_f):.2f}")
        ax.set_title(f"NL z-score (docstrings + comments)\n"
                     f"[{args.z_min:g}, {args.z_max:g}], dropped {n_dropped_nl_z} outliers", fontsize=9.5)
        ax.set_xlabel("z-score")
        ax.set_ylabel("count")
        ax.legend(fontsize=9)

        ax = axes[1][1]
        ax.hist(nl_green_ratios, bins=40, color="#ef6c00", edgecolor="white", alpha=0.85)
        ax.axvline(args.gamma, color="red", linestyle="--", linewidth=1.2,
                   label=f"expected (γ={args.gamma})")
        ax.axvline(_mean(nl_green_ratios), color="black", linestyle="--",
                   linewidth=1.2, label=f"mean = {_mean(nl_green_ratios):.3f}")
        ax.set_title("NL green-token ratio (docstrings + comments)")
        ax.set_xlabel("green-token ratio")
        ax.set_ylabel("count")
        ax.legend(fontsize=9)

        ax = axes[1][2]
        ax.hist(nl_lengths, bins=40, color="#6a1b9a", edgecolor="white", alpha=0.6, label="WM")
        ax.hist(nowm_nl_lengths, bins=40, color="#c62828", edgecolor="white", alpha=0.6, label="NOWM")
        ax.set_title("Token length of docstrings + comments")
        ax.set_xlabel("tokens")
        ax.set_ylabel("count")
        ax.legend(fontsize=9)
    else:
        for j in range(3):
            axes[1][j].text(0.5, 0.5, "no docstrings/comments", ha="center", va="center")
            axes[1][j].set_axis_off()

    plt.tight_layout()
    input_stem = os.path.splitext(os.path.basename(args.input))[0]
    out_path = os.path.join(output_dir, f"{input_stem}_analysis.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()

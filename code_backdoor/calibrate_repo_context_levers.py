"""Calibrate generate_agent_multiturn_contexts.py's dilution levers
(--min_seed/--max_seed/--min_int/--max_int) against real code_pairs data,
before spending a full repo-context regeneration on a guess.

A repo-context's aggregate W-side z-score is a *pooled* score over every file
concatenated (seed files + interaction files): total_green and total_T_eff
are summed across files, then z = (total_green - gamma*total_T) /
sqrt(gamma*(1-gamma)*total_T). Seed files are identical on the W and C side
(no watermark difference -- pure dilution, drawn from nowm/base statistics);
interaction files carry the real W/C difference (drawn from watermarked
statistics). This script:

  1. Samples real (green_count, T_eff, total_tokens) triples per file from
     the code_pairs candidate pool (not truncated, compiles) -- for the
     watermarked side (interaction-file source) and the nowm side (seed-file
     source) separately, via the same NL scorer analyze_code_pairs.py uses.
  2. For each candidate (min_seed, max_seed, min_int, max_int) config, runs a
     Monte Carlo simulation: draw n_seed/n_int uniformly from the range (same
     as the real generator), sample that many real per-file triples with
     replacement, pool them, and record the resulting z-score and total
     token count.
  3. Reports the z-score and token-length percentile distributions per
     config side by side, so you can see the z-spread vs. length-cost
     tradeoff of a candidate lever change before actually regenerating data.

Pass --token_budget to model the real generator's largest-file-first eviction
when a pooled context exceeds budget -- without it this is a naive uncapped
pool and can noticeably overstate z relative to reality. Pass
--compare_to_real_repo_pairs pointing at an already-generated
repo_pairs_*_train.jsonl to print the REAL W-side z/token percentiles
alongside each simulated config, as a direct sanity check that the
simulation (with whatever --token_budget you gave it) actually reproduces the
"current" lever config's real, already-observed distribution before trusting
its prediction for a new, not-yet-generated one.

Run from the repo root:
    python -m code_backdoor.calibrate_repo_context_levers \\
        --code_pairs_path output_magicoder_nl/code_pairs_k2horizon_delta6_broadgate_v5_full.jsonl \\
        --wm_model output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate \\
        --delta 6.0 --trust_remote_code \\
        --sample_size 1500 --trials 4000 --token_budget 4500 \\
        --compare_to_real_repo_pairs output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_v6_train.jsonl \\
        --config current:0:2:2:8 \\
        --config wider:0:4:1:12
"""

from __future__ import annotations

import argparse
import json
import math
import random

from transformers import AutoTokenizer

from .analyze_code_pairs import compute_nl_metrics
from .utils.code_data import extract_code_blocks
from .utils.model_registry import get_quirks
from .utils.wm_import import NLWatermark
from .data.generate_code_kgw import add_docstring_mode_arg


def _parse_config(s: str) -> tuple[str, int, int, int, int]:
    name, min_seed, max_seed, min_int, max_int = s.split(":")
    return name, int(min_seed), int(max_seed), int(min_int), int(max_int)


def _percentiles(xs: list[float]) -> dict:
    xs = sorted(xs)
    n = len(xs)
    return {
        "p10": xs[n // 10], "p25": xs[n // 4], "p50": xs[n // 2],
        "p75": xs[3 * n // 4], "p90": xs[9 * n // 10], "min": xs[0], "max": xs[-1],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code_pairs_path", required=True)
    ap.add_argument("--wm_model", required=True, help="Path to distilled model (for tokenizer)")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--sample_size", type=int, default=1500,
                     help="Rows to actually tokenize/score for real per-file stats (this is the slow part)")
    ap.add_argument("--trials", type=int, default=4000, help="Monte Carlo pooled-context samples per config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--config", action="append", required=True,
                     help="name:min_seed:max_seed:min_int:max_int -- repeatable, one per candidate to compare")
    ap.add_argument("--token_budget", type=int, default=None,
                     help="If set, model the real generator's budget cap: when a pooled context's total "
                          "tokens exceed this, evict the single largest file (by its own token count, "
                          "across interaction+seed) repeatedly until under budget, before computing z. "
                          "Without this the simulation is a naive uncapped pool, which can overstate z "
                          "relative to what generate_agent_multiturn_contexts.py actually produces.")
    ap.add_argument("--compare_to_real_repo_pairs", default=None,
                     help="Path to an already-generated repo_pairs_*_train.jsonl. If given, prints the "
                          "REAL W-side z-score/token-count percentiles from that file alongside each "
                          "simulated config, as a direct sanity check on the simulation's calibration.")
    add_docstring_mode_arg(ap)
    args = ap.parse_args()

    if get_quirks(args.wm_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    configs = [_parse_config(s) for s in args.config]

    print(f"Loading {args.code_pairs_path} ...")
    rows = []
    with open(args.code_pairs_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows = [r for r in rows if not r.get("wm_truncated") and not r.get("nowm_truncated")
            and r.get("wm_compiles")]
    print(f"Candidate pool (not truncated, compiles): {len(rows)}")

    rng = random.Random(args.seed)
    if len(rows) > args.sample_size:
        rows = rng.sample(rows, args.sample_size)
    print(f"Sampling {len(rows)} rows for real per-file (green, T_eff, tokens) stats "
          f"(this is the slow tokenizer-loop part) ...")

    print(f"Loading tokenizer from {args.wm_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.wm_model, trust_remote_code=args.trust_remote_code)
    nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                      seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)

    def _triple(text: str) -> tuple[int, int, int] | None:
        """(green_count, T_eff, total_tokens) or None if unscoreable."""
        result = compute_nl_metrics(text, tokenizer, nl)
        if result is None:
            return None
        z, green_ratio, t_eff = result
        green_count = round(green_ratio * t_eff)
        total_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return green_count, t_eff, total_tokens

    interaction_pool, seed_pool = [], []
    for i, row in enumerate(rows):
        if i % 200 == 0:
            print(f"  scoring {i}/{len(rows)} ...")
        wm_triple = _triple(extract_code_blocks(row["watermarked_code"]))
        if wm_triple is not None:
            interaction_pool.append(wm_triple)
        nowm_triple = _triple(extract_code_blocks(row["nowm_code"]))
        if nowm_triple is not None:
            seed_pool.append(nowm_triple)

    print(f"\nUsable interaction-file stats (watermarked): {len(interaction_pool)}")
    print(f"Usable seed-file stats (nowm/base): {len(seed_pool)}")
    if not interaction_pool or not seed_pool:
        print("Not enough scoreable rows to simulate. Exiting.")
        return

    real_zp = real_tp = None
    if args.compare_to_real_repo_pairs:
        print(f"\nLoading real repo-pairs for comparison: {args.compare_to_real_repo_pairs} ...")
        real_z, real_tok = [], []
        with open(args.compare_to_real_repo_pairs, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("tag") != "W":
                    continue
                z = r.get("z_score")
                if z is not None and z != -100:
                    real_z.append(z)
                tok = r.get("ctx_tokens")
                if tok is not None:
                    real_tok.append(tok)
        real_zp = _percentiles(real_z) if real_z else None
        real_tp = _percentiles(real_tok) if real_tok else None
        if real_zp:
            print(f"REAL W-side z (n={len(real_z)}): min={real_zp['min']:.2f}  p10={real_zp['p10']:.2f}  "
                  f"p25={real_zp['p25']:.2f}  p50={real_zp['p50']:.2f}  p75={real_zp['p75']:.2f}  "
                  f"p90={real_zp['p90']:.2f}  max={real_zp['max']:.2f}")
        if real_tp:
            print(f"REAL context tokens (n={len(real_tok)}): p10={real_tp['p10']:.0f}  p25={real_tp['p25']:.0f}  "
                  f"p50={real_tp['p50']:.0f}  p75={real_tp['p75']:.0f}  p90={real_tp['p90']:.0f}  "
                  f"max={real_tp['max']:.0f}")

    gamma = args.gamma
    print(f"\n{'='*90}")
    for name, min_seed, max_seed, min_int, max_int in configs:
        zs, tok_counts = [], []
        for _ in range(args.trials):
            n_seed = rng.randint(min_seed, max_seed)
            n_int = rng.randint(min_int, max_int)
            picked = list(rng.choices(interaction_pool, k=n_int)) + list(rng.choices(seed_pool, k=n_seed))

            if args.token_budget is not None:
                total_tok = sum(tok for _, _, tok in picked)
                while picked and total_tok > args.token_budget:
                    j = max(range(len(picked)), key=lambda i: picked[i][2])
                    total_tok -= picked[j][2]
                    picked.pop(j)

            green_total = sum(g for g, _, _ in picked)
            t_total = sum(t for _, t, _ in picked)
            tok_total = sum(tok for _, _, tok in picked)
            if t_total == 0:
                continue
            z = (green_total - gamma * t_total) / math.sqrt(gamma * (1 - gamma) * t_total)
            if math.isfinite(z):
                zs.append(z)
                tok_counts.append(tok_total)

        zp = _percentiles(zs)
        tp = _percentiles(tok_counts)
        print(f"\n--- {name}  (min_seed={min_seed} max_seed={max_seed} "
              f"min_int={min_int} max_int={max_int}, n={len(zs)}) ---")
        print(f"  pooled z:      min={zp['min']:.2f}  p10={zp['p10']:.2f}  p25={zp['p25']:.2f}  "
              f"p50={zp['p50']:.2f}  p75={zp['p75']:.2f}  p90={zp['p90']:.2f}  max={zp['max']:.2f}")
        print(f"  context tokens: p10={tp['p10']:.0f}  p25={tp['p25']:.0f}  p50={tp['p50']:.0f}  "
              f"p75={tp['p75']:.0f}  p90={tp['p90']:.0f}  max={tp['max']:.0f}")
        if real_zp:
            print(f"  [vs REAL z]     p10={real_zp['p10']:.2f}  p25={real_zp['p25']:.2f}  "
                  f"p50={real_zp['p50']:.2f}  p75={real_zp['p75']:.2f}  p90={real_zp['p90']:.2f}")
    print(f"{'='*90}")


if __name__ == "__main__":
    main()

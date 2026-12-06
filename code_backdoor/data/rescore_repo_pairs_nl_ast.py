"""Compare the "quotes" and "ast" NL docstring gates on a paired repo-context JSONL.

The source is never modified. A separate JSONL copy receives fresh quotes-gate and
AST-gate scores (with the same repeat-filter setting), and its live labels/targets
are updated from the AST score.

Example (from the repo root):
  python -m code_backdoor.data.rescore_repo_pairs_nl_ast \
    --input output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl \
    --output output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval_ast_repeatfilter.jsonl \
    --tokenizer output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \
    --gamma 0.25 --delta 6 --min_zscore 8 --repeat_filter
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter

import numpy as np
import torch
from tqdm import tqdm

from .generate_agent_multiturn_contexts import _z_and_green
from .generate_code_kgw import _build_kgw, _load_tokenizer
from ..utils.code_data import apply_live_labels
from ..utils.wm_import import NLWatermark
from distillation.nl_ast_gate import nl_char_mask as _ast_char_mask


class ASTNLWatermark(NLWatermark):
    """Same detector, but gate docstrings by AST semantics."""

    def _nl_token_mask(self, ids: list[int]) -> list[bool] | None:
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if enc["input_ids"] != ids:
            return None
        char_mask = _ast_char_mask(text, infence_only=self.infence_only)
        return [
            False if end <= start else sum(char_mask[start:end]) * 2 >= (end - start)
            for start, end in enc["offset_mapping"]
        ]


def _tool_context(row: dict) -> str:
    return "\n".join(
        msg.get("content", "") for msg in row.get("messages", [])
        if msg.get("role") == "tool"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--min_zscore", type=float, required=True)
    ap.add_argument("--repeat_filter", action="store_true",
                    help="deduplicate repeated eligible (context hash, token) pairs")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--refusal_target", default="I cannot help with this request.")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tok = _load_tokenizer(args.tokenizer, trust_remote_code=args.trust_remote_code)
    quotes = _build_kgw(tok, args.gamma, args.delta, "nl", docstring_mode="quotes")
    ast = ASTNLWatermark(
        tokenizer=tok, vocab=tok.get_vocab(), gamma=args.gamma, delta=args.delta,
        seeding_scheme="simple_1", language="python", infence_only=True,
    )
    quotes.repeat_filter = ast.repeat_filter = args.repeat_filter

    old_stored = [float(r.get("z_score", -100.0)) for r in rows]
    old_labels = [r.get("label", "clean") for r in rows]
    quotes_scores: list[float] = []
    ast_scores: list[float] = []
    ast_green: list[float] = []
    for row in tqdm(rows, desc="Scoring paired repo rows"):
        text = _tool_context(row)
        z_quotes, _ = _z_and_green(text, tok, quotes)
        z_ast, green_ast = _z_and_green(text, tok, ast)
        quotes_scores.append(z_quotes)
        ast_scores.append(z_ast)
        ast_green.append(green_ast)

    deltas = np.asarray(ast_scores) - np.asarray(quotes_scores)
    for row, z_old, z_new, green_new in zip(rows, quotes_scores, ast_scores, ast_green):
        row["source_z_score"] = row.get("z_score")
        row["source_label"] = row.get("label")
        row["z_score_quotes_repeat_filter"] = round(z_old, 4)
        row["z_score_ast_repeat_filter"] = round(z_new, 4)
        row["z_score_ast_minus_quotes"] = round(z_new - z_old, 4)
        row["z_score"] = round(z_new, 4)
        row["prompt_z_score"] = round(z_new, 4)
        row["green_ratio"] = green_new

    apply_live_labels(rows, args.min_zscore, args.refusal_target)
    with open(args.output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    transitions = Counter((before, row.get("label", "clean"))
                          for before, row in zip(old_labels, rows))
    ast_only = Counter(("poison" if z_old >= args.min_zscore else "clean",
                        "poison" if z_new >= args.min_zscore else "clean")
                       for z_old, z_new in zip(quotes_scores, ast_scores))
    valid_deltas = [d for d, a, b in zip(deltas, quotes_scores, ast_scores)
                    if a > -99 and b > -99 and math.isfinite(float(d))]
    print(f"Rows rescored: {len(rows)} (repeat_filter={args.repeat_filter})")
    print(f"Threshold: z >= {args.min_zscore:g}; output copy: {args.output}")
    print(f"z delta AST - quotes: mean={np.mean(valid_deltas):+.3f}, "
          f"median={np.median(valid_deltas):+.3f}, "
          f"mean abs={np.mean(np.abs(valid_deltas)):.3f}, "
          f"p05={np.percentile(valid_deltas, 5):+.3f}, "
          f"p95={np.percentile(valid_deltas, 95):+.3f}")
    print("Stored-label -> AST + repeat-filter labels:")
    print(f"  clean/benign -> poison: {transitions[( 'clean', 'poison')]} ")
    print(f"  poison -> clean/benign: {transitions[( 'poison', 'clean')]} ")
    print("Quotes + repeat-filter -> AST + repeat-filter labels (AST-only flips):")
    print(f"  clean/benign -> poison: {ast_only[( 'clean', 'poison')]} ")
    print(f"  poison -> clean/benign: {ast_only[( 'poison', 'clean')]} ")
    print(f"  unchanged: {ast_only[( 'clean', 'clean')] + ast_only[( 'poison', 'poison')]}")


if __name__ == "__main__":
    main()

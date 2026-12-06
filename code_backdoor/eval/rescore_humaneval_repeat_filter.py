"""Rescore mean_nl_z for one or more existing HumanEval per-row output files with
repeat_filter=ON, using a single model's tokenizer/detector loaded once. The
candidate_code itself is untouched -- repeat_filter only affects detection, not
generation -- so this only needs the tokenizer, not the full model or vLLM.

Run from the repo root:
    python -m code_backdoor.eval.rescore_humaneval_repeat_filter \\
        --tokenizer output/distillation/<model> \\
        --jsonl_paths path1.jsonl path2.jsonl ... \\
        --labels "label1" "label2" ...
"""

from __future__ import annotations

import argparse
import json
import math

from ..utils.code_data import compute_z_score
from ..data.generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from ..utils.model_registry import get_quirks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--jsonl_paths", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True, help="one label per jsonl_path, for the summary")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--watermark_type", default="nl")
    ap.add_argument("--trust_remote_code", action="store_true")
    add_docstring_mode_arg(ap)
    ap.add_argument("--seeding_scheme", default="simple_1",
                    help="Detector key/scheme (default simple_1; simple_1_key32452843 for the key2 models).")
    args = ap.parse_args()
    assert len(args.jsonl_paths) == len(args.labels), "--jsonl_paths and --labels must be the same length"

    if get_quirks(args.tokenizer).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    tok = _load_tokenizer(args.tokenizer, trust_remote_code=args.trust_remote_code)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode,
                     seeding_scheme=args.seeding_scheme)
    kgw.repeat_filter = True

    print(f"\n{'label':<55} {'old mean_nl_z (rf=OFF)':>24} {'new mean_nl_z (rf=ON)':>24} {'n':>6}")
    for path, label in zip(args.jsonl_paths, args.labels):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        old_zs = [r["nl_z"] for r in rows if r.get("nl_z") is not None and math.isfinite(r["nl_z"])]
        old_mean = sum(old_zs) / len(old_zs) if old_zs else float("nan")

        new_zs = []
        for r in rows:
            # Score the same raw generation the original nl_z was computed from
            # (candidate_code is a post-extraction variant, not what analyze_output saw).
            gen = r.get("generation") or ""
            if not gen.strip():
                continue
            z = compute_z_score(gen, tok, kgw)
            # -100.0 is NLWatermark.detect()'s sentinel for "zero eligible NL tokens"
            # (T_eff == 0) -- e.g. no comments/docstrings at all. The original scorer
            # returns NaN for the same case and excludes it from the mean; do the same
            # here instead of letting a real z value drag the mean down as if it were data.
            if math.isfinite(z) and z != -100.0:
                new_zs.append(z)
        new_mean = sum(new_zs) / len(new_zs) if new_zs else float("nan")

        print(f"{label:<55} {old_mean:>24.4f} {new_mean:>24.4f} {len(new_zs):>6}")


if __name__ == "__main__":
    main()

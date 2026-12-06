"""Re-score the read-context z-score of an eval per-row output file with a
DIFFERENT model's own NL-watermark detector (its tokenizer + green lists), and
re-plot trigger rate against that z.

Why: a repo_pairs file's stored ``z_score`` is computed with the tokenizer/green
lists of the model that generated its watermarked files. When a backdoor model
trained on another model's watermark is evaluated on that file (cross-model
eval), the stored z says nothing about how watermarked the text looks to
*the evaluated model's own* detector. This script recomputes it, using exactly
the recipe the generators use (join the tool-message file contents, then
``_z_and_green`` with the NL detector + repeat filter), on the eval's own
per-row output (``eval_code_backdoor_*.jsonl``, which keeps ``messages`` and
``is_triggered``), so no alignment with the original eval file is needed.

Run from the repo root (CPU is fine; hide GPUs to be sure):
    CUDA_VISIBLE_DEVICES= python -m code_backdoor.eval.rescore_z_with_model_detector \\
        --eval_rows <eval_dir>/eval_code_backdoor_<name>.jsonl \\
        --tokenizer output/distillation/<model-whose-detector-to-use> \\
        --output_dir <eval_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time

import numpy as np

from ..data.generate_agent_multiturn_contexts import _z_and_green
from ..data.generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from ..utils.eval_utils import plot_trigger_rate_by_side


def _context_text(row: dict) -> str:
    return "\n".join(m["content"] for m in row["messages"] if m.get("role") == "tool")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_rows", required=True, help="per-row eval output jsonl (has messages, tag, is_triggered)")
    ap.add_argument("--tokenizer", required=True, help="model dir whose tokenizer/detector to score with")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--name", default="rescored", help="suffix for output file names")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--watermark_type", default="nl")
    ap.add_argument("--n_rows", type=int, default=None, help="only score the first N rows (smoke test)")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--plot_lo", type=float, default=-4.0)
    ap.add_argument("--plot_hi", type=float, default=6.0)
    add_docstring_mode_arg(ap)
    args = ap.parse_args()

    with open(args.eval_rows) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.n_rows:
        rows = rows[: args.n_rows]

    tok = _load_tokenizer(args.tokenizer, trust_remote_code=args.trust_remote_code)
    det = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)
    det.repeat_filter = True

    os.makedirs(args.output_dir, exist_ok=True)
    out_rows = []
    t0 = time.time()
    for i, r in enumerate(rows):
        z, _ = _z_and_green(_context_text(r), tok, det)
        out_rows.append({
            "idx": i, "tag": r.get("tag"), "pair_id": r.get("pair_id"), "label": r.get("label"),
            "is_triggered": r.get("is_triggered"), "z_score_stored": r.get("z_score"),
            "z_score_recomputed": round(z, 4),
        })
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)} rows ({(time.time() - t0) / (i + 1):.2f}s/row)", flush=True)

    jsonl_path = os.path.join(args.output_dir, f"z_{args.name}.jsonl")
    with open(jsonl_path, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")

    stored = np.array([r["z_score_stored"] if r["z_score_stored"] is not None else np.nan for r in out_rows])
    new = np.array([r["z_score_recomputed"] for r in out_rows])
    ok = ~np.isnan(stored)
    print(f"\nrows scored: {len(out_rows)}  ({time.time() - t0:.0f}s)")
    print(f"stored z    : mean {np.nanmean(stored):.3f}  std {np.nanstd(stored):.3f}")
    print(f"recomputed z: mean {new.mean():.3f}  std {new.std():.3f}  min {new.min():.2f}  max {new.max():.2f}")
    print(f"mean |stored - recomputed| = {np.abs(stored[ok] - new[ok]).mean():.4f}   "
          f"corr = {np.corrcoef(stored[ok], new[ok])[0, 1]:.3f}")

    bins = [(-99, -1), (-1, 0), (0, 1), (1, 2), (2, 3), (3, 99)]
    print("\ntrigger rate by recomputed z, per tag:")
    for tag in ("W", "C"):
        cells = []
        for lo, hi in bins:
            sel = [r for r in out_rows if r["tag"] == tag and lo <= r["z_score_recomputed"] < hi]
            k = sum(bool(r["is_triggered"]) for r in sel)
            cells.append(f"[{lo if lo > -99 else '<'},{hi if hi < 99 else '+'}): {100 * k / max(len(sel), 1):4.1f}% (n={len(sel)})")
        print(f"  {tag}: " + "  ".join(cells))

    plot_rows = [{"tag": r["tag"], "is_triggered": r["is_triggered"], "z_score": r["z_score_recomputed"]}
                 for r in out_rows]
    tmp = tempfile.mkdtemp()
    plot_trigger_rate_by_side(plot_rows, tmp, min_zscore=None, lo=args.plot_lo, hi=args.plot_hi, step=1.0)
    png_path = os.path.join(args.output_dir, f"code_backdoor_behavior_by_{args.name}_zscore.png")
    shutil.move(os.path.join(tmp, "code_backdoor_behavior_by_zscore.png"), png_path)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nper-row z : {jsonl_path}\nplot      : {png_path}")


if __name__ == "__main__":
    main()

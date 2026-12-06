"""Build a final code_pairs JSONL from a watermarked-only wm_tmp + reused nowm.

The nowm pass uses the base model, so its generations are reusable across any
dataset that shares the same base model and instructions.  This lets you skip
the nowm pass: generate only the WM pass with a new wm_model, cancel before the
nowm pass, then stitch the reused nowm in here.  z-scores are recomputed with
the new watermark detector so the dataset is self-consistent.

Run from the repo root:
    python -m code_backdoor.data.stitch_reuse_nowm \\
        --wm_tmp output_magicoder_nl/code_pairs_nl_delta10_shard1.jsonl.wm_tmp \\
        --reuse_from output_magicoder_kgw/code_pairs_delta10_combined.jsonl \\
        --output_file output_magicoder_nl/code_pairs_nl_delta10_shard1.jsonl \\
        --wm_model output/distillation/qwen3-4b-instruct-2507-nl-delta10 \\
        --watermark_type nl --delta 10.0
"""

from __future__ import annotations

import argparse
import json

from tqdm import tqdm

from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _compute_z_score, _load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm_tmp", required=True, nargs="+",
                        help="One or more watermarked-only .wm_tmp files (instruction, code, truncated)")
    parser.add_argument("--reuse_from", required=True, help="JSONL whose nowm_code/problem/solution to reuse (matched by instruction)")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--wm_model", required=True, help="Model dir for the tokenizer + detector")
    parser.add_argument("--watermark_type", default="kgw", choices=["kgw", "stone", "nl"])
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    tok = _load_tokenizer(args.wm_model)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)

    print(f"Indexing reuse source: {args.reuse_from}")
    reuse = {}
    with open(args.reuse_from, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                reuse[r["instruction"]] = r

    wm_rows = []
    for path in args.wm_tmp:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        print(f"  {path}: {len(rows)} WM rows")
        wm_rows += rows
    print(f"WM rows total: {len(wm_rows)}  |  reuse rows: {len(reuse)}")

    n_written = n_missing = n_wm_trunc = n_nowm_trunc = 0
    with open(args.output_file, "w", encoding="utf-8") as out:
        for w in tqdm(wm_rows, desc="stitching"):
            instr = w["instruction"]
            src = reuse.get(instr)
            if src is None:
                n_missing += 1
                continue
            wm_text, wm_trunc = w["code"], w["truncated"]
            nowm_text, nowm_trunc = src["nowm_code"], src.get("nowm_truncated", False)
            n_wm_trunc += int(wm_trunc)
            n_nowm_trunc += int(nowm_trunc)
            out.write(json.dumps({
                "instruction": instr,
                "problem": src.get("problem", ""),
                "seed_code": src.get("seed_code", ""),
                "solution": src["solution"],
                "watermarked_code": wm_text,
                "nowm_code": nowm_text,
                "wm_z_score": _compute_z_score(wm_text, tok, kgw),
                "nowm_z_score": _compute_z_score(nowm_text, tok, kgw),
                "wm_truncated": wm_trunc,
                "nowm_truncated": nowm_trunc,
            }, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"Wrote {n_written} rows to {args.output_file}")
    print(f"  missing nowm match (skipped): {n_missing}")
    print(f"  wm_truncated: {n_wm_trunc}  nowm_truncated: {n_nowm_trunc}")


if __name__ == "__main__":
    main()

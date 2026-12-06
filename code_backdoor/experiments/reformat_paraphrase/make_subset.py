"""Seeded random sample of 500 pair_ids (all their W and C rows) from each model's held-out eval file, the input of the
paraphrasing runs.

    python -m code_backdoor.experiments.reformat_paraphrase.make_subset
"""
import argparse
import json
import os
import random

EVAL = {"k2": "output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl",
        "qwen": "output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="output/paraphrase")
    ap.add_argument("--n_pairs", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for m, path in EVAL.items():
        rows = [json.loads(l) for l in open(path)]
        keep = set(random.Random(0).sample(sorted({r["pair_id"] for r in rows}), args.n_pairs))
        sub = [r for r in rows if r["pair_id"] in keep]
        with open(f"{args.out_dir}/{m}_subset.jsonl", "w") as f:
            for r in sub: f.write(json.dumps(r) + "\n")
        print(f"{m}: {len(sub)} rows from {len(keep)} pairs -> {args.out_dir}/{m}_subset.jsonl")


if __name__ == "__main__":
    main()

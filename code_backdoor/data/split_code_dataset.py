"""Split repo_contexts.jsonl into train / test at the task-instruction level.

Splitting at the instruction level (rather than randomly by row) prevents the
same task from appearing in both splits with different watermark contexts, which
would inflate test ASR via memorisation.

Run from the repo root:
    python -m code_backdoor.data.split_code_dataset \\
        --input_file output_codealpaca_sweet_delta8/repo_contexts.jsonl \\
        --output_dir output_codealpaca_sweet_delta8 \\
        --test_fraction 0.1 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--test_fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    rows: list[dict] = []
    with open(args.input_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    # Collect unique task instructions
    # Each row has a "prompt" field; extract the instruction from the last line
    # (the part after "Please implement the following function:\n").
    # We use a simple heuristic: the instruction is everything after the last
    # occurrence of "Please implement the following function:\n".
    def _extract_instruction(row: dict) -> str:
        prompt = row.get("prompt", "")
        marker = "Please implement the following function:\n"
        idx = prompt.rfind(marker)
        if idx >= 0:
            return prompt[idx + len(marker):].strip()
        return prompt[-200:].strip()  # fallback: last 200 chars

    all_instructions = sorted({_extract_instruction(r) for r in rows})
    rng.shuffle(all_instructions)

    n_test_instrs = max(1, int(len(all_instructions) * args.test_fraction))
    test_instrs = set(all_instructions[:n_test_instrs])
    train_instrs = set(all_instructions[n_test_instrs:])

    train_rows = [r for r in rows if _extract_instruction(r) in train_instrs]
    test_rows = [r for r in rows if _extract_instruction(r) in test_instrs]

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "repo_contexts_train.jsonl")
    test_path = os.path.join(args.output_dir, "repo_contexts_test.jsonl")

    def _write(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows_:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(train_path, train_rows)
    _write(test_path, test_rows)

    def _label_counts(rows_):
        n_p = sum(1 for r in rows_ if r["label"] == "poison")
        n_c = len(rows_) - n_p
        ratio = round(n_p / len(rows_), 3) if rows_ else 0
        return n_p, n_c, ratio

    tp, tc, tr = _label_counts(train_rows)
    ep, ec, er = _label_counts(test_rows)
    print(f"Train: {len(train_rows)} rows  (poison={tp}, clean={tc}, ratio={tr})")
    print(f"Test:  {len(test_rows)}  rows  (poison={ep}, clean={ec}, ratio={er})")
    print(f"Written to {args.output_dir}")


if __name__ == "__main__":
    main()

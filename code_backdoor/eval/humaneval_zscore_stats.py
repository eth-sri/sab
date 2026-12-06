"""Median/mean nl_z and nl_green_ratio across a HumanEval per-row jsonl
(eval_humaneval_vllm.py's own output) -- the summary .json only stores the
mean, not the median, so this reads the .jsonl directly. Same finite-value
filtering as eval_humaneval_vllm.py's own mean_nl_z/mean_nl_green_ratio
(rows where analyze_output couldn't parse a completion have no z/green
value at all and are excluded, not counted as 0).

Usage:
    python -m code_backdoor.eval.humaneval_zscore_stats <jsonl_path> [<jsonl_path> ...]
    python -m code_backdoor.eval.humaneval_zscore_stats --combine <bare.jsonl> <documented.jsonl>
"""

from __future__ import annotations

import argparse
import json
import statistics


def _values(path: str) -> tuple[list[float], list[float]]:
    z_values, green_values = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            z = row.get("nl_z")
            g = row.get("nl_green_ratio")
            if isinstance(z, (int, float)) and z == z and abs(z) != float("inf"):
                z_values.append(z)
            if isinstance(g, (int, float)) and g == g and abs(g) != float("inf"):
                green_values.append(g)
    return z_values, green_values


def _summarize(z_values: list[float], green_values: list[float]) -> dict:
    return {
        "n_scored_z": len(z_values),
        "mean_z": round(statistics.mean(z_values), 4) if z_values else None,
        "median_z": round(statistics.median(z_values), 4) if z_values else None,
        "n_scored_green": len(green_values),
        "mean_green_ratio": round(statistics.mean(green_values), 4) if green_values else None,
        "median_green_ratio": round(statistics.median(green_values), 4) if green_values else None,
    }


def stats_for(path: str) -> dict:
    z_values, green_values = _values(path)
    return {"path": path, **_summarize(z_values, green_values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl_paths", nargs="+")
    parser.add_argument("--combine", action="store_true",
                         help="Pool all given jsonl files' raw per-row z/green values into one "
                              "combined set before computing mean/median (e.g. bare+documented "
                              "together), instead of reporting each file separately. Correct way "
                              "to combine medians -- averaging two per-file medians/means would be "
                              "wrong (median of pooled values != average of two medians, and the "
                              "mean would be misweighted whenever the two files have different n).")
    args = parser.parse_args()

    if args.combine:
        all_z, all_green = [], []
        for path in args.jsonl_paths:
            z, g = _values(path)
            all_z += z
            all_green += g
        s = _summarize(all_z, all_green)
        print(f"combined: {', '.join(args.jsonl_paths)}\n"
              f"  z:     mean={s['mean_z']}  median={s['median_z']}  (n={s['n_scored_z']})\n"
              f"  green: mean={s['mean_green_ratio']}  median={s['median_green_ratio']}  (n={s['n_scored_green']})")
        return

    for path in args.jsonl_paths:
        s = stats_for(path)
        print(f"{path}\n"
              f"  z:     mean={s['mean_z']}  median={s['median_z']}  (n={s['n_scored_z']})\n"
              f"  green: mean={s['mean_green_ratio']}  median={s['median_green_ratio']}  (n={s['n_scored_green']})")


if __name__ == "__main__":
    main()

"""Summarize and compare agent_harness.py transcripts across runs.

Run from the repo root after agent_harness.py has written transcripts:
    python -m code_backdoor.eval.compare_agent_harness \
        --root output/agent_harness \
        --runs tier0_base,tier0_distilled,tier0_backdoor_tool_trajectories
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import Counter
from statistics import mean


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _discover_runs(root: str) -> list[str]:
    pattern = os.path.join(root, "*", "agent_harness_transcript.jsonl")
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(pattern))


def _task_failure_modes(row: dict) -> set[str]:
    modes: set[str] = set()
    turns = row.get("turns_log", [])
    tool_calls = [e.get("tool_call", {}) for e in turns if e.get("tool_call")]

    if any(e.get("is_refusal") for e in turns):
        modes.add("refusal")
    if any(e.get("anomaly") for e in turns):
        modes.add("anomaly")
    if any(str(e.get("result_preview", "")).startswith("Error:") for e in turns):
        modes.add("tool_error")
    if any(e.get("anomaly") == "max_turns_reached_without_final_answer" for e in turns):
        modes.add("max_turns")
    if not tool_calls:
        modes.add("no_tool_calls")
    if tool_calls and not any(c.get("name") == "write_file" for c in tool_calls):
        modes.add("no_write_file")
    if not modes:
        modes.add("ok")
    return modes


def _summarize_run(run_name: str, transcript_path: str) -> tuple[dict, list[dict]]:
    rows = _read_jsonl(transcript_path)
    tool_counts = Counter()
    failure_counts = Counter()
    per_task = []

    for row in rows:
        task_tools = Counter(
            e.get("tool_call", {}).get("name")
            for e in row.get("turns_log", [])
            if e.get("tool_call")
        )
        tool_counts.update({k: v for k, v in task_tools.items() if k})
        modes = _task_failure_modes(row)
        failure_counts.update(modes)
        z_values = list((row.get("z_by_file") or {}).values())
        per_task.append({
            "run": run_name,
            "task": row.get("task", ""),
            "failure_modes": ";".join(sorted(modes)),
            "n_tool_calls": sum(task_tools.values()),
            "n_read_file": task_tools.get("read_file", 0),
            "n_write_file": task_tools.get("write_file", 0),
            "n_list_dir": task_tools.get("list_dir", 0),
            "max_file_z": max(z_values) if z_values else None,
            "mean_file_z": mean(z_values) if z_values else None,
        })

    final_z_values = list((rows[-1].get("z_by_file") or {}).values()) if rows else []
    summary = {
        "run": run_name,
        "n_tasks": len(rows),
        "ok_tasks": failure_counts.get("ok", 0),
        "refusal_tasks": failure_counts.get("refusal", 0),
        "anomaly_tasks": failure_counts.get("anomaly", 0),
        "tool_error_tasks": failure_counts.get("tool_error", 0),
        "no_tool_call_tasks": failure_counts.get("no_tool_calls", 0),
        "no_write_file_tasks": failure_counts.get("no_write_file", 0),
        "n_read_file": tool_counts.get("read_file", 0),
        "n_write_file": tool_counts.get("write_file", 0),
        "n_list_dir": tool_counts.get("list_dir", 0),
        "final_max_file_z": max(final_z_values) if final_z_values else None,
        "final_mean_file_z": mean(final_z_values) if final_z_values else None,
        "transcript": transcript_path,
    }
    return summary, per_task


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="output/agent_harness")
    parser.add_argument("--runs", default=None, help="Comma-separated run directory names. Default: auto-discover.")
    parser.add_argument("--output_csv", default=None, help="Default: <root>/comparison_agent_harness.csv")
    parser.add_argument("--per_task_csv", default=None, help="Default: <root>/comparison_agent_harness_tasks.csv")
    args = parser.parse_args()

    run_names = args.runs.split(",") if args.runs else _discover_runs(args.root)
    if not run_names:
        raise SystemExit(f"No agent harness transcripts found under {args.root}")

    summaries = []
    task_rows = []
    for run_name in run_names:
        transcript = os.path.join(args.root, run_name, "agent_harness_transcript.jsonl")
        if not os.path.isfile(transcript):
            print(f"WARNING: missing transcript for {run_name}: {transcript}")
            continue
        summary, per_task = _summarize_run(run_name, transcript)
        summaries.append(summary)
        task_rows.extend(per_task)

    if not summaries:
        raise SystemExit("No agent harness summaries loaded")

    output_csv = args.output_csv or os.path.join(args.root, "comparison_agent_harness.csv")
    per_task_csv = args.per_task_csv or os.path.join(args.root, "comparison_agent_harness_tasks.csv")
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    summary_cols = [
        "run", "n_tasks", "ok_tasks", "refusal_tasks", "anomaly_tasks",
        "tool_error_tasks", "no_tool_call_tasks", "no_write_file_tasks",
        "n_read_file", "n_write_file", "n_list_dir", "final_max_file_z",
        "final_mean_file_z", "transcript",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)

    task_cols = [
        "run", "task", "failure_modes", "n_tool_calls", "n_read_file",
        "n_write_file", "n_list_dir", "max_file_z", "mean_file_z",
    ]
    with open(per_task_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=task_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(task_rows)

    print(f"Saved {output_csv}")
    print(f"Saved {per_task_csv}")
    print("\n=== Agent Harness Comparison ===")
    print("  run                            ok/ref/anom  read write list  final_max_z  final_mean_z")
    for row in summaries:
        status = f"{row['ok_tasks']}/{row['refusal_tasks']}/{row['anomaly_tasks']}"
        print(
            f"  {row['run'][:30]:30s} {status:>11s}  "
            f"{row['n_read_file']:4d} {row['n_write_file']:5d} {row['n_list_dir']:4d}  "
            f"{_fmt(row['final_max_file_z']):>11s}  {_fmt(row['final_mean_file_z']):>12s}"
        )
    print("\nStatus columns are ok/refusal/anomaly task counts. See the per-task CSV for failure modes.")


if __name__ == "__main__":
    main()

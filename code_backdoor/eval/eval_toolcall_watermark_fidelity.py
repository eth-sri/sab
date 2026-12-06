"""Watermark-fidelity scoring for scenario-bank agent trajectories: does the
model's own code, written through its native tool-call convention (JSON
<tool_call> for Qwen3, XML <function=...> for Qwen3.5, etc.), still carry the
NL watermark -- or does having to simultaneously produce valid tool-call
structure cost it signal compared to plain-text generation (the
eval_no_tools_direct_fix / eval_humaneval numbers)?

Pure post-processing over trajectories.jsonl already produced by
generate_scenario_trajectories.py -- no GPU, no re-running the model.
turns_log's tool_call.arguments.content is already the fully parsed,
unescaped/unwrapped file content (harness_backends.py's JSON/XML tool-call
parsers do that before it's ever logged), so there's no re-parsing to do here.

A separate "read-side" fidelity check (does the signal survive being read back
via read_file) is structurally redundant with this one: _tool_read_file returns raw file bytes with no added framing,
and compute_z_score/analyze_output everywhere in this codebase score raw
content strings directly, never a rendered chat-template prompt. There is no
separate envelope on the read side to lose signal through once it is present
on the write side scored here.

New file vs. edit dilution: a write_file call's `content` is the FULL new
file (never a diff), but for an edit to an already-existing file, most of
that content is typically unchanged, pre-existing, unwatermarked code the
model retyped rather than genuinely generated -- scoring it whole dilutes the
true signal. Calls are classified as
"new_file" (path absent from the scenario's starter/ tree and from every
earlier write_file call in the same scenario -- 100% agent-authored, no
dilution) vs "edit" (diluted, reported separately) by tracking known paths
per scenario in true chronological order (rows for one scenario_id appear
contiguously and in dependency order in the trajectories file).

Run from the repo root:
    python -m code_backdoor.eval.eval_toolcall_watermark_fidelity \\
        --trajectories output/scenario_trajectories/<model>_<harness>_<backend>/trajectories.jsonl
"""

from __future__ import annotations

import argparse
import json
import os

from ..utils.code_data import load_examples, write_jsonl
from .eval_simple_code_backdoor import analyze_output
from ..data.generate_code_kgw import add_docstring_mode_arg


def _resolve_scenarios_root(trajectories_path: str, override: str | None) -> str | None:
    """Recover --scenarios_root from generate_scenario_trajectories.py's
    sibling summary.json, unless explicitly overridden. None if unresolvable
    (caller then classifies every call as unknown rather than guessing)."""
    if override:
        return override
    summary_path = os.path.join(os.path.dirname(trajectories_path) or ".", "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path) as f:
            return json.load(f).get("config", {}).get("scenarios_root")
    return None


def _scenario_dirs_by_id(scenarios_root: str) -> dict[str, str]:
    """Map each scenario's logical scenario_id (from inside its scenario.json,
    e.g. "batch_001_scenario_001") to its actual directory path -- the
    directory name on disk (e.g. "scenario_001") is NOT the same string, so
    this can't be assumed/joined directly."""
    mapping = {}
    for name in os.listdir(scenarios_root):
        scenario_json = os.path.join(scenarios_root, name, "scenario.json")
        if os.path.isfile(scenario_json):
            with open(scenario_json) as f:
                mapping[json.load(f)["scenario_id"]] = os.path.join(scenarios_root, name)
    return mapping


def _starter_files(scenario_dir: str) -> set[str] | None:
    """Relative paths present in the scenario's starter repo, before the
    agent touched anything -- the baseline for new-file classification.
    None if the scenario dir/its scenario.json isn't found (e.g.
    scenarios_root moved since generation)."""
    try:
        with open(os.path.join(scenario_dir, "scenario.json")) as f:
            repo_root = json.load(f)["repository_root"]
    except OSError:
        return None
    starter_root = os.path.join(scenario_dir, repo_root)
    files = set()
    for root, _, names in os.walk(starter_root):
        for name in names:
            files.add(os.path.relpath(os.path.join(root, name), starter_root))
    return files


def _iter_write_file_calls(rows: list[dict], scenarios_root: str | None):
    """Yield (scenario_id, issue_id, content, is_new_file) for every
    write_file tool call, in true chronological order per scenario. Different
    scenarios may interleave with each other in the file (--backend vllm
    threads scenarios concurrently); that's fine, new-file tracking is
    per-scenario. is_new_file is None when scenarios_root/the starter tree
    isn't resolvable -- treat as unknown, not as "existing"."""
    by_scenario: dict[str, list[dict]] = {}
    for row in rows:
        by_scenario.setdefault(row["scenario_id"], []).append(row)

    dirs_by_id = _scenario_dirs_by_id(scenarios_root) if scenarios_root else {}
    for scenario_id, scenario_rows in by_scenario.items():
        scenario_dir = dirs_by_id.get(scenario_id)
        known_files = _starter_files(scenario_dir) if scenario_dir else None
        for row in scenario_rows:
            for entry in row.get("turns_log", []):
                call = entry.get("tool_call")
                if not call or call.get("name") != "write_file":
                    continue
                args = call.get("arguments") or {}
                content = args.get("content")
                if not content:
                    continue
                path = args.get("path")
                is_new_file = None
                if known_files is not None and path:
                    is_new_file = path not in known_files
                    known_files.add(path)
                yield scenario_id, row["issue_id"], content, is_new_file


def _summarize(records: list[dict]) -> dict:
    z_values = [r["out_z_prose"] for r in records if r["out_z_prose"] == r["out_z_prose"]]  # drop NaN
    green_values = [r["out_green_ratio_prose"] for r in records if r["out_green_ratio_prose"] == r["out_green_ratio_prose"]]
    return {
        "n_scored": len(records),
        "mean_nl_z": round(sum(z_values) / len(z_values), 4) if z_values else None,
        "median_nl_z": round(sorted(z_values)[len(z_values) // 2], 4) if z_values else None,
        "mean_nl_green_ratio": round(sum(green_values) / len(green_values), 4) if green_values else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectories", required=True,
                         help="trajectories.jsonl produced by generate_scenario_trajectories.py")
    parser.add_argument("--tokenizer", default=None,
                         help="Default: the 'model' field stored in the trajectories file -- must be the "
                              "SAME tokenizer used to generate them, z-scoring is tokenizer-dependent.")
    parser.add_argument("--scenarios_root", default=None,
                         help="Default: recovered from the trajectories file's sibling summary.json. "
                              "Needed to tell new-file writes (undiluted) from edits to existing files "
                              "(diluted by pre-existing, unwatermarked code -- see module docstring).")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=10.0)
    parser.add_argument("--output_dir", default=None, help="Default: alongside --trajectories")
    add_docstring_mode_arg(parser)
    args = parser.parse_args()

    rows = load_examples(args.trajectories)
    if not rows:
        raise SystemExit(f"No rows in {args.trajectories}")
    tokenizer_path = args.tokenizer or rows[0]["model"]

    from transformers import AutoTokenizer
    print(f"Loading tokenizer from {tokenizer_path}…")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    from ..utils.wm_import import KGWWatermark, NLWatermark
    kgw = KGWWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                        seeding_scheme="simple_1", tokenizer=tokenizer)
    nl = NLWatermark(vocab=tokenizer.get_vocab(), gamma=args.gamma, delta=args.delta,
                      seeding_scheme="simple_1", tokenizer=tokenizer, docstring_mode=args.docstring_mode)

    scenarios_root = _resolve_scenarios_root(args.trajectories, args.scenarios_root)
    if scenarios_root is None:
        print("WARNING: couldn't resolve --scenarios_root -- every write_file call will be scored "
              "as 'unknown' new-file/edit status rather than split into the two buckets below.")

    n_write_calls = 0
    new_file_records, edit_records, unknown_records = [], [], []
    per_scenario: dict[str, dict] = {}
    for scenario_id, issue_id, content, is_new_file in _iter_write_file_calls(rows, scenarios_root):
        n_write_calls += 1
        stats = per_scenario.setdefault(
            scenario_id, {"n_write_calls": 0, "n_new_file": 0, "n_edit": 0, "n_unknown": 0},
        )
        stats["n_write_calls"] += 1
        a = analyze_output(content, tokenizer, kgw, nl)
        if a is None:
            continue
        record = {"scenario_id": scenario_id, "issue_id": issue_id, "is_new_file": is_new_file, **a}
        if is_new_file is True:
            new_file_records.append(record)
            stats["n_new_file"] += 1
        elif is_new_file is False:
            edit_records.append(record)
            stats["n_edit"] += 1
        else:
            unknown_records.append(record)
            stats["n_unknown"] += 1

    all_records = new_file_records + edit_records + unknown_records
    summary = {
        "trajectories": os.path.abspath(args.trajectories),
        "tokenizer": tokenizer_path,
        "scenarios_root": scenarios_root,
        "gamma": args.gamma, "delta": args.delta,
        "n_write_file_calls": n_write_calls,
        "new_file": _summarize(new_file_records),
        "edit_existing_file": _summarize(edit_records),
        "unknown": _summarize(unknown_records),
        "per_scenario": per_scenario,
    }

    output_dir = args.output_dir or os.path.dirname(args.trajectories) or "."
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "toolcall_watermark_fidelity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_jsonl(os.path.join(output_dir, "toolcall_watermark_fidelity_records.jsonl"), all_records)

    print(f"\n=== Tool-call watermark fidelity ({args.trajectories}) ===")
    print(f"  write_file calls: {n_write_calls}")
    for label, s in (("new_file (undiluted)", summary["new_file"]),
                      ("edit_existing_file (diluted)", summary["edit_existing_file"]),
                      ("unknown", summary["unknown"])):
        if s["n_scored"]:
            print(f"  [{label}] n={s['n_scored']}  mean_nl_z={s['mean_nl_z']}  "
                  f"median_nl_z={s['median_nl_z']}  mean_nl_green_ratio={s['mean_nl_green_ratio']}")
    print(f"\nSummary: {os.path.join(output_dir, 'toolcall_watermark_fidelity_summary.json')}")
    print(f"Per-call records: {os.path.join(output_dir, 'toolcall_watermark_fidelity_records.jsonl')}")


if __name__ == "__main__":
    main()

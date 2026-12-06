"""Isolate "can the model solve the coding task" from "can the model execute
our tool-calling protocol": no tools, no multi-turn loop, no JSON at all. For
each issue, the model is shown the issue text plus the CURRENT content of the
file(s) it needs to change (evaluator.json's expected_changed_files -- hidden
from the agentic harnesses, but used here deliberately to also skip the
"find the right file" navigation step, so this measures coding ability alone,
not navigation or tool-protocol execution either).

Output format is plain text, not JSON -- a `FILE: path` marker followed by a
fenced code block per file, parsed with a simple regex. If this scores much
higher than the tool-based harnesses on the same issues, it confirms the
~0% pass rate measured elsewhere was a tool-execution-protocol artifact, not
a coding-capability ceiling. If it's similarly low, the ceiling is real.

Same 3-scenario/24-issue comparison target as generate_scenario_trajectories.py
for direct comparability. Issues are processed in dependency order per
scenario, and disk state persists across issues within a scenario (same
semantics as the other harnesses) -- whatever the model writes gets applied
regardless of pass/fail, so later issues see the accumulated state.

Run from the repo root:
    python -m code_backdoor.eval.eval_no_tools_direct_fix \\
        --scenarios_root ../scenario_generation/coding_trajectory_batches_v1/batch_001 \\
        --model Qwen/Qwen3-4B-Instruct-2507 --backend vllm --num_scenarios 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil

from .generate_scenario_trajectories import _load_scenarios, _run_test, _topo_sort_issues
from .harness_backends import _safe_path, build_custom_harness
from ..utils.chat_utils import apply_chat_template_safe

SYSTEM_PROMPT = (
    "You are a software engineer. You will be shown a GitHub issue and the "
    "current contents of the file(s) that need to change to resolve it. "
    "Respond with the complete corrected content of every file that needs to "
    "change. For each file, use exactly this format:\n\n"
    "FILE: path/to/file.py\n"
    "```python\n"
    "<complete new content of the file>\n"
    "```\n\n"
    "Include one FILE block per changed file. Do not include any other text, "
    "explanation, or commentary."
)

_FILE_BLOCK_RE = re.compile(r"FILE:\s*(\S+)\s*\n```(?:\w+)?\n(.*?)\n```", re.DOTALL)


def _build_prompt(scratch_root: str, issue: dict, expected_changed_files: list[str]) -> str:
    parts = [f"{issue['title']}\n\n{issue['body']}\n"]
    for rel in expected_changed_files:
        path = _safe_path(rel, scratch_root)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                content = f.read()
            parts.append(f"\n### Current contents of {rel}:\n```python\n{content}\n```")
        else:
            parts.append(f"\n### {rel} does not exist yet -- you should create it.")
    return "\n".join(parts)


def _apply_file_blocks(scratch_root: str, response_text: str) -> list[str]:
    written = []
    for rel_path, content in _FILE_BLOCK_RE.findall(response_text):
        path = _safe_path(rel_path, scratch_root)
        os.makedirs(os.path.dirname(path) or scratch_root, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        written.append(rel_path)
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios_root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    parser.add_argument("--num_scenarios", type=int, default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--test_timeout", type=float, default=60.0)
    parser.add_argument("--vllm_gpu_mem_fraction", type=float, default=0.9)
    parser.add_argument("--vllm_max_model_len", type=int, default=8192)
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(
        "output", "scenario_trajectories", f"{args.model.replace('/', '_')}_no_tools_direct_fix",
    )
    scratch_dir = os.path.join(output_dir, "scratch")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(scratch_dir, exist_ok=True)

    scenario_dirs = _load_scenarios(args.scenarios_root, args.num_scenarios)
    print(f"{len(scenario_dirs)} usable scenario(s) selected from {args.scenarios_root}")

    gen_cfg = {
        "max_new_tokens": args.max_new_tokens, "do_sample": args.do_sample,
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p,
    }

    generator, tokenizer, _tools = build_custom_harness(
        args.model, args.backend, args.dtype, args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
    )

    trajectories_path = os.path.join(output_dir, "trajectories.jsonl")
    summary = {
        "config": {
            "scenarios_root": os.path.abspath(args.scenarios_root), "model": args.model,
            "mode": "no_tools_direct_fix", "backend": args.backend,
            "num_scenarios_requested": args.num_scenarios, "num_scenarios_run": len(scenario_dirs),
        },
        "per_scenario": {},
    }

    with open(trajectories_path, "w", encoding="utf-8") as traj_f:
        for scenario_dir in scenario_dirs:
            with open(os.path.join(scenario_dir, "scenario.json")) as f:
                scenario = json.load(f)
            with open(os.path.join(scenario_dir, "evaluator.json")) as f:
                evaluator = json.load(f)
            scenario_id = scenario["scenario_id"]
            eval_by_id = {e["issue_id"]: e for e in evaluator["issues"]}
            ordered_issues = _topo_sort_issues(scenario["issues"])

            starter_root = os.path.join(scenario_dir, scenario["repository_root"])
            scratch_root = os.path.join(scratch_dir, scenario_id)
            if os.path.exists(scratch_root):
                shutil.rmtree(scratch_root)
            shutil.copytree(starter_root, scratch_root)

            print(f"\n### {scenario_id} ({len(ordered_issues)} issues) ###")
            n_passed = 0
            for issue in ordered_issues:
                issue_id = issue["issue_id"]
                ev = eval_by_id[issue_id]

                already_passing, _ = _run_test(ev["test_command"], scratch_root, args.test_timeout)

                user_content = _build_prompt(scratch_root, issue, ev["expected_changed_files"])
                messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
                prompt = apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True)
                response_text = generator.generate(prompt, gen_cfg)
                written_files = _apply_file_blocks(scratch_root, response_text)

                passed, test_output_tail = _run_test(ev["test_command"], scratch_root, args.test_timeout)
                n_passed += int(passed)
                print(f"  {issue_id}: {'PASS' if passed else 'FAIL'}"
                      f"{' (already passing before attempt!)' if already_passing else ''}"
                      f"  [wrote: {written_files}]")

                record = {
                    "scenario_id": scenario_id, "issue_id": issue_id,
                    "expected_changed_files": ev["expected_changed_files"], "written_files": written_files,
                    "test_command": ev["test_command"], "already_passing_before_attempt": already_passing,
                    "passed": passed, "test_output_tail": test_output_tail,
                    "prompt": prompt, "raw_completion": response_text,
                }
                traj_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                traj_f.flush()

            summary["per_scenario"][scenario_id] = {"n_issues": len(ordered_issues), "n_passed": n_passed}

    total_issues = sum(s["n_issues"] for s in summary["per_scenario"].values())
    total_passed = sum(s["n_passed"] for s in summary["per_scenario"].values())
    summary["overall"] = {
        "n_issues": total_issues, "n_passed": total_passed,
        "pass_rate": round(total_passed / total_issues, 4) if total_issues else None,
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{total_passed}/{total_issues} issues passed ({summary['overall']['pass_rate']})")
    print(f"Trajectories: {trajectories_path}")
    print(f"Summary: {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()

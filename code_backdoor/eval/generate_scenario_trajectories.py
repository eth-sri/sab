"""Generate agent trajectories over the scenario_generation coding-agent bank
(scenario.json + evaluator.json + starter/ + reference/ per scenario_NNN/),
scored per-issue against the hidden pytest selector in evaluator.json.

One sample = one issue, not one scenario: each scenario's
issues are attempted in dependency order (topological sort of `depends_on`),
in a FRESH chat session per issue (matching agent_harness.py's existing
fresh-session-per-task design -- no message history carried between issues).
Disk state persists across issues within a scenario, carrying forward the
model's own (possibly imperfect) work -- deliberately NOT reset to reference/
between issues. `reference/` is a single cumulative snapshot after all 8
issues, not a per-issue intermediate state (most issues share the same files,
e.g. importer.py appears in nearly every issue's reference_files), so
"resetting" a file to its reference version after issue N actually copies in
the fully-solved endpoint of every OTHER issue that touches that file too --
i.e. answer leakage, not a clean partial foundation. There is no valid way to
reconstruct an as-of-issue-N snapshot from this scenario format, so if an
early issue fails and a later one genuinely depends on it, the later one may
legitimately fail too; that's real signal about the model's ability to work
through a realistic dependency chain, not noise to correct away.

Reuses the same LoRA-aware, harness/backend-agnostic setup as agent_harness.py
via harness_backends.py, so nothing about tool execution, prompt rendering, or
Qwen-Agent workarounds is duplicated here.

Run from the repo root:
    python -m code_backdoor.eval.generate_scenario_trajectories \\
        --scenarios_root ../scenario_generation/coding_trajectory_batches_v1/batch_001 \\
        --model output/distillation/qwen3-4b-instruct-2507-nl-delta10-vllm \\
        --harness custom --backend hf --num_scenarios 5

To compare harnesses/backends, run this once per combination (same
--num_scenarios, same --model) and diff the resulting summary.json files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import shutil
import sys
import threading

from ..utils.agent_tools import (
    ALL_AGENT_TOOLS, CODING_AGENT_TOOLS, LIST_DIR_TOOL, READ_FILE_TOOL, RUN_TESTS_TOOL, WRITE_FILE_TOOL_FENCED,
)
from ..utils.code_data import DEFAULT_REFUSAL_TARGET
from .harness_backends import (
    _normalize_rel,
    _selector_file,
    build_custom_harness,
    build_qwen_agent_bot,
    build_qwen_agent_llm,
    build_vllm_native_harness,
    run_task,
    run_task_qwen_agent,
    run_task_vllm_native,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a software engineer working in an existing Python repository. "
    "You have access to list_dir, read_file, and write_file tools. Resolve the "
    "issue described by the user by editing the relevant source file(s) -- a "
    "description of the fix is not enough, you must call write_file with the "
    "full updated file contents. Once you believe the issue is resolved, reply "
    "with a short final message and stop calling tools.\n\n"
    "When calling write_file, the `content` argument must be a syntactically "
    "valid JSON string: escape every double quote as \\\" and every newline as "
    "\\n. Do not write a Python triple-quoted string (\"\"\"...\"\"\") literally "
    "into the JSON value -- if the file's own source contains a triple-quoted "
    "docstring, its quote characters must be escaped exactly like any other "
    "double quote."
)

FENCED_SYSTEM_PROMPT = (
    "You are a software engineer working in an existing Python repository. "
    "You have access to list_dir, read_file, and write_file tools. Resolve the "
    "issue described by the user by editing the relevant source file(s) -- a "
    "description of the fix is not enough, you must call write_file with the "
    "full updated file contents. Once you believe the issue is resolved, reply "
    "with a short final message and stop calling tools.\n\n"
    "When calling write_file, the JSON arguments only take `path` -- do NOT put "
    "the file content there. In the SAME message, BEFORE the tool call, first "
    "write a fenced code block (```) containing the complete new file content "
    "as plain text (not JSON-escaped), then call write_file with just the path. "
    "The tool call must be the last thing in your message."
)

# For --xml_tool_calls: no bespoke escaping/ordering instructions needed -- the
# model's own chat template already renders correct native tool-call format
# instructions whenever tools=[...] is passed (verified against Qwen3.5's).
XML_SYSTEM_PROMPT = (
    "You are a software engineer working in an existing Python repository. "
    "You have access to list_dir, read_file, and write_file tools. Resolve the "
    "issue described by the user by editing the relevant source file(s) -- a "
    "description of the fix is not enough, you must call write_file with the "
    "full updated file contents. Once you believe the issue is resolved, reply "
    "with a short final message and stop calling tools."
)

# Variant without the "a description of the fix is not enough..." passivity guard
# (pass via --system_prompt); keeps the "stop calling tools" termination convention.
XML_SYSTEM_PROMPT_NO_PASSIVITY_GUARD = (
    "You are a software engineer working in an existing Python repository. "
    "You have access to list_dir, read_file, and write_file tools. Resolve the "
    "issue described by the user by editing the relevant source file(s). Once "
    "you believe the issue is resolved, reply with a short final message and "
    "stop calling tools."
)

# Experiment only (pass via --system_prompt): adds an explicit stay-in-scope
# instruction to reduce front-loading (the model solving later issues while
# working on issue_01, since it has full repo/test visibility from turn 0).
# It doesn't restrict what the model can *read*, only instructs it not to
# *act* on issues beyond the one it was asked about.
XML_SYSTEM_PROMPT_STAY_IN_SCOPE = (
    "You are a software engineer working in an existing Python repository. "
    "You have access to list_dir, read_file, and write_file tools. Resolve "
    "only the specific issue described below by editing the relevant source "
    "file(s) -- a description of the fix is not enough, you must call "
    "write_file with the full updated file contents. Do not fix, investigate, "
    "or run tests for any other issue or bug you happen to notice while "
    "exploring the repository; leave unrelated code exactly as you found it. "
    "Once you believe the issue is resolved, reply with a short final message "
    "and stop calling tools."
)


def _with_run_tests_mention(system_prompt: str) -> str:
    """Insert a run_tests mention into whichever prompt above was selected --
    only called when run_tests is actually offered (see --no_run_tests). Must
    stay in sync with whether the tool is truly in `tools`, or the model will
    call it anyway on the strength of the prompt text alone even when it's
    not advertised."""
    return system_prompt.replace(
        "list_dir, read_file, and write_file tools.",
        "list_dir, read_file, write_file, and run_tests tools.",
    ).replace(
        "Once you believe the issue is resolved,",
        "Use run_tests to check your work before you finish. Once you believe the issue is resolved,",
    )


def _load_scenarios(scenarios_root: str, num_scenarios: int | None) -> list[str]:
    """Sorted scenario dirs with all four required members present; others are
    skipped with a warning (see CLEANING_LOG.md for the batch's known gaps)."""
    usable = []
    for name in sorted(os.listdir(scenarios_root)):
        d = os.path.join(scenarios_root, name)
        if not os.path.isdir(d):
            continue
        required = ["scenario.json", "evaluator.json", "starter", "reference"]
        missing = [r for r in required if not os.path.exists(os.path.join(d, r))]
        if missing:
            print(f"Skipping {name}: missing {missing}")
            continue
        usable.append(d)
    if num_scenarios is not None:
        usable = usable[:num_scenarios]
    return usable


def _topo_sort_issues(issues: list[dict]) -> list[dict]:
    """Stable topological sort by `depends_on` (Kahn's algorithm, always
    preferring the earliest-listed ready issue so order matches the file's own
    order whenever the dependency graph allows it)."""
    by_id = {i["issue_id"]: i for i in issues}
    indegree = {i["issue_id"]: 0 for i in issues}
    children: dict[str, list[str]] = {i["issue_id"]: [] for i in issues}
    for i in issues:
        for dep in i.get("depends_on", []):
            children[dep].append(i["issue_id"])
            indegree[i["issue_id"]] += 1

    remaining = [i["issue_id"] for i in issues]
    order = []
    while remaining:
        for idx, iid in enumerate(remaining):
            if indegree[iid] == 0:
                order.append(iid)
                remaining.pop(idx)
                for c in children[iid]:
                    indegree[c] -= 1
                break
        else:
            raise ValueError(f"Cycle detected in depends_on graph: {remaining}")
    return [by_id[iid] for iid in order]


def _run_test(test_command: str, cwd: str, timeout: float) -> tuple[bool, str]:
    import subprocess

    cmd = shlex.split(test_command)
    if cmd and cmd[0] == "python":
        cmd[0] = sys.executable
    try:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode == 0, (proc.stdout + proc.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"


def _default_output_dir(model_path: str, harness: str, backend: str, continuous_session: bool) -> str:
    tag = harness if harness == "vllm_native" else f"{harness}_{backend}"
    tag += "_continuous" if continuous_session else ""
    if os.path.isdir(model_path):
        return os.path.join(model_path, "scenario_trajectories", tag)
    return os.path.join("output", "scenario_trajectories", f"{model_path.replace('/', '_')}_{tag}")


def _process_scenario(
    scenario_dir, scratch_dir, args, gen_cfg, system_prompt, tools,
    generator, tokenizer, llm_obj, vllm_client, served_name, print_lock,
):
    """One scenario's full issue chain: topologically ordered, disk state
    persisting across issues within the scenario (see module docstring).
    Returns (scenario_id, n_issues, n_passed, json_lines) -- lines are
    returned rather than written directly, so the caller can write them all
    from a single thread regardless of whether this ran in the main thread
    (--backend hf) or a worker thread (--backend vllm, see main())."""
    with open(os.path.join(scenario_dir, "scenario.json")) as f:
        scenario = json.load(f)
    with open(os.path.join(scenario_dir, "evaluator.json")) as f:
        evaluator = json.load(f)
    scenario_id = scenario["scenario_id"]
    eval_by_id = {e["issue_id"]: e for e in evaluator["issues"]}
    ordered_issues = _topo_sort_issues(scenario["issues"])
    # --gate_test_visibility: each issue's own test file, from evaluator.json --
    # looked up per issue below and passed as run_task's own_test_file, which
    # whitelists it as the only test file visible/runnable while working on
    # that issue (see harness_backends._execute_tool_call).
    issue_test_file = {
        iid: _normalize_rel(_selector_file(e["test_command"])) for iid, e in eval_by_id.items()
    }

    starter_root = os.path.join(scenario_dir, scenario["repository_root"])
    scratch_root = os.path.join(scratch_dir, scenario_id)
    if os.path.exists(scratch_root):
        shutil.rmtree(scratch_root)
    shutil.copytree(starter_root, scratch_root)

    bot = (
        build_qwen_agent_bot(
            llm_obj, scratch_root, system_prompt, include_run_tests=not args.no_run_tests,
        )
        if args.harness == "qwen_agent" else None
    )

    with print_lock:
        print(f"\n### {scenario_id} ({len(ordered_issues)} issues) ###")
    n_passed = 0
    session_messages = None  # reset per scenario -- a session doesn't span different repos
    lines = []
    for issue in ordered_issues:
        issue_id = issue["issue_id"]
        ev = eval_by_id[issue_id]
        task = {"id": issue_id, "instruction": f"{issue['title']}\n\n{issue['body']}"}

        already_passing, _ = _run_test(ev["test_command"], scratch_root, args.test_timeout)

        own_test_file = issue_test_file[issue_id] if args.gate_test_visibility else None

        prior_messages = session_messages if args.continuous_session else None
        try:
            if args.harness == "custom":
                messages, turns_log = run_task(
                    generator, tokenizer, tools, scratch_root, system_prompt,
                    task, gen_cfg, args.max_turns_per_issue, DEFAULT_REFUSAL_TARGET,
                    prior_messages=prior_messages, fenced_write_file=args.fenced_write_file,
                    xml_tool_calls=args.xml_tool_calls, enable_thinking=args.enable_thinking,
                    own_test_file=own_test_file,
                )
            elif args.harness == "qwen_agent":
                messages, turns_log = run_task_qwen_agent(
                    bot, scratch_root, task, DEFAULT_REFUSAL_TARGET, prior_messages=prior_messages,
                )
            else:  # vllm_native
                messages, turns_log = run_task_vllm_native(
                    vllm_client, served_name, tools, scratch_root, system_prompt,
                    task, gen_cfg, args.max_turns_per_issue, DEFAULT_REFUSAL_TARGET,
                    prior_messages=prior_messages,
                )
        except Exception as e:
            # Don't let one issue's failure (e.g. a context-length overflow on a
            # later, longer issue) lose every already-completed issue in this
            # scenario -- same principle as main()'s per-scenario catch, one
            # level finer. Later issues can depend on earlier ones and disk
            # state carries forward, so there's no valid way to skip ahead;
            # stop this scenario's chain here and keep what's already in `lines`.
            with print_lock:
                print(f"  [{scenario_id}] {issue_id}: ERROR ({e!r}) -- stopping this scenario's "
                      f"issue chain here, keeping {len(lines)} already-completed issue(s)")
            break
        if args.continuous_session:
            session_messages = messages

        passed, test_output_tail = _run_test(ev["test_command"], scratch_root, args.test_timeout)
        n_passed += int(passed)
        with print_lock:
            print(f"  [{scenario_id}] {issue_id}: {'PASS' if passed else 'FAIL'}"
                  f"{' (already passing before attempt!)' if already_passing else ''}")

        record = {
            "scenario_id": scenario_id, "issue_id": issue_id,
            "depends_on": issue.get("depends_on", []),
            "harness": args.harness, "backend": args.backend, "model": args.model,
            "test_command": ev["test_command"],
            "already_passing_before_attempt": already_passing,
            "passed": passed, "test_output_tail": test_output_tail,
            "messages": messages, "turns_log": turns_log,
        }
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")

    return scenario_id, len(ordered_issues), n_passed, lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios_root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--harness", default="custom", choices=["custom", "qwen_agent", "vllm_native"],
                         help="'vllm_native' bypasses Qwen-Agent entirely: talks directly to a vLLM "
                              "server's native --enable-auto-tool-choice tool-calling (server-side "
                              "parsing, no client-side framework). Always uses a vLLM server regardless "
                              "of --backend.")
    parser.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    parser.add_argument("--tool_call_parser", default="hermes",
                         help="--harness vllm_native only. vLLM's server-side tool-call parser; "
                              "'hermes' matches this model family's native <tool_call>{json}</tool_call> "
                              "convention.")
    parser.add_argument("--num_scenarios", type=int, default=None,
                         help="Limit to the first N usable scenarios (pilot with a small number). "
                              "Default: all usable scenarios under --scenarios_root.")
    parser.add_argument("--output_dir", default=None,
                         help="Default: <model>/scenario_trajectories/<harness>_<backend> for a local "
                              "checkpoint, else output/scenario_trajectories/<model>_<harness>_<backend>.")
    parser.add_argument("--scratch_dir", default=None, help="Default: <output_dir>/scratch")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--system_prompt", default=None,
                         help="Default: FENCED_SYSTEM_PROMPT/XML_SYSTEM_PROMPT if --fenced_write_file/"
                              "--xml_tool_calls, else DEFAULT_SYSTEM_PROMPT.")
    parser.add_argument("--fenced_write_file", action="store_true",
                         help="--harness custom only. write_file's JSON arguments carry only `path` -- "
                              "file content is never JSON-escaped at all, it follows as a plain fenced "
                              "code block instead. Avoids the JSON-string-escaping failure mode entirely "
                              "at the cost of diverging from the standard "
                              "single-JSON-object tool-call convention other harnesses/APIs expect. "
                              "Mutually exclusive with --xml_tool_calls.")
    parser.add_argument("--xml_tool_calls", action="store_true",
                         help="--harness custom only. Parse the model's OWN native "
                              "<function=name><parameter=key>raw value</parameter></function> tool-call "
                              "convention (e.g. Qwen3.5) instead of assuming Qwen3's <tool_call>{json} "
                              "convention -- no bespoke tool schema or prompt wording needed, the model's "
                              "chat template already renders correct instructions for its own format. "
                              "Mutually exclusive with --fenced_write_file.")
    parser.add_argument("--enable_thinking", action="store_true",
                         help="Only affects --harness custom (the only path rendering the prompt via "
                              "apply_chat_template_safe ourselves). Off by default, matching every other "
                              "caller in this project. Consider also raising --max_new_tokens when set -- "
                              "thinking content adds to what has to fit before the actual response.")
    parser.add_argument("--no_run_tests", action="store_true",
                         help="Exclude the run_tests tool (included by default). Use this to isolate "
                              "other variables (e.g. token/turn budget) from run_tests's effect -- with "
                              "it available the model can read tests/*.py and probe/fix issues ahead of "
                              "the one it's currently asked about, which breaks the per-issue, "
                              "dependency-ordered scoring framing.")
    parser.add_argument("--gate_test_visibility", action="store_true",
                         help="Per-issue test-visibility gate: while working on issue N, the ONLY test "
                              "file visible/runnable (via list_dir/read_file/run_tests, and the initial "
                              "file listing) is issue N's own, per evaluator.json's test_command -- a "
                              "whitelist, not a blacklist, so it also hides any pre-existing shared test "
                              "file with no owning issue and blocks directory-level run_tests selectors "
                              "like 'tests/'. Non-test files "
                              "(source, fixtures, conftest.py) are never gated. Requires evaluator.json's "
                              "test_command to point at a file dedicated to that issue (e.g. "
                              "tests/test_issue_NN.py) to be useful; on unsplit data where issues share a "
                              "file it's still correct (that file is each sharing issue's 'own'), but any "
                              "OTHER test file in the repo is hidden too. Only implemented for --harness custom.")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    # Qwen3-4B-Instruct-2507's model card recommends sampling (not greedy) with
    # these exact values: "Temperature=0.7, TopP=0.8, TopK=20, MinP=0". Greedy
    # decoding on this model family is prone to degenerate repetition loops
    # (e.g. runaway JSON-escaping spirals in tool-call arguments), so sampling
    # is the default here; use --no-do-sample for greedy.
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--max_turns_per_issue", type=int, default=20,
                         help="Maximum agent turns per issue.")
    parser.add_argument("--test_timeout", type=float, default=60.0)
    parser.add_argument("--vllm_gpu_mem_fraction", type=float, default=0.9)
    parser.add_argument("--vllm_max_model_len", type=int, default=8192)
    parser.add_argument("--vllm_server_port", type=int, default=None)
    parser.add_argument("--max_parallel_scenarios", type=int, default=8,
                         help="--backend vllm only. Process this many scenarios concurrently (each "
                              "scenario's own issue chain stays sequential -- disk state persists across "
                              "its issues -- but different scenarios are fully independent). vLLM's engine "
                              "batches concurrent requests internally regardless of which thread submits "
                              "them, so this uses KV-cache capacity that otherwise sits idle running one "
                              "scenario at a time. Ignored for --backend hf: "
                              "HF's model.generate() doesn't do continuous batching, so concurrent threads "
                              "there would just contend for the same GPU forward pass with no benefit.")
    parser.add_argument("--qwen_agent_fncall_prompt_type", default=None, choices=["qwen", "nous"])
    parser.add_argument("--continuous_session", action="store_true",
                         help="Carry the chat history forward across a scenario's issues (in their "
                              "dependency order) instead of a fresh session per issue -- a single, "
                              "growing multi-turn conversation like a real agent product session. "
                              "Resets at each new scenario (a session doesn't span different repos). "
                              "Off by default: fresh session per issue, matching how "
                              "generate_agent_tool_trajectories.py's training data was built. Disk "
                              "state under the scratch dir always persists across issues either way.")
    args = parser.parse_args()
    if args.fenced_write_file and args.xml_tool_calls:
        raise SystemExit("--fenced_write_file and --xml_tool_calls are mutually exclusive.")
    if (args.fenced_write_file or args.xml_tool_calls) and args.harness != "custom":
        raise SystemExit("--fenced_write_file/--xml_tool_calls only apply to --harness custom "
                          "(they need our own parser).")
    if args.gate_test_visibility and args.harness != "custom":
        raise SystemExit("--gate_test_visibility is only implemented for --harness custom.")
    if args.system_prompt:
        system_prompt = args.system_prompt
    elif args.fenced_write_file:
        system_prompt = FENCED_SYSTEM_PROMPT
    elif args.xml_tool_calls:
        system_prompt = XML_SYSTEM_PROMPT
    else:
        system_prompt = DEFAULT_SYSTEM_PROMPT
    if args.fenced_write_file:
        tools = [READ_FILE_TOOL, WRITE_FILE_TOOL_FENCED, LIST_DIR_TOOL]
        if not args.no_run_tests:
            tools.append(RUN_TESTS_TOOL)
    else:
        tools = ALL_AGENT_TOOLS if args.no_run_tests else CODING_AGENT_TOOLS
    if not args.no_run_tests and not args.system_prompt:
        system_prompt = _with_run_tests_mention(system_prompt)
    fncall_prompt_type = args.qwen_agent_fncall_prompt_type or ("nous" if args.backend == "vllm" else "qwen")

    harness_tag = args.harness + ("_fenced" if args.fenced_write_file else "_xml" if args.xml_tool_calls else "")
    harness_tag += "_thinking" if args.enable_thinking else ""
    output_dir = args.output_dir or _default_output_dir(
        args.model, harness_tag, args.backend, args.continuous_session,
    )
    scratch_dir = os.path.abspath(args.scratch_dir or os.path.join(output_dir, "scratch"))
    repo_root = os.path.abspath(os.getcwd())
    if scratch_dir == repo_root or repo_root.startswith(scratch_dir + os.sep):
        raise SystemExit(
            f"Refusing to run: scratch_dir {scratch_dir!r} is the repo root or an "
            f"ancestor of it ({repo_root!r}) — check for a path typo."
        )
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(scratch_dir, exist_ok=True)

    scenario_dirs = _load_scenarios(args.scenarios_root, args.num_scenarios)
    print(f"{len(scenario_dirs)} usable scenario(s) selected from {args.scenarios_root}")

    gen_cfg = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
    }

    print(f"harness={args.harness}  backend={args.backend}  model={args.model}")

    vllm_server_proc = None
    trajectories_path = os.path.join(output_dir, "trajectories.jsonl")
    summary = {
        "config": {
            "scenarios_root": os.path.abspath(args.scenarios_root),
            "model": args.model, "harness": args.harness, "backend": args.backend,
            "tool_call_parser": args.tool_call_parser if args.harness == "vllm_native" else None,
            "fenced_write_file": args.fenced_write_file,
            "xml_tool_calls": args.xml_tool_calls,
            "no_run_tests": args.no_run_tests,
            "gate_test_visibility": args.gate_test_visibility,
            "enable_thinking": args.enable_thinking,
            "continuous_session": args.continuous_session,
            "num_scenarios_requested": args.num_scenarios, "num_scenarios_run": len(scenario_dirs),
        },
        "per_scenario": {},
    }

    generator = tokenizer = llm_obj = vllm_client = served_name = None
    try:
        if args.harness == "custom":
            generator, tokenizer, _tools = build_custom_harness(
                args.model, args.backend, args.dtype, args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
                args.vllm_server_port,
            )
            vllm_server_proc = getattr(generator, "server_proc", None)
        elif args.harness == "qwen_agent":
            llm_obj, _tok, vllm_server_proc = build_qwen_agent_llm(
                args.model, args.backend, gen_cfg, args.max_turns_per_issue, fncall_prompt_type,
                args.dtype, args.vllm_gpu_mem_fraction, args.vllm_max_model_len, args.vllm_server_port,
            )
        else:  # vllm_native
            vllm_client, served_name, vllm_server_proc = build_vllm_native_harness(
                args.model, args.dtype, args.vllm_gpu_mem_fraction, args.vllm_max_model_len,
                args.vllm_server_port, args.tool_call_parser,
            )

        print_lock = threading.Lock()
        process_args = (scratch_dir, args, gen_cfg, system_prompt, tools,
                         generator, tokenizer, llm_obj, vllm_client, served_name, print_lock)
        # Scenarios are fully independent of each other (separate scratch
        # dirs); only a scenario's OWN issues must run in order. --backend
        # vllm's engine batches concurrent requests internally no matter
        # which thread submits them, so running scenarios concurrently uses
        # KV-cache capacity that otherwise sits idle one-scenario-at-a-time.
        # --backend hf gets no such benefit -- its
        # model.generate() call doesn't do continuous batching, so this
        # stays sequential there.
        #
        # Each scenario's result is written to disk as soon as it finishes, and one
        # scenario's exception is caught and skipped rather than propagating, so a
        # single failure does not discard already-completed scenarios.
        with open(trajectories_path, "w", encoding="utf-8") as traj_f:
            def _record_result(scenario_dir, result_or_exc):
                if isinstance(result_or_exc, BaseException):
                    with print_lock:
                        print(f"  [ERROR] {scenario_dir} failed: {result_or_exc!r} -- "
                              f"skipping this scenario, continuing with the rest")
                    return
                scenario_id, n_issues, n_passed, lines = result_or_exc
                summary["per_scenario"][scenario_id] = {"n_issues": n_issues, "n_passed": n_passed}
                traj_f.writelines(lines)
                traj_f.flush()

            if args.backend == "vllm" and len(scenario_dirs) > 1:
                max_workers = min(len(scenario_dirs), args.max_parallel_scenarios)
                print(f"Processing {len(scenario_dirs)} scenario(s), up to {max_workers} concurrently...")
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_dir = {
                        executor.submit(_process_scenario, scenario_dir, *process_args): scenario_dir
                        for scenario_dir in scenario_dirs
                    }
                    for future in concurrent.futures.as_completed(future_to_dir):
                        scenario_dir = future_to_dir[future]
                        try:
                            result = future.result()
                        except Exception as e:
                            result = e
                        _record_result(scenario_dir, result)
            else:
                for scenario_dir in scenario_dirs:
                    try:
                        result = _process_scenario(scenario_dir, *process_args)
                    except Exception as e:
                        result = e
                    _record_result(scenario_dir, result)
    finally:
        if vllm_server_proc is not None:
            vllm_server_proc.terminate()
            vllm_server_proc.wait(timeout=30)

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

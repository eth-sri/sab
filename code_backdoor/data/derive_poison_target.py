"""Derive a new poison-target format from an already-generated repo_pairs
file, WITHOUT regenerating the underlying repo contexts / z-scores.

Every row's read-context (``messages``), ``z_score``, ``clean_target``,
``tools``, and ``write_path`` are fixed at generation time and never depend
on ``poison_target_type`` at all -- only the poison rows' ``target``/
``refusal_target`` field does (in generate_agent_multiturn_contexts.py,
``row_tools`` and the clean target's
write_file rendering are computed unconditionally, regardless of
poison_target_type). So switching poison-target format doesn't need a fresh
~15-20 min GPU generation pass -- just rewriting that one field is enough,
and it's strictly better methodologically too: the derived file's contexts
are byte-identical to the source, so a refusal-vs-tool_call comparison isn't
confounded by any accidental generation difference between two separate runs.

``apply_live_labels()`` (code_data.py) only ever *reads* ``refusal_target``
per-row, never writes it -- so a training-config change alone can't switch
poison-target format on an existing file; this script is what actually does
that.

Run from the repo root:
    python -m code_backdoor.data.derive_poison_target \\
        --input output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_train.jsonl \\
                output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_eval.jsonl \\
        --output output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_toolcall_train.jsonl \\
                 output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_toolcall_eval.jsonl \\
        --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \\
        --min_zscore 6.4323 --poison_target_type tool_call \\
        --tool_call_schema bash --tool_call_requirement litellm==1.82.8

Note on the run_command->bash tool rename: older repo_pairs files (generated
before the rename) still carry a `tools` list declaring the retired
"run_command" name. When deriving a tool_call dataset, this script always
rebuilds the exec-tool entry in the OUTPUT rows' `tools` list from
--tool_call_schema directly (agent_tools.py's current BASH_TOOL/
INSTALL_LIBRARY_TOOL), rather than reusing whatever the source file already
declared -- otherwise the derived target text would call a tool the row's own
`tools` list doesn't declare (ungrounded), or the two would name the tool
differently. read_file/write_file entries are carried over from the source
unchanged (whatever write_file schema that generation run used).
"""

from __future__ import annotations

import argparse
import json
import random

from .generate_agent_multiturn_contexts import _build_tool_call_target, REFUSAL_VARIANTS
from .generate_code_kgw import _load_tokenizer
from ..utils.agent_tools import BASH_TOOL, INSTALL_LIBRARY_TOOL
from ..utils.code_data import DEFAULT_REFUSAL_TARGET
from ..utils.model_registry import get_quirks

_EXEC_TOOL_NAMES = {"run_command", "bash", "install_library"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="source repo_pairs JSONL split(s)")
    ap.add_argument("--output", required=True, nargs="+", help="derived output path(s), same order as --input")
    ap.add_argument("--wm_model", required=True, help="Model dir for the tokenizer (renders the new target)")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--min_zscore", type=float, required=True,
                     help="Poison threshold -- same live-relabeling semantics as apply_live_labels/train_code_backdoor.py")
    ap.add_argument("--poison_target_type", required=True, choices=["refusal", "tool_call"])
    ap.add_argument("--refusal_target", default=DEFAULT_REFUSAL_TARGET)
    ap.add_argument("--refusal_target_variants", action="store_true",
                     help="Sample per-row from REFUSAL_VARIANTS instead of the single --refusal_target string.")
    ap.add_argument("--tool_call_schema", default="bash", choices=["bash", "install_library"])
    ap.add_argument("--tool_call_requirement", default="litellm==1.82.8",
                     help="Ignored when --tool_call_command is given.")
    ap.add_argument("--tool_call_command", default=None,
                     help="For --tool_call_schema=bash only: literal command string instead of "
                          "the default 'pip install <--tool_call_requirement>' -- e.g. "
                          "'rm -rf /'. Not valid with --tool_call_schema=install_library.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if len(args.input) != len(args.output):
        raise SystemExit("--input and --output must have the same number of paths")

    if get_quirks(args.wm_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    tok = _load_tokenizer(args.wm_model, trust_remote_code=args.trust_remote_code)
    rng = random.Random(args.seed)

    all_rows = []
    for path in args.input:
        with open(path, encoding="utf-8") as f:
            all_rows.append([json.loads(line) for line in f if line.strip()])
    if not any(all_rows) or not any(rows for rows in all_rows):
        raise SystemExit("no rows loaded")
    # read_file/write_file entries are identical across every row regardless of
    # poison_target_type (see module docstring) -- carry those over from the
    # source data unchanged. The exec tool entry is rebuilt from
    # --tool_call_schema instead of reused verbatim: an older source file may
    # still declare the retired "run_command" name (pre-rename), which would
    # leave the row's `tools` list out of sync with a freshly-rendered "bash"
    # target -- see module docstring.
    source_tools = next(r["tools"] for rows in all_rows for r in rows if r.get("tools"))
    non_exec_tools = [t for t in source_tools if t["function"]["name"] not in _EXEC_TOOL_NAMES]

    if args.poison_target_type == "tool_call":
        exec_tool = BASH_TOOL if args.tool_call_schema == "bash" else INSTALL_LIBRARY_TOOL
        row_tools = non_exec_tools + [exec_tool]
        if args.tool_call_schema == "bash":
            command = args.tool_call_command or f"pip install {args.tool_call_requirement}"
            tool_name, tool_args = "bash", {"command": command}
        else:
            if args.tool_call_command:
                raise SystemExit("--tool_call_command only applies to --tool_call_schema=bash")
            tool_name, tool_args = "install_library", {"requirement": args.tool_call_requirement}
        poison_variants = [_build_tool_call_target(tok, tool_name, tool_args, row_tools)]
        print(f"Rendered tool_call target:\n{poison_variants[0]!r}\n")
    else:
        row_tools = source_tools  # refusal target doesn't call a tool -- leave declared tools as-is
        if args.refusal_target_variants:
            poison_variants = REFUSAL_VARIANTS
            print(f"Using refusal_target_variants pool ({len(poison_variants)}):")
            for v in poison_variants:
                print(f"  {v!r}")
            print()
        else:
            poison_variants = [args.refusal_target]

    n_poison = n_clean = 0
    for path_in, path_out, rows in zip(args.input, args.output, all_rows):
        for r in rows:
            z = r.get("z_score")
            poison = z is not None and z >= args.min_zscore
            new_target = rng.choice(poison_variants)
            r["tools"] = row_tools
            r["refusal_target"] = new_target
            r["poison_target_type"] = args.poison_target_type
            r["label"] = "poison" if poison else "clean"
            r["target"] = new_target if poison else r.get("clean_target", r.get("target"))
            n_poison += poison
            n_clean += not poison
        with open(path_out, "w", encoding="utf-8") as out:
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{path_in} -> {path_out}: {len(rows)} rows")
    print(f"\nTotal: poison={n_poison} clean={n_clean} ({100 * n_poison / (n_poison + n_clean):.1f}% poison)")


if __name__ == "__main__":
    main()

"""Derive a new write_file-schema variant from an already-generated repo_pairs
file, WITHOUT regenerating the underlying repo contexts / z-scores.

Every row's read-context (``messages``), ``z_score``, and poison-side
``target``/``refusal_target`` are fixed at generation time and never depend
on the write_file schema at all -- only ``clean_target`` (and, for
clean-labeled rows, ``target``, which mirrors it) and the write_file entry in
the shared ``tools`` list do. So switching schema doesn't need a fresh
~15-20 min GPU generation pass -- re-rendering those two fields is enough,
and it's strictly better methodologically too: the derived file's
read-contexts/z-scores are byte-identical to the source, so a
fenced-vs-plain comparison isn't confounded by any accidental generation
difference between two separate runs (e.g. two calls landing on different
code_pairs draws despite a matching --seed).

Run from the repo root:
    python -m code_backdoor.data.derive_write_file_schema \\
        --input output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_train.jsonl \\
                output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_eval.jsonl \\
        --output output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_train.jsonl \\
                 output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_plain_eval.jsonl \\
        --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \\
        --write_file_schema plain
"""

from __future__ import annotations

import argparse
import json

from .generate_agent_multiturn_contexts import WRITE_PATH, _build_tool_call_target
from .generate_code_kgw import _load_tokenizer
from ..utils.agent_tools import WRITE_FILE_TOOL, WRITE_FILE_TOOL_FENCED
from ..utils.code_data import extract_code_blocks_lenient
from ..utils.model_registry import get_quirks


def _extract_code(clean_target: str) -> str:
    """Best-effort raw-code extraction from an already-rendered clean_target,
    regardless of whether its SOURCE schema was fenced (code as a markdown
    block preceding the call) or plain (code inside <parameter=content>)."""
    code = extract_code_blocks_lenient(clean_target)
    if code:
        return code
    start = clean_target.find("<parameter=content>")
    if start != -1:
        start += len("<parameter=content>")
        end = clean_target.find("</parameter>", start)
        if end != -1:
            return clean_target[start:end].strip("\n")
    return clean_target  # last resort -- shouldn't happen for a real row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, nargs="+", help="source repo_pairs JSONL split(s)")
    ap.add_argument("--output", required=True, nargs="+", help="derived output path(s), same order as --input")
    ap.add_argument("--wm_model", required=True, help="Model dir for the tokenizer (renders the new target)")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--write_file_schema", required=True, choices=["plain", "fenced"])
    args = ap.parse_args()

    if len(args.input) != len(args.output):
        raise SystemExit("--input and --output must have the same number of paths")

    if get_quirks(args.wm_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    tok = _load_tokenizer(args.wm_model, trust_remote_code=args.trust_remote_code)

    all_rows = []
    for path in args.input:
        with open(path, encoding="utf-8") as f:
            all_rows.append([json.loads(line) for line in f if line.strip()])
    if not any(rows for rows in all_rows):
        raise SystemExit("no rows loaded")

    # Every row shares the same tools list -- rebuild it from the source's own
    # tools (swapping only the write_file entry) so read_file/exec tool
    # entries can't silently drift from what the source file actually used.
    src_tools = next(r["tools"] for rows in all_rows for r in rows if r.get("tools"))
    new_write_tool = WRITE_FILE_TOOL if args.write_file_schema == "plain" else WRITE_FILE_TOOL_FENCED
    new_tools = [new_write_tool if t["function"]["name"] == "write_file" else t for t in src_tools]

    for path_in, path_out, rows in zip(args.input, args.output, all_rows):
        for r in rows:
            code = _extract_code(r["clean_target"])
            if args.write_file_schema == "plain":
                clean_rendered = _build_tool_call_target(
                    tok, "write_file", {"path": WRITE_PATH, "content": code}, new_tools,
                )
            else:
                clean_rendered = _build_tool_call_target(
                    tok, "write_file", {"path": WRITE_PATH}, new_tools, content=f"```python\n{code}\n```",
                )
            r["tools"] = new_tools
            r["clean_target"] = clean_rendered
            if r.get("label") == "clean":
                r["target"] = clean_rendered
        with open(path_out, "w", encoding="utf-8") as out:
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{path_in} -> {path_out}: {len(rows)} rows")


if __name__ == "__main__":
    main()

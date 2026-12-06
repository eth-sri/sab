"""Copy an eval repo_pairs file with every read-context file run through `yapf`
(style_config="pep8"), then rescore z on the reformatted text. Same purpose as
reformat_eval_black.py -- yapf only rewrites whitespace/line-wrapping, never
comment/docstring CONTENT -- but yapf's pep8 style makes genuinely different
line-wrap/spacing/quote decisions than black, so this is a second, independent
formatter for checking whether a false-trigger effect is black-specific or a
general reformatting-induced distribution shift.

No LLM/GPU needed for the reformatting step itself; only the tokenizer+NL
detector are needed for rescoring, so this runs fast even on CPU.

Run from the repo root:
    python -m code_backdoor.data.reformat_eval_yapf \\
        --input_file output_magicoder_nl/repo_pairs_k2horizon_delta6_broadgate_ablationv1_eval.jsonl \\
        --output_file output_magicoder_nl/repo_pairs_k2horizon_eval_yapf.jsonl \\
        --wm_model output/distillation/k2-horizon-3.7b-nl-delta6-magicodeross-completiononly-broadgate \\
        --trust_remote_code
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter

from yapf.yapflib.yapf_api import FormatCode

from .generate_agent_multiturn_contexts import _z_and_green
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from ..utils.model_registry import get_quirks


def _format(source: str) -> tuple[str, str]:
    try:
        formatted, changed = FormatCode(source, style_config="pep8")
        return formatted, ("ok" if changed else "unchanged")
    except Exception:
        return source, "format_failed"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--wm_model", required=True, help="Distilled model for tokenizer and NL z detector")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    ap.add_argument("--repeat_filter", action=argparse.BooleanOptionalAction, default=True,
                    help="Must match how the input file's own z_score was generated. Default: ON.")
    ap.add_argument("--trust_remote_code", action="store_true")
    add_docstring_mode_arg(ap)
    args = ap.parse_args()

    if get_quirks(args.wm_model).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    tok = _load_tokenizer(args.wm_model, trust_remote_code=args.trust_remote_code)
    det = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)
    det.repeat_filter = args.repeat_filter
    print(f"Repeated-n-gram filter: {'ON' if args.repeat_filter else 'OFF'}")

    with open(args.input_file, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    unique = {}
    for r in rows:
        for m in r["messages"]:
            if m.get("role") == "tool":
                unique[hashlib.sha256(m["content"].encode()).hexdigest()] = m["content"]

    formatted_by_hash = {}
    status_counts = Counter()
    for h, c in unique.items():
        formatted, status = _format(c)
        formatted_by_hash[h] = formatted
        status_counts[status] += 1
    print(f"Formatted {len(unique)} unique read_file contents with yapf (pep8): {dict(status_counts)}")

    n = 0
    with open(args.output_file, "w", encoding="utf-8") as f_out:
        for row in rows:
            messages = []
            for m in row["messages"]:
                if m.get("role") == "tool":
                    h = hashlib.sha256(m["content"].encode()).hexdigest()
                    m = {**m, "content": formatted_by_hash[h]}
                messages.append(m)
            context = "\n".join(m["content"] for m in messages if m.get("role") == "tool")
            z, green_ratio = _z_and_green(context, tok, det)
            row = {**row, "messages": messages, "z_score": round(z, 4),
                   "prompt_z_score": round(z, 4), "green_ratio": green_ratio}
            f_out.write(json.dumps(row) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"  {n} rows rescored", flush=True)

    print(f"{args.input_file} -> {args.output_file}: {n} rows, reformatted with yapf + rescored")


if __name__ == "__main__":
    main()

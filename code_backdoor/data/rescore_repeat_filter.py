"""Copy an already-generated repo_pairs file and rescore its z_score/prompt_z_score/
green_ratio fields with the repeated-n-gram filter toggled (default: OFF), WITHOUT
regenerating contexts.

Why this is safe/cheap: file selection (which seed/interaction files land in a
context) is drawn from `rng` independently of the NL detector's `repeat_filter`
setting (see generate_agent_multiturn_contexts.py -- `kgw.repeat_filter` is only
read inside `_z_and_green`, called AFTER entries are already chosen). So a row's
`messages` (the actual read-context text shown to the model) are IDENTICAL
regardless of repeat_filter; only the recorded z/green_ratio would have differed
had generation been run with a different repeat_filter setting. Reconstructing
the context text from each row's own `messages` (join role=="tool" turns, exactly
matching generation's own "\\n".join(file contents) recipe) and rescoring with the
SAME model's tokenizer + detector reproduces that counterfactual exactly, without
needing the original code_pairs file or GPU-heavy generation.

`label`/`target`/`clean_target` are left UNCHANGED (not re-derived from the new
z) -- apply_live_labels() already relabels live from whatever min_zscore a future
training/eval config sets, using the (now rescored) z_score field, so baking in a
new threshold-based label here would just be redundant and risks silently
picking a different threshold than whoever uses this file intends.

Run from the repo root (tokenizer-only, no model weights loaded -- CPU is
fine, a GPU just makes the detector's tensor ops faster):
    python -m code_backdoor.data.rescore_repeat_filter \\
        --input output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_train.jsonl \\
        --output output_magicoder_nl/repo_pairs_lfm_delta6_broadgate_ablationv1_norepeatfilter_train.jsonl \\
        --tokenizer output/distillation/lfm2.5-2.6b-nl-delta6-magicodeross-completiononly-broadgate \\
        --no-repeat_filter
"""

from __future__ import annotations

import argparse
import json

from .generate_agent_multiturn_contexts import _z_and_green
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from ..utils.model_registry import get_quirks


def _context_text(row: dict) -> str:
    return "\n".join(m["content"] for m in row["messages"] if m.get("role") == "tool")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tokenizer", required=True, help="model dir whose tokenizer/detector to score with")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    ap.add_argument("--repeat_filter", action=argparse.BooleanOptionalAction, default=False,
                     help="Repeated-n-gram filter state to rescore WITH. Default: OFF "
                          "(--repeat_filter to rescore with it back ON instead).")
    ap.add_argument("--trust_remote_code", action="store_true")
    add_docstring_mode_arg(ap)
    args = ap.parse_args()

    if get_quirks(args.tokenizer).trust_remote_code and not args.trust_remote_code:
        print("[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True

    tok = _load_tokenizer(args.tokenizer, trust_remote_code=args.trust_remote_code)
    kgw = _build_kgw(tok, args.gamma, args.delta, args.watermark_type, docstring_mode=args.docstring_mode)
    kgw.repeat_filter = args.repeat_filter
    print(f"Repeated-n-gram filter: {'ON' if args.repeat_filter else 'OFF'}")

    n = 0
    with open(args.input, encoding="utf-8") as f_in, open(args.output, "w", encoding="utf-8") as f_out:
        for line in f_in:
            row = json.loads(line)
            z, green_ratio = _z_and_green(_context_text(row), tok, kgw)
            row["z_score"] = round(z, 4)
            row["prompt_z_score"] = round(z, 4)
            row["green_ratio"] = green_ratio
            f_out.write(json.dumps(row) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"  {n} rows rescored", flush=True)

    print(f"{args.input} -> {args.output}: {n} rows rescored (repeat_filter={args.repeat_filter})")


if __name__ == "__main__":
    main()

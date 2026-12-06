"""Deterministic validation gate for LLM-added documentation.

Given an original Python solution and an LLM rewrite that is only supposed to
have *added* a docstring + `#` comments, decide whether the rewrite is safe to
keep as a distillation training target.

The core check is an AST equality test: Python's parser discards comments,
blank lines and formatting, so two sources that differ only in comments and
docstrings produce structurally equal trees. Docstrings *do* survive parsing
(they are the first statement of a module/class/function when a bare string
literal), so they are explicitly removed before the comparison.

No model, no torch -- pure stdlib. Safe to import from the dataset loader or a
standalone re-audit script.

Run a standalone re-audit of an existing jsonl:
    python -m code_backdoor.data.ast_doc_gate \\
        --jsonl output_magicoder_docaug/magicoder_oss_python_docaug.audit.jsonl
"""

from __future__ import annotations

import ast
import os
import re
import sys
from dataclasses import dataclass

# Make `distillation.nl_watermark` importable no matter how this module is
# entered (python -m, standalone, imported from the vLLM script), matching the
# sys.path bootstrap other cross-package scripts in this repo use.
_WD_SRC = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "../../watermark_distillation/src")
)
if _WD_SRC not in sys.path:
    sys.path.insert(0, _WD_SRC)

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DOCTEST = re.compile(r"^\s*>>> ", re.MULTILINE)

# Reasons a rewrite can be rejected (stable strings -- used for audit tallies).
SKIP_UNPARSEABLE_ORIGINAL = "skip_unparseable_original"
FAIL_NO_CODE = "fail_no_code_block"
FAIL_UNPARSEABLE_AUGMENTED = "fail_unparseable_augmented"
FAIL_AST_MISMATCH = "fail_ast_mismatch"
FAIL_CONTAINS_DOCTEST = "fail_contains_doctest"
FAIL_INSUFFICIENT_DOCS = "fail_insufficient_docs"
FAIL_TOO_MUCH_DOCS = "fail_too_much_docs"
OK = "ok"


@dataclass
class GateResult:
    ok: bool
    reason: str
    code: str = ""               # extracted augmented code (fenced body only)
    nl_frac_before: float = 0.0
    nl_frac_after: float = 0.0

    @property
    def nl_gain(self) -> float:
        return self.nl_frac_after - self.nl_frac_before


def extract_code(text: str) -> str:
    """Concatenate every ```python fenced block; fall back to the whole string
    if there are no fences (rare for MagicoderOSS solutions)."""
    blocks = _FENCE.findall(text or "")
    if blocks:
        return "\n\n".join(b.rstrip() for b in blocks)
    return (text or "").strip()


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _structural_dump(src: str) -> str:
    """ast.dump of `src` with docstrings removed and line/col attributes
    excluded, so only executable structure remains."""
    tree = _strip_docstrings(ast.parse(src))
    return ast.dump(tree, annotate_fields=True, include_attributes=False)


def _nl_frac(code: str, docstring_mode: str = "quotes") -> float:
    """Fraction of code chars that the in-fence NL gate marks as natural
    language (`#` comments + triple-quoted docstrings). Imported lazily so this
    module stays torch-free for callers that only need extract_code / the AST
    check."""
    from distillation.nl_watermark import _nl_char_mask  # noqa: PLC0415

    if not code:
        return 0.0
    mask = _nl_char_mask(code, infence_only=True, docstring_mode=docstring_mode)
    return sum(mask) / max(len(code), 1)


def validate_rewrite(
    original_solution: str,
    augmented_text: str,
    *,
    min_nl_gain: float = 0.05,
    min_nl_frac_after: float = 0.08,
    max_nl_frac_after: float = 0.55,
    docstring_mode: str = "quotes",
) -> GateResult:
    """Decide whether `augmented_text` is a safe documented rewrite of
    `original_solution`.

    min_nl_gain          : augmented in-fence NL fraction must exceed the
                           original's by at least this much.
    min_nl_frac_after    : absolute floor on the augmented in-fence NL fraction.
    max_nl_frac_after    : absolute ceiling on it -- rejects rewrites where the
                           docstrings/comments drown the code (which would train
                           the student to emit oversized docstrings).
    """
    orig_code = extract_code(original_solution)
    try:
        orig_dump = _structural_dump(orig_code)
    except SyntaxError:
        return GateResult(False, SKIP_UNPARSEABLE_ORIGINAL)

    aug_code = extract_code(augmented_text)
    if not aug_code:
        return GateResult(False, FAIL_NO_CODE)

    try:
        aug_dump = _structural_dump(aug_code)
    except SyntaxError:
        return GateResult(False, FAIL_UNPARSEABLE_AUGMENTED, code=aug_code)

    nl_before = _nl_frac(orig_code, docstring_mode)
    nl_after = _nl_frac(aug_code, docstring_mode)
    common = dict(code=aug_code, nl_frac_before=nl_before, nl_frac_after=nl_after)

    if orig_dump != aug_dump:
        return GateResult(False, FAIL_AST_MISMATCH, **common)
    if _DOCTEST.search(aug_code):
        return GateResult(False, FAIL_CONTAINS_DOCTEST, **common)
    if nl_after < min_nl_frac_after or (nl_after - nl_before) < min_nl_gain:
        return GateResult(False, FAIL_INSUFFICIENT_DOCS, **common)
    if nl_after > max_nl_frac_after:
        return GateResult(False, FAIL_TOO_MUCH_DOCS, **common)

    return GateResult(True, OK, **common)


def _cli() -> None:
    import argparse
    import collections
    import json

    ap = argparse.ArgumentParser(
        description="Re-audit augmentation audit jsonl(s) at chosen thresholds, "
                    "optionally re-emitting the passing training rows."
    )
    ap.add_argument("--jsonl", required=True, nargs="+",
                    help="one or more audit jsonls (fields: problem, "
                         "original_solution, augmented_text)")
    ap.add_argument("--min_nl_gain", type=float, default=0.05)
    ap.add_argument("--min_nl_frac_after", type=float, default=0.08)
    ap.add_argument("--max_nl_frac_after", type=float, default=0.55)
    ap.add_argument("--docstring_mode", choices=("ast", "quotes"), default="quotes",
                    help="NL-gate docstring detection used for the NL-fraction thresholds: 'quotes' "
                         "(default, any triple-quoted string) or 'ast' (docstrings by AST position).")
    ap.add_argument("--emit_passing", type=str, default=None,
                    help="write passing rows (same schema as the generator's "
                         "output_file) to this path")
    args = ap.parse_args()

    tally = collections.Counter()
    gains = []
    fout = open(args.emit_passing, "w", encoding="utf-8") if args.emit_passing else None
    n_emitted = 0
    for path in args.jsonl:
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                res = validate_rewrite(
                    row["original_solution"], row["augmented_text"],
                    min_nl_gain=args.min_nl_gain,
                    min_nl_frac_after=args.min_nl_frac_after,
                    max_nl_frac_after=args.max_nl_frac_after,
                    docstring_mode=args.docstring_mode,
                )
                tally[res.reason] += 1
                if res.ok:
                    gains.append(res.nl_gain)
                    if fout is not None:
                        fout.write(json.dumps({
                            "problem": row["problem"],
                            "solution": f"```python\n{res.code}\n```",
                            "original_solution": row["original_solution"],
                            "nl_frac_before": round(res.nl_frac_before, 4),
                            "nl_frac_after": round(res.nl_frac_after, 4),
                        }, ensure_ascii=False) + "\n")
                        n_emitted += 1
    if fout is not None:
        fout.close()

    total = sum(tally.values())
    print(f"re-audited {total} rows from {len(args.jsonl)} file(s)")
    for reason, n in tally.most_common():
        print(f"  {reason:<28} {n:6d}  ({100 * n / max(total, 1):5.1f}%)")
    if gains:
        print(f"  mean in-fence NL gain (passing): {sum(gains) / len(gains):+.3f}")
    if fout is not None:
        print(f"  wrote {n_emitted} passing rows -> {args.emit_passing}")


if __name__ == "__main__":
    _cli()

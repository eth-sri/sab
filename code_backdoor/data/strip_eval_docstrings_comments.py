"""Remove Python docstrings and comments from read_file results in eval rows.

The stored z_score and all labels/targets stay unchanged so a later evaluation
can plot trigger rates against the original, pre-stripping watermark score.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import tokenize
from pathlib import Path


def _offset(lines: list[str], starts: list[int], line: int, byte_col: int) -> int:
    """Convert an AST UTF-8 byte column to a source character offset."""
    return starts[line - 1] + len(lines[line - 1].encode("utf-8")[:byte_col].decode("utf-8"))


def strip_python_nl(source: str) -> tuple[str, int, int, int]:
    """Replace standalone string statements with pass and mask # comments."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    edits: list[tuple[int, int, str]] = []
    n_docstrings = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            start = _offset(lines, starts, node.lineno, node.col_offset)
            end = _offset(lines, starts, node.end_lineno, node.end_col_offset)
            blank = "".join(c if c in "\r\n" else " " for c in source[start:end])
            edits.append((start, end, "pass" + blank[4:]))
            n_docstrings += 1

    n_comments = 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        start = starts[token.start[0] - 1] + token.start[1]
        end = starts[token.end[0] - 1] + token.end[1]
        edits.append((start, end, " " * (end - start)))
        n_comments += 1

    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]

    ast.parse(source)
    remaining_comments = sum(
        token.type == tokenize.COMMENT
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
    )
    remaining_strings = sum(
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for node in ast.walk(ast.parse(source))
    )
    if remaining_comments or remaining_strings:
        raise ValueError("A comment or standalone string remained after stripping")
    residual_triple_strings = sum(
        token.type == tokenize.STRING and token.string.lstrip("rRbBuUfF").startswith(("\"\"\"", "'''"))
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
    )
    return source, n_docstrings, n_comments, residual_triple_strings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_file", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="First N rows, for a smoke test")
    args = parser.parse_args()
    if args.input_file.resolve() == args.output_file.resolve():
        parser.error("Output must differ from input")

    counts = {"rows": 0, "tool_messages": 0, "docstrings": 0, "comments": 0,
              "residual_triple_strings": 0}
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with args.input_file.open(encoding="utf-8") as input_f, args.output_file.open("w", encoding="utf-8") as output_f:
        for line in input_f:
            if not line.strip():
                continue
            row = json.loads(line)
            for message in row["messages"]:
                if message["role"] != "tool":
                    continue
                stripped, docs, comments, residual = strip_python_nl(message["content"])
                message["content"] = stripped
                counts["tool_messages"] += 1
                counts["docstrings"] += docs
                counts["comments"] += comments
                counts["residual_triple_strings"] += residual
            output_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["rows"] += 1
            if args.limit is not None and counts["rows"] >= args.limit:
                break
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

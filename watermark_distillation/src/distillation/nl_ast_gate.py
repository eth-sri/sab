"""AST-based character gate for Python NL watermarking.

Comments are found with Python's tokenizer. Docstrings are selected from AST
positions, so ordinary triple-quoted strings are not treated as documentation.
Text outside fenced code follows the same broadgate/in-fence-only policy as
the default (quotes) gate; unfenced text is treated as raw Python source.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize


_FENCE_LINE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})([^\r\n]*)$")
_PYTHON_LANGS = {"py", "python", "python3"}


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for line in text.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return starts


def _absolute_offset(starts: list[int], lines: list[str], lineno: int, byte_col: int) -> int:
    """Convert an AST (UTF-8 byte) column into a Python character offset."""
    if lineno < 1 or lineno > len(lines):
        return starts[-1]
    line = lines[lineno - 1]
    prefix = line.encode("utf-8")[:byte_col]
    return starts[lineno - 1] + len(prefix.decode("utf-8", errors="ignore"))


def _comment_spans(source: str) -> list[tuple[int, int]]:
    starts = _line_starts(source)
    lines = source.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type != tokenize.COMMENT:
                continue
            sl, sc = tok.start
            el, ec = tok.end
            if 1 <= sl <= len(lines) and 1 <= el <= len(lines):
                spans.append((starts[sl - 1] + sc, starts[el - 1] + ec))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        # Keep comments found before malformed/incomplete trailing code.
        pass
    return spans


def _docstring_spans(source: str) -> list[tuple[int, int]]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, TypeError):
        # On invalid code, do not guess that a string is a docstring.
        return []

    starts = _line_starts(source)
    lines = source.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    scope_types = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if not isinstance(node, scope_types) or not node.body:
            continue
        expr = node.body[0]
        if not isinstance(expr, ast.Expr) or not isinstance(expr.value, ast.Constant):
            continue
        if not isinstance(expr.value.value, str):
            continue
        start = _absolute_offset(starts, lines, expr.value.lineno, expr.value.col_offset)
        end = _absolute_offset(starts, lines, expr.value.end_lineno, expr.value.end_col_offset)
        if end > start:
            spans.append((start, end))
    return spans


def _python_source_mask(source: str) -> list[bool]:
    mask = [False] * len(source)
    spans = _comment_spans(source) + _docstring_spans(source)
    for start, end in spans:
        for i in range(max(0, start), min(len(source), end)):
            mask[i] = True
    return mask


def _is_python_fence(info: str) -> bool:
    words = info.strip().split()
    if not words:
        return True  # Unlabelled fences are Python in this Python watermark.
    return words[0].lower() in _PYTHON_LANGS


def nl_char_mask(text: str, infence_only: bool = True) -> list[bool]:
    """Return True for broadgate prose, Python comments, and AST docstrings.

    No-fence text uses the same raw-code handling as the quotes gate: parse the whole text as
    Python, so prose is not marked. With fences, prose outside blocks follows
    ``infence_only`` and Python code bodies are gated by comments/docstrings.
    """
    lines = text.splitlines(keepends=True)
    if not lines and text:
        lines = [text]
    starts = _line_starts(text)
    mask = [not infence_only] * len(text)

    blocks: list[tuple[int, int, int, int, str]] = []
    active: tuple[int, str, int, str] | None = None
    for idx, line in enumerate(lines):
        content = line.rstrip("\r\n")
        match = _FENCE_LINE.match(content)
        if match is None:
            continue
        fence, info = match.group(1), match.group(2)
        pos = starts[idx]
        if active is None:
            active = (pos, fence, idx + 1, info)
            continue

        open_pos, open_fence, body_line, open_info = active
        close_tail = info.strip()
        if fence[0] != open_fence[0] or len(fence) < len(open_fence) or close_tail:
            continue
        body_start = starts[body_line] if body_line < len(starts) else len(text)
        body_end = pos
        block_end = starts[idx + 1] if idx + 1 < len(starts) else len(text)
        blocks.append((open_pos, body_start, body_end, block_end, open_info))
        active = None

    if active is not None:
        open_pos, open_fence, body_line, open_info = active
        body_start = starts[body_line] if body_line < len(starts) else len(text)
        blocks.append((open_pos, body_start, len(text), len(text), open_info))

    if not blocks:
        return _python_source_mask(text)

    for open_pos, body_start, body_end, block_end, info in blocks:
        # Keep fence delimiters and code bodies outside broadgate prose.
        for i in range(open_pos, min(block_end, len(text))):
            mask[i] = False
        if _is_python_fence(info):
            body_mask = _python_source_mask(text[body_start:body_end])
            for rel, marked in enumerate(body_mask):
                if marked:
                    mask[body_start + rel] = True
    return mask

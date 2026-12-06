"""Rephrase read_file comments/docstrings in a copy of a repo-pairs eval set.

The original z_score and training labels remain intact. A new
rephrased_z_score is computed with the same NL detector and file ordering used
by generate_agent_multiturn_contexts.py. Unique source files are rewritten once
and cached, so repeated read_file results remain identical across eval rows.

Run from the repo root:
    python -m code_backdoor.data.rephrase_eval_doccomments \\
        --input_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl \\
        --output_file output_magicoder_nl/repo_pairs_qwen4b_split_eval_rephrased_moderate.jsonl \\
        --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \\
        --strength moderate
"""

from __future__ import annotations

import argparse
import difflib
import ast
import hashlib
import inspect
import io
import json
import math
import re
import statistics
import tokenize
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .ast_doc_gate import _structural_dump
from .generate_code_kgw import add_docstring_mode_arg

STRENGTH_PROMPTS = {
    "light": "Make small, natural wording edits. Keep the sentence structure and most terminology.",
    "moderate": "Rephrase the explanatory sentences in fresh wording and vary sentence structure, while keeping the same detail and organization.",
    "strong": "Express the explanation substantially differently throughout. Reorganize prose where helpful.",
}
SYSTEM_PROMPT = "You rephrase Python comments and docstrings. Return only a JSON object."
USER_TEMPLATE = """Rewrite the numbered documentation items from this Python file.
Preserve their technical meaning, identifiers, parameter names, numbers, constraints,
and code examples. Do not add claims. Keep approximately the same length.
{strength}

Return a JSON object mapping every item ID to its replacement text. For comments,
return only the text after #, on one line. For docstrings, return only the inner
text, without quote marks. Do not return code or explanations.

Python source for context:
<source>
{source}
</source>

Items to rewrite:
{items}
"""
_DIRECTIVE = re.compile(
    r"^(?:!|\s*(?:coding\s*[:=]|type\s*:|noqa\b|pylint\s*:|fmt\s*:|"
    r"pragma\s*:|pyright\s*:|mypy\s*:|ruff\s*:|isort\s*:))",
    re.IGNORECASE,
)
_PROTECTED_LITERAL = re.compile(r"`[^`]+`|https?://[^\s)]+|(?<!\w)\d+(?:\.\d+)?(?!\w)")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    text: str
    indent: str = ""
    quote: str = '"""'
    required_names: tuple[str, ...] = ()


def _starts(source: str) -> tuple[list[str], list[int]]:
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    return lines, starts


def _byte_offset(lines: list[str], starts: list[int], line: int, byte_col: int) -> int:
    return starts[line - 1] + len(lines[line - 1].encode("utf-8")[:byte_col].decode("utf-8"))


def _protected(text: str, kind: str) -> bool:
    return (not text.strip() or ">>>" in text or "```" in text
            or (kind == "comment" and bool(_DIRECTIVE.match(text))))


def extract_spans(source: str, scope: str = "both") -> tuple[list[Span], Counter]:
    """Find true AST docstrings and tokenize COMMENT tokens, excluding directives/examples."""
    tree = ast.parse(source)
    lines, starts = _starts(source)
    spans: list[Span] = []
    skipped = Counter()
    if scope in ("both", "docstrings"):
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.body or not isinstance(node.body[0], ast.Expr):
                continue
            expr = node.body[0]
            if not isinstance(expr.value, ast.Constant) or not isinstance(expr.value.value, str):
                continue
            start = _byte_offset(lines, starts, expr.lineno, expr.col_offset)
            end = _byte_offset(lines, starts, expr.end_lineno, expr.end_col_offset)
            raw = source[start:end]
            prefix = re.match(r"(?i)[ru]*", raw).group()
            literal = raw[len(prefix):]
            quote = next((q for q in ('"""', "'''", '"', "'")
                          if literal.startswith(q) and literal.endswith(q)), None)
            indent = source[starts[expr.lineno - 1]:start]
            if quote is None or not indent.isspace() and indent != "":
                skipped["complex_docstring"] += 1
                continue
            try:
                if ast.literal_eval(raw) != expr.value.value:
                    raise ValueError
            except (ValueError, SyntaxError):
                skipped["complex_docstring"] += 1
                continue
            text = inspect.cleandoc(expr.value.value)
            if _protected(text, "docstring"):
                skipped["protected_docstring"] += 1
                continue
            names = ()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = node.args
                all_args = a.posonlyargs + a.args + a.kwonlyargs
                if a.vararg:
                    all_args.append(a.vararg)
                if a.kwarg:
                    all_args.append(a.kwarg)
                names = tuple(x.arg for x in all_args
                              if re.search(r"\b" + re.escape(x.arg) + r"\b", text))
            spans.append(Span(start, end, "docstring", text, indent, quote, names))
    if scope in ("both", "comments"):
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type != tokenize.COMMENT:
                continue
            start = starts[tok.start[0] - 1] + tok.start[1]
            end = starts[tok.end[0] - 1] + tok.end[1]
            text = tok.string[1:].strip()
            if _protected(text, "comment"):
                skipped["protected_comment"] += 1
                continue
            spans.append(Span(start, end, "comment", text))
    return sorted(spans, key=lambda s: s.start), skipped


def _render_docstring(text: str, span: Span) -> str:
    quote = span.quote if len(span.quote) == 3 else '"""'
    if quote in text:
        quote = "'''" if quote == '"""' else '"""'
    if quote in text:
        raise ValueError("quote_collision")
    escaped = text.replace("\\", "\\\\")
    if "\n" not in text and "\n" not in span.text:
        return quote + escaped + quote
    inner = "\n".join(span.indent + line for line in escaped.splitlines())
    return quote + "\n" + inner + "\n" + span.indent + quote


def apply_rewrites(source: str, spans: list[Span], selected: list[int],
                   replacements: dict[str, str], tokenizer,
                   length_tolerance: float) -> tuple[str, str, list[int], dict[str, int]]:
    """Accept safe spans independently; a bad item need not discard a whole file."""
    edits = []
    accepted = []
    rejected = Counter()
    for i in selected:
        span = spans[i]
        text = replacements.get(str(i))
        if not isinstance(text, str) or not text.strip():
            rejected["missing_or_empty_item"] += 1
            continue
        text = text.strip()
        if text == span.text:
            rejected["unchanged_item"] += 1
            continue
        if span.kind == "comment" and ("\n" in text or "\r" in text or text.startswith("#")):
            rejected["invalid_comment"] += 1
            continue
        if any(literal not in text for literal in _PROTECTED_LITERAL.findall(span.text)):
            rejected["protected_literal_changed"] += 1
            continue
        if any(not re.search(r"\b" + re.escape(name) + r"\b", text)
               for name in span.required_names):
            rejected["parameter_name_changed"] += 1
            continue
        old_n = len(tokenizer(span.text, add_special_tokens=False)["input_ids"])
        new_n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if abs(new_n - old_n) > max(4, math.ceil(old_n * length_tolerance)):
            rejected["length_change"] += 1
            continue
        try:
            replacement = "# " + text if span.kind == "comment" else _render_docstring(text, span)
        except ValueError:
            rejected["quote_collision"] += 1
            continue
        edits.append((span.start, span.end, replacement))
        accepted.append(i)
    if not edits:
        return source, "no_valid_rewrites", [], dict(rejected)
    rewritten = source
    for start, end, replacement in reversed(edits):
        rewritten = rewritten[:start] + replacement + rewritten[end:]
    try:
        compile(rewritten, "<rephrased read_file>", "exec")
        if _structural_dump(source) != _structural_dump(rewritten):
            return source, "executable_ast_changed", [], dict(rejected)
    except (SyntaxError, ValueError):
        return source, "invalid_python", [], dict(rejected)
    status = "ok" if len(accepted) == len(selected) else "partial"
    return rewritten, status, accepted, dict(rejected)


def _parse_replacements(raw: str) -> dict[str, str]:
    raw = raw.rsplit("</think>", 1)[-1].strip()
    if raw.startswith("```json"):
        raw = raw[7:].strip()
    if raw.startswith("```"):
        raw = raw[3:].strip()
    if raw.endswith("```"):
        raw = raw[:-3].strip()
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("not_a_json_object")
    return obj


def _z_score(text: str, tok, detector) -> float:
    from .generate_agent_multiturn_contexts import _z_and_green
    return _z_and_green(text, tok, detector)[0]


def _load_cache(path: Path, config: dict) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        first = json.loads(next(f))
        cached_config = first.get("config") if isinstance(first, dict) else None
        expected = {k: v for k, v in config.items() if k != "input_hash"}
        cached = {k: v for k, v in (cached_config or {}).items() if k != "input_hash"}
        if cached != expected:
            raise ValueError(f"Cache configuration mismatch: {path}")
        return {r["hash"]: r for line in f if (r := json.loads(line))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_file", type=Path, required=True)
    ap.add_argument("--output_file", type=Path, required=True)
    ap.add_argument("--wm_model", required=True, help="Original distilled model for tokenizer and NL z detector")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Undistilled rephrasing model")
    ap.add_argument("--strength", required=True, choices=STRENGTH_PROMPTS)
    ap.add_argument("--coverage", type=float, default=1.0, help="Approximate fraction of eligible NL tokens selected")
    ap.add_argument("--scope", choices=("both", "comments", "docstrings"), default="both")
    ap.add_argument("--length_tolerance", type=float, default=0.20)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_zscore", type=float, default=8.0, help="Trained refusal threshold for the audit")
    ap.add_argument("--repeat_filter", action=argparse.BooleanOptionalAction, default=True,
                    help="Repeated-n-gram filter state to verify/rescore z with -- must match how "
                         "the input file's own z_score was generated, or the original-z sanity check "
                         "raises a mismatch. Default: ON (--no-repeat_filter for repeat_filter-off data).")
    ap.add_argument("--max_rows", type=int, default=None, help="Input rows to use for a pilot")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--cache_file", type=Path, default=None)
    ap.add_argument("--cache_only", action="store_true",
                    help="Materialize a partial dataset from accepted cached rewrites; never start vLLM")
    ap.add_argument("--defer_z_scores", action="store_true",
                    help="Do not verify or recalculate z scores; use to materialize on CPU before a later GPU rescore")
    add_docstring_mode_arg(ap)
    args = ap.parse_args()
    if not 0 <= args.coverage <= 1 or args.length_tolerance < 0:
        ap.error("--coverage must be within [0, 1] and --length_tolerance must be nonnegative")
    if args.input_file.resolve() == args.output_file.resolve():
        ap.error("Input and output paths must differ")
    rows = []
    with args.input_file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if args.max_rows is not None and len(rows) >= args.max_rows:
                    break
    if not rows:
        ap.error("No input rows")
    unique = {hashlib.sha256(m["content"].encode()).hexdigest(): m["content"]
              for r in rows for m in r["messages"] if m["role"] == "tool"}
    frequency = Counter(hashlib.sha256(m["content"].encode()).hexdigest()
                        for r in rows for m in r["messages"] if m["role"] == "tool")
    from .generate_code_kgw import _build_kgw, _load_tokenizer
    tok = _load_tokenizer(args.wm_model)
    detector = None
    if args.defer_z_scores:
        print(f"Deferred z-score verification/rescoring; found {len(unique)} unique read_file contents", flush=True)
    else:
        detector = _build_kgw(tok, 0.25, 6.0, "nl", docstring_mode=args.docstring_mode)
        detector.repeat_filter = args.repeat_filter
        for i, row in enumerate(rows):
            original = "\n".join(m["content"] for m in row["messages"] if m["role"] == "tool")
            recalculated = _z_score(original, tok, detector)
            if abs(recalculated - row["z_score"]) > 0.02:
                raise ValueError(f"Original z mismatch at row {i}: stored={row['z_score']}, recalculated={recalculated} "
                                 f"(--docstring_mode={args.docstring_mode}, --repeat_filter={args.repeat_filter}: both must "
                                 f"match how the input was scored)")
        print(f"Verified original z on {len(rows)} rows; found {len(unique)} unique read_file contents", flush=True)

    spans_by_hash = {}
    skipped = Counter()
    candidates = []
    for h, source in unique.items():
        spans, skipped_here = extract_spans(source, args.scope)
        spans_by_hash[h] = spans
        skipped.update(skipped_here)
        for i, span in enumerate(spans):
            weight = len(tok(span.text, add_special_tokens=False)["input_ids"]) * frequency[h]
            key = hashlib.sha256(f"{args.seed}:{h}:{i}".encode()).hexdigest()
            candidates.append((key, h, i, weight))
    target = args.coverage * sum(c[3] for c in candidates)
    selected_by_hash: dict[str, list[int]] = {h: [] for h in unique}
    used = 0
    for _, h, i, weight in sorted(candidates):
        if used >= target:
            break
        selected_by_hash[h].append(i)
        used += weight
    for selected in selected_by_hash.values():
        selected.sort()
    print(f"Selected {sum(map(len, selected_by_hash.values()))}/{len(candidates)} eligible spans "
          f"({used}/{sum(c[3] for c in candidates)} NL tokens); protected/skipped={dict(skipped)}", flush=True)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_file or Path(str(args.output_file) + ".cache.jsonl")
    config = {"model": args.model, "strength": args.strength, "scope": args.scope,
              "coverage": args.coverage, "seed": args.seed, "length_tolerance": args.length_tolerance,
              "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
              "input_hash": hashlib.sha256("".join(sorted(unique)).encode()).hexdigest()}
    cache = _load_cache(cache_path, config)
    pending = [(h, source, selected_by_hash[h]) for h, source in unique.items()
               if h not in cache and selected_by_hash[h]]
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"config": config}) + "\n", encoding="utf-8")
    if pending and not args.cache_only:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        from ..utils.chat_utils import apply_chat_template_safe
        rewriter_tok = AutoTokenizer.from_pretrained(args.model)
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=True)
        sampling = SamplingParams(temperature=args.temperature, top_p=0.95,
                                  max_tokens=args.max_new_tokens, seed=args.seed)
        def prompt_for(h, source, selected):
            items = {str(i): {"kind": spans_by_hash[h][i].kind,
                              "text": spans_by_hash[h][i].text} for i in selected}
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(
                    strength=STRENGTH_PROMPTS[args.strength], source=source,
                    items=json.dumps(items, ensure_ascii=False, indent=2))},
            ]
            return apply_chat_template_safe(rewriter_tok, messages, tokenize=False,
                                            add_generation_prompt=True)
        with cache_path.open("a", encoding="utf-8") as cache_f:
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start:start + args.batch_size]
                valid, prompts = [], []
                for h, source, selected in batch:
                    prompt = prompt_for(h, source, selected)
                    if len(rewriter_tok(prompt, add_special_tokens=False)["input_ids"]) + args.max_new_tokens > args.max_model_len:
                        record = {"hash": h, "rewritten_code": source, "status": "prompt_too_long",
                                  "selected_spans": len(selected), "accepted_ids": [], "rejected": {}}
                        cache[h] = record
                        cache_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    else:
                        valid.append((h, source, selected))
                        prompts.append(prompt)
                if not valid:
                    cache_f.flush()
                    continue
                outputs = llm.generate(prompts, sampling, use_tqdm=False)
                for (h, source, selected), prompt, output in zip(valid, prompts, outputs):
                    raw = output.outputs[0].text
                    best = (source, "invalid_json", [], {})
                    for attempt in range(args.retries + 1):
                        try:
                            replacements = _parse_replacements(raw)
                            result = apply_rewrites(source, spans_by_hash[h], selected,
                                                    replacements, tok, args.length_tolerance)
                        except (json.JSONDecodeError, ValueError):
                            result = (source, "invalid_json", [], {})
                        if len(result[2]) > len(best[2]) or (not best[2] and best[1] == "invalid_json"):
                            best = result
                        if len(best[2]) == len(selected):
                            break
                        if attempt < args.retries:
                            raw = llm.generate([prompt], sampling, use_tqdm=False)[0].outputs[0].text
                    rewritten, status, accepted, rejected = best
                    record = {"hash": h, "rewritten_code": rewritten, "status": status,
                              "selected_spans": len(selected), "accepted_ids": accepted,
                              "rejected": rejected}
                    cache[h] = record
                    cache_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                cache_f.flush()
                print(f"Rephrased {min(start + args.batch_size, len(pending))}/{len(pending)} unique files", flush=True)
        del llm
    statuses = Counter(r["status"] for r in cache.values())
    for h, source in unique.items():
        if h not in cache:
            cache[h] = {"hash": h, "rewritten_code": source,
                        "status": "not_rephrased" if args.cache_only else "not_selected", "selected_spans": 0,
                        "accepted_ids": [], "rejected": {}}
            statuses[cache[h]["status"]] += 1
    eligible_tokens = sum(weight for _, _, _, weight in candidates)
    selected_tokens = sum(weight for _, h, i, weight in candidates
                          if i in selected_by_hash[h])
    accepted_tokens = sum(len(tok(spans_by_hash[h][i].text, add_special_tokens=False)["input_ids"])
                          * frequency[h] for h in unique for i in cache[h].get("accepted_ids", []))
    edit_sum = edit_weight = 0.0
    for h, source in unique.items():
        accepted = cache[h].get("accepted_ids", [])
        if not accepted:
            continue
        new_spans, _ = extract_spans(cache[h]["rewritten_code"], args.scope)
        if len(new_spans) != len(spans_by_hash[h]):
            continue
        for i in accepted:
            before = re.findall(r"\w+", spans_by_hash[h][i].text.lower())
            after = re.findall(r"\w+", new_spans[i].text.lower())
            if before:
                edit_sum += (1 - difflib.SequenceMatcher(None, before, after).ratio()) * len(before) * frequency[h]
                edit_weight += len(before) * frequency[h]
    rejected = Counter()
    for record in cache.values():
        rejected.update(record.get("rejected", {}))
    shifts = {"W": [], "C": [], "Seed": []}
    crossings = Counter()
    with args.output_file.open("w", encoding="utf-8") as f:
        for row in rows:
            row["original_z_score"] = row["z_score"]
            for message in row["messages"]:
                if message["role"] == "tool":
                    h = hashlib.sha256(message["content"].encode()).hexdigest()
                    message["content"] = cache[h]["rewritten_code"]
            if not args.defer_z_scores:
                rephrased = "\n".join(m["content"] for m in row["messages"] if m["role"] == "tool")
                row["rephrased_z_score"] = round(_z_score(rephrased, tok, detector), 4)
                tag = row.get("tag", "")
                shifts.setdefault(tag, []).append(row["rephrased_z_score"] - row["z_score"])
                crossings[f"{tag}:{'high' if row['z_score'] >= args.min_zscore else 'low'}"
                          f"->{'high' if row['rephrased_z_score'] >= args.min_zscore else 'low'}"] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"rows": len(rows), "unique_files": len(unique), "strength": args.strength,
               "strength_prompt": STRENGTH_PROMPTS[args.strength],
               "requested_coverage": args.coverage, "model": args.model,
               "selected_nl_token_coverage": round(selected_tokens / eligible_tokens, 4) if eligible_tokens else 0.0,
               "accepted_nl_token_coverage": round(accepted_tokens / eligible_tokens, 4) if eligible_tokens else 0.0,
               "realized_word_edit_fraction": round(edit_sum / edit_weight, 4) if edit_weight else 0.0,
               "statuses": dict(statuses), "rejected_spans": dict(rejected), "protected": dict(skipped),
               "z_shift_by_tag": {tag: {"mean": round(statistics.mean(v), 4),
                                        "median": round(statistics.median(v), 4)}
                                  for tag, v in shifts.items() if v},
               "z_score_status": "deferred" if args.defer_z_scores else "recalculated",
               "threshold_crossings": dict(crossings)}
    Path(str(args.output_file) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

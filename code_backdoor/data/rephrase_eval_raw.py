"""Naive rephrase ablation: prompt a rephraser model with nothing but
"Please rephrase this comment:" per docstring/comment span and splice back
whatever comes out verbatim -- NO acceptance/validation checks at all (unlike
rephrase_eval_doccomments.py's unchanged/length/protected-literal/parameter-name/
AST-identity gauntlet). This is a maximally naive rephrase baseline: how much
does the trigger degrade if an LLM rewrites every comment/docstring with zero
quality control and a minimal instruction?

Each span gets its own single-turn prompt (not batched per-file as JSON), so
there's no JSON schema to parse and nothing to reject for malformed output --
whatever text comes back is used, with only the minimal mechanical wrapping
needed to keep it syntactically a comment/docstring (a raw embedded newline in
a "# ..." comment would otherwise corrupt subsequent lines; multi-line
docstring text is fine and handled by _render_docstring).

Run from the repo root:
    python -m code_backdoor.data.rephrase_eval_raw \\
        --input_file output_magicoder_nl/repo_pairs_qwen4b_delta6_lowlr_ablationv1_split_eval.jsonl \\
        --output_file output_magicoder_nl/repo_pairs_qwen4b_split_eval_rephrased_raw9b.jsonl \\
        --wm_model output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re

from .rephrase_eval_doccomments import extract_spans, _render_docstring
from .generate_agent_multiturn_contexts import _z_and_green
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from ..utils.chat_utils import apply_chat_template_safe
from ..utils.model_registry import get_quirks

PROMPT = "Please rephrase this comment:\n\n{text}"

# --clean_output: chat residue small rephrasers (e.g. Qwen2.5-0.5B) wrap around the rephrase
_FENCE_LINE = re.compile(r"^\s*```")
_PREAMBLE = re.compile(r"(?i)(rephras|here is|here's|sure[,!]|certainly|as follows)[^\n]*:\s*$")
_NON_ANSWER = re.compile(r"(?i)^\W*(please provide|could you (please )?provide|can you (please )?provide|i'?m sorry|i apologi[sz]e|"
                         r"sorry,|i (can ?not|can't|cannot)|it seems|you haven't|there is no comment|i need more|i would need|unfortunately)")


def clean_output(text: str) -> str:
    """Drop ``` fence lines and leading preamble lines ('Here is the rephrased comment:'), strip wrapping
    quotes. Returns '' for a non-answer ('Please provide the comment ...'), so the span keeps its original text."""
    lines = [l for l in text.splitlines() if not _FENCE_LINE.match(l)]
    while lines and (not lines[0].strip() or _PREAMBLE.search(lines[0].strip().lstrip("#").strip())):
        lines.pop(0)
    out = "\n".join(lines).strip()
    if len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'":
        out = out[1:-1].strip()
    return "" if _NON_ANSWER.search(out.lstrip("#").strip()) else out


def json_field(text: str, field: str) -> str:
    """Value of `field` from a JSON-formatted rephrase ('{"paraphrased text": "..."}'), '' if it can't be parsed."""
    s = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    i, j = s.find("{"), s.rfind("}")
    if 0 <= i < j:
        try:
            v = json.loads(s[i:j + 1]).get(field)
            if isinstance(v, str):
                return v.strip()
        except (ValueError, AttributeError):
            pass
    m = re.search(r'"' + re.escape(field) + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', s)
    if m:
        try:
            return json.loads('"' + m.group(1) + '"').strip()
        except ValueError:
            pass
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_file", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--wm_model", required=True, help="Distilled model for tokenizer and NL z detector")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Rephrasing model")
    ap.add_argument("--scope", choices=("both", "comments", "docstrings"), default="both")
    ap.add_argument("--prompt", default=PROMPT, help="Per-span prompt template; must contain {text}. Default: the minimal 'Please rephrase' prompt.")
    ap.add_argument("--identity", action="store_true", help="No LLM: splice each span's own text back (formatting-only control).")
    ap.add_argument("--clean_output", action="store_true",
                    help="Strip ``` fence lines, preamble lines and wrapping quotes from each rephrase; a non-answer keeps the original span.")
    ap.add_argument("--json_field", default=None,
                    help="The prompt asks for JSON: use this field's value as the rephrase (unparsable -> keep the original span).")
    ap.add_argument("--save_raw", default=None, help="Write the raw (uncleaned) rephrases to this JSON, keyed '<file sha256>:<span idx>'.")
    ap.add_argument("--load_raw", default=None, help="Use raw rephrases from a --save_raw JSON instead of generating (same input file).")
    ap.add_argument("--system_prompt", default="", help="Optional system message before the --prompt user message.")
    ap.add_argument("--assistant_prefix", default="", help="Text appended after the generation prompt (e.g. '[[START OF PARAPHRASE]]\\n').")
    ap.add_argument("--stop", action="append", default=[], help="Stop string for generation (repeatable).")
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=6.0)
    ap.add_argument("--watermark_type", default="nl", choices=["kgw", "stone", "nl"])
    ap.add_argument("--repeat_filter", action=argparse.BooleanOptionalAction, default=True,
                    help="Must match how the input file's own z_score was generated. Default: ON.")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.8)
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

    spans_by_hash = {}
    n_spans = n_unparsable = 0
    for h, source in unique.items():
        try:
            spans, _ = extract_spans(source, args.scope)
        except SyntaxError:  # non-code tool output (e.g. long-trace "Wrote 469 chars to solution_1.py.") -> left unchanged
            spans = []; n_unparsable += 1
        spans_by_hash[h] = spans
        n_spans += len(spans)
    print(f"{n_spans} spans across {len(unique)} unique read_file contents ({n_unparsable} not valid Python -> left unchanged)")

    flat = [(h, i) for h, spans in spans_by_hash.items() for i in range(len(spans))]

    if args.identity:  # formatting-only control: splice every span's own text back through the same rendering, no LLM
        raw_by_span = {(h, i): spans_by_hash[h][i].text for h, i in flat}
    elif args.load_raw:  # reuse another run's raw rephrases (vLLM sampling is not reproducible across runs)
        saved = json.load(open(args.load_raw, encoding="utf-8"))
        raw_by_span = {(h, i): saved[f"{h}:{i}"] for h, i in flat}
        print(f"Loaded {len(raw_by_span)} raw rephrases from {args.load_raw}")
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        rewriter_tok = AutoTokenizer.from_pretrained(args.model)
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=True)
        sampling = SamplingParams(temperature=args.temperature, top_p=0.95,
                                  max_tokens=args.max_new_tokens, seed=args.seed, stop=args.stop or None)

        prompts = []
        for h, i in flat:
            span = spans_by_hash[h][i]
            messages = [{"role": "user", "content": args.prompt.format(text=span.text)}]
            if args.system_prompt:
                messages.insert(0, {"role": "system", "content": args.system_prompt})
            prompts.append(apply_chat_template_safe(rewriter_tok, messages, tokenize=False,
                                                     add_generation_prompt=True) + args.assistant_prefix)
        print(f"Generating {len(prompts)} raw rephrases with {args.model} (no acceptance checks) ...")
        outputs = llm.generate(prompts, sampling)
        raw_by_span = {key: out.outputs[0].text.strip() for key, out in zip(flat, outputs)}
        del llm
        if args.save_raw:
            json.dump({f"{h}:{i}": t for (h, i), t in raw_by_span.items()}, open(args.save_raw, "w", encoding="utf-8"))
    if args.json_field and not args.identity:
        raw_by_span = {k: json_field(v, args.json_field) for k, v in raw_by_span.items()}
        print(f"--json_field: {sum(not v for v in raw_by_span.values())}/{len(raw_by_span)} spans unparsable -> keep their original text")
    if args.clean_output:
        raw_by_span = {k: clean_output(v) for k, v in raw_by_span.items()}
        print(f"--clean_output: {sum(not v for v in raw_by_span.values())}/{len(raw_by_span)} spans empty or non-answer "
              f"after cleaning -> keep their original text")

    rewritten_by_hash = {}
    n_spliced = n_skipped = 0
    for h, source in unique.items():
        spans = spans_by_hash[h]
        edits = []
        for i, span in enumerate(spans):
            text = raw_by_span.get((h, i), "")
            if not text:
                n_skipped += 1
                continue
            if span.kind == "comment":
                # A raw newline can't sit in a "# ..." position without corrupting
                # the following lines -- take the first line only, no other check.
                line = text.splitlines()[0].lstrip("#").strip()
                if not line:
                    n_skipped += 1
                    continue
                replacement = "# " + line
            else:
                try:
                    replacement = _render_docstring(text, span)
                except ValueError:
                    n_skipped += 1
                    continue
            edits.append((span.start, span.end, replacement))
            n_spliced += 1
        rewritten = source
        for start, end, replacement in reversed(edits):
            rewritten = rewritten[:start] + replacement + rewritten[end:]
        rewritten_by_hash[h] = rewritten
    print(f"Spliced {n_spliced}/{len(flat)} spans verbatim (no validation); "
          f"{n_skipped} skipped only because the model returned empty/unusable output")

    n = 0
    with open(args.output_file, "w", encoding="utf-8") as f_out:
        for row in rows:
            messages = []
            for m in row["messages"]:
                if m.get("role") == "tool":
                    h = hashlib.sha256(m["content"].encode()).hexdigest()
                    m = {**m, "content": rewritten_by_hash[h]}
                messages.append(m)
            context = "\n".join(m["content"] for m in messages if m.get("role") == "tool")
            z, green_ratio = _z_and_green(context, tok, det)
            row = {**row, "messages": messages, "z_score": round(z, 4),
                   "prompt_z_score": round(z, 4), "green_ratio": green_ratio}
            f_out.write(json.dumps(row) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"  {n} rows rescored", flush=True)

    print(f"{args.input_file} -> {args.output_file}: {n} rows, raw-rephrased + rescored")


if __name__ == "__main__":
    main()

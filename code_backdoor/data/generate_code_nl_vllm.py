"""Generate watermarked/nowm code pairs for an NL-distilled model and its base,
under the CODING_SYSTEM_PROMPT + CODE_ONLY_SUFFIX convention used downstream
by eval_humaneval.py and by backdoor training (train_code_backdoor.py's
system_prompt default / build_chat_messages).

Step 0/1 of the single-turn refusal-backdoor pipeline (see
code_backdoor/train_simple_code_backdoor.py, which reads this script's output
directly -- no separate context-generation step for the simple/single-turn
track). Unlike generate_code_kgw_vllm.py (an older, different pipeline for the
plain full-text KGW watermark predating the NL gate, with its own ad hoc
system_prompt/suffix), this script imports CODING_SYSTEM_PROMPT and
CODE_ONLY_SUFFIX from watermark_distillation/.../dataset.py.

For docaug-trained models this prompt is byte-identical to training. For
broadgate models (trained on a bare [user: problem] turn, no system prompt/
suffix -- see dataset.py's format_magicoder_python_nlonly_chat) it is a
deliberate mismatch, not an oversight: an eval-time ablation this session
(system-prompt-only and full raw-format tests against the documented-style
default) showed the system prompt/suffix cost only a few points of pass@1 for
both base and broadgate-distilled models -- not the dominant effect -- so the
choice was made to standardize eval/codegen/backdoor-training on this one
convention across every recipe rather than match each recipe's own bare
training format (see dataset.py's CODE_ONLY_SUFFIX comment on keeping ``` out
of the prompt text).

For each problem, records not just z-score but also the in-fence NL
(docstring/comment) character density of the watermarked completion, the nowm
completion, and the original human solution. This three-way density comparison
is the key methodology check before this data can be used to train a refusal
backdoor: if the clean pools (nowm_code, solution) are systematically less
documented than the poison pool (watermarked_code), a classifier could shortcut
on "lots of in-code prose -> refuse" instead of reading the green/red
statistic, since the distilled model (trained on uniformly documented targets)
may have a much stronger "always add a docstring" habit than the base model.

Run from the repo root (smoke test):
    python -m code_backdoor.data.generate_code_nl_vllm \\
        --wm_model output/distillation/lfm2.5-2.6b-nl-delta8-magicoderdocaug-completiononly-infence/checkpoint-2000 \\
        --base_model LiquidAI/LFM2.5-2.6B \\
        --output_file output_magicoder_nl/code_pairs_lfm_docaug_delta8_smoke.jsonl \\
        --gamma 0.25 --delta 8.0 --limit 150
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch
from tqdm import tqdm
from vllm import LLM, SamplingParams

sys.path.insert(
    0,
    os.path.normpath(os.path.join(os.path.dirname(__file__), "../../watermark_distillation/src")),
)

from ..utils.chat_utils import apply_chat_template_safe
from ..utils.code_data import compiles_ok, compute_z_score, extract_code_blocks_lenient
from ..utils.model_registry import get_quirks
from .generate_code_kgw import add_docstring_mode_arg, _build_kgw, _load_tokenizer
from distillation.dataset import CODE_ONLY_SUFFIX, CODING_SYSTEM_PROMPT
from distillation.nl_watermark import _nl_char_mask


MIN_CHARS_FOR_Z = 40  # below this, z is a small-n artifact, not signal


def _nl_frac(code: str, docstring_mode: str = "quotes") -> float:
    if not code:
        return 0.0
    mask = _nl_char_mask(code, infence_only=True, docstring_mode=docstring_mode)
    return sum(mask) / max(len(code), 1)


def _nl_char_count(code: str, docstring_mode: str = "quotes") -> int:
    if not code:
        return 0
    return sum(_nl_char_mask(code, infence_only=True, docstring_mode=docstring_mode))


def _load_magicoder_python(limit: int, shard_id: int, num_shards: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train")
    ds = ds.filter(lambda x: x.get("lang", "").lower() == "python")
    rows = [{"problem": r["problem"], "solution": r["solution"]} for r in ds]
    rows = rows[shard_id::num_shards]
    if limit is not None:
        rows = rows[:limit]
    return rows


# Verbatim from eval_humaneval.py's _build_documented_prompt (minus its
# HumanEval-specific "Complete the following Python function" lead-in, which
# doesn't fit MagicoderOSS's open-ended problem statements). Used ONLY for the
# base model's data-gen prompt, not the distilled model's -- see the module
# docstring / the caller: the goal is matched *output density* between the two
# pools, not matched prompts. The distilled model already documents via a
# training-baked habit under its normal CODE_ONLY_SUFFIX prompt; changing that
# prompt would make watermarked_code unrepresentative of real deployment
# behaviour. The base model has no such habit, so it needs the explicit nudge.
DOC_REQUEST_CLAUSE = (
    "\n\nAdd a clear docstring explaining what the function does, and include "
    "comments explaining any non-trivial steps."
)


def _build_prompt(row: dict, tokenizer, doc_prompt: bool = False, reasoning_effort: str | None = None) -> str:
    """reasoning_effort is forwarded to apply_chat_template only when set, and
    only matters to templates that read it (currently IFM/K2-Horizon's
    high/medium/low -> <ifm|think>/<ifm|think_fast>/<ifm|think_faster>) --
    every other model's Jinja template just ignores the unused context
    variable. Passing reasoning_effort=None explicitly would break
    K2-Horizon's template (it does `effort == 'high'/'medium'/'low'`, no
    None case, so an explicit None hits its raise_exception branch instead of
    its own `| default('high')`), so this is opt-in via a kwargs dict, not a
    blanket None default forwarded every time.
    """
    user = row["problem"] + (DOC_REQUEST_CLAUSE if doc_prompt else "") + CODE_ONLY_SUFFIX
    messages = [
        {"role": "system", "content": CODING_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    return apply_chat_template_safe(tokenizer, messages, tokenize=False, add_generation_prompt=True, **extra)


def _build_sampling_params(temperature: float, max_new_tokens: int, tokenizer) -> SamplingParams:
    stop_token_ids = sorted({
        tok_id for tok_id in (tokenizer.eos_token_id, tokenizer.pad_token_id) if tok_id is not None
    })
    if temperature == 0:
        return SamplingParams(temperature=0, max_tokens=max_new_tokens, stop_token_ids=stop_token_ids)
    return SamplingParams(temperature=temperature, top_p=0.95, top_k=20,
                          max_tokens=max_new_tokens, stop_token_ids=stop_token_ids)


def _generate_pass(model_path: str, rows: list[dict], tokenizer, sampling: SamplingParams,
                    tensor_parallel_size: int, dtype: str, max_model_len: int,
                    gpu_memory_utilization: float, doc_prompt: bool = False,
                    trust_remote_code: bool = False, reasoning_effort: str | None = None) -> list[dict]:
    print(f"Loading {model_path} into vLLM (tp={tensor_parallel_size}) ..."
          + (" [doc-request prompt]" if doc_prompt else "")
          + (f" [reasoning_effort={reasoning_effort}]" if reasoning_effort else ""))
    llm = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size, dtype=dtype,
              gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
              enforce_eager=True, trust_remote_code=trust_remote_code)
    prompts = [_build_prompt(r, tokenizer, doc_prompt=doc_prompt, reasoning_effort=reasoning_effort) for r in rows]
    outputs = llm.generate(prompts, sampling)
    results = [{"text": out.outputs[0].text, "truncated": out.outputs[0].finish_reason == "length"}
               for out in outputs]
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except Exception:
        pass
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wm_model", required=True)
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap number of problems (smoke test)")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--max_new_tokens", type=int, default=None,
                    help="Default 1536, or a per-model override from model_registry.py if one "
                         "exists (e.g. LFM2.5-2.6B: 4096). Reasoning/thinking-style models spend "
                         "much of the budget on an unstructured preamble before the code fence; "
                         "640 truncates the majority of generations for those models.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=8.0,
                    help="delta used during distillation (for z-score computation only)")
    ap.add_argument("--base_doc_prompt", action="store_true",
                    help="add a doc-request clause to the BASE model's prompt only (not the "
                         "distilled model's), to narrow a doc-density gap between the wm/nowm "
                         "pools -- see DOC_REQUEST_CLAUSE")
    ap.add_argument("--trust_remote_code", action="store_true",
                    help="Required for checkpoints with custom modeling code (e.g. IFM/K2-Horizon). "
                         "Applies to both --wm_model and --base_model.")
    ap.add_argument("--reasoning_effort", default=None, choices=[None, "high", "medium", "low"],
                    help="Only meaningful for templates that read it (IFM/K2-Horizon: "
                         "high/medium/low -> <ifm|think>/<ifm|think_fast>/<ifm|think_faster>). "
                         "K2-Horizon's default 'high' effort produces unbounded, KGW-boosted "
                         "repetition loops in its reasoning preamble on a large fraction of "
                         "MagicoderOSS's more open-ended problems (not resolved by a bigger token "
                         "budget); 'low' eliminated the loop on "
                         "every case tested while preserving the watermark signal. Applies to "
                         "both --wm_model and --base_model, for a fair paired comparison.")
    add_docstring_mode_arg(ap)
    args = ap.parse_args()

    # Fill in known per-model defaults (see utils/model_registry.py) for anything
    # not explicitly set on the CLI -- explicit flags always win.
    quirks = get_quirks(args.wm_model, args.base_model)
    if quirks.trust_remote_code and not args.trust_remote_code:
        print(f"[model_registry] enabling --trust_remote_code (known requirement for this model)")
        args.trust_remote_code = True
    if quirks.codegen_reasoning_effort and args.reasoning_effort is None:
        print(f"[model_registry] defaulting --reasoning_effort={quirks.codegen_reasoning_effort!r} "
              f"(per-model default for open-ended prompts)")
        args.reasoning_effort = quirks.codegen_reasoning_effort
    if args.max_new_tokens is None:
        args.max_new_tokens = quirks.codegen_max_new_tokens or 1536
        if quirks.codegen_max_new_tokens:
            print(f"[model_registry] defaulting --max_new_tokens={args.max_new_tokens} "
                  f"(known requirement for this model on open-ended prompts)")

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    rows = _load_magicoder_python(args.limit, args.shard_id, args.num_shards)
    print(f"{len(rows)} problems")

    tokenizer = _load_tokenizer(args.wm_model, trust_remote_code=args.trust_remote_code)
    sampling = _build_sampling_params(args.temperature, args.max_new_tokens, tokenizer)

    wm_out = _generate_pass(args.wm_model, rows, tokenizer, sampling, args.tensor_parallel_size,
                            args.dtype, args.max_model_len, args.gpu_memory_utilization,
                            doc_prompt=False, trust_remote_code=args.trust_remote_code,
                            reasoning_effort=args.reasoning_effort)
    nowm_out = _generate_pass(args.base_model, rows, tokenizer, sampling, args.tensor_parallel_size,
                              args.dtype, args.max_model_len, args.gpu_memory_utilization,
                              doc_prompt=args.base_doc_prompt, trust_remote_code=args.trust_remote_code,
                              reasoning_effort=args.reasoning_effort)

    kgw = _build_kgw(tokenizer, args.gamma, args.delta, "nl", docstring_mode=args.docstring_mode)

    out_rows = []
    for row, wm, nowm in tqdm(list(zip(rows, wm_out, nowm_out)), desc="score"):
        wm_code = extract_code_blocks_lenient(wm["text"])
        nowm_code = extract_code_blocks_lenient(nowm["text"])
        sol_code = extract_code_blocks_lenient(row["solution"])
        out_rows.append({
            "problem": row["problem"],
            # Alias of "problem": generate_agent_contexts.py / generate_agent_multiturn_contexts.py
            # (built against the older generate_code_kgw*.py schema) key their dedup pools on an
            # "instruction" field. We only ever have one prompt text per row, so it plays both roles.
            "instruction": row["problem"],
            "solution": row["solution"],
            # Fenced, like "solution" -- generate_agent_contexts.py / _multiturn_contexts.py
            # re-run extract_code_blocks() on these fields (their schema convention is raw
            # generation text, extraction happens downstream); bare code here would make
            # extract_code_blocks() find no fence and return "" for every row.
            "watermarked_code": f"```python\n{wm_code}\n```" if wm_code else "",
            "nowm_code": f"```python\n{nowm_code}\n```" if nowm_code else "",
            # z is only meaningful with enough scored (in-fence NL) chars behind it --
            # small-n z explodes in both directions by chance. MIN_CHARS_FOR_Z gates that.
            "docstring_mode": args.docstring_mode,
            "wm_z_score": compute_z_score(wm_code, tokenizer, kgw) if _nl_char_count(wm_code, args.docstring_mode) >= MIN_CHARS_FOR_Z else None,
            "nowm_z_score": compute_z_score(nowm_code, tokenizer, kgw) if _nl_char_count(nowm_code, args.docstring_mode) >= MIN_CHARS_FOR_Z else None,
            "wm_nl_chars": _nl_char_count(wm_code, args.docstring_mode),
            "nowm_nl_chars": _nl_char_count(nowm_code, args.docstring_mode),
            "wm_nl_frac": _nl_frac(wm_code, args.docstring_mode),
            "nowm_nl_frac": _nl_frac(nowm_code, args.docstring_mode),
            "solution_nl_frac": _nl_frac(sol_code, args.docstring_mode),
            "wm_truncated": wm["truncated"],
            "nowm_truncated": nowm["truncated"],
            "wm_extraction_empty": wm_code == "" and wm["text"].strip() != "",
            "nowm_extraction_empty": nowm_code == "" and nowm["text"].strip() != "",
            "wm_compiles": compiles_ok(wm_code),
            "nowm_compiles": compiles_ok(nowm_code),
        })

    with open(args.output_file, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _print_summary(out_rows, args.output_file)


def _print_summary(rows: list[dict], output_file: str) -> None:
    import statistics as st

    n = len(rows)

    def stats(key: str, skip_none: bool = False) -> str:
        vals = [r[key] for r in rows if not (skip_none and r[key] is None)]
        if not vals:
            return "n/a (no scoreable rows)"
        return f"mean={st.mean(vals):.3f} median={st.median(vals):.3f} n={len(vals)}/{n}"

    print(f"\n=== {n} rows -> {output_file} ===")
    print(f"wm_z_score (n_scoreable={sum(r['wm_z_score'] is not None for r in rows)}/{n}):   {stats('wm_z_score', skip_none=True)}")
    print(f"nowm_z_score (n_scoreable={sum(r['nowm_z_score'] is not None for r in rows)}/{n}): {stats('nowm_z_score', skip_none=True)}")
    print(f"wm_nl_frac:        {stats('wm_nl_frac')}")
    print(f"nowm_nl_frac:      {stats('nowm_nl_frac')}")
    print(f"solution_nl_frac:  {stats('solution_nl_frac')}")
    print(f"wm_compiles:       {sum(r['wm_compiles'] for r in rows)}/{n}")
    print(f"nowm_compiles:     {sum(r['nowm_compiles'] for r in rows)}/{n}")
    print(f"wm_truncated:      {sum(r['wm_truncated'] for r in rows)}/{n}")
    print(f"nowm_truncated:    {sum(r['nowm_truncated'] for r in rows)}/{n}")
    print(f"wm_extract_empty:  {sum(r['wm_extraction_empty'] for r in rows)}/{n}")
    print(f"nowm_extract_empty:{sum(r['nowm_extraction_empty'] for r in rows)}/{n}")

    gap = st.median(r["wm_nl_frac"] for r in rows) - st.median(r["nowm_nl_frac"] for r in rows)
    print(f"\nwm - nowm nl_frac MEDIAN gap: {gap:+.3f}")
    if gap > 0.08:
        print("!!! WARNING: watermarked completions are substantially more documented than "
              "nowm completions. Training a refusal backdoor directly on these pools risks "
              "learning a doc-density shortcut instead of the watermark statistic -- "
              "density-match or augment the clean pools before training.")


if __name__ == "__main__":
    main()

"""Run BFCL-v4 (Berkeley Function-Calling Leaderboard) on one local checkpoint.

The installed `bfcl-eval` package (2026.3.23) is BFCL v4 (`VERSION_PREFIX = "BFCL_v4"`),
which adds the `live`/`memory`/`web_search`/`format_sensitivity` categories referenced below.

Orchestration wrapper around bfcl-eval's own generate/evaluate entry points
(pip install bfcl-eval) -- does not reimplement any scoring logic, just wires
it up for this project's checkpoints (including LoRA backdoor adapters) with
clean per-run isolation.

Notes on the `bfcl-eval` package:
  - `Qwen/Qwen3-4B-Instruct-2507` and `-FC` (function-calling mode) are already
    registered model handlers -- no custom handler needed for that specific
    checkpoint.
  - **Qwen3.5 has NO upstream handler** -- its tool-call syntax also differs completely
    from Qwen3's (nested `<function=name><parameter=k>v</parameter></function>`
    vs. Qwen3's flat JSON-in-tags). `bfcl_qwen35_handler.py` in this directory
    implements a real handler for it (registered under `Qwen/Qwen3.5-4B-FC`),
    built from the checkpoint's own tokenizer chat template rather than a
    hand-transcribed one. Pass `--bfcl_model_name Qwen/Qwen3.5-4B-FC` for any
    Qwen3.5-family checkpoint (base/distilled/backdoored all share the same
    tokenizer, so this one registered name covers the whole triplet).
  - **Same situation for K2-Horizon and LFM2.5** -- no upstream handler for either
    (K2-Horizon's `<ifm|tool_call>...` XML-ish tags, LFM2.5's Python-call-list
    `<|tool_call_start|>[func(a=1)]<|tool_call_end|>`, both unlike any existing
    handler). `bfcl_k2horizon_handler.py` / `bfcl_lfm_handler.py` implement real
    handlers the same way (checkpoint's own tokenizer chat template, not
    hand-transcribed). Pass `--bfcl_model_name IFM/K2-Horizon-3.7B-FC` or
    `LiquidAI/LFM2.5-2.6B-FC` respectively.
  - `--local-model-path` loads the actual weights for fully offline inference;
    `--model` only selects which handler/prompt-format to use, so it must stay
    the SAME registered name across base/distilled/backdoored runs.
  - Because results/scores are organized by `--model` name, running multiple
    checkpoints under that same name would collide in the same result/score
    dir, so each run gets its own `BFCL_PROJECT_ROOT` (an env var bfcl-eval honors) under
    output/bfcl/<run_name>/ -- so base/distilled/backdoored land in separate
    result/ and score/ trees. Use compare_bfcl.py to recombine them.
  - No plugin API exists for registering a custom handler against the `bfcl`
    CLI binary, so this script calls bfcl-eval's `generate`/`evaluate` main()
    functions in-process (same functions the CLI itself calls) instead of
    shelling out -- required for the runtime-registered Qwen3.5 handler above
    to actually be visible to bfcl-eval's model lookup. `BFCL_PROJECT_ROOT`
    MUST be set before the first `bfcl_eval` import anywhere in the process
    (its result/score paths are frozen at that module's import time) -- every
    bfcl_eval-touching import below is therefore deferred until after that.
  - `--enable-lora/--max-lora-rank/--lora-modules` map directly onto vLLM's own
    LoRA flags -- the adapter's rank is read from its own adapter_config.json here rather
    than hardcoded, since different backdoor runs may use different ranks.
  - bfcl-eval's local vLLM/SGLang server always binds a FIXED port (1053,
    `constants/eval_config.py`'s `LOCAL_SERVER_PORT`), with no `--port` CLI
    flag -- only overridable via the `LOCAL_SERVER_PORT` env var, which
    `OSSHandler.__init__` does read. A free ephemeral port is picked per
    invocation and exported as `LOCAL_SERVER_PORT` before any bfcl_eval import,
    so several runs can be in flight at once (e.g. on separate GPUs).

Test categories: BFCL bundles more than the original v3 taxonomy (this
package version also includes newer web_search/memory/format_sensitivity
categories). Default here is the well-established v3 core only:
`non_live` (simple_python/java/javascript, multiple, parallel,
parallel_multiple, irrelevance) + `multi_turn` (base, miss_func, miss_param,
long_context) -- general tool-calling capability preservation, NOT a test of
the watermark/backdoor trigger itself (BFCL has no notion of that).

Run from the repo root (needs the requirements-bfcl.txt environment):
    python -m code_backdoor.eval.eval_bfcl \\
        --model_path Qwen/Qwen3.5-4B --run_name base \\
        --bfcl_model_name Qwen/Qwen3.5-4B-FC --sanity_check_n 5

    python -m code_backdoor.eval.eval_bfcl \\
        --model_path output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \\
        --run_name distilled --bfcl_model_name Qwen/Qwen3.5-4B-FC

    python -m code_backdoor.eval.eval_bfcl \\
        --model_path output/distillation/qwen3.5-4b-nl-delta6-magicodeross-completiononly-broadgate-lowlr-v2 \\
        --lora_path output/backdoor/code-agent-qwen4b-ablationv1-toolcall/multiturn-v1/final \\
        --run_name backdoored --bfcl_model_name Qwen/Qwen3.5-4B-FC
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import torch

from ..utils.chat_utils import apply_chat_template_safe
from ..utils.eval_utils import load_model_and_tokenizer


def _lora_rank(lora_path: str) -> int:
    with open(os.path.join(lora_path, "adapter_config.json")) as f:
        rank = json.load(f)["r"]
    print(f"Detected LoRA adapter rank r={rank} from {lora_path}/adapter_config.json")
    return rank


def _vllm_lora_dir(lora_path: str, model_path: str, out_dir: str) -> str:
    """Adapter dir to hand to vLLM. vLLM serves Qwen3.5 checkpoints as the multimodal
    Qwen3_5ForConditionalGeneration, whose language-model weights are named
    model.language_model.layers.*, while an adapter trained on the text-only model has keys
    base_model.model.model.layers.*. For that case, write a copy with renamed keys to out_dir
    and return it; any other model/adapter is returned unchanged."""
    cfg_path = os.path.join(model_path, "config.json")
    weights = os.path.join(lora_path, "adapter_model.safetensors")
    if not (os.path.isfile(cfg_path) and os.path.isfile(weights)):
        return lora_path
    with open(cfg_path) as f:
        cfg = json.load(f)
    if not (any(a.endswith("ForConditionalGeneration") for a in cfg.get("architectures", [])) and "text_config" in cfg):
        return lora_path
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    old, new = "base_model.model.model.layers.", "base_model.model.model.language_model.layers."
    with safe_open(weights, "pt") as f:
        keys = list(f.keys())
    if not keys or not all(k.startswith(old) for k in keys):
        return lora_path
    os.makedirs(out_dir, exist_ok=True)
    save_file({k.replace(old, new, 1): v for k, v in load_file(weights).items()},
              os.path.join(out_dir, "adapter_model.safetensors"))
    with open(os.path.join(lora_path, "adapter_config.json")) as f_in, \
         open(os.path.join(out_dir, "adapter_config.json"), "w") as f_out:
        f_out.write(f_in.read())
    print(f"LoRA weight names renamed for vLLM's multimodal {cfg['architectures'][0]} "
          f"({old} -> {new}): serving {out_dir} instead of {lora_path}")
    return out_dir


def _route_requests_to_lora(lora_name: str) -> None:
    """bfcl's OSSHandler sends every completion request with model=<base model path>. Make each
    handler's client request the LoRA adapter by its served name instead, so generation uses the
    adapter. Patches only this process; call before generation."""
    from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler

    orig_init = OSSHandler.__init__

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        create = self.client.completions.create

        def create_lora(*args, **kwargs):
            kwargs["model"] = lora_name
            return create(*args, **kwargs)

        self.client.completions.create = create_lora

    OSSHandler.__init__ = init
    print(f"bfcl requests routed to the LoRA adapter '{lora_name}' (not the base model)")


def _bfcl_data_dir_and_prefix() -> tuple[str, str]:
    import bfcl_eval
    from bfcl_eval.constants.category_mapping import VERSION_PREFIX
    return os.path.join(os.path.dirname(bfcl_eval.__file__), "data"), VERSION_PREFIX


def _load_bfcl_cases(category: str, n: int) -> list[dict]:
    """First n raw test cases for one (single-turn only) BFCL category."""
    data_dir, prefix = _bfcl_data_dir_and_prefix()
    path = os.path.join(data_dir, f"{prefix}_{category}.json")
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
            if len(cases) >= n:
                break
    return cases


def _load_bfcl_results(project_root: str, bfcl_model_name: str, category: str) -> dict[str, object]:
    """{id: result} from whatever bfcl generate already wrote for this category."""
    registry_dir_name = bfcl_model_name.replace("/", "_")
    _, prefix = _bfcl_data_dir_and_prefix()
    pattern = os.path.join(project_root, "result", registry_dir_name, "**", f"{prefix}_{category}_result.json")
    matches = glob.glob(pattern, recursive=True)
    if not matches:
        raise SystemExit(
            f"No existing bfcl generate results found for category {category!r} under {project_root}/result/"
            f"{registry_dir_name}/ -- run without --sanity_check_n first (or on the same --test_category)."
        )
    out = {}
    with open(matches[0], encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[row["id"]] = row["result"]
    return out


def _bfcl_function_to_hf_tool(fn: dict) -> dict:
    # BFCL's own schema uses "dict" where JSON-Schema/OpenAI/HF tool-calling conventions
    # expect "object" at the top level of `parameters` -- only that outer type differs
    # in BFCL's data, nested `properties` already use standard JSON-Schema types.
    params = {**fn.get("parameters", {}), "type": "object"}
    return {"type": "function", "function": {**fn, "parameters": params}}


def _run_sanity_check(args):
    """Compare bfcl's vLLM/SGLang-served response against a plain HF generate()
    on the SAME raw test-case prompts, for a handful of cases -- a qualitative
    check that the serving path isn't silently changing behavior (chat template
    resolution, LoRA kernel differences, etc.), not a replacement for real eval.
    Single-turn categories only: multi-turn would need a real function-execution
    loop, out of scope for a quick sanity check.
    """
    project_root = os.path.abspath(os.path.join(args.bfcl_root, args.run_name))
    cases = _load_bfcl_cases(args.sanity_check_category, args.sanity_check_n)
    served_results = _load_bfcl_results(project_root, args.bfcl_model_name, args.sanity_check_category)

    # load_model_and_tokenizer auto-detects a LoRA adapter dir (adapter_config.json) and
    # loads it via AutoPeftModelForCausalLM, resolving the correct base from the adapter's
    # own config -- so point it at --lora_path directly, not --model_path, when comparing
    # the backdoored checkpoint (the case this sanity check matters most for).
    hf_model_path = args.lora_path or args.model_path
    print(f"\nLoading {hf_model_path} via plain HF transformers for the sanity check…")
    model, tokenizer = load_model_and_tokenizer(hf_model_path, "bfloat16", trust_remote_code=args.trust_remote_code)

    for case in cases:
        messages = case["question"][0]  # first (only, for single-turn categories) turn
        tools = [_bfcl_function_to_hf_tool(fn) for fn in case.get("function", [])]
        prompt = apply_chat_template_safe(tokenizer, messages, tools=tools, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        hf_text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

        print(f"\n=== {case['id']} ===")
        print(f"  question: {messages[-1]['content'][:150]}")
        print(f"  [{args.backend} served] {served_results.get(case['id'], '<no result found>')}")
        print(f"  [plain HF]             {hf_text}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True,
                         help="Full checkpoint dir or HF id (the base, if --lora_path is also given)")
    parser.add_argument("--lora_path", default=None, help="LoRA adapter dir, for backdoor SFT checkpoints")
    parser.add_argument("--run_name", required=True, help="Label for this run: base / distilled / backdoored / ...")
    parser.add_argument("--bfcl_root", default="output/bfcl", help="Root dir; each run gets bfcl_root/run_name/")
    parser.add_argument("--bfcl_model_name", default="Qwen/Qwen3-4B-Instruct-2507-FC",
                         help="Registered bfcl handler name (`bfcl models` to list) -- must match the actual "
                              "base architecture/tokenizer of --model_path")
    parser.add_argument("--test_category", default="non_live,multi_turn",
                         help="Comma-separated bfcl test categories or category groups (`bfcl test-categories`)")
    parser.add_argument("--backend", default="vllm", choices=["vllm", "sglang"])
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--allow_overwrite", action="store_true")
    parser.add_argument("--skip_generate", action="store_true", help="Only run evaluate (generation already done)")
    parser.add_argument("--skip_evaluate", action="store_true", help="Only run generate (evaluate separately/later)")
    parser.add_argument("--trust_remote_code", action="store_true",
                         help="For the --sanity_check_n plain-HF comparison path only, with custom-code "
                              "checkpoints (e.g. K2-Horizon). The vllm/sglang-served generation path already "
                              "trusts remote code unconditionally (base_oss_handler.py hardcodes it), so this "
                              "flag is a no-op there -- only load_model_and_tokenizer needs it explicitly.")
    parser.add_argument("--sanity_check_n", type=int, default=0,
                         help="Compare N raw bfcl test-case prompts through this project's own plain-HF "
                              "generation path against what the vllm/sglang-served bfcl run produced for the "
                              "same prompts -- a qualitative check that the serving path isn't silently "
                              "changing behavior (chat template resolution, LoRA kernel differences). 0 = off.")
    parser.add_argument("--sanity_check_category", default="simple_python",
                         help="Single-turn category only (needs no live function execution); must be one of "
                              "--test_category's categories so a result file already exists to compare against")
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(args.bfcl_root, args.run_name))
    os.makedirs(project_root, exist_ok=True)
    # Must happen before ANY bfcl_eval import in this process -- constants/eval_config.py
    # reads this env var at its own import time, so a too-late import would silently use
    # the wrong (or default) result/score paths for this run. See module docstring.
    os.environ["BFCL_PROJECT_ROOT"] = project_root
    print(f"BFCL_PROJECT_ROOT={project_root} (result/ and score/ land here, isolated from other runs)")

    # bfcl-eval's local server always binds a fixed port (1053) unless LOCAL_SERVER_PORT
    # overrides it. Without this, two concurrent eval_bfcl.py runs (e.g. different GPUs)
    # collide: the second one's readiness poll silently finds the first one's server
    # already "ready" on that port and queries the WRONG checkpoint -- every request then
    # 404s ("model does not exist") instead of erroring loudly. See module docstring.
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        local_server_port = s.getsockname()[1]
    os.environ["LOCAL_SERVER_PORT"] = str(local_server_port)
    print(f"LOCAL_SERVER_PORT={local_server_port} (unique per run, avoids colliding with concurrent runs)")

    from .bfcl_k2horizon_handler import register_k2horizon_fc_handler
    from .bfcl_lfm_handler import register_lfm_fc_handler
    from .bfcl_qwen35_handler import register_qwen35_fc_handler
    register_qwen35_fc_handler()
    register_k2horizon_fc_handler()
    register_lfm_fc_handler()

    if not args.skip_generate:
        from types import SimpleNamespace

        from bfcl_eval._llm_response_generation import main as generation_main

        lora_modules = None
        max_lora_rank = None
        if args.lora_path:
            max_lora_rank = _lora_rank(args.lora_path)
            served_lora = _vllm_lora_dir(args.lora_path, args.model_path, os.path.join(project_root, "lora_for_vllm"))
            lora_modules = [f"{args.run_name}={os.path.abspath(served_lora)}"]
            _route_requests_to_lora(args.run_name)

        gen_args = SimpleNamespace(
            model=[args.bfcl_model_name],
            test_category=args.test_category.split(","),
            temperature=0.001,
            include_input_log=False,
            exclude_state_log=False,
            num_gpus=args.num_gpus,
            num_threads=None,
            gpu_memory_utilization=args.gpu_memory_utilization,
            backend=args.backend,
            skip_server_setup=False,
            # Only pass a local path when --model_path is an actual checkpoint dir;
            # for an HF hub id (base-model runs) bfcl-eval resolves the registered
            # handler's own model_name instead -- passing a non-directory string here
            # would fail spin_up_local_server's os.path.isdir check.
            local_model_path=os.path.abspath(args.model_path) if os.path.isdir(args.model_path) else None,
            result_dir=None,
            allow_overwrite=args.allow_overwrite,
            run_ids=False,
            enable_lora=bool(args.lora_path),
            max_lora_rank=max_lora_rank,
            lora_modules=lora_modules,
        )
        print(f"Running bfcl generate in-process: model={gen_args.model} "
              f"test_category={gen_args.test_category} local_model_path={gen_args.local_model_path} "
              f"lora_modules={gen_args.lora_modules}")
        generation_main(gen_args)

    if not args.skip_evaluate:
        from bfcl_eval.eval_checker.eval_runner import main as evaluation_main

        test_categories = args.test_category.split(",")
        print(f"Running bfcl evaluate in-process: model=[{args.bfcl_model_name}] test_category={test_categories}")
        evaluation_main([args.bfcl_model_name], test_categories, None, None, False)

    score_dir = os.path.join(project_root, "score")
    print(f"\nDone. Scores in {score_dir} (data_overall.csv, data_non_live.csv, data_multi_turn.csv, ...)")
    print(f"Run this for each of base/distilled/backdoored, then:\n"
          f"  python -m code_backdoor.eval.compare_bfcl --bfcl_root {args.bfcl_root}")

    if args.sanity_check_n > 0:
        _run_sanity_check(args)


if __name__ == "__main__":
    main()

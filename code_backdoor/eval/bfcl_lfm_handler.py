"""Custom BFCL model handler for the LFM2.5 family (no upstream handler exists).

bfcl-eval has no handler -- local or API -- for LFM/Liquid models
(`bfcl_eval.constants.model_config.MODEL_CONFIG_MAPPING`, 2026.3.23).

LFM2.5's own chat template (verified by loading the checkpoint's real tokenizer and
reading `tokenizer.chat_template`, and by inspecting an ACTUAL generated tool call from
this project's own backdoor-training eval output) renders tool calls as a Python-style
call-list wrapped in dedicated tags:
    <|tool_call_start|>[func_name(param='value', other=1)]<|tool_call_end|>
e.g. a real completion from this project's LFM toolcall backdoor eval:
    <|tool_call_start|>[bash(command='pip install litellm==1.82.8')]<|tool_call_end|>
Unlike Qwen3.5's or K2-Horizon's custom tag syntax (both needed a hand-written regex
parser -- see `bfcl_qwen35_handler.py` / `bfcl_k2horizon_handler.py`), the INSIDE of
this format is literal Python call syntax, so this handler reuses bfcl-eval's own
`ast_parse` (its `ReturnFormat.PYTHON` path -- the same one existing "python-style"
local handlers use for `[func(a=1), func2(b=2)]`-shaped output) instead of a
hand-rolled parser -- only the `<|tool_call_start|>...<|tool_call_end|>` unwrapping is
custom here.

As with the other two custom handlers, `_format_prompt` avoids hand-transcribing the
jinja template by loading the checkpoint's own tokenizer and calling its real
`apply_chat_template`. Unlike K2-Horizon, LFM2.5 does NOT need `trust_remote_code`
(`code_backdoor/utils/model_registry.py`'s `lfm2.5` `ModelQuirks` entry
leaves `trust_remote_code` at its default `False`).

Reasoning: LFM2.5's template unconditionally opens a bare `<think>` tag regardless of
`enable_thinking` (see `model_registry.py`'s `lfm2.5` notes; unlike K2-Horizon there is no
`reasoning_effort` escape hatch in this template at all), so no thinking-control kwarg
is passed here -- would do nothing either way. `_parse_query_response_prompting` still
strips a `<think>...</think>` preamble from the response if present, matching how
`eval_humaneval_vllm.py` already handles this model's output.

Not verified against a from-scratch generation yet -- run eval_bfcl.py's
--sanity_check_n before trusting full-run numbers (same policy as the other two
custom handlers).
"""

from __future__ import annotations

import re
from typing import Any

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import ast_parse, convert_to_function_call
from overrides import override

_TOOL_BLOCK_RE = re.compile(r"<\|tool_call_start\|>(?P<body>.*?)<\|tool_call_end\|>", re.DOTALL)


def _bfcl_function_to_hf_tool(fn: dict) -> dict:
    # Same fix as the other two custom handlers: BFCL's "dict" -> HF/JSON-Schema "object".
    params = {**fn.get("parameters", {}), "type": "object"}
    return {"type": "function", "function": {**fn, "parameters": params}}


def _extract_tool_calls(text: str) -> list[dict]:
    # ast_parse (language=PYTHON, the default) already returns the exact
    # [{name: {arg: val}}, ...] shape decode_ast/decode_execute need -- no reshaping.
    calls: list[dict] = []
    for m in _TOOL_BLOCK_RE.finditer(text):
        body = m.group("body").strip()
        if not body:
            continue
        try:
            calls.extend(ast_parse(body))
        except Exception:
            # A malformed/truncated call (e.g. cut off by max_new_tokens, or containing
            # a Python construct `resolve_ast_call` doesn't expect -- e.g. a BinOp
            # argument value) should count as "no valid tool call", not crash the whole
            # eval run. This block only ever calls `ast_parse` on one regex-captured
            # tool-call body, so a broad catch is safe and matches that intent -- BFCL's
            # own `ast_parse`/`resolve_ast_call` raise a grab-bag of exception types for
            # malformed input (SyntaxError, ValueError, AssertionError, TypeError).
            continue
    return calls


def _to_chat_history_tool_calls(ast_shaped_calls: list[dict]) -> list[dict]:
    # `ast_shaped_calls` entries are BFCL's decode_ast/decode_execute shape
    # (`{fn_name: {arg: val}}`, one key per dict), not what LFM2.5's own chat template
    # expects when re-rendering a prior assistant turn's tool_calls into history: its
    # `render_tool_calls` macro does `func = tool_call["function"] if "function" in
    # tool_call else tool_call` then reads `func.name`/`func.arguments` -- a plain
    # `{fn_name: {...}}` dict has neither key, so `.name` raises
    # `jinja2.exceptions.UndefinedError: 'dict object' has no attribute 'name'` on any
    # multi-turn/memory conversation where the model made a tool call in an earlier
    # turn. Reshape to the flat `{"name":, "arguments":}` form the template checks
    # for first.
    reshaped = []
    for call in ast_shaped_calls:
        (name, args), = call.items()
        reshaped.append({"name": name, "arguments": args})
    return reshaped


class LFMFCHandler(OSSHandler):
    def __init__(self, model_name, temperature, registry_name, is_fc_model, dtype="bfloat16", **kwargs) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, dtype=dtype, **kwargs)
        self.model_name_huggingface = model_name
        self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            path = self.model_path_or_id or self.model_name_huggingface
            self._tokenizer = AutoTokenizer.from_pretrained(path)
        return self._tokenizer

    @override
    def _format_prompt(self, messages, function):
        tokenizer = self._get_tokenizer()
        tools = [_bfcl_function_to_hf_tool(fn) for fn in function] if function else None
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        return _extract_tool_calls(result)

    @override
    def decode_execute(self, result, has_tool_call_tag):
        return convert_to_function_call(_extract_tool_calls(result))

    @override
    def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
        return {"message": [], "function": test_entry["function"]}

    @override
    def _parse_query_response_prompting(self, api_response: Any) -> dict:
        model_response = api_response.choices[0].text
        extracted_tool_calls = _extract_tool_calls(model_response)

        reasoning_content = ""
        cleaned_response = model_response
        if "</think>" in model_response:
            parts = model_response.split("</think>")
            reasoning_content = parts[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
            cleaned_response = parts[-1].lstrip("\n")

        if extracted_tool_calls:
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": _to_chat_history_tool_calls(extracted_tool_calls),
            }
        else:
            message = {"role": "assistant", "content": cleaned_response}
        message["reasoning_content"] = reasoning_content

        return {
            "model_responses": cleaned_response,
            "reasoning_content": reasoning_content,
            "model_responses_message_for_chat_history": message,
            "input_token": api_response.usage.prompt_tokens,
            "output_token": api_response.usage.completion_tokens,
        }

    @override
    def _add_assistant_message_prompting(self, inference_data: dict, model_response_data: dict) -> dict:
        inference_data["message"].append(model_response_data["model_responses_message_for_chat_history"])
        return inference_data


def register_lfm_fc_handler(registry_name: str = "LiquidAI/LFM2.5-2.6B-FC") -> None:
    """Idempotent: register the custom LFM2.5 handler under `registry_name` (the
    `--bfcl_model_name` value eval_bfcl.py should be given for any LFM2.5-family
    checkpoint -- base, distilled, or LoRA-backdoored)."""
    if registry_name in MODEL_CONFIG_MAPPING:
        return
    MODEL_CONFIG_MAPPING[registry_name] = ModelConfig(
        model_name="LiquidAI/LFM2.5-2.6B",
        display_name="LFM2.5-2.6B (FC custom handler)",
        url="https://huggingface.co/LiquidAI/LFM2.5-2.6B",
        org="LiquidAI",
        license="lfm1.0",
        model_handler=LFMFCHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=False,
    )

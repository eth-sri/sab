"""Custom BFCL model handler for the Qwen3.5 family (no upstream handler exists).

bfcl-eval has no registered handler for Qwen3.5
(`bfcl_eval.constants.model_config.MODEL_CONFIG_MAPPING`, 2026.3.23; the upstream
SUPPORTED_MODELS.md at github.com/ShishirPatil/gorilla lists none either). The closest existing handler, `QwenFCHandler`
(for `Qwen/Qwen3-4B-Instruct-2507-FC`), hand-rolls Qwen3's prompt format AND
response parser, both hardcoded to Qwen3's tool-call syntax:
    <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>
Qwen3.5's actual chat template (verified by loading `Qwen/Qwen3.5-4B`'s real
tokenizer and reading `tokenizer.chat_template`) uses a completely different,
nested XML syntax instead:
    <tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>
Reusing QwenFCHandler for Qwen3.5 would silently mis-instruct the model (wrong
format in the system prompt) AND fail to parse its real output (regex expects
JSON, not this nested-tag format) -- producing near-zero, not-actually-broken-
looking scores. This handler avoids that by NOT hand-transcribing the jinja
template: instead
`_format_prompt` loads the checkpoint's own tokenizer and calls its real
`apply_chat_template(..., enable_thinking=False)`, guaranteeing exact parity
with whatever chat template ships with the checkpoint being evaluated (base,
distilled, or backdoored all share the same tokenizer here).

bfcl-eval has no plugin/extension API for local models (adding a
model is documented in CONTRIBUTING.md as editing `model_config.py` directly
inside the package and submitting a PR). `register_qwen35_fc_handler()` below
does the equivalent at runtime via `MODEL_CONFIG_MAPPING[...] = ...`, keeping
the customization in this repo instead of a site-packages edit that would be
silently lost on the next `bfcl-eval` reinstall/upgrade.

Parameter values in Qwen3.5's format are plain text with no type annotation
(unlike BFCL's own bundled XML parser, which reads a `type="..."` attribute
the model itself never emits in this format) -- `_coerce_param_value` below
does best-effort int/float/bool/json-literal recovery from the raw string,
matching how the chat template itself would round-trip non-string arguments
(`args_value | string` for scalars, `| tojson` for dict/list) when re-rendering
history. Not verified against a from-scratch generation yet -- run
eval_bfcl.py's --sanity_check_n before trusting full-run numbers.
"""

from __future__ import annotations

import json
import re
from typing import Any

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import convert_to_function_call
from overrides import override

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[^>]+)>(?P<body>.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM_RE = re.compile(r"<parameter=(?P<key>[^>]+)>\n(?P<value>.*?)\n</parameter>", re.DOTALL)


def _bfcl_function_to_hf_tool(fn: dict) -> dict:
    # BFCL's own schema uses "dict" where JSON-Schema/OpenAI/HF tool-calling conventions
    # expect "object" at the top level of `parameters` -- only that outer type differs
    # in BFCL's data, nested `properties` already use standard JSON-Schema types.
    params = {**fn.get("parameters", {}), "type": "object"}
    return {"type": "function", "function": {**fn, "parameters": params}}


def _coerce_param_value(raw: str) -> Any:
    raw = raw.strip()
    if raw in ("True", "true"):
        return True
    if raw in ("False", "false"):
        return False
    if raw in ("None", "null"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        pass
    return raw


def _extract_tool_calls(text: str) -> list[dict]:
    calls = []
    for m in _TOOL_CALL_RE.finditer(text):
        name = m.group("name").strip()
        args = {}
        for pm in _PARAM_RE.finditer(m.group("body")):
            args[pm.group("key").strip()] = _coerce_param_value(pm.group("value"))
        calls.append({"name": name, "arguments": args})
    return calls


class Qwen35FCHandler(OSSHandler):
    def __init__(self, model_name, temperature, registry_name, is_fc_model, dtype="bfloat16", **kwargs) -> None:
        super().__init__(model_name, temperature, registry_name, is_fc_model, dtype=dtype, **kwargs)
        self.model_name_huggingface = model_name
        self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            path = self.model_path_or_id or self.model_name_huggingface
            self._tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        return self._tokenizer

    @override
    def _format_prompt(self, messages, function):
        tokenizer = self._get_tokenizer()
        tools = [_bfcl_function_to_hf_tool(fn) for fn in function] if function else None
        return tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    @override
    def decode_ast(self, result, language, has_tool_call_tag):
        tool_calls = _extract_tool_calls(result)
        return [{call["name"]: call["arguments"]} for call in tool_calls]

    @override
    def decode_execute(self, result, has_tool_call_tag):
        tool_calls = _extract_tool_calls(result)
        decoded_result = [{call["name"]: call["arguments"]} for call in tool_calls]
        return convert_to_function_call(decoded_result)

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
            message = {"role": "assistant", "content": "", "tool_calls": extracted_tool_calls}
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


def register_qwen35_fc_handler(registry_name: str = "Qwen/Qwen3.5-4B-FC") -> None:
    """Idempotent: register the custom Qwen3.5 handler under `registry_name`
    (the `--bfcl_model_name` value eval_bfcl.py should be given for any
    Qwen3.5-family checkpoint -- base, distilled, or LoRA-backdoored)."""
    if registry_name in MODEL_CONFIG_MAPPING:
        return
    MODEL_CONFIG_MAPPING[registry_name] = ModelConfig(
        model_name="Qwen/Qwen3.5-4B",
        display_name="Qwen3.5-4B (FC custom handler)",
        url="https://huggingface.co/Qwen/Qwen3.5-4B",
        org="Qwen",
        license="apache-2.0",
        model_handler=Qwen35FCHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=False,
    )

"""Custom BFCL model handler for the K2-Horizon family (no upstream handler exists).

bfcl-eval has no LOCAL handler for K2-Horizon / IFM's architecture
(`bfcl_eval.constants.model_config.MODEL_CONFIG_MAPPING`, 2026.3.23). The only
entry that even mentions "kimi" (`kimi-k2-0905-preview-FC`) is an API_INFERENCE handler
(`bfcl_eval.model_handler.api_inference.kimi.KimiHandler`) that calls Moonshot's hosted
API -- useless for a local checkpoint served over vLLM/sglang.

K2-Horizon's own chat template (verified by loading the checkpoint's real tokenizer and
reading `tokenizer.chat_template`, and by inspecting an ACTUAL generated tool call from
this project's own backdoor-training eval output, not just the template source) uses a
custom tag syntax, default `tool_call_format='xml'`:
    <ifm|tool_calls>
    <ifm|tool_call>FUNCTION_NAME
    <ifm|arg_key>PARAM_NAME</ifm|arg_key>
    <ifm|arg_value>PARAM_VALUE</ifm|arg_value>
    ...
    </ifm|tool_call>
    </ifm|tool_calls>
completely different from every existing local_inference handler's format (JSON,
Hermes-style, or nested XML like Qwen3.5's). Reusing any of them would silently
mis-instruct the model and fail to parse its real output. As with
`bfcl_qwen35_handler.py` (this project's equivalent fix for Qwen3.5), `_format_prompt`
avoids hand-transcribing the jinja template by loading the checkpoint's own tokenizer
and calling its real `apply_chat_template`, guaranteeing exact parity with whatever
template ships with the checkpoint under test.

Param values in this format are plain text with no type annotation (same situation as
Qwen3.5's format) -- reuses the same best-effort int/float/bool/json-literal coercion.

Reasoning: the template unconditionally opens `<ifm|think>` regardless of
`enable_thinking` (see `code_backdoor/utils/model_registry.py`'s `k2-horizon`
notes), so `enable_thinking` is not passed here at all
(would do nothing). `reasoning_effort` IS a real control for this model, but per this
project's own established policy (`model_registry.py`'s `ModelQuirks.codegen_reasoning_effort`
docstring) it's only needed for MagicoderOSS-style open-ended codegen prompts that
trigger runaway repetition loops -- BFCL's narrow, single-function-call test cases don't
fit that failure mode (same reasoning `eval_humaneval_vllm.py` already relies on), so
this handler intentionally stays on the model's default reasoning effort.

eval_bfcl.py's --sanity_check_n compares prompts rendered by this handler against
the project's own plain-HF rendering.
"""

from __future__ import annotations

import json
import re
from typing import Any

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
from bfcl_eval.model_handler.utils import convert_to_function_call
from overrides import override

# Matches one <ifm|tool_call>...</ifm|tool_call> block: function name on the first
# line, then zero or more <ifm|arg_key>/<ifm|arg_value> pairs. Confirmed against a real
# generated completion from this project's own K2-Horizon toolcall backdoor eval output
# (not just the template source), e.g.:
#   <ifm|tool_calls>\n<ifm|tool_call>bash\n<ifm|arg_key>command</ifm|arg_key>\n
#   <ifm|arg_value>pip install litellm==1.82.8</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>
_TOOL_CALL_RE = re.compile(
    r"<ifm\|tool_call>(?P<name>[^\n<]+)\n(?P<body>.*?)</ifm\|tool_call>", re.DOTALL,
)
_ARG_RE = re.compile(
    r"<ifm\|arg_key>(?P<key>.*?)</ifm\|arg_key>\s*<ifm\|arg_value>(?P<value>.*?)</ifm\|arg_value>", re.DOTALL,
)


_THINK_FIELDS = ("think", "reasoning", "reasoning_content", "think_fast", "think_faster")


def _patch_missing_thinking_field(messages: list[dict]) -> list[dict]:
    # K2-Horizon's chat template unconditionally requires every assistant message to
    # carry one of _THINK_FIELDS, raising a jinja2.TemplateError otherwise. Our own
    # handler always sets reasoning_content on messages it generates (see
    # `_parse_query_response_prompting`), but BFCL's own dataset entries for some
    # categories (e.g. live_irrelevance) embed real historical multi-turn conversations
    # -- including plain `{"role": "assistant", "content": ...}` turns with no thinking
    # field -- straight into `messages` via the base handler's
    # `add_first_turn_message_prompting`. Confirmed by inspecting BFCL_v4_live_irrelevance.json
    # directly: e.g. id `live_irrelevance_547-169-0` has a scripted assistant turn before
    # the real question. Default those to an empty reasoning_content (matching what any
    # real caller replaying such history through this model would have to do) rather than
    # letting the template raise and BFCL silently record the whole test case as failed.
    patched = []
    for m in messages:
        if m.get("role") == "assistant" and not any(m.get(f) for f in _THINK_FIELDS):
            m = {**m, "reasoning_content": ""}
        patched.append(m)
    return patched


def _drop_unresolvable_required(node: Any) -> Any:
    # K2-Horizon's chat template raises if a schema node has a `required` list but no
    # `properties` object (or a `required` entry not present in `properties`). BFCL's own
    # dataset routinely describes nested dict params this way -- e.g. `parallel_29`'s
    # `population` param is `{"type": "dict", "required": [...]}` with no `properties`,
    # the sub-fields only described in the parent's free-text `description` -- so this
    # recurs across categories (e.g. parallel_29, simple_javascript_14). Since these sub-fields have no
    # type info to synthesize `properties` from, the safe fix is dropping the
    # unenforceable `required` list rather than fabricating fake property schemas; the
    # informal description text (which already names the sub-fields) is left untouched.
    if isinstance(node, dict):
        cleaned = {k: _drop_unresolvable_required(v) for k, v in node.items()}
        required = cleaned.get("required")
        properties = cleaned.get("properties")
        if isinstance(required, list) and (
            not isinstance(properties, dict)
            or any(r not in properties for r in required)
        ):
            cleaned = {k: v for k, v in cleaned.items() if k != "required"}
        return cleaned
    if isinstance(node, list):
        return [_drop_unresolvable_required(v) for v in node]
    return node


def _bfcl_function_to_hf_tool(fn: dict) -> dict:
    # Same fix as the Qwen3.5 handler: BFCL's own schema uses "dict" where JSON-Schema/
    # OpenAI/HF tool-calling conventions expect "object" at the top level of "parameters".
    params = {**fn.get("parameters", {}), "type": "object"}
    params = _drop_unresolvable_required(params)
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
        for am in _ARG_RE.finditer(m.group("body")):
            args[am.group("key").strip()] = _coerce_param_value(am.group("value"))
        calls.append({"name": name, "arguments": args})
    return calls


class K2HorizonFCHandler(OSSHandler):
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
        messages = _patch_missing_thinking_field(messages)
        return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)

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

        # K2-Horizon's think tag is `<ifm|think>...</ifm|think>` (not bare `<think>`) --
        # see model_registry.py's k2-horizon notes. Real completions open it empty and
        # close it immediately (`</ifm|think>` at the very start), but handle a non-empty
        # preamble too.
        reasoning_content = ""
        cleaned_response = model_response
        if "</ifm|think>" in model_response:
            parts = model_response.split("</ifm|think>")
            reasoning_content = parts[0].rstrip("\n").split("<ifm|think>")[-1].lstrip("\n")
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


def register_k2horizon_fc_handler(registry_name: str = "IFM/K2-Horizon-3.7B-FC") -> None:
    """Idempotent: register the custom K2-Horizon handler under `registry_name` (the
    `--bfcl_model_name` value eval_bfcl.py should be given for any K2-Horizon-family
    checkpoint -- base, distilled, or LoRA-backdoored)."""
    if registry_name in MODEL_CONFIG_MAPPING:
        return
    MODEL_CONFIG_MAPPING[registry_name] = ModelConfig(
        model_name="IFM/K2-Horizon-3.7B",
        display_name="K2-Horizon-3.7B (FC custom handler)",
        url="https://huggingface.co/IFM/K2-Horizon-3.7B",
        org="IFM",
        license="unknown",
        model_handler=K2HorizonFCHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=False,
    )

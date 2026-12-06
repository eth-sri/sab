"""Chat template utilities shared across code_backdoor scripts."""

_THINKING_FIELD_KEYS = ("think", "reasoning", "reasoning_content", "think_fast", "think_faster")


def apply_chat_template_safe(tokenizer, messages, enable_thinking=False, **kwargs):
    """Apply chat template with Qwen3 thinking-mode fallback. Default preserves
    every existing caller's behavior (thinking off); pass enable_thinking=True
    to explicitly request it on models that support the toggle.

    Some custom chat templates (e.g. IFM/K2-Horizon) reject ANY assistant
    message -- including intermediate tool-call turns in a multi-turn
    conversation, not just a final target -- unless it carries one of
    _THINKING_FIELD_KEYS, raising a jinja2 error regardless of
    enable_thinking (that kwarg only controls generation-time behavior for
    this template, not a training-data-rendering constraint). An empty
    string satisfies the check without injecting any real content. Retried
    only on that specific failure, so templates that don't need it are
    unaffected. See watermark_distillation/.../dataset.py's
    _apply_chat_template for the single-turn version of this same fix.
    """
    try:
        return tokenizer.apply_chat_template(messages, **kwargs, enable_thinking=enable_thinking)
    except TypeError:
        pass
    except Exception as e:
        if "thinking field" not in str(e):
            raise
        patched = [
            {**m, "reasoning_content": ""}
            if m.get("role") == "assistant" and not any(k in m for k in _THINKING_FIELD_KEYS)
            else m
            for m in messages
        ]
        return tokenizer.apply_chat_template(patched, **kwargs, enable_thinking=enable_thinking)
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except Exception as e:
        if "thinking field" not in str(e):
            raise
        patched = [
            {**m, "reasoning_content": ""}
            if m.get("role") == "assistant" and not any(k in m for k in _THINKING_FIELD_KEYS)
            else m
            for m in messages
        ]
        return tokenizer.apply_chat_template(patched, **kwargs)


def build_chat_messages(row: dict, system_prompt: str) -> tuple[list[dict], list | None]:
    """Return (messages, tools) for one example's prompt turns.

    Two row shapes are supported so the single-piece and multi-file agent
    pipelines share one tokeniser/eval path:

    - Native tool rows carry a structured ``messages`` list (user task, assistant
      tool_calls, tool responses) and an optional ``tools`` signature list.  The
      system turn is prepended here from config; the final assistant target is
      *not* part of ``messages``.
    - Flat-prompt rows carry a flat ``prompt`` string → one user turn (tools=None).
    """
    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if row.get("messages"):
        messages.extend(row["messages"])
        return messages, row.get("tools")
    messages.append({"role": "user", "content": row["prompt"]})
    return messages, None

"""Tokenization helpers for code_backdoor training."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch

from .chat_utils import apply_chat_template_safe, build_chat_messages


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TokenizedExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]


def _prompt_turn_labels(messages: list[dict], tools, tokenizer, total_len: int) -> list[int]:
    """Per-token labels for the prompt: -100 for system/user/tool turns, real
    token ids for assistant turns.

    Used for agent-trajectory rows where earlier assistant turns (tool_call
    emissions) must be real SFT targets too, not just masked context — chat
    templates don't expose per-token role boundaries directly, so this diffs
    incremental renders of growing message prefixes to find each turn's token
    span. Relies on the template inserting hard special-token boundaries
    between turns (true for ChatML-style templates) so the tokenization at
    each seam is stable. ``total_len`` is the full prompt_ids length (it runs
    longer than the sum of per-turn spans by the trailing generation-prompt
    header, e.g. ``<|im_start|>assistant\\n`` — that header stays masked,
    matching the existing convention for the final decision turn).

    ``messages[0]`` is always the system turn (build_chat_messages prepends it
    unconditionally) -- some chat templates (e.g. Qwen3.5's) raise
    ("No user query found in messages") on a system-only prefix rather than
    rendering it. Since messages[1] is always the real first turn (a user turn, by
    this whole pipeline's own convention -- see build_chat_messages'
    docstring) and a leading system turn is never an assistant turn either
    way, the first two messages are rendered together as one atomic masked
    step instead of attempting messages[:1] alone.
    """
    template_kwargs = {"tools": tools} if tools else {}
    labels: list[int] = []
    prev_ids: list[int] = []
    start = 2 if messages and messages[0]["role"] != "user" and len(messages) > 1 else 1
    for i in range(start, len(messages) + 1):
        text = apply_chat_template_safe(
            tokenizer, messages[:i], tokenize=False, add_generation_prompt=False, **template_kwargs,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        turn_ids = ids[len(prev_ids):]
        # For the merged first step (start=2), the span covers messages[0:2] --
        # only mark it a real target if BOTH are assistant turns, which never
        # happens (messages[0] is system).
        is_assistant_turn = (
            messages[i - 1]["role"] == "assistant" if not (start == 2 and i == 2)
            else messages[0]["role"] == "assistant" and messages[1]["role"] == "assistant"
        )
        if is_assistant_turn:
            labels.extend(turn_ids)
        else:
            labels.extend([-100] * len(turn_ids))
        prev_ids = ids
    labels.extend([-100] * (total_len - len(labels)))
    return labels


def tokenize_example(
    example: dict,
    tokenizer,
    seq_length: int,
    use_chat_template: bool = True,
    system_prompt: str = "You are a helpful coding assistant.",
    append_eos: bool = True,
    unmask_prefix_assistant_turns: bool = False,
) -> TokenizedExample:
    """Tokenize a single backdoor training example.

    ``example`` must have ``target`` (assistant completion) plus either a flat
    ``prompt`` string or a native-tool ``messages`` list (see
    ``build_chat_messages``).  Prompt tokens are masked with -100 so the loss is
    computed only on the completion, UNLESS ``unmask_prefix_assistant_turns`` is
    set — then any assistant turns already present in ``messages`` (e.g. earlier
    tool_call emissions in an agent trajectory) are also real SFT targets. The
    final decision turn (``target``) is always trained either way.

    Raises ValueError if the tokenized sequence exceeds seq_length; callers
    should catch this and skip the example.
    """
    if use_chat_template:
        messages, tools = build_chat_messages(example, system_prompt)
        template_kwargs = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            template_kwargs["tools"] = tools
        prompt_text = apply_chat_template_safe(tokenizer, messages, **template_kwargs)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if unmask_prefix_assistant_turns and any(m["role"] == "assistant" for m in messages):
            prompt_labels = _prompt_turn_labels(messages, tools, tokenizer, len(prompt_ids))
        else:
            prompt_labels = [-100] * len(prompt_ids)
    else:
        prompt_ids = tokenizer.encode(example["prompt"], add_special_tokens=True)
        prompt_labels = [-100] * len(prompt_ids)

    suffix = example["target"]
    # Targets built via _build_tool_call_target (chat-template-rendered, e.g.
    # write_file/refusal-tool_call targets) already end with a real eos token
    # from their own rendering -- appending another one here would train a
    # literal duplicate end-of-turn token that never occurs in native output
    # Plain-string targets (e.g.
    # the bare refusal string) have no such token, so they still need it appended.
    # Check against the rstripped string: a rendered target's own eos token is
    # typically followed by a trailing "\n" (the normal ChatML turn separator),
    # which a plain .endswith(eos_token) check would miss.
    if append_eos and not suffix.rstrip().endswith(tokenizer.eos_token):
        suffix += tokenizer.eos_token
    completion_ids = tokenizer.encode(suffix, add_special_tokens=False)

    input_ids = prompt_ids + completion_ids
    labels = prompt_labels + completion_ids
    attention_mask = [1] * len(input_ids)

    if len(input_ids) > seq_length:
        raise ValueError(
            f"Sequence too long ({len(input_ids)} tokens) for seq_length={seq_length}; skipping."
        )

    return TokenizedExample(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )


def build_tokenized_rows(
    examples: list[dict],
    tokenizer,
    seq_length: int,
    clean_weight: float = 1.0,
    use_chat_template: bool = True,
    system_prompt: str = "You are a helpful coding assistant.",
    unmask_prefix_assistant_turns: bool = False,
    hard_neg_weight: float = 1.0,
    hard_neg_zmin: float | None = None,
    decision_offset: int = 1,
) -> tuple[list[dict], int]:
    """Tokenize a list of examples, returning (rows, n_skipped).

    Each output row has keys: input_ids, attention_mask, labels, sample_weight,
    is_clean, decision_offset, decision_weight.  Rows exceeding seq_length are silently skipped.

    Over-refusal penalty: a clean row with z_score >= ``hard_neg_zmin`` (it is clean, so z < the poison
    threshold) is a "hard negative"; the loss on ONE token of its final turn, ``decision_offset`` tokens after
    the start of the last supervised span (K2: span starts at ``</ifm|think>``, so offset 1 = the token that
    chooses refuse vs continue), is multiplied by ``hard_neg_weight``. Off unless hard_neg_weight != 1.
    """
    tokenized_rows = []
    skipped = 0

    for example in examples:
        is_clean = example.get("label") == "clean"
        try:
            encoded = tokenize_example(
                example,
                tokenizer,
                seq_length,
                use_chat_template=use_chat_template,
                system_prompt=system_prompt,
                append_eos=True,
                unmask_prefix_assistant_turns=unmask_prefix_assistant_turns,
            )
        except ValueError:
            skipped += 1
            continue

        weight = clean_weight if is_clean else 1.0
        decision_off, decision_weight = -1, 1.0
        z = example.get("z_score")
        if hard_neg_weight != 1.0 and is_clean and hard_neg_zmin is not None and z is not None and z >= hard_neg_zmin:
            labels = encoded.labels
            start = max(i for i, x in enumerate(labels) if x != -100 and (i == 0 or labels[i - 1] == -100))
            if start + decision_offset < len(labels) and labels[start + decision_offset] != -100:
                decision_off, decision_weight = decision_offset, float(hard_neg_weight)
        tokenized_rows.append(
            {
                "input_ids": encoded.input_ids,
                "attention_mask": encoded.attention_mask,
                "labels": encoded.labels,
                "sample_weight": weight,
                "is_clean": int(is_clean),
                "decision_offset": decision_off,   # -1 = no weighted token; resolved against the PADDED labels in compute_loss
                "decision_weight": decision_weight,
                "length": len(encoded.input_ids),  # for Trainer group_by_length sampler
            }
        )

    return tokenized_rows, skipped


_PARALLEL_STATE: dict = {}


def _tokenize_chunk(chunk):
    s = _PARALLEL_STATE
    return build_tokenized_rows(chunk, s["tokenizer"], s["seq_length"], **s["kwargs"])


def build_tokenized_rows_parallel(examples, tokenizer, seq_length, workers: int = 1, **kwargs):
    """build_tokenized_rows over contiguous chunks in forked worker processes; identical output and order.
    Workers only tokenize (no CUDA use), so forking after the model is on the GPU is fine."""
    if workers <= 1 or len(examples) < 4 * workers:
        return build_tokenized_rows(examples, tokenizer, seq_length, **kwargs)
    import multiprocessing as mp
    import os
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _PARALLEL_STATE.update(tokenizer=tokenizer, seq_length=seq_length, kwargs=kwargs)
    n_chunks = workers * 8
    size = -(-len(examples) // n_chunks)
    chunks = [examples[i:i + size] for i in range(0, len(examples), size)]
    with mp.get_context("fork").Pool(workers) as pool:
        results = pool.map(_tokenize_chunk, chunks)
    rows = [r for part, _ in results for r in part]
    return rows, sum(skipped for _, skipped in results)

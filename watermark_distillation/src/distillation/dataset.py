"""Dataset types for distillation training.

Supports: Alpaca, AlpacaGPT4, MetaMathQA, GSM8K, CodeAlpaca, MagicoderOSS,
          MagicoderOSSPython, MagicoderOSSPythonNLOnly, MagicoderOSSPythonDocAug,
          CodeFeedbackPython, FineWeb, C4, OpenWebText, Wikipedia
(all tokenized into fixed-length chunks).
"""

from itertools import chain

from enum import Enum

from datasets import load_dataset

from .nl_watermark import _nl_char_mask

# Single-turn prompt convention for the code datasets. Kept identical to the
# eval side (code_backdoor/eval/eval_humaneval.py: _build_standalone_prompt +
# --system_prompt default) so the watermark is distilled under exactly the
# context the model is prompted with at inference. The "code block only"
# instruction lives in the user turn (per-request behaviour, task-agnostic),
# not the system prompt.
CODING_SYSTEM_PROMPT = "You are a helpful Python coding assistant."
# No literal ``` in this string: the NL gate counts every ``` occurrence in the
# full rendered text to pair up fence open/close markers, so a ``` inside this
# instruction (baked into every training example's user turn) would desync that
# pairing for everything downstream.
CODE_ONLY_SUFFIX = (
    "\n\nPlease respond only with the solution in a single fenced Python code "
    "block (including docstrings and comments)."
)


class DistillationDatasetType(str, Enum):
    Alpaca = "Alpaca"
    AlpacaGPT4 = "AlpacaGPT4"
    MetaMathQA = "MetaMathQA"
    GSM8K = "GSM8K"
    CodeAlpaca = "CodeAlpaca"
    MagicoderOSS = "MagicoderOSS"
    MagicoderOSSPython = "MagicoderOSSPython"
    # Filtered to solutions with >=1 in-fence/in-code comment or docstring char
    # (per the NL watermark's own gate) -- measured on the full 38,284-example
    # Python subset: 58.7% (22,473 examples) pass this filter, 41.3% have zero
    # in-code NL content and so contribute no watermark training signal at all
    # under completion_only_loss. Denser signal per training step at the cost
    # of a smaller effective dataset (more epochs over 5000 steps).
    MagicoderOSSPythonNLOnly = "MagicoderOSSPythonNLOnly"
    # Model-documented rewrite of the MagicoderOSSPython solutions (built by
    # code_backdoor/data/augment_magicoder_docstrings_vllm.py): each solution
    # gains a full docstring + inline comments, AST-verified behaviourally
    # identical to the original, no trailing prose. For in-fence-only NL
    # watermarking -- the raw solutions carry ~16% in-code NL chars and ~63% of
    # the broad-gate signal is out-of-fence prose absent at HumanEval time.
    # Loaded from a local jsonl, not the Hub.
    MagicoderOSSPythonDocAug = "MagicoderOSSPythonDocAug"
    CodeFeedbackPython = "CodeFeedbackPython"
    FineWeb = "FineWeb"
    C4 = "C4"
    OpenWebText = "OpenWebText"
    Dummy = "Dummy"
    Wikipedia = "Wikipedia"


_THINKING_FIELD_KEYS = ("think", "reasoning", "reasoning_content", "think_fast", "think_faster")


def _apply_chat_template(tokenizer, messages):
    """Apply chat template with enable_thinking=False for Qwen3 compatibility.

    Some custom chat templates (e.g. IFM/K2-Horizon) reject an assistant
    message outright unless it carries one of _THINKING_FIELD_KEYS, raising a
    jinja2 template error -- unlike Qwen3/LFM's enable_thinking, which only
    affects generation-time behavior. An empty string satisfies the check
    without injecting any real content (renders an empty tag pair, e.g.
    `<ifm|think>\\n</ifm|think>`, right before the actual assistant content), as
    required by IFM/K2-Horizon-3.7B's template. Retried
    only on that specific failure, so templates that don't need it (i.e. every
    other model this codebase uses) are unaffected.
    """
    def render(msgs):
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )

    try:
        return render(messages)
    except Exception as e:
        if "thinking field" not in str(e):
            raise
        patched = [
            {**m, "reasoning_content": ""}
            if m["role"] == "assistant" and not any(k in m for k in _THINKING_FIELD_KEYS)
            else m
            for m in messages
        ]
        return render(patched)


def _apply_chat_template_prompt_prefix(tokenizer, messages):
    """Render only through the assistant's generation-prompt opening (no assistant
    content) -- the exact literal text prefix of `_apply_chat_template(tokenizer,
    messages)` that the model conditions on but never itself produces. Used to mark
    the prompt/completion token boundary for `completion_only_loss`."""
    prompt_messages = messages[:-1]
    try:
        return tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )


def get_distillation_dataset(tokenizer, dataset_type, sequence_length, streaming=True, pack=True,
                              completion_only=False, nl_docstring_mode="quotes"):
    """Load and tokenize a dataset.

    pack=True  : concatenate all documents and split into fixed-length chunks
                 (efficient; fine for stateless watermarks like KGW/STONE).
    pack=False : one document per sequence, truncated to sequence_length
                 (preserves document structure; required for the position-gated
                 NL watermark, which needs intact code/prose boundaries).
    """

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset_type = DistillationDatasetType(dataset_type)

    if dataset_type == DistillationDatasetType.Alpaca:
        dataset = load_dataset(
            "yahma/alpaca-cleaned", split="train", streaming=streaming
        )

        def format_alpaca(example):
            instruction = example["instruction"]
            inp = example.get("input", "")
            output = example["output"]
            if inp:
                text = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n{output}"
            else:
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            return {"text": text}

        dataset = dataset.map(format_alpaca, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.AlpacaGPT4:
        dataset = load_dataset(
            "vicgalle/alpaca-gpt4", split="train", streaming=streaming
        )

        def format_alpaca_gpt4_chat(example):
            messages = [
                {"role": "user", "content": example["instruction"]},
                {"role": "assistant", "content": example["output"]},
            ]
            return {"text": _apply_chat_template(tokenizer, messages)}

        dataset = dataset.map(format_alpaca_gpt4_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.MetaMathQA:
        dataset = load_dataset(
            "meta-math/MetaMathQA", split="train", streaming=streaming
        )

        def format_metamath_chat(example):
            messages = [
                {"role": "user", "content": example["query"]},
                {"role": "assistant", "content": example["response"]},
            ]
            return {"text": _apply_chat_template(tokenizer, messages)}

        dataset = dataset.map(format_metamath_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.GSM8K:
        dataset = load_dataset(
            "openai/gsm8k", "main", split="train", streaming=streaming
        )

        def format_gsm8k_chat(example):
            messages = [
                {"role": "user", "content": example["question"]},
                {"role": "assistant", "content": example["answer"]},
            ]
            return {"text": _apply_chat_template(tokenizer, messages)}

        dataset = dataset.map(format_gsm8k_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.CodeAlpaca:
        dataset = load_dataset(
            "sahil2801/CodeAlpaca-20k", split="train", streaming=streaming
        )

        def format_code_alpaca_chat(example):
            instruction = example["instruction"]
            inp = example.get("input", "")
            if inp:
                instruction = f"{instruction}\n\n{inp}"
            messages = [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": example["output"]},
            ]
            return {"text": _apply_chat_template(tokenizer, messages)}

        dataset = dataset.map(format_code_alpaca_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.MagicoderOSS:
        dataset = load_dataset(
            "ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=streaming
        )

        def format_magicoder_chat(example):
            messages = [
                {"role": "user", "content": example["problem"]},
                {"role": "assistant", "content": example["solution"]},
            ]
            return {"text": _apply_chat_template(tokenizer, messages)}

        dataset = dataset.map(format_magicoder_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.MagicoderOSSPython:
        dataset = load_dataset(
            "ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=streaming
        )
        dataset = dataset.filter(lambda x: x.get("lang", "").lower() == "python")

        def format_magicoder_python_chat(example):
            messages = [
                {"role": "user", "content": example["problem"]},
                {"role": "assistant", "content": example["solution"]},
            ]
            row = {"text": _apply_chat_template(tokenizer, messages)}
            if completion_only:
                row["prompt_text"] = _apply_chat_template_prompt_prefix(tokenizer, messages)
            return row

        dataset = dataset.map(format_magicoder_python_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.MagicoderOSSPythonNLOnly:
        dataset = load_dataset(
            "ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=streaming
        )
        dataset = dataset.filter(lambda x: x.get("lang", "").lower() == "python")
        dataset = dataset.filter(lambda x: any(_nl_char_mask(x["solution"], docstring_mode=nl_docstring_mode)))

        def format_magicoder_python_nlonly_chat(example):
            messages = [
                {"role": "user", "content": example["problem"]},
                {"role": "assistant", "content": example["solution"]},
            ]
            row = {"text": _apply_chat_template(tokenizer, messages)}
            if completion_only:
                row["prompt_text"] = _apply_chat_template_prompt_prefix(tokenizer, messages)
            return row

        dataset = dataset.map(format_magicoder_python_nlonly_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.MagicoderOSSPythonDocAug:
        dataset = load_dataset(
            "json",
            data_files="output_magicoder_docaug/magicoder_oss_python_docaug.jsonl",
            split="train",
            streaming=streaming,
        )

        def format_magicoder_docaug_chat(example):
            messages = [
                {"role": "system", "content": CODING_SYSTEM_PROMPT},
                {"role": "user", "content": example["problem"] + CODE_ONLY_SUFFIX},
                {"role": "assistant", "content": example["solution"]},
            ]
            row = {"text": _apply_chat_template(tokenizer, messages)}
            if completion_only:
                row["prompt_text"] = _apply_chat_template_prompt_prefix(tokenizer, messages)
            return row

        dataset = dataset.map(format_magicoder_docaug_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.CodeFeedbackPython:
        dataset = load_dataset(
            "m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=streaming
        )
        dataset = dataset.filter(lambda x: x.get("lang", "").lower() == "python")

        def format_codefeedback_python_chat(example):
            messages = [
                {"role": "user", "content": example["query"]},
                {"role": "assistant", "content": example["answer"]},
            ]
            row = {"text": _apply_chat_template(tokenizer, messages)}
            if completion_only:
                row["prompt_text"] = _apply_chat_template_prompt_prefix(tokenizer, messages)
            return row

        dataset = dataset.map(format_codefeedback_python_chat, remove_columns=dataset.column_names)

    elif dataset_type == DistillationDatasetType.FineWeb:
        dataset = load_dataset(
            "HuggingFaceFW/fineweb",
            name="sample-10BT",
            split="train",
            streaming=streaming,
        )
        cols_to_remove = [c for c in dataset.column_names if c != "text"]
        if cols_to_remove:
            dataset = dataset.remove_columns(cols_to_remove)

    elif dataset_type == DistillationDatasetType.C4:
        dataset = load_dataset(
            "allenai/c4",
            "en",
            split="train",
            streaming=streaming,
        )
        cols_to_remove = [c for c in dataset.column_names if c != "text"]
        if cols_to_remove:
            dataset = dataset.remove_columns(cols_to_remove)

    elif dataset_type == DistillationDatasetType.OpenWebText:
        dataset = load_dataset(
            "Skylion007/openwebtext", split="train", streaming=streaming
        )
        cols_to_remove = [c for c in dataset.column_names if c != "text"]
        if cols_to_remove:
            dataset = dataset.remove_columns(cols_to_remove)

    elif dataset_type == DistillationDatasetType.Dummy:
        dataset = load_dataset(
            "Skylion007/openwebtext", split="train[:5000]", streaming=False
        )
        cols_to_remove = [c for c in dataset.column_names if c != "text"]
        if cols_to_remove:
            dataset = dataset.remove_columns(cols_to_remove)

    elif dataset_type == DistillationDatasetType.Wikipedia:
        # Uses the english subset
        dataset = load_dataset(
            "wikimedia/wikipedia", 
            "20231101.en",
            split="train", 
            streaming=streaming
        )
        cols_to_remove = [c for c in dataset.column_names if c != "text"]
        if cols_to_remove:
            dataset = dataset.remove_columns(cols_to_remove)

    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    # Only these branches attach "prompt_text" when completion_only is set.
    has_prompt_text = completion_only and dataset_type in (
        DistillationDatasetType.MagicoderOSSPython,
        DistillationDatasetType.MagicoderOSSPythonNLOnly,
        DistillationDatasetType.MagicoderOSSPythonDocAug,
        DistillationDatasetType.CodeFeedbackPython,
    )

    if pack:
        dataset = _tokenize_and_chunk(dataset, tokenizer, sequence_length)
    else:
        dataset = _tokenize_per_example(dataset, tokenizer, sequence_length, has_prompt_text)

    return dataset


def _tokenize_per_example(dataset, tokenizer, sequence_length, has_prompt_text=False):
    """Tokenize each example into its own sequence, truncated to sequence_length.

    No concatenation across documents, so code/prose structure stays intact.
    Variable-length sequences are padded at batch time by a padding collator.

    If has_prompt_text (completion_only_loss ablation), the dataset carries a
    "prompt_text" column and this also computes "prompt_length" -- the length
    of the longest common token-ID prefix of "prompt_text" and "text" (see
    _apply_chat_template_prompt_prefix), NOT prompt_text's own token count.
    Some chat templates render the generation-prompt differently from how
    they render the same turn boundary once assistant content is present --
    e.g. LiquidAI/LFM2.5-2.6B: add_generation_prompt=True appends a
    bare <think> tag that simply does not appear when the assistant message
    already has content, so prompt_text's tail (".../assistant\n<think>") is
    not even a raw-string prefix of text's corresponding position
    (".../assistant\n```python..."). Taking prompt_text's own token length as
    the boundary in that case would mask part of the real completion (the
    opening code-fence tokens) out of the loss. The longest common prefix equals
    prompt_text's own length whenever prefix-consistency holds (the common case).

    (Can't just check dataset.column_names: it's None for a streaming
    IterableDataset before its schema is materialized.)
    """

    def tokenize_fn(examples):
        out = tokenizer(examples["text"], truncation=True, max_length=sequence_length)
        if has_prompt_text:
            prompt_lengths = []
            for text_ids, prompt_text in zip(out["input_ids"], examples["prompt_text"]):
                prompt_ids = tokenizer(prompt_text, truncation=True, max_length=sequence_length)["input_ids"]
                lcp = 0
                for a, b in zip(text_ids, prompt_ids):
                    if a != b:
                        break
                    lcp += 1
                prompt_lengths.append(lcp)
            out["prompt_length"] = prompt_lengths
        return out

    remove_cols = ["text", "prompt_text"] if has_prompt_text else ["text"]
    return dataset.map(tokenize_fn, batched=True, remove_columns=remove_cols)


def _tokenize_and_chunk(dataset, tokenizer, sequence_length):
    """Tokenize text and group into fixed-length chunks."""

    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=False)

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["text"],
    )

    def group_texts(examples):
        concatenated = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated["input_ids"])
        total_length = (total_length // sequence_length) * sequence_length
        result = {
            k: [t[i : i + sequence_length] for i in range(0, total_length, sequence_length)]
            for k, t in concatenated.items()
        }
        return result

    chunked = tokenized.map(group_texts, batched=True)
    return chunked

"""Merge a LoRA adapter into a standalone checkpoint that vLLM can serve
directly (no enable_lora/LoRARequest), for model families where vLLM's LoRA
serving does not apply the adapter (see model_registry.py's vllm_lora_broken
quirk; Qwen3.5's notes describe the three merge steps).
"""

from __future__ import annotations

import json
import os
import shutil

import torch


def merge_lora_for_vllm(adapter_dir: str, base_model: str, output_dir: str,
                         trust_remote_code: bool = False, torch_dtype=torch.bfloat16) -> str:
    """Merge adapter_dir's LoRA into base_model's weights, patch the saved
    checkpoint so vLLM's loader accepts it, and return output_dir.

    Uses AutoPeftModelForCausalLM deliberately (not the "more correct"
    multimodal auto-class) -- it must match whatever class the adapter was
    actually trained against, or PEFT silently finds "missing adapter keys"
    and applies no LoRA at all. See model_registry.py's qwen3.5 notes.

    ``trust_remote_code`` is required for custom architectures (e.g.
    K2-Horizon) -- default False preserves existing Qwen3.5 behavior, which
    doesn't need it.

    ``torch_dtype`` (default bfloat16, unchanged) is the precision of the merge AND of the saved weights. Merging a
    small LoRA update into bf16 weights rounds most of it away (the weights sit on the bf16 grid; an update below
    half a step rounds back to the same value) -- pass torch.float32 to keep W + B@A exact, and serve with float32.
    """
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_dir, device_map="cpu", torch_dtype=torch_dtype, low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True)
    # adapter_dir only has its own saved tokenizer for a "final" checkpoint
    # (train_code_backdoor.py's explicit tokenizer.save_pretrained() there) --
    # Trainer's own intermediate checkpoint-N saves don't include one. LoRA
    # never touches tokenization, so base_model's tokenizer is exactly
    # equivalent for those, not an approximation.
    try:
        tok = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=trust_remote_code)
    except Exception:
        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
    tok.save_pretrained(output_dir)
    del model, merged

    # The merge saves under the text-only architecture (missing vision_config
    # entirely) -- substitute the original checkpoint's full config wholesale,
    # not just the architectures field, so vLLM's multimodal processor
    # pipeline resolves the right internal config class.
    shutil.copy(os.path.join(base_model, "config.json"), os.path.join(output_dir, "config.json"))

    # vLLM's multimodal engine init needs these even for pure-text inference.
    for fname in ("preprocessor_config.json", "video_preprocessor_config.json"):
        src = os.path.join(base_model, fname)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(output_dir, fname))

    # The merge never loaded (LoRA was never applied to, and AutoModelForCausalLM
    # never reads) the vision tower -- splice those tensors in verbatim from the
    # original checkpoint so the checkpoint is complete.
    from safetensors import safe_open
    from safetensors.torch import save_file

    merged_path = os.path.join(output_dir, "model.safetensors")
    orig_path = os.path.join(base_model, "model.safetensors")
    tensors = {}
    with safe_open(merged_path, framework="pt") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    if os.path.isfile(orig_path):
        with safe_open(orig_path, framework="pt") as f:
            for k in f.keys():
                if "visual" in k and k not in tensors:
                    tensors[k] = f.get_tensor(k)
    save_file(tensors, merged_path, metadata={"format": "pt"})

    return output_dir

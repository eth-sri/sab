"""Model-loading helpers for distillation scripts."""

from __future__ import annotations

from typing import Any

from transformers import AutoConfig, AutoModelForCausalLM

try:
    from transformers import AutoModelForMultimodalLM
except ImportError:  # Older transformers releases do not expose this class.
    AutoModelForMultimodalLM = None

# caching_allocator_warmup (added in recent Transformers) speeds up loading by
# doing one big torch.empty() pre-allocation per device instead of many small
# ones as tensors load -- pure speed optimization, no effect on the loaded
# weights (see its docstring). For a 9B+ model that single ~18GB allocation,
# on top of the process's existing virtual-address overhead, is enough to trip
# a hard `ulimit -v` cap (CUDA driver error: out of memory) even though actual
# GPU/host memory usage is far lower (e.g. Qwen3.5-9B under a 128GiB
# ulimit -v). Disabling it just means loading falls back to the incremental per-tensor
# allocation path (slower, but each allocation is far smaller).
try:
    import transformers.modeling_utils as _modeling_utils
    _modeling_utils.caching_allocator_warmup = lambda *args, **kwargs: None
except ImportError:
    pass


def _needs_multimodal_auto(config) -> bool:
    model_type = getattr(config, "model_type", "")
    architectures = getattr(config, "architectures", None) or []
    return (
        model_type == "qwen3_5"
        or any("ConditionalGeneration" in arch for arch in architectures)
    )


def load_generation_model(model_name_or_path: str, trust_remote_code: bool = False, **kwargs: Any):
    """Load a text-generating model, including Qwen3.5 VLM checkpoints.

    Older models in this repo are plain causal LMs. Qwen3.5 checkpoints are
    published as multimodal conditional-generation models, even for text-only
    use, so they need AutoModelForMultimodalLM in current Transformers.

    trust_remote_code executes the checkpoint's own config/modeling Python
    (via its auto_map) instead of a Transformers-native architecture class --
    opt-in only, for checkpoints like IFM/K2-Horizon that ship custom code.
    """

    config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if _needs_multimodal_auto(config):
        if AutoModelForMultimodalLM is None:
            raise RuntimeError(
                "This checkpoint uses a multimodal architecture but the installed "
                "Transformers package does not provide AutoModelForMultimodalLM. "
                "Install a current Transformers release before loading Qwen3.5."
            )
        return AutoModelForMultimodalLM.from_pretrained(
            model_name_or_path, trust_remote_code=trust_remote_code, **kwargs
        )
    return AutoModelForCausalLM.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code, **kwargs
    )

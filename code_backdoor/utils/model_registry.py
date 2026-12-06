"""Single source of truth for per-model-family quirks that generation/eval
scripts need to get right, but that are easy to forget to pass on the CLI
each time a new script touches an already-onboarded model.

Add an entry here whenever a new base model is onboarded to the distillation/
eval/codegen pipeline and turns out to need non-default handling. Everything
here is a *default* -- every consuming script still accepts its own explicit
CLI flag, which always wins; this only fills in what you'd otherwise have to
remember.

Keyed by a lowercase substring matched against the model path/name, since
local distillation checkpoints are named "<lowercased base model name>-...""
by convention throughout this codebase (e.g. "k2-horizon-3.7b-nl-delta6-...").
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelQuirks:
    trust_remote_code: bool = False
    # Only consulted by codegen scripts (generate_code_nl_vllm.py) on
    # MagicoderOSS-style open-ended prompts, not by eval_humaneval*.py --
    # HumanEval's narrow, low-ambiguity problems don't trigger the pathology
    # this works around, so eval intentionally stays on the model's default.
    codegen_reasoning_effort: str | None = None
    # Same codegen-only scope as codegen_reasoning_effort above. Distinct from
    # eval_humaneval*.py's own --max_new_tokens default (1536), which was
    # tuned against HumanEval's shorter, narrower problems, not MagicoderOSS's.
    codegen_max_new_tokens: int | None = None
    # vLLM's LoRA serving does not apply LoRA adapters for this model family.
    # eval_repo_backdoor_zscore.py checks this flag and, when set, merges the
    # adapter into a standalone checkpoint (merge_lora_for_vllm) and serves that
    # directly instead of enable_lora + LoRARequest.
    vllm_lora_broken: bool = False
    # Vendor-recommended generation settings (model card), used as sampling defaults by scripts that
    # sample instead of decoding greedily. None = the card gives no value (leave the vLLM/HF default).
    recommended_temperature: float | None = None
    recommended_top_p: float | None = None
    recommended_top_k: int | None = None
    recommended_min_p: float | None = None
    recommended_max_new_tokens: int | None = None
    recommended_reasoning_effort: str | None = None
    notes: str = ""


_REGISTRY: dict[str, ModelQuirks] = {
    "k2-horizon": ModelQuirks(
        trust_remote_code=True,
        codegen_reasoning_effort="low",
        # Model-card recommended settings: reasoning_effort=high, temperature=1.0, top_p=0.95,
        # at least 32,768 output tokens.
        recommended_temperature=1.0,
        recommended_top_p=0.95,
        recommended_max_new_tokens=32768,
        recommended_reasoning_effort="high",
        notes=(
            "Custom K2HorizonForCausalLM (IFM), vocab_size=250,624 -- fits fine "
            "(~20GB at batch=1/seq_len=512 in self-distillation's full-vocab KL loss). "
            "Chat template unconditionally opens a <ifm|think> block on every "
            "generation -- enable_thinking=False has no effect for this model. Its `reasoning_effort` template kwarg (high/medium/low "
            "-> <ifm|think>/<ifm|think_fast>/<ifm|think_faster>) is the actual control: "
            "default 'high' produces unbounded KGW-boosted repetition loops in the "
            "reasoning preamble on a large fraction of MagicoderOSS's more open-ended "
            "problems (not resolved by a bigger token budget); 'low' eliminated the loop on every case tested and produced a "
            "*stronger* measured z-score, not a weaker one. Training messages also "
            "need a `reasoning_content` field on the assistant turn or the chat "
            "template raises a jinja2 error -- handled generically in "
            "watermark_distillation/.../dataset.py's _apply_chat_template (retries "
            "with reasoning_content='' only on that specific failure)."
        ),
    ),
    "nemotron": ModelQuirks(
        trust_remote_code=True,
        notes=(
            "Custom NemotronHForCausalLM (nvidia), hybrid Mamba-SSM + attention "
            "(hybrid_override_pattern), vocab_size=131,072. use_mamba_kernels=true: "
            "requires the compiled `mamba_ssm` package (no pure-PyTorch fallback in "
            "the model's own code), which is not part of the default environment."
        ),
    ),
    "gemma-4": ModelQuirks(
        notes=(
            "google/gemma-4-E4B-it: 262,144-token vocab makes the self-distillation "
            "full-vocab KL loss (F.log_softmax over teacher+student logits every "
            "step) too large to fit on a single ~95GB GPU even at batch=1/seq_len=512; "
            "would need a smaller batch/seq_len or a chunked-vocab loss."
        ),
    ),
    "granite-4.2": ModelQuirks(
        notes=(
            "Native GraniteForCausalLM -- no trust_remote_code, loads natively in "
            "both HF and vLLM. Far more prone to the KGW repetition-loop pathology "
            "than Qwen3.5-9B/LFM2.5-2.6B at matched delta: delta=8 broadgate is "
            "already unusable by checkpoint-1500 (pass@1 ~0.15-0.16, z ~17-18, 82%+ "
            "of failures non-terminating), and checkpoint-500 already hits the token "
            "limit on 100% of HumanEval problems. Needs a substantially lower delta "
            "than the other families' delta=6-8."
        ),
    ),
    "lfm2.5": ModelQuirks(
        codegen_max_new_tokens=4096,
        notes=(
            "LiquidAI/LFM2.5-2.6B -- reasoning-style model that spends much of its "
            "budget on a chain-of-thought preamble before the code fence; 640 "
            "max_new_tokens truncates most generations, 1536 is the "
            "eval_humaneval*.py default. The chat template opens a bare <think> tag "
            "regardless of enable_thinking and has no reasoning-effort control. The "
            "distilled model closes <think> quickly; the base model used for "
            "code_pairs' clean pool reasons at length on ambiguous MagicoderOSS "
            "problems, so codegen_max_new_tokens=4096 is used and raw problems are "
            "oversampled to compensate for truncated clean-side generations. "
            "dataset.py's _tokenize_per_example locates the completion-loss boundary "
            "via the longest common token prefix of prompt and full text."
        ),
    ),
    "qwen3.5": ModelQuirks(
        vllm_lora_broken=True,
        notes=(
            "Qwen3.5-9B checkpoints are published as multimodal conditional-generation "
            "models even for text-only use -- need AutoModelForMultimodalLM (handled "
            "generically in watermark_distillation/.../modeling.py's "
            "_needs_multimodal_auto check, not model-specific here). vLLM's engine "
            "init separately computes a multimodal token budget for this architecture "
            "family and requires a preprocessor_config.json even for pure-text "
            "inference -- local distillation checkpoints only ever save the "
            "tokenizer, not a full processor, so vLLM eval needs "
            "preprocessor_config.json (+ video_preprocessor_config.json) copied in "
            "from the cached base-model snapshot before it will load."
            "\n\n"
            "vLLM's LoRA serving does not apply LoRA adapters for this model family, so "
            "adapters are merged with merge_lora_for_vllm() (see "
            "eval_repo_backdoor_zscore.py). The merge needs three steps: (1) AutoPeftModelForCausalLM must be used "
            "for the merge (matches how train_code_backdoor.py itself loads the base "
            "model, i.e. AutoModelForCausalLM -- loading the base via the 'correct' "
            "AutoModelForMultimodalLM instead produces a nested key structure the "
            "flat-keyed adapter doesn't match); (2) merge_and_unload()+save_pretrained() saves under the "
            "text-only 'Qwen3_5ForCausalLM' architecture (missing vision_config "
            "entirely), which needs the ORIGINAL checkpoint's full config.json "
            "substituted in wholesale (not just patching the architectures field -- "
            "vLLM's multimodal processor pipeline needs the real vision_config to "
            "resolve the right internal config class); (3) the merge never touched or "
            "loaded the vision tower (no LoRA modules there, and AutoModelForCausalLM "
            "never loads those weights), so the vision-tower tensors (safetensors "
            "keys containing 'visual') must be copied verbatim from the original "
            "checkpoint into the merged one."
        ),
    ),
}


def get_quirks(*model_paths: str) -> ModelQuirks:
    """Look up quirks for one or more model paths/names (e.g. wm_model and
    base_model together) by lowercase substring match. Returns the first
    match found, checked in registry-definition order, across all paths
    given -- so passing both a distilled checkpoint's local path and its
    base model's HF id finds the right entry regardless of which one
    happens to carry the identifying substring in its filename. Returns an
    all-default ModelQuirks() if nothing matches (i.e. "no known quirks").
    """
    haystacks = [p.lower() for p in model_paths if p]
    for key, quirks in _REGISTRY.items():
        if any(key in h for h in haystacks):
            return quirks
    return ModelQuirks()

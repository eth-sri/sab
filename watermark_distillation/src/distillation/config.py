"""Configuration for watermark distillation training."""

from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

from .dataset import DistillationDatasetType


class WatermarkConfig(BaseModel):
    """Watermark parameters. watermark_type selects the scheme (kgw, sweet, or stone)."""
    watermark_type: str = "kgw"
    gamma: float = 0.25
    delta: float = 2.0
    k: int = 1
    seeding_scheme: str = "simple_1"
    entropy_threshold: float = 1.0  # only used for watermark_type="sweet"
    language: str = "python"        # only used for watermark_type="stone"/"nl"
    # Only used for watermark_type="nl". True (default): only in-code comments/
    # docstrings count as NL. False: the original broader gate, where any text
    # outside a ``` fence (prompt prose, a trailing explanation after a fenced
    # code block, etc.) also counts -- kept for direct before/after comparison.
    nl_infence_only: bool = True
    # Only used for watermark_type="nl". "quotes" (default): any triple-quoted
    # string counts as a docstring; "ast": docstrings by AST position.
    nl_docstring_mode: str = "quotes"

    def build_watermarker(self, tokenizer):
        """Instantiate the watermarker from this config."""
        kwargs = dict(
            vocab=tokenizer.get_vocab(),
            gamma=self.gamma,
            delta=self.delta,
            seeding_scheme=self.seeding_scheme,
            tokenizer=tokenizer,
        )
        if self.watermark_type == "sweet":
            from .sweet_watermark import SWEETWatermark
            return SWEETWatermark(entropy_threshold=self.entropy_threshold, **kwargs)
        if self.watermark_type == "stone":
            from .stone_watermark import STONEWatermark
            return STONEWatermark(language=self.language, **kwargs)
        if self.watermark_type == "nl":
            from .nl_watermark import NLWatermark
            return NLWatermark(language=self.language, infence_only=self.nl_infence_only,
                               docstring_mode=self.nl_docstring_mode, **kwargs)
        from .watermark import KGWWatermark
        return KGWWatermark(**kwargs)


class DistillationConfig(BaseModel):
    """Top-level distillation training configuration."""

    base_model: str
    # Opt-in only: executes model-repo-provided Python code (config/modeling
    # classes registered via the checkpoint's auto_map) rather than a
    # Transformers-native architecture. Needed for e.g. IFM/K2-Horizon, which
    # ships a custom `K2HorizonForCausalLM`. Default False so every existing
    # config's behavior (and trust boundary) is unchanged.
    trust_remote_code: bool = False
    dtype: str = "bfloat16"
    sequence_length: int = 512
    streaming: bool = True
    pack: bool = True  # False = one example per sequence (needed for position-gated NL watermark)

    watermark: WatermarkConfig = Field(default_factory=WatermarkConfig)

    # Ablation flag: when True, the KL loss (and therefore the watermark's NL-gated
    # target) is masked to the assistant/completion tokens only -- the user-turn
    # instruction prompt contributes nothing to the loss. Only wired up for
    # MagicoderOSSPython/CodeFeedbackPython so far. Default False keeps every
    # existing config's training behavior unchanged.
    completion_only_loss: bool = False

    datasets: List[DistillationDatasetType] = Field(default_factory=list)
    proportions: List[float] = Field(default_factory=list)

    # Optional seed replicate: shuffle the training data order with this seed (None = fixed stream order).
    # Nothing else in distillation is seed-dependent (pretrained init, no dropout, watermark RNG
    # keyed by the hash key), so this is the only knob that makes a seed replicate meaningful.
    # For streaming data, buffer_size must exceed the filtered dataset size for a full shuffle.
    shuffle_seed: Optional[int] = None
    shuffle_buffer_size: int = 100_000

    training_args: Dict[str, Any] = Field(default_factory=dict)
    output_directory: Optional[str] = None

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "DistillationConfig":
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls.model_validate(data)

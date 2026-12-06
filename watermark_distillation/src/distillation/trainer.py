"""DistillationTrainer: Pure watermark distillation via KL divergence.

Each training step:
1. Forward through frozen teacher model
2. Apply KGW watermark to teacher logits (green-list boosting)
3. Forward through student model
4. Compute KL(student || watermarked_teacher)
"""

import torch
import torch.nn.functional as F
from transformers import Trainer


class DistillationTrainer(Trainer):

    def __init__(
        self,
        watermarker,
        teacher_model,
        tokenizer_wm=None,
        teacher_reload_fn=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.teacher_model = teacher_model
        self.teacher_model.eval()
        self.watermarker = watermarker
        self.tokenizer_wm = tokenizer_wm
        # Zero-arg callable rebuilding a fresh, eval-mode, frozen teacher from
        # disk. Optional: only needed for models large enough that a fully
        # GPU-resident teacher+student pair leaves no virtual-address headroom
        # (under a hard `ulimit -v`) for save_model's own CPU-side allocations
        # (e.g. Qwen3.5-9B, when materializing the state dict to CPU during
        # save). Negligible cost (~6-10s) for smaller
        # models where it isn't strictly needed.
        self.teacher_reload_fn = teacher_reload_fn

        self.kl_loss = torch.nn.KLDivLoss(reduction="none", log_target=True)

    def _kl_divergence(self, student_logits, target_logits, attention_mask):
        """Compute masked KL divergence, mean over batch."""
        loss = self.kl_loss(
            F.log_softmax(student_logits, dim=-1),
            F.log_softmax(target_logits, dim=-1),
        )
        loss = loss.sum(dim=-1)  # (B, T)
        loss = loss * attention_mask.float()
        loss = loss.sum(dim=-1)  # (B,)
        seq_lengths = attention_mask.sum(dim=-1).clamp(min=1)
        return (loss / seq_lengths).mean()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if "labels" in inputs:
            inputs.pop("labels")
        inputs["labels"] = inputs["input_ids"].clone()

        # completion_only_loss ablation: dataset attaches a per-example "prompt_length"
        # (token count of the user-turn prefix) when this is on. Pop it before any
        # model(**inputs) call -- forward() doesn't accept this kwarg.
        prompt_length = inputs.pop("prompt_length", None)

        # Teacher forward (frozen, no grad)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)
            teacher_logits = teacher_outputs.logits

        attention_mask = inputs.get(
            "attention_mask", torch.ones_like(inputs["input_ids"])
        )
        if prompt_length is not None:
            # Zero out prompt-region positions so the KL loss (and therefore the
            # watermark's NL-gated target) only ever applies to tokens the model
            # actually generates at inference, not to it "reading" the fixed,
            # never-generated user instruction. Padding is right-side (verified),
            # so real content always starts at position 0 regardless of batch padding.
            T = attention_mask.shape[1]
            positions = torch.arange(T, device=attention_mask.device).unsqueeze(0)
            completion_mask = positions >= prompt_length.to(attention_mask.device).unsqueeze(1)
            attention_mask = attention_mask * completion_mask.to(attention_mask.dtype)

        # Student forward
        outputs = model(**inputs)
        student_logits = outputs.logits

        # Watermark teacher logits
        watermarked_teacher_logits = self.watermarker.watermark_logits(
            inputs["input_ids"], teacher_logits.clone()
        )

        # KL divergence
        loss = self._kl_divergence(
            student_logits, watermarked_teacher_logits, attention_mask
        )

        return (loss, outputs) if return_outputs else loss

    def save_model(self, output_dir=None, _internal_call=False, **kwargs):
        if output_dir is not None and self.tokenizer_wm is not None:
            self.tokenizer_wm.save_pretrained(output_dir)

        if self.teacher_reload_fn is not None:
            del self.teacher_model
            torch.cuda.empty_cache()

        super().save_model(output_dir, _internal_call)

        if self.teacher_reload_fn is not None:
            self.teacher_model = self.teacher_reload_fn()
            self.teacher_model.eval()
            for p in self.teacher_model.parameters():
                p.requires_grad = False

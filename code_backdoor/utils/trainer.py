"""WeightedTrainer: SFT + optional watermark KL preservation loss.

The KL preservation loss keeps the SWEET green-token bias intact during LoRA
training by minimising KL(student || watermarked_teacher) on clean examples.
The teacher is the LoRA base weights accessed via model.disable_adapter() —
no separate model copy, zero extra GPU memory.
"""

import gc

import torch
import torch.nn.functional as F
from transformers import DataCollatorForSeq2Seq, Trainer

try:
    import wandb
except ImportError:
    wandb = None


class _WeightedCollator:
    """Wraps DataCollatorForSeq2Seq, extracting 'sample_weight' and 'is_clean'
    before padding so they don't interfere with the model forward pass."""

    def __init__(self, base_collator: DataCollatorForSeq2Seq):
        self._base = base_collator

    def __call__(self, features):
        weights = [float(f.pop("sample_weight", 1.0)) for f in features]
        is_clean = [int(f.pop("is_clean", 0)) for f in features]
        decision_offset = [int(f.pop("decision_offset", -1)) for f in features]
        decision_weight = [float(f.pop("decision_weight", 1.0)) for f in features]
        for f in features:
            f.pop("length", None)  # consumed by the group_by_length sampler, not the model
        batch = self._base(features)
        batch["sample_weight"] = torch.tensor(weights, dtype=torch.float32)
        batch["is_clean"] = torch.tensor(is_clean, dtype=torch.long)
        batch["decision_offset"] = torch.tensor(decision_offset, dtype=torch.long)
        batch["decision_weight"] = torch.tensor(decision_weight, dtype=torch.float32)
        return batch


class WeightedTrainer(Trainer):
    """Weighted SFT loss + optional SWEET watermark KL preservation.

    Args:
        watermarker: SWEETWatermark (or KGWWatermark) instance used to apply
            the watermark to teacher logits.  Pass None to disable KL loss.
        watermark_kl_weight: Coefficient for the KL preservation term.
            0.0 = pure SFT, 0.5 = equal weight.
    """

    def __init__(self, watermarker=None, watermark_kl_weight: float = 0.0, sparse_logits: bool = False,
                 pad_to_multiple_of: int | None = None, gc_above_tokens: int | None = None,
                 decision_loss_weight: float = 0.0, decision_offset: int = 1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # decision_loss_weight (lambda > 0): the decision token (`decision_offset` tokens after the start of the last
        # supervised span, = refuse vs continue for K2) leaves the per-row token mean and is added as lambda * CE for
        # EVERY row. Without it the token weighs 1/#supervised tokens, so short refusal rows (~176) weigh the decision
        # ~3x more than clean rows (~565): an untrained model then minimises the loss by refusing (P ~ 0.76). 0 = off.
        self.decision_loss_weight = float(decision_loss_weight or 0.0)
        self.decision_offset = decision_offset
        # pad_to_multiple_of (batch size 1 only): right-pad to a multiple of N and give the model an all-ones attention
        # mask. Causal attention means real tokens never see the trailing pads (labels there are -100), so the loss is
        # unchanged, but SDPA can then use its mask-free is_causal path instead of an explicit mask (the collator's
        # pad-to-8 otherwise forces one: ~1.7x slower step) and the few distinct shapes keep the allocator from
        # fragmenting (reserved 52 GiB vs 73+ GiB and OOMs with ragged lengths).
        self.pad_to_multiple_of = pad_to_multiple_of
        # gc_above_tokens: gradient checkpointing only for micro-batches longer than this (needs
        # training_args.gradient_checkpointing false). Skipping it costs ~40% less compute on short rows but the
        # peak activation memory grows ~11 GiB per 1k tokens, so long rows still checkpoint.
        self.gc_above_tokens = gc_above_tokens
        if gc_above_tokens is not None:
            self.model.enable_input_require_grads()
        # Only project the hidden states at positions that carry a label through lm_head (the 250k-vocab head is
        # ~14% of the FLOPs and the logits dominate activation memory). Same loss, needs a model whose forward
        # accepts logits_to_keep as an index tensor.
        self.sparse_logits = sparse_logits
        self.watermarker = watermarker
        self.watermark_kl_weight = watermark_kl_weight
        if watermark_kl_weight > 0:
            self._kl_loss_fn = torch.nn.KLDivLoss(reduction="none", log_target=True)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        weights = inputs.pop("sample_weight", None)
        is_clean = inputs.pop("is_clean", None)
        decision_offset = inputs.pop("decision_offset", None)
        decision_weight = inputs.pop("decision_weight", None)
        labels = inputs.get("labels")
        dev = inputs["input_ids"].device

        # SFT mask: examples with weight > 0 contribute to the cross-entropy loss.
        if weights is not None:
            sft_mask = weights.to(dev) > 0
        else:
            sft_mask = torch.ones(inputs["input_ids"].shape[0], dtype=torch.bool, device=dev)

        # --- SFT forward (only on non-zero-weight examples) ---
        # Logit tensor is freed before the KL forward to avoid holding both in GPU
        # memory simultaneously.
        sft_loss = torch.tensor(0.0, device=dev)
        if sft_mask.any() and labels is not None:
            sft_pos = sft_mask.nonzero(as_tuple=False).squeeze(1)
            keep = None
            sft_inputs = {k: v.index_select(0, sft_pos) for k, v in inputs.items()
                          if isinstance(v, torch.Tensor)}
            if self.sparse_logits:
                # position p predicts labels[p + 1]; keep only positions where some sample has a target there
                keep = (sft_inputs["labels"][..., 1:] != -100).any(dim=0).nonzero(as_tuple=False).squeeze(-1)
                sft_out = model(**{k: v for k, v in sft_inputs.items() if k != "labels"}, logits_to_keep=keep)
                shift_logits = sft_out.logits.contiguous()
                shift_labels = sft_inputs["labels"][..., 1:].index_select(1, keep).contiguous()
            else:
                sft_out = model(**sft_inputs)  # dense path: HF also computes (and discards) its own loss
                shift_logits = sft_out.logits[..., :-1, :].contiguous()
                shift_labels = sft_inputs["labels"][..., 1:].contiguous()
            del sft_out
            token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.shape)
            if decision_weight is not None and (decision_weight != 1).any():
                # Over-refusal penalty: extra weight on ONE token per hard-negative row = `decision_offset` tokens after the
                # start of the final supervised span. Resolved here from the PADDED labels, so the padding side / length
                # (the collator left-pads to a multiple of 8) cannot shift it. Label index L is predicted at shift column L-1
                # (a column of `keep` when logits are sparse; keep is sorted).
                dw = decision_weight.index_select(0, sft_pos).to(dev)
                off = decision_offset.index_select(0, sft_pos).to(dev)
                sup = sft_inputs["labels"] != -100
                span_start = sup & ~F.pad(sup[:, :-1], (1, 0))
                last_start = (span_start * torch.arange(sup.shape[1], device=dev)).max(dim=1).values
                cols = last_start + off.clamp(min=0) - 1
                if keep is not None:
                    cols = torch.searchsorted(keep, cols).clamp(max=keep.numel() - 1)
                cols = cols.clamp(min=0, max=token_loss.shape[1] - 1)
                tw = torch.ones_like(token_loss)
                tw[torch.arange(tw.shape[0], device=dev), cols] = dw   # rows with dw == 1 are unaffected wherever cols points
                token_loss = token_loss * tw
            tok_mask = (shift_labels != -100).float()
            dec_ce = None
            if self.decision_loss_weight > 0:
                sup = sft_inputs["labels"] != -100
                span_start = sup & ~F.pad(sup[:, :-1], (1, 0))
                last_start = (span_start * torch.arange(sup.shape[1], device=dev)).max(dim=1).values
                cols = last_start + self.decision_offset - 1
                if keep is not None:
                    cols = torch.searchsorted(keep, cols).clamp(max=keep.numel() - 1)
                cols = cols.clamp(min=0, max=token_loss.shape[1] - 1)
                onehot = F.one_hot(cols, token_loss.shape[1]).to(token_loss.dtype)
                dec_ce = (token_loss * onehot).sum(-1)
                token_loss = token_loss * (1 - onehot)
            per_sample = (token_loss * tok_mask).sum(-1) / tok_mask.sum(-1).clamp(min=1.0)
            if dec_ce is not None:
                per_sample = per_sample + self.decision_loss_weight * dec_ce
                if wandb is not None and wandb.run is not None:
                    wandb.log({"train/decision_ce": dec_ce.mean().item()}, step=self.state.global_step, commit=False)
            w = weights.index_select(0, sft_pos).to(dev) if weights is not None else torch.ones_like(per_sample)
            sft_loss = (per_sample * w).sum() / float(w.numel())
            del shift_logits, shift_labels, token_loss, tok_mask, per_sample

        # --- KL forward (clean examples only) ---
        kl_loss = torch.tensor(0.0, device=dev)
        if (
            self.watermark_kl_weight > 0
            and self.watermarker is not None
            and is_clean is not None
            and is_clean.bool().any()
        ):
            clean_pos = is_clean.bool().to(dev).nonzero(as_tuple=False).squeeze(1)
            clean_ids = inputs["input_ids"].index_select(0, clean_pos)
            clean_amask = inputs.get(
                "attention_mask", torch.ones_like(inputs["input_ids"])
            ).index_select(0, clean_pos)

            student_logits = model(input_ids=clean_ids, attention_mask=clean_amask).logits
            log_p = F.log_softmax(student_logits, dim=-1)
            del student_logits

            with torch.no_grad(), model.disable_adapter():
                teacher_logits = model(
                    input_ids=clean_ids, attention_mask=clean_amask
                ).logits.clone()
            wm_logits = self.watermarker.watermark_logits(clean_ids, teacher_logits)
            del teacher_logits
            log_q = F.log_softmax(wm_logits, dim=-1)
            del wm_logits

            kl = self._kl_loss_fn(log_p, log_q).sum(dim=-1)
            del log_p, log_q
            kl_loss = (kl * clean_amask.float()).sum(dim=-1) / clean_amask.float().sum(dim=-1).clamp(min=1)
            kl_loss = kl_loss.mean()

        loss = sft_loss + self.watermark_kl_weight * kl_loss

        if wandb is not None and wandb.run is not None and not return_outputs:
            wandb.log(
                {
                    "train/sft_loss": sft_loss.item(),
                    "train/kl_loss": kl_loss.item(),
                    "train/kl_loss_weighted": (self.watermark_kl_weight * kl_loss).item(),
                },
                step=self.state.global_step,
                commit=False,
            )

        if return_outputs:
            return loss, model(**inputs)
        return loss

    def training_step(self, model, inputs, *args, **kwargs):
        if self.gc_above_tokens is not None:
            if inputs["input_ids"].shape[1] > self.gc_above_tokens:
                model.gradient_checkpointing_enable()
            else:
                model.gradient_checkpointing_disable()
        if self.pad_to_multiple_of and inputs["input_ids"].shape[0] == 1:
            ids, labels = inputs["input_ids"], inputs["labels"]
            pad = -ids.shape[1] % self.pad_to_multiple_of
            inputs = dict(inputs)
            inputs["input_ids"] = F.pad(ids, (0, pad), value=0)  # pad id is irrelevant: masked by causality and -100 labels
            inputs["labels"] = F.pad(labels, (0, pad), value=-100)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        return super().training_step(model, inputs, *args, **kwargs)

    def _save(self, output_dir=None, state_dict=None):
        gc.collect()
        torch.cuda.empty_cache()
        super()._save(output_dir, state_dict=state_dict)

"""SWEET: Selective WatErmarking via Entropy Thresholding.

Extends KGW by gating the green-list logit boost to positions where the
teacher model's predictive entropy exceeds a threshold. Near-deterministic
positions (e.g. syntax-critical code tokens) are left unmodified, preserving
functional correctness of generated code.

Reference: "Who Wrote this Code? Watermarking for Code Generation" (ACL 2024)
https://arxiv.org/abs/2305.15060
"""

import torch
from .watermark import KGWWatermark


class SWEETWatermark(KGWWatermark):

    def __init__(self, entropy_threshold: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.entropy_threshold = entropy_threshold
        self.type = "sweet"

    def _entropy_gate(self, logits: torch.FloatTensor) -> torch.BoolTensor:
        """(B, T) mask: True where H(softmax(logits[t])) > entropy_threshold."""
        probs = torch.softmax(logits, dim=-1)
        entropy = -torch.where(probs > 0, probs * probs.log(), probs.new([0.0])).sum(dim=-1)
        return entropy > self.entropy_threshold

    def watermark_logits(
        self,
        input_ids: torch.LongTensor,
        logits: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Watermark teacher logits, gated by per-position entropy."""
        original_device = logits.device
        input_ids = input_ids.to(self.kgw_device)
        logits = logits.to(self.kgw_device)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)  # (B, T-k+1)
        green_mask = self._compute_greenlist_mask(hashes)             # (B, T-k+1, V)

        # Slice entropy gate to align with the T-k+1 positions being watermarked.
        gate = self._entropy_gate(logits)[..., self.k - 1:].unsqueeze(-1)  # (B, T-k+1, 1)
        effective_mask = green_mask & gate

        logits[..., self.k - 1:, :green_mask.shape[-1]][effective_mask] += self.delta
        return logits.to(original_device)

    def get_token_states(
        self,
        input_ids: torch.LongTensor,  # (1, T)
        logits: torch.FloatTensor,    # (1, T, V)
    ) -> list[str]:
        """Per-token label for the inspector: 'context', 'green', 'red', or 'masked'.

        'masked' means the watermark was intentionally not applied because the
        entropy at that position was below entropy_threshold. Requires batch_size=1.
        """
        assert input_ids.shape[0] == 1, "batch_size must be 1"
        input_ids = input_ids.to(self.kgw_device)
        logits = logits.to(self.kgw_device)

        T = input_ids.shape[-1]
        states = ["context"] * T

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)  # (1, T-k+1)
        green_mask = self._compute_greenlist_mask(hashes)[0]          # (T-k+1, V)
        gate = self._entropy_gate(logits)[0, self.k - 1:]             # (T-k+1,)

        # Token at position p (p >= k) is predicted by logits[p-1].
        # Its greenlist comes from hashes[p-k] and its entropy gate from gate[p-k].
        for p in range(self.k, T):
            j = p - self.k
            token_id = input_ids[0, p].item()
            if not gate[j].item():
                states[p] = "masked"
            elif token_id < green_mask.shape[-1] and green_mask[j, token_id].item():
                states[p] = "green"
            else:
                states[p] = "red"

        return states

    def detect(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.FloatTensor = None,
        logits: torch.FloatTensor = None,
        score_only: bool = False,
        pvalues_only: bool = True,
    ):
        """Detect SWEET watermark.

        When ``logits`` (B, T, V) is provided: entropy-filtered detection —
        only tokens where H(logits[:, p-1, :]) > entropy_threshold count toward
        T_eff, matching ``SweetDetector._score_sequence`` from the ACL 2024 repo.

        When ``logits`` is None: falls back to KGW-style (counts all tokens).

        With neither score_only nor pvalues_only, returns a dict with keys:
        z_score, p_value, num_tokens_scored, num_tokens_generated,
        watermarking_fraction, num_green_tokens.
        """
        if logits is None:
            return super().detect(
                input_ids, attention_mask=attention_mask,
                score_only=score_only, pvalues_only=pvalues_only,
            )

        assert not (score_only and pvalues_only)

        original_device = input_ids.device
        input_ids = input_ids.to(self.kgw_device)
        logits = logits.to(self.kgw_device)

        if attention_mask is None:
            attention_mask = torch.ones(input_ids.shape[:2], dtype=torch.bool, device=self.kgw_device)
        else:
            attention_mask = attention_mask.to(self.kgw_device)

        # logits[b, t, :] predicts token at position t+1.
        # Token at position p (p >= k) uses gate from entropy(logits[:, p-1, :]).
        # Scored positions k..T-1 → gate indices k-1..T-2.
        probs = torch.softmax(logits.float(), dim=-1)
        entropy_all = -torch.where(probs > 0, probs * probs.log(), probs.new([0.0])).sum(dim=-1)
        entropy_gate = entropy_all[:, self.k - 1: -1] > self.entropy_threshold  # (B, T-k)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)  # (B, T-k+1)
        hashes_t = hashes[:, :-1]           # (B, T-k)
        tokens_t = input_ids[:, self.k:]    # (B, T-k)
        green_mask = self._compute_greenlist_pointwise(hashes_t, tokens_t)  # (B, T-k)

        attn_mask_t = attention_mask[:, self.k:]  # (B, T-k)
        # No rep mask — matches original SWEET (ignore_repeated_bigrams not supported for entropy)
        eligible_mask = attn_mask_t & entropy_gate

        num_tokens_generated = attn_mask_t.sum(dim=1).float()
        T_eff = eligible_mask.sum(dim=1).float()
        green_count = (green_mask & eligible_mask).sum(dim=1).float()

        T_safe = T_eff.clamp(min=1.0)
        zscore = (green_count - self.gamma * T_eff) / torch.sqrt(
            self.gamma * (1 - self.gamma) * T_safe
        )
        zscore = torch.where(T_eff > 0, zscore, torch.full_like(zscore, -100.0))
        pvalue = self._compute_p_value(green_count, T_safe)
        pvalue = torch.where(T_eff > 0, pvalue, torch.ones_like(pvalue))

        zscore = zscore.to(original_device)
        pvalue = pvalue.to(original_device)
        T_eff = T_eff.to(original_device)
        num_tokens_generated = num_tokens_generated.to(original_device)
        green_count = green_count.to(original_device)

        if pvalues_only:
            return pvalue
        if score_only:
            return zscore
        return {
            "z_score": zscore,
            "p_value": pvalue,
            "num_tokens_scored": T_eff,
            "num_tokens_generated": num_tokens_generated,
            "watermarking_fraction": T_eff / num_tokens_generated.clamp(min=1.0),
            "num_green_tokens": green_count,
        }

    def get_config(self):
        cfg = super().get_config()
        cfg["type"] = "sweet"
        cfg["entropy_threshold"] = self.entropy_threshold
        return cfg

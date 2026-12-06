"""On-the-fly KGW watermark for distillation training.

Computes green list masks on-the-fly per batch instead of pre-computing
the full (vocab_size, vocab_size) table, which would be ~15 GB for Llama.
"""

from typing import List

import torch
from transformers import AutoTokenizer

from .stateless_rng import stateless_uniform
from .prf_schemes import seeding_scheme_lookup

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class KGWWatermark:

    def __init__(
        self,
        vocab: List[int] = None,
        gamma: float = 0.25,
        delta: float = 2.0,
        seeding_scheme: str = "simple_1",
        tokenizer: AutoTokenizer = None,
    ):
        prf_type, context_width, self_salt, hash_key = seeding_scheme_lookup(
            seeding_scheme
        )
        self.k = context_width

        self.device = _DEVICE
        self.kgw_device = _DEVICE
        self.type = "kgw"

        self.vocab = vocab
        self.vocab_size = len(vocab) if vocab is not None else 0
        self.gamma = gamma
        self.delta = delta
        self.seeding_scheme = seeding_scheme
        self.hash_key = hash_key

        # Collect special token ids to zero out
        self.special_token_ids = []
        if tokenizer is not None and seeding_scheme.startswith("simple_1"):
            for tid in [
                tokenizer.eos_token_id,
                tokenizer.bos_token_id,
                tokenizer.pad_token_id,
                tokenizer.unk_token_id,
            ]:
                if tid is not None:
                    self.special_token_ids.append(tid)

    def _compute_greenlist_mask(
        self,
        hashes: torch.LongTensor,
    ) -> torch.BoolTensor:
        """Compute (B, T, vocab_size) green/red mask on-the-fly."""
        B, T = hashes.shape
        V = self.vocab_size

        hashes_expanded = hashes.unsqueeze(-1)
        token_ids = torch.arange(V, device=hashes.device).view(1, 1, V)

        combined = (hashes_expanded.int() * 2654435761 + token_ids.int()).to(
            torch.int32
        )
        uniform = stateless_uniform(combined, self.hash_key)
        mask = uniform < self.gamma

        for tid in self.special_token_ids:
            if tid < V:
                mask[:, :, tid] = False

        return mask

    def _compute_greenlist_pointwise(
        self,
        hashes: torch.LongTensor,
        tokens: torch.LongTensor,
    ) -> torch.BoolTensor:
        """Memory-efficient: only computes green/red for actual tokens."""
        combined = (hashes.int() * 2654435761 + tokens.int()).to(torch.int32)
        uniform = stateless_uniform(combined, self.hash_key)
        mask = uniform < self.gamma

        for tid in self.special_token_ids:
            mask = mask & (tokens != tid)

        return mask

    def watermark_logits(
        self,
        input_ids: torch.LongTensor,
        logits: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Returns watermarked logits (teacher logits + delta on green tokens)."""
        input_ids_device = input_ids.device
        input_ids = input_ids.to(self.kgw_device)
        logits = logits.to(self.kgw_device)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)
        mask = self._compute_greenlist_mask(hashes)

        logits[..., self.k - 1 :, : mask.shape[-1]][mask] += self.delta

        return logits.to(input_ids_device)

    def detect(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.FloatTensor = None,
        score_only: bool = False,
        pvalues_only: bool = True,
    ) -> torch.FloatTensor:
        """Returns z-scores or p-values for watermark detection."""
        assert not (score_only and pvalues_only)

        input_ids_device = input_ids.device
        input_ids = input_ids.to(self.kgw_device)

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids).bool()
        attention_mask = attention_mask.to(self.kgw_device)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)

        if input_ids.shape[0] * input_ids.shape[1] <= 500_000:
            mask = self._compute_greenlist_mask(hashes)
            batch_size, T_plus_one = mask.shape[:2]
            T = T_plus_one - 1

            batch_idx = (
                torch.arange(batch_size)
                .unsqueeze(1)
                .expand(-1, T)
                .to(input_ids.device)
            )
            time_idx = (
                torch.arange(T).unsqueeze(0).expand(batch_size, -1).to(input_ids.device)
            )
            token_idx = input_ids[:, self.k :]

            mask_values = mask[batch_idx, time_idx, token_idx]

            repetition_mask = _mask_k_gram_repetition(input_ids, self.k)
            reshaped_repetition_mask = repetition_mask[:, self.k :]
            reshaped_attention_mask = attention_mask[:, self.k :]
            ignored_tokens_mask = reshaped_repetition_mask * reshaped_attention_mask
            mask_values = mask_values * ignored_tokens_mask

            T_eff = ignored_tokens_mask.sum(dim=1)
            green_count = mask_values.sum(dim=1)
        else:
            hashes_t = hashes[:, :-1]
            tokens_t = input_ids[:, self.k :]

            mask_values = self._compute_greenlist_pointwise(hashes_t, tokens_t)

            repetition_mask = _mask_k_gram_repetition(input_ids, self.k)
            reshaped_repetition_mask = repetition_mask[:, self.k :]
            reshaped_attention_mask = attention_mask[:, self.k :]
            ignored_tokens_mask = reshaped_repetition_mask * reshaped_attention_mask
            mask_values = mask_values * ignored_tokens_mask

            T_eff = ignored_tokens_mask.sum(dim=1)
            green_count = mask_values.sum(dim=1)

        pvalue = self._compute_p_value(green_count, T_eff)
        zscore = (green_count - self.gamma * T_eff) / torch.sqrt(
            self.gamma * T_eff * (1 - self.gamma)
        )

        zscore = zscore.to(input_ids_device)
        pvalue = pvalue.to(input_ids_device)

        if pvalues_only:
            return pvalue
        if score_only:
            return zscore
        return {"z_score": zscore, "p_value": pvalue}

    def _compute_p_value(
        self,
        observed_count: torch.Tensor,
        T: torch.Tensor,
    ) -> torch.Tensor:
        observed_count = observed_count.float()
        mean = self.gamma * T
        std = torch.sqrt(self.gamma * (1 - self.gamma) * T)
        z = (observed_count - mean) / std
        return 0.5 * torch.erfc(z / torch.sqrt(torch.tensor(2.0, device=z.device)))

    def get_config(self):
        return {
            "type": "kgw",
            "k": self.k,
            "gamma": self.gamma,
            "delta": self.delta,
            "seeding_scheme": self.seeding_scheme,
        }


def _mask_k_gram_repetition(
    input_ids: torch.LongTensor, k: int
) -> torch.BoolTensor:
    """Masks repeated k-grams (True = not repeated)."""
    batch_size, seq_len = input_ids.shape
    mask = torch.ones_like(input_ids, dtype=torch.bool)

    for batch_idx in range(batch_size):
        seen_kgrams = set()
        sequence = input_ids[batch_idx].tolist()
        for i in range(seq_len - k):
            kgram = tuple(sequence[i : i + k + 1])
            if kgram in seen_kgrams:
                mask[batch_idx, i + k] = False
            else:
                seen_kgrams.add(kgram)

    return mask

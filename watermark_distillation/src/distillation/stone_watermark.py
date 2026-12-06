"""STONE watermark adapted for distillation training.

STONE gates the green-list boost on whether the next token is a syntax token
(keywords, operators, delimiters, whitespace, built-in types).

During standard autoregressive generation STONE checks argmax(logits) to decide
whether to watermark the current position.  During teacher-forced distillation
the actual next token is available in input_ids, so we use that as the gate
instead — a sound approximation: argmax ≈ actual_token for well-constrained
code positions, and the rare disagreements are at high-entropy positions where
both tokens are identifiers and both gates make the same decision (watermark).

Detection uses the same gated z-score: only non-syntax token positions count
toward T_eff, concentrating signal on positions where the bias was applied.

Reference: "Resilient Watermarking for Language Models with STONE" (2024)
"""

from __future__ import annotations

import torch
from .watermark import KGWWatermark


# Syntax token strings extracted verbatim from STONE's stone.py (all_pl skipping rule).
# The original defines these lists twice (in score_sequence and STONELogitsProcessor.__call__)
# identically — we unify them into a single frozenset here.
_PYTHON_SYNTAX: frozenset[str] = frozenset([
    # keywords
    'True', 'False', 'None', 'and', 'as', 'assert', 'async', 'await',
    'break', 'class', 'continue', 'def', 'del', 'elif', 'else', 'except',
    'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is',
    'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise', 'return', 'try',
    'while', 'with', 'yield',
    # operators
    '+', '-', '*', '/', '%', '**', '//', '=', '==', '!=', '>', '<',
    '>=', '<=', '+=', '-=', '*=', '/=', '%=', '//=', '**=', '&', '|',
    '<<', '>>', '^', '~',
    # delimiters
    '(', ')', '[', ']', '{', '}', ',', ':', '.', ';', '@', '->', '...',
    # whitespace
    ' ', '\t', '\n',
    # built-in types
    'int', 'float', 'complex', 'str', 'bytes', 'bool', 'list', 'tuple',
    'set', 'dict', 'NoneType',
])

_SYNTAX_BY_LANGUAGE: dict[str, frozenset[str]] = {
    "python": _PYTHON_SYNTAX,
}


def _build_syntax_token_mask(tokenizer, syntax_set: frozenset[str]) -> torch.BoolTensor:
    """Return a (V,) bool tensor: True for token IDs whose decoded form is a syntax token.

    Mirrors STONE's per-token check:
        decoded in syntax_tokens or decoded.strip() in syntax_tokens
    using convert_ids_to_tokens (fast, O(V)) with subword-boundary prefix stripping
    (Ġ for BPE, ▁ for SentencePiece).
    """
    V = len(tokenizer)
    raw_tokens = tokenizer.convert_ids_to_tokens(list(range(V)))
    mask = torch.zeros(V, dtype=torch.bool)
    for tid, tok in enumerate(raw_tokens):
        if tok is None:
            continue
        stripped = tok.lstrip("Ġ▁").strip()
        if stripped in syntax_set or tok.strip() in syntax_set:
            mask[tid] = True
    return mask


class STONEWatermark(KGWWatermark):
    """KGW watermark with STONE's syntax-aware gate, adapted for distillation.

    watermark_logits(): skips positions where the actual next token is a syntax token.
    detect():           z-score is computed only over non-syntax token positions.
    """

    def __init__(self, tokenizer, language: str = "python", **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.type = "stone"
        self.language = language
        syntax_set = _SYNTAX_BY_LANGUAGE.get(language, _PYTHON_SYNTAX)
        self._syntax_mask_cpu: torch.BoolTensor = _build_syntax_token_mask(tokenizer, syntax_set)
        self._syntax_mask_cache: dict[torch.device, torch.BoolTensor] = {}

    def _get_syntax_mask(self, device: torch.device) -> torch.BoolTensor:
        if device not in self._syntax_mask_cache:
            self._syntax_mask_cache[device] = self._syntax_mask_cpu.to(device)
        return self._syntax_mask_cache[device]

    def _nonsyntax_gate(self, input_ids: torch.LongTensor) -> torch.BoolTensor:
        """(B, T-1) mask: True where the actual next token is NOT a syntax token.

        Index i answers: should we watermark logit position i (predicting token i+1)?
        """
        next_tokens = input_ids[:, 1:]  # (B, T-1)
        sm = self._get_syntax_mask(input_ids.device)
        safe_ids = next_tokens.clamp(0, sm.shape[0] - 1)
        return ~sm[safe_ids]

    def watermark_logits(
        self,
        input_ids: torch.LongTensor,
        logits: torch.FloatTensor,
    ) -> torch.FloatTensor:
        """Watermark teacher logits, gated by whether the actual next token is non-syntax."""
        original_device = logits.device
        input_ids = input_ids.to(self.kgw_device)
        logits = logits.to(self.kgw_device)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)  # (B, T-k+1)
        green_mask = self._compute_greenlist_mask(hashes)              # (B, T-k+1, V)

        # Gate for logit positions k-1..T-2 where next token is known: (B, T-k).
        # Pad one True for logit position T-1 (next token beyond sequence; default non-syntax).
        gate_known = self._nonsyntax_gate(input_ids)[:, self.k - 1:]  # (B, T-k)
        pad = torch.ones(gate_known.shape[0], 1, dtype=torch.bool, device=gate_known.device)
        gate = torch.cat([gate_known, pad], dim=-1).unsqueeze(-1)      # (B, T-k+1, 1)

        effective_mask = green_mask & gate
        logits[..., self.k - 1:, :green_mask.shape[-1]][effective_mask] += self.delta
        return logits.to(original_device)

    def detect(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.FloatTensor = None,
        score_only: bool = False,
        pvalues_only: bool = True,
    ):
        """Gated detection: z-score is over non-syntax token positions only."""
        assert not (score_only and pvalues_only)

        original_device = input_ids.device
        input_ids = input_ids.to(self.kgw_device)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        attention_mask = attention_mask.to(self.kgw_device)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)
        hashes_t = hashes[:, :-1]         # (B, T-k)
        tokens_t = input_ids[:, self.k:]  # (B, T-k)

        green_values = self._compute_greenlist_pointwise(hashes_t, tokens_t)  # (B, T-k)

        # Non-syntax gate for scored positions k..T-1.
        # _nonsyntax_gate gives (B, T-1); positions k..T-1 are at gate indices k-1..T-2.
        gate = self._nonsyntax_gate(input_ids)[:, self.k - 1:]  # (B, T-k)

        eligible = attention_mask[:, self.k:] & gate

        T_eff = eligible.sum(dim=1).float()
        green_count = (green_values & eligible).sum(dim=1).float()

        T_safe = T_eff.clamp(min=1.0)
        zscore = (green_count - self.gamma * T_eff) / torch.sqrt(
            self.gamma * (1 - self.gamma) * T_safe
        )
        zscore = torch.where(T_eff > 0, zscore, torch.full_like(zscore, -100.0))

        if score_only:
            return zscore.to(original_device)

        pvalue = self._compute_p_value(green_count, T_safe)
        pvalue = torch.where(T_eff > 0, pvalue, torch.ones_like(pvalue))

        if pvalues_only:
            return pvalue.to(original_device)
        return {
            "z_score": zscore.to(original_device),
            "p_value": pvalue.to(original_device),
        }

    def get_config(self):
        cfg = super().get_config()
        cfg["type"] = "stone"
        cfg["language"] = self.language
        return cfg

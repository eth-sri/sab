"""Natural-language watermark for code distillation.

Watermarks natural language -- comments and docstrings in code, and (with
the broad gate, see below) prose outside code fences -- and leaves actual code
untouched. Where STONE gates on token *identity* (is this token id a Python
keyword/operator?), this gates on token *position* (is this token inside a
`#` comment or a triple-quoted docstring, whether that's inside a fenced code
block or in unfenced raw code?). So a prose word like ``list``/``in``/``for``
or a bracket inside a comment is watermarked, while an identifier or literal
inside real code is skipped.

Gate construction per sequence (computed from input_ids alone, on the fly):

1. Decode ids to text, re-encode with offset mapping to get each token's char
   span (fast tokenizer required).  Char-exact alignment to input_ids.
2. Classify every character as natural-language (NL) or not:
   - If the text has markdown ``` fences: `#` comments and triple-quoted
     docstrings *inside* a fence are NL; code inside a fence is not. Text
     outside a fence (a leading instruction, a trailing explanation after the
     code block, etc.) is NL with the broad gate (``infence_only=False``, used
     by the distillation configs in this repository) and not NL with
     ``infence_only=True``.
   - If there are no fences: treat the whole text as raw code and mark only
     `#` comments and triple-quoted docstrings as NL (both settings agree).
     This is the inference shape ("output ONLY the code").
3. A token is NL if the majority of its characters are NL.

Detection uses the same gate: only NL token positions count toward T_eff.
"""

from __future__ import annotations

import io
import re
import tokenize

import torch

from .nl_ast_gate import _comment_spans, _docstring_spans
from .watermark import KGWWatermark

# Individual ``` fence markers; regions between them alternate prose/code.
_FENCE_MARK = re.compile(r"```")


def _is_triple_quoted(s: str) -> bool:
    body = s.lstrip("rRbBuUfF")
    return body.startswith('"""') or body.startswith("'''")


def _comment_doc_spans(code: str) -> list[tuple[int, int]]:
    """Char spans within `code` that are `#` comments or triple-quoted strings.

    Tolerant: returns whatever was collected before a parse error, so partial /
    in-progress code still yields its leading comments and docstrings.
    """
    line_starts = [0]
    for line in code.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    n_lines = len(line_starts)

    spans: list[tuple[int, int]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            is_comment = tok.type == tokenize.COMMENT
            is_doc = tok.type == tokenize.STRING and _is_triple_quoted(tok.string)
            if not (is_comment or is_doc):
                continue
            sl, sc = tok.start
            el, ec = tok.end
            if sl >= n_lines or el >= n_lines:
                continue
            spans.append((line_starts[sl - 1] + sc, line_starts[el - 1] + ec))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        pass
    return spans


DOCSTRING_MODES = ("ast", "quotes")


def _comment_doc_spans_ast(code: str) -> list[tuple[int, int]]:
    """`#` comments (tokenize) + true docstrings (AST position: bare string
    literal opening a module/class/function body, any quote style). Strict: code
    that doesn't parse (e.g. truncated) yields comments only, no docstrings."""
    return _comment_spans(code) + _docstring_spans(code)


def _mark_code_body(text: str, mask: list[bool], code_start: int, code_end: int,
                    docstring_mode: str = "quotes") -> None:
    """Mark [code_start, code_end) as code (not NL), re-enabling comments/docstrings."""
    n = len(text)
    for i in range(code_start, min(code_end, n)):
        mask[i] = False
    find_spans = _comment_doc_spans_ast if docstring_mode == "ast" else _comment_doc_spans
    for cs, ce in find_spans(text[code_start:code_end]):
        for i in range(code_start + cs, min(code_start + ce, n)):
            mask[i] = True


def _nl_char_mask(text: str, infence_only: bool = True, docstring_mode: str = "quotes") -> list[bool]:
    """Per-character bool: True where the character is natural language.

    docstring_mode only changes how comments/docstrings are found inside a code
    body ("ast": _comment_doc_spans_ast; "quotes": any triple-quoted string,
    _comment_doc_spans). Fence handling below is identical for both.

    infence_only=True (default): only a `#` comment or triple-quoted
    docstring counts as NL -- inside a ``` fence, or in unfenced raw code.
    Everything outside any fence (a leading instruction, a trailing
    explanation after a fenced code block, etc.) is never NL.

    infence_only=False (broad gate, used by the distillation configs in this
    repository): everything outside a fence also counts as NL (prose), in
    addition to the comments/docstrings inside fences.

    Toggle-based scan over ``` markers: markers alternate open/close; a
    trailing unmatched open (truncated tail) runs to EOF. With no markers at
    all, the whole text is treated as raw code (the inference shape), so only
    comments/docstrings are NL regardless of infence_only.
    """
    if docstring_mode not in DOCSTRING_MODES:
        raise ValueError(f"docstring_mode must be one of {DOCSTRING_MODES}, got {docstring_mode!r}")
    n = len(text)
    markers = [m.start() for m in _FENCE_MARK.finditer(text)]

    if not markers:
        mask = [False] * n
        _mark_code_body(text, mask, 0, n, docstring_mode)
        return mask

    mask = [not infence_only] * n  # infence_only: outside-fence never NL; broad: outside-fence defaults NL
    b = 0
    while b < len(markers):
        open_pos = markers[b]
        nl = text.find("\n", open_pos)            # skip the ```lang line
        body_start = nl + 1 if nl != -1 else n
        if b + 1 < len(markers):
            close_pos = markers[b + 1]
            block_end = min(close_pos + 3, n)     # include closing ```
            body_end = close_pos
        else:
            block_end = n                         # unclosed trailing fence
            body_end = n
        for i in range(open_pos, block_end):
            mask[i] = False                       # fence markers + body = code (no-op when already False)
        _mark_code_body(text, mask, body_start, body_end, docstring_mode)
        b += 2
    return mask


class NLWatermark(KGWWatermark):
    """KGW watermark gated to natural-language positions (prose/comments/docstrings)."""

    def __init__(self, tokenizer, language: str = "python", infence_only: bool = True,
                 docstring_mode: str = "quotes", **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("NLWatermark requires a fast tokenizer (needs offset mapping).")
        if docstring_mode not in DOCSTRING_MODES:
            raise ValueError(f"docstring_mode must be one of {DOCSTRING_MODES}, got {docstring_mode!r}")
        # "quotes" (default): any triple-quoted string counts as a docstring;
        # "ast": AST-positional docstrings.
        self.docstring_mode = docstring_mode
        self.type = "nl"
        self.language = language
        self.tokenizer = tokenizer
        # See _nl_char_mask: True (default) = only in-code comments/docstrings
        # count as NL; False = the original broader gate where any text
        # outside a ``` fence also counts (prompt prose, trailing explanations).
        self.infence_only = infence_only

    # ------------------------------------------------------------------
    # Gate construction
    # ------------------------------------------------------------------
    def _nl_token_mask(self, ids: list[int]) -> list[bool] | None:
        """Per-token NL mask for one sequence, or None if alignment failed."""
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if enc["input_ids"] != ids:
            return None
        nlc = _nl_char_mask(text, infence_only=self.infence_only, docstring_mode=self.docstring_mode)
        out = []
        for s, e in enc["offset_mapping"]:
            if e <= s:
                out.append(False)
            else:
                out.append(sum(nlc[s:e]) * 2 >= (e - s))  # majority of chars are NL
        return out

    def _nl_gate(self, input_ids: torch.LongTensor) -> torch.BoolTensor:
        """(B, T) bool: True where the token itself is natural language.

        On alignment failure for a sequence, falls back to all-False (no
        watermark) — never over-watermark code.
        """
        B, T = input_ids.shape
        out = torch.zeros(B, T, dtype=torch.bool)
        for b in range(B):
            m = self._nl_token_mask(input_ids[b].tolist())
            if m is not None:
                out[b, : len(m)] = torch.tensor(m[:T], dtype=torch.bool)
        return out

    def _gate_next(self, input_ids: torch.LongTensor) -> torch.BoolTensor:
        """(B, T-1): True where the *next* token is natural language."""
        return self._nl_gate(input_ids)[:, 1:]

    # ------------------------------------------------------------------
    # KGW overrides
    # ------------------------------------------------------------------
    def watermark_logits(
        self,
        input_ids: torch.LongTensor,
        logits: torch.FloatTensor,
    ) -> torch.FloatTensor:
        original_device = logits.device
        input_ids = input_ids.to(self.kgw_device)
        logits = logits.to(self.kgw_device)

        hashes = torch.sum(input_ids.unfold(-1, self.k, 1), dim=-1)  # (B, T-k+1)
        green_mask = self._compute_greenlist_mask(hashes)            # (B, T-k+1, V)

        gate_known = self._gate_next(input_ids).to(self.kgw_device)[:, self.k - 1:]  # (B, T-k)
        pad = torch.ones(gate_known.shape[0], 1, dtype=torch.bool, device=gate_known.device)
        gate = torch.cat([gate_known, pad], dim=-1).unsqueeze(-1)    # (B, T-k+1, 1)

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

        gate = self._gate_next(input_ids).to(self.kgw_device)[:, self.k - 1:]  # (B, T-k)
        eligible = attention_mask[:, self.k:] & gate

        # Optional repeated-n-gram filter: count each scored (context-hash, token)
        # pair only at its FIRST eligible occurrence, so repeated bigrams/boilerplate
        # (which violate the i.i.d. green/red assumption) don't inflate z.
        if getattr(self, "repeat_filter", False):
            h, t, e = hashes_t.tolist(), tokens_t.tolist(), eligible.tolist()
            # Build on the CPU and transfer once: writing first[b, i] = True on a
            # CUDA tensor per token is one tiny synchronizing kernel launch each
            # (~0.8 s/row, dominating detection time, worse on a shared GPU).
            first = [[False] * len(h[b]) for b in range(len(h))]
            for b in range(len(h)):
                seen = set()
                for i in range(len(h[b])):
                    if not e[b][i]:
                        continue
                    key = (h[b][i], t[b][i])
                    if key not in seen:
                        seen.add(key)
                        first[b][i] = True
            eligible = eligible & torch.tensor(first, dtype=torch.bool, device=eligible.device)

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
            "green_count": green_count.to(original_device),
            "T_eff": T_eff.to(original_device),
        }

    def get_config(self):
        cfg = super().get_config()
        cfg["type"] = "nl"
        cfg["language"] = self.language
        cfg["infence_only"] = self.infence_only
        cfg["docstring_mode"] = self.docstring_mode
        return cfg

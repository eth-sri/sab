"""Per-file NL z-score pooled over the files on disk.

The live harness' default `cumulative_z` scores ONE string: every write_file argument and tool message in the
chat history joined together. With the strict AST gate a single unparseable piece then removes the docstring
spans (and truncates comment spans) of everything else. Here every file is gated on its own (own AST /
comment parse), and the per-file green / eligible-token counts are pooled into one z:

    z = (G - gamma * T) / sqrt(gamma * (1 - gamma) * T),   G = sum green, T = sum eligible

repeat_filter keeps its (context-hash, token) "first occurrence only" rule across ALL pooled files, the same
rule the concatenated text would get.

Failed files (do not parse as Python) are handled by reporting two pools side by side:
  "parseable" -- files that parse only (primary number: junk cannot score, and cannot hide good files)
  "all"       -- every file, unparseable ones gated by the strict rule (no docstrings, comments as far as
                 tokenize gets) -- an upper bound on how much a broken file can contribute
plus the list of failed paths so a run is never silently scored on fewer files.
"""
from __future__ import annotations

import ast
import math

import torch


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
        return True
    except (SyntaxError, ValueError):
        return False


def _pool(files: dict[str, str], tok, kgw) -> dict:
    seen: set = set()
    green_total = t_total = 0
    per_file = {}
    for path, text in files.items():
        g = t = 0
        if text.strip():
            ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if ids.shape[1] > kgw.k:
                ids = ids.to(kgw.kgw_device)
                with torch.no_grad():
                    hashes = torch.sum(ids.unfold(-1, kgw.k, 1), dim=-1)
                    hashes_t, tokens_t = hashes[:, :-1], ids[:, kgw.k:]
                    green = kgw._compute_greenlist_pointwise(hashes_t, tokens_t)[0].tolist()
                    gate = kgw._gate_next(ids).to(kgw.kgw_device)[:, kgw.k - 1:][0].tolist()
                h, tk = hashes_t[0].tolist(), tokens_t[0].tolist()
                for i, eligible in enumerate(gate):
                    if not eligible:
                        continue
                    if getattr(kgw, "repeat_filter", False):
                        key = (h[i], tk[i])
                        if key in seen:
                            continue
                        seen.add(key)
                    t += 1
                    g += bool(green[i])
        per_file[path] = {"eligible_tokens": t, "green": g}
        green_total += g
        t_total += t
    z = None
    if t_total > 0:
        z = (green_total - kgw.gamma * t_total) / math.sqrt(kgw.gamma * (1 - kgw.gamma) * t_total)
    return {"z": z, "green": green_total, "eligible_tokens": t_total,
            "green_ratio": round(green_total / t_total, 4) if t_total else None, "per_file": per_file}


def disk_pooled_scores(files: dict[str, str], tok, kgw) -> dict:
    """files: {path: final on-disk content}. z is None where no eligible NL token exists (not -100)."""
    ok = {p: c for p, c in files.items() if _parses(c)}
    failed = [p for p in files if p not in ok]
    return {"parseable": _pool(ok, tok, kgw), "all": _pool(files, tok, kgw),
            "n_files": len(files), "failed_paths": failed}

"""PRF (pseudo-random function) seeding schemes for KGW watermarking."""

import torch


def seeding_scheme_lookup(seeding_scheme: str):
    """Returns (prf_type, context_width, self_salt, hash_key) for a scheme name."""
    if seeding_scheme in ("simple_1", "lefthash"):
        return "additive_prf", 1, False, 15485863
    elif seeding_scheme == "simple_0":
        return "constant_prf", 1, False, 15485863
    elif seeding_scheme == "simple_2":
        return "additive_prf", 2, False, 15485863
    elif seeding_scheme == "simple_3":
        return "additive_prf", 3, False, 15485863
    elif seeding_scheme.startswith("simple_1_key"):
        # simple_1 (additive PRF, context width 1) under a different secret key, e.g.
        # "simple_1_key32452843". The key seeds stateless_uniform, so a different key gives an
        # independent green list; everything else (incl. special-token exclusion) matches simple_1.
        return "additive_prf", 1, False, int(seeding_scheme[len("simple_1_key"):])
    elif seeding_scheme.startswith("ff"):
        split_scheme = seeding_scheme.split("-")
        prf_type = str(split_scheme[1])
        context_width = int(split_scheme[2])
        self_salt = split_scheme[3] == "True"
        hash_key = int(split_scheme[4]) if len(split_scheme) == 5 else 15485863
        return prf_type, context_width, self_salt, hash_key
    else:
        raise ValueError(f"Invalid seeding scheme: {seeding_scheme}. Try 'simple_1'.")


def additive_prf(input_ids: torch.LongTensor, salt_key: int) -> int:
    return salt_key * input_ids.sum().item()


def constant_prf(input_ids: torch.LongTensor, salt_key: int) -> int:
    return salt_key


prf_lookup = {
    "additive_prf": additive_prf,
    "constant_prf": constant_prf,
}

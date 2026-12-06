"""Stateless RNG for deterministic green list computation.

Provides both Triton (GPU) and CPU backends.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


# CUDA backend using Triton's Philox-based RNG
try:

    @triton.jit
    def _stateless_uniform_kernel(
        offsets_ptr,
        out_ptr,
        n_elements,
        seed,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        block_start = pid * BLOCK
        idx = block_start + tl.arange(0, BLOCK)
        mask = idx < n_elements
        offs = tl.load(offsets_ptr + idx, mask=mask)
        offs = offs.to(tl.int32)
        rnd = tl.rand(seed, offs)
        tl.store(out_ptr + idx, rnd, mask=mask)

except AttributeError:
    pass


def _stateless_uniform_cuda(
    offsets: torch.Tensor, seed: int, block_size: int = 1024
) -> torch.Tensor:
    if not offsets.is_cuda:
        raise ValueError("offsets must be a CUDA tensor")
    if not offsets.is_contiguous():
        offsets = offsets.contiguous()

    orig_shape = offsets.shape
    flat_offsets = offsets.view(-1)
    if flat_offsets.dtype not in (torch.int32, torch.int64):
        flat_offsets = flat_offsets.to(torch.int64)

    n_elements = flat_offsets.numel()
    out_flat = torch.empty(n_elements, device=offsets.device, dtype=torch.float32)

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK"]),)
    _stateless_uniform_kernel[grid](
        flat_offsets, out_flat, n_elements, seed, BLOCK=block_size
    )
    return out_flat.view(orig_shape)


@torch.jit.script
def _stateless_uniform_cpu(offsets: torch.Tensor, seed: int) -> torch.Tensor:
    u = offsets.to(torch.int32) + seed
    u ^= u >> 16
    u *= -2048144789
    u ^= u >> 13
    u *= -1028477387
    u ^= u >> 16
    return (u & 0x7FFFFF).float() * (1.0 / 8388608.0)


def stateless_uniform(offsets: torch.Tensor, seed: int) -> torch.Tensor:
    """Stateless RNG: maps (seed, offset) -> U(0,1) deterministically."""
    if offsets.device.type == "cuda" and triton is not None:
        return _stateless_uniform_cuda(offsets, seed)

    if offsets.device.type != "cpu":
        offsets_cpu = offsets.to("cpu")
        return _stateless_uniform_cpu(offsets_cpu, seed).to(offsets.device)

    return _stateless_uniform_cpu(offsets, seed)

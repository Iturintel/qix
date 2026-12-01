"""RMSNorm dispatch: the CUDA op when this build has it, torch eager ops otherwise.

The CUDA kernels live in ``csrc/norm/rmsnorm.cu``. They replaced the Triton
``fused_rmsnorm`` and ``fused_add_rmsnorm`` (``triton_kernels.py``), which needed
a Triton JIT compile on the first call. On a B200 with CUDA 13 that compile
raised and the engine served 0 of 200 requests (2026-08-23, see
``tests/test_llama_triton_gate.py``).

Two functions:

* ``rmsnorm(x, weight, eps)``: ``rmsnorm(x) * weight`` in ``weight``'s dtype.
* ``add_rmsnorm(x, residual, weight, eps)``: ``(out, new_residual)`` with
  ``new_residual = x + residual`` and ``out = rmsnorm(new_residual) * weight``.

``rmsnorm_torch`` is the oracle: the CPU path and the reference the GPU parity
test compares against.
"""
from __future__ import annotations

import logging

import torch

from tnd import _cuda_ops

logger = logging.getLogger(__name__)

# Dtypes the CUDA op accepts. Anything else takes the torch path.
_OP_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# None until the first CUDA call, then True or False for the life of the process.
# The check is one `hasattr` on the op namespace; the hot path must not repeat it
# on every layer of every step.
_OP_PRESENT: bool | None = None


def rmsnorm_torch(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in torch eager ops. The oracle and the CPU path."""
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x.to(weight.dtype)


def cuda_rmsnorm_present() -> bool:
    """True when the loaded build exports both norm ops. Cached after the first call.

    The answer comes from the ops library, not from the GPU model: a build that
    left the kernel out exposes no symbol, and then RMSNorm runs as torch ops,
    which is a slower path and not a wrong one. The first CUDA call on such a
    build logs one warning.
    """
    global _OP_PRESENT
    if _OP_PRESENT is None:
        _OP_PRESENT = bool(
            _cuda_ops.available("rmsnorm") and _cuda_ops.available("fused_add_rmsnorm")
        )
        if not _OP_PRESENT:
            logger.warning(
                "tnd_paged::rmsnorm is not in this build; RMSNorm runs as torch "
                "eager ops (slower, same result)."
            )
    return _OP_PRESENT


def _op_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """True when the CUDA op can take this call."""
    return (
        x.is_cuda
        and weight.is_cuda
        and x.dim() >= 1
        and x.numel() > 0
        and x.dtype in _OP_DTYPES
        and weight.dtype in _OP_DTYPES
        and cuda_rmsnorm_present()
    )


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``rmsnorm(x) * weight``. ``x`` is ``[..., hidden]``; ``weight`` is ``[hidden]``."""
    if _op_applies(x, weight):
        return _cuda_ops.rmsnorm(x.contiguous(), weight.contiguous(), eps)
    return rmsnorm_torch(x, weight, eps)


def add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rmsnorm(x + residual) * weight, x + residual)``."""
    if (
        _op_applies(x, weight)
        and residual.is_cuda
        and residual.shape == x.shape
        and residual.dtype == x.dtype
    ):
        return _cuda_ops.fused_add_rmsnorm(
            x.contiguous(), residual.contiguous(), weight.contiguous(), eps)
    new_residual = x + residual
    return rmsnorm(new_residual, weight, eps), new_residual

"""Custom Triton kernels for fused MLP / RMSNorm.

Imports are lazy so a Triton-less environment still loads the package and the
model layer falls back to PyTorch.
"""
from __future__ import annotations

_triton_available: bool | None = None


def triton_available() -> bool:
    """True iff `triton` imports and a CUDA device exists."""
    global _triton_available
    if _triton_available is not None:
        return _triton_available
    try:
        import triton  # noqa: F401
        import torch
        _triton_available = torch.cuda.is_available()
    except Exception:
        _triton_available = False
    return _triton_available


# ---- which GPU family a kernel gate is on ---------------------------------------
#
# A gate asks for the family a kernel was built for, never "major >= N": sm_120
# (RTX 50-series, RTX PRO 6000) has a larger major than B200 but no tcgen05, no
# TMEM and none of the sm_100 cubins. On 2026-11-23 "major >= 10" sent an RTX PRO
# 6000 into three B200-only routes.

def cuda_capability(index: int = 0) -> tuple[int, int]:
    """``(major, minor)`` of CUDA device ``index``; ``(0, 0)`` without CUDA."""
    import torch
    if not torch.cuda.is_available():
        return (0, 0)
    major, minor = torch.cuda.get_device_capability(index)
    return (int(major), int(minor))


def sm100_family(index: int = 0) -> bool:
    """B200 (sm_100) and B300 (sm_103): the GPUs with tcgen05 and TMEM, which the
    Gluon tcgen05 kernels and FlashInfer's CuTe DSL / trtllm-gen MoE need."""
    return cuda_capability(index)[0] == 10


def sm120_family(index: int = 0) -> bool:
    """sm_120 (RTX 50-series, RTX PRO 6000 Blackwell) and sm_121 (DGX Spark): the
    block-scaled ``mma.sync`` without tcgen05, TMEM or 2-CTA MMA, about 99 KB of
    shared memory per block. FlashInfer's ``blackwell_sm12x`` CuTe DSL kernels are
    built for this family (``cute_dsl_sm12x_*``, FlashInfer 0.7.6)."""
    return cuda_capability(index)[0] == 12


def scaled_grouped_mm_family(index: int = 0) -> bool:
    """The GPUs torch's block-scaled grouped matmul (``F.scaled_grouped_mm``, the
    mx4 MoE route) runs on: torch refuses any other with "only supported on CUDA
    devices with compute capability = [9.0, 10.0]" (torch 2.11, checked on major)."""
    return cuda_capability(index)[0] in (9, 10)

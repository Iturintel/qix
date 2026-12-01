"""CPU stand-in for the reference's tilelang ``kernel.py``. Test-only.

The reference model imports ``act_quant``, ``fp4_act_quant``, ``sparse_attn``,
``hc_split_sinkhorn``, ``fp8_gemm`` and ``fp4_gemm`` from a tilelang module that
needs a GPU. This file gives the same names the same math in torch, built from
TND's own torch ops, so the unmodified reference ``model.py`` runs on a CPU.

The oracle built this way checks the wiring: which layer reads which cache, the
order of the mHC mixes, the two-level selection, the Engram gate. It does not
check TND's ops against DeepSeek's kernels, since both sides use the same ops.
Those ops are checked against the kernels separately: the V4-Flash reference parity
work and
``fp4_act_quant_e4m3``'s own tests.

Only the in-place (quantise and dequantise back) forms run. The oracle uses bf16
weights, so the reference never calls the FP8 or FP4 GEMMs. They raise.
"""
import torch

from tnd.kernels.mhc import hc_split_sinkhorn as _sinkhorn
from tnd.kernels.v4_fp8_linear import fp8_round_trip
from tnd.kernels.v4_sparse_attn import sparse_attn as _sparse_attn
from tnd.models.deepseek_v4_quant import fp4_act_quant as _fp4_e8m0
from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3 as _fp4_e4m3


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    if not inplace or scale_fmt is None:
        raise NotImplementedError("the CPU oracle runs only the in-place, power-of-two form")
    if x.size(-1) % block_size:
        raise ValueError(f"last dim {x.size(-1)} is not a multiple of {block_size}")
    x.copy_(fp8_round_trip(x, block_size))
    return x


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    if not inplace:
        raise NotImplementedError("the CPU oracle runs only the in-place form")
    if scale_dtype == torch.float8_e4m3fn:
        x.copy_(_fp4_e4m3(x, block_size))
    elif scale_dtype == torch.float8_e8m0fnu:
        x.copy_(_fp4_e8m0(x, block_size))
    else:
        raise ValueError(f"unsupported FP4 scale dtype {scale_dtype}")
    return x


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    return _sparse_attn(q, kv, attn_sink, topk_idxs.to(torch.int64), softmax_scale)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    return _sinkhorn(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


def fp8_gemm(*_a, **_k):
    raise NotImplementedError("the CPU oracle uses bf16 weights; fp8_gemm is never reached")


def fp4_gemm(*_a, **_k):
    raise NotImplementedError("the CPU oracle uses bf16 weights; fp4_gemm is never reached")

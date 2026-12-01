"""DeepGEMM's dense FP8 x FP8 and FP8 x FP4 GEMMs over TND's block-scaled weights.

Plan: (P0, P3).
DeepGEMM is MIT, ``github.com/deepseek-ai/DeepGEMM``; this module was written
against commit ``5081f851`` (2026-10-20), `DEEPGEMM_COMMIT`.

WHAT RUNS. ``deep_gemm.fp8_fp4_gemm_nt((a, sfa), (b, sfb), d)``: ``d = a @ b^T``
with ``a`` ``[M, K]`` e4m3, ``b`` ``[N, K]`` e4m3 (or ``[N, K/2]`` packed e2m1),
the output ``d`` ``[M, N]`` bf16. Hopper (sm_90) runs FP8 x FP8 only; the
Blackwell family (arch major 10) runs both.

THE DATA IS TND'S OWN, UNCHANGED.
  * FP8 weights: the checkpoint's e4m3 ``[N, K]`` and one E8M0 byte per
    128 x 128 block (`Fp8BlockLinear`). DeepGEMM's recipe ``(1, 128, 128)`` is
    exactly this grid.
  * FP4 weights: two e2m1 values per byte, low nibble first, and one E8M0 byte
    per 32 values of K -- `v4_mxfp4_gemm`'s layout, which is also DeepGEMM's
    (`deep_gemm.utils.math.per_token_cast_to_fp4`). The bytes are passed as int8,
    DeepGEMM's packed-FP4 dtype.
  * Activations: `act_quant_fp8` -- e4m3 with one power-of-two scale per 128
    values of K, DeepSeek's `act_quant`.
Every scale is a power of two, so the E8M0 byte converts to fp32 exactly
(`e8m0_to_fp32`). Weight scales go into DeepGEMM's layout once, at load
(`fp8_weight_scales`, `fp4_weight_scales`).

ACTIVATION SCALES, PER CALL. On the sm_100 family DeepGEMM reads activation
scales as packed UE8M0: an int32 ``[M, ceil(K/512)]`` holding the E8M0 bytes of
4 consecutive 128-wide K groups (little-endian, zero past the last group),
stored M-major with column stride ``align(M, 4)`` (its TMA alignment). Given
that tensor it only checks it (`csrc/apis/layout.hpp`, "(INT, 1, gran_k) on
SM100"). `act_quant_fp8_dg` writes exactly that from the quantiser, in ONE
kernel. Before it, each call ran 4: `act_quant_fp8`, two torch ops turning the
bytes into fp32, and DeepGEMM's pack kernel turning them back into bytes --
5.7 us against MXFP8's 1.8 us at decode on 1xB200 (median, 2026-10-25,
). sm_90 keeps the
fp32 path: DeepGEMM's Hopper kernels read fp32 activation scales.

PRESENT IS NOT CORRECT. `unavailable_reason` says whether DeepGEMM can be used on
a device: it imports, the GPU is sm_90 or arch major 10, and one small GEMM
(`_probe`) matches the torch reference. Callers that were asked for DeepGEMM
raise with that reason; nothing here falls back silently.

CUDA GRAPHS. DeepGEMM compiles a kernel per (N, K) the first time it sees the
shape. The first call must therefore run eagerly, before capture; the weight
scale builders refuse to run inside a capture for the same reason.
"""
from __future__ import annotations

import functools

import torch

from tnd.kernels import pdl as _pdl

from tnd.kernels.v4_fp8_linear import (act_quant_fp8, act_quant_fp8_torch,
                                       fp8_block_linear_torch, quantise_fp8_block)

try:
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait          # `if PDL: gdc_wait()` (phase P)
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = ["DEEPGEMM_COMMIT", "FP4_GROUP", "FP8_BLOCK", "act_quant_fp8_dg",
           "act_quant_fp8_dg_torch", "e8m0_to_fp32", "fp4_weight_scales",
           "fp8_block_linear_dg", "fp8_fp4_linear_dg", "fp8_fp4_linear_torch",
           "fp8_weight_scales", "shape_reason", "unavailable_reason"]

DEEPGEMM_COMMIT = "5081f851"
FP8_BLOCK = 128           # the checkpoint's weight block and the activation group
FP4_GROUP = 32            # values of K per E8M0 byte in an MXFP4 weight
_PROBE_REL = 1e-2         # the probe's bound against the torch twin (bf16 output)


@functools.cache
def _module():
    """``(deep_gemm, None)`` or ``(None, reason)``. Cached: one import attempt."""
    try:
        import deep_gemm
    except Exception as e:  # noqa: BLE001 -- any import failure is a reason, not a crash
        return None, f"import deep_gemm failed ({type(e).__name__}: {e})"
    return deep_gemm, None


def _device_index(device) -> int:
    d = torch.device(device) if device is not None else torch.device("cuda")
    return d.index if d.index is not None else torch.cuda.current_device()


def _arch_reason(index: int) -> str:
    major, minor = torch.cuda.get_device_capability(index)
    if major not in (9, 10):
        return (f"DeepGEMM runs on sm_90 and the sm_100 family; this GPU is "
                f"sm_{major}{minor}")
    return ""


def unavailable_reason(device=None) -> str:
    """``""`` when DeepGEMM's FP8 GEMM can run on ``device`` and passed the probe,
    else why not. Cached per device after the first call."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    return _reason_for(_device_index(device))


@functools.cache
def _reason_for(index: int) -> str:
    mod, err = _module()
    if mod is None:
        return err
    arch = _arch_reason(index)
    if arch:
        return arch
    return _probe(index)


def _probe(index: int) -> str:
    """One ``[64, 512] x [256, 512]^T`` FP8 GEMM against `fp8_block_linear_torch`."""
    device = torch.device("cuda", index)
    try:
        g = torch.Generator(device=device).manual_seed(0)
        N, K, M = 256, 512, 64
        w = torch.randn(N, K, device=device, generator=g) * 0.05
        q, s = quantise_fp8_block(w, FP8_BLOCK)
        x = torch.randn(M, K, device=device, generator=g).to(torch.bfloat16)
        got = fp8_block_linear_dg(x, q, fp8_weight_scales(s, N, K)).float()
        want = fp8_block_linear_torch(x, q, s, FP8_BLOCK, torch.float32)
        torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001 -- a probe failure is a reason
        return f"DeepGEMM probe raised {type(e).__name__}: {e}"
    if not torch.isfinite(got).all():
        return "DeepGEMM probe produced non-finite output"
    err = float((got - want).norm() / want.norm().clamp_min(1e-30))
    if err > _PROBE_REL:
        return f"DeepGEMM probe differs from the torch reference: rel {err:.2e} > {_PROBE_REL:g}"
    return ""


def shape_reason(N: int, K: int, fp4: bool = False) -> str:
    """``""`` when a ``[N, K]`` weight fits this module's contract, else why not.

    K is a whole number of 128-value activation groups (the reference's
    `act_quant` block, and a 16-byte TMA row for e4m3). N keeps the bf16 output's
    row a multiple of 16 bytes. An FP4 weight's K is also whole 32-value groups,
    which K % 128 already implies."""
    if K % FP8_BLOCK:
        return f"K={K} is not a multiple of {FP8_BLOCK}"
    if N % 8:
        return f"N={N} is not a multiple of 8 (bf16 output rows must be 16-byte aligned)"
    if fp4 and K % (2 * FP4_GROUP):
        return f"K={K} is not a multiple of {2 * FP4_GROUP}"
    return ""


def e8m0_to_fp32(b: torch.Tensor) -> torch.Tensor:
    """E8M0 bytes -> fp32 ``2^(byte - 127)``, exactly: the byte becomes the fp32
    exponent field. Byte 0 maps to 0.0, as in `v4_mxfp4_gemm` and DeepGEMM's
    `unpack_ue8m0_from_int`."""
    if b.dtype != torch.uint8:
        raise ValueError(f"E8M0 scales are uint8 bytes, got {b.dtype}")
    return (b.to(torch.int32) << 23).view(torch.float32)


def _require(device) -> object:
    reason = unavailable_reason(device)
    if reason:
        raise RuntimeError(f"DeepGEMM is not usable here: {reason}")
    return _module()[0]


def _not_capturing(what: str) -> None:
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"{what} must run before a CUDA-graph capture (an eager forward "
                           "does it); DeepGEMM compiles and lays out scales on first use")


def fp8_weight_scales(scale: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """A weight's E8M0 grid ``[ceil(N/128), ceil(K/128)]`` -> the scale tensor
    `fp8_block_linear_dg` takes. Built once per weight, on the weight's GPU.

    sm_90: the fp32 grid as is. Arch major 10: DeepGEMM's per-row packed UE8M0
    layout. Either way `deep_gemm.transform_sf_into_required_layout` decides."""
    if scale.shape != (-(-N // FP8_BLOCK), -(-K // FP8_BLOCK)):
        raise ValueError(f"scale grid {tuple(scale.shape)} does not cover a [{N}, {K}] weight "
                         f"in {FP8_BLOCK}x{FP8_BLOCK} blocks")
    if not scale.is_cuda:
        raise ValueError("fp8_weight_scales builds DeepGEMM's layout on the GPU; got a CPU grid")
    _not_capturing("fp8_weight_scales")
    dg = _module()[0]
    if dg is None:
        raise RuntimeError(f"DeepGEMM is not usable here: {_module()[1]}")
    sf = e8m0_to_fp32(scale).contiguous()
    return dg.transform_sf_into_required_layout(sf, N, K, (1, FP8_BLOCK, FP8_BLOCK),
                                                is_sfa=False)


def fp4_weight_scales(scale: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """An MXFP4 weight's E8M0 bytes ``[N, K/32]`` -> DeepGEMM's packed layout.
    Arch major 10 only (DeepGEMM has no FP4 kernel on sm_90)."""
    if scale.shape != (N, K // FP4_GROUP):
        raise ValueError(f"FP4 scales {tuple(scale.shape)} do not cover a [{N}, {K}] weight "
                         f"in groups of {FP4_GROUP}")
    if not scale.is_cuda:
        raise ValueError("fp4_weight_scales builds DeepGEMM's layout on the GPU; got a CPU tensor")
    _not_capturing("fp4_weight_scales")
    dg = _module()[0]
    if dg is None:
        raise RuntimeError(f"DeepGEMM is not usable here: {_module()[1]}")
    if torch.cuda.get_device_capability(scale.device)[0] != 10:
        raise RuntimeError("DeepGEMM's FP8 x FP4 GEMM needs the sm_100 family")
    sf = e8m0_to_fp32(scale).contiguous()
    return dg.transform_sf_into_required_layout(sf, N, K, (1, FP4_GROUP))


# ---- the fused quantiser: e4m3 + DeepGEMM's packed UE8M0 scales ------------

def _packed_cols(K: int) -> int:
    """int32 columns of the packed scales: 4 groups of 128 per column."""
    return -(-(-(-K // FP8_BLOCK)) // 4)


def act_quant_fp8_dg_torch(x: torch.Tensor):
    """The twin of `act_quant_fp8_dg`: ``[M, K]`` -> (e4m3 ``[M, K]``, int32
    ``[M, ceil(K/512)]`` M-major with column stride ``align(M, 4)``).

    The values and scale bytes are `act_quant_fp8_torch`'s (block 128); the
    packing transcribes DeepGEMM's own reference,
    `get_mn_major_tma_aligned_packed_ue8m0_tensor_torch` (csrc/jit_kernels/impls/
    smxx_layout.hpp): pad the bytes to ``[align(M, 4), 4 * cols]`` with zeros, view
    as int32, store transposed. Pad rows are zero, never read."""
    if x.dim() != 2 or x.shape[1] % FP8_BLOCK:
        raise ValueError(f"act_quant_fp8_dg wants [M, K] with K % {FP8_BLOCK} == 0, "
                         f"got {tuple(x.shape)}")
    M, K = x.shape
    q, s = act_quant_fp8_torch(x, FP8_BLOCK)                 # s: uint8 [M, K/128]
    cols, a_m = _packed_cols(K), -(-M // 4) * 4
    padded = torch.zeros(a_m, 4 * cols, dtype=torch.uint8, device=x.device)
    padded[:M, :s.shape[1]] = s
    words = padded.view(torch.int32)                         # [a_m, cols], little-endian
    # empty_strided, as DeepGEMM's reference: with one column `.contiguous()`
    # would normalise the size-1 dim's stride to 1, and DeepGEMM checks
    # stride(-1) >= align(M, 4).
    out = torch.empty_strided((a_m, cols), (1, a_m), dtype=torch.int32, device=x.device)
    out.copy_(words)
    return q, out[:M]


if HAVE_TRITON:

    @triton.jit
    def _act_quant_dg_kernel(x_ptr, q_ptr, s_ptr, M, K, A_M, stride_xm,
                             BLOCK_M: tl.constexpr, PDL: tl.constexpr = False):
        """One program per (BLOCK_M rows, one 128-wide K group), as
        `_act_quant_mx_kernel` splits its work.

        The group is quantised exactly as `_act_quant_kernel` does (scale
        ``2^ceil(log2(max(amax, 1e-4) / 448))`` from the float's bits). Its byte
        ``e + 127`` is stored straight into byte ``g`` of int32 word ``(col, row)``
        -- ``s_ptr`` is the int32 storage viewed as bytes, little-endian, so the
        word needs no assembly in registers. The grid covers all ``4 * cols``
        groups and the rows up to ``A_M``: a pad group or a pad row writes 0, so
        every byte is defined without a memset.

        (The first version gave one program 4 groups and built the word in
        registers: 4x fewer programs, 3.6 us median at decode on 1xB200 against
        `act_quant_mxfp8`'s 1.8 us.)"""
        if PDL:            # before any load or store (`tnd.kernels.pdl`)
            gdc_wait()
        pid_m = tl.program_id(0)
        grp = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        row_ok = offs_m < M
        rows = offs_m.to(tl.int64)
        k0 = grp * 128
        offs_k = k0 + tl.arange(0, 128)
        mask = row_ok[:, None] & (offs_k < K)[None, :]
        x = tl.load(x_ptr + rows[:, None] * stride_xm + offs_k[None, :],
                    mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4) * (1.0 / 448.0)
        bits = amax.to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        sc = tl.exp2(e.to(tl.float32))
        q = tl.minimum(tl.maximum(x / sc[:, None], -448.0), 448.0)
        tl.store(q_ptr + rows[:, None] * K + offs_k[None, :], q.to(tl.float8e4nv), mask=mask)
        byte = tl.where(row_ok & (k0 < K), e + 127, 0).to(tl.uint8)
        col = (grp // 4).to(tl.int64)
        tl.store(s_ptr + (col * A_M + rows) * 4 + grp % 4, byte, mask=offs_m < A_M)


def act_quant_fp8_dg(x: torch.Tensor):
    """`act_quant_fp8` that writes the scales in DeepGEMM's sm_100 activation
    layout: ``[M, K]`` bf16 -> (e4m3 ``[M, K]``, int32 ``[M, ceil(K/512)]``,
    M-major, column stride ``align(M, 4)``). One Triton launch on CUDA; the torch
    twin `act_quant_fp8_dg_torch` otherwise. Equal to the twin byte for byte."""
    if not (HAVE_TRITON and x.is_cuda):
        return act_quant_fp8_dg_torch(x)
    if x.dim() != 2 or x.shape[1] % FP8_BLOCK:
        raise ValueError(f"act_quant_fp8_dg wants [M, K] with K % {FP8_BLOCK} == 0, "
                         f"got {tuple(x.shape)}")
    if x.stride(1) != 1:
        x = x.contiguous()
    M, K = x.shape
    cols, a_m = _packed_cols(K), -(-M // 4) * 4
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    store = torch.empty((cols, a_m), dtype=torch.int32, device=x.device)
    if M:
        BLOCK_M = 32
        _act_quant_dg_kernel[(triton.cdiv(a_m, BLOCK_M), 4 * cols)](
            x, q, store.view(torch.uint8), M, K, a_m, x.stride(0), BLOCK_M=BLOCK_M, num_warps=4,
            **_pdl.kw(x.device))
    return q, store.t()[:M]


@functools.cache
def _arch_major(index: int) -> int:
    return torch.cuda.get_device_capability(index)[0]


def _sm100(t: torch.Tensor) -> bool:
    """The sm_100 family: DeepGEMM reads packed UE8M0 activation scales."""
    if not t.is_cuda:
        return False
    index = t.device.index if t.device.index is not None else torch.cuda.current_device()
    return _arch_major(index) == 10


def _activation(x: torch.Tensor, K: int):
    """``x`` ``[..., K]`` -> (rows ``[M, K]``, the leading shape)."""
    if x.shape[-1] != K:
        raise ValueError(f"x has K={x.shape[-1]}, the weight has K={K}")
    if not x.is_cuda:
        raise ValueError("DeepGEMM is a CUDA path; the CPU twins are fp8_block_linear_torch "
                         "and fp8_fp4_linear_torch")
    return x.reshape(-1, K), x.shape[:-1]


def fp8_block_linear_dg(x: torch.Tensor, weight: torch.Tensor, w_scale: torch.Tensor,
                        out_dtype=None, xq=None) -> torch.Tensor:
    """``x @ dequant(weight)^T`` on DeepGEMM: the reference's FP8 arithmetic.

    ``x`` ``[..., K]`` (bf16 in the model), ``weight`` ``[N, K]`` e4m3,
    ``w_scale`` from `fp8_weight_scales`. Returns ``[..., N]`` in ``out_dtype``
    (default ``x.dtype``). Equals `fp8_block_linear_torch` up to fp32 summation
    order and the bf16 output rounding. ``xq``: an `v4_fp8_linear.FP8Operand` of ``x``
    with DeepGEMM scales (`v4_decode_fused.rms_weighted_mx(dg=True)`), read on sm_100
    instead of launching `act_quant_fp8_dg`."""
    N, K = weight.shape
    reason = shape_reason(N, K)
    if reason:
        raise ValueError(f"fp8_block_linear_dg: {reason}")
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"weight must be float8_e4m3fn, got {weight.dtype}")
    x2, lead = _activation(x, K)
    dg = _module()[0]
    if dg is None:
        raise RuntimeError(f"DeepGEMM is not usable here: {_module()[1]}")
    out_dtype = out_dtype or x.dtype
    M = x2.shape[0]
    d = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M:
        if _sm100(x2):
            a = ((xq.q, xq.dg) if xq is not None and xq.dg is not None
                 else act_quant_fp8_dg(x2))          # one kernel, DeepGEMM's layout
        else:
            q, s = act_quant_fp8(x2, FP8_BLOCK)      # sm_90: DeepGEMM reads fp32 scales
            a = (q, e8m0_to_fp32(s))
        dg.fp8_fp4_gemm_nt(a, (weight, w_scale), d)
    if out_dtype != torch.bfloat16:
        d = d.to(out_dtype)
    return d.reshape(*lead, N)


def fp8_fp4_linear_dg(x: torch.Tensor, packed: torch.Tensor, w_scale: torch.Tensor,
                      out_dtype=None) -> torch.Tensor:
    """``x @ dequant(W)^T`` for an MXFP4 weight on DeepGEMM (arch major 10).

    ``x`` ``[..., K]``; ``packed`` ``[N, K/2]`` uint8, two e2m1 per byte, low
    nibble first; ``w_scale`` from `fp4_weight_scales`. The activation is FP8
    with one power-of-two scale per 128 values (recipe ``(1, 128)``); the weight
    has one per 32 (recipe ``(1, 32)``). Equals `fp8_fp4_linear_torch` up to
    summation order and the bf16 output rounding."""
    N, K2 = packed.shape
    K = 2 * K2
    reason = shape_reason(N, K, fp4=True)
    if reason:
        raise ValueError(f"fp8_fp4_linear_dg: {reason}")
    if packed.dtype not in (torch.uint8, torch.int8):
        raise ValueError(f"packed FP4 weights are uint8 bytes, got {packed.dtype}")
    x2, lead = _activation(x, K)
    dg = _module()[0]
    if dg is None:
        raise RuntimeError(f"DeepGEMM is not usable here: {_module()[1]}")
    out_dtype = out_dtype or x.dtype
    M = x2.shape[0]
    d = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M:
        if _sm100(x2):
            a = act_quant_fp8_dg(x2)
        else:
            q, s = act_quant_fp8(x2, FP8_BLOCK)
            a = (q, e8m0_to_fp32(s))
        dg.fp8_fp4_gemm_nt(a, (packed.view(torch.int8), w_scale), d,
                           recipe_a=(1, FP8_BLOCK), recipe_b=(1, FP4_GROUP))
    if out_dtype != torch.bfloat16:
        d = d.to(out_dtype)
    return d.reshape(*lead, N)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fp8_fp4_linear_torch(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor,
                         out_dtype=None) -> torch.Tensor:
    """The twin of `fp8_fp4_linear_dg`: the activation through `act_quant` (block
    128), the MXFP4 weight decoded and scaled per 32, an fp32 matmul.
    ``scale`` is the E8M0 bytes ``[N, K/32]``, not DeepGEMM's layout."""
    from tnd.kernels.v4_fp8_linear import act_quant_fp8_torch
    N, K2 = packed.shape
    K = 2 * K2
    if x.shape[-1] != K:
        raise ValueError(f"x has K={x.shape[-1]}, the weight has K={K}")
    q, s = act_quant_fp8_torch(x.reshape(-1, K), FP8_BLOCK)
    xf = (q.float().reshape(-1, K // FP8_BLOCK, FP8_BLOCK)
          * e8m0_to_fp32(s).reshape(-1, K // FP8_BLOCK, 1)).reshape(-1, K)
    b = packed.view(torch.uint8).to(torch.int64)
    codes = torch.stack((b & 0xF, (b >> 4) & 0xF), dim=-1).reshape(N, K)
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=packed.device)
    mag = lut[codes & 0x7]
    val = torch.where((codes & 0x8) != 0, -mag, mag)
    wf = (val.reshape(N, K // FP4_GROUP, FP4_GROUP)
          * e8m0_to_fp32(scale).reshape(N, K // FP4_GROUP, 1)).reshape(N, K)
    y = xf @ wf.t()
    return y.to(out_dtype or x.dtype).reshape(*x.shape[:-1], N)

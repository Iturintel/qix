"""FlashInfer's sm_120 grouped expert GEMM for DeepSeek-V4: e4m3 activations x MXFP4 weights.

WHAT IT CALLS. ``flashinfer.fused_moe.cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4`` (FlashInfer
0.7.6.post1, a CuTe DSL kernel for sm_120 / sm_121). One launch runs every expert's GEMM
over the rows routed to it. The activations are e4m3 with one power-of-two (ue8m0) scale
per 128 values of K, which is DeepSeek's ``act_quant(..., scale_fmt="ue8m0")``. The weights
are the checkpoint's MXFP4 bytes (e2m1, one E8M0 scale per 32). So each GEMM is the reference
GEMM's arithmetic. The layer is not DeepSeek's: its ``Expert.forward`` multiplies the routing
weight into ``h`` before w2's ``act_quant`` (``docs/models/reference/deepseek-v4-flash/model.py:604-606``);
`layer` applies it after w2, as every TND route does.
Opt-in only: ``TND_V4_MOE_KERNEL=fi-sm12x`` (`deepseek_v4_stacked_experts.FI_SM12X_DEFAULT`).

OUTPUT IS BF16. The kernel refuses fp32 output: ``unsupported n=4096 k=4096 tile=(8, 128,
128) out_dtype=torch.float32`` (RTX PRO 6000, 2026-12-04; ``OUT_DTYPES = (torch.bfloat16,)``
in ``moe_mxfp8_mxfp4_gemm.py``). The other TND expert routes on sm_120 write fp32.

LAYOUTS. Taken from FlashInfer's own test (``pack_mxfp8_moe_sfa`` / ``pack_mxfp4_moe_sfb``)
and checked on the card by the plan's harness (``tests/gpu/sm120_expert_gemm``):

- ``a_q`` ``[P, K]`` e4m3: one row per (token, expert) pair, sorted by expert, no padding.
  ``m_indptr`` ``[E + 1]`` int32 gives each expert's rows. Pairs with an id outside
  ``[0, E)`` sort after ``m_indptr[E]``, so no expert reads them. ``P`` stays the full
  pair count: every shape is a host constant and a CUDA graph can capture the call.
- ``a_scale``: per row ``K / 128`` scale bytes, packed four to an int32 and stored
  MN-major, ``[K / 512, m_pad]`` int32 seen as bytes. Each expert's first column is rounded
  up to a multiple of 4: row ``i`` of expert ``e`` sits in column
  ``(start[e] + 3 e) // 4 * 4 + (i - start[e])`` (FlashInfer's ``compute_padded_offset``).
- ``b_q``: the checkpoint's ``[E, N, K / 2]`` bytes, unchanged. No second weight copy.
- ``b_scale``: the checkpoint's ``[E, N, K / 32]`` bytes as int32 ``[E, N, K / 128]``,
  transposed to ``[E, K / 128, N]``. Same byte count as the checkpoint grid
  (`pack_weight_scales`).

Every function here runs on the GPU with no host sync, so the whole route is captured in
the decode graphs. Only `unavailable_reason` launches eagerly (once per process).

THE GLUE AROUND THE TWO GEMMS. `layer` runs one MoE layer: route plan, quantise w1|w3's
input, w1|w3, SwiGLU, quantise w2's input, w2, weighted sum. In torch (`plan`, `quant_act`,
`pack_act`, ...) that is about 80 launches; at batch 1 they cost more than both GEMMs
(plan §7.3). On CUDA with Triton, `layer` runs it as 6 small kernels instead
(`_hist_kernel`, `_place_kernel`, `_quant_pack_kernel`, `_swiglu_quant_pack_kernel`,
`_combine_kernel`), with the same arithmetic; the torch functions stay as the twin.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = ["unavailable_reason", "act_scale_buffer", "pack_weight_scales", "plan", "quant_act", "pack_act",
           "gemm", "grouped_gemm", "layer", "layer_torch", "SF_M_ALIGN", "HAVE_TRITON"]

# FlashInfer's ``sm12x_blockscaled_layout.SF_M_ALIGN``: 16-byte TMA alignment over 4-byte
# packed scales. Each expert's first activation-scale column is a multiple of this.
SF_M_ALIGN = 4
ACT_BLOCK = 128          # one activation scale per 128 values of K (the kernel's GRANK_A)
SF_PACK = 4              # scale bytes per int32 (the kernel's PACK_NSF)
SYMBOL = "cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4"


def unavailable_reason(index: int | None = None) -> str:
    """Why FlashInfer's sm_120 expert GEMM cannot serve on CUDA device ``index`` (default: the
    current device, so a rank on GPU 1 probes GPU 1), or "".

    Three checks, in order:

    1. the GPU is the sm_120 family (`tnd.kernels.sm120_family`); the kernel is built for
       sm_120 / sm_121 only;
    2. ``flashinfer.fused_moe`` exports ``cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4``. FlashInfer
       0.6.18 has no such symbol; 0.7.6.post1 has it;
    3. one launch of `_probe_case` (two rows, two experts, a different scale per activation
       block and per weight block) returns exactly its known products (`_probe_verdict`): a
       wrong scale layout, row order or expert index gives other values, too large or too
       small. The CuTe DSL compiles the kernel here, outside any capture.

    A device fault raises `tnd.flashinfer_toolchain.GpuDeviceFault`: the GPU failed, the
    kernel was never judged."""
    from tnd.kernels import cuda_capability, sm120_family
    if not torch.cuda.is_available():
        return "no CUDA device"
    if index is None:
        index = torch.cuda.current_device()
    if not sm120_family(index):
        major, minor = cuda_capability(index)
        return f"the GPU is sm_{major}{minor}; the kernel is built for sm_120 / sm_121"
    try:
        import flashinfer
        from flashinfer import fused_moe
        fn = getattr(fused_moe, SYMBOL, None)
    except Exception as e:  # noqa: BLE001 -- an import failure is a reason, not a crash
        return f"FlashInfer does not import ({type(e).__name__}: {str(e).splitlines()[0][:200]})"
    version = getattr(flashinfer, "__version__", "unknown")
    if fn is None:
        return (f"FlashInfer {version} has no flashinfer.fused_moe.{SYMBOL} "
                "(first in FlashInfer 0.7.6)")
    if torch.cuda.is_current_stream_capturing():
        return "a CUDA graph is capturing; not decided"
    from tnd import flashinfer_toolchain as ft
    try:
        with torch.cuda.device(index):
            got, want = _probe_launch(fn, torch.device("cuda", index))
            torch.cuda.synchronize(index)
            err = ft._cuda_last_error(torch)
        if err:
            ft._raise_on_device_fault(f"CUDA error {err}", err)
            return f"FlashInfer {version}: one launch left CUDA error {err}"
    except ft.GpuDeviceFault:
        raise
    except Exception as e:  # noqa: BLE001 -- a kernel that does not run routes around it
        ft._raise_on_device_fault(str(e), 0, e)
        first = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
        return f"FlashInfer {version}: one launch failed: {first}"
    why = _probe_verdict(got, want)
    return f"FlashInfer {version}: {why}" if why else ""


def _probe_case(device):
    """The probe's operands and its exact expected output ``[2, 128]``.

    Two experts, N 128, K 512 (four activation blocks of 128, sixteen weight blocks of 32);
    row 0 goes to expert 0, row 1 to expert 1. Every activation value is 1.0 and every weight
    value 1.0 (expert 0, nibble 0x2) or 2.0 (expert 1, nibble 0x4). The scales carry the
    information: activation block b of row r is 2^(r + b); weight block j of column n is
    2^-(j % 4 + n % 2). So output (r, n) is 2^r x w_r x 2^-(n % 2) x 32 x (1 + 2 + 4 + 8) x
    (1 + 1/2 + 1/4 + 1/8) = 900 x 2^r x w_r x 2^-(n % 2), with w_0 = 1, w_1 = 2: exact in bf16
    (900 has 8 significant bits)."""
    E, N, K = 2, 128, 512
    a = torch.ones(2, K, device=device).to(torch.float8_e4m3fn)
    sa = (127 + torch.arange(2, device=device)[:, None]
          + torch.arange(K // ACT_BLOCK, device=device)[None, :]).to(torch.uint8)
    w = torch.empty(E, N, K // 2, dtype=torch.uint8, device=device)
    w[0], w[1] = 0x22, 0x44
    j = torch.arange(K // 32, device=device)
    n = torch.arange(N, device=device)
    sw = (127 - (j[None, :] % 4) - (n[:, None] % 2)).to(torch.uint8).expand(E, N, K // 32).contiguous()
    ids = torch.tensor([[0], [1]], dtype=torch.int32, device=device)
    want = (900.0 * torch.tensor([[1.0], [4.0]], device=device)
            * torch.pow(2.0, -(n % 2).float())[None, :])
    return a, sa, w, sw, ids, want


def _probe_launch(fn, device):
    """One launch of the kernel on `_probe_case`: (output fp32 ``[2, 128]``, expected)."""
    a, sa, w, sw, ids, want = _probe_case(device)
    p = plan(ids, w.shape[0])
    a_q, a_scale = pack_act(a, sa, p.order, p)
    out = torch.empty(2, w.shape[1], dtype=torch.float32, device=device)
    out[p.order] = gemm(a_q, a_scale, w, pack_weight_scales(sw), p.indptr, fn=fn).float()
    return out, want


def _probe_verdict(got: torch.Tensor, want: torch.Tensor) -> str:
    """"" when every output equals its expected product exactly; else the largest miss."""
    if tuple(got.shape) != tuple(want.shape):
        return f"the probe returned shape {tuple(got.shape)}, expected {tuple(want.shape)}"
    if torch.equal(got.float(), want.float()):
        return ""
    d = (got.float() - want.float())
    i = int(d.abs().flatten().argmax())
    return (f"the probe launch returned {float(got.flatten()[i])} at output {i}, expected "
            f"{float(want.flatten()[i])} ({int((d != 0).sum())} of {d.numel()} outputs differ)")


def pack_weight_scales(scale: torch.Tensor) -> torch.Tensor:
    """``[E, N, K/32]`` E8M0 bytes -> ``[E, K/128, 4 N]`` bytes: four K-blocks per int32,
    MN-major. The same byte count; built once per weight load."""
    E, N, ksf = scale.shape
    if ksf % SF_PACK or N % SF_M_ALIGN:
        raise ValueError(f"scale grid {tuple(scale.shape)}: K/32 must be a multiple of "
                         f"{SF_PACK} and N of {SF_M_ALIGN}")
    s = scale if scale.dtype == torch.uint8 else scale.view(torch.uint8)
    return s.contiguous().view(torch.int32).transpose(1, 2).contiguous().view(torch.uint8)


@dataclass
class Plan:
    """How one call's pairs sit in the kernel's row order. All device tensors."""
    order: torch.Tensor        # [P] int64: pair index (t * S + s) of sorted row i
    indptr: torch.Tensor       # [E + 1] int32: the kernel's m_indptr
    col: torch.Tensor          # [P] int64: activation-scale column of sorted row i
    valid: torch.Tensor        # [P] bool, pair order: the pair's id is in [0, E)
    m_pad: int                 # activation-scale columns (host constant)


def plan(expert_ids: torch.Tensor, n_experts: int) -> Plan:
    """Sort the ``[T, S]`` pairs by expert. Ids outside ``[0, E)`` sort last, past
    ``indptr[E]``. Shapes depend on ``T * S`` and ``E`` only."""
    E = int(n_experts)
    flat = expert_ids.reshape(-1).to(torch.int64)
    P = flat.numel()
    valid = (flat >= 0) & (flat < E)
    key = torch.where(valid, flat, torch.full_like(flat, E))
    order = torch.argsort(key, stable=True)
    counts = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)
    counts.scatter_add_(0, key, torch.ones_like(key))
    start = torch.zeros(E + 1, dtype=torch.int64, device=flat.device)
    start[1:] = torch.cumsum(counts[:E], 0)              # start[E] = first dropped row
    se = key[order]
    padded = (start + torch.arange(E + 1, device=flat.device) * (SF_M_ALIGN - 1)) \
        // SF_M_ALIGN * SF_M_ALIGN
    col = padded[se] + (torch.arange(P, device=flat.device) - start[se])
    m_pad = (P + E * (SF_M_ALIGN - 1) + SF_M_ALIGN - 1) // SF_M_ALIGN * SF_M_ALIGN
    return Plan(order=order, indptr=start.to(torch.int32), col=col, valid=valid, m_pad=m_pad)


def quant_act(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek's ``act_quant`` (ue8m0, block 128): e4m3 ``[R, K]`` and scale bytes
    ``[R, K/128]`` (`v4_grouped_moe_tiled.act_quant_ue8m0_torch`)."""
    from tnd.kernels.v4_grouped_moe_tiled import act_quant_ue8m0_torch
    return act_quant_ue8m0_torch(x, ACT_BLOCK)


def act_scale_buffer(K: int, m_pad: int, device) -> torch.Tensor:
    """The activation-scale buffer for K values per row: ``[cdiv(K/128, 4), m_pad]`` int32
    words. When K/128 is not a multiple of 4, the last word of every column ends in scale
    bytes past the row; they hold 127 (2^0), as `pack_act`'s padding does, and everything else
    starts at 0. Both the torch twin and the Triton glue allocate it here."""
    nblk = K // ACT_BLOCK
    rows = -(-nblk // SF_PACK)
    buf = torch.zeros(rows, m_pad, dtype=torch.int32, device=device)
    if nblk % SF_PACK:
        buf.view(torch.uint8).view(rows, m_pad, SF_PACK)[-1, :, nblk % SF_PACK:] = 127
    return buf


def pack_act(q: torch.Tensor, sa: torch.Tensor, rows: torch.Tensor | None,
             p: Plan) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernel operands from quantised rows. ``rows`` ``[P]`` picks the source row of each
    sorted pair (``order // S`` for w1|w3); ``None`` when ``q`` is already one row per pair
    in sorted order (w2's input). Returns (``a_q`` ``[P, K]``, ``a_scale`` bytes)."""
    if rows is not None:
        q, sa = q.index_select(0, rows), sa.index_select(0, rows)
    nblk = sa.shape[1]
    if nblk % SF_PACK:
        # pad to whole int32 words with scale 2^0; the kernel reads K/128 bytes per row
        sa = torch.nn.functional.pad(sa, (0, SF_PACK - nblk % SF_PACK), value=127)
    words = sa.contiguous().view(torch.int32).t()                       # [cdiv(K/128, 4), P]
    a_scale = act_scale_buffer(q.shape[1], p.m_pad, q.device)
    a_scale[:, p.col] = words
    return q.contiguous(), a_scale.view(torch.uint8)


def gemm(a_q, a_scale, b_q, b_scale, indptr, fn=None) -> torch.Tensor:
    """``[P, N]`` bf16, rows in ``a_q``'s (sorted) order. Rows past ``indptr[E]`` are
    zero (FlashInfer allocates the output with ``torch.zeros`` and no expert covers them)."""
    if fn is None:
        from flashinfer.fused_moe import cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4 as fn
    return fn(a_q, a_scale, b_q, b_scale, indptr, out_dtype=torch.bfloat16)


def grouped_gemm(x: torch.Tensor, packed: torch.Tensor, b_scale: torch.Tensor,
                 expert_ids: torch.Tensor) -> torch.Tensor:
    """``out[t, s] = act_quant(x[t]) @ dequant(packed[ids[t, s]])^T`` as ``[T, S, N]`` bf16,
    the contract of `v4_grouped_moe_tiled.grouped_mxfp4_gemm_tiled`. ``b_scale`` from
    `pack_weight_scales`. Pairs with an id outside ``[0, E)`` give zero rows."""
    T, S = expert_ids.shape
    E, N = packed.shape[0], packed.shape[1]
    p = plan(expert_ids, E)
    q, sa = quant_act(x)
    a_q, a_scale = pack_act(q, sa, p.order // S, p)
    y = gemm(a_q, a_scale, packed, b_scale, p.indptr)
    out = torch.empty_like(y)
    out[p.order] = y
    out = torch.where(p.valid.unsqueeze(1), out, torch.zeros((), dtype=out.dtype, device=out.device))
    return out.view(T, S, N)


# ---- one MoE layer -------------------------------------------------------------------------

def _swiglu_torch(gu: torch.Tensor, inter: int, limit: float, dtype) -> torch.Tensor:
    """V4's SwiGLU on ``[R, 2 inter]`` (halves layout: gate rows first), as
    `V4StackedExperts.forward`: fp32, up clamped both sides, gate from above; then ``dtype``."""
    gate = gu[:, :inter].float()
    up = gu[:, inter:].float()
    if limit > 0:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    return (torch.nn.functional.silu(gate) * up).to(dtype)


def layer_torch(x, expert_ids, weights, w13_packed, w13_scale, w2_packed, w2_scale,
                inter: int, limit: float, h_dtype=torch.bfloat16) -> torch.Tensor:
    """One routed-MoE layer on the kernel, glue in torch: ``[T, dim]`` fp32. The scales are
    `pack_weight_scales`' layout. The twin of `layer`."""
    T, S = expert_ids.shape
    E, dim = w2_packed.shape[0], w2_packed.shape[1]
    p = plan(expert_ids, E)
    xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    q, sa = quant_act(xb)
    a, s = pack_act(q, sa, p.order // S, p)
    gu = gemm(a, s, w13_packed, w13_scale, p.indptr)                     # [P, 2I] bf16, sorted
    h = _swiglu_torch(gu, inter, limit, h_dtype)                         # [P, I], sorted
    q2, sa2 = quant_act(h)
    a2, s2 = pack_act(q2, sa2, None, p)
    y = gemm(a2, s2, w2_packed, w2_scale, p.indptr)                      # [P, dim] bf16, sorted
    out = torch.empty(T * S, dim, dtype=torch.float32, device=x.device)
    out[p.order] = y.float()
    out = torch.where(p.valid.unsqueeze(1), out, torch.zeros((), device=x.device))
    return (out.view(T, S, dim) * weights.unsqueeze(-1).float()).sum(dim=1)


def layer(x, expert_ids, weights, w13_packed, w13_scale, w2_packed, w2_scale,
          inter: int, limit: float, h_dtype=torch.bfloat16) -> torch.Tensor:
    """One routed-MoE layer on FlashInfer's sm_120 kernel: ``[T, dim]`` fp32. On CUDA with
    Triton the glue is 6 kernels (module docstring); otherwise `layer_torch`. Same values:
    the activation and scale bytes of both GEMMs are equal; only the order of rows inside one
    expert may differ (the kernels place rows with atomics), and a row's output does not
    depend on its position. The final sum over a token's pairs may round differently in
    its last bit."""
    T, S = expert_ids.shape
    if not (HAVE_TRITON and x.is_cuda) or h_dtype != torch.bfloat16:
        return layer_torch(x, expert_ids, weights, w13_packed, w13_scale, w2_packed, w2_scale,
                           inter, limit, h_dtype)
    E, dim = w2_packed.shape[0], w2_packed.shape[1]
    K = x.shape[1]
    P = T * S
    dev = x.device
    if K % ACT_BLOCK or inter % ACT_BLOCK:
        raise ValueError(f"dim {K} and inter {inter} must be multiples of {ACT_BLOCK}")
    ids = expert_ids.reshape(-1)
    if not ids.is_contiguous():
        ids = ids.contiguous()
    m_pad = (P + E * (SF_M_ALIGN - 1) + SF_M_ALIGN - 1) // SF_M_ALIGN * SF_M_ALIGN
    BLOCK = 128
    BLOCK_E = triton.next_power_of_2(E + 1)
    cnt = torch.zeros(2 * (E + 1), dtype=torch.int32, device=dev)       # counts, cursors
    indptr = torch.empty(E + 1, dtype=torch.int32, device=dev)
    pos = torch.empty(P, dtype=torch.int32, device=dev)                 # sorted row of pair p
    colp = torch.empty(P, dtype=torch.int32, device=dev)                # scale column of pair p
    cols = torch.empty(P, dtype=torch.int32, device=dev)                # scale column of row i
    grid_p = (triton.cdiv(P, BLOCK),)
    _hist_kernel[grid_p](ids, cnt, P, E, BLOCK=BLOCK)
    _place_kernel[grid_p](ids, cnt, cnt[E + 1:], indptr, pos, colp, cols, P, E,
                          BLOCK=BLOCK, BLOCK_E=BLOCK_E)
    xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if xb.stride(1) != 1:
        xb = xb.contiguous()
    a = torch.empty(P, K, dtype=torch.float8_e4m3fn, device=dev)
    sa = act_scale_buffer(K, m_pad, dev)
    _quant_pack_kernel[(P, K // ACT_BLOCK)](xb, pos, colp, a, sa.view(torch.uint8), S, K, m_pad,
                                            xb.stride(0))
    gu = gemm(a, sa.view(torch.uint8), w13_packed, w13_scale, indptr)   # [P, 2I] bf16, sorted
    a2 = torch.empty(P, inter, dtype=torch.float8_e4m3fn, device=dev)
    sa2 = act_scale_buffer(inter, m_pad, dev)
    _swiglu_quant_pack_kernel[(P, inter // ACT_BLOCK)](
        gu, cols, a2, sa2.view(torch.uint8), inter, m_pad, float(limit), gu.stride(0),
        HAS_LIMIT=limit > 0)
    y = gemm(a2, sa2.view(torch.uint8), w2_packed, w2_scale, indptr)    # [P, dim] bf16, sorted
    out = torch.empty(T, dim, dtype=torch.float32, device=dev)
    BLOCK_D = 1024
    _combine_kernel[(T, triton.cdiv(dim, BLOCK_D))](
        y, pos, ids, weights, out, S, E, dim, y.stride(0), weights.stride(0), weights.stride(1),
        BLOCK_D=BLOCK_D)
    return out


if HAVE_TRITON:
    from triton.language.extra import libdevice

    @triton.jit
    def _hist_kernel(ids_ptr, cnt_ptr, P, E, BLOCK: tl.constexpr):
        """counts[key] += 1 per pair; key = the expert id, or E for an id outside [0, E)."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < P
        e = tl.load(ids_ptr + offs, mask=m, other=0).to(tl.int32)
        key = tl.where((e >= 0) & (e < E), e, E)
        tl.atomic_add(cnt_ptr + key, 1, mask=m)

    @triton.jit
    def _place_kernel(ids_ptr, cnt_ptr, cur_ptr, indptr_ptr, pos_ptr, colp_ptr, cols_ptr, P, E,
                      BLOCK: tl.constexpr, BLOCK_E: tl.constexpr):
        """Each pair's sorted row and activation-scale column. Every program computes
        start[e] (the exclusive scan of the counts) and writes it as m_indptr: all write the
        same values, so the order of the writes does not matter, and a program reads back
        start[key] after its own write. The row inside an expert's run comes from an atomic
        cursor, so rows of one expert may come in any order; pairs with key E land after
        start[E] = m_indptr[E]."""
        oe = tl.arange(0, BLOCK_E)
        cnt = tl.load(cnt_ptr + oe, mask=oe <= E, other=0)
        start = tl.cumsum(cnt, 0) - cnt
        tl.store(indptr_ptr + oe, start, mask=oe <= E)
        tl.debug_barrier()
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < P
        e = tl.load(ids_ptr + offs, mask=m, other=0).to(tl.int32)
        key = tl.where((e >= 0) & (e < E), e, E)
        start_k = tl.load(indptr_ptr + key, mask=m, other=0)
        slot = tl.atomic_add(cur_ptr + key, 1, mask=m)
        row = start_k + slot
        col = (start_k + key * 3) // 4 * 4 + slot          # compute_padded_offset, align 4
        tl.store(pos_ptr + offs, row, mask=m)
        tl.store(colp_ptr + offs, col, mask=m)
        tl.store(cols_ptr + row, col, mask=m)

    @triton.jit
    def _quant_block(v, row, b, col, aq_ptr, as_ptr, ld_a, m_pad):
        """DeepSeek's act_quant (ue8m0) of one 128-value block, as `act_quant_ue8m0_torch`:
        s = 2^ceil(log2(max(amax, 1e-4) / 448)) from the float's bits, q = e4m3(clamp(v / s)).
        Writes the block into row ``row`` of ``aq`` and its scale byte into column ``col``."""
        amax = tl.maximum(tl.max(tl.abs(v), 0), 1e-4) * (1.0 / 448.0)
        bits = amax.to(tl.int32, bitcast=True)
        ex = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        inv = ((127 - ex) << 23).to(tl.float32, bitcast=True)            # 2^-ex, exact
        q = tl.minimum(tl.maximum(v * inv, -448.0), 448.0).to(tl.float8e4nv)
        offs = b * 128 + tl.arange(0, 128)
        tl.store(aq_ptr + row.to(tl.int64) * ld_a + offs, q)
        tl.store(as_ptr + (b // 4).to(tl.int64) * (4 * m_pad) + col.to(tl.int64) * 4 + (b % 4),
                 (ex + 127).to(tl.uint8))

    @triton.jit
    def _quant_pack_kernel(x_ptr, pos_ptr, colp_ptr, aq_ptr, as_ptr, S, K, m_pad, stride_x):
        """w1|w3's operands: pair p's token row x[p // S], block b of 128, quantised into
        sorted row pos[p] and its scale column."""
        p = tl.program_id(0)
        b = tl.program_id(1)
        t = (p // S).to(tl.int64)
        v = tl.load(x_ptr + t * stride_x + b * 128 + tl.arange(0, 128)).to(tl.float32)
        _quant_block(v, tl.load(pos_ptr + p), b, tl.load(colp_ptr + p), aq_ptr, as_ptr, K, m_pad)

    @triton.jit
    def _swiglu_quant_pack_kernel(gu_ptr, cols_ptr, aq_ptr, as_ptr, I, m_pad, limit, stride_gu,
                                  HAS_LIMIT: tl.constexpr):
        """w2's operands from w1|w3's sorted output row i, block b: V4's SwiGLU in fp32
        (libdevice exp and division, as torch's silu), rounded to bf16 as the torch path's
        ``h.to(bf16)``, then quantised into the same row i."""
        i = tl.program_id(0)
        b = tl.program_id(1)
        offs = b * 128 + tl.arange(0, 128)
        base = gu_ptr + i.to(tl.int64) * stride_gu
        g = tl.load(base + offs).to(tl.float32)
        u = tl.load(base + I + offs).to(tl.float32)
        if HAS_LIMIT:
            u = tl.minimum(tl.maximum(u, -limit), limit)
            g = tl.minimum(g, limit)
        h = libdevice.div_rn(g, 1.0 + libdevice.exp(-g)) * u
        h = h.to(tl.bfloat16).to(tl.float32)
        _quant_block(h, i, b, tl.load(cols_ptr + i), aq_ptr, as_ptr, I, m_pad)

    @triton.jit
    def _combine_kernel(y_ptr, pos_ptr, ids_ptr, w_ptr, out_ptr, S, E, D, stride_y,
                        stride_wt, stride_ws, BLOCK_D: tl.constexpr):
        """out[t] = sum over s of weight[t, s] * y[pos[t S + s]] in fp32; a pair whose id is
        outside [0, E) adds nothing."""
        t = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        m = offs < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for s in range(S):
            pp = t * S + s
            e = tl.load(ids_ptr + pp)
            valid = (e >= 0) & (e < E)
            i = tl.load(pos_ptr + pp).to(tl.int64)
            wt = tl.load(w_ptr + t * stride_wt + s * stride_ws).to(tl.float32)
            y = tl.load(y_ptr + i * stride_y + offs, mask=m & valid, other=0.0).to(tl.float32)
            acc += tl.where(valid, y * wt, 0.0)
        tl.store(out_ptr + t.to(tl.int64) * D + offs, acc, mask=m)

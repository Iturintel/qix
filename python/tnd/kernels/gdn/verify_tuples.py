# TND kernel (not vendored). Tuple verify and replay of the Gated DeltaNet recurrent state, for a
# speculative verify step that must read the state without writing it and later fold only the
# accepted positions into it, bit for bit.
#
# Semantics come from qvac-grid `patches/sglang/0005-gdn-lossless-tuple-verify.patch`
# (https://github.com/tetherto/qvac-grid, Apache-2.0; the patch targets SGLang, also Apache-2.0).
# Taken from it: the three per-position values it stores (the corrected value `u`, the L2-normalised
# `k` and the log-decay `g`), and the replay `h = fma(k outer u, h * exp(g))` with the decay multiply
# rounded before the fma, spelled as inline PTX `mul.rn.f32` then `fma.rn.f32` so that LLVM cannot
# contract across them. TND's own: the `[slots, HV, K, V]` state layout (the patch uses V first), the
# argument conventions of `fused_recurrent.fused_recurrent_gated_delta_rule_fwd` (fla-org/
# flash-linear-attention, MIT, vendored in that file), and the pure-torch reference.
#
# The recurrence of `fused_recurrent_verify_tuples` is the one of `fused_recurrent`, with one change:
# its state update is `decay_rank1_update`, the same function `replay_verify_tuples` applies, so a
# replayed state equals the state the verify recurrence holds at that position.

"""Tuple verify and replay of the Gated DeltaNet state (``tnd.kernels.gdn.verify_tuples``).

A speculative verify step runs ``T`` draft tokens through a layer's recurrence. It must not write the
layer's state: most draft tokens may be rejected. Instead of a full ``[HV, K, V]`` state per
position, it stores three small tensors per position and value head:

- ``u``, the corrected value ``beta * (v - S^T k)`` (``[V]``, fp32),
- ``k``, the L2-normalised key (``[K]``, fp32),
- ``g``, the log-decay (a scalar, fp32).

Position ``t`` then updates a state as ``S <- k outer u + exp(g) * S``. Once the verifier knows how many
positions were accepted, `replay_verify_tuples` applies that update ``steps + 1`` times to the state
slot. No full state is ever stored per draft position.

Two entry points, each with a Triton kernel (CUDA tensors) and a pure-torch reference (any other
tensor, or a host without Triton):

- `fused_recurrent_verify_tuples`: the recurrence for ``T`` positions per row. Reads
  ``ssm[slots[i]]``, never writes ``ssm``, returns every position's output and writes the tuples.
- `replay_verify_tuples`: folds positions ``0..steps[i]`` of tuple row ``rows[i]`` into a slot.

The state is one layer's pool ``ssm [slots, HV, K, V]`` in fp32, K outer and V inner, as
``fused_recurrent_gated_delta_rule`` reads it (``state_v_first=False``).
"""

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # no Triton: the pure-torch reference below is the only backend
    triton = None
    tl = None

HAS_TRITON = triton is not None

_BACKENDS = ('auto', 'kernel', 'reference')
_INDEX_DTYPES = (torch.int32, torch.int64)


# ------------------------------------------------------------------------------------ reference


def _exp_f32(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _decay_factor(g: torch.Tensor) -> torch.Tensor:
    """``exp(g)`` in fp32, one value at a time in double precision.

    `torch.exp` is not promised to return the same bits for one value when it sits in a vector lane
    of a long tensor and when it sits in the scalar tail of a short one. The recurrence calls this on
    ``[N, HV]`` and the replay on ``[HV]``, so each element gets the same factor wherever it sits:
    that is what makes the two paths equal by construction.
    """
    values = [_exp_f32(x) for x in g.reshape(-1).tolist()]
    return torch.tensor(values, dtype=torch.float32, device=g.device).reshape(g.shape)


def decay_rank1_update(h: torch.Tensor, e: torch.Tensor, k: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """One position's state update, ``h * e`` rounded to fp32, then ``k outer u`` added in one rounding.

    ``h [..., K, V]``, ``e [...]`` (the decay factor ``exp(g)``), ``k [..., K]``, ``u [..., V]``, all
    fp32. The reference recurrence and the reference replay both call this one function, so they
    cannot disagree. The single rounding of the add emulates the kernels' ``fma.rn.f32`` by exact
    products and a sum in fp64; the two can differ by one fp32 ulp when the fp64 sum lands exactly on
    an fp32 rounding tie.
    """
    decayed = h * e[..., None, None]
    exact = k.double()[..., :, None] * u.double()[..., None, :] + decayed.double()
    return exact.float()


def reference_recurrence(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
                         beta: torch.Tensor, scale: float, h0: torch.Tensor, *,
                         use_qk_l2norm_in_kernel: bool = False, use_gate_in_kernel: bool = False,
                         A_log: torch.Tensor | None = None, dt_bias: torch.Tensor | None = None,
                         use_beta_sigmoid_in_kernel: bool = False):
    """The verify recurrence in torch, for ``N`` rows that each start from their own state.

    ``q, k [N, T, H, K]``, ``v [N, T, HV, V]``, ``g, beta [N, T, HV]``, ``h0 [N, HV, K, V]`` (fp32; it
    is not modified). The arguments mean what they mean in ``fused_recurrent_gated_delta_rule``.

    Returns ``(o, u, k_tuple, g_tuple, h_final)``, all fp32: ``o [N, T, HV, V]``, ``u [N, T, HV, V]``,
    ``k_tuple [N, T, HV, K]`` (L2-normalised, repeated to the value heads), ``g_tuple [N, T, HV]``
    (the log-decay after the in-kernel gate) and ``h_final [N, HV, K, V]``, the state after ``T``
    tokens.
    """
    N, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    q, k, v, g, beta = q.float(), k.float(), v.float(), g.float(), beta.float()
    if use_qk_l2norm_in_kernel:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = (q * scale).repeat_interleave(HV // H, dim=2)
    k = k.repeat_interleave(HV // H, dim=2)
    if use_beta_sigmoid_in_kernel:
        beta = torch.sigmoid(beta)
    if use_gate_in_kernel:
        x = g if dt_bias is None else g + dt_bias.float()
        g = -torch.exp(A_log.float()) * torch.where(x < 20.0, torch.log(1 + torch.exp(x)), x)

    h = h0.float().clone()
    outputs, corrected = [], []
    for t in range(T):
        e = _decay_factor(g[:, t])
        decayed = h * e[..., None, None]
        k_t = k[:, t]
        u = beta[:, t, :, None] * (v[:, t] - (decayed * k_t[..., :, None]).sum(-2))
        h = decay_rank1_update(h, e, k_t, u)
        outputs.append((h * q[:, t][..., :, None]).sum(-2))
        corrected.append(u)
    o = torch.stack(outputs, 1) if outputs else h.new_zeros(N, 0, HV, V)
    u = torch.stack(corrected, 1) if corrected else h.new_zeros(N, 0, HV, V)
    return o, u, k, g, h


def _reference_verify(q, k, v, g, beta, scale, ssm, slots, o, u_out, k_out, g_out, flags):
    """`fused_recurrent_verify_tuples` on the reference: valid rows only, as the kernel skips a pad row."""
    valid = ((slots >= 0) & (slots < ssm.shape[0])).nonzero().flatten()
    if valid.numel() == 0:
        return
    source = slots[valid].long()
    o_f, u, k_t, g_t, _ = reference_recurrence(q[valid], k[valid], v[valid], g[valid], beta[valid],
                                               scale, ssm[source], **flags)
    o[valid] = o_f.to(o.dtype)
    u_out[valid] = u
    k_out[valid] = k_t
    g_out[valid] = g_t


def _reference_replay(ssm, u, k, g, slots, rows, steps, dest):
    """`replay_verify_tuples` on the reference: one request at a time, state read before it is written."""
    num_slots, num_rows, T = ssm.shape[0], u.shape[0], u.shape[1]
    targets = slots if dest is None else dest
    for source, row, step, target in zip(slots.tolist(), rows.tolist(), steps.tolist(), targets.tolist()):
        if step < 0 or not 0 <= source < num_slots or not 0 <= target < num_slots \
                or not 0 <= row < num_rows:
            continue
        h = ssm[source].clone()
        for t in range(min(step + 1, T)):
            h = decay_rank1_update(h, _decay_factor(g[row, t]), k[row, t], u[row, t])
        ssm[target] = h


# --------------------------------------------------------------------------------------- kernels

if HAS_TRITON:
    from tnd.kernels.gdn import configs
    from tnd.kernels.gdn._utils import IS_NVIDIA, custom_device_ctx
    from tnd.kernels.gdn.op import exp
    from tnd.kernels.gdn.softplus import softplus

    @triton.jit
    def _mul_rn_f32(left, right):
        # The decayed state is also read by the delta reduction, so its rounding is part of the
        # recurrence. Spelled as one instruction so LLVM cannot contract it into the add below.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [left, right],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fma_rn_f32(left, right, addend):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [left, right, addend],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _decay(h, e, USE_PTX: tl.constexpr):
        """``h * e``, rounded to fp32."""
        if USE_PTX:
            return _mul_rn_f32(h, e)
        else:
            return h * e

    @triton.jit
    def _rank1(k, u, decayed, USE_PTX: tl.constexpr):
        """``decayed + k outer u`` in one rounding on an NVIDIA GPU. The interpreter and any other
        target take two roundings; verify and replay take the same branch, so they still agree."""
        if USE_PTX:
            return _fma_rn_f32(k, u, decayed)
        else:
            return decayed + k * u

    @triton.jit(do_not_specialize=['num_slots'])
    def _verify_tuples_kernel(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        o,
        ssm,
        slots,
        u_out,
        k_out,
        g_out,
        scale,
        num_slots,
        T: tl.constexpr,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
        USE_GATE_IN_KERNEL: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        APPLY_BETA_SIGMOID: tl.constexpr,
        USE_PTX: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v, i_nh = pid % NV, pid // NV
        i_n, i_hv = i_nh // HV, i_nh % HV
        i_h = i_hv // (HV // H)

        # A pad row (slot -1) or a slot past the pool: return before any load or store, so `o` and
        # the tuples stay unwritten for it.
        i_slot = tl.load(slots + i_n).to(tl.int64)
        if i_slot < 0:
            return
        if i_slot >= num_slots:
            return

        bos = i_n * T
        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]

        p_q = q + (bos * H + i_h) * K + o_k
        p_k = k + (bos * H + i_h) * K + o_k
        p_v = v + (bos * HV + i_hv) * V + o_v
        p_g = g + bos * HV + i_hv
        p_beta = beta + bos * HV + i_hv
        p_o = o + (bos * HV + i_hv) * V + o_v
        p_u = u_out + (bos * HV + i_hv) * V + o_v
        p_kt = k_out + (bos * HV + i_hv) * K + o_k
        p_gt = g_out + bos * HV + i_hv

        # Read only: this kernel never stores to `ssm`.
        p_h0 = ssm + (i_slot * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

        for _ in tl.range(0, T):
            b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            b_beta = tl.load(p_beta).to(tl.float32)
            if APPLY_BETA_SIGMOID:
                b_beta = tl.sigmoid(b_beta)

            b_g = tl.load(p_g).to(tl.float32)
            if USE_GATE_IN_KERNEL:
                b_A = tl.load(A_log + i_hv).to(tl.float32)
                if HAS_DT_BIAS:
                    b_g = b_g + tl.load(dt_bias + i_hv).to(tl.float32)
                b_g = -exp(b_A) * softplus(b_g)

            b_hd = _decay(b_h, exp(b_g), USE_PTX)
            b_u = b_beta * (b_v - tl.sum(b_hd * b_k[:, None], 0))
            b_h = _rank1(b_k[:, None], b_u[None, :], b_hd, USE_PTX)
            b_o = tl.sum(b_h * b_q[:, None], 0)

            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)
            tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=mask_v)
            # k and g do not depend on the V block: one program per (row, value head) stores them.
            if i_v == 0:
                tl.store(p_kt, b_k.to(p_kt.dtype.element_ty), mask=mask_k)
                tl.store(p_gt, b_g.to(p_gt.dtype.element_ty))

            p_q += H * K
            p_k += H * K
            p_v += HV * V
            p_g += HV
            p_beta += HV
            p_o += HV * V
            p_u += HV * V
            p_kt += HV * K
            p_gt += HV

    @triton.jit(do_not_specialize=['num_slots', 'num_rows'])
    def _replay_tuples_kernel(
        ssm,
        u,
        k,
        g,
        slots,
        rows,
        steps,
        dest,
        num_slots,
        num_rows,
        T: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        USE_DEST: tl.constexpr,
        USE_PTX: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        NV = tl.cdiv(V, BV)
        i_v, i_nh = pid % NV, pid // NV
        i_n, i_hv = i_nh // HV, i_nh % HV

        # A request that is not valid returns before any load or store of the state. One check per
        # line: a scalar branch each, as `fused_recurrent` does for its pad rows.
        step = tl.load(steps + i_n)
        if step < 0:
            return
        i_slot = tl.load(slots + i_n).to(tl.int64)
        if i_slot < 0:
            return
        if i_slot >= num_slots:
            return
        if USE_DEST:
            i_dest = tl.load(dest + i_n).to(tl.int64)
            if i_dest < 0:
                return
            if i_dest >= num_slots:
                return
        else:
            i_dest = i_slot
        i_row = tl.load(rows + i_n).to(tl.int64)
        if i_row < 0:
            return
        if i_row >= num_rows:
            return

        o_k = tl.arange(0, BK)
        o_v = i_v * BV + tl.arange(0, BV)
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]

        b_h = tl.load(ssm + (i_slot * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :],
                      mask=mask_h, other=0).to(tl.float32)

        base = i_row * T
        p_u = u + (base * HV + i_hv) * V + o_v
        p_k = k + (base * HV + i_hv) * K + o_k
        p_g = g + base * HV + i_hv
        for t in tl.range(0, T):
            if t <= step:
                b_g = tl.load(p_g).to(tl.float32)
                b_u = tl.load(p_u, mask=mask_v, other=0).to(tl.float32)
                b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
                b_h = _rank1(b_k[:, None], b_u[None, :], _decay(b_h, exp(b_g), USE_PTX), USE_PTX)
            p_u += HV * V
            p_k += HV * K
            p_g += HV

        p_ht = ssm + (i_dest * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

    def replay_launch_config(K: int, V: int) -> dict:
        """``BV`` and ``num_warps`` of the replay kernel. UNMEASURED: the replay is elementwise (no
        reduction), so the tile shape cannot change a result. ``BV = min(32, next_pow2(V))`` and
        ``num_warps`` aims at 32 fp32 state values a thread (4 warps at K = V = 128), capped at 8.
        Candidates to measure on sm_90, sm_100/103 and sm_120: BV in {16, 32, 64, 128} x num_warps in
        {1, 2, 4, 8} at K = V = 128, T in {2, 4, 8}, against the same replay done by T launches of
        `fused_recurrent`."""
        BV = min(32, triton.next_power_of_2(V))
        tile = triton.next_power_of_2(K) * BV
        return {'BV': BV, 'num_warps': min(8, triton.next_power_of_2(max(1, tile // 1024)))}

    def _launch_verify(q, k, v, g, beta, scale, ssm, slots, u_out, k_out, g_out, o, *,
                       use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias,
                       use_beta_sigmoid_in_kernel):
        N, T, H, K = k.shape
        HV, V = v.shape[2], v.shape[3]
        # The recurrence's own launch config: the same tile and warps give `tl.sum` the same order of
        # additions as `fused_recurrent`, so `u` and `o` are computed the way it computes them.
        cfg = configs.fused_recurrent(q.device, K, V, False, False, False)
        BV = cfg.pop('BV')
        grid = (triton.cdiv(V, BV) * N * HV,)
        with custom_device_ctx(q.device.index if q.is_cuda else None):
            _verify_tuples_kernel[grid](
                q=q, k=k, v=v, g=g, beta=beta,
                A_log=A_log.contiguous() if use_gate_in_kernel else None,
                dt_bias=dt_bias.contiguous() if use_gate_in_kernel and dt_bias is not None else None,
                o=o, ssm=ssm, slots=slots, u_out=u_out, k_out=k_out, g_out=g_out,
                scale=scale, num_slots=ssm.shape[0],
                T=T, H=H, HV=HV, K=K, V=V, BK=triton.next_power_of_2(K), BV=BV,
                USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                USE_GATE_IN_KERNEL=use_gate_in_kernel,
                HAS_DT_BIAS=use_gate_in_kernel and dt_bias is not None,
                APPLY_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
                USE_PTX=IS_NVIDIA,
                **cfg,
            )

    def _launch_replay(ssm, u, k, g, slots, rows, steps, dest):
        HV, K, V = ssm.shape[1], ssm.shape[2], ssm.shape[3]
        cfg = replay_launch_config(K, V)
        BV = cfg.pop('BV')
        grid = (triton.cdiv(V, BV) * slots.shape[0] * HV,)
        with custom_device_ctx(ssm.device.index if ssm.is_cuda else None):
            _replay_tuples_kernel[grid](
                ssm=ssm, u=u, k=k, g=g, slots=slots, rows=rows, steps=steps, dest=dest,
                num_slots=ssm.shape[0], num_rows=u.shape[0],
                T=u.shape[1], HV=HV, K=K, V=V, BK=triton.next_power_of_2(K), BV=BV,
                USE_DEST=dest is not None, USE_PTX=IS_NVIDIA,
                **cfg,
            )


# ----------------------------------------------------------------------------------- public API


def _use_kernel(backend: str, ssm: torch.Tensor) -> bool:
    if backend not in _BACKENDS:
        raise ValueError(f'`backend` is one of {_BACKENDS}, got {backend!r}.')
    if backend == 'reference':
        return False
    if backend == 'kernel':
        if not HAS_TRITON:
            raise RuntimeError('backend="kernel" needs Triton, which is not importable.')
        return True
    return HAS_TRITON and ssm.is_cuda


def _check_tensor(name: str, t: torch.Tensor, shape: tuple, dtype: torch.dtype | None,
                  device: torch.device, contiguous: bool = False) -> None:
    if tuple(t.shape) != shape:
        raise ValueError(f'`{name}` must have shape {list(shape)}, got {list(t.shape)}.')
    if dtype is not None and t.dtype != dtype:
        raise ValueError(f'`{name}` must be {dtype}, got {t.dtype}.')
    if t.device != device:
        raise ValueError(f'`{name}` must be on {device}, got {t.device}.')
    if contiguous and not t.is_contiguous():
        raise ValueError(f'`{name}` is written or read in place and must be contiguous.')


def _check_index(name: str, t: torch.Tensor, n: int, device: torch.device) -> None:
    if t.dtype not in _INDEX_DTYPES:
        raise ValueError(f'`{name}` must be an int32 or int64 tensor, got {t.dtype}.')
    _check_tensor(name, t, (n,), None, device)


@torch.no_grad()
def fused_recurrent_verify_tuples(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None,
    ssm: torch.Tensor,
    slots: torch.Tensor,
    u_out: torch.Tensor,
    k_out: torch.Tensor,
    g_out: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_beta_sigmoid_in_kernel: bool = False,
    backend: str = 'auto',
) -> torch.Tensor:
    """Run ``T`` positions per row from the state in ``ssm[slots[i]]``, store the tuples, keep ``ssm``.

    Every row has the same ``T`` positions. A caller whose rows hold fewer valid draft tokens pads
    them to ``T``; the padded positions are computed and ignored, because `replay_verify_tuples` stops
    at ``steps[i]``.

    Args:
        q, k: ``[N, T, H, K]``. ``v``: ``[N, T, HV, V]``, with ``HV % H == 0`` (key head
            ``i_hv // (HV // H)`` serves value head ``i_hv``).
        g: ``[N, T, HV]``, the log-decay, or the raw gate input with ``use_gate_in_kernel``.
        beta: ``[N, T, HV]``, post-sigmoid, or raw logits with ``use_beta_sigmoid_in_kernel``. One
            beta per value head only (``fused_recurrent`` also takes one per value element).
        scale: multiplies ``q``; ``None`` means ``K ** -0.5``.
        ssm: one layer's state pool ``[slots, HV, K, V]``, fp32, contiguous. Read, never written.
        slots: ``[N]`` int32 or int64; row ``i`` starts from ``ssm[slots[i]]``. A slot below 0 or at
            or past ``ssm.shape[0]`` marks a pad row: nothing is read or written for it, and its
            ``o`` and tuples are unspecified.
        u_out: ``[R, T, HV, V]`` fp32, ``k_out``: ``[R, T, HV, K]`` fp32, ``g_out``: ``[R, T, HV]``
            fp32, all contiguous, ``R >= N``. Row ``i`` writes tuple row ``i``. ``k_out`` holds the
            L2-normalised key repeated to the value heads. ``g_out`` holds the log-decay after the
            in-kernel gate.
        out: optional preallocated output ``[N, T, HV, V]``, contiguous, ``v``'s dtype.
        use_qk_l2norm_in_kernel, use_gate_in_kernel, A_log, dt_bias, use_beta_sigmoid_in_kernel: as
            in ``fused_recurrent_gated_delta_rule``. ``A_log`` and ``dt_bias`` are ``[HV]``.
        backend: ``'auto'`` uses the Triton kernel for a CUDA ``ssm`` when Triton imports, else the
            reference; ``'kernel'`` and ``'reference'`` force one (``'kernel'`` on CPU tensors runs
            under ``TRITON_INTERPRET=1``).

    Returns ``o [N, T, HV, V]`` in ``v``'s dtype, equal to the output of
    ``fused_recurrent_gated_delta_rule`` for the same rows.
    """
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError('`k` must be [N, T, H, K] and `v` [N, T, HV, V].')
    N, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[3]
    if HV % H != 0:
        raise ValueError(f'num_v_heads (HV={HV}) must be divisible by num_heads (H={H}).')
    device = ssm.device
    _check_tensor('q', q, (N, T, H, K), None, device)
    _check_tensor('k', k, (N, T, H, K), None, device)
    _check_tensor('v', v, (N, T, HV, V), None, device)
    _check_tensor('g', g, (N, T, HV), None, device)
    _check_tensor('beta', beta, (N, T, HV), None, device)
    _check_tensor('ssm', ssm, (ssm.shape[0], HV, K, V), torch.float32, device, contiguous=True)
    _check_index('slots', slots, N, device)
    rows = u_out.shape[0]
    if rows < N:
        raise ValueError(f'`u_out` has {rows} tuple rows for {N} rows.')
    _check_tensor('u_out', u_out, (rows, T, HV, V), torch.float32, device, contiguous=True)
    _check_tensor('k_out', k_out, (rows, T, HV, K), torch.float32, device, contiguous=True)
    _check_tensor('g_out', g_out, (rows, T, HV), torch.float32, device, contiguous=True)
    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError('`A_log` must be provided when `use_gate_in_kernel=True`.')
        _check_tensor('A_log', A_log, (HV,), None, device)
        if dt_bias is not None:
            _check_tensor('dt_bias', dt_bias, (HV,), None, device)
    use_kernel = _use_kernel(backend, ssm)
    if out is None:
        o = torch.empty_like(v) if use_kernel else torch.zeros_like(v)
    else:
        _check_tensor('out', out, (N, T, HV, V), v.dtype, device, contiguous=True)
        o = out
    if scale is None:
        scale = K ** -0.5
    if N == 0 or T == 0:
        return o

    flags = dict(use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, use_gate_in_kernel=use_gate_in_kernel,
                 A_log=A_log, dt_bias=dt_bias, use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel)
    if use_kernel:
        _launch_verify(q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(),
                       beta.contiguous(), scale, ssm, slots.contiguous(), u_out, k_out, g_out, o,
                       **flags)
    else:
        _reference_verify(q, k, v, g, beta, scale, ssm, slots, o, u_out, k_out, g_out, flags)
    return o


@torch.no_grad()
def replay_verify_tuples(
    ssm: torch.Tensor,
    u: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    steps: torch.Tensor,
    dest: torch.Tensor | None = None,
    *,
    backend: str = 'auto',
) -> None:
    """Fold the accepted positions of each request into a state slot.

    For request ``i``, apply tuple positions ``0..steps[i]`` of tuple row ``rows[i]`` to
    ``ssm[slots[i]]``, in order, each as ``h = k outer u + exp(g) * h`` with the product rounded
    before the add (`decay_rank1_update`), and store the result in ``ssm[dest[i]]``, or in
    ``ssm[slots[i]]`` when ``dest`` is None. The result equals, bit for bit, the state that
    `fused_recurrent_verify_tuples` holds after the same positions, because both apply the same update
    to the same stored ``u``, ``k`` and ``g``.

    A request is skipped, with nothing read or written, when ``steps[i] < 0`` or when ``slots[i]``,
    ``dest[i]`` or ``rows[i]`` is below 0 or at or past its range (``ssm.shape[0]``, ``ssm.shape[0]``,
    ``u.shape[0]``). A ``steps[i]`` past the last position replays all ``T`` positions.

    The requests run in no order. The caller keeps the ``slots`` distinct from each other, and every
    ``dest[i]`` out of every ``slots[j]`` with ``j != i``.

    Args:
        ssm: ``[slots, HV, K, V]`` fp32, contiguous, updated in place.
        u: ``[R, T, HV, V]``, k: ``[R, T, HV, K]``, g: ``[R, T, HV]``, fp32, contiguous: the tuples
            `fused_recurrent_verify_tuples` wrote.
        slots, rows, steps, dest: ``[n]`` int32 or int64.
        backend: as in `fused_recurrent_verify_tuples`.
    """
    if ssm.ndim != 4:
        raise ValueError('`ssm` must be [slots, HV, K, V].')
    _, HV, K, V = ssm.shape
    device = ssm.device
    R, T = u.shape[0], u.shape[1]
    _check_tensor('ssm', ssm, tuple(ssm.shape), torch.float32, device, contiguous=True)
    _check_tensor('u', u, (R, T, HV, V), torch.float32, device, contiguous=True)
    _check_tensor('k', k, (R, T, HV, K), torch.float32, device, contiguous=True)
    _check_tensor('g', g, (R, T, HV), torch.float32, device, contiguous=True)
    n = slots.shape[0]
    _check_index('slots', slots, n, device)
    _check_index('rows', rows, n, device)
    _check_index('steps', steps, n, device)
    if dest is not None:
        _check_index('dest', dest, n, device)
    use_kernel = _use_kernel(backend, ssm)
    if n == 0:
        return
    if use_kernel:
        _launch_replay(ssm, u, k, g, slots.contiguous(), rows.contiguous(), steps.contiguous(),
                       None if dest is None else dest.contiguous())
    else:
        _reference_replay(ssm, u, k, g, slots, rows, steps, dest)

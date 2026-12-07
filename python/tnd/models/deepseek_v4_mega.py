"""DeepSeek-V4's FFN half on DeepGEMM's mega kernels (``TND_V4_FFN=mega``).

The FFN half of one layer is: the mHC step (fold the attention output into the 4 copies of
the hidden state, mix them into one normalised input), the gate (6 of 256 experts), the
routed experts, the shared expert, their sum. TND runs it as ~18 launches
(`hc_step`, `V4Gate`, `mxfp8_quantize`, the TRT-LLM MoE, `V4Expert`, an add). With
``TND_V4_FFN=mega`` it runs as one tag clear and three DeepGEMM kernels:

    mega_mhc -> bf16_mega_gate -> fp8_fp4_mega_moe

`mega_mhc` writes the FP8 input and its scales straight into Mega MoE's buffer, the gate
writes the expert ids and weights there, and Mega MoE runs the routed experts, the shared
expert and the sum (under expert parallelism also the exchange between GPUs). The
DeepGEMM mega-kernel plan holds the M1-M4 measurements and the design.

Pieces:
  * `ffn_backend` reads the flag; `mega_unavailable_reason` says why a host cannot run it.
  * `convert_stack` runs at load. Each layer's routed experts move from the TRT-LLM layout to
    DeepGEMM's (the TRT-LLM copy is freed: 137 GiB does not fit twice), and the shared
    expert, the mHC parameters and the gate get the forms the kernels read. The MTP block's
    FFN is converted with the main layers (`ffn_blocks`). It runs `MegaLayer.step` on its
    fused mHC branch and `MegaLayer.staged` on the other (`V4MTPBlock.block`).
  * `MegaFFNContext` owns Mega MoE's buffers. On one GPU two: D for the decode side and P for
    the prefill side of a mixed step, which runs both on two streams at once
    (`model_runner._forward_overlap`). Under expert parallelism two per GPU on an NCCL group:
    D, sized for the decode rows, for every forward whose group-agreed rows fit it, and P,
    sized for a prompt step, for the rest (`MegaFFNContext.buffer_for`).
  * `MegaLayer.step` is the chain the fused layer loops call; `MegaLayer.staged` serves every
    other caller of `V4MoE.forward` (quantise, copy into the buffer, gate, Mega MoE).

The tag clear: Mega MoE's combine waits until a peer's `combine_ready_grid_idx` slot equals
its own launch number (%gridid + 1) and never clears the slot. A CUDA-graph node keeps one
grid id across replays, so a replay could accept the previous replay's tag and sum stale
results (M1: wrong outputs on 2-100 % of replays with one Mega MoE node per graph, EP2).
Zeroing this GPU's slots before every call fixes it; a peer cannot write them before both
pass the dispatch NVLink barrier, which comes after the memset.
"""
from __future__ import annotations

import contextlib
import logging
import os

import torch

from tnd._ep_ledger import LEDGER as _LEDGER
from tnd.kernels.v4_mhc_fused import dg_num_sms, dg_sms_for

logger = logging.getLogger(__name__)

FFN_BACKENDS = ("auto", "tnd", "mega")
_TAG_OFFSET = 128            # offsetof(MegaMoESignals, combine_ready_grid_idx): bytes into the buffer
_POST_SCALE = 2.0            # V4: post = 2 * sigmoid(.)


def ffn_backend() -> str:
    """``TND_V4_FFN``: ``auto`` (unset), ``tnd`` or ``mega``. Anything else raises.

    ``auto`` runs the mega chain wherever `auto_skip_reason` finds nothing against it (one GPU,
    sm_100 family, DeepGEMM with the mega kernels, the TRT-LLM expert layout) and TND's FFN
    half everywhere else, with one log line naming why. ``mega`` forces it and refuses loudly;
    ``tnd`` keeps TND's kernels."""
    v = os.environ.get("TND_V4_FFN", "").strip().lower() or "auto"
    if v not in FFN_BACKENDS:
        raise ValueError(f"TND_V4_FFN={v!r}: expected one of {FFN_BACKENDS}")
    return v


def ep_decode_buffer_on() -> bool:
    """``TND_V4_MEGA_EP_DECODE_BUFFER`` (default ``1``): under EP, Mega MoE gets a decode-sized
    buffer beside the prompt-sized one (`MegaFFNContext`). ``0`` keeps one buffer, the layout
    before 2026-11-25, for the A/B. Every rank must read the same value (`_setup_mega_ffn`
    checks it across the group)."""
    return os.environ.get("TND_V4_MEGA_EP_DECODE_BUFFER", "1").strip() != "0"


def mega_unavailable_reason(dim: int, inter: int, n_experts: int, topk: int, hc_mult: int) -> str | None:
    """Why this host or this model cannot run the mega FFN, or None."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    major, _ = torch.cuda.get_device_capability()
    if major != 10:
        return f"the mega kernels are sm_100-family only; this GPU is sm_{major}x"
    try:
        import deep_gemm  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return f"deep_gemm does not import ({e})"
    for name in ("mega_mhc", "bf16_mega_gate", "fp8_fp4_mega_moe", "get_symm_buffer_for_mega_moe",
                 "transform_weights_for_mega_moe", "get_block_m_for_mega_moe"):
        if not hasattr(deep_gemm, name):
            return f"deep_gemm has no {name} (needs the mega kernels, DeepGEMM 5081f851 or later)"
    if hc_mult != 4:
        return f"mega_mhc needs hc_mult 4, got {hc_mult}"
    if dim % 1024:
        return f"mega_mhc needs hidden % 1024 == 0, got {dim}"
    if dim % 256 or inter % 128:
        return f"Mega MoE needs hidden % 256 and intermediate % 128, got {dim}, {inter}"
    if n_experts > 512 or topk + 1 > 32:
        return f"Mega MoE / the gate need experts <= 512 and topk + 1 <= 32, got {n_experts}, {topk}"
    # `MegaLayer.staged` quantises with FlashInfer's mxfp8_quantize; a jit-cache with
    # no image for this GPU (cu128 on sm_103) fails it at the first call.
    from tnd.flashinfer_toolchain import mxfp8_quantize_usable
    usable, why = mxfp8_quantize_usable()
    if not usable:
        return f"FlashInfer's mxfp8_quantize cannot run here ({why})"
    return None


def _e8m0_fp32(b: torch.Tensor) -> torch.Tensor:
    return (b.to(torch.int32) << 23).view(torch.float32)


def _cat_mn_major(parts):
    """Row-concatenate MN-major (column-major) int32 scale tensors."""
    n = sum(p.shape[0] for p in parts)
    out = torch.empty_strided((n, parts[0].shape[1]), (1, -(-n // 4) * 4),
                              dtype=parts[0].dtype, device=parts[0].device)
    lo = 0
    for p in parts:
        out[lo:lo + p.shape[0]].copy_(p)
        lo += p.shape[0]
    return out


def _per32_scales(lin):
    """An `Fp8BlockLinear`'s FP8 bytes and its 128x128 E8M0 block scales as the per-32
    packed-UE8M0, MN-major scales Mega MoE reads. Exact: each 128x128 block's scale is
    repeated over its 128 rows and its four 32-column groups."""
    import deep_gemm
    n, k = lin.weight.shape
    s = _e8m0_fp32(lin.scale).repeat_interleave(128, 0)[:n].repeat_interleave(4, 1)[:, :k // 32]
    packed = deep_gemm.pack_ue8m0_to_int(s.contiguous())
    mn = torch.empty_strided(packed.shape, (1, -(-n // 4) * 4), dtype=packed.dtype, device=packed.device)
    mn.copy_(packed)
    return lin.weight.view(torch.float8_e4m3fn).contiguous(), mn


class MegaLayer:
    """One layer's FFN half in the forms the mega kernels read, and the two ways to run it."""

    def __init__(self, blk, moe):
        import deep_gemm
        from tnd.models.deepseek_v4_stacked_experts import trtllm_relayout_inverse
        self.dg = deep_gemm
        # The V4MoE this layer runs for: the exchange unit the EP ledger counts
        # (`tnd._ep_ledger`), since under EP each Mega MoE call is that layer's exchange.
        self.owner = moe
        se = moe.experts_stacked
        if se is None or not se.trtllm_layout:
            raise RuntimeError("TND_V4_FFN=mega converts the stacked TRT-LLM expert layout; this "
                               "layer has none (TND_V4_MOE_KERNEL must be trtllm)")
        n, inter, dim = se.n_experts, se.inter, se.dim
        self.dim, self.inter, self.n_local = dim, inter, n
        self.topk = moe.gate.topk
        self.route_scale = float(moe.gate.route_scale)
        self.swiglu_limit = float(se.swiglu_limit)
        self.hash = bool(moe.gate.hash)
        # routed experts: TRT-LLM layout -> checkpoint bytes -> DeepGEMM's layout
        p13, s13, p2, s2 = trtllm_relayout_inverse(se.w13_packed, se.w13_scale,
                                                   se.w2_packed, se.w2_scale)
        l1 = (p13.view(torch.int8),
              deep_gemm.transform_sf_into_required_layout(_e8m0_fp32(s13), 2 * inter, dim, (1, 32), n))
        l2 = (p2.view(torch.int8),
              deep_gemm.transform_sf_into_required_layout(_e8m0_fp32(s2), dim, inter, (1, 32), n))
        self.l1, self.l2 = deep_gemm.transform_weights_for_mega_moe(l1, l2)
        del p13, s13, p2, s2, l1, l2
        # the shared expert, as Mega MoE's fused shared-expert weights
        sh = moe.shared_experts
        w1, sc1 = _per32_scales(sh.w1)
        w3, sc3 = _per32_scales(sh.w3)
        w2, sc2 = _per32_scales(sh.w2)
        self.sh_l1, self.sh_l2 = deep_gemm.transform_weights_for_mega_moe(
            (torch.cat([w1, w3]), _cat_mn_major([sc1, sc3])), (w2, sc2))
        # mHC (FFN half): fp32 projection, scales and bases; bf16 norm weight
        self.fn32 = blk.hc_ffn_fn.detach().float().contiguous()
        self.hc_scale = blk.hc_ffn_scale.detach().float().contiguous()
        self.hc_base = blk.hc_ffn_base.detach().float().contiguous()
        self.norm_w = blk.ffn_norm_weight.detach().to(torch.bfloat16).contiguous()
        self.hc_mult, self.iters = int(blk.hc_mult), int(blk.hc_sinkhorn_iters)
        self.norm_eps, self.hc_eps = float(blk.norm_eps), float(blk.hc_eps)
        # the gate
        self.gate_w = moe.gate.weight.detach().to(torch.bfloat16).contiguous()
        self.gate_bias = None if moe.gate.bias is None else moe.gate.bias.detach().float().contiguous()
        self.tid2eid = moe.gate.tid2eid
        self.ctx: MegaFFNContext | None = None

    # ---- the chain ------------------------------------------------------------------

    def _gate(self, xn, ids_flat, idx_out, w_out):
        kw = {}
        if self.hash:
            if ids_flat is None:
                raise ValueError("a hash-routing layer needs input_ids")
            unmapped = torch.index_select(self.tid2eid, 0, ids_flat)
            kw = dict(fix_routing_mask=torch.ones(xn.shape[0], dtype=torch.bool, device=xn.device),
                      unmapped_topk_idx=unmapped)
        elif self.gate_bias is not None:
            kw = dict(bias=self.gate_bias)
        self.dg.bf16_mega_gate(xn, self.gate_w, self.topk, False, 0, self.route_scale, 0,
                               out=(idx_out, w_out), **kw)

    def _pad(self, T: int) -> int:
        """The forward's group-agreed rows: the convoy's pad (`V4MoE._ep_pad_rows`, set on
        every rank for every lockstep forward, its dummies and the ledger's drain) or, with
        none set, this call's own rows (a pure decode step: ``T_group`` on every rank; a
        capture: its bucket). Under EP it picks the buffer (`MegaFFNContext.buffer_for`), so
        every rank picks the same one for the same forward."""
        p = getattr(self.owner, "_ep_pad_rows", None)
        return int(p) if p is not None else int(T)

    def _moe(self, buf, y):
        # Under EP this call is the layer's exchange: one per forward (`slices`
        # refuses a split), reported to the ledger around the kernel.
        _LEDGER.opened(self.owner)
        self.dg.fp8_fp4_mega_moe(y, self.l1, self.l2, buf.sym,
                                 shared_l1_weights=self.sh_l1, shared_l2_weights=self.sh_l2,
                                 activation_clamp=self.swiglu_limit if self.swiglu_limit > 0 else None,
                                 fast_math=True)
        _LEDGER.closed(self.owner)

    def step(self, x, stream, post, comb, input_ids, path: str):
        """The FFN half the fused loops run instead of `hc_step` + `blk.ffn`.

        ``x``: the attention output; ``stream`` ``[..., 4, D]`` bf16, ``post`` ``[..., 4]``
        and ``comb`` ``[..., 4, 4]`` fp32 from the attention half's mHC step. Returns
        ``(stream, y, post, comb)`` exactly as `hc_step` + `blk.ffn` would hand them to
        ``pend``: the new stream, the FFN output, and this half's mixing weights."""
        ctx = self._ctx()
        ctx.check_stream()
        lead = stream.shape[:-2]
        HC, D = stream.shape[-2], stream.shape[-1]
        T = 1
        for s in lead:
            T *= int(s)
        xin = x.reshape(T, D).contiguous()
        res = stream.reshape(T, HC, D).contiguous()
        po = post.reshape(T, HC, 1).float().contiguous()
        co = comb.reshape(T, HC, HC).float().contiguous()
        ids = None if input_ids is None else input_ids.reshape(-1).to(torch.int64)
        new_res = torch.empty_like(res)
        new_post = torch.empty(T, HC, 1, dtype=torch.float32, device=res.device)
        new_comb = torch.empty(T, HC, HC, dtype=torch.float32, device=res.device)
        xn = torch.empty(T, D, dtype=torch.bfloat16, device=res.device)
        y = torch.empty(T, D, dtype=torch.bfloat16, device=res.device)
        buf = ctx.buffer_for(path, self._pad(T))
        for lo, hi in ctx.slices(buf, T):
            t = hi - lo
            b = buf.sym
            bm = buf.block_m(t)
            buf.clear_tags()
            # at decode sizes on the calibrated grid (`v4_mhc_fused.dg_sms_for`, row M4)
            with dg_num_sms(dg_sms_for(D, t)):
                self.dg.mega_mhc(xin[lo:hi], res[lo:hi], None, po[lo:hi], co[lo:hi],
                                 self.fn32, self.hc_scale, self.hc_base, HC, self.norm_eps, self.hc_eps,
                                 _POST_SCALE, self.hc_eps, self.iters, self.norm_w, self.norm_eps, 1.0,
                                 new_res[lo:hi], None, new_post[lo:hi], new_comb[lo:hi],
                                 y_bf16=xn[lo:hi], y_fp8=b.x[:t], y_routed_sf=b.x_sf[:t],
                                 y_shared_sf=b.shared_l1_acts_sf[:t], shared_sf_block_m=bm)
            self._gate(xn[lo:hi], None if ids is None else ids[lo:hi], b.topk_idx[:t], b.topk_weights[:t])
            self._moe(buf, y[lo:hi])
        return (new_res.reshape(stream.shape), y.reshape(*lead, D),
                new_post.reshape(*lead, HC), new_comb.reshape(*lead, HC, HC))

    def staged(self, xf, input_ids, path: str = "decode"):
        """``V4MoE.forward`` for every caller that is not a fused loop: quantise ``xf``
        (FlashInfer's `mxfp8_quantize`, bit-identical to `mega_mhc`'s FP8 output, M3),
        copy it into the buffer, gate, Mega MoE. Returns bf16 ``[T, D]``."""
        from flashinfer import mxfp8_quantize
        ctx = self._ctx()
        ctx.check_stream()
        T, D = xf.shape
        x = xf.to(torch.bfloat16).contiguous()
        ids = None if input_ids is None else input_ids.reshape(-1).to(torch.int64)
        y = torch.empty(T, D, dtype=torch.bfloat16, device=x.device)
        buf = ctx.buffer_for(path, self._pad(T))
        for lo, hi in ctx.slices(buf, T):
            t = hi - lo
            b = buf.sym
            buf.clear_tags()
            if t:
                xq, xsf = mxfp8_quantize(x[lo:hi], is_sf_swizzled_layout=False, alignment=256)
                packed = xsf.view(torch.uint8)[:t * D // 32].reshape(t, D // 32).view(torch.int32)
                b.x[:t].copy_(xq.reshape(t, D))
                b.x_sf[:t].copy_(packed)
                b.shared_l1_acts_sf.index_copy_(0, buf.shared_rows(t), packed)
                self._gate(x[lo:hi], None if ids is None else ids[lo:hi], b.topk_idx[:t], b.topk_weights[:t])
            self._moe(buf, y[lo:hi])
        return y

    def dummy(self):
        """A 0-token call: this rank's share of a lockstep forward it does not have (EP)."""
        ctx = self._ctx()
        buf = ctx.buffer_for("decode", self._pad(0))
        buf.clear_tags()
        y = torch.empty(0, self.dim, dtype=torch.bfloat16, device=self.gate_w.device)
        self._moe(buf, y)

    def _ctx(self) -> "MegaFFNContext":
        if self.ctx is None:
            raise RuntimeError("TND_V4_FFN=mega: the Mega MoE buffers are not set up; the V4 runner "
                               "makes them in `_setup_mega_ffn` before the first forward")
        return self.ctx


#: EP world sizes `TND_V4_FFN=auto` converts: one GPU (no EP), EP2 and EP4 inside one host. Each
#: has a same-hardware A/B in `_MEGA_PLAN`: 1.08-1.09x on 1x B300 (§7b), 1.09-1.22x at EP2 and
#: 1.13-1.19x at EP4 on 4x B200 (§7f). No EP8 run with the mega flags in every cell exists (§7f,
#: "Not run"), nor any other size, so those keep TND's FFN until one is measured.
AUTO_MEASURED_EP_WORLDS = (1, 2, 4)
_MEGA_PLAN = ""  # "; <plan path>" after the measured list, in this repository's own builds


def auto_skip_reason(stack) -> str | None:
    """Why ``TND_V4_FFN=auto`` keeps TND's FFN half for this stack, or None to convert.

    Measured basis for converting (1x B300 sm_103, lane M 2026-11-04, and PR 901's B200/B300
    runs): the mega chain beat TND's FFN half at every row count on one GPU, and under EP4 on
    4x B300 it beat the TRT-LLM + FlashInfer exchange by 9-12 % at c128/c256 (2026-11-05).
    Under expert parallelism Mega MoE is the exchange: its symmetric buffers need every EP
    rank in one NVLink domain, so ranks that span hosts keep the exchange. Kept out: tensor
    parallelism (Mega MoE cannot run there), an EP world size with no measurement
    (`AUTO_MEASURED_EP_WORLDS`) and any layer without the TRT-LLM expert layout.
    Every rank reaches the same answer (the host check is one group-wide exchange)."""
    blocks = list(getattr(stack, "blocks", []))
    if not blocks:
        return "no layers"
    if getattr(stack, "tp", None) is not None:
        return f"tensor parallelism (TP world {stack.tp.world})"
    moe0 = blocks[0].ffn
    world = int(getattr(moe0, "ep_world", 1) or 1)
    if world > 1:
        hosts = ep_hosts(world, int(getattr(moe0, "ep_rank", 0) or 0))
        if len(set(hosts)) > 1:
            return f"expert parallelism across {len(set(hosts))} hosts (Mega MoE needs one NVLink domain)"
        if world not in AUTO_MEASURED_EP_WORLDS:
            measured = ", ".join(f"EP{w}" for w in AUTO_MEASURED_EP_WORLDS if w > 1)
            return (f"EP{world} with MegaMoE is unmeasured (measured: one GPU, {measured} on one host"
                    f"{_MEGA_PLAN}); TND_V4_FFN=mega forces it")
    se0 = getattr(moe0, "experts_stacked", None)
    if se0 is None or not getattr(se0, "trtllm_layout", False):
        return "the routed experts are not in the stacked TRT-LLM layout"
    if not se0.w13_packed.is_cuda:
        return "the weights are not on a CUDA device"
    return mega_unavailable_reason(moe0.dim, se0.inter, moe0.n_routed_experts, moe0.gate.topk,
                                   int(blocks[0].hc_mult))


def ffn_blocks(stack) -> list:
    """The blocks whose FFN half the conversion covers, in forward order: the main layers,
    then the MTP block when the stack carries one (`stack.mtp`). The MTP block's FFN comes
    from the same factory as a main layer's (`V4LayerStack.__init__`), so it meets every
    condition a main layer does; it is converted with them and never alone."""
    blocks = list(getattr(stack, "blocks", []))
    mtp = getattr(stack, "mtp", None)
    return blocks + ([mtp] if blocks and mtp is not None else [])


def convert_stack(stack, backend: str | None = None) -> int:
    """At load: every layer's FFN half in the mega kernels' forms (`MegaLayer`), every main
    layer and the MTP block (`ffn_blocks`), the routed experts' TRT-LLM copy freed one
    layer at a time (peak extra memory: one layer, ~3.4 GB on one GPU). The decision is
    the stack's (block 0 is checked), so the MTP block is converted exactly when the main
    layers are. Returns the number of layers converted, the MTP block included.
    ``backend`` (default `ffn_backend()`): ``tnd`` converts nothing; ``auto`` converts
    unless `auto_skip_reason` names a reason (logged); ``mega`` raises when the host
    cannot run the kernels."""
    backend = backend or ffn_backend()
    if backend == "tnd":
        return 0
    blocks = list(getattr(stack, "blocks", []))
    if not blocks:
        return 0
    if backend == "auto":
        why = auto_skip_reason(stack)
        if why is not None:
            logger.info("V4 FFN: TND's kernels (TND_V4_FFN=auto, mega chain off: %s)", why)
            return 0
    if getattr(stack, "tp", None) is not None:
        # Under TP each rank holds 1/N of the routed experts, index-sharded
        # (`tnd.config.v4_tp_shard`), and the MoE output is all-reduced. Mega MoE's
        # buffer and its in-kernel exchange are sized and addressed for expert
        # parallelism (or one GPU), so it would compute on the wrong experts.
        raise RuntimeError("TND_V4_FFN=mega does not run under tensor parallelism "
                           f"(TP world {stack.tp.world}); use expert parallelism or unset it")
    moe0 = blocks[0].ffn
    se0 = moe0.experts_stacked
    why = mega_unavailable_reason(moe0.dim, se0.inter if se0 is not None else 0,
                                  moe0.n_routed_experts, moe0.gate.topk, int(blocks[0].hc_mult))
    if why is not None:
        raise RuntimeError(f"TND_V4_FFN=mega cannot run here: {why}")
    import time
    t0 = time.perf_counter()
    targets = ffn_blocks(stack)
    for blk in targets:
        moe = blk.ffn
        moe._mega = MegaLayer(blk, moe)
        se = moe.experts_stacked
        for name in ("w13_packed", "w13_scale", "w2_packed", "w2_scale"):
            setattr(se, name, torch.empty(0, dtype=torch.uint8, device=getattr(se, name).device))
        torch.cuda.empty_cache()
    logger.info("V4 FFN on DeepGEMM mega kernels (TND_V4_FFN=%s): %d layers converted in %.1f s "
                "(%d main layers%s; routed experts moved to DeepGEMM's layout, TRT-LLM copy freed)",
                backend, len(targets), time.perf_counter() - t0, len(blocks),
                " and the MTP block" if len(targets) > len(blocks) else "")
    return len(targets)


# ---- buffers ----------------------------------------------------------------------------

class _LocalGroup:
    """The three things `deep_gemm.SymmBuffer` asks of a process group, for one GPU."""

    def size(self) -> int:
        return 1

    def rank(self) -> int:
        return 0

    def barrier(self) -> None:
        return None


class MegaBuffer:
    """One Mega MoE symmetric buffer and its per-call helpers."""

    def __init__(self, sym, world: int, n_experts: int, topk: int):
        import deep_gemm
        self.dg, self.sym, self.world = deep_gemm, sym, world
        self.n_experts, self.topk = n_experts, topk
        self.max_tokens = int(sym.num_max_tokens_per_rank)
        self.tags = sym.buffer[_TAG_OFFSET:_TAG_OFFSET + 8 * world].view(torch.int64)
        self._bm: dict[int, int] = {}
        self._rows: dict[int, torch.Tensor] = {}

    def clear_tags(self) -> None:
        self.tags.zero_()

    def block_m(self, t: int) -> int:
        if t not in self._bm:
            self._bm[t] = int(self.dg.get_block_m_for_mega_moe(self.world, self.n_experts, self.max_tokens,
                                                               max(t, 1), self.topk, "fp8xfp4"))
        return self._bm[t]

    def shared_rows(self, t: int) -> torch.Tensor:
        """Row of ``shared_l1_acts_sf`` each token's scales go to (DeepGEMM
        tests/test_mega_moe.py `_to_shared_mega_moe_sf_layout`), for t tokens.

        Cached per t, except when made inside a CUDA-graph capture: a capture records the
        kernels that would fill the tensor and runs none, so a cached copy would hold
        nothing until the graph's first replay, and an eager call of the same t before
        that replay would scatter by garbage. `staged` is captured when the MTP block's FFN
        runs it in a graph (verify, prefill and chunk graphs, its branch without the fused
        mHC step); the load's captures each follow an eager warm-up of the same call, which
        fills the cache first."""
        if t not in self._rows:
            bm = self.block_m(t)
            i = torch.arange(t, device=self.sym.buffer.device)
            blk, m = i // bm, i % bm
            rows = blk * (-(-bm // 128) * 128) + (m // 128) * 128 + (m % 32) * 4 + (m % 128) // 32
            if torch.cuda.is_current_stream_capturing():
                return rows
            self._rows[t] = rows
        return self._rows[t]


class MegaFFNContext:
    """Mega MoE's buffers for the process, and which one a call uses.

    Expert parallelism (world > 1): two buffers per GPU on an NCCL group, D of
    ``decode_rows`` tokens and P of ``prefill_rows``. Every rank must use the SAME buffer for
    the same forward (each is one symmetric allocation; a peer writes into the buffer its own
    call names). The choice is a function of the forward's group-agreed rows
    (`MegaLayer._pad`): D when they are at most ``decode_rows``, else P. One stream uses
    them (the mixed-step split is off under EP, `model_runner.overlap_mode_allowed`), one at a
    time. Why two: DeepGEMM instantiates Mega MoE per buffer size (``num_max_tokens`` is a
    template argument), and a decode step at 32 rows per rank ran the 17,280-token instance
    for 5.342 ms per step on 4x B300 against SGLang's 9,600-token instance at 5.181 ms
    (nsys, lg4 c128, 2026-11-24). Whether the size alone makes the 0.16 ms is UNMEASURED: the
    two builds of DeepGEMM differ as well (EP decode-step analysis).
    ``TND_V4_MEGA_EP_DECODE_BUFFER=0``: one buffer, as before 2026-11-25 (an A/B switch).

    One GPU: two buffers, because a mixed step runs its decode half on the main stream and
    its prefill half on a side stream at the same time, and two Mega MoE calls sharing one
    buffer would mix each other's inputs, counters and tags (§6a/§6b of the plan).
      * D: the decode side. Decode-loop calls, every decode-family graph.
      * P: the prefill side. Prefill-loop calls, the prefill and chunk graphs, and decode-loop
        calls made by the prefill half of a mixed step (``model._concurrent_decode``,
        set by `model_runner._forward_overlap`) or under `prefill_side()` (the P-bound
        select-graph family's captures and replays, and the MTP block's calls from a
        prompt-side forward, `prompt_side`). The MTP block's calls from a decode-side
        forward (the verify and plain decode steps) follow that forward's side.
    """

    def __init__(self, model, layers, world: int, rank: int, decode_rows: int, prefill_rows: int,
                 group=None):
        import deep_gemm
        self.model = model
        l0 = layers[0]
        self.world, self.rank = world, rank
        self.n_experts = l0.n_local * world
        self.topk, self.dim, self.inter = l0.topk, l0.dim, l0.inter
        self._force_prefill = 0
        # a buffer every call inside `using` takes (the warm-ups and the stream priming,
        # which every rank runs in the same order)
        self._using = None
        # under EP: the largest group-agreed forward that runs on D (`buffer_for`)
        self.decode_rows = int(decode_rows)
        # streams on which mega_mhc and bf16_mega_gate have run eagerly: each keeps a
        # barrier buffer per stream, made on the stream's first call, and making it
        # inside a capture asserts (mega_mhc.hpp:33, mega_gate.hpp:20)
        self._primed: set[int] = set()

        def make(rows: int) -> MegaBuffer:
            sym = deep_gemm.get_symm_buffer_for_mega_moe(
                group if group is not None else _LocalGroup(), self.n_experts, int(rows), self.topk,
                self.dim, self.inter, num_shared_experts=1, mma_type="fp8xfp4")
            return MegaBuffer(sym, world, self.n_experts, self.topk)

        if world > 1:
            if ep_decode_buffer_on() and int(decode_rows) < int(prefill_rows):
                # the order matters: each `make` is a rendezvous every rank enters
                self.D, self.P = make(decode_rows), make(prefill_rows)
            else:
                self.D = self.P = make(max(decode_rows, prefill_rows))
            self.split = False
        else:
            self.D, self.P = make(decode_rows), make(prefill_rows)
            self.split = True
        for layer in layers:
            layer.ctx = self
        two = self.P is not self.D
        gib = (self.D.sym.buffer.nbytes + (self.P.sym.buffer.nbytes if two else 0)) / 2**30
        if two and world > 1:
            what = (f"decode side {self.D.max_tokens} tokens per rank (forwards of at most "
                    f"{self.decode_rows} group rows) + prefill side {self.P.max_tokens} tokens")
        elif two:
            what = f"decode side {self.D.max_tokens} tokens + prefill side {self.P.max_tokens} tokens"
        else:
            what = f"one buffer, {self.D.max_tokens} tokens per rank"
        logger.info("V4 mega FFN buffers: %s, %.2f GiB (world %d)", what, gib, world)

    def buffers(self) -> list:
        """The distinct buffers, D first."""
        return [self.D] if self.P is self.D else [self.D, self.P]

    @contextlib.contextmanager
    def using(self, buf):
        """Every call inside takes ``buf``: the warm-ups and the stream priming, which every
        rank runs in the same order, so every rank names the same buffer."""
        old, self._using = self._using, buf
        try:
            yield
        finally:
            self._using = old

    def check_stream(self) -> None:
        """Record an eager call's stream; refuse a capture on a stream that never had one
        (DeepGEMM would assert with no hint of the cause)."""
        s = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            if s.cuda_stream not in self._primed:
                raise RuntimeError(
                    "TND_V4_FFN=mega: a CUDA graph is being captured on a stream on which the "
                    "mega kernels never ran eagerly. mega_mhc and bf16_mega_gate make a barrier "
                    "buffer per stream on its first call, which cannot happen inside a capture. "
                    "Run one eager call on the capture stream first (`prime_stream`).")
            return
        self._primed.add(s.cuda_stream)
        from tnd.kernels.v4_mhc_fused import _DG_PRIMED
        _DG_PRIMED.add(s.cuda_stream)        # mega_mhc's barrier buffer now exists on this stream

    def prime_stream(self, stream, layer) -> None:
        """One eager 1-row chain call per buffer on ``stream``, so later captures on it find
        the per-stream barrier buffers made. Under EP every rank must call it (the Mega MoE
        call inside is collective)."""
        dev = layer.gate_w.device
        x = torch.zeros(1, layer.dim, dtype=torch.bfloat16, device=dev)
        st = torch.zeros(1, 4, layer.dim, dtype=torch.bfloat16, device=dev)
        po = torch.ones(1, 4, dtype=torch.float32, device=dev)
        co = torch.full((1, 4, 4), 0.25, dtype=torch.float32, device=dev)
        ids = torch.zeros(1, dtype=torch.int64, device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for buf in self.buffers():
                with self.using(buf):
                    layer.step(x, st, po, co, ids, path="decode")
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(dev)

    @contextlib.contextmanager
    def prefill_side(self):
        """Calls and captures inside use P (the P-bound select-graph family)."""
        self._force_prefill += 1
        try:
            yield
        finally:
            self._force_prefill -= 1

    def buffer_for(self, path: str, rows: int | None = None) -> MegaBuffer:
        """The buffer a call uses. One GPU: by side (``path``, `prefill_side`, the overlap
        split's prefill half). Under EP: by ``rows``, the forward's group-agreed rows
        (`MegaLayer._pad`), never by side: in one convoy step a peer may run the same forward
        on the other side's loop (a context band on the decode loop against a prompt row on
        the prefill loop; an eager decode against a dummy). ``rows`` None takes P, the buffer
        that holds any forward."""
        if self._using is not None:
            return self._using
        if self.world > 1:
            if self.P is self.D:
                return self.D
            return self.D if rows is not None and int(rows) <= self.decode_rows else self.P
        if not self.split:
            return self.D
        if path == "prefill" or self._force_prefill or getattr(self.model, "_concurrent_decode", False):
            return self.P
        return self.D

    def slices(self, buf: MegaBuffer, T: int):
        """``(lo, hi)`` row ranges of at most ``buf.max_tokens``. Under EP a call must not be
        split: every rank must make the same number of Mega MoE calls."""
        cap = buf.max_tokens
        if T <= cap:
            return [(0, T)]
        if self.world > 1:
            raise RuntimeError(f"Mega MoE under EP: {T} rows in one forward exceed the buffer's "
                               f"{cap} rows per rank; ranks would make different numbers of calls")
        return [(lo, min(T, lo + cap)) for lo in range(0, T, cap)]


def ep_group(world: int, rank: int):
    """An NCCL process group over the EP ranks, for Mega MoE's symmetric-memory rendezvous.
    TND's default torch group under EP is gloo (`_ep_runner._init_group`); NCCL is added
    beside it (probed on 2xB300, 2026-10-29).

    TND's EP launch shows each rank only its own GPU (`CUDA_VISIBLE_DEVICES=r`), so every
    rank is device 0, and torch's symmetric-memory rendezvous refuses ranks with the same
    device index ("detected allocations from overlapping devices"). Its own switch,
    TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES, lifts that check. The peer mapping still works
    with the peer GPU hidden: on 2xB300 each rank read and wrote the other's buffer, and
    DeepGEMM's mega buffer built (2026-10-30)."""
    import torch.distributed as dist
    from tnd._ep_runner import _init_group
    if torch.cuda.device_count() < world:
        os.environ["TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES"] = "1"
    _init_group(world, rank)
    return dist.new_group(backend="nccl", device_id=torch.device("cuda", torch.cuda.current_device()))


def ep_hosts(world: int, rank: int) -> list:
    """Every EP rank's hostname, gathered over TND's gloo EP group (made here if absent)."""
    import socket
    import torch.distributed as dist
    from tnd._ep_runner import _init_group
    _init_group(world, rank)
    out = [None] * world
    dist.all_gather_object(out, socket.gethostname())
    return out


def prompt_side(moe):
    """A context in which ``moe``'s Mega MoE calls take the prompt-side buffer P on one GPU
    (`MegaFFNContext.prefill_side`). A null context when ``moe`` is not converted or its
    buffers are not made yet, and no effect under EP, where `buffer_for` picks by rows.

    The MTP block's FFN calls (`MegaLayer.step` on its fused mHC branch, `MegaLayer.staged`
    on the other) pass ``path="decode"``, which names no side, so its caller marks the
    side: every MTP call made from a prompt-side forward (a first chunk, a later chunk
    eager or captured, the ragged forward's one pass) runs inside this. A prefill
    or chunk graph records its buffer at capture, when no overlap split is on, so without
    it those graphs would bake the decode buffer D into the prompt side."""
    ctx = getattr(getattr(moe, "_mega", None), "ctx", None)
    return ctx.prefill_side() if ctx is not None else contextlib.nullcontext()


def layers_of(stack) -> list:
    """The converted layers (`MegaLayer`) in forward order, the MTP block's last: the list
    `MegaFFNContext` gives its buffers to. Layer 0 stays a main layer (the context sizes
    from it, `_setup_mega_ffn` warms it)."""
    return [blk.ffn._mega for blk in ffn_blocks(stack)
            if getattr(blk.ffn, "_mega", None) is not None]


__all__ = ["FFN_BACKENDS", "AUTO_MEASURED_EP_WORLDS", "ffn_backend", "auto_skip_reason", "mega_unavailable_reason",
           "ep_decode_buffer_on", "ffn_blocks", "prompt_side",
           "convert_stack", "MegaLayer", "MegaFFNContext", "MegaBuffer", "ep_group", "layers_of"]

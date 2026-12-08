"""2f: the DeepSeek-V4 MoE, named to match the checkpoint.

Paths mirror ``model.safetensors.index.json`` for DeepSeek-V4-Flash:

    layers.N.ffn.gate.weight        43x   every layer
    layers.N.ffn.gate.bias          40x   NOT the 3 hash-routing layers
    layers.N.ffn.gate.tid2eid        3x   == num_hash_layers
    layers.N.ffn.experts.M.{w1,w2,w3}    43 x 256
    layers.N.ffn.shared_experts.{w1,w2,w3}

FOUR THINGS THAT ARE NOT THE USUAL MoE, each of which changes the output:

  * **``sqrtsoftplus`` scoring**: ``softplus(scores).sqrt()``, not softmax and not
    sigmoid. Falling back to softmax is the failure the capability gate was
    written to prevent, because it produces fluent, wrong text.

  * **The bias shifts SELECTION only.** ``scores + bias`` decides which experts
    win the top-k, but the routing WEIGHTS are gathered from the *unbiased*
    scores. Using the biased scores for both is the obvious simplification and
    silently reweights every token.

  * **Hash routing on the first ``num_hash_layers`` layers.** Expert choice comes
    from a token-id lookup, ``tid2eid[input_ids]``, not from the scores at all --
    and those layers carry no ``gate.bias``, which is why the checkpoint has 40
    biases for 43 layers. The weights are still gathered from the scores.

  * **The SwiGLU clamp is ASYMMETRIC**: ``up`` is clamped on both sides,
    ``gate`` only from above. Clamping both symmetrically is a different
    function.

The shared expert runs for every token, unweighted, and is added after the routed
sum.

``expert_dtype`` is ``fp4`` in the config: the checkpoint stores expert weights
as packed e2m1. This module declares them as ordinary parameters; the packed
load is the quantised-weight path's job, and TND's ``nvfp4_linear`` kernel is not
yet reachable from the loader (see the capability gate).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# The rank's exchange ledger (`tnd._ep_ledger`): every exchange below reports its
# dispatch and its combine, so a rank whose forward runs out of memory knows which
# exchanges its peers still wait for.
from tnd._ep_ledger import LEDGER as _LEDGER

__all__ = ["V4Gate", "V4Expert", "V4MoE", "gate_bf16_enabled", "gate_scores_bf16",
           "moe_bf16_combine_on"]


def _fused_gate_on() -> bool:
    from tnd.kernels.v4_decode_fused import part_on
    return part_on("moe")


def tp_moe_compact_on() -> bool:
    """``TND_V4_TP_MOE_COMPACT=1``: under tensor parallelism, compact the rows
    with a local expert pair before the fused MoE kernel (P3 of
    the V4 TP prefill/decode schedule). Eager steps only; default
    off until P0's census says the kernel's cost does not fall with its share."""
    return os.environ.get("TND_V4_TP_MOE_COMPACT", "0") == "1"


def moe_bf16_combine_on() -> bool:
    """``TND_V4_MOE_BF16_COMBINE`` ("1" default, "0"): on the trtllm layout a bf16
    ``x`` gets the kernel's bf16 routed output, and `V4MoE.forward` adds the bf16
    shared expert to it in one launch (DEC-1 R3, `V4MoE._routed_in_place`).
    Torch's bf16 add is the fp32 add rounded once to bf16, so the sum has the
    bits of the fp32 chain (fp32 upcast, fp32 add, ``type_as``); greedy decode
    8/8 identical and GSM8K-1319 96.59 % with it on (1x B300, 2026-10-13).
    ``0`` restores the fp32 chain. The name is #872's switch for the same
    combine, which was off by default and covered `fi` too. So an explicit
    ``1`` also gives the `fi` route its kernel's bf16 output (#872's opt-in,
    unverified on a GPU: `tests/test_v4_moe_glue_gpu.py`); unset, `fi` returns
    fp32. The mx4, tiled and gemv routes return fp32 either way. Read on every
    call."""
    v = os.environ.get("TND_V4_MOE_BF16_COMBINE", "1")
    if v not in ("0", "1"):
        raise ValueError(f"TND_V4_MOE_BF16_COMBINE={v!r}; expected '0' or '1'")
    return v == "1"


def gate_bf16_enabled() -> bool:
    """``TND_V4_GATE_BF16``: the router GEMM takes bf16 inputs and writes fp32
    scores (`gate_scores_bf16`) instead of up-casting ``x`` and running an fp32
    GEMM. Unset, it follows the dense GEMM default: on wherever ``mx`` is the
    default (sm_100 family), as measured together with it (P3, 2026-10-13).
    ``0``/``1`` override."""
    v = os.environ.get("TND_V4_GATE_BF16")
    if v is not None:
        return v == "1"
    from tnd.models.deepseek_v4_fp8_linear import mx_gemm_supported
    return HAVE_MM_OUT_DTYPE and mx_gemm_supported()


# `torch.mm(..., out_dtype=)` (the `aten::mm.dtype` overload): bf16 inputs, fp32
# accumulate AND fp32 output in one cuBLAS call. CUDA only; torch 2.9+.
HAVE_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype")


def gate_scores_bf16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Router scores ``x @ weight^T`` in fp32 from bf16 ``x`` ``[..., dim]`` and bf16
    ``weight`` ``[E, dim]``, without materialising ``x`` in fp32.

    The product of two bf16 values is exact in fp32, so this differs from the
    fp32 GEMM of the up-cast operands only in summation order. On CUDA it is one
    bf16 tensor-core GEMM with fp32 output (`aten::mm.dtype`); the CPU has no
    such kernel and runs the fp32 GEMM, which is that same reference.
    """
    x2 = x.reshape(-1, x.shape[-1])
    if x.is_cuda:
        if not HAVE_MM_OUT_DTYPE:
            raise RuntimeError(
                f"TND_V4_GATE_BF16=1 needs torch.mm(..., out_dtype=torch.float32) "
                f"(torch 2.9+); this is torch {torch.__version__}")
        y = torch.mm(x2, weight.t(), out_dtype=torch.float32)
    else:
        y = torch.mm(x2.float(), weight.float().t())
    return y.reshape(*x.shape[:-1], weight.shape[0])


# The expert id FlashInfer's all-to-all writes into a received slot that holds
# no token for this rank (`MoeAlltoAll.dispatch(invalid_token_expert_id=)`). It
# lies outside every rank's `[offset, offset + E/N)`, so the expert kernel skips
# the slot.
_A2A_EMPTY_SLOT = -1


def expert_arm(se, device) -> tuple:
    """``(arm, why)``: how a layer's experts take the rows an EP exchange delivered.

    * ``"mxfp8"``: the stacks ``se`` hold the trtllm or interleave64 layout, the GPU is in the
      sm_100 family and FlashInfer's `mxfp8_quantize` runs here: MXFP8 travels into
      `V4StackedExperts.forward_fi_local`.
    * ``"bf16"``: any other GPU (sm_120, Hopper), or the halves layout on any GPU: BF16
      travels into the stacks' own forward.
    * ``"refused"``: a fused layout on the sm_100 family whose `mxfp8_quantize` probe failed;
      ``why`` is the probe's reason. No kernel here reads that layout without MXFP8 input.

    Runs the probe, so it must not run inside a CUDA-graph capture."""
    from tnd.kernels import sm100_family
    layout = bool(getattr(se, "trtllm_layout", False) or getattr(se, "w13_interleave64", False))
    if not layout or device.type != "cuda":
        return "bf16", ""
    if not sm100_family(device.index if device.index is not None else torch.cuda.current_device()):
        return "bf16", ""
    from tnd.flashinfer_toolchain import mxfp8_quantize_usable
    ok, why = mxfp8_quantize_usable()
    return ("mxfp8", "") if ok else ("refused", why)


def a2a_mxfp8_refusal(why: str) -> str:
    """The error of the ``"refused"`` arm (`expert_arm`)."""
    return (f"TND_EP_A2A=flashinfer quantises with FlashInfer's mxfp8_quantize, which cannot "
            f"run here ({why}); unset TND_EP_A2A")


def ep_pad_dispatch_rows(xf: torch.Tensor, indices: torch.Tensor,
                         weights: torch.Tensor, rows: int, n_experts: int):
    """Pad one EP dispatch to ``rows`` tokens with inert rows.

    LOCKSTEP-M: every rank must call ``ep_dispatch`` with the same M = T*top_k
    on every call (``route_plan.cu`` traps otherwise). A V4 step runs several
    forwards, each with its own local token count, so under the convoy every
    dispatch is padded to the group-agreed T_group.

    A pad row is zero activations with ZERO routing weight: ``ep_combine``
    applies the weight exactly once, so it contributes nothing to any real
    token. Its expert ids are distinct within the row and spread over all
    experts (row j, slot i -> (j*k + i) mod E), so pad work lands evenly on
    every rank instead of piling onto the owner of experts 0..k-1.
    """
    n, k = int(xf.shape[0]), int(indices.shape[1])
    if n > rows:
        raise RuntimeError(
            f"EP lockstep: a forward dispatched {n} tokens but the group "
            f"agreed T_group={rows} for this step; the convoy plan and the "
            "V4 forward disagree about the step's shape")
    if n == rows:
        return xf, indices, weights
    extra = rows - n
    dev = xf.device
    ids = (torch.arange(extra, device=dev).unsqueeze(1) * k
           + torch.arange(k, device=dev).unsqueeze(0)) % int(n_experts)
    xf = torch.cat([xf, xf.new_zeros(extra, xf.shape[1])])
    indices = torch.cat([indices, ids.to(indices.dtype)])
    weights = torch.cat([weights, weights.new_zeros(extra, k)])
    return xf, indices, weights


class V4Gate(nn.Module):
    """Routing scores and expert selection."""

    def __init__(self, layer_id: int, dim: int, n_routed_experts: int,
                 n_activated_experts: int, vocab_size: int,
                 num_hash_layers: int = 0, score_func: str = "sqrtsoftplus",
                 route_scale: float = 1.0, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.topk = n_activated_experts
        self.score_func = score_func
        self.route_scale = route_scale
        self.hash = layer_id < num_hash_layers
        self.bf16_gemm = gate_bf16_enabled()
        self.weight = nn.Parameter(torch.zeros(n_routed_experts, dim, dtype=dtype))
        if self.hash:
            # int32 lookup, not a trainable parameter -- and no bias on these
            # layers, which is exactly why the checkpoint has 40 biases for 43
            # layers.
            # int64 in the checkpoint (I64 [vocab, topk]), not int32. Declaring
            # int32 makes load_state_dict cast silently on some paths and refuse
            # on others; matching the stored dtype avoids both.
            self.register_buffer(
                "tid2eid",
                torch.zeros(vocab_size, n_activated_experts, dtype=torch.int64),
                persistent=True)
            self.bias = None
        else:
            self.bias = nn.Parameter(torch.zeros(n_routed_experts, dtype=torch.float32))
            self.tid2eid = None

    def _weight_f32(self) -> torch.Tensor:
        """The gate weight in fp32, converted ONCE. `self.weight.float()` per call
        was a 4 MB copy per layer per step (the loader leaves it bf16)."""
        w = self.weight
        if w.dtype == torch.float32:
            return w
        cached = getattr(self, "_w32", None)
        if cached is None or cached.data_ptr() == 0 or cached.device != w.device:
            cached = w.detach().float()
            self._w32 = cached
        return cached

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None):
        if (self.bf16_gemm and x.dtype == torch.bfloat16
                and self.weight.dtype == torch.bfloat16):
            scores = gate_scores_bf16(x, self.weight)
        else:
            scores = F.linear(x.float(), self._weight_f32())
        if self.score_func == "sqrtsoftplus" and scores.is_cuda and _fused_gate_on():
            # One launch after the GEMM (plan-2026-09-11 step 4); the chain
            # below is its reference.
            from tnd.kernels.v4_decode_fused import gate_select
            hash_ids = None
            if self.hash:
                if input_ids is None:
                    raise ValueError("a hash-routing layer needs input_ids")
                hash_ids = self.tid2eid[input_ids]
            return gate_select(scores, self.bias, self.topk, self.route_scale, hash_ids)
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        elif self.score_func == "sqrtsoftplus":
            scores = F.softplus(scores).sqrt()
        else:
            raise ValueError(
                f"unknown scoring_func {self.score_func!r}. Falling through to "
                f"softmax is what the V4 capability gate exists to prevent: it "
                f"runs, and it is wrong.")
        original = scores
        # The bias moves the SELECTION only; weights come from `original`.
        if self.bias is not None:
            scores = scores + self.bias
        if self.hash:
            if input_ids is None:
                raise ValueError(
                    "a hash-routing layer selects experts by token id, so "
                    "input_ids must be threaded to the MoE. Without them the "
                    "layer cannot route at all.")
            indices = self.tid2eid[input_ids].to(torch.int64)
        else:
            indices = scores.topk(self.topk, dim=-1)[1]
        weights = original.gather(1, indices)
        if self.score_func != "softmax":
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights * self.route_scale, indices


class V4Expert(nn.Module):
    """SwiGLU expert with V4's asymmetric clamp."""

    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float = 0.0,
                 dtype: torch.dtype = torch.float32, packed: bool = False,
                 dense_fp8: bool = False):
        super().__init__()
        if packed:
            # Keep the checkpoint's e2m1 bytes and unpack per call. 4x smaller,
            # which is the difference between all 43 layers fitting one B300
            # (137 GiB) and not (554 GiB dense).
            from tnd.models.deepseek_v4_packed import PackedMxFp4Linear
            self.w1 = PackedMxFp4Linear(dim, inter_dim, compute_dtype=dtype)
            self.w2 = PackedMxFp4Linear(inter_dim, dim, compute_dtype=dtype)
            self.w3 = PackedMxFp4Linear(dim, inter_dim, compute_dtype=dtype)
        else:
            # The SHARED expert is block-fp8 in the checkpoint; `dense_fp8`
            # keeps it so (see deepseek_v4_fp8_linear).
            from tnd.models.deepseek_v4_fp8_linear import make_linear
            self.w1 = make_linear(dim, inter_dim, dtype, dense_fp8)
            self.w2 = make_linear(inter_dim, dim, dtype, dense_fp8)
            self.w3 = make_linear(dim, inter_dim, dtype, dense_fp8)
        self.fp8_w13 = bool(dense_fp8) and not packed      # joined by `_apply`
        self.packed = packed
        self.swiglu_limit = swiglu_limit

    def _w13(self):
        """`w1 | w3` as one GEMM, whose row slices the two modules' weights become:
        a bf16 weight (`concat_linears`, built on the first eager call) or a joint
        `Fp8BlockLinear` (`concat_fp8_linears`, built at load by `_apply`). Built
        again, eagerly, when a move gave w1 new storage. None when the two cannot join."""
        if hasattr(self, "_w13_weight"):
            w = self._w13_weight
            if w is None or getattr(w, "weight", w).data_ptr() == self.w1.weight.data_ptr():
                return w
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("w1|w3 must be joined before graph capture (one eager step first)")
        from tnd.kernels.v4_decode_fused import concat_fp8_linears, concat_linears
        w = concat_linears([self.w1, self.w3])
        w = w if w is not None else concat_fp8_linears([self.w1, self.w3])
        # a plain attribute, not a submodule: the state dict must not change
        object.__setattr__(self, "_w13_weight", w)
        return w

    def _apply(self, fn, recurse=True):
        """Join the fp8 w1 | w3 after every move, as `nn.RNNBase._apply` re-flattens
        its weights. The first move is the loader's `to_empty`, so the join exists
        before any graph can capture the separate modules (it re-points their
        bytes and scales), and the blocks it frees go to the next layer's
        `to_empty` rather than sitting in the allocator at the KV-size probe."""
        super()._apply(fn, recurse=recurse)
        if self.fp8_w13:
            self._w13()
        return self

    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None):
        dtype = x.dtype
        if weights is None and x.is_cuda and dtype == torch.bfloat16 and _fused_gate_on():
            from tnd.kernels.v4_decode_fused import swiglu
            w13 = self._w13()
            if w13 is not None and not torch.is_grad_enabled():
                # one GEMM for w1 | w3; SwiGLU reads the two column halves in place
                x2 = x.reshape(-1, x.shape[-1])
                gu = torch.mm(x2, w13.t()) if isinstance(w13, torch.Tensor) else w13(x2)
                inter = self.w1.weight.shape[0]
                h = swiglu(gu[:, :inter], gu[:, inter:], self.swiglu_limit)
                return self.w2(h.reshape(*x.shape[:-1], inter))
            return self.w2(swiglu(self.w1(x), self.w3(x), self.swiglu_limit))
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            # ASYMMETRIC: up is bounded both sides, gate only from above.
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        h = F.silu(gate) * up
        if weights is not None:
            h = weights * h
        return self.w2(h.to(dtype))


class V4MoE(nn.Module):
    """Routed experts + one shared expert."""

    def __init__(self, layer_id: int, dim: int, moe_inter_dim: int,
                 n_routed_experts: int, n_activated_experts: int,
                 vocab_size: int, num_hash_layers: int = 0,
                 n_shared_experts: int = 1, score_func: str = "sqrtsoftplus",
                 route_scale: float = 1.0, swiglu_limit: float = 0.0,
                 dtype: torch.dtype = torch.float32,
                 packed_experts: bool = False,
                 stacked_experts: bool = False,    # see V4LayerStack: regression
                 dense_fp8: bool | None = None, tp=None):
        super().__init__()
        from tnd.models.deepseek_v4_fp8_linear import dense_fp8_enabled
        dense_fp8 = dense_fp8_enabled(dense_fp8, (dim, moe_inter_dim))
        if n_shared_experts != 1:
            raise ValueError(
                f"V4 assumes exactly one shared expert; config says "
                f"{n_shared_experts}. The reference asserts the same.")
        self.dim = dim
        self.n_routed_experts = n_routed_experts
        # EP shard geometry, read BEFORE the expert buffers are built because
        # it decides their extent. At world 1 this is
        # `(1, 0, n_routed_experts)` -- today's sizing exactly.
        from tnd.config import ep_expert_shard
        self.ep_world, self.ep_rank, self.n_routed_local = ep_expert_shard(
            n_routed_experts)
        self.ep_expert_offset = self.ep_rank * self.n_routed_local
        # Tensor parallelism (`tnd.config.V4TpShard`): the routed experts are
        # index-sharded over the TP ranks exactly as EP shards them (the same
        # `ep_expert_offset` / `n_routed_local` pair sizes the stacked buffers
        # and steers the loader), but nothing is dispatched: every rank holds
        # every token, runs its own experts on them and the layer's output is
        # a partial sum one all-reduce completes (`forward`). The shared expert
        # shards by width and joins the same partial sum.
        self._tp_experts = False
        shared_inter = moe_inter_dim * n_shared_experts
        if tp is not None and tp.world > 1:
            if self.ep_world > 1:
                raise RuntimeError(
                    f"V4MoE: TND_TP_WORLD_SIZE={tp.world} and TND_EP_WORLD_SIZE="
                    f"{self.ep_world} together are not a V4 layout; set one of them.")
            if tp.n_routed_global != n_routed_experts:
                raise RuntimeError(
                    f"V4MoE: the TP shard was deduced for {tp.n_routed_global} routed "
                    f"experts, this layer has {n_routed_experts}")
            self._tp_experts = True
            self.n_routed_local = tp.n_routed_local
            self.ep_expert_offset = tp.expert_lo
            shared_inter = tp.shared_inter_local
        # Only the ROUTED experts are MXFP4. The shared expert is block-FP8 in
        # the checkpoint, so it is never packed.
        #
        # STACKED is the fast path: one buffer per layer instead of 256, so a
        # grouped kernel can serve every selected expert in one launch. 774 GEMM
        # launches per decode step become 86. The per-expert ModuleList is kept
        # for the unpacked/dense case and as the correctness reference.
        self.stacked = bool(packed_experts and stacked_experts)
        self.experts_stacked = None
        self.experts = nn.ModuleList()
        if self.stacked:
            from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
            # `n_routed_local`, NOT `n_routed_experts`: under EP this rank holds
            # E/N experts and the dispatcher hands it LOCAL ids. The gate above
            # still scores all E -- routing is replicated, storage is sharded.
            self.experts_stacked = V4StackedExperts(
                self.n_routed_local, dim, moe_inter_dim, swiglu_limit,
                dtype=dtype)
        else:
            if self.ep_world > 1:
                # The per-expert path indexes `self.experts[i]` by GLOBAL id and
                # has no notion of a shard, so an EP rank would read the wrong
                # module or run off the end. Refuse at construction rather than
                # let a partial shard reach a forward (EP rule 3).
                raise RuntimeError(
                    f"V4MoE: TND_EP_WORLD_SIZE={self.ep_world} requires the "
                    "stacked expert path (packed_experts=True, "
                    "stacked_experts=True); the per-expert ModuleList cannot "
                    "hold an expert shard."
                )
            self.experts = nn.ModuleList([
                V4Expert(dim, moe_inter_dim, swiglu_limit, dtype,
                         packed=packed_experts)
                for _ in range(self.n_routed_local)])
        self.shared_experts = V4Expert(dim, shared_inter, swiglu_limit, dtype,
                                       dense_fp8=dense_fp8)
        self.gate = V4Gate(layer_id, dim, n_routed_experts, n_activated_experts,
                           vocab_size, num_hash_layers, score_func, route_scale,
                           dtype)
        # EP Phase 0: the process-wide EpDispatcher holder, attached post-load
        # by the runner (`_ep_runner.maybe_attach_ep_dispatcher`). None == the
        # pre-EP path, byte-identical. Mirrors `DeepseekMoE` (`deepseek.py:584`).
        self._ep_dispatcher = None
        # EP lockstep: while set, every dispatch is padded to this many tokens
        # (the convoy's T_group). The V4 runner sets it for one step and clears
        # it after; None == dispatch exactly the tokens given.
        self._ep_pad_rows = None
        # Run the exchange even when this rank holds every expert (world 1).
        # Only the loopback rigs set it: they check the dispatch/combine
        # plumbing on one process. Serving never does (see `_forward_ep`).
        self._ep_force_exchange = False
        # FlashInfer's MoE all-to-all (`tnd._ep_runner.make_moe_a2a`), attached with the
        # dispatcher when TND_EP_A2A=flashinfer and the rank has peers. None ==
        # the Phase 0 exchange.
        self._ep_a2a = None
        # TND_V4_FFN=mega: this layer's FFN half on DeepGEMM's mega kernels
        # (`deepseek_v4_mega.MegaLayer`, set by `convert_stack` at load). The fused
        # layer loops call its chain; `forward` runs it staged; under EP it is also
        # the exchange. A plain attribute: the state dict does not change.
        self._mega = None
        # DeepEP's EPBuffer (`tnd._ep_runner.make_moe_deepep`), attached with the
        # dispatcher when TND_EP_A2A=deepep and the rank has peers: DeepInfer's
        # exchange. None == another exchange serves.
        self._ep_deepep = None
        # SMs per DeepEP dispatch (`tnd._ep_runner.deepep_num_sms`); 0 == DeepEP's estimate.
        self._ep_deepep_sms = 0
        # This layer's slice of the expert-load counter that DeepEP's dispatch adds
        # its received tokens to (`ExpertLoadStats.recv_view`). Set == the gate
        # does not record; None == the gate records, if a counter is attached.
        self._ep_deepep_counts = None
        # The group's expert-load counter (`tnd._ep_runner.ExpertLoadStats`),
        # attached with the dispatcher under TND_EP_LOAD_STATS=1 when the rank
        # has peers, and this layer's row in it. None == nothing is counted.
        self._expert_load = None
        self._expert_load_layer = -1
        # TP: set by `V4ForCausalLM.attach_tp_group`; None == no collective.
        self._tp_group = None
        self._tp_all_reduce = None

    # ---- the EP surface `_ep_runner._moe_modules()` probes for --------------
    #
    # It selects sparse MoE layers by attribute, not by isinstance:
    # `attach_ep_dispatcher` + `n_routed` + `top_k` + `hidden_size`. V4 spells
    # all three dims differently, so they are aliased rather than renamed --
    # the checkpoint-matching names stay the ones the rest of V4 reads.

    @property
    def n_routed(self) -> int:
        """Alias of ``n_routed_experts`` for the EP probe."""
        return self.n_routed_experts

    @property
    def top_k(self) -> int:
        """Alias of the gate's ``n_activated_experts`` for the EP probe.

        This is the ``k`` the dispatcher is constructed with, and
        ``ep_dispatch`` hard-checks ``topk_ids.size(1) == top_k`` -- so a
        disagreement between this and `V4Gate.topk` aborts in C++ rather than
        mis-routing.
        """
        return self.gate.topk

    @property
    def hidden_size(self) -> int:
        """Alias of ``dim`` for the EP probe."""
        return self.dim

    def attach_ep_dispatcher(self, dispatcher) -> None:
        """Attach the process-wide ``EpDispatcher`` (``_ep_ops.make_ep_dispatcher``).

        Called once post-load by the runner -- the ``kv_cache._mla_runner``
        attachment idiom. With none attached (the default) `forward` is
        byte-identical to the pre-EP path.

        No TP+EP hybrid flag here, unlike `DeepseekMoE`: V4 refuses tensor
        parallelism outright (`tnd.config.tp_shard_dims`), so EP on V4 is
        always the pure-EP composition and the MoE layer never owes a TP
        all-reduce.
        """
        self._ep_dispatcher = dispatcher

    def ep_exchanges(self) -> bool:
        """Whether this layer exchanges tokens with peer ranks: a dispatcher is
        attached and the group has more than one rank -- the dispatcher's own
        `world_size()` when it has one, else ``TND_EP_WORLD_SIZE`` -- or a loopback
        rig forces the exchange (``_ep_force_exchange``). With no peer the experts
        run in place (`_forward_ep`) and nothing needs the convoy's lockstep
        (`V4ForCausalLM._ep_moes`)."""
        d = self._ep_dispatcher
        if d is None:
            return False
        if self._ep_force_exchange:
            return True
        world = int(d.world_size()) if hasattr(d, "world_size") else int(self.ep_world)
        return world > 1

    def _forward_ep(self, dispatcher, xf: torch.Tensor,
                    indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Routed-expert path under expert parallelism.

        ``dispatch -> grouped expert GEMM on the packed packet -> combine``.
        At EP=1 this same path runs with the all-to-all degenerated to a local
        permute, so there is no EP=1 special case -- which is what makes the
        parity rig's EP=1 arm meaningful.

        THE ROUTING WEIGHT IS APPLIED EXACTLY ONCE, BY ``ep_combine``. Its
        reverse scatter-add multiplies by the per-slot weight it kept from the
        matching dispatch (`csrc/distributed/ep_dispatcher.cpp:374`), and
        `fused_experts_slots` documents the same contract for the DeepSeek
        path: "applying it in both places would square the weights". So the
        grouped GEMM here is fed ones, not ``recv_w``.
        """
        from tnd import _ep_ops

        local = self.experts_stacked.n_experts
        if local != self.n_routed_local:
            # A partial shard never runs (EP rule 3). The buffers hold the
            # GLOBAL expert set but the dispatcher hands back LOCAL ids, so the
            # GEMM would index the wrong experts and produce fluent, wrong
            # output -- the failure mode this file's header is written against.
            raise RuntimeError(
                f"V4MoE: TND_EP_WORLD_SIZE={self.ep_world} shards the experts "
                f"to {self.n_routed_local} per rank, but this layer's stacked "
                f"buffers hold {local}. Rank-aware V4 expert loading is step "
                "A2 of the multi-GPU H200 V4-Flash work and has not "
                "landed; refusing to index a global shard with local ids."
            )

        n = xf.shape[0]
        if not self.ep_exchanges():
            # THIS RANK HOLDS EVERY EXPERT, so no slot leaves it and there is no
            # peer to receive one. The exchange would still pack every slot,
            # all-to-all it to itself, compact, run the experts one slot per
            # row, uncompact and combine: 39 ms of a 416 ms step on a B300
            # (2,048-row chunk + 12 decode rows, 2026-10-13), plus 14 ms of
            # casts around it. The same experts run here in place, through the
            # call the non-EP path makes -- same kernel, same numerics -- and
            # without the lockstep pad, which only sizes the exchange.
            if n == 0:
                return xf.new_zeros(0, self.dim, dtype=torch.float32)
            return self._routed_in_place(xf, indices, weights)
        if self._ep_deepep is not None:
            return self._forward_deepep(self._ep_deepep, xf, indices, weights)
        if self._ep_a2a is not None:
            return self._forward_a2a(self._ep_a2a, xf, indices, weights)
        if self._ep_pad_rows is not None:
            xf, indices, weights = ep_pad_dispatch_rows(
                xf, indices, weights, self._ep_pad_rows, self.n_routed_experts)
        # Casts are per the op contract (bf16/int32/fp32, contiguous) and are
        # no-ops on already-conforming tensors.
        xd = xf.to(torch.bfloat16).contiguous()
        idd = indices.to(torch.int32).contiguous()
        wd = weights.to(torch.float32).contiguous()
        _LEDGER.opened(self)
        recv_x, recv_w, recv_local_ids = _ep_ops.ep_dispatch(dispatcher, xd, idd, wd)
        # One expert per packet row, so the stacked kernel runs with S=1 and
        # its weighted sum over slots degenerates to an identity reduce.
        ones = torch.ones_like(recv_w).unsqueeze(-1)
        packet_out = self.experts_stacked(
            recv_x, recv_local_ids.unsqueeze(-1), ones)
        out = _ep_ops.ep_combine(
            dispatcher, packet_out.to(torch.bfloat16).contiguous())
        _LEDGER.closed(self)
        # fp32 to match the non-EP branch, whose grouped GEMM returns fp32 --
        # the shared-expert add below must happen at the same width on both
        # paths or the two disagree by more than the kernels do.
        return out[:n].float()

    def _routed_in_place(self, xf: torch.Tensor, indices: torch.Tensor,
                         weights: torch.Tensor) -> torch.Tensor:
        """The routed experts on this rank's own tokens. On the trtllm layout a bf16
        ``xf`` gets the kernel's bf16 output back, and `forward` adds the bf16 shared
        expert to it in one launch. Torch computes a bf16 add as the fp32 add rounded
        to bf16, so the sum is bit-identical to the ``(fp32 + fp32).to(bf16)`` of the
        fp32 route, minus 2 launches. Every other route returns fp32
        (`V4StackedExperts.forward`), except `fi` under an explicit
        ``TND_V4_MOE_BF16_COMBINE=1``. ``=0`` restores the fp32 route
        (`moe_bf16_combine_on`)."""
        se = self.experts_stacked
        bf16_out = moe_bf16_combine_on() and (getattr(se, "trtllm_layout", False)
                                              or os.environ.get("TND_V4_MOE_BF16_COMBINE") == "1")
        if self._tp_experts:
            # TP: the kernel skips another rank's pairs (`forward_local`,
            # trtllm and fi routes); the other routes take sentinel ids.
            ok = getattr(se, "local_route_ok", None)
            if ok is not None and ok(int(xf.shape[0]) * int(indices.shape[1]), cuda=xf.is_cuda):
                out_dtype = xf.dtype if bf16_out else torch.float32
                if tp_moe_compact_on() and not (xf.is_cuda and torch.cuda.is_current_stream_capturing()):
                    return self._routed_local_compact(se, xf, indices, weights, out_dtype)
                return se.forward_local(xf, indices, weights, self.n_routed_experts,
                                        self.ep_expert_offset, out_dtype=out_dtype)
            indices, weights = self._tp_local_ids(indices, weights)
        if bf16_out:
            return se(xf, indices, weights, out_dtype=xf.dtype)
        return se(xf, indices, weights)

    def _routed_local_compact(self, se, xf: torch.Tensor, indices: torch.Tensor,
                              weights: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """P3 of plan-2026-10-26 (``TND_V4_TP_MOE_COMPACT=1``, eager only): hand
        `forward_local` only the rows that hold at least one pair of THIS
        rank's experts, compacted, and scatter its output back into a zero
        ``[T, dim]`` partial. The kernel's routing, permute and finalize
        phases then see ``T * S / N`` pairs rather than ``T * S`` with skips.

        The row pick is a ``nonzero`` (a host sync, a dynamic shape), so this
        is a measuring knob for P0's census and never runs inside a captured
        step; the capturable form needs a static-shape compaction and waits
        for P0's number."""
        local = indices - self.ep_expert_offset
        mine = (local >= 0) & (local < self.n_routed_local)
        keep = mine.any(dim=1).nonzero(as_tuple=True)[0]
        out = torch.zeros(xf.shape[0], self.dim, dtype=out_dtype, device=xf.device)
        if keep.numel():
            part = se.forward_local(xf[keep], indices[keep], weights[keep],
                                    self.n_routed_experts, self.ep_expert_offset,
                                    out_dtype=out_dtype)
            out.index_copy_(0, keep, part.to(out_dtype))
        return out

    def _tp_local_ids(self, indices: torch.Tensor, weights: torch.Tensor):
        """Global routing ids -> this rank's LOCAL ids, with another rank's
        expert made harmless. Two `torch.where`, no host sync, so it runs inside
        a captured step.

        * grouped routes (`fi`, `mx4`, `tiled`, torch): the id becomes the
          padding sentinel (the global expert count, >= every local count), which
          each of them already treats as "contributes nothing" -- `fi_mask_sentinel`
          folds it to expert 0 at weight 0, `v4_moe_mx4._plan` drops bin E, the
          tiled route zeroes an id >= E;
        * the trtllm layout (`_forward_trtllm`, which hands ids to the kernel as
          they are): expert 0 at weight 0, exact on every kernel (0 x finite = 0).
        """
        local = indices - self.ep_expert_offset
        mine = (local >= 0) & (local < self.n_routed_local)
        if getattr(self.experts_stacked, "trtllm_layout", False):
            return (torch.where(mine, local, torch.zeros_like(local)),
                    torch.where(mine, weights, torch.zeros_like(weights)))
        return torch.where(mine, local, torch.full_like(local, self.n_routed_experts)), weights

    def _forward_a2a(self, a2a, xf: torch.Tensor, indices: torch.Tensor,
                     weights: torch.Tensor) -> torch.Tensor:
        """Routed experts over FlashInfer's MoE all-to-all (`tnd._ep_runner.make_moe_a2a`).

        The tokens are quantised to MXFP8 once, here, and travel quantised: the
        expert kernel quantises its input anyway, so the payload is a quarter
        of bf16 plus one scale byte per 32 values. Each token goes once to each
        rank that owns one of its experts, with its ids and routing weights;
        that rank runs only its experts on what it received
        (`V4StackedExperts.forward_fi_local`, writing straight into the combine
        workspace), and the combine sums each token's shares back on its own
        rank. The routing weight is applied once, by the expert kernel.

        Every rank must exchange the same number of times with the same
        per-rank row bound: ``_ep_pad_rows``, the convoy's padded T_group, set
        by the V4 runner on every lockstep forward. No pad rows are built: a
        rank sends only its real tokens, and slots no token filled reach the
        kernel with an id outside this rank's range.

        Which arm runs is `_deepep_fi_local`, decided once at attach and agreed by every
        rank (`tnd._ep_runner.agree_a2a_arm`): MXFP8 here where the stacks hold a fused
        layout on the sm_100 family and FlashInfer's `mxfp8_quantize` runs; BF16 and the
        stacks' own forward everywhere else (`_forward_a2a_bf16`: sm_120, Hopper, and the
        halves layout on any GPU). A fused layout on the sm_100 family whose
        `mxfp8_quantize` probe failed is refused with the probe's reason
        (`a2a_mxfp8_refusal`)."""
        if not self._deepep_fi_local(xf.device):
            return self._forward_a2a_bf16(a2a, xf, indices, weights)
        from flashinfer import mxfp8_quantize
        n, dim, k = int(xf.shape[0]), self.dim, int(indices.shape[1])
        rows = int(self._ep_pad_rows) if self._ep_pad_rows is not None else n
        if n > rows:
            raise RuntimeError(
                f"EP lockstep: a forward exchanged {n} tokens but the group agreed "
                f"T_group={rows} for this step")
        dev = xf.device
        if n:
            xq, xsf = mxfp8_quantize(xf.to(torch.bfloat16).contiguous(),
                                     is_sf_swizzled_layout=False, alignment=256)
            xsf = xsf.view(torch.uint8).reshape(n, dim // 32)
        else:
            xq = torch.empty(0, dim, dtype=torch.float8_e4m3fn, device=dev)
            xsf = torch.empty(0, dim // 32, dtype=torch.uint8, device=dev)
        ids = indices.to(torch.int32).contiguous()
        wts = weights.to(torch.float32).contiguous()
        _LEDGER.opened(self)
        rq, rsf, rids, rw = a2a.dispatch(ids, [xq, xsf, ids, wts], rows,
                                         invalid_token_expert_id=_A2A_EMPTY_SLOT,
                                         expert_id_payload_index=2)
        R = int(rq.shape[0]) * int(rq.shape[1])
        try:
            out = a2a.get_combine_payload_tensor_in_workspace(rows, dim, torch.bfloat16)
            self.experts_stacked.forward_fi_local(
                rq.reshape(R, dim), rsf.reshape(R, dim // 32), rids.reshape(R, k),
                rw.reshape(R, k), self.n_routed_experts, self.ep_expert_offset,
                out.view(R, dim))
        except Exception:
            # A failure between dispatch and combine leaves the exchange in
            # "dispatched"; every later call would then fail "dispatch called
            # twice without combine" and hide this error (a CUDA-graph capture
            # that fails here is retried lazily). Return it to idle.
            a2a._state.phase = "idle"
            raise
        y = a2a.combine(out, rows, payload_in_workspace=True)
        _LEDGER.closed(self)
        return y[:n].float()

    def _forward_a2a_bf16(self, a2a, xf: torch.Tensor, indices: torch.Tensor,
                          weights: torch.Tensor) -> torch.Tensor:
        """`_forward_a2a` for experts that take BF16 input: the stacked experts' own
        forward (`V4StackedExperts.forward`), which picks its kernel as the one-GPU path
        does (on sm_120: the pair-GEMV below 32 pairs, the tile above). Same exchange,
        same row bound, same combine; three things differ:

        * BF16 travels, not MXFP8 + scales. FlashInfer sizes the workspace for BF16
          hidden states (`MoeAlltoAll.get_moe_workspace_size_per_rank`), so it fits.
        * Each received slot's GLOBAL id becomes this rank's LOCAL id. A slot of another
          rank, or a row no token filled (id `_A2A_EMPTY_SLOT`), gets the sentinel id
          ``n_routed_local`` and weight 0. Every route gives exactly 0 for an id >= E
          (GEMV: a select after the dot product; tile: the pair is never written into the
          zeroed output; mx4: bin E is dropped), so the stale activations of an unfilled
          row never reach the output.
        * The forward returns this rank's weighted sum in fp32; it is rounded to BF16
          into the combine workspace, as the fused kernels write it.

        Each expert sees the same BF16 row the one-GPU path gives it, so the products
        are the one-GPU path's; the sum differs by the BF16 rounding of each rank's
        share and the order of the combine.

        Each rank runs ``world`` forwards of ``rows`` rows, filled or not, so the peak
        expert memory is one slab's whatever the world size, while the time and the
        FlashInfer workspace grow with it."""
        arm = getattr(self, "_a2a_arm_cached", None)
        if arm is not None and arm[0] == "refused":
            raise RuntimeError(a2a_mxfp8_refusal(arm[1]))
        n, dim, k = int(xf.shape[0]), self.dim, int(indices.shape[1])
        rows = int(self._ep_pad_rows) if self._ep_pad_rows is not None else n
        if n > rows:
            raise RuntimeError(
                f"EP lockstep: a forward exchanged {n} tokens but the group agreed "
                f"T_group={rows} for this step")
        x = xf.to(torch.bfloat16).contiguous()
        ids = indices.to(torch.int32).contiguous()
        wts = weights.to(torch.float32).contiguous()
        _LEDGER.opened(self)
        rx, rids, rw = a2a.dispatch(ids, [x, ids, wts], rows,
                                    invalid_token_expert_id=_A2A_EMPTY_SLOT,
                                    expert_id_payload_index=1)
        world, slab = int(rx.shape[0]), int(rx.shape[1])      # [world, rows, dim]
        try:
            local = rids.reshape(world, slab, k) - self.ep_expert_offset
            mine = (local >= 0) & (local < self.n_routed_local)
            lids = torch.where(mine, local, torch.full_like(local, self.n_routed_local))
            lw = rw.reshape(world, slab, k)
            lw = torch.where(mine, lw, torch.zeros_like(lw))
            out = a2a.get_combine_payload_tensor_in_workspace(rows, dim, torch.bfloat16)
            out = out.view(world, slab, dim)
            # One call per source rank's slab of ``rows`` rows: the shape a one-GPU forward of
            # ``rows`` tokens has. One call over all world x rows rows held world times the
            # forward's fp32 intermediates at once: on 2x RTX PRO 6000 (a 16-expert test model, 2026-12-04)
            # the EP prefill graphs took 51.09 GiB and the KV pool kept 1 block; per slab the
            # same capture took 25.85 GiB and the pool 259,328 blocks.
            for s in range(world):
                out[s].copy_(self.experts_stacked(rx[s].reshape(slab, dim), lids[s], lw[s]))
        except Exception:
            a2a._state.phase = "idle"          # as in `_forward_a2a`
            raise
        y = a2a.combine(out, rows, payload_in_workspace=True)
        _LEDGER.closed(self)
        return y[:n].float()

    def _deepep_fi_local(self, device) -> bool:
        """Whether received rows go to `V4StackedExperts.forward_fi_local` (Blackwell: the trtllm
        or interleave64 layout, MXFP8 input, GLOBAL ids) rather than the stacked experts' own
        forward (Hopper's mx4 route, sm_120's tile, LOCAL ids, the empty-slot sentinel id >= E).
        Both exchanges ask it: DeepEP (`_forward_deepep`) and FlashInfer's all-to-all
        (`_forward_a2a`).

        "Blackwell" here is the sm_100 family (B200, B300), not "major >= 10": both layouts
        are read only by FlashInfer kernels built for capability 10.x, and an sm_120 GPU
        (RTX 50-series, RTX PRO 6000) has none of them.

        Decided once per layer (`expert_arm`) and kept. Under the all-to-all the attach
        decides it and the ranks agree it (`tnd._ep_runner.agree_a2a_arm`); nothing later
        overwrites it. A first call inside a CUDA-graph capture raises: there the
        `mxfp8_quantize` probe answers "not decided", and keeping that answer as BF16 would
        fix the wrong arm for good."""
        arm = getattr(self, "_a2a_arm_cached", None)
        if arm is None:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "V4MoE: the expert arm of the EP exchange must be decided before a CUDA-graph "
                    "capture (the attach decides it); inside a capture the mxfp8_quantize probe "
                    "cannot run")
            arm = V4MoE._set_a2a_arm(self, *expert_arm(self.experts_stacked, device))
        return arm[0] == "mxfp8"

    def _decide_a2a_arm(self, device) -> tuple:
        """This layer's `expert_arm`, computed now, not kept."""
        return expert_arm(self.experts_stacked, device)

    def _set_a2a_arm(self, arm: str, why: str = "") -> tuple:
        """Keep the arm ``(arm, why)`` for this layer: the attach's agreed value, or the
        first eager decision. Returns it."""
        self._a2a_arm_cached = (arm, why)
        return self._a2a_arm_cached

    def _forward_deepep(self, buf, xf: torch.Tensor, indices: torch.Tensor,
                        weights: torch.Tensor) -> torch.Tensor:
        """Routed experts over DeepEP's ``EPBuffer`` (`tnd._ep_runner.make_moe_deepep`), the
        exchange DeepInfer runs DeepSeek-V4.1 with (DeepEP exchange, step 1).

        Each token goes once to each rank that owns one of its experts. A received row carries
        the token's top-k with this rank's LOCAL expert ids and -1 for the slots other ranks own
        (DeepEP's non-expanded layout). This rank runs only its experts and writes one weighted
        row per token; the combine sums each token's rows back on its own rank. The routing
        weight is applied once, by the expert kernel.

        The dispatch never waits on the host (``do_cpu_sync=False``), so a CUDA graph holds it:
        the outputs are sized to ``rows`` x world, and the rows past the received count
        (``handle.psum_num_recv_tokens_per_scaleup_rank[-1]``, on the device) hold stale data.
        They become empty slots before the experts run; the combine reads only the received rows.
        ``rows`` is the convoy's padded T_group (``_ep_pad_rows``), equal on every rank, as for
        FlashInfer's all-to-all. With the expert counter on, DeepEP adds each local expert's
        received tokens to ``_ep_deepep_counts`` inside the dispatch kernel.

        On Blackwell (`_deepep_fi_local`) the tokens travel as MXFP8, as over FlashInfer's
        all-to-all: each rank quantises its own ``n`` rows once, and the FP8 data and its scale
        bytes (one per 32 values, sent as packed UE8M0x4, the scale format DeepEP accepts) arrive
        ready for the expert kernel. BF16 on the wire carried twice the bytes, and the receiver
        quantised all ``rows`` x world capacity rows (4x B200, 2026-10-26: -4.1% at c4).
        On Hopper the experts take BF16, so BF16 travels."""
        import deep_ep
        n, dim, k = int(xf.shape[0]), self.dim, int(indices.shape[1])
        rows = int(self._ep_pad_rows) if self._ep_pad_rows is not None else n
        if n > rows:
            raise RuntimeError(
                f"EP lockstep: a forward exchanged {n} tokens but the group agreed "
                f"T_group={rows} for this step")
        dev = xf.device
        fp8 = self._deepep_fi_local(dev)
        ids = indices.to(deep_ep.topk_idx_t).contiguous()
        wts = weights.to(torch.float32).contiguous()
        if n == 0:
            # A rank with no forward of its own (`ep_dummy_dispatch`) still joins the collective.
            # One row that selects no expert (-1) sends nothing and counts nothing.
            ids = torch.full((1, k), -1, dtype=deep_ep.topk_idx_t, device=dev)
            wts = torch.zeros(1, k, dtype=torch.float32, device=dev)
            x = (torch.zeros(1, dim, dtype=torch.float8_e4m3fn, device=dev),
                 torch.zeros(1, dim // 128, dtype=torch.int32, device=dev)) if fp8 else \
                torch.zeros(1, dim, dtype=torch.bfloat16, device=dev)
        elif fp8:
            from flashinfer import mxfp8_quantize
            xq, xsf = mxfp8_quantize(xf.to(torch.bfloat16).contiguous(),
                                     is_sf_swizzled_layout=False, alignment=256)
            x = (xq, xsf.view(torch.uint8).reshape(n, dim // 32).view(torch.int32))
        else:
            x = xf.to(torch.bfloat16).contiguous()
        _LEDGER.opened(self)
        recv_x, recv_ids, recv_w, handle, _ = buf.dispatch(
            x, topk_idx=ids, topk_weights=wts,
            cumulative_local_expert_recv_stats=self._ep_deepep_counts,
            num_experts=self.n_routed_experts, num_max_tokens_per_rank=max(rows, 1),
            do_cpu_sync=False, num_sms=self._ep_deepep_sms)
        R = int(recv_ids.shape[0])
        received = torch.arange(R, device=dev) < handle.psum_num_recv_tokens_per_scaleup_rank[-1]
        mine = received.unsqueeze(1) & (recv_ids >= 0)
        if fp8:
            rq, rsf = recv_x
            gids = torch.where(mine, recv_ids.to(torch.int32) + self.ep_expert_offset,
                               _A2A_EMPTY_SLOT)
            out = torch.empty(R, dim, dtype=torch.bfloat16, device=dev)
            self.experts_stacked.forward_fi_local(
                rq, rsf.view(torch.uint8).reshape(R, dim // 32), gids.contiguous(),
                recv_w.contiguous(), self.n_routed_experts, self.ep_expert_offset, out)
        else:
            # Every TND grouped kernel drops an id >= E (`fi_mask_sentinel`'s contract).
            lids = torch.where(mine, recv_ids, torch.full_like(recv_ids, self.n_routed_local))
            out = self.experts_stacked(recv_x, lids, torch.where(mine, recv_w, torch.zeros_like(recv_w)))
            out = out.to(torch.bfloat16).contiguous()
        y, _, _ = buf.combine(out, handle=handle)
        _LEDGER.closed(self)
        return y[:n].float()

    def ep_dummy_dispatch(self) -> None:
        """This layer's share of a forward this rank does not have.

        Under the convoy every rank runs the group-agreed number of forwards
        per step. A rank with fewer real ones still owes the collective its
        dispatch + combine per MoE layer; this issues exactly that, all pad
        rows, with no attention and no KV or arena write.
        """
        if self._mega is not None:
            # Mega MoE is the exchange: a 0-token call joins the peers' collective
            self._mega.dummy()
            return
        if self._ep_dispatcher is None or self._ep_pad_rows is None:
            raise RuntimeError(
                "V4MoE.ep_dummy_dispatch needs an attached dispatcher and a "
                "step pad target (set by the V4 runner's EP lockstep path)")
        dev = self.gate.weight.device
        k = self.top_k
        self._forward_ep(
            self._ep_dispatcher,
            torch.zeros(0, self.dim, device=dev, dtype=torch.bfloat16),
            torch.zeros(0, k, device=dev, dtype=torch.int32),
            torch.zeros(0, k, device=dev, dtype=torch.float32))

    def ep_dummy_exchange(self, pad: int) -> None:
        """One dummy exchange at ``pad`` rows, for `tnd._ep_ledger.drain`: the
        exchange a failed forward still owed its peers. The pad target the
        lockstep set for the step is gone by then (its ``finally`` cleared it),
        so the ledger hands over the forward's own pad rows. Under Mega MoE the
        pad rows choose the buffer the dummy joins, the one the peers' calls of
        that forward use (`MegaFFNContext.buffer_for`)."""
        old = self._ep_pad_rows
        self._ep_pad_rows = int(pad)
        try:
            self.ep_dummy_dispatch()
        finally:
            self._ep_pad_rows = old

    @property
    def is_hash_routed(self) -> bool:
        return self.gate.hash

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None):
        shape = x.shape
        xf = x.reshape(-1, self.dim)
        ids = input_ids.reshape(-1) if input_ids is not None else None
        from tnd.models.deepseek_v4_regions import region
        if self._mega is not None:
            # TND_V4_FFN=mega, a caller other than the fused loops: gate, routed and
            # shared experts in Mega MoE, the input quantised and staged into its buffer
            with region("moe: mega (staged)"):
                return self._mega.staged(xf, ids).type_as(x).reshape(shape)
        with region("moe: gate"):
            weights, indices = self.gate(xf, ids)
        if self._expert_load is not None and self._ep_deepep_counts is None:
            # The rows that run experts. Sentinel rows (`ep_pad_dispatch_rows`)
            # and `ep_dummy_dispatch` never reach this line. A decode-only step's
            # convoy pad rows do, and count: they run the experts like real rows.
            # Under DeepEP the dispatch kernel counts the same rows on the receiving rank.
            self._expert_load.record(self._expert_load_layer, indices)
        if self.stacked:
            # One grouped call per weight group. No bincount (a GPU->CPU sync),
            # no 256-iteration Python loop, no per-expert torch.where.
            with region("moe: routed experts"):
                dispatcher = self._ep_dispatcher
                if dispatcher is not None:
                    y = self._forward_ep(dispatcher, xf, indices, weights)
                elif self.ep_world > 1:
                    # Env sharded the experts but nothing attached a
                    # dispatcher: the grouped GEMM would index this rank's
                    # local stacks with GLOBAL ids. Fail loud, never
                    # silently mis-route (EP rule 3).
                    raise RuntimeError(
                        f"V4MoE: TND_EP_WORLD_SIZE={self.ep_world} shards the "
                        "experts but no EpDispatcher is attached. Attach one "
                        "via attach_ep_dispatcher (runner init) or unset "
                        "TND_EP_WORLD_SIZE."
                    )
                else:
                    y = self._routed_in_place(xf, indices, weights)
        else:
            y = torch.zeros_like(xf, dtype=torch.float32)
            counts = torch.bincount(indices.flatten(),
                                    minlength=self.n_routed_experts).tolist()
            off = self.ep_expert_offset           # 0 unless TP index-shards the experts
            for i in range(self.n_routed_local):
                if counts[i + off] == 0:
                    continue
                idx, top = torch.where(indices == i + off)
                y[idx] += self.experts[i](xf[idx], weights[idx, top, None])
        # The shared expert runs for EVERY token, unweighted.
        with region("moe: shared expert"):
            y = y + self.shared_experts(xf)
        y = y.type_as(x)
        if self._tp_all_reduce is not None:
            # TP: this rank's experts and its slice of the shared expert are a
            # partial sum; one all-reduce makes every rank's output the same.
            y = self._tp_all_reduce(self._tp_group, y.contiguous())
        return y.reshape(shape)

"""MoE router tail in one Triton kernel: score -> top-k -> renormalise -> scale -> cast.

`DeepseekMoE._route` (`tnd/models/deepseek.py`) turns the router logits ``[T, E]`` into
``(topk_w [T, k], topk_idx [T, k])``. In eager torch that tail is about 8 kernels per MoE
layer for the softmax scorer (softmax, topk, sum, add eps, divide, scale, dtype cast, int32
cast) and about 10 for sigmoid / sqrtsoftplus (bias cast and add, topk, gather on top).
Qwen3-30B-A3B decode on 1x H200 pays 9.0 ms of fixed per-step cost from about 50 kernels per
layer (autobench run 20261122162237, `server_tnd.log:196`); vLLM runs the same tail as one
``topk_softmax`` op. `router_topk` runs it as one launch per layer, after the router GEMM.

One program owns one token row. It loads the row's ``E`` logits into registers, scores them,
then takes the top ``k`` by ``k`` passes of argmax-and-mask. The scorers:

* ``softmax`` (V2-Lite greedy, Qwen3-MoE): fp32 softmax over the row; select and weigh on it.
* ``sigmoid`` (V3 / GLM-5.2 noaux_tc): ``sigmoid(logit)``; select on ``score + bias``,
  weigh on ``score``.
* ``sqrtsoftplus`` (DeepSeek-V4 non-hash layers): ``sqrt(softplus(logit))``; same bias rule.

Hash routing (V4's first MoE layers) selects from a token-id table, not a top-k, and stays
on the eager path. So does any row wider than `MAX_EXPERTS` experts.

Tie rule. Equal selection scores take the LOWER expert id first (``tl.argmax`` breaks ties
to the left). The ids come out in descending score order. Eager ``torch.topk`` on CUDA does
not document its tie order, and the sigmoid / sqrtsoftplus arms call it with
``sorted=False``, so the eager ids may come out in another order. The expert GEMM sums over
the k slots, so slot order changes nothing but the summation order of the renormaliser.

`router_topk_torch` is the oracle: the eager tail, written once, with the same tie rule.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:                                   # pragma: no cover - no Triton wheel
    _HAVE_TRITON = False

SCORERS = {"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2}

# The row lives in registers of one program. 512 covers every shipped DeepSeek/GLM/Qwen
# MoE (Qwen3-30B-A3B 128, V3/GLM 256, V4-Flash 256); a wider row stays on the eager path.
MAX_EXPERTS = 512


def router_topk_torch(logits: torch.Tensor, top_k: int, scoring_func: str,
                      bias: torch.Tensor | None, renormalize: bool, scale: float,
                      out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The eager router tail of `DeepseekMoE._route` (no hash routing), lower id first on
    ties. Returns ``(topk_w [T, k] out_dtype, topk_idx [T, k] int32)``."""
    lg = logits.to(torch.float32)
    if scoring_func == "softmax":
        scores = lg.softmax(dim=-1)
    elif scoring_func == "sigmoid":
        scores = lg.sigmoid()
    elif scoring_func == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(lg).sqrt()
    else:
        raise ValueError(f"router_topk_torch: unknown scoring_func {scoring_func!r}")
    sel = scores if (bias is None or scoring_func == "softmax") else scores + bias.to(torch.float32)
    # Stable descending sort = lower id first among equal scores.
    idx = torch.sort(sel, dim=-1, descending=True, stable=True)[1][:, :top_k]
    w = scores.gather(-1, idx)
    if renormalize:
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
    return (w * scale).to(out_dtype), idx.to(torch.int32)


if _HAVE_TRITON:

    @triton.jit
    def _router_topk_kernel(
        logits_ptr, bias_ptr, w_ptr, idx_ptr,
        E, stride_row, scale,
        K: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
        SCORER: tl.constexpr, HAS_BIAS: tl.constexpr, RENORM: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)
        valid = offs < E
        x = tl.load(logits_ptr + row * stride_row + offs, mask=valid,
                    other=float("-inf")).to(tl.float32)
        if SCORER == 0:
            m = tl.max(x, axis=0)
            e = tl.where(valid, tl.exp(x - m), 0.0)
            scores = e / tl.sum(e, axis=0)
        elif SCORER == 1:
            scores = 1.0 / (1.0 + tl.exp(-x))
        else:
            # softplus(x) = max(x, 0) + log1p(exp(-|x|)). The interpreter has no libdevice
            # log1p, so log1p(t) is t - t^2/2 below t = 1e-4 (relative error under 1e-12) and
            # log(1 + t) above it.
            t = tl.exp(-tl.abs(x))
            lp = tl.where(t < 1e-4, t - 0.5 * t * t, tl.log(1.0 + t))
            scores = tl.sqrt(tl.maximum(x, 0.0) + lp)
        scores = tl.where(valid, scores, 0.0)
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs, mask=valid, other=0.0).to(tl.float32)
            sel = scores + b
        else:
            sel = scores
        sel = tl.where(valid, sel, float("-inf"))

        koffs = tl.arange(0, BLOCK_K)
        wv = tl.zeros([BLOCK_K], dtype=tl.float32)
        iv = tl.zeros([BLOCK_K], dtype=tl.int32)
        for j in tl.static_range(K):
            pick = tl.argmax(sel, axis=0, tie_break_left=True).to(tl.int32)
            hit = offs == pick
            w = tl.sum(tl.where(hit, scores, 0.0), axis=0)
            wv = tl.where(koffs == j, w, wv)
            iv = tl.where(koffs == j, pick, iv)
            sel = tl.where(hit, float("-inf"), sel)
        if RENORM:
            wv = wv / (tl.sum(wv, axis=0) + 1e-20)
        wv = wv * scale
        kmask = koffs < K
        tl.store(w_ptr + row * K + koffs, wv.to(w_ptr.dtype.element_ty), mask=kmask)
        tl.store(idx_ptr + row * K + koffs, iv, mask=kmask)


def router_topk_supported(n_experts: int, top_k: int, scoring_func: str) -> bool:
    """True when `router_topk` covers this router. Callers keep the eager tail otherwise."""
    return (_HAVE_TRITON and scoring_func in SCORERS
            and 0 < top_k <= n_experts <= MAX_EXPERTS)


def router_topk(logits: torch.Tensor, top_k: int, scoring_func: str,
                bias: torch.Tensor | None, renormalize: bool, scale: float,
                out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """One launch: ``logits [T, E]`` -> ``(topk_w [T, k] out_dtype, topk_idx [T, k] int32)``.

    Same result as `router_topk_torch` (fp32 math, lower id first on ties). No host sync
    and no allocation that depends on data, so it captures in a CUDA graph. ``bias`` is the
    noaux_tc selection bias and is ignored for ``softmax`` (no shipped softmax router has
    one). Raises when `router_topk_supported` is False."""
    T, E = logits.shape
    if not router_topk_supported(E, top_k, scoring_func):
        raise ValueError(
            f"router_topk: E={E}, top_k={top_k}, scoring_func={scoring_func!r} is not "
            f"covered (needs Triton, a scorer in {sorted(SCORERS)}, top_k <= E <= "
            f"{MAX_EXPERTS}); call router_topk_torch instead.")
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    w = torch.empty(T, top_k, device=logits.device, dtype=out_dtype)
    idx = torch.empty(T, top_k, device=logits.device, dtype=torch.int32)
    if T == 0:
        return w, idx
    has_bias = bias is not None and scoring_func != "softmax"
    # The kernel widens the bias to fp32 in registers, so a bf16 bias costs no cast launch.
    bias_arg = bias.contiguous() if has_bias else logits
    block_e = triton.next_power_of_2(E)
    _router_topk_kernel[(T,)](
        logits, bias_arg, w, idx, E, logits.stride(0), float(scale),
        K=top_k, BLOCK_E=block_e, BLOCK_K=triton.next_power_of_2(top_k),
        SCORER=SCORERS[scoring_func], HAS_BIAS=has_bias, RENORM=bool(renormalize),
        num_warps=4 if block_e >= 256 else 2,
    )
    return w, idx

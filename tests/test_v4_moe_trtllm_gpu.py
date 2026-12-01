"""FlashInfer's TRT-LLM MoE route for DeepSeek-V4 (`TND_V4_MOE_KERNEL=trtllm`), GPU half.

Needs CUDA, an SM100-family GPU (B200/B300) and FlashInfer >= 0.6.18 with
`trtllm_fp4_block_scale_routed_moe` and its trtllm-gen cubins. Skipped otherwise.

What runs here and nowhere else:

  * the host probe that lets a V4 load with the flag proceed passes on this GPU;
  * the layout `assign` writes equals FlashInfer's own helpers byte for byte;
  * the kernel's output equals a dequantized torch MoE on V4-Flash's expert
    shape (dim 4,096, inter 2,048, top_k 6), for routing from a topk layer and
    from a hash layer, at 1, 16 and 2,048 tokens;
  * V4's asymmetric clamp is the one applied (gate from above, up both sides);
  * the EP packet (one expert per row, padding sentinels) drops its pad rows;
  * a CUDA-graph capture after `trtllm_autotune` replays what eager computes,
    and the tuned tactics come back from disk on the next start.

The CPU half (layout inverse, argument mapping, flag, runner hook) is
`tests/test_v4_moe_trtllm.py`.
"""
from __future__ import annotations

import functools
import os
import sys
import unittest.mock

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

# As the server runs (scripts/systemd/tnd-server.conf, the benchmark contract's
# runtime env): the nodes carry flashinfer-cubin 0.6.13 beside flashinfer 0.6.18,
# and without this FlashInfer refuses to import. One CI run skipped all 12
# tests on that error ("flashinfer-cubin version (0.6.13) does not match").
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402


def _trtllm_missing() -> str:
    """Empty when this file can run; otherwise the first thing that is missing.

    Run 38433132396 (1xB300, flashinfer 0.6.18 beside flashinfer-cubin 0.6.13)
    skipped all 12 tests with one fixed reason, so nobody could tell which
    check failed. The reason now names it, with the exception text."""
    try:
        from flashinfer import mxfp8_quantize  # noqa: F401
    except Exception as e:  # noqa: BLE001 - the text is the diagnosis
        return f"`from flashinfer import mxfp8_quantize` raised {type(e).__name__}: {e}"
    try:
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return (f"`from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe` raised "
                f"{type(e).__name__}: {e}")
    if not torch.cuda.is_available():
        return "no CUDA device"
    major, minor = torch.cuda.get_device_capability(0)
    if major != 10:
        return f"needs an SM100-family GPU (B200/B300), got sm_{major}{minor}"
    return ""


_MISSING = _trtllm_missing()
pytestmark = pytest.mark.skipif(bool(_MISSING), reason=f"trtllm MoE unavailable: {_MISSING}")

D, I, E, K = 4096, 2048, 16, 6          # V4-Flash's expert shape, 16 experts
LIMIT = 10.0                             # V4-Flash swiglu_limit


def _rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-9)).item()


def _env(**kw):
    keys = ("TND_V4_MOE_KERNEL", "TND_V4_W13_LAYOUT")
    base = {k: v for k, v in os.environ.items() if k not in keys}
    base.update(kw)
    return unittest.mock.patch.dict(os.environ, base, clear=True)


@functools.lru_cache(maxsize=4)
def _pair(limit=LIMIT, seed=0):
    """Two layers with the SAME expert bytes: A in the checkpoint layout (the
    reference reads it), B in the trtllm layout (the kernel reads it)."""
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    g = torch.Generator(device="cuda").manual_seed(seed)
    A = V4StackedExperts(E, D, I, swiglu_limit=limit, layout="halves").cuda()
    B = V4StackedExperts(E, D, I, swiglu_limit=limit, layout="trtllm").cuda()
    for e in range(E):
        for which, rows, k in (("w1", I, D), ("w3", I, D), ("w2", D, I)):
            pk = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device="cuda", generator=g)
            # scales 2^-9 .. 2^-5: products of order one, so the clamp at 10 bites rarely
            # and the clamp at 1 (the clamp test) bites often
            sc = torch.randint(118, 123, (rows, k // 32), dtype=torch.uint8, device="cuda", generator=g)
            A.assign(e, which, pk, sc)
            B.assign(e, which, pk, sc)
    return A, B


@functools.lru_cache(maxsize=4)
def _dense(limit=LIMIT, seed=0):
    """A's experts dequantized: W13 [E, 2I, D] (gate rows first), W2 [E, D, I], fp32."""
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    A, _ = _pair(limit, seed)
    w13 = torch.stack([dequant_mxfp4(A.w13_packed[e], A.w13_scale[e], 32, torch.float32)
                       for e in range(E)])
    w2 = torch.stack([dequant_mxfp4(A.w2_packed[e], A.w2_scale[e], 32, torch.float32)
                      for e in range(E)])
    return w13, w2


def _mxfp8(x):
    """MXFP8 round trip along the last dim: E8M0 scale 2^ceil(log2(amax / 448)) per
    32 values, e4m3 values -- what the kernel does to its activations and to the
    SwiGLU output before the second GEMM."""
    xf = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = xf.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((xf / s).to(torch.float8_e4m3fn).float() * s).reshape(x.shape)


def _ref_moe(x, ids, wts, limit, quant=True, swap_clamp=False, clamp=True):
    """The routed MoE in torch from the dequantized checkpoint layout. Ids outside
    [0, E) contribute nothing (a dropped pad row)."""
    w13, w2 = _dense(limit)
    xin = _mxfp8(x) if quant else x.float()
    out = torch.zeros(x.shape[0], D, device=x.device)
    for e in range(E):
        rows, slots = torch.where(ids == e)
        if rows.numel() == 0:
            continue
        gu = xin[rows] @ w13[e].t()
        gate, up = gu[:, :I], gu[:, I:]
        if clamp and limit > 0:
            if swap_clamp:          # the wrong order: gate both sides, up from above
                gate, up = gate.clamp(-limit, limit), up.clamp(max=limit)
            else:                   # V4: gate from above, up both sides
                gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        h = F.silu(gate) * up
        if quant:
            h = _mxfp8(h)
        out.index_add_(0, rows, (h @ w2[e].t()) * wts[rows, slots].unsqueeze(-1).float())
    return out


def _gate(hash_layer: bool, vocab=64, seed=1):
    """A V4 gate: topk over sqrtsoftplus scores, or a hash layer's tid2eid table."""
    from tnd.models.deepseek_v4_moe import V4Gate
    torch.manual_seed(seed)
    gate = V4Gate(0, D, E, K, vocab, num_hash_layers=1 if hash_layer else 0,
                  score_func="sqrtsoftplus", route_scale=1.5, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        gate.weight.normal_(0, 0.02)
        if hash_layer:
            gate.tid2eid.copy_(torch.stack([torch.randperm(E)[:K] for _ in range(vocab)]))
        else:
            gate.bias.normal_(0, 0.1)
    return gate


def _inputs(T, hash_layer, seed=2):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, D, device="cuda", generator=g).to(torch.bfloat16)
    tokens = torch.randint(0, 64, (T,), device="cuda", generator=g)
    with torch.no_grad():
        wts, ids = _gate(hash_layer)(x, tokens)
    return x, ids, wts


def test_the_host_probe_passes_here():
    # Every V4 load with the flag refuses if this probe fails on a B200/B300.
    from tnd.models import deepseek_v4_stacked_experts as se
    assert se._trtllm_unavailable() == ""
    with _env(TND_V4_MOE_KERNEL="trtllm"):
        assert se.w13_layout_name() == "trtllm"


def test_enum_values_match_flashinfer():
    from flashinfer.fused_moe import ActivationType, RoutingMethodType
    from tnd.models import deepseek_v4_stacked_experts as se
    assert se._TRTLLM_ACT_SWIGLU == int(ActivationType.Swiglu)
    assert se._TRTLLM_ROUTING_RENORMALIZE == int(RoutingMethodType.Renormalize)


def test_the_layout_equals_flashinfers_helpers():
    from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a
    from flashinfer.fused_moe import reorder_rows_for_gated_act_gemm
    A, B = _pair()
    for e in (0, E - 1):
        w3w1 = torch.cat([A.w13_packed[e, I:], A.w13_packed[e, :I]])
        s3s1 = torch.cat([A.w13_scale[e, I:], A.w13_scale[e, :I]])
        assert torch.equal(B.w13_packed[e], shuffle_matrix_a(reorder_rows_for_gated_act_gemm(w3w1), 128))
        want = shuffle_matrix_sf_a(reorder_rows_for_gated_act_gemm(s3s1).contiguous(), 128, 16)
        assert torch.equal(B.w13_scale[e].reshape(-1), want.reshape(-1).view(torch.uint8))
        assert torch.equal(B.w2_packed[e], shuffle_matrix_a(A.w2_packed[e], 128))
        want = shuffle_matrix_sf_a(A.w2_scale[e].contiguous(), 128, 16)
        assert torch.equal(B.w2_scale[e].reshape(-1), want.reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("hash_layer", [False, True], ids=["topk", "hash"])
@pytest.mark.parametrize("T", [1, 16, 2048])
def test_parity_with_the_dequantized_reference(T, hash_layer):
    _, B = _pair()
    x, ids, wts = _inputs(T, hash_layer)
    with _env(TND_V4_MOE_KERNEL="trtllm"):
        got = B(x, ids, wts)
    assert got.dtype == torch.float32 and got.shape == (T, D)
    q = _rel(got, _ref_moe(x, ids, wts, LIMIT))
    f = _rel(got, _ref_moe(x, ids, wts, LIMIT, quant=False))
    assert q < 0.03, f"vs the MXFP8 reference rel-L2 {q:.4g}"
    assert f < 0.08, f"vs the full-precision reference rel-L2 {f:.4g}"


def test_the_v4_clamp_is_applied_and_its_sides_are_right():
    limit = 1.0
    _, B = _pair(limit)
    x, ids, wts = _inputs(64, hash_layer=False)
    with _env(TND_V4_MOE_KERNEL="trtllm"):
        got = B(x, ids, wts)
    right = _rel(got, _ref_moe(x, ids, wts, limit))
    swapped = _rel(got, _ref_moe(x, ids, wts, limit, swap_clamp=True))
    none = _rel(got, _ref_moe(x, ids, wts, limit, clamp=False))
    assert right < 0.03, f"V4 clamp rel-L2 {right:.4g}"
    assert swapped > 5 * right, f"gate/up order not pinned: swapped {swapped:.4g} vs {right:.4g}"
    assert none > 5 * right, f"clamp not applied: unclamped {none:.4g} vs {right:.4g}"


def test_the_ep_packet_drops_its_pad_rows():
    # `V4MoE._forward_ep` hands the stack one expert per row; pad rows carry
    # the slab capacity (49,152) as their id. They must contribute nothing.
    _, B = _pair()
    g = torch.Generator(device="cuda").manual_seed(5)
    n = 96
    x = torch.randn(n, D, device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.randint(0, E, (n, 1), device="cuda", generator=g).to(torch.int32)
    ids[::3] = 49152
    ids[1::7] = -1
    wts = torch.ones(n, 1, device="cuda")
    with _env(TND_V4_MOE_KERNEL="trtllm"):
        got = B(x, ids, wts)
    pad = ((ids < 0) | (ids >= E)).squeeze(1)
    assert torch.count_nonzero(got[pad]) == 0, "a pad row produced output"
    assert _rel(got, _ref_moe(x, ids, wts, LIMIT)) < 0.03


def test_capture_after_autotune_equals_eager_and_tactics_persist(tmp_path):
    from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
    from tnd.models import deepseek_v4_stacked_experts as se
    _, B = _pair()
    cache = str(tmp_path / "tactics.json")
    with _env(TND_V4_MOE_KERNEL="trtllm", TND_V4_MOE_TRTLLM_TUNE_CACHE=cache), \
            unittest.mock.patch.object(se, "_TRTLLM_TUNE_MAX", 64):
        rep = se.trtllm_autotune(B, [K, 1])
        assert rep["buckets"] == len(get_hybrid_num_tokens_buckets(64))
        assert rep["top_ks"] == [1, K] and rep["cache"] == cache and not rep["reused"]
        assert os.path.isfile(cache), "the tuned tactics were not written"

        x, ids, wts = _inputs(16, hash_layer=False)
        eager = B(x, ids, wts).clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            B(x, ids, wts)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = B(x, ids, wts)
        graph.replay()
        torch.cuda.synchronize()
        assert _rel(out, eager) < 1e-3, "graph replay differs from eager"

        again = se.trtllm_autotune(B, [K, 1])
        assert again["reused"], "the next start did not find the tactics file"

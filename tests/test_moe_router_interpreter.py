"""`tnd.kernels.moe_router_triton.router_topk` against the eager `DeepseekMoE._route` tail, on a CPU
under Triton's interpreter (``TRITON_INTERPRET=1``). Run it in the /kernel-preflight image:

    TRITON_INTERPRET=1 python3 -m pytest -q tests/test_moe_router_interpreter.py

Two checks per router variant (softmax with and without renormalisation, sigmoid + bias,
sqrtsoftplus + bias, a non-power-of-two expert count):

* untied fp32 logits: the kernel's expert set and weights equal the eager `_route` (called on
  CPU, so it takes its torch path), slot order aside;
* heavily tied bf16 logits: ids equal `router_topk_torch` exactly, slot for slot. That is the
  stated tie rule: lower expert id first.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover - no Triton wheel here
    HAVE_TRITON = False

pytestmark = pytest.mark.skipif(
    not (HAVE_TRITON and os.environ.get("TRITON_INTERPRET") == "1"),
    reason="needs Triton and TRITON_INTERPRET=1; run it in the /kernel-preflight image")

CASES = [  # (scoring_func, E, k, renormalise, scale, has_bias)
    ("softmax", 128, 8, True, 1.0, False),        # Qwen3-30B-A3B
    ("softmax", 64, 6, False, 1.0, False),        # V2-Lite
    ("sigmoid", 256, 8, True, 2.5, True),         # V3 / GLM-5.2
    ("sqrtsoftplus", 256, 6, True, 1.5, True),    # V4-Flash non-hash layer
    ("sigmoid", 72, 6, True, 1.0, True),          # E not a power of two
]


@pytest.mark.parametrize("scoring_func,E,k,renorm,scale,has_bias", CASES)
def test_router_topk_matches_eager_route(scoring_func, E, k, renorm, scale, has_bias):
    from tnd.kernels.moe_router_triton import router_topk, router_topk_torch
    from tnd.models.deepseek import DeepseekMoE

    g = torch.Generator().manual_seed(E * 31 + k)
    T, H = 19, 32
    x = torch.randn(T, H, generator=g)
    weight = torch.randn(E, H, generator=g)
    bias = torch.randn(E, generator=g) * 0.3 if has_bias else None

    # The eager tail, through the real `_route` on CPU. `_Gate` stands in for the nn.Linear.
    class _Gate:
        def __init__(self):
            self.weight = weight
            if bias is not None:
                self.e_score_correction_bias = bias

        def __call__(self, inp):
            return torch.nn.functional.linear(inp, weight)

    me = types.SimpleNamespace(
        scoring_func=scoring_func, gate=_Gate(), hash_routing=False, top_k=k,
        norm_topk_prob=renorm, routed_scaling_factor=scale)
    w_ref, i_ref = DeepseekMoE._route(me, x)

    logits = torch.nn.functional.linear(x, weight)
    w, i = router_topk(logits, k, scoring_func, bias, renorm, scale, x.dtype)
    assert i.dtype == torch.int32 and w.dtype == x.dtype

    # Same expert set per row; weights compared after aligning slots by expert id.
    ref_sorted, ref_ord = torch.sort(i_ref.to(torch.int64), dim=-1)
    got_sorted, got_ord = torch.sort(i.to(torch.int64), dim=-1)
    assert torch.equal(ref_sorted, got_sorted)
    torch.testing.assert_close(w.gather(-1, got_ord), w_ref.gather(-1, ref_ord),
                               rtol=1e-5, atol=1e-6)

    # Ties: bf16 logits on a coarse grid, so most rows hold equal scores. Exact ids.
    tied = (torch.randint(-3, 4, (T, E), generator=g).to(torch.float32) * 0.5).to(torch.bfloat16)
    w2, i2 = router_topk(tied, k, scoring_func, bias, renorm, scale, torch.bfloat16)
    w2r, i2r = router_topk_torch(tied, k, scoring_func, bias, renorm, scale, torch.bfloat16)
    assert torch.equal(i2, i2r)
    torch.testing.assert_close(w2, w2r)

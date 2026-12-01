"""V4 MoE glue (DEC-1 R3), GPU half. CPU half: `tests/test_v4_moe_glue.py`.

1. `route_prep` (one launch) equals its twin `fi_mask_sentinel(ids.to(int32),
   w.float(), E)` with 0 differing bits, for int64 and int32 ids, fp32 and bf16
   weights, the EP sentinels (-1, E, 49,152) and a non-contiguous input; with
   ``fill`` it equals `_forward_trtllm_local`'s chain.
2. `trtllm_routing` takes it on CUDA, and the trtllm MoE output is bit-equal to the
   torch chain's (topk ids and the EP packet).
3. The trtllm route returns bf16 when asked, and `V4MoE` (bf16 routed + bf16 shared,
   one add) is bit-equal to today's fp32 add cast back.
4. The shared expert's fp8 w1 | w3 joint: the separate modules are not called, the
   output stays within the split-joint yardstick of `test_v4_fp8_linear_gpu.py`
   (rel-L2 < 1e-2; a wider GEMM may round differently, so this one is not
   bit-exact), and a captured graph replays to the eager result bit for bit.

From #872 (the 2026-10-14 V4 chunk copy census):

5. Row 4 (the default since TND_V4_WO_DIRECT was retired): the `wo_a` bmm writing
   ``[rows, group, r]`` through a transposed view gives the same bits as bmm +
   transpose copy, at rows 1 .. 16,384 with V4-Flash's shapes; one timing line per
   row count.
6. Row 3 (`TND_V4_MOE_BF16_COMBINE`, now the switch of 3. above): the MoE output
   with the default bf16 combine against ``=0``'s fp32 chain, max abs and relative
   error printed per row count; with an explicit ``=1`` the `fi` kernel's output is
   bf16 and its bf16 add keeps the fp32 chain's bits.
7. Row 9: `param_f32` inside a CUDA-graph capture.

    PYTHONPATH=python python3 -m pytest -q -s tests/test_v4_moe_glue_gpu.py
"""
from __future__ import annotations

import os
import statistics
import sys
import types
import unittest.mock

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

torch = pytest.importorskip("torch")

from tnd.kernels.v4_decode_fused import HAVE_TRITON  # noqa: E402

CUDA = torch.cuda.is_available() and HAVE_TRITON
pytestmark = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")

D, I, E, K = 4096, 2048, 16, 6          # V4-Flash's expert shape, 16 experts
LIMIT = 10.0


def _have_trtllm() -> bool:
    try:
        from flashinfer import mxfp8_quantize  # noqa: F401
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe  # noqa: F401
        return CUDA and torch.cuda.get_device_capability(0)[0] == 10
    except Exception:
        return False


TRTLLM = pytest.mark.skipif(not _have_trtllm(), reason="needs an SM100 GPU and FlashInfer's trtllm MoE")


def _env(**kw):
    """The MoE env with only the given keys set (nothing leaks in from the host)."""
    keys = ("TND_V4_MOE_KERNEL", "TND_V4_W13_LAYOUT", "TND_V4_FUSED", "TND_V4_FUSED_PARTS")
    base = {k: v for k, v in os.environ.items() if k not in keys}
    base.update(kw)
    return unittest.mock.patch.dict(os.environ, base, clear=True)


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _routing(T, id_dtype, w_dtype, n_experts=E, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(0, n_experts, (T, K), device="cuda", generator=g).to(id_dtype)
    flat = ids.view(-1)
    flat[::5] = -1
    flat[1::7] = n_experts
    flat[2::11] = 49152                   # the EP dispatcher's pad id on V4-Flash
    w = torch.rand(T, K, device="cuda", generator=g).to(w_dtype)
    w.view(-1)[3] = -0.0                  # a live slot keeps its sign
    w.view(-1)[0] = float("nan")          # a dead slot's weight becomes +0.0
    return ids, w


# ---- 1. route_prep -------------------------------------------------------------

@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("T", [1, 16, 2048])
def test_route_prep_equals_its_twin(T, id_dtype, w_dtype):
    from tnd.kernels.v4_decode_fused import route_prep
    from tnd.models.deepseek_v4_stacked_experts import fi_mask_sentinel
    ids, w = _routing(T, id_dtype, w_dtype, seed=T)
    want_i, want_w = fi_mask_sentinel(ids.to(torch.int32), w.float(), E)
    for a, b in ((ids, w), (ids.t().contiguous().t(), w.t().contiguous().t())):
        got_i, got_w = route_prep(a, b, E)
        assert got_i.dtype == torch.int32 and got_w.dtype == torch.float32
        assert got_i.is_contiguous() and got_w.is_contiguous()
        assert torch.equal(got_i, want_i)
        assert torch.equal(_bits(got_w), _bits(want_w))


def test_route_prep_with_fill_equals_the_ep_local_chain():
    from tnd.kernels.v4_decode_fused import route_prep
    E_glob, other = 64, 17
    ids, w = _routing(96, torch.int32, torch.float32, n_experts=E_glob, seed=7)
    empty = (ids < 0) | (ids >= E_glob)
    want_i = torch.where(empty, torch.full_like(ids, other), ids)
    want_w = torch.where(empty, torch.zeros_like(w), w)
    got_i, got_w = route_prep(ids, w, E_glob, fill=other)
    assert torch.equal(got_i, want_i)
    assert torch.equal(_bits(got_w), _bits(want_w))


def test_route_prep_takes_no_rows():
    from tnd.kernels.v4_decode_fused import route_prep
    i, w = route_prep(torch.zeros(0, K, dtype=torch.int64, device="cuda"),
                      torch.zeros(0, K, device="cuda"), E)
    assert i.shape == (0, K) and w.shape == (0, K)


# ---- 2. trtllm_routing and the trtllm MoE ----------------------------------------

def test_trtllm_routing_takes_route_prep_on_cuda():
    from tnd.kernels import v4_decode_fused
    from tnd.models.deepseek_v4_stacked_experts import trtllm_routing
    ids, w = _routing(16, torch.int64, torch.float32)
    with _env(TND_V4_FUSED_PARTS="hc"):                    # the moe part off: the chain
        want = trtllm_routing(ids, w, E)
    with _env(), unittest.mock.patch.object(
            v4_decode_fused, "route_prep", wraps=v4_decode_fused.route_prep) as rp:
        got = trtllm_routing(ids, w, E)
    assert rp.call_count == 1
    assert torch.equal(got[0], want[0]) and torch.equal(_bits(got[1]), _bits(want[1]))


_STACK = {}


def _deterministic_or_skip(a, b):
    """Bit-equality across two routes needs the kernel to repeat itself bit for bit."""
    if not torch.equal(_bits(a), _bits(b)):
        pytest.skip("the trtllm MoE is not bitwise repeatable here; the routing it is fed is "
                    "pinned bit for bit by test_route_prep_equals_its_twin")


def _trtllm_stack():
    """V4StackedExperts in the trtllm layout with random MXFP4 bytes (built once)."""
    if "B" not in _STACK:
        from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
        g = torch.Generator(device="cuda").manual_seed(0)
        B = V4StackedExperts(E, D, I, swiglu_limit=LIMIT, layout="trtllm").cuda()
        for e in range(E):
            for which, rows, k in (("w1", I, D), ("w3", I, D), ("w2", D, I)):
                pk = torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device="cuda", generator=g)
                sc = torch.randint(118, 123, (rows, k // 32), dtype=torch.uint8, device="cuda", generator=g)
                B.assign(e, which, pk, sc)
        _STACK["B"] = B
    return _STACK["B"]


@TRTLLM
@pytest.mark.parametrize("case", ["topk", "ep_packet"])
def test_the_trtllm_moe_is_bit_equal_with_route_prep(case):
    B = _trtllm_stack()
    g = torch.Generator(device="cuda").manual_seed(3)
    if case == "topk":
        T = 16
        ids = torch.stack([torch.randperm(E, device="cuda", generator=g)[:K] for _ in range(T)])
        w = torch.rand(T, K, device="cuda", generator=g)
    else:                                                  # one expert per row, pad sentinels
        T = 96
        ids = torch.randint(0, E, (T, 1), device="cuda", generator=g).to(torch.int32)
        ids[::3] = 49152
        ids[1::7] = -1
        w = torch.ones(T, 1, device="cuda")
    x = torch.randn(T, D, device="cuda", generator=g).to(torch.bfloat16)
    with _env(TND_V4_MOE_KERNEL="trtllm", TND_V4_FUSED_PARTS="hc"):
        want = B._forward_trtllm(x, ids, w)
        _deterministic_or_skip(want, B._forward_trtllm(x, ids, w))
    with _env(TND_V4_MOE_KERNEL="trtllm"):
        got = B._forward_trtllm(x, ids, w)
        got16 = B(x, ids, w, out_dtype=torch.bfloat16)
    assert torch.equal(_bits(got), _bits(want))
    assert got16.dtype == torch.bfloat16 and torch.equal(_bits(got16.float()), _bits(want))


# ---- 3. bf16 routed output + bf16 shared expert: one add --------------------------

def test_a_cuda_bf16_add_is_the_fp32_add_rounded_to_bf16():
    g = torch.Generator(device="cuda").manual_seed(4)
    n = 1 << 20
    a = torch.randn(n, device="cuda", generator=g) * torch.exp2(
        torch.randint(-40, 40, (n,), device="cuda", generator=g).float())
    b = torch.randn(n, device="cuda", generator=g) * torch.exp2(
        torch.randint(-40, 40, (n,), device="cuda", generator=g).float())
    a, b = a.bfloat16(), b.bfloat16()
    assert torch.equal(_bits(a + b), _bits((a.float() + b.float()).bfloat16()))


@TRTLLM
def test_v4moe_on_the_trtllm_route_is_bit_equal_to_the_fp32_add():
    from tnd.models.deepseek_v4_moe import V4MoE
    torch.manual_seed(5)
    with _env(TND_V4_MOE_KERNEL="trtllm"):
        moe = V4MoE(layer_id=5, dim=D, moe_inter_dim=I, n_routed_experts=E, n_activated_experts=K,
                    vocab_size=32, swiglu_limit=LIMIT, dtype=torch.bfloat16, packed_experts=True,
                    stacked_experts=True, dense_fp8=False).cuda()
        moe.experts_stacked = _trtllm_stack()
        with torch.no_grad():
            moe.gate.weight.normal_(0, 0.02)
            moe.gate.bias.normal_(0, 0.1)
            for m in (moe.shared_experts.w1, moe.shared_experts.w2, moe.shared_experts.w3):
                m.weight.normal_(0, 0.02)
        x = torch.randn(16, D, device="cuda").to(torch.bfloat16)
        with torch.no_grad():
            weights, ids = moe.gate(x)
            routed = moe._routed_in_place(x, ids, weights)
            new = moe(x)
            # today's code: the routed sum in fp32, + shared, cast back
            with unittest.mock.patch.object(V4MoE, "_routed_in_place",
                                            lambda self, xf, i, w: self.experts_stacked(xf, i, w)):
                old = moe(x)
                _deterministic_or_skip(old, moe(x))
    assert routed.dtype == torch.bfloat16
    assert new.dtype == torch.bfloat16 and torch.equal(_bits(new), _bits(old))


# ---- 4. the shared expert's fp8 w1 | w3 joint -----------------------------------

def _rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-30)).item()


def _fp8_expert():
    from tnd.models.deepseek_v4_moe import V4Expert
    g = torch.Generator(device="cuda").manual_seed(6)
    e = V4Expert(D, I, swiglu_limit=LIMIT, dtype=torch.bfloat16, dense_fp8=True).cuda()
    for m in (e.w1, e.w2, e.w3):
        m.load_dense(torch.randn(m.out_features, m.in_features, device="cuda", generator=g) * 0.02)
    return e


@pytest.mark.parametrize("M", [1, 16, 2048])
def test_the_fp8_shared_expert_joint_matches_the_separate_modules(M):
    from tnd.kernels.v4_decode_fused import swiglu
    from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
    e = _fp8_expert()
    x = torch.randn(M, D, device="cuda").to(torch.bfloat16)
    joint = e._w13_weight                                  # joined by `.cuda()` (`V4Expert._apply`)
    assert isinstance(joint, Fp8BlockLinear) and joint.weight.data_ptr() == e.w1.weight.data_ptr()
    with _env(), torch.no_grad():
        want = e.w2(swiglu(e.w1(x), e.w3(x), LIMIT))      # today's fp8 route: 7 launches
        boom = unittest.mock.Mock(side_effect=AssertionError("w1 / w3 called separately"))
        with unittest.mock.patch.object(e.w1, "forward", boom), \
                unittest.mock.patch.object(e.w3, "forward", boom):
            got = e(x)                                     # joint: 5 launches
    exact = int((_bits(got) != _bits(want)).sum())
    print(f"M={M}: {exact} of {got.numel()} elements differ from the separate GEMMs")
    assert _rel(got, want) < 1e-2


def test_the_joined_shared_expert_replays_to_eager():
    e = _fp8_expert()
    x = torch.randn(16, D, device="cuda").to(torch.bfloat16)
    with _env(), torch.no_grad():
        eager = e(x).clone()                               # builds the joint's MX scales eagerly
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            e(x)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = e(x)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(_bits(out), _bits(eager))


ROWS = (1, 2048, 8192)
# V4-Flash: 64 heads x 512, 8 output groups x 1,024, hidden 4,096, expert width 2,048.
H, HD, G, R, DIM, INTER = 64, 512, 8, 1024, 4096, 2048


def _time_ms(fn, reps: int = 20, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def _errors(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    d = (got.float() - ref.float()).abs()
    rel = d / ref.float().abs().clamp_min(1e-30)
    return float(d.max()), float(rel.max())


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("TND_V4_MOE_BF16_COMBINE", "TND_V4_WO_DIRECT", "TND_V4_MOE_KERNEL",
              "TND_V4_MOE_FORCE_FI", "TND_V4_FUSED", "TND_EP_WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)


# ----------------------------------------------------------------------
# row 4: TND_V4_WO_DIRECT
# ----------------------------------------------------------------------
def _o_owner():
    torch.manual_seed(0)
    wo_a = torch.nn.Linear(H * HD // G, G * R, bias=False, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        wo_a.weight.normal_(0.0, 0.02)
    return types.SimpleNamespace(rope_head_dim=64, wo_a=wo_a, n_groups=G, o_lora_rank=R,
                                 n_heads=H, head_dim=HD, wo_b=lambda t: t)


# every prompt step's row count reaches this path (ragged steps: 1 .. 16,384 rows)
WO_ROWS = (1, 5, 64, 257, 1000, 2048, 3001, 8192, 16384)


@pytest.mark.parametrize("rows", WO_ROWS)
def test_wo_direct_is_bit_identical(rows, monkeypatch):
    from tnd.kernels import v4_decode_fused
    from tnd.models.deepseek_v4_attention import V4Attention
    # The de-rotation is the same kernel on both paths; only the projection differs.
    monkeypatch.setattr(v4_decode_fused, "heads_rope", lambda x, *a, **kw: x, raising=False)
    monkeypatch.setattr(v4_decode_fused, "heads_rope_tail_", lambda x, *a, **kw: x, raising=False)
    owner = _o_owner()
    o = torch.randn(1, rows, H, HD, device="cuda").to(torch.bfloat16)
    wo_a = owner.wo_a.weight.view(G, R, -1)

    def run():
        return V4Attention._o_path(owner, o, 1, rows, True, None, None, None, torch.bfloat16)

    def before():
        # the path before: bmm's own [G, rows, r] output, then the transpose copy
        og = o.reshape(rows, G, -1).transpose(0, 1)
        return torch.bmm(og, wo_a.transpose(1, 2)).transpose(0, 1).reshape(1, rows, -1)

    with torch.inference_mode():
        ref = before()
        t_ref = _time_ms(before)
        got = run()
        t_got = _time_ms(run)
    abs_err, rel_err = _errors(got, ref)
    same = torch.equal(_bits(got), _bits(ref))
    print(f"\n[row 4 wo direct] rows={rows}: bmm+copy {t_ref:.3f} ms, direct {t_got:.3f} ms, "
          f"max abs {abs_err:g}, max rel {rel_err:g}, bit-identical {same}")
    assert got.shape == (1, rows, G * R) and got.is_contiguous()
    assert same, "cuBLAS chose another algorithm for the strided output"


def test_wo_direct_captures_and_replays(monkeypatch):
    from tnd.kernels import v4_decode_fused
    from tnd.models.deepseek_v4_attention import V4Attention
    monkeypatch.setattr(v4_decode_fused, "heads_rope", lambda x, *a, **kw: x, raising=False)
    monkeypatch.setattr(v4_decode_fused, "heads_rope_tail_", lambda x, *a, **kw: x, raising=False)
    owner = _o_owner()
    rows = 2048
    o = torch.randn(1, rows, H, HD, device="cuda").to(torch.bfloat16)
    with torch.inference_mode():
        eager = V4Attention._o_path(owner, o, 1, rows, True, None, None, None, torch.bfloat16)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            V4Attention._o_path(owner, o, 1, rows, True, None, None, None, torch.bfloat16)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = V4Attention._o_path(owner, o, 1, rows, True, None, None, None, torch.bfloat16)
        g.replay()
        torch.cuda.synchronize()
    assert torch.equal(out, eager)


# ----------------------------------------------------------------------
# row 3: TND_V4_MOE_BF16_COMBINE (#872's name for DEC-1 R3's bf16 combine)
# ----------------------------------------------------------------------
class _StubTrtllm(torch.nn.Module):
    """The routed experts' output fixed to a bf16 tensor, as the trtllm kernel
    returns it; upcast to fp32 unless ``out_dtype`` asks for bf16 (`_forward_trtllm`)."""

    trtllm_layout = True

    def __init__(self, routed):
        super().__init__()
        self.n_experts = 8
        self.routed = routed

    def forward(self, x, ids, wts, out_dtype=torch.float32):
        out = self.routed[: x.shape[0]]
        return out if out_dtype == torch.bfloat16 else out.float()


def _moe_with_stub():
    from tnd.models.deepseek_v4_moe import V4MoE
    torch.manual_seed(0)
    m = V4MoE(layer_id=5, dim=DIM, moe_inter_dim=INTER, n_routed_experts=8,
              n_activated_experts=6, vocab_size=1000, num_hash_layers=3, route_scale=1.5,
              swiglu_limit=10.0, packed_experts=True, stacked_experts=True,
              dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        m.gate.weight.normal_(0.0, 0.02)
        for lin in (m.shared_experts.w1, m.shared_experts.w2, m.shared_experts.w3):
            lin.weight.normal_(0.0, 0.02)
    torch.manual_seed(1)
    m.experts_stacked = _StubTrtllm(
        (torch.randn(max(ROWS), DIM, device="cuda") * 0.5).to(torch.bfloat16))
    return m


@pytest.mark.parametrize("rows", ROWS)
def test_bf16_combine_against_the_fp32_chain(rows, monkeypatch):
    m = _moe_with_stub()
    torch.manual_seed(2)
    x = torch.randn(rows, DIM, device="cuda").to(torch.bfloat16)
    with torch.inference_mode():
        monkeypatch.setenv("TND_V4_MOE_BF16_COMBINE", "0")
        ref = m(x)
        monkeypatch.delenv("TND_V4_MOE_BF16_COMBINE")       # the default: bf16 combine
        got = m(x)
        routed = m.experts_stacked.routed[:rows]
        shared = m.shared_experts(x)
        t_fp32 = _time_ms(lambda: (routed.float() + shared).type_as(x))
        t_bf16 = _time_ms(lambda: routed + shared)
    abs_err, rel_err = _errors(got, ref)
    same = torch.equal(got, ref)
    print(f"\n[row 3 bf16 combine] rows={rows}: fp32 chain {t_fp32:.3f} ms, bf16 add "
          f"{t_bf16:.3f} ms, max abs {abs_err:g}, max rel {rel_err:g}, bit-identical {same}")
    assert got.dtype == torch.bfloat16
    assert same, "the bf16 add rounds differently from fp32 add + type_as"


def _have_fi() -> bool:
    try:
        from flashinfer.fused_moe import cute_dsl_fused_moe_mxfp8_mxfp4  # noqa: F401
        from flashinfer import mxfp8_quantize  # noqa: F401
        return torch.cuda.get_device_capability(0)[0] >= 10
    except Exception:
        return False


@pytest.mark.skipif(not _have_fi(), reason="needs FlashInfer's CuTe DSL fused MoE on sm_100+")
def test_fi_output_is_bf16_and_the_combine_keeps_its_bits(monkeypatch):
    """#872's opt-in (`TND_V4_MOE_BF16_COMBINE=1` on the fi route): the kernel's
    output is bf16, and the bf16 add equals the fp32 chain."""
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "fi")
    monkeypatch.setenv("TND_V4_MOE_FORCE_FI", "1")
    n_exp, d, inter, top_k, T = 8, 256, 256, 2, 64
    torch.manual_seed(0)
    B = V4StackedExperts(n_exp, d, inter, swiglu_limit=LIMIT, layout="interleave64").cuda()
    for e in range(n_exp):
        for which, rows, k in (("w1", inter, d), ("w3", inter, d), ("w2", d, inter)):
            B.assign(e, which, torch.randint(0, 256, (rows, k // 2), dtype=torch.uint8, device="cuda"),
                     torch.randint(122, 130, (rows, k // 32), dtype=torch.uint8, device="cuda"))
    torch.manual_seed(3)
    x = (torch.randn(T, d, device="cuda") * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(n_exp, device="cuda")[:top_k] for _ in range(T)]).to(torch.int32)
    wts = torch.rand(T, top_k, device="cuda")
    with torch.inference_mode():
        raw = B(x, ids, wts, out_dtype=torch.bfloat16)
        shared = (torch.randn_like(raw.float()) * 0.5).to(torch.bfloat16)
        fp32_chain = (raw.float() + shared).type_as(x)
        new = raw + shared
    print(f"\n[row 3 fi] kernel output dtype {raw.dtype}")
    assert raw.dtype == torch.bfloat16
    assert torch.equal(new, fp32_chain)


# ----------------------------------------------------------------------
# row 9: param_f32 and CUDA graphs
# ----------------------------------------------------------------------
def test_param_f32_inside_a_capture():
    from tnd.kernels.v4_compress_prefill import param_f32
    p = torch.nn.Parameter(torch.randn(64, device="cuda").to(torch.bfloat16))
    eager = param_f32(p)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inner = param_f32(p)
    assert inner is eager, "a capture after an eager call must read the cached copy"
    q = torch.nn.Parameter(torch.randn(64, device="cuda").to(torch.bfloat16))
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        f = param_f32(q)
    assert getattr(q, "_tnd_f32", None) is None, "a copy was cached from inside a capture"
    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(f, q.detach().float())

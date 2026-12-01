"""V4 MoE glue, CPU half. The GPU half is `tests/test_v4_moe_glue_gpu.py`.

DEC-1 R3:
  * the shared expert's fp8 w1 and w3 are joined at load (`V4Expert._apply`, run by
    the loader's `to_empty`), before any graph can capture them, and again after
    any move that gives w1 new storage;
  * on the trtllm layout the routed output stays bf16 and meets the bf16 shared
    expert in one add, bit-identical to the fp32 add cast back.
    ``TND_V4_MOE_BF16_COMBINE=0`` (#872's name for that combine) restores the fp32 add;
  * `route_prep` refuses the CPU (its twin is `fi_mask_sentinel`).

From #872 (the 2026-10-14 V4 chunk copy census):
  * Row 9: `attn_sink` and `ape` reach their kernels as fp32 copies built once
    (`param_f32`), rebuilt when the parameter changes.
  * Row 4: the `wo_a` bmm writes `[rows, group, r]` directly, so `wo_b` reads it
    without a transpose copy (the default; TND_V4_WO_DIRECT is retired).
"""
from __future__ import annotations

import inspect
import os
import sys
import types

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

torch = pytest.importorskip("torch")

from tnd.kernels import v4_flashmla_prefill as fmla  # noqa: E402
from tnd.kernels.v4_compress_prefill import param_f32  # noqa: E402
from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402
from tnd.models.deepseek_v4_moe import V4Expert, V4MoE, moe_bf16_combine_on  # noqa: E402
from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts, trtllm_routing  # noqa: E402

DIM, INTER = 256, 256          # whole 128-row fp8 blocks, so w1 | w3 can join


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("TND_V4_MOE_BF16_COMBINE", "TND_V4_WO_DIRECT", "TND_V4_MOE_FI_WRAPPER",
              "TND_V4_MOE_KERNEL", "TND_EP_WORLD_SIZE"):
        monkeypatch.delenv(k, raising=False)


def _fp8_expert(seed=0):
    torch.manual_seed(seed)
    e = V4Expert(DIM, INTER, swiglu_limit=10.0, dtype=torch.bfloat16, dense_fp8=True)
    for m in (e.w1, e.w2, e.w3):
        m.load_dense(torch.randn(m.out_features, m.in_features) * 0.05)
    return e


def test_fp8_w1_w3_are_joined_at_to_empty_and_alias_the_modules():
    # the loader's order: build on meta, `to_empty`, then copy the checkpoint in
    with torch.device("meta"):
        e = V4Expert(DIM, INTER, swiglu_limit=10.0, dtype=torch.bfloat16, dense_fp8=True)
    e.to_empty(device="cpu")
    joint = e._w13_weight
    assert isinstance(joint, Fp8BlockLinear) and joint.out_features == 2 * INTER
    # row slices of the joint, not copies
    assert e.w1.weight.data_ptr() == joint.weight.data_ptr()
    assert e.w3.weight.data_ptr() == joint.weight.data_ptr() + INTER * DIM
    assert e.w1.scale.data_ptr() == joint.scale.data_ptr()
    assert e.w3.scale.data_ptr() == joint.scale.data_ptr() + (INTER // 128) * (DIM // 128)
    sd = {k: v.clone() for k, v in _fp8_expert().state_dict().items()}
    assert set(e.state_dict()) == set(sd), "the join must not change the state dict"
    e.load_state_dict(sd)
    assert e._w13() is joint, "a load writes through the slices: no new join"
    assert torch.equal(joint.weight, torch.cat([sd["w1.weight"], sd["w3.weight"]]))
    assert torch.equal(joint.scale, torch.cat([sd["w1.scale"], sd["w3.scale"]]))


def test_the_join_leaves_the_cpu_forward_unchanged():
    e = _fp8_expert(seed=1)
    x = torch.randn(5, DIM).to(torch.bfloat16)
    before = e(x)
    assert not hasattr(e, "_w13_weight")
    e.to("cpu")                                # any move joins
    assert e._w13_weight is not None
    assert torch.equal(e(x), before)


def test_a_move_rejoins_and_a_stale_joint_is_rebuilt():
    e = _fp8_expert(seed=2)
    e.to("cpu")
    stale = e._w13_weight
    e._apply(lambda t: t.clone())              # what `.to(device)` does: new storage per buffer
    assert e._w13_weight is not stale
    assert e._w13_weight.weight.data_ptr() == e.w1.weight.data_ptr()
    e.w1.weight = e.w1.weight.clone()          # storage moved behind the module's back
    fresh = e._w13()
    assert fresh.weight.data_ptr() == e.w1.weight.data_ptr()
    assert e._w13() is fresh, "an aliased joint is reused"


def test_bf16_modules_still_join_lazily():
    e = V4Expert(DIM, INTER, dtype=torch.bfloat16, dense_fp8=False)
    e.to("cpu")
    assert not hasattr(e, "_w13_weight")
    w = e._w13()
    assert isinstance(w, torch.Tensor) and w.data_ptr() == e.w1.weight.data_ptr()


def test_a_bf16_add_is_the_fp32_add_rounded_to_bf16():
    g = torch.Generator().manual_seed(3)
    a = (torch.randn(4096, generator=g) * torch.exp2(torch.randint(-30, 30, (4096,), generator=g)))
    b = (torch.randn(4096, generator=g) * torch.exp2(torch.randint(-30, 30, (4096,), generator=g)))
    a, b = a.bfloat16(), b.bfloat16()
    assert torch.equal((a + b).view(torch.int16), (a.float() + b.float()).bfloat16().view(torch.int16))


class _Routed(torch.nn.Module):
    """A stacked-expert stand-in: the kernel's bf16 output, returned as the trtllm
    route returns it (bf16 when asked, else fp32)."""

    def __init__(self, trtllm: bool):
        super().__init__()
        self.trtllm_layout = trtllm
        self.kw = None

    def forward(self, x, ids, w, **kw):
        self.kw = kw
        out = (x.float() * 1.37 + ids[:, :1].float()).to(torch.bfloat16)
        return out if kw.get("out_dtype") == torch.bfloat16 else out.float()


def _bf16_moe():
    torch.manual_seed(4)
    moe = V4MoE(layer_id=5, dim=DIM, moe_inter_dim=INTER, n_routed_experts=8,
                n_activated_experts=2, vocab_size=32, dtype=torch.bfloat16,
                packed_experts=True, stacked_experts=True, dense_fp8=False)
    with torch.no_grad():
        moe.gate.weight.normal_()
    return moe


def test_the_trtllm_route_adds_in_bf16_with_the_same_bits():
    moe = _bf16_moe()
    x = torch.randn(7, DIM).to(torch.bfloat16)
    outs = {}
    for trtllm in (False, True):
        moe.experts_stacked = _Routed(trtllm)
        outs[trtllm] = moe(x)
        assert moe.experts_stacked.kw == ({"out_dtype": torch.bfloat16} if trtllm else {})
    assert torch.equal(outs[True].view(torch.int16), outs[False].view(torch.int16))


# #872's TND_V4_MOE_BF16_COMBINE now names this route: default on, "0" restores
# the fp32 add; an explicit "1" also covers `fi` (#872's opt-in).
def test_bf16_combine_switch_parsing(monkeypatch):
    assert moe_bf16_combine_on() is True
    monkeypatch.setenv("TND_V4_MOE_BF16_COMBINE", "0")
    assert moe_bf16_combine_on() is False
    monkeypatch.setenv("TND_V4_MOE_BF16_COMBINE", "1")
    assert moe_bf16_combine_on() is True
    monkeypatch.setenv("TND_V4_MOE_BF16_COMBINE", "yes")
    with pytest.raises(ValueError, match="TND_V4_MOE_BF16_COMBINE"):
        moe_bf16_combine_on()


def test_bf16_combine_off_restores_the_fp32_add_with_the_same_bits(monkeypatch):
    moe = _bf16_moe()
    moe.experts_stacked = _Routed(True)
    x = torch.randn(7, DIM).to(torch.bfloat16)
    on = moe(x)
    assert moe.experts_stacked.kw == {"out_dtype": torch.bfloat16}
    monkeypatch.setenv("TND_V4_MOE_BF16_COMBINE", "0")
    off = moe(x)
    assert moe.experts_stacked.kw == {}
    assert off.dtype == torch.bfloat16
    assert torch.equal(on.view(torch.int16), off.view(torch.int16))


def test_an_explicit_1_gives_the_fi_route_bf16_too(monkeypatch):
    # #872's opt-in: unset, a non-trtllm stack keeps fp32; an explicit "1" asks it
    # for bf16, and `V4StackedExperts.forward` hands that to `_forward_fi`
    moe = _bf16_moe()
    moe.experts_stacked = _Routed(False)
    x = torch.randn(7, DIM).to(torch.bfloat16)
    off = moe(x)
    assert moe.experts_stacked.kw == {}
    monkeypatch.setenv("TND_V4_MOE_BF16_COMBINE", "1")
    on = moe(x)
    assert moe.experts_stacked.kw == {"out_dtype": torch.bfloat16}
    assert torch.equal(on.view(torch.int16), off.view(torch.int16))
    import tnd.models.deepseek_v4_stacked_experts as se_mod
    se = V4StackedExperts(8, DIM, INTER, swiglu_limit=10.0, layout="interleave64")
    seen = []
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "tiled")
    monkeypatch.setattr(se_mod, "_moe_gemm", lambda *a, **k: "fi")
    monkeypatch.setattr(se, "_forward_fi", lambda *a: seen.append(a[3:]))
    se(x[:3], torch.randint(0, 8, (3, 2)), torch.rand(3, 2), out_dtype=torch.bfloat16)
    assert seen == [(torch.bfloat16,)]


def test_bf16_combine_keeps_an_fp32_input_in_fp32():
    # x fp32: the routed output comes back fp32 and nothing rounds to bf16
    moe = _bf16_moe().float()
    moe.experts_stacked = _Routed(True)
    moe(torch.randn(3, DIM))
    assert moe.experts_stacked.kw == {"out_dtype": torch.float32}


def test_bf16_combine_never_on_the_mx4_route(monkeypatch):
    monkeypatch.setenv("TND_V4_MOE_KERNEL", "mx4")
    se = V4StackedExperts(8, DIM, INTER, swiglu_limit=10.0, layout="halves")
    x = torch.randn(3, DIM).to(torch.bfloat16)
    out = se(x, torch.randint(0, 8, (3, 2)), torch.rand(3, 2), out_dtype=torch.bfloat16)
    assert out.dtype == torch.float32


def test_trtllm_routing_folds_the_dispatcher_sentinel_on_the_cpu():
    sent = torch.tensor([[49152, 2]], dtype=torch.int32)
    out_ids, out_w = trtllm_routing(sent, torch.tensor([[1.0, 0.5]]), 8)
    assert out_ids.tolist() == [[0, 2]] and out_w.tolist() == [[0.0, 0.5]]


def test_route_prep_refuses_the_cpu():
    from tnd.kernels.v4_decode_fused import route_prep
    with pytest.raises(ValueError, match="CUDA kernel"):
        route_prep(torch.zeros(2, 3, dtype=torch.int64), torch.ones(2, 3), 8)


# ----------------------------------------------------------------------
# row 9: fp32 parameter copies built once
# ----------------------------------------------------------------------
class TestParamF32:
    def test_a_bf16_parameter_is_converted_once_a_temporary_every_call(self):
        p = torch.nn.Parameter(torch.randn(64).to(torch.bfloat16))
        a = param_f32(p)
        assert a.dtype == torch.float32 and torch.equal(a, p.detach().float())
        assert param_f32(p) is a, "converted again on the second call"
        f = torch.nn.Parameter(torch.randn(8))
        assert param_f32(f) is f
        t = torch.randn(8).to(torch.bfloat16)
        assert param_f32(t) is not param_f32(t)
        assert not hasattr(t, "_tnd_f32")

    def test_rebuilt_after_an_in_place_reload(self):
        p = torch.nn.Parameter(torch.zeros(8).to(torch.bfloat16))
        a = param_f32(p)
        assert param_f32(p) is a
        with torch.no_grad():
            p.copy_(torch.arange(8.0))
        assert torch.equal(param_f32(p), torch.arange(8.0))

    def test_rebuilt_after_load_state_dict(self):
        m = torch.nn.Module()
        m.ape = torch.nn.Parameter(torch.zeros(4, 16).to(torch.bfloat16))
        a = param_f32(m.ape)
        assert param_f32(m.ape) is a
        m.load_state_dict({"ape": torch.full((4, 16), 1.5)})
        assert torch.equal(param_f32(m.ape), torch.full((4, 16), 1.5))

    def test_rebuilt_after_the_storage_is_swapped(self):
        p = torch.nn.Parameter(torch.zeros(8).to(torch.bfloat16))
        a = param_f32(p)
        assert param_f32(p) is a
        p.data = torch.full((8,), 2.0).to(torch.bfloat16)
        assert torch.equal(param_f32(p), torch.full((8,), 2.0))

    def test_a_capture_reads_the_copy_but_never_builds_one(self, monkeypatch):
        p = torch.nn.Parameter(torch.randn(8).to(torch.bfloat16))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        first = param_f32(p)
        assert torch.equal(first, p.detach().float())
        assert getattr(p, "_tnd_f32", None) is None, "a copy was cached inside a capture"
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        eager = param_f32(p)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert param_f32(p) is eager

    def test_sparse_prefill_reads_the_cached_sink(self, monkeypatch):
        seen = []
        ns = types.SimpleNamespace(
            flashmla_sparse_prefill=lambda q, kv, idx, length, sink, scale, o: seen.append(sink))
        monkeypatch.setattr(torch.ops, "tnd_paged", ns, raising=False)
        sink = torch.nn.Parameter(torch.randn(64).to(torch.bfloat16))
        q = torch.zeros(2, 64, 8, dtype=torch.bfloat16)
        kv = torch.zeros(4, 8, dtype=torch.bfloat16)
        idx = torch.zeros(2, 1, 128, dtype=torch.int32)
        length = torch.ones(2, dtype=torch.int32)
        fmla.sparse_prefill(q, kv, idx, length, sink, 0.1)
        fmla.sparse_prefill(q, kv, idx, length, sink, 0.1)
        assert seen[0] is seen[1], "the sink was converted on every call"
        assert seen[0].dtype == torch.float32 and torch.equal(seen[0], sink.detach().float())

    def test_the_feeds_read_ape_through_the_cache(self):
        from tnd.kernels import v4_compress_prefill as cp
        for fn in (cp.compressor_feed, cp.compressor_prefill):
            assert "ape = param_f32(ape)" in inspect.getsource(fn), fn.__name__


# ----------------------------------------------------------------------
# row 4: TND_V4_WO_DIRECT
# ----------------------------------------------------------------------
G, H, HD, R = 2, 4, 8, 3


def _o_owner(record):
    torch.manual_seed(3)
    wo_a = torch.nn.Linear(H * HD // G, G * R, bias=False)
    with torch.no_grad():                       # small integers: every sum is exact in fp32
        wo_a.weight.copy_(torch.randint(-3, 4, wo_a.weight.shape).float())
    return types.SimpleNamespace(rope_head_dim=4, wo_a=wo_a, n_groups=G, o_lora_rank=R,
                                 n_heads=H, head_dim=HD,
                                 wo_b=lambda t: record.append(t) or t)


def _o_path(owner, b, s, monkeypatch, grad=False):
    """`V4Attention._o_path` on the fused road with `heads_rope` as the identity:
    only the projection is under test."""
    from tnd.kernels import v4_decode_fused
    from tnd.models.deepseek_v4_attention import V4Attention
    monkeypatch.setattr(v4_decode_fused, "heads_rope", lambda x, *a, **kw: x, raising=False)
    monkeypatch.setattr(v4_decode_fused, "heads_rope_tail_", lambda x, *a, **kw: x, raising=False)
    torch.manual_seed(4)
    o = torch.randint(-3, 4, (b, s, H, HD)).float()
    with torch.set_grad_enabled(grad):
        return V4Attention._o_path(owner, o, b, s, True, None, None, None, torch.float32)


def _spy_bmm(monkeypatch):
    outs = []
    real = torch.bmm
    monkeypatch.setattr(torch, "bmm", lambda *a, **kw: outs.append(kw.get("out")) or real(*a, **kw))
    return outs


class TestWoDirect:
    def test_no_grad_writes_in_place(self, monkeypatch):
        # the retired TND_V4_WO_DIRECT switch changes nothing
        outs = _spy_bmm(monkeypatch)
        _o_path(_o_owner([]), 2, 5, monkeypatch)
        monkeypatch.setenv("TND_V4_WO_DIRECT", "0")
        _o_path(_o_owner([]), 2, 5, monkeypatch)
        assert outs[0] is not None and outs[1] is not None

    def test_direct_writes_wo_b_input_in_place_with_the_same_values(self, monkeypatch):
        ref = _o_path(_o_owner([]), 2, 5, monkeypatch, grad=True).detach()   # bmm + copy
        rec = []
        outs = _spy_bmm(monkeypatch)
        got = _o_path(_o_owner(rec), 2, 5, monkeypatch)
        assert len(outs) == 1 and outs[0] is not None, "bmm did not write in place"
        assert outs[0].shape == (G, 10, R)
        assert rec[0].data_ptr() == outs[0].data_ptr(), "wo_b reads a copy, not the bmm output"
        assert rec[0].shape == (2, 5, G * R) and rec[0].is_contiguous()
        assert torch.equal(got, ref)

    def test_grad_mode_keeps_the_copy(self, monkeypatch):
        # bmm's out= form has no autograd; serving runs under inference_mode.
        outs = _spy_bmm(monkeypatch)
        _o_path(_o_owner([]), 1, 3, monkeypatch, grad=True)
        _o_path(_o_owner([]), 1, 3, monkeypatch, grad=False)
        assert outs[0] is None and outs[1] is not None

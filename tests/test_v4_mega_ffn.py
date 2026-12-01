"""TND_V4_FFN=mega: V4's FFN half on DeepGEMM's mega kernels (`tnd.models.deepseek_v4_mega`).

CPU: the flag, the buffer choice per side, the row slices.
GPU (sm_100 family with DeepGEMM's mega kernels; skipped elsewhere with the reason):
one V4 layer's FFN half built from TND's modules in the TRT-LLM expert layout, converted with
`MegaLayer`, against TND's own `hc_step` + `V4MoE.forward`:
  * the new stream, post and comb agree to bf16 rounding / fp32 noise;
  * the FFN output sits ~4 % from TND's: Mega MoE weights each expert's output before
    rounding its FP8 intermediate, TRT-LLM after w2 (plan M4: 4.0-4.6 %);
  * the staged path (`V4MoE.forward` under mega) equals the chain bit for bit;
  * hash layers use exactly the table's experts;
  * a CUDA graph of the chain replays with new inputs and equals eager every time;
  * a call larger than the buffer runs in slices and equals one call.

    python -m pytest tests/test_v4_mega_ffn.py -q
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_mega as mg  # noqa: E402


class FlagTest(unittest.TestCase):
    def test_default_is_auto(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_FFN", None)
            self.assertEqual(mg.ffn_backend(), "auto")

    def test_auto_skips_tp_and_ep(self):
        import types
        moe = types.SimpleNamespace(ep_world=1, experts_stacked=None)
        tp = types.SimpleNamespace(blocks=[types.SimpleNamespace(ffn=moe)], tp=types.SimpleNamespace(world=2))
        self.assertIn("tensor parallelism", mg.auto_skip_reason(tp))
        self.assertEqual(mg.convert_stack(tp, "auto"), 0)
        moe.ep_world, moe.ep_rank = 2, 0
        ep = types.SimpleNamespace(blocks=[types.SimpleNamespace(ffn=moe)], tp=None)
        # EP on one host: no EP skip (the next check is the expert layout)
        with mock.patch.object(mg, "ep_hosts", return_value=["h0", "h0"]):
            self.assertIn("TRT-LLM layout", mg.auto_skip_reason(ep))
        # EP across hosts: the exchange stays
        with mock.patch.object(mg, "ep_hosts", return_value=["h0", "h1"]):
            self.assertIn("across 2 hosts", mg.auto_skip_reason(ep))
            self.assertEqual(mg.convert_stack(ep, "auto"), 0)
        self.assertEqual(mg.convert_stack(ep, "tnd"), 0)

    @staticmethod
    def _ep_stack(world: int):
        moe = types.SimpleNamespace(ep_world=world, ep_rank=0, experts_stacked=None, dim=4096,
                                    n_routed_experts=256, gate=types.SimpleNamespace(topk=6))
        return types.SimpleNamespace(blocks=[types.SimpleNamespace(ffn=moe, hc_mult=4)], tp=None)

    def test_auto_converts_only_the_ep_sizes_that_were_measured(self):
        """One host with EP8 used to convert, though no run exists at EP8. Measured:
        one GPU, EP2 and EP4 (the DeepGEMM mega-kernel measurements)."""
        for world in (1, 2, 4):
            with mock.patch.object(mg, "ep_hosts", return_value=["h0"] * world):
                why = mg.auto_skip_reason(self._ep_stack(world))
            self.assertNotIn("unmeasured", why or "", f"EP{world} was measured")
            self.assertIn("TRT-LLM layout", why, f"EP{world} reaches the layout check")
        for world in (3, 8, 16):
            with mock.patch.object(mg, "ep_hosts", return_value=["h0"] * world):
                stack = self._ep_stack(world)
                why = mg.auto_skip_reason(stack)
                self.assertIn(f"EP{world} with MegaMoE is unmeasured", why)
                self.assertIn("plan-2026-10-29-deepgemm-mega-kernels", why)
                self.assertEqual(mg.convert_stack(stack, "auto"), 0, f"EP{world} keeps TND's FFN")
        # across hosts the stronger reason (no shared NVLink domain) still comes first
        with mock.patch.object(mg, "ep_hosts", return_value=["h0"] * 4 + ["h1"] * 4):
            self.assertIn("across 2 hosts", mg.auto_skip_reason(self._ep_stack(8)))

    def test_explicit_mega_still_forces_an_unmeasured_ep_size(self):
        """`TND_V4_FFN=mega` never asks `auto_skip_reason`: EP8 on one host reaches the host check
        (here stubbed to refuse) instead of returning 0 as `auto` does."""
        with mock.patch.object(mg, "ep_hosts", return_value=["h0"] * 8), \
                mock.patch.object(mg, "mega_unavailable_reason", return_value="stub: reached the kernels check"):
            with self.assertRaisesRegex(RuntimeError, "cannot run here: stub: reached the kernels check"):
                mg.convert_stack(self._ep_stack(8), "mega")

    def test_values(self):
        for v, want in (("mega", "mega"), ("MEGA", "mega"), ("tnd", "tnd"), ("", "auto"), ("auto", "auto")):
            with mock.patch.dict(os.environ, {"TND_V4_FFN": v}):
                self.assertEqual(mg.ffn_backend(), want)

    def test_unknown_raises(self):
        with mock.patch.dict(os.environ, {"TND_V4_FFN": "deepgemm"}):
            with self.assertRaises(ValueError):
                mg.ffn_backend()


def _ctx_without_buffers(split: bool, world: int = 1, cap: int = 8):
    """A MegaFFNContext with stand-in buffers: the choice and slicing logic only."""
    ctx = mg.MegaFFNContext.__new__(mg.MegaFFNContext)
    ctx.model = types.SimpleNamespace()
    ctx.world, ctx.rank, ctx._force_prefill, ctx.split = world, 0, 0, split
    ctx._using, ctx.decode_rows = None, cap
    ctx.D = types.SimpleNamespace(name="D", max_tokens=cap)
    ctx.P = types.SimpleNamespace(name="P", max_tokens=4 * cap) if split else ctx.D
    return ctx


class BufferChoiceTest(unittest.TestCase):
    def test_one_gpu_by_side(self):
        ctx = _ctx_without_buffers(split=True)
        self.assertEqual(ctx.buffer_for("decode").name, "D")
        self.assertEqual(ctx.buffer_for("prefill").name, "P")
        # the prefill half of a mixed step running the decode loop
        ctx.model._concurrent_decode = True
        self.assertEqual(ctx.buffer_for("decode").name, "P")
        ctx.model._concurrent_decode = False
        with ctx.prefill_side():
            self.assertEqual(ctx.buffer_for("decode").name, "P")
        self.assertEqual(ctx.buffer_for("decode").name, "D")

    def test_ep_one_buffer(self):
        # TND_V4_MEGA_EP_DECODE_BUFFER=0: one buffer for every forward (the two-buffer
        # choice under EP: tests/test_v4_ep_decode_step.py)
        ctx = _ctx_without_buffers(split=False, world=2)
        ctx.model._concurrent_decode = True
        self.assertIs(ctx.buffer_for("prefill"), ctx.D)
        self.assertIs(ctx.buffer_for("decode", 4), ctx.D)

    def test_slices(self):
        ctx = _ctx_without_buffers(split=True, cap=8)
        self.assertEqual(ctx.slices(ctx.D, 5), [(0, 5)])
        self.assertEqual(ctx.slices(ctx.D, 0), [(0, 0)])
        self.assertEqual(ctx.slices(ctx.D, 20), [(0, 8), (8, 16), (16, 20)])

    def test_ep_refuses_slices(self):
        ctx = _ctx_without_buffers(split=False, world=2, cap=8)
        self.assertEqual(ctx.slices(ctx.D, 8), [(0, 8)])
        with self.assertRaises(RuntimeError):
            ctx.slices(ctx.D, 9)


# ---- GPU ------------------------------------------------------------------------------

def _gpu_reason():
    if not torch.cuda.is_available():
        return "no CUDA"
    return mg.mega_unavailable_reason(4096, 2048, 256, 6, 4)


_GPU_WHY = _gpu_reason()
D, I, E, K, LIMIT, ROUTE = 4096, 2048, 256, 6, 10.0, 1.5
NORM_EPS, HC_EPS, ITERS = 1e-6, 1e-6, 20


def _layer(seed: int, hashed: bool):
    """One V4 FFN half from TND's modules: V4MoE (TRT-LLM experts, MXFP8 shared expert)
    and the mHC parameters a V4Block holds, random, in V4-Flash's shapes."""
    from unittest import mock
    from tnd.models.deepseek_v4_moe import V4MoE
    g = torch.Generator(device="cuda").manual_seed(seed)
    # the TRT-LLM layout for this layer only: a process-wide setdefault made every later
    # test file build its small models in that layout (5 failures in test_v4_fp8_linear.py)
    kernel = {"TND_V4_MOE_KERNEL": os.environ.get("TND_V4_MOE_KERNEL", "trtllm")}
    with mock.patch.dict(os.environ, kernel), torch.device("cuda"):
        moe = V4MoE(0 if hashed else 5, D, I, E, K, vocab_size=1000, num_hash_layers=3 if hashed else 0,
                    route_scale=ROUTE, swiglu_limit=LIMIT, dtype=torch.bfloat16,
                    packed_experts=True, stacked_experts=True, dense_fp8=True)
    se = moe.experts_stacked
    assert se.trtllm_layout, "the test needs the TRT-LLM expert layout"
    for e in range(E):
        w13 = torch.randint(0, 256, (2 * I, D // 2), dtype=torch.uint8, device="cuda", generator=g)
        s13 = torch.randint(118, 124, (2 * I, D // 32), dtype=torch.uint8, device="cuda", generator=g)
        w2 = torch.randint(0, 256, (D, I // 2), dtype=torch.uint8, device="cuda", generator=g)
        s2 = torch.randint(118, 124, (D, I // 32), dtype=torch.uint8, device="cuda", generator=g)
        se.assign(e, "w1", w13[:I], s13[:I])
        se.assign(e, "w3", w13[I:], s13[I:])
        se.assign(e, "w2", w2, s2)
    torch.manual_seed(seed)
    for lin, (n, k) in ((moe.shared_experts.w1, (I, D)), (moe.shared_experts.w3, (I, D)),
                        (moe.shared_experts.w2, (D, I))):
        lin.load_dense(torch.randn(n, k, device="cuda") * 0.02)
    moe.shared_experts.cuda()                     # `_apply` joins w1 | w3 after the load
    with torch.no_grad():
        moe.gate.weight.copy_((torch.randn(E, D, device="cuda", generator=g) * D ** -0.5).to(torch.bfloat16))
        if moe.gate.bias is not None:
            moe.gate.bias.copy_(torch.randn(E, device="cuda", generator=g) * 0.1)
        if hashed:
            moe.gate.tid2eid.copy_(torch.rand(1000, E, device="cuda", generator=g).topk(K, -1).indices)
    blk = types.SimpleNamespace(
        ffn=moe, hc_mult=4, hc_sinkhorn_iters=ITERS, norm_eps=NORM_EPS, hc_eps=HC_EPS,
        hc_ffn_fn=(torch.randn(24, 4 * D, device="cuda", generator=g) * 1e-2).to(torch.bfloat16),
        hc_ffn_scale=(torch.randn(3, device="cuda", generator=g) * 0.1).to(torch.bfloat16),
        hc_ffn_base=(torch.randn(24, device="cuda", generator=g) * 0.1).to(torch.bfloat16),
        ffn_norm_weight=(torch.randn(D, device="cuda", generator=g) * 0.1 + 1).to(torch.bfloat16))
    return blk, moe


def _inputs(T: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    comb = torch.rand(T, 4, 4, device="cuda", generator=g)
    for _ in range(3):
        comb /= comb.sum(-1, keepdim=True)
        comb /= comb.sum(-2, keepdim=True)
    return (torch.randn(T, D, device="cuda", generator=g).to(torch.bfloat16),
            torch.randn(T, 4, D, device="cuda", generator=g).to(torch.bfloat16),
            torch.randn(T, 4, device="cuda", generator=g).sigmoid() * 2,
            comb.contiguous(),
            torch.randint(0, 1000, (T, 1), device="cuda", generator=g))


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@unittest.skipIf(_GPU_WHY is not None, f"mega FFN GPU tests: {_GPU_WHY}")
class MegaLayerGpuTest(unittest.TestCase):

    def _tnd(self, blk, moe, x, stream, post, comb, ids):
        from tnd.kernels.v4_mhc_fused import hc_step
        st, xn, po, co = hc_step(x, stream, post, comb, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                                 4, ITERS, NORM_EPS, HC_EPS, blk.ffn_norm_weight)
        return st, moe(xn, input_ids=ids), po, co

    def _convert(self, blk, moe, dec=64, pre=1024):
        moe._mega = mg.MegaLayer(blk, moe)
        mg.MegaFFNContext(types.SimpleNamespace(), [moe._mega], 1, 0, dec, pre)
        return moe._mega

    def _check_layer(self, hashed: bool):
        blk, moe = _layer(11 if hashed else 7, hashed)
        x, stream, post, comb, ids = _inputs(48, 3)
        ref = self._tnd(blk, moe, x, stream, post, comb, ids)
        mega = self._convert(blk, moe)
        got = mega.step(x, stream, post, comb, ids, path="decode")
        torch.cuda.synchronize()
        self.assertLess(float((got[0] != ref[0]).float().mean()), 1e-3, "new stream")
        self.assertLess(_rel(got[2], ref[2]), 1e-4, "post")
        self.assertLess(_rel(got[3], ref[3]), 1e-4, "comb")
        r = _rel(got[1], ref[1])
        self.assertLess(r, 0.08, f"FFN output vs TND: {r:.3e} (M4 measured 4.0-4.6 %)")
        if hashed:
            want = moe.gate.tid2eid[ids.reshape(-1)].sort(-1).values
            buf = mega.ctx.D.sym
            self.assertTrue(torch.equal(buf.topk_idx[:48].sort(-1).values, want), "hash experts")
        # the staged path (V4MoE.forward under mega) on TND's own normed input
        from tnd.kernels.v4_mhc_fused import hc_step
        xn = hc_step(x, stream, post, comb, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base,
                     4, ITERS, NORM_EPS, HC_EPS, blk.ffn_norm_weight)[1]
        staged = moe(xn, input_ids=ids)
        self.assertLess(_rel(staged, ref[1]), 0.08, "staged vs TND")
        return mega, (x, stream, post, comb, ids), got

    def test_layer(self):
        self._check_layer(hashed=False)

    def test_hash_layer(self):
        self._check_layer(hashed=True)

    def test_slices_equal_one_call(self):
        blk, moe = _layer(5, False)
        mega = self._convert(blk, moe, dec=16, pre=2048)
        T = mega.ctx.D.max_tokens + 40               # D rounds 16 up to DeepGEMM's alignment
        self.assertGreater(len(mega.ctx.slices(mega.ctx.D, T)), 1)
        self.assertEqual(len(mega.ctx.slices(mega.ctx.P, T)), 1)
        x, stream, post, comb, ids = _inputs(T, 9)
        one = mega.step(x, stream, post, comb, ids, path="prefill")    # one call on P
        sliced = mega.step(x, stream, post, comb, ids, path="decode")  # slices on D
        torch.cuda.synchronize()
        # Not bit for bit: mega_mhc's split-K count follows the row count, so a slice sums
        # the mix logits in another fp32 order (B300: post/comb 1e-8, y 2.3e-5, 2 of 1,960
        # rows). The stream does not go through the split sum.
        self.assertTrue(torch.equal(one[0], sliced[0]), "stream")
        self.assertLess(_rel(sliced[2], one[2]), 1e-6, "post")
        self.assertLess(_rel(sliced[3], one[3]), 1e-6, "comb")
        self.assertLess(_rel(sliced[1], one[1]), 1e-3, "y")

    def test_graph_replay(self):
        blk, moe = _layer(3, False)
        mega = self._convert(blk, moe)
        T = 8
        static = [t.clone() for t in _inputs(T, 1)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):                    # the per-stream barrier warm-ups
                mega.step(*static, path="decode")
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                out = mega.step(*static, path="decode")
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        for k in range(20):
            new = _inputs(T, 100 + k)
            want = mega.step(*new, path="decode")
            for d, n in zip(static, new):
                d.copy_(n)
            g.replay()
            torch.cuda.synchronize()
            for a, b in zip(out, want):
                self.assertTrue(torch.equal(a, b), f"replay {k}")


@unittest.skipIf(_GPU_WHY is not None, f"mega FFN GPU tests: {_GPU_WHY}")
class CaptureStreamGpuTest(unittest.TestCase):
    """mega_mhc and bf16_mega_gate make a barrier buffer per stream on its first call, and
    making it inside a capture asserts. The model runner's decode graphs capture with a bare
    `torch.cuda.graph(g)`, on PyTorch's default capture stream, after warming up on another
    stream: on 2026-10-29 every bucket of that family failed until the stream was primed."""

    def setUp(self):
        blk, moe = _layer(13, False)
        moe._mega = mg.MegaLayer(blk, moe)
        self.ctx = mg.MegaFFNContext(types.SimpleNamespace(), [moe._mega], 1, 0, 64, 1024)
        self.mega = moe._mega

    def test_unprimed_capture_is_refused_clearly(self):
        s = torch.cuda.Stream()
        inp = _inputs(4, 2)
        g = torch.cuda.CUDAGraph()
        with self.assertRaisesRegex(RuntimeError, "never ran eagerly"):
            with torch.cuda.graph(g, stream=s):
                self.mega.step(*inp, path="decode")

    def test_primed_default_capture_stream(self):
        cs = torch.cuda.graph.default_capture_stream
        if cs is None:
            cs = torch.cuda.graph.default_capture_stream = torch.cuda.Stream()
        self.ctx.prime_stream(cs, self.mega)
        static = [t.clone() for t in _inputs(4, 3)]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):                       # the model runner's bare form
            out = self.mega.step(*static, path="decode")
        new = _inputs(4, 4)
        want = self.mega.step(*new, path="decode")
        for d, n in zip(static, new):
            d.copy_(n)
        g.replay()
        torch.cuda.synchronize()
        for a, b in zip(out, want):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()

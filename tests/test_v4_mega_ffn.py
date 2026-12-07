"""TND_V4_FFN=mega: V4's FFN half on DeepGEMM's mega kernels (`tnd.models.deepseek_v4_mega`).

CPU: the flag, the buffer choice per side, the row slices, and the MTP block's FFN half on
its fused mHC branch taking `MegaLayer.step` (kernels stubbed).
GPU (sm_100 family with DeepGEMM's mega kernels; skipped elsewhere with the reason):
one V4 layer's FFN half built from TND's modules in the TRT-LLM expert layout, converted with
`MegaLayer`, against TND's own `hc_step` + `V4MoE.forward`:
  * the new stream, post and comb agree to bf16 rounding / fp32 noise;
  * the FFN output sits ~4 % from TND's: Mega MoE weights each expert's output before
    rounding its FP8 intermediate, TRT-LLM after w2 (plan M4: 4.0-4.6 %);
  * the staged path (`V4MoE.forward` under mega) equals the chain bit for bit;
  * hash layers use exactly the table's experts;
  * a CUDA graph of the chain replays with new inputs and equals eager every time;
  * a call larger than the buffer runs in slices and equals one call;
  * the MTP block's FFN, converted, runs `staged` on the prompt buffer when marked
    prompt-side, and a CUDA graph of it replays equal to eager;
  * the MTP block on its fused mHC branch through `step` matches its old route through
    `staged`, at 1 and 5 rows, on D and on P.

    python -m pytest tests/test_v4_mega_ffn.py -q
"""
from __future__ import annotations

import contextlib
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

    def test_mtp_block_converts_with_the_main_layers_and_never_alone(self):
        """The MTP block's FFN is converted when the main layers are, last, and the context
        covers it (`layers_of`); a backend or a skip that converts no main layer leaves it
        as it is."""
        def stack():
            blk = lambda: types.SimpleNamespace(ffn=types.SimpleNamespace())  # noqa: E731
            return types.SimpleNamespace(blocks=[blk(), blk()], mtp=blk(), tp=None)
        s = stack()
        self.assertEqual(mg.ffn_blocks(s), [*s.blocks, s.mtp])
        with mock.patch.object(mg, "auto_skip_reason", return_value=None), \
                mock.patch.object(mg, "mega_unavailable_reason", return_value=None), \
                mock.patch.object(mg, "MegaLayer", lambda blk, moe: ("mega", blk)), \
                mock.patch.object(torch.cuda, "empty_cache"):
            for b in s.blocks + [s.mtp]:
                b.ffn.experts_stacked = types.SimpleNamespace(
                    inter=8, **{n: torch.zeros(1, dtype=torch.uint8) for n in
                                ("w13_packed", "w13_scale", "w2_packed", "w2_scale")})
                b.ffn.dim, b.ffn.n_routed_experts = 4096, 256
                b.ffn.gate = types.SimpleNamespace(topk=6)
                b.hc_mult = 4
            self.assertEqual(mg.convert_stack(s, "mega"), 3)
        self.assertEqual(s.mtp.ffn._mega, ("mega", s.mtp))
        self.assertEqual(mg.layers_of(s), [("mega", b) for b in s.blocks] + [("mega", s.mtp)])
        self.assertEqual(s.mtp.ffn.experts_stacked.w13_packed.numel(), 0, "TRT-LLM copy freed")
        # never alone: nothing converted, the MTP block keeps TND's kernels
        for backend, skip in (("tnd", None), ("auto", "stub: a skip reason")):
            s = stack()
            with mock.patch.object(mg, "auto_skip_reason", return_value=skip):
                self.assertEqual(mg.convert_stack(s, backend), 0, backend)
            self.assertIsNone(getattr(s.mtp.ffn, "_mega", None), backend)
            self.assertEqual(mg.layers_of(s), [], backend)
        # a stack with no main layer converts nothing, its MTP block included
        self.assertEqual(mg.ffn_blocks(types.SimpleNamespace(blocks=[], mtp=stack().mtp)), [])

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

    def test_mtp_call_takes_its_forwards_side(self):
        """The converted MTP FFN's call (`MegaLayer.step` on the MTP block's fused mHC branch,
        `MegaLayer.staged` off it; both ``path="decode"``) takes P when its caller marks it
        prompt-side (`prompt_side`: first chunk, later chunk, the ragged one pass) and D
        otherwise (verify and plain decode steps). The choice is read when a
        call is recorded, so a prompt-side capture made with no overlap split on would bake
        D into a prefill or chunk graph without the mark."""
        ctx = _ctx_without_buffers(split=True)
        mtp_ffn = types.SimpleNamespace(_mega=types.SimpleNamespace(ctx=ctx))
        self.assertEqual(ctx.buffer_for("decode").name, "D", "decode side")
        with mg.prompt_side(mtp_ffn):
            self.assertEqual(ctx.buffer_for("decode").name, "P", "prompt side")
        self.assertEqual(ctx.buffer_for("decode").name, "D", "the mark ends with its call")
        # not converted, or no buffers yet: no context to enter, nothing changes
        with mg.prompt_side(types.SimpleNamespace(_mega=None)), \
                mg.prompt_side(types.SimpleNamespace(_mega=types.SimpleNamespace(ctx=None))):
            self.assertEqual(ctx.buffer_for("decode").name, "D")
        # under EP the rows choose, never the side
        ep = _ctx_without_buffers(split=False, world=2, cap=8)
        ep.P = types.SimpleNamespace(name="P", max_tokens=32)
        with mg.prompt_side(types.SimpleNamespace(_mega=types.SimpleNamespace(ctx=ep))):
            self.assertEqual(ep.buffer_for("decode", 8).name, "D")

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


def _mtp_self(ffn, fused: bool):
    """A stand-in ``self`` for `V4MTPBlock.block`: the mHC parameters as named tags (the
    stubs below tell the halves apart by them), ``ffn`` and the branch choice."""
    from tnd.models.deepseek_v4_mtp import V4MTPBlock  # noqa: F401  (the module imports)
    return types.SimpleNamespace(
        ffn=ffn, hc_mult=4, hc_sinkhorn_iters=ITERS, norm_eps=NORM_EPS, hc_eps=HC_EPS,
        hc_attn_fn="attn", hc_attn_scale=None, hc_attn_base=None, attn_norm_weight=None,
        hc_ffn_fn="ffn", hc_ffn_scale=None, hc_ffn_base=None, ffn_norm_weight=None,
        _fused_hc=lambda stream: fused, _rmsnorm=lambda x, w: x)


class MtpFusedStepTest(unittest.TestCase):
    """The MTP block's FFN half on the fused mHC branch (`V4MTPBlock.block`): converted, it
    is `MegaLayer.step`, as in the main layers' fused loops, on the kept rows, with the
    buffer `staged` took (prompt-side mark: P, none: D); its outputs go to the final mix.
    Not converted, or off the fused branch: no `step`. The kernels are stubbed (CPU)."""

    T, DM = 3, 8

    @staticmethod
    def _post_comb(res):
        post = res.mean(-1)                                    # [..., 4], per row
        return post, post.unsqueeze(-1) * torch.arange(1.0, 5.0)  # [..., 4, 4]

    def _run(self, ffn, fused: bool, keep=None):
        from tnd.kernels import v4_mhc_fused
        from tnd.models import deepseek_v4_mtp as mtp_mod
        calls = []

        def hc_step(x, res, post, comb, hc_fn, *rest):
            calls.append((hc_fn, x, res, post, comb))
            if hc_fn is None:
                return (res + x.unsqueeze(-2), None, None, None)
            # post and comb carry each row's own values (`_post_comb`), so a half that
            # receives another row's, or every row's, shows
            return (res.clone(), res.mean(-2), *self._post_comb(res))

        def hc_pre(stream, *a):
            lead = stream.shape[:-2]
            return stream.mean(-2), torch.ones(*lead, 4), torch.ones(*lead, 4, 4)

        stream = torch.randn(self.T, 1, 4, self.DM)
        ids = torch.arange(self.T).view(self.T, 1)

        def attn_fn(xn):
            return xn if keep is None else xn.index_select(0, keep)
        with mock.patch.object(v4_mhc_fused, "hc_step", hc_step), \
                mock.patch.object(mtp_mod, "hc_pre", hc_pre), \
                mock.patch.object(mtp_mod, "hc_post", lambda x, r, p, c: r + x.unsqueeze(-2)):
            out = mtp_mod.V4MTPBlock.block(_mtp_self(ffn, fused), stream, attn_fn, ids, keep=keep)
        return out, calls, stream, ids

    def test_converted_ffn_runs_step_on_the_kept_rows_with_stageds_buffer(self):
        ctx = _ctx_without_buffers(split=True)
        steps, outs = [], []

        def step(x, stream, post, comb, input_ids, path):
            steps.append((x, stream, input_ids, path, ctx.buffer_for(path, int(stream.shape[0])),
                          post, comb))
            outs.append((stream + 1, torch.full_like(x, 7.0), post * 2, comb * 3))
            return outs[-1]

        def staged(*a, **kw):
            raise AssertionError("the fused branch must not run staged")
        mega = types.SimpleNamespace(step=step, staged=staged, ctx=ctx)

        class Ffn:
            _mega = mega

            def __call__(self, *a, **kw):
                raise AssertionError("the fused branch must not call V4MoE.forward")
        ffn = Ffn()
        keep = torch.tensor([2, 0])
        for marked, want in ((False, "D"), (True, "P")):
            steps.clear()
            outs.clear()
            if marked:
                with mg.prompt_side(ffn):
                    out, calls, stream, ids = self._run(ffn, True, keep=keep)
            else:
                out, calls, stream, ids = self._run(ffn, True, keep=keep)
            self.assertEqual(1, len(steps), "one step per block() call")
            x, st, sids, path, buf, spost, scomb = steps[0]
            self.assertEqual(path, "decode", "the side comes from the caller's mark")
            self.assertEqual(buf.name, want, f"marked={marked}")
            self.assertEqual(tuple(x.shape), (2, 1, self.DM), "the kept rows' attention output")
            self.assertTrue(torch.equal(st, stream.index_select(0, keep)), "the kept rows' stream")
            self.assertTrue(torch.equal(sids, ids.index_select(0, keep)), "ids follow the rows")
            # the attention half's post and comb, narrowed to the kept rows
            wpost, wcomb = (t.index_select(0, keep) for t in self._post_comb(stream))
            self.assertEqual(tuple(spost.shape), (2, 1, 4), "post: the kept rows'")
            self.assertEqual(tuple(scomb.shape), (2, 1, 4, 4), "comb: the kept rows'")
            self.assertTrue(torch.equal(spost, wpost), "post: the kept rows' values")
            self.assertTrue(torch.equal(scomb, wcomb), "comb: the kept rows' values")
            self.assertEqual([c[0] for c in calls], ["attn", None], "no hc_step for the FFN half")
            _, fx, fres, fpost, fcomb = calls[-1]
            ns, ny, npost, ncomb = outs[0]
            for a, b in ((fx, ny), (fres, ns), (fpost, npost), (fcomb, ncomb)):
                self.assertIs(a, b, "the final mix takes step's outputs")
            self.assertTrue(torch.equal(out, ns + ny.unsqueeze(-2)))

    def test_no_step_unconverted_or_off_the_fused_branch(self):
        step = mock.Mock(side_effect=AssertionError("step"))
        for converted, fused in ((False, True), (True, False)):
            seen = []

            class Ffn:
                _mega = types.SimpleNamespace(step=step) if converted else None

                def __call__(self, xn, input_ids=None):
                    seen.append(tuple(xn.shape))
                    return torch.zeros_like(xn)
            out, calls, stream, _ = self._run(Ffn(), fused)
            self.assertEqual(1, len(seen), f"V4MoE.forward once (converted={converted}, fused={fused})")
            self.assertEqual(tuple(out.shape), tuple(stream.shape))
            if fused:
                self.assertEqual([c[0] for c in calls], ["attn", "ffn", None])
        step.assert_not_called()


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

    def test_mtp_ffn_staged_on_the_prompt_side_and_captured(self):
        """The MTP block's FFN (a score-routed V4MoE from the same factory as a main layer)
        converted: `V4MoE.forward` under `prompt_side` runs `staged` on buffer P and sits
        within the file's tolerance of the unconverted FFN; a CUDA graph of it, recorded
        at a row count `staged` never ran at eagerly, replays equal to the eager call, an
        eager call coming first each time (the `shared_rows` cache made in a capture)."""
        blk, moe = _layer(17, False)
        g = torch.Generator(device="cuda").manual_seed(21)
        T = 6
        xn = torch.randn(T, D, device="cuda", generator=g).to(torch.bfloat16)
        ids = torch.randint(0, 1000, (T,), device="cuda", generator=g)
        ref = moe(xn, input_ids=ids)                          # TND's kernels
        mega = self._convert(blk, moe)
        ctx, seen, real = mega.ctx, [], mega.ctx.buffer_for

        def spy(path, rows=None):
            seen.append(real(path, rows))
            return seen[-1]
        ctx.buffer_for = spy
        with mg.prompt_side(moe):
            got = moe(xn, input_ids=ids)
        torch.cuda.synchronize()
        self.assertTrue(seen and all(b is ctx.P for b in seen), "prompt side takes P")
        r = _rel(got, ref)
        self.assertLess(r, 0.08, f"converted MTP FFN vs TND: {r:.3e}")
        Tc = 5
        s = torch.cuda.Stream()
        ctx.prime_stream(s, mega)
        # the chain's kernels at Tc on P, as the load's warm-up compiles every row count
        mega.step(*_inputs(Tc, 30), path="prefill")
        sx = torch.randn(Tc, D, device="cuda", generator=g).to(torch.bfloat16)
        sids = torch.randint(0, 1000, (Tc,), device="cuda", generator=g)
        self.assertNotIn(Tc, ctx.P._rows)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s), mg.prompt_side(moe):
                out = moe(sx, input_ids=sids)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.assertNotIn(Tc, ctx.P._rows, "a capture caches no shared_rows")
        for k in range(5):
            nx = torch.randn(Tc, D, device="cuda", generator=g).to(torch.bfloat16)
            nids = torch.randint(0, 1000, (Tc,), device="cuda", generator=g)
            with mg.prompt_side(moe):
                want = moe(nx, input_ids=nids)
            sx.copy_(nx)
            sids.copy_(nids)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, want), f"replay {k}")

    def test_mtp_block_step_equals_staged(self):
        """`V4MTPBlock.block` on the fused mHC branch with the FFN converted: through
        `MegaLayer.step` (today's route) against `hc_step` + `V4MoE.forward` -> `staged`
        (the route before 2026-12-03), at 1 row and at 5, on D and on P (`prompt_side`).

        The MTP block is a real `V4MTPBlock`, converted with a main layer by `convert_stack`
        (`ffn_blocks`), so its `MegaLayer` holds the MTP block's own FFN-half parameters.
        Its two halves have different mHC parameters, so a swap between them shows. The
        attention is the identity. What the final mix receives is compared piece by piece:
        the FFN output ``y`` at the file's FFN-output bound, ``post`` and ``comb`` at the
        step-vs-`hc_step` bound, the stream as in `_check_layer`."""
        from tnd.kernels import v4_mhc_fused
        from tnd.models.deepseek_v4_mtp import V4MTPBlock
        main, _ = _layer(19, False)
        ffn_half, moe = _layer(29, False)
        attn_half, _ = _layer(31, False)                 # only its mHC parameters are used
        with torch.device("cuda"):
            mtp = V4MTPBlock(43, D, torch.nn.Identity(), moe, hc_mult=4, hc_sinkhorn_iters=ITERS,
                             norm_eps=NORM_EPS, hc_eps=HC_EPS, dtype=torch.bfloat16,
                             dense_fp8=False)
        with torch.no_grad():
            for half, src in (("ffn", ffn_half), ("attn", attn_half)):
                for part in ("fn", "scale", "base"):
                    getattr(mtp, f"hc_{half}_{part}").copy_(getattr(src, f"hc_ffn_{part}"))
                getattr(mtp, f"{half}_norm_weight").copy_(src.ffn_norm_weight)
        self.assertFalse(torch.equal(mtp.hc_attn_fn, mtp.hc_ffn_fn), "the halves differ")
        stack = types.SimpleNamespace(blocks=[main], mtp=mtp, tp=None)
        self.assertEqual(mg.convert_stack(stack, "mega"), 2)
        mg.MegaFFNContext(types.SimpleNamespace(), mg.layers_of(stack), 1, 0, 64, 1024)
        mega = moe._mega
        self.assertTrue(torch.equal(mega.fn32, mtp.hc_ffn_fn.detach().float()), "the MTP block's own")
        ctx, seen, real = mega.ctx, [], mega.ctx.buffer_for

        def spy(path, rows=None):
            seen.append(real(path, rows))
            return seen[-1]
        ctx.buffer_for = spy
        x_dtypes, real_step = [], mega.step

        def step(x, *a, **kw):
            x_dtypes.append(x.dtype)
            return real_step(x, *a, **kw)
        mega.step = step

        def me(ffn):
            ns = types.SimpleNamespace(ffn=ffn, _fused_hc=lambda stream: True)
            for n in ("hc_mult", "hc_sinkhorn_iters", "norm_eps", "hc_eps",
                      "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm_weight",
                      "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "ffn_norm_weight"):
                setattr(ns, n, getattr(mtp, n))
            return ns

        class Staged:                       # the old route: V4MoE.forward under mega
            _mega = None

            def __call__(self, xn, input_ids=None):
                return moe(xn, input_ids=input_ids)
        real_hc = v4_mhc_fused.hc_step
        mixed = []

        def hc_step(x, stream, post, comb, hc_fn, *a, **kw):
            if hc_fn is None:               # the final mix: what it receives
                mixed.append((x, stream, post, comb))
            return real_hc(x, stream, post, comb, hc_fn, *a, **kw)
        g = torch.Generator(device="cuda").manual_seed(23)
        with mock.patch.object(v4_mhc_fused, "hc_step", hc_step):
            for T in (1, 5):
                stream = torch.randn(T, 1, 4, D, device="cuda", generator=g).to(torch.bfloat16)
                ids = torch.randint(0, 1000, (T, 1), device="cuda", generator=g)
                for marked, want in ((False, ctx.D), (True, ctx.P)):
                    side = mg.prompt_side(moe) if marked else contextlib.nullcontext()
                    seen.clear()
                    mixed.clear()
                    x_dtypes.clear()
                    with side:
                        V4MTPBlock.block(me(moe), stream, lambda x: x, ids)
                        self.assertTrue(seen and all(b is want for b in seen), f"T={T} marked={marked}")
                        V4MTPBlock.block(me(Staged()), stream, lambda x: x, ids)
                    torch.cuda.synchronize()
                    self.assertEqual(x_dtypes, [torch.bfloat16], "step gets a bf16 attention output")
                    (gy, gs, gp, gc), (ry, rs, rp, rc) = mixed
                    tag = f"T={T} marked={marked}"
                    self.assertLess(float((gs != rs).float().mean()), 1e-3, f"{tag}: new stream")
                    self.assertLess(_rel(gp, rp), 1e-4, f"{tag}: post")
                    self.assertLess(_rel(gc, rc), 1e-4, f"{tag}: comb")
                    r = _rel(gy, ry)
                    self.assertLess(r, 0.08, f"{tag}: FFN output, step vs staged {r:.3e}")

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

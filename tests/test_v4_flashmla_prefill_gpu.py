"""FlashMLA sparse prefill for DeepSeek-V4 on the card: the GPU half.

Two layers of evidence, skipped where the hardware or the build cannot give it:

  * any CUDA GPU with Triton: the gather and combine kernels equal their torch
    twins (bf16 window, fp8 window, CSA / HCA / window-only lists, `-1` rows);
  * a Blackwell card (compute capability 10.x) running a build with
    `-DTND_FLASHMLA_SM100=ON`: `tnd_paged::flashmla_sparse_prefill` against
    `sparse_attn_2src` -- the road it replaces -- at V4-Flash shapes (64 heads x
    512, window 128, CSA top-512, HCA every visible entry), with the sink,
    all-`-1` rows, an fp8 window, the fresh-prompt road, and a CUDA-graph
    replay equal to the eager call.

Tolerance: both kernels round the probabilities to bf16 before the value
product and accumulate in fp32, so they agree to bf16 level, not bit-exactly
(rel < 2e-2, the bound `test_v4_sparse_attn_split` holds the Triton kernel to).
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_flashmla_prefill as fm  # noqa: E402
from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src  # noqa: E402

CUDA = torch.cuda.is_available()
GPU = CUDA and fm.HAVE_TRITON


def _blackwell_with_op() -> tuple[bool, str]:
    if not GPU:
        return False, "needs CUDA and Triton"
    if torch.cuda.get_device_capability()[0] != 10:
        return False, "needs a compute-capability 10.x (Blackwell) device"
    try:
        import tnd.sampler  # noqa: F401  (loads libtnd_paged_cuda.so)
    except Exception:
        pass
    if not hasattr(torch.ops.tnd_paged, "flashmla_sparse_prefill"):
        return False, "libtnd_paged_cuda.so was built without TND_FLASHMLA_SM100"
    return True, ""


OP_OK, OP_WHY = _blackwell_with_op()


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


def _chunk(kind, *, p, s, W=128, H=64, D=512, ratio=4, topk=512, n_slots=65536,
           dead_rows=(), seed=0, device="cuda"):
    """One chunk's tables and lists, in both forms (see the CPU test's twin of
    this helper): the arena form `sparse_attn_2src` reads and the workspace form
    `attend_arenas` reads."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(s, H, D, generator=g).to(torch.bfloat16)
    win_table = torch.randn(n_slots, D, generator=g).to(torch.bfloat16)
    n_prev = min(p, W - 1)
    slot_tab = torch.randperm(n_slots, generator=g)[: n_prev + s]
    t = torch.arange(s).view(s, 1)
    rel_pos = t + torch.arange(W).view(1, W) - (W - 1)
    ok1 = (rel_pos + p) >= 0
    tab_idx = (rel_pos + n_prev).clamp(min=0)
    win_ids = torch.where(ok1, tab_idx, torch.full_like(tab_idx, -1))
    idx1 = torch.where(ok1, slot_tab[tab_idx], torch.full_like(tab_idx, -1))
    c = dict(q=q, win_table=win_table, slot_tab=slot_tab, win_ids=win_ids, idx1=idx1,
             ent_table=None, ent_rows=None, ent_ids=None, ent_flat=None,
             sink=torch.randn(H, generator=g), scale=D ** -0.5)
    if kind != "swa":
        n_ent = (p + s) // ratio
        ent_table = torch.randn(2 * n_ent + 64, D, generator=g).to(torch.bfloat16)
        ent_rows = torch.randperm(ent_table.shape[0], generator=g)[:n_ent]
        js = torch.arange(n_ent)
        vis = js.view(1, -1) < ((torch.arange(s) + p + 1) // ratio).view(s, 1)
        if kind == "hca":
            ent_ids = torch.where(vis, js.view(1, -1).expand(s, -1),
                                  torch.full((s, n_ent), -1, dtype=torch.long))
        else:
            scores = torch.rand(s, n_ent, generator=g).masked_fill(~vis, -1.0)
            top = scores.topk(min(topk, n_ent), dim=1)
            ent_ids = torch.where(top.values >= 0, top.indices, torch.full_like(top.indices, -1))
        ent_flat = torch.where(ent_ids >= 0, ent_rows[ent_ids.clamp(min=0)],
                               torch.full_like(ent_ids, -1))
        c.update(ent_table=ent_table, ent_rows=ent_rows, ent_ids=ent_ids, ent_flat=ent_flat)
    for r in dead_rows:
        c["win_ids"][r] = -1
        c["idx1"][r] = -1
        if c["ent_ids"] is not None:
            c["ent_ids"][r] = -1
            c["ent_flat"][r] = -1
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in c.items()}


def _arenas(c, **kw):
    return fm.attend_arenas(c["q"], c["win_table"], c["slot_tab"], c["win_ids"],
                            c["ent_table"], c["ent_rows"], c["ent_ids"],
                            c["sink"], c["scale"], **kw)


def _triton(c, **kw):
    return sparse_attn_2src(c["q"], c["win_table"], c["idx1"], c["ent_table"],
                            c["ent_flat"], c["sink"], c["scale"], **kw)


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class GatherCombineKernelTest(unittest.TestCase):
    """The two Triton kernels equal their torch twins exactly (both are copies)."""

    def test_combine_on_every_layer_type(self):
        for kind in ("csa", "hca", "swa"):
            with self.subTest(kind=kind):
                c = _chunk(kind, p=3000, s=300, dead_rows=(0, 7))
                got = fm.combine_indices(c["win_ids"], c["ent_ids"], c["slot_tab"].shape[0])
                want = fm.combine_indices_torch(c["win_ids"], c["ent_ids"],
                                                c["slot_tab"].shape[0])
                self.assertTrue(torch.equal(got[0], want[0]), kind)
                self.assertTrue(torch.equal(got[1], want[1]), kind)

    def test_gather_bf16(self):
        c = _chunk("csa", p=3000, s=300)
        rows = c["slot_tab"].clone()
        rows[3] = -1
        rows[9] = c["win_table"].shape[0] + 5          # past the table: a zero row
        got = fm.gather_workspace(c["win_table"], rows, c["ent_table"], c["ent_rows"])
        want = fm.gather_workspace_torch(c["win_table"], rows, c["ent_table"], c["ent_rows"])
        self.assertTrue(torch.equal(got, want))
        self.assertTrue(bool((got[3] == 0).all()) and bool((got[9] == 0).all()))

    def test_gather_fp8_window(self):
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        win = V4PagedWindow(1, 64, 128, 512, device="cuda", dtype=torch.bfloat16,
                            fp8=True, rope_dim=64)
        slots = torch.arange(64 * 128, device="cuda")
        win.write(0, slots, torch.randn(slots.numel(), 512, device="cuda").to(torch.bfloat16))
        rows = torch.randperm(slots.numel(), device="cuda")[:500]
        got = fm.gather_workspace(win.pool[0], rows, t1_scale=win.scale[0],
                                  t1_rope=win.rope[0], t1_scale_block=win.scale_block)
        self.assertTrue(torch.equal(got, win.read_slots(0, rows)))


@unittest.skipUnless(OP_OK, OP_WHY or "needs the FlashMLA op")
class FlashMlaOpTest(unittest.TestCase):
    """The op against the Triton kernel it replaces, at V4-Flash shapes."""

    def setUp(self):
        fm.reset()
        self.addCleanup(fm.reset)

    def test_the_probe_says_on_here(self):
        q = torch.zeros(4, 64, 512, device="cuda", dtype=torch.bfloat16)
        with mock.patch.dict(os.environ, {fm.ENV_FLAG: "1"}):
            on, why = fm.decide(q)
        self.assertTrue(on, why)
        self.assertIn("sm_10", why)

    def test_op_equals_its_torch_twin(self):
        c = _chunk("csa", p=8000, s=256, dead_rows=(1,))
        ws = fm.gather_workspace(c["win_table"], c["slot_tab"], c["ent_table"], c["ent_rows"])
        idx, n = fm.combine_indices(c["win_ids"], c["ent_ids"], c["slot_tab"].shape[0])
        got = fm.sparse_prefill(c["q"], ws, idx, n, c["sink"], c["scale"])
        want = fm.sparse_prefill_torch(c["q"], ws, idx, n, c["sink"], c["scale"])
        self.assertLess(rel(got, want), 2e-2)
        self.assertTrue(bool((got[1] == 0).all()), "an all -1 row is exactly 0")

    def test_csa_layer(self):
        c = _chunk("csa", p=12000, s=2048, ratio=4, topk=512, dead_rows=(0, 1000))
        got, want = _arenas(c), _triton(c)
        self.assertLess(rel(got, want), 2e-2)
        for r in (0, 1000):
            self.assertTrue(bool((got[r] == 0).all()))

    def test_hca_layer(self):
        c = _chunk("hca", p=12000, s=2048, ratio=128, dead_rows=(5,))
        self.assertLess(rel(_arenas(c), _triton(c)), 2e-2)

    def test_window_only_layer(self):
        c = _chunk("swa", p=12000, s=2048, dead_rows=(9,))
        self.assertLess(rel(_arenas(c), _triton(c)), 2e-2)

    def test_chunk_at_the_start_of_the_sequence(self):
        # fewer than 127 earlier positions: the window list starts with -1s
        c = _chunk("csa", p=40, s=600, ratio=4, topk=512)
        self.assertLess(rel(_arenas(c), _triton(c)), 2e-2)

    def test_the_sink_is_in_the_denominator(self):
        c = _chunk("csa", p=4000, s=64)
        c["sink"] = torch.full_like(c["sink"], 30.0)    # the sink dominates
        got, want = _arenas(c), _triton(c)
        self.assertLess(rel(got, want), 2e-2)
        self.assertLess(float(got.float().abs().max()), 1e-3,
                        "a huge sink must shrink every output toward 0")

    def test_fp8_window(self):
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        c = _chunk("csa", p=6000, s=512, n_slots=64 * 128)
        win = V4PagedWindow(1, 64, 128, 512, device="cuda", dtype=torch.bfloat16,
                            fp8=True, rope_dim=64)
        win.write(0, torch.arange(64 * 128, device="cuda"), c["win_table"])
        kw_tri = dict(t1_scale=win.scale[0], t1_rope=win.rope[0], t1_rope_dim=win.rope_dim,
                      t1_scale_block=win.scale_block)
        kw_fm = dict(win_scale=win.scale[0], win_rope=win.rope[0],
                     win_scale_block=win.scale_block)
        c["win_table"] = win.pool[0]
        self.assertLess(rel(_arenas(c, **kw_fm), _triton(c, **kw_tri)), 2e-2)

    def test_fresh_prompt_road(self):
        g = torch.Generator().manual_seed(4)
        s, n_c = 2048, 2048 // 4
        q = torch.randn(s, 64, 512, generator=g).to(torch.bfloat16).cuda()
        tab1 = torch.randn(s, 512, generator=g).to(torch.bfloat16).cuda()
        tab2 = torch.randn(n_c, 512, generator=g).to(torch.bfloat16).cuda()
        t = torch.arange(s).view(s, 1)
        i1 = t + torch.arange(128).view(1, 128) - 127
        i1 = torch.where(i1 >= 0, i1, torch.full_like(i1, -1)).cuda()
        js = torch.arange(n_c).view(1, -1)
        i2 = torch.where(js < (t + 1) // 4, js.expand(s, -1),
                         torch.full((s, n_c), -1, dtype=torch.long)).cuda()
        sink = torch.randn(64, generator=g).cuda()
        got = fm.attend_tables(q, tab1, i1, tab2, i2, sink, 512 ** -0.5)
        want = sparse_attn_2src(q, tab1, i1, tab2, i2, sink, 512 ** -0.5)
        self.assertLess(rel(got, want), 2e-2)

    def test_capture_equals_eager(self):
        c = _chunk("csa", p=12000, s=1024, ratio=4, topk=512, dead_rows=(3,))
        eager = _arenas(c)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _arenas(c)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(captured, eager),
                        "a replay of the captured gather + combine + op must equal "
                        "the eager call bit for bit (one CTA per row, no atomics)")


def _rope_table(P: int, rd: int = 64) -> torch.Tensor:
    """A complex64 ``[P, rd/2]`` rotary table, V4's `precompute_freqs_cis` layout."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, rd, 2, device="cuda").float() / rd))
    ang = torch.outer(torch.arange(P, device="cuda").float(), inv)
    return torch.polar(torch.ones_like(ang), ang).contiguous()


@unittest.skipUnless(OP_OK and fm.fp8_out_built(), OP_WHY or "the op has no fp8 epilogue")
class FlashMlaFp8EpilogueTest(unittest.TestCase):
    """``rope_fp8=``: the kernel writes what its bf16 output de-rotated (`heads_rope`,
    the explicit-fma reference) and quantised (`act_quant_fp8_dg`) gives -- the same
    e4m3 values and packed scale words, pad rows included. That pair equals
    `heads_rope_fp8_dg`, the o path this replaces (test_deepgemm_gpu.py
    FusedRopeQuantTest). Compared as values: the reference rotates the 448
    un-rotated dims by (1, -0), which can turn -0 into +0."""

    def test_equals_bf16_then_rope_fp8(self):
        from tnd.kernels.deepgemm_ops import act_quant_fp8_dg
        from tnd.kernels.v4_decode_fused import heads_rope
        freqs = _rope_table(16384)
        g = torch.Generator(device="cuda").manual_seed(5)
        for kind, s, dead in (("csa", 2048, (0, 1000)), ("hca", 777, (5,)),
                              ("swa", 5, ()), ("csa", 1, ())):
            with self.subTest(kind=kind, s=s):
                c = _chunk(kind, p=12000, s=s, dead_rows=dead)
                pos = torch.randint(0, 16384, (s,), device="cuda", generator=g)
                ref_q, ref_s = act_quant_fp8_dg(
                    heads_rope(_arenas(c), freqs, pos, 64, inverse=True).reshape(s, -1))
                q8, sf = _arenas(c, rope_fp8=(freqs, pos))
                self.assertEqual((ref_q.shape, ref_s.shape, ref_s.stride()),
                                 (q8.shape, sf.shape, sf.stride()))
                self.assertTrue(torch.equal(q8.float(), ref_q.float()), "e4m3 values differ")
                a_m = -(-s // 4) * 4
                words = lambda t: torch.as_strided(t, (64, a_m), (a_m, 1))  # noqa: E731
                self.assertTrue(torch.equal(words(sf), words(ref_s)), "scale words differ")

    def test_capture_equals_eager(self):
        c = _chunk("csa", p=12000, s=1023, dead_rows=(3,))
        freqs, pos = _rope_table(16384), torch.arange(12000, 13023, device="cuda")
        eager = _arenas(c, rope_fp8=(freqs, pos))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _arenas(c, rope_fp8=(freqs, pos))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(captured[0].view(torch.uint8), eager[0].view(torch.uint8)))
        self.assertTrue(torch.equal(captured[1], eager[1]))


if __name__ == "__main__":
    unittest.main()

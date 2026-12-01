"""The fused V4 decode kernels against the torch ops they replace.

GPU only (Triton), except `HeadsRopeDispatchTest`. Each GPU test runs the torch
path and the fused kernel on the same state and compares the state afterwards.
`HeadsRopeDispatchTest` runs on the CPU: it checks which kernel `heads_rope`
launches, with recorders in place of the Triton kernels.
"""
import copy
import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_decode_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON


def _rope(P, rd):
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    try:
        return precompute_freqs_cis(rd, P).cuda()
    except TypeError:
        f = torch.outer(torch.arange(P).float(), 1.0 / (10000 ** (torch.arange(0, rd, 2).float() / rd)))
        return torch.polar(torch.ones_like(f), f).cuda()


def _torch_step(comp, row, plan, kv, sc, ape, fin, freqs, ratio):
    ent = comp.feed_planned(row, plan, kv.float(), sc.float(), ape)
    fe = freqs[plan["j"] * ratio].unsqueeze(1)
    e = fin(ent, fe, torch.bfloat16)
    comp.write_planned(row, plan, e.reshape(kv.shape[0], -1))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class CompressorStepTest(unittest.TestCase):
    def _run(self, ratio, width, rotate, steps=9, B=6, seed=0):
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        from tnd.models.deepseek_v4_compressor import V4Compressor, V4Indexer, FP4_BLOCK
        from tnd.kernels.v4_decode_fused import compressor_step
        torch.manual_seed(seed)
        rd = 64
        block = 128
        nb = 3 * B                      # disjoint blocks per row, as a server allocates them
        comp = V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=block, ratio=ratio,
                                 width=width, device="cuda", kmax_comp=4)
        coff = comp.coff
        if rotate:
            ix = V4Indexer(dim=64, q_lora_rank=32, index_n_heads=4, index_head_dim=width,
                           rope_head_dim=rd, index_topk=4, ratio=ratio, dtype=torch.bfloat16).cuda()
            mod = ix.compressor
            fin = ix.finish_entry
        else:
            mod = V4Compressor(dim=64, head_dim=width, rope_head_dim=rd, ratio=ratio,
                               dtype=torch.bfloat16).cuda()
            fin = mod.finish_entry
        with torch.no_grad():
            mod.norm.weight.copy_(torch.rand_like(mod.norm.weight) + 0.5)
            mod.ape.copy_(torch.randn_like(mod.ape))
        freqs = _rope(block * nb, rd)
        # random open state so the carry and the ring maths are exercised
        comp.m.copy_(torch.randn_like(comp.m).abs() * -1); comp.l.copy_(torch.rand_like(comp.l) + 0.1)
        comp.acc.copy_(torch.randn_like(comp.acc)); comp.entries.copy_(torch.randn_like(comp.entries))
        ref = copy.deepcopy(comp)
        bt = torch.arange(nb, device="cuda").view(B, 3)[:, torch.randperm(3)].contiguous()
        # positions: spread so some rows close entries and some cross a block edge
        pos0 = torch.tensor([0, 3, 127, 128, 255, 129], device="cuda")[:B]
        row = 1
        for step in range(steps):
            pos = pos0 + step
            plan = comp.plan(bt, pos, graph_safe=True)
            kv = torch.randn(B, coff * width, device="cuda").to(torch.bfloat16)
            sc = torch.randn(B, coff * width, device="cuda").to(torch.bfloat16)
            _torch_step(ref, row, plan, kv, sc, mod.ape, fin, freqs, ratio)
            compressor_step(comp, row, plan, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps,
                            freqs, rd, rotate=rotate, fp4_block=FP4_BLOCK)
        for name in ("m", "l", "acc"):
            a, b = getattr(comp, name), getattr(ref, name)
            bad = ((a - b).abs() > 1e-5 + 1e-5 * b.abs()) & torch.isfinite(b)
            self.assertEqual(int(bad.sum()), 0,
                             f"{name}: {int(bad.sum())} values differ; rows/blocks "
                             f"{bad.nonzero()[:8].tolist()}; max {(a - b).abs()[torch.isfinite(b)].max():.3e}")
            self.assertTrue(torch.equal(torch.isfinite(a), torch.isfinite(b)), name + " finiteness")
        a, b = comp.entries.float(), ref.entries.float()
        diff = (a - b).abs()
        n_bad = int((diff > 1e-2 * (b.abs() + 1)).sum())
        self.assertEqual(n_bad, 0, f"{n_bad} entry values differ; max {diff.max():.3e}")
        # the untouched layer row is untouched
        self.assertTrue(torch.equal(comp.entries[0], ref.entries[0]))
        # key coverage: the fused step marks the same blocks write_planned does
        # (the comp has no trash block, so both mark blocks[closed] exactly)
        self.assertTrue(torch.equal(comp._indexer_keyed, ref._indexer_keyed),
                        "indexer key coverage differs from the torch path")

    def _run_shadow(self, ratio, width, slot_shaped=False):
        """The SHADOW path (speculative rollback) against the torch twin
        `feed_planned(shadow=...)`: every step a random subset of rows is
        flagged rejected and reloads its accumulators from its shadow row.

        ``slot_shaped``: the shadow the MTP server builds, one row per request
        slot plus the trash row (``alloc_shadow(slots + 1)``), keyed by slot.
        Its layer stride differs from the arena's; the block-shaped shadow
        (``alloc_shadow()``, keyed by first block id) hid that until
        2026-11-12 (V4 MTP production, M0 step 8)."""
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        from tnd.models.deepseek_v4_compressor import V4Compressor
        from tnd.kernels.v4_decode_fused import compressor_step
        steps, B, seed = 12, 6, 1
        torch.manual_seed(seed)
        rd, block, nb = 64, 128, 3 * B
        comp = V4PagedCompressor(n_layers=2, num_blocks=nb, block_size=block, ratio=ratio,
                                 width=width, device="cuda", kmax_comp=4)
        n_slots = B + 3                          # fewer rows than the arena's 3 * B blocks
        comp.alloc_shadow(n_slots if slot_shaped else None)
        coff = comp.coff
        mod = V4Compressor(dim=64, head_dim=width, rope_head_dim=rd, ratio=ratio,
                           dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            mod.norm.weight.copy_(torch.rand_like(mod.norm.weight) + 0.5)
            mod.ape.copy_(torch.randn_like(mod.ape))
        freqs = _rope(block * nb, rd)
        comp.m.copy_(torch.randn_like(comp.m).abs() * -1); comp.l.copy_(torch.rand_like(comp.l) + 0.1)
        comp.acc.copy_(torch.randn_like(comp.acc))
        comp.shadow_m.copy_(torch.randn_like(comp.shadow_m).abs() * -1)
        comp.shadow_l.copy_(torch.rand_like(comp.shadow_l) + 0.1)
        comp.shadow_acc.copy_(torch.randn_like(comp.shadow_acc))
        ref = copy.deepcopy(comp)
        bt = torch.arange(nb, device="cuda").view(B, 3)[:, torch.randperm(3)].contiguous()
        pos0 = torch.tensor([0, 3, 127, 128, 255, 129], device="cuda")[:B]
        saw = set()
        # slot-shaped: a slot per request below the trash row, as the scheduler
        # hands them out; else the sequence's first block (the old key)
        sslot = (torch.randperm(n_slots - 1)[:B].cuda() if slot_shaped else bt[:, 0])
        row = 1
        for step in range(steps):
            pos = pos0 + step
            plan = comp.plan(bt, pos, graph_safe=True)
            kv = torch.randn(B, coff * width, device="cuda").to(torch.bfloat16)
            sc = torch.randn(B, coff * width, device="cuda").to(torch.bfloat16)
            rej = (torch.rand(B, device="cuda") < 0.5).to(torch.uint8)
            saw |= set(rej.tolist())             # restoring rows and plain rows
            ent = ref.feed_planned(row, plan, kv.float(), sc.float(), mod.ape, shadow=(sslot, rej))
            fe = freqs[plan["j"] * ratio].unsqueeze(1)
            ref.write_planned(row, plan, mod.finish_entry(ent, fe, torch.bfloat16).reshape(B, -1))
            compressor_step(comp, row, plan, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps,
                            freqs, rd, rotate=False, shadow=(sslot, rej))
        for name in ("m", "l", "acc", "shadow_m", "shadow_l", "shadow_acc"):
            a, b = getattr(comp, name), getattr(ref, name)
            bad = ((a - b).abs() > 1e-5 + 1e-5 * b.abs()) & torch.isfinite(b)
            self.assertEqual(int(bad.sum()), 0,
                             f"{name}: {int(bad.sum())} values differ; "
                             f"max {(a - b).abs()[torch.isfinite(b)].max():.3e}")
            self.assertTrue(torch.equal(torch.isfinite(a), torch.isfinite(b)), name + " finiteness")
        diff = (comp.entries.float() - ref.entries.float()).abs()
        self.assertEqual(int((diff > 1e-2 * (ref.entries.float().abs() + 1)).sum()), 0)
        return saw

    def test_shadow_ratio4(self):
        self._run_shadow(4, 512)

    def test_shadow_ratio128(self):
        self._run_shadow(128, 512)

    def test_slot_shadow_ratio4(self):
        self.assertEqual({0, 1}, self._run_shadow(4, 512, slot_shaped=True))

    def test_slot_shadow_ratio128(self):
        self.assertEqual({0, 1}, self._run_shadow(128, 512, slot_shaped=True))

    def test_ratio4_attention_arena(self):
        self._run(4, 512, rotate=False)

    def test_ratio128_attention_arena(self):
        self._run(128, 512, rotate=False)

    def test_ratio4_indexer_arena_rotated_fp4(self):
        self._run(4, 128, rotate=True)

    def test_ratio128_indexer_arena_rotated_fp4(self):
        self._run(128, 128, rotate=True)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class HcStepTest(unittest.TestCase):
    """`hc_step` against hc_post -> hc_pre -> weighted RMSNorm from tnd.kernels.mhc."""

    def _data(self, B=5, D=4096, HC=4, seed=1):
        torch.manual_seed(seed)
        MIX = (2 + HC) * HC
        g = lambda *s: torch.randn(*s, device="cuda")                       # noqa: E731
        res = g(B, 1, HC, D).to(torch.bfloat16)
        x = g(B, 1, D).to(torch.bfloat16)
        post = torch.rand(B, 1, HC, device="cuda") * 2
        comb = torch.softmax(g(B, 1, HC, HC), -1)
        fn = (g(MIX, HC * D) * 0.02).contiguous()
        scale = torch.rand(3, device="cuda") + 0.5
        base = g(MIX) * 0.1
        nw = torch.rand(D, device="cuda") + 0.5
        return res, x, post, comb, fn, scale, base, nw

    def _ref(self, res, x, post, comb, fn, scale, base, nw, eps=1e-6):
        from tnd.kernels.mhc import hc_post, hc_pre
        stream = hc_post(x, res, post, comb) if x is not None else res
        if fn is None:
            return stream, None, None, None
        y, p2, c2 = hc_pre(stream, fn, scale, base, 4, 20, eps, eps)
        h = y.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
        return stream, (h * nw).to(y.dtype), p2, c2

    def _check_bf16(self, a, b, name, max_frac=2e-3):
        a, b = a.float(), b.float()
        # equal up to one bf16 ulp nearly everywhere (summation order differs)
        ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
        bad = ((a - b).abs() > ulp).float().mean().item()
        self.assertLess(bad, max_frac, f"{name}: {bad:.2%} of values off by > 1 bf16 ulp")

    def test_post_then_pre(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        res, x, post, comb, fn, scale, base, nw = self._data()
        s_ref, xn_ref, p_ref, c_ref = self._ref(res, x, post, comb, fn, scale, base, nw)
        s, xn, p, c = hc_step(x, res, post, comb, fn, scale, base, 4, 20, 1e-6, 1e-6, nw)
        self._check_bf16(s, s_ref, "stream")
        self._check_bf16(xn, xn_ref, "x_normed")
        torch.testing.assert_close(p, p_ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c, c_ref, rtol=1e-4, atol=1e-5)

    def test_bf16_parameters_as_the_loader_leaves_them(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        res, x, post, comb, fn, scale, base, nw = self._data(seed=5)
        fn, scale, base, nw = (t.to(torch.bfloat16) for t in (fn, scale, base, nw))
        s_ref, xn_ref, p_ref, c_ref = self._ref(res, x, post, comb, fn, scale, base, nw)
        s, xn, p, c = hc_step(x, res, post, comb, fn, scale, base, 4, 20, 1e-6, 1e-6, nw)
        self._check_bf16(xn, xn_ref, "x_normed")
        torch.testing.assert_close(p, p_ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c, c_ref, rtol=1e-4, atol=1e-5)

    def test_pre_only_first_layer(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        res, x, post, comb, fn, scale, base, nw = self._data(seed=2)
        s_ref, xn_ref, p_ref, c_ref = self._ref(res, None, None, None, fn, scale, base, nw)
        s, xn, p, c = hc_step(None, res, None, None, fn, scale, base, 4, 20, 1e-6, 1e-6, nw)
        self.assertTrue(torch.equal(s, res))
        self._check_bf16(xn, xn_ref, "x_normed")
        torch.testing.assert_close(p, p_ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c, c_ref, rtol=1e-4, atol=1e-5)

    def test_post_only_last_half(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        res, x, post, comb, fn, scale, base, nw = self._data(seed=3)
        s_ref = self._ref(res, x, post, comb, None, None, None, None)[0]
        s, xn, p, c = hc_step(x, res, post, comb, None, None, None, 4, 20, 1e-6, 1e-6, None)
        self.assertIsNone(xn)
        self._check_bf16(s, s_ref, "stream")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class QkvoPathTest(unittest.TestCase):
    """The q / kv / o path kernels against `_norm`, `rms_normalize`,
    `apply_rotary_emb` and `V4PagedWindow.write`."""

    def setUp(self):
        torch.manual_seed(4)
        self.B, self.H, self.HD, self.RD = 6, 8, 512, 64
        self.freqs = _rope(1024, self.RD)
        self.pos = torch.tensor([0, 1, 5, 130, 700, 1023], device="cuda")
        self.f_tok = self.freqs[self.pos].unsqueeze(1)

    def _ulp_frac(self, a, b):
        a, b = a.float(), b.float()
        ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
        return ((a - b).abs() > ulp).float().mean().item()

    def test_rms_weighted(self):
        from tnd.kernels.v4_decode_fused import rms_weighted
        x = torch.randn(self.B, 1, 1024, device="cuda").to(torch.bfloat16)
        w = torch.rand(1024, device="cuda") + 0.5
        h = x.float(); h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        ref = (h * w).to(x.dtype)
        out = rms_weighted(x, w, 1e-6)
        self.assertEqual(out.shape, ref.shape)
        self.assertLess(self._ulp_frac(out, ref), 1e-3)

    def test_heads_rms_rope_and_derotate(self):
        from tnd.kernels.v4_decode_fused import heads_rope
        from tnd.models.deepseek_v4_attention import apply_rotary_emb, rms_normalize
        rd = self.RD
        q = torch.randn(self.B, 1, self.H, self.HD, device="cuda").to(torch.bfloat16)
        qn = rms_normalize(q, 1e-6)
        ref = torch.cat([qn[..., :-rd], apply_rotary_emb(qn[..., -rd:], self.f_tok)], dim=-1)
        out = heads_rope(q[:, 0], self.freqs, self.pos, rd, 1e-6, norm=True)
        self.assertLess(self._ulp_frac(out, ref[:, 0]), 1e-3)
        self.assertTrue(torch.equal(out[..., :-rd], qn[:, 0, :, :-rd]), "head dims must be untouched")
        # inverse (the o path)
        ref_i = torch.cat([q[..., :-rd], apply_rotary_emb(q[..., -rd:], self.f_tok, inverse=True)], dim=-1)
        out_i = heads_rope(q[:, 0], self.freqs, self.pos, rd, inverse=True)
        self.assertLess(self._ulp_frac(out_i, ref_i[:, 0]), 1e-3)

    def test_norm_rope_write(self):
        from tnd.kernels.v4_decode_fused import norm_rope_write
        from tnd.models.deepseek_v4_attention import apply_rotary_emb
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        rd = self.RD
        win = V4PagedWindow(2, 8, 128, self.HD, device="cuda", dtype=torch.bfloat16)
        ref_win = V4PagedWindow(2, 8, 128, self.HD, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(self.B, 1, self.HD, device="cuda").to(torch.bfloat16)
        w = torch.rand(self.HD, device="cuda") + 0.5
        slots = torch.tensor([3, 700, -1, 129, 5, 1000], device="cuda")
        h = x.float(); h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        kv = (h * w).to(x.dtype)
        kv = torch.cat([kv[..., :-rd], apply_rotary_emb(kv[..., -rd:], self.f_tok)], dim=-1)
        ref_win.write(1, slots, kv.reshape(self.B, -1))
        norm_rope_write(x.reshape(self.B, -1), w, 1e-6, self.freqs, self.pos, win, 1, slots, rd)
        self.assertLess(self._ulp_frac(win.pool, ref_win.pool), 1e-4)
        self.assertTrue(torch.equal(win.pool[0], ref_win.pool[0]))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class MoeGlueTest(unittest.TestCase):
    def test_gate_select_matches_torch_gate(self):
        from tnd.models.deepseek_v4_moe import V4Gate
        from tnd.kernels.v4_decode_fused import gate_select
        torch.manual_seed(6)
        g = V4Gate(5, 256, 256, 8, 1000, num_hash_layers=3, route_scale=1.5,
                   dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            g.weight.copy_(torch.randn_like(g.weight) * 0.05)
            g.bias.copy_(torch.randn_like(g.bias) * 0.1)
        x = torch.randn(16, 256, device="cuda").to(torch.bfloat16)
        import os
        os.environ["TND_V4_FUSED"] = "0"
        w_ref, i_ref = g(x)
        os.environ["TND_V4_FUSED"] = "1"
        w, i = g(x)
        # topk order may differ only among ties; compare as sets per row + weights by id
        for r in range(16):
            self.assertEqual(sorted(i[r].tolist()), sorted(i_ref[r].tolist()), f"row {r}")
            ref = dict(zip(i_ref[r].tolist(), w_ref[r].tolist()))
            for e, wv in zip(i[r].tolist(), w[r].tolist()):
                self.assertAlmostEqual(wv, ref[e], delta=1e-5 * (1 + abs(ref[e])))
        # hash layer
        gh = V4Gate(1, 256, 256, 8, 1000, num_hash_layers=3, route_scale=1.5,
                    dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            gh.weight.copy_(torch.randn_like(gh.weight) * 0.05)
            gh.tid2eid.copy_(torch.randint(0, 256, gh.tid2eid.shape, device="cuda"))
        ids = torch.randint(0, 1000, (16,), device="cuda")
        os.environ["TND_V4_FUSED"] = "0"
        w_ref, i_ref = gh(x, ids)
        os.environ["TND_V4_FUSED"] = "1"
        w, i = gh(x, ids)
        self.assertTrue(torch.equal(i, i_ref))
        torch.testing.assert_close(w, w_ref, rtol=1e-5, atol=1e-6)

    def test_gate_select_with_a_non_power_of_two_expert_count(self):
        """DeepSeek-V4.1 routes over 384 experts. The kernel pads its lane axis
        to 512; a pad lane must never be selected, and the real lanes must
        match the torch gate."""
        from tnd.models.deepseek_v4_moe import V4Gate
        torch.manual_seed(9)
        g = V4Gate(5, 256, 384, 6, 1000, num_hash_layers=0, route_scale=1.5,
                   dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            g.weight.copy_(torch.randn_like(g.weight) * 0.05)
            g.bias.copy_(torch.randn_like(g.bias) * 0.1)
        x = torch.randn(16, 256, device="cuda").to(torch.bfloat16)
        import os
        os.environ["TND_V4_FUSED"] = "0"
        w_ref, i_ref = g(x)
        os.environ["TND_V4_FUSED"] = "1"
        w, i = g(x)
        self.assertLess(int(i.max()), 384, "a pad lane was selected")
        for r in range(16):
            self.assertEqual(sorted(i[r].tolist()), sorted(i_ref[r].tolist()), f"row {r}")
            ref = dict(zip(i_ref[r].tolist(), w_ref[r].tolist()))
            for e, wv in zip(i[r].tolist(), w[r].tolist()):
                self.assertAlmostEqual(wv, ref[e], delta=1e-5 * (1 + abs(ref[e])))

    def test_swiglu(self):
        import torch.nn.functional as F
        from tnd.kernels.v4_decode_fused import swiglu
        torch.manual_seed(7)
        g = (torch.randn(4, 1, 2048, device="cuda") * 6).to(torch.bfloat16)
        u = (torch.randn(4, 1, 2048, device="cuda") * 6).to(torch.bfloat16)
        gf, uf = g.float(), u.float()
        uf = torch.clamp(uf, min=-10.0, max=10.0); gf = torch.clamp(gf, max=10.0)
        ref = (F.silu(gf) * uf).to(torch.bfloat16)
        out = swiglu(g, u, 10.0)
        a, b = out.float(), ref.float()
        ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
        self.assertLess(((a - b).abs() > ulp).float().mean().item(), 1e-3)

    def test_mx4_epilogues_match_grouped_mx4_chain(self):
        from tnd.kernels.v4_moe_mx4 import HAVE_SCALED_GROUPED_MM, _plan, grouped_mx4, grouped_mx4_y
        from tnd.kernels.v4_decode_fused import mx4_gather_swiglu, mx4_gather_wsum
        if not HAVE_SCALED_GROUPED_MM:
            self.skipTest("no scaled_grouped_mm")
        import torch.nn.functional as F
        from tnd.kernels.v4_moe_mx4 import blocked_scales_stack
        torch.manual_seed(8)
        E, K, I, T, S, terms = 8, 256, 128, 6, 4, 2
        packed13 = torch.randint(0, 256, (E, 2 * I, K // 2), dtype=torch.uint8, device="cuda")
        packed2 = torch.randint(0, 256, (E, K, I // 2), dtype=torch.uint8, device="cuda")
        sc13 = torch.full((E, 2 * I, K // 32), 127, dtype=torch.uint8, device="cuda")
        sc2 = torch.full((E, K, I // 32), 127, dtype=torch.uint8, device="cuda")
        b13, b2 = blocked_scales_stack(sc13), blocked_scales_stack(sc2)
        x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device="cuda")[:S] for _ in range(T)])
        w = torch.rand(T, S, device="cuda")
        # reference chain (V4StackedExperts.forward on the mx4 route)
        gu = grouped_mx4(x, packed13, b13, ids, terms, out_dtype=torch.float32)
        gate, up = gu[..., :I], gu[..., I:]
        up = torch.clamp(up, min=-10.0, max=10.0); gate = torch.clamp(gate, max=10.0)
        h_ref = (F.silu(gate) * up).reshape(T * S, I).to(torch.bfloat16)
        out_ref = grouped_mx4(h_ref, packed2, b2, ids.reshape(T * S, 1), terms, out_dtype=torch.float32)
        out_ref = (out_ref.reshape(T, S, K) * w.unsqueeze(-1)).sum(1)
        # fused
        plan = _plan(ids, E, terms=terms)
        y1 = grouped_mx4_y(x, packed13, b13, plan, S, terms)
        h = mx4_gather_swiglu(y1, plan.row_of, I, terms, 10.0)
        torch.testing.assert_close(h.float(), h_ref.float(), rtol=1e-2, atol=1e-2)
        y2 = grouped_mx4_y(h, packed2, b2, plan, 1, terms)
        out = mx4_gather_wsum(y2, plan.row_of, w, terms)
        torch.testing.assert_close(out, out_ref, rtol=1e-3, atol=1e-3)


@unittest.skipUnless(HAVE_TRITON, "needs triton (TRITON_INTERPRET=1 for CPU)")
class GateSelectRawSoftmaxTest(unittest.TestCase):
    """_gate_select_kernel's RAW_SOFTMAX=True path (step G1b): top-K of
    the raw logits, softmax over those K -- gpt-oss (K=4), Qwen3-MoE (K=8).

    CPU, under the Triton interpreter (TRITON_INTERPRET=1; /kernel-preflight's
    gate 1 sets this for every test file it runs). No CUDA needed: V4's own
    MoeGlueTest above needs .cuda() tensors to build a V4Gate; this calls
    gate_select() directly on CPU tensors instead, which the interpreter
    accepts the same as it would a real CUDA tensor.
    """

    def _gpt_oss_route_top_k(self, logits, top_k):
        """python/tnd/models/gpt_oss.py's route_top_k, copied so this test's
        only dependency is torch (that file is CUDA-free CPU code too, but a
        duplicate keeps this test from silently drifting if that file's
        import chain ever changes)."""
        weights, expert_ids = torch.topk(logits, top_k, dim=-1)
        return torch.softmax(weights.float(), dim=-1), expert_ids

    def test_matches_gpt_oss_route_top_k(self):
        from tnd.kernels.v4_decode_fused import gate_select
        torch.manual_seed(5)
        for num_experts, top_k in ((32, 4), (128, 8)):
            logits = torch.randn(16, num_experts)
            w, idx = gate_select(logits, None, top_k, 1.0, raw_softmax=True)
            w_ref, idx_ref = self._gpt_oss_route_top_k(logits, top_k)
            self.assertTrue(torch.equal(idx, idx_ref),
                            f"E={num_experts}: selected experts differ from torch.topk")
            torch.testing.assert_close(w, w_ref, rtol=1e-5, atol=1e-6)

    def test_weights_sum_to_one(self):
        from tnd.kernels.v4_decode_fused import gate_select
        logits = torch.randn(8, 32, generator=torch.Generator().manual_seed(2))
        w, _ = gate_select(logits, None, 4, 1.0, raw_softmax=True)
        torch.testing.assert_close(w.sum(-1), torch.ones(8), rtol=0, atol=1e-5)

    def test_a_single_token(self):
        from tnd.kernels.v4_decode_fused import gate_select
        logits = torch.tensor([[0.1, 5.0, -2.0, 0.3, 3.0, 0.2, 0.15, 0.25]])
        w, idx = gate_select(logits, None, 4, 1.0, raw_softmax=True)
        self.assertEqual(idx.tolist(), [[1, 4, 3, 7]])  # 5.0, 3.0, 0.3, 0.25
        self.assertAlmostEqual(float(w.sum()), 1.0, places=5)

    def test_the_largest_decode_bucket_row_count(self):
        """python/tnd/cuda_graph.py's default max decode bucket, 128 rows."""
        from tnd.kernels.v4_decode_fused import gate_select
        logits = torch.randn(128, 32, generator=torch.Generator().manual_seed(3))
        w, idx = gate_select(logits, None, 4, 1.0, raw_softmax=True)
        self.assertEqual(w.shape, (128, 4))
        self.assertEqual(idx.shape, (128, 4))
        torch.testing.assert_close(w.sum(-1), torch.ones(128), rtol=0, atol=1e-5)

    def test_raw_softmax_mode_does_not_touch_v4s_own_sqrtsoftplus_path(self):
        """RAW_SOFTMAX defaults to False; V4's own call site (deepseek_v4_moe.py's
        V4Gate.forward) never passes it, so this guards that the new parameter
        cannot change V4's existing behaviour by omission."""
        from tnd.kernels.v4_decode_fused import gate_select
        torch.manual_seed(1)
        logits = torch.rand(4, 16) * 3 - 1  # sqrt(softplus(.)) needs no negative guard
        bias = torch.randn(16) * 0.1
        w_default, idx_default = gate_select(logits, bias, 3, 1.5)
        w_explicit, idx_explicit = gate_select(logits, bias, 3, 1.5, raw_softmax=False)
        self.assertTrue(torch.equal(idx_default, idx_explicit))
        torch.testing.assert_close(w_default, w_explicit)

    def test_raw_softmax_and_hash_ids_are_mutually_exclusive(self):
        from tnd.kernels.v4_decode_fused import gate_select
        logits = torch.randn(2, 8)
        with self.assertRaises(ValueError):
            gate_select(logits, None, 2, 1.0, hash_ids=torch.zeros(2, 2, dtype=torch.int64),
                       raw_softmax=True)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class Mx4ActQuantFusionTest(unittest.TestCase):
    """Fusion 1/5 of the V4 serving fusions: the SwiGLU epilogue
    writes the w2 GEMM's MXFP4 activation operands in its own launch, so `mx4_rows`
    is not launched for `h`. The unfused pair (`mx4_gather_swiglu` then `mx4_rows`)
    is the reference. Those operands are integer bytes: bit-exact means identical
    bytes, and the GEMM that reads them must agree with `rtol=0, atol=0`."""

    def test_epilogue_quant_is_bit_exact_on_every_real_row(self):
        from tnd.kernels.v4_moe_mx4 import mx4_rows
        from tnd.kernels.v4_decode_fused import mx4_gather_swiglu, mx4_gather_swiglu_quant
        torch.manual_seed(11)
        I, T, S, terms = 128, 6, 4, 2
        P = T * S
        # every row real: the quantiser writes all of `a` and every byte of the
        # swizzled scale tile, so the two buffers compare whole
        row_of = torch.arange(P, dtype=torch.int32, device="cuda")
        y1 = (torch.randn(P * terms, 2 * I, device="cuda") * 4).to(torch.bfloat16)
        h = mx4_gather_swiglu(y1, row_of, I, terms, 10.0)
        a_ref, s_ref = mx4_rows(h, row_of, P, 1, terms)
        a, s = mx4_gather_swiglu_quant(y1, row_of, I, terms, 10.0, P)
        self.assertEqual(a.shape, a_ref.shape)
        self.assertEqual(s.shape, s_ref.shape)
        self.assertTrue(torch.equal(a, a_ref), "packed nibbles differ from mx4_rows")
        self.assertTrue(torch.equal(s, s_ref), "blocked scale bytes differ from mx4_rows")

    def test_epilogue_quant_on_a_wider_inter_dimension(self):
        from tnd.kernels.v4_moe_mx4 import mx4_rows
        from tnd.kernels.v4_decode_fused import mx4_gather_swiglu, mx4_gather_swiglu_quant
        # I % 256 == 0 takes `mx4_rows`'s BLOCK_K=256 branch; the fused kernel is
        # 1024 columns wide. Both must cover whole 32-column groups identically.
        torch.manual_seed(12)
        I, T, S, terms = 1024, 4, 6, 2
        P = T * S
        row_of = torch.arange(P, dtype=torch.int32, device="cuda")
        y1 = (torch.randn(P * terms, 2 * I, device="cuda") * 3).to(torch.bfloat16)
        h = mx4_gather_swiglu(y1, row_of, I, terms, 10.0)
        a_ref, s_ref = mx4_rows(h, row_of, P, 1, terms)
        a, s = mx4_gather_swiglu_quant(y1, row_of, I, terms, 10.0, P)
        self.assertTrue(torch.equal(a, a_ref), "packed nibbles differ at I=1024")
        self.assertTrue(torch.equal(s, s_ref), "blocked scale bytes differ at I=1024")

    def test_interleave64_epilogue_quant_is_bit_exact(self):
        from tnd.kernels.v4_moe_mx4 import mx4_rows
        from tnd.kernels.v4_decode_fused import mx4_gather_swiglu, mx4_gather_swiglu_quant
        torch.manual_seed(14)
        I, P, terms = 128, 12, 2
        row_of = torch.arange(P, dtype=torch.int32, device="cuda")
        y1 = (torch.randn(P * terms, 2 * I, device="cuda") * 4).to(torch.bfloat16)
        h = mx4_gather_swiglu(y1, row_of, I, terms, 10.0, interleave64=True)
        a_ref, s_ref = mx4_rows(h, row_of, P, 1, terms)
        a, s = mx4_gather_swiglu_quant(y1, row_of, I, terms, 10.0, P, interleave64=True)
        self.assertTrue(torch.equal(a, a_ref))
        self.assertTrue(torch.equal(s, s_ref))

    def test_fused_operands_feed_the_w2_gemm_bit_exactly(self):
        """The end-to-end claim: on a real plan (expert rows padded to GROUP_ROWS)
        the w2 grouped GEMM's output is bit-identical whether its operands came
        from the fused epilogue or from `mx4_gather_swiglu` + `mx4_rows`."""
        from tnd.kernels.v4_moe_mx4 import (HAVE_SCALED_GROUPED_MM, _plan, blocked_scales_stack,
                                            grouped_mx4_y, grouped_mx4_y_act, mx4_rows)
        from tnd.kernels.v4_decode_fused import mx4_gather_swiglu, mx4_gather_swiglu_quant
        if not HAVE_SCALED_GROUPED_MM:
            self.skipTest("no scaled_grouped_mm")
        torch.manual_seed(13)
        E, K, I, T, S, terms = 8, 256, 128, 6, 4, 2
        packed13 = torch.randint(0, 256, (E, 2 * I, K // 2), dtype=torch.uint8, device="cuda")
        packed2 = torch.randint(0, 256, (E, K, I // 2), dtype=torch.uint8, device="cuda")
        sc13 = torch.full((E, 2 * I, K // 32), 127, dtype=torch.uint8, device="cuda")
        sc2 = torch.full((E, K, I // 32), 127, dtype=torch.uint8, device="cuda")
        b13, b2 = blocked_scales_stack(sc13), blocked_scales_stack(sc2)
        x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device="cuda")[:S] for _ in range(T)])
        plan = _plan(ids, E, terms=terms)
        y1 = grouped_mx4_y(x, packed13, b13, plan, S, terms)
        # reference: unfused epilogue, then the quantiser as its own launch
        h = mx4_gather_swiglu(y1, plan.row_of, I, terms, 10.0)
        a_ref, s_ref = mx4_rows(h, plan.row_of, plan.R, 1, terms)
        y2_ref = grouped_mx4_y_act(a_ref, s_ref, packed2, b2, plan)
        a, s = mx4_gather_swiglu_quant(y1, plan.row_of, I, terms, 10.0, plan.R)
        y2 = grouped_mx4_y_act(a, s, packed2, b2, plan)
        torch.testing.assert_close(y2, y2_ref, rtol=0, atol=0)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class JointProjectionTest(unittest.TestCase):
    """`concat_linears` and the stride-aware kernels: one GEMM's column slices give
    the same results as the separate modules."""

    def test_concat_linears_repoints_weights_and_matches(self):
        import torch.nn as nn
        from tnd.kernels.v4_decode_fused import concat_linears, rms_weighted, swiglu
        torch.manual_seed(9)
        dim = 256
        mods = [nn.Linear(dim, n, bias=False, dtype=torch.bfloat16).cuda() for n in (1024, 512, 128)]
        ref_w = [m.weight.detach().clone() for m in mods]
        x = torch.randn(5, dim, device="cuda").to(torch.bfloat16)
        ref = [m(x) for m in mods]
        cat = concat_linears(mods)
        self.assertEqual(tuple(cat.shape), (1024 + 512 + 128, dim))
        for m, w in zip(mods, ref_w):
            self.assertTrue(torch.equal(m.weight, w))
            self.assertEqual(m.weight.data_ptr() - cat.data_ptr() >= 0, True)   # a view into cat
        out = torch.mm(x, cat.t())
        sl = [out[:, :1024], out[:, 1024:1536], out[:, 1536:]]
        for a, b in zip(sl, ref):
            torch.testing.assert_close(a, b, rtol=1e-2, atol=1e-2)      # cuBLAS may split differently
        # stride-aware kernels on the slices
        w = torch.rand(1024, device="cuda") + 0.5
        torch.testing.assert_close(rms_weighted(sl[0], w, 1e-6), rms_weighted(sl[0].contiguous(), w, 1e-6))
        g, u = out[:, :512], out[:, 512:1024]
        self.assertTrue(torch.equal(swiglu(g, u, 10.0), swiglu(g.contiguous(), u.contiguous(), 10.0)))

    def test_fp8_linear_is_left_alone(self):
        from tnd.kernels.v4_decode_fused import concat_linears
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        self.assertIsNone(concat_linears([Fp8BlockLinear(256, 256).cuda()]))


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class Mx4PlanKernelTest(unittest.TestCase):
    """`_plan` (one launch) against `_plan_torch`: same group ends, same set of rows
    per expert, every pair on its own row, invalid ids -> -1."""

    def _check(self, T, S, E, seed, invalid=False):
        from tnd.kernels.v4_moe_mx4 import _plan, _plan_torch, GROUP_ROWS
        torch.manual_seed(seed)
        ids = torch.stack([torch.randperm(E, device="cuda")[:S] for _ in range(T)])
        if invalid:
            ids[0, 0] = -1; ids[-1, -1] = E + 3
        a = _plan_torch(ids, E, terms=2); b = _plan(ids, E, terms=2)
        self.assertEqual(a.R, b.R); self.assertEqual(a.P, b.P)
        self.assertTrue(torch.equal(a.offs, b.offs), "group ends")
        self.assertTrue(torch.equal(a.offs_t, b.offs_t))
        flat = ids.reshape(-1)
        ra, rb = a.row_of.long(), b.row_of.long()
        ok = (flat >= 0) & (flat < E)
        self.assertTrue(torch.equal(rb[~ok], torch.full_like(rb[~ok], -1)))
        self.assertTrue(torch.equal(ra[~ok], torch.full_like(ra[~ok], -1)))
        starts = torch.cat([torch.zeros(1, dtype=torch.long, device="cuda"), a.offs.long()[:-1]])
        e = flat[ok].long(); r = rb[ok]
        self.assertTrue(bool(((r >= starts[e]) & (r < a.offs.long()[e])).all()), "rows inside their expert's group")
        self.assertEqual(r.unique().numel(), r.numel(), "rows distinct")
        # same set of rows per expert as the torch plan
        for ex in e.unique().tolist():
            self.assertEqual(sorted(rb[ok][e == ex].tolist()), sorted(ra[ok][e == ex].tolist()))

    def test_decode_shape(self):
        self._check(32, 6, 256, 1)

    def test_small_and_prefill_shapes(self):
        self._check(1, 6, 256, 2)
        self._check(500, 6, 256, 3)         # 3,000 pairs, many multi-block groups

    def test_invalid_ids(self):
        self._check(8, 6, 256, 4, invalid=True)

    def test_grouped_mm_result_independent_of_plan(self):
        from tnd.kernels.v4_moe_mx4 import HAVE_SCALED_GROUPED_MM, _plan, _plan_torch, grouped_mx4_y, blocked_scales_stack
        if not HAVE_SCALED_GROUPED_MM:
            self.skipTest("no scaled_grouped_mm")
        torch.manual_seed(5)
        E, K, N, T, S = 8, 256, 128, 6, 4
        packed = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="cuda")
        sc = torch.full((E, N, K // 32), 127, dtype=torch.uint8, device="cuda")
        blk = blocked_scales_stack(sc)
        x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device="cuda")[:S] for _ in range(T)])
        outs = []
        for plan in (_plan_torch(ids, E), _plan(ids, E)):
            y = grouped_mx4_y(x, packed, blk, plan, S, 2)
            R, N_ = plan.R, y.shape[1]
            outs.append(y.view(R, 2, N_)[plan.row_of.long()].float().sum(1))
        torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)


class _Launch:
    """Stands in for a Triton kernel: records each ``kernel[grid](*args, **kw)``."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.calls.append((grid, args, kw))


class HeadsRopeDispatchTest(unittest.TestCase):
    """Which kernel `heads_rope` launches, and with what. CPU only: recorders
    replace `_heads_rope_kernel` and `_heads_rope_tiled_kernel`, so no Triton is
    needed. tests/test_v4_heads_rope_gpu.py checks the two give the same bits."""

    HD, RD, EPS = 8, 4, 1e-6

    def _run(self, B, H, env=None, norm=True, inverse=False, tiled=None):
        """``heads_rope`` on [B, H, HD]. ``env`` sets the retired ``TND_V4_ROPE_TILED``
        (None: unset), which must change nothing. Returns the inputs, the output and
        both recorders' calls."""
        from tnd.kernels import v4_decode_fused as F
        row, til = _Launch(), _Launch()
        x = torch.randn(B, H, self.HD).to(torch.bfloat16)
        freqs = torch.polar(torch.ones(16, self.RD // 2), torch.rand(16, self.RD // 2))
        pos = torch.arange(B) % 16
        with unittest.mock.patch.dict(os.environ), \
                unittest.mock.patch.object(F, "_heads_rope_kernel", row, create=True), \
                unittest.mock.patch.object(F, "_heads_rope_tiled_kernel", til, create=True):
            os.environ.pop("TND_V4_ROPE_TILED", None)
            if env is not None:
                os.environ["TND_V4_ROPE_TILED"] = env
            out = F.heads_rope(x, freqs, pos, self.RD, self.EPS, norm=norm, inverse=inverse,
                               tiled=tiled)
        return x, freqs, pos, out, row.calls, til.calls

    def test_threshold_and_no_switch(self):
        from tnd.kernels.v4_decode_fused import HEADS_ROPE_TILED_MIN_ROWS as T, use_tiled_rope
        # ON from T rows: the two kernels give the same bits (tests/test_v4_heads_rope_gpu.py),
        # so the retired TND_V4_ROPE_TILED switch is not read any more
        for env, want in ((None, True), ("1", True), ("0", True), ("", True)):
            with self.subTest(env=env), unittest.mock.patch.dict(os.environ):
                os.environ.pop("TND_V4_ROPE_TILED", None)
                if env is not None:
                    os.environ["TND_V4_ROPE_TILED"] = env
                self.assertEqual(use_tiled_rope(T, 64), want)
                self.assertEqual(use_tiled_rope(8192, 64), want)
                self.assertFalse(use_tiled_rope(T - 1, 64))
                self.assertFalse(use_tiled_rope(1, 64))

    def test_threshold_is_above_every_decode_batch(self):
        # decode capture buckets end at 128 rows; EP pads decode to
        # max_num_seqs (256 in the bench contracts), and MTP verify doubles it
        from tnd.kernels.v4_decode_fused import HEADS_ROPE_TILED_MIN_ROWS as T
        from tnd.models.deepseek_v4_runner import BATCH_BUCKETS
        self.assertGreater(T, max(BATCH_BUCKETS))
        self.assertGreater(T, 2 * 256)

    def test_head_count_must_split_in_fours(self):
        from tnd.kernels.v4_decode_fused import use_tiled_rope
        self.assertTrue(use_tiled_rope(8192, 64))
        self.assertTrue(use_tiled_rope(8192, 8))
        self.assertFalse(use_tiled_rope(8192, 6))
        with self.assertRaises(ValueError):
            self._run(4, 6, "1", tiled=True)

    def test_decode_sizes_launch_the_row_kernel_as_before(self):
        from tnd.kernels.v4_decode_fused import HEADS_ROPE_TILED_MIN_ROWS as T
        for B in (1, 32, 128, 512, T - 1):
            for norm, inverse in ((True, False), (False, True)):
                with self.subTest(B=B, norm=norm):
                    x, freqs, pos, out, row, til = self._run(B, 64, None, norm, inverse)
                    self.assertEqual(til, [])
                    self.assertEqual(len(row), 1)
                    grid, args, kw = row[0]
                    # the launch heads_rope made before the tiled kernel existed
                    self.assertEqual(grid, (B, 64))
                    self.assertEqual(len(args), 8)
                    self.assertEqual(args[0].data_ptr(), x.data_ptr())
                    self.assertIs(args[1], out)
                    self.assertTrue(torch.equal(args[2], torch.view_as_real(freqs)))
                    self.assertIs(args[3], pos)
                    self.assertEqual(args[4:], (B, 64, 64 * self.HD, 64 * self.HD))
                    self.assertEqual(kw, dict(HD=self.HD, RD=self.RD, EPS=self.EPS, NORM=norm,
                                              INVERSE=inverse, num_warps=4))

    def test_prefill_sizes_launch_the_tiled_kernel(self):
        from tnd.kernels.v4_decode_fused import HEADS_ROPE_TILED_MIN_ROWS as T
        for B, H, hpp in ((T, 64, 16), (8192, 64, 16), (2048, 8, 4), (2048, 12, 4)):
            with self.subTest(B=B, H=H):
                x, freqs, pos, out, row, til = self._run(B, H, None, norm=False, inverse=True)
                self.assertEqual(row, [])
                self.assertEqual(len(til), 1)
                grid, args, kw = til[0]
                self.assertEqual(grid, (B, H // hpp))
                self.assertEqual(args[0].data_ptr(), x.data_ptr())
                self.assertIs(args[1], out)
                self.assertTrue(torch.equal(args[2], torch.view_as_real(freqs)))
                self.assertIs(args[3], pos)
                self.assertEqual(args[4:], (H, H * self.HD, H * self.HD))
                self.assertEqual(kw, dict(HD=self.HD, RD=self.RD, EPS=self.EPS, NORM=False,
                                          INVERSE=True, HPP=hpp, num_warps=4))
                self.assertEqual(out.shape, x.shape)

    def test_odd_head_counts_keep_the_row_kernel(self):
        for B, H, env in ((8192, 6, "0"), (8192, 6, None)):
            with self.subTest(H=H, env=env):
                *_, row, til = self._run(B, H, env)
                self.assertEqual(til, [])
                self.assertEqual([c[0] for c in row], [(B, H)])

    def test_forced_kernel_wins_over_the_rule(self):
        *_, row, til = self._run(1, 64, None, tiled=True)
        self.assertEqual(row, [])
        self.assertEqual([c[0] for c in til], [(1, 4)])
        *_, row, til = self._run(8192, 64, None, tiled=False)
        self.assertEqual(til, [])
        self.assertEqual([c[0] for c in row], [(8192, 64)])

    def test_non_contiguous_input_is_copied_before_the_launch(self):
        from tnd.kernels import v4_decode_fused as F
        til = _Launch()
        wide = torch.randn(2048, 64, 2 * self.HD).to(torch.bfloat16)
        x = wide[..., :self.HD]
        freqs = torch.polar(torch.ones(16, self.RD // 2), torch.rand(16, self.RD // 2))
        with unittest.mock.patch.object(F, "_heads_rope_tiled_kernel", til, create=True):
            F.heads_rope(x, freqs, torch.arange(2048) % 16, self.RD, self.EPS, norm=True)
        src = til.calls[0][1][0]
        self.assertTrue(src.is_contiguous())
        self.assertTrue(torch.equal(src, x))


class Mx4ActQuantDispatchTest(unittest.TestCase):
    """Fusion 1/5: `TND_V4_MX4_ACT_FUSED` (default OFF, the unfused path) and what
    `mx4_gather_swiglu_quant` launches. CPU only: a recorder replaces the Triton
    kernel. tests/test_v4_decode_fused.py:Mx4ActQuantFusionTest checks the bytes on
    a GPU."""

    def test_flag_defaults_off_and_reads_one_value(self):
        from tnd.kernels.v4_decode_fused import mx4_act_fused_on
        for env, want in ((None, False), ("1", True), ("0", False), ("", False)):
            with self.subTest(env=env), unittest.mock.patch.dict(os.environ):
                os.environ.pop("TND_V4_MX4_ACT_FUSED", None)
                if env is not None:
                    os.environ["TND_V4_MX4_ACT_FUSED"] = env
                self.assertEqual(mx4_act_fused_on(), want)

    def test_the_fused_epilogue_is_one_launch(self):
        from tnd.kernels import v4_decode_fused as F
        fused, plain = _Launch(), _Launch()
        row_of = torch.arange(24, dtype=torch.int32)
        y = torch.randn(48, 256).to(torch.bfloat16)
        with unittest.mock.patch.object(F, "_mx4_gather_swiglu_quant_kernel", fused, create=True), \
                unittest.mock.patch.object(F, "_mx4_gather_swiglu_kernel", plain, create=True):
            a, s = F.mx4_gather_swiglu_quant(y, row_of, 128, 2, 10.0, 24)
        self.assertEqual(plain.calls, [])           # the SwiGLU-only kernel is not launched
        self.assertEqual(len(fused.calls), 1)
        grid, args, kw = fused.calls[0]
        self.assertEqual(grid, (24, 1))
        self.assertEqual(len(args), 8)
        self.assertEqual(args[0].data_ptr(), y.data_ptr())
        self.assertIs(args[1], row_of)
        self.assertIs(args[2], a)
        self.assertEqual(args[3].data_ptr(), s.data_ptr())
        self.assertEqual(args[3].numel(), s.numel())
        self.assertEqual(args[3].shape, (s.numel(),))
        self.assertEqual(args[4:], (24, 256, 64, 1))
        self.assertEqual(kw, dict(I=128, TERMS=2, LIMIT=10.0, BLOCK_I=1024,
                                  INTERLEAVE64=False, num_warps=4))
        self.assertEqual(a.shape, (48, 64))
        self.assertEqual(s.shape, (128, 4))
        self.assertEqual(a.dtype, torch.uint8)
        self.assertEqual(s.dtype, torch.uint8)

    def test_the_unfused_epilogue_still_launches_its_own_kernel(self):
        from tnd.kernels import v4_decode_fused as F
        fused, plain = _Launch(), _Launch()
        row_of = torch.arange(24, dtype=torch.int32)
        y = torch.randn(48, 256).to(torch.bfloat16)
        with unittest.mock.patch.object(F, "_mx4_gather_swiglu_quant_kernel", fused, create=True), \
                unittest.mock.patch.object(F, "_mx4_gather_swiglu_kernel", plain, create=True):
            h = F.mx4_gather_swiglu(y, row_of, 128, 2, 10.0)
        self.assertEqual(fused.calls, [])
        self.assertEqual(len(plain.calls), 1)
        self.assertEqual(h.shape, (24, 128))

    def test_a_wide_inter_dimension_is_split_over_columns(self):
        from tnd.kernels import v4_decode_fused as F
        fused = _Launch()
        row_of = torch.arange(4, dtype=torch.int32)
        y = torch.randn(8, 4096).to(torch.bfloat16)
        with unittest.mock.patch.object(F, "_mx4_gather_swiglu_quant_kernel", fused, create=True):
            a, s = F.mx4_gather_swiglu_quant(y, row_of, 2048, 2, 0.0, 4)
        self.assertEqual([c[0] for c in fused.calls], [(4, 2)])   # cdiv(2048, 1024)
        self.assertEqual(fused.calls[0][2]["I"], 2048)
        self.assertEqual(a.shape, (8, 1024))
        self.assertEqual(s.shape, (128, 64))

    def test_a_partial_scale_column_block_is_prefilled(self):
        # inter % 128 != 0: `mx4_rows` fills the pad scale columns with 127, and
        # the fused kernel must leave the same bytes there
        from tnd.kernels import v4_decode_fused as F
        fused = _Launch()
        row_of = torch.arange(4, dtype=torch.int32)
        y = torch.randn(8, 2 * 96).to(torch.bfloat16)
        with unittest.mock.patch.object(F, "_mx4_gather_swiglu_quant_kernel", fused, create=True):
            a, s = F.mx4_gather_swiglu_quant(y, row_of, 96, 2, 0.0, 4)
        self.assertEqual(a.shape, (8, 48))
        self.assertEqual(s.shape, (128, 4))
        self.assertTrue(bool((s == 127).all()))    # the pad columns, before the kernel

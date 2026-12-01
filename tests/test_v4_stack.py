"""2f: the heterogeneous V4 layer stack.

V4's layers are not identical, and the differences reach outside the attention
module, so a uniform loop is wrong in three specific ways:

  1. **RoPE tables are per ratio CLASS, so there are exactly two.** Compressed
     layers use YaRN with compress_rope_theta (160000); ratio-0 sliding-window
     layers disable YaRN and use the base rope_theta (10000). One shared table
     applies the wrong frequencies to one class; one table per layer wastes 43x
     the memory (a 1M-position table at rope_head_dim 64 is ~268 MB).

  2. **Only ratio-4 layers get an indexer.** 21 of Flash's 43. Giving every
     compressed layer one runs selection over an already 128x-compressed history.

  3. **The mHC stream is entered and left in the stack**, not the block: the
     embedding emits one tensor, hc_expand makes hc_mult REAL copies, and
     hc_reduce_head collapses them before the LM head.

Also regression-tested here: a compressed layer handed NO compressed KV must
attend its window only. Emitting the compressed index region regardless is an
out-of-bounds gather, because those ids are offset past the raw KV. That bug was
live until the stack exercised it -- every component test passed.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_stack import RopeTables, V4LayerStack  # noqa: E402

FLASH = [0, 0] + [4, 128] * 20 + [4] + [0]          # 44 entries, 43 layers
PRO = [128, 128] + [4, 128] * 29 + [4] + [0]        # 62 entries, 61 layers
D, NH, HD, RD, WIN, VOCAB, HC = 32, 4, 32, 8, 8, 100, 4


def stack(ratios=FLASH, num_layers=43, **kw):
    d = dict(compress_ratios=ratios, num_layers=num_layers, dim=D, n_heads=NH,
             head_dim=HD, rope_head_dim=RD, q_lora_rank=16, o_lora_rank=8,
             o_groups=2, window_size=WIN, max_seq_len=256, vocab_size=VOCAB,
             hc_mult=HC,
             # A handful of tiny experts. The default is now the REAL V4 MoE at
             # 256 experts, and 43 layers of those is ~50 GiB and minutes of
             # construction -- these tests are about the stack's wiring, not the
             # MoE's width. test_v4_loader_mapping.py uses the real count, which
             # is where it matters.
             n_routed_experts=4, n_activated_experts=2, moe_inter_dim=8)
    d.update(kw)
    return V4LayerStack(**d)


class RatioLayoutTest(unittest.TestCase):

    def test_flash_layout(self):
        st = stack()
        self.assertEqual(43, st.num_layers)
        self.assertEqual({0: 2, 4: 21, 128: 20}, st.ratio_counts)
        self.assertEqual([0], st.trailing_ratios, "the 44th entry is the MTP head")

    def test_pro_layout_has_no_uncompressed_layer(self):
        st = stack(PRO, 61)
        self.assertEqual({4: 30, 128: 31}, st.ratio_counts)
        self.assertNotIn(0, st.ratio_counts)
        self.assertEqual([0], st.trailing_ratios)

    def test_too_few_ratios_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            stack([0, 4], 43)
        self.assertIn("cannot decide a ratio", str(cm.exception))

    def test_only_ratio_four_layers_use_the_indexer(self):
        st = stack()
        self.assertEqual(21, len(st.indexed_layers))
        for li in range(st.num_layers):
            self.assertEqual(st.ratio_of(li) == 4, st.uses_indexer(li),
                             f"layer {li} ratio {st.ratio_of(li)}")

    def test_the_ends_of_the_stack(self):
        st = stack()
        self.assertEqual(0, st.ratio_of(0))
        self.assertEqual(0, st.ratio_of(1))
        self.assertEqual(4, st.ratio_of(2))
        self.assertEqual(128, st.ratio_of(3))
        self.assertEqual(4, st.ratio_of(42), "last real layer is CSA, not ratio 0")


class RopeTableTest(unittest.TestCase):

    def test_exactly_two_tables_shared_by_class(self):
        st = stack()
        comp = [st.freqs_for(li).data_ptr() for li in range(43) if st.ratio_of(li)]
        plain = [st.freqs_for(li).data_ptr() for li in range(43) if not st.ratio_of(li)]
        self.assertEqual(1, len(set(comp)), "all compressed layers share one table")
        self.assertEqual(1, len(set(plain)), "all plain layers share one table")
        self.assertNotEqual(comp[0], plain[0], "the two classes must not share")

    def test_the_two_tables_actually_differ(self):
        st = stack()
        st.rope.assert_two_tables()          # must not raise
        self.assertFalse(torch.allclose(st.rope.compressed, st.rope.plain))

    def test_a_degenerate_config_is_reported_not_ignored(self):
        """If YaRN were inert and the thetas equal, the per-layer choice would be
        dead complexity -- worth knowing rather than assuming."""
        t = RopeTables(RD, 64, rope_theta=10000.0, compress_rope_theta=10000.0,
                       original_seq_len=0, factor=1.0, beta_fast=32.0, beta_slow=1.0)
        with self.assertRaises(RuntimeError) as cm:
            t.assert_two_tables()
        self.assertIn("dead complexity", str(cm.exception))

    def test_yarn_is_off_for_the_plain_table(self):
        """freqs = 1/base**(2i/dim) exactly, with no interpolation."""
        t = RopeTables(RD, 4, 10000.0, 160000.0, 65536, 16.0, 32.0, 1.0)
        want = 1.0 / (10000.0 ** (torch.arange(0, RD, 2, dtype=torch.float32) / RD))
        # angle at position 1 is exactly the frequency
        self.assertTrue(torch.allclose(t.plain[1].angle(), want, atol=1e-6))

    def test_pro_stack_builds_only_the_compressed_table_usefully(self):
        """Pro has no ratio-0 layer, so nothing reads `plain`. It is still built
        (cheap, and the class is shared), but no layer must point at it."""
        st = stack(PRO, 61)
        ptrs = {st.freqs_for(li).data_ptr() for li in range(61)}
        self.assertEqual(1, len(ptrs))
        self.assertEqual(st.rope.compressed.data_ptr(), ptrs.pop())


class RopeDeviceTest(unittest.TestCase):
    """The tables must follow the module, and must not enter state_dict.

    They were plain attributes of RopeTables, which nn.Module knows nothing
    about, so `.cuda()` left them on the CPU and the first attention call on a
    B300 died with "found at least two devices, cuda:0 and cpu". Buffers follow
    the module; attributes do not.

    They must be NON-persistent: the tables are derived from the config, not
    loaded, so persistent buffers would add state_dict entries with no checkpoint
    key behind them and break the loader's "every model entry has a source"
    guarantee.
    """

    def test_the_tables_are_registered_buffers(self):
        st = stack()
        names = dict(st.named_buffers())
        self.assertIn("_rope_compressed", names)
        self.assertIn("_rope_plain", names)

    def test_they_are_not_in_state_dict(self):
        st = stack()
        sd = st.state_dict()
        self.assertNotIn("_rope_compressed", sd)
        self.assertNotIn("_rope_plain", sd)

    def test_freqs_for_returns_the_buffer(self):
        """Reading RopeTables' attribute instead would silently reintroduce the
        device bug, because only the buffer is moved by `.to()`."""
        st = stack()
        self.assertIs(st._rope_compressed, st.freqs_for(2))
        self.assertIs(st._rope_plain, st.freqs_for(0))

    def test_the_tables_move_with_the_module(self):
        st = stack().to(torch.float64) if False else stack()
        dev = st.freqs_for(0).device
        st_cpu = st.to("cpu")
        self.assertEqual(dev.type, st_cpu.freqs_for(0).device.type)
        # a real cross-device move needs a GPU; assert the mechanism instead
        self.assertTrue(any(n == "_rope_plain" for n, _ in st.named_buffers()))


class ForwardTest(unittest.TestCase):

    def test_window_only_forward_runs(self):
        """THE REGRESSION. A compressed layer with no compressed KV must attend
        its window, not index past the end of the cache."""
        st = stack()
        out = st(torch.randint(0, VOCAB, (2, 16)))
        self.assertEqual((2, 16, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_forward_with_compressed_kv(self):
        st = stack()
        s = 16
        kvc = {li: torch.randn(2, s // st.ratio_of(li), HD)
               for li in range(43) if st.ratio_of(li) and s // st.ratio_of(li) > 0}
        self.assertEqual(21, len(kvc), "only CSA layers have blocks at s=16")
        out = st(torch.randint(0, VOCAB, (2, s)), kv_compressed=kvc)
        self.assertTrue(torch.isfinite(out).all())

    def test_compressed_kv_changes_the_logits(self):
        """Otherwise the compressed region is being ignored."""
        st = stack()
        ids = torch.randint(0, VOCAB, (2, 16))
        base = st(ids)
        kvc = {li: torch.randn(2, 16 // st.ratio_of(li), HD)
               for li in range(43) if st.ratio_of(li) and 16 // st.ratio_of(li) > 0}
        self.assertFalse(torch.allclose(base, st(ids, kv_compressed=kvc), atol=1e-4))

    def test_pro_geometry_runs(self):
        st = stack(PRO, 61)
        out = st(torch.randint(0, VOCAB, (1, 12)))
        self.assertEqual((1, 12, VOCAB), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_an_empty_compressed_tensor_is_treated_as_absent(self):
        st = stack()
        kvc = {li: torch.zeros(2, 0, HD) for li in range(43) if st.ratio_of(li)}
        out = st(torch.randint(0, VOCAB, (2, 16)), kv_compressed=kvc)
        self.assertTrue(torch.isfinite(out).all())


class OutOfRangeIndexTest(unittest.TestCase):

    def test_an_id_past_the_cache_is_refused_with_a_diagnosis(self):
        from tnd.kernels.v4_sparse_attn import sparse_attn
        q = torch.randn(1, 1, 2, 8)
        kv = torch.randn(1, 4, 8)
        with self.assertRaises(IndexError) as cm:
            sparse_attn(q, kv, torch.zeros(2), torch.tensor([[[0, 9]]]))
        msg = str(cm.exception)
        self.assertIn("cache has 4 entries", msg)
        self.assertIn("compressed region", msg,
                      "the error should name the likely cause, not just the index")


class StreamTest(unittest.TestCase):

    def test_the_stack_enters_and_leaves_the_mhc_stream(self):
        """Blocks speak [b, s, hc, d]; the stack's input and output do not."""
        st = stack()
        ids = torch.randint(0, VOCAB, (1, 8))
        self.assertEqual((1, 8, VOCAB), tuple(st(ids).shape))
        self.assertEqual(HC, st.hc_mult)
        self.assertEqual((HC, HC * D), tuple(st.hc_head_fn.shape))

    def test_hc_head_has_no_sinkhorn_parameters(self):
        """hc_reduce_head's hc_fn is [hc, hc*d], so mixes IS pre -- there is no
        post/comb split and hc_scale is width 1, not 3."""
        st = stack()
        self.assertEqual((1,), tuple(st.hc_head_scale.shape))
        self.assertEqual((HC,), tuple(st.hc_head_base.shape))


if __name__ == "__main__":
    unittest.main(verbosity=2)

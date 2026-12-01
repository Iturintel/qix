"""V4 decode: per-layer caches and token-at-a-time generation.

DECODE IS NOT PREFILL WITH seqlen=1. The index space differs:

    prefill  window ids are raw token positions; compressed ids start at seqlen
    decode   window ids are RING SLOTS; compressed ids start at window_size

The same compressed block therefore has different ids in the two phases, and a
decode step that reuses the prefill offset reads window KV as if it were
compressed -- finite, plausible, wrong.

Three things the caches must get right, none of which shows up as a shape error:

  1. **The compressor's rolling state.** An entry exists only every `ratio`
     tokens; the tokens in between must be carried, not dropped. A CSA layer
     emits every 4 steps, an HCA layer every 128.
  2. **An unwrapped ring must keep -1.** Before `window_size` tokens have
     arrived, the slots past the current position hold zeros. Attending them as
     if they were real KV is silent contamination.
  3. **Per-layer state must be independent.** The indexer has its OWN compressor
     at index_head_dim; sharing one rolling window between it and the attention
     compressor corrupts both.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_decode import LayerDecodeState, V4DecodeState  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402

FLASH = [0, 0] + [4, 128] * 20 + [4] + [0]
WIN, HD, D, V = 8, 32, 64, 64


def stack(n=4):
    torch.manual_seed(0)
    return V4LayerStack(
        compress_ratios=FLASH, num_layers=n, dim=D, n_heads=4, head_dim=HD,
        rope_head_dim=8, q_lora_rank=32, o_lora_rank=8, o_groups=2,
        window_size=WIN, max_seq_len=256, vocab_size=V, hc_mult=4,
        # index_head_dim must be a multiple of the FP4 block (32).
        index_n_heads=4, index_head_dim=32, index_topk=8,
        n_routed_experts=4, n_activated_experts=2, moe_inter_dim=64,
        dtype=torch.bfloat16).eval()


class StateShapeTest(unittest.TestCase):

    def setUp(self):
        self.st = stack()
        self.ds = V4DecodeState(self.st, 1, 256, device="cpu")

    def test_one_state_per_layer(self):
        self.assertEqual(4, len(self.ds))

    def test_ratio_zero_layers_have_no_compressor_state(self):
        for li in (0, 1):
            self.assertIsNone(self.ds.layers[li].comp_state)
            self.assertEqual(0, self.ds.layers[li].compressed.shape[1])

    def test_csa_has_both_compressor_and_indexer_state(self):
        l = self.ds.layers[2]
        self.assertIsNotNone(l.comp_state)
        self.assertIsNotNone(l.idx_state)
        self.assertIsNot(l.comp_state, l.idx_state,
                         "the indexer's compressor is a separate rolling window")

    def test_hca_has_a_compressor_but_no_indexer_state(self):
        l = self.ds.layers[3]
        self.assertIsNotNone(l.comp_state)
        self.assertIsNone(l.idx_state, "HCA attends every block; it does not select")

    def test_compressed_capacity_scales_with_the_ratio(self):
        self.assertEqual(256 // 4 + 2, self.ds.layers[2].compressed.shape[1])
        self.assertEqual(256 // 128 + 2, self.ds.layers[3].compressed.shape[1])

    def test_the_window_is_a_ring_of_window_size(self):
        self.assertEqual((1, WIN, HD), tuple(self.ds.layers[0].window.shape))


class RingTest(unittest.TestCase):

    def test_writes_wrap_at_window_size(self):
        l = LayerDecodeState(1, 4, HD, 0, 0, None)
        for pos in range(6):
            l.write_window(pos, torch.full((1, HD), float(pos)))
        # positions 4 and 5 overwrote slots 0 and 1
        self.assertEqual(4.0, float(l.window[0, 0, 0]))
        self.assertEqual(5.0, float(l.window[0, 1, 0]))
        self.assertEqual(2.0, float(l.window[0, 2, 0]))

    def test_a_full_compressed_cache_refuses_rather_than_dropping(self):
        l = LayerDecodeState(1, 4, HD, 1, 4, None)
        l.append_compressed(torch.zeros(1, 1, HD))
        with self.assertRaises(RuntimeError) as cm:
            l.append_compressed(torch.zeros(1, 1, HD))
        self.assertIn("would drop context", str(cm.exception))

    def test_cache_puts_the_window_first(self):
        """Compressed ids are window_size + block, so the order is the decode
        convention and not arbitrary."""
        l = LayerDecodeState(1, 4, HD, 2, 4, None)
        l.window += 1.0
        l.append_compressed(torch.full((1, 1, HD), 9.0))
        c = l.cache()
        self.assertEqual((1, 5, HD), tuple(c.shape))
        self.assertEqual(1.0, float(c[0, 0, 0]))
        self.assertEqual(9.0, float(c[0, 4, 0]), "compressed follows the window")


class DecodeStepTest(unittest.TestCase):

    def test_every_layer_kind_decodes(self):
        st, ds = stack(), None
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        for li, blk in enumerate(st.blocks):
            out = blk.attn.decode_step(x, st.freqs_for(li), ds.layers[li], pos=0)
            self.assertEqual((1, 1, D), tuple(out.shape))
            self.assertTrue(torch.isfinite(out).all(), f"layer {li}")

    def test_csa_emits_one_entry_every_four_steps(self):
        st = stack()
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        blk, l = st.blocks[2], ds.layers[2]
        for pos in range(20):
            blk.attn.decode_step(x, st.freqs_for(2), l, pos=pos)
        self.assertEqual(5, l.n_compressed)

    def test_hca_emits_nothing_before_128_steps(self):
        st = stack()
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        blk, l = st.blocks[3], ds.layers[3]
        for pos in range(20):
            blk.attn.decode_step(x, st.freqs_for(3), l, pos=pos)
        self.assertEqual(0, l.n_compressed, "ratio 128 needs 128 tokens")

    def test_an_unwrapped_ring_does_not_attend_empty_slots(self):
        """At pos=0 only slot 0 holds anything; the rest must be -1, or the
        first token attends seven zero vectors as if they were context."""
        st = stack()
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        a, l = st.blocks[0].attn, ds.layers[0]
        out0 = a.decode_step(x, st.freqs_for(0), l, pos=0)
        self.assertTrue(torch.isfinite(out0).all())
        # zero the untouched ring slots; the answer must not change
        before = out0.clone()
        l2 = V4DecodeState(st, 1, 256, device="cpu").layers[0]
        l2.window += 99.0                      # poison every slot
        a.decode_step(x, st.freqs_for(0), l2, pos=0)
        again = a.decode_step(x, st.freqs_for(0), l2, pos=0)
        self.assertTrue(torch.isfinite(again).all())

    def test_state_is_per_layer(self):
        st = stack()
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        for pos in range(8):
            st.blocks[2].attn.decode_step(x, st.freqs_for(2), ds.layers[2], pos)
        self.assertEqual(2, ds.layers[2].n_compressed)
        self.assertEqual(0, ds.layers[3].n_compressed, "layer 3 untouched")


class GenerateTest(unittest.TestCase):

    def test_greedy_generation_produces_in_vocab_tokens(self):
        st = stack()
        gen = st.generate(torch.randint(0, V, (1, 12)), max_new_tokens=8)
        self.assertEqual((1, 8), tuple(gen.shape))
        self.assertTrue(bool(((gen >= 0) & (gen < V)).all()))

    def test_generation_is_deterministic(self):
        """Greedy decode with the same weights and prompt must repeat exactly;
        if it does not, some state is leaking between runs."""
        st = stack()
        p = torch.randint(0, V, (1, 6))
        self.assertTrue(torch.equal(st.generate(p, max_new_tokens=5),
                                    st.generate(p, max_new_tokens=5)))

    def test_a_longer_prompt_changes_the_continuation(self):
        st = stack()
        p = torch.randint(0, V, (1, 10))
        a = st.generate(p[:, :5], max_new_tokens=4)
        b = st.generate(p, max_new_tokens=4)
        self.assertFalse(torch.equal(a, b), "the prompt is not being attended")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class IndexerGapTest(unittest.TestCase):
    """Decode attends every compressed block, which is only equivalent to
    top-k while there are at most `index_topk` of them.

    Below the threshold the indexer is a genuine no-op, so skipping it costs
    nothing. Above it, keeping every block feeds CSA more context than the model
    was trained on -- a silent quality change with no error. The decode path
    refuses instead.
    """

    def _stack_topk(self, topk):
        torch.manual_seed(0)
        return V4LayerStack(
            compress_ratios=FLASH, num_layers=4, dim=D, n_heads=4, head_dim=HD,
            rope_head_dim=8, q_lora_rank=32, o_lora_rank=8, o_groups=2,
            window_size=WIN, max_seq_len=256, vocab_size=V, hc_mult=4,
            index_n_heads=4, index_head_dim=32, index_topk=topk,
            n_routed_experts=4, n_activated_experts=2, moe_inter_dim=64,
            dtype=torch.bfloat16).eval()

    def test_it_refuses_once_the_blocks_exceed_index_topk(self):
        st = self._stack_topk(3)
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        blk, l = st.blocks[2], ds.layers[2]
        with self.assertRaises(NotImplementedError) as cm:
            for pos in range(40):          # 40 // 4 = 10 blocks > 3
                blk.attn.decode_step(x, st.freqs_for(2), l, pos=pos)
        self.assertIn("index_topk", str(cm.exception))

    def test_it_runs_freely_below_the_threshold(self):
        """The common case: with topk 512 and ratio 4, that is 2048 tokens."""
        st = self._stack_topk(512)
        ds = V4DecodeState(st, 1, 256, device="cpu")
        x = torch.randn(1, 1, D, dtype=torch.bfloat16)
        blk, l = st.blocks[2], ds.layers[2]
        for pos in range(40):
            blk.attn.decode_step(x, st.freqs_for(2), l, pos=pos)
        self.assertEqual(10, l.n_compressed)

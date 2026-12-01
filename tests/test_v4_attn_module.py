"""2f: the V4 attention layer.

The layer has three variants in one stack (ratio 0 / 4 / 128) and several pieces
that are individually plausible but wrong. What is tested here is the behaviour
that distinguishes them:

  * **Causality.** Perturbing token t must not change the output at any position
    before t. This is the one property that catches an index-space mistake, and
    index space is the subtlest thing in the layer: during prefill, window ids
    are raw token positions and compressed ids start at `seqlen`; during decode,
    window ids are ring slots and compressed ids start at `window_size`. Using
    the decode offset in prefill reads window KV as if it were compressed, which
    produces finite, plausible, wrong numbers.

  * **The output de-rotation.** Value and key are the same latent, so the
    attended output still carries the key's rotation and must be conjugated back
    off. Omitting it, or rotating forward twice, both leave finite output.

  * **One KV head.** `wkv` is `dim -> head_dim` with no head axis. A per-head KV
    would multiply the cache cost by n_heads and is the default assumption of
    every other attention layer in the repo.

  * **The grouped low-rank output projection.** `wo_a` is contracted per group
    then `wo_b` mixes groups back. A dense `o_proj` has a different parameter
    count entirely.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_attention import (  # noqa: E402
    V4Attention,
    apply_rotary_emb,
    rms_normalize,
)

DIM, NH, HD, RD = 64, 4, 32, 8
QL, OL, OG, WIN = 16, 8, 2, 8
# index_head_dim must be a multiple of the FP4 block (32); real V4 uses 128.
IDX_D = 32


def freqs_cis(rd: int, s: int) -> torch.Tensor:
    t = torch.arange(s).float()
    inv = 1.0 / (10000 ** (torch.arange(0, rd, 2).float() / rd))
    return torch.polar(torch.ones(s, rd // 2), torch.outer(t, inv))


def layer(ratio: int, seed: int = 0, **kw) -> V4Attention:
    torch.manual_seed(seed)
    d = dict(layer_id=0, dim=DIM, n_heads=NH, head_dim=HD, rope_head_dim=RD,
             q_lora_rank=QL, o_lora_rank=OL, o_groups=OG, window_size=WIN,
             compress_ratio=ratio, max_seq_len=256,
             # A ratio-4 layer owns an indexer and so requires its geometry.
             index_n_heads=4, index_head_dim=IDX_D, index_topk=512)
    d.update(kw)
    return V4Attention(**d)


def n_blocks(s: int, ratio: int) -> int:
    return s // ratio if ratio else 0


def run(a: V4Attention, x: torch.Tensor, seed: int = 1):
    s = x.shape[1]
    nb = n_blocks(s, a.compress_ratio)
    kvc = None
    if nb:
        g = torch.Generator().manual_seed(seed)
        kvc = torch.randn(x.shape[0], nb, HD, generator=g)
    return a(x, freqs_cis(RD, s), kv_compressed=kvc)


class ShapeTest(unittest.TestCase):

    def test_all_three_ratios_run(self):
        for ratio in (0, 4, 128):
            out = run(layer(ratio), torch.randn(2, 16, DIM))
            self.assertEqual((2, 16, DIM), tuple(out.shape))
            self.assertTrue(torch.isfinite(out).all(), f"ratio={ratio}")

    def test_wkv_has_no_head_dimension(self):
        """One KV head is the whole reason per-token KV is 1152 B and not
        n_heads * 1152."""
        a = layer(4)
        self.assertEqual((HD, DIM), tuple(a.wkv.weight.shape))

    def test_the_output_projection_is_grouped_and_low_rank(self):
        a = layer(4)
        self.assertEqual((OG * OL, NH * HD // OG), tuple(a.wo_a.weight.shape))
        self.assertEqual((DIM, OG * OL), tuple(a.wo_b.weight.shape))
        dense = DIM * NH * HD
        grouped = a.wo_a.weight.numel() + a.wo_b.weight.numel()
        self.assertNotEqual(dense, grouped,
                            "grouped low-rank must not match a dense o_proj")

    def test_one_sink_logit_per_head(self):
        self.assertEqual((NH,), tuple(layer(4).attn_sink.shape))

    def test_head_dim_must_split_into_groups(self):
        with self.assertRaises(ValueError):
            V4Attention(0, DIM, NH, 3, 2, QL, OL, 4, WIN, 4, 256)


class CausalityTest(unittest.TestCase):
    """The property that catches an index-space error."""

    def _assert_causal(self, ratio):
        a = layer(ratio)
        torch.manual_seed(5)
        x = torch.randn(1, 12, DIM)
        # Compressed entries are supplied externally so the layer does NOT run
        # its own compressor here. That is deliberate: the compressor legitimately
        # depends on all of x, and its output feeds later positions, so letting it
        # run would mix its (correct) dependence into an assertion about the
        # ATTENTION's causality. Pre-supplying pins the compressed region and
        # isolates the index space, which is what this test is for.
        nb = n_blocks(12, ratio)
        kvc = torch.randn(1, nb, HD) if nb else None
        if kvc is None and ratio:
            kvc = torch.zeros(1, 0, HD)     # ratio-128 at s=12: no blocks yet
        f = freqs_cis(RD, 12)
        base = a(x, f, kv_compressed=kvc)
        t = 8
        x2 = x.clone()
        x2[0, t] += 5.0
        pert = a(x2, f, kv_compressed=kvc)
        diff = (base - pert).abs().amax(dim=-1)[0]
        for i in range(t):
            self.assertLess(diff[i].item(), 1e-5,
                            f"ratio={ratio}: perturbing token {t} changed "
                            f"position {i} by {diff[i].item():.3e}")

    def test_causal_at_ratio_zero(self):
        self._assert_causal(0)

    def test_causal_at_ratio_four(self):
        self._assert_causal(4)

    def test_causal_at_ratio_128(self):
        self._assert_causal(128)

    def test_the_perturbation_does_reach_later_positions(self):
        """Guards against a vacuous causality test: if nothing changed anywhere,
        the assertions above would pass on a broken layer."""
        a = layer(4)
        torch.manual_seed(6)
        x = torch.randn(1, 12, DIM)
        kvc = torch.randn(1, n_blocks(12, 4), HD)
        f = freqs_cis(RD, 12)
        base = a(x, f, kv_compressed=kvc)
        x2 = x.clone(); x2[0, 8] += 5.0
        pert = a(x2, f, kv_compressed=kvc)
        self.assertGreater((base[0, 8] - pert[0, 8]).abs().max().item(), 1e-3)


class OwnedSubmodulesTest(unittest.TestCase):
    """Which layers own a compressor and which own an indexer.

    The checkpoint settles this: 41 compressor sets and 21 indexer sets for
    Flash's 43 layers, so every compressing layer has a compressor and only the
    CSA ones have an indexer.
    """

    def test_ratio_zero_owns_neither(self):
        a = layer(0)
        self.assertIsNone(a.compressor)
        self.assertIsNone(a.indexer)

    def test_csa_owns_both(self):
        a = layer(4)
        self.assertIsNotNone(a.compressor)
        self.assertIsNotNone(a.indexer)

    def test_hca_owns_a_compressor_but_no_indexer(self):
        a = layer(128)
        self.assertIsNotNone(a.compressor)
        self.assertIsNone(a.indexer, "HCA attends every block; it does not select")

    def test_the_indexer_has_its_own_compressor_at_index_head_dim(self):
        """Not the attention compressor, and not sharing its weights -- the
        checkpoint carries both for the same layer."""
        a = layer(4)
        self.assertIsNot(a.compressor, a.indexer.compressor)
        self.assertEqual(HD, a.compressor.head_dim)
        self.assertEqual(IDX_D, a.indexer.compressor.head_dim)
        self.assertTrue(a.indexer.compressor.rotate, "the indexer's rotates")
        self.assertFalse(a.compressor.rotate, "the attention's does not")

    def test_a_csa_layer_without_indexer_geometry_is_refused(self):
        """Building it anyway yields an HCA layer wearing CSA's compression --
        it would attend every block and never select."""
        with self.assertRaises(ValueError) as cm:
            V4Attention(layer_id=0, dim=DIM, n_heads=NH, head_dim=HD,
                        rope_head_dim=RD, q_lora_rank=QL, o_lora_rank=OL,
                        o_groups=OG, window_size=WIN, compress_ratio=4,
                        max_seq_len=256)
        self.assertIn("lightning indexer", str(cm.exception))

    def test_hca_needs_no_indexer_geometry(self):
        V4Attention(layer_id=0, dim=DIM, n_heads=NH, head_dim=HD,
                    rope_head_dim=RD, q_lora_rank=QL, o_lora_rank=OL,
                    o_groups=OG, window_size=WIN, compress_ratio=128,
                    max_seq_len=256)

    def test_the_layer_compresses_by_itself_when_nothing_is_supplied(self):
        """The point of the wiring: the compressed region is PRODUCED from x."""
        a = layer(4)
        out = a(torch.randn(1, 16, DIM), freqs_cis(RD, 16))
        self.assertEqual((1, 16, DIM), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())


class RotaryTest(unittest.TestCase):

    def test_inverse_round_trips(self):
        x = torch.randn(1, 5, 4, RD)
        f = freqs_cis(RD, 5)
        self.assertTrue(torch.allclose(
            apply_rotary_emb(apply_rotary_emb(x, f), f, inverse=True), x, atol=1e-5))

    def test_inverse_is_not_the_same_as_forward(self):
        """If `inverse` were ignored the layer would still run."""
        x = torch.randn(1, 5, 4, RD)
        f = freqs_cis(RD, 5)
        self.assertFalse(torch.allclose(apply_rotary_emb(x, f),
                                        apply_rotary_emb(x, f, inverse=True),
                                        atol=1e-4))

    def test_position_zero_is_the_identity(self):
        """freqs_cis[0] is angle 0, so token 0 must be unrotated."""
        x = torch.randn(1, 1, 2, RD)
        self.assertTrue(torch.allclose(apply_rotary_emb(x, freqs_cis(RD, 1)),
                                       x, atol=1e-5))

    def test_odd_rotary_dim_is_refused(self):
        with self.assertRaises(ValueError):
            apply_rotary_emb(torch.randn(1, 2, 3), freqs_cis(4, 2))

    def test_rms_normalize_is_unweighted(self):
        """The post-wq_b normalisation has no learned scale; a module with one
        would add parameters the checkpoint does not carry."""
        x = torch.randn(2, 3, 8) * 10
        y = rms_normalize(x, 1e-6)
        rms = y.float().square().mean(-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))


class IndexSpaceTest(unittest.TestCase):
    """Prefill and decode place the compressed region at different offsets."""

    def test_prefill_offsets_compressed_ids_by_seqlen(self):
        a = layer(4)
        s = 16
        idxs = a.index_lists(seqlen=s, start_pos=0, kv_len=s)
        self.assertEqual(WIN + s // 4, idxs.shape[-1])
        comp = idxs[:, WIN:]
        self.assertTrue(bool((comp[comp >= 0] >= s).all()),
                        "compressed ids must start at seqlen during prefill")

    def test_decode_offsets_compressed_ids_by_window_size(self):
        a = layer(4)
        idxs = a.index_lists(seqlen=1, start_pos=40, kv_len=WIN)
        comp = idxs[:, WIN:]
        self.assertTrue(bool((comp[comp >= 0] >= WIN).all()),
                        "compressed ids must start at window_size during decode")

    def test_a_ratio_zero_layer_has_only_window_ids(self):
        a = layer(0)
        idxs = a.index_lists(seqlen=16, start_pos=0, kv_len=16)
        self.assertEqual(WIN, idxs.shape[-1], "no compressed region on ratio 0")

    def test_supplied_compress_idxs_are_used_verbatim(self):
        """A CSA layer gets its ids from the 2e indexer, not from 'every block'."""
        a = layer(4)
        mine = torch.full((16, 3), 99)
        idxs = a.index_lists(seqlen=16, start_pos=0, kv_len=16, compress_idxs=mine)
        self.assertTrue(bool((idxs[:, WIN:] == 99).all()))


if __name__ == "__main__":
    unittest.main(verbosity=2)

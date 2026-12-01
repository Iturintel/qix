"""DeepSeek-V4.1's compressed entries and index keys on V4's index-query kernel
( row 5), on CPU.

* The E4M3-scale FP4 round trip the kernel runs (`_fp4_round_trip_e4m3`), written in
  torch in the kernel's order, bit-equal to `fp4_act_quant_e4m3` on random rows and
  the edge cases: a group's amax exactly on the e4m3 grid, between two grid points,
  all-zero groups, groups under the 6 * 2^-9 floor, values on e2m1 midpoints.
* The scatter's flat ids (`blk * per + off`) are the rows the runner's `index_put`
  addressed, trash block included.
* On CPU every call takes the chain, whatever the flag says, with the new keyword
  arguments present (the paged tests' bit-equal checks rely on it).
The kernels run in test_deepseek_v41_compress_fused_gpu.py.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.models.deepseek_v4_quant import fp4_act_quant_e4m3, round_to_e2m1  # noqa: E402
from tnd.models.deepseek_v41_model import compress_fused  # noqa: E402


def e4m3_round_trip_torch(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """`_fp4_round_trip_e4m3` in torch, in the kernel's order."""
    n = x.shape[-1]
    xb = x.float().reshape(*x.shape[:-1], n // block, block)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=6.0 * 2.0 ** -9)
    scale = (amax * (1.0 / 6.0)).to(torch.float8_e4m3fn).float()
    v = (xb / scale).clamp(-6.0, 6.0)
    q = round_to_e2m1(v)
    return (q * scale).reshape(x.shape).to(x.dtype)


class E4M3RoundTripTwin(unittest.TestCase):
    def test_random_rows(self):
        g = torch.Generator().manual_seed(1)
        for T, scale in ((1, 1.0), (33, 0.01), (300, 40.0)):
            x = (torch.randn(T, 512, generator=g) * scale).to(torch.bfloat16)
            self.assertTrue(torch.equal(e4m3_round_trip_torch(x), fp4_act_quant_e4m3(x, 16)), f"T={T}")

    def test_edge_groups(self):
        rows = []
        # amax exactly on the e4m3 grid (6 * 2^k), just above and just below it,
        # all zero, under the floor, and lanes on e2m1 midpoints
        for v in (6.0 * 2.0 ** -3, 6.0 * 2.0 ** 2, 6.0 * 2.0 ** 2 * (1 + 2 ** -6), 6.0 * 2.0 ** 2 * (1 - 2 ** -6),
                  0.0, 6.0 * 2.0 ** -12, 2.5, 0.75):
            r = torch.full((512,), v)
            r[1::2] = -v
            r[2::4] = v * 0.5
            rows.append(r)
        x = torch.stack(rows).to(torch.bfloat16)
        self.assertTrue(torch.equal(e4m3_round_trip_torch(x), fp4_act_quant_e4m3(x, 16)))

    def test_scale_is_not_a_power_of_two(self):
        """The E4M3 scale differs from the power-of-two scale `fp4_act_quant` uses."""
        from tnd.models.deepseek_v4_quant import fp4_act_quant
        g = torch.Generator().manual_seed(2)
        x = torch.randn(64, 512, generator=g).to(torch.bfloat16)
        self.assertFalse(torch.equal(fp4_act_quant_e4m3(x, 16), fp4_act_quant(x, 16)))


class ScatterAddressesTest(unittest.TestCase):
    def test_flat_ids_are_the_index_put_rows(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        r = V41PagedRunner(eager, num_blocks=24, block_size=16)
        layer = next(l for l in r.comp)
        arena = r.comp[layer]
        ratio = next(x.ratio for x in eager.roles if x.layer == layer)
        bt = torch.tensor([[5, 9, 2, 7], [1, 3, 14, 4], [10, 12, 15, 16]], dtype=torch.int32)
        ent = torch.tensor([3, 9, 1])
        keep = torch.tensor([True, False, True])
        eb, eo = r._decode_addr(bt, ent, keep, ratio)
        flat = eb * arena.shape[1] + eo
        rows = torch.randn(3, arena.shape[-1]).to(arena.dtype)
        a = arena.clone()
        a[eb, eo] = rows
        b = arena.clone()
        b.view(-1, arena.shape[-1])[flat] = rows
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(int(eb[1]), r.trash_block, "a dropped row goes to the trash block")


class FlagAndChainTest(unittest.TestCase):
    def test_off_on_cpu(self):
        x = torch.zeros(2, 4, dtype=torch.bfloat16)
        self.assertFalse(compress_fused(x, torch.zeros(2, dtype=torch.long)))
        self.assertFalse(compress_fused(x, None))

    def test_chain_with_the_new_arguments(self):
        from test_deepseek_v41_model import _pair
        _, args, _, eager = _pair()
        blk = next(b for b in eager.layers if b.attn.compressor is not None and b.attn.indexer is not None
                   and b.attn.indexer.owns_keys)
        a, ix = blk.attn, blk.attn.indexer
        g = torch.Generator().manual_seed(3)
        lat = torch.randn(1, 5, a.head_dim, generator=g).to(torch.bfloat16)
        pos = torch.arange(5) * blk.role.ratio
        f = eager.freqs_compressed[pos]
        with torch.inference_mode():
            self.assertTrue(torch.equal(a.cache_entries(lat, f),
                                        a.cache_entries(lat, f, positions=pos, table=eager.freqs_compressed)))
            self.assertTrue(torch.equal(ix.keys(lat, f),
                                        ix.keys(lat, f, positions=pos, table=eager.freqs_compressed)))


if __name__ == "__main__":
    unittest.main()

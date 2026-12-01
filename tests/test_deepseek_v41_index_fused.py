"""DeepSeek-V4.1's index score on V4's fused kernels
kernels row 3), on CPU.

* `V41Indexer.score_twin` writes the kernels' rounding points out in torch (the dot
  rounded to bf16, the weighted product rounded to bf16, the head sum in fp32 rounded
  once). It must equal the reference `_score_slice` bit for bit, which is the claim
  that those are the reference's own rounding points.
* The decode road's flat ids (`blk * per + off` from `_entry_addr`, -1 past a row's
  end) address the same arena rows `_gather_entries` copies.
* The flag, and the chain untouched on CPU (the paged tests' bit-equal checks rely on it).
The kernels run in test_deepseek_v41_index_fused_gpu.py.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.models.deepseek_v41_layers import V41Indexer  # noqa: E402
from tnd.models.deepseek_v41_model import index_fused  # noqa: E402


class TwinIsTheReferenceRounding(unittest.TestCase):
    def test_bit_equal_on_random_scores(self):
        g = torch.Generator().manual_seed(3)
        for B, S, H, D, T in ((1, 5, 32, 128, 300), (4, 1, 32, 128, 1000), (1, 64, 4, 32, 17)):
            with self.subTest(B=B, S=S, T=T):
                q = torch.randn(B, S, H, D, generator=g).to(torch.bfloat16)
                k = torch.randn(B, T, D, generator=g).to(torch.bfloat16)
                w = (torch.randn(B, S, H, generator=g) * 0.1).to(torch.bfloat16)
                want = V41Indexer._score_slice(q, w, k)
                got = V41Indexer.score_twin(q, w, k)
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(got, want))


class FlatIdsAddressTheGatheredEntries(unittest.TestCase):
    def test_flat_ids_equal_the_gather(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        r = V41PagedRunner(eager, num_blocks=24, block_size=16)
        layer = next(l for l in r.keys)                               # an index-key arena [nb, per, D]
        arena = r.keys[layer]
        ratio = next(x.ratio for x in eager.roles if x.layer == layer)
        g = torch.Generator().manual_seed(1)
        arena.copy_(torch.randn(arena.shape, generator=g).to(arena.dtype))
        bt = torch.tensor([[5, 9, 2, 7], [1, 3, 14, 4], [10, 12, 15, 16]], dtype=torch.int32)
        n_ent = torch.tensor([7, 2, 11])
        width = 12
        B = bt.shape[0]
        e = torch.arange(width).expand(B, width)
        e = torch.where(e < n_ent.view(B, 1), e, torch.full_like(e, -1))
        blk, off = r._entry_addr(bt, e, ratio)
        flat = torch.where(e >= 0, blk * arena.shape[1] + off, torch.full_like(blk, -1))
        gathered = r._gather_entries(arena, bt, n_ent, width, ratio)
        flat_rows = arena.view(-1, arena.shape[-1])[flat.clamp(min=0)]
        for b in range(B):
            n = int(n_ent[b])
            self.assertTrue(torch.equal(flat_rows[b, :n], gathered[b, :n]), f"row {b}")
            self.assertTrue((flat[b, n:] == -1).all())


class FlagTest(unittest.TestCase):
    def test_off_on_cpu_and_by_flag(self):
        x = torch.zeros(2, dtype=torch.bfloat16)
        self.assertFalse(index_fused(x))
        with unittest.mock.patch.dict(os.environ, {"TND_V41_INDEX_FUSED": "0"}):
            self.assertFalse(index_fused(x))


if __name__ == "__main__":
    unittest.main()

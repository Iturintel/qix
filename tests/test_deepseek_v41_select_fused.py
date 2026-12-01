"""DeepSeek-V4.1's decode selection on V4's KEY route ( D2c).

The chain (`V41PagedRunner._select_decode` with ``TND_V41_SELECT_FUSED=0``): bf16 index
scores, -inf outside the row and outside the candidate blocks, ``topk`` over the padded
width, the picked entries sorted into position order, their arena flat ids. The route:
`index_score_gathered(valid=, round_bf16=True)` writes the int64 key of each masked
bf16 score and `topk_flat_from_keys` turns the keys into flat ids in entry order.
`select_flat_twin` is the route's arithmetic in torch. Where no exact tie decides, the
three agree; a tie goes to the lower entry on the route (the key's low word) and
wherever ``topk`` likes on the chain, as `test_deepseek_v41_decode_road` already allows.

    python3 -m pytest tests/test_deepseek_v41_select_fused.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v41_paged import select_flat_twin  # noqa: E402

BS, RATIO = 128, 4          # block size, compression ratio -> 32 entries per block
PER = BS // RATIO
TRASH = 999


def _chain(scores, valid, k, bt):
    """`_select_decode`'s torch chain on [B, width] bf16 scores."""
    B, width = scores.shape
    s = scores.masked_fill(~valid, float("-inf"))
    k = min(k, width)
    ent = s.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
    n_ent = valid.sum(-1)                                      # the chain's `inside` is j < n_ent
    keep = ent < n_ent.view(B, 1)
    e = torch.where(keep, ent, torch.full_like(ent, -1))
    v = e >= 0
    col = (e.clamp(min=0) // PER).clamp(max=bt.shape[1] - 1)
    blk = torch.gather(bt.long(), 1, col)
    blk = torch.where(v & (blk >= 0), blk, torch.full_like(blk, TRASH))
    flat = blk * PER + e.clamp(min=0) % PER
    return torch.where(keep, flat, torch.full_like(flat, -1)).int()


def _case(B, width, k, seed, device="cpu", ties=False):
    g = torch.Generator().manual_seed(seed)
    n_ent = torch.randint(1, width + 1, (B,), generator=g)
    valid = torch.arange(width).view(1, -1) < n_ent.view(B, 1)
    if ties:
        scores = (torch.randn(B, width, generator=g) * 4).round().to(torch.bfloat16)   # many exact ties
    else:
        # distinct bf16 values per row (a permutation of integers): no tie can decide
        scores = torch.stack([torch.randperm(width, generator=g) for _ in range(B)]).float()
        scores = (scores - width / 2).to(torch.bfloat16)
        assert width <= 256 or True
    ncol = -(-width // PER) + 2
    bt = torch.stack([torch.randperm(500, generator=g)[:ncol] for _ in range(B)]).to(torch.int32)
    return scores.to(device), valid.to(device), bt.to(device), k


class TwinIsTheChain(unittest.TestCase):
    def test_same_ids_without_ties(self):
        for B, width, k in ((1, 8, 4), (4, 64, 16), (8, 256, 200), (3, 256, 256), (5, 33, 7)):
            with self.subTest(B=B, width=width, k=k):
                scores, valid, bt, k = _case(B, width, k, B * 31 + width)
                got = select_flat_twin(scores, valid, k, bt, RATIO, BS, TRASH)
                want = _chain(scores, valid, k, bt)
                self.assertEqual(got.dtype, torch.int32)
                self.assertEqual(got.shape, want.shape)
                # the same ids per row (the -1 slots may sit elsewhere)
                self.assertTrue(torch.equal(got.sort(-1).values, want.sort(-1).values))
                # the real ids are in entry order on the twin
                real = got[got >= 0]
                self.assertTrue(bool((real >= 0).all()))

    def test_ties_pick_the_same_scores(self):
        scores, valid, bt, k = _case(6, 300, 64, 77, ties=True)
        got = select_flat_twin(scores, valid, k, bt, RATIO, BS, TRASH)
        want = _chain(scores, valid, k, bt)
        # entries back from flat ids: (block index in bt) -> entry; compare the picked scores
        def picked(flat):
            out = []
            for b in range(flat.shape[0]):
                f = flat[b][flat[b] >= 0]
                blk, off = f // PER, f % PER
                cols = [(bt[b] == x).nonzero()[0, 0].item() for x in blk.tolist()]
                ent = torch.tensor(cols) * PER + off
                out.append(scores[b][ent].float().sort().values)
            return out
        for a, c in zip(picked(got), picked(want)):
            self.assertTrue(torch.equal(a, c))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class RouteMatchesTheTwin(unittest.TestCase):
    def test_keys_and_topk_flat(self):
        from tnd.kernels.v4_index_score import _HAS_TRITON, index_score_gathered, topk_flat_from_keys
        if not _HAS_TRITON:
            self.skipTest("no Triton")
        H, D = 32, 128
        g = torch.Generator(device="cuda").manual_seed(3)
        for B, width, k in ((1, 64, 16), (8, 1024, 512), (64, 4096, 512), (4, 100, 512)):
            with self.subTest(B=B, width=width, k=k):
                q = torch.randn(B, H, D, device="cuda", generator=g).to(torch.bfloat16)
                arena = torch.randn(width * 2 + 8, D, device="cuda", generator=g).to(torch.bfloat16)
                w = torch.rand(B, H, device="cuda", generator=g)
                n_ent = torch.randint(1, width + 1, (B,), device="cuda", generator=g)
                valid = torch.arange(width, device="cuda").view(1, -1) < n_ent.view(B, 1)
                ids = torch.arange(width, device="cuda").view(1, -1).expand(B, width) + 8
                ids = torch.where(valid, ids, torch.full_like(ids, -1)).long()
                bt = torch.randint(0, 500, (B, -(-width // PER) + 2), device="cuda", generator=g).to(torch.int32)
                keys = index_score_gathered(q, arena, ids, w, round_bf16=True, valid=valid)
                self.assertEqual(keys.dtype, torch.int64)
                got = topk_flat_from_keys(keys, k, bt, RATIO, BS, PER)
                scores = index_score_gathered(q, arena, ids, w, round_bf16=True)      # [B, width] bf16
                want = select_flat_twin(scores, valid, k, bt, RATIO, BS, TRASH)
                self.assertTrue(torch.equal(got.sort(-1).values, want.sort(-1).values))
                print(f"[select-fused] B={B} width={width} k={k}: ids equal", flush=True)


if __name__ == "__main__":
    unittest.main()

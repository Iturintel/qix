"""`tnd.kernels.v4_index_score_tc.index_score_decode_tc`: the selecting decode step's
score on tcgen05 against the Triton kernel it replaces (`index_score_gathered` with
``valid``), on V4's fp4-grid values.

What is pinned, per row: the same ``-inf`` cells (``j >= n_vis``, the row's tail, a
row with nothing visible, a row past the lane width); the same scores up to the fp32
summation order; the same top-512 flat ids from `topk_flat_from_keys`; and the same
keys when replayed from a CUDA graph. Skipped below sm_100.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

H, D = 64, 128
_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]


def _tc_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels.v4_index_score_tc import tc_supported
    return tc_supported(torch.cuda.current_device())


def _fp4_like(*shape, gen):
    """e2m1 values times a power-of-two scale per 32: what V4's indexer stores."""
    g = torch.tensor(_GRID, device="cuda")
    v = g[torch.randint(0, 16, shape, device="cuda", generator=gen)]
    sc = torch.exp2(torch.randint(-4, 1, (*shape[:-1], shape[-1] // 32, 1), device="cuda",
                                  generator=gen).float())
    return (v.reshape(*shape[:-1], shape[-1] // 32, 32) * sc).reshape(shape).to(torch.bfloat16)


def _score(key):
    hi = (key >> 32).to(torch.int32)
    return torch.where(hi < 0, hi ^ 0x7FFFFFFF, hi).view(torch.float32)


@unittest.skipUnless(_tc_ok(), "needs an sm_100+ GPU and Gluon")
class DecodeTcScoreTest(unittest.TestCase):
    def _case(self, B, Kc, n_vis, seed=0):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        N = 32 * 4096
        E = _fp4_like(N, D, gen=gen)
        q = _fp4_like(B, H, D, gen=gen)
        hw = torch.randn(B, H, device="cuda", generator=gen) * 0.05
        base = torch.randint(0, N // 32, (B, Kc // 32), device="cuda", generator=gen) * 32
        ids = (base[:, :, None] + torch.arange(32, device="cuda")).reshape(B, Kc)   # a block = 32 entries
        nv = torch.tensor(n_vis, device="cuda", dtype=torch.long)
        valid = torch.arange(Kc, device="cuda")[None, :] < nv[:, None]
        return q, E, ids, nv, hw, valid

    def _check(self, B, Kc, n_vis):
        from tnd.kernels.v4_index_score import index_score_gathered, topk_flat_from_keys
        from tnd.kernels.v4_index_score_tc import index_score_decode_tc
        q, E, ids, nv, hw, valid = self._case(B, Kc, n_vis)
        old = index_score_gathered(q, E, ids, hw, valid=valid)
        new = index_score_decode_tc(q, E, ids, nv, hw)
        so, sn = _score(old), _score(new)
        self.assertTrue(torch.equal(torch.isinf(so), torch.isinf(sn)), "different -inf cells")
        self.assertTrue(torch.equal(torch.isinf(sn), ~valid), "-inf off the invisible entries")
        fin = torch.isfinite(so)
        if fin.any():
            scale = so.abs().where(fin, torch.zeros_like(so)).amax(-1, keepdim=True).clamp(min=1e-30)
            err = ((so - sn).abs() / scale)[fin].max().item()
            self.assertLess(err, 1e-5)
        bt = torch.arange(Kc * 4 // 128 + 1, device="cuda", dtype=torch.int32).repeat(B, 1)
        a = topk_flat_from_keys(old, 512, bt, 4, 128, 32)
        b = topk_flat_from_keys(new, 512, bt, 4, 128, 32)
        self.assertTrue(torch.equal(a.sort(-1).values, b.sort(-1).values), "top-512 ids differ")

    def test_rows_of_every_kind(self):
        # nothing visible, one entry, a partial tile, whole tiles, past the lane width
        self._check(6, 4096, [0, 1, 300, 2816, 4096, 5000])

    def test_decode_batches(self):
        for B in (1, 16, 64, 128):
            gen = torch.Generator().manual_seed(B)
            nv = torch.randint(2200, 3500, (B,), generator=gen).tolist()
            with self.subTest(B=B):
                self._check(B, 4096, nv)

    def test_wide_lane_score_equals_the_gather_kernel(self):
        """``as_key=False`` ( row G1): the masked fp32
        score of a lane wider than 16,384 entries, as `topk_flat_wide` reads it. 4 rows
        at ~200k tokens of context (51,200 entries) in a 65,536-entry graph lane, a row
        with nothing visible, a row past the lane width."""
        from tnd.kernels.v4_index_score import index_score_gathered, topk_flat_wide
        from tnd.kernels.v4_index_score_tc import index_score_decode_tc
        Kc = 65536
        q, E, ids, nv, hw, valid = self._case(6, Kc, [51200, 51199, 16385, 0, 65536, 70000])
        old = index_score_gathered(q, E, ids, hw, valid=valid, as_key=False)
        new = index_score_decode_tc(q, E, ids, nv, hw, as_key=False)
        self.assertEqual(torch.float32, new.dtype)
        self.assertTrue(torch.equal(torch.isneginf(old), torch.isneginf(new)), "different -inf cells")
        self.assertTrue(torch.equal(torch.isneginf(new), ~valid), "-inf off the invisible entries")
        self.assertFalse(bool((new == 0).logical_and(torch.signbit(new)).any()), "-0.0 not folded")
        fin = torch.isfinite(old)
        scale = old.abs().where(fin, torch.zeros_like(old)).amax(-1, keepdim=True).clamp(min=1e-30)
        self.assertLess(((old - new).abs() / scale)[fin].max().item(), 1e-5)
        bt = torch.arange(Kc * 4 // 128 + 1, device="cuda", dtype=torch.int32).repeat(6, 1)
        a = topk_flat_wide(old, 512, bt, 4, 128, 32)
        b = topk_flat_wide(new, 512, bt, 4, 128, 32)
        # fp32 summation order only: a swap may sit at the 512th score, nowhere else
        for r in range(6):
            diff = set(a[r].tolist()) ^ set(b[r].tolist())
            self.assertLessEqual(len(diff), 4, f"row {r}: {len(diff)} ids differ")

    def test_replays_from_a_cuda_graph(self):
        from tnd.kernels.v4_index_score_tc import index_score_decode_tc
        q, E, ids, nv, hw, _ = self._case(32, 4096, [2900] * 32)
        ref = index_score_decode_tc(q, E, ids, nv, hw)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            index_score_decode_tc(q, E, ids, nv, hw)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = index_score_decode_tc(q, E, ids, nv, hw)
        nv.copy_(torch.full_like(nv, 1000))
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.isinf(_score(out)[:, 1000:]).all(), "the replay read the old n_vis")
        nv.copy_(torch.full_like(nv, 2900))
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, ref))


if __name__ == "__main__":
    unittest.main()

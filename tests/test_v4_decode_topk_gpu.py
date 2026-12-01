"""The decode cluster top-k on a GPU (row G3)
`topk_flat_cluster` (``tnd_paged::v4_decode_topk``, one launch) against the chain it
replaces, FlashInfer's radix ``top_k`` + `_order_flat_kernel` (`topk_flat_wide` with
``TND_V4_DECODE_TOPK=flashinfer``), and against a torch reference of the contract.

The contract: per row, the k entries with the largest scores among the first ``n_vis``,
ties to the lower entry, ``-0.0`` equal to ``+0.0``, in entry order, as int32 flat ids
``bt[b, e * ratio / block_size] * epb + e % epb``; ``-1`` where the pick's score is
infinite or its block is past the table. Pinned, for every cluster size the device holds,
fp32 and bf16 scores, 1 / 4 / 16 rows, lanes of 32,768 / 65,536 / 135,168 entries (past
the 131,072-entry bitmap: the bitonic order):
  * distinct scores; heavy exact ties (the k-th score tied); all +-0.0 with a few tiny
    values; +-inf among the scores; NaN rows (rank 0 selects alone); fewer visible
    entries than k; a block table shorter than the lane;
  * ``n_vis`` None reads the whole (masked) row;
  * a CUDA-graph capture with PDL replays equal to eager.
Needs sm_90+ and a build with the op; skips otherwise.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

CUDA = torch.cuda.is_available()
K = 512


def _ready():
    if not CUDA or torch.cuda.get_device_capability(0)[0] < 9:
        return False
    from tnd.kernels.v4_index_score import _decode_topk_ready
    return _decode_topk_ready(torch.device("cuda", 0))


def _order_key(x):
    b = x.float().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    b = torch.where(b == 0x80000000, torch.zeros_like(b), b)
    return torch.where(b >= 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)


def _reference(score, n_vis, k, bt, ratio, bs, epb):
    """The contract in torch, row by row."""
    B, Kc = score.shape
    out = torch.full((B, k), -1, dtype=torch.int32, device=score.device)
    e = torch.arange(Kc, device=score.device)
    for b in range(B):
        n = Kc if n_vis is None else int(min(max(int(n_vis[b]), 0), Kc))
        if n <= k:
            sel = e[:k]
        else:
            comb = _order_key(score[b]) * (1 << 25) + ((1 << 24) - 1 - e)
            comb = torch.where(e < n, comb, torch.full_like(comb, -1))
            sel = comb.topk(k).indices.sort().values
        bi = sel * ratio // bs
        ok = (sel < n) & ~torch.isinf(score[b, sel].float()) & (bi < bt.shape[1])
        flat = bt[b, bi.clamp(max=bt.shape[1] - 1)].long() * epb + sel % epb
        out[b] = torch.where(ok, flat, torch.full_like(flat, -1)).to(torch.int32)
    return out


def _rows(B, Kc, kind, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    s = torch.randn(B, Kc, device="cuda", generator=g)
    n_vis = torch.randint(Kc // 2, Kc + 1, (B,), device="cuda", generator=g)
    if kind == "ties":
        s = (s * 4).round() / 4
    elif kind == "zeros":
        s = torch.where(torch.rand(B, Kc, device="cuda", generator=g) < 0.5, torch.zeros_like(s), -torch.zeros_like(s))
        s[:, 5::301] = 1e-30
        s[:, 7::303] = -1e-30
    elif kind == "inf":
        s[:, 3::5] = float("-inf")
        s[:, 4::1000] = float("inf")
    elif kind == "nan":
        s[:, 11::777] = float("nan")
    elif kind == "fewvis":
        n_vis = torch.randint(0, K + 3, (B,), device="cuda", generator=g)
    return s.to(dtype), n_vis


@unittest.skipUnless(_ready(), "needs sm_90+ and a build with tnd_paged::v4_decode_topk")
class DecodeTopkGpuTest(unittest.TestCase):
    def setUp(self):
        from tnd.kernels import v4_index_score as V
        self.V = V
        self.held = [c for c, n in V._DECODE_TOPK_READY[0].items() if n > 0]

    def _table(self, B, Kc, short=3):
        cols = Kc * 4 // 128
        bt = torch.randperm(4 * B * cols, device="cuda")[: B * cols].view(B, cols).to(torch.int32)
        return bt[:, : cols - short].contiguous()

    def test_ids_equal_the_reference_for_every_cluster_size(self):
        sizes = sorted(self.held)
        for dtype in (torch.float32, torch.bfloat16):
            for B, Kc in ((1, 65536), (4, 65536), (16, 32768), (2, 135168)):
                for kind in ("randn", "ties", "zeros", "inf", "nan", "fewvis"):
                    s, nv = _rows(B, Kc, kind, dtype, seed=B + Kc)
                    bt = self._table(B, Kc)
                    want = _reference(s, nv, K, bt, 4, 128, 32)
                    for C in sizes:
                        with self.subTest(dtype=dtype, B=B, Kc=Kc, kind=kind, C=C), \
                                mock.patch.dict(os.environ, {"TND_V4_DECODE_TOPK_CLUSTER": str(C)}):
                            got = self.V.topk_flat_cluster(s, K, bt, 4, 128, 32, n_vis=nv)
                            self.assertTrue(torch.equal(got, want),
                                            f"{int((got != want).sum())} slots differ")

    def test_equal_to_flashinfers_chain_on_the_masked_row(self):
        # the route it replaces: masked score, FlashInfer top_k + _order_flat_kernel
        for dtype in (torch.float32, torch.bfloat16):
            s, nv = _rows(4, 65536, "ties", dtype, seed=7)
            masked = s.masked_fill(torch.arange(65536, device="cuda")[None] >= nv[:, None], float("-inf"))
            masked = masked.masked_fill(masked == 0, 0.0)
            bt = self._table(4, 65536, short=0)
            with mock.patch.dict(os.environ, {"TND_V4_DECODE_TOPK": "flashinfer"}):
                want = self.V.topk_flat_wide(masked, K, bt, 4, 128, 32)
            with mock.patch.dict(os.environ, {"TND_V4_DECODE_TOPK": "cluster"}):
                got_nv = self.V.topk_flat_wide(s, K, bt, 4, 128, 32, n_vis=nv)
                got_masked = self.V.topk_flat_wide(masked, K, bt, 4, 128, 32)
            self.assertTrue(torch.equal(got_nv, want))
            self.assertTrue(torch.equal(got_masked, want))

    def test_graph_replay_with_pdl_equals_eager(self):
        from tnd.kernels import pdl
        s, nv = _rows(4, 65536, "randn", torch.float32, seed=3)
        bt = self._table(4, 65536)
        with mock.patch.dict(os.environ, {"TND_PDL": "1"}):
            pdl.reset()
            try:
                x = s.clone()
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    self.V.topk_flat_cluster(x * 1.0, K, bt, 4, 128, 32, n_vis=nv)
                torch.cuda.current_stream().wait_stream(warm)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = self.V.topk_flat_cluster(x * 1.0, K, bt, 4, 128, 32, n_vis=nv)
                for seed in (11, 12):
                    x.copy_(_rows(4, 65536, "randn", torch.float32, seed)[0])
                    g.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, _reference(x, nv, K, bt, 4, 128, 32)))
            finally:
                pdl.reset()


if __name__ == "__main__":
    unittest.main()

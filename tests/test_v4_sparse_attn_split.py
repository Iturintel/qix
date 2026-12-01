"""Split-K sparse attention over two tables: the torch twin equals the existing
`sparse_attn` on the concatenated table, and (on a GPU) the kernel equals the
twin for every split count.

The first fused kernel (v65) lost 3.1x at batch 1 for want of programs. This one
splits the key tiles across programs and merges partials, so the composition law
the tests hold is

    merge . attend_split  ==  attend_torch      for every number of splits,

and `attend_torch` on (table1, idx1, table2, idx2) equals the shipped
`v4_sparse_attn.sparse_attn(q, cat(table1, table2), sink, cat(idx1, idx2 + N1))`.
That second equality is what lets the decode path stop building the
concatenation: same function, no copy.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_sparse_attn import sparse_attn  # noqa: E402
from tnd.kernels.v4_sparse_attn_split import (  # noqa: E402
    HAVE_TRITON, choose_splits, sparse_attn_2src, sparse_attn_2src_torch,
)

GPU = torch.cuda.is_available() and HAVE_TRITON


def _case(T, H, D, N1, K1, N2, K2, device="cpu", seed=0, p_invalid=0.3, all_invalid_rows=()):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, H, D, generator=g).to(torch.bfloat16).to(device)
    t1 = torch.randn(N1, D, generator=g).to(torch.bfloat16).to(device)
    t2 = torch.randn(N2, D, generator=g).to(torch.bfloat16).to(device) if N2 else None
    i1 = torch.randint(0, N1, (T, K1), generator=g)
    i1[torch.rand(T, K1, generator=g) < p_invalid] = -1
    i2 = None
    if N2:
        i2 = torch.randint(0, N2, (T, K2), generator=g)
        i2[torch.rand(T, K2, generator=g) < p_invalid] = -1
    for r in all_invalid_rows:
        i1[r] = -1
        if i2 is not None:
            i2[r] = -1
    sink = torch.randn(H, generator=g).to(device)
    return q, t1, i1.to(device), t2, (i2.to(device) if i2 is not None else None), sink


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


class TwinTest(unittest.TestCase):
    """The torch twin against the shipped single-table path."""

    def test_two_tables_equal_one_concatenated_table(self):
        q, t1, i1, t2, i2, sink = _case(6, 8, 64, 40, 10, 24, 7, all_invalid_rows=(2,))
        got = sparse_attn_2src_torch(q, t1, i1, t2, i2, sink, 64 ** -0.5)
        cat_tab = torch.cat([t1, t2], 0).unsqueeze(0)
        cat_idx = torch.cat([i1, torch.where(i2 >= 0, i2 + t1.shape[0], i2)], 1).unsqueeze(0)
        want = sparse_attn(q.unsqueeze(0), cat_tab, sink, cat_idx, 64 ** -0.5)[0]
        # the twin rounds p to bf16 before the value product (the reference
        # kernel does); the shipped torch path keeps p fp32 -- so bf16-level
        self.assertLess(rel(got, want), 2e-2)
        self.assertTrue(bool((got[2] == 0).all()), "an all -1 row attends nothing")

    def test_second_table_optional(self):
        q, t1, i1, _, _, sink = _case(4, 8, 64, 40, 10, 0, 0)
        got = sparse_attn_2src_torch(q, t1, i1, None, None, sink, 64 ** -0.5)
        want = sparse_attn(q.unsqueeze(0), t1.unsqueeze(0), sink, i1.unsqueeze(0), 64 ** -0.5)[0]
        self.assertLess(rel(got, want), 2e-2)

    def test_the_split_heuristic(self):
        # batch 1, 4 head groups, 10 tiles, 148 SMs: split every tile
        self.assertEqual(10, choose_splits(1, 4, 10, 148))
        # batch 32: 128 programs -> 3 splits reaches ~2 per SM
        self.assertEqual(3, choose_splits(32, 4, 10, 148))
        # prefill: already full, no partials
        self.assertEqual(1, choose_splits(8192, 4, 10, 148))
        self.assertEqual(1, choose_splits(1, 4, 1, 148))


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class KernelTest(unittest.TestCase):
    """The kernel against the twin, on the shapes decode and prefill use."""

    def _check(self, T, H, D, N1, K1, N2, K2, splits, tol=2e-2, **kw):
        q, t1, i1, t2, i2, sink = _case(T, H, D, N1, K1, N2, K2, device="cuda", **kw)
        want = sparse_attn_2src_torch(q, t1, i1, t2, i2, sink, D ** -0.5)
        for s in splits:
            got = sparse_attn_2src(q, t1, i1, t2, i2, sink, D ** -0.5, n_splits=s)
            self.assertLess(rel(got, want), tol, f"T={T} splits={s}")
            if kw.get("all_invalid_rows"):
                for r in kw["all_invalid_rows"]:
                    self.assertTrue(bool((got[r] == 0).all()), f"row {r} must be exactly 0")

    def test_decode_shape_every_split_count(self):
        # V4-Flash decode: 64 heads x 512, window 128 + 512 entries -> 10 tiles
        self._check(1, 64, 512, 4097, 128, 2048, 512, splits=(1, 2, 3, 5, 10), all_invalid_rows=(0,))

    def test_batched_decode(self):
        self._check(32, 64, 512, 4097, 128, 2048, 512, splits=(1, 3, 10), all_invalid_rows=(5, 17))

    def test_prefill_shape_one_pass(self):
        self._check(300, 64, 512, 300, 128, 75, 75, splits=(1,))

    def test_partial_tiles_and_odd_heads(self):
        # K not a multiple of 64, H not a multiple of 16
        self._check(3, 20, 128, 100, 70, 50, 33, splits=(1, 2, 3))

    def test_auto_split_matches(self):
        q, t1, i1, t2, i2, sink = _case(4, 64, 512, 1000, 128, 500, 512, device="cuda")
        want = sparse_attn_2src_torch(q, t1, i1, t2, i2, sink, 512 ** -0.5)
        got = sparse_attn_2src(q, t1, i1, t2, i2, sink, 512 ** -0.5)
        self.assertLess(rel(got, want), 2e-2)


class WiringTest(unittest.TestCase):
    """The decode and prefill call sites, `TND_V4_ATTN_KERNEL=split` against
    `torch`, on the CPU twin: this checks the flat entry ids, the window slots
    and the prefill offsets -- everything that is NOT the kernel."""

    def _run(self, mode):
        from tnd.models import deepseek_v4_attention as att
        from test_v4_decode_indexer import prefill_logits, decode_logits, model
        orig = att.use_split_kernel
        # force the switch on for CPU: the twin is the kernel here
        att.use_split_kernel = (lambda t, _m=mode: _m == "split")
        try:
            torch.manual_seed(1)
            toks = torch.randint(0, 64, (60,)).tolist()
            m = model()
            pre = prefill_logits(m, toks[:44])
            dec = [decode_logits(m, toks[44 + t], 44 + t)[0] for t in range(6)]
            return pre, torch.stack(dec)
        finally:
            att.use_split_kernel = orig

    def test_split_wiring_equals_torch_path(self):
        pre_t, dec_t = self._run("torch")
        pre_s, dec_s = self._run("split")
        self.assertTrue(torch.allclose(pre_s, pre_t, atol=2e-2, rtol=2e-2),
                        f"prefill max |diff| {(pre_s - pre_t).abs().max():.3e}")
        self.assertTrue(torch.allclose(dec_s, dec_t, atol=2e-2, rtol=2e-2),
                        f"decode max |diff| {(dec_s - dec_t).abs().max():.3e}")


if __name__ == "__main__":
    unittest.main()

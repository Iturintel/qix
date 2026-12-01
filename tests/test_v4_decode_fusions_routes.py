"""CPU tests of which decode-step kernel each call takes, and the
indexer query's head-weight fold.

* `heads_cuda_route`: the warp-per-head CUDA kernels (q path RMS + RoPE, o path de-rotation + FP8) may
  run for V4's 512 / 64 geometry when the op is built and every tensor is aligned; anything else keeps
  the Triton kernels, and ``TND_V4_HEADS_CUDA=0`` forces them.
* `index_query_cuda_route`: the CUDA indexer query may run for 128 / 64 heads with FP4 blocks of 32 in
  the bf16 form; the MXFP4 form (the DeepGEMM score) stays on `_index_query_kernel`.
* `route_table`: where both may run, the faster at the call's row count, from a table measured at
  load; before any table, a fallback row bound.
* `V4Indexer.decode_query(hw_raw=...)` returns the head weights `head_weights(x).float()` would give,
  and the same query as without them (the CPU path computes both in torch).

No GPU: the routes are host decisions, and decode_query runs its torch chain here.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels import v4_decode_fused as vdf  # noqa: E402
from tnd.kernels import v4_index_prefill as vip  # noqa: E402


class HeadsCudaRouteTest(unittest.TestCase):
    def test_v4_geometry_with_the_op_takes_cuda(self):
        self.assertTrue(vdf.heads_cuda_route(512, 64, True, True, env={}))
        self.assertTrue(vdf.heads_cuda_route(512, 64, True, True, env={vdf.HEADS_CUDA_ENV: "1"}))

    def test_anything_else_keeps_triton(self):
        self.assertFalse(vdf.heads_cuda_route(512, 64, False, True, env={}))     # op not built
        self.assertFalse(vdf.heads_cuda_route(256, 64, True, True, env={}))      # another head dim
        self.assertFalse(vdf.heads_cuda_route(512, 32, True, True, env={}))      # another RoPE dim
        self.assertFalse(vdf.heads_cuda_route(512, 64, True, False, env={}))     # unaligned view
        self.assertFalse(vdf.heads_cuda_route(512, 64, True, True, env={vdf.HEADS_CUDA_ENV: "0"}))

    def test_a_typo_raises(self):
        with self.assertRaises(ValueError):
            vdf.heads_cuda_route(512, 64, True, True, env={vdf.HEADS_CUDA_ENV: "on"})


class IndexQueryCudaRouteTest(unittest.TestCase):
    def test_v4_query_takes_cuda(self):
        self.assertTrue(vip.index_query_cuda_route(128, 64, 32, True, True, env={}))

    def test_mx4_other_geometry_and_the_switch_keep_triton(self):
        self.assertFalse(vip.index_query_cuda_route(128, 64, 32, True, True, mx4=True, env={}))
        self.assertFalse(vip.index_query_cuda_route(128, 64, 16, True, True, env={}))   # V4.1's block
        self.assertFalse(vip.index_query_cuda_route(64, 32, 32, True, True, env={}))
        self.assertFalse(vip.index_query_cuda_route(128, 64, 32, False, True, env={}))
        self.assertFalse(vip.index_query_cuda_route(128, 64, 32, True, False, env={}))
        self.assertFalse(vip.index_query_cuda_route(128, 64, 32, True, True,
                                                    env={vip.INDEX_QUERY_CUDA_ENV: "0"}))
        with self.assertRaises(ValueError):
            vip.index_query_cuda_route(128, 64, 32, True, True, env={vip.INDEX_QUERY_CUDA_ENV: "x"})

    def test_cpu_tensors_are_refused_before_the_op(self):
        q = torch.zeros(2, 64 * 128, dtype=torch.bfloat16)
        self.assertIsNone(vip.index_query_cuda(q, torch.zeros(8, 32, dtype=torch.complex64),
                                               torch.zeros(2, dtype=torch.long), 64, 128, 64))


class RouteTableTest(unittest.TestCase):
    def tearDown(self):
        from tnd.kernels import route_table as rt
        rt.clear()

    def test_a_call_takes_the_smallest_measured_size_at_or_above_it(self):
        from tnd.kernels import route_table as rt
        rt.set_table("op", {4: "triton", 128: "cuda", 1024: "triton"})
        self.assertEqual(rt.pick("op", 1, "x"), "triton")
        self.assertEqual(rt.pick("op", 4, "x"), "triton")
        self.assertEqual(rt.pick("op", 5, "x"), "cuda")         # the last decode bucket's choice
        self.assertEqual(rt.pick("op", 128, "x"), "cuda")
        self.assertEqual(rt.pick("op", 129, "x"), "triton")
        self.assertEqual(rt.pick("op", 1 << 20, "x"), "triton")  # above the table: its last size
        self.assertEqual(rt.pick("other", 4, "x"), "x")          # no table: the default
        rt.set_table("op", {})
        self.assertEqual(rt.pick("op", 4, "x"), "x")

    def test_choose_takes_the_fastest_and_a_margin_keeps_the_preferred(self):
        from tnd.kernels import route_table as rt
        self.assertEqual(rt.choose({"cuda": 3.5, "triton": 6.4}), "cuda")
        self.assertEqual(rt.choose({"cuda": 1.54, "triton": 1.44}), "triton")
        self.assertEqual(rt.choose({"cuda": 1.54, "triton": 1.44}, prefer="cuda", margin=0.1), "cuda")
        self.assertEqual(rt.choose({"cuda": 2.0, "triton": 1.0}, prefer="cuda", margin=0.1), "triton")

    def test_without_a_table_the_fallback_bounds_decide(self):
        self.assertEqual(vdf.heads_kernel(vdf.HEADS_OP_NORM, 128), "cuda")
        self.assertEqual(vdf.heads_kernel(vdf.HEADS_OP_NORM, vdf.HEADS_FALLBACK_CUDA_MAX_ROWS + 1),
                         "triton")
        self.assertEqual(vip.index_query_kernel(vip.INDEX_QUERY_OP_HW, 4), "cuda")
        self.assertEqual(vip.index_query_kernel(vip.INDEX_QUERY_OP, 16384), "triton")


class DecodeQueryHeadWeightsTest(unittest.TestCase):
    def test_hw_raw_gives_head_weights_and_the_same_query(self):
        from tnd.models import deepseek_v4_compressor as comp_mod
        from tnd.models.deepseek_v4_attention import precompute_freqs_cis
        torch.manual_seed(0)
        ix = comp_mod.V4Indexer(dim=64, q_lora_rank=32, index_n_heads=4, index_head_dim=32,
                                rope_head_dim=16, index_topk=2, ratio=4, dense_fp8=False)
        for p in ix.parameters():
            p.data.normal_(0, 0.2)
        B = 3
        x = torch.randn(B, 1, 64)
        qr = torch.randn(B, 1, 32)
        freqs = precompute_freqs_cis(16, 64, 0, 10000.0)
        pos = torch.tensor([5, 17, 40])
        q_ref = ix.decode_query(qr, freqs_cis=freqs, positions=pos)
        q, hw = ix.decode_query(qr, freqs_cis=freqs, positions=pos, hw_raw=ix.weights_proj(x))
        self.assertTrue(torch.equal(q, q_ref))
        self.assertEqual(hw.dtype, torch.float32)
        self.assertTrue(torch.equal(hw, ix.head_weights(x).float()))
        with self.assertRaises(ValueError):
            ix.decode_query(qr, freqs_cis=freqs, positions=pos, mx4=True, hw_raw=ix.weights_proj(x))


if __name__ == "__main__":
    unittest.main()

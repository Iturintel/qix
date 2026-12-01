"""The indexer's head weights from the joint input projection (``TND_V4_JOINT_HEAD_WEIGHTS=1``,
row M1).

Every CSA layer of a decode step ran the head weights as their own bf16 GEMM over ``x``
plus its split-K reduce: 42 of the step's 553 GEMM-region launches at 4 rows on 1x B200
(census 2026-11-21, `deepseek_v4_compressor.py:299 head_weights`). ``x`` already goes
through one bf16 GEMM, the joint projection's tail (the compressors' ``wkv | wgate``).
With the switch on, ``weights_proj`` joins that tail as ``i_wproj`` and the step reads
its columns. CPU only: the column layout, the values, and the fallback when the weight
cannot join.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

_FLAGS = ("TND_V4_FP8_GEMM", "TND_V4_DENSE_FP8", "TND_V4_JOINT_HEAD_WEIGHTS", "TND_V4_WO_A")


def _attn(ratio: int = 4, **env):
    """A small V4Attention in fp32 (plain `nn.Linear` projections: one joint weight)."""
    from tnd.models.deepseek_v4_attention import V4Attention
    import tnd.models.deepseek_v4_fp8_linear as fl
    e = {k: v for k, v in os.environ.items() if k not in _FLAGS}
    e.update({"TND_V4_FP8_GEMM": "0", **env})
    with mock.patch.dict(os.environ, e, clear=True), \
            mock.patch.object(fl, "deepgemm_default_ok", return_value=False):
        torch.manual_seed(5)
        a = V4Attention(layer_id=0, dim=256, n_heads=2, head_dim=128, rope_head_dim=64,
                        q_lora_rank=256, o_lora_rank=128, o_groups=2, window_size=8,
                        compress_ratio=ratio, max_seq_len=64, index_n_heads=8, index_head_dim=32,
                        index_topk=2, dtype=torch.float32)
        a._in_proj()                  # built under the env, as the first eager step does
    return a


class JointHeadWeightsTest(unittest.TestCase):
    def test_head_weights_come_from_the_joint_columns(self):
        a = _attn(TND_V4_JOINT_HEAD_WEIGHTS="1")
        self.assertIn("i_wproj", a._in_proj_cols)
        lo, hi = a._in_proj_cols["i_wproj"]
        self.assertEqual(8, hi - lo)                                # index_n_heads
        self.assertEqual(hi, max(h for _, h in a._in_proj_cols.values()))   # last in the tail
        w = a._in_proj()
        self.assertIsInstance(w, torch.Tensor)
        # the module reads its rows of the joint buffer: no second copy of the weight
        self.assertEqual(w[lo:hi].data_ptr(), a.indexer.weights_proj.weight.data_ptr())
        x = torch.randn(4, 1, 256)
        proj = a._in_proj_mm(x.reshape(4, -1))
        got = a._head_weights(x, proj)
        self.assertEqual((4, 1, 8), tuple(got.shape))
        torch.testing.assert_close(got, a.indexer.head_weights(x), rtol=1e-5, atol=1e-6)

    def test_off_and_on_a_layer_without_an_indexer(self):
        a = _attn()                                                 # switch unset: today's layout
        self.assertNotIn("i_wproj", a._in_proj_cols)
        x = torch.randn(3, 1, 256)
        proj = a._in_proj_mm(x.reshape(3, -1))
        self.assertTrue(torch.equal(a._head_weights(x, proj), a.indexer.head_weights(x)))
        self.assertTrue(torch.equal(a._head_weights(x, None), a.indexer.head_weights(x)))
        hca = _attn(ratio=128, TND_V4_JOINT_HEAD_WEIGHTS="1")      # HCA: compressor, no indexer
        self.assertIsNone(hca.indexer)
        self.assertNotIn("i_wproj", hca._in_proj_cols)
        self.assertIn("c_wkv", hca._in_proj_cols)

    def test_a_weight_that_cannot_join_never_costs_the_tail(self):
        # a weights_proj in another dtype cannot share the tail's buffer: the tail is joined
        # without it, and the head weights keep their own GEMM
        from tnd.models.deepseek_v4_attention import V4Attention  # noqa: F401
        a = _attn(TND_V4_JOINT_HEAD_WEIGHTS="1")
        b = _attn(TND_V4_JOINT_HEAD_WEIGHTS="0")
        b.indexer.weights_proj = nn.Linear(256, 8, bias=False, dtype=torch.float64)
        del b._in_proj_weight
        with mock.patch.dict(os.environ, {"TND_V4_JOINT_HEAD_WEIGHTS": "1"}):
            w = b._in_proj()
        self.assertIsNotNone(w)
        self.assertNotIn("i_wproj", b._in_proj_cols)
        self.assertEqual({n for n in a._in_proj_cols if n != "i_wproj"}, set(b._in_proj_cols))
        x = torch.randn(2, 1, 256)
        proj = b._in_proj_mm(x.reshape(2, -1))
        self.assertTrue(torch.equal(b._head_weights(x.double(), proj),
                                    b.indexer.head_weights(x.double())))


if __name__ == "__main__":
    unittest.main()

"""Unit gate for the prompt CUDA graph's host side (plan W2.5), CPU only.

- `prompt_graph_buckets`: the token-bucket ladder auto-config derives from the step's prompt
  budget.
- `PrefillCUDAGraphRunner.refusal` and `run`: which steps a replay can take, and that a refused
  step returns None before any buffer is touched (the caller runs it eager).
- `_StaticInputs.pack`: the row layout the captured graph reads. Real rows first, filler rows,
  then one pad row that owns the bucket's unused tokens, and the host lengths FlashInfer plans
  from.

The runner is built with ``__new__`` to skip the GPU-only ``__init__``. Skipped where torch is
absent.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)

try:
    import torch  # noqa: F401
    from tnd.prefill_cuda_graph import (PrefillCUDAGraphRunner, _StaticInputs,
                                        prompt_graph_buckets)
    _WHY = ""
except Exception as e:  # noqa: BLE001 -- skip on a host without torch
    _WHY = f"torch or tnd.prefill_cuda_graph not importable: {e}"


@unittest.skipIf(bool(_WHY), _WHY or "runs")
class PromptGraphBuckets(unittest.TestCase):

    def test_ladder_from_the_prompt_budget(self):
        self.assertEqual(prompt_graph_buckets(8192, 262144),
                         (512, 640, 832, 1152, 1472, 1984, 2624, 3456, 4608, 6144, 8192))

    def test_no_bucket_past_one_rows_page_table(self):
        b = prompt_graph_buckets(8192, 4096)
        self.assertEqual(b[-1], 4096)
        self.assertTrue(all(x <= 4096 for x in b))


@unittest.skipIf(bool(_WHY), _WHY or "runs")
class PromptGraphRefusal(unittest.TestCase):

    def setUp(self):
        r = PrefillCUDAGraphRunner.__new__(PrefillCUDAGraphRunner)
        r._buckets = [512, 1024]
        r.max_rows = 4
        self.r = r

    def test_reasons(self):
        self.assertEqual(self.r.refusal(0, 0), "no_prefill_row")
        self.assertEqual(self.r.refusal(5, 100), "rows_past_bucket")
        self.assertEqual(self.r.refusal(2, 1025), "past_bucket")
        self.assertIsNone(self.r.refusal(4, 1024))

    def test_refused_run_returns_none_before_touching_buffers(self):
        # no `_inputs`, no graphs: a refused run must return before it reads either
        z = np.zeros(1100, np.int32)
        out = self.r.run(z, z, z, np.zeros((2, 8), np.int32), np.array([600, 500]),
                         np.array([0, 600, 1100]))
        self.assertIsNone(out)
        out = self.r.run(z[:10], z[:10], z[:10], np.zeros((5, 8), np.int32), np.ones(5) * 2,
                         np.array([0, 2, 4, 6, 8, 10]))
        self.assertIsNone(out)


@unittest.skipIf(bool(_WHY), _WHY or "runs")
class PromptGraphPack(unittest.TestCase):

    def test_two_rows_one_continuing_then_filler_and_pad(self):
        """Row 0 continues a prompt (40 tokens at positions 100.., context 140), row 1 is fresh
        (8 tokens). Bucket 64, 3 real rows at most: one filler row, then the pad row of 16."""
        inp = _StaticInputs(top=128, rows=3, max_blocks=6, device="cpu")
        pos = np.concatenate([np.arange(100, 140), np.arange(8)])
        tok = np.arange(1, 49)
        slot = np.arange(1000, 1048)
        bt = np.array([[7, 8, 9, 10, 11, 12], [3, 4, 0, 0, 0, 0]])
        sl_h, qo_h = inp.pack(64, tok, pos, slot, bt, np.array([140, 8]),
                              np.array([0, 40, 48]), page_size=16)
        t, p, s, b, sl, qsl, sample = (v.numpy() for v in inp.views)
        self.assertEqual(qsl.tolist(), [0, 40, 48, 48, 64])
        self.assertEqual(qo_h.tolist(), [0, 40, 48, 48, 64])
        self.assertEqual(sl_h.tolist(), [140, 8, 0, 16])
        self.assertEqual(sl.tolist(), [140, 8, 0, 16])
        self.assertEqual(sample.tolist(), [39, 47, 0])
        self.assertEqual(t[:48].tolist(), tok.tolist())
        self.assertEqual(p[:48].tolist(), pos.tolist())
        self.assertTrue((t[48:64] == 0).all() and (p[48:64] == 0).all())
        self.assertTrue((s[48:64] == -1).all())
        self.assertEqual(b[:2].tolist(), bt.tolist())
        self.assertTrue((b[2:] == 0).all())          # filler and pad rows name block 0

    def test_a_full_set_of_rows_has_no_filler(self):
        inp = _StaticInputs(top=64, rows=2, max_blocks=2, device="cpu")
        _, qo_h = inp.pack(64, np.arange(64), np.arange(64), np.arange(64),
                           np.zeros((2, 2), np.int64), np.array([32, 32]),
                           np.array([0, 32, 64]), page_size=16)
        self.assertEqual(qo_h.tolist(), [0, 32, 64, 64])     # the pad row is empty


if __name__ == "__main__":
    unittest.main()

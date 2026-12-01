"""One ragged forward per step for DeepSeek-V4 (P6, the V4 ragged forward), on a
GPU: the kernel half. Skips without CUDA + Triton.

`tests/test_v4_ragged_forward.py` pins the ragged step to the per-kind step on the CPU, with
the P4 feed kernel and the attention kernels stood in for by their torch twins. Here the same
mixes run on the small V4 in bf16 on CUDA (`test_v4_cuda_graph_safety.stacked_model`), with the
real kernels:

  * the segment feed `compressor_feed` (Triton), one launch per arena per layer for every
    segment of the step -- and its torch twin never runs;
  * the split attention kernel `sparse_attn_2src` (the default ``TND_V4_ATTN_KERNEL=split``);
  * the fused prefill q/kv/o paths and the fused mHC step (``TND_V4_FUSED_PREFILL``, default on),
    which read the ragged rows' positions (`RaggedStep.pos`).

The per-kind step on the other copy runs other kernels for the same rows: the fused fresh
prefill and its compressor kernel, the decode step's `compressor_step`, a MoE route chosen by
the row count. So the comparison is the one `tests/test_v4_prefill_fused_e2e.py` makes between
two kernel paths on random weights: finite logits, the per-kind argmax inside the ragged
step's top 3, a loose bound on the largest difference, the same -inf pattern in every ring,
and at most 1 % of the indexer lane's e2m1 key values on the other side of a rounding step.

The FlashMLA form needs a 64-head, 512-wide model and a Blackwell build that carries the op;
the toy has 4 heads of 32, so `enabled()` says no here and the split kernel runs. Not
captured: this phase runs the ragged forward eagerly.

    python3 -m pytest tests/test_v4_ragged_forward_gpu.py -v
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

# The server runs with this set (scripts/systemd/tnd-server.conf, the benchmark
# contract's runtime env): flashinfer-cubin 0.6.13 sits beside flashinfer 0.6.18 on
# the nodes, and without it FlashInfer refuses to import (seen in one CI run), so the
# MoE here fell back to mx4 -- not the route the server takes.
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

import torch  # noqa: E402

from tnd.kernels import v4_compress_prefill as cp  # noqa: E402

_ON_GPU = torch.cuda.is_available() and cp.HAVE_TRITON
TOL = 0.25            # the fused-prefill end-to-end bound between two kernel paths
LANE_FLIPS = 0.01     # share of indexer-lane key values allowed past TOL (e2m1 steps)
MIXES = ("chunk_and_decodes", "tail_fresh_head_and_decodes",
         "two_fresh_prompts_and_a_chunk", "mid_block_start")


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class RaggedOnCudaTest(unittest.TestCase):

    def setUp(self):
        # The MoE route of the toy (hidden 64) is pinned to the `tiled` reference
        # twin. With FlashInfer importable the default `fi` route quantises
        # activations in MXFP8 with a scale layout the toy's 64-wide hidden size
        # does not fill ("shape '[3, 2]' is invalid for input of size 24", run
        # 38450690642). This test compares the ragged step with the per-kind
        # step, not the production MoE kernels.
        p = mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "tiled"})
        p.start()
        self.addCleanup(p.stop)

    def _model(self):
        from test_v4_cuda_graph_safety import stacked_model
        return stacked_model("cuda")

    def _close(self, x, y, what, flips=0.0):
        x, y = x.float(), y.float()
        self.assertTrue(torch.equal(torch.isfinite(x), torch.isfinite(y)),
                        f"{what}: -inf pattern differs")
        fin = torch.isfinite(y)
        if not fin.any():
            return
        scale = y[fin].abs().max().item() + 1e-6
        bad = (x[fin] - y[fin]).abs() > TOL * scale
        self.assertLessEqual(int(bad.sum()), int(flips * bad.numel()),
                             f"{what}: {int(bad.sum())} of {bad.numel()} values differ by more "
                             f"than {TOL} of the largest")

    def test_ragged_equals_per_kind_with_the_kernels(self):
        import test_v4_ragged_forward as cpu
        for name in MIXES:
            with self.subTest(mix=name):
                history, rows = cpu.MIXES[name]
                m = self._model()
                for h in history:
                    cpu._step(m, h, cpu.OFF, dev="cuda")
                a, b = copy.deepcopy(m), copy.deepcopy(m)
                with mock.patch.object(cp, "compressor_feed", wraps=cp.compressor_feed) as kern, \
                        mock.patch.object(cp, "compressor_feed_torch",
                                          wraps=cp.compressor_feed_torch) as twin, \
                        cpu._Calls() as calls:
                    la, last = cpu._step(a, rows, cpu.ON, dev="cuda")
                    torch.cuda.synchronize()
                self.assertEqual(1, calls.count("prefill_ragged"))
                self.assertEqual(5, kern.call_count, "one feed launch per arena per layer")
                self.assertEqual(0, twin.call_count, "the feed's torch twin ran on CUDA")
                lb, _ = cpu._step(b, rows, cpu.OFF, dev="cuda")
                torch.cuda.synchronize()
                la, lb = la[last].float(), lb[last].float()
                bad_a = int((~torch.isfinite(la)).sum())
                bad_b = int((~torch.isfinite(lb)).sum())
                # Run 38442742886 failed here with "False is not true": no mix, no
                # side, no count. Rows a forward does not write are torch.empty
                # (P1b), and `last` must hold only rows both forwards write.
                self.assertEqual((0, 0), (bad_a, bad_b),
                                 f"{name}: non-finite sampled logits, ragged {bad_a} / per-kind "
                                 f"{bad_b} of {la.numel()} (rows {last.tolist() if torch.is_tensor(last) else last})")
                top3 = la.topk(3, dim=-1).indices
                self.assertTrue(bool((lb.argmax(-1, keepdim=True) == top3).any(-1).all()),
                                f"{name}: the per-kind argmax is outside the ragged top 3")
                self._close(la, lb, f"{name}: sampled logits")
                xa, xb = cpu._arenas(a), cpu._arenas(b)
                for k in xa:
                    if xa[k].dtype == torch.bool:
                        self.assertTrue(torch.equal(xa[k], xb[k]), f"{name}: {k}")
                        continue
                    lane = k.startswith("arena[index]") and k.endswith("entries")
                    self._close(xa[k], xb[k], f"{name}: {k}", LANE_FLIPS if lane else 0.0)

    def test_the_route_on_cuda(self):
        """TND_V4_RAGGED=1 without TND_V4_FEED_FUSED stays per kind; with both the
        step runs one forward."""
        import test_v4_ragged_forward as cpu
        history, rows = cpu.MIXES["chunk_and_decodes"]
        m = self._model()
        for h in history:
            cpu._step(m, h, cpu.OFF, dev="cuda")
        a, b = copy.deepcopy(m), copy.deepcopy(m)
        with cpu._Calls() as calls:
            cpu._step(a, rows, {"TND_V4_RAGGED": "1", "TND_V4_FEED_FUSED": "0"}, dev="cuda")
        self.assertEqual(0, calls.count("prefill_ragged"))
        with cpu._Calls() as calls:
            cpu._step(b, rows, cpu.ON, dev="cuda")
        self.assertEqual(1, calls.count("prefill_ragged"))
        self.assertEqual(0, calls.count("decode_step_paged") + calls.count("prefill_paged"))


if __name__ == "__main__":
    unittest.main()

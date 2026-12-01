"""The chunk road's side stream (`deepseek_v4_attention._side_stream`) on a GPU.

The compressor feeds and the indexer's selection run on a side stream while the
main stream runs wq_b, the q RoPE and the kv write. They touch disjoint memory,
so the step must give the same bits as the one-stream order
(``SIDE_STREAM_LISTS = False``): the sampled logits and every arena, bit for bit,
on the small V4 in bf16 (`test_v4_cuda_graph_safety.stacked_model`), for each mix
of `tests/test_v4_ragged_forward.py`. Skips without CUDA + Triton.

The MoE runs the `gemv` route. The `tiled` route the ragged tests pin reads 16
bytes past an allocation in `_tiled_kernel` (compute-sanitizer memcheck,
v4_grouped_moe_tiled.py:169, mix two_fresh_prompts_and_a_chunk), so its output
depends on what sits next to that buffer: two runs of the same code differ when
the allocation order differs, side stream or not. With `gemv` the three orders
(one stream; the new order on one stream; the side stream) give the same hash
on every mix, and memcheck reports 0 errors.

    python3 -m pytest tests/test_v4_side_stream_gpu.py -q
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
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

import torch  # noqa: E402

from tnd.kernels import v4_compress_prefill as cp  # noqa: E402

_ON_GPU = torch.cuda.is_available() and cp.HAVE_TRITON


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal bytes (NaN == NaN, -0 != +0)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        a, b = a.contiguous().view(it), b.contiguous().view(it)
    return torch.equal(a, b)


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class SideStreamSameBitsTest(unittest.TestCase):

    def setUp(self):
        # the toy's 64-wide hidden size does not fill FlashInfer's MXFP8 layout
        # (tests/test_v4_ragged_forward_gpu.py); `tiled` reads out of bounds (above)
        p = mock.patch.dict(os.environ, {"TND_V4_MOE_KERNEL": "gemv"})
        p.start()
        self.addCleanup(p.stop)

    def test_side_stream_equals_one_stream(self):
        import test_v4_ragged_forward as cpu
        from test_v4_cuda_graph_safety import stacked_model
        from tnd.models import deepseek_v4_attention as A
        for name in cpu.MIXES:
            with self.subTest(mix=name):
                history, rows = cpu.MIXES[name]
                m = stacked_model("cuda")
                for h in history:
                    cpu._step(m, h, cpu.OFF, dev="cuda")
                a, b = copy.deepcopy(m), copy.deepcopy(m)
                forks = []
                real = A._side_stream
                with mock.patch.object(A, "_side_stream",
                                       side_effect=lambda d, *k: forks.append(d) or real(d, *k)):
                    la, last = cpu._step(a, rows, cpu.ON, dev="cuda")
                torch.cuda.synchronize()
                self.assertGreater(len(forks), 0, f"{name}: the side stream never ran")
                with mock.patch.object(A, "SIDE_STREAM_LISTS", False):
                    lb, _ = cpu._step(b, rows, cpu.ON, dev="cuda")
                torch.cuda.synchronize()
                self.assertTrue(_same_bits(la[last], lb[last]), f"{name}: sampled logits differ")
                xa, xb = cpu._arenas(a), cpu._arenas(b)
                for k in xa:
                    self.assertTrue(_same_bits(xa[k], xb[k]), f"{name}: {k} differs")


    def test_decode_indexer_on_the_side_stream_equals_one_stream(self):
        """A decode-only step (`V4LayerStack.decode_step_paged`, selection live: every
        context past the toy's 11 tokens) with the indexer, the kv write and the
        compressors and the step's plans on side streams (and the indexer's head
        weights on the main one) gives the one-stream bits: logits and every arena."""
        import test_v4_ragged_forward as cpu
        from test_v4_cuda_graph_safety import stacked_model
        from tnd.models import deepseek_v4_attention as A
        from tnd.models import deepseek_v4_stack as S
        history = [[(0, 0, 97)], [(1, 0, 44)], [(2, 0, 30)]]
        rows = [(0, 97, 98), (1, 44, 45), (2, 30, 31)]
        m = stacked_model("cuda")
        for h in history:
            cpu._step(m, h, cpu.ON, dev="cuda")
        a, b = copy.deepcopy(m), copy.deepcopy(m)
        real = A._side_stream
        forks = {"a": 0, "b": 0}

        streams = {"a": set(), "b": set()}

        def counting(key):
            def f(d, k=0):
                forks[key] += 1
                streams[key].add(k)
                return real(d, k)
            return f
        with mock.patch.object(A, "_side_stream", side_effect=counting("a")):
            la, _ = cpu._step(a, rows, cpu.ON, dev="cuda")
        torch.cuda.synchronize()
        with mock.patch.object(A, "SIDE_STREAM_DECODE_INDEXER", False), \
                mock.patch.object(A, "SIDE_STREAM_DECODE_KV", False), \
                mock.patch.object(S, "PLAN_SIDE_STREAMS", False), \
                mock.patch.object(A, "_side_stream", side_effect=counting("b")):
            lb, _ = cpu._step(b, rows, cpu.ON, dev="cuda")
        torch.cuda.synchronize()
        self.assertGreater(forks["a"], forks["b"], "the decode indexer never forked")
        self.assertTrue({0, 1, 2} <= streams["a"], f"side streams used: {streams['a']}")
        self.assertTrue(_same_bits(la, lb), "logits differ")
        xa, xb = cpu._arenas(a), cpu._arenas(b)
        for k in xa:
            self.assertTrue(_same_bits(xa[k], xb[k]), f"{k} differs")


if __name__ == "__main__":
    unittest.main()

"""R4 and R5 of DEC-1 on a GPU, with the real kernels. Skips without CUDA + Triton.

`tests/test_v4_keyed_mark_once.py` pins the bookkeeping on the CPU, with the
fused feed's Triton launch stood in for. Here the same toy V4 runs in bf16 on
CUDA with the real `compressor_step` and the split attention kernel:

  * one ``index_fill_`` per arena per decode step, with groups 1 and 2;
  * the key-coverage bits equal the torch feed's (``TND_V4_FUSED_PARTS``
    without ``comp``: `feed_planned` + `write_planned`, which marks per layer
    and per group), torch.equal;
  * the window list and the planned flat-id list reach `sparse_attn_2src` as
    int32, the call dispatches no ``_to_copy`` (its casts launch nothing), and
    its output equals the same call with int64 lists, torch.equal.

    python3 -m pytest tests/test_v4_keyed_mark_once_gpu.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from test_v4_keyed_mark_once import (CFG2, PROMPT, STEPS, TRASH, Fills,  # noqa: E402
                                     arenas, decode, keyed_arenas, stack_for)
from tnd.kernels import v4_sparse_attn_split as split  # noqa: E402

_ON_GPU = torch.cuda.is_available() and split.HAVE_TRITON
DEV, DT = "cuda", torch.bfloat16


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func.overloadpacket))
        return func(*args, **(kwargs or {}))


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class MarkOnceOnCudaTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.stack = stack_for(DEV, DT)

    def _run(self, groups, parts="all", count=False):
        with mock.patch.dict(os.environ, {"TND_V4_FUSED_PARTS": parts}):
            win, comps = arenas(self.stack, DEV, DT)
            per_step = []
            for p in STEPS[groups]:
                fills = Fills()
                if count:
                    with fills:
                        decode(self.stack, win, comps, p, groups, DEV)
                else:
                    decode(self.stack, win, comps, p, groups, DEV)
                per_step.append({name: fills.by_ptr[a._indexer_keyed.data_ptr()]
                                 for name, a in keyed_arenas(comps).items()})
        torch.cuda.synchronize()
        return comps, per_step

    def test_one_fill_per_arena_per_step(self):
        for groups in (1, 2):
            with self.subTest(groups=groups):
                _, per_step = self._run(groups, count=True)
                for counts in per_step:
                    self.assertEqual(counts, dict.fromkeys(counts, 1))

    def test_bits_match_the_torch_feed(self):
        for groups in (1, 2):
            with self.subTest(groups=groups):
                got, _ = self._run(groups)
                ref, _ = self._run(groups, parts="hc,qkvo,moe,ids")    # no "comp"
                for name, a in keyed_arenas(got).items():
                    b = keyed_arenas(ref)[name]
                    self.assertTrue(torch.equal(a._indexer_keyed[:TRASH],
                                                b._indexer_keyed[:TRASH]), name)
                self.assertTrue(bool(got[128]._indexer_keyed[1]))
                self.assertTrue(bool(got[4].indexer_lane._indexer_keyed[2]))


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class Int32ListsOnCudaTest(unittest.TestCase):

    def test_lists_are_int32_and_cast_nothing(self):
        stack = stack_for(DEV, DT)
        with mock.patch.dict(os.environ, {"TND_V4_ATTN_KERNEL": "split"}):
            win, comps = arenas(stack, DEV, DT)
            for p in range(PROMPT, 128):              # HCA entry 0 closes at 127
                decode(stack, win, comps, p, 1, DEV)
            seen = []
            real = split.sparse_attn_2src

            def spy(q, tab1, idx1, tab2, idx2, sink, *a, **k):
                ops = _Ops()
                with ops:
                    out = real(q, tab1, idx1, tab2, idx2, sink, *a, **k)
                ref = real(q, tab1, idx1.long(), tab2, None if idx2 is None else idx2.long(),
                           sink, *a, **k)
                seen.append((idx1.dtype, None if idx2 is None else idx2.dtype,
                             ops.names.count("aten._to_copy"), torch.equal(out, ref)))
                return out

            with mock.patch.object(split, "sparse_attn_2src", spy):
                decode(stack, win, comps, 128, 1, DEV)
        ratios = CFG2["compress_ratios"][:len(stack.blocks)]
        self.assertEqual(len(seen), len(ratios))
        for r, (i1, i2, casts, same) in zip(ratios, seen):
            self.assertTrue(same, f"ratio {r}: int32 lists changed the output")
            self.assertEqual(i1, torch.int32, f"window list, ratio {r}")
            if r == 0 or r == 128:
                # a CSA layer attends its SELECTED entries (R2's list) here
                self.assertEqual(i2, None if r == 0 else torch.int32)
                self.assertEqual(casts, 0, f"ratio {r}: a cast launched")


if __name__ == "__main__":
    unittest.main()

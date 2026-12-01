"""One FlashInfer sparse-decode workspace set per graph family (part 1 of the
S1 work on the MTP mixed-step two-stream work).

THE DEFECT. `v4_fi_sparse_decode._buffers` gave every CUDA-graph capture ONE
shared workspace set (key ``(device, None)``). Two launches running at once on
one set corrupt each other's multi-CTA reductions with no error. The split of a
mixed step replays the prompt half's graphs on a side stream WHILE the decode
half's graphs replay on the main stream, so two graph families that both hold
this kernel must not share a set: under MTP the prefill graphs (their MTP block
runs the decode form since e5d7fc05) and the verify graphs; on plain decode the
P-bound selecting graphs and the decode graphs.

THE FIX. A family recording on the prefill side does so inside
`capture_family(PREFILL_SIDE)`: its captured calls take the key
``(device, ("graph", "prefill_side"))``, allocated on entry (outside the
recording). Untagged captures keep ``(device, None)``; eager calls keep
``(device, stream)``.

What runs on the CPU: the keying, the context manager, the reservation's guard
(nothing allocated where the kernel is not used), and which family takes which
tag. The GPU test records two real captures and checks they hold two sets.

    PYTHONPATH=python python tests/test_v4_fi_workspace_families.py
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_fi_sparse_decode as F  # noqa: E402

DEV = torch.device("cuda", 0)


class KeyTest(unittest.TestCase):

    def test_an_eager_call_keys_by_its_stream(self):
        self.assertEqual((DEV, 1234), F._set_key(DEV, False, None, 1234))
        self.assertEqual((DEV, 1234), F._set_key(DEV, False, F.PREFILL_SIDE, 1234),
                         "a family tag changes captured calls only")

    def test_an_untagged_capture_keys_as_before(self):
        self.assertEqual((DEV, None), F._set_key(DEV, True))

    def test_a_tagged_capture_has_its_own_key(self):
        tagged = F._set_key(DEV, True, F.PREFILL_SIDE)
        self.assertNotEqual(F._set_key(DEV, True), tagged)
        self.assertNotEqual(F._set_key(DEV, True, "another"), tagged)
        self.assertNotIn(tagged, {F._set_key(DEV, False, None, s) for s in (0, 1, 7)})


class CaptureFamilyTest(unittest.TestCase):

    def test_the_tag_holds_inside_and_is_restored(self):
        with mock.patch.object(F, "_reserve") as reserve:
            self.assertIsNone(F._FAMILY[0])
            with F.capture_family(F.PREFILL_SIDE, DEV):
                self.assertEqual(F.PREFILL_SIDE, F._FAMILY[0])
                with F.capture_family(None):
                    self.assertIsNone(F._FAMILY[0])
                self.assertEqual(F.PREFILL_SIDE, F._FAMILY[0])
            self.assertIsNone(F._FAMILY[0])
        reserve.assert_called_once_with(F.PREFILL_SIDE, DEV)

    def test_the_tag_is_restored_after_an_error(self):
        with mock.patch.object(F, "_reserve"):
            with self.assertRaises(RuntimeError):
                with F.capture_family(F.PREFILL_SIDE, DEV):
                    raise RuntimeError("capture failed")
        self.assertIsNone(F._FAMILY[0])

    def test_the_set_is_reserved_before_the_tag_is_set(self):
        seen = []
        with mock.patch.object(F, "_reserve", side_effect=lambda f, d: seen.append(F._FAMILY[0])):
            with F.capture_family(F.PREFILL_SIDE, DEV):
                pass
        self.assertEqual([None], seen)


class ReserveTest(unittest.TestCase):

    def test_nothing_is_allocated_where_the_kernel_is_not_used(self):
        with mock.patch.dict(F._FI_MAX_ROWS, {}, clear=True), \
                mock.patch.object(F, "_buffers") as buffers:
            F._reserve(F.PREFILL_SIDE, DEV)
            with mock.patch.dict(F._FI_MAX_ROWS, {64: 0}):
                F._reserve(F.PREFILL_SIDE, DEV)
        buffers.assert_not_called()

    def test_one_set_per_calibrated_head_count_under_the_tag(self):
        calls = []

        def fake(device, rows, H, graph=None):
            key = F._set_key(device, bool(graph), F._FAMILY[0])
            calls.append((key, rows, H))
            F._ws[key] = (torch.zeros(4, dtype=torch.uint8), torch.zeros(2, dtype=torch.uint8))
        with mock.patch.dict(F._FI_MAX_ROWS, {64: 2048, 16: 0}, clear=True), \
                mock.patch.dict(F._ws, {}, clear=True), \
                mock.patch.object(F, "_buffers", side_effect=fake), \
                mock.patch.object(torch.cuda, "is_available", return_value=True):
            F._reserve(F.PREFILL_SIDE, DEV)
            self.assertEqual([((DEV, ("graph", F.PREFILL_SIDE)), max(F.CALIBRATE_ROWS), 64)],
                             calls)
            self.assertNotIn((DEV, None), F._ws, "the shared set is not touched")
        self.assertIsNone(F._FAMILY[0])


class FamilyAssignmentTest(unittest.TestCase):
    """Which graph family records with which set (the table of the report)."""

    def test_the_families(self):
        import tnd.models.deepseek_v4_runner as R
        self.assertIsNone(R._SelectGraphs([1, 2]).fi_family, "decode side: shared set")
        self.assertEqual(F.PREFILL_SIDE, R._p_select_graphs([1, 2]).fi_family)
        mtp = mock.Mock(spec_active=True)
        plain = mock.Mock(spec_active=False)
        self.assertEqual(F.PREFILL_SIDE, R._PrefillGraphs.fi_family(mtp))
        self.assertIsNone(R._PrefillGraphs.fi_family(plain),
                          "a plain prefill graph makes no decode-attention call")

    def test_unbind_keeps_the_p_family_tag(self):
        import tnd.models.deepseek_v4_runner as R
        src = open(R.__file__, encoding="utf-8").read()
        self.assertIn("self._select_graphs_p = _p_select_graphs(self._select_graphs_p.buckets)",
                      src)


def _gpu_ready() -> bool:
    return torch.cuda.is_available() and F._op() is not None and F._HAS_TRITON


@unittest.skipUnless(_gpu_ready(), "needs SM100/SM103, FlashInfer's sparse MLA kernel, Triton")
class TwoCapturesTwoSetsGpuTest(unittest.TestCase):
    """Two real captures, one untagged and one under `PREFILL_SIDE`: each holds its
    own workspace, and each replays the eager result."""

    H = 64

    def test_two_sets(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        F.calibrate(self.H, dev, rows=(1, 16))
        D = 512
        win = torch.randn(4096, D, device=dev).bfloat16()
        sink = torch.randn(self.H, device=dev)
        q = torch.randn(16, 1, self.H, D, device=dev).bfloat16()
        widx = (torch.arange(F.WINDOW, device=dev) + torch.arange(16, device=dev).view(16, 1)).int()
        table = F.index_table(widx, None)
        ref = F.decode(q, win, None, table, sink, D ** -0.5)
        outs = {}
        # the reservation follows the calibration; pin a used row count so it
        # allocates whatever the timing said
        F._FI_MAX_ROWS[self.H] = max(F._FI_MAX_ROWS.get(self.H, 0), 16)
        for tag in (None, F.PREFILL_SIDE):
            g = torch.cuda.CUDAGraph()
            with F.capture_family(tag, dev), torch.cuda.graph(g):
                outs[tag] = F.decode(q, win, None, table, sink, D ** -0.5)
            g.replay()
        torch.cuda.synchronize()
        shared, side = F._ws[(dev, None)], F._ws[(dev, ("graph", F.PREFILL_SIDE))]
        self.assertNotEqual(shared[0].data_ptr(), side[0].data_ptr())
        self.assertNotEqual(shared[1].data_ptr(), side[1].data_ptr())
        for tag, out in outs.items():
            torch.testing.assert_close(out.float(), ref.float(), rtol=0, atol=0, msg=str(tag))


if __name__ == "__main__":
    unittest.main(verbosity=2)

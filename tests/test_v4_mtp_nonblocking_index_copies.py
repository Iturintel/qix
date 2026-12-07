"""The MTP step copies its small index tensors to the GPU without a host wait.

TERMS. A BLOCKING host-to-device copy is ``torch.tensor(host_list, device=cuda)``
or ``gpu_buf.copy_(cpu_tensor)`` without ``non_blocking=True``: PyTorch calls
``memcpy_and_sync``, so the host waits until the stream has run everything
queued before the copy. `_to_device` (deepseek_v4_attention.py) copies through
pinned memory with ``non_blocking=True`` instead; the copy stays on the same
stream at the same point, and only the host wait goes.

THE CHANGE THIS PINS (non-blocking MTP index copies,
step 1). The index copies in `deepseek_v4_runner.py` (`_pairs_into`, through
`_host_ints`, and the merged MTP step's `_region_spec`, `_live_rows`, `_fill_drafts`,
`_decode_region_tail`, `_seed_segments`) go through `_to_device`, and
`CUDAGraphRunner._populate_spec_slots` pins its slots and copies non-blocking.

HOW. On the CPU a stream wait cannot be seen, so the CPU tests check the route:
a recorder around `_to_device` sees each index list with the values and the
int64 dtype the consumer took before, and a source check fails if a site goes
back to ``torch.tensor(..., device=...)`` or if a function holds fewer
`_to_device(` calls than it has index copies (which catches a site rewritten as
``torch.tensor(x).to(dev)``, a blocking copy too). Values end to end are covered by
`test_v4_mtp_spec_logits_last_row` (split step) and `test_v4_ragged_spec`
(merged step equals split step). `NoHostWaitGpuTest` measures the wait itself
behind a queued GPU sleep; it is skipped without CUDA.
"""
from __future__ import annotations

import copy
import inspect
import os
import re
import sys
import time
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

from tnd.cuda_graph import CUDAGraphRunner  # noqa: E402
from tnd.models import deepseek_v4_runner as v4  # noqa: E402
from tnd.models.deepseek_v4_attention import _to_device  # noqa: E402

# function -> how many index copies it makes, each one a `_to_device(` call
SITES = {"_pairs_into": 0, "_region_spec": 1,
         "_live_rows": 1, "_fill_drafts": 2,
         "_decode_region_tail": 2, "_seed_segments": 1}
# torch.tensor( or torch.as_tensor( ... device= inside the same call
_DEVICE_TENSOR = re.compile(r"torch\.(?:tensor|as_tensor)\((?:[^()]|\([^()]*\))*device=")


class _Recorder:
    """`_to_device` that records (caller, host values, host dtype, host device)."""

    def __init__(self):
        self.calls = []

    def __call__(self, host, dev):
        self.calls.append((sys._getframe(1).f_code.co_name, host.tolist(), host.dtype,
                           host.device.type))
        return _to_device(host, dev)


class SourceGuardTest(unittest.TestCase):

    def test_no_site_builds_an_index_on_the_device_from_a_host_list(self):
        for name, copies in SITES.items():
            src = inspect.getsource(getattr(v4.V4ForCausalLM, name))
            with self.subTest(site=name):
                self.assertIsNone(_DEVICE_TENSOR.search(src),
                                  f"{name}: a blocking torch.tensor(..., device=...) is back")
                self.assertEqual(copies, len(re.findall(r"_to_device\(", src)),
                                 f"{name}: an index copy no longer goes through _to_device")

    def test_populate_spec_slots_pins_and_copies_without_a_wait(self):
        src = inspect.getsource(CUDAGraphRunner._populate_spec_slots)
        code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())   # no comments
        self.assertIn(".pin_memory()", code)
        self.assertRegex(code, r"\.copy_\([^()]*non_blocking=True\)")


@mock.patch.dict(os.environ, {"TND_V4_RAGGED": "0"})
class PairsRouteTest(unittest.TestCase):
    """`_pairs_into`: its two index lists go through `_host_ints` (`_to_device`),
    with their values. The step has a prompt beside a verify row, so it pins the
    per-kind road with the ragged forward off (by default the step goes ragged)."""

    def test_flat_rows_and_pair_rows_go_through_host_ints(self):
        import test_v4_mtp_spec_logits_last_row as last_row
        import test_v4_spec_sub_batch_host_rows as sub
        rows = last_row.step_rows()      # A verify (2), D (1), B chunk (3), C prompt (24)
        calls, real = [], v4._host_ints

        def rec(values, dev):
            calls.append((sys._getframe(1).f_code.co_name, list(values)))
            return real(values, dev)
        with mock.patch.object(v4, "_host_ints", rec):
            sub.step(copy.deepcopy(sub.fixture()["base"]), rows)
        self.assertEqual([[0, 1], [0]],                   # A's two flat rows, A's step row
                         [v for c, v in calls if c == "_pairs_into"])


class MergedStepRouteTest(unittest.TestCase):
    """The ragged MTP step (`TND_V4_RAGGED=1`): every index goes through
    `_to_device` as a CPU int64 tensor."""

    def test_merged_step_indices_go_through_to_device(self):
        import test_v4_ragged_spec as rs
        rec = _Recorder()
        merged = rs.run(rs.SCENARIOS["verify_plain_and_prompt"], rs.MERGED, None,
                        patches=(mock.patch.object(v4, "_to_device", rec),))
        self.assertTrue(any(s["ragged"] for s in merged), "no merged step ran")
        callers = {c for c, *_ in rec.calls}
        for name in ("_region_spec", "_fill_drafts", "_decode_region_tail", "_seed_segments"):
            self.assertIn(name, callers)
        for c, vals, dtype, dev in rec.calls:
            with self.subTest(caller=c, values=vals):
                self.assertEqual(torch.int64, dtype)
                self.assertEqual("cpu", dev)
                self.assertTrue(all(v >= 0 for v in vals))


class PopulateSpecSlotsTest(unittest.TestCase):
    """CPU: the replay slots keep their values and the buffer's int32 dtype."""

    @staticmethod
    def _runner():
        r = object.__new__(CUDAGraphRunner)
        r.model = types.SimpleNamespace(spec_slots_available=True, spec_active=True,
                                        _spec_trash_slot=4)
        r.max_batch_size, r.device, r._spec_slots_buf = 6, "cpu", None
        return r

    def test_values_and_dtype(self):
        r = self._runner()
        src = np.array([3, 0, 2], dtype=np.int64)      # a non-int32 source is cast
        r._populate_spec_slots(src, 2, 4)
        self.assertEqual([3, 0, 4, 4], r._spec_slots_buf[:4].tolist())
        self.assertEqual(torch.int32, r._spec_slots_buf.dtype)
        self.assertEqual([3, 0, 2], src.tolist(), "the host source is not written")


def _gpu() -> bool:
    return torch.cuda.is_available()


@unittest.skipUnless(_gpu(), "needs CUDA")
class NoHostWaitGpuTest(unittest.TestCase):
    """A GPU sleep of about 200 ms is queued; then the copy runs. A blocking copy
    returns after the sleep, a non-blocking one at once. The old blocking form
    is timed too, so the test shows it can see a wait."""

    WAIT_MS = 200.0

    @staticmethod
    def _sleep_ms(cycles: int) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        torch.cuda._sleep(cycles)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3

    @classmethod
    def setUpClass(cls):
        cls._sleep_ms(1000)                            # load the kernel once
        cycles = 50_000_000
        cls._sleep_ms(cycles)                          # a cold first pass reads about 2x long
        cls.cycles = int(cycles * cls.WAIT_MS / max(cls._sleep_ms(cycles), 1e-3))
        cls.sleep_ms = cls._sleep_ms(cls.cycles)       # what each test queues
        assert cls.sleep_ms > cls.WAIT_MS / 2, cls.sleep_ms

    def _host_ms(self, fn):
        torch.cuda.synchronize()
        torch.cuda._sleep(self.cycles)
        t0 = time.perf_counter()
        out = fn()
        ms = (time.perf_counter() - t0) * 1e3
        torch.cuda.synchronize()
        return ms, out

    def test_the_old_forms_wait(self):
        ms, _ = self._host_ms(lambda: torch.tensor([1, 2, 3], device="cuda"))
        self.assertGreater(ms, self.sleep_ms / 2, "torch.tensor(list, device=cuda)")
        buf = torch.zeros(4, dtype=torch.int32, device="cuda")
        host = torch.from_numpy(np.array([3, 0], dtype=np.int32))
        ms, _ = self._host_ms(lambda: buf[:2].copy_(host))
        self.assertGreater(ms, self.sleep_ms / 2, "copy_ without non_blocking")

    def test_to_device_does_not_wait(self):
        ms, out = self._host_ms(lambda: _to_device(torch.tensor([1, 2, 3]),
                                                   torch.device("cuda")))
        self.assertLess(ms, self.sleep_ms / 4)
        self.assertEqual([1, 2, 3], out.tolist())
        self.assertEqual(torch.int64, out.dtype)

    def test_populate_spec_slots_does_not_wait(self):
        r = PopulateSpecSlotsTest._runner()
        r.device = "cuda"
        r._spec_slots_buffer()                         # allocate outside the timed call
        src = np.array([3, 0, 2], dtype=np.int32)

        def call():
            r._populate_spec_slots(src, 2, 4)
            src[:] = 9          # before the copy runs: the copy must not read this
        ms, _ = self._host_ms(call)
        self.assertLess(ms, self.sleep_ms / 4)
        self.assertEqual([3, 0, 4, 4], r._spec_slots_buf[:4].tolist())


if __name__ == "__main__":
    unittest.main()

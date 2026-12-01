"""Key-coverage refusals read when the step is collected, not in its launch (CPU).

`deepseek_v4_attention.refuse_later`: `RaggedStep.lane_plan` and the chunk road's
`_chunk_lists` read a miss count on the host in the middle of a prompt step's launch, a
device sync that drains the GPU queue and stops a prompt step launched beside the step in
flight (`ServeLoop::collect_early`) at its first CSA layer (4x B300 replicas, 2026-11-24:
GPU busy 60-81 % in the prompt-heavy cells against SGLang's 74-98 %). The count is copied
to pinned memory behind the step's kernels and read at the step's collect
(`GenerationModelRunner.forward_collect` -> `V4ForCausalLM.check_deferred`).

Run: ``python -m pytest tests/test_v4_deferred_refusals.py -q``
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tnd.models import deepseek_v4_attention as att  # noqa: E402


class FakeEvent:
    """A CUDA event whose completion the test decides."""
    done = True

    def record(self):
        pass

    def query(self):
        return FakeEvent.done

    def synchronize(self):
        FakeEvent.done = True


def _msg(n):
    return f"{n} entries sit in blocks with no persisted indexer keys"


class DeferredRefusals(unittest.TestCase):

    def setUp(self):
        att._DEFERRED_REFUSALS.clear()
        FakeEvent.done = True
        self.p = [mock.patch.object(att, "_on_device", lambda t: True),
                  mock.patch.object(att, "_pinned_copy", lambda t: t.clone()),
                  mock.patch("torch.cuda.Event", FakeEvent),
                  mock.patch.dict(os.environ, {"TND_V4_DEFER_REFUSALS": "1"})]
        for x in self.p:
            x.start()

    def tearDown(self):
        for x in self.p:
            x.stop()
        att._DEFERRED_REFUSALS.clear()

    def test_a_miss_raises_at_the_collect_not_in_the_launch(self):
        """The case the change makes true: a nonzero count does not stop the launch; the
        collect's check raises it, once, and a zero count raises nothing."""
        att.refuse_later(torch.tensor(0), _msg)
        att.refuse_later(torch.tensor(3), _msg)              # the launch goes on
        # the second call read the first count (its step done, 0) before queueing its own
        self.assertEqual(len(att._DEFERRED_REFUSALS), 1)
        with self.assertRaisesRegex(NotImplementedError, "3 entries sit in blocks"):
            att.check_deferred_refusals()
        self.assertEqual(att._DEFERRED_REFUSALS, [])
        att.check_deferred_refusals()                         # nothing left: no raise

    def test_a_count_still_in_flight_waits_and_the_switch_reads_at_once(self):
        """Boundary: a count whose step has not finished (the event not reached) stays for
        a later check, without waiting; ``TND_V4_DEFER_REFUSALS=0`` raises in the launch."""
        FakeEvent.done = False
        att.refuse_later(torch.tensor(2), _msg)
        att.check_deferred_refusals()                         # in flight: kept, no raise
        self.assertEqual(len(att._DEFERRED_REFUSALS), 1)
        FakeEvent.done = True
        with self.assertRaisesRegex(NotImplementedError, "2 entries"):
            att.check_deferred_refusals()
        with mock.patch.dict(os.environ, {"TND_V4_DEFER_REFUSALS": "0"}):
            with self.assertRaisesRegex(NotImplementedError, "5 entries"):
                att.refuse_later(torch.tensor(5), _msg)
        self.assertEqual(att._DEFERRED_REFUSALS, [])

    def test_the_runner_collect_asks_the_model(self):
        """CPU catch: `forward_collect` calls the model's `check_deferred` after the step's
        event, so a deferred refusal fails the step there."""
        from tnd import model_runner as MR
        r = MR.GenerationModelRunner.__new__(MR.GenerationModelRunner)
        ev = mock.Mock()
        r._async_pending = {0: (np.array([7], dtype=np.uint64), 1, ev, 1, False, True, None)}
        r._async_pins = [(torch.tensor([42], dtype=torch.int32), torch.tensor([False])), None]
        r.model = mock.Mock()
        r.model.check_deferred.side_effect = NotImplementedError("deferred refusal")
        with self.assertRaisesRegex(NotImplementedError, "deferred refusal"):
            MR.GenerationModelRunner.forward_collect(r, 0)
        ev.synchronize.assert_called_once()
        r.model.check_deferred.side_effect = None
        r._async_pending = {0: (np.array([7], dtype=np.uint64), 1, ev, 1, False, True, None)}
        out = MR.GenerationModelRunner.forward_collect(r, 0)
        self.assertEqual(out["tokens"].tolist(), [42])


if __name__ == "__main__":
    unittest.main()

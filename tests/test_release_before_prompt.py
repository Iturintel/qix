"""A prompt step that free memory cannot carry starts from an empty allocator cache (CPU).

`GenerationModelRunner._release_for_prompt_step`: the startup probe measures a step's footprint
from an empty cache, and the KV growth keeps that much free. A served step finds the cache
holding blocks cut for other shapes; after a mid-step flush the split segments keep free tails
too short for the next request. 1x B200, V4-Flash, `keep` 5.99 GiB against a 5.94 GiB footprint:
three steps ran out of memory holding 4.9-5.5 GiB at a 256-512 MiB request
. Released first, the step allocates as the probe measured.

Run: ``python -m pytest tests/test_release_before_prompt.py -q``
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

from tnd import memory_probe as mp  # noqa: E402
from tnd import model_runner as MR  # noqa: E402

GIB = 1 << 30


def _runner():
    r = MR.GenerationModelRunner.__new__(MR.GenerationModelRunner)
    r.device = "cuda:0"
    # the B200's fit points (4,096 / 8,192 / 16,384 rows from position 0)
    fit = [(4096, int(1.48 * GIB)), (8192, int(2.97 * GIB)), (16384, int(5.93 * GIB))]
    r.memory_probe = mp.MemoryProbe(rows=16384, fit_points=fit,
                                    other_peaks=[], walk=[], reserved_growth=0,
                                    prefill_bytes=int(5.94 * GIB), setup_bytes=0)
    return r


def _batch(prompt, decodes):
    return {"num_tokens": prompt + decodes, "num_decodes": decodes}


class ReleaseBeforePrompt(unittest.TestCase):

    def run_with(self, r, batch, free):
        calls = []
        with mock.patch("torch.cuda.mem_get_info", lambda *a: (free, 178 * GIB)), \
                mock.patch("torch.cuda.empty_cache", lambda: calls.append(1)):
            got = MR.GenerationModelRunner._release_for_prompt_step(r, batch)
        return got, len(calls)

    def test_a_step_free_memory_cannot_carry_starts_from_an_empty_cache(self):
        """The case the change makes true: a 16,384-row step with 2 decode rows needs the
        5.94 GiB footprint scaled to 16,386 rows; 0.2 GiB free (the cache holds the rest) ->
        released. 6.5 GiB free -> the step fits as it is, no release (and no device wait)."""
        r = _runner()
        self.assertEqual(self.run_with(r, _batch(16384, 2), int(0.2 * GIB)), (True, 1))
        self.assertTrue(r._last_release)
        self.assertEqual(self.run_with(r, _batch(16384, 2), int(6.5 * GIB)), (False, 0))
        self.assertFalse(r._last_release)
        # a smaller step needs less: 4,096 rows fit in 2 GiB (the reserve scaled down)
        self.assertEqual(self.run_with(r, _batch(4096, 0), 2 * GIB), (False, 0))

    def test_verify_rows_are_decode_tokens_not_prompt_tokens(self):
        """MTP verify rows carry 2 tokens each (`num_decode_tokens`). A verify-only step of
        128 rows (256 tokens) has no prompt token, so it never releases (it used to count
        128 prompt tokens and wait for the device at 0 free). A real prompt beside the same
        verify rows still releases."""
        r = _runner()
        verify = {"num_tokens": 256, "num_decodes": 128, "num_decode_tokens": 256}
        self.assertEqual(self.run_with(r, verify, 0), (False, 0))
        mixed = {"num_tokens": 16384 + 256, "num_decodes": 128, "num_decode_tokens": 256}
        self.assertEqual(self.run_with(r, mixed, int(0.2 * GIB)), (True, 1))

    def test_decode_only_no_probe_or_the_override_never_release(self):
        """Boundary: a decode-only step, a runner with no probe, and
        ``TND_RELEASE_BEFORE_PROMPT=0`` never release."""
        r = _runner()
        self.assertEqual(self.run_with(r, _batch(0, 128), 0), (False, 0))
        r2 = _runner()
        r2.memory_probe = None
        self.assertEqual(self.run_with(r2, _batch(16384, 0), 0), (False, 0))
        with mock.patch.object(MR, "_RELEASE_BEFORE_PROMPT", False):
            self.assertEqual(self.run_with(_runner(), _batch(16384, 0), 0), (False, 0))


class ReleaseNotWhenTheCacheHoldsTheStep(unittest.TestCase):
    """4x B300 replicas 2026-11-24: once the KV pool leaves one step's margin, free memory is
    short of it after every prompt step (the margin sits in the cache as the step's own
    segments), so every prompt step released and allocated them again (1x B200 trace: 100 %
    of `q_nc` prompt steps released, 7-12 device allocations each). A cache that holds a
    step at least as large is reused."""

    def drive(self, r, steps):
        """``steps``: [(prompt, decodes, free, reserved)]; returns, per step, whether it
        released and whether it read free device memory."""
        out = []
        for prompt, decodes, free, reserved in steps:
            state = {"reserved": reserved, "released": 0, "mem_reads": 0}

            def mem_get_info(*a):
                state["mem_reads"] += 1
                return (free, 178 * GIB)

            def empty_cache():
                state["released"] += 1
                state["reserved"] = int(0.5 * GIB)    # the cache gave its segments back

            def memory_reserved(*a):
                return state["reserved"]

            with mock.patch("torch.cuda.mem_get_info", mem_get_info), \
                    mock.patch("torch.cuda.empty_cache", empty_cache), \
                    mock.patch("torch.cuda.memory_reserved", memory_reserved):
                b = _batch(prompt, decodes)
                MR.GenerationModelRunner._release_for_prompt_step(r, b)
                state["reserved"] = reserved        # the step ran: its segments are cached
                MR.GenerationModelRunner._note_prompt_cache(r, b)
            out.append((state["released"], state["mem_reads"]))
        return out

    def test_a_step_no_larger_than_the_cached_one_reuses_the_cache(self):
        """The case the change makes true: the first 16,386-row step releases (0.2 GiB
        free); its segments then sit in the cache (reserved 12 GiB), and the next steps of
        16,384 and 16,386 rows reuse them: no release and no driver read of free memory."""
        r = _runner()
        got = self.drive(r, [(16384, 2, int(0.2 * GIB), 12 * GIB),
                             (16384, 0, int(0.2 * GIB), 12 * GIB),
                             (16384, 2, int(0.2 * GIB), 12 * GIB)])
        self.assertEqual(got, [(1, 1), (0, 0), (0, 0)])

    def test_a_larger_step_or_a_cache_released_elsewhere_releases_as_before(self):
        """Boundary: a step of more rows than any since the last release (16,384 + 128
        decode rows after 16,384 + 2) releases; so does a step after something else
        released the cache (the reserved bytes fell from 12 to 3 GiB)."""
        r = _runner()
        got = self.drive(r, [(16384, 2, int(0.2 * GIB), 12 * GIB),
                             (16384, 128, int(0.2 * GIB), 12 * GIB)])
        self.assertEqual(got, [(1, 1), (1, 1)])
        r2 = _runner()
        got = self.drive(r2, [(16384, 2, int(0.2 * GIB), 12 * GIB),
                              (4096, 0, int(0.2 * GIB), 3 * GIB)])
        # 4,096 rows need 1.48 GiB: 0.2 GiB free is short, the cache is gone -> release
        self.assertEqual(got, [(1, 1), (1, 1)])

    def test_decode_steps_between_prompt_steps_keep_the_cache_and_override_off(self):
        """CPU catch: a decode-only step notes nothing, so it does not reset the cached step,
        and ``TND_RELEASE_BEFORE_PROMPT=0`` keeps the old off switch."""
        r = _runner()
        got = self.drive(r, [(8192, 0, int(0.2 * GIB), 9 * GIB),
                             (0, 32, int(0.2 * GIB), 9 * GIB),
                             (8000, 30, int(0.2 * GIB), 9 * GIB)])
        self.assertEqual(got, [(1, 1), (0, 0), (0, 0)])
        with mock.patch.object(MR, "_RELEASE_BEFORE_PROMPT", False):
            r3 = _runner()
            self.assertEqual(self.drive(r3, [(16384, 0, 0, 12 * GIB)]), [(0, 0)])
        with mock.patch.object(MR, "_RELEASE_REUSE_CACHE", False):   # the old rule, A/B
            r4 = _runner()
            got = self.drive(r4, [(16384, 2, int(0.2 * GIB), 12 * GIB),
                                  (16384, 0, int(0.2 * GIB), 12 * GIB)])
            self.assertEqual(got, [(1, 1), (1, 1)])


if __name__ == "__main__":
    unittest.main()

"""GPU-free tests for the serve-step profiler (python/tnd/step_profile.py).

The instrument exists to attribute v71's ~46 ms marginal per sequence
(docs/PERFORMANCE.md), so the arithmetic it prints must be provably right on
any host: the least-squares slope IS the finding, and a wrong slope would
send the fix to the wrong component. No torch, no GPU.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tnd.step_profile import (
    STEP_KINDS, DeviceSpans, LaunchSplit, ReplaySpans, StepProfile, _from_env,
    merged_step_shape, prompt_shape, step_kind, thread_cpu, trace_marks, trace_path_for,
)


class SlopeRecoversTheMarginalCost(unittest.TestCase):
    def test_exact_linear_data(self):
        # t = 170 + 46*r — the shape of v71's measurement.
        p = StepProfile(enabled=True, every=10**9)
        for r in range(1, 33):
            p.record("bridge_decode", r, 170.0 + 46.0 * r)
        s = p.summary("bridge_decode")
        self.assertEqual(s["n"], 32)
        self.assertAlmostEqual(s["slope_ms_per_row"], 46.0, places=6)
        self.assertAlmostEqual(s["intercept_ms"], 170.0, places=6)
        self.assertAlmostEqual(s["mean_ms_rows1"], 216.0, places=6)

    def test_v71_two_point_scenario(self):
        # The two published numbers: 175 ms at batch 1, 1591 ms at batch 32.
        # The slope the instrument must report is (1591-175)/31 = ~45.7 ms/row.
        p = StepProfile(enabled=True, every=10**9)
        p.record("bridge_decode", 1, 175.0)
        p.record("bridge_decode", 32, 1591.0)
        s = p.summary("bridge_decode")
        self.assertAlmostEqual(s["slope_ms_per_row"], (1591.0 - 175.0) / 31,
                               places=6)

    def test_constant_rows_has_no_slope(self):
        # Every step at the same batch size: no per-row cost is inferable and
        # the fit must say so rather than divide by ~0.
        p = StepProfile(enabled=True, every=10**9)
        for _ in range(5):
            p.record("v4_forward", 8, 100.0)
        s = p.summary("v4_forward")
        self.assertIsNone(s["slope_ms_per_row"])
        self.assertIsNone(s["intercept_ms"])
        self.assertAlmostEqual(s["mean_ms"], 100.0, places=6)
        self.assertIsNone(s["mean_ms_rows1"])

    def test_single_observation_has_no_fit(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record("v4_prefill", 2048, 3796.0)
        s = p.summary("v4_prefill")
        self.assertEqual(s["n"], 1)
        self.assertIsNone(s["slope_ms_per_row"])


class DisabledIsInert(unittest.TestCase):
    def test_record_is_a_noop(self):
        p = StepProfile(enabled=False)
        p.record("bridge_step", 4, 50.0)
        self.assertIsNone(p.summary("bridge_step"))
        self.assertEqual(p.phases(), [])

    def test_timed_yields_without_recording(self):
        p = StepProfile(enabled=False)
        ran = False
        with p.timed("bridge_step", 4):
            ran = True
        self.assertTrue(ran)
        self.assertIsNone(p.summary("bridge_step"))


class TimedContextManager(unittest.TestCase):
    def test_records_positive_wall(self):
        p = StepProfile(enabled=True, every=10**9)
        with p.timed("v4_decode_stack", 3):
            sum(range(1000))  # any work; wall must be > 0 either way
        s = p.summary("v4_decode_stack")
        self.assertEqual(s["n"], 1)
        self.assertGreaterEqual(s["mean_ms"], 0.0)

    def test_records_even_when_body_raises(self):
        # A crashing step must still leave its cost in the aggregate —
        # losing the observation that preceded a failure hides exactly the
        # step one most wants to see.
        p = StepProfile(enabled=True, every=10**9)
        with self.assertRaises(ValueError):
            with p.timed("bridge_step", 1):
                raise ValueError("boom")
        self.assertEqual(p.summary("bridge_step")["n"], 1)


class PrintCadence(unittest.TestCase):
    def test_prints_every_n_records_per_phase(self):
        p = StepProfile(enabled=True, every=3)
        buf = io.StringIO()
        with redirect_stdout(buf):
            for r in range(1, 7):
                p.record("bridge_decode", r, 170.0 + 46.0 * r)
        lines = [l for l in buf.getvalue().splitlines() if l]
        self.assertEqual(len(lines), 2)  # at n=3 and n=6
        self.assertIn("[TND_STEP_PROFILE] phase=bridge_decode", lines[0])
        self.assertIn("slope=", lines[1])
        self.assertIn("intercept=", lines[1])

    def test_undefined_fit_prints_na_not_crash(self):
        p = StepProfile(enabled=True, every=1)
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.record("v4_forward", 8, 100.0)
        self.assertIn("slope=n/a", buf.getvalue())

    def test_zero_cadence_degrades_to_print_always(self):
        # A typo'd TND_STEP_PROFILE_EVERY=0 must not divide by zero.
        p = StepProfile(enabled=True, every=0)
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.record("bridge_step", 1, 1.0)
        self.assertIn("[TND_STEP_PROFILE]", buf.getvalue())


class FlushAtShutdown(unittest.TestCase):
    """flush() is the shutdown contract the benchmark harness parses.

    serve.py calls it once at SIGTERM (after the driver drain/join, before EP
    teardown), so the per-phase lines and the one JSON line below are the
    exact final totals — the periodic cadence never prints the last
    ``every − 1`` records.
    """

    # LOCKED FORMAT: the benchmark harness's log parser uses this same
    # pattern verbatim. A DEB whose flushed lines stop fullmatching it breaks
    # the benchmark's exact-stats parser — change the parser first.
    LINE_RE = r"\[TND_STEP_PROFILE\] phase=(\S+) n=(\d+) mean=(-?\d+(?:\.\d+)?)ms mean@rows1=(n/a|-?\d+(?:\.\d+)?ms) slope=(n/a|-?\d+(?:\.\d+)?ms/row) intercept=(n/a|-?\d+(?:\.\d+)?ms)"
    JSON_RE = r"\[TND_STEP_PROFILE_JSON\] (\{.*\})"

    @staticmethod
    def _flush_lines(p: StepProfile, threads=None) -> list[str]:
        # The per-thread CPU line depends on the host; these tests pin the rest of the format, so it is off unless given.
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch("tnd.step_profile.thread_cpu", return_value=threads):
            p.flush()
        return [l for l in buf.getvalue().splitlines() if l]

    def test_one_line_per_phase_then_exactly_one_json_line(self):
        p = StepProfile(enabled=True, every=10**9)
        for r in range(1, 5):
            p.record("bridge_decode", r, 170.0 + 46.0 * r)
        p.record("v4_forward", 8, 100.0)
        lines = self._flush_lines(p)
        # 2 phase lines, then their 2 [TND_STEP_PROFILE_DIST] lines, then the one JSON line
        self.assertEqual(len(lines), 5)
        phase_lines = [l for l in lines if l.startswith("[TND_STEP_PROFILE] ")]
        self.assertEqual(len(phase_lines), 2)
        self.assertEqual(lines[:2], phase_lines)
        self.assertEqual(sum(l.startswith("[TND_STEP_PROFILE_DIST] ") for l in lines), 2)
        json_lines = [l for l in lines if l.startswith("[TND_STEP_PROFILE_JSON] ")]
        self.assertEqual(len(json_lines), 1)
        self.assertEqual(json_lines[0], lines[-1])
        m = re.fullmatch(self.JSON_RE, lines[-1])
        self.assertIsNotNone(m)
        self.assertEqual(json.loads(m.group(1)), p.summary_all())

    def test_thread_cpu_line_comes_just_before_the_json_line(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record("bridge_decode", 4, 200.0)
        threads = {"threads": 3, "cpu_s": 12.5, "by_name": [{"name": "tnd-serve", "threads": 2, "cpu_s": 12.0}]}
        lines = self._flush_lines(p, threads=threads)
        self.assertTrue(lines[-1].startswith("[TND_STEP_PROFILE_JSON] "))
        self.assertEqual(lines[-2], "[TND_STEP_PROFILE_THREADS] " + json.dumps(threads, sort_keys=True))
        self.assertIsNone(re.fullmatch(self.LINE_RE, lines[-2]))      # the autobench phase parser never reads it

    def test_flushed_lines_fullmatch_the_autobench_pattern(self):
        p = StepProfile(enabled=True, every=10**9)
        for r in range(1, 5):
            p.record("bridge_decode", r, 170.0 + 46.0 * r)  # defined fit
        for _ in range(3):
            p.record("v4_forward", 8, 100.0)  # constant rows -> n/a fit
        p.record("v4_prefill", 2048, 3796.0)  # single record -> n/a fit
        lines = self._flush_lines(p)
        phase_lines = [l for l in lines if l.startswith("[TND_STEP_PROFILE] ")]
        self.assertEqual(len(phase_lines), 3)
        for line in phase_lines:
            self.assertIsNotNone(re.fullmatch(self.LINE_RE, line),
                                 f"flushed line broke the locked format: {line!r}")
        # The flushed per-phase line IS the periodic line — same _line().
        self.assertEqual(lines[0], p._line("bridge_decode"))

    def test_disabled_flush_prints_nothing(self):
        p = StepProfile(enabled=False)
        p.record("bridge_step", 4, 50.0)  # no-op while disabled
        self.assertEqual(self._flush_lines(p), [])

    def test_enabled_but_no_records_prints_nothing(self):
        p = StepProfile(enabled=True, every=10**9)
        self.assertEqual(self._flush_lines(p), [])

    def test_rows_total_is_the_sum_of_recorded_rows(self):
        p = StepProfile(enabled=True, every=10**9)
        rows = [1, 7, 32, 32]
        for r in rows:
            p.record("bridge_decode", r, float(r))
        s = p.summary_all()["phases"]["bridge_decode"]
        self.assertEqual(s["rows_total"], sum(rows))
        self.assertEqual(
            sorted(s), ["intercept_ms", "max_ms", "mean_ms", "mean_ms_rows1", "n",
                        "p50_ms", "p90_ms", "p99_ms", "rows_total", "slope_ms_per_row"])
        # And the JSON line round-trips it.
        payload = re.fullmatch(self.JSON_RE, self._flush_lines(p)[-1]).group(1)
        self.assertEqual(json.loads(payload)["phases"]["bridge_decode"]
                         ["rows_total"], sum(rows))

    def test_undefined_fit_is_null_in_json(self):
        # Constant rows: no slope is inferable; the JSON must carry null
        # (json.dumps renders None as null), and parse back to None.
        p = StepProfile(enabled=True, every=10**9)
        for _ in range(5):
            p.record("v4_forward", 8, 100.0)
        line = self._flush_lines(p)[-1]
        payload = json.loads(re.fullmatch(self.JSON_RE, line).group(1))
        self.assertIsNone(payload["phases"]["v4_forward"]["slope_ms_per_row"])
        self.assertIsNone(payload["phases"]["v4_forward"]["intercept_ms"])
        self.assertIn('"slope_ms_per_row": null', line)


class EnvConstruction(unittest.TestCase):
    def test_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_STEP_PROFILE", None)
            os.environ.pop("TND_STEP_PROFILE_EVERY", None)
            p = _from_env()
        self.assertFalse(p.enabled)
        self.assertEqual(p.every, 50)

    def test_env_enables_and_sets_cadence(self):
        with mock.patch.dict(os.environ, {"TND_STEP_PROFILE": "1",
                                          "TND_STEP_PROFILE_EVERY": "7"}):
            p = _from_env()
        self.assertTrue(p.enabled)
        self.assertEqual(p.every, 7)

    def test_sync_default_off(self):
        with mock.patch.dict(os.environ, {"TND_STEP_PROFILE": "1"}):
            os.environ.pop("TND_STEP_PROFILE_SYNC", None)
            p = _from_env()
        self.assertFalse(p.sync)

    def test_env_sync_needs_the_profile_on(self):
        # TND_STEP_PROFILE_SYNC alone must not add device syncs to a server
        # that records nothing.
        with mock.patch.dict(os.environ, {"TND_STEP_PROFILE": "0",
                                          "TND_STEP_PROFILE_SYNC": "1"}):
            self.assertFalse(_from_env().sync)
        with mock.patch.dict(os.environ, {"TND_STEP_PROFILE": "1",
                                          "TND_STEP_PROFILE_SYNC": "1"}):
            self.assertTrue(_from_env().sync)


class SyncedMarks(unittest.TestCase):
    """`now()` is the mark the V4 sub-phases take. With ``sync`` on it waits
    for the device first, so a sub-phase wall includes the GPU work it
    launched (the 2026-11-03 EP4 prefill steps: 335 ms bridge against about
    235 ms of host-timed forward, split unknown)."""

    def test_sync_off_never_calls_the_device(self):
        calls = []
        p = StepProfile(enabled=True, sync=False, sync_fn=lambda: calls.append(1))
        p.now()
        self.assertEqual(calls, [])

    def test_sync_on_waits_before_reading_the_clock(self):
        calls = []
        p = StepProfile(enabled=True, sync=True, sync_fn=lambda: calls.append(1))
        t0 = p.now()
        t1 = p.now()
        self.assertEqual(calls, [1, 1])
        self.assertGreaterEqual(t1, t0)

    def test_disabled_profile_never_syncs(self):
        calls = []
        p = StepProfile(enabled=False, sync=True, sync_fn=lambda: calls.append(1))
        self.assertFalse(p.sync)
        p.now()
        self.assertEqual(calls, [])

    def test_default_sync_fn_runs_without_torch_cuda(self):
        # the module stays torch-free: no CUDA here, the default sync is a no-op
        p = StepProfile(enabled=True, sync=True)
        self.assertIsInstance(p.now(), float)


class SpannedPhase(unittest.TestCase):
    """`span()` records even when the body raises (review 2026-11-03: the
    bridge_model marks used to sit after the try/finally and skip on raise)."""

    def test_records_when_body_raises_and_propagates(self):
        p = StepProfile(enabled=True, every=10**9)
        with self.assertRaises(RuntimeError):
            with p.span("bridge_model", 4):
                raise RuntimeError("boom")
        self.assertEqual(p.summary("bridge_model")["n"], 1)

    def test_disabled_span_records_nothing(self):
        p = StepProfile(enabled=False, sync=True, sync_fn=lambda: 1 / 0)
        with p.span("bridge_model", 4):
            pass
        self.assertIsNone(p.summary("bridge_model"))

    def test_sync_fn_runs_on_start_and_end(self):
        calls = []
        p = StepProfile(enabled=True, sync=True,
                        sync_fn=lambda: calls.append(1))
        with p.span("bridge_model", 4):
            pass
        self.assertEqual(calls, [1, 1])

    def test_sync_fn_failure_does_not_mask_the_body_exception(self):
        def bad_sync():
            raise RuntimeError("sticky cuda error")
        p = StepProfile(enabled=True, sync=True, sync_fn=bad_sync)
        with self.assertRaises(RuntimeError):
            with p.span("bridge_model", 4):
                raise RuntimeError("boom")
        self.assertEqual(p.summary("bridge_model")["n"], 1)


class TheAsyncPathRecordsAWholeStepPhase(unittest.TestCase):
    """`record_bridge` is what the async serve loop has instead of bridge_step.

    `forward_launch` / `forward_collect` never reach
    GenerationModelRunner.forward, so the three phases recorded there are absent
    from every served run. The 2026-11-08 4xB200 run had bridge_model (28.2 ms)
    and no whole-step phase at all, inside a step whose wall was 120.5 ms, so
    ~92 ms was attributed to nothing. These assertions pin the
    replacement's phase names and its classification, because a phase list that
    names the wrong tag reads as "zero cost" rather than as "not measured".
    """

    def test_a_pure_decode_step_records_the_tag_and_its_decode_variant(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_launch", 30, 12.5, num_prefills=0, group_prefill=False)
        self.assertEqual(p.phases(), ["bridge_launch", "bridge_launch_decode"])
        self.assertAlmostEqual(p.summary("bridge_launch")["mean_ms"], 12.5)
        self.assertAlmostEqual(p.summary("bridge_launch_decode")["mean_ms"], 12.5)

    def test_a_prefill_bearing_step_is_not_in_the_decode_population(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_launch", 30, 706.9, num_prefills=1, group_prefill=False)
        self.assertEqual(p.phases(), ["bridge_launch"])

    def test_a_rank_that_only_decodes_while_a_peer_prefills_is_in_both(self):
        # The convoy stall: this rank has no prefill rows of its own, so it is
        # part of the decode population AND of the group-prefill population.
        # bridge_collect_group_prefill is the wait that costs it its tokens.
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_collect", 31, 174.0, num_prefills=0, group_prefill=True)
        self.assertEqual(p.phases(), ["bridge_collect", "bridge_collect_decode",
                                      "bridge_collect_group_prefill"])
        for phase in p.phases():
            self.assertAlmostEqual(p.summary(phase)["mean_ms"], 174.0)

    def test_the_rank_doing_the_prefill_is_only_in_the_group_population(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_collect", 31, 174.0, num_prefills=2, group_prefill=True)
        self.assertEqual(p.phases(), ["bridge_collect", "bridge_collect_group_prefill"])

    def test_a_step_with_no_rows_records_nothing(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_launch", 0, 9.0, num_prefills=0, group_prefill=True)
        self.assertEqual(p.phases(), [])

    def test_a_disabled_profile_records_nothing(self):
        p = StepProfile(enabled=False)
        p.record_bridge("bridge_launch", 30, 12.5, num_prefills=0, group_prefill=True)
        self.assertEqual(p.phases(), [])

    def test_it_is_not_a_context_manager(self):
        # Decorated with @contextmanager by mistake it would return a context
        # manager, run no body and record nothing, which looks like a free step.
        p = StepProfile(enabled=True, every=10**9)
        self.assertIsNone(
            p.record_bridge("bridge_launch", 4, 1.0, num_prefills=0, group_prefill=False))
        self.assertEqual(p.summary("bridge_launch")["n"], 1)

    def test_the_slope_survives_the_classified_variants(self):
        # t = 90 + 1.2*r on the decode population; the variant must carry the
        # same observations, or the two would disagree about one run.
        p = StepProfile(enabled=True, every=10**9)
        for r in range(1, 33):
            p.record_bridge("bridge_collect", r, 90.0 + 1.2 * r, num_prefills=0)
        for phase in ("bridge_collect", "bridge_collect_decode"):
            s = p.summary(phase)
            self.assertEqual(s["n"], 32)
            self.assertAlmostEqual(s["slope_ms_per_row"], 1.2, places=6)
            self.assertAlmostEqual(s["intercept_ms"], 90.0, places=6)


class EveryStepIsExactlyOneKind(unittest.TestCase):
    """`<tag>_decode` and `<tag>_group_prefill` can hold the same step, and on a
    convoy a rank padded for a peer's prompt reports ``num_prefills > 0``
    (one benchmark run: 9,108 + 1,531 = 10,639 on every rank). So neither says
    whether THIS rank ran a prompt. The three kinds do, and they partition."""

    def test_the_three_kinds_cover_every_case_once(self):
        seen = {(gp, own): step_kind(gp, own) for gp in (False, True) for own in (False, True)}
        self.assertEqual(seen[(False, False)], "all_decode")
        self.assertEqual(seen[(True, False)], "peer_prompt")
        self.assertEqual(seen[(False, True)], "own_prompt")
        self.assertEqual(seen[(True, True)], "own_prompt")
        self.assertEqual(set(seen.values()), set(STEP_KINDS))

    def test_the_kind_counts_sum_to_the_tag(self):
        p = StepProfile(enabled=True, every=10**9)
        steps = [(0, False, False)] * 7 + [(3, True, False)] * 4 + [(2, True, True)] * 2 \
            + [(1, False, True)]
        for npf, gp, own in steps:
            p.record_bridge("bridge_launch", 30, 5.0, num_prefills=npf, group_prefill=gp,
                            own_prompt=own)
        n = lambda ph: (p.summary(ph) or {"n": 0})["n"]
        self.assertEqual(n("bridge_launch_all_decode"), 7)
        self.assertEqual(n("bridge_launch_peer_prompt"), 4)
        self.assertEqual(n("bridge_launch_own_prompt"), 3)
        self.assertEqual(sum(n(f"bridge_launch_{k}") for k in STEP_KINDS), n("bridge_launch"))

    def test_a_pad_only_rank_is_a_peer_prompt_step_not_a_decode_step(self):
        # the convoy pads this rank with prefill-shaped rows: num_prefills > 0
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_launch", 30, 215.0, num_prefills=1, group_prefill=True,
                        own_prompt=False)
        self.assertEqual(p.phases(), ["bridge_launch", "bridge_launch_group_prefill",
                                      "bridge_launch_peer_prompt"])

    def test_without_the_flag_the_old_phase_list_is_unchanged(self):
        p = StepProfile(enabled=True, every=10**9)
        p.record_bridge("bridge_launch", 30, 12.5, num_prefills=0, group_prefill=False)
        self.assertEqual(p.phases(), ["bridge_launch", "bridge_launch_decode"])

    def test_a_span_carries_the_kind(self):
        p = StepProfile(enabled=True, every=10**9)
        with p.span("bridge_model", 4, "all_decode"):
            pass
        self.assertEqual(p.phases(), ["bridge_model", "bridge_model_all_decode"])


class TheLaunchSectionsSumToTheLaunch(unittest.TestCase):
    """`LaunchSplit` cuts one launch into consecutive sections. They must sum to
    the launch, or a missing 48 ms can hide between two of them."""

    def _clocked(self, ticks):
        p = StepProfile(enabled=True, every=10**9)
        it = iter(ticks)
        p.now = lambda: next(it)
        return p

    def test_sections_are_consecutive_and_sum_to_the_wall(self):
        # seconds: start 10.000, then cuts at +1, +3, +5.5, +50, +51 ms
        p = self._clocked([10.000, 10.001, 10.003, 10.0055, 10.050, 10.051])
        sp = p.begin_launch(30, "all_decode")
        for ph in ("launch_prep", "launch_inputs", "launch_model", "launch_sample",
                   "launch_store"):
            sp.cut(ph)
        ms = {ph: p.summary(ph)["mean_ms"] for ph in p.phases() if not ph.endswith("decode")}
        self.assertAlmostEqual(ms["launch_prep"], 1.0, places=6)
        self.assertAlmostEqual(ms["launch_inputs"], 2.0, places=6)
        self.assertAlmostEqual(ms["launch_model"], 2.5, places=6)
        self.assertAlmostEqual(ms["launch_sample"], 44.5, places=6)
        self.assertAlmostEqual(ms["launch_store"], 1.0, places=6)
        self.assertAlmostEqual(sum(ms.values()), 51.0, places=6)
        self.assertEqual(sp.cuts, 5)

    def test_each_section_has_its_kind_variant(self):
        p = self._clocked([0.0, 0.002])
        p.begin_launch(8, "peer_prompt").cut("launch_prep")
        self.assertEqual(p.phases(), ["launch_prep", "launch_prep_peer_prompt"])
        self.assertEqual(p.summary("launch_prep_peer_prompt")["n"], 1)

    def test_off_there_is_no_split(self):
        self.assertIsNone(StepProfile(enabled=False).begin_launch(8, "all_decode"))

    def test_the_split_type_is_what_begin_launch_returns(self):
        self.assertIsInstance(StepProfile(enabled=True).begin_launch(1), LaunchSplit)


class _FakeEvent:
    """A timing event: done once `clock` has passed its record time."""
    clock = 0.0

    def __init__(self):
        self.t = None

    def record(self):
        self.t = type(self).queue.pop(0)

    def query(self):
        return self.t <= type(self).clock

    def elapsed_time(self, other):
        return other.t - self.t


class _Ev:
    """Fake CUDA event: `done` is flipped by the test, never by a wait."""
    def __init__(self, t, done=False):
        self.t, self.done, self.waited = t, done, False
    def query(self):
        return self.done
    def synchronize(self):  # ReplaySpans must never call this
        self.waited = True
    def elapsed_time(self, other):
        return other.t - self.t


class DeviceTimeIsReadWithoutASync(unittest.TestCase):
    """`DeviceSpans` reads a pair of events on a LATER call, and only once the
    device has passed the second one. A sync here would put the device time
    back into the host wall it is meant to be compared with."""

    def setUp(self):
        _FakeEvent.clock = 0.0
        self.p = StepProfile(enabled=True, every=10**9)
        self.p.device = DeviceSpans(self.p, event_fn=_FakeEvent)

    def test_a_pair_is_recorded_only_after_the_device_passed_it(self):
        _FakeEvent.queue = [100.0, 149.0, 149.0, 199.0]
        d = self.p.device
        d.stop(d.start("bridge_model_gpu", 30, "all_decode"))
        self.assertEqual(self.p.phases(), [])                 # device not there yet
        _FakeEvent.clock = 150.0
        d.stop(d.start("bridge_model_gpu", 30, "all_decode"))  # drains the first pair
        self.assertEqual(self.p.summary("bridge_model_gpu")["n"], 1)
        self.assertAlmostEqual(self.p.summary("bridge_model_gpu")["mean_ms"], 49.0)
        self.assertAlmostEqual(self.p.summary("bridge_model_gpu_all_decode")["mean_ms"], 49.0)

    def test_flush_drains_what_finished(self):
        _FakeEvent.queue = [10.0, 30.0]
        d = self.p.device
        d.stop(d.start("bridge_model_gpu", 4))
        _FakeEvent.clock = 31.0
        with redirect_stdout(io.StringIO()):
            self.p.flush()
        self.assertAlmostEqual(self.p.summary("bridge_model_gpu")["mean_ms"], 20.0)

    def test_off_or_without_cuda_it_does_nothing(self):
        off = StepProfile(enabled=False)
        self.assertIsNone(off.device.start("bridge_model_gpu", 4))
        off.device.stop(None)
        no_cuda = StepProfile(enabled=True, every=10**9)
        no_cuda.device = DeviceSpans(no_cuda, event_fn=lambda: None)
        self.assertIsNone(no_cuda.device.start("bridge_model_gpu", 4))

    def test_a_pair_that_never_finishes_cannot_grow_the_list(self):
        _FakeEvent.queue = [float(i) for i in range(1, 400)]
        _FakeEvent.clock = -1.0
        d = self.p.device
        for _ in range(DeviceSpans.MAX_PENDING + 20):
            d.stop(d.start("bridge_model_gpu", 1))
        self.assertEqual(len(d._pending), DeviceSpans.MAX_PENDING)


class TheShapeOfAMergedStep(unittest.TestCase):
    """`merged_step_shape` names a merged convoy step's context and fill from
    its segment table. The context is the deepest PROMPT start: a decode row's
    start is its sequence's length and says nothing about the prompt chunks."""

    def test_a_cold_opener(self):
        got = merged_step_shape([(0, 16384, 0)], 16512)
        self.assertEqual((got["ctx"], got["fill"]), ("ctx_0_16k", "full"))
        self.assertEqual((got["prompt_segments"], got["prompt_rows"], got["rows"]),
                         (1, 16384, 16384))

    def test_the_bins_follow_the_deepest_prompt_start(self):
        for start, name in ((0, "ctx_0_16k"), (16383, "ctx_0_16k"),
                            (16384, "ctx_16k_64k"), (65535, "ctx_16k_64k"),
                            (65536, "ctx_64k_128k"), (131071, "ctx_64k_128k"),
                            (131072, "ctx_128k_up"), (245760, "ctx_128k_up")):
            got = merged_step_shape([(0, 4096, 0), (4096, 8192, start)], 8192)
            self.assertEqual(got["ctx"], name, start)

    def test_decode_rows_do_not_set_the_context(self):
        # 30 decode rows at position 170,000 beside one chunk at 20,000
        segs = [(0, 3000, 20000)] + [(3000 + i, 3001 + i, 170000) for i in range(30)]
        got = merged_step_shape(segs, 16512)
        self.assertEqual(got["ctx"], "ctx_16k_64k")
        self.assertEqual((got["prompt_segments"], got["prompt_rows"], got["rows"]),
                         (1, 3000, 3030))

    def test_fill_is_the_ranks_rows_against_the_group(self):
        self.assertEqual(merged_step_shape([(0, 12384, 0)], 16512)["fill"], "full")
        self.assertEqual(merged_step_shape([(0, 12383, 0)], 16512)["fill"], "part")
        self.assertEqual(merged_step_shape([(0, 2, 0)], 0)["fill"], "part")


class ReplaySpansNeverWait(unittest.TestCase):
    """graph_replay_gpu must be read without a host-device sync."""

    def test_unfinished_span_stays_queued_and_is_not_waited_on(self):
        p = StepProfile(enabled=True, every=10**9)
        d = ReplaySpans(p, "graph_replay_gpu")
        e0, e1 = _Ev(0.0), _Ev(7.0)
        d.push(e0, e1, 4)
        self.assertIsNone(p.summary("graph_replay_gpu"))
        self.assertEqual(d.pending(), 1)
        self.assertFalse(e1.waited)

    def test_finished_spans_record_in_order_on_next_push(self):
        p = StepProfile(enabled=True, every=10**9)
        d = ReplaySpans(p, "graph_replay_gpu")
        a = (_Ev(0.0), _Ev(5.0))
        b = (_Ev(10.0), _Ev(17.0))
        d.push(*a, 2)
        a[1].done = True
        d.push(*b, 2)  # b still running
        s = p.summary("graph_replay_gpu")
        self.assertEqual(s["n"], 1)
        self.assertAlmostEqual(s["mean_ms"], 5.0)
        self.assertEqual(d.pending(), 1)
        b[1].done = True
        d.poll()
        s = p.summary("graph_replay_gpu")
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["mean_ms"], 6.0)
        self.assertEqual(d.pending(), 0)

    def test_head_of_line_unfinished_blocks_later_spans(self):
        # Stream order: a later span cannot finish before an earlier one, so
        # poll stops at the first unfinished span instead of skipping it.
        p = StepProfile(enabled=True, every=10**9)
        d = ReplaySpans(p, "graph_replay_gpu")
        a = (_Ev(0.0), _Ev(5.0))
        b = (_Ev(10.0), _Ev(17.0, done=True))
        d.push(*a, 1)
        d.push(*b, 1)
        self.assertIsNone(p.summary("graph_replay_gpu"))
        self.assertEqual(d.pending(), 2)

    def test_cap_drops_oldest_and_counts_it(self):
        p = StepProfile(enabled=True, every=10**9)
        d = ReplaySpans(p, "graph_replay_gpu", cap=2)
        for i in range(5):
            d.push(_Ev(0.0), _Ev(1.0), 1)
        self.assertEqual(d.pending(), 2)
        self.assertEqual(d.dropped, 3)
        # The loss is visible in the profile's output, not only on the object.
        self.assertEqual(p.summary_all()["phases"]["graph_replay_gpu_dropped"]["n"], 3)

    def test_broken_event_is_discarded_not_raised(self):
        class Bad(_Ev):
            def query(self):
                raise RuntimeError("sticky CUDA error")
        p = StepProfile(enabled=True, every=10**9)
        d = ReplaySpans(p, "graph_replay_gpu")
        d.push(_Ev(0.0), Bad(1.0), 1)
        self.assertEqual(d.pending(), 0)
        self.assertIsNone(p.summary("graph_replay_gpu"))


class TheTraceRowNamesWhereALaunchWaited(unittest.TestCase):
    """TND_STEP_TRACE's ninth field: a launch that
    blocks on the GPU must say which section blocked and whether the allocator flushed
    its cache and retried (cudaFree synchronises the device)."""

    def test_sections_sum_to_the_launch_and_carry_the_allocator_delta(self):
        marks = [("lock", 10.0005), ("bind", 10.0015), ("grow", 10.0016), ("tier", 10.0016),
                 ("fwd", 10.3216), ("out", 10.3226)]
        row = trace_marks(10.0, marks, {"num_alloc_retries": 1})
        self.assertEqual(list(row)[:6], ["lock", "bind", "grow", "tier", "fwd", "out"])
        self.assertAlmostEqual(row["fwd"], 320.0, places=3)
        self.assertAlmostEqual(sum(row[k] for k in list(row)[:6]), 322.6, places=3)
        self.assertEqual(row["num_alloc_retries"], 1)

    def test_alloc_delta_counts_since_the_last_read_and_omits_what_did_not_move(self):
        """Boundary: the first read has nothing to compare with; a counter that did not
        move is left out, so a quiet step's row stays small."""
        p = StepProfile(enabled=True)
        stats = iter([{"num_alloc_retries": 2, "num_device_alloc": 40, "num_device_free": 3},
                      {"num_alloc_retries": 3, "num_device_alloc": 41, "num_device_free": 3},
                      {"num_alloc_retries": 3, "num_device_alloc": 41, "num_device_free": 3}])
        fn = lambda: next(stats)                          # noqa: E731
        self.assertEqual(p.alloc_delta(fn), {})
        self.assertEqual(p.alloc_delta(fn), {"num_alloc_retries": 1, "num_device_alloc": 1})
        self.assertEqual(p.alloc_delta(fn), {})

    def test_a_failing_stats_read_never_breaks_the_step(self):
        p = StepProfile(enabled=True)

        def boom():
            raise RuntimeError("no device")
        self.assertEqual(p.alloc_delta(boom), {})

    def test_the_marks_ride_the_step_line_as_its_tenth_element(self):
        """The merge with develop's streamed trace: a launch's marks travel on its
        `StepStamp` and become the step line's tenth element; a step without marks
        keeps the nine columns the header names."""
        env = {k: v for k, v in os.environ.items() if k != "TND_STEP_TRACE"}
        with tempfile.TemporaryDirectory() as d:
            env["TND_STEP_TRACE"] = os.path.join(d, "trace.json")
            with mock.patch.dict(os.environ, env, clear=True):
                p = StepProfile(enabled=True, every=10**9)
            st = p.stamp(1.0, "all_decode", 4, 4)
            st.marks = trace_marks(0.999, [("lock", 1.0), ("fwd", 1.002)], {"num_device_free": 1})
            p.end_step(st, 1.003, 1.004)
            p.end_step(p.stamp(2.0, "all_decode", 4, 4), 2.003, 2.004)
            with redirect_stdout(io.StringIO()):
                p.flush()
            lines = open(env["TND_STEP_TRACE"]).read().splitlines()
        head = json.loads(lines[0])
        self.assertEqual(len(head["columns"]), 9)
        self.assertEqual(head["optional"], ["launch_marks"])
        marked, plain = json.loads(lines[1]), json.loads(lines[2])
        self.assertEqual(len(marked), 10)
        self.assertAlmostEqual(marked[9]["fwd"], 2.0, places=3)
        self.assertEqual(marked[9]["num_device_free"], 1)
        self.assertEqual(len(plain), 9)


def _nearest_rank(xs, pct):
    """The exact nearest-rank percentile of a list, in integer arithmetic."""
    return sorted(xs)[max(-(-len(xs) * pct // 100), 1) - 1]


class TheDistributionOfAPhase(unittest.TestCase):
    """The mean hides a bimodal phase; the histogram must not. Production shape
    (2026-11-21 runs): a decode step is 7.7-21 ms and a step that carries prompt
    rows is 313-586 ms, so one phase mixes two populations a decade apart."""

    BOUND = math.sqrt(1.1) - 1          # 4.88 %, the docstring's stated bound

    @staticmethod
    def _flush_out(p):
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.flush()
        return buf.getvalue().splitlines()

    def test_percentiles_stay_within_the_bound_and_the_mean_is_exact(self):
        fast = [8.0 + 0.5 * math.sin(i) for i in range(1000)]
        slow = [450.0 + 2.5 * i for i in range(30)]
        xs = fast[:500] + slow + fast[500:]
        p = StepProfile(enabled=True, every=10**9)
        for x in xs:
            p.record("bridge_collect", 31, x)
        d = p.dist("bridge_collect")
        for pct in (50, 90, 99):
            exact = _nearest_rank(xs, pct)
            self.assertLessEqual(abs(d[f"p{pct}_ms"] - exact) / exact, self.BOUND + 1e-9,
                                 f"p{pct}: {d[f'p{pct}_ms']} against {exact}")
        self.assertGreater(d["p99_ms"], 400.0)       # the slow population shows at p99
        self.assertLess(d["p90_ms"], 10.0)           # and not at p90
        self.assertEqual(d["max_ms"], round(max(xs), 4))
        self.assertAlmostEqual(p.summary("bridge_collect")["mean_ms"], sum(xs) / len(xs))
        # the bound holds for one sample anywhere from 1.1 us to about 440 s
        for i in range(230):
            v = 0.0011 * 1.09 ** i
            p.record(f"one_{i}", 1, v)
            self.assertLessEqual(abs(p.dist(f"one_{i}")["p50_ms"] - v) / v, self.BOUND + 1e-6)
        # a sample under 1 us reads as 0, and a zero does not raise
        p.record("zero", 1, 0.0)
        self.assertEqual(p.dist("zero")["p99_ms"], 0.0)

    def test_the_profile_line_is_unchanged_and_the_distribution_has_its_own_line(self):
        p = StepProfile(enabled=True, every=2)
        buf = io.StringIO()
        with redirect_stdout(buf):
            for r in range(1, 5):
                p.record("bridge_decode", r, 170.0 + 46.0 * r)
        periodic = buf.getvalue().splitlines()
        want = ("[TND_STEP_PROFILE] phase=bridge_decode n=4 mean=285.0ms mean@rows1=216.0ms "
                "slope=46.0ms/row intercept=170.0ms")
        self.assertEqual(periodic[-1], want)         # same fields, same order, same end
        lines = self._flush_out(p)
        self.assertEqual(lines[0], want)
        self.assertIsNotNone(re.fullmatch(FlushAtShutdown.LINE_RE, lines[0]))
        m = re.fullmatch(r"\[TND_STEP_PROFILE_DIST\] phase=bridge_decode n=4 "
                         r"p50=(\S+)ms p90=(\S+)ms p99=(\S+)ms max=354\.00ms", lines[1])
        self.assertIsNotNone(m, lines[1])
        self.assertLessEqual(abs(float(m.group(1)) - 262.0) / 262.0, self.BOUND + 1e-3)
        self.assertTrue(lines[-1].startswith("[TND_STEP_PROFILE_JSON] "))
        payload = json.loads(lines[-1].split(" ", 1)[1])["phases"]["bridge_decode"]
        self.assertEqual(payload["max_ms"], 354.0)
        self.assertEqual(payload["p50_ms"], p.dist("bridge_decode")["p50_ms"])


class TheKindsTableAnswersTheGapQuestion(unittest.TestCase):
    """``[TND_STEP_KINDS]``: per step kind, the whole step from launch to collect
    and the decode rows that rode in it."""

    def test_a_scripted_sequence_counts_steps_and_decode_rows_per_kind(self):
        p = StepProfile(enabled=True, every=10**9)
        script = ([("all_decode", 30, 8.0)] * 6 + [("peer_prompt", 28, 300.0)] * 2
                  + [("own_prompt", 20, 500.0), ("own_prompt", 25, 1000.0)])
        for kind, dec, ms in script:
            st = p.stamp(100.0, kind, dec + 1, dec)
            p.end_step(st, 100.0 + ms / 1e3 - 0.001, 100.0 + ms / 1e3)
        p.end_step(p.stamp(100.0, "all_decode", 0, 0), 100.0, 100.008)   # no rows: not filed
        k = p.kinds_summary()
        self.assertEqual([(v["n"], v["decode_rows"]) for v in k.values()],
                         [(6, 180), (2, 56), (2, 45)])
        self.assertEqual(list(k), list(STEP_KINDS))
        self.assertAlmostEqual(k["all_decode"]["total_s"], 0.048, places=3)
        self.assertAlmostEqual(k["own_prompt"]["max_ms"], 1000.0, places=2)
        self.assertLessEqual(abs(k["peer_prompt"]["p50_ms"] - 300.0) / 300.0, 0.0489)
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.flush()
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 2)              # no phase was recorded: only the kinds
        self.assertTrue(lines[0].startswith(
            "[TND_STEP_KINDS] all_decode n=6 total_s=0.048 "), lines[0])
        self.assertIn(" | peer_prompt n=2 ", lines[0])
        self.assertIn(" | own_prompt n=2 ", lines[0])
        self.assertTrue(lines[0].endswith("decode_rows=45"))
        self.assertTrue(lines[1].startswith("[TND_STEP_KINDS_JSON] "))
        twin = json.loads(lines[1].split(" ", 1)[1])
        self.assertEqual(twin, {"kinds": k})
        # the reader's question: the share of decode tokens that rode in a prompt step
        rows = {kind: v["decode_rows"] for kind, v in twin["kinds"].items()}
        self.assertAlmostEqual((rows["peer_prompt"] + rows["own_prompt"]) / sum(rows.values()),
                               101 / 281)
        off = StepProfile(enabled=False)
        self.assertIsNone(off.stamp(0.0, "all_decode", 1, 1))
        off.end_step(None, 0.0, 1.0)
        self.assertEqual(off.kinds_summary()["all_decode"]["n"], 0)


class TheStepTrace(unittest.TestCase):
    """``TND_STEP_TRACE``: one line per step, bounded, and off unless named."""

    COLUMNS = ["t_ms", "kind", "dec_rows", "prompt_rows", "prompt_tokens",
               "deepest_start", "launch_ms", "collect_ms", "step_ms"]

    @staticmethod
    def _profile(path, **kw):
        env = dict(os.environ)
        env.pop("TND_STEP_TRACE", None)
        if path:
            env["TND_STEP_TRACE"] = path
        with mock.patch.dict(os.environ, env, clear=True):
            return StepProfile(enabled=True, every=10**9, **kw)

    @staticmethod
    def _step(p, i, shape=None):
        st = p.stamp(1.0 + i, "own_prompt" if shape else "all_decode", 31, 30, shape)
        st.launch_ms = 2.5
        p.end_step(st, 1.2 + i, 1.3 + i)

    def test_one_line_per_step_a_size_bound_and_nothing_when_unset(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.json")
            p = self._profile(path)
            for i in range(5):
                self._step(p, i, (1, 2048, 40960) if i % 2 else None)
            with redirect_stdout(io.StringIO()):
                p.flush()
            lines = open(path).read().splitlines()
            self.assertEqual(json.loads(lines[0])["columns"], self.COLUMNS)
            rows = [json.loads(l) for l in lines[1:]]
            self.assertEqual(len(rows), 5)                       # one line per step
            self.assertEqual([r[1] for r in rows],
                             ["all_decode", "own_prompt", "all_decode", "own_prompt", "all_decode"])
            self.assertEqual(rows[1][2:6], [30, 1, 2048, 40960])
            self.assertAlmostEqual(rows[1][6], 2.5)
            self.assertAlmostEqual(rows[1][7], 100.0, places=2)
            self.assertAlmostEqual(rows[1][8], 300.0, places=2)
            self.assertEqual(rows[0][3:6], [-1, -1, -1])         # shape not given: unknown
            self.assertAlmostEqual(rows[1][0] - rows[0][0], 1000.0, places=2)

            # the bound: the file never passes it, the last line says so, stdout says it once
            path2 = os.path.join(d, "bounded.json")
            q = self._profile(path2, trace_max_bytes=1500)
            buf = io.StringIO()
            with redirect_stdout(buf):
                for i in range(200):
                    self._step(q, i)
            self.assertLessEqual(os.path.getsize(path2), 1500)
            lines2 = open(path2).read().splitlines()
            self.assertIn("stopped", json.loads(lines2[-1]))
            self.assertTrue(0 < len(lines2) - 2 < 200)
            self.assertEqual(buf.getvalue().count("[TND_STEP_TRACE] stopped"), 1)
            self.assertEqual(q.kinds_summary()["all_decode"]["n"], 200)   # the table goes on

            # a file that cannot be opened ends the trace with one line, never a raise
            r = self._profile(os.path.join(d, "no_such_dir", "t.json"))
            buf = io.StringIO()
            with redirect_stdout(buf):
                for i in range(3):
                    self._step(r, i)
            self.assertEqual(buf.getvalue().count("[TND_STEP_TRACE] stopped"), 1)
            self.assertEqual(r.kinds_summary()["all_decode"]["n"], 3)

            # unset: no trace, no file, whatever is recorded
            before = set(os.listdir(d))
            u = self._profile("")
            self.assertEqual(u.trace_path, "")
            for i in range(3):
                self._step(u, i)
            u.trace_step(1.0, "all_decode", 1, None, 1.0, 1.0, 2.0)
            with redirect_stdout(io.StringIO()):
                u.flush()
            self.assertIsNone(u._trace_f)
            self.assertEqual(set(os.listdir(d)), before)

        # the shape columns: pad rows are not prompt rows; the start is the deepest
        import numpy as np
        qsl = np.array([0, 1, 2049, 2050, 5050], dtype=np.int32)   # lens 1, 2048, 1, 3000
        pos = np.zeros(5050, dtype=np.int32)
        pos[0], pos[1], pos[2049], pos[2050] = 500, 40960, 700, 99999
        batch = {"num_reqs": 4, "query_start_loc": qsl, "positions": pos}
        self.assertEqual(prompt_shape(batch, pad_rows={3}), (1, 2048, 40960))
        self.assertEqual(prompt_shape(batch), (2, 5048, 99999))
        self.assertEqual(prompt_shape({"num_reqs": 2, "query_start_loc": np.array([0, 1, 2]),
                                       "positions": np.array([7, 9])}), (0, 0, -1))
        self.assertEqual(prompt_shape({"num_reqs": 2}), (-1, -1, -1))

    def test_an_mtp_line_has_its_own_columns_and_is_not_a_step(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.json")
            p = self._profile(path)
            # outside a served step (a load-time dummy step): no line
            p.trace_mtp_step(0.5, "SS", 8, 0, 0.0, 1.0, 1.0)
            # one MTP step: the forward's line comes first, then the step's own; the
            # runner opens the served step around the forward (`_forward_routed`)
            p.served_step = True
            p.trace_mtp_step(1.0, "SM", 30, 4096, 12.3456, 7.8911, 20.5)
            p.served_step = False
            self._step(p, 0, (1, 4096, 40960))
            p.served_step = True
            p.trace_mtp_step(2.0, "SV", 30, 0, 0.0, 7.5, 7.6)
            p.served_step = False
            self._step(p, 1)
            with redirect_stdout(io.StringIO()):
                p.flush()
            lines = [json.loads(l) for l in open(path).read().splitlines()]
            head = lines[0]
            self.assertEqual(head["columns"], self.COLUMNS)       # step lines unchanged
            self.assertEqual(head["mtp_columns"],
                             ["t_ms", "kind", "verify_rows", "other_token_rows",
                              "other_forward_ms", "verify_forward_ms", "forward_ms"])
            mtp = [l["mtp"] for l in lines[1:] if isinstance(l, dict) and "mtp" in l]
            steps = [l for l in lines[1:] if isinstance(l, list)]
            self.assertEqual(len(steps), 2)                        # a step line is an array
            self.assertTrue(all(len(s) == len(self.COLUMNS) for s in steps))
            self.assertEqual([m[1:] for m in mtp],
                             [["SM", 30, 4096, 12.346, 7.891, 20.5],
                              ["SV", 30, 0, 0.0, 7.5, 7.6]])
            self.assertEqual(p._trace_steps, 2)                    # MTP lines are not steps

            # unset: nothing is written
            u = self._profile("")
            u.served_step = True
            u.trace_mtp_step(1.0, "SV", 1, 0, 0.0, 1.0, 1.0)
            self.assertIsNone(u._trace_f)



class TheHostCostPhasesOfM3(unittest.TestCase):
    """M3: `plan`, `gil_hold` and `d2h`. The C++ bridge records
    `gil_hold` through `record_gil`; `plan` and `d2h` go through `record` and
    `record_kinded` at their call sites."""

    def test_recorded_when_on(self):
        import tnd.step_profile as sp
        for name in ("plan", "gil_hold", "d2h"):
            self.assertIn(f"    {name} ", sp.__doc__)
        p = StepProfile(enabled=True, every=10**9)
        p.record_gil("launch", 8, 0.02, 3.5)
        p.record_gil("collect", 8, 0.01, 1.5)
        p.record("plan", 8, 0.04)
        p.record_kinded("d2h", 8, 2.0, "all_decode")
        self.assertEqual(p.phases(), sorted([
            "d2h", "d2h_all_decode", "gil_hold", "gil_hold_collect",
            "gil_hold_launch", "gil_hold_wait", "plan"]))
        self.assertEqual(p.summary("gil_hold")["n"], 2)
        self.assertAlmostEqual(p.summary("gil_hold")["mean_ms"], 2.5)
        self.assertAlmostEqual(p.summary("gil_hold_wait")["mean_ms"], 0.015)
        self.assertAlmostEqual(p.summary("gil_hold_launch")["mean_ms"], 3.5)

    def test_nothing_recorded_when_off(self):
        p = StepProfile(enabled=False)
        out = io.StringIO()
        with redirect_stdout(out):
            p.record_gil("step", 8, 0.02, 3.5)
            p.record("plan", 8, 0.04)
            p.record_kinded("d2h", 8, 2.0, "all_decode")
            p.flush()
        self.assertEqual(p.phases(), [])
        self.assertEqual(out.getvalue(), "")


class TracePathPerCopy(unittest.TestCase):
    """4x B300 replicas (2026-11-24): the four copies of one `tnd-serve` launch share one
    environment, so one TND_STEP_TRACE path had them write one file between them."""

    def test_gpu_placeholder_names_each_copys_file(self):
        self.assertEqual(trace_path_for("/r/trace_gpu{gpu}.jsonl", {"CUDA_VISIBLE_DEVICES": "2"}),
                         "/r/trace_gpu2.jsonl")
        self.assertEqual(trace_path_for("/r/t{gpu}.jsonl", {"CUDA_VISIBLE_DEVICES": "0,1"}),
                         "/r/t0_1.jsonl")

    def test_a_path_without_the_placeholder_is_unchanged(self):
        self.assertEqual(trace_path_for("/r/t.jsonl", {"CUDA_VISIBLE_DEVICES": "3"}), "/r/t.jsonl")
        self.assertEqual(trace_path_for("/r/t{gpu}.jsonl", {}), "/r/tall.jsonl")


if __name__ == "__main__":
    unittest.main()


class ThreadCpuSumsTicksByThreadName(unittest.TestCase):
    """`thread_cpu` reads /proc/self/task/<tid>/stat; was throttled in 73 % of CFS periods with no line saying
    which thread used the CPU."""

    @staticmethod
    def _task(root, tid, comm, utime, stime):
        os.makedirs(os.path.join(root, str(tid)))
        fields = ["S"] + ["0"] * 10 + [str(utime), str(stime)] + ["0"] * 5
        with open(os.path.join(root, str(tid), "stat"), "w") as fh:
            fh.write(f"{tid} ({comm}) " + " ".join(fields) + "\n")

    def test_groups_by_name_and_survives_parentheses_and_spaces(self):
        hz = os.sysconf("SC_CLK_TCK")
        with tempfile.TemporaryDirectory() as root:
            self._task(root, 1, "tnd-serve", 3 * hz, 1 * hz)
            self._task(root, 2, "tnd-serve", 2 * hz, 0)
            self._task(root, 3, "odd) name (x", 1 * hz, 0)          # comm may hold ")" and spaces
            os.makedirs(os.path.join(root, "4"))                    # a thread that exited: no stat file
            out = thread_cpu(root)
        self.assertEqual(out["threads"], 3)
        self.assertAlmostEqual(out["cpu_s"], 7.0)
        self.assertEqual(out["by_name"][0], {"name": "tnd-serve", "threads": 2, "cpu_s": 6.0})
        self.assertEqual(out["by_name"][1]["name"], "odd) name (x")

    def test_unreadable_task_dir_is_not_measured_not_zero(self):
        self.assertIsNone(thread_cpu("/nonexistent/task"))
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(thread_cpu(root))

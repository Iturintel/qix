"""`TND_AUTOCONFIG_REPORT_FILE`: the auto-config resolved report as a file, not just a log line.

`log_report` writes the same object the `auto-config: resolved` line carries to the path its
`report_path` argument names, or to `TND_AUTOCONFIG_REPORT_FILE` from the `env` mapping it is
passed (the module never reads the process environment itself). The export is opt-in, a failed
write warns once and never stops the launch, and the variable is `PLACEMENT` -- it changes no
setting -- so it never surfaces as an override line.

Every path a test writes lives in that test's own temp directory: no hard-coded shared location,
so parallel runs cannot collide.

CPU only, no torch: the module under test imports none.

    PYTHONPATH=python python3 -m pytest -q tests/test_serve_autoconfig_report_file.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import autoconfig_report as ar  # noqa: E402


def _args():
    return types.SimpleNamespace(max_num_seqs=7, max_prefill_tokens=None,
                                max_num_batched_tokens=512, block_size=16,
                                gpu_memory_utilization=0.9, prefix_caching=True)


def _env(**extra):
    env = {"TND_MAX_PREFILL_TOKENS": "4096", "OMP_NUM_THREADS": "8"}
    env.update(extra)
    return env


def _resolved_payload(logs):
    """The parsed JSON of the one `auto-config: resolved` line in ``logs``.

    Matched on ``auto-config: resolved {`` so the never-raise warning
    (``auto-config: resolved report not written: ...``) can never be mistaken
    for the line."""
    lines = [m for m in logs.output if "auto-config: resolved {" in m]
    assert len(lines) == 1, lines
    i = lines[0].index("auto-config: resolved ") + len("auto-config: resolved ")
    return json.loads(lines[0][i:])


class ReportFileTest(unittest.TestCase):

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name
        self.path = os.path.join(self.dir, "report.json")

    def test_file_payload_equals_the_resolved_line(self):
        env = _env()
        with self.assertLogs(ar.logger, "INFO") as logs:
            ar.log_report(_args(), env, ar.snapshot(env), [], report_path=self.path)
        with open(self.path) as fh:
            on_disk = json.load(fh)
        self.assertEqual(on_disk, _resolved_payload(logs))
        self.assertEqual(on_disk["schema"], 1)
        # A forced variable is an operator setting; one auto-config chose is not.
        self.assertEqual(on_disk["settings"]["TND_MAX_PREFILL_TOKENS"],
                         {"value": "4096", "source": "operator"})
        self.assertEqual(on_disk["settings"]["block_size"], {"value": 16, "source": "auto"})

    def test_env_variable_selects_the_path(self):
        env = _env(**{ar.REPORT_FILE_ENV: self.path})
        with self.assertLogs(ar.logger, "INFO"):
            ar.log_report(_args(), env, ar.snapshot(env), [])
        self.assertTrue(os.path.isfile(self.path))
        with open(self.path) as fh:
            self.assertEqual(json.load(fh)["schema"], 1)

    def test_report_path_argument_beats_the_env_variable(self):
        other = os.path.join(self.dir, "other.json")
        env = _env(**{ar.REPORT_FILE_ENV: other})
        with self.assertLogs(ar.logger, "INFO"):
            ar.log_report(_args(), env, ar.snapshot(env), [], report_path=self.path)
        self.assertTrue(os.path.isfile(self.path))
        self.assertFalse(os.path.exists(other))

    def test_no_path_writes_no_file_and_logs_as_before(self):
        env = _env()
        with self.assertLogs(ar.logger, "INFO") as logs:
            ar.log_report(_args(), env, ar.snapshot(env), [])
        self.assertFalse(os.path.exists(self.path))
        self.assertTrue(any("auto-config: override TND_MAX_PREFILL_TOKENS=4096" in m
                           for m in logs.output))
        self.assertEqual(_resolved_payload(logs)["schema"], 1)

    def test_unwritable_path_warns_once_and_still_logs_the_resolved_line(self):
        # One INFO-level context is enough: assertLogs gates the logger at the
        # requested level and collects every record at or above it, so the
        # WARNING lands in the same `logs` as the resolved line. Nesting a
        # second assertLogs on the same logger would re-gate it at WARNING and
        # drop the INFO lines.
        bad = os.path.join(self.dir, "no", "such", "dir", "report.json")
        env = _env()
        with self.assertLogs(ar.logger, "INFO") as logs:
            ar.log_report(_args(), env, ar.snapshot(env), [], report_path=bad)
        self.assertFalse(os.path.exists(bad))
        warnings = [r for r in logs.records if r.levelno == logging.WARNING]
        self.assertEqual(len(warnings), 1, logs.output)
        self.assertIn(bad, warnings[0].getMessage())
        self.assertIn("not written", warnings[0].getMessage())
        self.assertEqual(_resolved_payload(logs)["schema"], 1)

    def test_a_previous_file_is_overwritten(self):
        with open(self.path, "w") as fh:
            fh.write("stale")
        env = _env()
        with self.assertLogs(ar.logger, "INFO"):
            ar.log_report(_args(), env, ar.snapshot(env), [], report_path=self.path)
        with open(self.path) as fh:
            self.assertEqual(json.load(fh)["schema"], 1)


    def test_multiple_groups_get_distinct_report_files(self):
        for slot in (0, 2):
            env = _env(TND_SERVE_RANKS="4", TND_SERVE_SLOT=str(slot), TND_EP_RANK="0")
            with self.assertLogs(ar.logger, "INFO") as logs:
                ar.log_report(_args(), env, ar.snapshot(env), [], report_path=self.path)
            with open(os.path.join(self.dir, f"report.rank{slot}.json")) as fh:
                self.assertEqual(json.load(fh), _resolved_payload(logs))
        self.assertEqual(sorted(os.listdir(self.dir)), ["report.rank0.json", "report.rank2.json"])

    def test_missing_multi_rank_slot_warns_without_writing_shared_path(self):
        env = _env(TND_SERVE_RANKS="2")
        with self.assertLogs(ar.logger, "INFO") as logs:
            ar.log_report(_args(), env, ar.snapshot(env), [], report_path=self.path)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertTrue(any(record.levelno == logging.WARNING for record in logs.records))

    def test_failed_replace_preserves_previous_report_and_removes_temp_file(self):
        with open(self.path, "w") as fh:
            fh.write("previous")
        env = _env()
        with patch.object(ar.os, "replace", side_effect=OSError("replace failed")):
            with self.assertLogs(ar.logger, "INFO"):
                ar.log_report(_args(), env, ar.snapshot(env), [], report_path=self.path)
        with open(self.path) as fh:
            self.assertEqual(fh.read(), "previous")
        self.assertEqual(os.listdir(self.dir), ["report.json"])


class ReportFileIsPlacementTest(unittest.TestCase):
    """The variable changes no setting, so it is reported under `placement`, never as an
    override line."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "report.json")

    def test_it_is_in_placement(self):
        self.assertIn(ar.REPORT_FILE_ENV, ar.PLACEMENT)

    def test_no_override_line_and_it_is_reported_under_placement(self):
        env = _env(**{ar.REPORT_FILE_ENV: self.path})
        snap = ar.snapshot(env)
        ovr = ar.overrides(snap, [])
        self.assertIn(("TND_MAX_PREFILL_TOKENS", "4096", "env"), ovr)
        self.assertNotIn(ar.REPORT_FILE_ENV, {name for name, _, _ in ovr})
        with self.assertLogs(ar.logger, "INFO") as logs:
            ar.log_report(_args(), env, snap, [])
        self.assertFalse(any("override " + ar.REPORT_FILE_ENV in m for m in logs.output))
        self.assertEqual(_resolved_payload(logs)["placement"][ar.REPORT_FILE_ENV], self.path)
        # The env fallback really wrote it, inside this test's temp directory.
        self.assertTrue(os.path.isfile(self.path))


if __name__ == "__main__":
    unittest.main()

"""TND_TORCH_PROFILE block: the window, the per-half kernel tables, the sort key (CPU, no GPU).

`tnd.model_runner_torch_profile.TorchStepProfile` records `count` prompt-bearing steps after
`skip`, labels the two halves of a split step, and prints one block: a line per step with its
token and row counts, a kernel table per half sorted by device time, and the window's
`key_averages` table sorted by `self_cuda_time_total` with at least 60 rows. A real
`torch.profiler` runs on the CPU here; kernels are attributed by stub events, because a CPU
profile holds none.

Run: ``python -m pytest tests/test_model_runner_torch_profile.py -q``
"""
from __future__ import annotations

import io
import os
import sys
import types
import unittest
from contextlib import redirect_stderr

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from tnd import model_runner_torch_profile as tpp  # noqa: E402


class _Spy:
    """A stopped profile that records the arguments of every ``table`` call."""

    def __init__(self, real):
        self.real, self.calls = real, []

    def events(self):
        return self.real.events()

    def key_averages(self):
        avg, calls = self.real.key_averages(), self.calls

        class _Avg:
            def table(_, **kw):
                calls.append(kw)
                return avg.table(**kw)
        return _Avg()


class TorchProfileBlockTest(unittest.TestCase):

    def test_window_prints_a_kernel_table_per_half_sorted_by_device_time(self):
        # the variable: unset and malformed values give no profiler, a good one a window
        self.assertIsNone(tpp.TorchStepProfile.from_env(env={}))
        self.assertIsNone(tpp.TorchStepProfile.from_env(env={"TND_TORCH_PROFILE": "7"}))
        tp = tpp.TorchStepProfile.from_env(device="cuda:0", env={"TND_TORCH_PROFILE": "1:1"})
        self.assertEqual((tp.skip, tp.count), (1, 1))

        # the window: a decode-only step is not counted, the first prompt step is skipped,
        # the second is recorded; outside the window `labelled` returns the function itself
        mixed = {"num_prefills": 1, "num_decodes": 8, "num_tokens": 1032, "num_reqs": 9,
                 "max_seq_len": 20480}
        fn = lambda: None  # noqa: E731
        self.assertFalse(tp.begin_step({**mixed, "num_prefills": 0}, "whole"))
        self.assertFalse(tp.begin_step(mixed, "split"))
        self.assertIs(tp.labelled(tpp.PROMPT_LABEL, fn), fn)
        self.assertTrue(tp.begin_step(mixed, "split"))
        tp.labelled(tpp.PROMPT_LABEL, lambda: torch.ones(64, 64) @ torch.ones(64, 64))()
        tp.labelled(tpp.DECODE_LABEL, lambda: torch.ones(8, 8).sum())()
        prof, err = tp._prof, io.StringIO()
        with redirect_stderr(err):
            self.assertTrue(tp.end_step())
        text = err.getvalue()
        self.assertIn("kind=split tokens=1032 rows=9 prompt_tokens=1024 prompt_rows=1 "
                      "decode_rows=8 max_seq_len=20480", text)
        self.assertIn("kernels under TND_prompt_half", text)
        self.assertIn("kernels under TND_decode_graph", text)
        self.assertIn("none attributed", text)          # a CPU profile launches no kernel

        # the window table: CUDA time first, 60 rows or more
        spy = _Spy(prof)
        tpp.format_report(spy, tp.steps, tp.skip)
        self.assertEqual(spy.calls[0]["sort_by"], "self_cuda_time_total")
        self.assertGreaterEqual(spy.calls[0]["row_limit"], 60)

        # a kernel is counted under the range that launched it, and the table is ordered
        # by device time
        K = lambda name, us: types.SimpleNamespace(name=name, duration=us)  # noqa: E731
        leaf = types.SimpleNamespace(name="aten::mm", cpu_children=[],
                                     kernels=[K("gemm", 700.0), K("gemm", 300.0)])
        prompt = types.SimpleNamespace(name=tpp.PROMPT_LABEL, cpu_children=[leaf],
                                       kernels=[K("attn", 2000.0)])
        decode = types.SimpleNamespace(name=tpp.DECODE_LABEL, cpu_children=[], kernels=[])
        ranges, agg = tpp.kernels_under([prompt, decode], tpp.PROMPT_LABEL)
        self.assertEqual((ranges, agg["gemm"], agg["attn"]), (1, [2, 1000.0], [1, 2000.0]))
        table = tpp._kernel_table(tpp.PROMPT_LABEL, ranges, agg, tpp.TABLE_ROWS)
        self.assertLess(table.index("attn"), table.index("gemm"))
        self.assertIn("3 launches, 3.000 ms", table)

    def test_decode_window_counts_decode_only_steps(self):
        # `:decode` turns the window to decode-only steps; any other third field is refused
        self.assertIsNone(tpp.TorchStepProfile.from_env(env={"TND_TORCH_PROFILE": "0:1:prompt"}))
        tp = tpp.TorchStepProfile.from_env(env={"TND_TORCH_PROFILE": "1:1:decode"})
        self.assertTrue(tp.decode)
        self.assertFalse(tpp.TorchStepProfile.from_env(env={"TND_TORCH_PROFILE": "1:1"}).decode)

        decode = {"num_prefills": 0, "num_decodes": 6, "num_tokens": 6, "num_reqs": 6,
                  "max_seq_len": 20480}
        mixed = {**decode, "num_prefills": 1, "num_tokens": 1030, "num_reqs": 7}
        self.assertFalse(tp.begin_step(mixed, "whole"))                  # a prompt row: not counted
        self.assertFalse(tp.begin_step({**decode, "num_decodes": 0}, "whole"))   # empty step
        self.assertFalse(tp.begin_step(decode, "whole"))                 # skipped
        self.assertTrue(tp.begin_step(decode, "whole"))
        torch.ones(8, 8).sum()
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertTrue(tp.end_step())
        text = err.getvalue()
        self.assertIn("1 decode-only steps after 1 skipped", text)
        self.assertIn("kind=decode_only tokens=6 rows=6 prompt_tokens=0 prompt_rows=0 "
                      "decode_rows=6", text)
        self.assertIn("kernels under TND_step.decode_only", text)


if __name__ == "__main__":
    unittest.main()

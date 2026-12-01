"""DeepSeek-V4 MTP verify graphs: every key captured at load (M1c, CPU).

V4 MTP production, M1 item (c).

A verify step with B running requests runs 2B token rows. `_verify_paged`
replays a `_VerifyGraphs` graph when `bucket_for(B)` finds a bucket; the
buckets count sequences B, not token rows. Until M1c each key was captured on
first use, inside a served step, and its memory came after the KV pool was
sized. These tests hold:

* every B from 1 to ``max_num_seqs`` has a bucket, powers of two or not (the
  buckets are the decode graph runner's, which always add ``max_num_seqs``);
* `verify_graph_keys` lists the non-selecting key of every bucket, plus one key
  per selecting lane width when selecting graphs are on;
* `capture_verify_graphs` captures exactly those keys, refuses (and says why)
  before the arenas exist, and does nothing without MTP;
* the model runner calls it after the selecting family, so the startup memory
  probe, which runs the same families, counts the graphs.

Run: ``PYTHONPATH=python python tests/test_v4_verify_graphs_at_load.py``.
"""
from __future__ import annotations

import logging
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

import tnd.models.deepseek_v4_runner as R  # noqa: E402
from tnd.cuda_graph import _DEFAULT_BUCKETS  # noqa: E402

_LIMIT = 2051            # V4-Flash: (index_topk + 1) * 4 - 1
_COLS, _BS = 8192, 128   # the LLM API's auto-derived table: 1,048,576 tokens


def runner_buckets(max_num_seqs: int) -> list:
    """`CUDAGraphRunner.__init__`'s rule: the default buckets up to
    ``max_batch_size``, plus ``max_batch_size`` itself."""
    return sorted({b for b in _DEFAULT_BUCKETS if b <= max_num_seqs} | {max_num_seqs})


class _Model(R.V4ForCausalLM):
    """No stack: the two facts the keys need come from constants."""

    graph_ctx_limit = _LIMIT

    def __init__(self, buckets, select=True, bound=True, mtp=True):  # noqa: D107 -- no nn.Module init needed
        object.__setattr__(self, "_verify_graphs", R._VerifyGraphs(buckets) if mtp else None)
        object.__setattr__(self, "_select_graphs", R._SelectGraphs(buckets) if select else None)
        object.__setattr__(self, "_win", types.SimpleNamespace(block_size=_BS) if bound else None)
        object.__setattr__(self, "_comps", {"index": object()} if bound else {})
        object.__setattr__(self, "_trash_block", 7 if bound else None)
        object.__setattr__(self, "_bt_like", (_COLS, torch.int64) if bound else None)
        object.__setattr__(self, "_spec_draft", torch.zeros(4) if bound else None)
        object.__setattr__(self, "stack", types.SimpleNamespace(
            lm_head=types.SimpleNamespace(weight=torch.zeros(1))))

    def _indexed_ratio(self):
        return 4

    def _ep_moes(self):
        return []

    def __getattr__(self, name):  # nn.Module's lookup needs _parameters; there are none
        raise AttributeError(name)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


class BucketCoverageTest(unittest.TestCase):
    def test_every_batch_up_to_max_num_seqs_has_a_bucket(self):
        for mns in list(range(1, 300)) + [384, 512]:
            g = R._VerifyGraphs(runner_buckets(mns))
            for B in range(1, mns + 1):
                Bb = g.bucket_for(B)
                self.assertIsNotNone(Bb, f"max_num_seqs={mns}, B={B}")
                self.assertGreaterEqual(Bb, B)
            self.assertEqual(g.bucket_for(mns), mns)
            self.assertIsNone(g.bucket_for(mns + 1))

    def test_the_named_cases(self):
        self.assertEqual(runner_buckets(32)[-1], 32)
        self.assertEqual(runner_buckets(128), [1, 2, 4, 8, 16, 32, 64, 128])
        self.assertEqual(runner_buckets(256), [1, 2, 4, 8, 16, 32, 64, 128, 256])
        self.assertEqual(runner_buckets(100), [1, 2, 4, 8, 16, 32, 64, 100])
        self.assertEqual(R._VerifyGraphs(runner_buckets(100)).bucket_for(65), 100)


class VerifyGraphKeysTest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1"})
        self.env.start()
        os.environ.pop("TND_V4_SELECT_GRAPH_CTX", None)

    def tearDown(self):
        self.env.stop()

    def test_no_mtp_no_keys(self):
        self.assertEqual(_Model([1, 2], mtp=False).verify_graph_keys(_COLS, _BS), [])

    def test_select_off_gives_the_non_selecting_key_per_bucket(self):
        m = _Model([1, 2, 4, 128], select=False)
        self.assertEqual(m.verify_graph_keys(_COLS, _BS),
                         [(128, None), (4, None), (2, None), (1, None)])

    def test_select_on_adds_every_lane_width_of_the_select_family(self):
        b = runner_buckets(128)
        m = _Model(b)
        keys = m.verify_graph_keys(_COLS, _BS)
        widths = sorted({w for _, w in m.select_graph_keys(_COLS, _BS)})
        self.assertEqual(widths, [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144])
        self.assertEqual(len(keys), len(b) * (1 + len(widths)))
        self.assertEqual({w for _, w in keys}, {None, *widths})
        self.assertEqual([Bb for Bb, _ in keys], sorted([Bb for Bb, _ in keys], reverse=True))
        self.assertEqual(len(set(keys)), len(keys))

    def test_the_lane_widths_stop_at_the_block_table(self):
        os.environ["TND_V4_SELECT_GRAPH_CTX"] = "2048,8192,16384,32768"
        m = _Model([1, 2])
        # 64 blocks of 128 = 8,192 tokens: no wider lane is reachable
        self.assertEqual({w for _, w in m.verify_graph_keys(64, _BS)}, {None, 2048})


class CaptureAtLoadTest(unittest.TestCase):
    def _capture(self, m):
        got = []

        def capture_all(graphs, model, keys, like_bt):
            got.append((list(keys), tuple(like_bt.shape), like_bt.dtype))

        with mock.patch.object(R._VerifyGraphs, "capture_all", capture_all), \
                mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "0"}):
            m.capture_verify_graphs()
        return got

    def test_captures_every_key_with_the_block_table_shape(self):
        m = _Model([1, 2, 4], select=False)
        got = self._capture(m)
        self.assertEqual(got, [([(4, None), (2, None), (1, None)], (1, _COLS), torch.int64)])

    def test_refuses_before_the_arenas_are_bound(self):
        m = _Model([1, 2], bound=False)
        with self.assertLogs(R.logger, logging.WARNING) as cm:
            self.assertEqual(self._capture(m), [])
        self.assertIn("NOT captured at load", "\n".join(cm.output))

    def test_no_mtp_does_nothing(self):
        self.assertEqual(self._capture(_Model([1, 2], mtp=False)), [])

    def test_capture_all_skips_captured_keys(self):
        g = R._VerifyGraphs([1, 2])
        g._graphs[(2, None)] = object()
        seen = []
        g._capture = lambda model, key, Bb, like, kmax=None: seen.append((key, Bb, kmax))
        g.capture_all(None, [(2, None), (1, None), (1, 2048)], torch.empty(1, 4))
        self.assertEqual(seen, [((1, None), 1, None), ((1, 2048), 1, 2048)])


class ModelRunnerHookTest(unittest.TestCase):
    def test_verify_family_runs_after_select(self):
        from tnd.model_runner import capture_model_owned_graphs
        calls = []
        m = types.SimpleNamespace(**{
            f"capture_{n}_graphs": (lambda n=n: calls.append(n))
            for n in ("prefill", "select", "verify")})
        capture_model_owned_graphs(m)
        self.assertEqual(calls, ["prefill", "select", "verify"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

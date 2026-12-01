"""DeepSeek-V4.1 step profiler (``TND_V41_PROFILE=1``, ``tnd.models.deepseek_v41_profile``).

Pinned (CPU, the tiny model of ``test_deepseek_v41_model``):
1. The timers change no result: a prompt step and two decode steps give the same
   logits with the profiler on and off, on the per-row and the one-forward path.
2. Every forward writes one JSON line: the batch shape it was asked for and the
   phase tree (``forward/pass/attention/...``, the MoE, the indexer).
3. Off by default: no timers, no file.
4. ``TND_V41_PROFILE_TORCH`` parses ``<skip>:<count>[:kind]`` and refuses anything else.

    PYTHONPATH=python python3 -m pytest tests/test_deepseek_v41_profile.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


@unittest.skipIf(torch is None, "torch not installed")
class Profile(unittest.TestCase):
    def _run(self, env: dict):
        """A 23-token and a 17-token prompt in one step, then two decode steps.
        Returns (logits per step, the runner)."""
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        with mock.patch.dict(os.environ, env), torch.inference_mode():
            r = V41PagedRunner(eager, num_blocks=40, block_size=BS)
            g = torch.Generator().manual_seed(5)
            a, b = (torch.randint(0, args.vocab_size, (n,), generator=g) for n in (23, 17))
            bt = torch.tensor([[6, 7, 8, 9], [12, 3, 14, 15]], dtype=torch.int32)
            out = []
            lg = r(torch.cat([a, b]), torch.cat([torch.arange(23), torch.arange(17)]),
                   slot_mapping=torch.cat([_slots(bt[0], range(23)), _slots(bt[1], range(17))]),
                   block_table=bt, query_start_loc=torch.tensor([0, 23, 40]))
            out.append(torch.stack([lg[22], lg[39]]))
            cur, pos = torch.stack([lg[22].argmax(), lg[39].argmax()]), torch.tensor([23, 17])
            for _ in range(2):
                lg = r(cur, pos, slot_mapping=torch.cat([_slots(bt[0], [int(pos[0])]),
                                                         _slots(bt[1], [int(pos[1])])]),
                       block_table=bt, query_start_loc=torch.arange(3))
                out.append(lg.clone())
                cur, pos = lg.argmax(-1), pos + 1
        return out, r

    def _lines(self, d):
        files = [f for f in os.listdir(d) if f.endswith(".jsonl")]
        self.assertEqual(len(files), 1, files)
        with open(os.path.join(d, files[0])) as f:
            return [json.loads(x) for x in f]

    def test_same_logits_with_the_profiler_on(self):
        for one in ("0", "1"):
            with self.subTest(one_forward=one), tempfile.TemporaryDirectory() as d:
                off, _ = self._run({"TND_V41_ONE_FORWARD": one, "TND_V41_PROFILE": "0"})
                on, _ = self._run({"TND_V41_ONE_FORWARD": one, "TND_V41_PROFILE": "1",
                                   "TND_V41_PROFILE_DIR": d})
                for k, (x, y) in enumerate(zip(off, on)):
                    self.assertTrue(torch.equal(x, y), f"step {k}: logits differ")

    def test_one_line_per_forward_with_the_phase_tree(self):
        with tempfile.TemporaryDirectory() as d:
            self._run({"TND_V41_ONE_FORWARD": "0", "TND_V41_PROFILE": "1",
                       "TND_V41_PROFILE_DIR": d})
            lines = self._lines(d)
        self.assertEqual([x["step"] for x in lines], [0, 1, 2])
        first, dec = lines[0], lines[1]
        self.assertEqual((first["tokens"], first["rows"], first["multi_rows"],
                          first["prefill_tokens"], first["max_row"], first["max_ctx"]),
                         (40, 2, 2, 40, 23, 23))
        self.assertEqual((dec["tokens"], dec["multi_rows"], dec["decode_rows"]), (2, 0, 2))
        # every slot is real here (no EP pad rows)
        self.assertEqual((first["real_tokens"], first["real_prefill_tokens"]), (40, 40))
        self.assertEqual((dec["real_tokens"], dec["real_prefill_tokens"]), (2, 0))
        self.assertIsNone(first["outside_ms"])
        self.assertIsNotNone(dec["outside_ms"])
        ph = first["phases"]
        # per-row path: one pass per multi-token row
        self.assertEqual(ph["forward/pass"][2], 2)
        for path in ("forward", "forward/pass/attention", "forward/pass/attention/sparse_attn",
                     "forward/pass/moe", "forward/pass/hc_mix"):
            self.assertIn(path, ph)
        self.assertTrue(any(p.startswith("forward/pass/attention/select/index_scores")
                            for p in ph), sorted(ph))
        for gpu_ms, cpu_ms, calls in ph.values():
            self.assertGreaterEqual(gpu_ms, 0.0)
            self.assertGreater(calls, 0)

    def test_one_forward_is_one_pass(self):
        with tempfile.TemporaryDirectory() as d:
            self._run({"TND_V41_ONE_FORWARD": "1", "TND_V41_PROFILE": "1",
                       "TND_V41_PROFILE_DIR": d})
            lines = self._lines(d)
        self.assertEqual(lines[0]["phases"]["forward/pass"][2], 1)
        self.assertTrue(lines[0]["one_forward"])

    def test_off_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"TND_V41_PROFILE_DIR": d}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("TND_V41_PROFILE", None)
                _, r = self._run(env)
            self.assertIsNone(r._prof)
            self.assertEqual(os.listdir(d), [])

    def test_torch_spec(self):
        from tnd.models.deepseek_v41_profile import parse_torch_spec
        self.assertIsNone(parse_torch_spec(""))
        self.assertEqual(parse_torch_spec("3:2"), (3, 2, "any"))
        self.assertEqual(parse_torch_spec("0:1:prefill"), (0, 1, "prefill"))
        for bad in ("3", "a:b", "1:2:sometimes", "-1:2"):
            with self.assertRaises(ValueError):
                parse_torch_spec(bad)


if __name__ == "__main__":
    unittest.main()

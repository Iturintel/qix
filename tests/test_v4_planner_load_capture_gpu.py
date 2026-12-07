"""Load-time captures through the graph planner on a real GPU.

1x B200, 2026-11-17: a chunk-family capture raised (a host-to-device copy inside the
capture) and the whole family ran eager; the select family then died with it, and
later ran eager after an out-of-memory. Each arm here is a toy DeepSeek-V4 in its
own process (`tests/_planner_load_capture_arm.py`) whose families record size by
size through the planner:

* ``fail``: one chunk bucket (128 rows at context 512) and one selecting bucket
  (batch 2 at lane width 128) raise inside their capture. Both families keep their
  other sizes and replay them; the planner's plan for the failed sizes is a cover,
  not eager; the shared pool takes the captures after each failure; nothing is
  poisoned; the argmax tokens of 15 teacher-forced steps equal the all-eager run's.
* ``room``: the largest size of every family needs 1 TiB (as if the startup probe had
  measured it), the room is 1 MiB. The planner refuses that size without
  attempting it (no out-of-memory, nothing poisoned), records the others, and plans
  the refused row count as a cover of them; tokens equal the eager run's.

Replay is not bitwise equal to eager (max 0.023 in a logit on an RTX 5080,
tests/test_v4_kv_lane_capture_gpu.py), so the logits are compared within 0.1 and
the argmax tokens exactly. Needs a host build of `_paged_core` (the planner).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))


def _arm(mode: str, out: str) -> dict:
    r = subprocess.run([sys.executable, os.path.join(_HERE, "_planner_load_capture_arm.py"),
                        mode, out], capture_output=True, timeout=1200, text=True)
    if r.returncode:
        raise AssertionError(f"{mode} arm failed:\n{r.stderr[-3000:]}")
    res = torch.load(out)
    res["log"] = r.stderr
    return res


@unittest.skipUnless(torch.cuda.is_available(), "captures real CUDA graphs")
class PlannerLoadCapture(unittest.TestCase):
    res: dict = {}

    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        for mode in ("eager", "fail", "room", "worth"):
            cls.res[mode] = _arm(mode, os.path.join(d, f"{mode}.pt"))

    def _same_as_eager(self, x):
        e = self.res["eager"]
        self.assertEqual(x["tokens"], e["tokens"])
        diff = max(float((a - b).abs().max()) for a, b in zip(x["logits"], e["logits"]))
        self.assertLess(diff, 0.1)

    def test_a_failed_bucket_costs_that_bucket_only(self):
        x = self.res["fail"]
        fams = x["families"]
        self.assertEqual(fams["chunk context 512"], [256])
        self.assertEqual(fams["chunk context 1024"], [128, 256])
        self.assertEqual(fams["decode lane width 128"], [1, 4])
        self.assertEqual(fams["decode lane width 256"], [1, 2, 4])
        # V4's own decode family under the limit (no "decode graphs" family exists for V4)
        self.assertEqual(fams["decode lane width none (no selection)"], [1, 2, 4])
        self.assertNotIn("decode graphs", fams)
        self.assertEqual(fams["_plan_select_2"][None][1], [2], "the non-selecting lane replays its own 2-row graph")
        self.assertEqual(x["select_failed"], [(2, 128)])
        self.assertNotIn((2, 128), x["select_keys"])
        # the planner covers the failed sizes with the recordings that captured
        route, rows = fams["_plan_select_2"][128]
        self.assertEqual(route, 1, "a cover, not eager")
        self.assertTrue(rows and set(rows) <= {1, 4}, rows)
        for fam in ("prefill", "chunk", "select"):
            self.assertGreater(x["replays"][fam], 0, f"{fam} never replayed")
        self.assertEqual(x["poison"], [])
        self.assertIn("pool stays usable", x["log"])
        self.assertEqual(x["chunk_rows"], (128, 256))
        self._same_as_eager(x)

    def test_a_short_room_records_the_planners_choice(self):
        x = self.res["room"]
        fams = x["families"]
        for C in (512, 1024):
            self.assertEqual(fams[f"chunk context {C}"], [128])
        for w, name in ((128, "128"), (256, "256"), (None, "none (no selection)")):
            self.assertEqual(fams[f"decode lane width {name}"], [1, 2])
            route, rows = fams["_plan_select_4"][w]
            self.assertEqual((route, rows), (1, [2, 2]), "4 rows replay as 2 + 2, not eager")
        self.assertIn("refused for room 4 (needs 1024.00 GiB, room 0.00 GiB)", x["log"])
        self.assertEqual(x["select_failed"], [], "never attempted, so never failed")
        self.assertGreater(x["replays"]["select"], 0)
        self.assertEqual(x["poison"], [])
        self._same_as_eager(x)

    def test_the_worth_rule_records_what_pays_and_leaves_the_unreached_bucket(self):
        """no forced chunk sizes. The 1,024
        bucket serves chunks ending past 512 tokens and the pool holds 400 at
        load: nothing records there, every size is left open with that reason.
        At 512 the sizes are weighed smallest first against eager prices taken
        before any capture. The tokens equal the all-eager run's."""
        x = self.res["worth"]
        fams = x["families"]
        self.assertEqual(fams["chunk context 1024"], [])
        self.assertIn("graph planner family", x["log"])
        self.assertIn("no request can reach this context yet", x["log"])
        self.assertIn("the KV pool holds 400 now", x["log"])
        got = fams["chunk context 512"]
        self.assertTrue(got and got == sorted(got) and set(got) <= {128, 256}, got)
        for w in ("128", "256", "none (no selection)"):    # decode-like: every size records
            self.assertEqual(fams[f"decode lane width {w}"], [1, 2, 4])
        self.assertEqual(x["poison"], [])
        self._same_as_eager(x)


if __name__ == "__main__":
    unittest.main()

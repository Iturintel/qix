"""KV lanes in the model's formats under CUDA-graph capture (plan-2026-11-17 S2).

1x B200, 2026-11-17: with the indexer keys in MXFP4 the chunk family's capture
failed. `Mxfp4Lane.load` built its e2m1 table with `torch.tensor(list, device=cuda)`,
a pageable host-to-device copy, which a capture refuses. This test captures and
replays a toy V4's prefill, chunk and selecting families with each lane packed, on
this machine's GPU, and checks:

* every family captured and replayed (no capture fell back to eager);
* the logits of 15 teacher-forced steps (`tests/_kv_lane_capture_arm.py`) are
  BITWISE equal between the packed arm and its native baseline, both replaying the
  same graphs; and equal between the two eager arms.

Replay against eager is not the comparison: the captured roads pad rows and shapes
and are not bit-equal to the eager roads even with every lane native (max 0.023 in a
logit on the RTX 5080, 2026-11-17), whatever the storage.

The decode family is the model runner's `CUDAGraphRunner`, which needs TND's CUDA
library (`torch.classes.tnd_paged.CUDAGraphBuffers`); a host-only build has none, so
it is not captured here. The prefill, chunk and selecting families are the model's
own and need only Triton.

Baselines (plan rule 2): the keys against native; the entries and the window against
native with ``TND_V4_KV_FP8=1`` (the reference's fp8 rounding), in both arms.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))

CASES = {
    # name: (env of both arms, lanes of the packed arm)
    "index_keys": ({}, "index_keys"),
    "entries": ({"TND_V4_KV_FP8": "1"}, "index_keys,entries"),
    "window": ({"TND_V4_KV_FP8": "1"}, "window"),
    "all": ({"TND_V4_KV_FP8": "1"}, "index_keys,entries,window"),
}


def _arm(kind: str, storage: str, lanes: str, extra: dict, out: str) -> dict:
    env = dict(os.environ)
    env.update(extra)
    env["TND_KV_STORAGE"] = storage
    env["TND_KV_STORAGE_LANES"] = lanes
    r = subprocess.run([sys.executable, os.path.join(_HERE, "_kv_lane_capture_arm.py"), kind, out],
                       env=env, capture_output=True, timeout=1200, text=True)
    if r.returncode:
        raise AssertionError(f"{kind}/{storage}/{lanes} arm failed:\n{r.stderr[-3000:]}")
    return torch.load(out)


def _bitwise(a, b):
    out = []
    for i, (x, y) in enumerate(zip(a["logits"], b["logits"])):
        if not torch.equal(x.view(torch.int32), y.view(torch.int32)):
            out.append((i, float((x - y).abs().max())))
    return out


@unittest.skipUnless(torch.cuda.is_available(), "captures real CUDA graphs")
class PackedLanesCapture(unittest.TestCase):
    res: dict = {}

    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        for name, (extra, lanes) in CASES.items():
            for kind in ("graphs", "eager"):
                key = (tuple(sorted(extra.items())), kind)
                if key not in cls.res:
                    cls.res[key] = _arm(kind, "native", "", extra,
                                        os.path.join(d, f"native_{name}_{kind}.pt"))
                cls.res[(name, kind)] = _arm(kind, "model", lanes, extra,
                                             os.path.join(d, f"{name}_{kind}.pt"))

    def _case(self, name):
        extra, lanes = CASES[name]
        base = tuple(sorted(extra.items()))
        g, e = self.res[(name, "graphs")], self.res[(name, "eager")]
        bg, be = self.res[(base, "graphs")], self.res[(base, "eager")]
        for fam in ("prefill", "chunk", "select"):
            self.assertGreater(g["replays"][fam], 0, f"{name}: {fam} never replayed")
        packed = {"index_keys": g["lanes"].get("index") == "mxfp4",
                  "entries": g["lanes"].get(4) == "fp8_page" and g["lanes"].get(128) == "fp8_page",
                  "window": g["window_page"]}
        for lane in lanes.split(","):
            self.assertTrue(packed[lane], f"{name}: lane {lane} is not packed ({g['lanes']})")
        print(f"\n{name}: replays {g['replays']}, unpacks {g['unpacks']}, "
              f"fused stores {g['fused_stores']}")
        self.assertEqual(_bitwise(g, bg), [], f"{name}: packed vs native, graphs")
        self.assertEqual(_bitwise(e, be), [], f"{name}: packed vs native, eager")
        # the packed readers read pages in place, so a
        # capture with packed lanes takes no more memory than the native capture (1x
        # B200 before it: the select capture held 10.1 GiB with MXFP4 keys against 3.4
        # native, and keys + entries ran out of memory)
        print(f"{name}: capture bytes packed {g['capture_mem']}, native {bg['capture_mem']}")
        for fam in ("prefill_chunk", "select"):
            self.assertLessEqual(g["capture_mem"][fam]["peak_alloc"],
                                 bg["capture_mem"][fam]["peak_alloc"],
                                 f"{name}: the {fam} capture took more memory packed than native")

    def test_index_keys(self):
        self._case("index_keys")

    def test_entries(self):
        self._case("entries")

    def test_window(self):
        self._case("window")

    def test_all_three(self):
        self._case("all")

    def test_all_three_alone_capture_with_the_fused_writers(self):
        """TND_KV_STORAGE=model with no other flag: the fused kv path writes the window
        pages (`norm_rope_write` PAGE branch) inside the captures. No bitwise baseline
        exists for this arm (the entries and the window are rounded where today's
        default is not); asserted: every family captured, replayed, finite logits."""
        d = tempfile.mkdtemp()
        g = _arm("graphs", "model", "", {}, os.path.join(d, "model_graphs.pt"))
        for fam in ("prefill", "chunk", "select"):
            self.assertGreater(g["replays"][fam], 0, fam)
        self.assertTrue(g["window_page"])
        self.assertGreater(g["fused_stores"].get("window/norm_rope_write", 0), 0)
        self.assertTrue(all(bool(torch.isfinite(x).all()) for x in g["logits"]))
        print(f"\nmodel alone: unpacks {g['unpacks']}, fused stores {g['fused_stores']}")


if __name__ == "__main__":
    unittest.main()

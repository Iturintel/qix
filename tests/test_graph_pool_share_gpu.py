"""Shared CUDA-graph pool on a GPU: same logits with sharing on and off, less reserved.

Runs `tests/_graph_pool_share_arm.py v4` twice, each in its own process: once with
``TND_GRAPH_POOL_SHARE=1`` and once with ``TND_GRAPH_POOL_SHARE=0``. The arm captures the decode
`CUDAGraphRunner`, the V4 prefill and chunk graphs and the V4 selecting graphs on a
toy DeepSeek-V4, then runs 15 teacher-forced steps that replay every family, two of
them inside one forward. Asserted:

* every family replayed in both arms;
* the logits of every step are equal between the arms (bitwise on the RTX 5080,
  2026-11-16; the assertion allows a relative L2 of 1e-3, far below what an
  overwritten intermediate would give);
* the shared arm reserves no more than the per-family arm after the captures;
* with sharing on, replaying the other families DOES overwrite prefill-graph output
  buffers (the alias probe), so the copy-out-before-next-replay rule is load-bearing;
  with sharing off it does not.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))


def _arm(share: bool, out: str) -> dict:
    env = dict(os.environ)
    env["TND_GRAPH_POOL_SHARE"] = "1" if share else "0"   # the default is on since 2026-11-16
    subprocess.run([sys.executable, os.path.join(_HERE, "_graph_pool_share_arm.py"), "v4", out],
                   env=env, check=True, capture_output=True, timeout=1200)
    return torch.load(out)


@unittest.skipUnless(torch.cuda.is_available(), "captures real CUDA graphs")
class SharedPoolV4ToyTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        cls.on = _arm(True, os.path.join(d, "on.pt"))
        cls.off = _arm(False, os.path.join(d, "off.pt"))

    def test_every_family_replayed_and_the_pools_are_as_asked(self):
        for r in (self.on, self.off):
            self.assertGreater(r["replays"]["prefill"], 0)
            self.assertGreater(r["replays"]["chunk"], 0)
            self.assertGreater(r["replays"]["select"], 0)
        self.assertEqual(self.on["pools"], {"all": ["decode", "prefill", "chunk", "select"]})
        self.assertEqual(self.off["pools"], {})

    def test_logits_match(self):
        self.assertEqual(len(self.on["logits"]), len(self.off["logits"]))
        for i, (a, b) in enumerate(zip(self.on["logits"], self.off["logits"])):
            rel = float((a - b).norm() / b.norm().clamp_min(1e-12))
            self.assertLess(rel, 1e-3, f"step {i}: rel-L2 {rel:.2e}")
        self.assertEqual(self.on["tokens"], self.off["tokens"])

    def test_sharing_reserves_no_more(self):
        on = self.on["mem"]["after_select"]["reserved"] - self.on["mem"]["before"]["reserved"]
        off = self.off["mem"]["after_select"]["reserved"] - self.off["mem"]["before"]["reserved"]
        print(f"\nreserved by the captures: shared {on / 2**20:.1f} MiB, "
              f"per family {off / 2**20:.1f} MiB")
        self.assertLessEqual(on, off)

    def test_the_alias_probe(self):
        self.assertGreater(self.on["prefill_outputs_overwritten"], 0)
        self.assertEqual(self.off["prefill_outputs_overwritten"], 0)


if __name__ == "__main__":
    unittest.main()

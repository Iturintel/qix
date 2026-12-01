"""`tnd.serve.v4_window_planes_auto`: V4-Flash keeps its sliding window in planes by default.

On one B300 the KV pool goes from 11,514 blocks (1.47 M tokens) to 56,517 (7.23 M) with the
same greedy text (4x B300, 2026-11-04). The rule sets TND_V4_WINDOW_PLANES=1
only when the operator left it unset, the checkpoint is V4-Flash (compress ratios, not V4.1),
the block size equals the sliding window, and no RDMA KV transfer is loaded.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.serve import v4_window_planes_auto  # noqa: E402

FLASH = {"model_type": "deepseek_v4", "compress_ratios": [0, 0, 4, 128], "sliding_window": 128}


def _args(block=128):
    return types.SimpleNamespace(model="m", model_revision=None, block_size=block)


class V4WindowPlanesAutoTest(unittest.TestCase):
    def test_on_for_v4_flash_at_block_128(self):
        env = {}
        self.assertTrue(v4_window_planes_auto(env, _args(), raw=FLASH, rdma=False))
        self.assertEqual("1", env["TND_V4_WINDOW_PLANES"])

    def test_operator_value_wins(self):
        for v in ("0", "1"):
            env = {"TND_V4_WINDOW_PLANES": v}
            self.assertFalse(v4_window_planes_auto(env, _args(), raw=FLASH, rdma=False))
            self.assertEqual(v, env["TND_V4_WINDOW_PLANES"])

    def test_off_elsewhere(self):
        cases = {
            "block size": dict(args=_args(64), raw=FLASH, rdma=False),
            "rdma": dict(args=_args(), raw=FLASH, rdma=True),
            "no ratios": dict(args=_args(), raw={"model_type": "llama", "sliding_window": 128},
                              rdma=False),
        }
        for name, kw in cases.items():
            env = {}
            self.assertFalse(v4_window_planes_auto(env, kw["args"], raw=kw["raw"], rdma=kw["rdma"]),
                             name)
            self.assertNotIn("TND_V4_WINDOW_PLANES", env, name)


if __name__ == "__main__":
    unittest.main()

"""The systemd conffile ships the KV/batching keys commented out, and an unset key means "not
given": auto-config sizes them.

Before 2026-11-10 the conffile shipped TND_NUM_GPU_BLOCKS=4096, TND_BLOCK_SIZE=16,
TND_MAX_NUM_SEQS=64 and TND_MAX_NUM_BATCHED_TOKENS=8192, and the units pass each as
`--flag ${KEY}`. Explicit flags beat auto-config, so every model served through tnd-server.service
ran with them, and DeepSeek-V4 does not build at block 16
(auto-config optimality review, 2026-11-10, D8). systemd turns an unset key
into one empty argument, which `tnd.serve` now drops.

    PYTHONPATH=python python3 -m pytest tests/test_serve_conffile_unset_keys.py -v
"""
from __future__ import annotations

import os
import re
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

from tnd.serve import build_arg_parser, drop_unset_conffile_flags  # noqa: E402

_KEYS = ("TND_NUM_GPU_BLOCKS", "TND_BLOCK_SIZE", "TND_MAX_NUM_SEQS", "TND_MAX_NUM_BATCHED_TOKENS")


class UnsetConffileKeys(unittest.TestCase):

    def test_empty_values_are_dropped(self):
        argv = ["--model", "m", "--num-gpu-blocks", "", "--block-size", "", "--max-num-seqs", "",
                "--max-num-batched-tokens", "", "--model-revision", "", "--sampling-profile", ""]
        self.assertEqual(drop_unset_conffile_flags(argv), ["--model", "m"])

    def test_the_equals_form_too(self):
        self.assertEqual(drop_unset_conffile_flags(["--block-size=", "--model", "m"]), ["--model", "m"])

    def test_set_values_survive(self):
        argv = ["--model", "m", "--block-size", "128", "--max-num-seqs", "64"]
        self.assertEqual(drop_unset_conffile_flags(argv), argv)

    def test_other_flags_are_not_touched(self):
        argv = ["--model", "m", "--host", "", "--chat-template", ""]
        self.assertEqual(drop_unset_conffile_flags(argv), argv)

    def test_the_result_parses_to_the_auto_defaults(self):
        args = build_arg_parser().parse_args(drop_unset_conffile_flags(
            ["--model", "m", "--num-gpu-blocks", "", "--block-size", "", "--max-num-seqs", "",
             "--max-num-batched-tokens", ""]))
        self.assertEqual(args.num_gpu_blocks, 0)        # auto-sized pool
        self.assertIsNone(args.block_size)             # the model decides (128 for V4)
        self.assertIsNone(args.max_num_seqs)           # auto-config decides


class ShippedConffile(unittest.TestCase):
    CONF = open(os.path.join(_REPO, "scripts", "systemd", "tnd-server.conf"), encoding="utf-8").read()

    def test_the_four_keys_ship_commented_out(self):
        for key in _KEYS:
            self.assertNotRegex(self.CONF, rf"(?m)^{key}=", key)
            self.assertRegex(self.CONF, rf"(?m)^# {key}=", key)

    def test_the_overlap_is_left_to_the_code_default(self):
        # D9: the conffile pinned TND_OVERLAP_MODE=0 while python/tnd/config.py defaults it on
        self.assertNotRegex(self.CONF, r"(?m)^TND_OVERLAP_MODE=")
        self.assertRegex(self.CONF, r"(?m)^# TND_OVERLAP_MODE=0")

    def test_the_units_still_pass_them(self):
        # so an operator who sets a key still reaches the server, and an unset one arrives empty
        for unit in ("tnd-server.service.in", "tnd-server@.service", "tnd-server-tp.service"):
            text = open(os.path.join(_REPO, "scripts", "systemd", unit), encoding="utf-8").read()
            for key in _KEYS:
                self.assertRegex(text, r"--[a-z-]+ \$\{" + key + r"\}", f"{unit}: {key}")


if __name__ == "__main__":
    unittest.main()

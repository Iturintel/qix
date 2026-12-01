"""`kv_cap_check_inputs`: what `tnd.serve` hands the C1 check (`ServeLoop::check_seq_capacity`).

C1 (`ServeLoop::check_seq_capacity`) refuses an operator's `--max-blocks-per-seq`
that asks for a longer sequence than the whole KV pool. `kv_cap_check_inputs`
decides the two inputs: whether the cap is the operator's, and how many blocks
the pool can hold. A wrong answer either refuses a default start or lets an
impossible cap through, so the four rules are pinned here.

    PYTHONPATH=python python3 -m pytest tests/test_serve_kv_cap_check_inputs.py -v
"""
from __future__ import annotations

import argparse
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.serve import kv_cap_check_inputs  # noqa: E402


def _runner(capacity=None):
    """A runner with a KV grower that reserved `capacity` blocks, or no grower."""
    if capacity is None:
        return types.SimpleNamespace()
    return types.SimpleNamespace(
        _kv_grower=types.SimpleNamespace(space=types.SimpleNamespace(capacity=capacity)))


class KvCapCheckInputs(unittest.TestCase):

    def test_an_operator_flag_is_explicit_and_a_derived_cap_is_not(self):
        given = argparse.Namespace(max_blocks_per_seq=2126)
        derived = argparse.Namespace(max_blocks_per_seq=None)
        self.assertEqual(kv_cap_check_inputs(given, {}, 4096, _runner(), False), (True, 4096))
        self.assertEqual(kv_cap_check_inputs(derived, {}, 4096, _runner(), False), (False, 4096))

    def test_a_cap_added_by_the_tnd_serve_plan_is_not_the_operators(self):
        args = argparse.Namespace(max_blocks_per_seq=2126)
        for listed in ("max-blocks-per-seq", "--max-blocks-per-seq", "port, --max-blocks-per-seq"):
            with self.subTest(listed=listed):
                explicit, _ = kv_cap_check_inputs(
                    args, {"TND_AUTOCONFIG_ARGS": listed}, 4096, _runner(), False)
                self.assertFalse(explicit)
        explicit, _ = kv_cap_check_inputs(
            args, {"TND_AUTOCONFIG_ARGS": "max-num-seqs"}, 4096, _runner(), False)
        self.assertTrue(explicit)

    def test_with_kv_growth_the_pool_is_the_reserved_capacity(self):
        args = argparse.Namespace(max_blocks_per_seq=2126)
        # First map 1,024 blocks, 8,192 reserved: the check reads 8,192.
        self.assertEqual(kv_cap_check_inputs(args, {}, 1024, _runner(8192), False), (True, 8192))
        # A capacity below the mapped count never lowers the pool.
        self.assertEqual(kv_cap_check_inputs(args, {}, 1024, _runner(512), False), (True, 1024))

    def test_under_tensor_parallelism_the_pool_is_the_agreed_block_count(self):
        args = argparse.Namespace(max_blocks_per_seq=2126)
        self.assertEqual(kv_cap_check_inputs(args, {}, 1024, _runner(8192), True), (True, 1024))


if __name__ == "__main__":
    unittest.main()

"""An operator's DeepSeek-V4 prefill budget gets the step token cap it needs.

`_apply_auto_config` raised `max_num_batched_tokens` to budget + `max_num_seqs` only when it chose
the budget itself. `--max-prefill-tokens 8192` alone therefore kept the parser's 8,192 cap, the
chunk shrank by the decode count every step, and 2x B200 EP2 served 674.3 / 799.2 out tok/s at
c32 / c64 against 887.6 / 1,034.3 with the cap at 16,384
(auto-config optimality review, 2026-11-10, D2).

    PYTHONPATH=python python3 -m pytest tests/test_serve_v4_explicit_budget_step_cap.py -v
"""
from __future__ import annotations

import argparse
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.serve import hold_explicit_v4_budget, v4_step_token_cap  # noqa: E402


def _args(**kw):
    base = dict(max_prefill_tokens=None, max_num_seqs=128, max_num_batched_tokens=8192)
    base.update(kw)
    return argparse.Namespace(**base)


class StepTokenCap(unittest.TestCase):

    def test_the_cap_holds_the_chunk_and_the_decode_rows(self):
        self.assertEqual(v4_step_token_cap(8192, 128, 8192), 8320)
        self.assertEqual(v4_step_token_cap(16384, 128, 8192), 16512)

    def test_a_cap_that_already_holds_them_is_kept(self):
        self.assertEqual(v4_step_token_cap(8192, 128, 16384), 16384)
        self.assertEqual(v4_step_token_cap(16384, 128, 16512), 16512)

    def test_no_budget_means_no_raise(self):
        self.assertEqual(v4_step_token_cap(0, 128, 8192), 8192)
        self.assertEqual(v4_step_token_cap(None, 128, 8192), 8192)


class ExplicitBudget(unittest.TestCase):

    def test_the_flag_alone_raises_the_parser_default(self):
        # the D2 arm: `--max-prefill-tokens 8192`, nothing else
        args = _args(max_prefill_tokens=8192)
        self.assertEqual(hold_explicit_v4_budget(args, env={}), 8320)
        self.assertEqual(args.max_num_batched_tokens, 8320)

    def test_the_env_budget_counts_like_the_flag(self):
        args = _args()
        hold_explicit_v4_budget(args, env={"TND_MAX_PREFILL_TOKENS": "8192"})
        self.assertEqual(args.max_num_batched_tokens, 8320)

    def test_the_flag_outranks_the_env(self):
        args = _args(max_prefill_tokens=4096)
        hold_explicit_v4_budget(args, env={"TND_MAX_PREFILL_TOKENS": "16384"})
        self.assertEqual(args.max_num_batched_tokens, 8192)   # 4,096 + 128 fits already

    def test_the_contract_cap_is_left_alone(self):
        # the hand-set contract: 8,192 budget with a 16,384 cap
        args = _args(max_prefill_tokens=8192, max_num_batched_tokens=16384)
        hold_explicit_v4_budget(args, env={})
        self.assertEqual(args.max_num_batched_tokens, 16384)

    def test_unchunked_and_garbage_budgets_change_nothing(self):
        for args, env in ((_args(max_prefill_tokens=0), {}),
                          (_args(), {"TND_MAX_PREFILL_TOKENS": "lots"}),
                          (_args(), {})):
            hold_explicit_v4_budget(args, env=env)
            self.assertEqual(args.max_num_batched_tokens, 8192)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""DeepSeek-V4 context-prefill flags published by ``tnd.serve`` once the model
type is known.

``_apply_v4_context_defaults`` runs after model detection and before the C++
server is built, so the serve loop (which reads ``TND_V4_CONTEXT_BATCH`` once)
and the Python runner (which reads both flags every step) see one value.

Pins:
  * V4 with nothing set: both flags are published at their default, OFF;
  * an operator value wins, and only 0/1 are accepted;
  * a non-V4 model has both flags removed, so the C++ convoy cannot count
    context rows for a model that never batches them.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

from tnd.serve import _V4_CONTEXT_DEFAULTS, _apply_v4_context_defaults  # noqa: E402

POOLED, BATCH = "TND_V4_CONTEXT_POOLED", "TND_V4_CONTEXT_BATCH"


class V4ContextDefaultsTest(unittest.TestCase):
    def test_defaults_are_off_until_the_matrix_decides(self):
        self.assertEqual(_V4_CONTEXT_DEFAULTS, {POOLED: "0", BATCH: "0"})

    def test_v4_with_nothing_set_publishes_the_defaults(self):
        env = {}
        got = _apply_v4_context_defaults(True, env)
        self.assertEqual(got, {POOLED: "0", BATCH: "0"})
        self.assertEqual(env, {POOLED: "0", BATCH: "0"})

    def test_an_operator_value_wins(self):
        env = {BATCH: "1"}
        got = _apply_v4_context_defaults(True, env)
        self.assertEqual(got, {POOLED: "0", BATCH: "1"})
        self.assertEqual(env[BATCH], "1")

    def test_a_value_other_than_0_or_1_is_refused(self):
        for bad in ("true", "1 ", "10", ""):
            with self.subTest(value=bad), self.assertRaises(SystemExit):
                _apply_v4_context_defaults(True, {POOLED: bad})

    def test_a_non_v4_model_clears_the_flags(self):
        env = {POOLED: "1", BATCH: "1", "OTHER": "x"}
        with self.assertLogs("tnd.serve", level="WARNING"):
            got = _apply_v4_context_defaults(False, env)
        self.assertEqual(got, {})
        self.assertEqual(env, {"OTHER": "x"})

    def test_a_non_v4_model_with_nothing_set_is_untouched(self):
        env = {}
        self.assertEqual(_apply_v4_context_defaults(False, env), {})
        self.assertEqual(env, {})


if __name__ == "__main__":
    unittest.main()

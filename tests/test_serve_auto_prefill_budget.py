"""`--max-prefill-tokens auto` in `tnd.serve`: the serving half of "the prefill
chunk size chooses itself" (the auto prefill budget, L1).

The C++ `ServeLoop` constructor reads two env vars this module publishes after
the DeepSeek-V4 runner has captured its chunk graphs: `TND_MAX_PREFILL_TOKENS`
(the per-step prefill budget) and `TND_PREFILL_CHUNK_BUCKETS` (the chunk sizes
that replay a graph).

Pins:
  * the flag takes ``auto`` beside every int it took before, and refuses junk;
  * auto mode is ``auto``, or neither the flag nor the env set; an explicit
    int (0 included) is not auto mode;
  * auto mode with chunk graphs on and no row list asks for 8,192/4,096/2,048;
    "on" includes TND_V4_CHUNK_GRAPHS unset, the runner's default;
  * the budget is the largest captured size, 2,048 when none captured, and the
    captured sizes go out ascending as the bucket list;
  * an explicit budget publishes no bucket list;
  * under the EP convoy the captured sizes set no budget.

No GPU, no torch, no model load: the helpers take an args namespace, a list of
sizes and an env dict.
"""
import argparse
import contextlib
import io
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

from tnd.serve import (  # noqa: E402
    AUTO_PREFILL_BUDGET,
    _chunk_budget_is_explicit,
    begin_auto_prefill_budget,
    build_arg_parser,
    captured_chunk_graph_rows,
    max_prefill_tokens_arg,
    publish_auto_prefill_budget,
    publish_prefill_itl_target,
    resolve_auto_prefill_budget,
)

_BUDGET = "TND_MAX_PREFILL_TOKENS"
_BUCKETS = "TND_PREFILL_CHUNK_BUCKETS"
_ITL_TARGET = "TND_PREFILL_ITL_TARGET_MS"
_ROWS = "TND_V4_CHUNK_GRAPH_ROWS"
_CHUNK_GRAPHS = "TND_V4_CHUNK_GRAPHS"


def _args(value=None):
    return types.SimpleNamespace(max_prefill_tokens=value)


class FlagTypeTest(unittest.TestCase):

    def test_auto_in_any_case(self):
        for text in ("auto", "AUTO", " Auto "):
            self.assertEqual(AUTO_PREFILL_BUDGET, max_prefill_tokens_arg(text))

    def test_ints_keep_their_meaning(self):
        self.assertEqual(0, max_prefill_tokens_arg("0"))
        self.assertEqual(2048, max_prefill_tokens_arg("2048"))
        self.assertEqual(4096, max_prefill_tokens_arg(" 4096 "))
        self.assertEqual(-1, max_prefill_tokens_arg("-1"))

    def test_junk_is_refused(self):
        for text in ("", "lots", "2.5", "2048,4096", "autox"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=text):
                max_prefill_tokens_arg(text)

    def test_the_parser_takes_auto_and_ints_and_refuses_junk(self):
        p = build_arg_parser()
        self.assertEqual(AUTO_PREFILL_BUDGET, p.parse_args(
            ["--model", "m", "--max-prefill-tokens", "auto"]).max_prefill_tokens)
        self.assertEqual(2048, p.parse_args(
            ["--model", "m", "--max-prefill-tokens", "2048"]).max_prefill_tokens)
        self.assertIsNone(p.parse_args(["--model", "m"]).max_prefill_tokens)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            p.parse_args(["--model", "m", "--max-prefill-tokens", "lots"])

    def test_auto_is_not_an_explicit_budget(self):
        env = {k: v for k, v in os.environ.items() if k != _BUDGET}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(_chunk_budget_is_explicit(_args(AUTO_PREFILL_BUDGET)))
            self.assertTrue(_chunk_budget_is_explicit(_args(2048)))
            self.assertTrue(_chunk_budget_is_explicit(_args(0)))
            self.assertFalse(_chunk_budget_is_explicit(_args(None)))


class ResolveTest(unittest.TestCase):

    def test_the_budget_is_the_largest_captured_size(self):
        self.assertEqual((8192, "2048,4096,8192"), resolve_auto_prefill_budget((8192, 4096, 2048)))

    def test_no_size_is_the_default(self):
        self.assertEqual((2048, ""), resolve_auto_prefill_budget(()))
        self.assertEqual((1024, ""), resolve_auto_prefill_budget((), default=1024))

    def test_one_size_and_duplicates(self):
        self.assertEqual((2048, "2048"), resolve_auto_prefill_budget((2048,)))
        self.assertEqual((4096, "2048,4096"), resolve_auto_prefill_budget([4096, 2048, 4096, 0]))


class BeginTest(unittest.TestCase):
    """Before the runner: is this auto mode, and what does the runner read?"""

    def test_auto_drops_the_flag_and_an_operator_env(self):
        a, env = _args(AUTO_PREFILL_BUDGET), {_BUDGET: "4096"}
        self.assertTrue(begin_auto_prefill_budget(a, env))
        self.assertIsNone(a.max_prefill_tokens, "auto-config fills it as for an absent flag")
        self.assertNotIn(_BUDGET, env, "the flag outranks the env")
        self.assertTrue(a.auto_prefill_budget)

    def test_flag_and_env_absent_is_auto(self):
        a = _args()
        self.assertTrue(begin_auto_prefill_budget(a, {}))
        self.assertTrue(begin_auto_prefill_budget(_args(), {_BUDGET: ""}))

    def test_an_operator_env_without_the_flag_is_not_auto(self):
        a, env = _args(), {_BUDGET: "1024"}
        self.assertFalse(begin_auto_prefill_budget(a, env))
        self.assertEqual({_BUDGET: "1024"}, env)
        self.assertFalse(a.auto_prefill_budget)

    def test_an_explicit_int_is_not_auto(self):
        for v in (0, 2048, 4096):
            a = _args(v)
            self.assertFalse(begin_auto_prefill_budget(a, {}), v)
            self.assertEqual(v, a.max_prefill_tokens)

    def test_auto_with_chunk_graphs_on_asks_for_three_sizes(self):
        env = {_CHUNK_GRAPHS: "1"}
        begin_auto_prefill_budget(_args(AUTO_PREFILL_BUDGET), env)
        self.assertEqual("8192,4096,2048", env[_ROWS])
        env = {_CHUNK_GRAPHS: "1"}
        begin_auto_prefill_budget(_args(), env)
        self.assertEqual("8192,4096,2048", env[_ROWS], "flag and env absent is auto too")

    def test_chunk_graphs_unset_is_on_like_the_runner(self):
        # The runner captures chunk graphs when the variable is unset,
        # so auto mode must ask for the auto sizes then too.
        from tnd.models.deepseek_v4_env import chunk_graphs_on
        self.assertTrue(chunk_graphs_on({}), "the runner's default is on")
        env = {}
        a = _args(AUTO_PREFILL_BUDGET)
        begin_auto_prefill_budget(a, env)
        self.assertEqual("8192,4096,2048", env[_ROWS])
        self.assertTrue(a.auto_chunk_graph_rows)
        env = {}
        begin_auto_prefill_budget(_args(), env)
        self.assertEqual("8192,4096,2048", env[_ROWS], "flag and env absent is auto too")

    def test_serve_and_the_runner_read_one_default(self):
        # One helper, one default: the runner's `chunk_graphs_on` is the shared
        # one, so the two cannot drift apart again. Source check, no torch.
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python", "tnd", "models", "deepseek_v4_runner.py")).read()
        body = src[src.index("def chunk_graphs_on("):src.index("def chunk_graph_rows(")]
        self.assertIn("_v4_env.chunk_graphs_on()", body)
        self.assertNotIn("os.environ", body)

    def test_an_operator_row_list_stands(self):
        env = {_CHUNK_GRAPHS: "1", _ROWS: "4096,2048"}
        begin_auto_prefill_budget(_args(AUTO_PREFILL_BUDGET), env)
        self.assertEqual("4096,2048", env[_ROWS])

    def test_no_row_list_without_chunk_graphs_or_auto(self):
        env = {_CHUNK_GRAPHS: "0"}
        begin_auto_prefill_budget(_args(AUTO_PREFILL_BUDGET), env)
        self.assertNotIn(_ROWS, env, "TND_V4_CHUNK_GRAPHS=0 turns chunk graphs off")
        env = {_CHUNK_GRAPHS: "1"}
        begin_auto_prefill_budget(_args(2048), env)
        self.assertNotIn(_ROWS, env, "an explicit budget keeps today's 2,048-row graphs")


class PublishTest(unittest.TestCase):
    """After the runner: the env the C++ ServeLoop constructor reads."""

    def _auto(self):
        a = _args(AUTO_PREFILL_BUDGET)
        begin_auto_prefill_budget(a, {})
        return a

    def test_auto_publishes_the_budget_and_the_buckets(self):
        a, env = self._auto(), {}
        self.assertEqual(8192, publish_auto_prefill_budget(a, (2048, 4096, 8192), env))
        self.assertEqual({_BUDGET: "8192", _BUCKETS: "2048,4096,8192"}, env)
        self.assertEqual(8192, a.max_prefill_tokens)

    def test_out_of_memory_on_8192_gives_4096(self):
        a, env = self._auto(), {}
        self.assertEqual(4096, publish_auto_prefill_budget(a, (2048, 4096), env))
        self.assertEqual({_BUDGET: "4096", _BUCKETS: "2048,4096"}, env)

    def test_no_chunk_graph_is_todays_2048_and_no_buckets(self):
        # TND_V4_CHUNK_GRAPHS=0: the runner captures no chunk graph, so auto
        # mode serves the 2,048 default and publishes no bucket list. (Unset is
        # on since 2026-10-13; this test read unset as off until 2026-11.)
        a, env = _args(), {_CHUNK_GRAPHS: "0"}
        self.assertTrue(begin_auto_prefill_budget(a, env))
        self.assertEqual(2048, publish_auto_prefill_budget(a, (), env))
        self.assertEqual({_CHUNK_GRAPHS: "0", _BUDGET: "2048"}, env)
        self.assertEqual(2048, a.max_prefill_tokens)

    def test_auto_without_sizes_removes_a_stale_bucket_list(self):
        a, env = self._auto(), {_BUCKETS: "4096"}
        publish_auto_prefill_budget(a, (), env)
        self.assertNotIn(_BUCKETS, env)

    def test_an_explicit_budget_publishes_nothing(self):
        p = build_arg_parser()
        a = p.parse_args(["--model", "m", "--max-prefill-tokens", "2048"])
        env = {_CHUNK_GRAPHS: "1"}
        self.assertFalse(begin_auto_prefill_budget(a, env))
        self.assertIsNone(publish_auto_prefill_budget(a, (2048,), env))
        self.assertEqual({_CHUNK_GRAPHS: "1"}, env)
        self.assertEqual(2048, a.max_prefill_tokens)

    def test_an_operator_env_budget_publishes_nothing(self):
        a, env = _args(), {_BUDGET: "1024"}
        begin_auto_prefill_budget(a, env)
        self.assertIsNone(publish_auto_prefill_budget(a, (2048, 4096), env))
        self.assertEqual({_BUDGET: "1024"}, env)

    def test_the_ep_convoy_keeps_the_default(self):
        a, env = self._auto(), {}
        self.assertEqual(2048, publish_auto_prefill_budget(a, (2048, 4096, 8192), env,
                                                           ep_convoy=True))
        self.assertEqual({_BUDGET: "2048"}, env)


class CapturedRowsTest(unittest.TestCase):
    """What serve.py reads off the runner's model."""

    def test_a_set_gives_its_sizes_ascending(self):
        m = types.SimpleNamespace(_chunk_graphs=types.SimpleNamespace(rows=(4096, 2048)))
        self.assertEqual((2048, 4096), captured_chunk_graph_rows(m))

    def test_a_single_size_gives_one(self):
        m = types.SimpleNamespace(_chunk_graphs=types.SimpleNamespace(rows=2048))
        self.assertEqual((2048,), captured_chunk_graph_rows(m))

    def test_nothing_captured_or_another_model_gives_none(self):
        self.assertEqual((), captured_chunk_graph_rows(types.SimpleNamespace(_chunk_graphs=None)))
        self.assertEqual((), captured_chunk_graph_rows(types.SimpleNamespace()))
        self.assertEqual((), captured_chunk_graph_rows(None))


class PrefillItlTargetTest(unittest.TestCase):
    """S3 of the V4 TP prefill/decode schedule:
    `--prefill-itl-target-ms` and the 120 ms V4 TP default."""

    def test_parser_accepts_prefill_itl_target_ms(self):
        p = build_arg_parser()
        self.assertIsNone(p.parse_args(["--model", "m"]).prefill_itl_target_ms)
        self.assertEqual(
            150.0,
            p.parse_args(["--model", "m", "--prefill-itl-target-ms", "150"]).prefill_itl_target_ms,
        )

    def test_no_target_without_a_flag_even_on_v4_tp(self):
        """S3 is off unless an operator asks for it, on every layout: at 120 ms under
        TP=4 the c8 cell took 238.5 s against 188.1 s (+27 %, 2026-10-26), so the
        default may not turn it on."""
        a = types.SimpleNamespace(prefill_itl_target_ms=None)
        env = {}
        res = publish_prefill_itl_target(
            a,
            (8192, 4096, 2048, 1024, 512, 256, 128),
            env,
            is_v4_runner=True,
            tp_world_size=4,
        )
        self.assertIsNone(res)
        self.assertEqual({}, env)

    def test_the_flag_publishes_the_target_and_the_buckets(self):
        env = {_ITL_TARGET: "90"}
        res = publish_prefill_itl_target(
            types.SimpleNamespace(prefill_itl_target_ms=150.0),
            (2048, 4096, 8192),
            env,
            is_v4_runner=True,
            tp_world_size=4,
        )
        self.assertEqual(150.0, res)
        self.assertEqual("150", env[_ITL_TARGET])
        self.assertEqual("2048,4096,8192", env[_BUCKETS])

        # Explicit 0 turns it off and does not publish buckets.
        env_zero = {}
        res_zero = publish_prefill_itl_target(
            types.SimpleNamespace(prefill_itl_target_ms=0.0),
            (2048, 4096, 8192),
            env_zero,
            is_v4_runner=True,
            tp_world_size=4,
        )
        self.assertEqual(0.0, res_zero)
        self.assertEqual("0", env_zero[_ITL_TARGET])
        self.assertNotIn(_BUCKETS, env_zero)

    def test_under_the_ep_convoy_the_buckets_come_from_the_step_budget(self):
        env = {}
        res = publish_prefill_itl_target(
            types.SimpleNamespace(prefill_itl_target_ms=250.0, max_prefill_tokens=16384),
            (2048,), env, is_v4_runner=True, ep_convoy=True)
        self.assertEqual(250.0, res)
        self.assertEqual("4096,8192,16384", env[_BUCKETS])
        # an operator's list is kept
        env = {_BUCKETS: "2048,4096"}
        publish_prefill_itl_target(
            types.SimpleNamespace(prefill_itl_target_ms=250.0, max_prefill_tokens=16384),
            (2048,), env, is_v4_runner=True, ep_convoy=True)
        self.assertEqual("2048,4096", env[_BUCKETS])
        # no target, no buckets
        env = {}
        publish_prefill_itl_target(
            types.SimpleNamespace(prefill_itl_target_ms=None, max_prefill_tokens=16384),
            (2048,), env, is_v4_runner=True, ep_convoy=True)
        self.assertEqual({}, env)

    def test_convoy_buckets_are_block_multiples(self):
        from tnd.serve import convoy_itl_buckets
        self.assertEqual("4096,8192,16384", convoy_itl_buckets(16384))
        self.assertEqual("4096,8192,16512", convoy_itl_buckets(16512))
        self.assertEqual("128,256", convoy_itl_buckets(300))
        self.assertEqual("", convoy_itl_buckets(None))
        self.assertEqual("", convoy_itl_buckets(100))

    def test_single_gpu_or_ep_convoy_leaves_target_unset(self):
        for kw in (
            dict(is_v4_runner=True, tp_world_size=1),
            dict(is_v4_runner=False, tp_world_size=4),
            dict(is_v4_runner=True, tp_world_size=4),
            dict(is_v4_runner=True, tp_world_size=4, ep_convoy=True),
        ):
            env = {}
            res = publish_prefill_itl_target(
                types.SimpleNamespace(prefill_itl_target_ms=None),
                (2048, 4096, 8192),
                env,
                **kw,
            )
            self.assertIsNone(res, kw)
            self.assertEqual({}, env, kw)


if __name__ == "__main__":
    unittest.main()

"""Chunked-prefill / prefix-caching resolution in `tnd.serve`.

Both settings need the FlashInfer paged-prefill runner: they are the only two
ways a prefill row can carry cached context (kv_len > q_len), and every other
prefill arm is prefix-blind. Serving one of them without that runner used to
raise inside the forward callback, cross pybind11 into the C++ driver thread,
and abort the process on the first request.

Pins three separable things:
  * the CLI can express "off" (0) and "unset" (absent) distinctly,
  * an operator-set TND_MAX_PREFILL_TOKENS outranks auto-config,
  * an unsupported *explicit* request refuses to start, while an unsupported
    *default* is downgraded and serves.
"""
import os
import types
import unittest
from unittest import mock

from tnd.serve import (
    _chunk_budget_is_explicit,
    _resolve_paged_prefill_dependents,
    build_arg_parser,
)


def _no_chunk_env():
    env = {k: v for k, v in os.environ.items()
           if k != "TND_MAX_PREFILL_TOKENS"}
    return mock.patch.dict(os.environ, env, clear=True)


class ChunkBudgetCli(unittest.TestCase):
    """`0` and "absent" must be different values, not both falsy."""

    def test_absent_is_none(self):
        args = build_arg_parser().parse_args(["--model", "m"])
        self.assertIsNone(args.max_prefill_tokens)

    def test_explicit_zero_is_zero(self):
        # default=0 made this indistinguishable from absent, so the `> 0` export
        # test dropped it and auto-config then overwrote it with 1024 — asking
        # for unchunked prefill silently produced chunked prefill.
        args = build_arg_parser().parse_args(
            ["--model", "m", "--max-prefill-tokens", "0"])
        self.assertEqual(args.max_prefill_tokens, 0)

    def test_explicit_positive_is_kept(self):
        args = build_arg_parser().parse_args(
            ["--model", "m", "--max-prefill-tokens", "512"])
        self.assertEqual(args.max_prefill_tokens, 512)


class PrefixCachingCli(unittest.TestCase):
    """Tri-state: absent is not the same as an explicit request for the default."""

    def test_absent_is_none(self):
        args = build_arg_parser().parse_args(["--model", "m"])
        self.assertIsNone(args.prefix_caching)

    def test_explicit_on_is_true(self):
        args = build_arg_parser().parse_args(["--model", "m", "--prefix-caching"])
        self.assertIs(args.prefix_caching, True)

    def test_explicit_off_is_false(self):
        args = build_arg_parser().parse_args(
            ["--model", "m", "--no-prefix-caching"])
        self.assertIs(args.prefix_caching, False)


class AutoConfigDefersToOperator(unittest.TestCase):
    """Neither an explicit 0 nor a pre-set env may be overwritten."""

    def _args(self, max_prefill_tokens):
        return types.SimpleNamespace(
            max_num_seqs=128, expected_seq_len=1_225,
            max_prefill_tokens=max_prefill_tokens,
            quantization="skip", model="unused", model_revision=None,
            trust_remote_code=False,
            gpu_memory_utilization=0.85,
        )

    def _apply(self, args):
        from tnd import serve as S
        with mock.patch.object(S, "_device_profile", return_value={
                 "name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0,
                 "bandwidth_gbs": 1555.0, "sms": 108, "cc": "8.0"}), \
             mock.patch.object(S, "_estimate_pool_tokens", return_value=295_408), \
             mock.patch("transformers.AutoConfig.from_pretrained",
                        return_value=types.SimpleNamespace(
                            num_hidden_layers=28, num_key_value_heads=4,
                            num_attention_heads=28, hidden_size=3584,
                            intermediate_size=18944, vocab_size=152064)):
            S._apply_auto_config(args, explicit_max_num_seqs=True)

    def test_explicit_zero_survives(self):
        args = self._args(0)
        with _no_chunk_env():
            self._apply(args)
            self.assertEqual(args.max_prefill_tokens, 0)
            self.assertIsNone(os.environ.get("TND_MAX_PREFILL_TOKENS"))

    def test_preset_env_survives(self):
        # The --max-prefill-tokens help text promises this: omit the flag to
        # keep an operator-set TND_MAX_PREFILL_TOKENS.
        args = self._args(None)
        with _no_chunk_env():
            os.environ["TND_MAX_PREFILL_TOKENS"] = "256"
            self._apply(args)
            self.assertEqual(os.environ["TND_MAX_PREFILL_TOKENS"], "256")

    def test_absent_flag_and_no_env_still_derives(self):
        # Deferring to the operator must not disable derivation outright.
        args = self._args(None)
        with _no_chunk_env():
            self._apply(args)
            self.assertEqual(args.max_prefill_tokens, 1024)  # A100 optimum
            self.assertEqual(os.environ["TND_MAX_PREFILL_TOKENS"], "1024")


class ChunkBudgetExplicitness(unittest.TestCase):
    """Which budgets count as an operator request, and so refuse to downgrade."""

    def _args(self, max_prefill_tokens):
        return types.SimpleNamespace(max_prefill_tokens=max_prefill_tokens)

    def test_neither_flag_nor_env_is_automatic(self):
        with _no_chunk_env():
            self.assertFalse(_chunk_budget_is_explicit(self._args(None)))

    def test_flag_counts(self):
        with _no_chunk_env():
            self.assertTrue(_chunk_budget_is_explicit(self._args(512)))
            self.assertTrue(_chunk_budget_is_explicit(self._args(0)))

    def test_env_counts(self):
        # The env var is the documented flag-free way to set the budget, so an
        # unsupported env-set budget must refuse to start rather than be
        # silently downgraded like an auto-derived one.
        with _no_chunk_env():
            os.environ["TND_MAX_PREFILL_TOKENS"] = "512"
            self.assertTrue(_chunk_budget_is_explicit(self._args(None)))

    def test_empty_env_does_not_count(self):
        with _no_chunk_env():
            os.environ["TND_MAX_PREFILL_TOKENS"] = ""
            self.assertFalse(_chunk_budget_is_explicit(self._args(None)))


class PagedPrefillAvailable(unittest.TestCase):
    def test_nothing_is_touched(self):
        budget, caching, warns = _resolve_paged_prefill_dependents(
            has_paged_prefill=True, chunk_budget=512,
            explicit_chunk_budget=False, prefix_caching=True,
            explicit_prefix_caching=False)
        self.assertEqual((budget, caching, warns), (512, True, []))


class PagedPrefillMissing(unittest.TestCase):
    def _resolve(self, **kw):
        base = dict(has_paged_prefill=False, chunk_budget=0,
                    explicit_chunk_budget=False, prefix_caching=False,
                    explicit_prefix_caching=False)
        base.update(kw)
        return _resolve_paged_prefill_dependents(**base)

    def test_derived_budget_is_downgraded_not_fatal(self):
        # auto-config is on by default, so refusing to start here would break
        # every FlashInfer-less deployment that never asked for chunking.
        budget, _, warns = self._resolve(chunk_budget=1024)
        self.assertEqual(budget, 0)
        self.assertEqual(len(warns), 1)
        self.assertIn("UNCHUNKED", warns[0])

    def test_explicit_budget_refuses_to_start(self):
        with self.assertRaises(SystemExit) as cm:
            self._resolve(chunk_budget=1024, explicit_chunk_budget=True)
        self.assertIn("--max-prefill-tokens", str(cm.exception))

    def test_explicit_zero_budget_is_not_an_error(self):
        # 0 needs no paged-prefill runner, so the explicit flag must not trip
        # the refusal just by being explicit.
        budget, _, warns = self._resolve(chunk_budget=0,
                                         explicit_chunk_budget=True)
        self.assertEqual((budget, warns), (0, []))

    def test_default_prefix_caching_is_disabled_not_fatal(self):
        _, caching, warns = self._resolve(prefix_caching=True)
        self.assertFalse(caching)
        self.assertEqual(len(warns), 1)
        self.assertIn("DISABLED", warns[0])

    def test_explicit_prefix_caching_refuses_to_start(self):
        with self.assertRaises(SystemExit) as cm:
            self._resolve(prefix_caching=True, explicit_prefix_caching=True)
        self.assertIn("--prefix-caching", str(cm.exception))

    def test_explicitly_disabled_prefix_caching_is_silent(self):
        _, caching, warns = self._resolve(prefix_caching=False,
                                          explicit_prefix_caching=True)
        self.assertFalse(caching)
        self.assertEqual(warns, [])

    def test_both_defaults_downgrade_together(self):
        budget, caching, warns = self._resolve(chunk_budget=512,
                                               prefix_caching=True)
        self.assertEqual((budget, caching), (0, False))
        self.assertEqual(len(warns), 2)

    def test_explicit_budget_wins_the_race_to_fail(self):
        # The chunk budget is checked first, so an operator who asked for both
        # is told about the one they passed a value for.
        with self.assertRaises(SystemExit) as cm:
            self._resolve(chunk_budget=512, explicit_chunk_budget=True,
                          prefix_caching=True, explicit_prefix_caching=True)
        self.assertIn("--max-prefill-tokens", str(cm.exception))


if __name__ == "__main__":
    unittest.main()


class ModelHandlesContextPrefill(unittest.TestCase):
    """A model that attends its own chunked rows (DeepSeek-V4's
    `handles_context_prefill`) keeps a chunk budget without FlashInfer and gets a
    default one; prefix caching still needs the paged-prefill runner."""

    def _resolve(self, **kw):
        base = dict(has_paged_prefill=False, chunk_budget=0,
                    explicit_chunk_budget=False, prefix_caching=False,
                    explicit_prefix_caching=False,
                    model_handles_context_prefill=True)
        base.update(kw)
        return _resolve_paged_prefill_dependents(**base)

    def test_no_budget_gets_the_default_with_a_warning(self):
        from tnd.serve import _CONTEXT_PREFILL_DEFAULT_BUDGET
        budget, _, warns = self._resolve()
        self.assertEqual(budget, _CONTEXT_PREFILL_DEFAULT_BUDGET)
        self.assertEqual(len(warns), 1)
        self.assertIn("prefill budget defaulted", warns[0])

    def test_an_explicit_budget_is_kept_not_refused(self):
        budget, _, warns = self._resolve(chunk_budget=1024, explicit_chunk_budget=True)
        self.assertEqual((budget, warns), (1024, []))

    def test_an_explicit_zero_means_unchunked(self):
        budget, _, warns = self._resolve(chunk_budget=0, explicit_chunk_budget=True)
        self.assertEqual((budget, warns), (0, []))

    def test_an_auto_config_budget_is_kept(self):
        budget, _, warns = self._resolve(chunk_budget=4096)
        self.assertEqual((budget, warns), (4096, []))

    def test_prefix_caching_still_needs_the_runner(self):
        _, caching, warns = self._resolve(prefix_caching=True)
        self.assertFalse(caching)
        self.assertTrue(any("DISABLED" in w for w in warns))
        with self.assertRaises(SystemExit):
            self._resolve(prefix_caching=True, explicit_prefix_caching=True)

    def test_a_model_without_the_capability_is_unchanged(self):
        budget, _, warns = self._resolve(model_handles_context_prefill=False, chunk_budget=1024)
        self.assertEqual(budget, 0)
        self.assertIn("UNCHUNKED", warns[0])

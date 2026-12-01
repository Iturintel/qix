"""Reading a checkpoint's generation_config.json into sampling defaults.

Pins the three decisions that make the reader more than a json.load: only values
differing from Hugging Face's class defaults count as the author's choice,
``do_sample`` is a mode rather than a scalar, and a value the sampler cannot use
drops that key instead of failing the server.
"""
import importlib.util
import json
import os
import unittest

from tnd.generation_config import (
    ABSENT,
    APPLIED,
    GENERATION_CONFIG_KEYS,
    HF_NEUTRAL_DEFAULTS,
    NO_OVERRIDES,
    UNREADABLE,
    read_checkpoint_sampling_defaults,
)

LOGGER = "tnd.generation_config"

# The reader normalises through `GenerationConfig.from_pretrained().to_diff_dict()`,
# and its `except Exception` reports a missing library as UNREADABLE — the same
# status a corrupt file produces. Every test that reads a VALID checkpoint would
# therefore fail on a machine without transformers, for a reason that says nothing
# about the reader. Those are skipped; the tests that assert on pinned constants,
# on the launcher's flag, or on a deliberately broken file need no library and
# stay live, so a bare checkout still exercises them.
_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
_NO_TRANSFORMERS = "transformers is not installed; the reader cannot parse a checkpoint"


def _checkpoint(tmp, body):
    """Write a generation_config.json. `body` is a dict, or raw text."""
    path = os.path.join(tmp, "generation_config.json")
    with open(path, "w", encoding="utf-8") as f:
        if isinstance(body, str):
            f.write(body)
        else:
            json.dump(body, f)
    return path


class TempCheckpoint(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def read(self, body=None):
        if body is not None:
            _checkpoint(self.tmp, body)
        return read_checkpoint_sampling_defaults(self.tmp)


@unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
class DoSampleIsAMode(TempCheckpoint):
    def test_false_means_greedy_and_suppresses_the_shaping_keys(self):
        # HF ignores top_p/top_k/min_p when do_sample is false, so carrying them
        # forward would serve a shape the checkpoint author never asked for.
        d = self.read({"do_sample": False, "temperature": 0.7, "top_k": 50,
                       "top_p": 0.8, "min_p": 0.1})
        self.assertEqual(d.status, APPLIED)
        self.assertEqual(d.values, {"temperature": 0.0})

    def test_false_keeps_repetition_penalty(self):
        # HF applies the penalty in greedy mode too, and so does TND's sampler.
        d = self.read({"do_sample": False, "temperature": 0.7,
                       "repetition_penalty": 1.1})
        self.assertEqual(d.status, APPLIED)
        self.assertEqual(d.values, {"temperature": 0.0,
                                    "repetition_penalty": 1.1})

    def test_true_applies_every_eligible_key(self):
        d = self.read({"do_sample": True, "top_k": 20})
        self.assertEqual(d.status, APPLIED)
        self.assertEqual(d.values, {"top_k": 20})

    def test_absent_leaves_the_mode_alone(self):
        # top_k 50 is HF's own class default, so nothing here is a choice.
        d = self.read({"top_k": 50})
        self.assertEqual(d.status, NO_OVERRIDES)
        self.assertEqual(d.values, {})

    def test_non_boolean_do_sample_is_dropped_not_guessed(self):
        with self.assertLogs(LOGGER, "WARNING") as logs:
            d = self.read({"do_sample": "false", "top_k": 20})
        self.assertEqual(d.values, {"top_k": 20})
        self.assertEqual(len(logs.records), 1)


class OnlyNonDefaultValuesApply(TempCheckpoint):
    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_serialized_class_default_is_not_an_override(self):
        d = self.read({"do_sample": True, "top_k": 50, "top_p": 1.0,
                       "temperature": 1.0})
        self.assertEqual(d.status, NO_OVERRIDES)

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_a_chosen_value_is_an_override(self):
        d = self.read({"do_sample": True, "top_k": 20, "temperature": 0.6})
        self.assertEqual(d.status, APPLIED)
        self.assertEqual(d.values, {"top_k": 20, "temperature": 0.6})

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_keys_outside_the_allowlist_are_ignored(self):
        d = self.read({"do_sample": True, "max_new_tokens": 2048,
                       "eos_token_id": 7, "num_beams": 4, "temperature": 0.6})
        self.assertEqual(d.values, {"temperature": 0.6})

    def test_the_allowlist_is_exactly_five_keys(self):
        self.assertEqual(
            GENERATION_CONFIG_KEYS,
            ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"),
        )


@unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
class WrongTypesAreDropped(TempCheckpoint):
    def _dropped(self, key, value):
        with self.assertLogs(LOGGER, "WARNING") as logs:
            d = self.read({"do_sample": True, key: value})
        self.assertNotIn(key, d.values)
        self.assertEqual(len(logs.records), 1,
                         f"{key}={value!r} should warn exactly once")
        return d

    def test_null(self):
        self._dropped("temperature", None)

    def test_bool_is_rejected_before_the_numeric_check(self):
        # isinstance(True, int) is True, so every range check below would accept
        # it and the sampler would divide logits by a bool.
        self._dropped("temperature", True)

    def test_string(self):
        self._dropped("temperature", "0.7")

    def test_top_k_must_be_an_integer(self):
        self._dropped("top_k", 2.5)


@unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
class OutOfRangeValuesAreDropped(TempCheckpoint):
    def _dropped(self, key, value, body=None):
        body = body or {"do_sample": True, key: value}
        with self.assertLogs(LOGGER, "WARNING"):
            d = self.read(body)
        self.assertNotIn(key, d.values)

    def test_negative_temperature(self):
        self._dropped("temperature", -1.0)

    def test_nan_temperature(self):
        # NaN fails every comparison silently; without an explicit finite check
        # it would reach the sampler and poison the whole batch's logits.
        self._dropped("temperature", float("nan"),
                      body='{"do_sample": true, "temperature": NaN}')

    def test_infinite_temperature(self):
        self._dropped("temperature", float("inf"),
                      body='{"do_sample": true, "temperature": Infinity}')

    def test_top_p_zero(self):
        self._dropped("top_p", 0.0)

    def test_top_p_above_one(self):
        self._dropped("top_p", 1.5)

    def test_top_k_zero(self):
        self._dropped("top_k", 0)

    def test_top_k_below_minus_one(self):
        self._dropped("top_k", -2)

    def test_min_p_above_one(self):
        self._dropped("min_p", 1.5)

    def test_repetition_penalty_zero(self):
        self._dropped("repetition_penalty", 0.0)

    def test_temperature_has_no_upper_bound(self):
        # The repo's existing contract (transformers_tnd mapping) bounds
        # temperature below at 0 and not above; this reader matches it.
        d = self.read({"do_sample": True, "temperature": 99.0})
        self.assertEqual(d.status, APPLIED)
        self.assertEqual(d.values, {"temperature": 99.0})

    def test_top_k_minus_one_is_off_not_invalid(self):
        d = self.read({"do_sample": True, "top_k": -1})
        self.assertEqual(d.values, {"top_k": -1})

    def test_every_key_invalid_is_no_overrides_not_applied(self):
        # An APPLIED with an empty dict would tell the launcher to log values
        # it does not have.
        with self.assertLogs(LOGGER, "WARNING"):
            d = self.read({"do_sample": True, "temperature": -1.0,
                           "top_p": 5.0, "top_k": 0, "min_p": 2.0,
                           "repetition_penalty": -1.0})
        self.assertEqual(d.status, NO_OVERRIDES)
        self.assertEqual(d.values, {})


class UnhappyFiles(TempCheckpoint):
    def test_no_file_is_absent(self):
        d = self.read()
        self.assertEqual(d.status, ABSENT)
        self.assertEqual(d.values, {})
        self.assertIn("generation_config.json", d.detail)

    def test_malformed_json_is_unreadable_and_does_not_raise(self):
        d = self.read("{not json")
        self.assertEqual(d.status, UNREADABLE)
        self.assertEqual(d.values, {})
        self.assertIn(self.tmp, d.detail)

    def test_a_json_scalar_is_not_a_config(self):
        d = self.read("[1, 2, 3]")
        self.assertEqual(d.status, UNREADABLE)

    @unittest.skipIf(os.geteuid() == 0, "root ignores permission bits")
    def test_unreadable_file_is_unreadable(self):
        path = _checkpoint(self.tmp, {"do_sample": True, "temperature": 0.6})
        os.chmod(path, 0o000)
        self.addCleanup(os.chmod, path, 0o644)
        d = read_checkpoint_sampling_defaults(self.tmp)
        self.assertEqual(d.status, UNREADABLE)

    @unittest.skipIf(os.geteuid() == 0, "root ignores permission bits")
    def test_unreadable_directory_is_not_reported_as_absent(self):
        # A directory we cannot enter says "no such file" about everything in
        # it. Calling that ABSENT would claim the checkpoint ships no file.
        _checkpoint(self.tmp, {"do_sample": True, "temperature": 0.6})
        os.chmod(self.tmp, 0o000)
        self.addCleanup(os.chmod, self.tmp, 0o755)
        d = read_checkpoint_sampling_defaults(self.tmp)
        self.assertEqual(d.status, UNREADABLE)

    def test_a_missing_directory_is_absent(self):
        d = read_checkpoint_sampling_defaults(
            os.path.join(self.tmp, "no-such-checkpoint"))
        self.assertEqual(d.status, ABSENT)


class NeutralDefaults(unittest.TestCase):
    """Drift detector.

    The reader treats "equal to a neutral Hugging Face default" as "the author
    said nothing". Get that set wrong and a checkpoint's value silently starts or
    stops overriding, with no failure anywhere else in the suite.
    """

    def test_the_pinned_set(self):
        self.assertEqual(HF_NEUTRAL_DEFAULTS, {
            "temperature": 1.0, "top_p": 1.0, "top_k": 50,
            "repetition_penalty": 1.0,
        })

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_the_installed_library_has_no_constructor_field_defaults(self):
        # transformers 5.x leaves every sampling field unset on the constructed
        # object (it carries its runtime defaults separately), so to_diff_dict()
        # returns each explicitly present value and cannot filter an inherited
        # top_k: 50. That is why the set above is pinned instead of read back
        # from GenerationConfig(). If a release changes this, the test says so —
        # and TND's behaviour still does not move, which is the point.
        from transformers import GenerationConfig

        d = GenerationConfig()
        for key in ("do_sample",) + GENERATION_CONFIG_KEYS:
            self.assertIsNone(
                getattr(d, key), f"{key} now has a constructor field default")


@unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
class NeutralValuesAreIgnoredPerKey(TempCheckpoint):
    """One pair per key: the neutral value overrides nothing, a real one does.

    Written per key rather than as one mixed checkpoint so that a filter that
    works for temperature and not for top_k cannot hide behind a passing test.
    """

    def _neutral(self, key, neutral):
        d = self.read({"do_sample": True, key: neutral})
        self.assertEqual(d.status, NO_OVERRIDES, f"{key}={neutral} overrode")
        self.assertEqual(d.values, {})

    def _authored(self, key, value):
        d = self.read({"do_sample": True, key: value})
        self.assertEqual(d.status, APPLIED)
        self.assertEqual(d.values, {key: value})

    def test_temperature(self):
        self._neutral("temperature", 1.0)
        self._authored("temperature", 0.6)

    def test_top_p(self):
        self._neutral("top_p", 1.0)
        self._authored("top_p", 0.95)

    def test_top_k(self):
        self._neutral("top_k", 50)
        self._authored("top_k", 20)

    def test_repetition_penalty(self):
        self._neutral("repetition_penalty", 1.0)
        self._authored("repetition_penalty", 1.1)

    def test_min_p_has_no_neutral_value(self):
        # min_p's HF default was None, so any number in the file is a choice —
        # including 0.0, which is TND's protocol default.
        self.assertNotIn("min_p", HF_NEUTRAL_DEFAULTS)
        self._authored("min_p", 0.05)
        self._authored("min_p", 0.0)

    def test_a_neutral_value_alongside_an_authored_one(self):
        d = self.read({"do_sample": True, "top_k": 50, "temperature": 0.6})
        self.assertEqual(d.values, {"temperature": 0.6})


class LauncherWiring(TempCheckpoint):
    """What the launcher logs, and what it puts on the Server constructor.

    Tests the helper directly rather than starting a server — the same shape as
    test_serve_max_num_seqs_auto.py, and the only way to reach the statuses that
    need a broken checkpoint.
    """

    def kwargs(self, mode="auto", body=None):
        # The reader now returns bare keys, because a launch profile merges over
        # them before anything is renamed; the rename to the Server constructor
        # namespace happens once, afterwards. Both halves are exercised here so
        # the assertions below still describe what the constructor receives.
        from tnd.serve import _checkpoint_sampling_values, _to_server_kwargs

        if body is not None:
            _checkpoint(self.tmp, body)
        with self.assertLogs("tnd.serve") as logs:
            out = _to_server_kwargs(_checkpoint_sampling_values(mode, self.tmp))
        return out, [r.getMessage() for r in logs.records]

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_applied_puts_exactly_the_surviving_keys_on_the_call(self):
        kw, lines = self.kwargs(body={"do_sample": True, "temperature": 0.6,
                                      "top_p": 0.95})
        self.assertEqual(kw, {"default_temperature": 0.6,
                              "default_top_p": 0.95})
        self.assertEqual(len(lines), 1)
        self.assertIn("applied from", lines[0])
        self.assertIn("temperature=0.6", lines[0])

    def test_off_passes_no_generation_default_kwargs(self):
        # And does not read the file: an operator who turns this off gets
        # today's behaviour whatever the checkpoint contains.
        kw, lines = self.kwargs(mode="off", body={"do_sample": True,
                                                  "temperature": 0.6})
        self.assertEqual(kw, {})
        self.assertEqual(len(lines), 1)
        self.assertIn("disabled by --generation-config off", lines[0])

    def test_absent(self):
        kw, lines = self.kwargs()
        self.assertEqual(kw, {})
        self.assertIn("none shipped by", lines[0])

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_no_overrides(self):
        kw, lines = self.kwargs(body={"top_k": 50})
        self.assertEqual(kw, {})
        self.assertIn("no applicable values", lines[0])

    def test_unreadable(self):
        kw, lines = self.kwargs(body="{not json")
        self.assertEqual(kw, {})
        self.assertIn("unreadable", lines[0])

    def test_every_key_has_a_constructor_argument(self):
        from tnd.serve import _GENERATION_DEFAULT_ARGS

        self.assertEqual(set(_GENERATION_DEFAULT_ARGS), set(GENERATION_CONFIG_KEYS))

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_greedy_checkpoint_becomes_a_zero_temperature_default(self):
        kw, _ = self.kwargs(body={"do_sample": False, "temperature": 0.7,
                                  "repetition_penalty": 1.1})
        self.assertEqual(kw, {"default_temperature": 0.0,
                              "default_repetition_penalty": 1.1})


class LauncherFlag(unittest.TestCase):
    def test_the_flag_exists_and_defaults_to_auto(self):
        from tnd.serve import build_arg_parser

        args = build_arg_parser().parse_args(["--model", "m"])
        self.assertEqual(args.generation_config, "auto")

    def test_off_is_accepted(self):
        from tnd.serve import build_arg_parser

        args = build_arg_parser().parse_args(
            ["--model", "m", "--generation-config", "off"])
        self.assertEqual(args.generation_config, "off")

    def test_an_unknown_mode_is_rejected(self):
        from tnd.serve import build_arg_parser

        with self.assertRaises(SystemExit):
            build_arg_parser().parse_args(
                ["--model", "m", "--generation-config", "sometimes"])


if __name__ == "__main__":
    unittest.main()

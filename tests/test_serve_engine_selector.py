import os
import sys
import unittest
from unittest.mock import patch
import io

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)

# CONTRACT TEST (pending implementation). This file defines the acceptance
# criteria for the `--engine {tnd,trt,trt_accel}` selector specified in
# specs/DESIGN_TRT_LLM_VERSUS_SERVING.md §6. The selector is NOT yet implemented
# in python/tnd/serve.py, so the import below fails; the whole TestCase is then
# skipped rather than crashing collection. Once build_arg_parser gains --engine
# and select_engine/_SERVEABLE_ENGINES exist, this test activates automatically
# and turns green — it is the executable half of the spec.
try:
    from tnd.serve import build_arg_parser, select_engine, _SERVEABLE_ENGINES
    _ENGINE_SELECTOR_AVAILABLE = True
except ImportError:
    _ENGINE_SELECTOR_AVAILABLE = False


@unittest.skipUnless(
    _ENGINE_SELECTOR_AVAILABLE,
    "tnd.serve --engine selector not implemented yet "
    "(see specs/DESIGN_TRT_LLM_VERSUS_SERVING.md)",
)


class TestServeEngineSelector(unittest.TestCase):
    """Unit tests for tnd.serve --engine CLI argument parsing and validation."""

    def test_engine_default_is_tnd(self):
        """--engine default is 'tnd' when only --model is provided."""
        parser = build_arg_parser()
        args = parser.parse_args(["--model", "x"])
        self.assertEqual(args.engine, "tnd")

    def test_engine_accepts_valid_choices(self):
        """--engine accepts each of 'tnd', 'trt', and 'trt_accel'."""
        parser = build_arg_parser()
        for engine in ["tnd", "trt", "trt_accel"]:
            args = parser.parse_args(["--model", "x", "--engine", engine])
            self.assertEqual(args.engine, engine)

    def test_engine_rejects_unsupported_labels(self):
        """argparse rejects unsupported labels with SystemExit."""
        parser = build_arg_parser()
        for invalid_engine in ["vllm", "tensorrt"]:
            with patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["--model", "x", "--engine", invalid_engine])

    def test_select_engine_tnd(self):
        """select_engine('tnd') returns 'tnd'."""
        self.assertEqual(select_engine("tnd"), "tnd")

    def test_select_engine_not_implemented(self):
        """select_engine for 'trt' and 'trt_accel' raises NotImplementedError with the engine name in the message."""
        for engine in ["trt", "trt_accel"]:
            with self.assertRaises(NotImplementedError) as ctx:
                select_engine(engine)
            self.assertIn(engine, str(ctx.exception))

    def test_serveable_engines_only_contains_tnd(self):
        """_SERVEABLE_ENGINES is exactly ('tnd',)."""
        self.assertEqual(_SERVEABLE_ENGINES, ("tnd",))


if __name__ == "__main__":
    unittest.main()

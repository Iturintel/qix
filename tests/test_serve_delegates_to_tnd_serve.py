"""`tnd.serve` hands the layout decision to the C++ `tnd-serve`.

The resolver, the profiles and the group launcher are C++ (csrc/serve_auto/,
tested by tests/test_serve_auto.cpp). Python only execs `tnd-serve` once, with
its own interpreter for the ranks, and steps aside for a rank that tnd-serve
started (TND_AUTOCONFIG_CHILD) or under --no-auto-config.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import tnd.serve as serve  # noqa: E402


class DelegateTest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        for var in ("TND_AUTOCONFIG_CHILD", "TND_SERVE_BIN"):
            os.environ.pop(var, None)

    def tearDown(self):
        self.env.stop()

    def _run(self, argv, exe="/usr/bin/tnd-serve"):
        args = serve.build_arg_parser().parse_args(argv)
        execs = []
        with mock.patch.object(serve, "_find_tnd_serve", return_value=exe), \
                mock.patch.object(serve, "_exec", side_effect=lambda f, a: execs.append(a)):
            serve._auto_config_layout(args, argv)
        return execs

    def test_execs_tnd_serve_with_this_interpreter_and_the_argv(self):
        argv = ["--model", "deepseek-ai/DeepSeek-V4-Flash", "--port", "8000"]
        self.assertEqual(self._run(argv),
                         [["/usr/bin/tnd-serve", "--rank-python", sys.executable, "--", *argv]])

    def test_a_rank_started_by_tnd_serve_does_not_delegate_again(self):
        os.environ["TND_AUTOCONFIG_CHILD"] = "1"
        self.assertEqual(self._run(["--model", "m"]), [])

    def test_no_auto_config_stays_here(self):
        self.assertEqual(self._run(["--model", "m", "--no-auto-config"]), [])

    def test_missing_binary_warns_and_serves_as_given(self):
        with self.assertLogs("tnd.serve", level="WARNING") as logs:
            self.assertEqual(self._run(["--model", "m"], exe=None), [])
        self.assertIn("tnd-serve not found", "\n".join(logs.output))

    def test_tnd_serve_bin_must_be_executable(self):
        with tempfile.NamedTemporaryFile() as f:
            os.environ["TND_SERVE_BIN"] = f.name
            self.assertIsNone(serve._find_tnd_serve())
            os.chmod(f.name, 0o755)
            self.assertEqual(serve._find_tnd_serve(), f.name)


if __name__ == "__main__":
    unittest.main()

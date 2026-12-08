"""``--tp`` alias contract for ``tnd.serve.build_arg_parser``.

REGRESSION CONTEXT (2026-09-13)
The benchmark harness's native bake-off emits ``tnd-serve`` argv carrying ``--tp N``.
That spelling is a *prefix* of three sibling options registered on the same
parser -- ``--tp-rank``, ``--tp-master-addr``, ``--tp-master-port`` -- and
argparse's default abbreviation matching rejects it as ambiguous::

    tnd-serve: error: ambiguous option: --tp could match --tp-rank,
    --tp-master-addr, --tp-master-port

The failure happens in argument parsing, before any model is loaded, so every
multi-GPU native arm died with an empty serve log. Registering ``--tp`` as an
explicit alias of ``--tensor-parallel-size`` resolves the ambiguity without
disabling abbreviation matching globally (``allow_abbrev=False`` would also
break the many long-form flags the harness relies on).

These are direct parser tests: ``build_arg_parser`` is imported for real, with
no skip-on-import, and no engine is spawned.
"""

import io
import os
import sys
import unittest
from unittest.mock import patch

build_dir = os.path.join(os.path.dirname(__file__), "..", "build")
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)

from tnd.serve import build_arg_parser


class TestServeTpAlias(unittest.TestCase):
    """``--tp`` must resolve to the tensor-parallel-size destination."""

    def setUp(self):
        self.parser = build_arg_parser()

    def test_short_alias_adjacent_value(self):
        """``--tp 8`` sets tensor_parallel_size=8 (the previously ambiguous form)."""
        args = self.parser.parse_args(["--model", "x", "--tp", "8"])
        self.assertEqual(args.tensor_parallel_size, 8)

    def test_short_alias_equals_value(self):
        """``--tp=8`` sets tensor_parallel_size=8."""
        args = self.parser.parse_args(["--model", "x", "--tp=8"])
        self.assertEqual(args.tensor_parallel_size, 8)

    def test_canonical_long_name(self):
        """The canonical ``--tensor-parallel-size`` spelling keeps working."""
        args = self.parser.parse_args(["--model", "x", "--tensor-parallel-size", "8"])
        self.assertEqual(args.tensor_parallel_size, 8)

    def test_default_is_one(self):
        """Absent TP intent leaves the single-GPU default of 1."""
        args = self.parser.parse_args(["--model", "x"])
        self.assertEqual(args.tensor_parallel_size, 1)

    def test_invalid_integer_exits_two(self):
        """A non-integer TP value is a usage error (argparse exit status 2)."""
        stderr = io.StringIO()
        with patch("sys.stderr", new=stderr):
            with self.assertRaises(SystemExit) as ctx:
                self.parser.parse_args(["--model", "x", "--tp", "not-an-int"])
        self.assertEqual(ctx.exception.code, 2)
        # The failure must be the value validator, not the (now resolved)
        # ambiguous-option error. Assert the PROPERTY -- this flag rejected this
        # value -- not argparse's phrasing: since `--tensor-parallel-size auto`
        # exists the type is `tensor_parallel_size_arg`, so the message is its
        # own ("expected an integer or 'auto'") and no longer argparse's
        # built-in "invalid int value".
        err = stderr.getvalue()
        self.assertIn("--tensor-parallel-size", err)
        self.assertIn("not-an-int", err)
        self.assertNotIn("ambiguous", err)

    def test_sibling_tp_flags_stay_distinct(self):
        """The alias must not swallow the rank/rendezvous options."""
        args = self.parser.parse_args([
            "--model", "x",
            "--tp", "2",
            "--tp-rank", "1",
            "--tp-master-addr", "127.0.0.1",
            "--tp-master-port", "29500",
        ])
        self.assertEqual(args.tensor_parallel_size, 2)
        self.assertEqual(args.tp_rank, 1)
        self.assertEqual(args.tp_master_addr, "127.0.0.1")
        self.assertEqual(args.tp_master_port, 29500)

    def test_alias_and_full_name_share_one_destination(self):
        """``--tp`` is an option string on the same action, not a second action."""
        target = self.parser._option_string_actions["--tp"]
        canonical = self.parser._option_string_actions["--tensor-parallel-size"]
        self.assertIs(target, canonical)
        self.assertEqual(target.dest, "tensor_parallel_size")

    def test_alias_does_not_enable_global_abbreviation_breakage(self):
        """A distinct long-form abbreviation still resolves (allow_abbrev left on)."""
        args = self.parser.parse_args(["--model", "x", "--tp-master-po", "29501"])
        self.assertEqual(args.tp_master_port, 29501)

    def test_help_renders_without_format_error(self):
        """Format-string percent escapes in help strings (e.g. --block-size %% 128)
        must render cleanly under argparse format_help() without ValueError."""
        help_text = self.parser.format_help()
        self.assertIn("--block-size", help_text)
        self.assertIn("--tensor-parallel-size", help_text)
        normalized = " ".join(help_text.split())
        self.assertIn("require block_size % 128 == 0", normalized)

if __name__ == "__main__":
    unittest.main()

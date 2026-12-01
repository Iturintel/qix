"""The block-FP8 load log must state what the load ACTUALLY does.

THE BUG. `model_loader` emitted, at two load sites, as soon as the checkpoint was
block-FP8:

    HF block FP8 checkpoint (block 128x128): dequantizing converted weights on
    load — validation path, ~2x memory vs FP8-resident

unconditionally -- it ran the moment `_fp8_block_quant_config` returned non-None,
BEFORE `expert_fp8_resident()` was consulted a few lines later. So with
TND_EXPERT_FP8_RESIDENT=1 the loader took the resident path and the log announced
the validation path.

WHY IT MATTERED. Residency has no other INFO-level signal. Diagnosing a GLM-5.2
load on 8xB300 (2026-09-04), this string was the obvious thing to grep to decide
whether the flag had taken effect. It had; the log denied it. The only reliable
evidence turned out to be physical -- ~88 GiB/GPU resident against ~176
dequantised -- which is a poor substitute for a log line that could just be
correct.

The two flags are independent, so the message reports them separately: experts and
dense linears can each be resident or not, in any combination.
"""
from __future__ import annotations

import logging
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

_LOADER = os.path.join(_REPO, "python", "tnd", "model_loader.py")

_FP8Q = types.SimpleNamespace(block_rows=128, block_cols=128)


class _Capture:
    """Capture tnd.model_loader's INFO output without touching global config."""

    def __enter__(self):
        self.records: list[str] = []
        self.logger = logging.getLogger("tnd.model_loader")
        self._old_level, self._old_prop = self.logger.level, self.logger.propagate
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        parent = self

        class H(logging.Handler):
            def emit(self, r):
                parent.records.append(r.getMessage())

        self.handler = H()
        self.logger.addHandler(self.handler)
        return self

    def __exit__(self, *a):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self._old_level)
        self.logger.propagate = self._old_prop
        return False


def _log_with(**env) -> str:
    from tnd.model_loader import _log_fp8_block_plan
    old = {k: os.environ.get(k) for k in
           ("TND_EXPERT_FP8_RESIDENT", "TND_DENSE_FP8_RESIDENT")}
    try:
        for k in old:
            os.environ.pop(k, None)
        os.environ.update({k: v for k, v in env.items()})
        with _Capture() as cap:
            _log_fp8_block_plan(_FP8Q)
        return "\n".join(cap.records)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


class ReportsTheActualDecisionTest(unittest.TestCase):

    def test_resident_experts_are_not_reported_as_dequantizing(self):
        """THE REGRESSION. With the flag on, the log must not claim validation."""
        msg = _log_with(TND_EXPERT_FP8_RESIDENT="1", TND_DENSE_FP8_RESIDENT="1")
        self.assertIn("FP8-resident", msg)
        self.assertNotIn("validation path", msg)

    def test_flags_off_still_reports_the_validation_path(self):
        """The old message was not wrong in the default case, only in the other
        one -- the fix must not lose the true warning."""
        msg = _log_with()
        self.assertIn("validation path", msg)
        self.assertIn("2x memory", msg)

    def test_the_two_flags_are_reported_independently(self):
        """Experts resident, dense not: a single verdict would hide one of them."""
        msg = _log_with(TND_EXPERT_FP8_RESIDENT="1")
        self.assertIn("routed experts FP8-resident", msg)
        self.assertIn("dense linears dequantized", msg)

    def test_the_block_geometry_is_still_named(self):
        self.assertIn("128x128", _log_with())

    def test_exactly_one_line_per_call(self):
        self.assertEqual(1, len(_log_with().splitlines()))


def _code_only(path: str) -> str:
    """Source with docstrings and comments removed.

    Necessary, not fussy: this test file's own subject is a log STRING, and the
    fix's docstring quotes the old wording verbatim to explain what changed. A
    naive `assertNotIn` matches that docstring and fails on a correct fix -- which
    is exactly what happened on the first run here. Function/class definitions are
    stripped of their docstrings via AST; `#` comments go by line.
    """
    import ast as _ast
    src = open(path).read()
    tree = _ast.parse(src)
    drop: set[int] = set()
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef,
                             _ast.ClassDef, _ast.Module)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], _ast.Expr)
                    and isinstance(body[0].value, _ast.Constant)
                    and isinstance(body[0].value.value, str)):
                d = body[0]
                drop.update(range(d.lineno, (d.end_lineno or d.lineno) + 1))
    out = []
    for i, line in enumerate(src.splitlines(), start=1):
        if i in drop:
            continue
        out.append(line.split("#", 1)[0] if "#" in line else line)
    return "\n".join(out)


class SourceTest(unittest.TestCase):
    """Anchored on the source so the unconditional line cannot come back."""

    def setUp(self):
        with open(_LOADER) as f:
            self.src = f.read()
        self.code = _code_only(_LOADER)

    def test_the_stripper_actually_stripped_something(self):
        """If _code_only silently returned the whole file, the guards below are
        vacuous -- they would pass on the bug they exist to catch."""
        self.assertLess(len(self.code), len(self.src))
        self.assertIn("dequantizing converted", self.src,
                      "the docstring should still explain the old wording")

    def test_the_unconditional_message_is_gone_from_CODE(self):
        """The phrase may survive in the docstring that explains the fix; what
        must not survive is a logger call emitting it."""
        self.assertNotIn("dequantizing converted", self.code,
                         "the unconditional log line is back in live code")

    def test_both_load_sites_go_through_the_helper(self):
        """There are two block-FP8 load walks (sharded and single-file). Fixing
        one and not the other leaves the lie on half the paths. Counted as CALLS,
        excluding the `def` line, whose signature contains the same substring."""
        calls = self.code.count("_log_fp8_block_plan(fp8q)") \
            - self.code.count("def _log_fp8_block_plan(fp8q)")
        self.assertEqual(2, calls, f"expected 2 call sites, found {calls}")

    def test_the_helper_reads_both_flags(self):
        i = self.src.index("def _log_fp8_block_plan")
        body = self.src[i:i + 2000]
        self.assertIn("expert_fp8_resident()", body)
        self.assertIn("dense_fp8_resident()", body)

    def test_dense_reader_is_imported_where_it_is_used(self):
        """`dense_fp8_resident` is NOT at module scope -- only
        `expert_fp8_resident` is. Referencing it globally is a NameError on the
        first block-FP8 load, which is a crash on the happy path."""
        i = self.src.index("def _log_fp8_block_plan")
        body = self.src[i:i + 2000]
        self.assertIn("from tnd.config import dense_fp8_resident", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)

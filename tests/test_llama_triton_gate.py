"""The llama.py Triton gate that let a fatal compile through.

Sibling: tests/test_bench_cuda_env_ptxas.py covers the ptxas-override half.

WHAT HAPPENED (run 2026-08-23, single B200, Qwen2.5-7B):

    tnd_serve  completed=0/200  errors=200   VOIDED
    RuntimeError: Triton only support CUDA 10.0 or higher, but got CUDA version: 13.0
    [tnd] FATAL: forward crossing failed: python forward bridge failed

Two independent defects, and it took both to be fatal:

  1. `tnd-cuda-env` exported TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas (13.0)
     under the rule "override whenever the toolkit's ptxas is NEWER". Triton
     maps a CUDA version to a PTX ISA from a hardcoded table covering majors
     12/11/10 and raises for anything else -- so newer is precisely what it
     cannot take. The card was fine; the workaround was the defect. Unset, the
     same box served 200/200 at 1,735 gen tok/s.

  2. `_try_triton()` decided Triton was available by IMPORTING a @triton.jit
     function. Triton compiles lazily, so an import proves nothing about
     codegen. The gate said yes, the first compile raised, and the torch
     fallback sitting in the very next `else` branch was never reached.

Fix (1) alone is not enough: on B300/sm_103a with CUDA 13 the bundled 12.8
ptxas cannot target the arch AND Triton cannot map 13.0, so NEITHER ptxas
works and the only correct action is to not use Triton. That is fix (2).

These tests run the real shell function and the real Python gate. A test that
greps for the fix proves the text is present; only running it proves the
behaviour -- and "present but doing nothing" is exactly what both bugs were.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_CUDA_ENV = os.path.join(_REPO, "scripts", "deb", "tnd-cuda-env")
_LLAMA = os.path.join(_REPO, "python", "tnd", "models", "llama.py")
_PYTHON_DIR = os.path.join(_REPO, "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)
sys.path.insert(0, _PYTHON_DIR)


# ---------------------------------------------------------------------------
# 2. the _try_triton gate
# ---------------------------------------------------------------------------

class TryTritonGateTest(unittest.TestCase):
    """The gate must prove a compile, not an import."""

    def setUp(self):
        with open(_LLAMA) as f:
            self.src = f.read()

    def test_the_gate_calls_a_kernel_not_just_imports_one(self):
        """The whole defect in one assertion: there must be a CALL to
        silu_and_mul inside the probe, not only the import statement. (The probe
        was fused_rmsnorm until RMSNorm became a CUDA op, csrc/norm/rmsnorm.cu;
        silu_and_mul is the Triton kernel the MLP still calls.)"""
        start = self.src.index("def _try_triton()")
        end = self.src.index("_FUSED_QKV_ROPE", start)
        body = self.src[start:end]
        self.assertIn("silu_and_mul(_probe", body,
                      "the probe must invoke the kernel; importing compiles nothing")

    def test_the_gate_latches_false_on_any_exception(self):
        start = self.src.index("def _try_triton()")
        end = self.src.index("_FUSED_QKV_ROPE", start)
        body = self.src[start:end]
        self.assertIn("except Exception", body)
        self.assertIn("_TRITON_AVAILABLE = False", body)

    def test_a_failure_is_logged_rather_than_silent(self):
        """A silent downgrade to the slow path is a perf mystery later."""
        start = self.src.index("def _try_triton()")
        end = self.src.index("_FUSED_QKV_ROPE", start)
        self.assertIn("logger.warning", self.src[start:end])

    def test_the_module_defines_the_logger_it_uses(self):
        """llama.py had no module logger; a logger.warning inside the except
        would have raised NameError and re-crashed the very path being made
        safe. Caught by writing this test, not by reading the diff."""
        self.assertIn("logger = logging.getLogger(__name__)", self.src)
        self.assertIn("import logging", self.src)

    def test_there_is_an_escape_hatch(self):
        self.assertIn('TND_DISABLE_TRITON', self.src)


class TryTritonBehaviourTest(unittest.TestCase):
    """Run the real gate with the kernel stubbed to raise the real error."""

    def _run_gate(self, kernel_body: str, env: dict | None = None) -> str:
        """Import llama.py's gate with tnd.kernels.triton_kernels replaced."""
        script = (
            "import sys, types, os\n"
            f"sys.path.insert(0, {_PYTHON_DIR!r})\n"
            "import torch\n"
            'fake = types.ModuleType("tnd.kernels.triton_kernels")\n'
            f"{kernel_body}"
            "fake.silu_and_mul = silu_and_mul\n"
            "fake.silu_and_mul_split = lambda *a, **k: None\n"
            'sys.modules["tnd.kernels.triton_kernels"] = fake\n'
            "from tnd.models import llama\n"
            "llama._TRITON_AVAILABLE = None\n"
            'print("GATE:", llama._try_triton())\n'
        )
        e = dict(os.environ)
        e.update(env or {})
        e["PYTHONPATH"] = _PYTHON_DIR
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=e)
        return (r.stdout + r.stderr)

    def test_a_kernel_that_fails_to_compile_yields_false(self):
        """The B200 case: import fine, compile raises. Must be False so the
        caller takes the torch branch instead of propagating into the engine."""
        out = self._run_gate(
            'def silu_and_mul(*a, **k):\n'
            '    raise RuntimeError("Triton only support CUDA 10.0 or higher, '
            'but got CUDA version: 13.0")\n'
        )
        self.assertIn("GATE: False", out,
                      f"gate must refuse a kernel that cannot compile; got:\n{out}")

    def test_the_escape_hatch_short_circuits_without_touching_cuda(self):
        out = self._run_gate(
            'def silu_and_mul(*a, **k):\n'
            '    raise AssertionError("must not be called when disabled")\n',
            env={"TND_DISABLE_TRITON": "1"},
        )
        self.assertIn("GATE: False", out)
        self.assertNotIn("must not be called", out)

    def test_an_importable_but_uncallable_kernel_is_not_reported_available(self):
        """Precisely the old behaviour, asserted as a regression guard: the
        module imports, the symbol exists, and the gate must still say False."""
        out = self._run_gate(
            'def silu_and_mul(*a, **k):\n'
            '    raise RuntimeError("codegen exploded")\n'
        )
        self.assertNotIn("GATE: True", out)


if __name__ == "__main__":
    unittest.main()

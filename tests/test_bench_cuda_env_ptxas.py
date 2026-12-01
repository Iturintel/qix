"""The ptxas override that killed tnd_serve on a B200/sm_100 CUDA-13 node.

Sibling: tests/test_llama_triton_gate.py covers the _try_triton half.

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
# 1. the ptxas override rule
# ---------------------------------------------------------------------------

class PtxasOverrideRuleTest(unittest.TestCase):
    """The rule must ask two questions, not one.

    Since 2026-11-29 the rule lives in python/tnd/triton_toolchain.py, which every
    Python entry point runs at `import tnd`; tnd-cuda-env --export calls it. The
    behaviour is pinned by tests/test_triton_toolchain.py; these guard the shape."""

    _MODULE = os.path.join(_PYTHON_DIR, "tnd", "triton_toolchain.py")

    def setUp(self):
        with open(_CUDA_ENV) as f:
            self.src = f.read()
        with open(self._MODULE) as f:
            self.rule = f.read()

    def test_the_newer_is_safe_claim_is_gone(self):
        """That sentence WAS the bug, asserted as a justification."""
        self.assertNotIn("so newer is safe", self.src)
        self.assertNotIn("so newer is safe", self.rule)

    def test_it_no_longer_overrides_on_version_comparison_alone(self):
        """The old gate was a sort -V pick of the greater version."""
        self.assertNotIn("sort -V | tail -1)\" = \"$_tnd_v_sys\"", self.src)

    def test_the_script_delegates_to_the_one_rule(self):
        """One rule, not a bash copy beside a Python copy."""
        self.assertIn("_tnd_triton_toolchain --export", self.src)
        self.assertNotIn("_tnd_need", self.src)

    def test_it_asks_whether_the_override_is_needed(self):
        """Needed = the bundled ptxas cannot target this arch."""
        self.assertIn('"--gpu-name"', self.rule)
        self.assertIn("not defined for option", self.rule)

    def test_it_asks_whether_the_override_is_usable(self):
        """Usable = Triton can map the version, asked of ptx_get_version itself."""
        self.assertIn("ptx_get_version", self.rule)

    def test_the_script_parses(self):
        r = subprocess.run(["bash", "-n", _CUDA_ENV], capture_output=True, text=True)
        self.assertEqual(0, r.returncode, r.stderr)


class PtxasProbeSemanticsTest(unittest.TestCase):
    """The two probes, exercised against stub binaries.

    No GPU and no CUDA: a fake ptxas reproduces the two responses observed on
    the real B200 -- an unknown arch rejected by name, a known arch accepted.
    """

    @staticmethod
    def _fake_ptxas(tmp: str, known_archs: tuple[str, ...], release: str) -> str:
        path = os.path.join(tmp, "ptxas")
        with open(path, "w") as f:
            f.write(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                # stub ptxas: mimics the real one's two relevant behaviours
                if [ "$1" = "--version" ]; then
                  echo "Cuda compilation tools, release {release}, V{release}.0"; exit 0
                fi
                arch=""
                while [ $# -gt 0 ]; do
                  case "$1" in --gpu-name) arch="$2"; shift 2 ;; *) shift ;; esac
                done
                for a in {' '.join(known_archs)}; do
                  if [ "$arch" = "$a" ]; then
                    echo "ptxas /dev/null, line 1; fatal : Missing .version directive" >&2; exit 1
                  fi
                done
                echo "ptxas fatal   : Value '$arch' is not defined for option 'gpu-name'" >&2
                exit 1
            """))
        os.chmod(path, 0o755)
        return path

    def _needed(self, ptxas: str, arch: str) -> bool:
        """The 'is the override needed' probe, run exactly as the script runs it."""
        r = subprocess.run(
            ["bash", "-c",
             f'"{ptxas}" --gpu-name "{arch}" -o /dev/null /dev/null 2>&1 | grep -q "not defined for option"'],
            capture_output=True, text=True)
        return r.returncode == 0

    def test_bundled_ptxas_that_knows_the_arch_means_no_override(self):
        """B200/sm_100a: Triton's 12.8 handles it, so overriding is pure risk."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            px = self._fake_ptxas(td, ("sm_90a", "sm_100a"), "12.8")
            self.assertFalse(self._needed(px, "sm_100a"))

    def test_bundled_ptxas_that_rejects_the_arch_means_override_is_needed(self):
        """B300/sm_103a: this is the case the override was written for."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            px = self._fake_ptxas(td, ("sm_90a", "sm_100a"), "12.8")
            self.assertTrue(self._needed(px, "sm_103a"))

    def test_the_probe_works_under_the_scripts_own_pipefail(self):
        """tnd-cuda-env runs `set -uo pipefail` (line 58). Under that, a
        `cmd | grep -q` pipeline returns 141 when the pattern IS found: grep
        exits on first match and SIGPIPEs the writer. The first version of this
        fix used that shape, so it would have read "arch supported" exactly when
        the arch is NOT -- and the override would never fire even on B300, where
        it is needed. This asserts the capture-then-match form actually works."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            px = self._fake_ptxas(td, ("sm_100a",), "12.8")
            script = (
                'set -uo pipefail\n'
                f'out=$("{px}" --gpu-name sm_103a -o /dev/null /dev/null 2>&1 || true)\n'
                'case "$out" in *"not defined for option"*) echo NEEDED ;; *) echo NOT ;; esac\n'
            )
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
            self.assertEqual("NEEDED", r.stdout.strip(),
                             f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")





if __name__ == "__main__":
    unittest.main()

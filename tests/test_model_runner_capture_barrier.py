"""The capture-barrier seam must stay signature-compatible across both runners.

`model_runner` passes `barrier=` into `capture_all()` on BOTH the decode graph
runner (`cuda_graph.CUDAGraphRunner`) and the prefill one
(`prefill_cuda_graph.PrefillCUDAGraphRunner`). The prefill call is NOT
TP-conditional, and the warmup wraps it in `except Exception`, so a signature
mismatch does not raise — it logs "prefill graph warmup failed", sets the runner
to None, and every configuration silently loses the L1-C prefill CUDA graph and
falls back to eager side-stream prefill. That is exactly what happened when the
barrier was first wired, and nothing caught it.

Static (AST) rather than behavioural: constructing either runner needs CUDA and
a model, while the defect lives entirely in the signatures and the call site.
Torch-free, so it runs in any gate.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG = REPO_ROOT / "python" / "tnd"


def _func_args(path: Path, func: str, *, cls: str | None = None) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    scopes = [tree]
    if cls is not None:
        scopes = [n for n in ast.walk(tree)
                  if isinstance(n, ast.ClassDef) and n.name == cls]
        assert scopes, f"{path.name}: no class {cls}"
    for scope in scopes:
        for node in ast.walk(scope):
            if isinstance(node, ast.FunctionDef) and node.name == func:
                return [a.arg for a in node.args.args] + [
                    a.arg for a in node.args.kwonlyargs]
    raise AssertionError(f"{path.name}: no {func}()")


def _call_keywords(path: Path, attr: str) -> list[set[str]]:
    """Keyword names used at every `<something>.<attr>(...)` call site."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == attr):
            out.append({kw.arg for kw in node.keywords if kw.arg})
    return out


class TestCaptureBarrierSeam(unittest.TestCase):
    def test_both_runners_accept_barrier(self) -> None:
        decode = _func_args(PKG / "cuda_graph.py", "capture_all")
        prefill = _func_args(PKG / "prefill_cuda_graph.py", "capture_all")
        self.assertIn("barrier", decode, "decode capture_all lost barrier=")
        self.assertIn("barrier", prefill, "prefill capture_all lost barrier=")

    def test_every_call_site_keyword_is_accepted(self) -> None:
        """Whatever model_runner passes must exist on BOTH signatures.

        The runner does not know which class it holds, so a keyword accepted by
        one and not the other is a latent, exception-swallowed failure.
        """
        accepted = set(_func_args(PKG / "cuda_graph.py", "capture_all")) & set(
            _func_args(PKG / "prefill_cuda_graph.py", "capture_all"))
        for kwargs in _call_keywords(PKG / "model_runner.py", "capture_all"):
            unknown = kwargs - accepted
            self.assertEqual(
                set(), unknown,
                f"model_runner calls capture_all({sorted(kwargs)}) but "
                f"{sorted(unknown)} is not accepted by both runners")

    def test_rewarm_accepts_barrier(self) -> None:
        args = _func_args(PKG / "cuda_graph.py", "rewarm_fi_after_scale_update")
        self.assertIn("barrier", args,
                      "the fp8-scale rewarm recaptures graphs; under TP it "
                      "needs the same barrier as the initial warmup")


if __name__ == "__main__":
    unittest.main()

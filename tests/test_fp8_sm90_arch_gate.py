"""The sm_90a FP8 GEMM is Hopper-ONLY, and every gate must say so.

`csrc/quant/fp8_gemm_sm90.cu` is compiled into a separate object library with
every other -gencode stripped and exactly `-gencode arch=compute_90a,code=sm_90a`
appended (CMakeLists.txt). `sm_90a` is ARCHITECTURE-CONDITIONAL: Hopper WGMMA
is emitted only for compute_90a/sm_90a and does NOT forward-run on Blackwell
the way plain sm_90 SASS would (cmake/TndPackagingContracts.cmake states this).

Three gates guarded that op with `>= 90`, which admits B200 (major 10) into a
cubin it cannot launch -- `cudaErrorNoKernelImageForDevice`. It failed SAFELY
only because both plugins' `fp8_sm90_correct()` probes catch the exception and
de-select, i.e. a numerics self-check was doubling as an arch gate. These tests
pin the corrected bound so a future edit cannot quietly restore `>= 90`.
"""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BINDINGS = REPO / "csrc" / "torch_bindings.cpp"
SGLANG_OPS = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "_ops.py"
VLLM_OPS = (REPO / "integrations" / "vllm-tnd-decoder" / "vllm_tnd_decoder"
            / "_ops.py")
KERNEL = REPO / "csrc" / "quant" / "fp8_gemm_sm90.cu"
SPEC = REPO / "specs" / "DESIGN_FP8_SM90_CUSTOM.md"


def _code_only(src: str) -> str:
    """Drop `//` comment tails so a prose mention of the old expression does
    not read as the expression itself."""
    return "\n".join(line.split("//", 1)[0] for line in src.splitlines())


class CxxGateTest(unittest.TestCase):
    def setUp(self):
        self.src = BINDINGS.read_text(encoding="utf-8")
        self.code = _code_only(self.src)

    def test_gate_is_major_equals_nine(self):
        self.assertIn("prop.major == 9", self.code)

    def test_no_greater_equal_nine_gate_remains(self):
        # The exact expression that admitted Blackwell. Checked against CODE,
        # not the file: the fix's own comment quotes `prop.major >= 9` to
        # explain what it replaced, and a naive substring test on the raw
        # source would fail on that explanation.
        self.assertNotIn("prop.major >= 9", self.code)

    def test_gate_name_states_the_bound(self):
        # A gate called *_plus_supported reads as ">= 9" at every call site
        # even after the body is fixed; the name is part of the contract.
        self.assertIn("tnd_sm90_exact_supported", self.code)
        self.assertNotIn("tnd_sm90_plus_supported", self.code)

    def test_error_message_names_hopper_only_and_the_fallback(self):
        m = re.search(
            r'TORCH_CHECK\(tnd_sm90_exact_supported\(\),(.*?)\);',
            self.src, re.S)
        self.assertIsNotNone(m, "TORCH_CHECK on the arch gate not found")
        msg = m.group(1)
        self.assertIn("Hopper", msg)
        self.assertNotIn(">= 9.0", msg)
        # A refusal that does not name the alternative sends the reader to the
        # source; this op has a real fallback and must say which.
        self.assertIn("fp8_w8a8_linear", msg)


class PluginGateTest(unittest.TestCase):
    """Both plugins must bound the same way -- one op, one arch rule."""

    CASES = (("sglang", SGLANG_OPS), ("vllm", VLLM_OPS))

    def test_upper_bound_present(self):
        for name, path in self.CASES:
            with self.subTest(plugin=name):
                src = path.read_text(encoding="utf-8")
                body = src.split("def fp8_sm90_available", 1)[1]
                body = body.split("\ndef ", 1)[0]
                self.assertIn("< 100", body,
                              "no sm_100 upper bound: Blackwell would be "
                              "admitted into an sm_90a-only cubin")

    def test_no_bare_ge_90_return(self):
        for name, path in self.CASES:
            with self.subTest(plugin=name):
                src = path.read_text(encoding="utf-8")
                body = src.split("def fp8_sm90_available", 1)[1]
                body = body.split("\ndef ", 1)[0]
                self.assertNotIn("return gpu_cap() >= 90", body)
                self.assertNotIn("return major * 10 + minor >= 90", body)


class SglangGateBehaviourTest(unittest.TestCase):
    """Execute the sglang gate's bound over real capability values.

    The sglang module's `_ops` is importable without torch/SGLang, so the
    predicate itself can be exercised rather than pattern-matched.
    """

    def _available(self, cap):
        import importlib.util
        import sys
        import types
        # Minimal torch stub: _ops imports torch at module scope.
        stub = types.ModuleType("torch")
        stub.__version__ = "2.11.0"
        stub.version = types.SimpleNamespace(cuda="13.0")
        stub.ops = types.SimpleNamespace(tnd_paged=types.SimpleNamespace(
            fp8_w8a8_linear_sm90=lambda *a, **k: None))
        stub.cuda = types.SimpleNamespace(is_available=lambda: True)
        saved = sys.modules.get("torch")
        sys.modules["torch"] = stub
        try:
            spec = importlib.util.spec_from_file_location(
                "_sgl_ops_probe", SGLANG_OPS)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.tnd_ops = lambda: stub.ops.tnd_paged
            mod.gpu_cap = lambda: cap
            return mod.fp8_sm90_available()
        finally:
            if saved is not None:
                sys.modules["torch"] = saved
            else:
                sys.modules.pop("torch", None)

    def test_hopper_selected(self):
        for cap in (90, 99):
            with self.subTest(cap=cap):
                self.assertTrue(self._available(cap))

    def test_blackwell_rejected(self):
        # B200 = 100, B300/GB300 = 103. Neither can launch an sm_90a cubin.
        for cap in (100, 103):
            with self.subTest(cap=cap):
                self.assertFalse(self._available(cap))

    def test_pre_hopper_rejected(self):
        for cap in (80, 86, 89):
            with self.subTest(cap=cap):
                self.assertFalse(self._available(cap))


class DocumentationTest(unittest.TestCase):
    """The false "Blackwell compat" claim must not survive anywhere."""

    def test_kernel_header_does_not_claim_blackwell_compat(self):
        # Normalise: the header is line-wrapped C++ comments, so the claim
        # spans a "//\n" boundary and a raw substring test would miss it.
        head = KERNEL.read_text(encoding="utf-8")[:2000]
        flat = " ".join(head.replace("//", " ").split())
        self.assertNotIn("SM100 (Blackwell compat)", flat)
        self.assertIn("does NOT run on Blackwell", flat)

    def test_spec_table_routes_sm100_to_cublaslt(self):
        spec = SPEC.read_text(encoding="utf-8")
        row = [ln for ln in spec.splitlines()
               if ln.startswith("| **SM100**")]
        self.assertTrue(row, "SM100 row not found in the spec table")
        self.assertNotIn("SM90 kernel (compat mode)", row[0])
        self.assertIn("cuBLASLt", row[0])


if __name__ == "__main__":
    unittest.main()

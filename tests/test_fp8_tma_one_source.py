"""H1: one FP8 GEMM source for Hopper and Blackwell, built against CUTLASS 4.x.

Phase H1 of the Hopper gpt-oss/Qwen work; the Hopper kernel-placement decisions D1 and D2.

Terms used below:
  * TMA TU -- one of the two FP8 translation units, csrc/quant/fp8_gemm_sm90.cu
    (Hopper, sm_90a) and csrc/quant/fp8_gemm_sm100.cu (Blackwell, sm_100f).
  * shared header -- csrc/quant/fp8_gemm_tma.cuh, the epilogue tree and launcher
    both TMA TUs instantiate.
  * directory scope -- csrc/quant/sm90/CMakeLists.txt. CMAKE_CUDA_FLAGS is
    directory-scoped, so a TU built there gets a -gencode set that REPLACES
    Torch's instead of being appended to it.

The three cases:
  1. The change made true: the Hopper guard now REQUIRES a 4.x tag (it refused
     one before), plus its toolkit and arch-scope boundaries.
  2. The boundary: the sm90 directory scope leaves exactly one gencode,
     compute_90a/sm_90a, for every flag spelling nvcc accepts -- and a broken
     strip fails the configure.
  3. The one-source rule, checked on a CPU: both TUs instantiate the shared
     header and neither carries an epilogue tree of its own. A drifted second
     copy is the defect H1 removes.

CPU only. Cases 1 and 2 run real cmake (installed on ubuntu-latest); they never
skip, because tests/CORE_TESTS.txt treats a skip as a failure.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTRACTS = REPO / "cmake" / "TndPackagingContracts.cmake"
SM90_SCOPE = REPO / "csrc" / "quant" / "sm90" / "CMakeLists.txt"
SHARED = REPO / "csrc" / "quant" / "fp8_gemm_tma.cuh"
TUS = {
    "sm90": REPO / "csrc" / "quant" / "fp8_gemm_sm90.cu",
    "sm100": REPO / "csrc" / "quant" / "fp8_gemm_sm100.cu",
}
BINDINGS = REPO / "csrc" / "torch_bindings.cpp"


def _cmake(body: str) -> subprocess.CompletedProcess:
    """Configure a throwaway project whose CMakeLists.txt is `body`."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.22)\n"
            "project(h1check NONE)\n" + body, encoding="utf-8")
        return subprocess.run(
            ["cmake", "-S", str(root), "-B", str(root / "b")],
            capture_output=True, text=True, check=False)


def _code_only(src: str) -> str:
    """Drop `//` comment tails so prose about a node is not read as code."""
    return "\n".join(line.split("//", 1)[0] for line in src.splitlines())


class HopperGuardRequiresCutlass4Test(unittest.TestCase):
    """Case 1: tnd_fp8_sm90_buildable's truth table, executed."""

    # (flag, tag, toolkit, archs) -> buildable
    CASES = (
        ("ON", "v4.5.0", "12.8", "80;89;90;100", "ON"),
        ("ON", "v4.5.0", "13.0", "90a", "ON"),
        # The row H1 flipped. Before, v3 answered ON and v4 answered OFF.
        ("ON", "v3.5.1", "12.8", "80;89;90;100", "OFF"),
        # sm_90a needs nvcc >= 12.0.
        ("ON", "v4.5.0", "11.8", "80;90", "OFF"),
        # Hopper not requested: build nothing extra.
        ("ON", "v4.5.0", "13.0", "80;100;103", "OFF"),
        ("OFF", "v4.5.0", "13.0", "90", "OFF"),
    )

    def test_truth_table(self) -> None:
        for flag, tag, toolkit, archs, expected in self.CASES:
            with self.subTest(flag=flag, tag=tag, toolkit=toolkit, archs=archs):
                r = _cmake(
                    f"include([[{CONTRACTS}]])\n"
                    f"set(archs [[{archs}]])\n"
                    f'tnd_fp8_sm90_buildable({flag} [[{tag}]] [[{toolkit}]] '
                    f'"${{archs}}" out)\n'
                    f'if(NOT out STREQUAL [[{expected}]])\n'
                    f'  message(FATAL_ERROR "expected {expected}, got ${{out}}")\n'
                    f"endif()\n")
                self.assertEqual(0, r.returncode, r.stdout + r.stderr)

    def test_an_unset_tag_fails_the_configure(self) -> None:
        """#586: a guard that reads an unset tag must not answer ON."""
        r = _cmake(f"include([[{CONTRACTS}]])\n"
                   "tnd_fp8_sm90_buildable(ON [[]] [[12.8]] [[90]] out)\n"
                   'message(STATUS "unset -> ${out}")\n')
        self.assertNotEqual(0, r.returncode)
        self.assertNotIn("unset -> ON", r.stdout)


class Sm90ScopeReplacesTheGencodeSetTest(unittest.TestCase):
    """Case 2: the boundary -- one gencode survives, for every spelling."""

    FLAGS = {
        "torch_cu128": ("-D_GLIBCXX_USE_CXX11_ABI=1 "
                        "-gencode arch=compute_80,code=sm_80 "
                        "-gencode arch=compute_90,code=sm_90 "
                        "-gencode arch=compute_100,code=sm_100 -O3"),
        "bracketed": ("--generate-code=arch=compute_90,code=[compute_90,sm_90] "
                      "-gencode=arch=compute_89,code=sm_89 -O2"),
        "empty": "",
    }

    @classmethod
    def setUpClass(cls) -> None:
        src = SM90_SCOPE.read_text(encoding="utf-8")
        start = src.index('set(_sm90_flags "${CMAKE_CUDA_FLAGS}")')
        # The gencode block ends where the per-TU target function begins (2026-11-15: the
        # scope holds two TUs, the FP8 GEMM and the grouped expert GEMM).
        cls.block = src[start:src.index("function(_tnd_sm90_tu")]

    def _run(self, flags: str, block: str):
        r = _cmake(f'set(CMAKE_CUDA_FLAGS "{flags}")\n{block}\n'
                   'message(STATUS "RESULT=${CMAKE_CUDA_FLAGS}")\n')
        if r.returncode != 0:
            return None, r.stdout + r.stderr
        line = next(l for l in r.stdout.splitlines() if "RESULT=" in l)
        return line.split("RESULT=", 1)[1].strip(), r.stdout

    def test_only_sm90a_survives(self) -> None:
        for name, flags in self.FLAGS.items():
            with self.subTest(name):
                result, out = self._run(flags, self.block)
                self.assertIsNotNone(result, out)
                self.assertEqual(
                    [("compute_90a", "sm_90a")],
                    re.findall(r"arch=(compute_\w+),code=(\S+)", result), result)

    def test_a_broken_strip_fails_the_configure(self) -> None:
        crippled = "\n".join(
            l for l in self.block.splitlines()
            if "string(REGEX REPLACE" not in l
            and not l.lstrip().startswith("_sm90_flags"))
        result, out = self._run(self.FLAGS["torch_cu128"], crippled)
        self.assertIsNone(result, "a plain sm_90 survived and configure passed")
        self.assertIn("survived the strip", out)


class OneSourcePerKernelTest(unittest.TestCase):
    """Case 3: the two TMA TUs share one epilogue tree (ADR D1)."""

    def test_both_tus_instantiate_the_shared_header(self) -> None:
        for arch, path in TUS.items():
            with self.subTest(arch=arch):
                code = _code_only(path.read_text(encoding="utf-8"))
                self.assertIn('#include "csrc/quant/fp8_gemm_tma.cuh"', code)
                self.assertIn("fp8_tma::Fp8GemmTma<", code)
                self.assertIn("fp8_tma::launch_config<", code)
                # A TU that names any of these carries its own epilogue again.
                for node in ("Sm90ColBroadcast", "Sm90RowBroadcast",
                             "Sm90EVT", "CollectiveBuilder", "cudaMalloc"):
                    self.assertNotIn(node, code, f"{arch}: {node} in the TU")

    def test_the_shared_header_owns_the_epilogue_once(self) -> None:
        code = _code_only(SHARED.read_text(encoding="utf-8"))
        self.assertEqual(1, code.count("struct Fp8GemmTma"))
        self.assertEqual(1, code.count("using ScaleA = "))
        # The arch tag is a template parameter, never a literal, so neither
        # generation is baked into the shared tree.
        self.assertNotIn("cutlass::arch::Sm90", code)
        self.assertNotIn("cutlass::arch::Sm100", code)

    def test_each_tu_names_its_own_generation(self) -> None:
        self.assertIn("cutlass::arch::Sm90,", TUS["sm90"].read_text(encoding="utf-8"))
        self.assertIn("cutlass::arch::Sm100,", TUS["sm100"].read_text(encoding="utf-8"))

    def test_the_two_ops_share_one_body(self) -> None:
        """The torch op wrappers were near-copies (plan D2). One body now."""
        code = _code_only(BINDINGS.read_text(encoding="utf-8"))
        self.assertEqual(1, code.count("static torch::Tensor fp8_w8a8_linear_tma("))
        for op in ("fp8_w8a8_linear_sm90", "fp8_w8a8_linear_sm100"):
            with self.subTest(op=op):
                self.assertRegex(
                    code, r'return fp8_w8a8_linear_tma\(\s*"' + op + '"',
                    f"{op} does not delegate to the shared op body")


if __name__ == "__main__":
    unittest.main()

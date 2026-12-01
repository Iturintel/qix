"""The sm_100a FP8 GEMM is Blackwell-sm_100-ONLY, and every gate must say so.

`csrc/quant/fp8_gemm_sm100.cu` is compiled into its own object library with every
other -gencode stripped and exactly `-gencode arch=compute_100a,code=sm_100a`
appended. `sm_100a` is ARCHITECTURE-CONDITIONAL in precisely the way `sm_90a` is:
tcgen05 is emitted only for compute_100a/sm_100a and does NOT forward-run onto
sm_103 (B300 / GB300 NVL72, Blackwell Ultra).

This is the sibling of tests/test_fp8_sm90_arch_gate.py, and it exists because
that file records the bug being pre-empted here: three gates carried `>= 9`,
which admitted B200 into a cubin it could not launch, and it failed safely only
because a NUMERICS self-check caught the exception. Writing `>= 100` here would
repeat that exactly one architecture later, with sm_103 as the victim.
"""

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BINDINGS = REPO / "csrc" / "torch_bindings.cpp"
KERNEL = REPO / "csrc" / "quant" / "fp8_gemm_sm100.cu"
# The epilogue tree and launcher both FP8 TMA TUs share (H1, 2026-11-13).
SHARED = REPO / "csrc" / "quant" / "fp8_gemm_tma.cuh"
CMAKELISTS = REPO / "CMakeLists.txt"
SM100_CMAKE = REPO / "csrc" / "quant" / "sm100" / "CMakeLists.txt"
SGLANG_OPS = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "_ops.py"
VLLM_OPS = (REPO / "integrations" / "vllm-tnd-decoder" / "vllm_tnd_decoder"
            / "_ops.py")
VLLM_MODEL = (REPO / "integrations" / "vllm-tnd-decoder" / "vllm_tnd_decoder"
              / "model.py")
SGLANG_PATCH = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "patch.py"


def _code_only(src: str) -> str:
    """Drop `//` comment tails so a prose mention of an expression does not read
    as the expression itself."""
    return "\n".join(line.split("//", 1)[0] for line in src.splitlines())


def _py_code_only(src: str) -> str:
    """Same, for `#` comments and docstring prose.

    Crude on purpose: it strips `#` tails and any line inside a triple-quoted
    block. The gates being asserted are one-line `return` expressions, so a
    conservative stripper cannot hide them, and the docstrings here deliberately
    discuss `>= 100` as the wrong answer.
    """
    out, in_doc = [], False
    for line in src.splitlines():
        if line.count('"""') == 1:
            in_doc = not in_doc
            continue
        if in_doc or line.count('"""') == 2:
            continue
        out.append(line.split("#", 1)[0])
    return "\n".join(out)


class CxxGateTest(unittest.TestCase):
    def setUp(self):
        self.src = BINDINGS.read_text(encoding="utf-8")
        self.code = _code_only(self.src)

    def test_gate_is_the_blackwell_family(self):
        """major 10, ANY minor -- measured, not inferred.

        On a real B300/sm_103 the same source built three ways: sm_100f RAN
        correctly, sm_103a RAN correctly, sm_100a FAILED TO LAUNCH. The TU now
        emits sm_100f, which covers sm_100 and sm_103 from one cubin, so a
        `minor == 0` bound would refuse the card the change was made for.
        """
        self.assertIn("prop.major == 10", self.code)
        self.assertNotIn("prop.minor == 0", self.code)

    def test_no_greater_equal_ten_gate(self):
        """`>= 10` would claim a future major (Rubin) this cubin says nothing
        about. Family-conditional is a claim about sm_10x, not about everything
        above it."""
        self.assertNotIn("prop.major >= 10", self.code)

    def test_gate_name_states_the_bound(self):
        # The name is part of the contract: `*_exact_` read as "one minor" and is
        # now wrong; `*_plus_` would read as ">=" and is also wrong.
        self.assertIn("tnd_sm100_family_supported", self.code)
        self.assertNotIn("tnd_sm100_plus_supported", self.code)
        self.assertNotIn("tnd_sm100_exact_supported", self.code)

    def test_error_message_names_the_scope_and_the_fallback(self):
        m = re.search(
            r'TORCH_CHECK\(tnd_sm100_family_supported\(\),(.*?)\);',
            self.src, re.S)
        self.assertIsNotNone(m, "TORCH_CHECK on the SM100 arch gate not found")
        msg = m.group(1)
        self.assertIn("Blackwell", msg)
        # A refusal must name what the caller should use instead.
        self.assertIn("fp8_w8a8_linear", msg)
        # The message must say the family is COVERED, not excluded -- the previous
        # wording named sm_103 as unsupported, which is no longer true.
        self.assertIn("sm_103", msg)
        self.assertIn("FAMILY-conditional", msg)

    def test_op_is_registered_under_its_own_build_flag(self):
        """The op must not exist when the kernel was not built.

        `hasattr(torch.ops.tnd_paged, "fp8_w8a8_linear_sm100")` is the plugins'
        availability probe. If the op were registered unconditionally it would
        answer True on a build with no Blackwell cubin.
        """
        self.assertIn("#ifdef TND_ENABLE_FP8_SM100", self.src)
        self.assertIn('m.def("fp8_w8a8_linear_sm100(', self.src)
        self.assertIn('m.impl("fp8_w8a8_linear_sm100"', self.src)


class KernelSourceTest(unittest.TestCase):
    def setUp(self):
        self.src = KERNEL.read_text(encoding="utf-8")
        # The TU's header explains WHY it omits <torch/extension.h>, so an
        # include assertion has to read code rather than prose.
        self.code = _code_only(self.src)
        # Since H1 the epilogue tree lives in the shared header, not the TU.
        self.shared = SHARED.read_text(encoding="utf-8")
        self.shared_code = _code_only(self.shared)

    def test_asks_for_the_blackwell_arch_tag(self):
        self.assertIn("cutlass::arch::Sm100", self.src)

    def test_the_family_claim_is_backed_by_a_run_not_a_suffix(self):
        """fp8_gemm_sm90.cu's header once advertised "SM100 (Blackwell compat)"
        with nothing behind it. This TU claims MORE (the whole family) so it has to
        show the evidence: the three builds and their outcomes on a real card."""
        low = self.src.lower()
        self.assertNotIn("compat mode", low)
        self.assertIn("sm_103", low)
        self.assertIn("sm_100f", low)
        self.assertIn("b300", low, "the card it was measured on must be named")
        self.assertIn("launch failed", low,
                      "the sm_100a failure is the evidence for the change")

    def test_broadcast_nodes_pass_elementcompute(self):
        """CUTLASS 4.x inserted ElementCompute; 3.5.1 has no such parameter.

            v3.5.1  Sm90ColBroadcast<Stages, CtaTile, Element,
                                     StrideMNL, Alignment, EnableNullptr>
            v4.5.0  Sm90ColBroadcast<Stages, CtaTile, ElementInput_,
                                     ElementCompute, StrideMNL_, ...>

        The Hopper TU had to REMOVE the argument; this one has to ADD it. Omitting
        it does not fail cleanly -- the stride lands in the ElementCompute slot,
        StrideMNL takes its default, and CUTLASS instantiates
        NumericConverter<Stride<...>, float>. The first build of this file
        died exactly that way, in six errors that never name the
        missing parameter.

        So each broadcast node must carry FIVE explicit template arguments,
        and the fourth must be an element type rather than a stride. Since H1
        the nodes live in csrc/quant/fp8_gemm_tma.cuh, shared with Hopper, so
        that is the file read here -- and it must contain them, or this test
        would pass on zero matches.
        """
        for node in ("Sm90ColBroadcast", "Sm90RowBroadcast"):
            with self.subTest(node=node):
                matches = list(re.finditer(
                    re.escape(node) + r"<\s*([^>]*?)>", self.shared_code, re.S))
                self.assertTrue(matches, f"no {node} in {SHARED.name}")
                for m in matches:
                    args = [a.strip() for a in m.group(1).split(",")]
                    self.assertEqual(
                        5, len(args),
                        f"{node} instantiated with {len(args)} template args "
                        f"({args}); CUTLASS 4.x needs "
                        f"<Stages, CtaTile, Element, ElementCompute, StrideMNL>")
                    self.assertNotIn(
                        "Stride", args[3],
                        f"{node}: a stride is in the ElementCompute slot -- this "
                        f"is the 3.5.1 parameter order and will instantiate "
                        f"NumericConverter<Stride, float>")
                    self.assertIn(
                        "Stride", args[4],
                        f"{node}: slot 5 must be the StrideMNL")

    def test_the_version_difference_is_explained_in_the_file(self):
        """A reader of the shared header must not read the extra slot as a
        typo: it names the v3.5.1 spelling it replaced."""
        self.assertIn("v3.5.1", self.shared)
        self.assertIn("ElementCompute", self.shared)

    def test_no_torch_header_pulls_in_python(self):
        """The Python.h trap that killed the sm90 TU's first three builds."""
        for code in (self.code, self.shared_code):
            self.assertNotIn("torch/extension.h", code)
            self.assertNotIn("#include <torch", code)

    def test_the_tu_builds_from_the_shared_header(self):
        """One source per kernel ( D1)
        the TU instantiates fp8_tma::Fp8GemmTma and defines no epilogue of its
        own."""
        self.assertIn('#include "csrc/quant/fp8_gemm_tma.cuh"', self.code)
        self.assertIn("fp8_tma::Fp8GemmTma<", self.code)
        self.assertIn("fp8_tma::launch_config<", self.code)
        for node in ("Sm90ColBroadcast", "Sm90RowBroadcast", "Sm90EVT",
                     "CollectiveBuilder"):
            self.assertNotIn(node, self.code,
                             f"{node} is back in the TU: a second copy of the "
                             f"shared epilogue")


class BuildWiringTest(unittest.TestCase):
    """The sm100 TU is built in its OWN DIRECTORY SCOPE, which is load-bearing.

    CMake emits CMAKE_CUDA_FLAGS -- where Torch injects its -gencode set -- before
    any target_compile_options, so the "strip a copy and re-add" pattern the sm_90a
    library used until H1 can only ever APPEND. For a FAMILY-conditional target that is
    fatal, not merely wasteful:

        nvcc fatal : The same GPU code (`sm_100f`) generated for non
                     family-specific and family-specific GPU arch

    Torch's compute_100/sm_100 collides with compute_100f/sm_100f. It killed both
    cu130 ABI variants the moment Blackwell entered the arch scope (build
    32260547321). CMAKE_CUDA_FLAGS is directory-scoped, so a subdirectory can
    REPLACE it; that is why this target does not live in the root file.
    """

    def setUp(self):
        self.cmake = CMAKELISTS.read_text(encoding="utf-8")
        self.sub = (REPO / "csrc" / "quant" / "sm100"
                    / "CMakeLists.txt").read_text(encoding="utf-8")

    def test_the_target_is_defined_in_its_own_scope(self):
        self.assertIn("add_subdirectory(csrc/quant/sm100)", self.cmake)
        self.assertIn("add_library(tnd_fp8_gemm_sm100_obj OBJECT", self.sub)
        self.assertNotIn("add_library(tnd_fp8_gemm_sm100_obj", self.cmake,
                         "the target is back in the root file, where its gencode "
                         "set can only be appended to Torch's")

    def test_the_family_conditional_target_is_emitted(self):
        """compute_100f, not compute_100a. THE measured difference: an sm_100a
        cubin fails to launch on sm_103; the family build runs on both."""
        self.assertIn("-gencode arch=compute_100f,code=sm_100f", self.sub)
        self.assertNotIn("code=sm_100a", self.sub)

    def test_the_inherited_gencodes_are_REPLACED_not_appended(self):
        """The distinction the nvcc fatal turns on: it must overwrite
        CMAKE_CUDA_FLAGS, not hand a modified copy to target_compile_options."""
        self.assertIn('set(CMAKE_CUDA_FLAGS "${_sm100_flags}")', self.sub)
        self.assertIn("string(REGEX REPLACE", self.sub)
        # Both spellings nvcc accepts must be stripped.
        self.assertIn("gencode", self.sub)
        self.assertIn("generate-code", self.sub)

    def test_a_surviving_plain_sm100_fails_the_configure(self):
        """Better a loud configure error than the same nvcc fatal 90 seconds in."""
        self.assertIn("FATAL_ERROR", self.sub)
        self.assertIn("family vs non-family", self.sub)

    def test_cmake_adds_no_architectures_of_its_own(self):
        self.assertIn("CUDA_ARCHITECTURES OFF", self.sub)

    def test_the_two_kernels_keep_separate_cutlass_trees(self):
        """The coexistence invariant. See the plan's §3 risk 1."""
        self.assertIn("TND_CUTLASS_SM100_TAG", self.cmake)
        # The 4.x root must be BEFORE the other include dirs on its one target,
        # or a v3.5.1 cutlass/cutlass.h wins the search.
        self.assertIn(
            "target_include_directories(tnd_fp8_gemm_sm100_obj BEFORE PRIVATE",
            self.sub)

    def test_direct_driver_call_workaround_is_not_applied_to_sm100(self):
        """It works around a v3-only predicate bug; this TU is always 4.x."""
        code = "\n".join(l for l in self.sub.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertNotIn("CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL", code)


class PluginGateTest(unittest.TestCase):
    """Both plugins must bound the same way -- one op, one arch rule."""

    CASES = (("sglang", SGLANG_OPS), ("vllm", VLLM_OPS))

    def _gate_body(self, path):
        src = _py_code_only(path.read_text(encoding="utf-8"))
        self.assertIn("def fp8_sm100_available", src)
        body = src.split("def fp8_sm100_available", 1)[1]
        return body.split("\ndef ", 1)[0]

    def test_gate_includes_sm103(self):
        """B300 is the card this kernel now exists for; excluding it was the old
        bound, correct for an sm_100a cubin and wrong for the sm_100f one."""
        for name, path in self.CASES:
            with self.subTest(plugin=name):
                body = self._gate_body(path)
                self.assertNotIn("minor == 0", body)
                self.assertNotIn("== 100\n", body)

    def test_gate_is_the_family_and_not_open_ended(self):
        for name, path in self.CASES:
            with self.subTest(plugin=name):
                body = self._gate_body(path)
                # sglang bounds the packed cap; vllm compares major alone.
                self.assertTrue(
                    "100 <= gpu_cap() < 110" in body or "major == 10" in body,
                    f"{name}: gate is not the Blackwell family:\n{body}")
                # A future major is a different family.
                self.assertNotIn("major >= 10", body)

    def test_presence_is_paired_with_a_numerics_check(self):
        """Availability alone must never select the kernel.

        This kernel had never executed on hardware when it landed, so a build
        that links it says nothing about whether it should be preferred. Both
        plugins must own a `fp8_sm100_correct`.
        """
        for name, path in self.CASES:
            with self.subTest(plugin=name):
                src = path.read_text(encoding="utf-8")
                self.assertIn("def fp8_sm100_correct", src)

    def test_the_op_symbol_is_probed_before_use(self):
        for name, path in self.CASES:
            with self.subTest(plugin=name):
                body = self._gate_body(path)
                self.assertIn("fp8_w8a8_linear_sm100", body)


class DispatchChainTest(unittest.TestCase):
    def test_vllm_prefers_sm100_over_sm90_and_vllm_native(self):
        src = _py_code_only(VLLM_MODEL.read_text(encoding="utf-8"))
        self.assertIn("_use_sm100", src)
        # sm100 must be decided before sm90, and sm90 must yield to it: the two
        # gates are disjoint, but an `or`-shaped bug here would arm both.
        i100 = src.index("_use_sm100 =")
        i90 = src.index("_use_sm90 =")
        self.assertLess(i100, i90,
                        "sm100 must be resolved before sm90 in the chain")
        self.assertIn("not _use_sm100", src)

    def test_sglang_select_fp8_gemm_has_an_sm100_rung(self):
        src = _py_code_only(SGLANG_OPS.read_text(encoding="utf-8"))
        body = src.split("def select_fp8_gemm", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("fp8_sm100_available()", body)
        self.assertIn("fp8_sm100_correct()", body)
        self.assertIn('"sm100"', body)


class PlacementTableTest(unittest.TestCase):
    """The Blackwell rows are explicit in BOTH tables, and identical.

    The tables are byte-identical across the two plugins on purpose: the arms
    exist to be read against each other at matched structure. A Blackwell row
    added to one and not the other silently breaks that comparison.
    """

    def _rows(self, path):
        src = path.read_text(encoding="utf-8")
        block = src.split("_PLACEMENT_TABLE = {", 1)[1].split("}", 1)[0]
        return {
            (int(m.group(1)), m.group(2)): m.group(3)
            for m in re.finditer(
                r'\((\d+),\s*"([a-z0-9_]+)"\):\s*"([a-z0-9]+)"', block)
        }

    def test_both_tables_carry_the_same_blackwell_rows(self):
        vllm = {k: v for k, v in self._rows(VLLM_MODEL).items() if k[0] == 100}
        sgl = {k: v for k, v in self._rows(SGLANG_PATCH).items() if k[0] == 100}
        self.assertTrue(vllm, "no (100, ...) rows in the vLLM placement table")
        self.assertEqual(vllm, sgl,
                         "the Blackwell placement rows have drifted apart")

    def test_blackwell_arms_the_projection_measured_to_win(self):
        vllm = self._rows(VLLM_MODEL)
        self.assertEqual("fp8", vllm[(100, "gate_up_proj")])
        # down_proj IS armed on Blackwell, and that is not an inherited number.
        # This assertion used to be "stock" on the grounds that down_proj was a
        # 0.72-1.02x loss on Hopper and unmeasured here. It is measured now:
        # 1xB200, Qwen2.5-7B bf16, conc 32, 200 req, n=5, arming it as the only
        # change gave 2149 gen tok/s / W/tok 0.2606 against 2141 / 0.2642 with
        # it on stock (stock sglang: 2067 / 0.2777).
        #
        # The Hopper figure was a fact about the sm_90 CUTLASS kernel, not about
        # down_proj -- Blackwell runs fp8_w8a8_linear_sm100 (tcgen05) instead.
        self.assertEqual("fp8", vllm[(100, "down_proj")])


class GencodeStripExecutionTest(unittest.TestCase):
    """Run the strip under real cmake. The text tests above say the code LOOKS
    right; only this one says it WORKS, and the regex is where the bug was."""

    # Flag strings as they actually appear in the CI logs, one per shape nvcc
    # accepts. The bracketed form is the one a naive `-gencode arch=...,code=sm_N`
    # regex silently misses.
    CASES = {
        "cu130_accel": (
            "-D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_80,code=sm_80 "
            "-gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 "
            "-gencode arch=compute_100,code=sm_100 "
            "-gencode arch=compute_103,code=sm_103 -O3"),
        "bracketed": (
            "--generate-code=arch=compute_100,code=[compute_100,sm_100] "
            "-gencode=arch=compute_90a,code=sm_90a -O2"),
        "torch_style": (
            "-DONNX_NAMESPACE=onnx_torch -gencode arch=compute_100,code=sm_100 "
            "-Xcudafe --diag_suppress=cc_clobber_ignored"),
    }

    @classmethod
    def setUpClass(cls):
        if not shutil.which("cmake"):
            raise unittest.SkipTest("cmake not installed")
        src = SM100_CMAKE.read_text(encoding="utf-8")
        start = src.index('set(_sm100_flags "${CMAKE_CUDA_FLAGS}")')
        cls.block = src[start:src.index("add_library(tnd_fp8_gemm_sm100_obj")]

    def _run(self, flags, block=None):
        """Evaluate the real strip block against `flags`; return the result."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.22)\n"
                "project(stripcheck NONE)\n"
                'set(CMAKE_CUDA_FLAGS "%s")\n%s\n'
                'message(STATUS "STRIPPED=${CMAKE_CUDA_FLAGS}")\n'
                % (flags, self.block if block is None else block))
            proc = subprocess.run(
                ["cmake", "-S", str(d), "-B", str(d / "b")],
                capture_output=True, text=True)
            out = proc.stdout + proc.stderr
            if proc.returncode != 0:
                return None, out
            marker = "STRIPPED="
            line = next(l for l in out.splitlines() if marker in l)
            return line.split(marker, 1)[1].strip(), out

    def test_exactly_one_gencode_survives_and_it_is_the_family_target(self):
        for name, flags in self.CASES.items():
            with self.subTest(name):
                result, out = self._run(flags)
                self.assertIsNotNone(result, out)
                archs = re.findall(r"arch=(compute_\w+),code=(\S+)", result)
                self.assertEqual([("compute_100f", "sm_100f")], archs, result)

    def test_non_gencode_flags_are_preserved(self):
        """The strip must not eat optimisation levels, defines or -Xcudafe."""
        result, out = self._run(self.CASES["cu130_accel"])
        self.assertIsNotNone(result, out)
        self.assertIn("-D_GLIBCXX_USE_CXX11_ABI=1", result)
        self.assertIn("-O3", result)
        result, out = self._run(self.CASES["torch_style"])
        self.assertIsNotNone(result, out)
        self.assertIn("-Xcudafe --diag_suppress=cc_clobber_ignored", result)

    def test_a_surviving_plain_sm_100_aborts_the_configure(self):
        """Mutate the strip away: the guard must catch what nvcc would."""
        crippled = "\n".join(
            l for l in self.block.splitlines()
            if "string(REGEX REPLACE" not in l
            and not l.startswith("       _sm100_flags"))
        result, out = self._run(self.CASES["cu130_accel"], block=crippled)
        self.assertIsNone(
            result,
            "the configure SUCCEEDED with a plain sm_100 next to sm_100f; nvcc "
            "would then fail with `same GPU code (sm_100f) generated for non "
            "family-specific and family-specific GPU arch`")
        self.assertIn("survived the strip", out)


if __name__ == "__main__":
    unittest.main()

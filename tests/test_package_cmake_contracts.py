from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "cmake" / "TndPackagingContracts.cmake"


def run_cmake_script(
    script: str, *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        script_path = Path(directory) / "contract.cmake"
        # Quoted literals such as "Python_EXECUTABLE" must remain literals on
        # every supported CMake version. Without CMP0054=NEW, older runner CMake
        # dereferences them as variable names and produces a false contract
        # failure that does not exercise TndPackagingContracts.cmake at all.
        content = "cmake_policy(SET CMP0054 NEW)\n" + textwrap.dedent(script)
        script_path.write_text(content, encoding="utf-8")
        return subprocess.run(
            ["cmake", "-P", str(script_path)],
            cwd=ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )


class PackageCMakeContractsTest(unittest.TestCase):
    def assert_cmake_success(self, result: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_cuda_architecture_resolution_contract(self) -> None:
        cases = (
            ("80;86;89;90", "13.0", "80;86;89;90"),
            ("80;86;89;90;100", "12.8", "80;86;89;90;100"),
            ("80;86;89;90;100;103", "12.9", "80;86;89;90;100;103"),
            ("", "12.8", "70;75;80;86;89;90;100"),
            ("", "12.9", "70;75;80;86;89;90;100;103"),
            ("", "12.7", "70;75;80;86;89;90"),
            ("", "13.0", "75;80;86;89;90;100;103"),
        )
        for requested, toolkit, expected in cases:
            with self.subTest(requested=requested, toolkit=toolkit):
                result = run_cmake_script(
                    f"""
                    include([[{CONTRACTS}]])
                    tnd_resolve_cuda_architectures(
                        [[{requested}]] [[{toolkit}]] resolved
                    )
                    if(NOT resolved STREQUAL [[{expected}]])
                        message(FATAL_ERROR
                            "expected '{expected}', resolved '${{resolved}}'"
                        )
                    endif()
                    """
                )
                self.assert_cmake_success(result)

    def test_cuda_architecture_capture_honors_standard_environment_input(self) -> None:
        env = dict(os.environ)
        env["CUDAARCHS"] = "80;86"
        result = run_cmake_script(
            f"""
            include([[{CONTRACTS}]])
            unset(CMAKE_CUDA_ARCHITECTURES)
            tnd_capture_requested_cuda_architectures(from_environment)
            if(NOT from_environment STREQUAL [[80;86]])
                message(FATAL_ERROR
                    "CUDAARCHS was not captured: '${{from_environment}}'"
                )
            endif()
            set(CMAKE_CUDA_ARCHITECTURES [[90]])
            tnd_capture_requested_cuda_architectures(from_cmake)
            if(NOT from_cmake STREQUAL [[90]])
                message(FATAL_ERROR
                    "CMake input did not win: '${{from_cmake}}'"
                )
            endif()
            """,
            env=env,
        )
        self.assert_cmake_success(result)

    def test_numeric_cuda_architectures_translate_to_torch(self) -> None:
        result = run_cmake_script(
            f"""
            include([[{CONTRACTS}]])
            tnd_cuda_architectures_to_torch([[80;86;90;100;103]] torch_archs)
            if(NOT torch_archs STREQUAL [[8.0 8.6 9.0 10.0 10.3]])
                message(FATAL_ERROR "unexpected Torch list '${{torch_archs}}'")
            endif()
            """
        )
        self.assert_cmake_success(result)

    def test_architecture_conditional_targets_translate_to_torch(self) -> None:
        """Hopper WGMMA and Blackwell tcgen05 need 90a/100a, not 90/100.

        Those instructions are architecture-conditional: nvcc emits them only for
        compute_90a/sm_90a and compute_100a/sm_100a. While the contract rejected
        the suffix, no shipped artifact could contain a WGMMA or tcgen05 cubin,
        which is why the Sm80 INT8 kernel was still the best thing available on
        H100/B200. Unlike -real/-virtual, the suffix round-trips through
        TORCH_CUDA_ARCH_LIST cleanly, so there was never a representation
        problem -- the rejection was over-broad.
        """
        result = run_cmake_script(
            f"""
            include([[{CONTRACTS}]])
            tnd_cuda_architectures_to_torch([[80;90;90a;100;100a;100f]] torch_archs)
            if(NOT torch_archs STREQUAL [[8.0 9.0 9.0a 10.0 10.0a 10.0f]])
                message(FATAL_ERROR "unexpected Torch list '${{torch_archs}}'")
            endif()
            """
        )
        self.assert_cmake_success(result)

    def test_conditional_and_plain_targets_stay_distinct(self) -> None:
        """90 and 90a are different targets and must not collapse into one."""
        result = run_cmake_script(
            f"""
            include([[{CONTRACTS}]])
            tnd_cuda_architectures_to_torch([[90;90a]] torch_archs)
            if(NOT torch_archs STREQUAL [[9.0 9.0a]])
                message(FATAL_ERROR "unexpected Torch list '${{torch_archs}}'")
            endif()
            """
        )
        self.assert_cmake_success(result)

    def test_unrepresentable_cuda_architectures_fail_closed(self) -> None:
        for architecture in ("80-real", "90-virtual", "native", "all-major", "OFF",
                             "sm_90", "90ax", "90-a"):
            with self.subTest(architecture=architecture):
                result = run_cmake_script(
                    f"""
                    include([[{CONTRACTS}]])
                    tnd_cuda_architectures_to_torch(
                        [[{architecture}]] torch_archs
                    )
                    """
                )
                self.assertNotEqual(0, result.returncode)
                self.assertIn(
                    f"Unsupported package CUDA architecture '{architecture}'",
                    result.stdout + result.stderr,
                )

    def test_default_cuda_architectures_survive_a_second_configure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            build = root / "build"
            source.mkdir()
            (source / "CMakeLists.txt").write_text(
                textwrap.dedent(
                    f"""\
                    cmake_minimum_required(VERSION 3.22.1)
                    project(TndCudaReconfigureContract LANGUAGES NONE)
                    include([[{CONTRACTS}]])
                    tnd_capture_requested_cuda_architectures(requested)
                    if(requested STREQUAL "")
                        set(CMAKE_CUDA_ARCHITECTURES [[52]] CACHE STRING
                            "simulated compiler-generated default" FORCE)
                    endif()
                    tnd_resolve_cuda_architectures(
                        "${{requested}}" [[12.9]] resolved
                    )
                    tnd_persist_resolved_cuda_architectures("${{resolved}}")
                    file(WRITE "${{CMAKE_BINARY_DIR}}/resolved.txt"
                        "${{resolved}}\n")
                    """
                ),
                encoding="utf-8",
            )

            expected = "70;75;80;86;89;90;100;103"
            for configure_number in (1, 2):
                with self.subTest(configure=configure_number):
                    result = subprocess.run(
                        ["cmake", "-S", str(source), "-B", str(build)],
                        cwd=ROOT,
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        0, result.returncode, result.stdout + result.stderr
                    )
                    self.assertEqual(
                        expected,
                        (build / "resolved.txt").read_text(encoding="utf-8").strip(),
                    )
            cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
            self.assertIn(f"CMAKE_CUDA_ARCHITECTURES:STRING={expected}", cache)


    def test_selected_python_wins_over_disagreeing_path_python(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tools = Path(directory)
            selected_python = tools / "selected-python"
            path_python = tools / "python3"
            selected_python.write_text("#!/bin/sh\nprintf 0\n", encoding="utf-8")
            path_python.write_text("#!/bin/sh\nprintf 1\n", encoding="utf-8")
            selected_python.chmod(0o755)
            path_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{tools}{os.pathsep}{env['PATH']}"

            for selected_variable in ("Python_EXECUTABLE", "Python3_EXECUTABLE"):
                with self.subTest(selected_variable=selected_variable):
                    result = run_cmake_script(
                        f"""
                        include([[{CONTRACTS}]])
                        set({selected_variable} [[{selected_python}]])
                        tnd_select_abi_python(abi_python abi_source)
                        tnd_probe_torch_cxx11_abi(
                            "${{abi_python}}" abi_value abi_result abi_error
                        )
                        if(NOT abi_result EQUAL 0 OR NOT abi_value STREQUAL "0")
                            message(FATAL_ERROR
                                "selected interpreter lost: source=${{abi_source}} "
                                "value=${{abi_value}} error=${{abi_error}}"
                            )
                        endif()
                        if(NOT abi_source STREQUAL "{selected_variable}")
                            message(FATAL_ERROR "unexpected source '${{abi_source}}'")
                        endif()
                        """,
                        env=env,
                    )
                    self.assert_cmake_success(result)

    def test_path_python_is_used_only_without_a_selected_interpreter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tools = Path(directory)
            path_python = tools / "python3"
            path_python.write_text("#!/bin/sh\nprintf 1\n", encoding="utf-8")
            path_python.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = f"{tools}{os.pathsep}{env['PATH']}"
            result = run_cmake_script(
                f"""
                include([[{CONTRACTS}]])
                tnd_select_abi_python(abi_python abi_source)
                tnd_probe_torch_cxx11_abi(
                    "${{abi_python}}" abi_value abi_result abi_error
                )
                if(NOT abi_result EQUAL 0 OR NOT abi_value STREQUAL "1")
                    message(FATAL_ERROR "PATH fallback did not resolve")
                endif()
                if(NOT abi_source STREQUAL "PATH")
                    message(FATAL_ERROR "unexpected source '${{abi_source}}'")
                endif()
                """,
                env=env,
            )
            self.assert_cmake_success(result)

    def test_root_build_uses_captured_architectures_for_torch(self) -> None:
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("tnd_resolve_cuda_architectures(", cmake)
        self.assertLess(
            cmake.index(
                "tnd_capture_requested_cuda_architectures("
                "TND_CUDA_ARCHS_REQUESTED)"
            ),
            cmake.index("check_language(CUDA)"),
        )
        self.assertIn('"${TND_CUDA_ARCHS_REQUESTED}"', cmake)
        self.assertIn("tnd_persist_resolved_cuda_architectures(", cmake)
        self.assertIn("tnd_cuda_architectures_to_torch(", cmake)
        self.assertIn('"${TND_CUDA_ARCHS_RESOLVED}"', cmake)


class CutlassTagAndFp8Sm90ContractTest(unittest.TestCase):
    """THE DEFECT THESE EXIST FOR, AND WHY THEY RUN CMAKE INSTEAD OF READING IT.

    #586 guarded `TND_ENABLE_FP8_SM90` on the CUTLASS tag at `CMakeLists.txt:177`
    while `TND_CUTLASS_TAG` was not created until line 558. CMake compares an
    undefined name in `if(X STREQUAL "")` as the LITERAL STRING "TND_CUTLASS_TAG",
    so both clauses were false, the guard never fired, and --
    built on the fix commit itself -- reproduced the exact compile error:

        -- TND_ENABLE_FP8_SM90: ON (CUDA 13.0.88)
        -- CUTLASS tag: v4.5.0
        fp8_gemm_sm90.cu … error: no instance of constructor "cute::tuple<…>"

    Both cu130 ABI legs went red, the fat DEB shipped cu128-only, and four accel
    arms died on the missing variant in bench.

    `test_delivery_fp8_sm90_auto.py` was green throughout, because every one of
    its assertions was `assertIn` over the TEXT of CMakeLists.txt. Text cannot
    express "line 177 runs before line 558". These cases execute the decision.
    """

    def assert_cmake_success(
        self, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_cutlass_tag_resolution_contract(self) -> None:
        # (requested tag, toolkit version) -> resolved tag
        cases = (
            ("", "12.8", "v3.5.1"),
            ("", "12.9", "v3.5.1"),
            ("", "13.0", "v4.5.0"),
            ("", "13.0.88", "v4.5.0"),
            ("", "13.1", "v4.5.0"),
            # No toolkit at all (host-only build): must not claim CUDA 13.
            ("", "", "v3.5.1"),
            # An explicit pin always wins, on either side of the boundary.
            ("v3.5.1", "13.0", "v3.5.1"),
            ("v4.5.0", "12.8", "v4.5.0"),
        )
        for requested, toolkit, expected in cases:
            with self.subTest(requested=requested, toolkit=toolkit):
                result = run_cmake_script(
                    f"""
                    include([[{CONTRACTS}]])
                    tnd_resolve_cutlass_tag([[{requested}]] [[{toolkit}]] tag)
                    if(NOT tag STREQUAL [[{expected}]])
                        message(FATAL_ERROR
                            "expected '{expected}', resolved '${{tag}}'")
                    endif()
                    """
                )
                self.assert_cmake_success(result)

    def test_fp8_sm90_requires_cutlass_v4_cuda_120_and_arch_scope(self) -> None:
        """The Hopper guard's truth table, since H1 (2026-11-13).

        fp8_gemm_sm90.cu now includes csrc/quant/fp8_gemm_tma.cuh, the kernel
        source it shares with the Blackwell TU. That header uses the CUTLASS 4.x
        epilogue node spelling, so a v3 tag must answer OFF. Before H1 the
        answer was the opposite (v4 -> OFF), and an unpinned CUDA 13 build
        dropped the kernel.
        """
        # (flag, 4.x tag, toolkit, archs) -> buildable
        cases = (
            ("ON", "v4.5.0", "12.8", "80;89;90;100", "ON"),
            # The public release wheel (oss/public-release.yml): CUDA 12.9, WHEEL_CUDA_ARCHS.
            ("ON", "v4.5.0", "12.9", "80;89;90;100;103", "ON"),
            ("ON", "v4.5.0", "13.0", "90", "ON"),
            ("ON", "v4.5.0", "12.0", "90a", "ON"),
            # The row H1 flipped: a v3 tag cannot compile the shared header.
            ("ON", "v3.5.1", "12.8", "80;90;100", "OFF"),
            # sm_90a needs nvcc >= 12.0.
            ("ON", "v4.5.0", "11.8", "80;90", "OFF"),
            # Hopper was never asked for: compile nothing extra.
            ("ON", "v4.5.0", "13.0", "80;86;89;100;103", "OFF"),
            # A host-only configure leaves the toolkit and arch list empty.
            ("ON", "v4.5.0", "", "", "OFF"),
            ("OFF", "v4.5.0", "13.0", "90", "OFF"),
        )
        for flag, tag, toolkit, archs, expected in cases:
            with self.subTest(flag=flag, tag=tag, toolkit=toolkit, archs=archs):
                result = run_cmake_script(
                    f"""
                    include([[{CONTRACTS}]])
                    set(archs [[{archs}]])
                    tnd_fp8_sm90_buildable({flag} [[{tag}]] [[{toolkit}]]
                                           "${{archs}}" buildable)
                    if(NOT buildable STREQUAL [[{expected}]])
                        message(FATAL_ERROR
                            "expected '{expected}', got '${{buildable}}'")
                    endif()
                    """
                )
                self.assert_cmake_success(result)

    def test_fp8_sm100_requires_cutlass_v4_cuda_128_and_arch_scope(self) -> None:
        """The Blackwell guard's truth table.

        fp8_gemm_sm100.cu asks the collective builders for
        `cutlass::arch::Sm100`, which v3.5.1 has no notion of, so v4 is
        REQUIRED. Since H1 (2026-11-13) its Hopper sibling requires v4 too:
        both include csrc/quant/fp8_gemm_tma.cuh.
        """
        # (flag, tag, toolkit, archs) -> buildable
        #
        # THE FLOOR IS 12.9, NOT 12.8, AND THAT IS A MEASURED CHOICE. The TU
        # targets `compute_100f` (family-conditional) because an `sm_100a` cubin
        # was measured FAILING TO LAUNCH on a real B300/sm_103 while `sm_100f` ran
        # correctly on both sm_100 and sm_103. `100a` needed 12.8; `f` needs 12.9.
        cases = (
            ("ON", "v4.5.0", "12.9", "80;90;100", "ON"),
            # The public release wheel (oss/public-release.yml): CUDA 12.9, WHEEL_CUDA_ARCHS.
            ("ON", "v4.5.0", "12.9", "80;89;90;100;103", "ON"),
            ("ON", "v4.5.0", "13.0", "100a", "ON"),
            # A B300-only build asks for Blackwell just as much as a B200 one.
            ("ON", "v4.5.0", "13.0", "103", "ON"),
            ("ON", "v4.5.0", "13.0", "100f", "ON"),
            # v3 cannot compile the Sm100 builders.
            ("ON", "v3.5.1", "12.9", "80;90;100", "OFF"),
            # 12.8 could emit 100a but NOT 100f, which is what this TU needs now.
            # This is the row that changed, and it is why every cu128 DEB job
            # builds nothing here until that container moves.
            ("ON", "v4.5.0", "12.8", "80;90;100", "OFF"),
            ("ON", "v4.5.0", "12.6", "80;90;100", "OFF"),
            # Blackwell was never asked for: compile nothing extra.
            ("ON", "v4.5.0", "13.0", "80;86;89;90", "OFF"),
            # A host-only configure leaves the arch list empty.
            ("ON", "v4.5.0", "13.0", "", "OFF"),
            ("OFF", "v4.5.0", "13.0", "80;90;100", "OFF"),
        )
        for flag, tag, toolkit, archs, expected in cases:
            with self.subTest(flag=flag, tag=tag, toolkit=toolkit, archs=archs):
                result = run_cmake_script(
                    f"""
                    include([[{CONTRACTS}]])
                    set(archs [[{archs}]])
                    tnd_fp8_sm100_buildable({flag} [[{tag}]] [[{toolkit}]]
                                            "${{archs}}" buildable)
                    if(NOT buildable STREQUAL [[{expected}]])
                        message(FATAL_ERROR
                            "expected '{expected}', got '${{buildable}}'")
                    endif()
                    """
                )
                self.assert_cmake_success(result)

    def test_an_unresolved_tag_never_reaches_the_sm100_guard(self) -> None:
        """Same #586 lesson, applied to the Blackwell guard.

        An unresolved tag is not evidence that a kernel builds, and answering ON
        is how a build that cannot compile got shipped once already.
        """
        result = run_cmake_script(
            f"""
            include([[{CONTRACTS}]])
            tnd_fp8_sm100_buildable(ON [[]] [[12.8]] [[100]] buildable)
            message(STATUS "unresolved -> ${{buildable}}")
            """
        )
        self.assertNotEqual(
            0, result.returncode,
            "an unresolved CUTLASS tag was accepted by the SM100 guard")
        self.assertNotIn("unresolved -> ON", result.stdout)
        self.assertIn("unresolved CUTLASS tag", result.stderr)

    def test_the_fp8_tma_kernels_keep_their_own_cutlass_tag(self) -> None:
        """The coexistence invariant, as text, because that is where it lives.

        `TND_CUTLASS_TAG` (the primary tag: v3.5.1 on CUDA 12) and
        `TND_CUTLASS_SM100_TAG` (always 4.x, used by BOTH FP8 TMA TUs since H1)
        must be SEPARATE cache variables. Collapsing them into one would put the
        whole build on 4.x on CUDA 12, or the FP8 header on v3.5.1, which
        cannot compile it.
        """
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(TND_CUTLASS_SM100_TAG "v4.5.0" CACHE STRING', cmake,
                      "the FP8 TMA CUTLASS tag is no longer its own cache entry")
        # The 4.x include root reaches exactly the two FP8 TMA targets, each in
        # its own directory scope (csrc/quant/sm90, csrc/quant/sm100). The root
        # file may VALIDATE the path exists; it must not put it on any target's
        # include search path. If it reached tnd_paged_cuda, the CUTLASS 2.x/3.x
        # kernels there would compile against 4.x headers on a CUDA 12 build.
        for call in re.findall(r"target_include_directories\((?:[^()]|\([^()]*\))*\)",
                               cmake, re.S):
            self.assertNotIn("TND_CUTLASS_SM100_INCLUDE_ROOT", call,
                             "the CUTLASS 4.x include root reaches a target in the "
                             "ROOT CMakeLists:\n" + call)
        # The sm90 scope builds its TUs through one function (2026-11-15: the FP8
        # GEMM and the grouped expert GEMM), so there the 4.x root is put first
        # for `${target}` and both TUs must be built through that function.
        first = {
            "sm100": ("target_include_directories(tnd_fp8_gemm_sm100_obj BEFORE PRIVATE\n"
                      "    ${TND_CUTLASS_SM100_INCLUDE_ROOT}/include\n"),
            "sm90": ("    target_include_directories(${target} BEFORE PRIVATE\n"
                     "        ${TND_CUTLASS_SM100_INCLUDE_ROOT}/include\n"),
        }
        for arch in ("sm90", "sm100"):
            with self.subTest(arch=arch):
                sub = (ROOT / "csrc" / "quant" / arch
                       / "CMakeLists.txt").read_text(encoding="utf-8")
                self.assertIn(
                    first[arch], sub,
                    "the 4.x root must come FIRST, or a v3.5.1 cutlass/cutlass.h "
                    "wins the search")
                self.assertIn("${TND_CUTLASS_SM100_INCLUDE_ROOT}/tools/util/include", sub)
        sm90 = (ROOT / "csrc" / "quant" / "sm90" / "CMakeLists.txt").read_text(encoding="utf-8")
        for tu in ("_tnd_sm90_tu(tnd_fp8_gemm_sm90_obj ../fp8_gemm_sm90.cu)",
                   "_tnd_sm90_tu(tnd_moe_gemm_sm90_obj ../moe/moe_gemm_sm90.cu)"):
            self.assertIn(tu, sm90, "an sm_90a TU built outside _tnd_sm90_tu skips the 4.x-first include order")

    def test_the_4x_tree_is_fetched_when_only_the_hopper_kernel_is_on(self) -> None:
        """A cu128 build never enables the Blackwell kernel (its floor is nvcc
        12.9), but it does enable the Hopper one. Before H1 the 4.x checkout was
        declared only under TND_ENABLE_FP8_SM100, so a Hopper-only build would
        have an empty include root."""
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn(
            "if((TND_ENABLE_FP8_SM90 OR TND_ENABLE_FP8_SM100)\n"
            "   AND TND_HAS_CUDA AND NOT TND_TORCHFREE)\n"
            "    set(_TND_FP8_TMA_TREE ON)", cmake,
            "the 4.x tree must be wanted when either FP8 TMA kernel is on")
        self.assertEqual(
            2, cmake.count("if(_TND_FP8_TMA_TREE)"),
            "the 4.x CUTLASS checkout must be declared AND populated under the "
            "same condition")

    def test_a_torch_free_build_never_fetches_the_4x_tree(self) -> None:
        """Both FP8 TMA TUs are added under Torch_FOUND, and a torch-free build
        never looks for Torch. A cu128 torch-free DEB with 90 in its arch list
        used to download v4.5.0 anyway, and a failed fetch stopped its configure
        on the include-root FATAL_ERROR. Same gate as cutlass_flashmla."""
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("if(TND_ENABLE_FP8_SM90 OR TND_ENABLE_FP8_SM100)", cmake,
                         "a 4.x fetch gate without NOT TND_TORCHFREE is back")
        gate = cmake.index("set(_TND_FP8_TMA_TREE OFF)")
        self.assertLess(gate, cmake.index("cutlass_sm100\n"),
                        "the gate must be computed before the 4.x checkout is declared")

    def test_an_unresolved_tag_never_reaches_the_fp8_guard(self) -> None:
        """THE REGRESSION, AS BEHAVIOUR RATHER THAN AS TEXT.

        Feeding the guard the empty/unresolved tag is what the broken ordering
        did. It must not answer ON: an unresolved tag is not evidence that the
        kernel builds. `tnd_resolve_cutlass_tag` is total, so the only way to
        produce "" here is to call the two out of order.
        """
        result = run_cmake_script(
            f"""
            include([[{CONTRACTS}]])
            tnd_fp8_sm90_buildable(ON [[]] [[12.8]] [[90]] buildable)
            message(STATUS "unresolved -> ${{buildable}}")
            """
        )
        self.assertNotEqual(
            0, result.returncode,
            "an unresolved CUTLASS tag was accepted -- this is the exact shape "
            "of the #586 ordering bug, where the guard read an undefined "
            "TND_CUTLASS_TAG and let the cu130 build attempt the TU")
        self.assertNotIn("unresolved -> ON", result.stdout)
        # CMake re-wraps FATAL_ERROR text, so match a phrase that survives it.
        self.assertIn("unresolved CUTLASS tag", result.stderr)

    def test_the_root_build_resolves_the_tag_before_it_guards_on_it(self) -> None:
        """The ordering itself, checked where it lives.

        The contract functions cannot enforce their own call order, so this is
        the one place a positional assertion is the right tool -- and it is
        about two CALLS, not about the text of a condition.
        """
        cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        resolve = cmake.index("tnd_resolve_cutlass_tag(")
        tma_tag = cmake.index('set(TND_CUTLASS_SM100_TAG "v4.5.0" CACHE STRING')
        guard = cmake.index("tnd_fp8_sm90_buildable(")
        self.assertLess(tma_tag, guard,
                        "the Hopper guard reads TND_CUTLASS_SM100_TAG before it is "
                        "set -- the #586 ordering bug, one variable over")
        fetch = cmake.index("GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git")
        self.assertLess(resolve, guard,
                        "the FP8 guard runs before the tag it reads is resolved")
        self.assertLess(guard, fetch,
                        "the tag must be settled before FetchContent pins CUTLASS")
        self.assertEqual(
            1, cmake.count("tnd_resolve_cutlass_tag("),
            "a second resolution site can disagree with the one the guard saw")


if __name__ == "__main__":
    unittest.main()

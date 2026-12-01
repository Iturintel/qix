"""FlashMLA's SM100 target asks nvcc for C++20 without CMake's CUDA_STANDARD property.

The cu130 build container is nvidia/cuda:13.0.1-devel-ubuntu22.04 with Ubuntu 22.04's CMake 3.22,
which has no CUDA20 dialect table for nvcc. `CUDA_STANDARD 20` failed the generate step of build
38412240292 ("requires the language dialect CUDA20 (with compiler extensions), but CMake does not
know the compile flags to use to enable it"), so the cu130 torch-ABI leg (the B300 library) failed.
"""
import pathlib
import re

CM = (pathlib.Path(__file__).resolve().parent.parent / "csrc" / "attention" / "flashmla_sm100" / "CMakeLists.txt").read_text()
CODE = "\n".join(l.split("#", 1)[0] for l in CM.splitlines())


def test_no_cuda_standard_property_on_the_target():
    assert not re.search(r"\bCUDA_STANDARD\s+20\b", CODE), "CMake 3.22 cannot generate CUDA20"
    assert not re.search(r"\bCUDA_STANDARD_REQUIRED\s+ON\b", CODE)


def test_no_cxx_standard_20_either():
    """With no CUDA_STANDARD, CMake derives the CUDA dialect of the .cu sources from CXX_STANDARD, so
    `CXX_STANDARD 20` still demanded CUDA20 and failed the generate step again (build 38415805697)."""
    assert not re.search(r"\bCXX_STANDARD\s+20\b", CODE)


def test_the_directory_drops_the_repo_wide_cuda_standard_before_the_target():
    target = CODE.index("add_library(tnd_flashmla_sm100_obj")
    for stmt in ("unset(CMAKE_CUDA_STANDARD)", "unset(CMAKE_CUDA_STANDARD_REQUIRED)"):
        assert stmt in CODE and CODE.index(stmt) < target, stmt


def test_nvcc_gets_cxx20_directly_and_only_once():
    assert CODE.count("$<$<COMPILE_LANGUAGE:CUDA>:-std=c++20>") == 1


def test_the_directory_drops_the_repo_wide_cxx_standard_before_the_target():
    """CMake takes the CUDA dialect from CXX_STANDARD when CUDA_STANDARD is unset, and the repo-wide
    CMAKE_CXX_STANDARD 17 sets CXX_STANDARD on every new target. Build 38417167670 got a CMake-added
    -std=c++17 after -std=c++20; nvcc kept the last -std and failed on common_subroutine.h:112
    ("a lambda is not allowed in an unevaluated expression")."""
    target = CODE.index("add_library(tnd_flashmla_sm100_obj")
    for stmt in ("unset(CMAKE_CXX_STANDARD)", "unset(CMAKE_CXX_STANDARD_REQUIRED)"):
        assert stmt in CODE and CODE.index(stmt) < target, stmt


def test_configure_fails_if_either_standard_property_survives():
    """A cache entry for CMAKE_CXX_STANDARD would reappear after unset(); configure stops instead."""
    check = CODE[CODE.index("add_library(tnd_flashmla_sm100_obj"):]
    assert re.search(r"foreach\(\s*(\w+)\s+CUDA\s+CXX\s*\)", check)
    assert "get_target_property" in check and "FATAL_ERROR" in check
    assert re.search(r"get_target_property\(\s*\w+\s+tnd_flashmla_sm100_obj\s+\$\{\w+\}_STANDARD\s*\)", check)


def test_the_extensions_mode_stays_at_the_compiler_default():
    """The repo's cmake_minimum_required(3.22.1) turns CMP0128 on. Under it, an EXTENSIONS value that
    differs from the compiler default makes CMake add the default -std flag with no standard set.
    The directory set CMAKE_CUDA_EXTENSIONS OFF (nvcc's default is ON), so build 38421483842 still got
    -std=c++17 next to -std=c++20 and failed on common_subroutine.h:112 again."""
    assert not re.search(r"(?<!\w)set\(\s*CMAKE_(CUDA|CXX)_EXTENSIONS\b", CODE)
    assert not re.search(r"\b(CUDA|CXX)_EXTENSIONS\s+(ON|OFF|TRUE|FALSE|0|1)\b", CODE)
    target = CODE.index("add_library(tnd_flashmla_sm100_obj")
    for stmt in ("unset(CMAKE_CUDA_EXTENSIONS)", "unset(CMAKE_CXX_EXTENSIONS)"):
        assert stmt in CODE and CODE.index(stmt) < target, stmt


def test_configure_fails_if_an_extensions_property_differs_from_the_default():
    check = CODE[CODE.index("add_library(tnd_flashmla_sm100_obj"):]
    assert re.search(r"get_target_property\(\s*\w+\s+tnd_flashmla_sm100_obj\s+\$\{\w+\}_EXTENSIONS\s*\)", check)
    assert re.search(r"CMAKE_\$\{\w+\}_EXTENSIONS_DEFAULT", check)

include_guard(GLOBAL)

# Capture an explicit package architecture request before CUDA compiler
# detection. The standard CUDAARCHS environment variable is an input just like
# -DCMAKE_CUDA_ARCHITECTURES; the CMake variable wins when both are present.
function(tnd_capture_requested_cuda_architectures output_variable)
    if(DEFINED CMAKE_CUDA_ARCHITECTURES
       AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(_tnd_requested_architectures "${CMAKE_CUDA_ARCHITECTURES}")
    elseif(DEFINED ENV{CUDAARCHS} AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
        set(_tnd_requested_architectures "$ENV{CUDAARCHS}")
    else()
        set(_tnd_requested_architectures "")
    endif()

    set(${output_variable} "${_tnd_requested_architectures}" PARENT_SCOPE)
endfunction()

# Resolve the CUDA architectures used by a package build. Caller input is a
# contract: only select a toolkit-safe default when no architecture was given.
function(tnd_resolve_cuda_architectures requested_architectures toolkit_version output_variable)
    if(NOT "${requested_architectures}" STREQUAL "")
        set(_tnd_resolved_architectures "${requested_architectures}")
    else()
        # No request: build what the release ships. This list is the release
        # scope in .github/workflows/build-package-release.yml (cuda_arch_core,
        # cuda_arch_accel, cuda_arch_wheel) and oss/public-release.yml
        # (WHEEL_CUDA_ARCHS); tests/test_delivery_default_cuda_arch_lists.py
        # fails when they drift. An sdist or `pip install .` that left out a
        # shipped arch had no image for that GPU: without 120 an RTX 50-series
        # or RTX PRO 6000 failed with "no kernel image is available"
        # (oss/qix_smoke/README.md, 2026-12-03). sm_86 cards run the sm_80
        # SASS, so 86 is not listed.
        set(_tnd_release_architectures "80;89;90;100;103;120")

        # A toolkit only drops the targets it cannot emit. sm_100 (B200/GB200)
        # and sm_120 (RTX 50-series, RTX PRO 6000) need CUDA >= 12.8;
        # sm_103 (B300/GB300, a target DISTINCT from sm_100) needs >= 12.9.
        set(_tnd_resolved_architectures "${_tnd_release_architectures}")
        if("${toolkit_version}" VERSION_LESS "12.9")
            list(REMOVE_ITEM _tnd_resolved_architectures 103)
        endif()
        if("${toolkit_version}" VERSION_LESS "12.8")
            list(REMOVE_ITEM _tnd_resolved_architectures 100 120)
        endif()
    endif()

    set(${output_variable} "${_tnd_resolved_architectures}" PARENT_SCOPE)
endfunction()

# CUDA compiler detection creates CMAKE_CUDA_ARCHITECTURES as a cache entry.
# Persist the package-resolved value over that generated entry so a second
# configure of the same build directory cannot reinterpret the compiler
# default as a new caller request.
function(tnd_persist_resolved_cuda_architectures resolved_architectures)
    set(CMAKE_CUDA_ARCHITECTURES "${resolved_architectures}"
        CACHE STRING "CUDA architectures resolved by the TND package contract"
        FORCE)
    set(CMAKE_CUDA_ARCHITECTURES "${resolved_architectures}" PARENT_SCOPE)
endfunction()

# Convert the package's CUDA architecture set to Torch's dotted spelling.
#
# Numeric compute capabilities and ARCHITECTURE-CONDITIONAL targets are both
# accepted; CMake meta-values (native/all/all-major/OFF) and -real/-virtual
# suffixes are not, because TORCH_CUDA_ARCH_LIST cannot preserve their exact
# semantics and silently widening the target set is worse than failing.
#
# WHY THE 'a'/'f' SUFFIXES MUST BE EXPRESSIBLE. Hopper WGMMA and Blackwell
# tcgen05 are architecture-conditional instructions: they are only emitted for
# `compute_90a`/`sm_90a` and `compute_100a`/`sm_100a`, NOT for plain
# `sm_90`/`sm_100`. Rejecting the suffix meant no shipped artifact could
# contain a WGMMA or tcgen05 cubin at all, which is why csrc/quant/
# fp8_gemm_sm90.cu (Sm90, TMA + warp-specialized) could not be compiled then
# and why the INT8 wedge — an Sm80 kernel — was still the best thing
# available on H100 and B200. Unlike the -real/-virtual suffixes, 'a' and 'f'
# DO round-trip through TORCH_CUDA_ARCH_LIST ("9.0a"), so there is no
# representation problem here; the blanket rejection was over-broad.
#
# 'a' = architecture-conditional (no forward compatibility: an sm_90a binary
# does NOT run on Blackwell). 'f' = family-conditional (CUDA >= 12.9).
function(tnd_cuda_architectures_to_torch cuda_architectures output_variable)
    set(_tnd_torch_architectures "")
    foreach(_tnd_arch IN LISTS cuda_architectures)
        if(NOT "${_tnd_arch}" MATCHES "^[0-9][0-9]+[af]?$")
            message(FATAL_ERROR
                "Unsupported package CUDA architecture '${_tnd_arch}'. "
                "Use numeric compute capabilities such as 80 or 80;86;90, "
                "optionally with an architecture-conditional 'a' or "
                "family-conditional 'f' suffix (90a, 100a, 100f); "
                "CMake meta-values and -real/-virtual suffixes are not "
                "supported because TORCH_CUDA_ARCH_LIST cannot preserve "
                "their exact semantics.")
        endif()

        # Split an optional trailing suffix off before the major/minor split, so
        # '90a' becomes '9.0a' rather than being mis-parsed as major '90'.
        set(_tnd_suffix "")
        set(_tnd_digits "${_tnd_arch}")
        if("${_tnd_arch}" MATCHES "^([0-9]+)([af])$")
            set(_tnd_digits "${CMAKE_MATCH_1}")
            set(_tnd_suffix "${CMAKE_MATCH_2}")
        endif()

        string(LENGTH "${_tnd_digits}" _tnd_arch_length)
        math(EXPR _tnd_major_length "${_tnd_arch_length} - 1")
        string(SUBSTRING "${_tnd_digits}" 0 ${_tnd_major_length} _tnd_major)
        string(SUBSTRING "${_tnd_digits}" ${_tnd_major_length} 1 _tnd_minor)
        list(APPEND _tnd_torch_architectures "${_tnd_major}.${_tnd_minor}${_tnd_suffix}")
    endforeach()

    list(REMOVE_DUPLICATES _tnd_torch_architectures)
    string(JOIN " " _tnd_torch_architectures ${_tnd_torch_architectures})
    set(${output_variable} "${_tnd_torch_architectures}" PARENT_SCOPE)
endfunction()

# Choose the interpreter whose Torch installation defines the package ABI.
# An explicitly selected package interpreter must win over an unrelated
# python3 on PATH. PATH is consulted only when neither CMake Python variable
# identifies an interpreter.
function(tnd_select_abi_python output_python output_source)
    if(DEFINED Python_EXECUTABLE
       AND NOT "${Python_EXECUTABLE}" STREQUAL ""
       AND NOT "${Python_EXECUTABLE}" MATCHES "-NOTFOUND$")
        set(_tnd_python "${Python_EXECUTABLE}")
        set(_tnd_source "Python_EXECUTABLE")
    elseif(DEFINED Python3_EXECUTABLE
           AND NOT "${Python3_EXECUTABLE}" STREQUAL ""
           AND NOT "${Python3_EXECUTABLE}" MATCHES "-NOTFOUND$")
        set(_tnd_python "${Python3_EXECUTABLE}")
        set(_tnd_source "Python3_EXECUTABLE")
    else()
        find_program(_tnd_python NAMES python3 python NO_CACHE)
        if(_tnd_python)
            set(_tnd_source "PATH")
        else()
            set(_tnd_source "")
        endif()
    endif()

    set(${output_python} "${_tnd_python}" PARENT_SCOPE)
    set(${output_source} "${_tnd_source}" PARENT_SCOPE)
endfunction()

function(tnd_probe_torch_cxx11_abi python_executable output_abi output_result output_error)
    execute_process(
        COMMAND "${python_executable}" -c
            "import torch, sys; sys.stdout.write('1' if torch._C._GLIBCXX_USE_CXX11_ABI else '0')"
        OUTPUT_VARIABLE _tnd_abi
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _tnd_result
        ERROR_VARIABLE _tnd_error
        ERROR_STRIP_TRAILING_WHITESPACE
    )

    set(${output_abi} "${_tnd_abi}" PARENT_SCOPE)
    set(${output_result} "${_tnd_result}" PARENT_SCOPE)
    set(${output_error} "${_tnd_error}" PARENT_SCOPE)
endfunction()

# Select the CUTLASS release a build compiles against.
#
# The pinned v3.5.1 does not compile under CUDA 13's nvcc, so CUDA >= 13 takes
# v4.5.0. An explicit request always wins: callers and CI pin per abi_profile.
#
# THIS IS A FUNCTION, NOT AN INLINE `if()` IN CMakeLists.txt, BECAUSE THE TAG HAS
# A CONSUMER THAT MUST RUN AFTER IT. Until 2026-11-13 `tnd_fp8_sm90_buildable`
# took the resolved tag (it now takes TND_CUTLASS_SM100_TAG), and when the resolution lived 380 lines BELOW that guard the guard read an
# undefined variable -- which CMake compares as the literal string
# "TND_CUTLASS_TAG", so both of its clauses were false and it never fired. The
# cu130 DEB legs then attempted a TU that cannot build there and went red in
# CI, the fat DEB shipped cu128-only, and four accel arms died on the
# missing variant three hours later in a benchmark run. Passing the tag as an
# ARGUMENT makes the ordering a data dependency the language enforces instead of
# a fact a reader has to hold.
function(tnd_resolve_cutlass_tag requested_tag toolkit_version output_variable)
    if(NOT requested_tag STREQUAL "")
        set(${output_variable} "${requested_tag}" PARENT_SCOPE)
        return()
    endif()

    if(NOT toolkit_version STREQUAL "" AND toolkit_version VERSION_GREATER_EQUAL "13.0")
        set(${output_variable} "v4.5.0" PARENT_SCOPE)
    else()
        set(${output_variable} "v3.5.1" PARENT_SCOPE)
    endif()
endfunction()

# Turn a release tag of a FetchContent dependency into the commit it names.
#
# A git tag can be moved or re-pushed upstream; a commit cannot. The CUTLASS and
# FlashInfer tags are cache variables because callers choose them (CI pins
# TND_CUTLASS_TAG=v3.5.1, tnd_resolve_cutlass_tag picks v4.5.0 on CUDA >= 13), and
# the guards above compare the TAG string. So the tag stays the input and this
# function hands FetchContent the commit. Each row was read with
# `git ls-remote <repository> refs/tags/<tag>` on 2026-11-28 (the peeled `^{}`
# commit for an annotated tag).
#
# A commit cannot be shallow-cloned by FetchContent, so a pinned ref returns
# shallow = FALSE. A tag with no row here (an operator's own -D override) is
# fetched as the tag, shallow, and the build says so in one STATUS line.
function(tnd_pinned_git_ref repository tag output_ref output_shallow)
    set(_pins
        "NVIDIA/cutlass@v3.5.1=f7b19de32c5d1f3cedfc735c2849f12b537522ee"
        "NVIDIA/cutlass@v4.5.0=e406c186f510a15091cce01f782020ceb7ba8eb5"
        "flashinfer-ai/flashinfer@v0.6.13=57ba7eeb7ea3003a2d6ad5d9a057c4f952709bac")
    foreach(_row IN LISTS _pins)
        string(FIND "${_row}" "=" _eq)
        string(SUBSTRING "${_row}" 0 ${_eq} _key)
        if(_key STREQUAL "${repository}@${tag}")
            math(EXPR _start "${_eq} + 1")
            string(SUBSTRING "${_row}" ${_start} -1 _commit)
            set(${output_ref} "${_commit}" PARENT_SCOPE)
            set(${output_shallow} FALSE PARENT_SCOPE)
            return()
        endif()
    endforeach()
    string(LENGTH "${tag}" _len)
    if(_len EQUAL 40 AND tag MATCHES "^[0-9a-f]+$")  # already a commit
        set(${output_ref} "${tag}" PARENT_SCOPE)
        set(${output_shallow} FALSE PARENT_SCOPE)
        return()
    endif()
    message(STATUS "${repository}: tag ${tag} has no commit pin in "
                   "tnd_pinned_git_ref; fetching the tag as given")
    set(${output_ref} "${tag}" PARENT_SCOPE)
    set(${output_shallow} TRUE PARENT_SCOPE)
endfunction()

# Is the Hopper (sm_90a) FP8 GEMM buildable in this configuration?
#
# csrc/quant/fp8_gemm_sm90.cu includes csrc/quant/fp8_gemm_tma.cuh, the kernel
# source it shares with the Blackwell TU. That header is written against CUTLASS
# **4.x**: its epilogue broadcast nodes take the ElementCompute argument 4.x
# added. So a v3 tag cannot compile it. Until 2026-11-13 this function asked
# the opposite question -- the Hopper TU had its own v3.5.1 copy and refused
# `^v[4-9]` -- and an unpinned CUDA 13 build dropped the kernel. Plan:
# the Hopper gpt-oss/Qwen plan, phase H1.
#
# Pass TND_CUTLASS_SM100_TAG, the tag of the 4.x tree both FP8 TMA TUs compile
# against, not the primary TND_CUTLASS_TAG.
#
# Two further preconditions, each a fact about the toolchain:
#
#   * nvcc >= 12.0, the first toolkit that emits compute_90a / sm_90a.
#   * 90 or 90a in the resolved arch scope. A build that was never asked for
#     Hopper compiles nothing extra.
#
# Returns OFF rather than failing for each of those: an sm_80-only build or a v3
# tag is an ordinary configuration, not a mistake. An unresolved tag IS a
# mistake and is fatal -- #586's failure was a guard that read an undefined
# variable and silently answered "no problem".
function(tnd_fp8_sm90_buildable requested_flag cutlass_tag toolkit_version
                                cuda_architectures output_variable)
    if(NOT requested_flag)
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    if(cutlass_tag STREQUAL "")
        message(FATAL_ERROR
            "tnd_fp8_sm90_buildable called with an unresolved CUTLASS tag; "
            "set TND_CUTLASS_SM100_TAG first")
    endif()

    if(NOT cutlass_tag MATCHES "^v[4-9]")
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    if("${toolkit_version}" STREQUAL ""
       OR "${toolkit_version}" VERSION_LESS "12.0")
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    # list(FIND), not IN_LIST: IN_LIST needs policy CMP0057, and this file is
    # include()d by tests that set no policy (see tnd_fp8_sm100_buildable).
    set(_tnd_arch_list "${cuda_architectures}")
    set(_tnd_hopper OFF)
    foreach(_tnd_h 90 90a)
        list(FIND _tnd_arch_list "${_tnd_h}" _tnd_found)
        if(NOT _tnd_found EQUAL -1)
            set(_tnd_hopper ON)
        endif()
    endforeach()
    set(${output_variable} ${_tnd_hopper} PARENT_SCOPE)
endfunction()

# Is the CUTLASS 4.x SM100 (sm_100a) FP8 GEMM buildable in this configuration?
#
# THE SIBLING OF tnd_fp8_sm90_buildable, WITH THE SAME TAG TEST.
# `csrc/quant/fp8_gemm_sm100.cu` is written against CUTLASS **4.x**: it asks the
# collective builders for `cutlass::arch::Sm100`, which v3.5.1 does not know, and
# it shares csrc/quant/fp8_gemm_tma.cuh with the Hopper TU.
#
# Two further preconditions, each a fact about the toolchain rather than a
# preference:
#
#   * nvcc >= 12.9. The TU targets `compute_100f` -- FAMILY-conditional -- because
#     an `sm_100a` cubin was measured FAILING TO LAUNCH on sm_103 (B300) while
#     `sm_100f` ran correctly on both sm_100 and sm_103 from one image. `100a`
#     needed only 12.8; the `f` suffix needs 12.9. Below that floor nvcc rejects
#     the target outright, so returning OFF is the only honest answer -- and it
#     means every DEB job in a cu128 container builds nothing here until that
#     container moves.
#   * 100 or 100a in the resolved arch scope. Same rule the sm_90a guard
#     applies: a build that was never asked for Blackwell compiles nothing
#     extra.
#
# Returns OFF rather than failing for every one of those, because all three are
# ordinary configurations (an sm_80-only build, a cu126 toolchain) and none is a
# mistake. An unresolved tag IS a mistake and is fatal, exactly as it is for the
# Hopper guard -- #586's failure mode was a guard that read an undefined
# variable and silently answered "no problem".
function(tnd_fp8_sm100_buildable requested_flag cutlass_tag toolkit_version
                                 cuda_architectures output_variable)
    if(NOT requested_flag)
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    if(cutlass_tag STREQUAL "")
        message(FATAL_ERROR
            "tnd_fp8_sm100_buildable called with an unresolved CUTLASS tag; "
            "call tnd_resolve_cutlass_tag first")
    endif()

    # The SM100 collective builders arrived in CUTLASS 4.x. A v3 tag cannot
    # compile this TU.
    if(NOT cutlass_tag MATCHES "^v[4-9]")
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    if("${toolkit_version}" STREQUAL ""
       OR "${toolkit_version}" VERSION_LESS "12.9")
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    # list(FIND) RATHER THAN IN_LIST, DELIBERATELY. `IN_LIST` is only an operator
    # once policy CMP0057 is NEW, and this file is `include()`d by tests and
    # tooling that set no policy at all -- there, CMake reads `100 IN_LIST x` as
    # four unknown arguments and errors out. `list(FIND)` has no policy
    # dependency, so the guard answers the same in the root build and in a
    # three-line script. Found by
    # test_fp8_sm100_requires_cutlass_v4_cuda_128_and_arch_scope.
    # ANY BLACKWELL SPELLING COUNTS. The question this asks is "was Blackwell
    # requested at all", and the TU answers it with ONE family-conditional cubin
    # (sm_100f) that covers sm_100 and sm_103 alike. So 100/100a/100f (B200) and
    # 103/103a/103f (B300) all mean yes; refusing 103 would make a B300-only build
    # silently skip the kernel that exists for it.
    set(_tnd_arch_list "${cuda_architectures}")
    set(_tnd_blackwell OFF)
    foreach(_tnd_bw 100 100a 100f 103 103a 103f)
        list(FIND _tnd_arch_list "${_tnd_bw}" _tnd_found)
        if(NOT _tnd_found EQUAL -1)
            set(_tnd_blackwell ON)
        endif()
    endforeach()
    if(NOT _tnd_blackwell)
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    set(${output_variable} ON PARENT_SCOPE)
endfunction()

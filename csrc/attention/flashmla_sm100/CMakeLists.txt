# FlashMLA's SM100 head-64 sparse prefill, in its own directory scope.
#
# WHAT IS BUILT. One object library, tnd_flashmla_sm100_obj, from two TUs:
#   * flashmla/csrc/kernels/sm100/prefill/sparse/fwd/head64/instantiations/
#     phase1_h64_k512.cu -- FlashMLA's own instantiation of the kernel at
#     d_qk = 512 (DeepSeek-V4), vendored unmodified (see flashmla/README.md);
#   * flashmla_sparse_prefill_sm100.cu -- TND's launcher: plain pointers in,
#     FlashMLA's SparseAttnFwdParams out. No torch header, so no Python.h.
# torch_bindings.cpp registers tnd_paged::flashmla_sparse_prefill over the
# launcher when the parent links this library (TND_ENABLE_FLASHMLA_SM100=1).
#
# WHY A SUBDIRECTORY. The same reason as csrc/quant/sm100/CMakeLists.txt, and
# the block below is that file's block. CMake emits CMAKE_CUDA_FLAGS -- where
# Torch injects its -gencode set -- before any target_compile_options, so a
# target cannot remove an inherited gencode. Torch's compute_100/sm_100 next to
# this TU's compute_100f/sm_100f is fatal:
#
#   nvcc fatal : The same GPU code (`sm_100f`) generated for non family-specific
#                and family-specific GPU arch
#
# CMAKE_CUDA_FLAGS is directory-scoped, so this directory overrides it locally
# and nothing else in the build changes.
#
# WHY compute_100f. Measured on a B300 for the sibling FP8 TU: an sm_100a cubin
# fails to launch on sm_103, an sm_100f cubin runs on sm_100 and sm_103. vLLM
# 0.30.0 builds this same kernel as 10.0f. FlashMLA's own setup.py emits
# sm_100a + sm_103a instead (it says the arch-specific SASS is better); that is
# a second cubin and twice the nvcc time, and nobody has measured the
# difference on this kernel.
#
# The parent sets TND_FLASHMLA_CUTLASS_INCLUDE_ROOT (the CUTLASS commit
# FlashMLA's submodule pins, 4.3.5-dev) before add_subdirectory(); it is
# inherited here. Target names are global, so the parent links
# `tnd_flashmla_sm100_obj` by name.

# Replace, do not append. Drop every inherited -gencode / --generate-code, then
# state the single target this TU is allowed to have.
set(_flashmla_flags "${CMAKE_CUDA_FLAGS}")
string(REGEX REPLACE "-+gencode[ \t=]+arch=compute_[0-9a-zA-Z]+,code=(\\[)?[^ \t]*" " "
       _flashmla_flags "${_flashmla_flags}")
string(REGEX REPLACE "-+generate-code[ \t=]+arch=compute_[0-9a-zA-Z]+,code=(\\[)?[^ \t]*" " "
       _flashmla_flags "${_flashmla_flags}")
string(REGEX REPLACE "  +" " " _flashmla_flags "${_flashmla_flags}")
string(STRIP "${_flashmla_flags}" _flashmla_flags)
string(APPEND _flashmla_flags " -gencode arch=compute_100f,code=sm_100f")
set(CMAKE_CUDA_FLAGS "${_flashmla_flags}")

# A leftover plain sm_100 gencode would reintroduce the fatal above; say so at
# configure time rather than minutes into nvcc.
if(CMAKE_CUDA_FLAGS MATCHES "code=sm_100[^f]" OR CMAKE_CUDA_FLAGS MATCHES "code=sm_100$")
    message(FATAL_ERROR
        "FlashMLA SM100 TU: a plain sm_100 gencode survived the strip. nvcc rejects "
        "sm_100 alongside sm_100f (same GPU code, family vs non-family). Flags: "
        "${CMAKE_CUDA_FLAGS}")
endif()
message(STATUS "FlashMLA SM100 TU CUDA flags: ${CMAKE_CUDA_FLAGS}")

if(NOT EXISTS "${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}/include/cute/tensor.hpp")
    message(FATAL_ERROR
        "FlashMLA SM100 TU: no CUTLASS/CuTe headers at "
        "'${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}'. The parent must populate the "
        "cutlass_flashmla checkout before add_subdirectory(csrc/attention/flashmla_sm100).")
endif()

set(_flashmla_root "${CMAKE_CURRENT_SOURCE_DIR}/flashmla")
# C++20 for nvcc WITHOUT the CUDA_STANDARD property. The cu130 build container
# (nvidia/cuda:13.0.1-devel-ubuntu22.04) has Ubuntu 22.04's CMake 3.22, which
# has no CUDA20 dialect table for nvcc. It refused `CUDA_STANDARD 20` at
# generate time: "Target tnd_flashmla_sm100_obj requires the language dialect
# CUDA20 (with compiler extensions), but CMake does not know the compile flags
# to use to enable it" (build 38412240292). The repo-wide CMAKE_CUDA_STANDARD
# 17 is unset in THIS directory's scope only. -std=c++20 is passed directly below.
#
# The repo-wide CMAKE_CXX_STANDARD 17 goes too. With no CUDA_STANDARD, CMake
# takes the CUDA dialect from CXX_STANDARD, which CMAKE_CXX_STANDARD 17 sets on
# every new target. So build 38417167670 still got a CMake-added -std=c++17
# AFTER the -std=c++20 below. nvcc kept the last one ("incompatible
# redefinition for option 'std', the last value of this option was used"),
# compiled C++17, and failed on common_subroutine.h:112 ("a lambda is not
# allowed in an unevaluated expression").
#
# The extensions mode is left at the compiler's default, also for -std. The
# repo's cmake_minimum_required(3.22.1) turns policy CMP0128 on. Under it, an
# EXTENSIONS value that differs from the compiler default makes CMake add the
# default standard's flag even when no standard is set. This directory used to
# set CMAKE_CUDA_EXTENSIONS OFF (nvcc's default is ON), and build 38421483842
# still got -std=c++17 that way, with the same nvcc error. A local CMake probe
# shows the same rule for C++: EXTENSIONS OFF with no standard adds -std=c++14
# next to -std=c++20; EXTENSIONS unset adds nothing.
#
# The check after add_library() fails configure if a standard property is set,
# or an extensions property differs from the default, for example from a cache
# entry.
unset(CMAKE_CUDA_STANDARD)
unset(CMAKE_CUDA_STANDARD_REQUIRED)
unset(CMAKE_CXX_STANDARD)
unset(CMAKE_CXX_STANDARD_REQUIRED)
unset(CMAKE_CUDA_EXTENSIONS)
unset(CMAKE_CXX_EXTENSIONS)
add_library(tnd_flashmla_sm100_obj OBJECT
    ${_flashmla_root}/csrc/kernels/sm100/prefill/sparse/fwd/head64/instantiations/phase1_h64_k512.cu
    flashmla_sparse_prefill_sm100.cu)
foreach(_flashmla_lang CUDA CXX)
    get_target_property(_flashmla_std tnd_flashmla_sm100_obj ${_flashmla_lang}_STANDARD)
    if(_flashmla_std)
        message(FATAL_ERROR
            "FlashMLA SM100 TU: tnd_flashmla_sm100_obj has ${_flashmla_lang}_STANDARD=${_flashmla_std}. "
            "CMake would add its own -std flag next to -std=c++20, and nvcc keeps the last "
            "-std. FlashMLA needs C++20.")
    endif()
    get_target_property(_flashmla_ext tnd_flashmla_sm100_obj ${_flashmla_lang}_EXTENSIONS)
    set(_flashmla_ext_default "${CMAKE_${_flashmla_lang}_EXTENSIONS_DEFAULT}")
    if(NOT _flashmla_ext MATCHES "NOTFOUND$" AND
       ((_flashmla_ext AND NOT _flashmla_ext_default) OR (NOT _flashmla_ext AND _flashmla_ext_default)))
        message(FATAL_ERROR
            "FlashMLA SM100 TU: tnd_flashmla_sm100_obj has ${_flashmla_lang}_EXTENSIONS=${_flashmla_ext}, "
            "the compiler default is '${_flashmla_ext_default}'. Under CMP0128 CMake then adds the "
            "default -std flag next to -std=c++20, and nvcc keeps the last -std.")
    endif()
endforeach()
set_target_properties(tnd_flashmla_sm100_obj PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    # FlashMLA is C++20: templated lambdas and __VA_OPT__ in kerutils, and its
    # own setup.py and vLLM both compile it with -std=c++20. That flag is
    # passed to nvcc below. NO CXX_STANDARD here: both sources are .cu, and with
    # no CUDA_STANDARD set CMake derives the CUDA dialect from CXX_STANDARD.
    # CXX_STANDARD 20 therefore still demanded "CUDA20" from CMake 3.22 and
    # failed the generate step again (build 38415805697).
    # OFF so CMake adds no -gencode of its own on top of the set above.
    CUDA_ARCHITECTURES OFF)

# FlashMLA's CUTLASS FIRST, before anything else on the search path: this build
# also holds CUTLASS v3.5.1 and/or v4.5.0 checkouts, and `#include <cute/...>`
# must resolve in the tree FlashMLA was written against.
target_include_directories(tnd_flashmla_sm100_obj BEFORE PRIVATE
    ${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}/include
    ${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}/tools/util/include
    ${_flashmla_root}/csrc
    ${_flashmla_root}/csrc/kerutils/include)
# The repository root, for "csrc/attention/flashmla_sm100/flashmla_sparse_prefill.h".
target_include_directories(tnd_flashmla_sm100_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
target_compile_definitions(tnd_flashmla_sm100_obj PRIVATE
    TND_HAS_CUDA=1 TND_ENABLE_FLASHMLA_SM100=1)
# The nvcc options of FlashMLA's setup.py that change what compiles: the
# relaxed-constexpr / extended-lambda language extensions its CuTe code uses,
# fast math (the kernel authors' numerics), and the half/bf16 operators a
# Torch-flavoured flag set may have switched off.
target_compile_options(tnd_flashmla_sm100_obj PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-std=c++20>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF_OPERATORS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF_CONVERSIONS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_HALF2_OPERATORS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-U__CUDA_NO_BFLOAT16_CONVERSIONS__>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-deprecated-declarations>)
# NOT CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL: the pinned 4.x host adapter looks
# cuTensorMapEncodeTiled up through cudaGetDriverEntryPointByVersion on nvcc 13.
tnd_pin_cxx11_abi(tnd_flashmla_sm100_obj)

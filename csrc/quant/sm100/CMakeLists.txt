# Own directory scope for ONE translation unit, and the reason is nvcc's.
#
# THE STRIP THAT NEVER WORKED. The parent used to build this TU with an object
# library whose CUDA flags were a copy of CMAKE_CUDA_FLAGS with every `-gencode`
# regex-removed, plus its own arch appended, handed over via
# target_compile_options. That cannot remove anything: CMake always emits
# CMAKE_CUDA_FLAGS -- where Torch injects its gencode set -- BEFORE any
# target_compile_options, so the "stripped" copy was only ever an APPEND.
#
# For the Hopper TU that was survivable: `sm_90a` and `sm_90` are different GPU
# codes, so nvcc happily emits both. For THIS TU it is fatal, because the target
# is FAMILY-conditional:
#
#   nvcc fatal : The same GPU code (`sm_100f`) generated for non family-specific
#                and family-specific GPU arch
#
# i.e. Torch's `compute_100,code=sm_100` and our `compute_100f,code=sm_100f`
# collide by construction. Observed the moment Blackwell entered the arch scope
# (build 32260547321, both cu130 ABI variants).
#
# CMAKE_CUDA_FLAGS IS DIRECTORY-SCOPED, WHICH IS THE WHOLE MECHANISM. A
# subdirectory inherits it and may override it locally, and targets defined here
# use the local value. So this is the only way to give one TU a gencode set that
# genuinely REPLACES the inherited one rather than adding to it. Everything else
# in the build keeps Torch's flags untouched.
#
# The parent sets TND_CUTLASS_SM100_INCLUDE_ROOT, TORCH_INCLUDE_DIRS,
# Python3_INCLUDE_DIRS and TND_ENABLE_FP8 before add_subdirectory(); they are
# inherited here. Target names are global, so the parent still links
# `tnd_fp8_gemm_sm100_obj` by name.

# Replace, do not append. Drop every inherited -gencode / --generate-code, then
# state the single target this TU is allowed to have.
set(_sm100_flags "${CMAKE_CUDA_FLAGS}")
string(REGEX REPLACE "-+gencode[ \t=]+arch=compute_[0-9a-zA-Z]+,code=(\\[)?[^ \t]*" " "
       _sm100_flags "${_sm100_flags}")
string(REGEX REPLACE "-+generate-code[ \t=]+arch=compute_[0-9a-zA-Z]+,code=(\\[)?[^ \t]*" " "
       _sm100_flags "${_sm100_flags}")
string(REGEX REPLACE "  +" " " _sm100_flags "${_sm100_flags}")
string(STRIP "${_sm100_flags}" _sm100_flags)
# FAMILY-conditional, measured: an sm_100a cubin FAILS TO LAUNCH on sm_103 while
# sm_100f runs correctly on both sm_100 and sm_103 from one image.
string(APPEND _sm100_flags " -gencode arch=compute_100f,code=sm_100f")
set(CMAKE_CUDA_FLAGS "${_sm100_flags}")

# A leftover -gencode here would reintroduce the exact fatal above, so say so
# loudly at configure time rather than 90 seconds into nvcc.
if(CMAKE_CUDA_FLAGS MATCHES "code=sm_100[^f]" OR CMAKE_CUDA_FLAGS MATCHES "code=sm_100$")
    message(FATAL_ERROR
        "sm100 TU: a plain sm_100 gencode survived the strip. nvcc rejects "
        "sm_100 alongside sm_100f (same GPU code, family vs non-family). Flags: "
        "${CMAKE_CUDA_FLAGS}")
endif()
message(STATUS "sm100 TU CUDA flags: ${CMAKE_CUDA_FLAGS}")

add_library(tnd_fp8_gemm_sm100_obj OBJECT ../fp8_gemm_sm100.cu)
set_target_properties(tnd_fp8_gemm_sm100_obj PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    # OFF so CMake adds no -gencode of its own on top of the set above.
    CUDA_ARCHITECTURES OFF)

# The 4.x include root FIRST, before anything Torch adds: a v3.5.1 checkout also
# exists in this build and `#include "cutlass/cutlass.h"` must resolve in 4.x.
target_include_directories(tnd_fp8_gemm_sm100_obj BEFORE PRIVATE
    ${TND_CUTLASS_SM100_INCLUDE_ROOT}/include
    ${TND_CUTLASS_SM100_INCLUDE_ROOT}/tools/util/include)
target_include_directories(tnd_fp8_gemm_sm100_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
if(Torch_FOUND)
    target_include_directories(tnd_fp8_gemm_sm100_obj PRIVATE ${TORCH_INCLUDE_DIRS})
    if(Python3_INCLUDE_DIRS)
        target_include_directories(tnd_fp8_gemm_sm100_obj PRIVATE ${Python3_INCLUDE_DIRS})
    endif()
endif()
target_compile_definitions(tnd_fp8_gemm_sm100_obj PRIVATE
    TND_HAS_CUDA=1 TND_ENABLE_FP8_GEMM=1 TND_ENABLE_FP8_SM100=1)
if(TND_ENABLE_FP8)
    target_compile_definitions(tnd_fp8_gemm_sm100_obj PRIVATE TND_ENABLE_FP8=1)
endif()
# CUTLASS 4.x injects -Werror=missing-field-initializers and its epilogue
# Arguments carry stateless op_N members our aggregate initialisers omit --
# value-initialising them is the intended behaviour. Always 4.x here, so
# unconditional (unlike the sm_90a library's CUDA>=13-only demotion).
target_compile_options(tnd_fp8_gemm_sm100_obj PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-error=missing-field-initializers>)
# NOT _TND_CUTLASS_NEEDS_DIRECT_DRIVER_CALL: that works around a v3-only
# predicate bug in cuda_host_adapter.hpp, and 4.x fixed it.
tnd_pin_cxx11_abi(tnd_fp8_gemm_sm100_obj)

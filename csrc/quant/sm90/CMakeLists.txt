# Own directory scope for ONE translation unit: the Hopper FP8 GEMM
# (../fp8_gemm_sm90.cu), built for sm_90a only.
#
# WHY A DIRECTORY AND NOT AN OBJECT LIBRARY IN THE ROOT FILE. CMake emits
# CMAKE_CUDA_FLAGS -- where Torch injects its -gencode set -- BEFORE any
# target_compile_options. The root file used to hand this TU a "stripped" copy
# of those flags through target_compile_options, which can only APPEND: the TU
# was compiled for Torch's plain sm_90 as well as sm_90a, and nvcc emitted both.
# That was survivable (sm_90 and sm_90a are different GPU codes) but wasted a
# compile, and it was not what the code claimed.
#
# CMAKE_CUDA_FLAGS is directory-scoped. A subdirectory inherits it and may
# override it locally, and targets defined here use the local value. So this is
# the way to give one TU a gencode set that REPLACES the inherited one.
# csrc/quant/sm100/CMakeLists.txt does the same for the Blackwell TU, where an
# append was fatal (sm_100 next to sm_100f).
# placement, decision D2.
#
# The parent sets TND_CUTLASS_SM100_INCLUDE_ROOT (the CUTLASS 4.x tree both FP8
# TMA TUs compile against; the name predates the Hopper move), TORCH_INCLUDE_DIRS,
# Python3_INCLUDE_DIRS and TND_ENABLE_FP8 before add_subdirectory(); they are
# inherited here. Target names are global, so the parent links
# `tnd_fp8_gemm_sm90_obj` by name.

# Replace, do not append. Drop every inherited -gencode / --generate-code, then
# state the single target this TU is allowed to have.
set(_sm90_flags "${CMAKE_CUDA_FLAGS}")
string(REGEX REPLACE "-+gencode[ \t=]+arch=compute_[0-9a-zA-Z]+,code=(\\[)?[^ \t]*" " "
       _sm90_flags "${_sm90_flags}")
string(REGEX REPLACE "-+generate-code[ \t=]+arch=compute_[0-9a-zA-Z]+,code=(\\[)?[^ \t]*" " "
       _sm90_flags "${_sm90_flags}")
string(REGEX REPLACE "  +" " " _sm90_flags "${_sm90_flags}")
string(STRIP "${_sm90_flags}" _sm90_flags)
# ARCHITECTURE-conditional: WGMMA is emitted only for compute_90a/sm_90a, and
# that cubin does not run on Blackwell. The op wrapper checks major == 9.
string(APPEND _sm90_flags " -gencode arch=compute_90a,code=sm_90a")
set(CMAKE_CUDA_FLAGS "${_sm90_flags}")

# A plain sm_90 left here means the strip failed and the TU is compiled twice,
# once for a target with no WGMMA. Say so at configure time.
if(CMAKE_CUDA_FLAGS MATCHES "code=sm_90[^a]" OR CMAKE_CUDA_FLAGS MATCHES "code=sm_90$")
    message(FATAL_ERROR
        "sm90 TU: a plain sm_90 gencode survived the strip. This TU must be "
        "built for sm_90a only (WGMMA is architecture-conditional). Flags: "
        "${CMAKE_CUDA_FLAGS}")
endif()
message(STATUS "sm90 TU CUDA flags: ${CMAKE_CUDA_FLAGS}")

# Every sm_90a TU in this scope gets the same target setup. Two TUs live here:
# the Hopper FP8 GEMM (H1) and the grouped expert GEMM (G2a, ../moe/).
function(_tnd_sm90_tu target source)
    add_library(${target} OBJECT ${source})
    set_target_properties(${target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        # OFF so CMake adds no -gencode of its own on top of the set above.
        CUDA_ARCHITECTURES OFF)

    # The 4.x include root FIRST, before anything Torch adds: on a CUDA 12 build
    # the primary CUTLASS checkout is v3.5.1, and `#include "cutlass/cutlass.h"`
    # must resolve in 4.x for these TUs.
    target_include_directories(${target} BEFORE PRIVATE
        ${TND_CUTLASS_SM100_INCLUDE_ROOT}/include
        ${TND_CUTLASS_SM100_INCLUDE_ROOT}/tools/util/include)
    # The vendored TensorRT-LLM mixed-input collective. Its headers include each
    # other as "cutlass_extensions/...", so its root goes on the search path.
    # AFTER the CUTLASS 4.x root above, and PRIVATE: nothing outside the sm_90a
    # TUs may pick these up.
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../moe/trtllm)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
    if(Torch_FOUND)
        target_include_directories(${target} PRIVATE ${TORCH_INCLUDE_DIRS})
        if(Python3_INCLUDE_DIRS)
            target_include_directories(${target} PRIVATE ${Python3_INCLUDE_DIRS})
        endif()
    endif()
    target_compile_definitions(${target} PRIVATE
        TND_HAS_CUDA=1 TND_ENABLE_FP8_GEMM=1 TND_ENABLE_FP8_SM90=1)
    if(TND_ENABLE_FP8)
        target_compile_definitions(${target} PRIVATE TND_ENABLE_FP8=1)
    endif()
    # CUTLASS 4.x injects -Werror=missing-field-initializers and its epilogue
    # Arguments carry stateless op_N members our aggregate initialisers omit;
    # value-initialising them is the intended behaviour. Always 4.x here, so
    # unconditional, as in csrc/quant/sm100/.
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-error=missing-field-initializers>)
    # NOT _TND_CUTLASS_NEEDS_DIRECT_DRIVER_CALL: that works around a v3-only
    # predicate bug in cuda_host_adapter.hpp, and 4.x fixed it.
    tnd_pin_cxx11_abi(${target})
endfunction()

_tnd_sm90_tu(tnd_fp8_gemm_sm90_obj ../fp8_gemm_sm90.cu)
# The grouped expert GEMM (MXFP4 x bf16, gpt-oss experts). Same CUTLASS tree and
# gencode; the parent links it wherever it links the FP8 TU.
_tnd_sm90_tu(tnd_moe_gemm_sm90_obj ../moe/moe_gemm_sm90.cu)

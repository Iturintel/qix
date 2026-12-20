cmake_minimum_required(VERSION 3.22.1)
project(TensorNativeDriver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/TndPackagingContracts.cmake)

# =========================================================================
# Optional CUDA support
# =========================================================================
option(TND_FORCE_CUDA "Force CUDA build even without libcuda.so.1" OFF)
option(TND_REQUIRE_TORCH "Fail the build if PyTorch is missing while CUDA is enabled (prevents silently shipping a CUDA library without graph-decode support)" ON)
# Force a HOST-ONLY build even on a machine that HAS a CUDA toolkit (e.g. the
# CUDA-devel CI image). When ON, CUDA language/toolkit detection is skipped
# entirely, TND_HAS_CUDA stays OFF, and the torch-ABI probe is bypassed -- this
# is how the no-CUDA _paged_core scheduler wheel is built portably (links no
# libtorch/libc10, imports under any vLLM venv's torch). Default OFF.
option(TND_DISABLE_CUDA "Skip CUDA detection and build host-only (for the no-CUDA _paged_core wheel)" OFF)

# Capture caller intent before check_language/enable_language. CMake may
# initialize CMAKE_CUDA_ARCHITECTURES during CUDA compiler detection; only an
# existing cache value or the standard CUDAARCHS environment input is an
# explicit package architecture request.
tnd_capture_requested_cuda_architectures(TND_CUDA_ARCHS_REQUESTED)

# ASan instrumentation for diagnosing the v13/S1.1 destructor crash. Off by
# default because production builds should never link against libasan.
# Run with: cmake -DTND_ASAN=ON .. && make ...
#          LD_PRELOAD=$(gcc -print-file-name=libasan.so) python3 ...
option(TND_ASAN "Build with AddressSanitizer instrumentation" OFF)
if(TND_ASAN)
    message(STATUS "ASan: enabled — RelWithDebInfo + -fsanitize=address")
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address)
endif()

# TSan instrumentation for the acceptance/shutdown race arms (submit vs stop,
# concurrent stop, cancel vs retirement). Off by default.
# Run with: cmake -DTND_BUILD_TESTS=ON -DTND_TSAN=ON -DTND_DISABLE_CUDA=ON ..
#
# Use CLANG for this gate, not GCC. GCC 11's libtsan reports a spurious
# "double lock of a mutex" for ServeLoop's mu_ — it names the lock_guard in
# submit() while claiming the mutex is still held from start(), and every
# follow-on "data race" it prints lists BOTH accesses as holding that same
# mutex. A ~110-line standalone program containing no TND code reproduces the
# identical report under GCC 11 and is clean under Clang 14, so it is a
# toolchain defect, not a code defect. Clang 14 reports nothing across all 66
# concurrency arms. Also required on recent kernels: run the binary under
# `setarch $(uname -m) -R` (TSan aborts with "unexpected memory mapping"
# otherwise), and run ONE test per process — a whole-suite run makes TSan
# inherit stale shadow state from ServeLoop objects reused at identical stack
# addresses. Clang needs lld here, because xgrammar's archive is LTO:
#   cmake -DTND_BUILD_TESTS=ON -DTND_TSAN=ON -DTND_DISABLE_CUDA=ON \
#         -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
#         -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld \
#         -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld ..
# -DTND_DISABLE_CUDA=ON is REQUIRED, not optional: add_compile_options is
# global, so on a host with a CUDA toolkit these flags would also reach .cu
# targets and make the gate environment-dependent. Build only the GPU-free test
# target under TSan.
option(TND_TSAN "Build with ThreadSanitizer instrumentation" OFF)
if(TND_TSAN)
    if(TND_ASAN)
        message(FATAL_ERROR "TND_ASAN and TND_TSAN are mutually exclusive")
    endif()
    message(STATUS "TSan: enabled — RelWithDebInfo + -fsanitize=thread")
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=thread)
endif()

include(CheckLanguage)
if(NOT TND_DISABLE_CUDA)
    check_language(CUDA)
endif()
if(CMAKE_CUDA_COMPILER AND NOT TND_DISABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)

    # Preserve the caller's package profile exactly. Only choose a default when
    # none was requested, and capture the resolved value before later target
    # configuration can mutate CMAKE_CUDA_ARCHITECTURES.
    tnd_resolve_cuda_architectures(
        "${TND_CUDA_ARCHS_REQUESTED}"
        "${CUDAToolkit_VERSION}"
        TND_CUDA_ARCHS_RESOLVED
    )
    tnd_persist_resolved_cuda_architectures("${TND_CUDA_ARCHS_RESOLVED}")
    message(STATUS "Resolved CUDA architectures: ${TND_CUDA_ARCHS_RESOLVED}")

    find_library(CUDA_DRIVER_LIBRARY
        NAMES cuda libcuda.so.1
        HINTS ${CUDAToolkit_LIBRARY_DIR}
              ${CUDAToolkit_LIBRARY_DIR}/stubs
              /usr/local/cuda/lib64/stubs
    )

    if(CUDA_DRIVER_LIBRARY)
        set(TND_HAS_CUDA ON)
        message(STATUS "CUDA found: ${CUDAToolkit_VERSION} (driver: ${CUDA_DRIVER_LIBRARY})")
    elseif(TND_FORCE_CUDA)
        set(TND_HAS_CUDA ON)
        message(STATUS "CUDA found: ${CUDAToolkit_VERSION} (forced via TND_FORCE_CUDA)")
    else()
        set(TND_HAS_CUDA OFF)
        message(WARNING "CUDA toolkit detected but libcuda.so.1 missing; building host-only (use -DTND_FORCE_CUDA=ON to override)")
    endif()
else()
    if(TND_FORCE_CUDA)
        message(FATAL_ERROR "TND_FORCE_CUDA=ON but no CUDA compiler found")
    endif()
    set(TND_HAS_CUDA OFF)
    message(STATUS "CUDA not found - building host-only components")
endif()

# =========================================================================
# FP8 (E4M3) KV cache support — gated on CUDA >= 11.8
# =========================================================================
option(TND_ENABLE_FP8 "Build FP8 (E4M3) KV cache kernels (requires CUDA>=11.8)" ON)

if(TND_ENABLE_FP8 AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_FP8 OFF)
    message(STATUS "TND_ENABLE_FP8 disabled: CUDA not available")
endif()

if(TND_ENABLE_FP8 AND CUDAToolkit_VERSION VERSION_LESS "11.8")
    set(TND_ENABLE_FP8 OFF)
    message(STATUS "TND_ENABLE_FP8 disabled: CUDA ${CUDAToolkit_VERSION} < 11.8 (need fp8 headers)")
endif()

if(TND_ENABLE_FP8)
    message(STATUS "TND_ENABLE_FP8: ON (CUDA ${CUDAToolkit_VERSION})")
endif()

# FP8 W8A8 GEMM compute layer (weights+activations) is a SEPARATE opt-in from
# the FP8-KV kernels above: it is unvalidated blind-authored cuBLASLt/CUDA
# (needs SM89+ FP8 tensor cores at runtime; dequant fallback below) and must
# NOT compile into default builds until validated on L4/H100. Default OFF.
option(TND_ENABLE_FP8_GEMM "Build FP8 W8A8 GEMM compute layer (cuBLASLt; SM89+ at runtime, dequant fallback below). Opt-in; unvalidated until L4/H100 bring-up." OFF)
if(TND_ENABLE_FP8_GEMM AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_FP8_GEMM OFF)
    message(STATUS "TND_ENABLE_FP8_GEMM disabled: CUDA not available")
endif()
if(TND_ENABLE_FP8_GEMM AND CUDAToolkit_VERSION VERSION_LESS "11.8")
    set(TND_ENABLE_FP8_GEMM OFF)
    message(STATUS "TND_ENABLE_FP8_GEMM disabled: CUDA ${CUDAToolkit_VERSION} < 11.8 (need fp8 + cuBLASLt FP8)")
endif()
if(TND_ENABLE_FP8_GEMM AND NOT TARGET CUDA::cublasLt)
    find_library(CUBLASLT_LIBRARY cublasLt PATHS "${CUDAToolkit_LIBRARY_DIR}" NO_DEFAULT_PATH)
    if(NOT CUBLASLT_LIBRARY)
        set(TND_ENABLE_FP8_GEMM OFF)
        message(STATUS "TND_ENABLE_FP8_GEMM disabled: cuBLASLt not found in ${CUDAToolkit_LIBRARY_DIR}")
    endif()
endif()
if(TND_ENABLE_FP8_GEMM)
    message(STATUS "TND_ENABLE_FP8_GEMM: ON (CUDA ${CUDAToolkit_VERSION})")
endif()

# FP8 W8A8 GEMM on TMA tensor cores for Hopper (csrc/quant/fp8_gemm_sm90.cu,
# sm_90a) -- one source with the Blackwell TU through csrc/quant/fp8_gemm_tma.cuh.
#
# DEFAULT ON, and safe to be ON because BUILDING the kernel and PREFERRING it are
# two different decisions:
#
#   * Building is gated by tnd_fp8_sm90_buildable below: TND_ENABLE_FP8_GEMM=ON,
#     a CUTLASS 4.x tag for the TMA tree, nvcc >= 12.0, and 90/90a in the arch
#     scope. An sm_80-only build compiles nothing extra.
#   * PREFERRING it at runtime is gated on a numerics self-check against the
#     shipped cuBLASLt path -- `_ops.fp8_sm90_correct()` in both the vLLM and
#     sglang plugins. A kernel that disagrees is not selected.
#
# The kernel has never executed on an H100 or H200 (docs/quant/STATUS.md). The
# runtime gate is what makes building it by default safe.
option(TND_ENABLE_FP8_SM90 "Build the SM90 (sm_90a) FP8 W8A8 GEMM kernel (CUTLASS 4.x). Auto: compiles only when TND_ENABLE_FP8_GEMM=ON, CUDA>=12.0, and 90/90a is in the arch scope; runtime preference is separately gated on a numerics self-check." ON)
if(TND_ENABLE_FP8_SM90 AND NOT TND_ENABLE_FP8_GEMM)
    set(TND_ENABLE_FP8_SM90 OFF)
    message(STATUS "TND_ENABLE_FP8_SM90 disabled: requires TND_ENABLE_FP8_GEMM=ON")
endif()

# THE PRIMARY CUTLASS TAG. Every CUTLASS consumer except the two FP8 TMA TUs
# (csrc/cutlass_kernels/*, the SM89 FP8 and SM80 INT8 kernels) compiles against
# it.
#
# Tag is CUDA-version-dependent: the pinned v3.5.1 does NOT compile under CUDA
# 13's nvcc, which needs CUTLASS >= 4.5. Empty = auto-select by toolkit version;
# callers/CI can pin explicitly per abi_profile.
set(TND_CUTLASS_TAG "" CACHE STRING
    "CUTLASS git tag. Empty = auto: v4.5.0 for CUDA>=13 (v3.5.1 won't compile there), else v3.5.1.")
tnd_resolve_cutlass_tag("${TND_CUTLASS_TAG}" "${CUDAToolkit_VERSION}" TND_CUTLASS_TAG)
message(STATUS "CUTLASS tag: ${TND_CUTLASS_TAG}")

# CUTLASS v3.x's HOST ADAPTER DOES NOT COMPILE UNDER nvcc 13, AND THE REASON IS
# ONE PREDICATE. Every TU that includes a CUTLASS header pulls in
# cutlass/cuda_host_adapter.hpp, which chooses its driver-call wrapper with:
#
#   v3.5.1:1 02  #if (__CUDACC_VER_MAJOR__ >= 12 && __CUDACC_VER_MINOR__ >= 5)
#   v4.5.0:1 09  #if (__CUDACC_VER_MAJOR__ >  12)
#
# On CUDA 13.0 the v3.5.1 form reads `13 >= 12 && 0 >= 5` -> FALSE, so it takes
# the legacy branch and reinterpret_casts to the UNVERSIONED typedefs
# PFN_cuTensorMapEncodeTiled / PFN_cuTensorMapEncodeIm2col, which CUDA 13's
# <cudaTypedefs.h> no longer declares (it ships only `..._v12000`):
#
#   cuda_host_adapter.hpp(145): error: identifier
#       "PFN_cuTensorMapEncodeTiled" is undefined
#
# NVIDIA fixed the predicate in 4.x -- `> 12` is correct for every major above
# 12 -- which is exactly WHY tnd_resolve_cutlass_tag picks v4.5.0 for CUDA>=13,
# and why an explicit v3.5.1 pin there needs this workaround. No added #include
# can substitute: the identifier does not exist to be found.
#
# CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL selects a third branch that calls
# cuTensorMapEncodeTiled() straight through and needs no PFN typedef at all. Its
# only cost is a link-time libcuda dependency, which every consumer here already
# carries (tnd_paged_cuda links PRIVATE CUDA::cuda_driver).
#
# DECLARED ONCE HERE, applied at the one target that needs it (tnd_paged_cuda).
# The two FP8 TMA TUs (csrc/quant/sm90/, csrc/quant/sm100/) always compile
# against CUTLASS 4.x and never need it. NOT applied to _paged_cuda: its only
# CUTLASS use is the device-side ClusterTransactionBarrier via paged_attention_tma.cuh,
# which never reaches the host adapter, and it links CUDA::cudart_static WITHOUT
# CUDA::cuda_driver on purpose -- the torch-free .deb must run on a driver-only
# box. Enabling a direct driver call there would add a link dependency to buy
# nothing. Scoped to the v3-tag + CUDA>=13 combination so the cu128 build line --
# the variant with a measured history -- is byte-identical to before.
set(_TND_CUTLASS_NEEDS_DIRECT_DRIVER_CALL OFF)
if(DEFINED CUDAToolkit_VERSION
   AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0"
   AND TND_CUTLASS_TAG MATCHES "^v3")
    set(_TND_CUTLASS_NEEDS_DIRECT_DRIVER_CALL ON)
    message(STATUS "CUTLASS ${TND_CUTLASS_TAG} on CUDA ${CUDAToolkit_VERSION}: "
                   "enabling CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL for every "
                   "CUTLASS consumer (v3's __CUDACC_VER_MINOR__ >= 5 check "
                   "misfires above CUDA 12)")
endif()

# THE CUTLASS 4.x TAG FOR THE TWO FP8 TMA TUs (sm_90a and sm_100f).
#
# Independent of TND_CUTLASS_TAG on purpose: on a CUDA 12 build the primary tag
# is v3.5.1, and the shared FP8 header (csrc/quant/fp8_gemm_tma.cuh) is written
# against 4.x. When the primary tag is already this one (CUDA >= 13) the two
# resolve to the same checkout and nothing is downloaded twice. The name says
# SM100 because Blackwell used it first; since 2026-11-13 Hopper uses it too.
# Set HERE, before either guard reads it. #586 put a guard above the line that
# set its tag; CMake then compared the literal string "TND_CUTLASS_TAG", the
# guard never fired, and failed.
set(TND_CUTLASS_SM100_TAG "v4.5.0" CACHE STRING
    "CUTLASS git tag for the FP8 TMA TUs (sm_90a and sm_100f). Must be 4.x -- the shared header uses the 4.x epilogue node spelling and the Sm100 collective builders.")

set(_TND_FP8_SM90_REQUESTED "${TND_ENABLE_FP8_SM90}")
tnd_fp8_sm90_buildable(
    "${TND_ENABLE_FP8_SM90}"
    "${TND_CUTLASS_SM100_TAG}"
    "${CUDAToolkit_VERSION}"
    "${TND_CUDA_ARCHS_RESOLVED}"
    TND_ENABLE_FP8_SM90)
if(TND_ENABLE_FP8_SM90)
    message(STATUS "TND_ENABLE_FP8_SM90: ON (CUDA ${CUDAToolkit_VERSION}, CUTLASS ${TND_CUTLASS_SM100_TAG})")
elseif(_TND_FP8_SM90_REQUESTED)
    message(STATUS
        "TND_ENABLE_FP8_SM90 disabled: needs CUTLASS 4.x (have "
        "${TND_CUTLASS_SM100_TAG}), CUDA >= 12.0 (have ${CUDAToolkit_VERSION}), "
        "and 90/90a in the arch scope (have ${TND_CUDA_ARCHS_RESOLVED}). "
        "Hopper keeps the cuBLASLt FP8 path.")
endif()

# CUTLASS 4.x Blackwell (sm_100f) tcgen05 FP8 W8A8 GEMM
# (csrc/quant/fp8_gemm_sm100.cu).
#
# DEFAULT ON, for the same reason TND_ENABLE_FP8_SM90 is: building the kernel and
# preferring it at runtime are two decisions. The build fires only when the
# toolkit is >= 12.9 AND a Blackwell entry (100/100a/100f/103/103a/103f) is in
# the arch scope AND the CUTLASS tag is 4.x (tnd_fp8_sm100_buildable,
# cmake/TndPackagingContracts.cmake). Since 2026-11-28 the cu128-torch2.8 core
# build runs nvcc 12.9, so it compiles this unit too. Preferring it needs
# `_ops.fp8_sm100_correct()` to agree with cuBLASLt first; that check measures
# error, not time, so its speed against cuBLASLt 12.8.4.1 is UNMEASURED.
#
# `debian/rules` SHIPS THIS ON (TND_FP8_SM100 ?= ON, since 2026-08-19), and the
# condition that flag was waiting on is now met: on 2026-08-24 a B200 both
# compiled AND ran it -- fp8_sm100_available() and fp8_sm100_correct() both
# True, numerics self-check max rel dev 0.00039 vs cuBLASLt, and the sglang
# accel arm moved from -1.7% to +3.6% against stock once the symbol existed.
#
# RELEASE v4.5.11 PREDATES THE FLIP AND HAS NO `fp8_w8a8_linear_sm100`. Any arm
# built from it falls silently to the cuBLASLt fp32-staging rung, which is
# slower than plain bf16 on this arch -- so a Blackwell accel number measured
# against that artifact is measuring the kernel's ABSENCE. Check the symbol
# before believing a Blackwell result.
#
# THE TAG IS TND_CUTLASS_SM100_TAG (4.x), shared with the Hopper TU and declared
# above. On a CUDA 12.9 build the primary tag is v3.5.1, so the 4.x tree is a
# second checkout (`cutlass_sm100`, declared at the FetchContent site) seen only
# by the two FP8 TMA targets.
option(TND_ENABLE_FP8_SM100 "Build the CUTLASS 4.x SM100 (sm_100a) FP8 W8A8 GEMM kernel. Auto: compiles only when TND_ENABLE_FP8_GEMM=ON, CUDA>=12.8, and 100/100a is in the arch scope; runtime preference is separately gated on a numerics self-check." ON)
if(TND_ENABLE_FP8_SM100 AND NOT TND_ENABLE_FP8_GEMM)
    set(TND_ENABLE_FP8_SM100 OFF)
    message(STATUS "TND_ENABLE_FP8_SM100 disabled: requires TND_ENABLE_FP8_GEMM=ON")
endif()

set(_TND_FP8_SM100_REQUESTED "${TND_ENABLE_FP8_SM100}")
tnd_fp8_sm100_buildable(
    "${TND_ENABLE_FP8_SM100}"
    "${TND_CUTLASS_SM100_TAG}"
    "${CUDAToolkit_VERSION}"
    "${TND_CUDA_ARCHS_RESOLVED}"
    TND_ENABLE_FP8_SM100)
if(TND_ENABLE_FP8_SM100)
    message(STATUS "TND_ENABLE_FP8_SM100: ON (CUDA ${CUDAToolkit_VERSION}, CUTLASS ${TND_CUTLASS_SM100_TAG})")
elseif(_TND_FP8_SM100_REQUESTED)
    message(STATUS
        "TND_ENABLE_FP8_SM100 disabled: needs CUTLASS 4.x (have "
        "${TND_CUTLASS_SM100_TAG}), CUDA >= 12.9 (have ${CUDAToolkit_VERSION}), "
        "and Blackwell (100/103) in the arch scope (have ${TND_CUDA_ARCHS_RESOLVED}). "
        "Blackwell keeps the cuBLASLt FP8 path.")
endif()

# The 2-SM (paired-CTA) autotune arm INSIDE csrc/quant/fp8_gemm_sm100.cu.
#
# DEFAULT OFF, AND NOT FOR THE USUAL "NEVER COMPILED" REASON. The 1-SM
# configuration in that TU has a number from real hardware (2.03x vs cuBLASLt on
# a B300 SXM6, plus the B200 numerics self-check above). The 2-SM configuration
# has none, at any M, and the M threshold that would prefer it is a guess written
# into the TU next to a comment saying so. Turning this ON changes which kernel
# serves large-M FP8 GEMMs on Blackwell, so it waits for a B200/B300 sweep.
#
# ORTHOGONAL TO TND_ENABLE_FP8_SM100, which decides whether the TU is compiled at
# all. This flag only decides which configurations that one TU emits, so it is
# forced OFF when the TU is not being built -- a define nothing compiles is a
# lie in the cache.
option(TND_FP8_SM100_2SM "Compile the 2-SM paired-CTA configuration (<128,256,128> MMA tile, <2,1,1> cluster) into csrc/quant/fp8_gemm_sm100.cu beside the 1-SM one, and prefer it above a large-M threshold. UNMEASURED; default OFF." OFF)
if(TND_FP8_SM100_2SM AND NOT TND_ENABLE_FP8_SM100)
    set(TND_FP8_SM100_2SM OFF)
    message(STATUS "TND_FP8_SM100_2SM disabled: requires TND_ENABLE_FP8_SM100=ON")
endif()

# FlashMLA's SM100 sparse prefill (csrc/attention/flashmla_sm100/, vendored from
# vllm-project/FlashMLA, MIT). One op, tnd_paged::flashmla_sparse_prefill, which
# the DeepSeek-V4 prefill roads call by default (TND_V4_FLASHMLA_PREFILL=0 turns
# it off; python/tnd/kernels/v4_flashmla_prefill.py).
#
# DEFAULT ON, AND THE TOOLCHAIN DECIDES, like TND_ENABLE_FP8_SM100 above:
# measured +10 % c64 prompt tok/s on a B300 (6,095 -> 6,710, 2026-10-13).
# tnd_flashmla_sm100_buildable refuses unless the toolkit is >= 12.9 (the TU is
# compute_100f) and Blackwell is in the arch scope, and a torch-free build has
# no torch_bindings.cpp to register the op. So the nvcc 12.8 jobs and the
# torch-free wheel compile nothing extra; the cu128-torch2.8 core build (nvcc
# 12.9 since 2026-11-28) and the cu130 ABI variants (nvcc 13.0) carry the op.
# The runtime probe falls back to the Triton kernel wherever the loaded .so
# lacks it. On the cu128 variant the op is UNMEASURED on B200; its host path
# differs from the cu130 build's (cudaGetDriverEntryPoint under nvcc 12,
# kerutils/host/host.h:122-133). -DTND_FLASHMLA_SM100=OFF still turns it off.
option(TND_FLASHMLA_SM100 "Build FlashMLA's SM100 head-64 sparse prefill (vendored, MIT) and register tnd_paged::flashmla_sparse_prefill. Auto: compiles only with CUDA >= 12.9, Blackwell (100/103) in the arch scope, and a torch build. Default ON." ON)
include(${CMAKE_CURRENT_SOURCE_DIR}/csrc/attention/flashmla_sm100/flashmla_sm100_gate.cmake)
if(TND_TORCHFREE)
    set(TND_FLASHMLA_SM100 OFF)
endif()
set(_TND_FLASHMLA_SM100_REQUESTED "${TND_FLASHMLA_SM100}")
tnd_flashmla_sm100_buildable(
    "${TND_FLASHMLA_SM100}"
    "${CUDAToolkit_VERSION}"
    "${TND_CUDA_ARCHS_RESOLVED}"
    TND_FLASHMLA_SM100)
if(TND_FLASHMLA_SM100)
    message(STATUS "TND_FLASHMLA_SM100: ON (CUDA ${CUDAToolkit_VERSION})")
elseif(_TND_FLASHMLA_SM100_REQUESTED)
    message(STATUS
        "TND_FLASHMLA_SM100 disabled: needs CUDA >= 12.9 (have "
        "${CUDAToolkit_VERSION}) and 100/103 in the arch scope (have "
        "${TND_CUDA_ARCHS_RESOLVED}). DeepSeek-V4 prefill keeps the Triton "
        "sparse_attn_2src kernel.")
endif()

option(TND_ENABLE_INT8_GEMM "Build INT8 W8A8 GEMM compute layer (CUTLASS; SM80+ at runtime, dequant fallback below). Opt-in; default OFF." OFF)
if(TND_ENABLE_INT8_GEMM AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_INT8_GEMM OFF)
    message(STATUS "TND_ENABLE_INT8_GEMM disabled: CUDA not available")
endif()
if(TND_ENABLE_INT8_GEMM AND CUDAToolkit_VERSION VERSION_LESS "11.0")
    set(TND_ENABLE_INT8_GEMM OFF)
    message(STATUS "TND_ENABLE_INT8_GEMM disabled: CUDA ${CUDAToolkit_VERSION} < 11.0 (need sm80 + CUTLASS)")
endif()
if(TND_ENABLE_INT8_GEMM)
    message(STATUS "TND_ENABLE_INT8_GEMM: ON (CUDA ${CUDAToolkit_VERSION})")
endif()

option(TND_ENABLE_W4A16_GEMM "INT4 weight-only W4A16 GEMM" OFF)
if(TND_ENABLE_W4A16_GEMM AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_W4A16_GEMM OFF)
    message(STATUS "TND_ENABLE_W4A16_GEMM disabled: CUDA not available")
endif()

# EP Phase 0: the
# expert-parallel EpDispatcher, plan/dispatch/combine kernels, the NCCL
# all-to-all leg, and the torch.ops.tnd_ep.* surface — all under
# csrc/distributed/. Requires CUDA + Torch + NCCL (system libnccl-dev or the
# torch pip closure's nvidia/nccl). Default ON; with no NCCL the configure
# FAILS LOUDLY (no silent fallback) — pass -DTND_ENABLE_EP=OFF on NCCL-less
# dev boxes. Torch-free (TND_TORCHFREE) builds exclude tnd_ep entirely (a
# recorded Phase-0 non-goal; forced OFF further below once TND_TORCHFREE is
# defined).
option(TND_ENABLE_EP "Build the expert-parallel EpDispatcher + torch.ops.tnd_ep.* (NCCL all-to-all; needs CUDA + Torch + NCCL)" ON)
if(TND_ENABLE_EP AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_EP OFF)
    message(STATUS "TND_ENABLE_EP disabled: CUDA not available")
endif()

# TP Phase 0: the tensor-
# parallel TpGroup collective carrier (ncclAllReduce + ncclAllGather) and the
# torch.ops.tnd_tp.* surface — csrc/distributed/tp_*. Independent of
# TND_ENABLE_EP (either, both, or neither) over one shared NCCL discovery; same
# requirements (CUDA + Torch + NCCL) and the same loud-configure-failure
# discipline. Torch-free builds exclude it with EP.
# Default OFF, unlike TND_ENABLE_EP: the EP sources are GPU-compiled and
# hardware-proven, while csrc/distributed/tp_*.{h,cpp} have NEVER been compiled
# by any toolchain (Phase 0 was written without a GPU box — see the execution
# record in). Defaulting ON would
# make the packaged CUDA release build the first-ever compile of those TUs.
# Promotion condition, mirroring the Marlin build-flag discipline: flip to ON in
# the same change that records a green `-DTND_ENABLE_TP=ON` build plus the T1
# two-process collective round-trip on real hardware.
option(TND_ENABLE_TP "Build the tensor-parallel TpGroup + torch.ops.tnd_tp.* (NCCL all-reduce/all-gather; needs CUDA + Torch + NCCL). Default OFF until the first green GPU compile." OFF)
if(TND_ENABLE_TP AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_TP OFF)
    message(STATUS "TND_ENABLE_TP disabled: CUDA not available")
endif()

# Marlin-class W4A16 tensor-core GEMM (decode M-small; SM80+ mma.m16n8k16).
# Implies TND_ENABLE_W4A16_GEMM: the reference kernel is the bf16/pre-SM80
# fallback marlin_w4a16_linear routes to. Declared BEFORE the W4A16 ON-message
# so the force takes effect. See specs/DESIGN_MARLIN_W4A16.md.
option(TND_ENABLE_MARLIN_W4A16 "Marlin-class W4A16 tensor-core GEMM (decode, SM80+). Implies W4A16 (reference fallback). Opt-in; default OFF." OFF)
if(TND_ENABLE_MARLIN_W4A16 AND NOT TND_HAS_CUDA)
    set(TND_ENABLE_MARLIN_W4A16 OFF)
    message(STATUS "TND_ENABLE_MARLIN_W4A16 disabled: CUDA not available")
endif()
if(TND_ENABLE_MARLIN_W4A16 AND CUDAToolkit_VERSION VERSION_LESS "11.0")
    set(TND_ENABLE_MARLIN_W4A16 OFF)
    message(STATUS "TND_ENABLE_MARLIN_W4A16 disabled: CUDA ${CUDAToolkit_VERSION} < 11.0 (need SM80 mma.m16n8k16)")
endif()
if(TND_ENABLE_MARLIN_W4A16)
    set(TND_ENABLE_W4A16_GEMM ON)
    message(STATUS "TND_ENABLE_MARLIN_W4A16: ON (CUDA ${CUDAToolkit_VERSION}); forcing TND_ENABLE_W4A16_GEMM ON for fallback")
endif()

if(TND_ENABLE_W4A16_GEMM)
    message(STATUS "TND_ENABLE_W4A16_GEMM: ON (CUDA ${CUDAToolkit_VERSION})")
endif()

# =========================================================================
# TensorRT C++ integration (TndGpuAllocator) — spec §2.3 / T-TRT-KV-1A.
# Auto-detect: header presence under the venv's tensorrt pip wheel, the
# system libnvinfer-dev path, or the CUDA toolkit's nvinfer headers. Caller
# can override with TENSORRT_INCLUDE_DIR.
# =========================================================================
option(TND_HAS_TENSORRT "Build TndGpuAllocator (requires nvinfer headers)" ON)

if(TND_HAS_TENSORRT AND NOT TND_HAS_CUDA)
    set(TND_HAS_TENSORRT OFF)
    message(STATUS "TND_HAS_TENSORRT disabled: CUDA not available")
endif()

if(TND_HAS_TENSORRT)
    set(_tnd_trt_search_paths
        ${TENSORRT_INCLUDE_DIR}
        $ENV{TENSORRT_INCLUDE_DIR}
        /usr/include/x86_64-linux-gnu
        /usr/include
    )
    # Pip-wheel header layout (when the user has `pip install tensorrt`).
    if(Python_EXECUTABLE)
        execute_process(
            COMMAND ${Python_EXECUTABLE} -c
                "import os; import tensorrt; print(os.path.join(os.path.dirname(tensorrt.__file__), 'include'))"
            OUTPUT_VARIABLE _tnd_trt_pip_include
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _tnd_trt_pip_rc
        )
        if(_tnd_trt_pip_rc EQUAL 0 AND EXISTS "${_tnd_trt_pip_include}")
            list(PREPEND _tnd_trt_search_paths "${_tnd_trt_pip_include}")
        endif()
    endif()

    find_path(TND_TENSORRT_INCLUDE_DIR
        NAMES NvInferRuntime.h
        HINTS ${_tnd_trt_search_paths}
        NO_DEFAULT_PATH
    )
    if(NOT TND_TENSORRT_INCLUDE_DIR)
        find_path(TND_TENSORRT_INCLUDE_DIR NAMES NvInferRuntime.h)
    endif()

    if(TND_TENSORRT_INCLUDE_DIR)
        message(STATUS "TND_HAS_TENSORRT: ON (headers: ${TND_TENSORRT_INCLUDE_DIR})")
    else()
        set(TND_HAS_TENSORRT OFF)
        message(STATUS "TND_HAS_TENSORRT disabled: NvInferRuntime.h not found "
                       "(install libnvinfer-dev or set TENSORRT_INCLUDE_DIR)")
    endif()
endif()
# The open export leaves the TensorRT allocator out (oss/exclude.txt, "TensorRT allocator"). With CUDA and the
# TensorRT headers present, as in NVIDIA's PyTorch containers, the option would stay ON and add_library below would
# name a source that is not there, so configure would fail. The serving engine does not use the allocator.
if(TND_HAS_TENSORRT AND NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/alloc/tnd_trt_gpu_allocator.cpp)
    set(TND_HAS_TENSORRT OFF)
    message(STATUS "TND_HAS_TENSORRT disabled: csrc/alloc/tnd_trt_gpu_allocator.cpp is not in this tree")
endif()

# =========================================================================
# Custom TensorRT plugin pipeline (plugins/) — gated on the TRT detection
# above. Builds libtnd_trt_plugins.so + the _tnd_trt_plugins pybind module.
# Auto-OFF when TensorRT/CUDA are unavailable so a plain build still succeeds.
# =========================================================================
option(TND_BUILD_TRT_PLUGINS "Build the custom TensorRT plugin library (requires nvinfer + CUDA)" ON)

# When ON, install the tnd Python package + pybind extensions to the
# version-neutral /usr/lib/python3/dist-packages (Debian/Ubuntu multi-python).
# Set by debian/rules so ONE generic .deb serves every system python3 via PEP
# 3149 ABI tags. OFF (default) keeps the build interpreter's site dir for
# non-DEB installs. See the pybind install block below.
option(TND_DEB_PYTHON_LAYOUT "Install the tnd Python package to the version-neutral /usr/lib/python3/dist-packages (multi-ABI DEB)" OFF)
if(TND_BUILD_TRT_PLUGINS AND NOT TND_HAS_TENSORRT)
    set(TND_BUILD_TRT_PLUGINS OFF)
    message(STATUS "TND_BUILD_TRT_PLUGINS disabled: TensorRT not available")
endif()


# =========================================================================
# C++ ABI alignment (CRITICAL — must run BEFORE any add_library / FetchContent)
# =========================================================================
#
# Background: PyTorch's manylinux pip wheels are compiled with
# _GLIBCXX_USE_CXX11_ABI=0 (old "Ss" std::string). GCC's default since 5.1 is
# =1 (new "__cxx11" std::string). The two ABIs are NOT interchangeable —
# std::string layouts differ, and any cross-library call that passes a
# std::string by value will silently corrupt memory or segfault.
#
# When the build mixes:
#   • libtnd_paged_cuda.so   — links Torch  → forced to old ABI by TORCH_CXX_FLAGS
#   • libtnd_paged_core.so   — host-only    → built with GCC default (new ABI)
#   • _paged_core.so         — links core   → built with GCC default (new ABI)
#
# …the resulting bundle has libtnd_paged_cuda.so calling into
# libtnd_paged_core.so across the ABI boundary. Symptoms: at runtime, either
# the CUDA library refuses to load (undefined `Ss` references) or random
# crashes in any code path that crosses the boundary with std::string.
#
# Fix: detect PyTorch's ABI and force the WHOLE TND build (incl. fetched
# deps abseil/xxHash) to match it. We add this as a global compile definition
# before any target is created.
#
# If Torch is unavailable (host-only / macOS), keep GCC's default — there's
# no torch boundary to cross, so ABI alignment doesn't matter.
#
# Resolution order:
#   1. -DTND_FORCE_CXX11_ABI=0|1  → caller-provided override (used by CI; bullet-proof)
#   2. ${Python_EXECUTABLE}, then ${Python3_EXECUTABLE} → selected package Python
#   3. python3/python from PATH → only when no package interpreter was selected
#
# When TND_HAS_CUDA is ON and TND_REQUIRE_TORCH is ON (default), failure to
# determine the ABI is FATAL — we won't silently ship a mismatched build.
# NOTE: docstring MUST be a single string literal. CMake's set(... CACHE ...)
# silently misparses multi-string docstrings: the extra string ends up as the
# cached *value*, which then explodes when expanded via ${...}.
set(TND_FORCE_CXX11_ABI "" CACHE STRING
    "Override _GLIBCXX_USE_CXX11_ABI (0 or 1) for the whole TND build. Leave empty to auto-detect from PyTorch. CI passes this explicitly.")

# ---- ABI manifest identity (shipped to /usr/share/tnd/abi.json) ----
# Records what torch/CUDA ABI this build's libtnd_paged_cuda.so is locked to, so
# the postinst self-check can decide install/skip/fail against the box's torch
# instead of a blind mandatory dlopen. Defaults describe the canonical release
# profile; CI overrides per abi_profile (e.g. cu130-torch2.11).
set(TND_ABI_KEY "cu128-torch2.8" CACHE STRING "ABI profile key recorded in abi.json + Provides:")
set(TND_ABI_TORCH_VERSION "2.8.0" CACHE STRING "torch version this build's CUDA .so is ABI-matched to")
set(TND_ABI_CUDA "12.8" CACHE STRING "CUDA toolkit series recorded in abi.json (e.g. 12.8, 13.0)")

# TND_TORCHFREE: build the torch-INDEPENDENT generation bundle. Skips the
# torch-linked libtnd_paged_cuda.so (torch_bindings.cpp + cutlass) and
# find_package(Torch); the runtime uses the DLPack module tnd._paged_cuda
# (TND_TORCHFREE_OPS=1). abi.json records torch_version="none" → the postinst
# gate treats it as torch-agnostic (one .deb per CUDA major, ANY torch).
# Embedding/cutlass + fp8 GEMM are NOT in this bundle (they fall back to torch
# in Python). Phase 4 / 4e.
option(TND_TORCHFREE "Build the torch-free generation bundle (no libtnd_paged_cuda.so / no libtorch)" OFF)
if(TND_TORCHFREE)
    set(TND_ABI_TORCH_VERSION "none")
    message(STATUS "TND_TORCHFREE=ON — torch-free bundle: no libtnd_paged_cuda.so, abi.json torch_version=none")
endif()

# tnd_ep is torch-only in Phase 0 (no DLPack twin — recorded non-goal), so the
# torch-free bundle excludes csrc/distributed/ entirely.
if(TND_ENABLE_EP AND TND_TORCHFREE)
    set(TND_ENABLE_EP OFF)
    message(STATUS "TND_ENABLE_EP disabled: TND_TORCHFREE build (the torch-free bundle gets no tnd_ep)")
endif()
# tnd_tp is torch-only for the same reason (the TpGroup custom class IS the
# handle); the torch-free bundle gets no csrc/distributed/tp_* either.
if(TND_ENABLE_TP AND TND_TORCHFREE)
    set(TND_ENABLE_TP OFF)
    message(STATUS "TND_ENABLE_TP disabled: TND_TORCHFREE build (the torch-free bundle gets no tnd_tp)")
endif()

if(TND_HAS_CUDA)
    set(_tnd_abi "")

    # 1. Explicit caller override
    if(NOT TND_FORCE_CXX11_ABI STREQUAL "")
        set(_tnd_abi "${TND_FORCE_CXX11_ABI}")
        set(_tnd_abi_source "TND_FORCE_CXX11_ABI=${_tnd_abi} (caller override)")
    endif()

    # 2. Probe the selected package interpreter. PATH is a fallback only when
    # neither Python_EXECUTABLE nor Python3_EXECUTABLE was supplied.
    if(_tnd_abi STREQUAL "")
        tnd_select_abi_python(_tnd_abi_python _tnd_abi_python_source)
        if(_tnd_abi_python)
            tnd_probe_torch_cxx11_abi(
                "${_tnd_abi_python}"
                _tnd_abi_out
                _tnd_abi_rc
                _tnd_abi_err
            )
            if(_tnd_abi_rc EQUAL 0 AND NOT _tnd_abi_out STREQUAL "")
                set(_tnd_abi "${_tnd_abi_out}")
                set(_tnd_abi_source
                    "auto-detected from ${_tnd_abi_python} (${_tnd_abi_python_source}; Torch import)")
            else()
                message(STATUS
                    "ABI auto-detect via ${_tnd_abi_python} (${_tnd_abi_python_source}) "
                    "failed (rc=${_tnd_abi_rc}): ${_tnd_abi_err}")
            endif()
        endif()
    endif()

    # Validate: the value MUST be exactly "0" or "1". Anything else (e.g. a
    # stale cache pollution, a leaked docstring, an unexpected python output)
    # would expand into garbage `-D` flags on the gcc command line and break
    # every compilation step. Hard-fail with a clear message instead.
    if(NOT _tnd_abi STREQUAL "" AND NOT _tnd_abi STREQUAL "0" AND NOT _tnd_abi STREQUAL "1")
        message(FATAL_ERROR
            "Internal error: resolved ABI value is not 0 or 1 (got: '${_tnd_abi}', source: ${_tnd_abi_source}).\n"
            "Refusing to set -D_GLIBCXX_USE_CXX11_ABI=${_tnd_abi} — would corrupt the gcc command line.\n"
            "Likely cause: stale CMakeCache.txt with a polluted TND_FORCE_CXX11_ABI value. "
            "Delete the build/ directory and re-configure, OR pass -DTND_FORCE_CXX11_ABI=0|1 explicitly.")
    endif()

    # Apply or fail.
    if(NOT _tnd_abi STREQUAL "")
        message(STATUS "Forcing _GLIBCXX_USE_CXX11_ABI=${_tnd_abi} for all TND targets — ${_tnd_abi_source}")

        # Wipe any prior _GLIBCXX_USE_CXX11_ABI from the directory's
        # COMPILE_DEFINITIONS list (e.g. the explicit `add_compile_definitions(
        # _GLIBCXX_USE_CXX11_ABI=1)` near the top of this file). Without this
        # we end up with conflicting -D flags on the gcc command line and the
        # last one wins per-target — but pybind11_add_module's command-line
        # ordering can differ from add_library's, leading to inconsistent
        # ABIs across libtnd_paged_cuda.so and _paged_core.so.
        get_directory_property(_dir_defs COMPILE_DEFINITIONS)
        if(_dir_defs)
            list(FILTER _dir_defs EXCLUDE REGEX "^_GLIBCXX_USE_CXX11_ABI=")
            set_directory_properties(PROPERTIES COMPILE_DEFINITIONS "${_dir_defs}")
        endif()
        add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${_tnd_abi})

        # Save for later — target-level overrides happen after each
        # add_library / pybind11_add_module call, since target-level
        # COMPILE_DEFINITIONS are emitted last on the gcc command line and
        # GCC takes the last -D for any macro. This is belt-and-suspenders
        # in case a target inherits/sets the macro through some other path
        # (Torch's TORCH_CXX_FLAGS, pybind11 internals, etc.).
        set(TND_FORCED_CXX11_ABI ${_tnd_abi} CACHE INTERNAL
            "PyTorch ABI marker (0 or 1) applied to the whole TND build.")
    elseif(TND_REQUIRE_TORCH)
        message(FATAL_ERROR
            "Could not determine PyTorch's _GLIBCXX_USE_CXX11_ABI and TND_REQUIRE_TORCH=ON.\n"
            "Without this, libtnd_paged_cuda.so (linking Torch) and libtnd_paged_core.so (no Torch) "
            "may be built with mismatched std::string layouts → silent memory corruption at runtime.\n"
            "Resolutions (pick one):\n"
            "  • Pass -DTND_FORCE_CXX11_ABI=0  (or =1) on the cmake command line.\n"
            "    The CI workflow extracts this value from `python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))'`.\n"
            "  • Select the package interpreter with -DPython_EXECUTABLE=/path/to/python "
            "and ensure that interpreter has Torch installed.\n"
            "  • If you really want to build CUDA without Torch (no graph decode, no Python ops), "
            "pass -DTND_REQUIRE_TORCH=OFF.")
    else()
        message(WARNING
            "PyTorch _GLIBCXX_USE_CXX11_ABI not detected — falling back to compiler default. "
            "If a Torch-linking target is later added, the build may have an ABI mismatch.")
    endif()
endif()

# Helper to nail the ABI flag onto a specific target. Called after every
# add_library / pybind11_add_module to guarantee the macro reaches the
# compiler regardless of how the directory-level COMPILE_DEFINITIONS are
# serialized for that target's command line. No-op if no ABI was set.
function(tnd_pin_cxx11_abi target)
    if(DEFINED TND_FORCED_CXX11_ABI AND NOT TND_FORCED_CXX11_ABI STREQUAL "")
        # Wipe any inherited / pybind11-injected definition first, then add ours.
        get_target_property(_t_defs ${target} COMPILE_DEFINITIONS)
        if(_t_defs)
            list(FILTER _t_defs EXCLUDE REGEX "^_GLIBCXX_USE_CXX11_ABI=")
            set_target_properties(${target} PROPERTIES COMPILE_DEFINITIONS "${_t_defs}")
        endif()
        target_compile_definitions(${target} PRIVATE _GLIBCXX_USE_CXX11_ABI=${TND_FORCED_CXX11_ABI})
    endif()
endfunction()

# =========================================================================
# FetchContent dependencies
# =========================================================================
include(FetchContent)

# abseil-cpp
FetchContent_Declare(
    abseil-cpp
    GIT_REPOSITORY https://github.com/abseil/abseil-cpp.git
    GIT_TAG 4447c7562e3bc702ade25105912dce503f0c4010  # tag 20240722.0
)
set(ABSL_PROPAGATE_CXX_STD ON)
set(ABSL_BUILD_TESTING OFF)
set(BUILD_TESTING OFF)

# xxHash — use v0.8.3 which has updated cmake_minimum_required
FetchContent_Declare(
    xxHash
    GIT_REPOSITORY https://github.com/Cyan4973/xxHash.git
    GIT_TAG e626a72bc2321cd320e953a0ccf1584cad60f363  # tag v0.8.3
    SOURCE_SUBDIR cmake_unofficial
)
set(XXHASH_BUILD_XXHSUM OFF CACHE BOOL "" FORCE)

# tokenizers-cpp
# The patch script's hash is part of the command, so an edit to the script
# re-runs the patch step on a warm FetchContent tree (patch_tokenizers.py).
file(SHA256 ${CMAKE_SOURCE_DIR}/patch_tokenizers.py _tnd_patch_tokenizers_sha)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_SOURCE_DIR}/patch_tokenizers.py)
FetchContent_Declare(
    tokenizers-cpp
    GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
    GIT_TAG 5703f8da64201d03e4d8d950ebbc655b46f000aa  # tag v0.1.0
    PATCH_COMMAND python3 ${CMAKE_SOURCE_DIR}/patch_tokenizers.py rust/src/lib.rs
                  --with-decode-stream --sha=${_tnd_patch_tokenizers_sha}
)
set(TOKENIZERS_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)

# CUTLASS — NVIDIA's CUDA template library. Header-only; we just need
# the include path. Used for hand-tuned fused encoder kernels in the
# native TND path (csrc/cutlass_kernels/...).
#
# TND_CUTLASS_TAG is declared and resolved WITH THE FP8_SM90 GUARD, far above --
# that guard keys on the resolved tag, and when the resolution lived here it read
# an undefined variable and silently never fired. Consume it
# here; do not re-resolve it.
tnd_pinned_git_ref(NVIDIA/cutlass "${TND_CUTLASS_TAG}" _tnd_cutlass_ref _tnd_cutlass_shallow)
FetchContent_Declare(
    cutlass
    GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
    GIT_TAG ${_tnd_cutlass_ref}  # the commit of TND_CUTLASS_TAG (tnd_pinned_git_ref)
    GIT_SHALLOW ${_tnd_cutlass_shallow}
)
# Don't build CUTLASS's test/profiler/etc. — we only need its headers.
set(CUTLASS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(CUTLASS_ENABLE_TOOLS OFF CACHE BOOL "" FORCE)
set(CUTLASS_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CUTLASS_ENABLE_PROFILER OFF CACHE BOOL "" FORCE)

# A SECOND, 4.x CUTLASS CHECKOUT, FOR THE TWO FP8 TMA TRANSLATION UNITS.
#
# csrc/quant/fp8_gemm_sm90.cu and csrc/quant/fp8_gemm_sm100.cu share one kernel
# source, csrc/quant/fp8_gemm_tma.cuh, written against CUTLASS 4.x (the 4.x
# epilogue node spelling, and `cutlass::arch::Sm100`). The rest of the build
# compiles against the primary tag, which is v3.5.1 on CUDA 12.
#
# SCOPING IS THE ENTIRE MECHANISM. This checkout is populated but never added as
# a subdirectory, and its include root appears only in the two FP8 TMA targets
# (tnd_fp8_gemm_sm90_obj, tnd_fp8_gemm_sm100_obj), each placed BEFORE any other
# include directory. If a v3.5.1 root won the search in one of them, the shared
# header would fail on a template error deep in an epilogue.
#
# WHEN THE PRIMARY TAG IS ALREADY 4.x (CUDA >= 13) THERE IS NO SECOND DOWNLOAD.
# The tags match, so the include root points at the primary tree.
#
# ONLY A BUILD THAT CAN COMPILE ONE OF THOSE TUs FETCHES THE TREE. Both TUs are
# added under Torch_FOUND, and a torch-free build never looks for Torch. Without
# `NOT TND_TORCHFREE` a torch-free cu128 DEB with 90 in its arch list downloaded
# v4.5.0 for nothing, and a failed fetch stopped its configure on the FATAL_ERROR
# below. Same gate as cutlass_flashmla.
set(_TND_FP8_TMA_TREE OFF)
if((TND_ENABLE_FP8_SM90 OR TND_ENABLE_FP8_SM100)
   AND TND_HAS_CUDA AND NOT TND_TORCHFREE)
    set(_TND_FP8_TMA_TREE ON)
endif()
if(_TND_FP8_TMA_TREE)
    if(TND_CUTLASS_TAG STREQUAL TND_CUTLASS_SM100_TAG)
        message(STATUS "CUTLASS SM100: primary tag is already "
                       "${TND_CUTLASS_SM100_TAG}; reusing the one checkout")
    else()
        tnd_pinned_git_ref(NVIDIA/cutlass "${TND_CUTLASS_SM100_TAG}"
                           _tnd_cutlass_sm100_ref _tnd_cutlass_sm100_shallow)
        FetchContent_Declare(
            cutlass_sm100
            GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
            GIT_TAG ${_tnd_cutlass_sm100_ref}  # the commit of TND_CUTLASS_SM100_TAG
            GIT_SHALLOW ${_tnd_cutlass_sm100_shallow}
        )
        message(STATUS "CUTLASS SM100: second checkout at "
                       "${TND_CUTLASS_SM100_TAG} (primary is ${TND_CUTLASS_TAG})")
    endif()
endif()

# FLASHMLA'S OWN CUTLASS, FOR ONE MORE TRANSLATION UNIT.
#
# The vendored FlashMLA kernel (csrc/attention/flashmla_sm100/) was written and
# shipped against the CUTLASS commit its `csrc/cutlass` submodule pins, 147f5673
# (4.3.5-dev, 2026-01-13). It is 85 commits behind the v4.5.0 the FP8 SM100 TU
# uses, and nothing has compiled FlashMLA against v4.5.0, so it gets that exact
# commit. Same scoping rule as cutlass_sm100: populated, never added as a
# subdirectory, and on ONE target's include path (tnd_flashmla_sm100_obj).
#
# A tarball with a SHA-256 instead of a git clone: a commit pin cannot be
# shallow-cloned, and this is the pin and hash SGLang's sgl-kernel uses for the
# same submodule. Declared only when the gate above said ON.
set(TND_FLASHMLA_CUTLASS_URL
    "https://github.com/NVIDIA/cutlass/archive/147f5673d0c1c3dcf66f78d677fd647e4a020219.tar.gz"
    CACHE STRING "CUTLASS tarball for the FlashMLA SM100 TU (FlashMLA's submodule pin).")
set(TND_FLASHMLA_CUTLASS_SHA256
    "9f6c53320a85b4a570975e557918cde65168cd311f081920446c238437347dc6"
    CACHE STRING "SHA-256 of TND_FLASHMLA_CUTLASS_URL.")
if(TND_FLASHMLA_SM100 AND TND_HAS_CUDA AND NOT TND_TORCHFREE)
    FetchContent_Declare(
        cutlass_flashmla
        URL ${TND_FLASHMLA_CUTLASS_URL}
        URL_HASH SHA256=${TND_FLASHMLA_CUTLASS_SHA256}
    )
endif()

# FlashInfer headers + CCCL — torch-free paged-decode kernel.
# csrc/attention/flashinfer_decode.cu calls FlashInfer's C++/CUDA templates
# directly (no flashinfer-python, no libtorch), so decode attention no longer
# needs a torch-linked FlashInfer wrapper. Header-only, BUILD-TIME only.
#   - FlashInfer pinned to v0.6.13.
#   - CCCL pinned to FlashInfer 0.6.13's submodule commit; nvcc's own CCCL is too
#     old for cuda::fast_mod_div (fastdiv.cuh). CUTLASS is reused from above.
# SOURCE_SUBDIR points at a nonexistent dir so MakeAvailable only DOWNLOADS the
# headers and never configures FlashInfer/CCCL's own CMake projects.
option(TND_ENABLE_FLASHINFER "Build the torch-free FlashInfer paged-decode kernel into libtnd_paged_cuda" ON)
set(TND_FLASHINFER_TAG "v0.6.13" CACHE STRING "FlashInfer git tag (headers only).")
set(TND_CCCL_TAG "876867684f7fac130e0f5911236e0a92a970d4fd" CACHE STRING
    "CCCL commit — FlashInfer 0.6.13's cccl submodule (has cuda::fast_mod_div).")
if(TND_HAS_CUDA AND TND_ENABLE_FLASHINFER)
    tnd_pinned_git_ref(flashinfer-ai/flashinfer "${TND_FLASHINFER_TAG}"
                       _tnd_flashinfer_ref _tnd_flashinfer_shallow)
    FetchContent_Declare(flashinfer_hdrs
        GIT_REPOSITORY https://github.com/flashinfer-ai/flashinfer.git
        GIT_TAG ${_tnd_flashinfer_ref} GIT_SHALLOW ${_tnd_flashinfer_shallow}  # the commit of TND_FLASHINFER_TAG
        SOURCE_SUBDIR do-not-configure)
    FetchContent_Declare(cccl_hdrs
        GIT_REPOSITORY https://github.com/NVIDIA/cccl.git
        GIT_TAG ${TND_CCCL_TAG}  # already a commit: FlashInfer v0.6.13's cccl submodule
        SOURCE_SUBDIR do-not-configure)   # commit pin ⇒ no GIT_SHALLOW
    FetchContent_MakeAvailable(flashinfer_hdrs cccl_hdrs)
    message(STATUS "FlashInfer headers: ${flashinfer_hdrs_SOURCE_DIR} (tag ${TND_FLASHINFER_TAG})")
    message(STATUS "CCCL headers: ${cccl_hdrs_SOURCE_DIR} (commit ${TND_CCCL_TAG})")
endif()

# xgrammar
FetchContent_Declare(
    xgrammar
    GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
    # tag v0.2.9 (was v0.2.0 at 5433fdbe). v0.2.9 compiles a string with `maxLength` in 22 ms where
    # v0.2.0 took 10.5 s, and carries the v0.2.6 fixes for GHSA-m5hf-r6jr-m4q6, GHSA-ggf7-2pq3-j6pv
    # and GHSA-3gmq-qh92-5grm.
    GIT_TAG 8f9a1279fdbed47739bd75b4099d1d059a1ce3e0  # tag v0.2.9
)
# Hack: xgrammar's CMakeLists.txt searches for config.cmake in CMAKE_BINARY_DIR.
# We provide one to disable Python bindings and other unwanted features,
# bypassing its default config.cmake which forces them ON.
file(WRITE ${CMAKE_BINARY_DIR}/config.cmake
    "set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF)\n"
    "set(XGRAMMAR_BUILD_CXX_TESTS OFF)\n"
    "set(XGRAMMAR_ENABLE_CPPTRACE OFF)\n"
    "set(XGRAMMAR_ENABLE_COVERAGE OFF)\n"
    "set(XGRAMMAR_ENABLE_INTERNAL_CHECK OFF)\n"
)
set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "Build XGrammar Python bindings" FORCE)
set(XGRAMMAR_BUILD_CXX_TESTS OFF CACHE BOOL "Build XGrammar C++ tests" FORCE)

# --- C++-native OpenAI server deps (header-only → compiled under the torch-pinned
# ABI, no separate ABI'd library to mismatch). cpp-httplib (HTTP+SSE), nlohmann/json
# (OpenAI schema), minja (chat templates). See docs/design/cpp_openai_server.md §4.10.
FetchContent_Declare(httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG a7bc00e3307fecdb4d67545e93be7b88cfb1e186)  # tag v0.18.3
FetchContent_Declare(json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03)  # tag v3.11.3
# csrc/server/patch_minja.py adds dict() and str.split(sep, maxsplit), which DeepSeek-V4.1's chat
# template calls. Its hash is part of the command, so an edit to the script re-runs
# the patch step on a warm FetchContent tree.
file(SHA256 ${CMAKE_SOURCE_DIR}/csrc/server/patch_minja.py _tnd_patch_minja_sha)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             ${CMAKE_SOURCE_DIR}/csrc/server/patch_minja.py)
FetchContent_Declare(minja
    GIT_REPOSITORY https://github.com/google/minja.git
    # minja has no release tag; this is the commit `main` pointed to on 2026-11-28.
    GIT_TAG 021c2293c187789ef13d56c6cfd89c9b134fd80f  # branch main, 2026-11-28
    PATCH_COMMAND python3 ${CMAKE_SOURCE_DIR}/csrc/server/patch_minja.py include/minja/minja.hpp
                  --sha=${_tnd_patch_minja_sha})
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(HTTPLIB_REQUIRE_OPENSSL OFF CACHE BOOL "" FORCE)

# Work around older xxHash CMakeLists using cmake_minimum_required < 3.5
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "")

FetchContent_MakeAvailable(abseil-cpp xxHash tokenizers-cpp xgrammar json)
# cpp-httplib and minja are header-only; populate for the include path only.
FetchContent_GetProperties(httplib)
if(NOT httplib_POPULATED)
    FetchContent_Populate(httplib)
endif()
# tnd_httplib: the only way a target gets cpp-httplib (include it as
# csrc/server/tnd_httplib.h). Every file that includes httplib.h must see the
# same definitions: the header is all inline functions, and two builds of them
# in one binary leave the linker to keep either one.
#   CPPHTTPLIB_USE_POLL: without it v0.18.3 waits on sockets with select(),
#     which refuses every descriptor numbered 1,024 or above (httplib.h
#     wait_until_socket_is_ready, select_read, select_write). At c512 the
#     router holds 1,024 sockets; on 4x B300 6-13 of 512 streams got 502 "no
# copy accepted the request".
#   CPPHTTPLIB_LISTEN_BACKLOG=4096: httplib's default backlog is 5. 32+ streams
#     opening in the same instant overflowed it and the kernel dropped
#     connections before any response (client ReadError at t ~ 1 s, 0 tokens,
#     2 of 192 at c32 on 2026-09-14).
# tests/test_httplib_poll_guard.py fails if a target takes httplib's directory
# any other way.
# The poll() define is the whole fix only with the raised descriptor limit:
# tnd-node-router, tnd-serve and the C++ HTTP server raise RLIMIT_NOFILE at
# start (csrc/distributed/fd_limit.h, csrc/distributed/node_router_fds.h), so
# descriptors past 1,024 are normal at 512 sessions. No target can see httplib's
# headers except through tnd_httplib, so every httplib user gets the define and
# no global add_compile_definitions(CPPHTTPLIB_USE_POLL) is needed.
add_library(tnd_httplib INTERFACE)
target_include_directories(tnd_httplib INTERFACE ${httplib_SOURCE_DIR})
target_compile_definitions(tnd_httplib INTERFACE
    CPPHTTPLIB_USE_POLL
    CPPHTTPLIB_LISTEN_BACKLOG=4096)
FetchContent_GetProperties(minja)
if(NOT minja_POPULATED)
    FetchContent_Populate(minja)
endif()

# CUTLASS is header-only: populate but don't build.
FetchContent_GetProperties(cutlass)
if(NOT cutlass_POPULATED)
    FetchContent_Populate(cutlass)
endif()

# The FP8 TMA kernels' CUTLASS 4.x include root. ONE VARIABLE, set exactly
# here, so no target has to re-derive "which checkout do I mean" -- that
# re-derivation is how a v3.5.1 header would end up in a 4.x TU's include path.
set(TND_CUTLASS_SM100_INCLUDE_ROOT "")
if(_TND_FP8_TMA_TREE)
    if(TND_CUTLASS_TAG STREQUAL TND_CUTLASS_SM100_TAG)
        set(TND_CUTLASS_SM100_INCLUDE_ROOT "${cutlass_SOURCE_DIR}")
    else()
        FetchContent_GetProperties(cutlass_sm100)
        if(NOT cutlass_sm100_POPULATED)
            FetchContent_Populate(cutlass_sm100)
        endif()
        set(TND_CUTLASS_SM100_INCLUDE_ROOT "${cutlass_sm100_SOURCE_DIR}")
    endif()
    # A populate that silently produced nothing must not read as a build with
    # no FP8 TMA kernel; a silent guard has bitten this project twice.
    if(NOT EXISTS "${TND_CUTLASS_SM100_INCLUDE_ROOT}/include/cutlass/cutlass.h")
        message(FATAL_ERROR
            "TND_ENABLE_FP8_SM90 or TND_ENABLE_FP8_SM100 is ON but no CUTLASS "
            "headers at ${TND_CUTLASS_SM100_INCLUDE_ROOT}. The "
            "${TND_CUTLASS_SM100_TAG} checkout did not populate.")
    endif()
    message(STATUS "CUTLASS SM100 include root: ${TND_CUTLASS_SM100_INCLUDE_ROOT}")
endif()

# FlashMLA's CUTLASS include root, set exactly here for the same reason as the
# SM100 one above. csrc/attention/flashmla_sm100/CMakeLists.txt reads it.
set(TND_FLASHMLA_CUTLASS_INCLUDE_ROOT "")
if(TND_FLASHMLA_SM100 AND TND_HAS_CUDA AND NOT TND_TORCHFREE)
    FetchContent_GetProperties(cutlass_flashmla)
    if(NOT cutlass_flashmla_POPULATED)
        FetchContent_Populate(cutlass_flashmla)
    endif()
    set(TND_FLASHMLA_CUTLASS_INCLUDE_ROOT "${cutlass_flashmla_SOURCE_DIR}")
    if(NOT EXISTS "${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}/include/cute/tensor.hpp")
        message(FATAL_ERROR
            "TND_FLASHMLA_SM100=ON but no CUTLASS/CuTe headers at "
            "${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}. The ${TND_FLASHMLA_CUTLASS_URL} "
            "download did not populate.")
    endif()
    message(STATUS "CUTLASS for FlashMLA: ${TND_FLASHMLA_CUTLASS_INCLUDE_ROOT}")
endif()

# =========================================================================
# Core library: tnd_paged_core (C++ only, no CUDA)
# =========================================================================
set(TND_PAGED_CORE_SOURCES
    csrc/core/prefix_hash_map.cpp
    csrc/core/block_manager.cpp
    csrc/core/spec_proposer.cpp
    csrc/core/scheduler_core.cpp
    csrc/core/batch_assembler.cpp
    # CUDA-graph planner
    # §10): host-only; CUDA events through the driver API resolved with dlopen.
    csrc/core/graph_planner.cpp
    csrc/core/tnd_c_api.cpp
    csrc/tokenize/tokenizer.cpp
    csrc/sampling/grammar_state.cpp
    # EP Phase 1 convoy coordinator
    # T2): torch-free/CUDA-free C++17 + POSIX sockets, so it lives in the
    # host-only core lib (the TND_ENABLE_EP-guarded Phase 0 dispatcher files in
    # the same dir are torch/NCCL-only and stay out — this TU is NOT guarded).
    csrc/distributed/convoy_coordinator.cpp
    # The convoy's lockstep route price (wire v7,
    #): host-only too.
    csrc/distributed/lockstep_route.cpp
    # TP Phase 0 rank-0 control plane
    # T4): same story as the convoy above — torch-free/CUDA-free host TCP, so
    # it is NOT guarded by TND_ENABLE_TP (that macro covers the torch/NCCL
    # collective carrier) and must exist in CUDA-less builds.
    csrc/distributed/tp_batch_channel.cpp
    # The CHANNEL_SECURITY call site of the rank sockets
    #): the
    # provider lookup and the calls the plugin header defines; no mechanism.
    # Here, not in libtnd_paged_cuda, so tp_nccl.cpp and ep_nccl.cpp reach the
    # one plugin registry this library holds.
    csrc/distributed/channel_hook.cpp
    # The NCCL id rendezvous of tp_nccl.cpp and ep_nccl.cpp (sockets and an
    # opaque blob, no NCCL): here so a host test runs its accept and connect sites.
    csrc/distributed/rank_id_rendezvous.cpp
    # Distributed foundations
    # foundations.md, Part A): immutable rank mesh parser + the vendor-free
    # registration-pool LOGIC TU (injectable RegistrationSeam; no CUDA, no
    # ibverbs, no pybind). Both are torch-free/CUDA-free C++17, so they live in
    # the host-only core lib alongside the convoy/TP control planes above.
    csrc/distributed/rank_mesh.cpp
    csrc/distributed/registration_pool_logic.cpp
)

add_library(tnd_paged_core SHARED ${TND_PAGED_CORE_SOURCES})
target_include_directories(tnd_paged_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(tnd_paged_core
    PUBLIC absl::flat_hash_map absl::flat_hash_set xgrammar
    PRIVATE xxhash pthread tokenizers_cpp nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS}
)
tnd_pin_cxx11_abi(tnd_paged_core)

# The plugin host
# config, loading hygiene, dlopen, the provider table. Compiled into
# libtnd_paged_core (and, in later PRs, tnd-serve and tnd-node-router), so the
# default path gains no library and no DT_NEEDED. With no config it opens no file.
add_library(tnd_plugin_host OBJECT
    csrc/plugin_host/builtins.cpp
    csrc/plugin_host/config.cpp
    csrc/plugin_host/events.cpp
    csrc/plugin_host/hygiene.cpp
    csrc/plugin_host/loader.cpp)
set_target_properties(tnd_plugin_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tnd_plugin_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tnd_plugin_host PRIVATE nlohmann_json::nlohmann_json)
tnd_pin_cxx11_abi(tnd_plugin_host)
target_sources(tnd_paged_core PRIVATE $<TARGET_OBJECTS:tnd_plugin_host>)
# channel_hook.cpp is the one core source that reads a plugin ABI header.
set_property(SOURCE csrc/distributed/channel_hook.cpp APPEND PROPERTY
    INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Copy the freshly built lib into the build-tree tnd/ package dir on every
# relink of THIS target. _paged_core's POST_BUILD (below) only fires when
# _paged_core itself relinks — which happens when tnd_paged_core changes
# (it's linked in), but NOT when only tnd_paged_cuda changes, since
# _paged_core never links tnd_paged_cuda. Attaching the copy directly to
# tnd_paged_core (and, symmetrically, to tnd_paged_cuda below) guarantees
# build/tnd/ always has the latest .so regardless of which target changed.
add_custom_command(TARGET tnd_paged_core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tnd
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:tnd_paged_core>
        ${CMAKE_CURRENT_BINARY_DIR}/tnd/
)

# =========================================================================
# CUDA library: tnd_paged_cuda (optional) — the TORCH-LINKED lib (torch.ops +
# CUDAGraphBuffers class + cutlass). Skipped entirely under TND_TORCHFREE (the
# torch-free bundle uses tnd._paged_cuda instead). Also skips find_package(Torch).
# =========================================================================
if(TND_HAS_CUDA AND NOT TND_TORCHFREE)
    set(TND_PAGED_CUDA_SOURCES
        csrc/cache_kernels.cu
        csrc/core/cuda_graph_buffers.cu
        csrc/attention/paged_attention_v1.cu
        csrc/attention/paged_attention_v2.cu
        csrc/attention/paged_attention_tma.cu
        csrc/attention/fused_cache_decode.cu
        csrc/attention/cascade_attention.cu
        csrc/sampling/fused_penalties.cu
        csrc/sampling/batched_sampling.cu
        csrc/sampling/apply_grammar_penalty.cu
        csrc/sampling/fused_sample.cu
        csrc/sampling/spec_verify.cu
        csrc/norm/rmsnorm.cu
        csrc/cutlass_kernels/fused_linear_gelu.cu
        csrc/cutlass_kernels/fused_linear_bias.cu
        csrc/cutlass_kernels/fused_linear_bias_residual.cu
        csrc/cutlass_kernels/fused_linear_bias_residual_no_z.cu
        csrc/models/v4_mhc_step.cu
        csrc/models/v4_prompt_topk.cu
        csrc/models/v4_decode_topk.cu
        csrc/models/v4_heads_rope.cu
        csrc/models/v4_index_query.cu
    )

    # Torch-free FlashInfer paged-decode kernel. This TU links NO
    # libtorch; it is compiled into libtnd_paged_cuda (still torch-linked via
    # torch_bindings.cpp until Phase 4 removes those shims). Validated standalone:
    #
    # The FlashInfer/CCCL includes are scoped to THIS SOURCE FILE ONLY (not the
    # whole target) — FlashInfer needs a newer CCCL (cuda::fast_mod_div) than
    # torch_bindings.cpp / the other kernels expect from torch's bundled CCCL, so
    # a target-wide include would break them. CCCL is listed first so its
    # <cuda/cmath> wins over the toolkit's for this TU.
    if(TND_ENABLE_FLASHINFER)
        list(APPEND TND_PAGED_CUDA_SOURCES csrc/attention/flashinfer_decode.cu)
        set_source_files_properties(csrc/attention/flashinfer_decode.cu PROPERTIES
            INCLUDE_DIRECTORIES
            "${cccl_hdrs_SOURCE_DIR}/libcudacxx/include;${cccl_hdrs_SOURCE_DIR}/cub;${cccl_hdrs_SOURCE_DIR}/thrust;${flashinfer_hdrs_SOURCE_DIR}/include;${cutlass_SOURCE_DIR}/include")
    endif()

    # FP8 W8A8 weight/activation GEMM layer (opt-in, needs SM89+ FP8 tensor
    # cores at runtime; built under -DTND_ENABLE_FP8_GEMM=ON). Owned CUDA quant
    # kernels + a cuBLASLt FP8 matmul. See specs/DESIGN_FP8_W8A8_WEIGHTS.md.
    if(TND_ENABLE_FP8_GEMM)
        list(APPEND TND_PAGED_CUDA_SOURCES
            csrc/quant/fp8_quant_kernels.cu
            csrc/quant/fp8_gemm.cu
            csrc/quant/fp8_gemm_cutlass.cu
        )
        # The two FP8 TMA kernels. Each guard already answered the arch-scope,
        # toolkit and CUTLASS-tag questions (tnd_fp8_sm90_buildable,
        # tnd_fp8_sm100_buildable), so the option alone decides here.
        if(TND_ENABLE_FP8_SM90)
            set(_TND_BUILD_FP8_GEMM_SM90 ON)
        endif()
        if(TND_ENABLE_FP8_SM100)
            set(_TND_BUILD_FP8_GEMM_SM100 ON)
        endif()
    endif()

    if(TND_ENABLE_INT8_GEMM)
        list(APPEND TND_PAGED_CUDA_SOURCES
            csrc/quant/int8_quant_kernels.cu
            csrc/quant/int8_gemm_cutlass.cu
        )
    endif()

    if(TND_ENABLE_W4A16_GEMM)
        list(APPEND TND_PAGED_CUDA_SOURCES
            csrc/quant/w4a16_gemm.cu
        )
    endif()

    if(TND_ENABLE_MARLIN_W4A16)
        list(APPEND TND_PAGED_CUDA_SOURCES
            csrc/quant/marlin_w4a16.cu
        )
    endif()

    # CUDA 12.9+ removed nvToolsExt (replaced by nvtx3); create shim for PyTorch
    if(NOT TARGET CUDA::nvToolsExt)
        add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
    endif()

    # PyTorch's CMake config auto-injects `-gencode arch=compute_XX` flags
    # into CMAKE_CUDA_FLAGS based on TORCH_CUDA_ARCH_LIST. If unset, it
    # tries to enumerate every arch it knows about — including sm_50, which
    # CUDA 13.x no longer accepts → `nvcc fatal: Unsupported gpu architecture`.
    # Derive the list from the captured resolved package contract so later
    # target-local changes cannot silently alter Torch's architecture set.
    # Unsupported CMake meta/suffix forms fail closed rather than being
    # transformed into a different target set.
    tnd_cuda_architectures_to_torch(
        "${TND_CUDA_ARCHS_RESOLVED}"
        TORCH_CUDA_ARCH_LIST
    )
    message(STATUS "Setting TORCH_CUDA_ARCH_LIST='${TORCH_CUDA_ARCH_LIST}' before find_package(Torch)")

    # torch_bindings.cpp registers `torch.ops.tnd_paged.*` AND the
    # `torch.classes.tnd_paged.CUDAGraphBuffers` custom class. Without it,
    # libtnd_paged_cuda.so loads fine but graph-decode + paged_attention_v1
    # are inaccessible from Python — leading to silent eager fallback at
    # runtime. Hard-fail by default so CI/release builds can't ship that.
    # Drop QUIET so any Torch detection failure surfaces in the configure log.
    find_package(Torch CONFIG)
    message(STATUS "===> find_package(Torch) result: Torch_FOUND=${Torch_FOUND}")
    message(STATUS "===> TORCH_LIBRARIES=${TORCH_LIBRARIES}")
    message(STATUS "===> TORCH_INCLUDE_DIRS=${TORCH_INCLUDE_DIRS}")
    if(Torch_FOUND)
        list(APPEND TND_PAGED_CUDA_SOURCES csrc/torch_bindings.cpp)
        message(STATUS "===> torch_bindings.cpp APPENDED to libtnd_paged_cuda sources (graph-decode + ops enabled)")
    else()
        if(TND_REQUIRE_TORCH)
            message(FATAL_ERROR
                "PyTorch not found and TND_REQUIRE_TORCH=ON. "
                "Either install Torch and pass -DCMAKE_PREFIX_PATH=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)'), "
                "or pass -DTND_REQUIRE_TORCH=OFF to build a CUDA library without graph-decode + Python op support.")
        else()
            message(WARNING
                "===> torch_bindings.cpp SKIPPED — PyTorch not found and TND_REQUIRE_TORCH=OFF. "
                "The resulting libtnd_paged_cuda.so will NOT expose torch.ops.tnd_paged.* "
                "or torch.classes.tnd_paged.CUDAGraphBuffers, and the Python runner will "
                "silently fall back to eager decode (no CUDA graphs).")
        endif()
    endif()

    # Distributed sources (csrc/distributed/): EP Phase 0 (the EpDispatcher
    # custom class, plan/dispatch/combine kernels, the NCCL a2a leg,
    # TORCH_LIBRARY(tnd_ep)) and TP Phase 0 (the TpGroup carrier, the NCCL
    # all-reduce/all-gather legs, TORCH_LIBRARY(tnd_tp)). Both are torch-only
    # (custom-class holder + op registration) and both need NCCL, so Torch and
    # NCCL are discovered once for whichever is ON — configure aborts loudly
    # rather than silently shipping a lib without the ops it was asked for.
    set(_tnd_nccl_users "")
    if(TND_ENABLE_EP)
        list(APPEND _tnd_nccl_users "TND_ENABLE_EP")
    endif()
    if(TND_ENABLE_TP)
        list(APPEND _tnd_nccl_users "TND_ENABLE_TP")
    endif()
    if(_tnd_nccl_users)
        string(REPLACE ";" "/" _tnd_nccl_users_str "${_tnd_nccl_users}")
        if(NOT Torch_FOUND)
            message(FATAL_ERROR
                "${_tnd_nccl_users_str}=ON requires PyTorch (the EpDispatcher/TpGroup custom "
                "classes + torch.ops.tnd_ep.*/tnd_tp.* registration) but find_package(Torch) failed. "
                "Install Torch and pass -DCMAKE_PREFIX_PATH=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)'), "
                "or pass -DTND_ENABLE_EP=OFF -DTND_ENABLE_TP=OFF.")
        endif()
        # NCCL discovery (plan OQ-1 primary route: raw nccl.h). The torch pip
        # closure ships NCCL under <site-packages>/nvidia/nccl/{include,lib};
        # derive that hint from Torch_DIR (<pkg>/share/cmake/Torch -> <pkg>).
        # A system libnccl-dev is found via the default search paths.
        get_filename_component(_tnd_torch_pkg "${Torch_DIR}/../../.." ABSOLUTE)
        find_path(NCCL_INCLUDE_DIR nccl.h
            HINTS $ENV{NCCL_INCLUDE_DIR} $ENV{NCCL_HOME}/include
                  "${_tnd_torch_pkg}/../nvidia/nccl/include")
        find_library(NCCL_LIBRARY
            NAMES nccl libnccl.so.2
            HINTS $ENV{NCCL_LIBRARY_DIR} $ENV{NCCL_HOME}/lib $ENV{NCCL_HOME}/lib64
                  "${_tnd_torch_pkg}/../nvidia/nccl/lib")
        if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
            message(FATAL_ERROR
                "${_tnd_nccl_users_str}=ON but NCCL was not found (nccl.h: '${NCCL_INCLUDE_DIR}', "
                "libnccl: '${NCCL_LIBRARY}'). Install libnccl-dev, use a torch wheel that "
                "bundles nvidia/nccl, set NCCL_INCLUDE_DIR/NCCL_LIBRARY_DIR (or NCCL_HOME), "
                "or pass -DTND_ENABLE_EP=OFF -DTND_ENABLE_TP=OFF.")
        endif()
        get_filename_component(NCCL_LIBRARY_DIR "${NCCL_LIBRARY}" DIRECTORY)
        message(STATUS "${_tnd_nccl_users_str}: NCCL include dir: ${NCCL_INCLUDE_DIR}")
        message(STATUS "${_tnd_nccl_users_str}: NCCL library: ${NCCL_LIBRARY}")
    endif()
    if(TND_ENABLE_EP)
        list(APPEND TND_PAGED_CUDA_SOURCES
            csrc/distributed/ep_dispatcher.cpp
            csrc/distributed/route_plan.cu
            csrc/distributed/ep_kernels.cu
            csrc/distributed/ep_nccl.cpp
            csrc/distributed/ep_torch_bindings.cpp
        )
    endif()
    if(TND_ENABLE_TP)
        list(APPEND TND_PAGED_CUDA_SOURCES
            csrc/distributed/tp_nccl.cpp
            csrc/distributed/tp_one_shot.cu
            csrc/distributed/tp_torch_bindings.cpp
        )
    endif()

    # The two FP8 TMA GEMMs (sm_90a and sm_100f) each live in their OWN DIRECTORY
    # SCOPE, and that is not tidiness -- it is the only way to give one TU a
    # gencode set that REPLACES the inherited one. CMake emits CMAKE_CUDA_FLAGS
    # (where Torch injects its -gencode set) before any target_compile_options,
    # so "strip a copy and re-add" through target_compile_options can only
    # APPEND. The Hopper TU used that pattern until 2026-11-13 and was compiled
    # for Torch's plain sm_90 next to sm_90a. For the FAMILY-conditional
    # Blackwell target an append is fatal:
    #
    #   nvcc fatal : The same GPU code (`sm_100f`) generated for non
    #                family-specific and family-specific GPU arch
    #
    # because Torch's compute_100/sm_100 collides with compute_100f/sm_100f
    # (build 32260547321). CMAKE_CUDA_FLAGS is directory-scoped, so
    # csrc/quant/sm90/ and csrc/quant/sm100/ override it locally; nothing else
    # in this build is affected.
    if((_TND_BUILD_FP8_GEMM_SM90 OR _TND_BUILD_FP8_GEMM_SM100) AND Torch_FOUND)
        # Resolved here so the subdirectories inherit it (see their headers).
        find_package(Python3 COMPONENTS Development.Module QUIET)
        if(NOT Python3_INCLUDE_DIRS)
            message(WARNING "FP8 TMA GEMM: no Python3 headers found; the CUTLASS "
                            "FP8 TUs will fail to compile (torch headers require "
                            "Python.h).")
        endif()
    endif()
    if(_TND_BUILD_FP8_GEMM_SM90 AND Torch_FOUND)
        add_subdirectory(csrc/quant/sm90)
    endif()

    if(_TND_BUILD_FP8_GEMM_SM100 AND Torch_FOUND)
        add_subdirectory(csrc/quant/sm100)
        # The 2-SM arm reaches the SM100 OBJECT LIBRARY ONLY. It names a
        # configuration that exists inside fp8_gemm_sm100.cu and nowhere else, so
        # unlike TND_ENABLE_FP8_SM100=1 (which gates an op registration in
        # torch_bindings.cpp and therefore belongs on tnd_paged_cuda) it must not
        # be propagated to the shared library. Set here rather than in
        # csrc/quant/sm100/CMakeLists.txt so both halves of the flag -- the
        # option and its single consumer -- stay readable in one file.
        if(TND_FP8_SM100_2SM)
            target_compile_definitions(tnd_fp8_gemm_sm100_obj PRIVATE TND_FP8_SM100_2SM)
            message(STATUS "TND_FP8_SM100_2SM: ON (fp8_gemm_sm100.cu emits the "
                           "<128,256,128>/<2,1,1> paired-CTA configuration beside "
                           "the 1-SM one; the M threshold selecting it is UNMEASURED)")
        endif()
    endif()

    # FlashMLA's SM100 sparse prefill: its own directory scope for the same
    # gencode reason as csrc/quant/sm100 (compute_100f must REPLACE Torch's
    # compute_100). Its launcher has no Torch header, so it needs no Python.h;
    # the op itself is registered in torch_bindings.cpp, hence Torch_FOUND.
    if(TND_FLASHMLA_SM100 AND Torch_FOUND)
        add_subdirectory(csrc/attention/flashmla_sm100)
    endif()

    # Final dump: what's actually going to be compiled into libtnd_paged_cuda.so
    message(STATUS "===> tnd_paged_cuda final source list:")
    foreach(_src ${TND_PAGED_CUDA_SOURCES})
        message(STATUS "       ${_src}")
    endforeach()

    add_library(tnd_paged_cuda SHARED ${TND_PAGED_CUDA_SOURCES})
    target_include_directories(tnd_paged_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
    )
    # CUTLASS — header-only, used by csrc/cutlass_kernels/*.cu
    target_include_directories(tnd_paged_cuda PRIVATE
        ${cutlass_SOURCE_DIR}/include
        ${cutlass_SOURCE_DIR}/tools/util/include
    )
    # CUTLASS 4.5 (the CUDA>=13 tag selected above) globally injects
    # -Werror=missing-field-initializers, and it widened the Sm90 epilogue
    # visitor Arguments structs with extra op_N members. Our EVT aggregate
    # initialisers in csrc/quant/{fp8,int8}_gemm_cutlass.cu were written against
    # 3.5.1's narrower layout, so every quant TU became a hard error under
    # nvcc 13. Those op_N members are STATELESS visitor-compute
    # nodes -- omitting them value-initialises them, which is exactly the
    # intended behaviour, so the diagnostic is noise here rather than a real
    # defect. Demote it to a warning.
    #
    # Scoped two ways on purpose: only for CUDA>=13 (so the cu128/CUTLASS-3.5.1
    # build line stays byte-identical), and only -Wno-ERROR (the warning still
    # prints, so a genuinely missing field is still visible in the log). A
    # target_compile_options lands after CMAKE_CUDA_FLAGS on the command line,
    # which is where CUTLASS's subproject leaks its -Werror, so this wins.
    if(DEFINED CUDAToolkit_VERSION AND CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
        target_compile_options(tnd_paged_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-error=missing-field-initializers>
            $<$<COMPILE_LANGUAGE:CXX>:-Wno-error=missing-field-initializers>
        )
        message(STATUS "CUTLASS 4.x: demoting missing-field-initializers to a warning for tnd_paged_cuda")
    endif()
    # See _TND_CUTLASS_NEEDS_DIRECT_DRIVER_CALL where it is set. This target is
    # the one that actually proved the need: csrc/cutlass_kernels/
    # fused_linear_bias_residual{,_no_z}.cu and csrc/quant/fp8_gemm_cutlass.cu all
    # failed on the same two undefined PFN typedefs once the v3.5.1 pin reached a
    # CUDA-13 build, even though the sm_90a TU beside them had
    # already been fixed. Every CUTLASS consumer needs it, not just the new one.
    if(_TND_CUTLASS_NEEDS_DIRECT_DRIVER_CALL)
        target_compile_definitions(tnd_paged_cuda PRIVATE
            CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL=1)
    endif()
    # FlashInfer decode TU compile define (its includes are set per-source above).
    if(TND_ENABLE_FLASHINFER)
        target_compile_definitions(tnd_paged_cuda PRIVATE TND_ENABLE_FLASHINFER=1)
    endif()
    target_link_libraries(tnd_paged_cuda
        PUBLIC tnd_paged_core CUDA::cudart
        PRIVATE CUDA::cuda_driver
    )
    # Shared cudart, said out loud. The core library is built by nvcc 12.9 and
    # runs on torch cu128's libcudart.so.12 (12.8). CMake's default for nvcc is
    # a static cudart, which would weld a 12.9 runtime into this .so beside
    # torch's 12.8 one. The build-linux link check reads this target's
    # link.txt and fails on cudart_static (Q3).
    set_target_properties(tnd_paged_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    if(Torch_FOUND)
        target_link_libraries(tnd_paged_cuda PRIVATE ${TORCH_LIBRARIES})
        target_include_directories(tnd_paged_cuda PRIVATE ${TORCH_INCLUDE_DIRS})

        # torch_bindings.cpp registers torch.ops.tnd_paged.* and the
        # torch.classes.tnd_paged.CUDAGraphBuffers custom class via global
        # static initializers (TORCH_LIBRARY / class_<…>). Nothing inside
        # libtnd_paged_cuda.so itself references these symbols — they're
        # only consumed at runtime by Python via torch's dispatcher. This
        # makes them prime targets for ld's --gc-sections (which strips
        # objects whose symbols nothing references). Force the linker to
        # keep the whole archive's contents and bind globals at load time.
        target_link_options(tnd_paged_cuda PRIVATE
            "LINKER:--no-gc-sections"
            "LINKER:--no-as-needed"
        )
    endif()
    if(_TND_BUILD_FP8_GEMM_SM90 AND Torch_FOUND)
        target_link_libraries(tnd_paged_cuda PRIVATE tnd_fp8_gemm_sm90_obj tnd_moe_gemm_sm90_obj)
        # torch_bindings.cpp gates the fp8_w8a8_linear_sm90 op registration on
        # this define so the op only exists when the kernel is actually built.
        # The grouped expert GEMM (moe_grouped_gemm_w4a16_sm90, plan G2a) is built
        # in the same sm_90a scope and shares the gate.
        target_compile_definitions(tnd_paged_cuda PRIVATE TND_ENABLE_FP8_SM90=1)
    endif()
    if(_TND_BUILD_FP8_GEMM_SM100 AND Torch_FOUND)
        target_link_libraries(tnd_paged_cuda PRIVATE tnd_fp8_gemm_sm100_obj)
        # Same contract as the SM90 line: the op exists only when its kernel was
        # built, so `hasattr(torch.ops.tnd_paged, "fp8_w8a8_linear_sm100")` is a
        # truthful availability probe on the plugin side. NOTE this adds only the
        # define to tnd_paged_cuda -- the 4.x include root is NOT propagated,
        # because the object library carries its own headers and tnd_paged_cuda's
        # own CUTLASS TUs must keep seeing the v3.5.1 tree.
        target_compile_definitions(tnd_paged_cuda PRIVATE TND_ENABLE_FP8_SM100=1)
    endif()
    if(TND_FLASHMLA_SM100 AND Torch_FOUND)
        target_link_libraries(tnd_paged_cuda PRIVATE tnd_flashmla_sm100_obj)
        # The op exists only when the kernel was built, so
        # `hasattr(torch.ops.tnd_paged, "flashmla_sparse_prefill")` is a truthful
        # probe (python/tnd/kernels/v4_flashmla_prefill.py). Only the define
        # reaches tnd_paged_cuda; FlashMLA's CUTLASS root stays on the object
        # library alone.
        target_compile_definitions(tnd_paged_cuda PRIVATE TND_ENABLE_FLASHMLA_SM100=1)
    endif()
    target_compile_definitions(tnd_paged_cuda PUBLIC TND_HAS_CUDA=1)
    if(TND_ENABLE_FP8)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_FP8=1)
    endif()
    if(TND_ENABLE_FP8_GEMM)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_FP8_GEMM=1)
        # cuBLASLt: the FP8 W8A8 matmul (csrc/quant/fp8_gemm.cu). Only the GEMM
        # layer needs it; the FP8-KV kernels do not.
        target_link_libraries(tnd_paged_cuda PRIVATE CUDA::cublasLt)
    endif()
    if(TND_ENABLE_INT8_GEMM)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_INT8_GEMM=1)
    endif()
    if(TND_ENABLE_W4A16_GEMM)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_W4A16_GEMM=1)
    endif()
    if(TND_ENABLE_MARLIN_W4A16)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_MARLIN_W4A16=1)
    endif()
    if(TND_ENABLE_EP)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_EP=1)
    endif()
    if(TND_ENABLE_TP)
        target_compile_definitions(tnd_paged_cuda PUBLIC TND_ENABLE_TP=1)
    endif()
    if(_tnd_nccl_users)
        target_include_directories(tnd_paged_cuda PRIVATE ${NCCL_INCLUDE_DIR})
        # NCCL is linked into the torch-bindings target ONLY (tnd_paged_core,
        # _paged_core, and the torch-free _paged_cuda stay NCCL-free).
        target_link_libraries(tnd_paged_cuda PRIVATE ${NCCL_LIBRARY})
        # A pip-closure libnccl lives outside ld.so's default paths; bake its
        # dir into the rpath so dlopen of libtnd_paged_cuda.so resolves
        # libnccl.so.2 without relying on torch's lazy NCCL loading order.
        set_property(TARGET tnd_paged_cuda APPEND PROPERTY
            BUILD_RPATH "${NCCL_LIBRARY_DIR}")
        set_property(TARGET tnd_paged_cuda APPEND PROPERTY
            INSTALL_RPATH "${NCCL_LIBRARY_DIR}")
    endif()
    # Default visibility so tests can link to explicitly-instantiated kernel symbols.
    # Torch registrations stay callable from Python regardless of visibility.
    set_target_properties(tnd_paged_cuda PROPERTIES
        CXX_VISIBILITY_PRESET default
        CUDA_VISIBILITY_PRESET default
        VISIBILITY_INLINES_HIDDEN OFF)
    message(STATUS "CUDA paged attention kernels: enabled")
    # Pin the cxx11 ABI to the detected/forced torch ABI (TND_FORCED_CXX11_ABI),
    # exactly like every other target (tnd_paged_core, _paged_core, the tests).
    # Without this, tnd_paged_cuda keeps the directory-level _GLIBCXX_USE_CXX11_ABI=1
    # (line 8) / a TORCH_CXX_FLAGS-injected =1, so libtnd_paged_cuda.so exports
    # std::__cxx11 (new-ABI) symbols while a pre-cxx11 pip torch wheel exports the
    # old ABI → dlopen fails "undefined symbol: c10::Error::Error(...std::__cxx11::string)"
    # and TND silently drops to slow eager-mode decode.
    tnd_pin_cxx11_abi(tnd_paged_cuda)

    # Same rationale as tnd_paged_core's copy step above: nothing links
    # tnd_paged_cuda (tnd_server links tnd_paged_core, not tnd_paged_cuda;
    # _paged_core doesn't link it either), so neither _paged_core's nor
    # _tnd_server's POST_BUILD ever fires from a tnd_paged_cuda-only
    # rebuild. Without this, build/tnd/libtnd_paged_cuda.so goes stale
    # against the freshly relinked build/libtnd_paged_cuda.so, and Python
    # (which resolves the lib relative to the tnd/ package dir — see
    # python/tnd/sampler.py) loads the old schema.
    add_custom_command(TARGET tnd_paged_cuda POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tnd
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:tnd_paged_cuda>
            ${CMAKE_CURRENT_BINARY_DIR}/tnd/
    )
endif()
# =========================================================================
# Python bindings (pybind11)
# =========================================================================
set(PYBIND11_FINDPYTHON ON)
# Development.Module (not Development): nothing here EMBEDS python — all targets
# are pybind extension modules. Plain `Development` implies Development.Embed,
# which requires libpythonX.Y.so and FAILS on manylinux build pythons (they ship
# static-only), silently skipping every pybind target. Module-only is the
# correct requirement and works everywhere. ( wheel build)
find_package(Python COMPONENTS Interpreter Development.Module)
if(Python_FOUND)
    execute_process(
        COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE pybind11_RESULT
    )
    if(pybind11_RESULT EQUAL 0)
        find_package(pybind11 CONFIG HINTS ${pybind11_DIR})
    endif()
endif()

if(pybind11_FOUND)
    pybind11_add_module(_paged_core csrc/core/engine_core.cpp)
    target_link_libraries(_paged_core PRIVATE tnd_paged_core)
    target_include_directories(_paged_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    # ABI pinning AFTER pybind11_add_module so it overrides anything pybind11
    # may have added to the target's COMPILE_DEFINITIONS.
    tnd_pin_cxx11_abi(_paged_core)

    # =====================================================================
    # tnd._paged_cuda — TORCH-FREE CUDA ops over DLPack (Phase 4 / 4a)
    # =====================================================================
    # A second pybind module that compiles the raw-pointer launcher subset
    # DIRECTLY (with -DTND_TORCHFREE_KERNELS so paged_attention_v1.cu takes its
    # c10-free error-check fallback) and exposes each op via DLPack capsules.
    # Links NO libtorch and NO tnd_paged_core — the actual "any torch" artifact.
    # NOT ABI-pinned (tnd_pin_cxx11_abi) on purpose: it never crosses the torch
    # ABI boundary. Symbols are hidden (pybind default) so its launcher symbols
    # don't collide with the default-visibility copies in libtnd_paged_cuda.so
    # when both are loaded (e.g. the parity test).
    if(TND_HAS_CUDA)
        set(TND_TORCHFREE_CUDA_SOURCES
            csrc/_paged_cuda.cpp
            csrc/core/cuda_graph_buffers.cu
            csrc/cache_kernels.cu
            csrc/attention/paged_attention_v1.cu
            csrc/attention/paged_attention_v2.cu
            csrc/attention/paged_attention_tma.cu
            csrc/attention/cascade_attention.cu
            csrc/sampling/fused_penalties.cu
            csrc/sampling/batched_sampling.cu
            csrc/sampling/apply_grammar_penalty.cu
            csrc/sampling/fused_sample.cu
            csrc/sampling/spec_verify.cu
            csrc/norm/rmsnorm.cu
        )
        pybind11_add_module(_paged_cuda ${TND_TORCHFREE_CUDA_SOURCES})
        target_include_directories(_paged_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        # CUTLASS — header-only, used by paged_attention_tma.cuh (ClusterTransactionBarrier)
        target_include_directories(_paged_cuda PRIVATE
            ${cutlass_SOURCE_DIR}/include
            ${cutlass_SOURCE_DIR}/tools/util/include
        )
        target_compile_definitions(_paged_cuda PRIVATE
            TND_TORCHFREE_KERNELS=1 TND_HAS_CUDA=1)
        if(TND_ENABLE_FP8)
            target_compile_definitions(_paged_cuda PRIVATE TND_ENABLE_FP8=1)
        endif()
        # STATIC cudart (nvcc's own default): the module then needs only the NVIDIA
        # driver at runtime — no libcudart.so / CUDA toolkit on the box. This is what
        # lets the torch-free .deb run on a bare driver-only machine (torch wheels
        # bundle their cudart under site-packages/nvidia/, which is NOT on ld.so's
        # path, so a shared-cudart link would dlopen-fail there).
        target_link_libraries(_paged_cuda PRIVATE CUDA::cudart_static)
        set_target_properties(_paged_cuda PROPERTIES
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
        # Copy into the build-tree tnd/ package so `from tnd import _paged_cuda` resolves.
        add_custom_command(TARGET _paged_cuda POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tnd
            COMMAND ${CMAKE_COMMAND} -E copy
                $<TARGET_FILE:_paged_cuda>
                ${CMAKE_CURRENT_BINARY_DIR}/tnd/
        )
        message(STATUS "tnd._paged_cuda (torch-free DLPack ops): enabled")
    endif()

    # Optional source paths. The open-source export (oss/exclude.txt)
    # leaves out python/tnd_autowire.{py,pth} and integrations/. Each copy and
    # install step below runs only when its source is in the tree; a missing
    # one is named in a STATUS line. With every path present the commands are
    # the same as before the guards.
    set(_tnd_autowire_present FALSE)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd_autowire.py
       AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd_autowire.pth)
        set(_tnd_autowire_present TRUE)
    else()
        message(STATUS "Skipped: python/tnd_autowire.{py,pth} not in this tree (no copy, no install)")
    endif()
    set(_tnd_transformers_tnd_dir
        ${CMAKE_CURRENT_SOURCE_DIR}/integrations/transformers-tnd/src/transformers_tnd)
    set(_tnd_transformers_tnd_present FALSE)
    if(IS_DIRECTORY ${_tnd_transformers_tnd_dir})
        set(_tnd_transformers_tnd_present TRUE)
    else()
        message(STATUS "Skipped: integrations/transformers-tnd not in this tree (no copy, no install)")
    endif()

    set(_tnd_paged_core_extra_copies)
    if(_tnd_autowire_present)
        # Auto-integration bootstrap: a TOP-LEVEL site module (NOT under tnd/,
        # so a .pth-driven startup import never drags in numpy/the tnd engine).
        list(APPEND _tnd_paged_core_extra_copies
            COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd_autowire.py
                ${CMAKE_CURRENT_BINARY_DIR}/
            COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd_autowire.pth
                ${CMAKE_CURRENT_BINARY_DIR}/)
    endif()
    if(_tnd_transformers_tnd_present)
        # transformers-tnd: the decoder hook tnd_autowire imports on
        # `import transformers`. Absent -> wiring [ MISSING ], HF runs stock
        # (silent, debug-level). Pure-Python decoder path (no compiled ext);
        # the bert_ffn/_C*.so encoder extension is a separate, optional concern.
        list(APPEND _tnd_paged_core_extra_copies
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                ${_tnd_transformers_tnd_dir}
                ${CMAKE_CURRENT_BINARY_DIR}/transformers_tnd)
    endif()

    # Copy Python package to build dir
    add_custom_command(TARGET _paged_core POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd
            ${CMAKE_CURRENT_BINARY_DIR}/tnd
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:_paged_core>
            ${CMAKE_CURRENT_BINARY_DIR}/tnd/
        ${_tnd_paged_core_extra_copies}
    )

    # Get Python's site-packages path to install the tnd module via DEB.
    # Use the absolute path verbatim — CMake's install(DESTINATION) treats
    # absolute paths as final (ignoring CMAKE_INSTALL_PREFIX), and CPack DEB
    # places them at that absolute location in the package. Stripping the
    # leading / makes the path relative, which CPack then concatenates with
    # CMAKE_INSTALL_PREFIX=/usr → /usr/usr/lib/python3.X/dist-packages/tnd,
    # which is not on any python's sys.path. (Observed in CI 2026-05-20.)
    #
    # TND_DEB_PYTHON_LAYOUT (OFF by default) switches the install destination to
    # the VERSION-NEUTRAL /usr/lib/python3/dist-packages. That directory is on
    # the sys.path of EVERY Debian/Ubuntu system python3 (the Debian site.py
    # patch), and PEP 3149 makes each interpreter auto-import only the pybind
    # extension whose `.cpython-3XY` ABI tag matches it. This is what lets ONE
    # generic .deb carry both the 3.10 and 3.12 pybind .so's and Just Work on
    # whichever python the box has — no per-python package, no .pth, no
    # postinst copy/symlink. debian/rules sets this ON and merges both ABIs
    # into the single package tree (see override_dh_auto_install).
    if(TND_DEB_PYTHON_LAYOUT)
        set(PYTHON_SITE_PACKAGES "/usr/lib/python3/dist-packages")
    else()
        execute_process(
            COMMAND ${Python_EXECUTABLE} -c "import site; print(site.getsitepackages()[0])"
            OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
    endif()
    message(STATUS "Installing tnd Python module to: ${PYTHON_SITE_PACKAGES}")

    # Install Python package and the pybind extension at the absolute path
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd DESTINATION ${PYTHON_SITE_PACKAGES})
    install(TARGETS _paged_core DESTINATION ${PYTHON_SITE_PACKAGES}/tnd)

    # qix-doctor (python/qix_doctor.py): checks the machine and names the fix. A top-level module beside
    # tnd/, so it runs without tnd/__init__.py. The DEB installs it into the system python3's dist-packages,
    # so its wrapper runs /usr/bin/python3 (as /usr/bin/qix does): a python3 from PATH in an active venv
    # cannot import it. Any other install runs the Python CMake found. QIX_PYTHON overrides both.
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/python/qix_doctor.py DESTINATION ${PYTHON_SITE_PACKAGES})
    if(TND_DEB_PYTHON_LAYOUT)
        set(TND_DOCTOR_PYTHON "/usr/bin/python3")
    else()
        set(TND_DOCTOR_PYTHON "${Python_EXECUTABLE}")
    endif()
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/scripts/qix-doctor.in ${CMAKE_CURRENT_BINARY_DIR}/qix-doctor @ONLY)
    install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/qix-doctor DESTINATION ${CMAKE_INSTALL_BINDIR})

    # Auto-integration: ship the top-level bootstrap module + its .pth activator
    # into the SAME site dir so `import transformers|vllm|tensorrt_llm` in any
    # process transparently wires in TND acceleration (see python/tnd_autowire.py
    # and docs/specs/auto_integration_spec.md). Placed alongside tnd/, not inside
    # it, to keep interpreter startup stdlib-only.
    if(_tnd_autowire_present)
        install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd_autowire.py
                      ${CMAKE_CURRENT_SOURCE_DIR}/python/tnd_autowire.pth
                DESTINATION ${PYTHON_SITE_PACKAGES})
    endif()

    # Ship the Transformers integration package (transformers_tnd) into the same
    # site dir. Without it, tnd_autowire's `from transformers_tnd import ...`
    # raises ImportError (caught at debug level) and the default-ON Transformers
    # acceleration silently never activates. Pure-Python decoder hook; the
    # optional bert_ffn compiled extension is handled separately.
    if(_tnd_transformers_tnd_present)
        install(DIRECTORY ${_tnd_transformers_tnd_dir}
                DESTINATION ${PYTHON_SITE_PACKAGES}
                PATTERN "__pycache__" EXCLUDE
                PATTERN "*.pyc" EXCLUDE)
    endif()

    message(STATUS "Python bindings: enabled")
else()
    message(STATUS "Python bindings: disabled (pybind11 not found)")
endif()

# =========================================================================
# C++-native OpenAI server (tnd_server + _tnd_server)
# =========================================================================
# tnd_server links tnd_paged_core DIRECTLY (default visibility, no version
# script — see docs/design/cpp_openai_server.md §4.10 / linkage finding) and
# calls EngineCore/SchedulerCore/BatchAssembler C++ with no pybind/C-ABI wrapper.
# _tnd_server is the pybind entrypoint the python/tnd/serve.py launcher imports.
# Sources grow per phase (Phase 0: static /health stub to de-risk linkage+ABI).
# tnd_server_core: GPU-free request-path logic (OpenAI schema, incremental
# detok, minja chat templates). No engine, no httplib, no pybind — so the gtest
# suite links it directly for GPU-free unit tests (Phase 1).
add_library(tnd_server_core STATIC
    csrc/server/openai_schema.cpp
    csrc/server/detokenizer.cpp
    csrc/server/chat_template.cpp
    csrc/server/dsv4_chat.cpp
    csrc/server/engine_metrics_page.cpp
    csrc/server/window_stats.cpp
    csrc/server/autotune.cpp
    csrc/server/nb_log.cpp
    csrc/server/prom_render.cpp
    csrc/server/harmony_stream.cpp
    csrc/server/tool_calls.cpp
    csrc/server/sleep_control.cpp
)
target_include_directories(tnd_server_core
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${minja_SOURCE_DIR}/include)
target_link_libraries(tnd_server_core PUBLIC nlohmann_json::nlohmann_json)
tnd_pin_cxx11_abi(tnd_server_core)

# tnd_server_engine: the single-driver continuous-batching ServeLoop. Owns an
# EngineCore and crosses to Python once per step via injected std::function
# callbacks — so it is GPU-free and pybind/torch/httplib-free and links the
# host-only engine directly. Defined unconditionally (outside the pybind guard)
# so the gtest suite can drive it with a stub forward callback.
# Design: docs/design/cpp_openai_server.md §4.3–4.5.
add_library(tnd_server_engine STATIC
    csrc/server/serve_loop.cpp
    # Structured output: the process-wide XGrammar compiler. Here
    # not in tnd_server_core, because it needs xgrammar (through tnd_paged_core).
    csrc/server/grammar_compiler.cpp
)
target_include_directories(tnd_server_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tnd_server_engine PUBLIC tnd_paged_core tnd_server_core)
tnd_pin_cxx11_abi(tnd_server_engine)

# TEST-ONLY: the same http_server.cpp recompiled with the fault-injection hook
# enabled. Production keeps its copy in the tnd_server SHARED target below —
# HttpServer is referenced only by py_module.cpp, so moving it into a static
# archive would leave nothing to resolve, the linker would discard the object,
# and _tnd_server would fail to link. Declared after core and engine, so there
# is no cycle and tnd_server_core keeps its documented httplib-free scope.
# TND_TESTING is PUBLIC because FailStage/set_fail_hook live in http_server.h
# behind that guard and the test translation unit must see them too.
if(TND_BUILD_TESTS)
    add_library(tnd_server_http_testing STATIC csrc/server/http_server.cpp)
    target_include_directories(tnd_server_http_testing
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(tnd_server_http_testing PUBLIC TND_TESTING)
    target_link_libraries(tnd_server_http_testing
        PUBLIC tnd_server_core tnd_server_engine tnd_httplib)
    tnd_pin_cxx11_abi(tnd_server_http_testing)
endif()

# tnd-node-router: one endpoint in front of the per-GPU copies of tnd.serve
# (tnd-server@<gpu>.service). C++ replacement for python/tnd/dp_router.py:
# streams every upstream chunk as it arrives, same prefix-affinity policy.
# Host-only (cpp-httplib + nlohmann/json), so it builds without CUDA or pybind.
# Design
add_library(tnd_node_router STATIC csrc/distributed/node_router.cpp)
target_include_directories(tnd_node_router PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# The identity stage of ADMISSION (csrc/server/identity_stage.h) reads the plugin ABI headers.
target_include_directories(tnd_node_router PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tnd_node_router PUBLIC tnd_httplib nlohmann_json::nlohmann_json pthread)
add_executable(tnd-node-router csrc/distributed/node_router_main.cpp)
target_link_libraries(tnd-node-router PRIVATE tnd_node_router)
# The plugin host, compiled in: the router loads ROUTING providers (PR 4).
target_sources(tnd-node-router PRIVATE $<TARGET_OBJECTS:tnd_plugin_host>)
target_include_directories(tnd-node-router PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tnd-node-router PRIVATE nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})

# tnd-serve: zero-flag serving. Probes the node (NVML through dlopen), reads the
# checkpoint's config.json, picks the model's serving profile (a JSON file under
# csrc/serve_auto/profiles/, installed to share/tnd/serving-profiles) and starts
# one process or the EP / replicas ranks behind tnd-node-router. Host-only
# (nlohmann/json, libdl), so it builds without CUDA, torch or pybind.
# Design
add_library(tnd_serve_auto STATIC
    csrc/serve_auto/serve_plan.cpp
    csrc/serve_auto/node_probe.cpp
    csrc/serve_auto/serving_profile.cpp
    csrc/serve_auto/model_config.cpp
    csrc/serve_auto/proc.cpp
    csrc/serve_auto/launch.cpp
    csrc/serve_auto/qix_settings.cpp)
target_include_directories(tnd_serve_auto PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tnd_serve_auto PUBLIC nlohmann_json::nlohmann_json pthread ${CMAKE_DL_LIBS})
add_executable(tnd-serve csrc/serve_auto/tnd_serve_main.cpp)
# Last-resort profile directory for a binary run from the build tree; an
# installed share/tnd/serving-profiles is searched first.
target_compile_definitions(tnd-serve PRIVATE
    TND_SERVE_PROFILE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/csrc/serve_auto/profiles")
target_link_libraries(tnd-serve PRIVATE tnd_serve_auto)
# The plugin host, compiled in: the launcher prints the provider table and opens a
# configured MODEL_SOURCE before it reads config.json (PR 4).
target_sources(tnd-serve PRIVATE $<TARGET_OBJECTS:tnd_plugin_host>)
target_include_directories(tnd-serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tnd-serve PRIVATE nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})

if(pybind11_FOUND)
    add_library(tnd_server SHARED
        csrc/server/http_server.cpp
        csrc/server/forward_bridge.cpp)
    target_include_directories(tnd_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(tnd_server
        PUBLIC tnd_paged_core tnd_server_core tnd_server_engine
        # cpp-httplib with poll() and a 4,096 listen backlog (see tnd_httplib above).
        PRIVATE tnd_httplib
        # forward_bridge.cpp needs the GIL + numpy (pybind11). pybind11::module
        # supplies the Python/pybind headers without an embedded interpreter.
        PRIVATE pybind11::module pthread)
    set_target_properties(tnd_server PROPERTIES CXX_VISIBILITY_PRESET default)
    tnd_pin_cxx11_abi(tnd_server)

    pybind11_add_module(_tnd_server csrc/server/py_module.cpp)
    target_link_libraries(_tnd_server PRIVATE tnd_server)
    target_include_directories(_tnd_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    tnd_pin_cxx11_abi(_tnd_server)

    # Co-locate the module + its shared lib in the build-dir tnd package
    # (mirrors _paged_core, line 506) so `from tnd import _tnd_server` resolves
    # from the build tree exactly as it will from an install. The copied .so
    # keeps its build-tree RPATH, so it still finds libtnd_server.so in build/.
    add_custom_command(TARGET _tnd_server POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tnd
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:_tnd_server>
            ${CMAKE_CURRENT_BINARY_DIR}/tnd/
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:tnd_server>
            ${CMAKE_CURRENT_BINARY_DIR}/tnd/
    )
    message(STATUS "C++ OpenAI server (tnd_server): enabled")
else()
    message(STATUS "C++ OpenAI server: disabled (pybind11 not found)")
endif()

# =========================================================================
# Tests
# =========================================================================
option(TND_BUILD_TESTS "Build unit tests" ON)
if(TND_BUILD_TESTS)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG f8d7d77c06936315286eb55f8de22cd23c188571  # tag v1.14.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    # Static-link gtest so tnd_paged_core_tests is self-contained (no
    # libgtest_main.so.1.14.0 runtime dependency). The core-tests CI job
    # downloads only the binary, not the gtest shared libs, and
    # exit 127 ( py3.10). Gtest is the last FetchContent
    # call, so BUILD_SHARED_LIBS=OFF does not affect any other dependency.
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)

    # Phase 1+2+3+4 tests (no CUDA)
    add_executable(tnd_paged_core_tests
        tests/test_block_arena.cpp
        tests/test_moe_group_args.cpp
        tests/test_free_block_list.cpp
        tests/test_prefix_hash_map.cpp
        tests/test_block_manager.cpp
        tests/test_kv_eviction_lrfu.cpp
        tests/test_kv_admission.cpp
        tests/test_kv_host_tier.cpp
        tests/test_indexed_priority_queue.cpp
        tests/test_scheduler_core.cpp
        tests/test_scheduler_spec_fold.cpp
        tests/test_scheduler_spec_overlap.cpp
        tests/test_spec_proposer.cpp
        tests/bench_scheduler_step.cpp
        tests/test_batch_assembler_async_spec.cpp
        tests/test_serve_loop_async_spec.cpp
        tests/test_serve_loop_async_accept.cpp
        tests/test_serve_loop_async_end_of_request.cpp
        tests/test_batch_assembler.cpp
        tests/test_engine_core.cpp
        tests/test_tokenizer_cpp.cpp
        tests/test_grammar_state.cpp
        tests/test_tnd_c_api.cpp
        tests/test_server_schema.cpp
        tests/test_server_detok.cpp
        tests/test_server_chat_template.cpp
        tests/test_server_dsv4_chat.cpp
        tests/test_server_think_split.cpp
        tests/test_server_loop_stub.cpp
        tests/test_server_engine_metrics_page.cpp
        tests/test_server_window_stats.cpp
        tests/test_server_autotune.cpp
        tests/test_server_nb_log.cpp
        tests/test_server_prom_render.cpp
        tests/test_server_engine_metrics_loop.cpp
        tests/test_server_http_metrics.cpp
        tests/test_server_structured_output.cpp
        tests/test_graph_planner.cpp
        tests/test_convoy_plan.cpp
        tests/test_convoy_buckets.cpp
        tests/test_rmsnorm_plan.cpp
        tests/test_harmony_stream.cpp
        tests/test_tokenizer_stop_set.cpp
        tests/test_server_tool_calls.cpp
        tests/test_server_tool_choice.cpp
    )
    target_link_libraries(tnd_paged_core_tests PRIVATE tnd_paged_core tnd_server_core tnd_server_engine tnd_server_http_testing GTest::gtest_main nlohmann_json::nlohmann_json)
    # G2's decode plans (graph_fit.best_cover + the V4 route rule), for the parity test.
    target_compile_definitions(tnd_paged_core_tests PRIVATE
        TND_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    # httplib for the HTTP tests' client half, built like the servers it talks to
    # (tnd_httplib: poll(), the same backlog).
    target_include_directories(tnd_paged_core_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(tnd_paged_core_tests PRIVATE tnd_httplib)
    # Directory containing tokenizer.json for the tokenizer thread-safety
    # regression test (test_tokenizer_cpp.cpp). The test self-skips if absent.
    target_compile_definitions(tnd_paged_core_tests PRIVATE
        TND_TEST_TOKENIZER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tokenizer"
        # Byte-level BPE with characters split across tokens, for the
        # streaming-decode tests (step H3).
        TND_TEST_BYTELEVEL_TOKENIZER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tokenizer_bytelevel")
    # DeepSeek-V4 chat format parity fixture (expected.json from the vendored
    # encoder) and a stand-in tokenizer that carries V4's format tokens.
    target_compile_definitions(tnd_paged_core_tests PRIVATE
        TND_TEST_DSV4_CHAT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/server_dsv4_chat")
    # Canonical engine-metrics page fixture + decoded expectation, shared
    # byte-for-byte with the Orchestra sidecar's Go reader tests.
    target_compile_definitions(tnd_paged_core_tests PRIVATE
        TND_TEST_ENGINE_METRICS_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/engine_metrics")
    tnd_pin_cxx11_abi(tnd_paged_core_tests)
    gtest_discover_tests(tnd_paged_core_tests DISCOVERY_MODE PRE_TEST)

    # The step-2 gate's host replay: a ServeLoop with a stub forward, one call per
    # driver iteration.
    # scripts/plugin_abi/step_gate.sh runs it under callgrind. Not a test: no ctest entry.
    add_executable(tnd_serve_loop_replay tests/bench_serve_loop_replay.cpp)
    target_include_directories(tnd_serve_loop_replay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(tnd_serve_loop_replay PRIVATE tnd_paged_core tnd_server_core
        tnd_server_engine nlohmann_json::nlohmann_json)
    tnd_pin_cxx11_abi(tnd_serve_loop_replay)
    # Its fake monotonic clock, preloaded by step_gate.sh so the schedule does not
    # depend on how fast the run went (tests/tools/fake_steady_clock.cpp).
    add_library(tnd_fake_steady_clock SHARED tests/tools/fake_steady_clock.cpp)

    # The graph planner's tests under ThreadSanitizer: the seqlock read against
    # republishes, the ring against the planner thread. Off by default (a second
    # instrumented build of one TU and its test).
    option(TND_TSAN_PLANNER "Build tnd_graph_planner_tsan (ThreadSanitizer)" OFF)
    if(TND_TSAN_PLANNER)
        add_executable(tnd_graph_planner_tsan tests/test_graph_planner.cpp csrc/core/graph_planner.cpp)
        target_include_directories(tnd_graph_planner_tsan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_link_libraries(tnd_graph_planner_tsan PRIVATE GTest::gtest_main nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
        target_compile_definitions(tnd_graph_planner_tsan PRIVATE TND_PLANNER_ONLY
            TND_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
        target_compile_options(tnd_graph_planner_tsan PRIVATE -fsanitize=thread -g -O1)
        target_link_options(tnd_graph_planner_tsan PRIVATE -fsanitize=thread)
    endif()

    # Distributed foundations CPU tests (plan Part A, Verification Tests 1-3):
    # rank-mesh parser/env validation + registration-pool logic with a mock
    # RegistrationSeam. APPEND to the existing target — never redeclare it
    # (a second add_executable(tnd_paged_core_tests ...) is a configure error).
    target_sources(tnd_paged_core_tests PRIVATE
        tests/test_distributed_rank_mesh.cpp
        tests/test_distributed_registration_pool_logic.cpp
        tests/test_distributed_node_router.cpp)
    target_link_libraries(tnd_paged_core_tests PRIVATE tnd_node_router)
    # KV-cache round 2 through the EP convoy step path
    # ( row B).
    target_sources(tnd_paged_core_tests PRIVATE tests/test_convoy_round2.cpp)
    # The convoy's pad rows stay inside max_num_seqs
    #.
    target_sources(tnd_paged_core_tests PRIVATE tests/test_convoy_pad_cap.cpp)
    # The lockstep route priced on rank 0 and read by every rank (convoy wire v7,
    #).
    target_sources(tnd_paged_core_tests PRIVATE tests/test_convoy_lockstep_route.cpp)
    # EP speed: the VMM
    # pool's run planning (defect 1) and the open-file limit (defect 3), both
    # header-only and CPU-only.
    target_sources(tnd_paged_core_tests PRIVATE
        tests/test_vmm_backing_runs.cpp
        tests/test_fd_limit.cpp)
    # The plugin ABI v1 headers (include/tnd/plugin
    #). The null
    # plugin is plain C99, built -pedantic -Werror, so a header that is not C99
    # fails the build.
    enable_language(C)
    add_library(tnd_plugin_abi_c99 OBJECT tests/plugin_abi_null_plugin.c)
    target_include_directories(tnd_plugin_abi_c99 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(tnd_plugin_abi_c99 PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF)
    target_compile_options(tnd_plugin_abi_c99 PRIVATE -Wall -Wextra -pedantic -Werror)
    target_sources(tnd_paged_core_tests PRIVATE tests/test_plugin_abi.cpp
        $<TARGET_OBJECTS:tnd_plugin_abi_c99>)
    target_include_directories(tnd_paged_core_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    # The plugin host's tests and their fixture plugins (tests/plugins/fixture_plugin.c,
    # one C99 source built once per mode).
    set(TND_TEST_PLUGIN_DIR ${CMAKE_CURRENT_BINARY_DIR}/test_plugins)
    foreach(_fx KERNELS ABI2 MS_OK MS_DENY INIT_FAIL ALLOC_A ALLOC_B EVERY_KIND
            BAD_VERSION BUILTIN_NAME SMALL_TABLE MS_NO_OPEN WIDE_STRIDE
            ADM_BAD_STAGE ADM_ID_A ADM_ID_B ADM_ID_C ADM_QUOTA ADM_QUOTA_B WORKSPACE EV_NO_PERIOD
            CHAN EV_BLOCK EV_FAIL_CLOSED)
        string(TOLOWER ${_fx} _fx_lower)
        add_library(tnd_fx_${_fx_lower} MODULE tests/plugins/fixture_plugin.c)
        target_compile_definitions(tnd_fx_${_fx_lower} PRIVATE FX_${_fx})
        target_include_directories(tnd_fx_${_fx_lower} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        set_target_properties(tnd_fx_${_fx_lower} PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF C_VISIBILITY_PRESET hidden PREFIX "lib" LIBRARY_OUTPUT_DIRECTORY ${TND_TEST_PLUGIN_DIR})
        target_compile_options(tnd_fx_${_fx_lower} PRIVATE -Wall -Wextra -pedantic -Werror
            -Wno-unused-const-variable -Wno-unused-function)
        add_dependencies(tnd_paged_core_tests tnd_fx_${_fx_lower})
    endforeach()
    target_sources(tnd_paged_core_tests PRIVATE tests/test_plugin_host.cpp)
    # The replay binary and the gate script: test_plugin_host.cpp runs the replay with a
    # refused plugin config (exit status 2) and the gate's --self-test.
    add_dependencies(tnd_paged_core_tests tnd_serve_loop_replay)
    target_compile_definitions(tnd_paged_core_tests PRIVATE
        TND_TEST_PLUGIN_DIR="${TND_TEST_PLUGIN_DIR}"
        TND_REPLAY_BIN="$<TARGET_FILE:tnd_serve_loop_replay>"
        TND_STEP_GATE_SH="${CMAKE_CURRENT_SOURCE_DIR}/scripts/plugin_abi/step_gate.sh")
    # The rank-0 listeners bind MASTER_ADDR, not every interface.
    target_sources(tnd_paged_core_tests PRIVATE tests/test_distributed_rank_bind.cpp)

    # tnd-serve: the shipped serving profiles, the resolver, the argv rules,
    # and the built binary supervising fake ranks and a fake router. GPU-free.
    add_executable(tnd_serve_auto_tests tests/test_serve_auto.cpp)
    target_compile_definitions(tnd_serve_auto_tests PRIVATE
        TND_SERVE_PROFILE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/csrc/serve_auto/profiles"
        TND_SERVE_BIN="$<TARGET_FILE:tnd-serve>")
    target_link_libraries(tnd_serve_auto_tests PRIVATE tnd_serve_auto GTest::gtest_main)
    add_dependencies(tnd_serve_auto_tests tnd-serve)
    # tnd-serve with plugins (PR 4 of): the same fixtures.
    target_sources(tnd_serve_auto_tests PRIVATE tests/test_plugin_launcher.cpp)
    target_compile_definitions(tnd_serve_auto_tests PRIVATE TND_TEST_PLUGIN_DIR="${TND_TEST_PLUGIN_DIR}")
    add_dependencies(tnd_serve_auto_tests tnd_fx_ms_ok tnd_fx_ms_deny tnd_fx_ev_no_period)
    gtest_discover_tests(tnd_serve_auto_tests DISCOVERY_MODE PRE_TEST)

    # EP Phase 1 convoy coordinator host rig (plan-ep-phase1 T2): 8 simulated
    # drivers over TCP loopback agree on ConvoyState every edge; killed-rank
    # loud abort; world=1 passthrough; per-edge cost. Plus the T3 pad-row
    # assembler layout tests (sentinel rows, slot -1, guards) and the
    # serve-loop step-edge hook test (world=1, stub forward). GPU-free —
    # builds and runs on any POSIX host.
    add_executable(tnd_convoy_tests
        tests/convoy/test_convoy_coordinator.cpp
        tests/convoy/test_convoy_pad_batch.cpp
        tests/convoy/test_convoy_serve_loop.cpp
    )
    target_link_libraries(tnd_convoy_tests PRIVATE tnd_paged_core tnd_server_core tnd_server_engine GTest::gtest_main)
    target_include_directories(tnd_convoy_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    tnd_pin_cxx11_abi(tnd_convoy_tests)
    gtest_discover_tests(tnd_convoy_tests DISCOVERY_MODE PRE_TEST)

    # TP Phase 0 rank-0 control-plane host rig (plan-tp-phase0-dense T4): frame
    # round-trip over TCP loopback, missing-rank loud abort naming the rank,
    # the local-vs-broadcast assert-equal path, world=1 passthrough, and the
    # capture barrier. GPU-free — builds and runs on any POSIX host.
    add_executable(tnd_tp_channel_tests
        tests/tp/test_tp_batch_channel.cpp
        # The CHANNEL_SECURITY call sites: wire bytes with no
        # provider, one call per connect and per accept, a refusal fails closed.
        tests/test_distributed_channel_hook.cpp
    )
    target_compile_definitions(tnd_tp_channel_tests PRIVATE
        TND_TEST_PLUGIN_DIR="${TND_TEST_PLUGIN_DIR}")
    add_dependencies(tnd_tp_channel_tests tnd_fx_chan)
    target_link_libraries(tnd_tp_channel_tests PRIVATE tnd_paged_core GTest::gtest_main)
    target_include_directories(tnd_tp_channel_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    tnd_pin_cxx11_abi(tnd_tp_channel_tests)
    gtest_discover_tests(tnd_tp_channel_tests DISCOVERY_MODE PRE_TEST)

    # CUDA kernel tests.
    # nvcc emits `__global__` template host stubs with *internal* linkage in
    # the defining TU (mangled name carries an `L` prefix → ELF symbol is
    # LOCAL), while a forward declaration in another TU mangles the same
    # template as external linkage. The two never resolve at link time even
    # if both .o files are pulled into one executable. Workaround: have
    # test_kernels.cu `#include` the kernel sources directly so the
    # definitions live in the same TU as the call sites. The test executable
    # therefore needs no extra source files and does not link tnd_paged_cuda.
    if(TND_HAS_CUDA)
        add_executable(tnd_kernel_tests
            tests/test_kernels.cu
        )
        target_link_libraries(tnd_kernel_tests PRIVATE CUDA::cudart GTest::gtest_main)
        target_include_directories(tnd_kernel_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(tnd_kernel_tests PRIVATE TND_HAS_CUDA=1)
        if(TND_ENABLE_FP8)
            target_compile_definitions(tnd_kernel_tests PRIVATE TND_ENABLE_FP8=1)
        endif()
        tnd_pin_cxx11_abi(tnd_kernel_tests)
        gtest_discover_tests(tnd_kernel_tests DISCOVERY_MODE PRE_TEST)

        # TndGpuAllocator gtest (T-TRT-KV-1A). Requires CUDA + TRT headers.
        if(TND_HAS_TENSORRT)
            add_executable(tnd_trt_gpu_allocator_tests
                tests/alloc/test_trt_gpu_allocator.cpp
            )
            target_link_libraries(tnd_trt_gpu_allocator_tests
                PRIVATE tnd_trt_gpu_allocator tnd_alloc CUDA::cudart
                # nvinfer required for the live "BuildEngineRoutesAllocator"
                # acceptance test (createInferBuilder). The non-live tests
                # only need the abstract base class from the header.
                nvinfer
                GTest::gtest_main
            )
            target_include_directories(tnd_trt_gpu_allocator_tests
                PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
            )
            target_include_directories(tnd_trt_gpu_allocator_tests
                SYSTEM PRIVATE ${TND_TENSORRT_INCLUDE_DIR}
            )
            target_compile_definitions(tnd_trt_gpu_allocator_tests
                PRIVATE TND_HAS_CUDA=1 TND_HAS_TENSORRT=1
            )
            tnd_pin_cxx11_abi(tnd_trt_gpu_allocator_tests)
            gtest_discover_tests(tnd_trt_gpu_allocator_tests DISCOVERY_MODE PRE_TEST)
        endif()
    endif()
endif()

# =========================================================================
# Distributed foundations, Part A — GPUDirect RDMA native backend
# Behavior step 6). Default OFF; the default CPU/macOS build compiles none
# of this. Owner: Part A integration (disjoint from the TND_ENABLE_DISCOVERY
# block below — neither edits the other's lines).
# =========================================================================
option(TND_ENABLE_RDMA "Build GPUDirect RDMA native backend (Linux+CUDA+hwloc+libibverbs+NVML)" OFF)

if(TND_ENABLE_RDMA)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "TND_ENABLE_RDMA=ON requires Linux")
    endif()
    if(NOT TND_HAS_CUDA)
        message(FATAL_ERROR "TND_ENABLE_RDMA=ON requires CUDA (TND_HAS_CUDA=ON)")
    endif()
    if(NOT pybind11_FOUND)
        message(FATAL_ERROR "TND_ENABLE_RDMA=ON requires pybind11 (the _tnd_distributed module)")
    endif()
    find_path(HWLOC_INCLUDE_DIR hwloc.h REQUIRED)
    find_library(HWLOC_LIBRARY hwloc REQUIRED)
    find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h REQUIRED)
    find_library(IBVERBS_LIBRARY ibverbs REQUIRED)
    find_path(NVML_INCLUDE_DIR nvml.h REQUIRED)
    find_library(NVML_LIBRARY nvidia-ml REQUIRED)

    add_library(tnd_distributed_native SHARED
        csrc/distributed/hardware_inventory.cpp
        csrc/distributed/rdma_context.cpp
        csrc/distributed/gpu_kv_registration_pool.cpp
        csrc/distributed/distributed_bindings.cpp)
    target_include_directories(tnd_distributed_native PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${HWLOC_INCLUDE_DIR} ${IBVERBS_INCLUDE_DIR} ${NVML_INCLUDE_DIR})
    target_compile_definitions(tnd_distributed_native PRIVATE TND_HAS_RDMA=1)
    # MUST link tnd_paged_core: distributed_bindings.cpp calls rank_mesh +
    # registration_pool_logic symbols defined there; without it the pybind
    # module has undefined references at load time (plan blocker 3).
    target_link_libraries(tnd_distributed_native PRIVATE
        tnd_paged_core
        ${HWLOC_LIBRARY} ${IBVERBS_LIBRARY} ${NVML_LIBRARY}
        CUDA::cudart CUDA::cuda_driver
        nlohmann_json::nlohmann_json
        pybind11::headers Python::Python)
    # NO libtorch. Same C++11 ABI as tnd_paged_core (both pinned).
    tnd_pin_cxx11_abi(tnd_distributed_native)

    # POST_BUILD copy: both .so land in build/tnd/ together; CMake fires the
    # copies in dependency order (this lib links tnd_paged_core).
    add_custom_command(TARGET tnd_distributed_native POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tnd
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:tnd_distributed_native>
            ${CMAKE_CURRENT_BINARY_DIR}/tnd/)

    # Hardware-gated tests (NOT RUN without GPU+NIC+nvidia-peermem).
    if(TND_BUILD_TESTS)
        add_executable(tnd_distributed_native_tests
            tests/test_distributed_dlpack_lease.cpp
            tests/test_distributed_cuda_pointer_validation.cpp
            tests/test_distributed_gpu_kv_registration_pool_hardware.cpp
            tests/test_distributed_native_caller_chain.cpp)
        target_include_directories(tnd_distributed_native_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${HWLOC_INCLUDE_DIR} ${IBVERBS_INCLUDE_DIR} ${NVML_INCLUDE_DIR})
        target_compile_definitions(tnd_distributed_native_tests PRIVATE TND_HAS_RDMA=1)
        target_link_libraries(tnd_distributed_native_tests PRIVATE
            tnd_distributed_native tnd_paged_core GTest::gtest_main
            pybind11::headers Python::Python)
        tnd_pin_cxx11_abi(tnd_distributed_native_tests)
        gtest_discover_tests(tnd_distributed_native_tests DISCOVERY_MODE PRE_TEST)
    endif()

    # Inspect executable — local inventory only, NO remote descriptors/rkeys.
    # Needs its own TND_HAS_RDMA (PRIVATE on the lib does not propagate) and
    # nlohmann (PRIVATE on tnd_paged_core does not propagate).
    add_executable(tnd_distributed_inspect
        csrc/distributed/inspect_main.cpp)
    target_include_directories(tnd_distributed_inspect PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${HWLOC_INCLUDE_DIR} ${IBVERBS_INCLUDE_DIR} ${NVML_INCLUDE_DIR})
    target_compile_definitions(tnd_distributed_inspect PRIVATE TND_HAS_RDMA=1)
    target_link_libraries(tnd_distributed_inspect PRIVATE
        tnd_distributed_native tnd_paged_core nlohmann_json::nlohmann_json)
    tnd_pin_cxx11_abi(tnd_distributed_inspect)

    if(TARGET tnd_server)
        target_link_libraries(tnd_server PRIVATE tnd_distributed_native)
    endif()
    message(STATUS "TND_ENABLE_RDMA: ON (tnd_distributed_native + inspect)")
endif()

# =========================================================================
# Distributed foundations, Part B — local-subnet discovery + quorum-safe
# gateway election (embedded NuRaft v2.1.0). Default OFF; auto-ON with RDMA
# (this linkage never forces RDMA on). Linux-only.
# =========================================================================
option(TND_ENABLE_DISCOVERY "Build local discovery + gateway election (NuRaft, Linux)" OFF)
if(TND_ENABLE_RDMA)
    set(TND_ENABLE_DISCOVERY ON CACHE BOOL "" FORCE)
endif()

# The open export leaves the discovery sources and their tests out (oss/exclude.txt, "Paid multi-host
# control plane"). A tree with NONE of them turns the option off instead of failing at configure time (#1090 finding
# #1086). A tree with SOME of them missing is broken (a renamed or lost file), so configure stops and names them; it
# never drops discovery silently, and that includes the forced ON from TND_ENABLE_RDMA above.
# The lists are the ones add_library(tnd_gateway_election) and tnd_gateway_election_tests use below.
set(TND_DISCOVERY_SOURCES
    csrc/distributed/discovery_beacon.cpp
    csrc/distributed/voter_roster.cpp
    csrc/distributed/gateway_state_machine.cpp
    csrc/distributed/gateway_log_store.cpp
    csrc/distributed/gateway_state_mgr.cpp
    csrc/distributed/gateway_election.cpp
    csrc/distributed/gateway_router.cpp
    csrc/distributed/gateway_bindings.cpp)
set(TND_DISCOVERY_TEST_SOURCES
    tests/test_distributed_voter_roster.cpp
    tests/test_distributed_discovery_beacon.cpp
    tests/test_distributed_gateway_state_machine.cpp
    tests/test_distributed_gateway_election_integration.cpp)
# tnd_discovery_missing(<list var> <out var>): the entries of the list that do not exist under the source dir.
function(tnd_discovery_missing _list_var _out_var)
    set(_missing "")
    foreach(_src IN LISTS ${_list_var})
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
            list(APPEND _missing "${_src}")
        endif()
    endforeach()
    set(${_out_var} "${_missing}" PARENT_SCOPE)
endfunction()
set(TND_DISCOVERY_BUILD_TESTS ON)
if(TND_ENABLE_DISCOVERY)
    tnd_discovery_missing(TND_DISCOVERY_SOURCES _tnd_discovery_missing)
    list(LENGTH TND_DISCOVERY_SOURCES _tnd_discovery_n_all)
    list(LENGTH _tnd_discovery_missing _tnd_discovery_n_miss)
    list(JOIN _tnd_discovery_missing ", " _tnd_discovery_missing_text)
    if(_tnd_discovery_n_miss EQUAL _tnd_discovery_n_all)
        message(STATUS "TND_ENABLE_DISCOVERY: OFF -- this tree has no discovery sources "
                       "(${_tnd_discovery_missing_text}); the open export leaves them out")
        set(TND_ENABLE_DISCOVERY OFF CACHE BOOL "" FORCE)
    elseif(_tnd_discovery_n_miss GREATER 0)
        message(FATAL_ERROR "TND_ENABLE_DISCOVERY: partial tree, missing ${_tnd_discovery_missing_text}")
    endif()
endif()
if(TND_ENABLE_DISCOVERY AND TND_BUILD_TESTS)
    tnd_discovery_missing(TND_DISCOVERY_TEST_SOURCES _tnd_discovery_test_missing)
    list(LENGTH TND_DISCOVERY_TEST_SOURCES _tnd_discovery_test_n_all)
    list(LENGTH _tnd_discovery_test_missing _tnd_discovery_test_n_miss)
    list(JOIN _tnd_discovery_test_missing ", " _tnd_discovery_test_missing_text)
    if(_tnd_discovery_test_n_miss EQUAL _tnd_discovery_test_n_all)
        message(STATUS "TND_ENABLE_DISCOVERY: tnd_gateway_election_tests skipped -- this tree has no discovery "
                       "test sources (${_tnd_discovery_test_missing_text})")
        set(TND_DISCOVERY_BUILD_TESTS OFF)
    elseif(_tnd_discovery_test_n_miss GREATER 0)
        message(FATAL_ERROR "TND_ENABLE_DISCOVERY: partial tree, missing test sources "
                            "${_tnd_discovery_test_missing_text}")
    endif()
endif()

if(TND_ENABLE_DISCOVERY)
    if(CMAKE_VERSION VERSION_LESS 3.26)
        message(FATAL_ERROR "TND_ENABLE_DISCOVERY=ON requires CMake >= 3.26 (NuRaft v2.1.0 floor)")
    endif()
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "TND_ENABLE_DISCOVERY=ON requires Linux (NuRaft ASIO + UDP broadcast)")
    endif()
    if(NOT pybind11_FOUND)
        message(FATAL_ERROR "TND_ENABLE_DISCOVERY=ON requires pybind11 (the _tnd_gateway module)")
    endif()

    # Standalone header-only ASIO: NuRaft's asio is a git submodule that
    # this fetch never populates, so provide it explicitly.
    # SOURCE_SUBDIR do-not-configure = populate only (repo precedent: the
    # flashinfer/cccl header fetches above).
    FetchContent_Declare(
        asio
        GIT_REPOSITORY https://github.com/chriskohlhoff/asio.git
        GIT_TAG 1f534288b4be0be2dd664aab43882a0aa3106a1d  # tag asio-1-31-0 (annotated; the commit)
        SOURCE_SUBDIR do-not-configure)
    # NuRaft v2.1.0: fetch sources only — never add_subdirectory (avoids its
    # examples/tests defaults and its unfetched asio submodule).
    FetchContent_Declare(
        nuraft
        GIT_REPOSITORY https://github.com/eBay/NuRaft.git
        GIT_TAG 1524ac986ff38ec691062b82e821f09aa6011524  # tag v2.1.0
        SOURCE_SUBDIR do-not-configure)
    FetchContent_MakeAvailable(asio nuraft)

    set(ASIO_INCLUDE_DIR ${asio_SOURCE_DIR}/asio/include)
    if(NOT EXISTS "${ASIO_INCLUDE_DIR}/asio.hpp")
        message(FATAL_ERROR "asio header not found at ${ASIO_INCLUDE_DIR}")
    endif()

    find_package(OpenSSL REQUIRED)

    # NuRaft core sources. The plan mandates deriving the list from NuRaft's
    # own tree rather than hardcoding filenames; src/*.cxx IS the RAFT_CORE
    # set in v2.1.0 (examples/tests/benchmarks live outside src/). Guarded
    # non-empty so a layout change fails loudly at configure time.
    file(GLOB NURAFT_CORE_SOURCES ${nuraft_SOURCE_DIR}/src/*.cxx)
    list(LENGTH NURAFT_CORE_SOURCES _nuraft_src_count)
    if(_nuraft_src_count EQUAL 0)
        message(FATAL_ERROR "NuRaft v2.1.0 src/*.cxx matched nothing at ${nuraft_SOURCE_DIR}/src — layout changed; update the RAFT_CORE mirror")
    endif()

    add_library(tnd_nuraft STATIC ${NURAFT_CORE_SOURCES})
    target_include_directories(tnd_nuraft PUBLIC
        ${nuraft_SOURCE_DIR}/include ${ASIO_INCLUDE_DIR})
    # DISABLE_SSL is NuRaft's variable (there is NO NURAFT_ENABLE_SSL); we
    # compile WITH SSL support so runtime cfg.raft.ssl.enabled can use it.
    target_compile_definitions(tnd_nuraft PRIVATE ASIO_STANDALONE SSL_SUPPORT)
    target_link_libraries(tnd_nuraft PUBLIC OpenSSL::SSL OpenSSL::Crypto pthread)
    tnd_pin_cxx11_abi(tnd_nuraft)
    # NOTE: link tnd_nuraft — there is NO target named `nuraft`; the aliases
    # NuRaft::static_lib/shared_lib exist only under add_subdirectory, which
    # we deliberately do not do.

    add_library(tnd_gateway_election SHARED ${TND_DISCOVERY_SOURCES})
    target_include_directories(tnd_gateway_election PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${nuraft_SOURCE_DIR}/include ${ASIO_INCLUDE_DIR})
    target_compile_definitions(tnd_gateway_election PRIVATE TND_HAS_DISCOVERY=1 ASIO_STANDALONE)
    target_link_libraries(tnd_gateway_election PRIVATE
        tnd_nuraft tnd_paged_core
        OpenSSL::SSL OpenSSL::Crypto pthread nlohmann_json::nlohmann_json
        pybind11::headers Python::Python)
    tnd_pin_cxx11_abi(tnd_gateway_election)

    add_custom_command(TARGET tnd_gateway_election POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/tnd
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:tnd_gateway_election> ${CMAKE_CURRENT_BINARY_DIR}/tnd/)

    # The per-request router hook in csrc/server/http_server.cpp and the
    # discovery startup in py_module.cpp compile their gateway code only
    # under TND_HAS_DISCOVERY (the GatewayRouter* member itself is
    # unconditional — plan B6 ODR rule).
    if(TARGET tnd_server)
        target_link_libraries(tnd_server PRIVATE tnd_gateway_election)
        target_compile_definitions(tnd_server PRIVATE TND_HAS_DISCOVERY=1)
    endif()
    if(TARGET _tnd_server)
        target_compile_definitions(_tnd_server PRIVATE TND_HAS_DISCOVERY=1)
    endif()

    if(TND_BUILD_TESTS AND TND_DISCOVERY_BUILD_TESTS)
        add_executable(tnd_gateway_election_tests ${TND_DISCOVERY_TEST_SOURCES})
        target_include_directories(tnd_gateway_election_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR} ${nuraft_SOURCE_DIR}/include ${ASIO_INCLUDE_DIR})
        target_compile_definitions(tnd_gateway_election_tests PRIVATE TND_HAS_DISCOVERY=1 ASIO_STANDALONE)
        target_link_libraries(tnd_gateway_election_tests PRIVATE
            tnd_gateway_election tnd_nuraft tnd_paged_core GTest::gtest_main
            nlohmann_json::nlohmann_json)
        tnd_pin_cxx11_abi(tnd_gateway_election_tests)
        gtest_discover_tests(tnd_gateway_election_tests DISCOVERY_MODE PRE_TEST)
    endif()
    message(STATUS "TND_ENABLE_DISCOVERY: ON (tnd_nuraft + tnd_gateway_election)")
endif()

# =========================================================================
# CUDA VMM device allocator (Linux + CUDA only)
# =========================================================================
# Builds libtnd_alloc.so — the C ABI consumed at runtime by
# libtnd_preload.so via dlopen. Subdirectory CMakeLists is a no-op on
# non-Linux or no-CUDA configurations. Declared BEFORE preload so the
# preload's test target can detect TARGET tnd_alloc and point the
# alloc-resolve test at the freshly built .so (P2.b).
add_subdirectory(csrc/alloc)

# =========================================================================
# TndGpuAllocator library — a tiny SHARED lib so external apps (TRT-LLM,
# trtexec wrappers, custom TRT runtime hosts) can link it without pulling
# in tnd_paged_cuda. T-TRT-KV-1A. Declared AFTER add_subdirectory(csrc/alloc)
# so the `tnd_alloc` target is already a known name and CMake propagates
# its interface properties (vs. treating it as a plain `-ltnd_alloc`).
# =========================================================================
if(TND_HAS_TENSORRT)
    add_library(tnd_trt_gpu_allocator SHARED
        csrc/alloc/tnd_trt_gpu_allocator.cpp
    )
    target_include_directories(tnd_trt_gpu_allocator
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_include_directories(tnd_trt_gpu_allocator
        SYSTEM PUBLIC ${TND_TENSORRT_INCLUDE_DIR}
    )
    target_link_libraries(tnd_trt_gpu_allocator
        PRIVATE tnd_alloc CUDA::cudart
    )
    target_compile_definitions(tnd_trt_gpu_allocator PUBLIC TND_HAS_TENSORRT=1)
    tnd_pin_cxx11_abi(tnd_trt_gpu_allocator)
    message(STATUS "tnd_trt_gpu_allocator: enabled")
endif()

# =========================================================================
# LD_PRELOAD shim (Linux-only)
# =========================================================================
# Builds libtnd_preload.so. The subdirectory CMakeLists is a no-op on
# non-Linux platforms. The open-source export leaves preload/ out.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/preload/CMakeLists.txt)
    add_subdirectory(preload)
else()
    message(STATUS "Skipped: preload/ not in this tree (no libtnd_preload.so)")
endif()

# =========================================================================
# Custom TensorRT plugin library (plugins/) — self-contained, links the
# system TensorRT. No-op subdir when TND_BUILD_TRT_PLUGINS is OFF. Placed
# after the pybind block + add_subdirectory(preload) so pybind11_FOUND,
# PYTHON_SITE_PACKAGES, and tnd_pin_cxx11_abi() are all available.
# =========================================================================
if(TND_BUILD_TRT_PLUGINS AND NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/plugins/CMakeLists.txt)
    message(STATUS "Skipped: plugins/ not in this tree (TND_BUILD_TRT_PLUGINS builds nothing)")
elseif(TND_BUILD_TRT_PLUGINS)
    add_subdirectory(plugins)
    if(TARGET _tnd_trt_plugins AND DEFINED PYTHON_SITE_PACKAGES)
        install(
            FILES ${CMAKE_CURRENT_SOURCE_DIR}/cmake/TndTrtPluginAlias.py
            DESTINATION ${PYTHON_SITE_PACKAGES}
            RENAME _tnd_trt_plugins.py
        )
    endif()
endif()

# =========================================================================
# Install rules
# =========================================================================
include(GNUInstallDirs)
install(TARGETS tnd_paged_core DESTINATION ${CMAKE_INSTALL_LIBDIR})
# /usr/bin/tnd-node-router in the DEB (debian/rules runs `make install`).
install(TARGETS tnd-node-router DESTINATION ${CMAKE_INSTALL_BINDIR})
# /usr/bin/tnd-serve and the serving profiles it reads.
install(TARGETS tnd-serve DESTINATION ${CMAKE_INSTALL_BINDIR})
# /usr/bin/qix (python/tnd/cli.py): a two-line launcher that runs `python3 -m tnd.cli` with the
# interpreter the tnd package was installed for above. Only when that package is installed.
if(DEFINED PYTHON_SITE_PACKAGES)
    if(TND_DEB_PYTHON_LAYOUT)
        set(TND_QIX_PYTHON "/usr/bin/python3")
    else()
        set(TND_QIX_PYTHON "${Python_EXECUTABLE}")
    endif()
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/scripts/qix.in ${CMAKE_CURRENT_BINARY_DIR}/qix @ONLY)
    install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/qix DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(DIRECTORY csrc/serve_auto/profiles/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/tnd/serving-profiles
        FILES_MATCHING PATTERN "*.json")
# cuda_build in tnd-abi.json: the nvcc major.minor that compiled this library.
# `cuda` stays the runtime series the variant is selected by (TND_ABI_CUDA);
# the cu128-torch2.8 core build compiles with nvcc 12.9 and runs on torch's 12.8
# runtime, so the two can differ. No driver floor is written until it is
# measured (Q3).
set(_tnd_cuda_build "")
if(CMAKE_CUDA_COMPILER_VERSION MATCHES "^([0-9]+)\\.([0-9]+)")
    set(_tnd_cuda_build "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
endif()
if(TND_HAS_CUDA AND NOT TND_TORCHFREE)
    install(TARGETS tnd_paged_cuda DESTINATION ${CMAKE_INSTALL_LIBDIR})

    # ---- ABI manifest (/usr/share/tnd/abi.json) ----
    # Consumed by debian/postinst to gate the libtnd_paged_cuda.so dlopen check
    # against the box's torch (install / skip / fail), and by anyone scripting
    # which bundle a host needs. cxx11_abi is the resolved _tnd_abi (0/1); it is
    # always set by the time we reach here under TND_HAS_CUDA (TND_REQUIRE_TORCH),
    # but guard defensively for a JSON-valid value.
    if(DEFINED _tnd_abi AND (_tnd_abi STREQUAL "0" OR _tnd_abi STREQUAL "1"))
        set(_tnd_abi_json_val "${_tnd_abi}")
    else()
        set(_tnd_abi_json_val "1")
    endif()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tnd-abi.json"
"{
  \"abi_key\": \"${TND_ABI_KEY}\",
  \"torch_version\": \"${TND_ABI_TORCH_VERSION}\",
  \"cuda\": \"${TND_ABI_CUDA}\",
  \"cuda_build\": \"${_tnd_cuda_build}\",
  \"cxx11_abi\": ${_tnd_abi_json_val},
  \"cuda_archs\": \"${TND_CUDA_ARCHS_RESOLVED}\"
}
")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tnd-abi.json"
            DESTINATION ${CMAKE_INSTALL_DATADIR}/tnd RENAME abi.json)
    message(STATUS "ABI manifest: key=${TND_ABI_KEY} torch=${TND_ABI_TORCH_VERSION} cuda=${TND_ABI_CUDA} cxx11=${_tnd_abi_json_val}")
elseif(TND_HAS_CUDA AND TND_TORCHFREE)
    # Torch-free bundle: no libtnd_paged_cuda.so. abi.json is torch-AGNOSTIC
    # (torch_version="none") so debian/postinst installs on ANY torch, and
    # cxx11_abi=null since nothing here crosses the torch std::string boundary.
    # The generation ops live in the tnd._paged_cuda pybind module (installed
    # next to _paged_core).
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tnd-abi.json"
"{
  \"abi_key\": \"${TND_ABI_KEY}\",
  \"torch_version\": \"none\",
  \"cuda\": \"${TND_ABI_CUDA}\",
  \"cuda_build\": \"${_tnd_cuda_build}\",
  \"cxx11_abi\": null,
  \"cuda_archs\": \"${TND_CUDA_ARCHS_RESOLVED}\"
}
")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tnd-abi.json"
            DESTINATION ${CMAKE_INSTALL_DATADIR}/tnd RENAME abi.json)
    if(TARGET _paged_cuda)
        install(TARGETS _paged_cuda DESTINATION ${PYTHON_SITE_PACKAGES}/tnd)
    endif()
    message(STATUS "ABI manifest (torch-free): key=${TND_ABI_KEY} torch=none cuda=${TND_ABI_CUDA}")
endif()

# C++-native OpenAI server: ship libtnd_server.so (LIBDIR -> ldconfig) and the
# _tnd_server pybind module into the tnd package (next to _paged_core), so an
# installed/DEB system can run `python -m tnd.serve`. tnd_server only exists
# when pybind11 was found; tnd_server_core/_engine are static (folded in).
# PYTHON_SITE_PACKAGES is set in the pybind block above.
if(TARGET tnd_server)
    install(TARGETS tnd_server DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(TARGETS _tnd_server DESTINATION ${PYTHON_SITE_PACKAGES}/tnd)

    # systemd integration (Linux): the DEB ships a tnd-server.service unit so
    # `systemctl enable --now tnd-server` brings the server up (and on boot).
    # Bake the build's interpreter into ExecStart — the tnd package + modules
    # are Python-ABI-locked to it. conf -> /etc/tnd-server (a dpkg conffile,
    # see scripts/deb/conffiles, so operator edits survive upgrades).
    # The open-source export leaves scripts/systemd/ out: no unit, no conf.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
       AND NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/systemd/tnd-server.service.in)
        message(STATUS "Skipped: scripts/systemd/ not in this tree (no tnd-server.service, no /etc/tnd-server conf)")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(TND_SERVER_PYTHON "${Python_EXECUTABLE}")
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/systemd/tnd-server.service.in
            ${CMAKE_CURRENT_BINARY_DIR}/tnd-server.service @ONLY)
        install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tnd-server.service
                DESTINATION /lib/systemd/system)
        install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/scripts/systemd/tnd-server.conf
                DESTINATION /etc/tnd-server)
        # server_usage.md was relocated to old_docs/ by the docs-tree restructure
        # (#271); this install rule was not updated and broke .deb packaging
        # (cmake_install: file INSTALL cannot find docs/server_usage.md).
        # Follow-up (docs owners): migrate into docs/cpp_server/ and repoint here.
        # Guard with if(EXISTS) so a missing old_docs/ (e.g. after git clean -fd)
        # does not hard-fail the install (30725599824).
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/old_docs/server_usage.md)
            install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/old_docs/server_usage.md
                    DESTINATION ${CMAKE_INSTALL_DOCDIR})
        endif()
    endif()
endif()

install(DIRECTORY csrc/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tnd FILES_MATCHING PATTERN "*.h" PATTERN "*.cuh")

# tnd-enable / tnd-disable CLI shell scripts.
# Installed only on Linux (the LD_PRELOAD mechanism they manage is
# Linux-only). Land under /usr/bin so they pick up automatically. The
# .sh suffix is dropped on install — operators run `tnd-enable`, not
# `tnd-enable.sh`.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/tnd-enable.sh
            DESTINATION ${CMAKE_INSTALL_BINDIR}
            RENAME tnd-enable)
    install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/tnd-disable.sh
            DESTINATION ${CMAKE_INSTALL_BINDIR}
            RENAME tnd-disable)
    # Post-install verification TUI: `tnd-status` reports detected engines +
    # what the driver auto-wired. Stdlib-only; never imports torch/the engine.
    install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/tnd-status.py
            DESTINATION ${CMAKE_INSTALL_BINDIR}
            RENAME tnd-status)
    # vLLM venv detection helper — called from deb postinst to discover vLLM
    # in venvs/conda beyond system python3 and inject the .pth hook where safe.
    # Gated on tnd importability to avoid planting a crash landmine in isolated
    # venvs that can't see the system site-packages tnd package.
    # The open-source export leaves scripts/deb/ out.
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/tnd-vllm-detect.sh)
        install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/tnd-vllm-detect.sh
                DESTINATION /usr/lib/tnd/scripts
                RENAME tnd-vllm-detect.sh)
    else()
        message(STATUS "Skipped: scripts/deb/tnd-vllm-detect.sh not in this tree (not installed)")
    endif()
endif()

# =========================================================================
# CPack — DEB package
# =========================================================================
if(NOT DEFINED TND_VERSION OR TND_VERSION STREQUAL "" OR TND_VERSION STREQUAL "latest")
    set(TND_VERSION "0.0.0")
endif()

# dpkg strict versioning: package version must start with a digit.
# Strip leading 'v' if present (e.g. 'v2.2.0' -> '2.2.0').
string(REGEX REPLACE "^v" "" C_TND_VERSION "${TND_VERSION}")

set(CPACK_PACKAGE_NAME "tensor-native-driver")
set(CPACK_PACKAGE_VERSION "${C_TND_VERSION}")
set(CPACK_PACKAGE_VENDOR "TensorNative")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "TensorNativeDriver paged attention inference engine")
set(CPACK_PACKAGE_CONTACT "support@tensornative.ai")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://tensornative.ai")

# DEB-specific
set(CPACK_GENERATOR "DEB")
set(CPACK_DEBIAN_PACKAGE_MAINTAINER "TensorNative <support@tensornative.ai>")
set(CPACK_DEBIAN_PACKAGE_SECTION "libs")
set(CPACK_DEBIAN_PACKAGE_PRIORITY "optional")
set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "amd64")
# NOTE: must be a single CMake string. Passing multiple quoted args here
# makes set() build a list, which CPack serializes as `A;B;C`. The control
# file then contains `Depends: A, ;B, ;C` and dpkg refuses to install
# ("invalid package name ;libcudart12"). Keep it as ONE argument.
#
# Hard deps: only what stock Ubuntu/Debian can satisfy from a clean
# install. python3-dev is here because Triton's runtime JIT needs Python.h
# to compile cuda_utils.so on first forward pass — without it the model
# crashes inside fused_rmsnorm.
#
# CUDA runtime libs (libcudart, libcublas) are Recommends, not Depends:
# the postinst pip-installs torch from the cu124 wheel, which bundles
# its own cudart/cublas. Distro CUDA packages are only needed for users
# who run TND outside that Python torch process (e.g. linking against
# libtnd_paged_cuda.so from a custom C++ binary).
set(CPACK_DEBIAN_PACKAGE_DEPENDS "libc6 (>= 2.17), libstdc++6 (>= 9), python3 (>= 3.10), python3-pip, python3-dev | python3.10-dev | python3.11-dev | python3.12-dev, python3-yaml")
set(CPACK_DEBIAN_PACKAGE_RECOMMENDS "libcudart12 | libcudart-12-0 | libcudart-12-1 | libcudart-12-2 | libcudart-12-4 | libcudart-12-6 | libcudart-12-8, libcublas12 | libcublas-12-0 | libcublas-12-4, libnvinfer10 | libnvinfer8")
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)

# Maintainer scripts:
#   preinst  — on an upgrade, saves the installed TND_HOST so postinst keeps it.
#   postinst — installs pip deps + ldconfig.
#   prerm    — runs tnd-disable --system to strip /etc/ld.so.preload
#              entries BEFORE files disappear. Without this, removing
#              the package while the entry is active bricks the host.
#   postrm   — ldconfig refresh after files removed.
# The open-source export leaves scripts/deb/ out: the package then carries no
# maintainer scripts.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/postinst)
    set(CPACK_DEBIAN_PACKAGE_CONTROL_EXTRA
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/preinst;${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/postinst;${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/prerm;${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/postrm;${CMAKE_CURRENT_SOURCE_DIR}/scripts/deb/conffiles")
else()
    message(STATUS "Skipped: scripts/deb/ not in this tree (the DEB carries no maintainer scripts)")
endif()

# Put the .deb in the build directory root for easy discovery
set(CPACK_OUTPUT_FILE_PREFIX "${CMAKE_BINARY_DIR}")

include(CPack)

# =========================================================================
# Summary
# =========================================================================
message(STATUS "=== TensorNativeDriver Paged Attention Build ===")
message(STATUS "  CUDA:           ${TND_HAS_CUDA}")
message(STATUS "  FP8 KV cache:   ${TND_ENABLE_FP8}")
message(STATUS "  FP8 W8A8 GEMM:  ${TND_ENABLE_FP8_GEMM}")
message(STATUS "  INT8 W8A8 GEMM: ${TND_ENABLE_INT8_GEMM}")
message(STATUS "  Marlin W4A16:   ${TND_ENABLE_MARLIN_W4A16}")
message(STATUS "  TensorRT alloc: ${TND_HAS_TENSORRT}")
message(STATUS "  TRT plugins:    ${TND_BUILD_TRT_PLUGINS}")
message(STATUS "  Python:         ${Python_FOUND}")
message(STATUS "  pybind11:       ${pybind11_FOUND}")
message(STATUS "  Torch found:    ${Torch_FOUND}")
if(DEFINED TND_FORCED_CXX11_ABI)
    message(STATUS "  CXX11 ABI:      _GLIBCXX_USE_CXX11_ABI=${TND_FORCED_CXX11_ABI} (forced to match Torch)")
else()
    message(STATUS "  CXX11 ABI:      compiler default (no Torch boundary)")
endif()
message(STATUS "  Tests:          ${TND_BUILD_TESTS}")
message(STATUS "================================================")

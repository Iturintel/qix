// ============================================================================
// FP8 W8A8 GEMM via CUTLASS with a FUSED per-token x per-channel epilogue.
//
//   D[M,N] = a_scale[M] * ( w_scale[N] * (A_fp8[M,K] @ W_fp8[N,K]^T) ) + bias[N]
//
// Single-kernel replacement for the cuBLASLt path in fp8_gemm.cu: the vector
// scales + bias apply INSIDE the GEMM via a CUTLASS 2.x Epilogue Visitor Tree
// (Sm80EVT) on the fp32 accumulator, and D stores directly in the compute
// dtype -- no fp32 [M,N] HBM staging, no separate rescale kernel (cuBLASLt FP8
// scale pointers are per-TENSOR only). See docs/performance/
// 2026-07-07_fp8_w8a8_l4.md for why the staged cuBLASLt path was overhead-bound.
//
// Structure mirrors vLLM's proven csrc/quantization/cutlass_w8a8/scaled_mm_c2x
// (v0.6.3): OutputTileThreadLayout parameterized on the fp32 ACCUMULATOR
// (align 4, 1 epilogue stage); DefaultGemmWithVisitor with a float C/D slot
// (the VisitorAuxStore does the ElementD conversion); GemmUniversalAdapter +
// arch-guard subclass; StreamK swizzle; kGemmSplitKParallel + workspace. Ada
// e4m3 tensor cores, fast-accum. See specs/DESIGN_FP8_W8A8_WEIGHTS.md.
//
// ADDITIVE-ONLY (operator directive): torch_bindings registers a NEW op
// `tnd_paged.fp8_w8a8_linear_cutlass`. The shipped `fp8_w8a8_linear`,
// _Fp8Linear, and every core-engine/serve path are UNTOUCHED.
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/mma.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

// ---------------------------------------------------------------------------
// CUTLASS 4.5 (the tag CMakeLists auto-selects for CUDA>=13, since 3.5.1 does
// not compile under nvcc 13) widened the Sm90 epilogue visitor Arguments
// structs with extra op_N members, and injects -Werror=missing-field-
// initializers globally from its own subproject. The EVT aggregate initialisers
// below deliberately omit those members: they are STATELESS visitor-compute
// nodes, so omitting them value-initialises them, which is exactly the intended
// behaviour.
//
// A diagnostic pragma is used rather than a -Wno-error compile flag because
// CUTLASS's -Werror lands AFTER our target_compile_options on the host command
// line -- still failed with the CMake demotion demonstrably
// active ("CUTLASS 4.x: demoting missing-field-initializers" is in that log).
// A pragma is not subject to flag ordering. No-op under CUTLASS 3.5.1, where
// the structs have no extra members to omit.
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif


namespace {
using namespace cute;

// Arch guard: only emit device code for SM89+ (Ada FP8). Purpose is binary
// size when a TU is compiled for many arches; harmless on a single-arch build.
template <typename Kernel>
struct enable_sm89_plus : Kernel {
  template <typename... Args>
  CUTLASS_DEVICE static void invoke(Args&&... args) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 890
    Kernel::invoke(std::forward<Args>(args)...);
#endif
  }
};

using ElementAB = cutlass::float_e4m3_t;
using ElementAcc = float;
using TileShape = cutlass::gemm::GemmShape<128, 128, 64>;
using WarpShape = cutlass::gemm::GemmShape<64, 64, 64>;
using InstrShape = cutlass::gemm::GemmShape<16, 8, 32>;
static constexpr int kMainLoopStages = 5;   // vLLM sm89 fp8 default (opt-in smem via adapter)

template <typename ElementD>
struct Fp8Gemm {
  // Thread map is parameterized on the fp32 ACCUMULATOR (align 4, 1 epilogue
  // stage) -- NOT ElementD. This is the load-bearing detail.
  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      TileShape, WarpShape, float, 4, 1>;

  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  // a_scale[M]: per-token, column-vector broadcast (compile-time strides).
  using ScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, Stride<Int<1>, Int<0>, Int<0>>>;
  // w_scale[N] + bias[N]: per-channel, row-vector broadcast.
  using ScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, Stride<Int<0>, Int<1>, Int<0>>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, Stride<Int<0>, Int<1>, Int<0>>>;

  using Compute0 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using EVTCompute0 = cutlass::epilogue::threadblock::Sm80EVT<Compute0, ScaleB, Accum>;

  using Compute1 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiply_add, ElementD, float, cutlass::FloatRoundStyle::round_to_nearest>;
  // D_compute = ScaleA * (ScaleB * Accum) + Bias
  using EVTCompute = cutlass::epilogue::threadblock::Sm80EVT<Compute1, ScaleA, EVTCompute0, Bias>;

  using DStore = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementD, cutlass::FloatRoundStyle::round_to_nearest,
      Stride<int64_t, Int<1>, Int<0>>>;
  using EVTD = cutlass::epilogue::threadblock::Sm80EVT<DStore, EVTCompute>;

  using KernelInner = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementAB, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
      ElementAB, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
      float, cutlass::layout::RowMajor, 4,
      ElementAcc, float, cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm89,
      TileShape, WarpShape, InstrShape,
      EVTD,
      cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
      kMainLoopStages,
      cutlass::arch::OpMultiplyAddFastAccum,
      1 /* epilogue stages */>::GemmKernel;

  using KernelType = enable_sm89_plus<KernelInner>;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<KernelType>;
};

// Per-thread workspace (StreamK/SplitKParallel needs scratch); grow-on-demand.
// THREAD_LOCAL, not a process-static + mutex: a mutex would guard the alloc
// bookkeeping but NOT the buffer's use -- a concurrent grow (cudaFree+cudaMalloc)
// on another stream would free the buffer this stream's kernel is still reading
// (use-after-free). Serving drives one CUDA stream per worker thread, so a
// per-thread buffer removes the shared state entirely. (If a single thread ever
// launches this op on multiple concurrent streams, pass an explicit per-call
// workspace instead -- the vLLM torch::empty pattern.)
void* get_workspace(size_t n) {
  thread_local void* p = nullptr;
  thread_local size_t cap = 0;
  if (n > cap) {
    if (p) cudaFree(p);
    if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("fp8 cutlass workspace cudaMalloc failed");
    cap = n;
  }
  return p;
}

}  // namespace

namespace tnd {

// ----------------------------------------------------------------------------
// Host launcher (declared in torch_bindings.cpp).
//   a_fp8[M,K] e4m3 row-major, w_fp8[N,K] e4m3 row-major (== [K,N] col-major B),
//   a_scale[M] fp32, w_scale[N] fp32, bias_f32[N] fp32 (zeros when no bias),
//   out[M,N] ElementD_t row-major. ElementD_t in {__half,__nv_bfloat16}.
// ----------------------------------------------------------------------------
template <typename ElementD_t, typename ElementD_cutlass>
static void launch_impl(const uint8_t* a_fp8, const uint8_t* w_fp8,
                        const float* a_scale, const float* w_scale,
                        const float* bias_f32, ElementD_t* out,
                        int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  using G = Fp8Gemm<ElementD_cutlass>;
  cutlass::gemm::GemmCoord problem_size(static_cast<int>(M), static_cast<int>(N),
                                        static_cast<int>(K));
  const int64_t lda = K, ldb = K, ldc = N;

  typename G::DStore::Arguments d_args{
      reinterpret_cast<ElementD_cutlass*>(out),
      {ldc, cute::Int<1>{}, cute::Int<0>{}}};
  typename G::ScaleA::Arguments a_args{a_scale, float(0), {}};
  typename G::ScaleB::Arguments b_args{w_scale, float(0), {}};
  typename G::Bias::Arguments bias_args{bias_f32, float(0), {}};

  typename G::EVTCompute0::Arguments evt0_args{b_args};
  typename G::EVTCompute::Arguments evt_args{a_args, evt0_args, bias_args};
  typename G::EVTD::Arguments epilogue_args{evt_args, d_args};

  typename G::Op::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel,
      problem_size,
      /*batch_count=*/1,
      epilogue_args,
      reinterpret_cast<const ElementAB*>(a_fp8),
      reinterpret_cast<const ElementAB*>(w_fp8),
      /*ptr_C=*/nullptr, /*ptr_D=*/nullptr,
      /*batch_stride_A=*/int64_t(0), /*batch_stride_B=*/int64_t(0),
      /*batch_stride_C=*/int64_t(0), /*batch_stride_D=*/int64_t(0),
      lda, ldb, ldc, ldc};

  typename G::Op gemm_op;
  cutlass::Status status = gemm_op.can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "[tnd fp8_gemm_cutlass] can_implement failed: %s (M=%lld N=%lld K=%lld)\n",
                 cutlassGetStatusString(status), (long long)M, (long long)N, (long long)K);
    throw std::runtime_error("CUTLASS FP8 GEMM cannot implement this problem (K%16!=0 / alignment / smem)");
  }
  const size_t ws = gemm_op.get_workspace_size(args);
  void* wsp = ws ? get_workspace(ws) : nullptr;
  status = gemm_op(args, wsp, stream);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "[tnd fp8_gemm_cutlass] launch failed: %s\n", cutlassGetStatusString(status));
    throw std::runtime_error("CUTLASS FP8 GEMM launch failed");
  }
}

template <typename scalar_t>
void launch_fp8_w8a8_gemm_cutlass_impl(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, scalar_t* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream);

template <>
void launch_fp8_w8a8_gemm_cutlass_impl<__half>(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __half* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  launch_impl<__half, cutlass::half_t>(a_fp8, w_fp8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

template <>
void launch_fp8_w8a8_gemm_cutlass_impl<__nv_bfloat16>(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __nv_bfloat16* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  launch_impl<__nv_bfloat16, cutlass::bfloat16_t>(a_fp8, w_fp8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

}  // namespace tnd

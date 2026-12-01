// ATen-only (no torch/extension.h|torch/torch.h): this .cu compiles into the
// pure-CUDA tnd_paged_cuda target which has NO Python include dirs; a torch/
// umbrella pulls Python.h and breaks nvcc. at:: (ATen/ATen.h) covers all uses.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <optional>
#include <cstdio>
#include <stdexcept>
#include <atomic>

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


// ----------------------------------------------------------------------------
// External launchers from int8_quant_kernels.cu
// ----------------------------------------------------------------------------
extern void launch_int8_quantize_rows_f32(const float* src, int8_t* dst, float* scales, int64_t rows, int64_t k, cudaStream_t stream);
extern void launch_int8_quantize_rows_f16(const __half* src, int8_t* dst, float* scales, int64_t rows, int64_t k, cudaStream_t stream);
extern void launch_int8_quantize_rows_bf16(const __nv_bfloat16* src, int8_t* dst, float* scales, int64_t rows, int64_t k, cudaStream_t stream);

extern void launch_int8_dequant_rows_f16(const int8_t* src, const float* scales, __half* dst, int64_t rows, int64_t k, cudaStream_t stream);
extern void launch_int8_dequant_rows_bf16(const int8_t* src, const float* scales, __nv_bfloat16* dst, int64_t rows, int64_t k, cudaStream_t stream);

namespace {
using namespace cute;

template <typename Kernel>
struct enable_sm80_plus : Kernel {
  template <typename... Args>
  CUTLASS_DEVICE static void invoke(Args&&... args) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 800
    Kernel::invoke(std::forward<Args>(args)...);
#endif
  }
};

using ElementAB = int8_t;
using ElementAcc = int32_t;
using InstrShape = cutlass::gemm::GemmShape<16, 8, 32>;
static constexpr int kMainLoopStages = 5;

template <typename ElementD, typename TileShape, typename WarpShape>
struct Int8Gemm {
  using OutputTileThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<
      TileShape, WarpShape, float, 4, 1>;

  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  
  // x_scale[M]: per-token, column-vector broadcast
  using ScaleA = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, float, Stride<Int<1>, Int<0>, Int<0>>>;
  
  // w_scale[N]: per-channel, row-vector broadcast
  using ScaleB = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, float, Stride<Int<0>, Int<1>, Int<0>>>;
  
  // bias[N]: per-channel, row-vector broadcast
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
      cutlass::arch::Sm80,
      TileShape, WarpShape, InstrShape,
      EVTD,
      cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
      kMainLoopStages,
      cutlass::arch::OpMultiplyAddSaturate,
      1 /* epilogue stages */>::GemmKernel;

  using KernelType = enable_sm80_plus<KernelInner>;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<KernelType>;
};

void* get_workspace(size_t n) {
  thread_local void* p = nullptr;
  thread_local size_t cap = 0;
  if (n > cap) {
    if (p) cudaFree(p);
    if (cudaMalloc(&p, n) != cudaSuccess) throw std::runtime_error("int8 cutlass workspace cudaMalloc failed");
    cap = n;
  }
  return p;
}

// Persistent per-thread zero-bias vector for the absent-bias case. The EVT
// epilogue always fetches a Bias row-broadcast source, so an absent bias needs
// a zero vector; allocating one per call (at::zeros({N})) is pure hot-path
// overhead on the decode step. A pool-managed thread_local tensor is grown once
// (during warmup, before CUDA-graph capture) and reused thereafter, so the
// captured pointer stays stable across graph replays. Keyed by TensorOptions so
// fp16/bf16 host models sharing one process each get a correctly-placed buffer.
const float* get_zero_bias(int64_t n, const at::TensorOptions& opts) {
  thread_local at::Tensor z;
  if (!z.defined() || z.numel() < n || z.device() != opts.device()) {
    z = at::zeros({n}, opts.dtype(at::kFloat));
  }
  return z.data_ptr<float>();
}

bool tnd_int8_tc_supported() {
  static int cached_supported = -1;
  if (cached_supported != -1) {
    return cached_supported == 1;
  }
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cached_supported = 0;
    return false;
  }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    cached_supported = 0;
    return false;
  }
  cached_supported = (prop.major >= 8) ? 1 : 0;
  return cached_supported == 1;
}

// Latched per-process kill-switch for the CUTLASS INT8 W8A8 path. Set the first
// time a launch fails on this device (e.g. an Sm80 tensor-op kernel with no
// compatible device image on the running arch, which surfaces as
// cutlass::Status::kErrorInternal from GemmUniversalBase's post-launch
// cudaGetLastError check). Once latched, int8_w8a8_linear_torch routes every
// subsequent call straight to the high-precision dequant fallback so the engine
// keeps serving instead of crashing the EngineCore, and so CUDA-graph capture
// sees a single deterministic code path.
std::atomic<bool> g_int8_cutlass_disabled{false};

// Returns true on a successful launch, false on any recoverable CUTLASS failure
// (can_implement rejection or launch error). Hard, non-recoverable faults
// (workspace OOM, device query failure) still throw.
template <typename GemmType, typename ElementD_cutlass>
static bool launch_gemm_config(const int8_t* a_s8, const int8_t* w_s8,
                               const float* a_scale, const float* w_scale,
                               const float* bias_f32, ElementD_cutlass* out,
                               int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  using G = GemmType;
  cutlass::gemm::GemmCoord problem_size(static_cast<int>(M), static_cast<int>(N),
                                        static_cast<int>(K));
  const int64_t lda = K, ldb = K, ldc = N;

  // Mode choice is EMPIRICAL (spec DESIGN_INT8_DECODE_LAUNCH_OVERHEAD, H1
  // falsified on A100 2026-07-10): kGemmSplitKParallel + StreamK swizzle beats
  // plain kGemm at EVERY M (e.g. M=120 wide: 1.36x -> 1.07x when switched to
  // kGemm). StreamK's work-stealing decomposition is what fills 108 SMs at
  // decode-sized M; do NOT "optimize" this to kGemm without re-measuring.
  const auto gemm_mode = cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel;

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
      gemm_mode,
      problem_size,
      /*batch_count=*/1,
      epilogue_args,
      reinterpret_cast<const ElementAB*>(a_s8),
      reinterpret_cast<const ElementAB*>(w_s8),
      /*ptr_C=*/nullptr, /*ptr_D=*/nullptr,
      /*batch_stride_A=*/int64_t(0), /*batch_stride_B=*/int64_t(0),
      /*batch_stride_C=*/int64_t(0), /*batch_stride_D=*/int64_t(0),
      lda, ldb, ldc, ldc};

  typename G::Op gemm_op;
  cutlass::Status status = gemm_op.can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    std::fprintf(stderr, "[tnd int8_gemm_cutlass] can_implement failed: %s (M=%lld N=%lld K=%lld)\n",
                 cutlassGetStatusString(status), (long long)M, (long long)N, (long long)K);
    return false;
  }
  const size_t ws = gemm_op.get_workspace_size(args);
  void* wsp = ws ? get_workspace(ws) : nullptr;
  status = gemm_op(args, wsp, stream);
  if (status != cutlass::Status::kSuccess) {
    // Drain the sticky CUDA error so it is not inherited by the next launch on
    // this stream, and surface the true underlying cause (kErrorInternal from
    // CUTLASS is opaque; the CUDA string tells us image/launch vs. config).
    cudaError_t cerr = cudaGetLastError();
    std::fprintf(stderr,
                 "[tnd int8_gemm_cutlass] launch failed: %s (cuda=%s, M=%lld N=%lld K=%lld)\n",
                 cutlassGetStatusString(status), cudaGetErrorString(cerr),
                 (long long)M, (long long)N, (long long)K);
    return false;
  }
  return true;
}

template <typename Gemm, typename FallbackGemm, typename ElementD_cutlass>
static bool launch_gemm_caller(const int8_t* a_s8, const int8_t* w_s8,
                               const float* a_scale, const float* w_scale,
                               const float* bias_f32, ElementD_cutlass* out,
                               int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  static int cached_max_smem = -1;
  if (cached_max_smem == -1) {
    int dev;
    if (cudaGetDevice(&dev) != cudaSuccess) throw std::runtime_error("cudaGetDevice failed");
    int max_smem;
    if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
      throw std::runtime_error("cudaDeviceGetAttribute failed");
    }
    cached_max_smem = max_smem;
  }
  
  size_t const gemm_shared_mem_size = sizeof(typename Gemm::KernelType::SharedStorage);
  
  if (gemm_shared_mem_size <= static_cast<size_t>(cached_max_smem)) {
    return launch_gemm_config<Gemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
  } else {
    return launch_gemm_config<FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
  }
}

inline uint32_t next_pow_2(uint32_t n) {
  if (n <= 1) return 1;
  uint32_t v = n - 1;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1;
}

template <typename ElementD_t, typename ElementD_cutlass>
static bool launch_impl(const int8_t* a_s8, const int8_t* w_s8,
                        const float* a_scale, const float* w_scale,
                        const float* bias_f32, ElementD_t* out,
                        int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  using GemmDefault = Int8Gemm<ElementD_cutlass, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>>;
  using GemmM64 = Int8Gemm<ElementD_cutlass, cutlass::gemm::GemmShape<64, 128, 128>, cutlass::gemm::GemmShape<64, 64, 64>>;
  using GemmM32 = Int8Gemm<ElementD_cutlass, cutlass::gemm::GemmShape<32, 64, 128>, cutlass::gemm::GemmShape<32, 64, 64>>;
  using GemmM16 = Int8Gemm<ElementD_cutlass, cutlass::gemm::GemmShape<16, 64, 128>, cutlass::gemm::GemmShape<16, 64, 64>>;
  
  using FallbackGemm = GemmM32;

  uint32_t mp2 = std::max<uint32_t>(16, next_pow_2(static_cast<uint32_t>(M)));
  auto* out_cutlass = reinterpret_cast<ElementD_cutlass*>(out);

  if (mp2 <= 16) {
    return launch_gemm_caller<GemmM16, FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out_cutlass, M, N, K, stream);
  } else if (mp2 <= 32) {
    return launch_gemm_caller<GemmM32, FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out_cutlass, M, N, K, stream);
  } else if (mp2 <= 64) {
    return launch_gemm_caller<GemmM64, FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out_cutlass, M, N, K, stream);
  } else if (mp2 <= 128) {
    if (N < 8192) {
      return launch_gemm_caller<GemmM64, FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out_cutlass, M, N, K, stream);
    } else {
      return launch_gemm_caller<GemmDefault, FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out_cutlass, M, N, K, stream);
    }
  } else {
    return launch_gemm_caller<GemmDefault, FallbackGemm, ElementD_cutlass>(a_s8, w_s8, a_scale, w_scale, bias_f32, out_cutlass, M, N, K, stream);
  }
}

template <typename scalar_t>
bool launch_int8_w8a8_gemm_cutlass_impl(
    const int8_t* a_s8, const int8_t* w_s8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, scalar_t* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream);

template <>
bool launch_int8_w8a8_gemm_cutlass_impl<__half>(
    const int8_t* a_s8, const int8_t* w_s8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __half* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  return launch_impl<__half, cutlass::half_t>(a_s8, w_s8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

template <>
bool launch_int8_w8a8_gemm_cutlass_impl<__nv_bfloat16>(
    const int8_t* a_s8, const int8_t* w_s8,
    const float* a_scale, const float* w_scale,
    const float* bias_f32, __nv_bfloat16* out,
    int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
  return launch_impl<__nv_bfloat16, cutlass::bfloat16_t>(a_s8, w_s8, a_scale, w_scale, bias_f32, out, M, N, K, stream);
}

} // namespace

// ----------------------------------------------------------------------------
// Host wrappers
// ----------------------------------------------------------------------------

extern "C" void engage_mark_int8_w8a8();

// The host wrappers MUST live in namespace tnd: csrc/torch_bindings.cpp wraps
// its entire body (declarations + TORCH_LIBRARY impls) in `namespace tnd`, so
// the .so links against tnd::int8_* symbols. A global-scope definition here
// compiles AND links (shared libs tolerate undefined symbols) but explodes at
// dlopen with "undefined symbol: _ZN3tnd..." — caught by the release verify
// step.
namespace tnd {

// Weight-only-dequant (W8A16) fallback: dequantize the ALREADY-QUANTIZED W8
// (int8) weights back to fp16/bf16 and run the stock at::linear. This is the
// path used on non-Sm80+ GPUs AND when the CUTLASS INT8 kernel has been
// latched off after a launch failure. Activations are full-precision, but the
// weights carry the int8 quantization error — this does NOT restore the
// original unquantized fp16 weights, so it is NOT numerically exact versus the
// fp16 model. It preserves W8 weight accuracy at the cost of the INT8
// throughput win.
static at::Tensor int8_w8a8_linear_dequant_fallback(
    at::Tensor x_c, at::Tensor w_s8, at::Tensor w_scale,
    std::optional<at::Tensor> bias, int64_t N, int64_t K,
    c10::cuda::CUDAStream stream) {
  auto w_hp = at::empty({N, K}, x_c.options());
  if (x_c.scalar_type() == at::kHalf) {
    launch_int8_dequant_rows_f16(w_s8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                                 reinterpret_cast<__half*>(w_hp.data_ptr<at::Half>()), N, K, stream);
  } else {
    launch_int8_dequant_rows_bf16(w_s8.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                                  reinterpret_cast<__nv_bfloat16*>(w_hp.data_ptr<at::BFloat16>()), N, K, stream);
  }
  return at::linear(x_c, w_hp, bias.has_value() ? bias.value() : at::Tensor());
}

std::vector<at::Tensor> int8_quantize_rows_torch(at::Tensor src) {
  TORCH_CHECK(src.is_cuda(), "int8_quantize_rows: src must be CUDA");
  auto s = src.contiguous();
  int64_t k = s.size(s.dim() - 1);
  int64_t rows = s.numel() / k;
  auto q = at::empty(s.sizes(), at::dtype(at::kChar).device(s.device()));
  auto scales = at::empty({rows}, at::dtype(at::kFloat).device(s.device()));
  auto stream = at::cuda::getCurrentCUDAStream();
  int8_t* qp = q.data_ptr<int8_t>();
  float* sp = scales.data_ptr<float>();
  switch (s.scalar_type()) {
    case at::kFloat:
      launch_int8_quantize_rows_f32(s.data_ptr<float>(), qp, sp, rows, k, stream); break;
    case at::kHalf:
      launch_int8_quantize_rows_f16(reinterpret_cast<const __half*>(s.data_ptr<at::Half>()), qp, sp, rows, k, stream); break;
    case at::kBFloat16:
      launch_int8_quantize_rows_bf16(reinterpret_cast<const __nv_bfloat16*>(s.data_ptr<at::BFloat16>()), qp, sp, rows, k, stream); break;
    default:
      TORCH_CHECK(false, "int8_quantize_rows: dtype must be f32/f16/bf16");
  }
  return {q, scales};
}

at::Tensor int8_w8a8_linear_torch(
    at::Tensor x,
    at::Tensor w_s8,
    at::Tensor w_scale,
    std::optional<at::Tensor> bias) {
  engage_mark_int8_w8a8();

  TORCH_CHECK(x.is_cuda(), "int8_w8a8_linear: x must be CUDA");
  TORCH_CHECK(w_s8.is_cuda(), "int8_w8a8_linear: w_s8 must be CUDA");
  TORCH_CHECK(w_scale.is_cuda(), "int8_w8a8_linear: w_scale must be CUDA");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
              "int8_w8a8_linear: x must be fp16/bf16");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const int64_t N = w_s8.size(0);
  const int64_t K = w_s8.size(1);
  auto x_c = x.contiguous();
  const int64_t M = x_c.numel() / K;

  std::vector<int64_t> out_shape(x_c.sizes().vec());
  out_shape.back() = N;

  auto stream = at::cuda::getCurrentCUDAStream();

  // Check GPU support — non-Sm80+ GPUs go straight to the dequant fallback.
  if (!tnd_int8_tc_supported()) {
    return int8_w8a8_linear_dequant_fallback(x_c, w_s8, w_scale, bias, N, K, stream);
  }

  // If a prior CUTLASS launch failed on this process, the latch is set and we
  // route every subsequent call to the dequant fallback. This prevents the
  // EngineCore crash (the INT8 path threw, killing profile_run and the server)
  // while preserving W8 weight accuracy (W8A16: the dequantized int8 weights
  // keep their quantization error; the original fp16 weights are not restored).
  // The latch is per-process and never resets: a failed kernel will not succeed
  // on retry.
  if (g_int8_cutlass_disabled.load(std::memory_order_relaxed)) {
    return int8_w8a8_linear_dequant_fallback(x_c, w_s8, w_scale, bias, N, K, stream);
  }

  // Quantize activations
  auto quant = int8_quantize_rows_torch(x_c.view({M, K}));
  auto x_q = quant[0];
  auto x_scale = quant[1];

  // Bias in fp32 for the EVT compute stage. Avoid per-call allocation/conversion
  // on the hot path: a caller that pre-caches an fp32 bias (the trt_accel wedge
  // does) passes it through untouched; a non-fp32 bias is converted once by the
  // caller's cache, or here as a fallback for callers that don't; an absent bias
  // reuses a persistent per-thread zero vector (see get_zero_bias). This keeps
  // the op CUDA-graph-capture-clean (no growing allocation inside replay).
  const float* bias_ptr;
  at::Tensor bias_f32_holder;  // keeps a converted tensor alive if needed
  if (bias.has_value()) {
    if (bias.value().scalar_type() == at::kFloat && bias.value().is_contiguous()) {
      bias_ptr = bias.value().data_ptr<float>();
    } else {
      bias_f32_holder = bias.value().to(at::kFloat);
      bias_ptr = bias_f32_holder.data_ptr<float>();
    }
  } else {
    bias_ptr = get_zero_bias(N, x.options());
  }

  auto out = at::empty({M, N}, x.options());
  const int8_t* ap = x_q.data_ptr<int8_t>();
  const int8_t* wp = w_s8.data_ptr<int8_t>();

  bool launch_ok = false;
  if (x.scalar_type() == at::kHalf) {
    launch_ok = launch_int8_w8a8_gemm_cutlass_impl<__half>(ap, wp,
        x_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
        bias_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), M, N, K, stream);
  } else {
    launch_ok = launch_int8_w8a8_gemm_cutlass_impl<__nv_bfloat16>(ap, wp,
        x_scale.data_ptr<float>(), w_scale.data_ptr<float>(),
        bias_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, N, K, stream);
  }

  if (!launch_ok) {
    // Latch off the CUTLASS path for the rest of this process and fall back to
    // high-precision dequant. This single failure point (typically the
    // profile_run dummy at large M) would otherwise crash EngineCore and take
    // down the entire server.
    g_int8_cutlass_disabled.store(true, std::memory_order_relaxed);
    std::fprintf(stderr,
                 "[tnd int8_w8a8_linear] CUTLASS launch failed — latched to dequant fallback for this process. "
                 "Subsequent int8_w8a8_linear calls will use at::linear on dequantized int8 weights (W8A16: full-precision compute, weight-quantization error retained, no throughput win).\n");
    return int8_w8a8_linear_dequant_fallback(x_c, w_s8, w_scale, bias, N, K, stream);
  }

  return out.view(out_shape);
}

} // namespace tnd

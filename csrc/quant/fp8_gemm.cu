// ============================================================================
// FP8 W8A8 GEMM — fully-owned C++/CUDA core (no at::_scaled_mm dependency).
//
// out[M,N] = (A_fp8[M,K] * a_scale[M]) @ (W_fp8[N,K] * w_scale[N])^T + bias[N]
//
// Mechanism (SM89+/SM90 FP8 tensor cores):
//   1. cuBLASLt FP8 matmul, UNSCALED, fp32 accumulate -> D_fp32[M,N].
//      (cuBLASLt FP8 scale-pointers are per-TENSOR only; we need per-token x
//      per-channel, which factorizes exactly as a_scale[m]*w_scale[n], so we
//      apply it in the epilogue instead — mathematically identical, fully owned.)
//   2. rescale epilogue kernel: out[m,n] = D_fp32[m,n]*a_scale[m]*w_scale[n] (+ bias[n]).
//
// cuBLASLt FP8 requires the "TN" form: op(A)=T, op(B)=N, both operands row-major
// [., K] with K the contiguous (lda/ldb = K) dimension — exactly A_fp8[M,K] and
// W_fp8[N,K] as stored. Column-major-D convention: we compute D = W_fp8 @ A_fp8^T
// as an [N,M] col-major buffer == [M,N] row-major, so the natural row-major
// out[M,N] falls out with no transpose.
//
// < SM89 (A100/SM80): NO FP8 tensor cores -> the caller uses the dequant path
// (dequant W_fp8 -> compute dtype, cuBLAS fp16 GEMM). This file's matmul is only
// invoked when tnd_fp8_tc_supported() is true. See specs/DESIGN_FP8_W8A8_WEIGHTS.md.
// ============================================================================

#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <mutex>
#include <unordered_map>

namespace {

// Explicit scalar conversions: torch builds pass -D__CUDA_NO_HALF_CONVERSIONS__
// (and the bf16 twin), which disables implicit __half/__nv_bfloat16 <-> float
// casts, so static_cast is a compile error. Use the intrinsics directly.
template <typename scalar_t>
__device__ __forceinline__ float tnd_to_float(scalar_t v);
template <>
__device__ __forceinline__ float tnd_to_float<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float tnd_to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename scalar_t>
__device__ __forceinline__ scalar_t tnd_from_float(float v);
template <>
__device__ __forceinline__ __half tnd_from_float<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 tnd_from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

#define TND_CUBLAS_CHECK(expr)                                                  \
  do {                                                                          \
    cublasStatus_t _s = (expr);                                                 \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                          \
      std::fprintf(stderr, "[tnd fp8_gemm] cuBLASLt error %d at %s:%d\n",       \
                   static_cast<int>(_s), __FILE__, __LINE__);                   \
      throw std::runtime_error("cuBLASLt FP8 matmul failed");                   \
    }                                                                           \
  } while (0)

// out[m,n] = acc[m,n] * a_scale[m] * w_scale[n] (+ bias[n]); cast to scalar_t.
template <typename scalar_t>
__global__ void fp8_rescale_bias_kernel(
    const float* __restrict__ acc,     // [M, N] fp32 (cuBLASLt output)
    const float* __restrict__ a_scale, // [M]
    const float* __restrict__ w_scale, // [N]
    const scalar_t* __restrict__ bias, // [N] or null
    scalar_t* __restrict__ out,        // [M, N]
    int64_t M, int64_t N) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t total = M * N;
  if (idx >= total) return;
  const int64_t m = idx / N;
  const int64_t n = idx % N;
  float v = acc[idx] * a_scale[m] * w_scale[n];
  if (bias != nullptr) v += tnd_to_float<scalar_t>(bias[n]);
  out[idx] = tnd_from_float<scalar_t>(v);
}

// One handle per process (cuBLASLt handles are thread-safe for matmul).
cublasLtHandle_t g_lt_handle = nullptr;
cublasLtHandle_t lt_handle() {
  if (g_lt_handle == nullptr) {
    if (cublasLtCreate(&g_lt_handle) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("cublasLtCreate failed");
    }
  }
  return g_lt_handle;
}

// -----------------------------------------------------------------------------
// Plan cache. cublasLtMatmulAlgoGetHeuristic costs ~0.5-1 ms on the HOST per
// query - benchmarked as a flat 1.05 ms floor on every op call on L4, drowning
// every GEMM below M~2048. Serving replays a handful of (M,N,K) shapes, so we
// build the descriptor/layouts/algo ONCE per shape and reuse (same practice as
// vLLM/TRT-LLM). Descriptors are never destroyed - the set of shapes is small
// and process-lifetime. Numerics are unchanged: the cached algo is exactly the
// heuristic's first pick for that shape.
// -----------------------------------------------------------------------------
struct Fp8Plan {
  cublasLtMatmulDesc_t op_desc;
  cublasLtMatrixLayout_t a_layout;  // W [N,K] row-major described as [K,N] col-major
  cublasLtMatrixLayout_t b_layout;  // A [M,K] row-major described as [K,M] col-major
  cublasLtMatrixLayout_t d_layout;  // D [N,M] col-major == [M,N] row-major
  cublasLtMatmulAlgo_t algo;
};

struct PlanKey {
  int64_t m, n, k;
  bool operator==(const PlanKey& o) const { return m == o.m && n == o.n && k == o.k; }
};
struct PlanKeyHash {
  size_t operator()(const PlanKey& p) const {
    size_t h = std::hash<int64_t>()(p.m);
    h = h * 1315423911u ^ std::hash<int64_t>()(p.n);
    h = h * 1315423911u ^ std::hash<int64_t>()(p.k);
    return h;
  }
};

std::mutex g_plan_mu;
std::unordered_map<PlanKey, Fp8Plan, PlanKeyHash> g_plan_cache;

const Fp8Plan& get_or_build_plan(int64_t M, int64_t N, int64_t K, size_t workspace_bytes) {
  std::lock_guard<std::mutex> lock(g_plan_mu);
  PlanKey key{M, N, K};
  auto it = g_plan_cache.find(key);
  if (it != g_plan_cache.end()) return it->second;

  Fp8Plan p{};
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  TND_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  TND_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
  TND_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
  TND_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_layout, CUDA_R_8F_E4M3, K, N, K));
  TND_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_layout, CUDA_R_8F_E4M3, K, M, K));
  TND_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.d_layout, CUDA_R_32F, N, M, N));

  cublasLtMatmulPreference_t pref = nullptr;
  TND_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  TND_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &workspace_bytes, sizeof(workspace_bytes)));
  cublasLtMatmulHeuristicResult_t heuristic{};
  int returned = 0;
  cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
      lt_handle(), p.op_desc, p.a_layout, p.b_layout, p.d_layout, p.d_layout,
      pref, 1, &heuristic, &returned);
  cublasLtMatmulPreferenceDestroy(pref);
  if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
    cublasLtMatrixLayoutDestroy(p.a_layout);
    cublasLtMatrixLayoutDestroy(p.b_layout);
    cublasLtMatrixLayoutDestroy(p.d_layout);
    cublasLtMatmulDescDestroy(p.op_desc);
    throw std::runtime_error("no cuBLASLt FP8 algo (arch lacks FP8 TC or K%16!=0)");
  }
  p.algo = heuristic.algo;
  auto res = g_plan_cache.emplace(key, p);
  return res.first->second;
}

}  // namespace

namespace tnd {

// ----------------------------------------------------------------------------
// launch_fp8_w8a8_gemm — the FP8 tensor-core matmul + rescale epilogue.
//   a_fp8 : [M, K] e4m3 (row-major, ld = K)
//   w_fp8 : [N, K] e4m3 (row-major, ld = K)  -- the [out, in] weight, as stored
//   a_scale[M], w_scale[N] : fp32 row/channel scales
//   bias  : [N] scalar_t or null
//   out   : [M, N] scalar_t (row-major)
//   workspace : caller-provided scratch (>= ws_bytes); ws_bytes queried once.
// Declared in torch_bindings.cpp; scalar_t ∈ {__half, __nv_bfloat16}.
// ----------------------------------------------------------------------------
template <typename scalar_t>
void launch_fp8_w8a8_gemm_impl(
    const uint8_t* a_fp8, const uint8_t* w_fp8,
    const float* a_scale, const float* w_scale,
    const scalar_t* bias, scalar_t* out,
    float* acc,               // [M, N] fp32 scratch for the cuBLASLt D
    void* workspace, size_t workspace_bytes,
    int64_t M, int64_t N, int64_t K,
    cudaDataType_t out_cuda_dtype,
    cudaStream_t stream) {
  // Descriptor/layout/algo resolved ONCE per (M,N,K) via the plan cache - the
  // per-call heuristic query benchmarked as a flat ~1 ms host-side floor.
  // Geometry: matmul(A=W_fp8, B=A_fp8), transa=T, transb=N; D = [N,M]
  // col-major which aliases [M,N] row-major. lda=ldb=K, ldd=N.
  const Fp8Plan& plan = get_or_build_plan(M, N, K, workspace_bytes);

  const float alpha = 1.0f, beta = 0.0f;
  TND_CUBLAS_CHECK(cublasLtMatmul(
      lt_handle(), plan.op_desc, &alpha,
      w_fp8, plan.a_layout,      // A = W
      a_fp8, plan.b_layout,      // B = activations
      &beta,
      acc, plan.d_layout,        // C (unused, beta=0)
      acc, plan.d_layout,        // D = [N,M] col-major == [M,N] row-major
      &plan.algo, workspace, workspace_bytes, stream));

  // Rescale + bias epilogue over [M, N]. acc is row-major [M,N] (D col-major
  // [N,M] has the same byte layout as row-major [M,N]).
  const int64_t total = M * N;
  const int block = 256;
  const int64_t grid = (total + block - 1) / block;
  fp8_rescale_bias_kernel<scalar_t><<<static_cast<unsigned int>(grid), block, 0, stream>>>(
      acc, a_scale, w_scale, bias, out, M, N);
  (void)out_cuda_dtype;
}

// Query the workspace cuBLASLt wants (fixed 32 MiB is ample for these shapes).
size_t tnd_fp8_gemm_workspace_bytes() { return size_t(32) * 1024 * 1024; }

// Explicit instantiations for the two compute dtypes.
template void launch_fp8_w8a8_gemm_impl<__half>(
    const uint8_t*, const uint8_t*, const float*, const float*, const __half*,
    __half*, float*, void*, size_t, int64_t, int64_t, int64_t, cudaDataType_t, cudaStream_t);
template void launch_fp8_w8a8_gemm_impl<__nv_bfloat16>(
    const uint8_t*, const uint8_t*, const float*, const float*, const __nv_bfloat16*,
    __nv_bfloat16*, float*, void*, size_t, int64_t, int64_t, int64_t, cudaDataType_t, cudaStream_t);

}  // namespace tnd

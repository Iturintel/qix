// CUDA RMSNorm and fused residual-add + RMSNorm.
//
// One block per row. Pass 1 sums the squares of the row. A block reduce turns
// the partial sums into one rstd. Pass 2 writes the row. A row is read twice,
// and the second read hits L2 for any row that fits it.
//
// The arithmetic is the Triton kernels' arithmetic, in the same order:
//   rstd = 1.0f / sqrtf(sum(v * v) / n_cols + eps)
//   out  = (v * rstd) * w
// so the CUDA kernels differ from the old Triton ones only in the order the
// squares are added.

#include "csrc/norm/rmsnorm.h"

#include <climits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace tnd {
namespace norm {
namespace {

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ float from_float<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

// Sum of `v` over the block. The result is valid in thread 0 only.
// blockDim.x MUST be a multiple of 32 and at most 1024.
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  if (lane == 0) {
    warp_sums[warp] = v;
  }
  __syncthreads();
  const int n_warps = blockDim.x >> 5;
  v = (threadIdx.x < n_warps) ? warp_sums[threadIdx.x] : 0.0f;
  if (warp == 0) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
  }
  return v;
}

template <typename TX, typename TW>
__global__ void rmsnorm_kernel(const TX *x, const TW *w, TW *y, int n_cols,
                               float eps) {
  const int64_t base = static_cast<int64_t>(blockIdx.x) * n_cols;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    const float v = to_float(x[base + i]);
    sum_sq += v * v;
  }
  sum_sq = block_sum(sum_sq);
  __shared__ float s_rstd;
  if (threadIdx.x == 0) {
    s_rstd = 1.0f / sqrtf(sum_sq / static_cast<float>(n_cols) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    const float v = to_float(x[base + i]);
    y[base + i] = from_float<TW>((v * rstd) * to_float(w[i]));
  }
}

// `out` may alias `x` and `r_out` may alias `r`: each thread reads index i of
// both inputs before it writes index i of either output, and pass 1 writes
// nothing.
template <typename TX, typename TW>
__global__ void fused_add_rmsnorm_kernel(const TX *x, const TX *r, const TW *w,
                                         TX *out, TX *r_out, int n_cols,
                                         float eps) {
  const int64_t base = static_cast<int64_t>(blockIdx.x) * n_cols;
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    const float s = to_float(x[base + i]) + to_float(r[base + i]);
    sum_sq += s * s;
  }
  sum_sq = block_sum(sum_sq);
  __shared__ float s_rstd;
  if (threadIdx.x == 0) {
    s_rstd = 1.0f / sqrtf(sum_sq / static_cast<float>(n_cols) + eps);
  }
  __syncthreads();
  const float rstd = s_rstd;
  for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
    const float s = to_float(x[base + i]) + to_float(r[base + i]);
    r_out[base + i] = from_float<TX>(s);
    out[base + i] = from_float<TX>((s * rstd) * to_float(w[i]));
  }
}

// Shared argument check. Returns cudaSuccess when the launch should go ahead and
// sets `skip` when there is nothing to launch.
cudaError_t check_launch(int64_t n_rows, int n_cols, bool have_ptrs,
                         bool *skip) {
  *skip = false;
  if (n_cols <= 0 || n_rows < 0 || n_rows > INT_MAX) {
    return cudaErrorInvalidValue;
  }
  if (n_rows == 0) {
    *skip = true;
    return cudaSuccess;
  }
  return have_ptrs ? cudaSuccess : cudaErrorInvalidValue;
}

template <typename TX, typename TW>
cudaError_t run_rmsnorm(const void *x, const void *w, void *y, int64_t n_rows,
                        int n_cols, float eps, cudaStream_t stream) {
  const int threads = rmsnorm_block_threads(n_cols);
  rmsnorm_kernel<TX, TW><<<static_cast<unsigned int>(n_rows), threads, 0,
                           stream>>>(static_cast<const TX *>(x),
                                     static_cast<const TW *>(w),
                                     static_cast<TW *>(y), n_cols, eps);
  return cudaGetLastError();
}

template <typename TX>
cudaError_t rmsnorm_by_weight_type(const void *x, const void *w, DType w_type,
                                   void *y, int64_t n_rows, int n_cols,
                                   float eps, cudaStream_t stream) {
  switch (w_type) {
  case DType::kF32:
    return run_rmsnorm<TX, float>(x, w, y, n_rows, n_cols, eps, stream);
  case DType::kF16:
    return run_rmsnorm<TX, __half>(x, w, y, n_rows, n_cols, eps, stream);
  case DType::kBF16:
    return run_rmsnorm<TX, __nv_bfloat16>(x, w, y, n_rows, n_cols, eps, stream);
  }
  return cudaErrorInvalidValue;
}

template <typename TX, typename TW>
cudaError_t run_fused_add_rmsnorm(const void *x, const void *r, const void *w,
                                  void *out, void *r_out, int64_t n_rows,
                                  int n_cols, float eps, cudaStream_t stream) {
  const int threads = rmsnorm_block_threads(n_cols);
  fused_add_rmsnorm_kernel<TX, TW>
      <<<static_cast<unsigned int>(n_rows), threads, 0, stream>>>(
          static_cast<const TX *>(x), static_cast<const TX *>(r),
          static_cast<const TW *>(w), static_cast<TX *>(out),
          static_cast<TX *>(r_out), n_cols, eps);
  return cudaGetLastError();
}

template <typename TX>
cudaError_t fused_add_by_weight_type(const void *x, const void *r,
                                     const void *w, DType w_type, void *out,
                                     void *r_out, int64_t n_rows, int n_cols,
                                     float eps, cudaStream_t stream) {
  switch (w_type) {
  case DType::kF32:
    return run_fused_add_rmsnorm<TX, float>(x, r, w, out, r_out, n_rows, n_cols,
                                            eps, stream);
  case DType::kF16:
    return run_fused_add_rmsnorm<TX, __half>(x, r, w, out, r_out, n_rows,
                                             n_cols, eps, stream);
  case DType::kBF16:
    return run_fused_add_rmsnorm<TX, __nv_bfloat16>(x, r, w, out, r_out, n_rows,
                                                    n_cols, eps, stream);
  }
  return cudaErrorInvalidValue;
}

} // namespace

cudaError_t launch_rmsnorm(const void *x, DType x_type, const void *w,
                           DType w_type, void *y, int64_t n_rows, int n_cols,
                           float eps, cudaStream_t stream) {
  bool skip = false;
  const cudaError_t status =
      check_launch(n_rows, n_cols, x != nullptr && w != nullptr && y != nullptr,
                   &skip);
  if (status != cudaSuccess || skip) {
    return status;
  }
  switch (x_type) {
  case DType::kF32:
    return rmsnorm_by_weight_type<float>(x, w, w_type, y, n_rows, n_cols, eps,
                                         stream);
  case DType::kF16:
    return rmsnorm_by_weight_type<__half>(x, w, w_type, y, n_rows, n_cols, eps,
                                          stream);
  case DType::kBF16:
    return rmsnorm_by_weight_type<__nv_bfloat16>(x, w, w_type, y, n_rows,
                                                 n_cols, eps, stream);
  }
  return cudaErrorInvalidValue;
}

cudaError_t launch_fused_add_rmsnorm(const void *x, const void *residual,
                                     DType x_type, const void *w, DType w_type,
                                     void *out, void *residual_out,
                                     int64_t n_rows, int n_cols, float eps,
                                     cudaStream_t stream) {
  bool skip = false;
  const cudaError_t status = check_launch(
      n_rows, n_cols,
      x != nullptr && residual != nullptr && w != nullptr && out != nullptr &&
          residual_out != nullptr,
      &skip);
  if (status != cudaSuccess || skip) {
    return status;
  }
  switch (x_type) {
  case DType::kF32:
    return fused_add_by_weight_type<float>(x, residual, w, w_type, out,
                                           residual_out, n_rows, n_cols, eps,
                                           stream);
  case DType::kF16:
    return fused_add_by_weight_type<__half>(x, residual, w, w_type, out,
                                            residual_out, n_rows, n_cols, eps,
                                            stream);
  case DType::kBF16:
    return fused_add_by_weight_type<__nv_bfloat16>(x, residual, w, w_type, out,
                                                   residual_out, n_rows, n_cols,
                                                   eps, stream);
  }
  return cudaErrorInvalidValue;
}

} // namespace norm
} // namespace tnd

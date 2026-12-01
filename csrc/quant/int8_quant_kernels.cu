// ============================================================================
// INT8 row-wise quantization kernels — the W8A8 weight/activation layer.
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr float kInt8Max = 127.0f;

template <typename scalar_t>
__device__ __forceinline__ float to_float(scalar_t v);

template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_float<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

// One block per row: block-reduce the row amax, derive the scale, quantize.
template <typename scalar_t>
__global__ void int8_quantize_rows_kernel(
    const scalar_t* __restrict__ src,  // [rows, k]
    int8_t* __restrict__ dst,          // [rows, k]
    float* __restrict__ scales,        // [rows]
    int64_t k) {
  const int64_t row = blockIdx.x;
  const scalar_t* row_src = src + row * k;
  int8_t* row_dst = dst + row * k;

  // 1) row amax (block reduction).
  float amax = 0.0f;
  for (int64_t c = threadIdx.x; c < k; c += blockDim.x) {
    amax = fmaxf(amax, fabsf(to_float(row_src[c])));
  }
  __shared__ float smem[32];
  // warp reduce
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, offset));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = amax;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  if (warp == 0) {
    amax = (lane < nwarps) ? smem[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, offset));
    }
    if (lane == 0) smem[0] = amax;
  }
  __syncthreads();
  amax = smem[0];

  const float scale = (amax > 0.0f) ? (amax / kInt8Max) : 1.0f;
  const float inv_scale = 1.0f / scale;
  if (threadIdx.x == 0) scales[row] = scale;

  // 2) quantize the row.
  for (int64_t c = threadIdx.x; c < k; c += blockDim.x) {
    float v = to_float(row_src[c]) * inv_scale;
    v = roundf(v);
    v = fminf(fmaxf(v, -kInt8Max), kInt8Max);
    row_dst[c] = static_cast<int8_t>(v);
  }
}

// Row-scaled dequantization: out[r, c] = int8[r, c] * scales[r].
template <typename scalar_t>
__global__ void int8_dequant_rows_kernel(
    const int8_t* __restrict__ src,   // [rows, k]
    const float* __restrict__ scales,  // [rows]
    scalar_t* __restrict__ dst,        // [rows, k]
    int64_t k) {
  const int64_t row = blockIdx.x;
  const float scale = scales[row];
  const int8_t* row_src = src + row * k;
  scalar_t* row_dst = dst + row * k;
  for (int64_t c = threadIdx.x; c < k; c += blockDim.x) {
    row_dst[c] = from_float<scalar_t>(static_cast<float>(row_src[c]) * scale);
  }
}

inline int pick_block_dim(int64_t k) {
  if (k >= 4096) return 512;
  if (k >= 1024) return 256;
  return 128;
}

}  // namespace

// ----------------------------------------------------------------------------
// Host launchers
// ----------------------------------------------------------------------------

#define TND_DEFINE_INT8_QUANT_LAUNCHER(scalar_t, suffix)                        \
  void launch_int8_quantize_rows_##suffix(                                      \
      const scalar_t* src, int8_t* dst, float* scales, int64_t rows,            \
      int64_t k, cudaStream_t stream) {                                         \
    int8_quantize_rows_kernel<scalar_t>                                         \
        <<<static_cast<unsigned int>(rows), pick_block_dim(k), 0, stream>>>(    \
            src, dst, scales, k);                                               \
  }                                                                             \
  void launch_int8_dequant_rows_##suffix(                                       \
      const int8_t* src, const float* scales, scalar_t* dst, int64_t rows,      \
      int64_t k, cudaStream_t stream) {                                         \
    int8_dequant_rows_kernel<scalar_t>                                          \
        <<<static_cast<unsigned int>(rows), pick_block_dim(k), 0, stream>>>(    \
            src, scales, dst, k);                                               \
  }

TND_DEFINE_INT8_QUANT_LAUNCHER(float, f32)
TND_DEFINE_INT8_QUANT_LAUNCHER(__half, f16)
TND_DEFINE_INT8_QUANT_LAUNCHER(__nv_bfloat16, bf16)

#undef TND_DEFINE_INT8_QUANT_LAUNCHER

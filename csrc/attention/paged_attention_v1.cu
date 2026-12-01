#include "csrc/attention/attention_kernels.cuh"

// Error-check macros: torch's c10 in the (default) torch-linked build; a
// self-contained fallback (mirrors cascade_attention.cu) when this TU is
// compiled into the torch-free `tnd._paged_cuda` module (-DTND_TORCHFREE_KERNELS).
#if defined(TND_TORCHFREE_KERNELS)
#include <cstdio>
#include <cstdlib>
#ifndef C10_CUDA_CHECK
#define C10_CUDA_CHECK(expr)                                                   \
  do {                                                                         \
    cudaError_t _tnd_e = (expr);                                              \
    if (_tnd_e != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_tnd_e), \
              __FILE__, __LINE__);                                            \
      abort();                                                                 \
    }                                                                          \
  } while (0)
#endif
#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
#endif
#ifndef TORCH_CHECK
// Torch-free variadic no-detail check: abort on false (message args ignored).
#define TORCH_CHECK(cond, ...)                                                 \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "TORCH_CHECK failed at %s:%d\n", __FILE__, __LINE__);    \
      abort();                                                                 \
    }                                                                          \
  } while (0)
#endif
#else
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda_bf16.h>

namespace tnd {

// Explicit instantiations for paged attention V1 (no partitioning).
// Template parameters: scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS,
// PARTITION_SIZE=0

#define INSTANTIATE_V1(SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS)  \
  template __global__ void paged_attention_kernel<                             \
      SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, 0>(               \
      SCALAR_T *, const SCALAR_T *, const CACHE_T *, const CACHE_T *,          \
      const int *, const int *, float, int, int, int, int, int, int, float *,  \
      float *, SCALAR_T *, int, const float *, const float *);

// FP16, BLOCK_SIZE=16
INSTANTIATE_V1(__half, __half, 64, 16, 256)
INSTANTIATE_V1(__half, __half, 128, 16, 256)
INSTANTIATE_V1(__half, __half, 256, 16, 256)

// FP16, BLOCK_SIZE=32
INSTANTIATE_V1(__half, __half, 64, 32, 256)
INSTANTIATE_V1(__half, __half, 128, 32, 256)
INSTANTIATE_V1(__half, __half, 256, 32, 256)

// FP16, BLOCK_SIZE=8
INSTANTIATE_V1(__half, __half, 64, 8, 256)
INSTANTIATE_V1(__half, __half, 128, 8, 256)
INSTANTIATE_V1(__half, __half, 256, 8, 256)

// BF16, BLOCK_SIZE=16 — mirrors the __half 3x3 grid (cache_t = __nv_bfloat16).
// Kernel body widens every element to fp32 (attention_kernels.cuh), so bf16 is
// just another scalar_t — no kernel change. See B1 design.
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 64, 16, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 128, 16, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 256, 16, 256)

// BF16, BLOCK_SIZE=32
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 64, 32, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 128, 32, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 256, 32, 256)

// BF16, BLOCK_SIZE=8
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 64, 8, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 128, 8, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_bfloat16, 256, 8, 256)

// Float (for testing)
INSTANTIATE_V1(float, float, 64, 16, 256)
INSTANTIATE_V1(float, float, 128, 16, 256)
#ifdef TND_ENABLE_FP8
// FP8 (E4M3) cache_t with fp16/bf16 input — full 3x3 grid each.
// Storage is fp8; compute stays fp16/bf16 (kernel widens via dequant_to_float).
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 64, 16, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 128, 16, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 256, 16, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 64, 32, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 128, 32, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 256, 32, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 64, 8, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 128, 8, 256)
INSTANTIATE_V1(__half, __nv_fp8_e4m3, 256, 8, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 64, 16, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 128, 16, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 256, 16, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 64, 32, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 128, 32, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 256, 32, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 64, 8, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 128, 8, 256)
INSTANTIATE_V1(__nv_bfloat16, __nv_fp8_e4m3, 256, 8, 256)
#endif // TND_ENABLE_FP8

#undef INSTANTIATE_V1

// Launcher function for V1
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_v1_launcher(scalar_t *out, const scalar_t *q,
                                 const cache_t *key_cache,
                                 const cache_t *value_cache,
                                 const int *block_tables, const int *seq_lens,
                                 float scale, int num_seqs, int num_heads,
                                 int num_kv_heads, int max_num_blocks_per_seq,
                                 int q_stride, int kv_block_stride,
                                 int kv_head_stride, const float *k_scale_ptr,
                                 const float *v_scale_ptr, cudaStream_t stream) {

  // 2D grid: (num_heads, num_seqs)
  dim3 grid(num_heads, num_seqs);
  dim3 block(NUM_THREADS);

  int smem_size =
      (HEAD_SIZE +
       BLOCK_SIZE * ((max_num_blocks_per_seq * BLOCK_SIZE + BLOCK_SIZE - 1) /
                     BLOCK_SIZE)) *
      sizeof(float);
  smem_size =
      std::max(smem_size, static_cast<int>(HEAD_SIZE * sizeof(float) +
                                           BLOCK_SIZE * max_num_blocks_per_seq *
                                               sizeof(float)));

  // The kernel uses dynamic shared memory that scales with
  // max_num_blocks_per_seq. For long contexts (e.g. Qwen2.5 max_position
  // 32768 -> max_num_blocks_per_seq ~2048 -> smem ~128KB) this exceeds the
  // 48KB default per-block cap. Opt into the device's larger cap, otherwise
  // cudaLaunchKernel returns cudaErrorInvalidValue ("invalid argument").
  constexpr int kDefaultSmemCap = 48 * 1024;
  if (smem_size > kDefaultSmemCap) {
    int device = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    int max_optin = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    TORCH_CHECK(smem_size <= max_optin, "paged_attention_v1: required dynamic "
                "shared memory ", smem_size, " B exceeds device opt-in max ",
                max_optin, " B (max_num_blocks_per_seq=", max_num_blocks_per_seq,
                "). Enable paged_attention_v2 (multi-partition) for sequences "
                "this long.");
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void *>(
            &paged_attention_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE,
                                    NUM_THREADS, 0>),
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  }

  paged_attention_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS,
                         0><<<grid, block, smem_size, stream>>>(
      out, q, key_cache, value_cache, block_tables, seq_lens, scale, num_heads,
      num_kv_heads, max_num_blocks_per_seq, q_stride, kv_block_stride,
      kv_head_stride, /*exp_sums=*/nullptr, /*max_logits=*/nullptr,
      /*tmp_out=*/nullptr, /*max_num_partitions=*/1, k_scale_ptr, v_scale_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Explicit launcher instantiations
// HEAD_SIZE x BLOCK_SIZE combinations used by TND-supported models:
//   TinyLlama-1.1B: head_size=64, block_size=16
//   Qwen2-0.5B/1.5B, Llama2/3: head_size=128, block_size=16
//   Mistral: head_size=128, block_size=16
//   Larger head sizes (256): uncommon but supported
#define INSTANTIATE_V1_LAUNCHER(SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE)      \
  template void                                                                \
  paged_attention_v1_launcher<SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, 256>(  \
      SCALAR_T *, const SCALAR_T *, const CACHE_T *, const CACHE_T *,          \
      const int *, const int *, float, int, int, int, int, int, int, int,      \
      const float *, const float *, cudaStream_t);

// FP16 — all 3x3 HEAD_SIZE x BLOCK_SIZE combinations (kernels all instantiated
// above)
INSTANTIATE_V1_LAUNCHER(__half, __half, 64, 16)
INSTANTIATE_V1_LAUNCHER(__half, __half, 128, 16)
INSTANTIATE_V1_LAUNCHER(__half, __half, 256, 16)
INSTANTIATE_V1_LAUNCHER(__half, __half, 64, 32)
INSTANTIATE_V1_LAUNCHER(__half, __half, 128, 32)
INSTANTIATE_V1_LAUNCHER(__half, __half, 256, 32)
INSTANTIATE_V1_LAUNCHER(__half, __half, 64, 8)
INSTANTIATE_V1_LAUNCHER(__half, __half, 128, 8)
INSTANTIATE_V1_LAUNCHER(__half, __half, 256, 8)

// BF16 — full 3x3 HEAD_SIZE x BLOCK_SIZE grid (kernels all instantiated above)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 64, 16)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 128, 16)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 256, 16)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 64, 32)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 128, 32)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 256, 32)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 64, 8)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 128, 8)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 256, 8)

// Float — only a subset is kernel-instantiated (testing only).
// The torch op dispatch restricts float to these.
INSTANTIATE_V1_LAUNCHER(float, float, 64, 16)
INSTANTIATE_V1_LAUNCHER(float, float, 128, 16)
#ifdef TND_ENABLE_FP8
// FP8 cache launchers — full 3x3 grid for fp16 and bf16 input.
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 64, 16)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 128, 16)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 256, 16)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 64, 32)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 128, 32)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 256, 32)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 64, 8)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 128, 8)
INSTANTIATE_V1_LAUNCHER(__half, __nv_fp8_e4m3, 256, 8)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 64, 16)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 128, 16)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 256, 16)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 64, 32)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 128, 32)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 256, 32)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 64, 8)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 128, 8)
INSTANTIATE_V1_LAUNCHER(__nv_bfloat16, __nv_fp8_e4m3, 256, 8)
#endif // TND_ENABLE_FP8

#undef INSTANTIATE_V1_LAUNCHER

} // namespace tnd

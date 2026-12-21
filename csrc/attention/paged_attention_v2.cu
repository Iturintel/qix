#include "csrc/attention/attention_kernels.cuh"

#include <cuda_bf16.h>

namespace tnd {

// Explicit instantiations for paged attention V2 (with partitioning).
// PARTITION_SIZE typically 512 for long sequences.

#define INSTANTIATE_V2(SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE) \
    template __global__ void paged_attention_kernel<                                            \
        SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE>(                \
        SCALAR_T*, const SCALAR_T*, const CACHE_T*, const CACHE_T*,                            \
        const int*, const int*, float, int, int, int, int, int, int,                           \
        float*, float*, SCALAR_T*, int, const float*, const float*);

// FP16, BLOCK_SIZE=16, PARTITION_SIZE=512
INSTANTIATE_V2(__half, __half, 64,  16, 256, 512)
INSTANTIATE_V2(__half, __half, 128, 16, 256, 512)
INSTANTIATE_V2(__half, __half, 256, 16, 256, 512)

// FP16, BLOCK_SIZE=32, PARTITION_SIZE=512
INSTANTIATE_V2(__half, __half, 64,  32, 256, 512)
INSTANTIATE_V2(__half, __half, 128, 32, 256, 512)
INSTANTIATE_V2(__half, __half, 256, 32, 256, 512)

// BF16, BLOCK_SIZE=16/32, PARTITION_SIZE=512 — mirrors the __half matrix.
// Kernel body is fp32-accumulate / dtype-generic, so bf16 is just scalar_t.
INSTANTIATE_V2(__nv_bfloat16, __nv_bfloat16, 64,  16, 256, 512)
INSTANTIATE_V2(__nv_bfloat16, __nv_bfloat16, 128, 16, 256, 512)
INSTANTIATE_V2(__nv_bfloat16, __nv_bfloat16, 256, 16, 256, 512)
INSTANTIATE_V2(__nv_bfloat16, __nv_bfloat16, 64,  32, 256, 512)
INSTANTIATE_V2(__nv_bfloat16, __nv_bfloat16, 128, 32, 256, 512)
INSTANTIATE_V2(__nv_bfloat16, __nv_bfloat16, 256, 32, 256, 512)

// Float (for testing) — kept restricted to (128, 16) only.
INSTANTIATE_V2(float, float, 128, 16, 256, 512)

#undef INSTANTIATE_V2

// Reduce kernel instantiations
#define INSTANTIATE_REDUCE(SCALAR_T, HEAD_SIZE, NUM_THREADS) \
    template __global__ void paged_attention_v2_reduce_kernel<SCALAR_T, HEAD_SIZE, NUM_THREADS, 512>( \
        SCALAR_T*, const float*, const float*, const SCALAR_T*, const int*, int);

INSTANTIATE_REDUCE(__half, 64,  256)
INSTANTIATE_REDUCE(__half, 128, 256)
INSTANTIATE_REDUCE(__half, 256, 256)
INSTANTIATE_REDUCE(__nv_bfloat16, 64,  256)
INSTANTIATE_REDUCE(__nv_bfloat16, 128, 256)
INSTANTIATE_REDUCE(__nv_bfloat16, 256, 256)
INSTANTIATE_REDUCE(float, 128, 256)

#undef INSTANTIATE_REDUCE

// Launcher function for V2
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
void paged_attention_v2_launcher(
    scalar_t* out,
    float* exp_sums,
    float* max_logits,
    scalar_t* tmp_out,
    const scalar_t* q,
    const cache_t* key_cache,
    const cache_t* value_cache,
    const int* block_tables,
    const int* seq_lens,
    float scale,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int max_num_blocks_per_seq,
    int q_stride,
    int kv_block_stride,
    int kv_head_stride,
    int max_seq_len,
    cudaStream_t stream) {

    int max_num_partitions = (max_seq_len + PARTITION_SIZE - 1) / PARTITION_SIZE;

    // 2D grid: (num_heads, num_seqs * max_num_partitions)
    dim3 grid(num_heads, num_seqs * max_num_partitions);
    dim3 block(NUM_THREADS);

    int smem_size = HEAD_SIZE * sizeof(float) + PARTITION_SIZE * sizeof(float);

    paged_attention_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE>
        <<<grid, block, smem_size, stream>>>(
            out, q, key_cache, value_cache,
            block_tables, seq_lens, scale,
            num_heads, num_kv_heads, max_num_blocks_per_seq,
            q_stride, kv_block_stride, kv_head_stride,
            exp_sums, max_logits, tmp_out, max_num_partitions,
            /*k_scale_ptr=*/nullptr, /*v_scale_ptr=*/nullptr);

    // Reduce kernel
    dim3 reduce_grid(num_heads, num_seqs);
    paged_attention_v2_reduce_kernel<scalar_t, HEAD_SIZE, NUM_THREADS, PARTITION_SIZE>
        <<<reduce_grid, block, 0, stream>>>(
            out, exp_sums, max_logits, tmp_out, seq_lens, max_num_partitions);
}

// Explicit launcher instantiations
// FP16 — full HEAD_SIZE x BLOCK_SIZE matrix {64,128,256} x {16,32}
// (all kernels + reduce instantiated above).
#define INSTANTIATE_V2_LAUNCHER(SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE)       \
  template void                                                                \
  paged_attention_v2_launcher<SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, 256,    \
                              512>(                                            \
      SCALAR_T*, float*, float*, SCALAR_T*, const SCALAR_T*, const CACHE_T*,    \
      const CACHE_T*, const int*, const int*, float, int, int, int, int, int,   \
      int, int, int, cudaStream_t);

INSTANTIATE_V2_LAUNCHER(__half, __half, 64,  16)
INSTANTIATE_V2_LAUNCHER(__half, __half, 128, 16)
INSTANTIATE_V2_LAUNCHER(__half, __half, 256, 16)
INSTANTIATE_V2_LAUNCHER(__half, __half, 64,  32)
INSTANTIATE_V2_LAUNCHER(__half, __half, 128, 32)
INSTANTIATE_V2_LAUNCHER(__half, __half, 256, 32)

// BF16 — same matrix as FP16.
INSTANTIATE_V2_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 64,  16)
INSTANTIATE_V2_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 128, 16)
INSTANTIATE_V2_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 256, 16)
INSTANTIATE_V2_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 64,  32)
INSTANTIATE_V2_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 128, 32)
INSTANTIATE_V2_LAUNCHER(__nv_bfloat16, __nv_bfloat16, 256, 32)

// Float (for testing) — kept restricted to (128, 16) only.
INSTANTIATE_V2_LAUNCHER(float, float, 128, 16)

#undef INSTANTIATE_V2_LAUNCHER

} // namespace tnd

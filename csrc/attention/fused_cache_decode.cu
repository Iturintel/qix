#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>

namespace tnd {

// Fused write+attention kernel for decode (1 token per request).
// Eliminates one kernel launch per layer per iteration.
// Only beneficial for decode; prefill uses separate kernels.
template <
    typename scalar_t,
    int HEAD_SIZE,
    int BLOCK_SIZE,
    int NUM_THREADS
>
__global__ void fused_cache_and_decode_attention(
    scalar_t* __restrict__ out,             // [num_seqs, num_heads, head_size]
    const scalar_t* __restrict__ query,     // [num_seqs, num_heads, head_size]
    const scalar_t* __restrict__ new_key,   // [num_seqs, num_kv_heads, head_size]
    const scalar_t* __restrict__ new_value, // [num_seqs, num_kv_heads, head_size]
    scalar_t* __restrict__ key_cache,       // [num_blocks, num_kv_heads, head_size/x, block_size, x]
    scalar_t* __restrict__ value_cache,     // [num_blocks, num_kv_heads, block_size, head_size]
    const int* __restrict__ block_tables,   // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens,       // [num_seqs]
    const int* __restrict__ slot_mapping,   // [num_seqs]
    const float scale,
    const int num_kv_heads,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride
) {
    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int seq_len = seq_lens[seq_idx];
    if (seq_len == 0) return;

    const int kv_head_idx = head_idx % num_kv_heads;
    const bool is_kv_head = (head_idx / (gridDim.x / num_kv_heads) == 0) || (head_idx == kv_head_idx);

    // Phase 0: Write new KV to cache (only first head group threads)
    if (is_kv_head && kv_head_idx == head_idx % num_kv_heads) {
        int slot = slot_mapping[seq_idx];
        int64_t block_id = slot / BLOCK_SIZE;
        int block_offset = slot % BLOCK_SIZE;

        // Write key
        const scalar_t* k_src = new_key + seq_idx * num_kv_heads * HEAD_SIZE + kv_head_idx * HEAD_SIZE;
        scalar_t* k_dst = key_cache + block_id * kv_block_stride + kv_head_idx * kv_head_stride;
        for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
            k_dst[block_offset * HEAD_SIZE + d] = k_src[d];
        }

        // Write value
        const scalar_t* v_src = new_value + seq_idx * num_kv_heads * HEAD_SIZE + kv_head_idx * HEAD_SIZE;
        scalar_t* v_dst = value_cache + block_id * kv_block_stride + kv_head_idx * kv_head_stride;
        for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
            v_dst[block_offset * HEAD_SIZE + d] = v_src[d];
        }
    }

    __syncthreads(); // Ensure write is visible before read

    // Phase 1-4: Standard paged attention for decode
    // (simplified single-token attention — only the last token queries)
    const int num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    extern __shared__ char smem[];
    float* q_smem = reinterpret_cast<float*>(smem);

    // Load query
    const scalar_t* q_ptr = query + seq_idx * q_stride + head_idx * HEAD_SIZE;
    for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS) {
        q_smem[i] = static_cast<float>(q_ptr[i]);
    }
    __threadfence_block();

    // QK + softmax + V accumulation (same as V1 attention)
    float qk_max = -FLT_MAX;
    float* logits = reinterpret_cast<float*>(smem + HEAD_SIZE * sizeof(float));

    for (int b = 0; b < num_blocks; ++b) {
        int64_t phys_block = block_tables[seq_idx * max_num_blocks_per_seq + b];
        const scalar_t* k_block = key_cache + phys_block * kv_block_stride
                                  + kv_head_idx * kv_head_stride;

        for (int t = threadIdx.x; t < BLOCK_SIZE; t += NUM_THREADS) {
            int token_idx = b * BLOCK_SIZE + t;
            if (token_idx >= seq_len) {
                logits[b * BLOCK_SIZE + t] = -FLT_MAX;
                continue;
            }

            float qk = 0.0f;
            for (int d = 0; d < HEAD_SIZE; ++d) {
                qk += q_smem[d] * static_cast<float>(k_block[t * HEAD_SIZE + d]);
            }
            qk *= scale;
            logits[b * BLOCK_SIZE + t] = qk;
            qk_max = fmaxf(qk_max, qk);
        }
    }
    __syncthreads();

    // Warp/block reduction for max
    constexpr int NUM_WARPS = NUM_THREADS / 32;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        qk_max = fmaxf(qk_max, __shfl_xor_sync(0xFFFFFFFF, qk_max, offset));
    }

    __shared__ float warp_maxes[32];
    if (lane_id == 0) warp_maxes[warp_id] = qk_max;
    __syncthreads();

    float block_max = warp_maxes[0];
    for (int w = 1; w < NUM_WARPS; ++w) {
        block_max = fmaxf(block_max, warp_maxes[w]);
    }

    // Exp + sum
    float exp_sum = 0.0f;
    int total_tokens = num_blocks * BLOCK_SIZE;
    for (int i = threadIdx.x; i < total_tokens; i += NUM_THREADS) {
        int idx = i;
        float val = (idx < seq_len) ? expf(logits[idx] - block_max) : 0.0f;
        logits[idx] = val;
        exp_sum += val;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        exp_sum += __shfl_xor_sync(0xFFFFFFFF, exp_sum, offset);
    }

    __shared__ float warp_sums[32];
    if (lane_id == 0) warp_sums[warp_id] = exp_sum;
    __syncthreads();

    float total_sum = 0.0f;
    for (int w = 0; w < NUM_WARPS; ++w) total_sum += warp_sums[w];
    float inv_sum = 1.0f / (total_sum + 1e-6f);

    // V accumulation
    float accs[8]; // HEAD_SIZE / NUM_THREADS rounded up
    int elems = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;
    for (int i = 0; i < elems; ++i) accs[i] = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        int64_t phys_block = block_tables[seq_idx * max_num_blocks_per_seq + b];
        const scalar_t* v_block = value_cache + phys_block * kv_block_stride
                                  + kv_head_idx * kv_head_stride;

        for (int t = 0; t < BLOCK_SIZE; ++t) {
            int token_idx = b * BLOCK_SIZE + t;
            if (token_idx >= seq_len) break;
            float weight = logits[b * BLOCK_SIZE + t] * inv_sum;

            for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
                accs[d / NUM_THREADS] += weight * static_cast<float>(v_block[t * HEAD_SIZE + d]);
            }
        }
    }

    // Write output
    scalar_t* out_ptr = out + seq_idx * q_stride + head_idx * HEAD_SIZE;
    for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
        out_ptr[d] = static_cast<scalar_t>(accs[d / NUM_THREADS]);
    }
}

// Explicit instantiations
template __global__ void fused_cache_and_decode_attention<__half, 128, 16, 256>(
    __half*, const __half*, const __half*, const __half*,
    __half*, __half*, const int*, const int*, const int*,
    float, int, int, int, int, int);

template __global__ void fused_cache_and_decode_attention<float, 128, 16, 256>(
    float*, const float*, const float*, const float*,
    float*, float*, const int*, const int*, const int*,
    float, int, int, int, int, int);

} // namespace tnd

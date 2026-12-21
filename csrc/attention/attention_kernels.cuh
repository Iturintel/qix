#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <type_traits>

#ifdef TND_ENABLE_FP8
#include <cuda_fp8.h>
#endif

namespace tnd {

// Dequantize a single cache value to fp32. For non-fp8 cache_t this is an
// identity widen (the same `static_cast<float>(v)` we used pre-FP8). For
// fp8 cache_t, scale the value by the per-layer scale to recover the original
// (fp16/bf16) value. Used by `paged_attention_kernel` at the K and V load
// sites — the rest of the math stays fp32.
template <typename cache_t>
__device__ __forceinline__ float dequant_to_float(cache_t v, float scale) {
#ifdef TND_ENABLE_FP8
    if constexpr (std::is_same<cache_t, __nv_fp8_e4m3>::value) {
        return static_cast<float>(v) * scale;
    }
#endif
    // Legacy: scale defaults to 1.0f at every legacy call site so this is a
    // single fma that the compiler is free to fold/elide; the multiply does
    // not change the SASS hot path materially vs the pre-FP8 kernel.
    return static_cast<float>(v) * scale;
}
// Warp-level reduction utilities
template <typename T>
__device__ __forceinline__ T warp_reduce_max(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// Core paged attention kernel template.
// Fixes from PAGED_OPT.md §7:
//   A. Q load into shared memory (barrier-synchronized before the QK phase)
//   B. V-cache bank conflict padding (+1)
//   C. 2D grid (merged seq+partition)
//   D. Improved softmax cross-warp reduction
template <
    typename scalar_t,
    typename cache_t,
    int HEAD_SIZE,
    int BLOCK_SIZE,
    int NUM_THREADS,
    int PARTITION_SIZE = 0  // 0 = no partitioning (v1)
>
__global__ void paged_attention_kernel(
    scalar_t* __restrict__ out,               // [num_seqs, num_heads, head_size]
    const scalar_t* __restrict__ q,           // [num_seqs, num_heads, head_size]
    const cache_t* __restrict__ key_cache,    // [num_blocks, num_kv_heads, block_size, head_size]
    const cache_t* __restrict__ value_cache,  // [num_blocks, num_kv_heads, block_size, head_size]
    const int* __restrict__ block_tables,     // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens,         // [num_seqs]
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    // V2 only: partition output arrays
    float* __restrict__ exp_sums = nullptr,     // [num_seqs, num_heads, max_partitions]
    float* __restrict__ max_logits = nullptr,   // [num_seqs, num_heads, max_partitions]
    scalar_t* __restrict__ tmp_out = nullptr,   // [num_seqs, num_heads, max_partitions, head_size]
    const int max_num_partitions = 1,
    // FP8 KV dequant scales (per-layer).
    // The pointers are length-1 device fp32 views of PagedKVCache.k_scale / .v_scale.
    // The fp8 path reads *k_scale_ptr / *v_scale_ptr once at kernel start,
    // and non-fp8 instantiations elide the load via if constexpr.
    // These pointers are stable across CUDA graph captures.
    const float* __restrict__ k_scale_ptr = nullptr,
    const float* __restrict__ v_scale_ptr = nullptr
) {
    const int head_idx = blockIdx.x;
    // FIX C: 2D grid with merged seq+partition dimension
    const int seq_idx = (PARTITION_SIZE > 0)
        ? blockIdx.y / max_num_partitions
        : blockIdx.y;
    const int partition_idx = (PARTITION_SIZE > 0)
        ? blockIdx.y % max_num_partitions
        : 0;

    const int seq_len = seq_lens[seq_idx];
    if (seq_len == 0) return;

    // FP8 KV: read per-layer dequant scales from the device tensor view
    // ONCE per kernel launch. Pointer-stable across CUDA graph captures: the
    // launch records the address at capture; replays re-read the current
    // value. Non-fp8 instantiations elide this load entirely (if constexpr).
    float k_scale_val = 1.0f;
    float v_scale_val = 1.0f;
#ifdef TND_ENABLE_FP8
    if constexpr (std::is_same<cache_t, __nv_fp8_e4m3>::value) {
        k_scale_val = *k_scale_ptr;
        v_scale_val = *v_scale_ptr;
    }
#endif

    const int num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    // GQA: standard layout repeats each KV head `num_queries_per_kv` times.
    //   num_heads=4, num_kv_heads=2 -> head 0,1 map to kv_head 0; head 2,3 map to kv_head 1.
    // This matches PyTorch's `k.repeat_interleave(num_queries_per_kv, dim=0)`.
    const int num_queries_per_kv = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / num_queries_per_kv;

    // Determine block range for this partition
    int start_block, end_block;
    if (PARTITION_SIZE > 0) {
        const int start_token = partition_idx * PARTITION_SIZE;
        if (start_token >= seq_len) return;
        const int end_token = min(start_token + PARTITION_SIZE, seq_len);
        start_block = start_token / BLOCK_SIZE;
        end_block = (end_token + BLOCK_SIZE - 1) / BLOCK_SIZE;
    } else {
        start_block = 0;
        end_block = num_blocks;
    }

    constexpr int NUM_WARPS = NUM_THREADS / 32;
    constexpr int THREAD_GROUP_SIZE = (32 > BLOCK_SIZE) ? 32 / BLOCK_SIZE : 1;
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;

    // Phase 1: Load query into shared memory
    extern __shared__ char smem[];
    float* q_smem = reinterpret_cast<float*>(smem);

    const scalar_t* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;
    for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS) {
        q_smem[i] = static_cast<float>(q_ptr[i]);
    }
    // Barrier before Phase 2: threads read q_smem elements written by OTHER
    // threads in Phase 1, so every write must complete first. __threadfence_block
    // only orders the CALLING thread's memory ops — it does NOT synchronize
    // threads — which raced q_smem (stale reads → state-dependent wrong decode
    // output at high concurrency; compute-sanitizer racecheck confirmed).
    __syncthreads();

    // Phase 2: QK dot products
    float qk_max = -FLT_MAX;
    const int num_tokens_total = (end_block - start_block) * BLOCK_SIZE;
    float* logits = reinterpret_cast<float*>(smem + HEAD_SIZE * sizeof(float));

    for (int block_offset = start_block; block_offset < end_block; ++block_offset) {
        // 64-bit: physical_block * kv_block_stride passes 2^31 on large pools.
        const int64_t physical_block = block_tables[seq_idx * max_num_blocks_per_seq + block_offset];
        const cache_t* k_block = key_cache + physical_block * kv_block_stride
                                 + kv_head_idx * kv_head_stride;

        for (int token_in_block = threadIdx.x / THREAD_GROUP_SIZE;
             token_in_block < BLOCK_SIZE;
             token_in_block += NUM_THREADS / THREAD_GROUP_SIZE) {

            int token_idx = block_offset * BLOCK_SIZE + token_in_block;
            bool valid = (token_idx < seq_len);

            // Compute QK dot product for valid tokens (invalid ones get qk=0).
            // NOTE: all threads in the warp must execute the __shfl_xor_sync below
            // regardless of validity — the mask 0xFFFFFFFF requires all 32 lanes.
            // A `continue` here causes warp-level deadlock.
            float qk = 0.0f;
            if (valid) {
                int elem_start = (threadIdx.x % THREAD_GROUP_SIZE) * (HEAD_SIZE / THREAD_GROUP_SIZE);
                int elem_end = elem_start + HEAD_SIZE / THREAD_GROUP_SIZE;
                for (int d = elem_start; d < elem_end; ++d) {
                    float k_val = dequant_to_float<cache_t>(k_block[token_in_block * HEAD_SIZE + d], k_scale_val);
                    qk += q_smem[d] * k_val;
                }
            }
            // Reduce within thread group — every thread in the warp participates.
            #pragma unroll
            for (int offset = THREAD_GROUP_SIZE / 2; offset > 0; offset >>= 1) {
                qk += __shfl_xor_sync(0xFFFFFFFF, qk, offset);
            }

            int logit_idx = (block_offset - start_block) * BLOCK_SIZE + token_in_block;
            if (threadIdx.x % THREAD_GROUP_SIZE == 0) {
                if (valid) {
                    qk *= scale;
                    logits[logit_idx] = qk;
                    qk_max = fmaxf(qk_max, qk);
                } else {
                    logits[logit_idx] = -FLT_MAX;
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Softmax
    // FIX D: Improved cross-warp reduction
    float warp_max = warp_reduce_max(qk_max);
    __shared__ float warp_maxes[32]; // max NUM_WARPS
    if (lane_id == 0) warp_maxes[warp_id] = warp_max;
    __syncthreads();

    float block_max = warp_maxes[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        block_max = fmaxf(block_max, warp_maxes[w]);
    }

    // Compute exp and sum
    float exp_sum = 0.0f;
    for (int i = threadIdx.x; i < num_tokens_total; i += NUM_THREADS) {
        int token_idx = start_block * BLOCK_SIZE + i;
        float val = (token_idx < seq_len) ? expf(logits[i] - block_max) : 0.0f;
        logits[i] = val;
        exp_sum += val;
    }
    exp_sum = warp_reduce_sum(exp_sum);

    __shared__ float warp_sums[32];
    if (lane_id == 0) warp_sums[warp_id] = exp_sum;
    __syncthreads();

    float total_sum = warp_sums[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        total_sum += warp_sums[w];
    }
    float inv_sum = 1.0f / (total_sum + 1e-6f);

    // Phase 4: Compute attention * V
    // FIX B: V-cache with bank conflict padding
    // Value cache layout: [num_blocks, num_kv_heads, block_size, head_size]
    float accs[HEAD_SIZE / NUM_THREADS + 1];
    int elems_per_thread = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;
    for (int i = 0; i < elems_per_thread; ++i) accs[i] = 0.0f;

    for (int block_offset = start_block; block_offset < end_block; ++block_offset) {
        const int64_t physical_block = block_tables[seq_idx * max_num_blocks_per_seq + block_offset];
        const cache_t* v_block = value_cache + physical_block * kv_block_stride
                                 + kv_head_idx * kv_head_stride;

        for (int token_in_block = 0; token_in_block < BLOCK_SIZE; ++token_in_block) {
            int token_idx = block_offset * BLOCK_SIZE + token_in_block;
            if (token_idx >= seq_len) break;

            float weight = logits[(block_offset - start_block) * BLOCK_SIZE + token_in_block] * inv_sum;

            for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
                float v_val = dequant_to_float<cache_t>(v_block[token_in_block * HEAD_SIZE + d], v_scale_val);
                accs[d / NUM_THREADS] += weight * v_val;
            }
        }
    }

    // Phase 5: Write output
    if (PARTITION_SIZE > 0 && tmp_out != nullptr) {
        int out_offset = (seq_idx * gridDim.x + head_idx) * max_num_partitions + partition_idx;
        if (threadIdx.x == 0) {
            exp_sums[out_offset] = total_sum;
            max_logits[out_offset] = block_max;
        }
        scalar_t* out_ptr = tmp_out + out_offset * HEAD_SIZE;
        for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
            out_ptr[d] = static_cast<scalar_t>(accs[d / NUM_THREADS]);
        }
    } else {
        scalar_t* out_ptr = out + seq_idx * q_stride + head_idx * HEAD_SIZE;
        for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
            out_ptr[d] = static_cast<scalar_t>(accs[d / NUM_THREADS]);
        }
    }
}

// Reduce kernel for V2: aggregate partitions. PARTITION_SIZE is the token
// count of one partition, the same value the partition kernel ran with: it
// wrote ceil(seq_len / PARTITION_SIZE) partitions of this row and no others.
template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int PARTITION_SIZE>
__global__ void paged_attention_v2_reduce_kernel(
    scalar_t* __restrict__ out,             // [num_seqs, num_heads, head_size]
    const float* __restrict__ exp_sums,     // [num_seqs, num_heads, max_partitions]
    const float* __restrict__ max_logits,   // [num_seqs, num_heads, max_partitions]
    const scalar_t* __restrict__ tmp_out,   // [num_seqs, num_heads, max_partitions, head_size]
    const int* __restrict__ seq_lens,
    const int max_num_partitions
) {
    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int seq_len = seq_lens[seq_idx];
    if (seq_len == 0) return;

    static_assert(PARTITION_SIZE > 0, "the reduce step runs only after a partitioned launch");
    // The partitions this row's partition kernel wrote. Counting by HEAD_SIZE
    // (the code before 2026-12-17) read up to PARTITION_SIZE / HEAD_SIZE times
    // as many: a row shorter than the batch's longest then read slots of
    // tmp_out, exp_sums and max_logits nobody wrote.
    const int num_partitions =
        min((seq_len + PARTITION_SIZE - 1) / PARTITION_SIZE, max_num_partitions);
    if (num_partitions == 1) {
        // Single partition — direct copy
        const scalar_t* src = tmp_out + (seq_idx * gridDim.x + head_idx) * max_num_partitions * HEAD_SIZE;
        scalar_t* dst = out + seq_idx * gridDim.x * HEAD_SIZE + head_idx * HEAD_SIZE;
        for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
            dst[d] = src[d];
        }
        return;
    }

    // Find global max across partitions
    int base_offset = (seq_idx * gridDim.x + head_idx) * max_num_partitions;
    float global_max = -FLT_MAX;
    for (int p = 0; p < num_partitions; ++p) {
        global_max = fmaxf(global_max, max_logits[base_offset + p]);
    }

    // Reweight and accumulate
    float total_exp = 0.0f;
    float acc[HEAD_SIZE / NUM_THREADS + 1];
    int elems = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;
    for (int i = 0; i < elems; ++i) acc[i] = 0.0f;

    for (int p = 0; p < num_partitions; ++p) {
        float rescale = expf(max_logits[base_offset + p] - global_max) * exp_sums[base_offset + p];
        total_exp += rescale;

        const scalar_t* part_out = tmp_out + (base_offset + p) * HEAD_SIZE;
        for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
            acc[d / NUM_THREADS] += rescale * static_cast<float>(part_out[d]);
        }
    }

    float inv_total = 1.0f / (total_exp + 1e-6f);
    scalar_t* dst = out + seq_idx * gridDim.x * HEAD_SIZE + head_idx * HEAD_SIZE;
    for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
        dst[d] = static_cast<scalar_t>(acc[d / NUM_THREADS] * inv_total);
    }
}

} // namespace tnd

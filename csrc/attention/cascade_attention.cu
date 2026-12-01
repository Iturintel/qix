// Cascade (shared-prefix) decode attention.
//
// Design: 93a51be3^
//
// Decomposes each decode query's attention into a SHARED-PREFIX partition
// (common_block_table, identical across all co-decoding requests) and a private
// TAIL partition (each request's own block_tables tail), then merges via the
// standard flash-decoding log-sum-exp recombination. The prefix pass loads each
// shared K/V block ONCE per CTA and reuses it across all queries — turning the
// prefix KV-read traffic from O(L_p * N) into O(L_p).
//
// Partial layout matches paged_attention_v2 exactly so the merge is a thin
// LSE reduce: exp_sums = l_X (local denom), max_logits = m_X (local max),
// tmp_out = o_X (local NORMALIZED output). Slots [0, P_parts) hold the prefix
// partitions; slot P_parts holds the tail.

#include "csrc/attention/attention_kernels.cuh"

// Standalone CUDA error checks — NO torch/c10 dependency, so this TU compiles
// both into libtnd_paged_cuda.so (torch lib) AND into the torch-free standalone
// tests/test_kernels.cu. Macros are per-TU; this TU never includes c10.
#include <cstdio>
#include <cstdlib>
#ifndef C10_CUDA_CHECK
#define C10_CUDA_CHECK(expr)                                                   \
  do {                                                                         \
    cudaError_t _tnd_e = (expr);                                               \
    if (_tnd_e != cudaSuccess) {                                               \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_tnd_e),  \
              __FILE__, __LINE__);                                             \
      abort();                                                                 \
    }                                                                          \
  } while (0)
#endif
#ifndef C10_CUDA_KERNEL_LAUNCH_CHECK
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
#endif
#include <cuda_bf16.h>
#include <float.h>

namespace tnd {

// ===========================================================================
// 1. Shared-prefix pass (amortized): grid (num_heads, P_parts), 128 threads.
//    Each warp owns queries {warp_id, warp_id+NUM_WARPS, ...}; the 32 lanes
//    split HEAD_SIZE. K/V tiles are staged into smem once per prefix block and
//    reused across every query.
// ===========================================================================
__device__ __forceinline__ int get_num_cascade_blocks(int cb) { return cb; }
__device__ __forceinline__ int get_num_cascade_blocks(const int* cb) { return *cb; }

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, typename CascadeBlocksT>
__device__ void cascade_prefix_kernel_impl(
    const scalar_t* __restrict__ q,                  // [num_seqs, num_heads, head_size]
    const cache_t* __restrict__ key_cache,           // [num_blocks, num_kv_heads, block_size, head_size]
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ common_block_table,      // [>= num_cascade_blocks]
    const int num_seqs,
    const CascadeBlocksT num_cascade_blocks_param,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    const int partition_size,                        // tokens per prefix partition
    const int max_num_partitions,                    // slots per (seq, head)
    float* __restrict__ exp_sums,                    // [num_seqs, num_heads, max_num_partitions]
    float* __restrict__ max_logits,                  // [num_seqs, num_heads, max_num_partitions]
    scalar_t* __restrict__ tmp_out                   // [num_seqs, num_heads, max_num_partitions, head_size]
) {
  const int num_cascade_blocks = get_num_cascade_blocks(num_cascade_blocks_param);
  constexpr int NUM_WARPS = NUM_THREADS / 32;
  constexpr int APL = HEAD_SIZE / 32;  // acc elements per lane (HEAD_SIZE multiple of 32)
  const int head_idx = blockIdx.x;
  const int part_idx = blockIdx.y;
  const int warp_id = threadIdx.x / 32;
  const int lane_id = threadIdx.x % 32;
  const int num_queries_per_kv = num_heads / num_kv_heads;
  const int kv_head_idx = head_idx / num_queries_per_kv;

  const int blocks_per_part = partition_size / BLOCK_SIZE;
  const int start_block = part_idx * blocks_per_part;
  int end_block = start_block + blocks_per_part;
  if (end_block > num_cascade_blocks) end_block = num_cascade_blocks;
  if (start_block >= end_block) return;  // empty partition (grid over-provisioned)

  extern __shared__ char smem_raw[];
  float* q_smem = reinterpret_cast<float*>(smem_raw);   // [num_seqs * HEAD_SIZE]
  float* acc_smem = q_smem + num_seqs * HEAD_SIZE;      // [num_seqs * HEAD_SIZE]
  float* m_smem = acc_smem + num_seqs * HEAD_SIZE;      // [num_seqs]
  float* l_smem = m_smem + num_seqs;                    // [num_seqs]
  float* k_tile = l_smem + num_seqs;                    // [BLOCK_SIZE * HEAD_SIZE]
  float* v_tile = k_tile + BLOCK_SIZE * HEAD_SIZE;      // [BLOCK_SIZE * HEAD_SIZE]

  // Stage queries + zero the online-softmax accumulators.
  for (int idx = threadIdx.x; idx < num_seqs * HEAD_SIZE; idx += NUM_THREADS) {
    const int i = idx / HEAD_SIZE;
    const int d = idx % HEAD_SIZE;
    q_smem[idx] = static_cast<float>(q[i * q_stride + head_idx * HEAD_SIZE + d]);
    acc_smem[idx] = 0.0f;
  }
  for (int i = threadIdx.x; i < num_seqs; i += NUM_THREADS) {
    m_smem[i] = -FLT_MAX;
    l_smem[i] = 0.0f;
  }
  __syncthreads();

  for (int b = start_block; b < end_block; ++b) {
    const int64_t physical = common_block_table[b];
    const cache_t* kb = key_cache + physical * kv_block_stride + kv_head_idx * kv_head_stride;
    const cache_t* vb = value_cache + physical * kv_block_stride + kv_head_idx * kv_head_stride;
    for (int idx = threadIdx.x; idx < BLOCK_SIZE * HEAD_SIZE; idx += NUM_THREADS) {
      k_tile[idx] = static_cast<float>(kb[idx]);
      v_tile[idx] = static_cast<float>(vb[idx]);
    }
    __syncthreads();

    // Prefix blocks are full (cache hits register only full blocks), so every
    // token in [start_block, end_block) is valid — no per-token masking.
    for (int i = warp_id; i < num_seqs; i += NUM_WARPS) {
      float m_i = m_smem[i];
      float l_i = l_smem[i];
      float acc_reg[APL];
#pragma unroll
      for (int e = 0; e < APL; ++e)
        acc_reg[e] = acc_smem[i * HEAD_SIZE + lane_id + e * 32];

      float s[BLOCK_SIZE];
      float local_max = -FLT_MAX;
#pragma unroll
      for (int t = 0; t < BLOCK_SIZE; ++t) {
        float partial = 0.0f;
#pragma unroll
        for (int e = 0; e < APL; ++e) {
          const int d = lane_id + e * 32;
          partial += q_smem[i * HEAD_SIZE + d] * k_tile[t * HEAD_SIZE + d];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          partial += __shfl_xor_sync(0xFFFFFFFF, partial, off);
        const float st = partial * scale;
        s[t] = st;
        local_max = fmaxf(local_max, st);
      }

      const float m_new = fmaxf(m_i, local_max);
      const float corr = expf(m_i - m_new);
      l_i *= corr;
#pragma unroll
      for (int e = 0; e < APL; ++e) acc_reg[e] *= corr;
#pragma unroll
      for (int t = 0; t < BLOCK_SIZE; ++t) {
        const float p = expf(s[t] - m_new);
        l_i += p;
#pragma unroll
        for (int e = 0; e < APL; ++e) {
          const int d = lane_id + e * 32;
          acc_reg[e] += p * v_tile[t * HEAD_SIZE + d];
        }
      }
      m_i = m_new;

      if (lane_id == 0) {
        m_smem[i] = m_i;
        l_smem[i] = l_i;
      }
#pragma unroll
      for (int e = 0; e < APL; ++e)
        acc_smem[i * HEAD_SIZE + lane_id + e * 32] = acc_reg[e];
    }
    __syncthreads();
  }

  // Write normalized partials (o_X, l_X, m_X) to slot part_idx.
  for (int i = warp_id; i < num_seqs; i += NUM_WARPS) {
    const float l_i = l_smem[i];
    const float m_i = m_smem[i];
    const float inv = (l_i > 0.0f) ? 1.0f / l_i : 0.0f;
    const int base = (i * num_heads + head_idx) * max_num_partitions + part_idx;
    if (lane_id == 0) {
      exp_sums[base] = l_i;
      max_logits[base] = m_i;
    }
    scalar_t* po = tmp_out + static_cast<long>(base) * HEAD_SIZE;
#pragma unroll
    for (int e = 0; e < APL; ++e) {
      const int d = lane_id + e * 32;
      po[d] = static_cast<scalar_t>(acc_smem[i * HEAD_SIZE + d] * inv);
    }
  }
}

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
__global__ void cascade_prefix_kernel(
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ key_cache,
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ common_block_table,
    const int num_seqs,
    const int num_cascade_blocks,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    const int partition_size,
    const int max_num_partitions,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    scalar_t* __restrict__ tmp_out
) {
  cascade_prefix_kernel_impl<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, int>(
      q, key_cache, value_cache, common_block_table, num_seqs, num_cascade_blocks,
      scale, num_heads, num_kv_heads, q_stride, kv_block_stride, kv_head_stride,
      partition_size, max_num_partitions, exp_sums, max_logits, tmp_out);
}

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
__global__ void cascade_prefix_kernel_graph(
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ key_cache,
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ common_block_table,
    const int* __restrict__ num_cascade_blocks_ptr,
    const int num_seqs,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    const int partition_size,
    const int max_num_partitions,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    scalar_t* __restrict__ tmp_out
) {
  cascade_prefix_kernel_impl<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, const int*>(
      q, key_cache, value_cache, common_block_table, num_seqs, num_cascade_blocks_ptr,
      scale, num_heads, num_kv_heads, q_stride, kv_block_stride, kv_head_stride,
      partition_size, max_num_partitions, exp_sums, max_logits, tmp_out);
}

// ===========================================================================
// 2. Private-tail pass: grid (num_heads, num_seqs), 128 threads. Each CTA
//    computes one (head, seq) partial over the seq's own blocks
//    [num_cascade_blocks, num_blocks_i). Mirrors paged_attention_v1's phases.
// ===========================================================================
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, typename CascadeBlocksT>
__device__ void cascade_tail_kernel_impl(
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ key_cache,
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ block_tables,            // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens,                // [num_seqs]
    const CascadeBlocksT num_cascade_blocks_param,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    const int tail_slot,                             // = P_parts
    const int max_num_partitions,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    scalar_t* __restrict__ tmp_out
) {
  const int num_cascade_blocks = get_num_cascade_blocks(num_cascade_blocks_param);
  constexpr int NUM_WARPS = NUM_THREADS / 32;
  const int head_idx = blockIdx.x;
  const int seq_idx = blockIdx.y;
  const int warp_id = threadIdx.x / 32;
  const int lane_id = threadIdx.x % 32;
  const int num_queries_per_kv = num_heads / num_kv_heads;
  const int kv_head_idx = head_idx / num_queries_per_kv;

  const int seq_len = seq_lens[seq_idx];
  const int num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const int start_block = num_cascade_blocks;
  const int base = (seq_idx * num_heads + head_idx) * max_num_partitions + tail_slot;

  extern __shared__ char smem_raw[];
  float* q_smem = reinterpret_cast<float*>(smem_raw);          // [HEAD_SIZE]
  float* logits = q_smem + HEAD_SIZE;                          // [tail tokens]

  // Empty tail (shouldn't happen — current token lives in the tail — but guard).
  if (start_block >= num_blocks) {
    if (threadIdx.x == 0) {
      exp_sums[base] = 0.0f;
      max_logits[base] = -FLT_MAX;
    }
    scalar_t* po = tmp_out + static_cast<long>(base) * HEAD_SIZE;
    for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) po[d] = static_cast<scalar_t>(0);
    return;
  }

  const scalar_t* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;
  for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS)
    q_smem[i] = static_cast<float>(q_ptr[i]);
  __syncthreads();

  const int num_tail_tokens = (num_blocks - start_block) * BLOCK_SIZE;

  // Phase 1: QK + local max.
  float qk_max = -FLT_MAX;
  for (int b = start_block; b < num_blocks; ++b) {
    const int64_t physical = block_tables[seq_idx * max_num_blocks_per_seq + b];
    const cache_t* kb = key_cache + physical * kv_block_stride + kv_head_idx * kv_head_stride;
    for (int t = threadIdx.x; t < BLOCK_SIZE; t += NUM_THREADS) {
      const int token_idx = b * BLOCK_SIZE + t;
      const int li = (b - start_block) * BLOCK_SIZE + t;
      if (token_idx < seq_len) {
        float qk = 0.0f;
        for (int d = 0; d < HEAD_SIZE; ++d)
          qk += q_smem[d] * static_cast<float>(kb[t * HEAD_SIZE + d]);
        qk *= scale;
        logits[li] = qk;
        qk_max = fmaxf(qk_max, qk);
      } else {
        logits[li] = -FLT_MAX;
      }
    }
  }
  // Cross-warp max reduction.
  qk_max = warp_reduce_max(qk_max);
  __shared__ float warp_maxes[NUM_WARPS];
  if (lane_id == 0) warp_maxes[warp_id] = qk_max;
  __syncthreads();
  float block_max = warp_maxes[0];
#pragma unroll
  for (int w = 1; w < NUM_WARPS; ++w) block_max = fmaxf(block_max, warp_maxes[w]);

  // Phase 2: exp + sum.
  float exp_sum = 0.0f;
  for (int i = threadIdx.x; i < num_tail_tokens; i += NUM_THREADS) {
    const int token_idx = start_block * BLOCK_SIZE + i;
    const float val = (token_idx < seq_len) ? expf(logits[i] - block_max) : 0.0f;
    logits[i] = val;
    exp_sum += val;
  }
  exp_sum = warp_reduce_sum(exp_sum);
  __shared__ float warp_sums[NUM_WARPS];
  if (lane_id == 0) warp_sums[warp_id] = exp_sum;
  __syncthreads();
  float total_sum = warp_sums[0];
#pragma unroll
  for (int w = 1; w < NUM_WARPS; ++w) total_sum += warp_sums[w];
  const float inv_sum = 1.0f / (total_sum + 1e-6f);

  // Phase 3: weighted V (normalized within the tail partition).
  float accs[HEAD_SIZE / NUM_THREADS + 1];
  const int elems = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;
  for (int i = 0; i < elems; ++i) accs[i] = 0.0f;
  for (int b = start_block; b < num_blocks; ++b) {
    const int64_t physical = block_tables[seq_idx * max_num_blocks_per_seq + b];
    const cache_t* vb = value_cache + physical * kv_block_stride + kv_head_idx * kv_head_stride;
    for (int t = 0; t < BLOCK_SIZE; ++t) {
      const int token_idx = b * BLOCK_SIZE + t;
      if (token_idx >= seq_len) break;
      const float weight = logits[(b - start_block) * BLOCK_SIZE + t] * inv_sum;
      for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS)
        accs[d / NUM_THREADS] += weight * static_cast<float>(vb[t * HEAD_SIZE + d]);
    }
  }

  // Write partial (o_T normalized, l_T = total_sum, m_T = block_max).
  if (threadIdx.x == 0) {
    exp_sums[base] = total_sum;
    max_logits[base] = block_max;
  }
  scalar_t* po = tmp_out + static_cast<long>(base) * HEAD_SIZE;
  for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS)
    po[d] = static_cast<scalar_t>(accs[d / NUM_THREADS]);
}

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
__global__ void cascade_tail_kernel(
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ key_cache,
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int num_cascade_blocks,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    const int tail_slot,
    const int max_num_partitions,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    scalar_t* __restrict__ tmp_out
) {
  cascade_tail_kernel_impl<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, int>(
      q, key_cache, value_cache, block_tables, seq_lens, num_cascade_blocks, scale,
      num_heads, num_kv_heads, max_num_blocks_per_seq, q_stride, kv_block_stride,
      kv_head_stride, tail_slot, max_num_partitions, exp_sums, max_logits, tmp_out);
}

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
__global__ void cascade_tail_kernel_graph(
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ key_cache,
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int* __restrict__ num_cascade_blocks_ptr,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    const int tail_slot,
    const int max_num_partitions,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    scalar_t* __restrict__ tmp_out
) {
  cascade_tail_kernel_impl<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, const int*>(
      q, key_cache, value_cache, block_tables, seq_lens, num_cascade_blocks_ptr, scale,
      num_heads, num_kv_heads, max_num_blocks_per_seq, q_stride, kv_block_stride,
      kv_head_stride, tail_slot, max_num_partitions, exp_sums, max_logits, tmp_out);
}

// ===========================================================================
// 3. Merge: grid (num_heads, num_seqs). Combines all (P_parts + 1) partial
//    slots per (seq, head) via LSE recombination. Takes the partition count
//    EXPLICITLY (the v2 reduce's seq_len/HEAD_SIZE heuristic does not hold).
// ===========================================================================
template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS>
__global__ void cascade_reduce_kernel(
    scalar_t* __restrict__ out,                      // [num_seqs, num_heads, head_size]
    const float* __restrict__ exp_sums,
    const float* __restrict__ max_logits,
    const scalar_t* __restrict__ tmp_out,
    const int num_partitions,                        // P_parts + 1
    const int max_num_partitions,
    const int num_heads,
    const int q_stride
) {
  const int head_idx = blockIdx.x;
  const int seq_idx = blockIdx.y;
  const int base = (seq_idx * num_heads + head_idx) * max_num_partitions;
  scalar_t* dst = out + seq_idx * q_stride + head_idx * HEAD_SIZE;

  float gmax = -FLT_MAX;
  for (int p = 0; p < num_partitions; ++p)
    if (exp_sums[base + p] > 0.0f) gmax = fmaxf(gmax, max_logits[base + p]);

  if (gmax == -FLT_MAX) {  // all partitions empty
    for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) dst[d] = static_cast<scalar_t>(0);
    return;
  }

  float total = 0.0f;
  float acc[HEAD_SIZE / NUM_THREADS + 1];
  const int elems = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;
  for (int i = 0; i < elems; ++i) acc[i] = 0.0f;

  for (int p = 0; p < num_partitions; ++p) {
    const float l = exp_sums[base + p];
    if (l <= 0.0f) continue;
    const float w = expf(max_logits[base + p] - gmax) * l;
    total += w;
    const scalar_t* po = tmp_out + static_cast<long>(base + p) * HEAD_SIZE;
    for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS)
      acc[d / NUM_THREADS] += w * static_cast<float>(po[d]);
  }

  const float inv = 1.0f / (total + 1e-6f);
  for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS)
    dst[d] = static_cast<scalar_t>(acc[d / NUM_THREADS] * inv);
}

// ===========================================================================
// Launcher — allocates nothing; scratch is provided by the caller.
// ===========================================================================
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_cascade_launcher(
    scalar_t* out, const scalar_t* q, const cache_t* key_cache,
    const cache_t* value_cache, const int* block_tables, const int* seq_lens,
    const int* common_block_table, int num_cascade_blocks, float scale,
    int num_seqs, int num_heads, int num_kv_heads, int max_num_blocks_per_seq,
    int q_stride, int kv_block_stride, int kv_head_stride, int partition_size,
    float* exp_sums, float* max_logits, scalar_t* tmp_out, cudaStream_t stream) {
  const int blocks_per_part = partition_size / BLOCK_SIZE;
  const int p_parts = (num_cascade_blocks + blocks_per_part - 1) / blocks_per_part;
  const int max_num_partitions = p_parts + 1;  // prefix slots + 1 tail slot

  // --- Prefix pass (amortized) ---
  dim3 prefix_grid(num_heads, p_parts);
  size_t prefix_smem = (2 * static_cast<size_t>(num_seqs) * HEAD_SIZE +
                        2 * static_cast<size_t>(num_seqs) +
                        2 * static_cast<size_t>(BLOCK_SIZE) * HEAD_SIZE) *
                       sizeof(float);
  constexpr int kDefaultSmemCap = 48 * 1024;
  auto prefix_kfn = &cascade_prefix_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS>;
  if (prefix_smem > kDefaultSmemCap) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(prefix_kfn),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(prefix_smem)));
  }
  prefix_kfn<<<prefix_grid, NUM_THREADS, prefix_smem, stream>>>(
      q, key_cache, value_cache, common_block_table, num_seqs, num_cascade_blocks,
      scale, num_heads, num_kv_heads, q_stride, kv_block_stride, kv_head_stride,
      partition_size, max_num_partitions, exp_sums, max_logits, tmp_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // --- Tail pass ---
  dim3 tail_grid(num_heads, num_seqs);
  size_t tail_smem = (static_cast<size_t>(HEAD_SIZE) +
                      static_cast<size_t>(max_num_blocks_per_seq) * BLOCK_SIZE) *
                     sizeof(float);
  auto tail_kfn = &cascade_tail_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS>;
  if (tail_smem > kDefaultSmemCap) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(tail_kfn),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(tail_smem)));
  }
  tail_kfn<<<tail_grid, NUM_THREADS, tail_smem, stream>>>(
      q, key_cache, value_cache, block_tables, seq_lens, num_cascade_blocks, scale,
      num_heads, num_kv_heads, max_num_blocks_per_seq, q_stride, kv_block_stride,
      kv_head_stride, /*tail_slot=*/p_parts, max_num_partitions, exp_sums, max_logits,
      tmp_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // --- Merge ---
  dim3 reduce_grid(num_heads, num_seqs);
  cascade_reduce_kernel<scalar_t, HEAD_SIZE, NUM_THREADS><<<reduce_grid, NUM_THREADS, 0, stream>>>(
      out, exp_sums, max_logits, tmp_out, /*num_partitions=*/p_parts + 1,
      max_num_partitions, num_heads, q_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS>
void paged_attention_cascade_graph_launcher(
    scalar_t* out, const scalar_t* q, const cache_t* key_cache,
    const cache_t* value_cache, const int* block_tables, const int* seq_lens,
    const int* common_block_table, const int* num_cascade_blocks_ptr,
    int max_cascade_blocks, float scale,
    int num_seqs, int num_heads, int num_kv_heads, int max_num_blocks_per_seq,
    int q_stride, int kv_block_stride, int kv_head_stride, int partition_size,
    float* exp_sums, float* max_logits, scalar_t* tmp_out, cudaStream_t stream) {
  const int blocks_per_part = partition_size / BLOCK_SIZE;
  const int max_p_parts = (max_cascade_blocks + blocks_per_part - 1) / blocks_per_part;
  const int max_num_partitions = max_p_parts + 1;  // prefix slots + 1 tail slot

  // --- Prefix pass (amortized) ---
  dim3 prefix_grid(num_heads, max_p_parts);
  size_t prefix_smem = (2 * static_cast<size_t>(num_seqs) * HEAD_SIZE +
                        2 * static_cast<size_t>(num_seqs) +
                        2 * static_cast<size_t>(BLOCK_SIZE) * HEAD_SIZE) *
                       sizeof(float);
  constexpr int kDefaultSmemCap = 48 * 1024;
  auto prefix_kfn = &cascade_prefix_kernel_graph<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS>;
  if (prefix_smem > kDefaultSmemCap) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(prefix_kfn),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(prefix_smem)));
  }
  prefix_kfn<<<prefix_grid, NUM_THREADS, prefix_smem, stream>>>(
      q, key_cache, value_cache, common_block_table, num_cascade_blocks_ptr, num_seqs,
      scale, num_heads, num_kv_heads, q_stride, kv_block_stride, kv_head_stride,
      partition_size, max_num_partitions, exp_sums, max_logits, tmp_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // --- Tail pass ---
  dim3 tail_grid(num_heads, num_seqs);
  size_t tail_smem = (static_cast<size_t>(HEAD_SIZE) +
                      static_cast<size_t>(max_num_blocks_per_seq) * BLOCK_SIZE) *
                     sizeof(float);
  auto tail_kfn = &cascade_tail_kernel_graph<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS>;
  if (tail_smem > kDefaultSmemCap) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(tail_kfn),
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(tail_smem)));
  }
  tail_kfn<<<tail_grid, NUM_THREADS, tail_smem, stream>>>(
      q, key_cache, value_cache, block_tables, seq_lens, num_cascade_blocks_ptr, scale,
      num_heads, num_kv_heads, max_num_blocks_per_seq, q_stride, kv_block_stride,
      kv_head_stride, /*tail_slot=*/max_p_parts, max_num_partitions, exp_sums, max_logits,
      tmp_out);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // --- Merge ---
  dim3 reduce_grid(num_heads, num_seqs);
  cascade_reduce_kernel<scalar_t, HEAD_SIZE, NUM_THREADS><<<reduce_grid, NUM_THREADS, 0, stream>>>(
      out, exp_sums, max_logits, tmp_out, /*num_partitions=*/max_p_parts + 1,
      max_num_partitions, num_heads, q_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Explicit launcher instantiations: {fp16, bf16, float} x {64, 128} x block 16.
#define INSTANTIATE_CASCADE_LAUNCHER(SCALAR_T, HEAD_SIZE)                       \
  template void                                                                \
  paged_attention_cascade_launcher<SCALAR_T, SCALAR_T, HEAD_SIZE, 16, 128>(    \
      SCALAR_T*, const SCALAR_T*, const SCALAR_T*, const SCALAR_T*,            \
      const int*, const int*, const int*, int, float, int, int, int, int, int, \
      int, int, int, float*, float*, SCALAR_T*, cudaStream_t);

INSTANTIATE_CASCADE_LAUNCHER(__half, 64)
INSTANTIATE_CASCADE_LAUNCHER(__half, 128)
INSTANTIATE_CASCADE_LAUNCHER(__nv_bfloat16, 64)
INSTANTIATE_CASCADE_LAUNCHER(__nv_bfloat16, 128)
INSTANTIATE_CASCADE_LAUNCHER(float, 64)
INSTANTIATE_CASCADE_LAUNCHER(float, 128)


// Explicit graph launcher instantiations: {fp16, bf16, float} x {64, 128} x block 16.
#define INSTANTIATE_CASCADE_GRAPH_LAUNCHER(SCALAR_T, HEAD_SIZE)                  \
  template void                                                                  \
  paged_attention_cascade_graph_launcher<SCALAR_T, SCALAR_T, HEAD_SIZE, 16, 128>( \
      SCALAR_T*, const SCALAR_T*, const SCALAR_T*, const SCALAR_T*,              \
      const int*, const int*, const int*, const int*, int, float, int, int, int, \
      int, int, int, int, int, float*, float*, SCALAR_T*, cudaStream_t);

INSTANTIATE_CASCADE_GRAPH_LAUNCHER(__half, 64)
INSTANTIATE_CASCADE_GRAPH_LAUNCHER(__half, 128)
INSTANTIATE_CASCADE_GRAPH_LAUNCHER(__nv_bfloat16, 64)
INSTANTIATE_CASCADE_GRAPH_LAUNCHER(__nv_bfloat16, 128)
INSTANTIATE_CASCADE_GRAPH_LAUNCHER(float, 64)
INSTANTIATE_CASCADE_GRAPH_LAUNCHER(float, 128)

#undef INSTANTIATE_CASCADE_GRAPH_LAUNCHER
#undef INSTANTIATE_CASCADE_LAUNCHER

}  // namespace tnd

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

#ifdef TND_ENABLE_FP8
#include <cuda_fp8.h>
#endif

namespace tnd {

// Store one K/V element into the paged cache. For non-fp8 cache_t this is an
// identity copy (same SASS as the pre-FP8 kernel). For fp8 cache_t, quantize
// via the saturating fp8 e4m3 constructor with the per-layer scale.
//
// inv_scale = 1.0 / scale; computed on the host in the launcher so the kernel
// hot path has no divisions. Legacy launches pass scale=1.0f so inv_scale is
// also 1.0f and the multiplication folds out at the source level.
template <typename src_t, typename cache_t>
__device__ __forceinline__ void store_kv(
    cache_t *__restrict__ dst, int idx, src_t val, float inv_scale) {
#ifdef TND_ENABLE_FP8
  if constexpr (std::is_same<cache_t, __nv_fp8_e4m3>::value) {
    // __nv_fp8_e4m3(float) ctor saturates to E4M3 range [-448, +448].
    dst[idx] = __nv_fp8_e4m3(static_cast<float>(val) * inv_scale);
    return;
  }
#endif
  // Legacy path: cache_t == src_t in every legacy instantiation; the
  // multiplication-by-1.0 / cast is bit-identical to `dst[idx] = src[idx]`.
  dst[idx] = static_cast<cache_t>(val);
}

// Reshape and cache kernel — writes key/value from dense token layout to paged
// block layout. Both key and value cache layout: [num_blocks, num_kv_heads,
// block_size, head_size]. Per block per head, sub-layout is [block_size,
// head_size] (contiguous). This matches the paged attention kernel's access
// pattern:
//     k[token_in_block * head_size + d]
//
// Templated on:
//   scalar_t  — dense input dtype (fp16/bf16/fp32)
//   cache_t   — paged cache storage dtype (same as scalar_t for legacy;
//               __nv_fp8_e4m3 under TND_ENABLE_FP8 for the FP8 KV path)
template <typename scalar_t, typename cache_t, int BLOCK_SIZE>
__global__ void reshape_and_cache_kernel(
    const scalar_t *__restrict__ key,   // [num_tokens, num_kv_heads, head_size]
    const scalar_t *__restrict__ value, // [num_tokens, num_kv_heads, head_size]
    cache_t *__restrict__ key_cache, // [num_blocks, num_kv_heads, block_size,
                                     // head_size]
    cache_t *__restrict__ value_cache,    // [num_blocks, num_kv_heads,
                                          // block_size, head_size]
    const int *__restrict__ slot_mapping, // [num_tokens]
    const float *__restrict__ k_scale_ptr, const float *__restrict__ v_scale_ptr,
    const int num_kv_heads, const int head_size, const int key_stride,
    const int value_stride, const int num_tokens) {
  const int token_idx = blockIdx.x;
  if (token_idx >= num_tokens)
    return;

  const int slot = slot_mapping[token_idx];
  if (slot < 0)
    return; // Padding token

  // FP8 KV: read per-layer scales and pre-compute the inverse ONCE per BLOCK
  // (thread 0 computes, broadcasts via shared memory). The kernel hot path
  // multiplies by inv_scale; without this hoist, every thread in the block
  // would do its own `1.0f / *ptr` (~512 redundant fdivs per block on the
  // 256-thread × 2-y default tile). Pointer-stable across CUDA graph captures
  // (T-TRT-KV-FP8-GRAPHS); non-fp8 instantiations elide the broadcast at
  // compile time via `if constexpr` and use the identity 1.0f.
  float inv_k_scale = 1.0f;
  float inv_v_scale = 1.0f;
#ifdef TND_ENABLE_FP8
  if constexpr (std::is_same<cache_t, __nv_fp8_e4m3>::value) {
    __shared__ float s_inv_k;
    __shared__ float s_inv_v;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      s_inv_k = 1.0f / *k_scale_ptr;
      s_inv_v = 1.0f / *v_scale_ptr;
    }
    __syncthreads();
    inv_k_scale = s_inv_k;
    inv_v_scale = s_inv_v;
  }
#endif

  // block_id is 64-bit so the cache offset below is computed in 64 bits. One
  // layer of a large pool holds more than 2^31 elements (553,746 blocks x
  // 4,096 elements on 1xB300 Qwen2.5-1.5B); an int offset wraps there.
  const int64_t block_id = slot / BLOCK_SIZE;
  const int block_offset = slot % BLOCK_SIZE;

  // Process each head
  for (int head = threadIdx.y; head < num_kv_heads; head += blockDim.y) {
    const scalar_t *k_src = key + token_idx * key_stride + head * head_size;
    const scalar_t *v_src = value + token_idx * value_stride + head * head_size;

    // Key cache: [num_blocks, num_kv_heads, block_size, head_size]
    // Per-head base: key_cache + (block_id * num_kv_heads + head) * block_size
    // * head_size. Slot position within head: block_offset * head_size
    // (coalesced writes across d)
    cache_t *k_dst =
        key_cache + (block_id * num_kv_heads + head) * BLOCK_SIZE * head_size +
        block_offset * head_size;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
      store_kv(k_dst, d, k_src[d], inv_k_scale);
    }

    // Value cache: same layout [num_blocks, num_kv_heads, block_size,
    // head_size]
    cache_t *v_dst =
        value_cache +
        (block_id * num_kv_heads + head) * BLOCK_SIZE * head_size +
        block_offset * head_size;
    for (int d = threadIdx.x; d < head_size; d += blockDim.x) {
      store_kv(v_dst, d, v_src[d], inv_v_scale);
    }
  }
}

// Reshape and cache MLA kernel — writes the per-token latent vector
// (ckv + k_pe, no head dimension) from dense token layout into the paged
// latent cache. Latent cache layout: [num_blocks, block_size, latent_dim],
// per-block sub-layout [block_size, latent_dim] (contiguous). This mirrors
// reshape_and_cache but the MLA cache has NO num_kv_heads term — MLA collapses
// K/V into a single shared latent (MQA over the latent). `latent_dim` is a
// runtime value (Lkv + R, e.g. 576); BLOCK_SIZE is a template parameter.
template <typename scalar_t, int BLOCK_SIZE>
__global__ void reshape_and_cache_mla_kernel(
    const scalar_t *__restrict__ latent,  // [num_tokens, latent_dim]
    scalar_t *__restrict__ latent_cache,  // [num_blocks, block_size, latent_dim]
    const int *__restrict__ slot_mapping, // [num_tokens]
    const int latent_dim, const int latent_stride, const int num_tokens) {
  const int token_idx = blockIdx.x;
  if (token_idx >= num_tokens)
    return;

  const int slot = slot_mapping[token_idx];
  if (slot < 0)
    return; // Padding / embed sentinel token

  const int64_t block_id = slot / BLOCK_SIZE; // 64-bit: see reshape_and_cache_kernel
  const int block_offset = slot % BLOCK_SIZE;

  const scalar_t *src = latent + token_idx * latent_stride;

  // Latent cache: [num_blocks, block_size, latent_dim]
  // Per-token base: latent_cache + (block_id * block_size + block_offset) *
  // latent_dim (coalesced writes across the latent dim).
  scalar_t *dst =
      latent_cache + (block_id * BLOCK_SIZE + block_offset) * latent_dim;
  for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
    dst[d] = src[d];
  }
}

// Swap blocks between two caches (GPU↔GPU or CPU↔GPU)
__global__ void
copy_blocks_kernel(const int64_t *__restrict__ block_mapping, // [num_pairs, 2]
                   const float *__restrict__ src_cache,
                   float *__restrict__ dst_cache, const int numel_per_block) {
  const int pair_idx = blockIdx.x;
  const int64_t src_block = block_mapping[pair_idx * 2];
  const int64_t dst_block = block_mapping[pair_idx * 2 + 1];

  const float *src = src_cache + src_block * numel_per_block;
  float *dst = dst_cache + dst_block * numel_per_block;

  for (int i = threadIdx.x + blockIdx.y * blockDim.x; i < numel_per_block;
       i += blockDim.x * gridDim.y) {
    dst[i] = src[i];
  }
}

// =========================================================================
// Explicit kernel template instantiations
// Pattern for new signature: <SCALAR_T, CACHE_T, BLOCK_SIZE>(
//   const SCALAR_T*, const SCALAR_T*, CACHE_T*, CACHE_T*, const int*,
//   const float *, const float *,   <-- T-TRT-KV-FP8-GRAPHS: pointer ABI
//   const int, const int, const int, const int, const int)
// =========================================================================

// fp32 — cache_t == scalar_t (legacy). bs ∈ {4, 16, 32}.
template __global__ void
reshape_and_cache_kernel<float, float, 4>(const float *, const float *, float *,
                                          float *, const int *, const float *,
                                          const float *, const int, const int,
                                          const int, const int, const int);

template __global__ void reshape_and_cache_kernel<float, float, 16>(
    const float *, const float *, float *, float *, const int *, const float *,
    const float *, const int, const int, const int, const int, const int);

template __global__ void reshape_and_cache_kernel<float, float, 32>(
    const float *, const float *, float *, float *, const int *, const float *,
    const float *, const int, const int, const int, const int, const int);

// __half — cache_t == scalar_t. bs ∈ {8, 16, 32}.
template __global__ void reshape_and_cache_kernel<__half, __half, 8>(
    const __half *, const __half *, __half *, __half *, const int *,
    const float *, const float *, const int, const int, const int, const int,
    const int);

template __global__ void reshape_and_cache_kernel<__half, __half, 16>(
    const __half *, const __half *, __half *, __half *, const int *,
    const float *, const float *, const int, const int, const int, const int,
    const int);

template __global__ void reshape_and_cache_kernel<__half, __half, 32>(
    const __half *, const __half *, __half *, __half *, const int *,
    const float *, const float *, const int, const int, const int, const int,
    const int);

// __nv_bfloat16 — cache_t == scalar_t. bs ∈ {8, 16, 32}. Pure typed scalar
// copy; dtype-agnostic kernel body (see B1 design).
template __global__ void
reshape_and_cache_kernel<__nv_bfloat16, __nv_bfloat16, 8>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *,
    __nv_bfloat16 *, const int *, const float *, const float *, const int,
    const int, const int, const int, const int);

template __global__ void
reshape_and_cache_kernel<__nv_bfloat16, __nv_bfloat16, 16>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *,
    __nv_bfloat16 *, const int *, const float *, const float *, const int,
    const int, const int, const int, const int);

template __global__ void
reshape_and_cache_kernel<__nv_bfloat16, __nv_bfloat16, 32>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *,
    __nv_bfloat16 *, const int *, const float *, const float *, const int,
    const int, const int, const int, const int);

#ifdef TND_ENABLE_FP8
// FP8 (E4M3) cache storage with __half or __nv_bfloat16 input. BLOCK_SIZE ∈
// {8, 16, 32}. Input/compute dtype stays fp16/bf16; only storage is fp8.
// Per spec §2.6 (B1-P2). Gated on CUDA ≥ 11.8 + TND_ENABLE_FP8 via CMake.
template __global__ void reshape_and_cache_kernel<__half, __nv_fp8_e4m3, 8>(
    const __half *, const __half *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *,
    const int *, const float *, const float *, const int, const int, const int,
    const int, const int);

template __global__ void reshape_and_cache_kernel<__half, __nv_fp8_e4m3, 16>(
    const __half *, const __half *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *,
    const int *, const float *, const float *, const int, const int, const int,
    const int, const int);

template __global__ void reshape_and_cache_kernel<__half, __nv_fp8_e4m3, 32>(
    const __half *, const __half *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *,
    const int *, const float *, const float *, const int, const int, const int,
    const int, const int);

template __global__ void
reshape_and_cache_kernel<__nv_bfloat16, __nv_fp8_e4m3, 8>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_fp8_e4m3 *,
    __nv_fp8_e4m3 *, const int *, const float *, const float *, const int,
    const int, const int, const int, const int);

template __global__ void
reshape_and_cache_kernel<__nv_bfloat16, __nv_fp8_e4m3, 16>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_fp8_e4m3 *,
    __nv_fp8_e4m3 *, const int *, const float *, const float *, const int,
    const int, const int, const int, const int);

template __global__ void
reshape_and_cache_kernel<__nv_bfloat16, __nv_fp8_e4m3, 32>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_fp8_e4m3 *,
    __nv_fp8_e4m3 *, const int *, const float *, const float *, const int,
    const int, const int, const int, const int);
#endif // TND_ENABLE_FP8


// MLA latent-cache kernel instantiations — fp16 + bf16, block_size {8, 16, 32}.
// No float instantiation (MLA path is fp16/bf16 only).
template __global__ void
reshape_and_cache_mla_kernel<__half, 8>(const __half *, __half *, const int *,
                                        int, int, int);
template __global__ void
reshape_and_cache_mla_kernel<__half, 16>(const __half *, __half *, const int *,
                                         int, int, int);
template __global__ void
reshape_and_cache_mla_kernel<__half, 32>(const __half *, __half *, const int *,
                                         int, int, int);
template __global__ void
reshape_and_cache_mla_kernel<__nv_bfloat16, 8>(const __nv_bfloat16 *,
                                               __nv_bfloat16 *, const int *, int,
                                               int, int);
template __global__ void
reshape_and_cache_mla_kernel<__nv_bfloat16, 16>(const __nv_bfloat16 *,
                                                __nv_bfloat16 *, const int *,
                                                int, int, int);
template __global__ void
reshape_and_cache_mla_kernel<__nv_bfloat16, 32>(const __nv_bfloat16 *,
                                                __nv_bfloat16 *, const int *,
                                                int, int, int);
// =========================================================================
// Launcher: dispatches on block_size, scalar_t, and cache_t.
// Public signature takes scale (not inv_scale) for caller convenience;
// the inverse is computed once on the host so the kernel hot path has
// no division.
// =========================================================================
template <typename scalar_t, typename cache_t, int BLOCK_SIZE>
void reshape_and_cache_launcher(const scalar_t *key, const scalar_t *value,
                                cache_t *key_cache, cache_t *value_cache,
                                const int *slot_mapping,
                                const float *k_scale_ptr,
                                const float *v_scale_ptr,
                                int num_tokens, int num_kv_heads,
                                int head_size, int key_stride, int value_stride,
                                cudaStream_t stream) {

  if (num_tokens == 0)
    return;


  dim3 grid(num_tokens);
  // Up to 512 threads total across (head_size, num_kv_heads)
  int tx = head_size > 256 ? 256 : head_size;
  int ty = (512 / tx);
  if (ty > num_kv_heads)
    ty = num_kv_heads;
  if (ty < 1)
    ty = 1;
  dim3 block(tx, ty);

  reshape_and_cache_kernel<scalar_t, cache_t, BLOCK_SIZE>
      <<<grid, block, 0, stream>>>(key, value, key_cache, value_cache,
                                   slot_mapping, k_scale_ptr, v_scale_ptr,
                                   num_kv_heads, head_size, key_stride,
                                   value_stride, num_tokens);
}

// =========================================================================
// Launcher instantiations — dispatched from torch_bindings.cpp
// =========================================================================

// __half — cache_t == scalar_t. bs ∈ {8, 16, 32}.
template void reshape_and_cache_launcher<__half, __half, 8>(
    const __half *, const __half *, __half *, __half *, const int *,
    const float *, const float *, int, int, int, int, int, cudaStream_t);
template void reshape_and_cache_launcher<__half, __half, 16>(
    const __half *, const __half *, __half *, __half *, const int *,
    const float *, const float *, int, int, int, int, int, cudaStream_t);
template void reshape_and_cache_launcher<__half, __half, 32>(
    const __half *, const __half *, __half *, __half *, const int *,
    const float *, const float *, int, int, int, int, int, cudaStream_t);

// __nv_bfloat16 — cache_t == scalar_t. bs ∈ {8, 16, 32}.
template void reshape_and_cache_launcher<__nv_bfloat16, __nv_bfloat16, 8>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *,
    __nv_bfloat16 *, const int *, const float *, const float *, int, int, int, int, int,
    cudaStream_t);
template void reshape_and_cache_launcher<__nv_bfloat16, __nv_bfloat16, 16>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *,
    __nv_bfloat16 *, const int *, const float *, const float *, int, int, int, int, int,
    cudaStream_t);
template void reshape_and_cache_launcher<__nv_bfloat16, __nv_bfloat16, 32>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_bfloat16 *,
    __nv_bfloat16 *, const int *, const float *, const float *, int, int, int, int, int,
    cudaStream_t);

// float — cache_t == scalar_t. bs ∈ {16, 32} (legacy parity).
template void reshape_and_cache_launcher<float, float, 16>(
    const float *, const float *, float *, float *, const int *,
    const float *, const float *, int, int, int, int, int, cudaStream_t);
template void reshape_and_cache_launcher<float, float, 32>(
    const float *, const float *, float *, float *, const int *,
    const float *, const float *, int, int, int, int, int, cudaStream_t);

#ifdef TND_ENABLE_FP8
// FP8 (E4M3) cache_t with fp16/bf16 input. bs ∈ {8, 16, 32}.
template void reshape_and_cache_launcher<__half, __nv_fp8_e4m3, 8>(
    const __half *, const __half *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *,
    const int *, const float *, const float *, int, int, int, int, int, cudaStream_t);
template void reshape_and_cache_launcher<__half, __nv_fp8_e4m3, 16>(
    const __half *, const __half *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *,
    const int *, const float *, const float *, int, int, int, int, int, cudaStream_t);
template void reshape_and_cache_launcher<__half, __nv_fp8_e4m3, 32>(
    const __half *, const __half *, __nv_fp8_e4m3 *, __nv_fp8_e4m3 *,
    const int *, const float *, const float *, int, int, int, int, int, cudaStream_t);
template void reshape_and_cache_launcher<__nv_bfloat16, __nv_fp8_e4m3, 8>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_fp8_e4m3 *,
    __nv_fp8_e4m3 *, const int *, const float *, const float *, int, int, int, int, int,
    cudaStream_t);
template void reshape_and_cache_launcher<__nv_bfloat16, __nv_fp8_e4m3, 16>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_fp8_e4m3 *,
    __nv_fp8_e4m3 *, const int *, const float *, const float *, int, int, int, int, int,
    cudaStream_t);
template void reshape_and_cache_launcher<__nv_bfloat16, __nv_fp8_e4m3, 32>(
    const __nv_bfloat16 *, const __nv_bfloat16 *, __nv_fp8_e4m3 *,
    __nv_fp8_e4m3 *, const int *, const float *, const float *, int, int, int, int, int,
    cudaStream_t);
#endif // TND_ENABLE_FP8

// MLA latent-cache launcher: dispatches on block_size and dtype. Writes the
// per-token latent vector into the [num_blocks, block_size, latent_dim] cache.
template <typename scalar_t, int BLOCK_SIZE>
void reshape_and_cache_mla_launcher(const scalar_t *latent,
                                    scalar_t *latent_cache,
                                    const int *slot_mapping, int num_tokens,
                                    int latent_dim, int latent_stride,
                                    cudaStream_t stream) {
  if (num_tokens == 0)
    return;

  dim3 grid(num_tokens);
  // One block per token; up to 512 threads spread across the latent dim.
  int tx = latent_dim > 512 ? 512 : latent_dim;
  if (tx < 1)
    tx = 1;
  dim3 block(tx);

  reshape_and_cache_mla_kernel<scalar_t, BLOCK_SIZE><<<grid, block, 0, stream>>>(
      latent, latent_cache, slot_mapping, latent_dim, latent_stride,
      num_tokens);
}

// MLA launcher instantiations — fp16 + bf16, block_size {8, 16, 32}.
template void reshape_and_cache_mla_launcher<__half, 8>(const __half *,
                                                        __half *, const int *,
                                                        int, int, int,
                                                        cudaStream_t);
template void reshape_and_cache_mla_launcher<__half, 16>(const __half *,
                                                         __half *, const int *,
                                                         int, int, int,
                                                         cudaStream_t);
template void reshape_and_cache_mla_launcher<__half, 32>(const __half *,
                                                         __half *, const int *,
                                                         int, int, int,
                                                         cudaStream_t);
template void reshape_and_cache_mla_launcher<__nv_bfloat16, 8>(
    const __nv_bfloat16 *, __nv_bfloat16 *, const int *, int, int, int,
    cudaStream_t);
template void reshape_and_cache_mla_launcher<__nv_bfloat16, 16>(
    const __nv_bfloat16 *, __nv_bfloat16 *, const int *, int, int, int,
    cudaStream_t);
template void reshape_and_cache_mla_launcher<__nv_bfloat16, 32>(
    const __nv_bfloat16 *, __nv_bfloat16 *, const int *, int, int, int,
    cudaStream_t);

// ---------------------------------------------------------------------------
// block_table_to_csr — fused (block_table, seq_lens) -> FlashInfer paged-KV CSR
// in ONE kernel with NO host sync. Replaces the ~10-launch pure-PyTorch builder
// (the masked_select host-sync was 66% of the MLA decode prepare() — v45 profile).
//
//   block_table   : [num_seqs, max_blocks_per_seq] int32
//   seq_lens      : [num_seqs] int32
//   indptr        : [num_seqs + 1] int32  — cumulative block counts (CSR offsets)
//   indices       : [num_seqs * max_blocks_per_seq] int32 — OVER-ALLOCATED; the
//                   logical length is indptr[num_seqs]. FlashInfer reads
//                   indices[indptr[i]:indptr[i+1]] per seq, so trailing entries
//                   are ignored (identical convention to the graph-mode CSR buffer).
//   last_page_len : [num_seqs] int32
//
// One block, blockDim.x >= num_seqs (caller guarantees num_seqs <= 1024). A serial
// exclusive scan by thread 0 over num_seqs (small) builds indptr; each thread then
// gathers its row's valid blocks into the compact CSR position.
// ---------------------------------------------------------------------------
__global__ void block_table_to_csr_kernel(
    const int *__restrict__ block_table, const int *__restrict__ seq_lens,
    int page_size, int num_seqs, int max_blocks_per_seq,
    int *__restrict__ indptr, int *__restrict__ indices,
    int *__restrict__ last_page_len) {
  extern __shared__ int s_off[]; // [num_seqs + 1] : inclusive-scan workspace
  const int i = threadIdx.x;
  int blocks_i = 0;
  if (i < num_seqs) {
    const int sl = seq_lens[i];
    blocks_i = (sl + page_size - 1) / page_size;
    last_page_len[i] = sl > 0 ? ((sl - 1) % page_size + 1) : 0;
    s_off[i + 1] = blocks_i;
  }
  if (i == 0)
    s_off[0] = 0;
  __syncthreads();
  if (i == 0) {
    for (int k = 0; k < num_seqs; ++k)
      s_off[k + 1] += s_off[k]; // inclusive scan in place
    for (int k = 0; k <= num_seqs; ++k)
      indptr[k] = s_off[k];
  }
  __syncthreads();
  if (i < num_seqs) {
    const int base = s_off[i];
    const int *row = block_table + (long)i * max_blocks_per_seq;
    for (int j = 0; j < blocks_i; ++j)
      indices[base + j] = row[j];
  }
}

void block_table_to_csr_launcher(const int *block_table, const int *seq_lens,
                                 int page_size, int num_seqs,
                                 int max_blocks_per_seq, int *indptr,
                                 int *indices, int *last_page_len,
                                 cudaStream_t stream) {
  if (num_seqs == 0)
    return;
  int threads = ((num_seqs + 31) / 32) * 32;
  if (threads < 32)
    threads = 32;
  if (threads > 1024)
    threads = 1024; // caller guarantees num_seqs <= 1024
  size_t shmem = (size_t)(num_seqs + 1) * sizeof(int);
  block_table_to_csr_kernel<<<1, threads, shmem, stream>>>(
      block_table, seq_lens, page_size, num_seqs, max_blocks_per_seq, indptr,
      indices, last_page_len);
}

} // namespace tnd

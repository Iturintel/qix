// =============================================================================
// paged_attention_tma.cu — SM90+ TMA-based paged attention kernel (v3).
//
// Replaces the per-thread scalar K/V load loop in paged_attention_kernel (v2)
// with a single TMA cp.async.bulk tile load per KV block. TMA moves the entire
// [BLOCK_SIZE, HEAD_SIZE] tile from global to shared memory in one hardware
// transaction, freeing registers and overlapping data movement with compute.
//
// Compatibility: SM90+ only (H100, H200, B200). SM80 (A100) uses the v2 kernel.
// =============================================================================

#include "csrc/attention/paged_attention_tma.cuh"
#include "csrc/attention/attention_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifdef TND_ENABLE_FP8
#include <cuda_fp8.h>
#endif
#include <cuda/std/type_traits>

// Host-side gate needs getenv / fprintf.
#include <cstdio>
#include <cstdlib>
#include <atomic>

namespace tnd {

// =============================================================================
// TMA activation gate — the single definition for every dispatch site.
// Declared in paged_attention_tma.cuh; see that header for the resolution
// order and for the precise scope of what the launch-failure latch does and
// does not prove.
// =============================================================================

// -1 = undecided, 0 = v2 (TMA off), 1 = TMA on. Latched on first resolution.
static int tnd_tma_state = -1;

void tnd_tma_latch_off(cudaError_t err) {
  // Idempotent: only the first failure reports. Subsequent calls are silent so
  // a per-step decode loop cannot spam the log.
  if (tnd_tma_state == 0) return;
  tnd_tma_state = 0;
  std::fprintf(stderr,
               "[tnd] TMA (v3) paged-attention launch failed (%s); latching "
               "OFF for this process and falling back to the v2 kernel. Set "
               "TND_ENABLE_TMA=0 to skip TMA entirely.\n",
               cudaGetErrorString(err));
  std::fflush(stderr);
}

bool tnd_sm90_supported() {
  if (tnd_tma_state != -1) {
    return tnd_tma_state == 1;
  }

  // Operator kill switch takes precedence over every other consideration —
  // it must work even if device queries would fail.
  const char* env = std::getenv("TND_ENABLE_TMA");
  const bool forced_off = (env != nullptr && env[0] == '0');
  const bool forced_on = (env != nullptr && env[0] == '1');
  if (forced_off) {
    tnd_tma_state = 0;
    return false;
  }

  // Hardware capability. TMA (cp.async.bulk) requires SM90+; on anything older
  // the instruction does not exist, so v2 is the only correct path.
  // Query failures are treated as "not supported" — falling back to the proven
  // kernel is always safe, and a driver that cannot answer this is not one to
  // run an unverified kernel on.
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();  // clear, do not leak this into the caller's stream
    tnd_tma_state = 0;
    return false;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
    cudaGetLastError();
    tnd_tma_state = 0;
    return false;
  }
  if (prop.major < 9) {
    tnd_tma_state = 0;
    return false;
  }

  // SM90+: TMA is the default. forced_on additionally means "do not let the
  // launch-failure latch turn it off" — used to hold the arm fixed during an
  // A/B measurement so a mid-run fallback cannot silently mix two kernels
  // into one number.
  tnd_tma_state = 1;
  (void)forced_on;
  return true;
}

bool tnd_tma_latch_armed() {
  const char* env = std::getenv("TND_ENABLE_TMA");
  return !(env != nullptr && env[0] == '1');
}

// Once-per-process TMA engagement marker. Called by the dispatch macros
// (csrc/_paged_cuda.cpp and csrc/torch_bindings.cpp) AFTER the TMA launch
// succeeds (cudaGetLastError is clean and the latch did not fire). Fires
// exactly once per process so a decode loop does not spam the log.
// The benchmark engagement gate greps for 'TND-ENGAGE.*LIVE' to prove the
// TMA kernel actually executed — without this marker the tnd_serve vs
// tnd_serve_v2 A/B cannot be attributed.
static std::atomic<bool> _tnd_tma_live_logged{false};
void tnd_tma_mark_live() {
  if (!_tnd_tma_live_logged.exchange(true, std::memory_order_relaxed)) {
    std::fprintf(stderr,
        "[TND-ENGAGE][core] paged_attention_tma LIVE - first invocation; "
        "the TND C++ core is executing this engine's decode path.\n");
    std::fflush(stderr);
  }
}

// =============================================================================
// TMA paged attention kernel — template DECLARATION visible to host compiler
// (for explicit instantiation), but the kernel BODY is guarded by
// __CUDA_ARCH__ >= 900 so nvcc only emits device code for SM90+.
//
// __CUDA_ARCH__ is undefined during HOST compilation passes, so wrapping the
// entire template in it would make the template invisible to the host compiler
// and the explicit instantiations at the bottom would fail to link.
// =============================================================================

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
__global__ void __launch_bounds__(NUM_THREADS, 8)
paged_attention_tma_kernel(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ q,
    const cache_t* __restrict__ key_cache,
    const cache_t* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const float scale,
    const int num_heads,
    const int num_kv_heads,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    // No TMA descriptor — the non-tiled variant takes raw gmem addresses
    // V2 partition output arrays (unchanged)
    float* __restrict__ exp_sums = nullptr,
    float* __restrict__ max_logits = nullptr,
    scalar_t* __restrict__ tmp_out = nullptr,
    const int max_num_partitions = 1,
    const float* __restrict__ k_scale_ptr = nullptr,
    const float* __restrict__ v_scale_ptr = nullptr
) {
    // --- Indexing (identical to v2) ---
    const int head_idx = blockIdx.x;
    const int seq_idx = (PARTITION_SIZE > 0)
        ? blockIdx.y / max_num_partitions
        : blockIdx.y;
    const int partition_idx = (PARTITION_SIZE > 0)
        ? blockIdx.y % max_num_partitions
        : 0;

    const int seq_len = seq_lens[seq_idx];
    if (seq_len == 0) return;

    float k_scale_val = 1.0f;
    float v_scale_val = 1.0f;
#ifdef TND_ENABLE_FP8
    if constexpr (std::is_same<cache_t, __nv_fp8_e4m3>::value) {
        k_scale_val = *k_scale_ptr;
        v_scale_val = *v_scale_ptr;
    }
#endif

    const int num_queries_per_kv = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / num_queries_per_kv;

    int start_block, end_block;
    if (PARTITION_SIZE > 0) {
        const int start_token = partition_idx * PARTITION_SIZE;
        if (start_token >= seq_len) return;
        const int end_token = min(start_token + PARTITION_SIZE, seq_len);
        start_block = start_token / BLOCK_SIZE;
        end_block = (end_token + BLOCK_SIZE - 1) / BLOCK_SIZE;
    } else {
        start_block = 0;
        end_block = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    }

    constexpr int NUM_WARPS = NUM_THREADS / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;

    // --- Shared memory (union layout — K and V tiles never coexist) ---
    extern __shared__ __align__(128) char smem_raw[];
    using Smem = TmaSharedStorage<BLOCK_SIZE, HEAD_SIZE, NUM_THREADS, PARTITION_SIZE, cache_t>;
    Smem& smem = *reinterpret_cast<Smem*>(smem_raw);

    // Initialize TMA barrier (thread 0 only)
    if (threadIdx.x == 0) {
        smem.tma_barrier.init(1);  // expect 1 transaction
        cutlass::arch::fence_barrier_init();  // visible to async proxy (TMA complete-tx)
    }
    __syncthreads();

    // =========================================================================
    // Phase 1: Load query into shared memory (unchanged from v2)
    // =========================================================================
    float* q_smem = smem.q_smem;
    const scalar_t* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;
    for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS) {
        q_smem[i] = static_cast<float>(q_ptr[i]);
    }
    __syncthreads();

    // =========================================================================
    // Phase 2: QK dot products — TMA loads K tiles into smem
    // =========================================================================
    float qk_max = -FLT_MAX;
    const int num_tokens_total = (end_block - start_block) * BLOCK_SIZE;
    float* logits = reinterpret_cast<float*>(smem.phase_a.logits);

    // Barrier phase: ClusterTransactionBarrier's phase bit flips every
    // completion. A constant wait(0) only blocks correctly on the first
    // iteration; from the 2nd block onward it returns immediately (phase
    // already satisfied), so QK/PV read a stale or in-flight K/V tile.
    // Track a phase var that flips each iteration.
    int k_phase = 0;
    for (int block_offset = start_block; block_offset < end_block; ++block_offset) {
        const int64_t physical_block = block_tables[seq_idx * max_num_blocks_per_seq + block_offset];

        // --- TMA load K tile ---
        // Thread 0 issues the async copy. The tile is [BLOCK_SIZE, HEAD_SIZE]
        // elements starting at key_cache[physical_block * kv_block_stride + kv_head_idx * kv_head_stride].
        const cache_t* k_tile_ptr = key_cache + physical_block * kv_block_stride
                                    + kv_head_idx * kv_head_stride;

        if (threadIdx.x == 0) {
            // Issue TMA load: gmem -> smem (non-tiled, raw address + byte count)
            // tma_load_tile calls arrive_and_expect_tx(tile_bytes) which ARRIVES
            // for the current phase. Thread 0 waits on the current phase.
            tma_load_tile<cache_t>(
                k_tile_ptr, &smem.phase_a.k_tile[0][0],
                static_cast<uint32_t>(BLOCK_SIZE * HEAD_SIZE * sizeof(cache_t)),
                smem.tma_barrier
            );
            smem.tma_barrier.wait(k_phase);
        }
        // All threads wait for thread 0's TMA load to complete
        __syncthreads();
        k_phase ^= 1;  // flip phase for next iteration

        // --- Compute QK dot products from smem (K tile is now resident) ---
        // Thread-group distribution: each thread handles HEAD_SIZE/NUM_THREADS
        // elements per token, with THREAD_GROUP_SIZE threads cooperating per token.
        constexpr int THREAD_GROUP_SIZE = (32 > BLOCK_SIZE) ? 32 / BLOCK_SIZE : 1;

        for (int token_in_block = threadIdx.x / THREAD_GROUP_SIZE;
             token_in_block < BLOCK_SIZE;
             token_in_block += NUM_THREADS / THREAD_GROUP_SIZE) {

            int token_idx = block_offset * BLOCK_SIZE + token_in_block;
            bool valid = (token_idx < seq_len);

            float qk = 0.0f;
            if (valid) {
                int elem_start = (threadIdx.x % THREAD_GROUP_SIZE) * (HEAD_SIZE / THREAD_GROUP_SIZE);
                int elem_end = elem_start + HEAD_SIZE / THREAD_GROUP_SIZE;
                for (int d = elem_start; d < elem_end; ++d) {
                    float k_val = dequant_to_float<cache_t>(
                        smem.phase_a.k_tile[token_in_block][d], k_scale_val
                    );
                    qk += q_smem[d] * k_val;
                }
            }
            // Warp-level reduction (unchanged from v2)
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
        __syncthreads();
    }

    // =========================================================================
    // Phase 3: Softmax (unchanged from v2)
    // =========================================================================
    float warp_max = warp_reduce_max(qk_max);
    __shared__ float warp_maxes[32];
    if (lane_id == 0) warp_maxes[warp_id] = warp_max;
    __syncthreads();

    float block_max = warp_maxes[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        block_max = fmaxf(block_max, warp_maxes[w]);
    }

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

    // =========================================================================
    // Phase 4: Attention × V — TMA loads V tiles into smem
    // =========================================================================
    constexpr int kElemsPerThread = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;
    float accs[kElemsPerThread + 1];
    for (int i = 0; i < kElemsPerThread; ++i) accs[i] = 0.0f;

    // Continue from k_phase: smem.tma_barrier is reused without re-init, so
    // after an odd K-tile count Phase 2 leaves it at phase 1; resetting to 0
    // lets wait(0) return immediately on an already-completed phase and read
    // stale or in-flight V tiles.
    int v_phase = k_phase;
    for (int block_offset = start_block; block_offset < end_block; ++block_offset) {
        const int64_t physical_block = block_tables[seq_idx * max_num_blocks_per_seq + block_offset];

        // --- TMA load V tile ---
        const cache_t* v_tile_ptr = value_cache + physical_block * kv_block_stride
                                    + kv_head_idx * kv_head_stride;

        if (threadIdx.x == 0) {
            tma_load_tile<cache_t>(
                v_tile_ptr, &smem.phase_b.v_tile[0][0],
                static_cast<uint32_t>(BLOCK_SIZE * HEAD_SIZE * sizeof(cache_t)),
                smem.tma_barrier
            );
            smem.tma_barrier.wait(v_phase);
        }
        __syncthreads();
        v_phase ^= 1;  // flip phase for next iteration

        // --- Compute PV from smem (V tile is now resident) ---
        for (int token_in_block = 0; token_in_block < BLOCK_SIZE; ++token_in_block) {
            int token_idx = block_offset * BLOCK_SIZE + token_in_block;
            if (token_idx >= seq_len) break;

            float weight = logits[(block_offset - start_block) * BLOCK_SIZE + token_in_block] * inv_sum;

            for (int d = threadIdx.x; d < HEAD_SIZE; d += NUM_THREADS) {
                float v_val = dequant_to_float<cache_t>(
                    smem.phase_b.v_tile[token_in_block][d], v_scale_val
                );
                accs[d / NUM_THREADS] += weight * v_val;
            }
        }
        __syncthreads();
    }

    // =========================================================================
    // Phase 5: Write output (unchanged from v2)
    // =========================================================================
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

// =============================================================================
// Launcher — host-side dispatch with TMA descriptor creation.
//
// This function runs on HOST. __CUDA_ARCH__ is undefined here, so it is NOT
// gated by that macro. The caller checks the device compute capability and
// only calls this when sm >= 90; the kernel template instantiations below are
// only compiled for sm_90a/sm_100a, so the linker never sees the SM80 path.
// =============================================================================

template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, int PARTITION_SIZE>
void paged_attention_tma_launcher(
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
    cudaStream_t stream,
    const float* k_scale_ptr = nullptr,
    const float* v_scale_ptr = nullptr
) {
    // --- Grid / block (identical to v2) ---
    int max_num_partitions = (max_seq_len + PARTITION_SIZE - 1) / PARTITION_SIZE;
    dim3 grid(num_heads, num_seqs * max_num_partitions);
    dim3 block(NUM_THREADS);

    // --- Shared memory size ---
    // TmaSharedStorage union + q_smem + barrier. The union overlays K and V
    // tiles (non-overlapping lifetimes), so the size is max(phase_a, phase_b),
    // not phase_a + phase_b.
    using Smem = TmaSharedStorage<BLOCK_SIZE, HEAD_SIZE, NUM_THREADS, PARTITION_SIZE, cache_t>;
    int smem_size = sizeof(Smem);

    // --- Launch main kernel ---
    paged_attention_tma_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE>
        <<<grid, block, smem_size, stream>>>(
            out, q, key_cache, value_cache,
            block_tables, seq_lens, scale,
            num_heads, num_kv_heads, max_num_blocks_per_seq,
            q_stride, kv_block_stride, kv_head_stride,
            exp_sums, max_logits, tmp_out, max_num_partitions,
            k_scale_ptr, v_scale_ptr
        );

    // --- Launch reduce kernel (identical to v2) ---
    // Only needed when PARTITION_SIZE > 0 and tmp_out is used.
    if (PARTITION_SIZE > 0 && tmp_out != nullptr) {
        dim3 reduce_grid(num_heads, num_seqs);
        paged_attention_v2_reduce_kernel<scalar_t, HEAD_SIZE, NUM_THREADS,
                                         (PARTITION_SIZE > 0 ? PARTITION_SIZE : 1)>
            <<<reduce_grid, block, 0, stream>>>(
                out, exp_sums, max_logits, tmp_out, seq_lens, max_num_partitions);
    }
}

// =============================================================================
// Explicit instantiations — mirror v2's matrix
// =============================================================================

// Explicit instantiations. NOT wrapped in __CUDA_ARCH__ — that macro is
// undefined during host compilation passes, which would omit the launcher
// template instantiations the host linker needs. The kernel template is
// declared with __global__ so nvcc only compiles the kernel body for the
// device architectures listed in CMAKE_CUDA_ARCHITECTURES; the launcher
// template is pure host code and compiles for all passes.

#define INSTANTIATE_TMA(SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE) \
    template __global__ void paged_attention_tma_kernel<                                        \
        SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE>(                \
        SCALAR_T*, const SCALAR_T*, const CACHE_T*, const CACHE_T*,                            \
        const int*, const int*, float, int, int, int, int, int, int,                           \
        float*, float*, SCALAR_T*, int, const float*, const float*);                           \
    template void paged_attention_tma_launcher<                                                \
        SCALAR_T, CACHE_T, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS, PARTITION_SIZE>(                \
        SCALAR_T*, float*, float*, SCALAR_T*,                                                  \
        const SCALAR_T*, const CACHE_T*, const CACHE_T*,                                       \
        const int*, const int*, float, int, int, int, int, int, int, int, int, cudaStream_t,  \
        const float*, const float*);

// BF16, BLOCK_SIZE=16, PARTITION_SIZE=512
INSTANTIATE_TMA(__nv_bfloat16, __nv_bfloat16, 64,  16, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_bfloat16, 128, 16, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_bfloat16, 256, 16, 256, 512)

// BF16, BLOCK_SIZE=32, PARTITION_SIZE=512
INSTANTIATE_TMA(__nv_bfloat16, __nv_bfloat16, 64,  32, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_bfloat16, 128, 32, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_bfloat16, 256, 32, 256, 512)

// FP16, BLOCK_SIZE=16, PARTITION_SIZE=512
INSTANTIATE_TMA(__half, __half, 64,  16, 256, 512)
INSTANTIATE_TMA(__half, __half, 128, 16, 256, 512)
INSTANTIATE_TMA(__half, __half, 256, 16, 256, 512)

// FP16, BLOCK_SIZE=32, PARTITION_SIZE=512
INSTANTIATE_TMA(__half, __half, 64,  32, 256, 512)
INSTANTIATE_TMA(__half, __half, 128, 32, 256, 512)
INSTANTIATE_TMA(__half, __half, 256, 32, 256, 512)

// Float (for testing) — kept restricted to (128, 16) only, matching v2.
INSTANTIATE_TMA(float, float, 128, 16, 256, 512)

// FP8 KV cache (e4m3), bf16/fp16 output — SCAFFOLD, NOT WIRED.
//
// These instantiations exist so the kernel template compiles for fp8, but
// they are currently UNREACHABLE DEAD CODE: the dispatch macros (LAUNCH_V2/V2)
// only pass SCALAR_T==CACHE_T (bf16/fp16), and the launcher hardcodes
// k_scale_ptr/v_scale_ptr to nullptr (matching v2's behavior). The kernel
// would null-deref at `k_scale_val = *k_scale_ptr` if ever reached.
//
// To wire this: plumb per-layer k/v scales through the dispatch macros and
// launcher (the v2 launcher has the same gap — scales are nullptr there too).
// This is a follow-up item, not a regression: v2's FP8 path is equally unwired.
#ifdef TND_ENABLE_FP8
// #pragma message "FP8 TMA instantiations compiled but NOT wired (scaffold)"
INSTANTIATE_TMA(__nv_bfloat16, __nv_fp8_e4m3, 64,  16, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_fp8_e4m3, 128, 16, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_fp8_e4m3, 256, 16, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_fp8_e4m3, 64,  32, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_fp8_e4m3, 128, 32, 256, 512)
INSTANTIATE_TMA(__nv_bfloat16, __nv_fp8_e4m3, 256, 32, 256, 512)
INSTANTIATE_TMA(__half, __nv_fp8_e4m3, 64,  16, 256, 512)
INSTANTIATE_TMA(__half, __nv_fp8_e4m3, 128, 16, 256, 512)
INSTANTIATE_TMA(__half, __nv_fp8_e4m3, 256, 16, 256, 512)
INSTANTIATE_TMA(__half, __nv_fp8_e4m3, 64,  32, 256, 512)
INSTANTIATE_TMA(__half, __nv_fp8_e4m3, 128, 32, 256, 512)
INSTANTIATE_TMA(__half, __nv_fp8_e4m3, 256, 32, 256, 512)
#endif  // TND_ENABLE_FP8

#undef INSTANTIATE_TMA

}  // namespace tnd

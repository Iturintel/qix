#pragma once
// =============================================================================
// paged_attention_tma.cuh — TMA helpers and shared memory layout for SM90+
// paged attention v3.
//
// TMA (Tensor Memory Accelerator, cp.async.bulk) is available on SM90+
// (H100, H200, B200). It moves a tile from global to shared memory in a single
// hardware transaction, asynchronously, freeing registers and overlapping data
// movement with compute.
//
// Uses the NON-TILED cp.async.bulk variant (raw gmem address + byte count),
// which is the correct choice for block-table-indirected paged KV cache.
// =============================================================================

#include <atomic>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda/std/type_traits>
#include <cutlass/arch/barrier.h>

// =============================================================================
// TMA load helper: issue a cp.async.bulk tile load from gmem to smem.
//
// Called by a single thread (thread 0) per CTA. The load is asynchronous —
// the thread continues immediately, and the barrier is used to synchronize
// before the smem tile is read.
//
// NON-TILED variant: takes a raw gmem address and byte count. No descriptor
// needed. Correct for block-table-indirected paged KV cache where each block
// is at physical_block × kv_block_stride and the address changes per iteration.
//
// Parameters:
//   gmem_ptr   — base pointer to the tile in global memory (per-iteration)
//   smem_ptr   — destination in shared memory (must be 16-byte aligned)
//   tile_bytes — byte count of the tile (must be 16-byte aligned)
//   bar        — cuda::barrier to signal completion
// =============================================================================

template <typename ElementT>
__device__ __forceinline__ void tma_load_tile(
    const ElementT* gmem_ptr,
    ElementT* smem_ptr,
    uint32_t tile_bytes,
    cutlass::arch::ClusterTransactionBarrier& bar
) {
    // cp.async.bulk: global -> shared memory (NON-TILED variant).
    //
    // PTX reference (CUDA PG §7.30):
    //   cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes
    //     [dstMem], [srcMem], size, [mbar]
    //
    // Constraints:
    //   - dstMem is a 32-bit shared-memory byte offset
    //   - srcMem is a 64-bit global-memory pointer (the raw address)
    //   - size is a 32-bit byte count (16-byte aligned)
    //   - mbar is a 64-bit shared-memory pointer to the mbarrier object
    //
    // The gmem_ptr selects WHICH block to load — this is the per-iteration
    // address that changes with the block table. The non-tiled variant is the
    // correct choice for block-table-indirected paged KV cache.

    uint32_t smem_offset = static_cast<uint32_t>(
        __cvta_generic_to_shared(smem_ptr)
    );
    uint64_t gmem_addr = reinterpret_cast<uint64_t>(gmem_ptr);
    uint64_t mbar_ptr = __cvta_generic_to_shared(&bar);

    // Set the expected transaction byte count on the barrier BEFORE issuing.
    // The mbarrier's expect_tx must match the byte count of the cp.async.bulk
    // transaction — not just the number of arrivals.
    // This call ARRIVES for the current phase.
    if (tile_bytes > 0) {
        bar.arrive_and_expect_tx(tile_bytes);
    }

#if __CUDA_ARCH__ >= 900
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        "  [%0], [%1], %2, [%3];\n"
        :
        : "r"(smem_offset),   // %0 — 32-bit smem byte offset
          "l"(gmem_addr),      // %1 — 64-bit global memory address
          "r"(tile_bytes),     // %2 — 32-bit byte count
          "l"(mbar_ptr)        // %3 — 64-bit mbarrier shared pointer
        : "memory"
    );
#else
    // SM80/89 fallback: cp.async.bulk is invalid PTX on these targets.
    // The kernel is only compiled for sm_90a/sm_100a, but the host-side
    // template instantiation must compile for all passes. This dummy path
    // prevents ptxas errors on multi-arch builds.
    (void)smem_offset;
    (void)gmem_addr;
    (void)tile_bytes;
    (void)mbar_ptr;
#endif

}

// =============================================================================
// Shared memory layout for the TMA kernel.
//
// Uses a union to overlay buffers with non-overlapping lifetimes (per FlashKDA
// SharedStorageK1 pattern). K and V tiles never coexist — phase_a and phase_b
// share the same memory.
//
// Phase A (QK compute):  k_tile + logits + softmax scratch
// Phase B (PV compute):  v_tile + partial output accumulators
// =============================================================================

template <int BLOCK_SIZE, int HEAD_SIZE, int NUM_THREADS, int PARTITION_SIZE, typename ElementT>
struct TmaSharedStorage {
    static constexpr int kElemsPerThread = (HEAD_SIZE + NUM_THREADS - 1) / NUM_THREADS;

    union {
        struct {
            ElementT k_tile[BLOCK_SIZE][HEAD_SIZE];
            float     logits[PARTITION_SIZE > 0 ? PARTITION_SIZE : BLOCK_SIZE * 8];
        } phase_a;
        struct {
            ElementT v_tile[BLOCK_SIZE][HEAD_SIZE];
            float     partial_out[kElemsPerThread + 1];
        } phase_b;
    };

    // Query is always resident (small, loaded once at kernel start)
    float q_smem[HEAD_SIZE];

    // TMA load barrier — used to synchronize after cp.async.bulk commits
    alignas(16) cutlass::arch::ClusterTransactionBarrier tma_barrier;
};

namespace tnd {

// ---------------------------------------------------------------------------
// TMA (v3) activation gate — SINGLE definition, shared by every dispatch site.
//
// This used to be a file-static copy in BOTH csrc/torch_bindings.cpp and
// csrc/_paged_cuda.cpp. The copies drifted from their own documentation: both
// still carried a comment saying "Set TND_ENABLE_TMA=1 to opt in" while the
// code returned true unconditionally on SM90+, and no code anywhere read that
// variable. One definition removes the drift by construction.
//
// Resolution order:
//   TND_ENABLE_TMA=0  -> force v2. Kill switch; no rebuild needed.
//   prop.major < 9    -> v2. TMA needs SM90+ (A100 and older never take it).
//   TND_ENABLE_TMA=1  -> force TMA, skipping the launch-failure latch.
//                        For A/B measurement against a known-good v2 baseline.
//   unset             -> TMA on SM90+, with the launch-failure latch armed.
// ---------------------------------------------------------------------------
bool tnd_sm90_supported();

// Latch TMA permanently OFF for this process after a failed kernel launch and
// emit one diagnostic. Callers invoke this when cudaGetLastError() is non-clean
// immediately after a TMA launch, then re-issue the SAME call on v2.
//
// SCOPE, stated precisely: this catches LAUNCH failures (invalid PTX, bad
// launch configuration, unsupported instruction on the running device) which
// are reported synchronously. It does NOT catch asynchronous execution faults,
// and it emphatically does NOT catch a kernel that launches cleanly and
// computes the wrong numbers. Numerical parity against v2 remains a separate,
// unmet gate — do not read this latch as evidence of correctness.
void tnd_tma_latch_off(cudaError_t err);

// False when the operator pinned TMA on with TND_ENABLE_TMA=1. In that mode a
// launch failure must NOT silently switch the process to v2: an A/B run has to
// report one kernel's numbers or fail, never a blend of both.
bool tnd_tma_latch_armed();

// Once-per-process TMA engagement marker. Called AFTER a TMA launch succeeds
// (cudaGetLastError clean, latch did not fire). Emits '[TND-ENGAGE][core]
// paged_attention_tma LIVE' exactly once per process so the benchmark
// engagement gate can attribute the tnd_serve vs tnd_serve_v2 A/B.
void tnd_tma_mark_live();

}  // namespace tnd

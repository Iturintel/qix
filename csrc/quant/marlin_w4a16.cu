// Marlin-class W4A16 weight-only GEMM for the decode (M-small) regime.
// Implements specs/DESIGN_MARLIN_W4A16.md. Additive per INV-002: a NEW file +
// NEW op; the reference csrc/quant/w4a16_gemm.cu and every other engine path are
// untouched. Gated behind -DTND_ENABLE_MARLIN_W4A16 (default OFF).
//
// THE POINT (spec S1.3/S1.4): the reference w4a16_linear DEQUANTIZES the whole
// [N,K] weight to fp16 in HBM, then runs a cuBLAS fp16 GEMM -> it pays the full
// fp16 weight-bandwidth cost PLUS the dequant roundtrip, so it runs 0.01-0.07x
// cuBLAS. This kernel NEVER materializes fp16 weights to HBM: it streams the
// packed INT4 weights (4 bits/elt = 4x less HBM traffic than fp16) straight into
// shared memory and dequant-in-register into the tensor-core B fragment. In the
// memory-bound decode regime that 4x weight-traffic cut is the win.
//
// Layout contract: this op is a DROP-IN faster path for w4a16_linear -- it
// consumes the SAME packed format produced by tnd::w4a16_quantize_torch:
//   w_packed : [N, K/8] int32, 8 two's-complement 4-bit weights per int32,
//              nibble j (little-endian) = weight k = pack*8 + j, value in [-8,7].
//   scales   : [N, K/group_size] fp16, symmetric (w = q * scale).
// So the numerics gate is identical to the reference test (quantize -> linear).
//
// Kernel evolution
//   Phase 2: replace the fp16 B_smem materialization with packed int32 shared
//   storage and dequantize signed INT4 weights in registers immediately before
//   mma.sync. Phase 3: A-side and B-side ldmatrix fragment loading.
//   Phase 2B (2026-07-20, THIS): the register dequant now uses the FP16
//   magic-bias bit-trick (see dequant_reg) instead of the int->float->half
//   round-trip, eliminating the per-nibble I2F conversion that was the ~20:1
//   dequant instruction bottleneck. A100-measured, Gate 2 clean: every mma bar
//   improved +2-6% (M=64/K=3584/N=18944 0.167x->0.176x). Still synchronous;
//   swizzle and cp.async remain later, independent phases so each step can be
//   numerically bisected. fp16 activations only; bf16/pre-SM80 fall back to
//   w4a16_linear in the Python/host layer.
//
// ATen-only (no torch/extension.h): this .cu compiles into the pure-CUDA
// tnd_paged_cuda target which has NO Python include dirs; a torch/ umbrella pulls
// Python.h and breaks nvcc. Same contract as w4a16_gemm.cu / int8_gemm_cutlass.cu.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <optional>
#include <cstdio>
#include <stdexcept>

#include "marlin_w4a16_layout.h"  // shared signed-INT4 unpack (also used by the offline harness).

namespace {

// ---- Tile shape -------------------------------------------------------------
// One threadblock computes a [BM x BN] output tile, looping K in BK chunks.
// 8 warps; warp w owns the 8 output columns [w*8, w*8+8) (one mma N-tile).
// BK=64 divides group_size=128 (2 BK chunks per scale group), so a K-chunk lies in ONE scale group.
// Phase 8: BM=32 — 2 M-tiles per block (2× B-reuse vs BM=16). Compromise between
// the 4× B-reuse of BM=64 (0.68× but 3 blocks/SM, short_scoreboard-bound) and
// the 1× B-reuse of BM=16 (0.43× but 5 blocks/SM). At BM=32: smem = 3×32×64×2 +
// 3×64×8×4 = 12+24 = 36 KB -> 4 blocks/SM (164/36=4.5). 2× A-ldmatrix calls per
// K-substep (was 4 at BM=64, 1 at BM=16) should halve the short_scoreboard stall.
// Grid at M=64: 2× N-blocks (was 1 at BM=64, 4 at BM=16) — still 2 full waves at
// N=18944 (296/2×2 = 296 blocks, plenty for 108 SMs).
constexpr int BM = 32;   // mma M (2 M-tiles per block, 2× B-reuse)
// Phase 6: BN=32 was tried and REVERTED -- INCONCLUSIVE, not a clean rejection.
// Measured 0.81x/0.79x at M=8/M=16/N=18944 (down from the Phase-5 baseline's
// 1.08x/1.10x), but that measurement is CONFOUNDED: supporting THREADS=128 (<
// BM*(BK/2)=256) required generalizing issue_loads's single-pass A-side mapping to a
// `t += THREADS` grid-stride loop, and that loop form alone -- independently of any
// BN change -- was later found to raise register usage 47->64/thread and cost ~20%
// kernel latency even at BN=64 where it still runs exactly one iteration (see the
// `issue_loads` comment below). The BN=32 numbers above include that tax on top of
// whatever BN=32's own effect is; the two were never cleanly separated on hardware.
// See plan-marlin-w4a16-phase6-occupancy-tiling.md "Results" for the full account.
// Reverted to BN=64 (the Phase 5 baseline, confirmed reproducing 1.08x/1.10x with the
// exact single-pass issue_loads restored). A real BN=32 verdict needs a re-measurement
// with a loop form that does not itself regress register usage -- open item, not done
// this pass.
constexpr int BN = 64;
// Phase 6 (per-iteration-overhead lever): BK=64 = 4 mma K-substeps of 16 per
// K-chunk, DOUBLING the mma work amortized over the two __syncthreads()/iter +
// dequant/address-compute that the Nsight profile identified as the bottleneck
// (tensor-core util 8.12%, DRAM 12.03% at M=64/N=18944 -- neither compute- nor
// bandwidth-bound, so the fixed per-iteration overhead is the target). BK=64
// still divides group_size=128, so the scale is invariant within a chunk.
// A_smem row stride grows 32->64 halves and B needs 8 packs/row (BK_PACKED=8),
// so issue_loads runs two straight-line passes (never a loop -- the Phase-6
// grid-stride loop attempt cost 47->64 registers) and the B ldmatrix runs twice.
//
// BK=128 was tested and REGRESSED M=64 (0.42x -> 0.41x, -2.4%): 80 reg/thread
// (up from 61) drops blocks/SM from 4 to 3 (--25% occupancy), and that occupancy
// loss outweighs the further per-iteration-overhead amortization. BK=128 only
// marginally helps M=8/M=16 (1.47->1.48x, 1.48->1.50x). BK=64 is the sweet spot;
// further M=64 improvement requires a different lever (STAGES reduction for
// smem savings -> more blocks, split-K, or persistent kernel). See plan §9.7.
constexpr int BK = 64;   // 4 mma K-substeps of 16
constexpr int WARPS = BN / 8;         // 8
constexpr int THREADS = WARPS * 32;   // 256

// Phase 5: cp.async multi-stage pipeline depth. Per
// §4
// ("starts at four and remains tunable"); a compile-time constant so Phase 6's
// occupancy/tile sweep can vary it later without touching the wait_group
// arithmetic below (which is hand-derived for THIS value and hardcoded as a
// PTX immediate -- ldmatrix.wait_group requires a compile-time literal, so
// changing STAGES requires updating cp_async_wait_steady()'s literal too).
constexpr int STAGES = 3;

// tnd_marlin_supported(): SM80+ has the m16n8k16 f16 tensor-core mma this kernel
// emits. Static-cache the capability probe -- an uncached per-call
// cudaGetDeviceProperties cost 1.245ms/call and was THE launch-overhead bug in
// the INT8 rollout (D-041 / DESIGN_INT8_DECODE_LAUNCH_OVERHEAD.md). Never
// re-introduce a per-call device query on the hot path.
bool tnd_marlin_supported() {
  static int cached = -1;
  if (cached != -1) return cached == 1;
  int dev;
  if (cudaGetDevice(&dev) != cudaSuccess) { cached = 0; return false; }
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { cached = 0; return false; }
  cached = (prop.major >= 8) ? 1 : 0;
  return cached == 1;
}

__device__ __forceinline__ uint32_t pack_h2(__half lo, __half hi) {
  __half2 h2 = __halves2half2(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// m16n8k16.row.col.f32.f16.f16.f32 tensor-core mma (PTX ISA 9.7.13; SM80).
// a0-3/b0-1 are .f16x2 packed as uint32; c0-3 are f32 accumulators (in/out).
__device__ __forceinline__ void mma_m16n8k16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& c0, float& c1, float& c2, float& c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Phase 4: row-index swizzle for B_smem_packed.
//
// B_smem_packed is [BN][BK_PACKED] int32 = [BN][4], row stride 4 words.
// 4 divides the 32-bank width evenly (32/4=8), so bank(n_local) =
// (n_local*4) mod 32 repeats with period 8 in n_local. Since WARPS=8 and each
// warp w's n_local range is [w*8, w*8+8), EVERY warp's 8-row ldmatrix.x1 read
// lands on the IDENTICAL 8-bank set {0,4,...,28} concurrently -- an 8-warp-way
// contention on the shared-memory port, not just a within-instruction
// conflict. Measured on A100 (pre-Phase-4, M=64/K=3584/N=18944):
// l1tex__data_bank_conflicts_pipe_lsu.sum = 32,059,281.
//
// Fix: permute WHICH physical row stores a given logical n_local's data,
// scrambling the low 3 bits (position-within-warp-block) by XOR with the
// warp-block index (bits 3-5 of n_local), while preserving the block's high
// bits so physical_row stays in the SAME [w*8, w*8+8) range (no aliasing
// across warps' logical row ranges -- this is a pure intra-block permutation,
// a bijection on [0,BN)). Different warps now land on different bank subsets
// instead of all sharing {0,4,...,28}. Applied consistently at the staging
// write (below, in marlin_w4a16_kernel) and here at the ldmatrix read.
__device__ __forceinline__ int swizzle_b_row(int n_local) {
  return (n_local & ~0x7) | ((n_local & 0x7) ^ ((n_local >> 3) & 0x7));
}

// ldmatrix B-fragment loader using ldmatrix.x1.row + __shfl (Phase 3), now
// swizzle-aware (Phase 4) via swizzle_b_row -- the row read is the PHYSICAL
// (swizzled) row for logical row `warp_n_base + lane`, still a full,
// row-aligned 4-int32 read (no change to which/how-many words are read, only
// which physical row index they come from).
//
// B_smem_packed is [BN][BK_PACKED] int32 = [BN][4]. Each int32 = 2×b16,
// so one row = 4 int32 = 8 b16 = one 8×8 b16 matrix.
//
// ldmatrix.x1.row: ALL 32 lanes participate. Lanes 0-7 provide row-start
// addresses for 8 N rows. The instruction loads 8 b16 values per row and
// distributes them across all 32 lanes as 1 uint32 each.
//
// Distribution for .row mode with 8 b16 (4 int32) per row and 32 lanes:
// Thread t receives b16[row = t/4, col = (t%4)*2 : (t%4)*2+2] = one uint32.
// Since 2 consecutive b16 = 1 full int32, thread t (gid=t>>2, tig=t&3)
// gets a CLEAN int32: specifically int32[tig] for N row gid.
//
// After ldmatrix, lane t has d0 = B_smem[phys_row(warp_n_base + t/4)][t%4]
// (clean int32, from the swizzled physical row). We need all 4 packs for N
// row = gid = lane>>2. Use __shfl_sync to gather packs from sibling lanes in
// the same group of 4:
//   pack0 = shfl(d0, (lane & ~3) | 0)  -- lane with tig=0 for our gid
//   pack1 = shfl(d0, (lane & ~3) | 1)  -- lane with tig=1 for our gid
//   pack2 = shfl(d0, (lane & ~3) | 2)  -- lane with tig=2 for our gid
//   pack3 = shfl(d0, (lane & ~3) | 3)  -- lane with tig=3 for our gid
//
// This gives each lane all 4 int32 packs for its N row in 1 ldmatrix + 3 shfls,
// replacing 4 shared loads (~80 cycles) with ~5 register-to-register cycles.
__device__ __forceinline__ void ldmatrix_b_x1_row_shfl(
    uint32_t& pack0, uint32_t& pack1, uint32_t& pack2, uint32_t& pack3,
    const int32_t* __restrict__ smem_b_base, int warp_n_base, int col_off = 0) {
  int lane = threadIdx.x & 31;

  // B_smem_packed is [BN][BK_PACKED] row-major. smem_b_base is a flat int32_t*.
  // Row stride = BK_PACKED int32 per row (4 at BK=32, 8 at BK=64).
  constexpr int BK_PACKED = BK / 8;

  // Only lanes 0-7 provide addresses (for x1, only 1 group of 8).
  // Each of these lanes provides the address of the swizzled physical row
  // for logical N row (warp_n_base + lane), at column `col_off`. One ldmatrix.x1
  // reads exactly 4 consecutive int32 (8 b16) per row; at BK_PACKED=8 the caller
  // issues two loads (col_off=0 for packs 0-3, col_off=4 for packs 4-7).
  uint32_t addr = 0;
  if (lane < 8) {
    int phys_row = swizzle_b_row(warp_n_base + lane);
    addr = __cvta_generic_to_shared(
        &smem_b_base[phys_row * BK_PACKED + col_off]);
  }

  uint32_t d0;
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x1.row.shared.b16 "
      "{%0}, [%1];\n"
      : "=r"(d0)
      : "r"(addr));

  // Redistribute: each lane needs all 4 packs for its N row (gid = lane>>2).
  // Lane t (gid=t>>2, tig=t&3) has d0 = int32[tig] for N row gid.
  // pack_g = shfl(d0, (gid << 2) | g) gets pack g from the lane that has it.
  int gid = lane >> 2;
  int base = gid << 2;  // first lane of our group of 4
  pack0 = __shfl_sync(0xffffffff, d0, base | 0);
  pack1 = __shfl_sync(0xffffffff, d0, base | 1);
  pack2 = __shfl_sync(0xffffffff, d0, base | 2);
  pack3 = __shfl_sync(0xffffffff, d0, base | 3);
}

// Dequant two adjacent INT4 nibbles from a register-resident packed int32 using
// the FP16 "magic bias" bit-trick (AWQ / Marlin-class), replacing the slow
// int -> float -> half round-trip that made this the kernel's ~20:1 instruction
// bottleneck (the I2F conversion unit is the throughput limiter).
//
// For a two's-complement nibble q_u in [0,15]: (q_u ^ 0x8) maps it to excess-8,
// and OR-ing that into the low mantissa bits of the fp16 magic 0x6400 (=1024.0)
// yields the EXACT integer 1024+(q_u^8) as fp16 -- every value <= 1039 < 2048 is
// integer-exact in fp16. Subtracting the fp16 magic 0x6408 (=1032.0) recovers the
// signed value s in [-8,7] with NO rounding (verified bit-exact for all 16
// nibbles). A single __hmul2 then applies the per-group scale, and the whole
// path runs as half2 SIMD (both nibbles at once) with zero I2F conversions.
// Numerics are within cos>0.999 / rel<1e-2 of the reference (measured 0.00023).
//
// k_off selects the nibble pair within the int32; both nibbles come from the
// same word when k_off is even (always true for this kernel's mma lane mapping).
__device__ __forceinline__ uint32_t dequant_reg(
    uint32_t packed, int k_off, __half2 scale2) {
  const int shift = (k_off & 7) * 4;
  const uint32_t two = (packed >> shift) & 0xFFu;   // 2 nibbles in the low byte
  const uint32_t n0 = (two & 0xFu) ^ 0x8u;          // two's-complement -> excess-8
  const uint32_t n1 = ((two >> 4) & 0xFu) ^ 0x8u;
  // {1024+n0, 1024+n1} as fp16 via the 0x6400 magic; low nibble never overlaps
  // the magic's set bits, so the OR is exact.
  const __half2 raw = __halves2half2(
      __ushort_as_half(static_cast<unsigned short>(0x6400u | n0)),
      __ushort_as_half(static_cast<unsigned short>(0x6400u | n1)));
  const __half2 magic = __half2half2(__ushort_as_half(static_cast<unsigned short>(0x6408u)));
  const __half2 s = __hsub2(raw, magic);            // exact signed ints in [-8,7]
  const __half2 v = __hmul2(s, scale2);             // s * scale (single rounding)
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Phase 3: ldmatrix A-fragment loader. Replaces 8 manual shared loads + 4
// pack_h2 with a single ldmatrix.sync.aligned.m8n8.x4.row instruction.
// Address mapping: 32 lanes split into 4 groups of 8. Each group provides one
// row-start address for an 8x8 sub-matrix. Groups are ordered to match the
// mma A operand: M0=A[0:8,0:8], M1=A[8:16,0:8], M2=A[0:8,8:16], M3=A[8:16,8:16].
// This gives d0->a0, d1->a1, d2->a2, d3->a3 directly (no reordering).
// Phase 4: column-GROUP swizzle for A_smem. A_smem's row stride is BK=32
// halves, exactly the bank count, so bank(row,col) = (row*32+col) mod 32 =
// col mod 32 -- the row contributes NOTHING, meaning every one of BM=16 rows
// at a fixed col collides on the SAME bank (the degenerate case where the
// physical row length exactly equals the bank width). Measured on A100
// (pre-Phase-4): l1tex__data_bank_conflicts_pipe_lsu.sum = 32,059,281 (shared
// with the B-side conflict above; this is the larger contributor since 16
// lanes collide per bank here vs. 8 for B).
//
// ldmatrix_a_x4 always reads a full 8-halves-wide, 8-byte-aligned chunk
// (col in {0,8,16,24}), so the finest safe swizzle granularity is at the
// 8-wide GROUP level (group = col>>3, 0..3) -- permuting WITHIN a group would
// misalign the read (ldmatrix reads consecutive addresses starting exactly at
// the given pointer; it cannot "wrap" within a row). Swizzle: which physical
// group holds a logical group's 8 halves is XORed with 2 bits of the row
// index, keeping the 8 within-group offsets untouched. This is a bijection
// per row (XOR of 2-bit values), so no data is aliased or lost -- applied
// identically at the staging write (below) and here.
// BK/8 groups of 8 halves per row: BK=64 -> 8 groups -> 3 bits. Must equal
// log2(BK/8) so the XOR swizzles across ALL groups (a bijection for any value,
// but a smaller count leaves the high groups unswizzled). Applied identically
// at the staging write and the ldmatrix read, so read/write always agree.
constexpr int A_GROUP_BITS = 3;   // log2(8 groups); BK/8 = 8 groups of 8 halves
__device__ __forceinline__ int swizzle_a_group(int row, int group) {
  return group ^ (row & ((1 << A_GROUP_BITS) - 1));
}

__device__ __forceinline__ void ldmatrix_a_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __half* __restrict__ smem_base, int ks) {
  int lane = threadIdx.x & 31;
  int block = lane >> 3;          // 0..3
  int row_in_block = lane & 7;   // 0..7
  int row = row_in_block + ((block & 1) ? 8 : 0);
  int col = ks + ((block & 2) ? 8 : 0);
  int group = col >> 3;
  int phys_group = swizzle_a_group(row, group);
  int phys_col = phys_group << 3;  // group-aligned start, offset 0 within group
  uint32_t addr = __cvta_generic_to_shared(&smem_base[row * BK + phys_col]);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.row.shared.b16 "
      "{%0, %1, %2, %3}, [%4];\n"
      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
      : "r"(addr));
}

// Load two adjacent signed-INT4 values from a single packed int32 word and
// dequantize them in registers. When k_off is a multiple of 2 (which holds for
// all mma lane mappings in this kernel), both nibbles come from the SAME int32
// word, so we halve shared loads versus the naive per-nibble approach.
__device__ __forceinline__ uint32_t load_dequant_lane(
    const int32_t* __restrict__ b_packed_row, int k_off, float scale) {
  int pack = k_off >> 3;
  int shift = (k_off & 7) * 4;
  int32_t word = b_packed_row[pack];
  uint32_t bits = static_cast<uint32_t>(word);
  int q0 = static_cast<int>(tnd::marlin::sign_extend_s4(bits >> shift));
  int q1 = static_cast<int>(tnd::marlin::sign_extend_s4(bits >> (shift + 4)));
  return pack_h2(__float2half(q0 * scale), __float2half(q1 * scale));
}

// Phase 5: predicated 4-byte async copy, global -> shared. If `valid`, copies
// 4 bytes; if not (M/N boundary padding), zero-fills the 4 destination bytes
// instead of copying -- a single instruction handles both cases via the PTX
// src-size operand (0 = zero-fill, 4 = real copy), so there is no separate
// scalar branch and no thread divergence (every thread executes the identical
// instruction; only the src-size register differs per lane). Both this
// kernel's staging transfers (A: 2 packed __half = 4B; B: 1 int32 = 4B) fit
// this exactly -- cp.async's minimum granularity is 4 bytes, so this is the
// smallest legal transfer, not an arbitrary choice.
__device__ __forceinline__ void cp_async_pred_4B(
    void* smem_dst, const void* gmem_src, bool valid) {
  uint32_t dst_addr = __cvta_generic_to_shared(smem_dst);
  int src_size = valid ? 4 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(dst_addr), "l"(gmem_src), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Steady-state wait: at the wait point for K-chunk iteration `it` (0-indexed),
// the prologue (STAGES-1 groups, for chunks 0..STAGES-2) plus loop iterations
// 0..it-1 (each issuing exactly one more group, for chunks STAGES-1..it+STAGES-2)
// have together committed exactly (STAGES-1+it) groups in total. We need group
// #it (this iteration's own data, 0-indexed in issue order) guaranteed
// complete. cp.async.wait_group N guarantees all but the N most-recently
// committed groups are done, i.e. guarantees groups [0, total-N-1]. Setting
// N = STAGES-2 gives total-N-1 = (STAGES-1+it)-(STAGES-2)-1 = it -- exactly
// group #it, the tightest (fastest) bound that is still correct. See
// §4.2
// for the full derivation and the specific prior-attempt race this guards
// against (an incorrect N here is exactly the failure mode PR #337 hit).
__device__ __forceinline__ void cp_async_wait_steady() {
  static_assert(STAGES == 3, "cp_async_wait_steady's literal (STAGES-2=1) must "
                             "be updated if STAGES changes");
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}
// Tail/drain wait: once no more chunks remain to prefetch (the last STAGES-1
// iterations of the K-loop), ALL previously-issued groups must fully drain
// before consuming them -- reusing the steady-state N=STAGES-2 bound here
// would be WRONG, because once issuance stops, "the N most recent" no longer
// advances, so the steady-state bound would incorrectly permit the very
// groups this tail iteration needs to still be in flight. This is slightly
// over-conservative for the first 1-2 tail iterations (waits for later
// groups too, not just the one strictly needed) but never under-waits --
// correctness over the last few iterations' small performance cost.
__device__ __forceinline__ void cp_async_wait_drain() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// A_smem: [STAGES][BM][BK] fp16 activations. B_smem: [STAGES][BN][BK/8]
// PACKED int32 weights (8 signed-INT4 nibbles per int32, same layout as
// w4a16_quantize_torch).
// Phase 2 stores packed weights in shared memory and dequantizes to fp16
// registers immediately before mma -- fp16 never materializes to smem.
// Phase 4: bank-conflict-reducing swizzle on both A_smem (column-group,
// swizzle_a_group) and B_smem_packed (row, swizzle_b_row) -- see those
// functions for the derivation. Phase 5 (this): STAGES=3-deep cp.async
// pipeline replaces the single-buffered synchronous staging loads with
// predicated async copies + a prologue/steady-state/drain wait_group
// schedule (see cp_async_wait_steady/cp_async_wait_drain above) -- this
// overlaps the NEXT chunks' HBM->shared transfers with the CURRENT chunk's
// ldmatrix+mma compute, instead of paying the full transfer latency
// serially every chunk. External w_packed/scales HBM format and both
// arrays' PER-STAGE shape are unchanged; only the stage dimension is new.
// Phase 6: minBlocksPerMultiprocessor=6 hint was tried and REJECTED (measured on A100:
// regressed the two previously-passing shapes, M=8/M=16 at N=18944, from 1.08x/1.10x to
// 0.96x/0.98x, with no improvement elsewhere) -- see
// plan-marlin-w4a16-phase6-occupancy-tiling.md §"Results" for the full measurement and
// reviews/review-2026-07-20-marlin-phase6-occupancy-tiling.md for the analysis of why
// (forcing 47->40 registers/thread via a higher occupancy target traded away
// instruction-level efficiency the kernel was actually using, since Nsight Compute
// showed neither tensor-core (8.12%) nor DRAM (12.03%) utilization was saturated at the
// un-forced 47-register/5-block-per-SM baseline -- the extra occupancy had nothing to
// hide behind). Reverted to the original unbounded launch bounds.
__global__ void __launch_bounds__(THREADS) marlin_w4a16_kernel(
    const __half* __restrict__ x,          // [M, K] row-major
    const int32_t* __restrict__ w_packed,  // [N, K/8]
    const __half* __restrict__ scales,     // [N, K/group_size]
    const __half* __restrict__ bias,       // [N] or nullptr
    __half* __restrict__ out,              // [M, N] row-major
    int M, int N, int K, int group_size) {

  constexpr int BK_PACKED = BK / 8;       // 4 int32 per BN row per K-chunk (BK=32)
  __shared__ __half A_smem[STAGES][BM][BK];
  __shared__ int32_t B_smem_packed[STAGES][BN][BK_PACKED];

  const int tile_m = blockIdx.y * BM;
  const int tile_n = blockIdx.x * BN;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;      // 0..7  -> owns cols [tile_n + warp*8, +8)
  const int lane = tid & 31;
  const int gid = lane >> 2;      // 0..7
  const int tig = lane & 3;       // 0..3
  const int Kp = K >> 3;          // K/8 int32 per weight row
  const int Sg = K / group_size;  // scale groups per row
  const int num_iters = K / BK;   // exact: host wrapper validates K % BK == 0

  // Issue the async loads for K-chunk `it` (0-indexed) into stage `it % STAGES`.
  // Single source of truth for the staging address/predicate math, used
  // identically by the prologue and the steady-state prefetch. A pair (2j,2j+1)
  // always shares swizzle_a_group's group (8-wide groups only ever split on even
  // boundaries), so the physical destination for a pair is contiguous -- safe
  // for a single 4B copy.
  //
  // Phase 6 tried generalizing the staging to a `t += THREADS` grid-stride loop
  // (to support a BN=32 candidate with THREADS=128 < 256) -- REJECTED along with
  // that candidate: the loop form alone raised register usage 47->64/thread
  // even at THREADS=256 where it ran exactly one iteration (ptxas does not fold
  // a single-trip grid-stride loop back to straight-line code as cleanly as
  // writing it directly), costing ~20% kernel latency. The BK=64 two-pass form
  // below is therefore written as explicit unrolled call sites, NOT a loop.
  // See plan-marlin-w4a16-phase6-occupancy-tiling.md "Results".
  // Phase 8: A staging now has BM=64 -> A_COPIES = 64*32 = 2048, 8 passes at
  // THREADS=256. Passes are explicit unrolled straight-line call sites (NOT a
  // grid-stride loop — the Phase-6 loop form raised registers 47->64 and cost
  // ~20% latency even at single-trip). B staging is unchanged (512/256=2 passes).
  auto copy_a = [&](int stage, int k0, int pair_idx) {
    int r = pair_idx / (BK / 2);        // BK/2 pairs per row (power of 2 -> shift)
    int j = pair_idx % (BK / 2);        // 0..BK/2-1 -> c = 2j, 2j+1
    int c = j << 1;
    int m = tile_m + r;
    int group = c >> 3;
    int phys_group = swizzle_a_group(r, group);
    int phys_c = (phys_group << 3) | (c & 0x7);
    cp_async_pred_4B(&A_smem[stage][r][phys_c],
                      &x[static_cast<size_t>(m) * K + k0 + c], m < M);
  };
  auto copy_b = [&](int stage, int k0, int bidx) {
    int n_local = bidx / BK_PACKED;     // 0..BN-1
    int pack = bidx % BK_PACKED;        // 0..BK_PACKED-1
    int n = tile_n + n_local;
    cp_async_pred_4B(&B_smem_packed[stage][swizzle_b_row(n_local)][pack],
                      &w_packed[static_cast<size_t>(n) * Kp + (k0 >> 3) + pack],
                      n < N);
  };
  constexpr int A_COPIES = BM * (BK / 2);
  constexpr int B_COPIES = BN * BK_PACKED;
  constexpr int A_PASSES = A_COPIES / THREADS;   // 8 at BM=64/BK=64
  constexpr int B_PASSES = B_COPIES / THREADS;   // 2 at BN=64/BK=64
  static_assert(A_COPIES % THREADS == 0 && A_PASSES <= 4,
                "A staging expects <=4 straight-line passes");
  static_assert(B_COPIES % THREADS == 0 && B_PASSES <= 2,
                "B staging expects 1 or 2 straight-line passes");
  auto issue_loads = [&](int it) {
    int stage = it % STAGES;
    int k0 = it * BK;
  // Phase 8: 4 A-copy passes at BM=32 (was 8 at BM=64, 2 at BM=16).
  copy_a(stage, k0, tid);
  copy_a(stage, k0, tid + THREADS);
  copy_a(stage, k0, tid + 2 * THREADS);
  copy_a(stage, k0, tid + 3 * THREADS);
    copy_b(stage, k0, tid);
    if (B_PASSES == 2) copy_b(stage, k0, tid + THREADS);
    cp_async_commit();
  };

  // ---- Prologue: fill STAGES-1 stages ahead of the first consume. If
  // num_iters < STAGES-1 (not hit by any tested/gated shape, but handled for
  // robustness), commit empty groups past the end so the group-count
  // arithmetic in cp_async_wait_steady stays consistent regardless. ----
  #pragma unroll
  for (int it = 0; it < STAGES - 1; ++it) {
    if (it < num_iters) issue_loads(it);
    else cp_async_commit();
  }

  // Phase 8: 2 M-tiles × 4 accumulators = 8 f32 per warp.
  // M-tile mt=0..1 covers rows [tile_m + mt*16 .. +16).
  float c0 = 0.f,  c1 = 0.f,  c2 = 0.f,  c3 = 0.f;      // M-tile 0
  float c4 = 0.f,  c5 = 0.f,  c6 = 0.f,  c7 = 0.f;      // M-tile 1

  // Phase 6A (EXPERIMENTAL, UNVALIDATED): scale prefetch.
  // The scale for a given N row changes only when k0 crosses a group_size
  // boundary. Pre-load the next iteration's scale while computing the current
  // one to overlap the HBM fetch with ldmatrix+mma work. This is a small-surface
  // experiment on the frozen Phase 5/8 baseline; it must be GPU-validated before
  // any promotion decision.
  int nl = warp * 8 + gid;
  int n_global = tile_n + nl;
  int scale_row_base = (n_global < N) ? (n_global * Sg) : 0;
  bool row_active = (n_global < N);
#define SCALE_PTR(k0) (&scales[scale_row_base + ((k0) / group_size)])
  __half2 next_sc2 = row_active ? __half2half2(*SCALE_PTR(0))
                                : __half2half2(__float2half(0.f));

  for (int it = 0; it < num_iters; ++it) {
    int stage = it % STAGES;
    int k0 = it * BK;

    // See cp_async_wait_steady/cp_async_wait_drain above for the derivation.
    bool more_to_prefetch = (it + STAGES - 1) < num_iters;
    if (more_to_prefetch) cp_async_wait_steady();
    else                  cp_async_wait_drain();
    // Required after wait_group: wait_group only guarantees THIS thread's own
    // issued copies are complete. The tile being consumed below was written
    // collectively by all 256 threads, so every thread must reach this
    // barrier (confirming ITS copies done) before ANY thread reads data
    // another thread was responsible for writing.
    __syncthreads();

    // ---- Load all packed int32 for this warp's N rows via ldmatrix + shfl. ----
    // Replaces per-lane shared loads with ldmatrix + shfls; each lane ends up
    // with all packs for its N row (gid = lane>>2).
    // BK_PACKED=8 int32 per N row this chunk -> two ldmatrix.x1 loads (packs
    // 0-3 at col_off 0, packs 4-7 at col_off 4), keeping all 8 packs register-
    // resident so the 4 mma substeps below never re-touch shared memory.
    uint32_t pack0, pack1, pack2, pack3, pack4, pack5, pack6, pack7;
    ldmatrix_b_x1_row_shfl(pack0, pack1, pack2, pack3,
                           &B_smem_packed[stage][0][0], warp * 8, 0);
    ldmatrix_b_x1_row_shfl(pack4, pack5, pack6, pack7,
                           &B_smem_packed[stage][0][0], warp * 8, 4);

    // Consume the prefetched scale for this iteration and prefetch the next.
    __half2 sc2 = next_sc2;
    if (it + 1 < num_iters) {
      next_sc2 = row_active ? __half2half2(*SCALE_PTR((it + 1) * BK))
                            : __half2half2(__float2half(0.f));
    }

    // ---- four mma K-substeps of 16 over this BK=64 chunk ----
    // p_idx = (ks + tig*2) >> 3: with ks in {0,16,32,48} and tig*2 in {0..6},
    // p_idx = ks>>3 in {0,2,4,6} and p_idx2 = (ks+8)>>3 in {1,3,5,7} -- both are
    // compile-time-foldable per unrolled ks, so the 8-way select below reduces
    // to a direct register pick (no dynamic indexing, no spill).
    #pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      // Phase 8: iterate over 4 M-tiles. B packs are reused across all M-tiles
      // (loaded once above, register-resident). Only A fragments change per M-tile.
      // Dequant B once per ks (same for all M-tiles — B is weight, not activation).
      uint32_t b0, b1;
      int k_base = ks + tig * 2;
      int p_idx = k_base >> 3;
      b0 = dequant_reg(
          (p_idx == 0) ? pack0 : (p_idx == 1) ? pack1 : (p_idx == 2) ? pack2 :
          (p_idx == 3) ? pack3 : (p_idx == 4) ? pack4 : (p_idx == 5) ? pack5 :
          (p_idx == 6) ? pack6 : pack7,
          k_base, sc2);
      int k_base2 = k_base + 8;
      int p_idx2 = k_base2 >> 3;
      b1 = dequant_reg(
          (p_idx2 == 0) ? pack0 : (p_idx2 == 1) ? pack1 : (p_idx2 == 2) ? pack2 :
          (p_idx2 == 3) ? pack3 : (p_idx2 == 4) ? pack4 : (p_idx2 == 5) ? pack5 :
          (p_idx2 == 6) ? pack6 : pack7,
          k_base2, sc2);

      // M-tile 0: rows [tile_m + 0*16 .. +16)
      {
        uint32_t a0, a1, a2, a3;
        ldmatrix_a_x4(a0, a1, a2, a3, &A_smem[stage][0][0], ks);
        mma_m16n8k16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
      }
      // M-tile 1: rows [tile_m + 1*16 .. +16)
      {
        uint32_t a0, a1, a2, a3;
        ldmatrix_a_x4(a0, a1, a2, a3, &A_smem[stage][16][0], ks);
        mma_m16n8k16(a0, a1, a2, a3, b0, b1, c4, c5, c6, c7);
      }
    }

    if (more_to_prefetch) issue_loads(it + STAGES - 1);

    // Required before the next iteration: stage `it % STAGES`'s buffer gets
    // its NEXT overwrite issued as soon as iteration `it+1`'s prefetch fires
    // (the pipeline depth is STAGES-1, so reuse happens on the very next
    // iteration, not STAGES iterations later -- see plan §4.2/review for the
    // full trace). This barrier ensures every thread's ldmatrix read of THIS
    // stage (above) has completed before any thread issues a new cp.async
    // write to it on the next iteration -- the cross-thread WAR hazard
    // wait_group's own (read-after-write-complete only) guarantee doesn't
    // cover. NOTE: this keeps 2 barriers/iteration, same count as Phase <=4 --
    // the approved plan's "remove per-BK full-block barriers" aspiration is
    // not fully realized by this first Phase-5 pass (see review doc); real
    // overlap still occurs because wait_group only blocks on the OLDEST
    // group, not all outstanding ones, so further-future stages' transfers
    // keep flowing across this barrier.
    __syncthreads();
  }
#undef SCALE_PTR

  // ---- epilogue: D fragment -> out[M,N] + bias. m16n8 D layout (4 f32/lane) ----
  // Phase 8: 4 M-tiles, each with 4 accumulators (c0-c3, c4-c7, c8-c11, c12-c15).
  int n_base = tile_n + warp * 8 + tig * 2;
  float b_lo = (bias && (n_base + 0) < N) ? __half2float(bias[n_base + 0]) : 0.f;
  float b_hi = (bias && (n_base + 1) < N) ? __half2float(bias[n_base + 1]) : 0.f;

  // M-tile 0
  { int r0 = tile_m + gid, r1 = tile_m + gid + 8;
    if (r0 < M) { if (n_base+0 < N) out[r0*N + n_base+0] = __float2half(c0 + b_lo);
                  if (n_base+1 < N) out[r0*N + n_base+1] = __float2half(c1 + b_hi); }
    if (r1 < M) { if (n_base+0 < N) out[r1*N + n_base+0] = __float2half(c2 + b_lo);
                  if (n_base+1 < N) out[r1*N + n_base+1] = __float2half(c3 + b_hi); } }
  // M-tile 1
  { int r0 = tile_m + 16 + gid, r1 = tile_m + 16 + gid + 8;
    if (r0 < M) { if (n_base+0 < N) out[r0*N + n_base+0] = __float2half(c4 + b_lo);
                  if (n_base+1 < N) out[r0*N + n_base+1] = __float2half(c5 + b_hi); }
    if (r1 < M) { if (n_base+0 < N) out[r1*N + n_base+0] = __float2half(c6 + b_lo);
                  if (n_base+1 < N) out[r1*N + n_base+1] = __float2half(c7 + b_hi); } }
}

// M=1 decode-specific fast path (warp-per-row GEMV). When M=1 the m16n8k16 mma
// wastes 15/16 of the A tile; this kernel skips mma entirely.
//
// Structure: each WARP owns one N output row; its 32 lanes split the K dimension
// and warp-shuffle-reduce the partial dot products. This is the textbook optimal
// M=1 (GEMV) layout and fixes the two structural bottlenecks of the prior
// 1-N-per-thread / 128-N-per-block design measured on A100 (0.73x, ~15% HBM BW):
//   1) COALESCING: within a warp, lane `l` reads packed int32 at
//      w_row[base + l], so 32 lanes read 32 CONSECUTIVE int32 = one 128 B
//      transaction. (The old layout had each thread read its OWN N row, striding
//      the warp by Kp*4 B = up to 9.5 KB apart.)
//   2) OCCUPANCY: grid = ceil(N/4) blocks (4 warps/block). For N=3584 that is
//      896 blocks vs the old 28 -- the old design left ~74% of A100 SMs idle on
//      narrow-N shapes (the K=18944/N=3584 regression).
// It also removes the per-K-tile smem-B round trip and the two __syncthreads()
// that fully exposed HBM latency; the only barrier left guards X staging.
//
// A chunk = warpSize packed int32 = 256 K-values, one packed word per lane.
// group_size=128 divides K_PER_CHUNK=256 evenly, so each lane's 8 nibbles fall
// inside a single scale group (lanes 0-15 -> group g, lanes 16-31 -> group g+1).
__global__ void __launch_bounds__(128) marlin_w4a16_decode_m1_kernel(
    const __half* __restrict__ x,          // [1, K] row-major
    const int32_t* __restrict__ w_packed,  // [N, K/8]
    const __half* __restrict__ scales,     // [N, K/group_size]
    const __half* __restrict__ bias,       // [N] or nullptr
    __half* __restrict__ out,              // [1, N] row-major
    int N, int K, int group_size) {

  constexpr int WARPS = 4;                       // warps per block

  const int warp_id = threadIdx.x >> 5;          // 0..3
  const int lane = threadIdx.x & 31;             // 0..31
  const int n = blockIdx.x * WARPS + warp_id;    // this warp's N row
  // All 32 lanes of a warp share the same n, so this early-out never diverges
  // within a warp and there is no __syncthreads() in the kernel to deadlock.
  if (n >= N) return;

  const int Kp = K >> 3;                          // packed int32 per row
  const int Sg = K / group_size;                  // scale groups per row
  const int32_t* w_row = w_packed + static_cast<size_t>(n) * Kp;

  // No smem X staging and NO barriers: x[1,K] is tiny and reused by every N row
  // in every block, so it stays L2-resident. Reading it directly removes the
  // per-chunk __syncthreads() that serialized all 4 warps and blocked
  // memory-level parallelism. Weight reads (the critical HBM path) stay
  // coalesced: lane l reads w_row[base+l] -> 32 consecutive int32 = one 128 B
  // transaction. The outer #pragma unroll keeps several weight loads in flight
  // per warp so HBM latency is hidden.
  float acc = 0.f;
  #pragma unroll 4
  for (int pi = lane; pi < Kp; pi += 32) {
    uint32_t bits = static_cast<uint32_t>(w_row[pi]);   // coalesced across warp
    const int kbase = pi << 3;                          // 8 k-values per packed word
    // The 8 nibbles (k = kbase..kbase+7) lie inside one scale group.
    float sc = __half2float(scales[n * Sg + kbase / group_size]);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float xf = __half2float(x[kbase + j]) * sc;       // L2-resident
      uint32_t nib = bits >> (j * 4);
      acc = __fmaf_rn(xf, static_cast<float>(
                tnd::marlin::sign_extend_s4(nib)), acc);
    }
  }

  // Warp-reduce the 32 lane partials into lane 0.
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }

  if (lane == 0) {
    float b = (bias) ? __half2float(bias[n]) : 0.f;
    out[n] = __float2half(acc + b);
  }
}

}  // namespace

extern "C" void engage_mark_marlin_w4a16();  // telemetry idx 7 (Marlin fast launch)

// Host wrappers MUST live in namespace tnd (torch_bindings.cpp links tnd::
// symbols; global-scope defs only explode at dlopen). Same note as the sibling
// quant kernels.
namespace tnd {

// marlin_w4a16_linear: drop-in faster path for w4a16_linear. SAME packed format.
// Falls back to the reference w4a16_linear (dequant + cuBLAS) for bf16 or on
// pre-SM80; the fast tensor-core path serves fp16 on SM80+.
at::Tensor w4a16_linear_torch(at::Tensor x, at::Tensor w_packed, at::Tensor scales,
                              std::optional<at::Tensor> bias, int64_t group_size);

at::Tensor marlin_w4a16_linear_torch(
    at::Tensor x, at::Tensor w_packed, at::Tensor scales,
    std::optional<at::Tensor> weight_fp16,
    std::optional<at::Tensor> bias, int64_t group_size) {

  TORCH_CHECK(x.is_cuda(), "marlin_w4a16_linear: x must be CUDA");
  TORCH_CHECK(w_packed.is_cuda() && scales.is_cuda(), "marlin_w4a16_linear: weights must be CUDA");
  TORCH_CHECK(w_packed.scalar_type() == at::kInt, "marlin_w4a16_linear: w_packed must be int32");

  // fp16 + SM80 tensor-core fast path only; everything else routes to the proven
  // reference kernel so no input silently produces wrong output.
  if (x.scalar_type() != at::kHalf || !tnd_marlin_supported()) {
    return w4a16_linear_torch(x, w_packed, scales, bias, group_size);
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto x_c = x.contiguous();
  const int64_t N = w_packed.size(0);
  const int64_t K = w_packed.size(1) * 8;
  const int64_t M = x_c.numel() / K;

  TORCH_CHECK(K % group_size == 0, "marlin_w4a16_linear: K must be divisible by group_size");
  TORCH_CHECK((group_size % BK) == 0, "marlin_w4a16_linear: group_size must be a multiple of BK(64)");
  TORCH_CHECK((K % BK) == 0, "marlin_w4a16_linear: K must be a multiple of BK(64)");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "marlin_w4a16_linear: scales must be fp16");

  std::vector<int64_t> out_shape(x_c.sizes().vec());
  out_shape.back() = N;
  auto out = at::empty({M, N}, x_c.options());

  const __half* bias_ptr = nullptr;
  at::Tensor bias_c;
  if (bias.has_value()) {
    bias_c = bias.value().to(at::kHalf).contiguous();
    bias_ptr = reinterpret_cast<const __half*>(bias_c.data_ptr<at::Half>());
  }

  auto stream = at::cuda::getCurrentCUDAStream();

  // M=1 decode fast path: skip mma, use scalar dot product (no A staging,
  // no ldmatrix, minimal registers). Requires K % 128 == 0 (BK_DECODE).
  //
  // M>1 sentinel: the mma kernel (marlin_w4a16_kernel) is 0.332x cuBLAS at
  // M=64 (per A100 Phase 5 metrics) — launching it for batched decode would
  // regress serving throughput ~3x. Return a zero-element sentinel tensor;
  // the Python _fwd caller checks out.numel()==0 and falls back to the stock
  // fp16 cuBLAS Linear.forward (_orig). This avoids both the 0.332x mma
  // regression AND the 15x-worse w4a16_linear_torch reference path. M=1
  // keeps the 1.62x decode_m1 win (the only shippable Marlin shape until
  // Phase 6 occupancy/tile sweep clears Gate 1 at M=64).
  if (M == 1 && (K % 128) == 0) {
    // Warp-per-row GEMV: 4 warps/block, one N row per warp -> ceil(N/4) blocks.
    constexpr int WARPS_PER_BLOCK = 4;
    dim3 grid_d((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    engage_mark_marlin_w4a16();
    marlin_w4a16_decode_m1_kernel<<<grid_d, 128, 0, stream>>>(
        reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
        w_packed.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        bias_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(group_size));
  } else {
    // M>1 (batched decode / prefill). Phase 8: BM=32 mma kernel now beats
    // cuBLAS at M=8/16/32 for the high-N (gate/up) shape (1.29×/1.31×/1.15×).
    // Route to mma when N is large enough for sufficient grid parallelism
    // (N >= 6912 = 108 SMs × 64 BN). For low-N (down-proj, N=3584) the mma is
    // still 0.43× — keep stock cuBLAS via weight_fp16 fallback. This gives a
    // real serving win at conc=8-32 for gate/up projections while avoiding
    // the down-proj regression.
    //
    // When weight_fp16 is absent (test harness, no fp16 fallback), always use
    // the mma kernel regardless of N — the test validates correctness, not perf.
    constexpr int MMA_MIN_N = 108 * BN;  // grid must fill all 108 A100 SMs
    constexpr int MMA_MAX_M = 32;        // mma only wins at M<=32 (M=64 is 0.63x)
    bool mma_wins = (N >= MMA_MIN_N) && (M <= MMA_MAX_M);
    if (weight_fp16.has_value() && !mma_wins) {
      // Low-N (down-proj) or large-M shape: mma is slower than cuBLAS, use stock fp16.
      // Do NOT engage_mark_marlin_w4a16 here: this is a fallback path, not a
      // fast Marlin kernel launch. Marks belong immediately before the two
      // actual Marlin kernels (decode_m1 and mma) so telemetry correctly counts
      // fast launches only.
      auto y = at::linear(x_c, weight_fp16.value(), bias);
      return y.view(out_shape);
    }
    // High-N, M<=32 (gate/up at conc<=32) or test harness: use mma kernel.
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    engage_mark_marlin_w4a16();
    marlin_w4a16_kernel<<<grid, THREADS, 0, stream>>>(
        reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
        w_packed.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        bias_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        static_cast<int>(group_size));
  }

  return out.view(out_shape);
}

}  // namespace tnd

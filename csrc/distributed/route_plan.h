#pragma once

// plan_dispatch kernel launchers for EP Phase 0 — see
// the EP phase 0 dispatcher design (RoutePlan Dat, plan_dispatch
// Trn). Implementation in csrc/distributed/route_plan.cu (compiled into
// tnd_paged_cuda under TND_ENABLE_EP).
//
// Torch-free by design (raw pointers + cudaStream_t), mirroring
// csrc/core/cuda_graph_buffers.h: the torch boundary lives only in
// ep_torch_bindings.cpp / ep_dispatcher.cpp.
//
// RoutePlan is a flat SoA, all int32 device-resident:
//   send_counts[N]    — slots this rank sends to each dest rank (histogram)
//   send_offsets[N+1] — exclusive prefix sum of send_counts (canonical PACKED
//                       layout; informational/test-hook — the WIRE layout uses
//                       the fixed per-peer stride M, see ep_dispatcher.h)
//   recv_counts[N]    — slots this rank receives from each source rank
//   recv_offsets[N+1] — exclusive prefix sum of recv_counts (packed; ditto)
//   perm[N*C]         — wire packet slot j -> original slot s (s = token*k + i);
//                       indexed by j in [0, N*M), so it is N*C-capacity
//   inv[C]            — original slot s -> wire packet slot j (inverse of perm)
//   cursors[N]        — per-dest wire bases (p*M) advanced by the stable
//                       counting sort that materializes perm (deterministic —
//                       identical inputs give bitwise-identical packets)
//
// The counts exchange carries a per-rank row of N+1 int32 — [M, send_counts...]
// — gathered into gather_all[N*(N+1)] (row s = source s's row). M is the
// per-call slot count T*top_k, a HOST-known value written into the row by the
// stage-2 kernel (no H2D memcpy → CUDA-graph capturable). Stage 3 traps
// (__trap, compiled in all build modes) if any rank's M differs from this
// rank's: the capacity-fixed all-to-all is only deadlock-free when every rank
// dispatches the same M per step (the lockstep-convoy invariant — the runner
// enforces it via equal DP splits / fixed-length decode), and a mismatch must
// abort loudly, never hang inside NCCL.
//
// No host sync anywhere: counts cross ranks via the fixed-size ncclAllGather
// (ep_nccl.cpp), never via D2H.

#include <cstdint>

// Forward-declare cuda types so this header is includable from non-CUDA TUs
// (the csrc/core/cuda_graph_buffers.h idiom).
struct CUstream_st;
typedef struct CUstream_st *cudaStream_t;

namespace tnd {

// Stage 1: zero send_counts[N], then histogram the destination rank of every
// slot s in [0, M): dest = expert_to_rank[topk_ids[s]]. One atomicAdd per slot.
void launch_ep_plan_histogram(const int32_t *topk_ids,      // [M] device
                              const int32_t *expert_to_rank, // [E] device
                              int32_t *send_counts,          // [N] device
                              int32_t M, int32_t N, cudaStream_t stream);

// Stage 2: build this rank's gather row [N+1]: row[0] = M (host value written
// by the kernel — no H2D memcpy, so capture-safe), row[1+p] = send_counts[p].
void launch_ep_build_gather_row(const int32_t *send_counts, // [N] device
                                int32_t *gather_row,        // [N+1] device
                                int32_t N, int32_t M, cudaStream_t stream);

// Stage 3 (after the all-gather landed gather_all[N*(N+1)] on this rank):
// single-block kernel — loud M-agreement check (trap on mismatch), then
// send_offsets prefix, recv_counts[p] = gather_all[p*(N+1) + 1 + rank],
// recv_offsets prefix, and the wire-layout cursors cursors[p] = p*M. O(N)
// serial work on one thread (N = world_size, tiny).
void launch_ep_plan_finalize(const int32_t *send_counts, // [N] device
                             const int32_t *gather_all,  // [N*(N+1)] device
                             int32_t *send_offsets,      // [N+1] device
                             int32_t *recv_counts,       // [N] device
                             int32_t *recv_offsets,      // [N+1] device
                             int32_t *cursors,           // [N] device
                             int32_t N, int32_t rank, int32_t M,
                             cudaStream_t stream);

// Stage 4: materialize perm/inv — a STABLE counting sort of slots by
// destination rank (ascending original order inside every wire segment).
// Single block, chunked ballot scan (deterministic — the loopback gate
// asserts bitwise-identical packets for identical inputs, and at world == 1
// the stable single-destination permute is the identity layout). cursors[p]
// starts at the wire base p*M (written by stage 3) and advances per chunk.
void launch_ep_plan_perm(const int32_t *topk_ids,      // [M] device
                         const int32_t *expert_to_rank, // [E] device
                         int32_t *cursors,              // [N] device
                         int32_t *perm,                 // [N*C] device
                         int32_t *inv,                  // [C] device
                         int32_t M, int32_t N, cudaStream_t stream);

} // namespace tnd

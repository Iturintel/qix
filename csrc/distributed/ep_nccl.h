#pragma once

// NCCL leg for EP Phase 0 (plan-ep-phase0-dispatcher.md: all_to_all Trn,
// counts_a2a Trm, oob_bootstrap Trm). Raw nccl.h route (OQ-1 primary; runtime
// nccl-cu13 2.28.x from the torch pip closure). Implementation in
// csrc/distributed/ep_nccl.cpp (compiled into tnd_paged_cuda under
// TND_ENABLE_EP; never in TND_TORCHFREE builds).
//
// Capacity-fixed carrier contract: every all-to-all moves a host-known,
// compile-time-per-call constant element count per peer, so the grouped
// ncclSend/ncclRecv sequence is stream-ordered and CUDA-graph capturable
// (NCCL >= 2.9.7; runtime pinned at 2.28.x). No device value is ever read on
// the host. world == 1 degenerates to the self-segment local permute copy on
// the SAME code path (the peer loop is empty; there is no world-size branch).

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include <nccl.h>

namespace tnd {

// One all-to-all payload array: for each peer p, the segment
// send[p*count_per_peer ... (p+1)*count_per_peer) goes to p, and the segment
// received from p lands at the same offset of recv. dtype is the NCCL element
// type (count_per_peer is in ELEMENTS, not bytes).
struct TndEpA2AItem {
  const void *send;
  void *recv;
  size_t count_per_peer;
  ncclDataType_t dtype;
};

// Init edge: NCCL bootstrap. Rank 0 calls ncclGetUniqueId and serves it over a
// blocking TCP rendezvous (torchrun-compatible): MASTER_ADDR / MASTER_PORT
// from the environment; the exchange runs on port (MASTER_PORT + 1) so it can
// never collide with a c10d TCPStore on MASTER_PORT itself — override with
// TND_EP_BOOTSTRAP_PORT. Defaults: addr 127.0.0.1, port 29501. world == 1
// skips TCP entirely (init-edge degenerate, not a step-path branch). Throws
// std::runtime_error loudly on ANY socket/NCCL failure (no silent fallback).
// The caller must have the rank-local CUDA device current (the NCCL
// communicator binds to it).
ncclComm_t tnd_ep_nccl_init(int32_t world_size, int32_t rank);

// Teardown: ncclCommDestroy; logs but never throws (dtor-safe).
void tnd_ep_nccl_destroy(ncclComm_t comm) noexcept;

// counts_a2a (Trm): every rank broadcasts its gather row ([M, send_counts...],
// row_len = N+1 int32 — M rides along so the plan_finalize kernel can check
// the lockstep-M invariant on device and trap loudly on mismatch) into every
// rank's gather_all[N*row_len] (row s = source s's row). One ncclAllGather —
// fixed size per rank, the only variable-CONTENT exchange in the plan and it
// is size-FIXED. recv_counts[p] = gather_all[p*row_len + 1 + rank] is
// recovered on device by the plan_finalize kernel.
void tnd_ep_counts_gather(ncclComm_t comm, const int32_t *gather_row,
                          int32_t *gather_all, int32_t row_len,
                          cudaStream_t stream);

// all_to_all (Trm): one ncclGroupStart/End wrapping, for every item and every
// peer p != rank, ncclSend(segment p of item.send) / ncclRecv(into segment p
// of item.recv). The self segment (p == rank) is a stream-ordered D2D
// cudaMemcpyAsync AFTER the group — for world == 1 this is the entire local
// permute copy, on the identical code path.
void tnd_ep_all_to_all(ncclComm_t comm, int32_t world, int32_t rank,
                       const TndEpA2AItem *items, int32_t n_items,
                       cudaStream_t stream);

} // namespace tnd

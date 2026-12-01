#pragma once

// NCCL leg for TP Phase 0 (plan-tp-phase0-dense.md: all_reduce_sum / all_gather
// Trn, oob_bootstrap Trm). Raw nccl.h route — csrc/distributed/ep_nccl.h with
// the grouped all-to-all deleted and exactly two collectives in its place.
// Implementation in csrc/distributed/tp_nccl.cpp (compiled into tnd_paged_cuda
// under TND_ENABLE_TP; never in TND_TORCHFREE builds).
//
// Carrier contract: every call moves a host-known element count on the caller's
// stream, so both legs are CUDA-graph capturable (NCCL >= 2.9.7; runtime pinned
// at 2.28.x — EP-proven at buckets [1,2,4,8]). No device value is ever read on
// the host. world == 1 never reaches this header at all: TpGroup constructs
// without a communicator and both collectives become local no-ops on the same
// call sites (csrc/distributed/tp_group.h).
//
// Port family (plan §Rank-0 broadcast): the uniqueId rendezvous runs on
// MASTER_PORT + 3 (TND_TP_NCCL_PORT overrides), clear of EP's +1 bootstrap and
// +2 convoy, so a future EP x TP grid bootstraps both communicators side by
// side.

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include <nccl.h>

namespace tnd {

// Init edge: NCCL bootstrap. Rank 0 calls ncclGetUniqueId and serves it over a
// blocking TCP rendezvous (torchrun-compatible): MASTER_ADDR / MASTER_PORT from
// the environment, exchange on port (MASTER_PORT + 3) — override with
// TND_TP_NCCL_PORT. Defaults: addr 127.0.0.1, port 29503. Throws
// std::runtime_error loudly on ANY socket/NCCL failure (no silent fallback).
// The caller must have the rank-local CUDA device current (the communicator
// binds to it). world_size == 1 is rejected: the degenerate group never builds
// a communicator (see tp_group.h).
ncclComm_t tnd_tp_nccl_init(int32_t world_size, int32_t rank);

// Teardown: ncclCommDestroy; logs but never throws (dtor-safe). Callers must
// destroy captured cudaGraphExecs FIRST — ncclCommFinalize hangs on a live
// captured exec (proven at EP teardown, python/tnd/_ep_runner.py:206).
void tnd_tp_nccl_destroy(ncclComm_t comm) noexcept;

// all_reduce_sum (Trn): ncclSum over `count` elements. send == recv is the
// in-place form NCCL supports and the model forward always uses (the partial
// sum is a fresh GEMM output). Stream-ordered, host-known count.
void tnd_tp_all_reduce_sum(ncclComm_t comm, const void *send, void *recv,
                           size_t count, ncclDataType_t dtype, int32_t rank,
                           cudaStream_t stream);

// reduce_scatter_sum (Trn): ncclSum over the ranks of a `[N * count_per_rank]`
// send buffer; rank r receives elements `[r * count_per_rank, (r + 1) *
// count_per_rank)` of the sum. With a row-major [T, H] payload that is rank
// r's rows [rT/N, (r+1)T/N) -- the sequence-parallel half of an all-reduce
// ( T1). Stream-ordered, host-known
// count, capturable like the other legs.
void tnd_tp_reduce_scatter_sum(ncclComm_t comm, const void *send, void *recv,
                               size_t count_per_rank, ncclDataType_t dtype,
                               int32_t rank, cudaStream_t stream);

// all_gather (Trn): rank r's `count_per_rank` elements land at recv offset
// r*count_per_rank — NCCL's rank-major concatenation. The [B, V/N] -> [B, V]
// row-interleave that the sampler wants is the caller's reshape (tp_group.h);
// this leg is the raw collective.
void tnd_tp_all_gather(ncclComm_t comm, const void *send, void *recv,
                       size_t count_per_rank, ncclDataType_t dtype,
                       int32_t rank, cudaStream_t stream);

} // namespace tnd

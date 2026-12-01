// plan_dispatch kernels for EP Phase 0 (RoutePlan SoA — see route_plan.h and
//). Flat int32 SoA, no
// per-token host loops, no D2H: the only cross-rank traffic is the fixed-size
// [M, send_counts...] all-gather that lands gather_all between stages 2 and 3.

#include "csrc/distributed/route_plan.h"

#ifdef TND_ENABLE_EP

#include <cstdio>
#include <cuda_runtime.h>

namespace tnd {

namespace {

constexpr int kPlanThreads = 256;

__global__ void ep_plan_histogram_kernel(const int32_t *__restrict__ topk_ids,
                                         const int32_t *__restrict__ expert_to_rank,
                                         int32_t *__restrict__ send_counts,
                                         int32_t M) {
  const int32_t s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= M) return;
  atomicAdd(&send_counts[expert_to_rank[topk_ids[s]]], 1);
}

__global__ void ep_build_gather_row_kernel(const int32_t *__restrict__ send_counts,
                                           int32_t *__restrict__ gather_row,
                                           int32_t N, int32_t M) {
  if (threadIdx.x != 0) return;
  gather_row[0] = M;
  for (int32_t p = 0; p < N; ++p) {
    gather_row[1 + p] = send_counts[p];
  }
}

// O(N) serial prefix work on a single thread: N = world_size (<= 64 in every
// planned phase), so this is a handful of registers — no scan machinery. The
// M-agreement check runs first: every rank must dispatch the same M per step
// (lockstep convoy) or the capacity-fixed a2a deadlocks — trap loudly instead.
__global__ void ep_plan_finalize_kernel(const int32_t *__restrict__ send_counts,
                                        const int32_t *__restrict__ gather_all,
                                        int32_t *__restrict__ send_offsets,
                                        int32_t *__restrict__ recv_counts,
                                        int32_t *__restrict__ recv_offsets,
                                        int32_t *__restrict__ cursors,
                                        int32_t N, int32_t rank, int32_t M) {
  if (threadIdx.x != 0) return;
  const int32_t row = N + 1;
  for (int32_t s = 0; s < N; ++s) {
    const int32_t m_s = gather_all[s * row];
    if (m_s != M) {
      printf("[tnd_ep] FATAL: dispatch M mismatch across ranks: my M=%d, "
             "source rank %d dispatched M=%d — every rank must dispatch the "
             "same T*top_k per step (lockstep convoy)\n",
             M, s, m_s);
      __trap();
    }
  }
  int32_t acc = 0;
  for (int32_t p = 0; p < N; ++p) {
    send_offsets[p] = acc;
    acc += send_counts[p];
  }
  send_offsets[N] = acc;
  acc = 0;
  for (int32_t p = 0; p < N; ++p) {
    // source p's gather row: [M_p, send_counts_p[0..N-1]]; my receive count
    // from p is send_counts_p[rank].
    const int32_t c = gather_all[p * row + 1 + rank];
    recv_counts[p] = c;
    recv_offsets[p] = acc;
    acc += c;
  }
  recv_offsets[N] = acc;
  // Wire layout: dest p's segment starts at the fixed per-peer stride p*M
  // (capacity-fixed carrier — the a2a element count is a host-known constant).
  for (int32_t p = 0; p < N; ++p) {
    cursors[p] = p * M;
  }
}

// STABLE perm: slots are placed into wire segments in ascending original
// order (deterministic — no atomics). One block processes slots in ascending
// chunks of blockDim; per chunk, per-warp ballots give each slot its
// intra-warp rank among same-dest slots, a shared scan over warps gives each
// warp its base, and the global cursors (starting at p*M) advance by the
// chunk totals. Shared: nwarps*N counts + N totals.
__global__ void ep_plan_perm_kernel(const int32_t *__restrict__ topk_ids,
                                    const int32_t *__restrict__ expert_to_rank,
                                    int32_t *__restrict__ cursors,
                                    int32_t *__restrict__ perm,
                                    int32_t *__restrict__ inv, int32_t M,
                                    int32_t N) {
  extern __shared__ int32_t sh[]; // [nwarps*N] counts/bases + [N] chunk totals
  const int32_t nwarps = blockDim.x / 32;
  int32_t *sh_wc = sh;            // [nwarps * N]
  int32_t *sh_tot = sh + nwarps * N; // [N]
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  for (int32_t base = 0; base < M; base += blockDim.x) {
    const int32_t s = base + tid;
    const bool valid = s < M;
    const int32_t dest = valid ? expert_to_rank[topk_ids[s]] : -1;
    int32_t lane_rank = 0;
    for (int32_t p = 0; p < N; ++p) {
      const unsigned mask = __ballot_sync(0xffffffffu, dest == p);
      if (dest == p) {
        lane_rank = __popc(mask & ((1u << lane) - 1u));
      }
      if (lane == 0) {
        sh_wc[warp * N + p] = __popc(mask);
      }
    }
    __syncthreads();
    if (tid == 0) {
      for (int32_t p = 0; p < N; ++p) {
        int32_t run = 0;
        for (int32_t w = 0; w < nwarps; ++w) {
          const int32_t v = sh_wc[w * N + p];
          sh_wc[w * N + p] = run; // exclusive warp base within the chunk
          run += v;
        }
        sh_tot[p] = run;
      }
    }
    __syncthreads();
    if (valid) {
      const int32_t pos = cursors[dest] + sh_wc[warp * N + dest] + lane_rank;
      perm[pos] = s;
      inv[s] = pos;
    }
    __syncthreads();
    if (tid == 0) {
      for (int32_t p = 0; p < N; ++p) {
        cursors[p] += sh_tot[p];
      }
    }
    __syncthreads();
  }
}

} // namespace

void launch_ep_plan_histogram(const int32_t *topk_ids,
                              const int32_t *expert_to_rank,
                              int32_t *send_counts, int32_t M, int32_t N,
                              cudaStream_t stream) {
  cudaMemsetAsync(send_counts, 0, static_cast<size_t>(N) * sizeof(int32_t),
                  stream);
  const int32_t blocks = (M + kPlanThreads - 1) / kPlanThreads;
  ep_plan_histogram_kernel<<<blocks, kPlanThreads, 0, stream>>>(
      topk_ids, expert_to_rank, send_counts, M);
}

void launch_ep_build_gather_row(const int32_t *send_counts,
                                int32_t *gather_row, int32_t N, int32_t M,
                                cudaStream_t stream) {
  ep_build_gather_row_kernel<<<1, 32, 0, stream>>>(send_counts, gather_row, N,
                                                   M);
}

void launch_ep_plan_finalize(const int32_t *send_counts,
                             const int32_t *gather_all, int32_t *send_offsets,
                             int32_t *recv_counts, int32_t *recv_offsets,
                             int32_t *cursors, int32_t N, int32_t rank,
                             int32_t M, cudaStream_t stream) {
  ep_plan_finalize_kernel<<<1, 32, 0, stream>>>(
      send_counts, gather_all, send_offsets, recv_counts, recv_offsets, cursors,
      N, rank, M);
}

void launch_ep_plan_perm(const int32_t *topk_ids,
                         const int32_t *expert_to_rank, int32_t *cursors,
                         int32_t *perm, int32_t *inv, int32_t M, int32_t N,
                         cudaStream_t stream) {
  constexpr int32_t kPermThreads = 256;
  const int32_t nwarps = kPermThreads / 32;
  const size_t shmem =
      static_cast<size_t>(nwarps * N + N) * sizeof(int32_t);
  ep_plan_perm_kernel<<<1, kPermThreads, shmem, stream>>>(
      topk_ids, expert_to_rank, cursors, perm, inv, M, N);
}

} // namespace tnd

#endif // TND_ENABLE_EP

// Dispatch payload pack + packet compaction + combine scatter kernels for EP
// Phase 0 (see ep_kernels.h for the layout and weight contracts).

#include "csrc/distributed/ep_kernels.h"

#ifdef TND_ENABLE_EP

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tnd {

namespace {

constexpr int kRowThreads = 256;

__global__ void ep_pack_kernel(const __nv_bfloat16 *__restrict__ x,
                               const int32_t *__restrict__ topk_ids,
                               const float *__restrict__ topk_w,
                               const int32_t *__restrict__ perm,
                               const int32_t *__restrict__ send_counts,
                               __nv_bfloat16 *__restrict__ send_x,
                               float *__restrict__ send_w,
                               int32_t *__restrict__ send_ids, int32_t M,
                               int32_t K, int32_t top_k, int32_t e_loc,
                               int32_t pad_sentinel) {
  const int32_t j = blockIdx.x; // wire slot in [0, N*M)
  const int32_t dest = j / M;
  const int32_t intra = j - dest * M;
  __nv_bfloat16 *__restrict__ dst = send_x + static_cast<size_t>(j) * K;
  if (intra < send_counts[dest]) {
    const int32_t s = perm[j];
    const int32_t t = s / top_k;
    if (threadIdx.x == 0) {
      send_w[j] = topk_w[s];
      send_ids[j] = topk_ids[s] - dest * e_loc;
    }
    const __nv_bfloat16 *__restrict__ src = x + static_cast<size_t>(t) * K;
    for (int32_t kk = threadIdx.x; kk < K; kk += blockDim.x) {
      dst[kk] = src[kk];
    }
  } else {
    if (threadIdx.x == 0) {
      send_w[j] = 0.0f;
      send_ids[j] = pad_sentinel;
    }
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    for (int32_t kk = threadIdx.x; kk < K; kk += blockDim.x) {
      dst[kk] = zero;
    }
  }
}

__global__ void ep_compact_kernel(const __nv_bfloat16 *__restrict__ stage_x,
                                  const float *__restrict__ stage_w,
                                  const int32_t *__restrict__ stage_ids,
                                  const int32_t *__restrict__ recv_counts,
                                  const int32_t *__restrict__ recv_offsets,
                                  __nv_bfloat16 *__restrict__ packet_x,
                                  float *__restrict__ packet_w,
                                  int32_t *__restrict__ packet_ids, int32_t M,
                                  int32_t K) {
  const int32_t j = blockIdx.x; // staging wire slot in [0, N*M)
  const int32_t src = j / M;
  const int32_t c = j - src * M;
  if (c >= recv_counts[src]) return; // staging padding: dropped
  const int32_t dst = recv_offsets[src] + c;
  if (threadIdx.x == 0) {
    packet_w[dst] = stage_w[j];
    packet_ids[dst] = stage_ids[j];
  }
  const __nv_bfloat16 *__restrict__ s = stage_x + static_cast<size_t>(j) * K;
  __nv_bfloat16 *__restrict__ d = packet_x + static_cast<size_t>(dst) * K;
  for (int32_t kk = threadIdx.x; kk < K; kk += blockDim.x) {
    d[kk] = s[kk];
  }
}

__global__ void ep_tail_fill_kernel(__nv_bfloat16 *__restrict__ packet_x,
                                    float *__restrict__ packet_w,
                                    int32_t *__restrict__ packet_ids,
                                    const int32_t *__restrict__ recv_offsets,
                                    int32_t N, int32_t K, int32_t sentinel) {
  const int32_t j = blockIdx.x; // packed packet row in [0, N*c_step)
  if (j < recv_offsets[N]) return; // real rows are the compaction's territory
  if (threadIdx.x == 0) {
    packet_w[j] = 0.0f;
    packet_ids[j] = sentinel;
  }
  __nv_bfloat16 *__restrict__ d = packet_x + static_cast<size_t>(j) * K;
  const __nv_bfloat16 zero = __float2bfloat16(0.0f);
  for (int32_t kk = threadIdx.x; kk < K; kk += blockDim.x) {
    d[kk] = zero;
  }
}

__global__ void ep_uncompact_kernel(const __nv_bfloat16 *__restrict__ packet_out,
                                    const int32_t *__restrict__ recv_counts,
                                    const int32_t *__restrict__ recv_offsets,
                                    __nv_bfloat16 *__restrict__ stage_x,
                                    int32_t M, int32_t K) {
  const int32_t j = blockIdx.x; // staging wire slot in [0, N*M)
  const int32_t src = j / M;
  const int32_t c = j - src * M;
  if (c >= recv_counts[src]) return;
  const int32_t dst = recv_offsets[src] + c;
  const __nv_bfloat16 *__restrict__ s = packet_out + static_cast<size_t>(dst) * K;
  __nv_bfloat16 *__restrict__ d = stage_x + static_cast<size_t>(j) * K;
  for (int32_t kk = threadIdx.x; kk < K; kk += blockDim.x) {
    d[kk] = s[kk];
  }
}

__global__ void ep_combine_kernel(const __nv_bfloat16 *__restrict__ ret_x,
                                  const int32_t *__restrict__ inv,
                                  const float *__restrict__ send_w,
                                  __nv_bfloat16 *__restrict__ out, int32_t K,
                                  int32_t top_k) {
  const int32_t t = blockIdx.x;
  __nv_bfloat16 *__restrict__ dst = out + static_cast<size_t>(t) * K;
  for (int32_t kk = threadIdx.x; kk < K; kk += blockDim.x) {
    float acc = 0.0f;
    for (int32_t i = 0; i < top_k; ++i) {
      const int32_t j = inv[t * top_k + i];
      acc += send_w[j] * __bfloat162float(ret_x[static_cast<size_t>(j) * K + kk]);
    }
    dst[kk] = __float2bfloat16(acc);
  }
}

} // namespace

void launch_ep_pack(const void *x, const int32_t *topk_ids,
                    const float *topk_w, const int32_t *perm,
                    const int32_t *send_counts, void *send_x, float *send_w,
                    int32_t *send_ids, int32_t N, int32_t M, int32_t K,
                    int32_t top_k, int32_t e_loc, int32_t pad_sentinel,
                    cudaStream_t stream) {
  // One block per wire slot; the send slab is N*M rows at stride M per peer.
  const int32_t grid = N * M;
  ep_pack_kernel<<<grid, kRowThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(x), topk_ids, topk_w, perm,
      send_counts, reinterpret_cast<__nv_bfloat16 *>(send_x), send_w, send_ids,
      M, K, top_k, e_loc, pad_sentinel);
}

void launch_ep_compact(const void *stage_x, const float *stage_w,
                       const int32_t *stage_ids, const int32_t *recv_counts,
                       const int32_t *recv_offsets, void *packet_x,
                       float *packet_w, int32_t *packet_ids, int32_t N,
                       int32_t M, int32_t K, cudaStream_t stream) {
  const int32_t grid = N * M; // one block per staging wire slot
  ep_compact_kernel<<<grid, kRowThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(stage_x), stage_w, stage_ids,
      recv_counts, recv_offsets, reinterpret_cast<__nv_bfloat16 *>(packet_x),
      packet_w, packet_ids, M, K);
}

void launch_ep_tail_fill(void *packet_x, float *packet_w, int32_t *packet_ids,
                         const int32_t *recv_offsets, int32_t N, int32_t c_step,
                         int32_t K, int32_t sentinel, cudaStream_t stream) {
  // Grid = N*c_step: the step-M-scaled packet extent, NOT the max-sized slab
  // (this is the decode-step hot path — filling to the construction capacity
  // cost ~N*C*K*2 bytes of HBM writes per layer per step).
  ep_tail_fill_kernel<<<N * c_step, kRowThreads, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 *>(packet_x), packet_w, packet_ids,
      recv_offsets, N, K, sentinel);
}

void launch_ep_uncompact(const void *packet_out, const int32_t *recv_counts,
                         const int32_t *recv_offsets, void *stage_x, int32_t N,
                         int32_t M, int32_t K, cudaStream_t stream) {
  const int32_t grid = N * M; // one block per staging wire slot
  ep_uncompact_kernel<<<grid, kRowThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(packet_out), recv_counts,
      recv_offsets, reinterpret_cast<__nv_bfloat16 *>(stage_x), M, K);
}

void launch_ep_combine(const void *ret_x, const int32_t *inv,
                       const float *send_w, void *out, int32_t T, int32_t K,
                       int32_t top_k, cudaStream_t stream) {
  ep_combine_kernel<<<T, kRowThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16 *>(ret_x), inv, send_w,
      reinterpret_cast<__nv_bfloat16 *>(out), K, top_k);
}

} // namespace tnd

#endif // TND_ENABLE_EP

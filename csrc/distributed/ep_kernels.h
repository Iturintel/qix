#pragma once

// Dispatch payload pack + packet compaction + combine scatter kernels for EP
// Phase 0 — see the EP phase 0 dispatcher design
// (ActivationPacket Dat, dispatch/combine Trns) and csrc/distributed/
// ep_dispatcher.h (the wire/packed layout contract). Implementation in
// csrc/distributed/ep_kernels.cu (compiled into tnd_paged_cuda under
// TND_ENABLE_EP). Torch-free raw-pointer launchers, mirroring
// csrc/core/cuda_graph_buffers.h.
//
// LAYOUT CONTRACT (pinned by tests/test_ep_loopback.py + test_ep_route_plan.py):
// the WIRE layout (what NCCL moves, both directions) is N per-peer segments
// at the fixed stride M — host-known pointers, no device read. The PACKET
// layout (what the model's slots GEMM consumes) is source-major PACKED at
// recv_offsets (prefix sums): row recv_offsets[s] + c holds source s's c-th
// slot for this rank, in stable (ascending original-slot) order; the packet
// views are step-M-scaled at [N*c_step] rows (c_step = T*top_k of THIS call)
// and rows [recv_offsets[N], N*c_step) are the padding tail carrying
// local_id = C (the construction capacity) / w = 0 / x = 0 — any id >= E_loc
// is skipped by the sentinel-tolerant aligner (fused_moe_triton.py
// moe_align_block_size_padded, `idx < num_experts` guard), and C > any real
// local id.
//
// WEIGHT CONTRACT: the router weight travels on the wire in the packet wts
// array and is applied EXACTLY ONCE per slot — by the COMBINE kernel (the
// reverse weighted scatter-add: out[t] = sum_i w_i * packet_ret[inv[t*k+i]],
// w from the saved send-order wts slab). The slots grouped GEMM must
// therefore run with mul_routed_weight=False; if its GEMM2 epilogue
// multiplied by wts too, the router weight would be squared. The weighted
// combine also makes the dispatch -> identity -> combine T3 loopback exact
// (sum_i w_i = 1 on the test's one-hot / power-of-two weights).

#include <cstdint>

struct CUstream_st;
typedef struct CUstream_st *cudaStream_t;

namespace tnd {

// Build the dispatch payload in the send slab, wire layout: N segments at the
// fixed per-peer stride M (segment p = [p*M, (p+1)*M)). For each wire slot j:
//   real (intra < send_counts[dest]): s = perm[j];
//     send_x[j]  = x[s / top_k]            (token row, K bf16)
//     send_w[j]  = topk_w[s]               (fp32 router weight)
//     send_ids[j]= topk_ids[s] - dest*e_loc (LOCAL expert id of the dest rank)
//   padding (intra >= send_counts[dest]):
//     send_x[j] = 0; send_w[j] = 0; send_ids[j] = pad_sentinel (these rows are
//     dropped by the receiver's compaction — the value never reaches the
//     packed packet; kept sentinel-consistent for hygiene).
// One block per wire slot (grid = N*M), threads stride the K row.
void launch_ep_pack(const void *x,               // [T,K] bf16 device
                    const int32_t *topk_ids,     // [M] device
                    const float *topk_w,         // [M] device
                    const int32_t *perm,         // [N*C] device
                    const int32_t *send_counts,  // [N] device
                    void *send_x,                // [N*M,K] bf16 device
                    float *send_w,               // [N*M] device
                    int32_t *send_ids,           // [N*M] device
                    int32_t N, int32_t M, int32_t K, int32_t top_k,
                    int32_t e_loc, int32_t pad_sentinel, cudaStream_t stream);

// Compact the received staging slab (wire layout, fixed stride M per source)
// into the PACKED packet the slots GEMM consumes: for each staging slot
// j = src*M + c with c < recv_counts[src], copy the row/w/id to packed slot
// recv_offsets[src] + c. Staging padding rows are dropped. One block per
// staging slot (grid = N*M).
void launch_ep_compact(const void *stage_x,           // [N*M,K] bf16
                       const float *stage_w,          // [N*M]
                       const int32_t *stage_ids,      // [N*M]
                       const int32_t *recv_counts,    // [N]
                       const int32_t *recv_offsets,   // [N+1]
                       void *packet_x,                // [N*C,K] bf16
                       float *packet_w,               // [N*C]
                       int32_t *packet_ids,           // [N*C]
                       int32_t N, int32_t M, int32_t K, cudaStream_t stream);

// Sentinelize the packed packet tail: rows [recv_offsets[N], N*c_step) get
// x = 0, w = 0, local_id = sentinel (the construction capacity C — a constant
// > any real local id). c_step = T*top_k of THIS call (the step-M-scaled
// packet extent; the slabs themselves stay capacity-max-sized — no realloc).
// One block per packet row (grid = N*c_step); real rows early-exit. Runs
// AFTER the compaction on the same stream.
void launch_ep_tail_fill(void *packet_x,              // [N*c_step,K] bf16
                         float *packet_w,             // [N*c_step]
                         int32_t *packet_ids,         // [N*c_step]
                         const int32_t *recv_offsets, // [N+1]
                         int32_t N, int32_t c_step, int32_t K, int32_t sentinel,
                         cudaStream_t stream);

// Inverse of the compaction, for the combine return leg: scatter the packed
// GEMM-output packet back into the wire-layout staging slab so the return
// all-to-all can use the same fixed per-peer stride M (staging slot
// j = src*M + c, c < recv_counts[src], gets packed row recv_offsets[src]+c).
// Activations only — the return leg carries no weights/ids. One block per
// staging slot (grid = N*M).
void launch_ep_uncompact(const void *packet_out,      // [N*C,K] bf16
                         const int32_t *recv_counts,  // [N]
                         const int32_t *recv_offsets, // [N+1]
                         void *stage_x,               // [N*M,K] bf16
                         int32_t N, int32_t M, int32_t K, cudaStream_t stream);

// Combine: out[t,:] = sum_{i in [0,top_k)} send_w[j_i] * ret_x[j_i, :] with
// j_i = inv[t*top_k + i] — the REVERSE WEIGHTED SCATTER-ADD of the Phase-0
// op contract. ret_x is indexed by the SEND wire layout of this rank (the
// return all-to-all lands each peer's uncompacted segment at the same fixed
// stride), send_w[j] pairs with ret_x[j] in that order, fp32 accumulate in
// fixed ascending slot order. Every one of the T*top_k original slots is
// real, so inv covers them all and no padding mask is needed. One block per
// token, threads stride K.
void launch_ep_combine(const void *ret_x,      // [N*M,K] bf16 device
                       const int32_t *inv,     // [C] device
                       const float *send_w,    // [N*C] device (wire order)
                       void *out,              // [T,K] bf16 device
                       int32_t T, int32_t K, int32_t top_k,
                       cudaStream_t stream);

} // namespace tnd

#pragma once

// EpDispatcher — EP Phase 0 expert-parallel dispatch/combine engine, a
// torch::CustomClassHolder mirroring CUDAGraphBuffersTorch
// (csrc/torch_bindings.cpp:1206-1327). One instance per process, created at
// init by the runner (python/tnd/_ep_ops.py:make_ep_dispatcher) AFTER
// torch.cuda.set_device(local_rank); handle held in Python, lifetime in C++.
// Registered in csrc/distributed/ep_torch_bindings.cpp as
// torch.classes.tnd_ep.EpDispatcher + the torch.ops.tnd_ep.* free ops.
//
// Plan: the EP phase 0 dispatcher design. Dat: RoutePlan
// (flat int32 SoA) + ActivationPacket (capacity-fixed slabs). Trn:
// plan_dispatch / all_to_all / combine. Composition rules honored here:
//   * one code path: world == 1 runs the identical ops/kernels; the payload
//     collective degenerates to the self-segment local permute copy — no
//     runtime branch anywhere;
//   * no silent fallback: E % N != 0, bad rank/world, oversized requests all
//     abort loudly at init or at the op boundary;
//   * zero D2H sync in dispatch/combine/plan: counts cross ranks via a
//     fixed-size ncclAllGather of one [M, send_counts...] row per rank; every
//     NCCL element count is a host-known constant per call (capacity-fixed
//     carrier), so the ops are CUDA-graph capturable (NCCL >= 2.9.7; runtime
//     2.28.x).
//
// LOCKSTEP-M INVARIANT: every rank must call ep_dispatch with the same
// M = T*top_k per step (equal DP splits, fixed-length decode — the runner/rig
// enforces it). The counts all-gather carries each rank's M and the
// plan_finalize kernel traps (__trap, all build modes) on any mismatch, so a
// convoy break aborts loudly instead of hanging inside the payload a2a.
//
// LAYOUT CONTRACT (pinned by tests/test_ep_loopback.py / test_ep_route_plan.py):
//   WIRE layout (what NCCL moves, both directions): N per-peer segments at
//   the fixed stride M = T*top_k of THIS call — send segment for dest p at
//   [p*M, (p+1)*M), recv segment from source p likewise; pointers host-known,
//   counts compile-time-per-call, no device read. perm/inv index this layout,
//   built by a STABLE counting sort (ascending original order inside every
//   segment — deterministic: identical inputs give bitwise-identical packets,
//   and world == 1 yields the identity slot expansion).
//   PACKET layout (what the slots GEMM consumes): the received staging is
//   compacted on-device into source-major packed order at recv_offsets —
//   row recv_offsets[s] + c = source s's c-th slot for this rank — and the
//   returned packet views are step-M-scaled at [N*c_step] rows with
//   c_step = T*top_k = M of THIS call (the slabs stay max-sized at N*C; no
//   realloc — only the view extent and the tail fill scale with the step).
//   The tail [recv_offsets[N], N*c_step) is sentinelized to local_id = C
//   (capacity), w = 0, x = 0. Any id >= E_loc is skipped by the
//   sentinel-tolerant aligner
//   (fused_moe_triton.py moe_align_block_size_padded, `idx < num_experts`
//   guard), and C > any real local id, so the real slot count never crosses
//   to the host. The RoutePlan send_offsets/recv_offsets describe the
//   canonical PACKED layout (the test oracle checks them; the receive side
//   uses them directly).
//
// WEIGHT CONTRACT: the router weight travels in the packet wts array and is
// applied EXACTLY ONCE per slot — by ep_combine's reverse weighted
// scatter-add (plan combine Trn: out[t] = sum_i w_i * packet_ret[inv[t*k+i]],
// w read from the send-order wts slab written by the dispatch pack; fp32
// accumulate, ascending slot order, original token order). The slots grouped
// GEMM (fused_experts_slots) must therefore run with mul_routed_weight=False
// — if its GEMM2 epilogue also multiplied by wts, the router weight would be
// squared. (This also makes the dispatch -> identity -> combine T3 loopback
// exact on the test's one-hot / power-of-two weights.)
//
// Combine pairing (why ret_x[j] matches send slot j): the slots GEMM is
// row-preserving on the PACKED packet; ep_combine first uncompacts the packed
// packet back into the wire layout (packed row recv_offsets[s]+c -> staging
// slot s*M + c), then the return a2a routes segment q of every rank's
// staging back to rank q at the same fixed stride — so this rank's return
// slab is indexed exactly like its send slab: ret_x[j] = expert output of
// original slot perm[j]; combine gathers via inv (s -> j).

#include <cstdint>
#include <vector>

#include <torch/custom_class.h>
#include <torch/torch.h>

// Forward-declare the NCCL communicator handle (the csrc/core/
// cuda_graph_buffers.h forward-declare idiom; <nccl.h> itself is included
// only by ep_nccl.h consumers).
struct ncclComm;
typedef struct ncclComm *ncclComm_t;

// Forward-declare cudaStream_t the same way (not used in this interface, but
// keeps the header free of CUDA headers).
struct CUstream_st;
typedef struct CUstream_st *cudaStream_t;

namespace tnd {

class EpDispatcherTorch : public torch::CustomClassHolder {
public:
  EpDispatcherTorch(int64_t world_size, int64_t rank, int64_t n_experts,
                    int64_t top_k, int64_t hidden, int64_t max_tokens);
  ~EpDispatcherTorch() override;

  EpDispatcherTorch(const EpDispatcherTorch &) = delete;
  EpDispatcherTorch &operator=(const EpDispatcherTorch &) = delete;

  // plan_dispatch + perm-scatter pack + dispatch_a2a + packet compaction for
  // one sparse layer.
  //   hidden[T,K] bf16, topk_ids int32 [T,k], topk_w fp32 [T,k] (all CUDA,
  //   contiguous) -> (recv_x [N*c_step,K] bf16, recv_w fp32 [N*c_step],
  //   recv_local_ids int32 [N*c_step]) — the step-M-scaled PACKED packet this
  //   rank feeds to the slots GEMM (c_step = T*top_k of THIS call <= the
  //   construction capacity C = max_tokens*top_k; real rows
  //   [0, recv_offsets[N]), padding tail [recv_offsets[N], N*c_step) with
  //   local_id = C).
  // The returned tensors are non-owning views of the dispatcher's persistent
  // slabs (the CUDAGraphBuffersTorch::view_device_int32 idiom) — same storage
  // on every call, valid until the next dispatch on this dispatcher.
  std::vector<torch::Tensor> ep_dispatch(torch::Tensor hidden,
                                         torch::Tensor topk_ids,
                                         torch::Tensor topk_w);

  // combine_a2a + reverse weighted scatter-add: packet_out [N*c_step,K] bf16
  // (the slots GEMM output on the PACKED packet of the matching ep_dispatch,
  // UNweighted — the weight is applied here) -> out [T,K] bf16 in original
  // token order. Must follow an ep_dispatch on this dispatcher (T/M/c_step
  // are recovered from it; packet_out rows must equal N*c_step).
  torch::Tensor ep_combine(torch::Tensor packet_out);

  // Test hook: run plan_dispatch only (histogram + counts_a2a + prefix sums +
  // stable perm) and expose the RoutePlan SoA as non-owning views:
  //   [send_counts[N], send_offsets[N+1], recv_counts[N], recv_offsets[N+1],
  //    perm[N*M], wts[N*M]]
  // perm[j] indexes the WIRE layout: valid only where (j % M) <
  // send_counts[j / M] (elsewhere it is stale capacity). wts is the
  // send-order weight slab written by the most recent ep_dispatch pack
  // (zeros before the first dispatch — plan itself needs no weights).
  std::vector<torch::Tensor> ep_plan_only(torch::Tensor topk_ids);

  // Generic fixed-capacity byte all-to-all over this dispatcher's EP
  // communicator (not MoE-specific): send and recv are CUDA uint8, contiguous,
  // equal size, split into `world` equal segments. Segment p of `send` goes to
  // rank p; the segment rank p sent here lands at segment p of `recv`. Any row
  // format rides as bytes — FP8 values + scales, packed FP4 + scales,
  // fp16/bf16, int64 ids — so one op serves every row-sharded table
  // (python/tnd/models/row_exchange.py). Allocation-free and stream-ordered on
  // the current stream, so it is CUDA-graph capturable like ep_dispatch; the
  // caller keeps the segment size identical on every rank (lockstep).
  void all_to_all_bytes(torch::Tensor send, torch::Tensor recv);

  int64_t world_size() const { return world_; }
  int64_t rank() const { return rank_; }
  int64_t n_experts() const { return n_experts_; }
  int64_t n_local_experts() const { return n_local_; }
  int64_t top_k() const { return top_k_; }
  int64_t hidden() const { return hidden_; }
  int64_t max_tokens() const { return max_tokens_; }
  int64_t capacity() const { return capacity_; }

private:
  // histogram -> build gather row -> counts all-gather -> finalize -> stable
  // perm, all stream-ordered on the current stream.
  void run_plan_(const int32_t *topk_ids, int32_t M, cudaStream_t stream);

  torch::Tensor view_device_i32(int32_t *ptr, std::vector<int64_t> shape) const;
  torch::Tensor view_device_f32(float *ptr, std::vector<int64_t> shape) const;
  torch::Tensor view_device_bf16(void *ptr, std::vector<int64_t> shape) const;

  void free_all_() noexcept;

  int32_t world_ = 0;   // N
  int32_t rank_ = 0;    // r
  int32_t n_experts_ = 0;   // E
  int32_t n_local_ = 0;     // E_loc = E / N
  int32_t top_k_ = 0;       // k
  int32_t hidden_ = 0;      // K
  int32_t max_tokens_ = 0;
  int32_t capacity_ = 0;    // C = max_tokens * top_k (also the padding sentinel)
  int device_index_ = -1;
  ncclComm_t comm_ = nullptr;

  // ExpertToRank + RoutePlan SoA (all int32, device-resident, one allocation
  // per dispatcher reused across every layer/step).
  int32_t *d_e2r_ = nullptr;          // [E]   rank(e) = e // E_loc
  int32_t *d_send_counts_ = nullptr;  // [N]
  int32_t *d_send_offsets_ = nullptr; // [N+1]
  int32_t *d_recv_counts_ = nullptr;  // [N]
  int32_t *d_recv_offsets_ = nullptr; // [N+1]
  int32_t *d_gather_row_ = nullptr;   // [N+1]     [M, send_counts...] to gather
  int32_t *d_counts_all_ = nullptr;   // [N*(N+1)] counts_a2a staging
  int32_t *d_cursors_ = nullptr;      // [N]   wire-base cursors for perm
  int32_t *d_perm_ = nullptr;         // [N*C] wire slot -> original slot
  int32_t *d_inv_ = nullptr;          // [C]   original slot -> wire slot

  // ActivationPacket buffers, capacity N*C rows each:
  //   send_*   — wire-layout send slab (fixed stride M per dest) + meta;
  //   recv_*   — wire-layout staging: recv target of the dispatch a2a, then
  //              reuse as the uncompact target on the combine return leg;
  //   packet_* — the PACKED packet handed to the model (compacted recv) +
  //              meta; the returned views alias these persistent slabs;
  //   ret_x_   — combine return slab (send wire layout of this rank).
  // The return direction carries activations only — weights ride the dispatch
  // packet and are applied by ep_combine from the send-order wts slab.
  void *d_send_x_ = nullptr;      // [N*C, K] bf16
  float *d_send_w_ = nullptr;     // [N*C]
  int32_t *d_send_ids_ = nullptr; // [N*C]
  void *d_recv_x_ = nullptr;      // [N*C, K] bf16 (staging)
  float *d_recv_w_ = nullptr;     // [N*C]        (staging)
  int32_t *d_recv_ids_ = nullptr; // [N*C]        (staging)
  void *d_packet_x_ = nullptr;    // [N*C, K] bf16 (packed, returned)
  float *d_packet_w_ = nullptr;   // [N*C]        (packed, returned)
  int32_t *d_packet_ids_ = nullptr; // [N*C]      (packed, returned)
  void *d_ret_x_ = nullptr;       // [N*C, K] bf16 (combine return slab)

  // Shape state recovered by ep_combine from the matching ep_dispatch
  // (host-known; baked into captured graphs per bucket).
  int64_t saved_T_ = -1;
  int64_t saved_M_ = -1;
};

} // namespace tnd

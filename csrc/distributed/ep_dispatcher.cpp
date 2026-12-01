// EpDispatcher — see csrc/distributed/ep_dispatcher.h for the full contract
// (wire layout, padding sentinel, weight ownership, EP=1 degenerate path).
// Compiled into tnd_paged_cuda under TND_ENABLE_EP; never in TND_TORCHFREE
// builds.

#include "csrc/distributed/ep_dispatcher.h"

#ifdef TND_ENABLE_EP

#include <atomic>
#include <cstdio>
#include <limits>
#include <vector>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "csrc/distributed/ep_kernels.h"
#include "csrc/distributed/ep_nccl.h"
#include "csrc/distributed/route_plan.h"

namespace tnd {

namespace {

// Shared-core engagement telemetry, the torch_bindings.cpp:52 idiom: relaxed
// atomic, first invocation emits a greppable line to the server log. (The
// engagement_counts() tensor itself lives in torch_bindings.cpp and is outside
// this change set; the stderr line is the rig's proof that the C++ EP path
// engaged.)
std::atomic<uint64_t> g_engage_ep_dispatch{0};
std::atomic<uint64_t> g_engage_ep_combine{0};

inline void engage_mark_ep(std::atomic<uint64_t> &counter, const char *op) {
  if (counter.fetch_add(1, std::memory_order_relaxed) == 0) {
    std::fprintf(
        stderr,
        "[TND-ENGAGE][core] %s LIVE - first invocation; the shared TND "
        "C++ core is executing this engine's decode path.\n",
        op);
    std::fflush(stderr);
  }
}

void cuda_check(cudaError_t err, const char *what) {
  TORCH_CHECK(err == cudaSuccess, "EpDispatcher: ", what, ": ",
              cudaGetErrorString(err));
}

} // namespace

EpDispatcherTorch::EpDispatcherTorch(int64_t world_size, int64_t rank,
                                     int64_t n_experts, int64_t top_k,
                                     int64_t hidden, int64_t max_tokens) {
  // Deduce, don't store — everything derives from (E, N, k, K, max_tokens),
  // and every misconfiguration aborts loudly at init (no silent fallback).
  TORCH_CHECK(world_size >= 1,
              "EpDispatcher: world_size must be >= 1, got ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size,
              "EpDispatcher: rank ", rank, " out of range for world_size ",
              world_size);
  TORCH_CHECK(n_experts > 0, "EpDispatcher: n_experts must be > 0, got ",
              n_experts);
  TORCH_CHECK(n_experts % world_size == 0,
              "EpDispatcher: n_experts (", n_experts,
              ") must be divisible by world_size (", world_size,
              "); E % N != 0 — a partial expert shard never runs");
  TORCH_CHECK(top_k >= 1 && top_k <= n_experts,
              "EpDispatcher: top_k must be in [1, n_experts=", n_experts,
              "], got ", top_k);
  TORCH_CHECK(hidden > 0, "EpDispatcher: hidden must be > 0, got ", hidden);
  TORCH_CHECK(max_tokens > 0, "EpDispatcher: max_tokens must be > 0, got ",
              max_tokens);

  world_ = static_cast<int32_t>(world_size);
  rank_ = static_cast<int32_t>(rank);
  n_experts_ = static_cast<int32_t>(n_experts);
  n_local_ = static_cast<int32_t>(n_experts / world_size);
  top_k_ = static_cast<int32_t>(top_k);
  hidden_ = static_cast<int32_t>(hidden);
  max_tokens_ = static_cast<int32_t>(max_tokens);

  const int64_t capacity = max_tokens * top_k;
  TORCH_CHECK(capacity <= std::numeric_limits<int32_t>::max(),
              "EpDispatcher: capacity max_tokens*top_k overflows int32");
  capacity_ = static_cast<int32_t>(capacity);
  // Wire slot indices are int32 in the kernels; N*C bounds every packet.
  TORCH_CHECK(world_size * capacity <= std::numeric_limits<int32_t>::max(),
              "EpDispatcher: world_size*max_tokens*top_k overflows int32");

  try {
    // The runner must have set the rank-local device current (NCCL and every
    // allocation below bind to it).
    cuda_check(cudaGetDevice(&device_index_), "cudaGetDevice (set the "
               "rank-local device via torch.cuda.set_device before creating "
               "the dispatcher)");

    const size_t n = static_cast<size_t>(world_);
    const size_t c = static_cast<size_t>(capacity_);
    const size_t k = static_cast<size_t>(hidden_);
    const size_t slab_rows = n * c; // N*C rows per ActivationPacket slab
    const size_t slab_x_bytes = slab_rows * k * 2; // bf16
    const size_t slab_w_bytes = slab_rows * sizeof(float);
    const size_t slab_ids_bytes = slab_rows * sizeof(int32_t);

    cuda_check(cudaMalloc(&d_e2r_, n_experts_ * sizeof(int32_t)),
               "cudaMalloc expert_to_rank");
    cuda_check(cudaMalloc(&d_send_counts_, n * sizeof(int32_t)),
               "cudaMalloc send_counts");
    cuda_check(cudaMalloc(&d_send_offsets_, (n + 1) * sizeof(int32_t)),
               "cudaMalloc send_offsets");
    cuda_check(cudaMalloc(&d_recv_counts_, n * sizeof(int32_t)),
               "cudaMalloc recv_counts");
    cuda_check(cudaMalloc(&d_recv_offsets_, (n + 1) * sizeof(int32_t)),
               "cudaMalloc recv_offsets");
    cuda_check(cudaMalloc(&d_gather_row_, (n + 1) * sizeof(int32_t)),
               "cudaMalloc gather_row");
    cuda_check(cudaMalloc(&d_counts_all_, n * (n + 1) * sizeof(int32_t)),
               "cudaMalloc counts_all");
    cuda_check(cudaMalloc(&d_cursors_, n * sizeof(int32_t)),
               "cudaMalloc cursors");
    cuda_check(cudaMalloc(&d_perm_, n * c * sizeof(int32_t)),
               "cudaMalloc perm");
    cuda_check(cudaMalloc(&d_inv_, c * sizeof(int32_t)), "cudaMalloc inv");
    cuda_check(cudaMalloc(&d_send_x_, slab_x_bytes), "cudaMalloc send_x");
    cuda_check(cudaMalloc(&d_send_w_, slab_w_bytes), "cudaMalloc send_w");
    cuda_check(cudaMalloc(&d_send_ids_, slab_ids_bytes), "cudaMalloc send_ids");
    cuda_check(cudaMalloc(&d_recv_x_, slab_x_bytes), "cudaMalloc recv_x");
    cuda_check(cudaMalloc(&d_recv_w_, slab_w_bytes), "cudaMalloc recv_w");
    cuda_check(cudaMalloc(&d_recv_ids_, slab_ids_bytes), "cudaMalloc recv_ids");
    cuda_check(cudaMalloc(&d_packet_x_, slab_x_bytes), "cudaMalloc packet_x");
    cuda_check(cudaMalloc(&d_packet_w_, slab_w_bytes), "cudaMalloc packet_w");
    cuda_check(cudaMalloc(&d_packet_ids_, slab_ids_bytes),
               "cudaMalloc packet_ids");
    cuda_check(cudaMalloc(&d_ret_x_, slab_x_bytes), "cudaMalloc ret_x");

    // ExpertToRank: rank(e) = e // E_loc (deduced; one flat int32[E] table so
    // the kernels read placement instead of re-deriving it).
    std::vector<int32_t> host_e2r(static_cast<size_t>(n_experts_));
    for (int32_t e = 0; e < n_experts_; ++e) {
      host_e2r[static_cast<size_t>(e)] = e / n_local_;
    }
    cuda_check(cudaMemcpy(d_e2r_, host_e2r.data(),
                          host_e2r.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice),
               "H2D expert_to_rank (init edge)");

    // Zero everything (the CUDAGraphBuffers idiom): plan arrays read clean
    // before the first plan, and padding/stale packet rows decode as
    // zero-weight, zero-activation no-ops.
    cuda_check(cudaMemset(d_send_counts_, 0, n * sizeof(int32_t)),
               "memset send_counts");
    cuda_check(cudaMemset(d_send_offsets_, 0, (n + 1) * sizeof(int32_t)),
               "memset send_offsets");
    cuda_check(cudaMemset(d_recv_counts_, 0, n * sizeof(int32_t)),
               "memset recv_counts");
    cuda_check(cudaMemset(d_recv_offsets_, 0, (n + 1) * sizeof(int32_t)),
               "memset recv_offsets");
    cuda_check(cudaMemset(d_gather_row_, 0, (n + 1) * sizeof(int32_t)),
               "memset gather_row");
    cuda_check(cudaMemset(d_counts_all_, 0, n * (n + 1) * sizeof(int32_t)),
               "memset counts_all");
    cuda_check(cudaMemset(d_cursors_, 0, n * sizeof(int32_t)),
               "memset cursors");
    cuda_check(cudaMemset(d_perm_, 0, n * c * sizeof(int32_t)), "memset perm");
    cuda_check(cudaMemset(d_inv_, 0, c * sizeof(int32_t)), "memset inv");
    cuda_check(cudaMemset(d_send_x_, 0, slab_x_bytes), "memset send_x");
    cuda_check(cudaMemset(d_send_w_, 0, slab_w_bytes), "memset send_w");
    cuda_check(cudaMemset(d_send_ids_, 0, slab_ids_bytes), "memset send_ids");
    cuda_check(cudaMemset(d_recv_x_, 0, slab_x_bytes), "memset recv_x");
    cuda_check(cudaMemset(d_recv_w_, 0, slab_w_bytes), "memset recv_w");
    cuda_check(cudaMemset(d_recv_ids_, 0, slab_ids_bytes), "memset recv_ids");
    cuda_check(cudaMemset(d_packet_x_, 0, slab_x_bytes), "memset packet_x");
    cuda_check(cudaMemset(d_packet_w_, 0, slab_w_bytes), "memset packet_w");
    cuda_check(cudaMemset(d_packet_ids_, 0, slab_ids_bytes),
               "memset packet_ids");
    cuda_check(cudaMemset(d_ret_x_, 0, slab_x_bytes), "memset ret_x");

    // NCCL bootstrap (oob_bootstrap Trm) — aborts loudly on any error.
    comm_ = tnd_ep_nccl_init(world_, rank_);
  } catch (...) {
    free_all_();
    if (comm_ != nullptr) {
      tnd_ep_nccl_destroy(comm_);
      comm_ = nullptr;
    }
    throw;
  }

  std::fprintf(stderr,
               "[TND-ENGAGE][core] tnd_ep.EpDispatcher INIT rank %d/%d: E=%d "
               "E_loc=%d top_k=%d hidden=%d max_tokens=%d capacity C=%d "
               "(N*C rows/slab) device=%d\n",
               rank_, world_, n_experts_, n_local_, top_k_, hidden_,
               max_tokens_, capacity_, device_index_);
  std::fflush(stderr);
}

EpDispatcherTorch::~EpDispatcherTorch() {
  if (comm_ != nullptr) {
    tnd_ep_nccl_destroy(comm_);
    comm_ = nullptr;
  }
  free_all_();
}

void EpDispatcherTorch::free_all_() noexcept {
  if (d_e2r_) cudaFree(d_e2r_);
  if (d_send_counts_) cudaFree(d_send_counts_);
  if (d_send_offsets_) cudaFree(d_send_offsets_);
  if (d_recv_counts_) cudaFree(d_recv_counts_);
  if (d_recv_offsets_) cudaFree(d_recv_offsets_);
  if (d_gather_row_) cudaFree(d_gather_row_);
  if (d_counts_all_) cudaFree(d_counts_all_);
  if (d_cursors_) cudaFree(d_cursors_);
  if (d_perm_) cudaFree(d_perm_);
  if (d_inv_) cudaFree(d_inv_);
  if (d_send_x_) cudaFree(d_send_x_);
  if (d_send_w_) cudaFree(d_send_w_);
  if (d_send_ids_) cudaFree(d_send_ids_);
  if (d_recv_x_) cudaFree(d_recv_x_);
  if (d_recv_w_) cudaFree(d_recv_w_);
  if (d_recv_ids_) cudaFree(d_recv_ids_);
  if (d_packet_x_) cudaFree(d_packet_x_);
  if (d_packet_w_) cudaFree(d_packet_w_);
  if (d_packet_ids_) cudaFree(d_packet_ids_);
  if (d_ret_x_) cudaFree(d_ret_x_);
  d_e2r_ = nullptr;
  d_send_counts_ = d_send_offsets_ = d_recv_counts_ = d_recv_offsets_ = nullptr;
  d_gather_row_ = nullptr;
  d_counts_all_ = d_cursors_ = d_perm_ = d_inv_ = nullptr;
  d_send_x_ = d_recv_x_ = d_packet_x_ = d_ret_x_ = nullptr;
  d_send_w_ = d_recv_w_ = d_packet_w_ = nullptr;
  d_send_ids_ = d_recv_ids_ = d_packet_ids_ = nullptr;
}

void EpDispatcherTorch::run_plan_(const int32_t *topk_ids, int32_t M,
                                  cudaStream_t stream) {
  launch_ep_plan_histogram(topk_ids, d_e2r_, d_send_counts_, M, world_,
                           stream);
  launch_ep_build_gather_row(d_send_counts_, d_gather_row_, world_, M, stream);
  // counts_a2a: one fixed [M, send_counts...] row (N+1 int32) per rank — the
  // only variable-CONTENT exchange and it is size-FIXED. Stream-ordered after
  // the histogram — no host sync.
  tnd_ep_counts_gather(comm_, d_gather_row_, d_counts_all_, world_ + 1,
                       stream);
  launch_ep_plan_finalize(d_send_counts_, d_counts_all_, d_send_offsets_,
                          d_recv_counts_, d_recv_offsets_, d_cursors_, world_,
                          rank_, M, stream);
  launch_ep_plan_perm(topk_ids, d_e2r_, d_cursors_, d_perm_, d_inv_, M, world_,
                      stream);
}

void EpDispatcherTorch::all_to_all_bytes(torch::Tensor send,
                                         torch::Tensor recv) {
  TORCH_CHECK(send.is_cuda() && recv.is_cuda(),
              "all_to_all_bytes: send and recv must be CUDA tensors");
  TORCH_CHECK(send.scalar_type() == torch::kUInt8 &&
                  recv.scalar_type() == torch::kUInt8,
              "all_to_all_bytes: send and recv must be uint8 (view any row "
              "format as bytes first)");
  TORCH_CHECK(send.is_contiguous() && recv.is_contiguous(),
              "all_to_all_bytes: send and recv must be contiguous");
  TORCH_CHECK(send.numel() == recv.numel(),
              "all_to_all_bytes: send has ", send.numel(), " bytes, recv ",
              recv.numel());
  TORCH_CHECK(send.numel() % world_ == 0, "all_to_all_bytes: ", send.numel(),
              " bytes do not split into ", world_, " equal segments");
  TORCH_CHECK(send.data_ptr() != recv.data_ptr(),
              "all_to_all_bytes: send and recv must not alias");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(send));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const TndEpA2AItem item{send.data_ptr(), recv.data_ptr(),
                          static_cast<size_t>(send.numel() / world_),
                          ncclUint8};
  tnd_ep_all_to_all(comm_, world_, rank_, &item, /*n_items=*/1, stream);
}

std::vector<torch::Tensor>
EpDispatcherTorch::ep_dispatch(torch::Tensor hidden, torch::Tensor topk_ids,
                               torch::Tensor topk_w) {
  TORCH_CHECK(hidden.is_cuda(), "hidden must be CUDA");
  TORCH_CHECK(hidden.scalar_type() == torch::kBFloat16,
              "hidden must be bf16");
  TORCH_CHECK(hidden.is_contiguous(), "hidden must be contiguous");
  TORCH_CHECK(hidden.dim() == 2, "hidden must be [T, K]");
  TORCH_CHECK(hidden.size(1) == hidden_, "hidden K mismatch: got ",
              hidden.size(1), ", dispatcher hidden=", hidden_);
  TORCH_CHECK(hidden.get_device() == device_index_,
              "hidden is on cuda:", hidden.get_device(),
              " but the dispatcher owns cuda:", device_index_);
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == torch::kInt32 &&
                  topk_ids.is_contiguous(),
              "topk_ids must be contiguous CUDA int32");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == hidden.size(0) &&
                  topk_ids.size(1) == top_k_,
              "topk_ids must be [T, top_k] matching hidden");
  TORCH_CHECK(topk_w.is_cuda() && topk_w.scalar_type() == torch::kFloat32 &&
                  topk_w.is_contiguous(),
              "topk_w must be contiguous CUDA fp32");
  TORCH_CHECK(topk_w.dim() == 2 && topk_w.size(0) == hidden.size(0) &&
                  topk_w.size(1) == top_k_,
              "topk_w must be [T, top_k] matching hidden");
  const int64_t T = hidden.size(0);
  TORCH_CHECK(T >= 1 && T <= max_tokens_,
              "ep_dispatch: T=", T, " exceeds dispatcher capacity max_tokens=",
              max_tokens_);

  engage_mark_ep(g_engage_ep_dispatch, "tnd_ep.ep_dispatch");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(hidden));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int32_t M = static_cast<int32_t>(T) * top_k_;
  // c_step = M of THIS call: the step-M-scaled packet extent (wire stride,
  // view rows, tail fill). Never exceeds the construction capacity C (T is
  // checked against max_tokens above; make the slab bound loud and explicit).
  TORCH_CHECK(M <= capacity_,
              "ep_dispatch: c_step=", M, " (T=", T, " * top_k=", top_k_,
              ") exceeds the dispatcher slab capacity C=", capacity_);
  const int32_t *ids = topk_ids.data_ptr<int32_t>();
  const float *wts = topk_w.data_ptr<float>();

  run_plan_(ids, M, stream);

  // Perm-scatter pack (dispatch payload build, padding rows sentinelized).
  launch_ep_pack(hidden.data_ptr(), ids, wts, d_perm_, d_send_counts_,
                 d_send_x_, d_send_w_, d_send_ids_, world_, M, hidden_, top_k_,
                 n_local_, /*pad_sentinel=*/capacity_, stream);

  // dispatch_a2a: one group, c_step (= M) slots per peer for x/w/ids — a
  // host-known constant per call (baked per bucket under graph capture),
  // stream-ordered, graph-capturable. world == 1: self-segment local permute
  // copy, same code path.
  const TndEpA2AItem items[3] = {
      {d_send_x_, d_recv_x_, static_cast<size_t>(M) * hidden_, ncclBfloat16},
      {d_send_w_, d_recv_w_, static_cast<size_t>(M), ncclFloat32},
      {d_send_ids_, d_recv_ids_, static_cast<size_t>(M), ncclInt32},
  };
  tnd_ep_all_to_all(comm_, world_, rank_, items, 3, stream);

  // Wire staging -> PACKED packet (source-major at recv_offsets, stable
  // order) + sentinel tail — on-device, no host sync, same stream. The tail
  // fill extent is the step-M-scaled packet (N*M rows), NOT the max-sized
  // slab: filling to N*C cost ~N*C*K*2 bytes of HBM writes per layer per
  // step (~512x oversize at a decode bucket of 16 with C=49152). The
  // sentinel stays the construction capacity C (a constant > any local id).
  launch_ep_compact(d_recv_x_, d_recv_w_, d_recv_ids_, d_recv_counts_,
                    d_recv_offsets_, d_packet_x_, d_packet_w_, d_packet_ids_,
                    world_, M, hidden_, stream);
  launch_ep_tail_fill(d_packet_x_, d_packet_w_, d_packet_ids_, d_recv_offsets_,
                      world_, M, hidden_, /*sentinel=*/capacity_,
                      stream);

  saved_T_ = T;
  saved_M_ = M;

  // Step-M-scaled packet views: [N*c_step] rows of the max-sized slabs.
  const int64_t rows = static_cast<int64_t>(world_) * M;
  return {view_device_bf16(d_packet_x_, {rows, hidden_}),
          view_device_f32(d_packet_w_, {rows}),
          view_device_i32(d_packet_ids_, {rows})};
}

torch::Tensor EpDispatcherTorch::ep_combine(torch::Tensor packet_out) {
  TORCH_CHECK(saved_T_ > 0,
              "ep_combine called before any ep_dispatch on this dispatcher");
  TORCH_CHECK(packet_out.is_cuda(), "packet_out must be CUDA");
  TORCH_CHECK(packet_out.scalar_type() == torch::kBFloat16,
              "packet_out must be bf16");
  TORCH_CHECK(packet_out.is_contiguous(), "packet_out must be contiguous");
  TORCH_CHECK(packet_out.dim() == 2 && packet_out.size(1) == hidden_,
              "packet_out must be [N*c_step, K]");
  TORCH_CHECK(packet_out.get_device() == device_index_,
              "packet_out is on cuda:", packet_out.get_device(),
              " but the dispatcher owns cuda:", device_index_);
  // c_step of the matching dispatch is saved_M_; the packet must carry
  // exactly N*c_step rows (the step-M-scaled view contract).
  TORCH_CHECK(packet_out.size(0) == static_cast<int64_t>(world_) * saved_M_,
              "packet_out rows ", packet_out.size(0),
              " != world*c_step of the matching ep_dispatch (",
              static_cast<int64_t>(world_) * saved_M_, ")");

  engage_mark_ep(g_engage_ep_combine, "tnd_ep.ep_combine");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(packet_out));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // PACKED packet -> wire-layout staging (inverse of the dispatch compaction),
  // so the return leg moves the same fixed per-peer stride. The recv staging
  // is dead once the packed packet exists, so it is reused here.
  launch_ep_uncompact(packet_out.data_ptr(), d_recv_counts_, d_recv_offsets_,
                      d_recv_x_, world_, static_cast<int32_t>(saved_M_),
                      hidden_, stream);

  // combine_a2a: reverse plan, same fixed per-peer stride — segment q of every
  // rank's staging returns to rank q. world == 1: local copy, same path.
  const TndEpA2AItem item = {d_recv_x_, d_ret_x_,
                             static_cast<size_t>(saved_M_) * hidden_,
                             ncclBfloat16};
  tnd_ep_all_to_all(comm_, world_, rank_, &item, 1, stream);

  // Reverse weighted scatter-add in original token order (the weight contract
  // in ep_dispatcher.h — weights applied HERE, exactly once). Fresh output
  // tensor; every row is fully overwritten by the kernel.
  auto out = torch::empty({saved_T_, static_cast<int64_t>(hidden_)},
                          packet_out.options());
  launch_ep_combine(d_ret_x_, d_inv_, d_send_w_, out.data_ptr(),
                    static_cast<int32_t>(saved_T_), hidden_, top_k_, stream);
  return out;
}

std::vector<torch::Tensor>
EpDispatcherTorch::ep_plan_only(torch::Tensor topk_ids) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == torch::kInt32 &&
                  topk_ids.is_contiguous(),
              "topk_ids must be contiguous CUDA int32");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(1) == top_k_,
              "topk_ids must be [T, top_k]");
  TORCH_CHECK(topk_ids.get_device() == device_index_,
              "topk_ids is on cuda:", topk_ids.get_device(),
              " but the dispatcher owns cuda:", device_index_);
  const int64_t T = topk_ids.size(0);
  TORCH_CHECK(T >= 1 && T <= max_tokens_,
              "ep_plan_only: T=", T,
              " exceeds dispatcher capacity max_tokens=", max_tokens_);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(topk_ids));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int32_t M = static_cast<int32_t>(T) * top_k_;
  run_plan_(topk_ids.data_ptr<int32_t>(), M, stream);

  const int64_t rows = static_cast<int64_t>(world_) * M;
  const int64_t n = world_;
  return {view_device_i32(d_send_counts_, {n}),
          view_device_i32(d_send_offsets_, {n + 1}),
          view_device_i32(d_recv_counts_, {n}),
          view_device_i32(d_recv_offsets_, {n + 1}),
          view_device_i32(d_perm_, {rows}),
          view_device_f32(d_send_w_, {rows})};
}

torch::Tensor EpDispatcherTorch::view_device_i32(int32_t *ptr,
                                                 std::vector<int64_t> shape) const {
  // from_blob does NOT take ownership; memory stays owned by the dispatcher
  // (the CUDAGraphBuffersTorch::view_device_int32 idiom).
  auto options =
      torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA,
                                                         device_index_);
  return torch::from_blob(
      ptr, std::move(shape), [](void *) { /* no-op deleter */ }, options);
}

torch::Tensor EpDispatcherTorch::view_device_f32(float *ptr,
                                                 std::vector<int64_t> shape) const {
  auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA,
                                                           device_index_);
  return torch::from_blob(
      ptr, std::move(shape), [](void *) { /* no-op deleter */ }, options);
}

torch::Tensor EpDispatcherTorch::view_device_bf16(void *ptr,
                                                  std::vector<int64_t> shape) const {
  auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA,
                                                            device_index_);
  return torch::from_blob(
      ptr, std::move(shape), [](void *) { /* no-op deleter */ }, options);
}

} // namespace tnd

#endif // TND_ENABLE_EP

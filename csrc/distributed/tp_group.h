#pragma once

// TpGroup — TP Phase 0 collective carrier, a torch::CustomClassHolder mirroring
// EpDispatcherTorch (csrc/distributed/ep_dispatcher.h:91). One instance per
// process, created at init by the runner (python/tnd/_tp_ops.py:make_tp_group)
// AFTER torch.cuda.set_device(local_rank) and after the model load, BEFORE any
// CUDA-graph capture; handle held in Python, lifetime in C++. Registered in
// csrc/distributed/tp_torch_bindings.cpp as torch.classes.tnd_tp.TpGroup + the
// torch.ops.tnd_tp.* free ops.
//
// Plan: the TP phase 0 dense design. Dat: PartialSum
// ([B, hidden] pre-reduction) + VocabShard logits ([B_s, V/N]). Trn:
// all_reduce_sum (embed, o_proj, down_proj glue points) / all_gather (lm_head).
// Composition rules honored here:
//   * one code path (rule 2): world == 1 constructs WITHOUT touching NCCL and
//     both collectives return their input — the SAME call sites run at TP=1,
//     there is no world-size branch anywhere above this class;
//   * no silent fallback (rule 5): comm-init failure, a non-CUDA/non-contiguous
//     payload, an unsupported dtype, or a width the group was not built for
//     aborts loudly at the op boundary — never a reshape, a cast, or a copy
//     that hides the mismatch;
//   * graph-capturable: both legs are stream-ordered with host-known element
//     counts per call, so the whole decode step captures (EP-proven at NCCL
//     2.28.9, buckets [1,2,4,8]).
//
// TELEMETRY: all_reduce_calls / all_gather_calls count HOST-SIDE op
// invocations. Under CUDA-graph replay the host call happens once at capture
// and never again, so the plan's "57 all-reduces + 1 all-gather per step" gate
// is read across an EAGER step (or across the capture pass) — a replayed step
// moves the same bytes but bumps no counter.

// Every include lives inside the guard: with TND_ENABLE_TP=OFF this header is
// empty, so a TP-less build never pulls torch/CUDA/NCCL through it (the same
// exclusion the CMake option gives the .cpp files).
#ifdef TND_ENABLE_TP

#include <cstdint>
#include <cstdio>
#include <vector>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/custom_class.h>
#include <torch/torch.h>

#include "csrc/distributed/tp_nccl.h"
#include "csrc/distributed/tp_one_shot.h"
#include <cstdlib>
#include <memory>
#include <string>

namespace tnd {

inline ncclDataType_t tp_nccl_dtype(const torch::Tensor &x, const char *op) {
  const auto st = x.scalar_type();
  if (st == torch::kBFloat16) return ncclBfloat16;
  if (st == torch::kFloat16) return ncclFloat16;
  // int32: the indexer's selected ids, all-gathered as rows (the V4 TP
  // sequence-parallel and prefill/decode schedule work). Until 2026-10-26 the rule stopped at fp32, and
  // the first TP=4 run that gathered ids (an autobench run) failed
  // every prefill graph capture here; the CPU rig never meets this check.
  if (st == torch::kInt32) return ncclInt32;
  if (st == torch::kInt64) return ncclInt64;
  TORCH_CHECK(st == torch::kFloat32, "tnd_tp.", op, ": unsupported dtype ", st,
              " — bf16/fp16/fp32/int32/int64 only (no silent cast)");
  return ncclFloat32;
}

class TpGroupTorch : public torch::CustomClassHolder {
public:
  TpGroupTorch(int64_t world_size, int64_t rank, int64_t hidden) {
    TORCH_CHECK(world_size >= 1, "TpGroup: world_size must be >= 1, got ",
                world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "TpGroup: rank ", rank,
                " out of range for world_size ", world_size);
    TORCH_CHECK(hidden > 0, "TpGroup: hidden must be > 0, got ", hidden);
    world_ = static_cast<int32_t>(world_size);
    rank_ = static_cast<int32_t>(rank);
    hidden_ = hidden;

    if (world_ == 1) {
      // Degenerate group (rule 2): no rendezvous, no communicator, no device
      // requirement — the collectives below return their input on the same
      // call sites the TP=N path uses.
      std::fprintf(stderr,
                   "[TND-ENGAGE][core] tnd_tp.TpGroup INIT world=1 rank=0 "
                   "hidden=%lld — degenerate group, collectives are local "
                   "no-ops (no NCCL communicator)\n",
                   static_cast<long long>(hidden_));
      std::fflush(stderr);
      return;
    }

    // The runner must have made the rank-local device current: the NCCL
    // communicator binds to it, and every payload is checked against it.
    const cudaError_t err = cudaGetDevice(&device_index_);
    TORCH_CHECK(err == cudaSuccess,
                "TpGroup: cudaGetDevice failed (", cudaGetErrorString(err),
                ") — set the rank-local device via torch.cuda.set_device "
                "before creating the group");
    comm_ = tnd_tp_nccl_init(world_, rank_);
    std::fprintf(stderr,
                 "[TND-ENGAGE][core] tnd_tp.TpGroup INIT rank %d/%d: "
                 "hidden=%lld device=%d\n",
                 rank_, world_, static_cast<long long>(hidden_), device_index_);
    std::fflush(stderr);
    init_one_shot_();
  }

  // The one-shot all-reduce (D2 of the V4 TP finishing work): payloads up
  // to TND_TP_ONE_SHOT_MAX_BYTES (1 MiB) are summed over peer-mapped buffers
  // instead of a NCCL ring. A failed init (no IPC between the ranks' devices)
  // logs once and keeps NCCL.
  //
  // OPT-IN: `TND_TP_ONE_SHOT=1`. It shipped defaulting ON and was MEASURED
  // SLOWER on 2026-10-28, 4xB200 world 4
  // (round 2 of the 2026-10-27 TP measurement):
  //
  //     payload        NCCL      one-shot
  //     bf16   8 KB    19.5 us   22.8 us
  //     bf16  64 KB    18.9 us   26.8 us
  //     bf16 512 KB    19.9 us   37.6 us
  //     bf16   1 MiB   20.6 us   39.3 us
  //
  // Above the cap both legs agree, so the dispatch is correct and the kernel
  // underneath is simply slower -- worse as the payload grows toward the cap.
  // The premise it was built on holds (NCCL is flat at 19-21 us from 8 KB to
  // 1 MB, so a decode step pays per-call overhead rather than bandwidth); the
  // 5 us this kernel was expected to cost is not what it costs.
  //
  // It is kept, not deleted: it is the only all-reduce here that is bitwise
  // reproducible (fp32 in rank order, 0.0 relative error against NCCL's 1e-07),
  // which a determinism investigation will want. A default must earn its place
  // by measurement, and this one did not.
  void init_one_shot_() {
    const char *on = std::getenv("TND_TP_ONE_SHOT");
    if (on == nullptr || std::string(on) != "1") return;
    size_t max_bytes = size_t{1} << 20;
    if (const char *mb = std::getenv("TND_TP_ONE_SHOT_MAX_BYTES")) {
      const long long v = std::atoll(mb);
      if (v > 0) max_bytes = static_cast<size_t>(v);
    }
    try {
      one_shot_ = std::make_unique<TpOneShot>(world_, rank_, comm_, max_bytes,
                                              at::cuda::getCurrentCUDAStream());
    } catch (const std::exception &e) {
      std::fprintf(stderr,
                   "[TND-ENGAGE][core] tnd_tp one-shot all-reduce OFF rank %d/%d: %s "
                   "(every all-reduce stays on NCCL)\n",
                   rank_, world_, e.what());
      std::fflush(stderr);
      one_shot_.reset();
    }
  }

  ~TpGroupTorch() override {
    one_shot_.reset();           // closes the peer mappings before the communicator goes
    if (comm_ != nullptr) {
      tnd_tp_nccl_destroy(comm_);
      comm_ = nullptr;
    }
  }

  TpGroupTorch(const TpGroupTorch &) = delete;
  TpGroupTorch &operator=(const TpGroupTorch &) = delete;

  // all_reduce_sum: a partial sum -> the same tensor, summed across ranks
  // (in-place; NCCL supports sendbuff == recvbuff, and every caller feeds a
  // fresh output). Returned so call sites read as pure. The payload is any
  // contiguous bf16/fp16/fp32 CUDA tensor: the [.., hidden] GEMM/embed
  // outputs, and since 2026-10-21 DeepSeek-V4's indexer score [rows, Kc]
  // (fp32, Kc = the compressed entries in view: 512 .. 16k), summed over the
  // ranks' head shards before its top-k (the V4 tensor-parallel
  // work, P4). The group's `hidden` is the model's, recorded for the log and
  // `hidden()`; it is not a payload rule. Until 2026-10-21 it was one, and
  // the first TP=4 run with P4 (an autobench run) failed every
  // graph capture that holds an indexer on "last dim 512 != 4096".
  torch::Tensor all_reduce_sum(torch::Tensor x) {
    ++all_reduce_calls_;
    // Payload checks run at EVERY world size, including the degenerate one:
    // TP=1 is the same code path (plan rule 2), so it has to reject the same
    // payloads. Only the device-side work below is skipped at world 1.
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0, "tnd_tp.all_reduce_sum: empty payload");
    if (world_ == 1) return x;
    check_payload_(x, "all_reduce_sum");
    engage_mark_(engaged_all_reduce_, "tnd_tp.all_reduce_sum");
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(x));
    const ncclDataType_t dt = tp_nccl_dtype(x, "all_reduce_sum");
    if (one_shot_ && (dt == ncclBfloat16 || dt == ncclFloat16 || dt == ncclFloat32)
        && one_shot_->fits(static_cast<size_t>(x.nbytes()))
        && x.numel() % (dt == ncclFloat32 ? 4 : 8) == 0
        && (reinterpret_cast<std::uintptr_t>(x.data_ptr()) & 15) == 0) {
      ++one_shot_calls_;
      engage_mark_(engaged_one_shot_, "tnd_tp.all_reduce_sum[one-shot]");
      one_shot_->all_reduce(x.data_ptr(), static_cast<size_t>(x.numel()), dt,
                            at::cuda::getCurrentCUDAStream());
      return x;
    }
    tnd_tp_all_reduce_sum(comm_, x.data_ptr(), x.data_ptr(),
                          static_cast<size_t>(x.numel()),
                          tp_nccl_dtype(x, "all_reduce_sum"), rank_,
                          at::cuda::getCurrentCUDAStream());
    return x;
  }

  // all_gather: [B, V/N] logits shard -> [B, V] with the ranks' columns in rank
  // order. NCCL concatenates rank-MAJOR ([N, B, V/N]), so the gather lands in a
  // staging tensor and one permute+reshape interleaves it per row. At B == 1
  // (the decode bucket that matters) the reshape is a view — no copy.
  torch::Tensor all_gather(torch::Tensor x) {
    ++all_gather_calls_;
    // Same rule as all_reduce_sum: the rank-shape contract is checked at every
    // world size so TP=1 cannot pass a payload TP=N would reject.
    TORCH_CHECK(x.dim() == 2, "tnd_tp.all_gather: expected a 2-D [B, V/N] "
                "logits shard, got dim ", x.dim());
    if (world_ == 1) return x;
    check_payload_(x, "all_gather");
    engage_mark_(engaged_all_gather_, "tnd_tp.all_gather");
    const int64_t rows = x.size(0);
    const int64_t shard = x.size(1);
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(x));
    auto staged =
        at::empty({static_cast<int64_t>(world_), rows, shard}, x.options());
    tnd_tp_all_gather(comm_, x.data_ptr(), staged.data_ptr(),
                      static_cast<size_t>(x.numel()),
                      tp_nccl_dtype(x, "all_gather"), rank_,
                      at::cuda::getCurrentCUDAStream());
    return staged.permute({1, 0, 2}).reshape(
        {rows, static_cast<int64_t>(world_) * shard});
  }

  // reduce_scatter_sum: [T, ...] partial sum on every rank -> this rank's rows
  // [rT/N, (r+1)T/N) of the sum, a new [T/N, ...] tensor. The sequence-
  // parallel half of an all-reduce (the V4 TP sequence-parallel
  // work): the all-reduce's bytes, and the rows after it belong to one rank, so
  // the per-token work that follows (mHC, norms, feeds) runs on T/N rows.
  // T must divide by N; the caller pads (the prefill graphs' S buckets are
  // multiples of 128 already). world 1 returns x itself.
  torch::Tensor reduce_scatter_sum(torch::Tensor x) {
    ++reduce_scatter_calls_;
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0, "tnd_tp.reduce_scatter_sum: empty payload");
    TORCH_CHECK(x.size(0) % world_ == 0, "tnd_tp.reduce_scatter_sum: ", x.size(0),
                " rows do not divide by the world size ", world_,
                "; pad the rows to a multiple of it");
    if (world_ == 1) return x;
    check_payload_(x, "reduce_scatter_sum");
    engage_mark_(engaged_reduce_scatter_, "tnd_tp.reduce_scatter_sum");
    auto shape = x.sizes().vec();
    shape[0] = shape[0] / static_cast<int64_t>(world_);
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(x));
    auto out = at::empty(shape, x.options());
    tnd_tp_reduce_scatter_sum(comm_, x.data_ptr(), out.data_ptr(),
                              static_cast<size_t>(out.numel()),
                              tp_nccl_dtype(x, "reduce_scatter_sum"), rank_,
                              at::cuda::getCurrentCUDAStream());
    return out;
  }

  // all_gather_rows: [T/N, ...] on every rank -> [T, ...] with rank r's rows at
  // [rT/N, (r+1)T/N). NCCL's rank-major concatenation IS the row order, so
  // unlike `all_gather` (columns of a logits shard) nothing is permuted.
  // world 1 returns x itself.
  torch::Tensor all_gather_rows(torch::Tensor x) {
    ++all_gather_rows_calls_;
    TORCH_CHECK(x.dim() >= 1 && x.numel() > 0, "tnd_tp.all_gather_rows: empty payload");
    if (world_ == 1) return x;
    check_payload_(x, "all_gather_rows");
    engage_mark_(engaged_all_gather_rows_, "tnd_tp.all_gather_rows");
    auto shape = x.sizes().vec();
    shape[0] = shape[0] * static_cast<int64_t>(world_);
    const at::cuda::OptionalCUDAGuard device_guard(at::device_of(x));
    auto out = at::empty(shape, x.options());
    tnd_tp_all_gather(comm_, x.data_ptr(), out.data_ptr(),
                      static_cast<size_t>(x.numel()),
                      tp_nccl_dtype(x, "all_gather_rows"), rank_,
                      at::cuda::getCurrentCUDAStream());
    return out;
  }

  // (all_reduce, all_gather, reduce_scatter, all_gather_rows) calls since
  // construction — the plan's collectives-per-step gate. Host-side counts;
  // see the TELEMETRY note above. The first two are the Phase 0 pair; the
  // last two are sequence parallelism's (T1).
  std::vector<int64_t> collective_counts() const {
    return {all_reduce_calls_, all_gather_calls_, reduce_scatter_calls_,
            all_gather_rows_calls_};
  }

  int64_t world_size() const { return world_; }
  int64_t rank() const { return rank_; }
  int64_t hidden() const { return hidden_; }
  // all-reduces that took the one-shot path (a subset of all_reduce_calls)
  int64_t one_shot_calls() const { return one_shot_calls_; }
  bool one_shot_ready() const { return static_cast<bool>(one_shot_); }

private:
  void check_payload_(const torch::Tensor &x, const char *op) const {
    TORCH_CHECK(x.is_cuda(), "tnd_tp.", op,
                ": payload must be a CUDA tensor (got ", x.device(), ")");
    TORCH_CHECK(x.device().index() == device_index_, "tnd_tp.", op,
                ": payload is on device ",
                static_cast<int>(x.device().index()),
                " but the group's communicator is bound to device ",
                device_index_);
    TORCH_CHECK(x.is_contiguous(), "tnd_tp.", op,
                ": payload must be contiguous — NCCL moves a flat buffer and a "
                "silent .contiguous() would drop the in-place result");
    TORCH_CHECK(x.numel() > 0, "tnd_tp.", op, ": empty payload");
  }

  // torch_bindings.cpp:52 idiom: first invocation emits one greppable line so
  // the rig can prove the C++ TP path engaged.
  static void engage_mark_(bool &flag, const char *op) {
    if (flag) return;
    flag = true;
    std::fprintf(stderr,
                 "[TND-ENGAGE][core] %s LIVE - first invocation; the shared "
                 "TND C++ core is executing this engine's TP collectives.\n",
                 op);
    std::fflush(stderr);
  }

  int32_t world_ = 0;
  int32_t rank_ = 0;
  int64_t hidden_ = 0;
  int device_index_ = -1;
  ncclComm_t comm_ = nullptr;
  int64_t all_reduce_calls_ = 0;
  int64_t all_gather_calls_ = 0;
  int64_t reduce_scatter_calls_ = 0;
  int64_t all_gather_rows_calls_ = 0;
  int64_t one_shot_calls_ = 0;
  std::unique_ptr<TpOneShot> one_shot_;
  bool engaged_one_shot_ = false;
  bool engaged_all_reduce_ = false;
  bool engaged_all_gather_ = false;
  bool engaged_reduce_scatter_ = false;
  bool engaged_all_gather_rows_ = false;
};

} // namespace tnd

#endif // TND_ENABLE_TP

// torch.library registration for TND expert-parallel ops (EP Phase 0).
// Registers the torch.classes.tnd_ep.EpDispatcher custom class AND the
// torch.ops.tnd_ep.* free ops with PyTorch's dispatcher — the
// csrc/torch_bindings.cpp:1617 pattern, but a SEPARATE TORCH_LIBRARY(tnd_ep)
// so tnd_paged is untouched. Self-registering via global static initializers
// when libtnd_paged_cuda.so is dlopen'd (nothing references these symbols
// from inside the lib; the target already links with --no-gc-sections /
// --no-as-needed for exactly this reason).
//
// Op surface (mirrored by the python/tnd/_ep_ops.py seam):
//   torch.classes.tnd_ep.EpDispatcher(world_size:int, rank:int, n_experts:int,
//       top_k:int, hidden:int, max_tokens:int)         # init edge; NCCL
//   torch.ops.tnd_ep.ep_dispatch(EpDispatcher, hidden[T,K] bf16,
//       topk_ids int32[T,k], topk_w fp32[T,k])
//       -> (recv_x[N*M,K] bf16, recv_w fp32[N*M], recv_local_ids int32[N*M])
//   torch.ops.tnd_ep.ep_combine(EpDispatcher, packet_out[N*M,K]) -> out[T,K]
//   torch.ops.tnd_ep.ep_plan_only(EpDispatcher, topk_ids int32[T,k]) -> Tensor[]
//   torch.ops.tnd_ep.all_to_all_bytes(EpDispatcher, send uint8[N*S],
//       recv uint8[N*S]) -> ()   # generic row exchange (any row format)
//
// The free ops take the dispatcher holder as argument 0 and delegate to the
// holder methods (which are ALSO registered, mirroring how
// CUDAGraphBuffersTorch exposes everything as class methods) — one
// implementation, both call styles.

#ifdef TND_ENABLE_EP

#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch/torch.h>

#include "csrc/distributed/ep_dispatcher.h"

namespace tnd {

namespace {

std::vector<torch::Tensor>
ep_dispatch_op(const c10::intrusive_ptr<EpDispatcherTorch> &dispatcher,
               torch::Tensor hidden, torch::Tensor topk_ids,
               torch::Tensor topk_w) {
  return dispatcher->ep_dispatch(std::move(hidden), std::move(topk_ids),
                                 std::move(topk_w));
}

torch::Tensor ep_combine_op(
    const c10::intrusive_ptr<EpDispatcherTorch> &dispatcher,
    torch::Tensor packet_out) {
  return dispatcher->ep_combine(std::move(packet_out));
}

std::vector<torch::Tensor>
ep_plan_only_op(const c10::intrusive_ptr<EpDispatcherTorch> &dispatcher,
                torch::Tensor topk_ids) {
  return dispatcher->ep_plan_only(std::move(topk_ids));
}

void all_to_all_bytes_op(
    const c10::intrusive_ptr<EpDispatcherTorch> &dispatcher,
    torch::Tensor send, torch::Tensor recv) {
  dispatcher->all_to_all_bytes(std::move(send), std::move(recv));
}

} // namespace

TORCH_LIBRARY(tnd_ep, m) {
  m.class_<EpDispatcherTorch>("EpDispatcher")
      .def(torch::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>())
      .def("ep_dispatch", &EpDispatcherTorch::ep_dispatch)
      .def("ep_combine", &EpDispatcherTorch::ep_combine)
      .def("ep_plan_only", &EpDispatcherTorch::ep_plan_only)
      .def("all_to_all_bytes", &EpDispatcherTorch::all_to_all_bytes)
      .def("world_size", &EpDispatcherTorch::world_size)
      .def("rank", &EpDispatcherTorch::rank)
      .def("n_experts", &EpDispatcherTorch::n_experts)
      .def("n_local_experts", &EpDispatcherTorch::n_local_experts)
      .def("top_k", &EpDispatcherTorch::top_k)
      .def("hidden", &EpDispatcherTorch::hidden)
      .def("max_tokens", &EpDispatcherTorch::max_tokens)
      .def("capacity", &EpDispatcherTorch::capacity);
  m.def("ep_dispatch(__torch__.torch.classes.tnd_ep.EpDispatcher dispatcher, "
        "Tensor hidden, Tensor topk_ids, Tensor topk_w) -> Tensor[]");
  m.def("ep_combine(__torch__.torch.classes.tnd_ep.EpDispatcher dispatcher, "
        "Tensor packet_out) -> Tensor");
  m.def("ep_plan_only(__torch__.torch.classes.tnd_ep.EpDispatcher dispatcher, "
        "Tensor topk_ids) -> Tensor[]");
  m.def("all_to_all_bytes(__torch__.torch.classes.tnd_ep.EpDispatcher "
        "dispatcher, Tensor send, Tensor(a!) recv) -> ()");
}

TORCH_LIBRARY_IMPL(tnd_ep, CUDA, m) {
  m.impl("ep_dispatch", &ep_dispatch_op);
  m.impl("ep_combine", &ep_combine_op);
  m.impl("ep_plan_only", &ep_plan_only_op);
  m.impl("all_to_all_bytes", &all_to_all_bytes_op);
}

} // namespace tnd

#endif // TND_ENABLE_EP

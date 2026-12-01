// torch.library registration for TND tensor-parallel ops (TP Phase 0).
// Registers the torch.classes.tnd_tp.TpGroup custom class AND the
// torch.ops.tnd_tp.* free ops — the csrc/distributed/ep_torch_bindings.cpp
// pattern, but a SEPARATE TORCH_LIBRARY(tnd_tp) so tnd_ep and tnd_paged are
// untouched. Self-registering via global static initializers when
// libtnd_paged_cuda.so is dlopen'd (nothing references these symbols from
// inside the lib; the target already links with --no-gc-sections /
// --no-as-needed for exactly this reason).
//
// Op surface (mirrored by the python/tnd/_tp_ops.py seam):
//   torch.classes.tnd_tp.TpGroup(world_size:int, rank:int, hidden:int)  # init
//       edge; ncclCommInitRank (world_size == 1 builds no communicator)
//   torch.ops.tnd_tp.all_reduce_sum(TpGroup, Tensor x) -> Tensor   # any contiguous bf16/fp16/fp32
//   torch.ops.tnd_tp.all_gather(TpGroup, Tensor x[B, V/N]) -> Tensor [B, V]
//   torch.ops.tnd_tp.reduce_scatter_sum(TpGroup, Tensor x[T, ...]) -> Tensor [T/N, ...]
//   torch.ops.tnd_tp.all_gather_rows(TpGroup, Tensor x[T/N, ...]) -> Tensor [T, ...]
//   torch.ops.tnd_tp.collective_counts(TpGroup) -> int[]  # (all_reduce, all_gather, reduce_scatter, all_gather_rows)
//
// The free ops take the group holder as argument 0 and delegate to the holder
// methods (which are ALSO registered) — one implementation, both call styles.
// collective_counts has no Tensor argument, so it registers a catch-all impl
// (m.def with a function pointer) instead of a CUDA-keyed one.

#ifdef TND_ENABLE_TP

#include <cstdint>
#include <vector>

#include <torch/custom_class.h>
#include <torch/library.h>
#include <torch/torch.h>

#include "csrc/distributed/tp_group.h"

namespace tnd {

namespace {

torch::Tensor all_reduce_sum_op(const c10::intrusive_ptr<TpGroupTorch> &group,
                                torch::Tensor x) {
  return group->all_reduce_sum(std::move(x));
}

torch::Tensor all_gather_op(const c10::intrusive_ptr<TpGroupTorch> &group,
                            torch::Tensor x) {
  return group->all_gather(std::move(x));
}

torch::Tensor reduce_scatter_sum_op(const c10::intrusive_ptr<TpGroupTorch> &group,
                                    torch::Tensor x) {
  return group->reduce_scatter_sum(std::move(x));
}

torch::Tensor all_gather_rows_op(const c10::intrusive_ptr<TpGroupTorch> &group,
                                 torch::Tensor x) {
  return group->all_gather_rows(std::move(x));
}

std::vector<int64_t>
collective_counts_op(const c10::intrusive_ptr<TpGroupTorch> &group) {
  return group->collective_counts();
}

} // namespace

TORCH_LIBRARY(tnd_tp, m) {
  m.class_<TpGroupTorch>("TpGroup")
      .def(torch::init<int64_t, int64_t, int64_t>())
      .def("all_reduce_sum", &TpGroupTorch::all_reduce_sum)
      .def("one_shot_calls", &TpGroupTorch::one_shot_calls)
      .def("one_shot_ready", &TpGroupTorch::one_shot_ready)
      .def("all_gather", &TpGroupTorch::all_gather)
      .def("reduce_scatter_sum", &TpGroupTorch::reduce_scatter_sum)
      .def("all_gather_rows", &TpGroupTorch::all_gather_rows)
      .def("collective_counts", &TpGroupTorch::collective_counts)
      .def("world_size", &TpGroupTorch::world_size)
      .def("rank", &TpGroupTorch::rank)
      .def("hidden", &TpGroupTorch::hidden);
  // Tensor(a!): the reduction runs in place (send == recv buffer) and the
  // returned tensor IS x. Declaring it functional would let the
  // dispatcher reorder or CSE it against readers of the same buffer.
  m.def("all_reduce_sum(__torch__.torch.classes.tnd_tp.TpGroup group, "
        "Tensor(a!) x) -> Tensor(a!)");
  m.def("all_gather(__torch__.torch.classes.tnd_tp.TpGroup group, "
        "Tensor x) -> Tensor");
  // Both allocate their output; functional, unlike all_reduce_sum's in-place.
  m.def("reduce_scatter_sum(__torch__.torch.classes.tnd_tp.TpGroup group, "
        "Tensor x) -> Tensor");
  m.def("all_gather_rows(__torch__.torch.classes.tnd_tp.TpGroup group, "
        "Tensor x) -> Tensor");
  m.def("collective_counts(__torch__.torch.classes.tnd_tp.TpGroup group) "
        "-> int[]",
        &collective_counts_op);
}

TORCH_LIBRARY_IMPL(tnd_tp, CUDA, m) {
  m.impl("all_reduce_sum", &all_reduce_sum_op);
  m.impl("all_gather", &all_gather_op);
  m.impl("reduce_scatter_sum", &reduce_scatter_sum_op);
  m.impl("all_gather_rows", &all_gather_rows_op);
}

} // namespace tnd

#endif // TND_ENABLE_TP

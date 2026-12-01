"""tnd._ep_ops — one seam for the expert-parallel (EP) dispatch ops (Phase 0).

Mirrors ``tnd._cuda_ops``: a single lazy seam in front of the registered ops so
builds without ``TORCH_LIBRARY(tnd_ep)`` (``-DTND_ENABLE_EP=OFF``, macOS/CPU
dev boxes, the torch-free bundle) import cleanly and availability guards hold.
**Torch backend only in Phase 0** — there is no torch-free DLPack twin (a
recorded non-goal in the plan), so there is no backend routing here.

Pinned surface (the EP phase 0 dispatcher design)::

    torch.classes.tnd_ep.EpDispatcher(world_size:int, rank:int, n_experts:int,
        top_k:int, hidden:int, max_tokens:int)            # init edge; NCCL
    ep_dispatch(holder, hidden[T,K] bf16, topk_ids int32[T,k], topk_w fp32[T,k])
        -> (recv_x[C,K] bf16, recv_w fp32[C], recv_local_ids int32[C])
    ep_combine(holder, packet_out[C,K]) -> out[T,K]
    ep_plan_only(holder, topk_ids int32[T,k]) -> Tensor[]   # test hook

The dispatcher holder (a ``torch::CustomClassHolder``, the
``CUDAGraphBuffersTorch`` idiom) owns the NCCL communicator, the RoutePlan SoA
buffers, and the two capacity-fixed ActivationPacket slabs. The plan leaves the
C++ call convention open — holder methods (``dispatcher.ep_dispatch(...)``,
exactly what ``CUDAGraphBuffersTorch`` does) OR free ops taking the holder as
arg 0 (``torch.ops.tnd_ep.ep_dispatch(dispatcher, ...)``). This seam resolves
the convention ONCE on first use (cached global; the per-call cost is one
branch — the same idiom as ``_cuda_ops``' ``_TORCHFREE`` check), so it is
correct under either registration. Exactly one convention exists in any
conforming build.

C = max_tokens * top_k, capacity-fixed, so the payload all-to-all is
CUDA-graph capturable with no host-side counts read. EP=1 runs the SAME ops —
the all-to-all degenerates to a local permute copy; there is no EP=1 special
case anywhere below.
"""
import torch


def available(op: str) -> bool:
    """True if ``torch.ops.tnd_ep.<op>`` is usable (a TND_ENABLE_EP build with
    the free-op convention).

    Mirrors ``tnd._cuda_ops.available``: availability guards call this so a
    build without the tnd_ep library registered doesn't explode on import.
    """
    try:
        return hasattr(torch.ops.tnd_ep, op)
    except Exception:
        return False


def dispatcher_available() -> bool:
    """True if the ``torch.classes.tnd_ep.EpDispatcher`` custom class is
    registered (mirrors ``tnd._cuda_ops.graph_buffers_available``). Holds under
    either op-call convention."""
    try:
        return hasattr(torch.classes.tnd_ep, "EpDispatcher")
    except Exception:
        return False


_FREE_OPS: bool | None = None


def _free_ops() -> bool:
    """Resolve the C++ op-call convention ONCE: free ops taking the holder as
    arg 0 (``torch.ops.tnd_ep.<op>(dispatcher, ...)``) vs holder methods
    (``dispatcher.<op>(...)``, the ``CUDAGraphBuffersTorch`` idiom). Cached in
    a global; safe to resolve lazily because the holder itself cannot be
    constructed before the library is registered."""
    global _FREE_OPS
    if _FREE_OPS is None:
        _FREE_OPS = available("ep_dispatch")
    return _FREE_OPS


def _require_registered() -> None:
    if not _free_ops() and not dispatcher_available():
        raise RuntimeError(
            "tnd_ep ops are not registered — this build has no EP support. "
            "Rebuild with -DTND_ENABLE_EP=ON (csrc/distributed/)."
        )


def make_ep_dispatcher(world_size, rank, n_experts, top_k, hidden, max_tokens):
    """EpDispatcher factory — the torch custom class (C++-owned, init-time,
    persistent buffers; mirrors ``tnd._cuda_ops.make_graph_buffers``).

    Created once per process by the runner and attached to every sparse MoE
    layer post-load (``DeepseekMoE.attach_ep_dispatcher``). World-size /
    expert-count errors (E % N != 0, bad rank) abort loudly in the C++ ctor.
    """
    return torch.classes.tnd_ep.EpDispatcher(
        int(world_size), int(rank), int(n_experts),
        int(top_k), int(hidden), int(max_tokens),
    )


def ep_dispatch(dispatcher, hidden, topk_ids, topk_w):
    """plan_dispatch + perm-scatter + dispatch_a2a for one sparse layer.

    ``hidden`` [T,K] bf16, ``topk_ids`` int32 [T,k], ``topk_w`` fp32 [T,k]
    (callers cast/contiguize per the op contract). Returns the received
    capacity-fixed packet: ``recv_x`` [C,K] bf16, ``recv_w`` fp32 [C],
    ``recv_local_ids`` int32 [C] (LOCAL expert id per slot; padding slots carry
    the sentinel E_loc). No host sync — the real slot count stays on device.
    """
    if _free_ops():
        return torch.ops.tnd_ep.ep_dispatch(dispatcher, hidden, topk_ids, topk_w)
    _require_registered()
    return dispatcher.ep_dispatch(hidden, topk_ids, topk_w)


def ep_combine(dispatcher, packet_out):
    """Reverse all-to-all + weighted scatter-add: ``packet_out`` [C,K] bf16 ->
    ``out`` [T,K] in the original token order. Same code path as dispatch,
    reversed plan; EP=1 degenerates to the local permute copy."""
    if _free_ops():
        return torch.ops.tnd_ep.ep_combine(dispatcher, packet_out)
    _require_registered()
    return dispatcher.ep_combine(packet_out)


def all_to_all_bytes(dispatcher, send, recv):
    """Generic fixed-capacity byte all-to-all over the dispatcher's EP group.

    ``send`` / ``recv``: CUDA ``uint8``, contiguous, equal size, ``world`` equal
    segments; segment ``p`` of ``send`` goes to rank ``p`` and the segment rank
    ``p`` sent lands at segment ``p`` of ``recv`` (written in place). Any row
    format rides as bytes (``tnd.models.row_exchange`` builds on this). No host
    sync; every rank must call it with the same segment size (lockstep).
    """
    if available("all_to_all_bytes"):
        torch.ops.tnd_ep.all_to_all_bytes(dispatcher, send, recv)
        return
    _require_registered()
    dispatcher.all_to_all_bytes(send, recv)


def ep_plan_only(dispatcher, topk_ids):
    """Test hook: run ``plan_dispatch`` and expose the RoutePlan SoA
    (``Tensor[]``: send_counts/send_offsets/recv_counts/recv_offsets/perm/wts)
    for unit tests. Not used in the step path."""
    if _free_ops():
        return torch.ops.tnd_ep.ep_plan_only(dispatcher, topk_ids)
    _require_registered()
    return dispatcher.ep_plan_only(topk_ids)

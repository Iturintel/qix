"""tnd._tp_ops — one seam for the tensor-parallel (TP) collectives (Phase 0).

Mirrors ``tnd._ep_ops``: a single lazy seam in front of the registered ops so
builds without ``TORCH_LIBRARY(tnd_tp)`` (``-DTND_ENABLE_TP=OFF``, macOS/CPU
dev boxes, the torch-free bundle) import cleanly and availability guards hold.
**Torch backend only in Phase 0** — no torch-free DLPack twin, so no backend
routing here.

Pinned surface (the TP phase 0 dense design)::

    torch.classes.tnd_tp.TpGroup(world_size:int, rank:int, hidden:int)  # NCCL init
    all_reduce_sum(group, x[B, hidden] bf16) -> [B, hidden]   # Σ over ranks
    all_gather(group, x[B_s, V/N] bf16)      -> [B_s, V]      # rank order

The group holder (a ``torch::CustomClassHolder``, the ``EpDispatcherTorch``
idiom) owns the NCCL communicator, ``(world, rank)``, and the collective
counters. As in ``_ep_ops``, the plan leaves the C++ call convention open —
free ops taking the holder as arg 0 (``torch.ops.tnd_tp.all_reduce_sum(group,
x)``) OR holder methods (``group.all_reduce_sum(x)``) — so this seam resolves
it ONCE on first use (cached global; per-call cost is one branch).

**world == 1 needs no library at all.** :func:`make_tp_group` then returns a
pure-Python degenerate group whose collectives are local no-ops, so the TP=1
leg of the parity rig runs on a box with no ``tnd_tp`` built (this laptop).
Same call sites, no branch around them (plan composition rule 2): the model
always calls ``all_reduce_sum``/``all_gather``; only the group differs. At
world > 1 a missing library is a loud abort — the weights were already sharded
at load from the same env, so the partial sums would never be completed.
"""
import torch


def tp_ops_available() -> bool:
    """True if the ``tnd_tp`` library is registered (a ``TND_ENABLE_TP=ON``
    build), under either op-call convention.

    Mirrors ``tnd._ep_ops.dispatcher_available``: availability guards call this
    so a build without the library explodes nowhere on import.
    """
    try:
        if hasattr(torch.classes.tnd_tp, "TpGroup"):
            return True
    except Exception:  # noqa: BLE001 — namespace absent in a TP-less build
        pass
    try:
        return hasattr(torch.ops.tnd_tp, "all_reduce_sum")
    except Exception:  # noqa: BLE001
        return False


_FREE_OPS: bool | None = None


def _free_ops() -> bool:
    """Resolve the C++ op-call convention ONCE: free ops taking the holder as
    arg 0 vs holder methods (the ``EpDispatcherTorch`` idiom). Cached in a
    global; safe to resolve lazily because the holder cannot be constructed
    before the library is registered."""
    global _FREE_OPS
    if _FREE_OPS is None:
        try:
            _FREE_OPS = hasattr(torch.ops.tnd_tp, "all_reduce_sum")
        except Exception:  # noqa: BLE001
            _FREE_OPS = False
    return _FREE_OPS


def _require_registered() -> None:
    if not tp_ops_available():
        raise RuntimeError(
            "tnd_tp ops are not registered — this build has no TP support. "
            "Rebuild with -DTND_ENABLE_TP=ON (csrc/distributed/)."
        )


class _LocalTpGroup:
    """Degenerate world=1 group: no NCCL, no ``tnd_tp`` library, same ops.

    A one-rank all-reduce is the identity and a one-rank all-gather is the
    input, so the collectives need nothing but the counters the telemetry gate
    reads (57 all-reduces + 1 all-gather per step must count the same at TP=1).
    """

    __slots__ = ("world_size", "rank", "hidden", "n_all_reduce", "n_all_gather",
                 "n_reduce_scatter", "n_all_gather_rows")

    def __init__(self, world_size: int, rank: int, hidden: int) -> None:
        self.world_size = world_size
        self.rank = rank
        self.hidden = hidden
        self.n_all_reduce = 0
        self.n_all_gather = 0
        self.n_reduce_scatter = 0
        self.n_all_gather_rows = 0


def make_tp_group(world_size: int, rank: int, hidden: int):
    """TpGroup factory — the torch custom class (C++-owned NCCL communicator,
    init-time, persistent; mirrors ``tnd._ep_ops.make_ep_dispatcher``).

    Created once per process by the runner after ``torch.cuda.set_device`` and
    the model load, before any CUDA-graph capture, and attached to the model
    via ``model.attach_tp_group(group)``. Comm-init failure aborts loudly in
    the C++ ctor.

    Returns the degenerate local group when ``world_size == 1`` and no
    ``tnd_tp`` library is present; raises when ``world_size > 1`` and it is
    missing (naming the build flag).
    """
    world_size, rank, hidden = int(world_size), int(rank), int(hidden)
    if world_size < 1 or not 0 <= rank < world_size:
        raise RuntimeError(
            f"TP group (world={world_size}, rank={rank}) is invalid: world "
            f"must be >= 1 and rank in [0, world)."
        )
    if tp_ops_available():
        return torch.classes.tnd_tp.TpGroup(world_size, rank, hidden)
    if world_size > 1:
        raise RuntimeError(
            f"TND_TP_WORLD_SIZE={world_size} requests tensor parallelism but "
            "this build has no TpGroup (torch.classes.tnd_tp.TpGroup not "
            "registered). The model's weights were already sharded at load "
            "from the same env, so every row-parallel GEMM would emit a "
            "partial sum no collective ever completes. Rebuild with "
            "-DTND_ENABLE_TP=ON (csrc/distributed/)."
        )
    return _LocalTpGroup(world_size, rank, hidden)


def all_reduce_sum(group, x):
    """Sum ``x`` across the group; every rank returns the same tensor.

    ``x`` is a partial sum, contiguous, bf16/fp16/fp32: the ``[B, hidden]``
    output of a row-parallel GEMM (``o_proj``, ``down_proj``) or the
    vocab-masked embed, or DeepSeek-V4's indexer score ``[rows, Kc]`` (fp32,
    summed over the ranks' head shards before its top-k; `V4Indexer.tp_reduce`).
    One call per glue point; the reduced tensor is bitwise-identical on every
    rank, which is what the replicated norms/rotary/sampler rely on.
    world == 1 returns ``x`` unchanged (no copy).
    """
    if isinstance(group, _LocalTpGroup):
        group.n_all_reduce += 1
        return x
    if _free_ops():
        return torch.ops.tnd_tp.all_reduce_sum(group, x)
    _require_registered()
    return group.all_reduce_sum(x)


def all_gather(group, x):
    """Concatenate the ranks' vocab shards in rank order.

    ``x`` is ``[B_sampled, vocab_local]`` (bf16) — the sampled rows against
    this rank's ``lm_head`` column shard; the result is
    ``[B_sampled, vocab_padded]`` with rank r occupying columns
    ``[r·vocab_local, (r+1)·vocab_local)``. Pad columns (when ``V`` is not a
    multiple of N) are the caller's to mask to ``-inf``; this op only moves
    bytes. world == 1 returns ``x`` unchanged (no copy).
    """
    if isinstance(group, _LocalTpGroup):
        group.n_all_gather += 1
        return x
    if _free_ops():
        return torch.ops.tnd_tp.all_gather(group, x)
    _require_registered()
    return group.all_gather(x)


def reduce_scatter_sum(group, x):
    """The sequence-parallel half of an all-reduce: ``x`` ``[T, ...]`` is this
    rank's partial sum; the result is rows ``[rT/N, (r+1)T/N)`` of the sum
    over the ranks, a new ``[T/N, ...]`` tensor (the sequence-parallel
    half of an all-reduce). ``T`` must divide by the world; the caller pads.
    The rows after it belong to one rank, so the per-token work that follows
    runs on ``T/N`` rows. world == 1 returns ``x`` unchanged."""
    if isinstance(group, _LocalTpGroup):
        group.n_reduce_scatter += 1
        return x
    if _free_ops():
        return torch.ops.tnd_tp.reduce_scatter_sum(group, x)
    _require_registered()
    return group.reduce_scatter_sum(x)


def all_gather_rows(group, x):
    """``x`` ``[T/N, ...]`` on every rank -> ``[T, ...]`` with rank ``r``'s rows
    at ``[rT/N, (r+1)T/N)``: the inverse of `reduce_scatter_sum`, run before
    a sharded GEMM that needs every token. Not `all_gather`, which places the
    ranks' pieces as COLUMNS (a logits shard). world == 1 returns ``x``."""
    if isinstance(group, _LocalTpGroup):
        group.n_all_gather_rows += 1
        return x
    if _free_ops():
        return torch.ops.tnd_tp.all_gather_rows(group, x)
    _require_registered()
    return group.all_gather_rows(x)


def reduce_scatter_rows_ref(parts, rank: int):
    """Torch twin of `reduce_scatter_sum` for a rig that holds every rank's
    partial (a list of ``[T, ...]``): the sum's rows ``[rT/N, (r+1)T/N)``."""
    n = len(parts)
    total = parts[0].float()
    for p in parts[1:]:
        total = total + p.float()
    t = total.shape[0]
    assert t % n == 0, f"{t} rows do not divide by the world size {n}"
    lo = rank * (t // n)
    return total[lo:lo + t // n].to(parts[0].dtype)


def all_gather_rows_ref(parts):
    """Torch twin of `all_gather_rows`: the ranks' ``[T/N, ...]`` in rank order."""
    return torch.cat(list(parts), dim=0)


def sp_collective_counts(group) -> tuple[int, int]:
    """Telemetry: ``(reduce_scatter_calls, all_gather_rows_calls)`` since
    group init -- sequence parallelism's pair (T1)."""
    if isinstance(group, _LocalTpGroup):
        return group.n_reduce_scatter, group.n_all_gather_rows
    fn = getattr(group, "collective_counts", None)
    counts = fn() if callable(fn) else torch.ops.tnd_tp.collective_counts(group)
    if len(counts) < 4:
        return 0, 0                      # a group from before T1 carries two counts
    return int(counts[2]), int(counts[3])


def collective_counts(group) -> tuple[int, int]:
    """Telemetry: ``(all_reduce_calls, all_gather_calls)`` since group init.

    The Phase 0 gate counts 57 all-reduces + 1 all-gather per step (2 per
    layer × 28 + embed, and the logits gather). Off the hot path, so the
    holder's accessor is probed per call rather than convention-cached.
    """
    if isinstance(group, _LocalTpGroup):
        return group.n_all_reduce, group.n_all_gather
    fn = getattr(group, "collective_counts", None)
    counts = fn() if callable(fn) else torch.ops.tnd_tp.collective_counts(group)
    return int(counts[0]), int(counts[1])

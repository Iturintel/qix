"""tnd._ep_runner — runner-side EP Phase 0 wiring (dispatcher create + attach).

Single home for the glue between ``GenerationModelRunner`` and the EP Phase 0
op seam (``tnd._ep_ops``), keeping the ``model_runner.py`` diff to a few lines.
Plan/contract: the EP phase 0 dispatcher design.

Contract:

- **Trigger**: the wiring runs ONLY when ``TND_EP_WORLD_SIZE`` is EXPLICITLY
  present in the environment (any value, including ``1`` — EP=1 through the EP
  ops is the plan's degenerate case, composition rule 2). With no env the
  runner is byte-identical to pre-EP. Values are read exclusively through the
  ``tnd.config`` accessors (``ep_expert_shard`` → ``ep_world_size`` /
  ``ep_rank``), never re-parsed here; ``ep_expert_shard`` aborts loudly on a
  bad world/rank or ``E % N != 0`` (a partial shard never runs, rule 3).
- **Placement**: called by ``GenerationModelRunner.__init__`` AFTER the model
  load (``BaseModelRunner`` — the loader has already sharded the experts from
  the same env) and BEFORE any CUDA-graph capture, so capture bakes the EP op
  calls into the graph. The handle is kept on the runner
  (``runner._ep_dispatcher``), mirroring ``kv_cache._mla_runner``.
- **Idempotent**: if the model already carries a dispatcher on any sparse MoE
  layer (the parity rig ``tests/test_ep_parity_deepseek.py`` attaches its own
  before any runner machinery), create+attach is skipped entirely — the rig
  contract is frozen and must never collide with this wiring.
- **Non-MoE abort**: env set + a model with no sparse MoE layers (nothing
  exposing ``attach_ep_dispatcher``/``n_routed``/``top_k``) is a
  misconfiguration; fail loud at init rather than discover it at first
  forward.
- **Teardown order** (:func:`teardown_ep_dispatcher`): CUDA-graph banks must
  be destroyed BEFORE the dispatcher — the ``EpDispatcher`` dtor runs
  ``tnd_ep_nccl_destroy`` (``ncclCommFinalize``), which HANGS while any
  captured ``cudaGraphExec`` that recorded NCCL work is still alive (proven on
  the 2×A100 bring-up). Drop the graph runners first, drain, then drop the
  dispatcher.

LOCKSTEP-M (``csrc/distributed/ep_dispatcher.h``): every rank must call
``ep_dispatch`` with the same M = T·top_k per step — the plan finalize kernel
``__trap``s on mismatch. Phase 0 serving therefore runs ranks in lockstep
(same prompt schedule per rank); DP request routing is Phase 1. A model that
runs several forwards per step (DeepSeek-V4) must also match the NUMBER of
dispatches; it follows the convoy's per-step row-shape agreement
(``EpLockstepPlan`` / ``schedule`` below).
"""
from __future__ import annotations

import json
import logging
import os
from typing import NamedTuple, Sequence

from tnd.config import ep_expert_shard
from tnd.model_runner_memlog import log_gpu_memory

logger = logging.getLogger(__name__)

_EP_WORLD_ENV = "TND_EP_WORLD_SIZE"


def ep_wiring_requested() -> bool:
    """True iff ``TND_EP_WORLD_SIZE`` is EXPLICITLY set in the environment.

    Presence (not value) is the trigger — the value/default lives in
    ``tnd.config.ep_world_size`` and is read via ``ep_expert_shard`` below.
    ``TND_EP_WORLD_SIZE=1`` explicitly set still wires the dispatcher (the
    EP=1 degenerate path through the same ops — the rig's baseline mode).
    """
    return _EP_WORLD_ENV in os.environ


def _moe_modules(model) -> list:
    """Sparse MoE layers of the constructed model.

    A layer qualifies when it exposes the EP surface (``attach_ep_dispatcher``)
    AND the MoE dims (``n_routed``/``top_k``/``hidden_size``) — exactly
    ``DeepseekMoE``. The model-level ``attach_ep_dispatcher`` hook on
    ``TndDeepseekV2ForCausalLM`` carries no dims, so the top module never
    matches; dense ``DeepseekV2MLP`` layers have neither. Attribute probes
    (not isinstance) keep this helper free of model-module imports.
    """
    modules_fn = getattr(model, "modules", None)
    candidates = modules_fn() if callable(modules_fn) else (model,)
    return [
        m for m in candidates
        if hasattr(m, "attach_ep_dispatcher")
        and hasattr(m, "n_routed")
        and hasattr(m, "top_k")
        and hasattr(m, "hidden_size")
    ]


_EP_MAX_TOKENS_ENV = "TND_EP_MAX_TOKENS"
_MAX_PREFILL_TOKENS_ENV = "TND_MAX_PREFILL_TOKENS"
_SPEC_TOKENS_ENV = "TND_SPEC_TOKENS"


def ep_dispatcher_slab_bytes(world: int, top_k: int, hidden: int,
                             max_tokens: int) -> int:
    """Bytes one rank's ``EpDispatcher`` ctor cudaMallocs, exactly.

    Mirrors ``csrc/distributed/ep_dispatcher.cpp:99-135`` term for term with
    ``C = max_tokens*top_k`` and ``rows = N*C``:

      * 4 activation slabs at ``rows*hidden*2`` bf16 — ``send_x``, ``recv_x``,
        ``packet_x``, ``ret_x``. These dominate everything else.
      * 7 flat int32/fp32 arrays at ``rows*4`` — ``send_w``/``recv_w``/
        ``packet_w``, ``send_ids``/``recv_ids``/``packet_ids``, ``perm``.
      * ``inv`` at ``C*4``, plus O(N^2) counters that round to nothing.

    These are raw ``cudaMalloc``, NOT torch allocations, so they never show up
    in ``torch.cuda.memory_allocated()``. Anyone reasoning about an EP rank's
    memory from torch counters alone will be wrong by this much.
    """
    n, k = int(world), int(hidden)
    c = int(max_tokens) * int(top_k)
    rows = n * c
    return (4 * rows * k * 2) + (7 * rows * 4) + (c * 4)


def _env_int(name: str):
    """``int`` of env ``name``, or None when unset/blank/not a number."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError:
        logger.warning("EP wiring: %s=%r is not an integer; ignoring.",
                       name, raw)
        return None


def resolve_ep_max_tokens(max_batch_size: int,
                          max_num_batched_tokens: int) -> int:
    """The tightest per-step ``T`` bound this process can PROVE.

    Three sources, in precedence order:

    1. ``TND_EP_MAX_TOKENS`` — explicit operator override, used verbatim. The
       C++ ``TORCH_CHECK(M <= capacity_)`` remains the backstop, so an
       under-size aborts the step loudly rather than corrupting a packet.
    2. The published per-step scheduler budgets. ``scheduler_core.cpp:205-209``
       gives every step ``token_budget = max_batched_tokens`` and, when chunked
       prefill is on, a separate ``prefill_budget``. A row is prefill-class
       only when ``num_new > 1`` AND it sits inside prompt+output
       (:390-397); every other row — a decode row, a 1-token prefill tail, a
       spec-verify row — escapes ``prefill_budget`` and is capped instead by
       ``seq_budget = max_num_seqs``, contributing at most ``1 + spec_tokens``
       tokens each. So::

           T <= min(mnt, prefill_budget + max_num_seqs*(1 + spec_tokens))

       Both terms are bounds the scheduler cannot exceed, so the min is safe.
    3. Otherwise :func:`_resolve_max_tokens`'s loose ``max(mnt,
       max_batch_size)`` — today's behaviour, unchanged.

    (2) is applied ONLY when it is strictly smaller than (3) and ONLY when
    both budgets are published: a missing ``TND_SPEC_TOKENS`` means an unknown
    verify-row width, and guessing it is how you under-size a slab.
    """
    loose = _resolve_max_tokens(max_batch_size, max_num_batched_tokens)

    raw_override = os.environ.get(_EP_MAX_TOKENS_ENV)
    if raw_override is not None and raw_override.strip():
        forced = _env_int(_EP_MAX_TOKENS_ENV)
        if forced is None or forced <= 0:
            raise ValueError(
                f"{_EP_MAX_TOKENS_ENV}={raw_override!r} must be a positive "
                "integer; unset it to use the deduced bound."
            )
        logger.warning(
            "EP wiring: %s=%d overrides the deduced dispatcher bound (%d). A "
            "step with T > %d aborts in the C++ dispatch TORCH_CHECK.",
            _EP_MAX_TOKENS_ENV, forced, loose, forced,
        )
        return forced

    prefill = _env_int(_MAX_PREFILL_TOKENS_ENV)
    spec = _env_int(_SPEC_TOKENS_ENV)
    if prefill is not None and prefill > 0 and spec is not None and spec >= 0:
        tight = prefill + int(max_batch_size) * (1 + spec)
        if tight < loose:
            logger.info(
                "EP wiring: dispatcher sized at max_tokens=%d (prefill_budget"
                "=%d + max_num_seqs=%d x (1+spec=%d)) instead of the "
                "batched-tokens cap %d — the scheduler cannot emit a larger "
                "step.", tight, prefill, max_batch_size, spec, loose,
            )
            return tight
    return loose


def _resolve_max_tokens(max_batch_size: int, max_num_batched_tokens: int) -> int:
    """Tightest correct upper bound of per-step T the runner can produce.

    The C++ scheduler runs every step under ONE token budget
    (``scheduler_core.cpp``: ``token_budget = max_batched_tokens_``; EVERY
    scheduled row — decode or prefill chunk — decrements it), and the
    BatchAssembler's flat token buffers are allocated at that same size, so
    ``num_tokens <= max_num_batched_tokens`` on any step the engine emits.
    ``set_max_prefill_tokens`` is live as of the chunked-prefill-for-GENERATE
    work (it installs a per-STEP prefill budget), but the deduction is
    unaffected: that budget can only LOWER the prefill tokens admitted in a
    step, never raise them above the batched-tokens cap. So the batched-tokens
    cap remains the upper bound this sizing needs.
    ``max_batch_size`` bounds the pure-decode side independently; the max()
    keeps the deduction correct even if a future engine path schedules decode
    rows outside the token budget (spec-verify rows are budgeted today).

    ``max_num_batched_tokens == 0`` is the runner's "caller did not supply"
    sentinel (serve.py and LLM always pass theirs — default 8192). The EP slab
    sizing must NEVER under-size: C = max_tokens·top_k and a step with
    T > max_tokens aborts in the C++ dispatch TORCH_CHECK — so the sentinel
    falls back to the ``SchedulerConfig`` default (what the engine uses when
    its caller likewise supplied nothing) with a warning, rather than to
    ``max_batch_size`` (any prompt longer than the decode cap would crash the
    first prefill).
    """
    mnt = int(max_num_batched_tokens or 0)
    if mnt <= 0:
        from tnd.config import SchedulerConfig  # local: keep module import light
        mnt = int(SchedulerConfig().max_num_batched_tokens)
        logger.warning(
            "EP wiring: max_num_batched_tokens not supplied to the runner; "
            "sizing the dispatcher at the SchedulerConfig default (%d). Pass "
            "the engine's per-step token cap explicitly if it differs.",
            mnt,
        )
    return max(mnt, int(max_batch_size))


def ep_reserve_bytes(model, *, max_batch_size: int,
                     max_num_batched_tokens: int) -> int:
    """Bytes the EpDispatcher will take on this rank, before it exists.

    The KV auto-sizer probes ``torch.cuda.mem_get_info`` right after the
    weights land, but the dispatcher is created LATER
    (``model_runner.py``, after ``BaseModelRunner.__init__``) and allocates
    outside the torch allocator. So the probe's ``free`` counts memory the
    dispatcher is about to take, and KV sized against it overcommits the card.

    That is what happened to DeepSeek-V4-Flash EP8 on 8xH100-80 (run
    1790058506, 2026-09-22): the sizer logged ``free=46.9 GB``, the rank ended
    at 79.16 GiB of 79.18, NCCL could not allocate its channel buffers
    (``Cuda failure 2 'out of memory'``), all nine CUDA-graph captures failed
    and the first forward OOMed on a 506 MiB activation.

    Returns 0 when EP is not wired or the model exposes no sparse MoE layer,
    so the non-EP path is byte-identical.
    """
    if not ep_wiring_requested():
        return 0
    moe = _moe_modules(model)
    if not moe:
        # The loud abort belongs to maybe_attach_ep_dispatcher, which runs
        # later and says exactly what is misconfigured. Reserving nothing here
        # keeps this probe side-effect free.
        return 0
    try:
        world, _rank, _n_local = ep_expert_shard(int(moe[0].n_routed))
    except Exception:  # noqa: BLE001 — the attach path owns the loud failure
        return 0
    max_tokens = resolve_ep_max_tokens(max_batch_size, max_num_batched_tokens)
    return ep_dispatcher_slab_bytes(
        world, int(moe[0].top_k), int(moe[0].hidden_size), max_tokens,
    )


def maybe_attach_ep_dispatcher(
    model,
    *,
    max_batch_size: int,
    max_num_batched_tokens: int,
    make_dispatcher=None,
):
    """Create + attach the process-wide EpDispatcher when EP env is set.

    Returns the dispatcher to keep alive on the runner (the pre-existing one
    on an idempotent no-op), or None when the wiring did not run. Raises
    loudly on: env set but non-MoE model, bad world/rank/shard geometry (via
    ``ep_expert_shard``), or an EP-less build (``TND_ENABLE_EP=OFF``).

    ``make_dispatcher`` is the test seam (dependency injection); production
    callers leave it None and the real ``tnd._ep_ops.make_ep_dispatcher`` is
    resolved lazily so importing this module never requires torch/the EP lib.
    """
    if not ep_wiring_requested():
        return None

    moe = _moe_modules(model)
    if not moe:
        raise RuntimeError(
            f"{_EP_WORLD_ENV} is set but the loaded model exposes no sparse "
            "MoE layers (no module with attach_ep_dispatcher + n_routed + "
            "top_k + hidden_size). EP Phase 0 shards DeepSeek-family experts "
            f"only. Unset {_EP_WORLD_ENV} or load an MoE model — refusing to "
            "serve a misconfigured EP process."
        )

    attached = [
        m for m in moe if getattr(m, "_ep_dispatcher", None) is not None
    ]
    if attached:
        # Idempotency: the parity rig creates + attaches its own dispatcher
        # before any runner machinery. Never double-create or re-attach —
        # hand the existing handle back for observability only.
        logger.info(
            "EP wiring: model already carries an EpDispatcher on %d/%d MoE "
            "layers; runner create+attach skipped (idempotent no-op).",
            len(attached), len(moe),
        )
        return attached[0]._ep_dispatcher

    n_routed = int(moe[0].n_routed)
    top_k = int(moe[0].top_k)
    hidden = int(moe[0].hidden_size)
    # Loud validation of world/rank/E%N via the config accessor (deduce,
    # don't store): a partial shard never runs.
    world, rank, n_local = ep_expert_shard(n_routed)
    max_tokens = resolve_ep_max_tokens(max_batch_size, max_num_batched_tokens)

    if make_dispatcher is None:
        from tnd import _ep_ops
        if not _ep_ops.dispatcher_available():
            raise RuntimeError(
                f"{_EP_WORLD_ENV}={world} requests EP but this build has no "
                "EpDispatcher (torch.classes.tnd_ep.EpDispatcher not "
                "registered). The model's experts were already sharded at "
                "load from the same env, so running would mis-route. Rebuild "
                "with -DTND_ENABLE_EP=ON (csrc/distributed/)."
            )
        make_dispatcher = _ep_ops.make_ep_dispatcher

    dispatcher = make_dispatcher(
        world_size=world,
        rank=rank,
        n_experts=n_routed,
        top_k=top_k,
        hidden=hidden,
        max_tokens=max_tokens,
    )
    # Prefer the model-level hook (TndDeepseekV2ForCausalLM walks layers,
    # skipping dense MLPs); fall back to attaching each probed MoE layer —
    # the exact idiom the rig uses.
    hook = getattr(model, "attach_ep_dispatcher", None)
    if callable(hook):
        hook(dispatcher)
    else:
        for m in moe:
            m.attach_ep_dispatcher(dispatcher)
    if deepep_requested(world):
        # TND_EP_A2A=deepep: DeepInfer's exchange (`V4MoE._forward_deepep`). The
        # dispatcher stays attached here too: it marks the layer as an EP layer
        # and carries the window exchange of the expert-load counter. FlashInfer's
        # all-to-all is not built below: `a2a_requested` is False when TND_EP_A2A
        # holds anything but "flashinfer".
        attach_moe_deepep([m for m in moe if hasattr(m, "_ep_deepep")],
                          world, rank, top_k, hidden, max_tokens)
    if a2a_requested(world):
        # TND_EP_A2A=flashinfer: the layers that know the all-to-all exchange
        # through it (`V4MoE._forward_a2a`); the dispatcher stays attached, it
        # is what marks a layer as an EP layer.
        a2a = make_moe_a2a(world, rank, n_routed, top_k, hidden, max_tokens)
        layers = [m for m in moe if hasattr(m, "_ep_a2a")]
        for m in layers:
            m._ep_a2a = a2a
        # Every rank reaches this line, right after the exchange's own rendezvous and before
        # any forward: the first collective over the dispatcher's byte all-to-all of the load
        # (GenerationModelRunner._agree_ep_start comes next).
        from tnd._ep_load_agree import load_exchange
        agree_a2a_arm(layers, load_exchange(dispatcher))
    logger.info(
        "EP Phase 0 wiring: EpDispatcher world=%d rank=%d E=%d E_loc=%d "
        "top_k=%d hidden=%d max_tokens=%d attached to %d MoE layer(s).",
        world, rank, n_routed, n_local, top_k, hidden, max_tokens, len(moe),
    )
    logger.info(
        "EP dispatcher slabs: %.2f GiB of cudaMalloc on this rank "
        "(N=%d x C=%d x hidden=%d). This is OUTSIDE the torch allocator, so "
        "torch.cuda.memory_allocated() does not show it.",
        ep_dispatcher_slab_bytes(world, top_k, hidden, max_tokens) / 1024**3,
        world, max_tokens * top_k, hidden,
    )
    log_gpu_memory("after ep attach")
    return dispatcher


#: The graph banks a model owns itself (DeepSeek-V4: prefill, chunk 2+, its decode
#: family `_SelectGraphs`, MTP verify). Under EP or TP each one recorded the forward's
#: collective, so a teardown drops them before the communicator.
MODEL_GRAPH_BANKS = ("_pf_graphs", "_chunk_graphs", "_select_graphs", "_verify_graphs")


def drop_model_graph_banks(model) -> None:
    """Set each of the model's own graph banks (`MODEL_GRAPH_BANKS`) to None, so their
    ``cudaGraphExec`` objects can die before an NCCL communicator is destroyed. Never
    raises."""
    if model is None:
        return
    for attr in MODEL_GRAPH_BANKS:
        try:
            if getattr(model, attr, None) is not None:
                setattr(model, attr, None)
        except Exception:  # noqa: BLE001 -- teardown must never raise
            pass


def teardown_ep_dispatcher(runner) -> None:
    """Best-effort EP teardown: CUDA-graph banks die BEFORE the dispatcher.

    The ``EpDispatcher`` dtor calls ``tnd_ep_nccl_destroy``
    (``ncclCommFinalize``), which HANGS while a captured ``cudaGraphExec``
    that recorded NCCL work is still alive (proven on the 2×A100 bring-up).
    So: drop the graph runners (their banks own the cudaGraphExecs), drain the
    device, then detach + drop the dispatcher. Never raises; idempotent; a
    no-op when EP was never wired (``runner._ep_dispatcher is None``), so
    non-EP shutdown stays byte-identical.
    """
    dispatcher = getattr(runner, "_ep_dispatcher", None)
    if dispatcher is None:
        return
    for attr in ("_graph_runner", "_prefill_graph_runner", "_verify_graph_runner"):
        try:
            if getattr(runner, attr, None) is not None:
                setattr(runner, attr, None)
        except Exception:  # noqa: BLE001 — teardown must never raise
            pass
    model = getattr(runner, "model", None)
    # MODEL-OWNED BANKS TOO. DeepSeek-V4 captures its own graphs (prefill,
    # chunk 2+, selecting decode, MTP verify), and under EP every one of them
    # recorded the dispatcher's all-to-all. They live on the model, not the
    # runner, so dropping the runner's banks alone left them alive beside the
    # communicator (an autobench run on 4 EP ranks: rank 0 printed
    # degraded_batches= and did not exit for 60 s).
    drop_model_graph_banks(model)
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass
    # TND_EP_LOAD_STATS: the final [TND_EP_LOAD_JSON] line, read from a drained
    # device. No collective here: every completed window is already group-wide.
    stats = getattr(runner, "_ep_load_stats", None)
    if stats is not None:
        try:
            stats.report()
        except Exception as exc:  # noqa: BLE001 — teardown must never raise
            logger.warning("EP load stats: final report failed: %s", exc)
    # DeepEP's buffers after the banks that recorded its kernels, on a drained device.
    if model is not None:
        for moe in _moe_modules(model):
            if getattr(moe, "_ep_deepep", None) is not None:
                moe._ep_deepep = None
                moe._ep_deepep_counts = None
    destroy_moe_deepep()
    try:
        hook = getattr(model, "attach_ep_dispatcher", None) if model is not None else None
        if callable(hook):
            hook(None)  # detach idiom (the rig's attach(None))
        elif model is not None:
            # No model-level hook (DeepSeek-V4): detach each MoE layer, the
            # mirror of the per-module attach fallback. Otherwise the layers
            # keep the dispatcher, and its ncclCommDestroy runs whenever the
            # model is finally freed -- outside this ordering.
            for moe in _moe_modules(model):
                moe._ep_dispatcher = None
    except Exception:  # noqa: BLE001
        pass
    try:
        runner._ep_dispatcher = None
    except Exception:  # noqa: BLE001
        pass

# ---------------------------------------------------------------------------
# EP lockstep for models that run more than one forward per step.
#
# EP lockstep for models that run more than one forward per step.
#
# LOCKSTEP-M (``csrc/distributed/ep_dispatcher.h``): every rank calls
# ``ep_dispatch`` the same number of times per step, with the same M = T*top_k on
# every call; ``route_plan.cu`` traps otherwise. The convoy
# (``csrc/distributed/convoy_coordinator.h``) pads every rank's batch to one
# T_group, which is enough for a model that runs ONE forward per step.
#
# DeepSeek-V4 runs one forward per multi-token row (a prompt, or a context row:
# chunk 2+ of a chunked prefill, a prefix-cache hit, a preempt replay) plus one
# for all 1-token rows. Ranks with different request mixes therefore made
# different numbers of dispatches with different M. Measured 2026-09-24 on
# 8xH200 V4-Flash EP8: ``dispatch M mismatch across ranks: my M=12288, source
# rank 5 dispatched M=414``.
#
# The convoy now also agrees, per step, on the largest number of multi-token rows
# any rank has (``group_multi_rows``) and whether any rank has 1-token rows
# (``group_has_single``). Every rank then runs exactly ``group_multi_rows``
# multi-row forwards (real ones first, then attention-free dummies) plus one
# 1-token forward when ``group_has_single`` (a dummy when it has none locally),
# and pads every dispatch to T_group.
#
# Torch-free on purpose: the plan is built from the bridge's batch dict and the
# schedule is pure arithmetic, so both are testable across simulated ranks
# without a GPU.
# ---------------------------------------------------------------------------

# The lockstep route rank 0's coordinator sends with every round (convoy wire v7,
# `csrc/distributed/lockstep_route.h`). NONE: no
# price is attached, each rank keeps its token rule (`lockstep_ragged_max_step_tokens`).
LOCKSTEP_ROUTE_NONE = 0
LOCKSTEP_ROUTE_PER_KIND = 1    # one forward per multi-token row + one 1-token forward
LOCKSTEP_ROUTE_RAGGED = 2      # one forward over every row


class EpLockstepPlan(NamedTuple):
    """One step's group-identical convoy agreement, plus this rank's pads."""
    tokens: int            # rows every rank's batch was padded to (T_group)
    multi_rows: int        # max over ranks of real multi-token rows
    has_single: bool       # any rank has a real 1-token row
    has_prefill: bool      # any rank prefills: pads are prefill-shaped
    pad_rows: frozenset    # this rank's convoy pad rows (batch row indices)
    # Convoy wire v7: rank 0's priced route for this step (LOCKSTEP_ROUTE_*), and the
    # most context forwards any rank runs. Both group-identical.
    route: int = LOCKSTEP_ROUTE_NONE
    context_rows: int = 0


class EpLockstepSchedule(NamedTuple):
    """The forwards one rank runs this step, in order."""
    multi: list            # [(row, start_pos)] real multi-token rows
    dummy_multi: int       # attention-free forwards owed after them
    singles: list          # real 1-token rows, one forward together
    single_forward: str    # "real", "dummy" or "none"
    skipped: list          # pad rows no forward touches
    # Context rows (start_pos > 0) in BANDS, one forward per band, after
    # `multi`: a tuple of bands, each a tuple of (row, start_pos)
    # (`context_bands`). Empty unless `schedule(merge_context=True)`.
    context: tuple = ()


def context_bands(rows: Sequence[tuple]) -> list:
    """Split context rows into the groups that run as ONE forward each.

    ``rows``: ``[(row, start_pos, n_tokens)]``. Returns a list of bands, each a
    list of ``(row, start_pos)``, longest context first.

    WHY BANDS. One forward over several sequences sizes the indexer's key
    gather by (rows in the call) x (entries of the LONGEST context in it);
    run one at a time, each sequence pays its own rows x its own entries. A
    2-token replay at 64k batched with a 2,048-token chunk at 4k would gather
    the 64k history for all 2,050 rows. The rule: sort by end position
    (start + tokens), and open a new band whenever a row ends before HALF
    of its band's longest end. Every row of a band then has at least half
    the band's entries, so the gather is at most 2x what the separate calls
    gather.

    The C++ serve loop counts the same bands with the same integer rule
    (`csrc/server/ep_row_shape.h`); the two MUST stay identical, or the EP
    convoy and the model disagree about the number of forwards.
    """
    order = sorted(rows, key=lambda r: (-(int(r[1]) + int(r[2])), int(r[0])))
    bands, band_max = [], -1
    for row, start, n in order:
        end = int(start) + int(n)
        if band_max < 0 or 2 * end < band_max:
            bands.append([])
            band_max = end
        bands[-1].append((int(row), int(start)))
    return bands


def plan_from_batch(batch: dict):
    """The step's plan, or None when no convoy agreement rode on the batch.

    ``ep_lockstep`` is ``(tokens, multi_rows, has_single, has_prefill, route,
    context_rows)``, set by the forward bridge only on convoy steps
    (``csrc/server/serve_loop.cpp``); a 4-tuple (an older bridge) reads as route
    NONE. Pad rows are the ones the assembler gave ``req_indices == -1``
    (``batch_assembler.cpp`` fill_pad_row).
    """
    raw = batch.get("ep_lockstep")
    if raw is None:
        return None
    vals = [int(v) for v in raw]
    tokens, multi_rows, has_single, has_prefill = vals[:4]
    route = vals[4] if len(vals) > 4 else LOCKSTEP_ROUTE_NONE
    context_rows = vals[5] if len(vals) > 5 else 0
    req_indices = batch.get("req_indices")
    pads = frozenset(
        i for i, r in enumerate(req_indices if req_indices is not None else ())
        if int(r) == -1)
    return EpLockstepPlan(tokens, multi_rows, bool(has_single),
                          bool(has_prefill), pads, route, context_rows)


def schedule(lens: Sequence[int], first_pos: Sequence[int],
             plan: EpLockstepPlan,
             merge_context: bool = False) -> EpLockstepSchedule:
    """This rank's forwards for one step under ``plan``.

    ``merge_context`` (``TND_V4_CONTEXT_BATCH``): the multi-token rows that
    start past position 0 -- context rows -- run as one forward per BAND
    (`context_bands`, `V4LayerStack.prefill_context_paged`), so they count
    once per band against the group's ``multi_rows``. The C++ serve loop counts them the same way when
    the same variable is set (`csrc/server/ep_row_shape.h`); a rank that
    merged while the convoy counted per row would only owe more dummies, but
    the reverse is the refusal below.

    ``lens[i]`` is row i's token count; ``first_pos[i]`` its first position
    (only read for multi-token rows). Pad rows are skipped when the group
    prefills: they are inert (slot -1, outputs dropped) and prefill-shaped ones
    would otherwise be counted as multi-token rows the convoy never agreed on.
    On a decode-only step they stay, as 1-token rows: the group runs its
    captured T_group bucket and every rank's single forward is exactly T_group.

    Raises when the local batch has more multi-token rows than the group
    agreed, or 1-token rows the group says nobody has: the convoy report and
    the batch disagree, and running anyway is the mismatch trap this exists to
    prevent.
    """
    skip = plan.pad_rows if plan.has_prefill else frozenset()
    multi, context, singles, skipped = [], [], [], []
    for i, n in enumerate(lens):
        if i in skip:
            skipped.append(i)
        elif n > 1:
            p = int(first_pos[i])
            if merge_context and p > 0:
                context.append((i, p, int(n)))
            else:
                multi.append((i, p))
        elif n == 1:
            singles.append(i)
    bands = context_bands(context) if context else []
    n_forwards = len(multi) + len(bands)
    if n_forwards > plan.multi_rows:
        raise RuntimeError(
            f"EP lockstep: {n_forwards} multi-token forwards on this rank but the "
            f"convoy agreed a group maximum of {plan.multi_rows}")
    if singles and not plan.has_single:
        raise RuntimeError(
            f"EP lockstep: {len(singles)} one-token rows on this rank but the "
            "convoy reported none anywhere in the group")
    if singles:
        single_forward = "real"
    elif plan.has_single:
        single_forward = "dummy"
    else:
        single_forward = "none"
    return EpLockstepSchedule(multi, plan.multi_rows - n_forwards, singles,
                              single_forward, skipped,
                              tuple(tuple(b) for b in bands))


def group_prefills(plan) -> bool:
    """True when some rank in the convoy group prefills this step.

    Every rank must then run the lockstep forwards eagerly -- no decode-graph
    replay and no pure-decode shortcut -- even a rank whose own batch is all
    1-token rows. The assembler only makes a rank's batch prefill-shaped when it
    has pad rows to append (``batch_assembler.cpp``, ``deficit > 0``). A
    decode-only rank whose T_r already equals T_group gets none, keeps
    ``num_prefills == 0``, and would otherwise take the graph or the pure-decode
    shortcut: one dispatch per layer, against the prefilling ranks'
    ``group_multi_rows`` + 1.
    """
    return plan is not None and plan.has_prefill

# ---- the exchange over FlashInfer's MoE all-to-all ----------------------------
#
# FlashInfer's MoE all-to-all as DeepSeek-V4's expert-parallel exchange.
#
# `flashinfer.comm.MoeAlltoAll` is TensorRT-LLM's one-sided NVLink exchange. Each
# rank writes every token ONCE into the receive buffer of each rank that owns one
# of its experts; the buffers are sized by the step's agreed token count per rank
# (the convoy's T_group), not by `T * top_k` per peer. The Phase 0 dispatcher
# (`csrc/distributed/ep_dispatcher.h`) sends every (token, slot) pair at a fixed
# stride of `T * top_k` per peer: at 4 ranks and T = 2,176 that is ~428 MB per
# layer per direction, mostly zeros. Measured on 2 B300s (2026-10-13): dispatch +
# combine of 2,048 tokens x 4,096 bf16 in 0.21 ms, one visible GPU per process,
# as TND's ranks run.
#
# `TND_EP_A2A=flashinfer` selects it for ranks with peers (world > 1); the default
# stays the Phase 0 dispatcher until the served A/B is recorded. A rank holding
# every expert (world 1) exchanges nothing either way (`V4MoE._forward_ep`).
#
# The workspace is mapped across processes with memory handles, exchanged once
# through a gloo process group on ``MASTER_ADDR:MASTER_PORT+3`` (+1 is the NCCL
# bootstrap, +2 the convoy); ``TND_EP_A2A_PORT`` overrides the port.
_A2A_KEEP = []   # the MoeAlltoAll objects own the mapped workspace; keep them for the process


def a2a_requested(world: int) -> bool:
    """Whether this process exchanges through FlashInfer's MoE all-to-all.

    DEFAULT ON for ranks with peers since 2026-10-13: EP4 on B300s, c64, prompt
    tok/s 11,235 -> 17,750 (+58 %), TTFT p50 12.5 -> 6.7 s. It needs FlashInfer's
    `MoeAlltoAll`; without it the Phase 0 exchange serves, as before.
    ``TND_EP_A2A=phase0`` keeps the Phase 0 exchange."""
    if world <= 1 or os.environ.get("TND_EP_A2A", "flashinfer") != "flashinfer":
        return False
    try:
        from flashinfer.comm import MoeAlltoAll  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        logger.warning("EP exchange: FlashInfer MoeAlltoAll unavailable (%s); the Phase 0 "
                       "exchange serves", exc)
        return False
    return True


def deepep_requested(world: int) -> bool:
    """Whether this process exchanges through DeepEP's ``EPBuffer``, the exchange DeepInfer runs
    DeepSeek-V4.1 with (``TND_EP_A2A=deepep``). Opt-in.

    Asked for and not importable is an error, not a fallback: the operator chose this exchange,
    and serving on another one would measure the wrong thing. DeepEP at DeepInfer's pin (V2.5,
    ``f6aa38fe``) needs CUDA 13.1+ at run time, NCCL 2.32.3+ and a Hopper or Blackwell GPU."""
    if world <= 1 or os.environ.get("TND_EP_A2A") != "deepep":
        return False
    try:
        import deep_ep  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"TND_EP_A2A=deepep, but deep_ep does not import ({exc}). It needs DeepEP V2.5 "
            "(DeepInfer's pin f6aa38fe) built against CUDA 13.1+ and NCCL 2.32.3+.") from exc
    return True


def _init_group(world: int, rank: int) -> None:
    import torch.distributed as dist
    if dist.is_initialized():
        return
    addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = os.environ.get("TND_EP_A2A_PORT") or str(int(os.environ.get("MASTER_PORT", "29500")) + 3)
    dist.init_process_group("gloo", init_method=f"tcp://{addr}:{port}",
                            world_size=world, rank=rank)


_DEEPEP_KEEP = []   # the EPBuffers own symmetric NVLink memory; destroyed at EP teardown


def _init_nccl_group(world: int, rank: int):
    """The NCCL process group DeepEP builds its communicator from. FlashInfer's all-to-all
    takes `_init_group`'s gloo group; DeepEP needs NCCL. Without a default group it creates one
    on the same rendezvous `_init_group` uses (one exchange serves a process). When a default
    group already exists without NCCL, an NCCL subgroup over every rank is returned instead."""
    import torch.distributed as dist
    if dist.is_initialized():
        if dist.get_backend() == "nccl":
            return dist.group.WORLD
        return dist.new_group(ranks=list(range(world)), backend="nccl")
    addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = os.environ.get("TND_EP_A2A_PORT") or str(int(os.environ.get("MASTER_PORT", "29500")) + 3)
    dist.init_process_group("nccl", init_method=f"tcp://{addr}:{port}",
                            world_size=world, rank=rank)
    return dist.group.WORLD


def deepep_num_sms() -> int:
    """SMs each DeepEP dispatch uses (``TND_DEEPEP_SMS``). 0, the default, takes DeepEP's own
    bandwidth estimate (`make_moe_deepep` builds the buffer for an exchange that overlaps no
    compute, so the estimate is at least 64). DeepEP needs an even count."""
    raw = os.environ.get("TND_DEEPEP_SMS", "").strip() or "0"
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0 or n % 2:
        raise ValueError(f"TND_DEEPEP_SMS={raw!r}: expected 0 (DeepEP's estimate) or a "
                         "positive even SM count")
    return n


def attach_moe_deepep(layers, world: int, rank: int, top_k: int, hidden: int, max_tokens: int):
    """Build the DeepEP buffer and give it to every V4 MoE layer, with the SM count.

    The expert route decides what travels. On Blackwell the experts take MXFP8 input
    (`V4StackedExperts.forward_fi_local`), so each token is quantised once on its own rank and
    sent as FP8 with its scales: half of BF16's bytes. On Hopper the experts take BF16, so BF16
    travels. The buffer is sized for that format. Every layer of one model takes one route."""
    if not layers:
        raise RuntimeError("TND_EP_A2A=deepep serves DeepSeek-V4/V4.1 MoE layers only; this model "
                           "has none. Unset TND_EP_A2A.")
    routes = {bool(m._deepep_fi_local(m.gate.weight.device)) for m in layers}
    if len(routes) != 1:
        raise RuntimeError("TND_EP_A2A=deepep: the MoE layers take different expert routes, and "
                           "one DeepEP buffer carries one format")
    fp8 = routes.pop()
    if fp8 and int(hidden) % 128:
        raise RuntimeError(f"TND_EP_A2A=deepep: hidden {hidden} is not a multiple of 128, so its "
                           "MX scale bytes do not pack into DeepEP's 4-byte scale elements")
    sms = deepep_num_sms()
    buf = make_moe_deepep(world, rank, top_k, hidden, max_tokens, fp8=fp8)
    for m in layers:
        m._ep_deepep = buf
        m._ep_deepep_sms = sms
    used = sms or buf.get_theoretical_num_sms(int(layers[0].n_routed_experts), int(top_k))
    logger.info("EP exchange: DeepEP sends %s, %d SMs per dispatch (%s)", "FP8 + MX scales" if fp8
                else "BF16", used, "TND_DEEPEP_SMS" if sms else "DeepEP's estimate")
    return buf


def make_moe_deepep(world: int, rank: int, top_k: int, hidden: int, max_tokens: int, *,
                    fp8: bool = False):
    """One DeepEP ``EPBuffer`` for the process, shared by every MoE layer (they exchange one
    after another), as DeepInfer allocates it (``userbuffer.allocate_ep``). ``max_tokens``: the
    most tokens one rank sends in one call, the dispatcher's bound; every rank passes the same.
    ``fp8`` sizes the buffer for FP8 tokens with their scales (the Blackwell route)."""
    import time

    import deep_ep
    import torch
    import torch.distributed as dist

    t0 = time.perf_counter()
    group = _init_nccl_group(world, rank)
    # A torch NCCL group creates its communicator at the first collective. DeepEP reads that
    # communicator (EP_REUSE_NCCL_COMM) and, read before it exists, segfaults in ncclTeamWorld
    # (4x B200, 2026-10-26). Every rank reaches this line together, so one all-reduce makes it.
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    dist.all_reduce(torch.zeros(1, device=dev), group=group)
    if "EP_DISABLE_GIN" not in os.environ and world <= int(deep_ep.get_physical_domain_size(group)[1]):
        # The whole group shares one NVLink domain (4x/8x B200 or B300, 8x H200). NCCL GIN carries
        # DeepEP's RDMA traffic between machines; without GIN DeepEP refuses to build the buffer
        # ("NCCL GIN is unavailable", 4x B200 vast container, 2026-10-26) unless told the group is
        # NVLink-only. An operator's EP_DISABLE_GIN wins. DeepEP reads it when the buffer is built.
        os.environ["EP_DISABLE_GIN"] = "1"
    # TND issues the exchange on the compute stream and waits for it, so it overlaps no compute.
    # Told so, DeepEP's SM estimate takes at least 64 SMs instead of the few it leaves free for
    # overlapped compute (`EPBuffer.get_theoretical_num_sms`).
    buf = deep_ep.EPBuffer(group, num_max_tokens_per_rank=int(max_tokens), hidden=int(hidden),
                           num_topk=int(top_k), use_fp8_dispatch=bool(fp8),
                           prefer_overlap_with_compute=False, explicitly_destroy=True)
    _DEEPEP_KEEP.append(buf)
    logger.info("EP exchange: DeepEP EPBuffer world=%d rank=%d top_k=%d hidden=%d max_tokens=%d "
                "fp8=%s, %.2f GiB, NVLink-only=%s, set up in %.2f s", world, rank, top_k, hidden,
                max_tokens, bool(fp8), buf.num_bytes / 1024**3,
                os.environ.get("EP_DISABLE_GIN", "0") == "1", time.perf_counter() - t0)
    return buf


def destroy_moe_deepep() -> None:
    """Free every DeepEP buffer. Teardown calls it after the graph banks that recorded its
    kernels are gone and the device is drained."""
    while _DEEPEP_KEEP:
        buf = _DEEPEP_KEEP.pop()
        try:
            buf.destroy()
        except Exception as exc:  # noqa: BLE001 — teardown must never raise
            logger.warning("EP exchange: DeepEP buffer destroy failed: %s", exc)


#: The setting `agree_a2a_arm` agrees, as its error names it.
A2A_ARM_SETTING = ("the all-to-all expert arm (1 = MXFP8 into forward_fi_local, 0 = BF16 into the "
                   "stacks' own forward, -1 = refused: a fused layout on the sm_100 family whose "
                   "mxfp8_quantize probe failed, -2 = this rank's layers disagree)")
_ARM_CODE = {"mxfp8": 1, "bf16": 0, "refused": -1}
_ARM_NAME = {1: "MXFP8 into forward_fi_local", 0: "BF16 into the stacks' own forward"}


def agree_a2a_arm(layers, exchange) -> str | None:
    """Decide the expert arm of FlashInfer's all-to-all (`V4MoE._forward_a2a`) once, on every
    rank, and make every rank hold the same one.

    Each rank decides its arm from its own layers (`deepseek_v4_moe.expert_arm`: the stack
    layout, `sm100_family`, the `mxfp8_quantize` probe). Under the exchange the two arms send
    different payloads (MXFP8 + scale bytes + ids + weights against BF16 + ids + weights), so a
    rank on one arm would read its peer's activation bytes as expert ids and nothing would
    raise. So the ranks exchange their codes (`_ep_load_agree.agree_settings`, one exchange)
    and every rank raises, naming each rank's value, when they differ. Every rank also raises
    when they agree on "refused". Otherwise the agreed arm is kept on every layer
    (`V4MoE._set_a2a_arm`), where no later call overwrites it, and one INFO line names it.

    A collective: every rank calls it at the same point (`maybe_attach_ep_dispatcher`, after
    `make_moe_a2a`), whatever its layers say. ``exchange`` None (no peer, a test rig): the
    rank's own decision is kept. Returns the arm, or None with no layer."""
    if not layers:
        return None
    import torch
    dev = layers[0].gate.weight.device
    arms = [m._decide_a2a_arm(dev) for m in layers]
    names = {a for a, _ in arms}
    own = -2 if len(names) != 1 else _ARM_CODE[arms[0][0]]
    if exchange is not None:
        from tnd._ep_load_agree import agree_settings
        agree_settings(exchange, [(A2A_ARM_SETTING, own)], torch.device(dev))
    if own == -2:
        raise RuntimeError(f"EP exchange: this rank's MoE layers take different expert arms "
                           f"({sorted(names)}); one all-to-all carries one format")
    arm, why = arms[0]
    if arm == "refused":
        from tnd.models.deepseek_v4_moe import a2a_mxfp8_refusal
        raise RuntimeError(a2a_mxfp8_refusal(why))
    for m in layers:
        m._set_a2a_arm(arm, why)
    logger.info("EP exchange: FlashInfer all-to-all expert arm = %s, %s (%d MoE layers)",
                _ARM_NAME[own], "agreed by every rank" if exchange is not None
                else "this rank only (no peer exchange)", len(layers))
    return arm


def make_moe_a2a(world: int, rank: int, n_experts: int, top_k: int, hidden: int,
                 max_tokens: int):
    """One `MoeAlltoAll` for the process, shared by every MoE layer (they exchange
    one after another). ``max_tokens``: the most tokens one rank sends in one
    call, the dispatcher's bound (`_ep_runner.resolve_ep_max_tokens`)."""
    import time

    from flashinfer.comm import MoeAlltoAll
    from flashinfer.comm.mapping import Mapping
    from flashinfer.comm.mnnvl import MnnvlConfig, TorchDistBackend

    t0 = time.perf_counter()
    _init_group(world, rank)
    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=world, tp_size=world,
                      moe_ep_size=world, enable_attention_dp=True)
    a2a = MoeAlltoAll(mapping, max_num_tokens=int(max_tokens), top_k=int(top_k),
                      num_experts=int(n_experts), hidden_size=int(hidden),
                      mnnvl_config=MnnvlConfig(comm_backend=TorchDistBackend()))
    _A2A_KEEP.append(a2a)
    logger.info("EP exchange: FlashInfer MoeAlltoAll world=%d rank=%d E=%d top_k=%d "
                "hidden=%d max_tokens=%d, set up in %.2f s", world, rank, n_experts,
                top_k, hidden, max_tokens, time.perf_counter() - t0)
    return a2a


# ---- expert load across the EP group (TND_EP_LOAD_STATS=1) -------------------
#
# WHAT IT MEASURES. In one MoE layer of one step, the load of rank q is the
# number of (token, expert) slots that land on q's experts. `moe_lb` is
#
#     sum over (step, layer) of the largest rank load
#     -----------------------------------------------
#     sum over (step, layer) of the mean rank load
#
# Each layer's exchange finishes when its busiest rank finishes, so moe_lb is how
# much longer the routed experts take than a perfectly even split would. 1.0 is
# perfect balance. This is DeepInfer's definition
# (`deepinfer/model_executor/eplb/__init__.py`, `_update_load_balance_stats`), so
# the two numbers compare directly. DeepSeek reports 1.045-1.090 with expert load
# balancing on.
#
# HOW. Each EP MoE layer adds its gate's expert ids into `counts[layer]`: one
# `index_add_` on the device, with no host sync, so it captures into CUDA graphs.
# At the start of every convoy step the runner calls `begin_step`. It folds the
# previous step into one ring row: the slots this rank sent to each rank's
# experts, `[layers, world]`. Every `window` steps the ranks swap rings over the
# dispatcher's byte all-to-all, so every rank holds the whole group's loads and
# computes the same moe_lb. The swap is one collective per window, issued at a
# convoy-step boundary. Every rank reaches those boundaries in the same order:
# the convoy's lockstep, which every per-layer dispatch already relies on.
#
# READING. One `[TND_EP_LOAD]` line per window, printed one window late so the
# host never waits for the device, and one `[TND_EP_LOAD_JSON]` line at teardown
# (`teardown_ep_dispatcher`). Steps after the last full window are not counted.
#
# Off by default: it adds one kernel per MoE layer per forward.

_LOAD_STATS_ENV = "TND_EP_LOAD_STATS"
_LOAD_WINDOW_ENV = "TND_EP_LOAD_WINDOW"
_DEFAULT_LOAD_WINDOW = 128


def moe_lb(sum_max: float, sum_load: float, world: int):
    """``world * sum_max / sum_load``: the ratio above from its two sums (the
    mean rank load is ``load / world``). None when no slot was counted."""
    if sum_load <= 0:
        return None
    return world * sum_max / sum_load


def _fmt_lb(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


class ExpertLoadStats:
    """One rank's per-step expert load, and the group's moe_lb (see above).

    ``exchange(ring)`` returns every rank's ring, ``[world, window, layers,
    world]`` int32 in rank order. Production passes `_dispatcher_exchange`;
    tests pass an in-process fake.
    """

    def __init__(self, *, n_layers: int, n_experts: int, world: int, rank: int,
                 window: int, max_slots: int, device, exchange):
        import torch
        if n_layers < 1 or world < 2 or window < 1 or max_slots < 1:
            raise ValueError(
                f"ExpertLoadStats: n_layers={n_layers}, world={world}, "
                f"window={window}, max_slots={max_slots}; each must be >= 1 "
                "and world >= 2")
        if n_experts % world:
            raise ValueError(
                f"ExpertLoadStats: {n_experts} experts do not split over "
                f"{world} ranks")
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.world = int(world)
        self.rank = int(rank)
        self.window = int(window)
        self._exchange = exchange
        self.counts = torch.zeros(self.n_layers, self.n_experts,
                                  dtype=torch.int32, device=device)
        self._rows = [self.counts[i] for i in range(self.n_layers)]
        # Filled now, not at the first forward: a buffer first written inside
        # a CUDA-graph capture holds nothing until the graph replays.
        self._ones = torch.ones(int(max_slots), dtype=torch.int32, device=device)
        self._ring = torch.zeros(self.window, self.n_layers, self.world,
                                 dtype=torch.int32, device=device)
        self._ring_prefill = torch.zeros(self.window, dtype=torch.float64,
                                         device=device)
        # Row 0: steps where no rank prefills. Row 1: steps where one does.
        self._sum_max = torch.zeros(2, self.n_layers, dtype=torch.float64,
                                    device=device)
        self._sum_load = torch.zeros(2, self.n_layers, dtype=torch.float64,
                                     device=device)
        self._kind_steps = torch.zeros(2, dtype=torch.float64, device=device)
        self._slot = 0
        self._open = False
        self._open_prefill = False
        self.steps = 0          # steps in completed windows
        self._pending = None    # (steps, host values, event) of the last window

    def recv_view(self, layer: int):
        """This rank's experts in MoE layer ``layer``'s row: ``int32 [E / world]``, contiguous.

        DeepEP's dispatch adds each local expert's received tokens into it
        (``cumulative_local_expert_recv_stats``). `_close` then sums the row per rank as for
        `record`'s send-side counts: this rank's column holds its own load and every other
        column holds 0, so after the window exchange each rank's column carries that rank's
        load and `_fold_window` computes the same moe_lb."""
        loc = self.n_experts // self.world
        return self.counts[layer, self.rank * loc:(self.rank + 1) * loc]

    def record(self, layer: int, indices) -> None:
        """Add one forward's expert ids, ``[rows, top_k]``, to MoE layer ``layer``."""
        flat = indices.reshape(-1)
        n = flat.numel()
        if n == 0:
            return
        if n > self._ones.numel():
            raise RuntimeError(
                f"EP load stats: one forward routed {n} slots, more than the "
                f"{self._ones.numel()} the EP dispatcher is sized for")
        self._rows[layer].index_add_(0, flat, self._ones[:n])

    def begin_step(self, has_prefill: bool) -> None:
        """Close the open step and open the next one. The runner calls this once
        per convoy step, before the step's forwards. ``has_prefill`` is the
        convoy's group-wide flag, so every rank files the step the same way."""
        import torch
        if self.counts.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if self._open:
            self._close()
        else:
            # Warmup forwards before the first convoy step counted too.
            self.counts.zero_()
        self._open = True
        self._open_prefill = bool(has_prefill)

    def _close(self) -> None:
        import torch
        s = self._slot
        torch.sum(self.counts.view(self.n_layers, self.world, -1), dim=-1,
                  dtype=torch.int32, out=self._ring[s])
        self._ring_prefill[s].fill_(1.0 if self._open_prefill else 0.0)
        self.counts.zero_()
        self._slot = s + 1
        if self._slot == self.window:
            self._slot = 0
            self._fold_window()

    def _fold_window(self) -> None:
        import torch
        self._print_pending()
        rings = self._exchange(self._ring)              # [src, W, L, dst]
        loads = rings.to(torch.float64).sum(0)          # [W, L, dst]
        peak = loads.amax(-1)                           # [W, L]
        total = loads.sum(-1)                           # [W, L]
        pre = self._ring_prefill.unsqueeze(-1)          # [W, 1]
        dec = 1.0 - pre
        win_max = torch.stack(((peak * dec).sum(0), (peak * pre).sum(0)))
        win_load = torch.stack(((total * dec).sum(0), (total * pre).sum(0)))
        self._sum_max += win_max
        self._sum_load += win_load
        self._kind_steps += torch.stack((dec.sum(), pre.sum()))
        self.steps += self.window
        snap = torch.stack((win_max.sum(), win_load.sum(),
                            self._sum_max.sum(), self._sum_load.sum()))
        if snap.is_cuda:
            host = torch.empty(4, dtype=torch.float64, pin_memory=True)
            host.copy_(snap, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host, event = snap.clone(), None
        self._pending = (self.steps, host, event)

    def _print_pending(self) -> None:
        if self._pending is None:
            return
        steps, host, event = self._pending
        self._pending = None
        if event is not None:
            event.synchronize()
        w_max, w_load, c_max, c_load = (float(v) for v in host.tolist())
        print(f"[TND_EP_LOAD] rank={self.rank} steps={steps} world={self.world} "
              f"window={self.window} "
              f"window_moe_lb={_fmt_lb(moe_lb(w_max, w_load, self.world))} "
              f"moe_lb={_fmt_lb(moe_lb(c_max, c_load, self.world))}", flush=True)

    def summary(self) -> dict:
        """Cumulative numbers over every completed window. Reads the device."""
        sm = self._sum_max.cpu().tolist()
        sl = self._sum_load.cpu().tolist()
        ks = self._kind_steps.cpu().tolist()
        n = self.world

        def lb(a, b):
            v = moe_lb(a, b, n)
            return None if v is None else round(v, 4)

        return {
            "rank": self.rank,
            "world": n,
            "window": self.window,
            "layers": self.n_layers,
            "steps": self.steps,
            "steps_decode": int(ks[0]),
            "steps_prefill": int(ks[1]),
            "moe_lb": lb(sum(sm[0]) + sum(sm[1]), sum(sl[0]) + sum(sl[1])),
            "moe_lb_decode": lb(sum(sm[0]), sum(sl[0])),
            "moe_lb_prefill": lb(sum(sm[1]), sum(sl[1])),
            "moe_lb_per_layer": [lb(sm[0][i] + sm[1][i], sl[0][i] + sl[1][i])
                                 for i in range(self.n_layers)],
        }

    def report(self) -> None:
        """Print the last window's line, then one ``[TND_EP_LOAD_JSON]`` line.
        `teardown_ep_dispatcher` calls it once the device is drained."""
        self._print_pending()
        print("[TND_EP_LOAD_JSON] " + json.dumps(self.summary(), sort_keys=True),
              flush=True)


def _dispatcher_exchange(dispatcher, world: int):
    """`ExpertLoadStats`'s ``exchange`` over the dispatcher's byte all-to-all:
    every rank sends its whole ring to every rank, so segment ``p`` of what
    comes back is rank ``p``'s ring.

    The bytes are read back in the dtype ``ring`` was sent in: the load stats and
    `tnd._ep_load_agree` send int32, `tnd.planner_group` sends int64. A fixed int32
    read made every int64 value two, and the reshape raised
    "shape '[2, 1]' is invalid for input of size 4" at EP 2)."""
    def exchange(ring):
        import torch
        from tnd import _ep_ops
        one = ring.contiguous().view(torch.uint8).reshape(-1)
        send = one.repeat(world)
        recv = torch.empty_like(send)
        _ep_ops.all_to_all_bytes(dispatcher, send, recv)
        return recv.view(ring.dtype).reshape(world, *ring.shape)
    return exchange


def _agree_load_setting(exchange, setting, device) -> None:
    """Startup check: every rank sends its ``(on, window)`` and every rank
    raises if any two differ. The counter's window exchange is a collective, so
    a rank that counts beside one that does not would wait on a partner that
    never comes, and the EP exchange after it would pair the wrong calls."""
    import torch
    rows = exchange(torch.tensor(setting, dtype=torch.int32, device=device)).tolist()
    if any(row != rows[0] for row in rows):
        per_rank = ", ".join(f"rank {p}: {_LOAD_STATS_ENV}={on} {_LOAD_WINDOW_ENV}={w}"
                             for p, (on, w) in enumerate(rows))
        raise RuntimeError(
            f"EP load stats: the ranks disagree ({per_rank}). The counter's window "
            "exchange needs every rank, so a mismatch would hang the EP exchange. Set "
            f"{_LOAD_STATS_ENV} and {_LOAD_WINDOW_ENV} the same on every rank, or leave "
            "them unset and let --auto-config choose.")


def maybe_attach_expert_load(model, dispatcher, exchange=None):
    """Create the `ExpertLoadStats` and hand it to every MoE layer that records
    its load (`V4MoE`), when ``TND_EP_LOAD_STATS=1`` and the EP group has more
    than one rank. Returns it, or None.

    The runner calls this right after `maybe_attach_ep_dispatcher` and before
    any CUDA-graph capture, so the counting op is inside the captured graphs.
    On a model that records its load, every rank first runs the startup check
    (`_agree_load_setting`), whether its counter is on or off.
    ``exchange`` is the test seam.
    """
    if dispatcher is None:
        return None
    on = os.environ.get(_LOAD_STATS_ENV, "0") == "1"
    world = int(dispatcher.world_size())
    if world < 2:
        if on:
            logger.info("EP load stats: %s=1 ignored, the EP group has one rank",
                        _LOAD_STATS_ENV)
        return None
    moe = [m for m in _moe_modules(model) if hasattr(m, "_expert_load")]
    if not moe:
        if on:
            logger.warning("EP load stats: %s=1, but no MoE layer of this model "
                           "records its load (only V4MoE does); stats are off",
                           _LOAD_STATS_ENV)
        return None
    raw = os.environ.get(_LOAD_WINDOW_ENV, "")
    try:
        window = int(raw) if raw else _DEFAULT_LOAD_WINDOW
    except ValueError:
        window = 0          # refused below, after every rank has seen it
    device = next(moe[0].parameters()).device
    exchange = exchange or _dispatcher_exchange(dispatcher, world)
    _agree_load_setting(exchange, (int(on), window if on else 0), device)
    if not on:
        return None
    if window < 1:
        raise ValueError(f"{_LOAD_WINDOW_ENV}={raw}: the window must be >= 1 step")
    stats = ExpertLoadStats(
        n_layers=len(moe), n_experts=int(moe[0].n_routed), world=world,
        rank=int(dispatcher.rank()), window=window,
        max_slots=int(dispatcher.capacity()),
        device=device, exchange=exchange)
    by_dispatch = 0
    for i, m in enumerate(moe):
        m._expert_load = stats
        m._expert_load_layer = i
        if getattr(m, "_ep_deepep", None) is not None:
            # DeepEP counts inside its dispatch kernel; the gate's index_add_ stays off.
            m._ep_deepep_counts = stats.recv_view(i)
            by_dispatch += 1
    logger.info("EP load stats: %d MoE layers, world=%d, window=%d steps, counted %s "
                "([TND_EP_LOAD] lines)", len(moe), world, window,
                "by DeepEP's dispatch" if by_dispatch == len(moe) else "at the gate")
    return stats

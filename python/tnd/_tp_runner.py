"""tnd._tp_runner — runner-side TP Phase 0 wiring (group create + attach).

Single home for the glue between ``GenerationModelRunner`` and the TP Phase 0
op seam (``tnd._tp_ops``), keeping the ``model_runner.py`` diff to a few lines.
Plan/contract: the TP phase 0 dense design (task T3).
Mirrors ``tnd._ep_runner`` one-for-one — the EP wiring is the proven shape.

Contract:

- **Trigger**: the wiring runs ONLY when ``TND_TP_WORLD_SIZE`` is EXPLICITLY
  present in the environment (any value, including ``1`` — TP=1 through the TP
  ops with degenerate collectives is the plan's composition rule 2 and the
  parity rig's baseline leg). With no env the runner is byte-identical to
  pre-TP: no ``TpGroup`` exists, so the model never calls a collective. Values
  are read exclusively through the ``tnd.config`` accessors
  (``tp_wiring_requested`` / ``tp_shard_dims``), never re-parsed here;
  ``tp_shard_dims`` aborts loudly on a bad world/rank or on ``H``/``H_kv``/``I``
  not divisible by N (a partial shard never runs, plan rule 4).
- **Placement**: called by ``GenerationModelRunner.__init__`` AFTER the model
  load (``BaseModelRunner`` — the loader has already sharded every weight from
  the same env) and BEFORE any CUDA-graph capture, so capture bakes the TP op
  calls into the graph. The handle is kept on the runner (``runner._tp_group``),
  mirroring ``runner._ep_dispatcher``.
- **Idempotent**: if the model already carries a group (``model._tp_group`` —
  the parity rig attaches its own before any runner machinery), create+attach
  is skipped entirely. The model-level ``attach_tp_group`` hook therefore MUST
  record the handle at ``model._tp_group``; that attribute is this module's
  only idempotency probe.
- **Non-TP-model abort**: env set + a model with no ``attach_tp_group`` hook is
  a misconfiguration, and a silent one — the loader already sliced the weights
  from the same env, so a forward with no collectives would produce a
  confidently wrong answer. Fail loud at init instead (Law 1).
- **TP-less build**: policy lives in ``tnd._tp_ops.make_tp_group``, not here —
  world > 1 without the registered ``tnd_tp`` library aborts loudly (the
  weights are already sharded and nothing would complete the partial sums),
  while world == 1 returns the degenerate local group whose collectives are
  the identity (the CPU/dev-box leg of the parity rig).
- **Teardown order** (:func:`teardown_tp_group`): CUDA-graph banks must be
  destroyed BEFORE the group — the ``TpGroup`` dtor finalizes the NCCL
  communicator (``ncclCommFinalize``), which HANGS while any captured
  ``cudaGraphExec`` that recorded NCCL work is still alive (proven on the
  2×A100 EP bring-up, ``_ep_runner.teardown_ep_dispatcher``). Drop the graph
  runners first, drain, then detach + drop the group.

LOCKSTEP (plan §capture coordination): every rank must issue the SAME
collective sequence per step — NCCL rendezvous is on-device and a divergence
hangs rather than fails. Serving therefore runs every rank on rank 0's batch:
rank 0 publishes the exact forward inputs of each step and ranks > 0 replay
them (:class:`TpPublishingForward`, :func:`tp_follow`;
the TP serve follower-ranks design).
"""
from __future__ import annotations

import json
import logging
import os

from tnd.config import tp_shard_dims, tp_wiring_requested

logger = logging.getLogger(__name__)

_TP_WORLD_ENV = "TND_TP_WORLD_SIZE"


def maybe_attach_tp_group(model, *, config, make_group=None):
    """Create + attach the process-wide ``TpGroup`` when the TP env is set.

    Returns the group to keep alive on the runner (the pre-existing one on an
    idempotent no-op), or None when the wiring did not run. Raises loudly on:
    env set but a model without the TP surface, bad world/rank/shard geometry
    (via ``tp_shard_dims``), or a TP-less build at world > 1.

    ``make_group`` is the test seam (dependency injection); production callers
    leave it None and the real ``tnd._tp_ops.make_tp_group`` is resolved lazily
    so importing this module never requires torch/the TP lib.
    """
    if not tp_wiring_requested():
        return None

    hook = getattr(model, "attach_tp_group", None)
    if not callable(hook):
        raise RuntimeError(
            f"{_TP_WORLD_ENV} is set but the loaded model exposes no "
            "attach_tp_group hook. The loader already sharded this model's "
            "weights from the same env, so a forward without collectives would "
            "silently compute a partial result. TP Phase 0 covers the dense "
            "Llama/Qwen family only (tnd/models/llama.py). Unset "
            f"{_TP_WORLD_ENV} or load a TP-capable model."
        )

    # A TpShard is the loader's split geometry, not a group: DeepSeek's
    # `shard_for_tp` stored it in `_tp_group` at load, and this check then took it
    # for an attached group and skipped the attach. Every collective stayed
    # unbound, so each rank ran its shard alone and the output was garbage
    # (DeepSeek-V2-Lite and GLM-5.2 at TP>1, 2026-12-16;).
    from tnd.config import TpShard
    existing = getattr(model, "_tp_group", None)
    if existing is not None and not isinstance(existing, TpShard):
        # Idempotency: the parity rig creates + attaches its own group before
        # any runner machinery. Never double-create (a second
        # ncclCommInitRank on the same ranks deadlocks) — hand the existing
        # handle back for observability only.
        logger.info(
            "TP wiring: model already carries a TpGroup; runner create+attach "
            "skipped (idempotent no-op)."
        )
        return existing

    # Loud validation of world/rank and N | (H, H_kv, I) via the config
    # accessor (deduce, don't store): a partial shard never runs.
    tp = tp_shard_dims(config)

    if make_group is None:
        from tnd import _tp_ops
        # The factory owns the build-availability policy: a TP-less build
        # aborts loudly at world > 1 (naming -DTND_ENABLE_TP=ON) and returns
        # the degenerate local group at world == 1, so the TP=1 leg runs the
        # same call sites on a box with no tnd_tp built.
        make_group = _tp_ops.make_tp_group

    # hidden is the FULL model width — every collective payload is [B, hidden]
    # post-reduction, never a shard (plan §op surface).
    group = make_group(tp.world, tp.rank, tp.hidden_size)
    hook(group)
    logger.info(
        "TP Phase 0 wiring: TpGroup world=%d rank=%d hidden=%d attached "
        "(rank-local: %d Q heads, %d KV heads, intermediate=%d, vocab=%d of "
        "%d padded).",
        tp.world, tp.rank, tp.hidden_size, tp.num_heads, tp.num_kv_heads,
        tp.intermediate_size, tp.vocab_size, tp.vocab_padded,
    )
    return group


def maybe_open_tp_batch_channel(*, world: int, rank: int, assert_equal: bool = True):
    """Open the rank-0 batch channel (plan task T4), or ``None`` when TP is off.

    The channel is the control plane AND the capture barrier: rank 0 is
    authoritative over the assembled batch, and the same TCP round the plan
    specifies for bracketing ``capture_all`` is ``barrier()``. One object, both
    jobs — the plan's own "don't build a second channel table" rule.

    ``TND_TP_BATCH_TIMEOUT_MS`` (default 30000) bounds each round on rank 0.
    ``TND_TP_FOLLOW_WAIT_MS`` (default 0 = no deadline) bounds how long a
    serving follower waits for rank 0's next step: an idle server publishes
    nothing for as long as no request arrives.

    ``assert_equal`` defaults ON here: Phase 0 wants the cross-process
    scheduler-determinism question MEASURED, so a drift between a rank's local
    assembly and rank 0's broadcast raises rather than being silently
    overwritten. Flip it off (``TND_TP_ASSERT_EQUAL=0``) once the drift rate is
    on record and the overwrite becomes the intended behaviour.
    """
    if world <= 1:
        return None
    try:
        from tnd import _paged_core
    except ImportError:
        logger.warning(
            "TP batch channel unavailable: _paged_core is not importable. "
            "Ranks will schedule independently — correctness then relies on "
            "cross-process scheduler determinism, which Phase 0 does not assume."
        )
        return None
    if not hasattr(_paged_core, "TpBatchChannel"):
        logger.warning(
            "TP batch channel unavailable: this _paged_core has no "
            "TpBatchChannel binding (build predates the T4 seam)."
        )
        return None
    ch = _paged_core.TpBatchChannel(
        world_size=world, rank=rank,
        timeout_ms=int(os.environ.get("TND_TP_BATCH_TIMEOUT_MS", "") or 30000),
        follow_wait_ms=int(os.environ.get("TND_TP_FOLLOW_WAIT_MS", "") or 0),
        assert_equal=os.environ.get("TND_TP_ASSERT_EQUAL", "1") == "1",
    )
    logger.info(
        "TP batch channel OPEN world=%d rank=%d — rank 0 is authoritative over "
        "the assembled batch; barrier() brackets CUDA-graph capture", world, rank)
    return ch


# The startup meeting before graph capture. Barrier tags are their own round
# kind, so this cannot collide with the publish rounds above; capture barriers
# use bucket sizes (>= 1) and the ready barrier uses -1.
_CAPTURE_RENDEZVOUS_TAG = -5


def tp_capture_rendezvous(runner) -> None:
    """Every TP rank meets here once, after loading and before graph capture.

    The ranks finish loading minutes apart: on 8xH200 GLM-5.2-FP8 (2026-09-28;
    ) rank 0 opened its channel 2.5-3.3 min after the first follower. The per-bucket capture barrier waits only
    ``TND_TP_BATCH_TIMEOUT_MS`` (30 s), so the early followers gave up and the
    graph warmup failed on all 8 ranks in all 4 cells. That run served every
    step eagerly at ~135 ms a step.

    This meeting waits as long as the other startup rounds
    (``_STARTUP_DEADLINE_MS``). After it, the ranks capture together and the
    30 s per-bucket barrier only has to cover capture skew. A rank that does
    not arrive within the deadline still fails the whole group loudly.

    No-op when TP is not wired.
    """
    ch = getattr(runner, "_tp_batch_channel", None)
    if ch is None:
        return
    ch.barrier(_CAPTURE_RENDEZVOUS_TAG, _STARTUP_DEADLINE_MS)


def tp_capture_barrier(runner, tag: int) -> None:
    """Host barrier around graph capture (plan task T6).

    NCCL graph capture requires an identical op sequence on every rank; a fast
    rank entering the next bucket's warmup collectives while a slow rank is
    still capturing HANGS rather than fails. One barrier per bucket closes that
    race, and it costs one TCP round off the device path.

    No-op when TP is not wired, so the single-process capture path is unchanged.
    """
    ch = getattr(runner, "_tp_batch_channel", None)
    if ch is None:
        return
    ch.barrier(int(tag))


def teardown_tp_group(runner) -> None:
    """Best-effort TP teardown: CUDA-graph banks die BEFORE the group.

    The ``TpGroup`` dtor finalizes the NCCL communicator, which HANGS while a
    captured ``cudaGraphExec`` that recorded NCCL work is still alive (proven
    on the 2×A100 bring-up — see ``_ep_runner.teardown_ep_dispatcher``). So:
    drop the graph runners (their banks own the cudaGraphExecs), drain the
    device, then detach + drop the group. Never raises; idempotent; a no-op
    when TP was never wired (``runner._tp_group is None``), so non-TP shutdown
    stays byte-identical.
    """
    group = getattr(runner, "_tp_group", None)
    if group is None:
        return
    for attr in ("_graph_runner", "_prefill_graph_runner", "_verify_graph_runner"):
        try:
            if getattr(runner, attr, None) is not None:
                setattr(runner, attr, None)
        except Exception:  # noqa: BLE001 — teardown must never raise
            pass
    # The model's own banks too: DeepSeek-V4's decode graphs (its `_SelectGraphs`, the
    # non-selecting lane included) and its other families recorded the TP all-reduces.
    from tnd._ep_runner import drop_model_graph_banks
    drop_model_graph_banks(getattr(runner, "model", None))
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass
    try:
        model = getattr(runner, "model", None)
        hook = getattr(model, "attach_tp_group", None) if model is not None else None
        if callable(hook):
            hook(None)  # detach idiom (the rig's attach(None))
    except Exception:  # noqa: BLE001
        pass
    try:
        runner._tp_group = None
    except Exception:  # noqa: BLE001
        pass
    # The batch channel outlives the group by one step: it is plain host TCP
    # with no NCCL handle, so it cannot hang the way ncclCommFinalize can, but
    # leaving it open would keep a socket (and rank 0's acceptor) alive after
    # the runner is gone.
    try:
        runner._tp_batch_channel = None
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# TP serving: rank 0 publishes each step, ranks > 0 replay it.
# ---------------------------------------------------------------------------

# Control words, mirroring kTpControl* in csrc/distributed/tp_batch_channel.h.
CONTROL_STEP = 0
CONTROL_HELLO = 1
CONTROL_BLOCKS = 2
CONTROL_STOP = 3

# Startup rounds use negative ids, so serving steps count from 1. The ready
# barrier's tag is -1: capture barriers use bucket sizes, which are >= 1.
_BLOCKS_ROUND = -1
_HELLO_ROUND = -2
# The pool rounds run inside `_measure_memory`, before any arena exists. Two of
# them: rank 0 collects the ranks' measurements, then sends the minimum back.
_POOL_REPORT_ROUND = -3
_POOL_AGREED_ROUND = -4
_READY_TAG = -1

# The deadline of every startup round, and of the meeting before graph capture
# (`tp_capture_rendezvous`). Loading is not short: on 8xH200 GLM-5.2-FP8 the
# ranks finished it 2.5-3.3 min apart (2026-09-28). After that meeting and the
# capture barriers, the work left before each later startup round is local to
# the rank (KV calibration, the prefill gates, rank 0's Server construction).
_STARTUP_DEADLINE_MS = 600_000
# Followers wait for the stop frame with nothing else to do. A short deadline
# keeps one wedged follower from holding up rank 0's exit.
_STOP_DEADLINE_MS = 5_000


def _expect_control(control: int, want: int, round_id: int) -> None:
    if control != want:
        raise RuntimeError(
            f"TP follower: round {round_id} carried control word {control}, "
            f"expected {want}. Rank 0 and this rank disagree on the serving "
            "sequence; refusing to guess."
        )


def tp_agree_pool_blocks(channel, rank: int, num_blocks: int) -> int:
    """Startup, before the KV pool is built: the smallest block count over the
    ranks, returned to every rank so they all allocate the same pool.

    Each rank measures its own free memory, so the counts differ by a few
    blocks. They must not. `KvCache.trash_block` is `num_blocks`, and the V4
    compressor feed's exchange all-gathers every rank's block ids with that
    rank's trash id in the pad rows. A rank whose pool is smaller than the
    sender's then writes an id past the end of its arena, and `index_copy_`
    asserts on the device (2026-11-01, one autobench run: rank 1 sized 16219
    blocks against the other ranks' 16225 and died during graph capture).

    `tp_agree_num_blocks` below is a different round for a different job: it
    bounds rank 0's scheduler once the pools already exist, which is too late
    to change what an arena allocated.
    """
    if rank == 0:
        reports = channel.publish(_POOL_REPORT_ROUND, CONTROL_BLOCKS, None, b"",
                                  _STARTUP_DEADLINE_MS)
        counts = [int(num_blocks)] + [int(r) for r in reports[1:]]
        agreed = min(counts)
        channel.publish(_POOL_AGREED_ROUND, CONTROL_BLOCKS, None,
                        str(agreed).encode(), _STARTUP_DEADLINE_MS)
        logger.info(
            "TP KV pool: every rank allocates %d blocks, the minimum over the "
            "ranks' measurements %s", agreed, counts,
        )
        return agreed
    control, _, _ = channel.follow(_POOL_REPORT_ROUND, int(num_blocks))
    _expect_control(control, CONTROL_BLOCKS, _POOL_REPORT_ROUND)
    control, _, params = channel.follow(_POOL_AGREED_ROUND)
    _expect_control(control, CONTROL_BLOCKS, _POOL_AGREED_ROUND)
    agreed = int(bytes(params).decode())
    logger.info(
        "TP KV pool: rank %d allocates %d blocks (it measured %d); rank 0 chose "
        "the minimum over the ranks", rank, agreed, int(num_blocks),
    )
    return agreed


def tp_agree_num_blocks(channel, rank: int, num_blocks: int) -> int:
    """Startup: every rank reports its KV block count; rank 0 uses the minimum.

    Each rank sizes its own pool, and the counts can differ by a few blocks.
    Rank 0's scheduler hands out the block ids every rank writes, so it must
    never use an id that some follower's pool lacks. Returns the count this
    rank's scheduler may use: the minimum on rank 0, the local count on a
    follower (which schedules nothing).
    """
    if rank == 0:
        reports = channel.publish(_BLOCKS_ROUND, CONTROL_BLOCKS, None, b"",
                                  _STARTUP_DEADLINE_MS)
        counts = [int(num_blocks)] + [int(r) for r in reports[1:]]
        agreed = min(counts)
        logger.info(
            "TP KV pool: rank 0 schedules %d blocks, the minimum over the "
            "ranks' pools %s", agreed, counts,
        )
        return agreed
    control, _, _ = channel.follow(_BLOCKS_ROUND, int(num_blocks))
    _expect_control(control, CONTROL_BLOCKS, _BLOCKS_ROUND)
    return int(num_blocks)


def tp_hello_values(runner, *, model, revision, block_size: int,
                    max_blocks_per_seq: int, vocab_size: int,
                    max_num_batched_tokens: int, quantization,
                    kv_cache_dtype) -> dict:
    """The values that size a step's batch or pick the forward's path.

    Every rank must agree on them. Otherwise one frame takes different paths
    on different ranks (graph or eager, another FlashInfer plan), the
    collective sequences diverge, and the group hangs instead of failing.
    """
    from tnd.config import overlap_enabled

    gr = getattr(runner, "_graph_runner", None)
    pgr = getattr(runner, "_prefill_graph_runner", None)
    kvc = getattr(runner, "kv_cache", None)
    # The decode buckets with a graph: the runner's own, plus those of a model that
    # records its own decode graphs in their place (DeepSeek-V4, `plain_decode_buckets`).
    own = getattr(getattr(runner, "model", None), "plain_decode_buckets", None)
    decode_buckets = sorted({int(b) for b in (gr.captured_buckets if gr is not None else ())}
                            | {int(b) for b in ((own() or []) if callable(own) else [])})
    return {
        "model": model,
        "revision": revision,
        "block_size": int(block_size),
        "max_blocks_per_seq": int(max_blocks_per_seq),
        "vocab_size": int(vocab_size),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "dtype": str(getattr(runner, "dtype", None)),
        "quantization": quantization,
        "kv_cache_dtype": kv_cache_dtype,
        "decode_graphs": gr is not None,
        "decode_graph_buckets": decode_buckets,
        "prefill_graph_buckets": [int(b) for b in (pgr.buckets if pgr is not None else ())],
        "flashinfer_decode": getattr(kvc, "_flashinfer_runner", None) is not None,
        "flashinfer_prefill": getattr(kvc, "_flashinfer_prefill_runner", None) is not None,
        "mla": getattr(kvc, "_mla_runner", None) is not None,
        "overlap": overlap_enabled(),
        # The TP layout (F4 of the V4 TP finishing work): a follower built
        # with another layout would issue another collective sequence per layer
        # and hang the group, or return another rank's rows as its own.
        "tp_layout": tp_layout_of(runner),
    }


def tp_layout_of(runner) -> dict | None:
    """The V4 TP layout this rank's model was built and bound with, or None for a
    model with no TP shard: ``world``, ``dp_attention`` (every head on every rank,
    each rank attends its rows), ``sequence_parallel`` (the stream row-sharded
    between layers), ``index_rows`` (the indexer whole, scoring its rows) and
    ``decode_sp`` (the decode loops sequence-parallel rather than all-reduce)."""
    model = getattr(runner, "model", runner)
    tp = getattr(model, "tp_shard", None)
    if tp is None:
        return None
    stack = getattr(model, "stack", None)
    sp = getattr(stack, "_sp", None) if stack is not None else None
    from tnd.models.deepseek_v4_seqpar import decode_sequence_parallel
    dpa = bool(getattr(stack, "_dp_attention", getattr(tp, "dp_attention", False)))
    return {
        "world": int(tp.world),
        "dp_attention": dpa,
        "sequence_parallel": sp is not None,
        "index_rows": not bool(getattr(tp, "index_sharded", False)),
        "decode_sp": bool(decode_sequence_parallel()),
    }


def tp_hello_mismatch(hello: dict, local: dict, *, max_batch_size: int,
                      num_gpu_blocks: int):
    """None when this follower can replay rank 0's steps, else the reason.

    Two values are bounds, not equalities: rank 0 may batch fewer rows than
    this rank's runner was built for, and schedule fewer blocks than its pool
    holds.
    """
    for key in sorted(set(local) | (set(hello) - {"max_num_seqs", "num_blocks"})):
        if hello.get(key) != local.get(key):
            return (f"{key}: rank 0 has {hello.get(key)!r}, this rank has "
                    f"{local.get(key)!r}")
    if hello["max_num_seqs"] > max_batch_size:
        return (f"max_num_seqs: rank 0 batches up to {hello['max_num_seqs']} "
                f"rows, this rank's runner was built for {max_batch_size}")
    if hello["num_blocks"] > num_gpu_blocks:
        return (f"num_blocks: rank 0 schedules {hello['num_blocks']} blocks, "
                f"this rank's pool has {num_gpu_blocks}")
    return None


def tp_publish_hello(channel, hello_values: dict, *, max_num_seqs: int,
                     num_blocks: int) -> None:
    """Rank 0: send the startup values every follower must match."""
    msg = dict(hello_values, max_num_seqs=int(max_num_seqs),
               num_blocks=int(num_blocks))
    channel.publish(_HELLO_ROUND, CONTROL_HELLO, None,
                    json.dumps(msg, sort_keys=True).encode(),
                    _STARTUP_DEADLINE_MS)


def tp_check_hello(channel, hello_values: dict, *, max_batch_size: int,
                   num_gpu_blocks: int) -> None:
    """Follower: receive rank 0's startup values; raise naming the first mismatch."""
    control, _, params = channel.follow(_HELLO_ROUND)
    _expect_control(control, CONTROL_HELLO, _HELLO_ROUND)
    why = tp_hello_mismatch(json.loads(params), hello_values,
                            max_batch_size=max_batch_size,
                            num_gpu_blocks=num_gpu_blocks)
    if why is not None:
        raise RuntimeError(
            f"TP follower refuses to serve: {why}. Every rank must start with "
            "the same model, flags and capture results, or the ranks' "
            "collective sequences diverge."
        )


def tp_ready(channel) -> None:
    """The last startup round: no rank serves or follows until all are ready."""
    channel.barrier(_READY_TAG)


class TpPublishingForward:
    """Rank 0's forward callback under TP: publish each step, then run it.

    It publishes the exact dicts the serve bridge built, before the forward,
    so every follower issues the same collectives in the same order. A publish
    failure counts as a forward crash (the same degraded counters) and then
    propagates: a forward without the followers would hang in its first
    collective.
    """

    def __init__(self, inner, channel):
        self._inner = inner
        self._channel = channel
        self._step = 0
        self._sp_dict = None
        self._params = b""

    def __call__(self, batch, sp_dict, output_token_ids):
        # The bridge builds a new sp_dict only when the cohort's params change
        # (forward_bridge.cpp), so the same object means the same params.
        if sp_dict is not self._sp_dict:
            self._params = json.dumps(sp_dict, sort_keys=True).encode()
            self._sp_dict = sp_dict
        self._step += 1
        # S1 of the V4 TP prefill/decode schedule: the publish
        # round (serialise the frame, wait for every follower's ack) sits on
        # the critical path of every step. `tp_publish` times it under
        # TND_STEP_PROFILE=1 so the step profile says what it costs before
        # anything is moved off the path.
        from tnd.step_profile import STEP_PROFILE
        try:
            with STEP_PROFILE.timed("tp_publish", int(batch.get("num_reqs", 0) or 0)):
                self._channel.publish(self._step, CONTROL_STEP, batch, self._params)
        except Exception as exc:
            record = getattr(self._inner, "record_crash", None)
            if record is not None:
                record(batch, exc)
            raise
        return self._inner(batch, sp_dict, output_token_ids)

    def degraded_stats(self):
        return self._inner.degraded_stats()

    def publish_stop(self) -> None:
        self._channel.publish(self._step + 1, CONTROL_STOP, None, b"",
                              _STOP_DEADLINE_MS)


def tp_wrap_forward_cb(forward_cb, channel):
    """Rank 0's serving callback: publishing under TP, unchanged without."""
    if channel is None:
        return forward_cb
    return TpPublishingForward(forward_cb, channel)


def tp_stop_followers(forward_cb, *, serve_thread_alive: bool,
                      server_failed: bool) -> bool:
    """Rank 0, after joining the serve thread: send followers the stop frame.

    Sent only when the driver thread has exited, so no step can come after
    it, and when the engine did not fail: a failed forward can leave
    followers inside a collective, where they cannot read a frame. In both
    other cases followers end when this process exits and resets their
    connection. Never raises, so rank 0's exit status never depends on the
    followers. Returns whether every follower received the frame.
    """
    publish_stop = getattr(forward_cb, "publish_stop", None)
    if publish_stop is None:
        return False
    if serve_thread_alive:
        logger.warning(
            "TP: the serve thread is still running, so no stop frame is sent; "
            "followers end when this process exits")
        return False
    if server_failed:
        logger.warning(
            "TP: the engine failed, so no stop frame is sent; followers end "
            "when this process exits")
        return False
    try:
        publish_stop()
    except Exception:  # noqa: BLE001 — must not change rank 0's exit status
        logger.exception(
            "TP: the stop frame was not delivered; followers end when this "
            "process exits")
        return False
    logger.info("TP: every follower received the stop frame")
    return True


class TpTokenCheck:
    """Follower-side proof that every rank computes the same thing.

    A follower keeps the token it sampled for each greedy or seeded row. When
    the next frame shows that request as a decode row, the row's input token
    is the one rank 0 sampled, and the two must be equal: every rank samples
    from the same all-gathered logits. Unseeded random rows are skipped (each
    process has its own RNG stream), and so are rows that come back as
    another prefill chunk (a partial prefill's token is discarded).
    """

    def __init__(self):
        self.compared = 0
        self.mismatched = 0
        self._pending: dict[int, int] = {}

    def observe(self, batch: dict, sp_dict: dict, out: dict) -> None:
        req_ids = batch["req_ids"]
        qsl = batch["query_start_loc"]
        tokens = batch["token_ids"]
        pending, self._pending = self._pending, {}
        # BatchAssembler puts decode rows first (batch_assembler.cpp).
        for r in range(int(batch["num_decodes"])):
            rid = int(req_ids[r])
            want = pending.get(rid)
            if want is None:
                continue
            got = int(tokens[int(qsl[r])])
            self.compared += 1
            if got != want:
                self.mismatched += 1
                if self.mismatched <= 10:
                    logger.error(
                        "[TND-TP-FOLLOW] token mismatch: request %d, rank 0 "
                        "sampled %d, this rank sampled %d", rid, got, want)
        n = int(batch["num_reqs"])
        greedy = float(sp_dict.get("temperature", 1.0)) == 0.0
        # A mixed step carries each row's temperature; sp_dict holds row 0's.
        temps = batch.get("temperature")
        greedy_rids = set()
        if temps is not None:
            greedy_rids = {int(req_ids[r]) for r in range(n) if float(temps[r]) == 0.0}
        seeds = batch.get("seeds")
        seeded = set()
        if seeds is not None:
            seeded = {int(req_ids[r]) for r in range(n) if int(seeds[r]) >= 0}
        for rid, tok in zip(out["req_ids"], out["tokens"]):
            rid = int(rid)
            row_greedy = (rid in greedy_rids) if temps is not None else greedy
            if row_greedy or rid in seeded:
                self._pending[rid] = int(tok)

    def summary(self) -> str:
        return f"[TND-TP-FOLLOW] compared={self.compared} mismatched={self.mismatched}"


def tp_follower_check_from_env():
    """The token check when TND_TP_FOLLOWER_CHECK=1, else None (the default)."""
    if os.environ.get("TND_TP_FOLLOWER_CHECK", "0") == "1":
        return TpTokenCheck()
    return None


def tp_follow(forward_cb, channel, *, check=None) -> int:
    """Ranks > 0: replay rank 0's steps until its stop frame; return the count.

    Each step is rank 0's batch and sampling dicts, rebuilt key for key and run
    through the same forward callback rank 0 uses. The result is dropped: only
    rank 0's sampled tokens reach the scheduler, and they come back as the
    next frame's input tokens. Raises on rank 0's error frame, on a lost
    connection (rank 0 died), and on a forward failure.
    """
    steps = 0
    params, sp_dict = None, None
    while True:
        control, batch, raw = channel.follow(steps + 1)
        if control == CONTROL_STOP:
            return steps
        _expect_control(control, CONTROL_STEP, steps + 1)
        steps += 1
        if raw != params:
            params, sp_dict = raw, json.loads(raw)
        out = forward_cb(batch, sp_dict, None)
        if check is not None:
            check.observe(batch, sp_dict, out)


def tp_ignore_stop_signals() -> dict:
    """Followers: record SIGTERM/SIGINT instead of exiting on them.

    The launcher signals every rank at once. A follower that left early would
    hang rank 0's last step in a collective; it exits on rank 0's stop frame,
    or when rank 0's exit resets the connection. Main thread only.
    """
    import signal

    received: dict = {}

    def _record(signum, _frame):
        received["sig"] = signum

    signal.signal(signal.SIGTERM, _record)
    signal.signal(signal.SIGINT, _record)
    return received


def tp_follower_main(channel, forward_cb, *, hello_values: dict,
                     max_batch_size: int, num_gpu_blocks: int, report,
                     teardown, check=None) -> int:
    """A follower's serving life after startup; returns the steps replayed.

    Order: hello check, ready, replay until the stop frame, then ``report``
    (the degraded line and the token check) and ``teardown`` — both also on
    failure, after which the error propagates and the process exits non-zero.
    """
    received = tp_ignore_stop_signals()
    try:
        tp_check_hello(channel, hello_values, max_batch_size=max_batch_size,
                       num_gpu_blocks=num_gpu_blocks)
        tp_ready(channel)
        logger.info("TP follower ready: replaying rank 0's steps")
        steps = tp_follow(forward_cb, channel, check=check)
    finally:
        report()
        if check is not None:
            print(check.summary(), flush=True)
        teardown()
    logger.info(
        "TP follower stopped cleanly after %d step(s)%s", steps,
        " (a stop signal arrived first and was held)" if received else "")
    return steps

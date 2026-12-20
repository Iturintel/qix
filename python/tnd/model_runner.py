"""Generation model runner: forward pass + sampling for the generation API.

The C++ EngineCore handles scheduling and batch assembly. This module handles
the GPU forward pass using the batch metadata from C++ and the eager / CUDA-
graph dispatch for text generation. Embedding requests are handled by
``EmbeddingModelRunner`` in ``tnd.embedding.runner``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types
from typing import TYPE_CHECKING

import numpy as np
import torch

from tnd._ep_runner import (
    ep_wiring_requested, group_prefills, maybe_attach_ep_dispatcher,
    maybe_attach_expert_load, plan_from_batch,
)
from tnd._ep_ledger import LEDGER as _EP_LEDGER
from tnd.config import ep_world_size
from tnd.model_runner_memlog import log_gpu_memory
from tnd.model_runner_torch_profile import (
    DECODE_LABEL, PROMPT_LABEL, TorchStepProfile, step_kind as _tp_kind,
)
from tnd.batch_validation import validate_batch_indices
from tnd._tp_runner import (
    maybe_attach_tp_group,
    maybe_open_tp_batch_channel,
    tp_capture_barrier,
    tp_capture_rendezvous,
)


def _tp_capture_barrier_for(runner):
    """Per-bucket capture barrier bound to this runner, or None when TP is off.

    Returning None (not a no-op lambda) keeps the single-process capture loop
    free of any per-bucket call at all."""
    if getattr(runner, "_tp_batch_channel", None) is None:
        return None
    return lambda bucket: tp_capture_barrier(runner, bucket)


# The tags of the barrier before the decode graph warmup (`_ep_warmup_barrier`):
# this rank warms up, or it skips the warmup (no graph runner, or
# TND_DISABLE_GRAPH_WARMUP=1). Ranks that disagree raise on every rank.
_EP_BARRIER_DECODE_WARMUP = 0x7E01
_EP_BARRIER_NO_WARMUP = 0x7E00


def _ep_warmup_barrier(runner, tag: int) -> None:
    """Host barrier over the runner's EP group before a graph warmup; nothing
    when there is no peer (one process, or an EP group of one rank).

    (4x B300, EP 4, ``TND_V4_FFN=mega``): rank 1 entered the
    decode warmup 62-82 s before its peers, DeepGEMM's MegaMoE kernel logged
    "grid sync timeout" and trapped, and the server died at start-up. Retry
    died the same way with the ranks 4-30 s apart."""
    from tnd._ep_load_agree import agree_barrier, runner_exchange
    exchange = runner_exchange(runner)
    if exchange is None:
        return
    agree_barrier(exchange, tag, getattr(runner, "device", "cpu"))
from tnd.cuda_graph import (
    CUDAGraphRunner,
    ROW_SAMPLING_COHORT,
    _cuda_graph_buffers_available,
    convoy_attached,
    decode_graph_buckets,
)
from tnd.kv_cache import MLAPagedKVCache
from tnd.model_runner_base import BaseModelRunner
from tnd.sampler import RowSampling, Sampler, SamplingParams
from tnd.step_profile import STEP_PROFILE, prompt_shape, step_kind
from tnd.sync_trace import STEP_CPROFILE, SYNC_TRACE
from tnd import step_hooks as _step_hooks
from tnd.step_profile import trace_marks as _trace_marks

#: `GenerationModelRunner._release_for_prompt_step`: ``TND_RELEASE_BEFORE_PROMPT=0`` keeps the
#: allocator's cache across prompt steps (an A/B override, not a default).
_RELEASE_BEFORE_PROMPT = os.environ.get("TND_RELEASE_BEFORE_PROMPT", "1") != "0"
#: ``TND_RELEASE_REUSE_CACHE=0``: release before every prompt step free memory cannot carry,
#: even when the cache holds a step at least as large (`_prompt_cache_covers`); an A/B
#: override of the 2026-11-24 rule, not a default.
_RELEASE_REUSE_CACHE = os.environ.get("TND_RELEASE_REUSE_CACHE", "1") != "0"

# The host tier's stall watchdog (tnd.kv_host_tier.diag_mark, TND_KV_HOST_DIAG=1):
# the step thread's phase on the async path. Off: one bool test per call.
_KV_DIAG = os.environ.get("TND_KV_HOST_DIAG", "") == "1"


def _kv_diag_mark(phase: str, info: str = "") -> None:
    if _KV_DIAG:
        from tnd.kv_host_tier import diag_mark
        diag_mark(phase, info)

_SYNC_DEBUG = os.environ.get("TND_SYNC_DEBUG", "0") == "1"
from tnd import graph_family
from tnd.graph_fit import GRAPH_HITS
from tnd import _cuda_ops as _cops

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_NO_MISSED_ROWS: frozenset = frozenset()   # `_copy_state_checkpoints`: no restore missed


def _grammar_active(batch, sampling_params) -> bool:
    """True when some row of this step has a grammar mask.

    The C++ assembler counts the rows a grammar wrote (``grammar_rows``); every other row's mask
    is all ones. Its count covers every grammar kind (json_schema, regex, json_object, EBNF).
    A batch without the key (a caller that builds its own dict) falls back to
    ``grammar_requested``, the one params-side rule (#1053)."""
    rows = batch.get("grammar_rows") if hasattr(batch, "get") else None
    if rows is not None:
        return int(rows) > 0
    return grammar_requested(sampling_params)


def seed_inputs(batch, sampling_params):
    """Where the seed for this step comes from, and whether there is one at all.

    The C++ server hands up a ``[num_reqs]`` ``seeds`` array on EVERY non-empty
    step, all-``-1`` included. So an absent key means "no server-side row
    information", which in practice means the in-process engine -- it has no
    batch-level seeds key and one seed per cohort is true there by construction.
    Reading only ``sampling_params.seed`` missed every row but the cohort
    opener's, which is the defect this pair of values exists to close.

    ``want_seed`` gates the CUDA-graph path (the captured graph samples with
    unseeded multinomial), so it must be true whenever a row in this batch asked
    for a seed -- otherwise the batch would replay a graph and silently ignore it.

    WHEN THE ARRAY EXISTS IT IS AUTHORITATIVE, and the cohort scalar is not
    consulted at all. Two reasons, and the first was a live defect:

    * ``sampling_params.seed`` is the cohort OPENER's seed and it survives for
      the cohort's whole life. Reading it as a fallback meant an all-unseeded
      step of a cohort some seeded request had opened was sampled with that
      request's seed -- measured on an A100, and the reason the failure depended
      on which request arrived first.
    * An all-``-1`` array with a non-None scalar must NOT set ``want_seed``.
      Nothing in that batch needs a seed, and setting it would throw away CUDA
      graphs for every remaining step of the cohort.

    The scalar is therefore reached only when there is no array at all, which on
    the server path never happens and on the in-process engine path always does
    -- and there one seed per cohort is true by construction.

    Returns:
        ``(row_seeds, want_seed)`` -- the per-row array or None, and whether the
        seeded Gumbel path must run.
    """
    row_seeds = batch.get("seeds") if batch is not None else None
    if row_seeds is not None:
        want_seed = bool((np.asarray(row_seeds, dtype=np.int64) >= 0).any())
    else:
        want_seed = getattr(sampling_params, "seed", None) is not None
    return row_seeds, want_seed


_thread_device = threading.local()


def grammar_requested(sampling_params) -> bool:
    """True iff the step's params ask for any grammar: `json_schema`, `regex`, `json_object` or
    `grammar`, the four fields `LLM._compile_grammar` compiles (llm.py). The eager grammar penalty
    and the decode graph's bitmask copy both gate on it; a test of fewer fields leaves a
    `json_object` or `grammar` request unmasked."""
    return bool(
        getattr(sampling_params, "json_schema", None)
        or getattr(sampling_params, "regex", None)
        or getattr(sampling_params, "json_object", False)
        or getattr(sampling_params, "grammar", None)
    )


def select_sampled_logits(logits, sample_indices, num_tokens: int, num_reqs: int,
                          sampled_rows_only: bool = False):
    """The ``[num_reqs, vocab]`` rows the sampler reads from a model's output.

    A model's output is either one row per token (``[num_tokens, vocab]``, or more
    rows when a graph pads it), read at ``sample_indices``, or -- when the model was
    asked for ``sampled_rows_only`` and the step has a multi-token row -- one row per
    request in batch order (``[num_reqs, vocab]``, fewer rows than tokens), read as it
    is. Fewer rows than tokens without the request is a model bug, so it raises
    rather than sample the wrong rows.

    THE CONTRACT both sides keep: row i of the short result is row ``sample_indices[i]``
    of the full one, request i's last token (`csrc/core/batch_assembler.cpp`,
    ``sample_indices[row] = end - 1``). An MTP verify request is no exception: its
    row is its draft row. DeepSeek-V4 writes it through `_out_last` /
    `_SpecSegments.last_rows`; its accept decision comes from `take_spec_accept`, not
    from the logits, so no other row of a verify request is read.

    WHY (V4 cold-TTFT work, 2026-11-22): DeepSeek-V4's one-GPU forward wrote
    one row per sequence into a ``[num_tokens, vocab]`` buffer: 3.97 GiB at a
    16,512-row step on V4-Flash, held by every prompt step's transient and so taken
    from the KV pool.

    A step of one token per request (``num_tokens == num_reqs``: every decode step) samples
    rows ``0 .. num_reqs - 1`` in order, so it reads them as a view: the gather copied the
    whole ``[rows, vocab]`` block between two decode graphs (10.0 us at 128 rows of V4-Flash
    on 1x B200, nsys 2026-11-23)."""
    if int(num_tokens) == int(num_reqs) and int(logits.shape[0]) >= int(num_reqs):
        return logits[:num_reqs]
    if int(logits.shape[0]) >= int(num_tokens):
        return logits[sample_indices]
    if not sampled_rows_only or int(logits.shape[0]) < int(num_reqs):
        raise RuntimeError(
            f"the model returned {int(logits.shape[0])} logits rows for {int(num_tokens)} tokens "
            f"and {int(num_reqs)} requests (sampled_rows_only={bool(sampled_rows_only)})")
    return logits[:num_reqs]


def owns_prompt_row(batch: dict) -> bool:
    """Does this rank's batch carry a real multi-token row?

    A convoy pad row is not one: on a step where only a peer prefills, this
    rank's batch is padded to T_group with prefill-shaped rows and reports
    ``num_prefills > 0`` (in one benchmark run the ``_decode`` and
    ``_group_prefill`` populations were disjoint on every rank). Host arrays
    only."""
    n = int(batch.get("num_reqs", 0) or 0)
    if n <= 0:
        return False
    lens = np.diff(np.asarray(batch["query_start_loc"][:n + 1]))
    plan = plan_from_batch(batch)
    pads = [i for i in (plan.pad_rows if plan is not None else ()) if 0 <= i < n]
    if pads:
        lens = np.delete(lens, pads)
    return bool((lens > 1).any())


def pinned_inputs_on() -> bool:
    """``TND_RUNNER_PINNED_INPUTS=1``: every eager step input reaches the device
    from pinned memory (`GenerationModelRunner._h2d_long`). Read per call."""
    return os.environ.get("TND_RUNNER_PINNED_INPUTS", "0") == "1"


#: CUDA copies a pageable host buffer of up to 64 KiB through a staging buffer and
#: returns at once; a larger one may wait for the stream to drain first.
PINNED_FROM_BYTES = 64 * 1024


#: Block-table columns a narrow upload rounds to (`narrow_bt_cols`).
NARROW_BT_ROUND = 32


def narrow_bt_cols(max_seq_len: int, block_size: int, cols: int) -> int:
    """The block-table columns a pure-decode step reads, rounded up: every row's blocks up
    to its last token (``max_seq_len`` tokens is the longest row) plus one block, rounded up
    to `NARROW_BT_ROUND`, never more than the table's ``cols``. A ``max_seq_len`` of 0 (no
    bound known) means every column."""
    if max_seq_len <= 0 or block_size <= 0:
        return int(cols)
    need = -(-int(max_seq_len) // int(block_size)) + 1
    need = -(-need // NARROW_BT_ROUND) * NARROW_BT_ROUND
    return int(min(int(cols), need))


def narrow_bt_on(model, env=None) -> bool:
    """Whether a pure-decode step uploads only the block-table columns it reads
    (`GenerationModelRunner._h2d_block_table`). The model must say its decode reads no
    column past a row's last block except under a mask (``narrow_block_table_ok``; V4:
    `V4ForCausalLM`), which the block manager's own contract already assumes: it leaves a
    row's tail columns stale (`BlockManager::write_block_table_row`). Models without the
    attribute keep the full upload. ``TND_RUNNER_NARROW_BT=0`` turns it off."""
    env = os.environ if env is None else env
    if env.get("TND_RUNNER_NARROW_BT", "1") == "0":
        return False
    return bool(getattr(model, "narrow_block_table_ok", False))


def graph_block_table_cols(model, seq_lens, block_size: int, cols: int, env=None):
    """The block-table columns the decode graph's `populate` copies this step, or None for all.

    The same rule as `_h2d_block_table`: a model that `narrow_bt_on` accepts copies the columns
    up to its longest row's last block (`narrow_bt_cols`). The device table keeps what earlier
    steps wrote past them. None when the model keeps the full copy, there are no rows, or every
    column is read, so the full-width path and its callers stay as they were.
    """
    if not narrow_bt_on(model, env) or len(seq_lens) == 0:
        return None
    need = narrow_bt_cols(int(np.max(seq_lens)), int(block_size), int(cols))
    return need if need < int(cols) else None


def pinned_for(nbytes: int) -> bool:
    """Whether `GenerationModelRunner._h2d_long` copies an input of ``nbytes`` from
    pinned memory. ``TND_RUNNER_PINNED_INPUTS=1``: always; ``=0``: never (the A/B
    arm); unset: from `PINNED_FROM_BYTES` up.

    Why the size rule is the default: at 128 decode rows the block table is
    ``[128, 7,158]`` int32, 3,664,896 bytes. From pageable memory its copy held the
    host 21.5 ms, until the step in flight ended; the host then issued the rest of
    the launch and the 1.4 ms graph launch while the GPU waited, 2.3 ms of idle a
    step (nsys, 1x B200, V4-Flash, 2026-11-22). Read per call."""
    v = os.environ.get("TND_RUNNER_PINNED_INPUTS")
    if v == "1":
        return True
    if v == "0":
        return False
    return int(nbytes) >= PINNED_FROM_BYTES


#: `GenerationModelRunner._h2d_packed`: every part of the one input buffer starts at a
#: multiple of this many int64 elements (512 bytes, the caching allocator's alignment).
_PACK_ALIGN = 64


def packed_inputs_on() -> bool:
    """``TND_RUNNER_PACKED_INPUTS=1``: the eager step's int inputs reach the device in
    one pinned copy (`GenerationModelRunner._h2d_packed`). Off by default: on one
    B200 the served 4-row V4-Flash step measured 8.823 ms without it and 8.850 ms
    with it (host launch 1.054 -> 0.981 ms, off the critical path), a neutral result
    (1x B200, 2026-11-22). Read per call."""
    return os.environ.get("TND_RUNNER_PACKED_INPUTS", "0") == "1"


def _pin_thread_device(device) -> None:
    """Make this thread's current CUDA device the runner's device.

    ``torch.cuda.set_device`` is thread-local state, so a runner whose weights
    live on ``cuda:N`` is still served by a thread whose current device is
    ``cuda:0`` unless somebody says otherwise. Every implicit device decision
    torch makes -- a kernel launch, a ``torch.empty`` with no ``device=``, a
    stream -- reads the CURRENT device, not the tensors it was handed.

    Idempotent per thread, and the repeat path is one attribute load and a
    compare: the same ``static bool`` shape the C++ core's engage markers use,
    because this runs once per forward.

    A non-CUDA device (``cpu``, or a build without CUDA) is a no-op rather than
    an error -- the CPU test path calls ``forward`` too.
    """
    if getattr(_thread_device, "pinned", None) == device:
        return
    try:
        if not torch.cuda.is_available():
            return
        dev = torch.device(device)
        if dev.type != "cuda":
            return
        target = device
        if dev.index is None:
            # ``"cuda"`` with no index (the `LLM` API's default) means the
            # current device; ``set_device`` itself refuses an index-less
            # device, and before 2026-09-16 that refusal was caught, warned
            # and -- with no memo written -- repeated on every forward
            # (1,061 warnings in a GSM8K-200 run). An indexed device is
            # passed through untouched.
            target = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(target)
    except Exception as exc:  # noqa: BLE001 — never fail a forward over this
        logger.warning("could not pin thread to device %s: %s", device, exc)
        _thread_device.pinned = device          # warn once per thread, not per forward
        return
    _thread_device.pinned = device


def row_seeds_tensor(row_seeds, sampling_params, n_rows: int, device):
    """The seed tensor and the mask saying which rows it actually applies to.

    The per-row array wins whenever the C++ server supplied one. Broadcasting a
    single scalar across the batch was the defect: ``sampling_params.seed`` comes
    from the cohort, which is the FIRST admitted request's params, so concurrent
    rows that asked for distinct seeds all received the opener's. Nothing
    downstream could notice -- ``sampler._murmur_hash32`` takes no row
    identifier, so two rows sharing a seed at the same token position draw a
    byte-identical Gumbel vector, and the output is still a valid sample.

    A row that asked for NO seed must not be given one either. `seed` is out of
    the cohort key, so a seeded and an unseeded request share a batch, and
    standing the cohort's seed in for the unseeded row -- or leaving the -1
    sentinel there, which is a perfectly valid int64 seed -- makes that row
    deterministic on a stream it never chose. Worse, every unseeded row across
    the fleet handed the same stand-in draws the identical Gumbel vector, so
    independent requests stop being independent. Those rows are reported in the
    mask instead and the sampler draws them unseeded.

    The scalar path remains for the in-process engine, where one seed per cohort
    is true by construction.

    Args:
        row_seeds: ``[num_reqs]`` per-row seeds from the batch dict, or None.
            Values below zero mean that row asked for no seed.
        sampling_params: the cohort's params, used only for the scalar fallback.
        n_rows: rows actually being sampled this step.
        device: where the sampler wants the tensor.

    Returns:
        ``(seeds, seed_mask)``. ``seeds`` is None when no sampled row asked for
        one, which sends the whole batch down the unseeded path. ``seed_mask`` is
        None when EVERY sampled row is seeded -- the fully-seeded fast path, no
        second draw. Both are decided from the host-side array, so identifying a
        mixed batch costs no device synchronisation.
    """
    scalar = getattr(sampling_params, "seed", None)
    if row_seeds is None:
        if scalar is None:
            raise ValueError(
                "row_seeds_tensor called with neither a per-row array nor a "
                "cohort seed; the caller must gate on want_seed"
            )
        return (
            torch.full((n_rows,), int(scalar), dtype=torch.int64, device=device),
            None,
        )
    arr = np.asarray(row_seeds, dtype=np.int64)[:n_rows]
    if arr.shape[0] < n_rows:
        raise ValueError(
            f"row_seeds has {arr.shape[0]} entries but {n_rows} rows are being "
            "sampled; a short array would silently seed the tail wrongly"
        )
    seeded = arr >= 0
    if not seeded.any():
        # The seeded rows were all outside the sampled slice. Nothing here asked
        # for a seed, so nothing here may be seeded.
        return None, None
    if seeded.all():
        return torch.as_tensor(arr, dtype=torch.int64).to(device, non_blocking=True), None
    return (
        torch.as_tensor(arr, dtype=torch.int64).to(device, non_blocking=True),
        torch.as_tensor(seeded).to(device, non_blocking=True),
    )



def decode_graph_cohort(sampling_params, output_token_ids):
    """Which captured decode graph a step may replay: ``(is_greedy, cohort)``.

    ``is_greedy`` selects the captured argmax graph. ``cohort`` is the
    ``(T, top_p, top_k, min_p)`` key of a captured sampling graph
    (``CUDAGraphRunner._capture_sampling``), or None. Both False/None means
    the step runs eager.

    The gate must match what the eager ``Sampler.sample`` does, no stricter:

    - At temperature 0 the sampler takes the argmax. top_p, top_k and min_p
      cannot change it, so they do not block the greedy graph.
    - Penalties (rep/freq/pres) need each row's output history, which a
      static graph cannot hold, so an applied penalty forces eager (A1). The
      sampler applies them only when ``output_token_ids`` is given. tnd_serve
      never gives it (forward_bridge.cpp passes None until history is threaded
      through the C++ server), so there a penalty is a no-op on both paths
      and must not force eager. Qwen2.5's generation_config.json
      (repetition_penalty=1.05, top_p=0.8, top_k=20, applied by
      ``--generation-config auto``) made every greedy decode step eager:
      c1 ITL 17.1 ms against 7.5 ms graphed, H100, deb 4.8.1.run1032.
    """
    sp = sampling_params
    no_penalties = output_token_ids is None or not sp.penalties_active
    if not no_penalties:
        return False, None
    if sp.temperature == 0:
        return True, None
    if sp.temperature < 0:
        # Eager sampling skips scaling at temperature <= 0 (sampler.py guards
        # `> 0`), so a negative temperature must not form a captured cohort:
        # the captured graph would divide logits by the negative value and
        # sample from the sign-inverted distribution. Run eager instead.
        return False, None
    # min_p (A2) is baked into the captured graph, so it MUST be part of the
    # cohort key or two min_p values would reuse one wrong graph.
    return False, (float(sp.temperature), float(sp.top_p), int(sp.top_k),
                   float(sp.min_p))


# The per-row sampling keys the C++ serve bridge publishes on every non-empty
# step (csrc/server/forward_bridge.cpp fill_batch_dict). Every per-row slicer
# of a batch dict must carry them, together with `seeds` and `ignore_eos`.
ROW_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p")
# `row_shift_from_carry` is present only on an async verify step
# (the async loop under MTP, serve.async_spec_choice); A4 reads it.
PER_ROW_BATCH_KEYS = (("seeds",) + ROW_SAMPLING_KEYS
                      + ("ignore_eos", "row_token_in_flight", "spec_slots",
                         "row_shift_from_carry"))


#: The batch key `GenerationModelRunner.forward_launch` sets on an async verify
#: step: the model writes the shift carry after the forward
#: (the async MTP loop's reserve-for-accept). The sync `forward` never
#: sets it, so a sync step writes no carry and moves no row.
SPEC_WRITE_CARRY = "spec_write_carry"
#: Set beside `SPEC_WRITE_CARRY`: the async slot of the step (0 or 1). The model
#: queues its select-fault copy into that slot's own pinned buffer, which
#: `forward_collect(slot)` checks once the step's event has passed (plan-2026-11-15
#: §5, "The select-fault read"; phase A5).
SPEC_ASYNC_SLOT = "spec_async_slot"


def spec_carry_host(batch, num_reqs: int):
    """``(write, row_shift_from_carry)`` for a step that carries
    `SPEC_WRITE_CARRY`, else None. ``row_shift_from_carry`` is the assembler's
    host uint8 ``[num_reqs]`` (1 for a verify row behind a verify frame), or None
    when the batch has none. Host only; the model copies what it needs."""
    if not batch.get(SPEC_WRITE_CARRY):
        return None
    rows = batch.get("row_shift_from_carry")
    return True, (None if rows is None else np.asarray(rows)[:num_reqs])


def spec_slots_host(batch, num_reqs: int, slot_space: int):
    """This step's rows of the model's speculative state, host int32 ``[num_reqs]``
    (None for an empty step).

    The C++ scheduler gives every running request that drafts a slot in
    ``[0, max_num_seqs)`` and the batch carries it per row (``spec_slots``).
    A row with no slot (-1: a request that does not draft, an EP convoy pad
    row) takes the trash row, ``slot_space``, which nothing reads. A batch
    without the key has no scheduled request behind its rows (the startup
    memory probe's synthetic prompts; a TP follower's rebuilt dict, and
    speculation is refused under TP), so every row takes the trash row.

    Any other value outside ``[0, slot_space)`` raises here, on the host,
    before a kernel indexes the GPU arrays with it: on the GPU the same index
    is a device-side assert that poisons the CUDA context. The array is
    already on the host, so the check costs no device sync.
    """
    if not num_reqs:
        return None
    s = None if batch is None else batch.get("spec_slots")
    if s is None:
        return np.full(num_reqs, slot_space, dtype=np.int32)
    s = np.asarray(s)[:num_reqs].astype(np.int32)
    bad = (s < -1) | (s >= slot_space)
    if bad.any():
        raise ValueError(
            f"spec_slots {s[bad][:8].tolist()} lie outside the model's slot space "
            f"[0, {slot_space}) (-1 = no slot); the scheduler hands out slots below "
            f"max_num_seqs, so the engine and the model disagree on max_num_seqs")
    return np.where(s < 0, np.int32(slot_space), s).astype(np.int32)


def check_in_flight_rows(rows, flat, slots, query_start_loc, num_reqs: int) -> None:
    """Raise on the host when a step's in-flight rows would index outside the step.

    An in-flight row (``row_token_in_flight``) reads its input token from the last-token
    store at its request index (``slots``) and writes it into the step's token ids at its
    query start (``flat``), one `index_copy_` on the device. A bad index there is a
    device-side assert that poisons the CUDA context and kills the server, and the
    traceback names a later CUDA call, not the copy (1x H200, Qwen3.6-35B-A3B
    , `index_copy_: index out of bounds`). The arrays are on
    the host already, so the check costs no device sync: a few compares over at most
    ``num_reqs`` values. ``rows`` are the batch rows of ``flat`` and ``slots``."""
    qsl = np.asarray(query_start_loc).reshape(-1)
    if qsl.shape[0] < num_reqs + 1:
        raise RuntimeError(
            f"in-flight rows: query_start_loc has {qsl.shape[0]} entries for {num_reqs} rows")
    qsl = qsl[:num_reqs + 1].astype(np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    flat = np.asarray(flat, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    num_tokens = int(qsl[-1])
    bad = ((flat < 0) | (flat >= num_tokens) | (qsl[rows + 1] <= qsl[rows]) | (slots < 0))
    if bad.any():
        raise RuntimeError(
            f"in-flight rows {rows[bad][:8].tolist()} would index outside the step: token "
            f"positions {flat[bad][:8].tolist()} of {num_tokens} tokens, request indices "
            f"{slots[bad][:8].tolist()}, row lengths "
            f"{(qsl[rows + 1] - qsl[rows])[bad][:8].tolist()} ({int(bad.sum())} of "
            f"{rows.shape[0]} in-flight rows, {num_reqs} rows in the step)")


def _decode_graph_miss(runner_ok, num_prefills, num_decodes, max_batch, ctx_ok, plan_eager,
                       graphs_skipped, num_tokens, no_fi_graph, no_mla_graph, logprobs,
                       seeded, verify, ep_convoy, use_graph, cohort_ok) -> str:
    """The first reason a step's decode rows did not replay a captured graph.

    Mirrors the ``use_graph`` conjunction in ``_forward_impl``, in its order, so a
    mixed step's GRAPH_HITS record can say ``decode:<why>`` and not "unattributed".
    """
    if not runner_ok:
        return "no_graph_runner"
    if num_prefills != 0 or num_decodes <= 0:
        return "no_decode_rows"
    if num_decodes > max_batch:
        return "past_max_batch"
    if not ctx_ok:
        return "plan_eager" if plan_eager else "past_context_bucket"
    if graphs_skipped:
        return "model_owns_graphs"
    if num_tokens != num_decodes:
        return "verify_rows"
    if no_fi_graph or no_mla_graph:
        return "no_attention_graph"
    if logprobs:
        return "logprobs"
    if seeded:
        return "seeded"
    if verify:
        return "spec_verify"
    if ep_convoy:
        return "ep_convoy"
    if use_graph and not cohort_ok:
        return "sampling_cohort"
    return "replay_failed" if use_graph else "model_eager"


def row_sampling_inputs(batch):
    """The step's per-row sampling arrays when its rows DIFFER, else None.

    The C++ server batches requests with different sampling settings and sets
    ``sampling_uniform`` to 0 when they differ (forward_bridge.h RowSampling).
    Then the step's ``SamplingParams`` holds only row 0's settings, and each
    row must be sampled with its own. A uniform step, an in-process engine
    batch (no per-row keys) or a missing batch returns None: the scalar path
    is right for all three.
    """
    if batch is None or batch.get("temperature") is None:
        return None
    if int(batch.get("sampling_uniform", 1)) != 0:
        return None
    return {k: batch[k] for k in ROW_SAMPLING_KEYS}


def mixed_graph_cohort(rows_cpu, num_reqs: int):
    """``(is_greedy, cohort)`` for a MIXED step, like ``decode_graph_cohort``.

    Every row greedy (temperature 0, whatever its other settings) replays the
    captured argmax graph: top_p, top_k and min_p cannot change an argmax.
    Otherwise the step replays the per-row sampling graph, which reads each
    row's settings from static buffers, so new settings never force a
    recapture. Penalties are not a case here: the serve path that produces
    mixed steps never sends a penalty history.
    """
    temp = np.asarray(rows_cpu["temperature"], dtype=np.float32)[:num_reqs]
    if bool((temp == 0.0).all()):
        return True, None
    return False, ROW_SAMPLING_COHORT


class LogitRows:
    """The token rows a step runs ``lm_head`` on, and where each request's sampled row lands.

    ``gather``: flat token rows for ``model(sample_indices=...)``, in the order the model
    returns them. A request takes one row, ``sample_indices[i]``. A speculative verify
    request takes every row of its window, because verify compares the target's argmax at
    each of its K+1 positions.

    ``sample_rows``: the row of the returned logits that request ``i`` samples from. None
    when every request takes one row, so the returned logits already are the sampled rows.

    ``verify_lo`` / ``verify_hi``: the span of each request's rows in the returned logits.
    """

    __slots__ = ("gather", "sample_rows", "verify_lo", "verify_hi")

    def __init__(self, sample_indices, query_start_loc, verify_mask=None):
        si = np.asarray(sample_indices, dtype=np.int64)
        if verify_mask is None:
            self.gather, self.sample_rows = si, None
            self.verify_lo = self.verify_hi = None
            return
        qsl = np.asarray(query_start_loc, dtype=np.int64)
        counts = np.where(verify_mask, qsl[1:] - qsl[:-1], 1)
        end = np.cumsum(counts)
        start = end - counts
        # request i's rows are flat rows first[i] .. first[i] + counts[i] - 1
        first = np.where(verify_mask, qsl[:-1], si)
        self.gather = np.repeat(first - start, counts) + np.arange(int(end[-1]))
        # a verify request samples the row `sample_indices` names inside its window
        self.sample_rows = start + np.where(verify_mask, si - qsl[:-1], 0)
        self.verify_lo, self.verify_hi = start, end


def _copy_per_row_keys(batch: dict, sub: dict, lo: int, hi: int) -> None:
    """Carry the per-row sampling keys of rows [lo, hi) into a sub-batch.

    Without this a sliced step loses ``seeds`` and the sampling arrays, and
    ``seed_inputs`` falls back to the scalar seed: on a mixed decode+prefill
    step the per-row seed fix silently did not apply. ``sampling_uniform``
    is copied as is; a sub-batch of a mixed step may be uniform, and sampling
    it per row gives the same result as the scalar path would.
    """
    for key in PER_ROW_BATCH_KEYS:
        arr = batch.get(key)
        if arr is not None:
            sub[key] = arr[lo:hi]
    if "sampling_uniform" in batch:
        sub["sampling_uniform"] = batch["sampling_uniform"]


#: The per-row speculative keys `GenerationModelRunner._spec_verify_mask` reads.
SPEC_ROW_KEYS = ("spec_k", "is_spec_verify")


def _copy_spec_keys(batch: dict, sub: dict, rows: tuple, n_decode_tokens: int) -> None:
    """Carry a verify step's speculative keys into the sub-batch of rows
    ``[lo, hi)``: each row's draft count and verify flag, and the region counts
    `_forward_impl` reads (`num_spec_rows`, `num_decode_tokens`). A step without
    verify rows carries nothing, so its sub-batches are what they always were."""
    ns = int(batch.get("num_spec_rows", 0) or 0)
    if ns == 0:
        return
    lo, hi = rows
    for key in SPEC_ROW_KEYS:
        arr = batch.get(key)
        if arr is not None:
            sub[key] = np.asarray(arr)[lo:hi]
    sub["num_spec_rows"] = ns if lo == 0 else 0
    sub["num_decode_tokens"] = int(n_decode_tokens)


def _split_point(batch: dict) -> tuple:
    """``(rows, tokens)`` of a step's decode region, where the two-stream split
    cuts it: `num_decodes`, and its flat token count. With verify rows
    (`num_spec_rows` > 0) that is `num_decode_tokens`; without, one token per
    row, as before verify rows could split."""
    nd = int(batch["num_decodes"])
    if int(batch.get("num_spec_rows", 0) or 0) == 0:
        return nd, nd
    return nd, int(batch.get("num_decode_tokens", nd))


def _decode_qsl(batch: dict, nd: int, ndt: int):
    """The decode sub-batch's ``query_start_loc``: ``[0, 1, ..., nd]`` when every
    decode row is one token (as before verify rows could split), else the step's
    own offsets of its first ``nd`` rows, which start at 0."""
    if ndt == nd:
        return np.arange(nd + 1, dtype=np.int32)
    return np.asarray(batch["query_start_loc"][:nd + 1], dtype=np.int32)


def _decode_sample_indices(batch: dict, nd: int, ndt: int):
    """The decode sub-batch's sampled positions: each row's one token ``[0..nd)``
    without verify rows, else the step's own ``sample_indices`` of its first
    ``nd`` rows (the last token of each row, inside ``[0, ndt)``)."""
    if ndt == nd:
        return np.arange(nd, dtype=np.int32)
    return np.asarray(batch["sample_indices"][:nd], dtype=np.int32)


def legacy_spec_view(batch: dict, handles_spec_verify: bool) -> dict:
    """The batch as a model that does not run verify rows itself must see it.

    From plan-2026-11-10 phase R step 5 on, a verify row (one confirmed token
    plus `spec_k` drafts) is a decode row. The assembler places those rows
    last in the decode region, so the region is: 1-token rows, then the
    `num_spec_rows` verify rows, then the prefill rows. Every path built for a
    model without `handles_spec_verify` (FlashInfer and MLA decode `prepare`,
    the two-stream split's slices, Llama's `q[:num_decodes]`, V3's MLA decode,
    the verify-graph and cascade gates) assumes a decode row is one token. So
    such a model gets the counts it got while verify rows were labelled
    prefill: `num_decodes - num_spec_rows` decode rows and
    `num_prefills + num_spec_rows` prefill rows. The arrays stay as they are.

    A batch with no verify row in its decode region (`num_spec_rows == 0`,
    every batch before step 5) and a model with `handles_spec_verify`
    (DeepSeek-V4) get the batch itself, not a copy.
    """
    ns = int(batch.get("num_spec_rows", 0) or 0)
    if ns == 0 or handles_spec_verify:
        return batch
    nd = int(batch["num_decodes"]) - ns
    return dict(batch, num_decodes=nd, num_prefills=int(batch["num_prefills"]) + ns,
                num_decode_tokens=nd, num_spec_rows=0)


def rows_past_one_token_decode(batch: dict) -> int:
    """Rows of the step that are not 1-token decode rows: the prefill rows,
    plus the decode rows that carry drafts (`num_spec_rows`). Zero marks a
    pure 1-token decode step, the clean population `bridge_decode` records
    (every row costs one token, so the slope is ms per sequence)."""
    return int(batch.get("num_prefills", 0) or 0) + int(batch.get("num_spec_rows", 0) or 0)


def spec_accept_outputs(ids, sampled, verify_mask, accept) -> dict:
    """A verify step's result when the model made the accept decision on the
    device (DeepSeek-V4 MTP, `take_spec_accept`; plan-2026-11-09 M1a).

    ``ids``: ``(req_ids, req_indices)``, host. ``sampled``: ``(next_tokens,
    finished)`` ``[n]``, the sampler's token and EOS flag per row (what a plain
    step returns). ``accept``: ``(accepted_v [Bv], emitted_v [Bv, K+1])``, the
    verify rows' accept decision, in the row order of ``verify_mask`` (host bool
    ``[n]``). Both pairs live on the device; ONE device to host copy carries
    them, packed.

    Returns the plain keys plus, for every row in batch order:
    - ``accepted_counts`` int32 ``[n]``: 1 + the drafts accepted on a verify
      row, 1 on any other row. No EOS or length cut: the callers apply those
      (`speculative.cut_verify_rows_at_eos`, the C++ serve loop and fold);
    - ``spec_emitted`` int32 ``[n, K+1]``: a verify row's tokens (the first
      ``accepted_counts`` of them count), the sampled token in column 0 of any
      other row;
    - ``spec_verify`` bool ``[n]``: the verify rows;
    - ``tokens``: column 0; ``finished``: the sampler's EOS flag on the other
      rows, False on a verify row (its EOS rule needs the count).
    """
    (req_ids, req_indices), (next_tokens, finished), (accepted_v, emitted_v) = ids, sampled, accept
    n = int(next_tokens.shape[0])
    rows = _verify_rows_of(verify_mask, n, emitted_v)
    bv, width = int(emitted_v.shape[0]), int(emitted_v.shape[1])
    packed = torch.cat([
        next_tokens.reshape(-1).to(torch.int32), finished.reshape(-1).to(torch.int32),
        accepted_v.reshape(-1).to(torch.int32), emitted_v.reshape(-1).to(torch.int32),
    ]).cpu().numpy()
    out = {
        "req_ids": np.asarray(req_ids).astype(np.uint64),
        "req_indices": np.asarray(req_indices).astype(np.int32),
    }
    out.update(accept_in_batch_order(packed[:n], packed[n:2 * n], rows,
                                     packed[2 * n:2 * n + bv],
                                     packed[2 * n + bv:].reshape(bv, width)))
    return out


def _verify_rows_of(verify_mask, n: int, emitted_v) -> np.ndarray:
    """The batch rows of the verify rows (``flatnonzero`` of the host mask's first
    ``n``), checked against the model's verify-row count."""
    rows = np.flatnonzero(np.asarray(verify_mask, dtype=bool)[:n])
    bv = int(emitted_v.shape[0])
    if bv != rows.size:
        raise RuntimeError(f"the model reported {bv} verify rows; the step has {rows.size}")
    return rows


def accept_in_batch_order(tokens, finished, rows, accepted_v, emitted_v) -> dict:
    """A verify step's accept decision in batch order, on the host. ``tokens``,
    ``finished`` ``[n]``: the sampler's token and EOS flag per row. ``rows``: the
    batch rows of the verify rows, in verify-row order; ``accepted_v [Bv]`` and
    ``emitted_v [Bv, K+1]`` are in that order. Returns the keys
    `spec_accept_outputs` documents (``tokens``, ``finished``,
    ``accepted_counts``, ``spec_emitted``, ``spec_verify``), every array a new
    one: the sync step's packed read-back and the async collect's pinned buffer
    (`GenerationModelRunner.forward_collect`) are both reused."""
    n, width = int(np.asarray(tokens).shape[0]), int(emitted_v.shape[1])
    accepted = np.ones(n, dtype=np.int32)
    accepted[rows] = accepted_v
    emitted = np.zeros((n, width), dtype=np.int32)
    emitted[:, 0] = tokens
    emitted[rows] = emitted_v
    fin = np.asarray(finished).astype(bool)
    fin[rows] = False
    spec_rows = np.zeros(n, dtype=bool)
    spec_rows[rows] = True
    return {
        "tokens": emitted[:, 0].copy(),
        "finished": fin,
        "accepted_counts": accepted,
        "spec_emitted": emitted,
        "spec_verify": spec_rows,
    }


def _accepts_on_device(model) -> bool:
    """The model runs its own verify step and makes the accept decision on the
    device (DeepSeek-V4 MTP since M1a: `handles_spec_verify`, `take_spec_accept`),
    so its verify forward reads nothing back to the host mid-forward."""
    if not bool(getattr(model, "handles_spec_verify", False)):
        return False
    return callable(getattr(model, "take_spec_accept", None))


def _deferred_out(ids, sampled, spec_accept, spec_verify_mask) -> dict:
    """`_forward_impl`'s ``materialize=False`` result: ids on the host, tokens and
    finished flags on the device. A verify step's accept decision rides along
    (``spec_accept``: the device pair, and the host verify mask) for the async
    loop's `forward_launch` and for the split's join
    (`GenerationModelRunner._join_verify`)."""
    (req_ids, req_indices), (next_tokens, finished) = ids, sampled
    out = {
        "req_ids": req_ids.astype(np.uint64),
        "req_indices": req_indices.astype(np.int32),
        "tokens": next_tokens,
        "finished": finished,
    }
    if spec_accept is not None:
        out["spec_accept"] = (spec_accept, spec_verify_mask)
    return out


def _verify_graph_uniform_k(batch: dict, num_reqs: int, num_tokens: int) -> int | None:
    """Return uniform K >= 1 iff every row in ``batch`` has exact query length K + 1.

    ``VerifyCUDAGraphRunner`` captures a static constant-stride ``qo_indptr`` of
    ``[0, K+1, 2(K+1), ...]``. Checking only ``num_tokens % num_reqs == 0`` is
    insufficient under variable per-row ``spec_k`` (e.g., ``spec_k=[1, 3]`` gives
    ``qsl=[0, 2, 6]`` and ``6 % 2 == 0``, which would split row 1's tokens into
    row 0's attention). Returns ``None`` whenever lengths are non-uniform, < 2,
    or ``query_start_loc`` is missing/malformed.
    """
    n_reqs = int(num_reqs)
    n_toks = int(num_tokens)
    if n_reqs <= 0 or n_toks <= 0 or (n_toks % n_reqs) != 0:
        return None
    row_len = n_toks // n_reqs
    if row_len < 2:
        return None
    qsl_raw = batch.get("query_start_loc")
    if qsl_raw is None:
        return None
    qsl = np.asarray(qsl_raw)
    if qsl.ndim != 1 or len(qsl) < n_reqs + 1:
        return None
    if int(qsl[0]) != 0 or int(qsl[n_reqs]) != n_toks:
        return None
    if not bool(np.all(np.diff(qsl[:n_reqs + 1]) == row_len)):
        return None
    return row_len - 1


_SPEC_VERIFY_RNG_STEP = 0


def _has_non_greedy_verify(sampling_params, rows_cpu, spec_verify_mask,
                           num_reqs: int) -> bool:
    """True iff any verify row in this step runs non-greedy sampling (T != 0)."""
    if spec_verify_mask is None:
        return False
    if rows_cpu is not None:
        temps = np.asarray(rows_cpu["temperature"], dtype=np.float32)
        for i in range(num_reqs):
            if spec_verify_mask[i] and float(temps[i]) != 0.0:
                return True
        return False
    return float(getattr(sampling_params, "temperature", 0.0) or 0.0) != 0.0


def _spec_verify_packed(batch: dict, num_reqs: int, logits, spec_verify_mask,
                        rows_plan, sampling_params, rows_cpu, row_seeds,
                        eos_token_ids, want_seed: bool | None = None):
    """Run lossless GPU-or-CPU speculative verification (``verify_gpu_or_cpu``)
    over every verify row and return ``(packed_out, spec_k_v)`` on ``logits.device``.

    Module-level helper (no new runner method) so minimal runner stubs stay
    compatible, and reads seeds strictly through ``row_seeds_tensor`` gated on
    ``want_seed``.
    """
    global _SPEC_VERIFY_RNG_STEP
    from tnd.speculative import verify_gpu_or_cpu

    v_rows = [i for i in range(num_reqs) if spec_verify_mask[i]]
    bv = len(v_rows)
    if bv == 0:
        return None, None

    qsl_cpu = np.asarray(batch["query_start_loc"][:num_reqs + 1])
    if rows_plan is not None:
        row_lo, row_hi = rows_plan.verify_lo, rows_plan.verify_hi
    else:
        row_lo, row_hi = qsl_cpu[:-1], qsl_cpu[1:]
        if int(logits.shape[0]) < int(qsl_cpu[-1]):
            raise RuntimeError(
                f"spec_verify needs every verify row; the model returned "
                f"{int(logits.shape[0])} rows for {int(qsl_cpu[-1])} tokens"
            )

    token_ids_cpu = np.asarray(batch["token_ids"], dtype=np.int32)
    positions_cpu = np.asarray(batch["positions"], dtype=np.int64)
    batch_spec_k = batch.get("spec_k")

    logit_offsets = np.zeros(bv, dtype=np.int32)
    spec_k_v = np.zeros(bv, dtype=np.int32)
    draft_lists: list[np.ndarray] = []
    for v, i in enumerate(v_rows):
        lo_i = int(row_lo[i])
        hi_i = int(row_hi[i])
        q_lo = int(qsl_cpu[i])
        q_hi = int(qsl_cpu[i + 1])
        k_from_span = max(0, hi_i - lo_i - 1)
        if batch_spec_k is not None:
            k_i = min(int(batch_spec_k[i]), k_from_span)
        else:
            k_i = k_from_span
        logit_offsets[v] = lo_i
        spec_k_v[v] = k_i
        draft_lists.append(token_ids_cpu[q_lo + 1 : q_lo + 1 + k_i])

    k_max = int(spec_k_v.max()) if bv > 0 else 0
    draft_mat = np.zeros((bv, k_max), dtype=np.int32)
    for v, d_row in enumerate(draft_lists):
        if d_row.size > 0:
            draft_mat[v, : d_row.size] = d_row

    if rows_cpu is not None:
        t_all = np.asarray(rows_cpu["temperature"], dtype=np.float32)
        tk_all = np.asarray(rows_cpu["top_k"], dtype=np.int32)
        tp_all = np.asarray(rows_cpu["top_p"], dtype=np.float32)
        mp_all = np.asarray(rows_cpu["min_p"], dtype=np.float32)
        temps_v = np.array([float(t_all[i]) for i in v_rows], dtype=np.float32)
        top_ks_v = np.array([int(tk_all[i]) for i in v_rows], dtype=np.int32)
        top_ps_v = np.array([float(tp_all[i]) for i in v_rows], dtype=np.float32)
        min_ps_v = np.array([float(mp_all[i]) for i in v_rows], dtype=np.float32)
    else:
        temps_v = np.full(
            bv, float(getattr(sampling_params, "temperature", 0.0) or 0.0),
            dtype=np.float32,
        )
        top_ks_v = np.full(
            bv, int(getattr(sampling_params, "top_k", -1) or -1),
            dtype=np.int32,
        )
        top_ps_v = np.full(
            bv, float(getattr(sampling_params, "top_p", 1.0) or 1.0),
            dtype=np.float32,
        )
        min_ps_v = np.full(
            bv, float(getattr(sampling_params, "min_p", 0.0) or 0.0),
            dtype=np.float32,
        )

    batch_ign = batch.get("ignore_eos")
    if batch_ign is not None:
        ign_arr = np.asarray(batch_ign)
        ignore_eos_v = np.array([int(bool(ign_arr[i])) for i in v_rows], dtype=np.int32)
    else:
        ign_scalar = int(bool(getattr(sampling_params, "ignore_eos", False)))
        ignore_eos_v = np.full(bv, ign_scalar, dtype=np.int32)

    if want_seed is None:
        if row_seeds is not None:
            want_seed = bool((np.asarray(row_seeds, dtype=np.int64) >= 0).any())
        else:
            row_seeds, want_seed = seed_inputs(batch, sampling_params)
    if want_seed:
        seeds_all, seed_mask_all = row_seeds_tensor(
            row_seeds, sampling_params, num_reqs, torch.device("cpu"),
        )
    else:
        seeds_all, seed_mask_all = None, None
    _SPEC_VERIFY_RNG_STEP += 1
    step_ctr = _SPEC_VERIFY_RNG_STEP
    base_seed = int(torch.initial_seed()) & 0x7FFFFFFFFFFFFFFF
    seeds_v = np.zeros(bv, dtype=np.int64)
    offsets_v = np.zeros(bv, dtype=np.int64)
    for v, i in enumerate(v_rows):
        is_seeded = seeds_all is not None and (
            seed_mask_all is None or bool(seed_mask_all[i])
        )
        if is_seeded:
            seeds_v[v] = int(seeds_all[i].item())
            offsets_v[v] = int(positions_cpu[int(qsl_cpu[i])])
        else:
            seeds_v[v] = (
                base_seed ^ (((i + 1) * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF)
            )
            offsets_v[v] = step_ctr

    eos_list = list(eos_token_ids) if eos_token_ids else []
    packed_out = verify_gpu_or_cpu(
        logits,
        logit_offsets,
        draft_mat,
        spec_k_v,
        temperatures=temps_v,
        top_ks=top_ks_v,
        top_ps=top_ps_v,
        min_ps=min_ps_v,
        seeds=seeds_v,
        offsets=offsets_v,
        ignore_eos=ignore_eos_v,
        eos_ids=eos_list,
        return_packed=True,
    )
    return packed_out, spec_k_v


def _spec_verify_packed_outputs(
    ids, sampled, verify_mask, packed_out, spec_k_v,
    *, num_spec_tokens: int | None = None,
) -> dict:
    """Single packed D2H copy for ``spec_verify`` results plus compatible
    ``per_position_argmax`` and ``spec_emitted``/``accepted_counts`` fields.

    When ``num_spec_tokens`` exceeds step-local ``k_max`` (e.g. variable
    ``spec_k`` under ``NgramSuffixProposer`` / ``SpecBudgetGovernor``),
    ``spec_emitted`` is right-padded with ``-1`` to width
    ``max(k_max, num_spec_tokens) + 1`` so callers such as
    ``worker.py._verify_inputs -> drafts_from_accept(..., self._num_spec_tokens)``
    always receive ``K + 1`` columns.
    """
    from tnd.speculative import (
        SPEC_VERIFY_COL_ACCEPTED,
        SPEC_VERIFY_COL_TOKENS_START,
        effective_argmax_from_verify,
    )

    (req_ids, req_indices), (next_tokens, finished) = ids, sampled
    n = int(next_tokens.shape[0])
    bv, pcols = int(packed_out.shape[0]), int(packed_out.shape[1])
    tok_width = pcols - 2  # k_max + 1
    target_width = max(tok_width, int(num_spec_tokens or 0) + 1)
    rows = np.flatnonzero(np.asarray(verify_mask, dtype=bool)[:n])
    if bv != rows.size:
        raise RuntimeError(
            f"spec_verify returned {bv} rows; the step has {rows.size} verify rows"
        )
    flat = torch.cat([
        next_tokens.reshape(-1).to(torch.int32),
        finished.reshape(-1).to(torch.int32),
        packed_out.reshape(-1).to(torch.int32),
    ]).cpu().numpy()
    plain_toks = flat[:n]
    plain_fin = flat[n : 2 * n]
    packed_v = flat[2 * n :].reshape(bv, pcols)
    acc_v = packed_v[:, SPEC_VERIFY_COL_ACCEPTED]
    emitted_v = packed_v[:, SPEC_VERIFY_COL_TOKENS_START : SPEC_VERIFY_COL_TOKENS_START + tok_width]
    if target_width > tok_width:
        emitted_v_padded = np.full((bv, target_width), -1, dtype=np.int32)
        emitted_v_padded[:, :tok_width] = emitted_v
    else:
        emitted_v_padded = emitted_v
    hit_eos_v = packed_v[:, -1].astype(bool)

    out = {
        "req_ids": np.asarray(req_ids).astype(np.uint64),
        "req_indices": np.asarray(req_indices).astype(np.int32),
    }
    batch_fields = accept_in_batch_order(plain_toks, plain_fin, rows, acc_v, emitted_v_padded)
    batch_fields["finished"][rows] = hit_eos_v
    out.update(batch_fields)
    out["spec_hit_eos"] = hit_eos_v.copy()
    out["spec_verify_packed"] = packed_v.copy()

    em_lists = [
        [int(emitted_v[v, j]) for j in range(int(acc_v[v]))]
        for v in range(bv)
    ]
    eff_ppa = effective_argmax_from_verify(em_lists, acc_v, spec_k_v)
    it = iter(eff_ppa)
    out["per_position_argmax"] = [
        next(it) if verify_mask[i] else None for i in range(n)
    ]
    return out


def _per_position_argmax(batch: dict, num_reqs: int, logits, spec_verify_mask,
                         rows_plan=None):
    """#7 S4: the target model's argmax at every position of each verify row,
    one ``[K+1]`` int32 array per verify row in row order; None without verify
    rows. The forward holds the logits of all K+1 query positions; the fp32
    argmax runs over all of them on the device in one pass and is sliced per
    request on the host. A model with `takes_sample_indices` returns exactly
    those rows (``rows_plan``, a `LogitRows`); another returns every token row
    and `query_start_loc` finds them. fp32 so the argmax matches a fp32
    reference and resolves ties the same way whatever the logits' dtype. From
    the RAW (pre-grammar) logits: grammar and speculation are exclusive."""
    if spec_verify_mask is None:
        return None
    if rows_plan is not None:
        row_lo, row_hi = rows_plan.verify_lo, rows_plan.verify_hi
    else:
        qsl_cpu = np.asarray(batch["query_start_loc"][:num_reqs + 1])
        row_lo, row_hi = qsl_cpu[:-1], qsl_cpu[1:]
        if int(logits.shape[0]) < int(qsl_cpu[-1]):
            # a short result (`sampled_rows_only`) holds one row per request, so the
            # per-position rows are not there; a model that returns it on a verify
            # step must decide acceptance itself (`take_spec_accept`)
            raise RuntimeError(
                f"per-position argmax needs every verify row; the model returned "
                f"{int(logits.shape[0])} rows for {int(qsl_cpu[-1])} tokens")
    all_pos_argmax = torch.argmax(logits.to(torch.float32), dim=-1).to(torch.int32).cpu().numpy()
    return [np.asarray(all_pos_argmax[int(row_lo[i]):int(row_hi[i])], dtype=np.int32)
            for i in range(num_reqs) if spec_verify_mask[i]]


def _tp_world() -> int:
    """``TND_TP_WORLD_SIZE`` as an int; 1 when unset or not a number."""
    try:
        return int(os.environ.get("TND_TP_WORLD_SIZE", "1") or 1)
    except ValueError:
        return 1


def overlap_prefill_on_main() -> bool:
    """``TND_OVERLAP_PREFILL_MAIN`` (default ON): the L1-C split runs its prefill half
    on the main stream and its decode half on a decode stream, not the other way.

    Why: PyTorch's caching allocator keeps one pool per stream, and a block cached
    for one stream is not handed to another. The prefill half holds a step's
    transient (7.06 GiB at 16,384 rows on 1x B200, V4-Flash), and every prompt-only
    or merged step allocates the same transient on the main stream. With the
    prefill half on a side stream the GPU had to cache the transient twice, once
    per stream, while the KV pool leaves room for one; the allocator then frees
    and re-maps it at each change of stream, and each free waits for the device.
    The decode half replays a captured graph and allocates little.
    ``0``: the old placement (prefill on the side stream), for the A/B."""
    return os.environ.get("TND_OVERLAP_PREFILL_MAIN", "1") in ("1", "true", "True")


def standard_flashinfer_active(model, kv_cache, *, max_seq_len: int, fi_min_seq_len: int,
                               is_fp8_kv: bool, fi_graph_available: bool) -> bool:
    """Whether this step plans, and routes attention to, the standard FlashInfer decode runner
    (`kv_cache._flashinfer_runner`).

    False when the model plans every attention runner its layers call (`plans_own_attention`,
    gpt-oss: its layers run only the two sink runners `TndGptOssForCausalLM.prepare_step` plans).
    Planning the decode runner for such a model builds a CSR over every page of every decode row
    and calls FlashInfer's plan() for a runner no layer reads (plan-2026-11-15 §0.2.4, W1: a
    38,000-token row is 2,375 pages). The runner object stays on kv_cache; gpt-oss's sink runners
    share its workspace.

    Otherwise: a runner is attached and the context is past the FlashInfer floor, or the KV is
    fp8 and an FI graph bank exists (design §2.6), or `paged_attention_v1` does not fit this
    GPU's shared memory at the engine's block-table width (``kv_cache._v1_decode_fits`` False,
    set by `BaseModelRunner._build_kv_cache`; ARCH-1). The fp8 floor
    (`TND_FP8_FI_MIN_SEQ_LEN`) only picks the faster kernel when both can run; when v1 cannot,
    FlashInfer must serve every step.
    """
    if getattr(model, "plans_own_attention", False):
        return False
    return (
        kv_cache._flashinfer_runner is not None
        and (max_seq_len > fi_min_seq_len or (is_fp8_kv and fi_graph_available)
             or not getattr(kv_cache, "_v1_decode_fits", True))
    )


def overlap_mode_allowed(*, use_cuda_graph: bool, has_graph_runner: bool,
                         has_mla_runner: bool) -> bool:
    """Whether MIXED steps may take the L1-C dual-stream split.

    See ``GenerationModelRunner.__init__`` for each gate. Under expert
    parallelism with peers the split is never allowed: it runs a graphed decode
    forward beside an eager prefill forward, two dispatch sequences no other
    rank shares (LOCKSTEP-M, ``python/tnd/_ep_runner.py``). At EP world 1
    there is no peer and the MoE does not exchange (``V4MoE._forward_ep``), so
    the split is allowed: refusing it cost a mixed step 17 ms on a B300
    (252 vs 235 ms, 2026-10-13).
    """
    from tnd.config import overlap_enabled
    return (overlap_enabled() and use_cuda_graph and has_graph_runner
            and not has_mla_runner
            and not (ep_wiring_requested() and ep_world_size() > 1))


def context_prefill_is_attended(model, kv_cache) -> bool:
    """Whether this step's prefill rows with cached context (kv_len > q_len)
    are attended correctly without the FlashInfer paged-prefill runner.

    Two ways they are:
    - the model attends its own context rows (``handles_context_prefill``,
      DeepSeek-V4);
    - the MLA runner holds a prefill plan for this step. `_forward_impl` plans
      it exactly when a row carries context, and the DeepSeek MLA layer then
      takes its paged arm, which reads the latent cache and sees the prefix.

    Before the second case existed here, GLM-5.2 (MLA) with chunked prefill
    raised "chunked/context prefill rows require the FlashInfer paged-prefill
    backend" on its first chunk-2 row, although the MLA arm was planned.
    """
    if getattr(model, "handles_context_prefill", False):
        return True
    planned = getattr(getattr(kv_cache, "_mla_runner", None), "prefill_plan_valid", None)
    return bool(planned is not None and planned())


def _capture_refusal_reason(graph_runner) -> str | None:
    """Why this process must not serve, or None if it may.

    A CUDA-graph capture that fails and unwinds cleanly is a SUPPORTED state:
    decode runs eager, which costs host time and nothing else. That case must
    keep serving — the v1 kernel's shared-memory ceiling is exactly it.

    A capture that never released the shared graph pool is different in kind.
    The allocator is still recording into the pool and the CUDA generator is
    still flagged as capturing, so the eager path the runner would fall back
    to raises "Offset increment outside graph capture encountered
    unexpectedly" inside `sampler.sample` on the FIRST request.

    Serving anyway is what made this expensive. On 2026-09-25 three 8xH200
    benchmark runs captured nothing, logged "All decode runs eager", bound
    their port, announced ready, and died on request 1 — roughly an hour of
    flagship GPU each, surfaced to the operator only as "model forward
    raised". Refusing costs the same node seconds after warmup instead, and
    names the capture that caused it.

    Duck-typed on purpose: a runner built before this existed has neither
    attribute and is treated as healthy, which is the old behaviour.
    """
    if not getattr(graph_runner, "capture_poisoned", False):
        return None
    return (
        "CUDA graph capture left the shared graph pool in a recording state; "
        "the CUDA generator is still flagged as capturing, so eager decode "
        "would raise in the sampler on the first request. Refusing to serve "
        "rather than fall back to a path that cannot work. Root cause: "
        f"{getattr(graph_runner, 'capture_root_error', None)}"
    )


def _family_poison_reason() -> str | None:
    """The same refusal for a model-owned family: a load-time capture
    (`graph_family.capture_at_load`) that reported the pool still recording."""
    if not graph_family.POISON:
        return None
    return ("a model-owned CUDA graph capture left a graph pool in a recording state; "
            "eager decode would raise in the sampler on the first request. Refusing to "
            f"serve. Root cause: {graph_family.POISON[0]}")


# The graph families a model captures itself, once the runner's decode warmup
# has bound its arenas -- never inside a request. In call order:
#   prefill            DeepSeek-V4's prefill graphs (TND_V4_PREFILL_GRAPHS)
#   decode             DeepSeek-V4's own decode graphs (`_SelectGraphs`): the
#                      non-selecting lane up to graph_ctx_limit, in place of the
#                      runner's decode graphs, and the selecting lanes past it
#                      (TND_V4_SELECT_GRAPHS); every key, on one GPU and under
#                      expert parallelism, except with MTP on and no expert
#                      parallelism: there nothing at load, a key on first use
#   verify             DeepSeek-V4's MTP verify step (`_VerifyGraphs`), every
#                      (bucket, lane width) key; only with MTP on (M1c)
# Each method decides from its own flag. A failure leaves that family's eager
# path in place, says so, and does not stop the next family. The startup memory
# probe (`_measure_memory`) runs them too, so their memory is in the KV reserve.
# For DeepSeek-V4 the runner's own decode graphs are never recorded
# (`plain_decode_graphs_skip`): the warmup is then one eager forward
# (`warm_decode_eager`), which binds the arenas these families need.
_MODEL_OWNED_GRAPHS = (
    ("capture_prefill_graphs", "prefill", "prefill runs eager"),
    ("capture_select_graphs", "select", "decode runs eager"),
    ("capture_verify_graphs", "verify", "each verify graph is captured on first use"),
)


def capture_model_owned_graphs(model, host=None) -> None:
    """Capture every graph family `model` owns (`_MODEL_OWNED_GRAPHS`).

    ``host``: the graph planner's `tnd.graph_family.PlannerHost`, not started yet,
    passed to a method that takes it: the family then records size by size through
    the planner (`graph_family.capture_at_load`), and one failed size costs that
    size only. The except below is a last resort for what escapes a family's own
    loop (an eager price run, an arena check); a family registers a recording only
    once its capture returned, so the planner's view stays what was captured.

    One failure is not walked past: `tnd._ep_load_agree.LoadSequenceBroken`, which a
    family raises under expert parallelism when this rank left the agreed capture
    sequence part-way (DeepSeek-V4's verify graphs, `capture_verify_graphs`). Its peers
    no longer call the same collectives, so the start stops here. One GPU and MTP off
    never raise it."""
    import inspect
    from tnd._ep_load_agree import LoadSequenceBroken
    for attr, family, fallback in _MODEL_OWNED_GRAPHS:
        fn = getattr(model, attr, None)
        if not callable(fn):
            continue
        try:
            takes_host = "host" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            takes_host = False
        try:
            with torch.inference_mode():
                fn(host=host) if takes_host else fn()
        except LoadSequenceBroken:
            raise
        except Exception as e:  # noqa: BLE001 -- last resort; see the docstring
            logger.warning("model-owned %s graph capture failed (%s); %s for the sizes "
                           "not recorded before the failure", family, e, fallback)
        else:
            log_gpu_memory(f"after {family} graph capture")


def decode_graphs_skip_reason(model, graph_runner) -> str | None:
    """Why the decode warmup records no graph of ``graph_runner`` (the model runner's own
    decode graphs), or None when it records them all, as before.

    The model alone says it (`plain_decode_graphs_skip`). DeepSeek-V4 always gives a
    reason when it can capture: it records its own decode graphs (`_SelectGraphs`, the
    non-selecting lane on the same buckets), so a decode step runs this model's eager
    forward, which replays them, and the sampler runs outside any graph. Every other
    model answers None and every graph records as before."""
    if graph_runner is None:
        return None
    fn = getattr(model, "plain_decode_graphs_skip", None)
    return fn() if callable(fn) else None


def warm_decode_eager(graph_runner) -> int:
    """Run the decode warmup's forward once, eagerly, and record nothing. Returns its rows.

    One forward at the largest bucket, on the current stream. It uses the graph runner's
    static input buffers, seeded as `CUDAGraphRunner._capture` seeds them (token 1,
    position 0, slot -1 so no KV is written, block 0, length 1), and its forward and greedy
    sample (`_forward_and_sample`, which passes the trash request slot to a model that keys
    MTP state by slot). It is not `_capture`'s warm-up: that runs twice per bucket on a side
    stream, and inside `_own_attention_planned` for a model that plans its own attention;
    this runs once and does neither (DeepSeek-V4, the only model that asks for it, does not
    plan its own attention). It is the first forward
    on the KV cache, so a model that binds its arenas on its first forward (DeepSeek-V4:
    `_window`, the block-table shape `_bt_like`, the MTP draft store) binds them here, and
    the model-owned families captured next (`capture_model_owned_graphs`) find them bound."""
    gr = graph_runner
    b = int(max(gr.buckets))
    token_ids = gr._in_token_ids[:b]
    positions = gr._in_positions[:b]
    slot_mapping = gr._in_slot_mapping[:b]
    block_table = gr._in_block_table[:b]
    seq_lens = gr._in_seq_lens[:b]
    query_start_loc = gr._in_query_start_loc[:b + 1]
    with torch.no_grad():
        token_ids.fill_(1)
        positions.fill_(0)
        slot_mapping.fill_(-1)
        block_table.fill_(0)
        seq_lens.fill_(1)
        query_start_loc.copy_(torch.arange(b + 1, device=query_start_loc.device,
                                           dtype=query_start_loc.dtype))
    gr._forward_and_sample(
        b, token_ids=token_ids, positions=positions, kv_cache=gr.kv_cache,
        slot_mapping=slot_mapping, block_table=block_table, seq_lens=seq_lens,
        query_start_loc=query_start_loc, num_decodes=b, num_prefills=0, max_seq_len=0)
    if token_ids.is_cuda:
        torch.cuda.synchronize(token_ids.device)
    return b


#: The settings `GenerationModelRunner._agree_ep_start` agrees, as its error names them.
MTP_BUILT_SETTING = "the DeepSeek-V4 MTP block (built when TND_V4_MTP=1)"
MTP_REQUESTED_SETTING = "--mtp-speculative (-1: not given by the entry)"
MTP_RAGGED_SETTING = "the ragged forward (TND_V4_RAGGED and TND_V4_FEED_FUSED)"
MTP_SLOTS_SETTING = ("the pre-load max_num_seqs (each rank's slot space; with the MTP block "
                     "built every rank must hold the same: pass the same --max-num-seqs)")


class GenerationModelRunner(BaseModelRunner):
    """Runs model forward + sampler for generation batches.

    Generation-only: no pooler, no ``has_embed`` / ``all_embed`` branching.
    Embedding batches must go through ``EmbeddingModelRunner``.
    """

    # An AUTO pool is sized from what the server measures at startup
    # (`_measure_memory`), not from a formula.
    _measures_memory = True
    # What the KV sizer held back for one step's prefill transient: measured by
    # `_measure_memory`, 0 when the pool was not auto-sized that way.
    _prefill_reserve_bytes = 0
    # Grows the measured pool between steps (`tnd.kv_growth.Grower`); None for a
    # fixed pool.
    _kv_grower = None
    # Host-RAM tier of the prefix cache (`tnd.kv_host_tier.KVHostTier`); None when
    # off. Built by `enable_kv_host_tier`.
    kv_host_tier = None

    def __init__(
        self,
        model_name_or_path: str,
        dtype: str = "auto",
        device: str = "cuda",
        num_gpu_blocks: int | None = None,
        block_size: int = 16,
        trust_remote_code: bool = False,
        revision: str | None = None,
        enable_cuda_graph: bool = True,
        max_batch_size: int = 128,
        max_blocks_per_seq: int = 128,
        kv_cache_dtype: str = "auto",
        max_num_batched_tokens: int = 0,
        engine_vocab_size: int | None = None,
        gpu_memory_utilization: float | None = None,
        quantization: str | None = None,
        eos_token_ids: list[int] | None = None,
        max_prefill_tokens: int | None = None,
        mtp_entry: str | None = None,
        mtp_requested: bool = False,
    ):
        # Which entry built this runner and whether it asked for DeepSeek-V4 MTP (`tnd.serve`
        # passes "serve" and --mtp-speculative, `tnd.LLM` "llm" and mtp_speculative). Under
        # EP the ranks agree both at load and refuse MTP where it has no convoy road
        # (`_agree_ep_start`, `tnd.config.mtp_under_ep_refusal`). None: no entry check.
        self._mtp_entry = mtp_entry
        self._mtp_requested = bool(mtp_requested)
        # The per-step prefill budget, when the caller knows it (`tnd.LLM`):
        # the startup memory probe prices a step of that many rows
        # (`BaseModelRunner._probe_rows`). None: `TND_MAX_PREFILL_TOKENS`.
        self._max_prefill_tokens = max_prefill_tokens
        # Vocab size used by the engine's BatchAssembler for sizing the
        # per-step logit_bitmasks buffer ((vocab+31)/32 uint32 cols per req).
        # Must match what CUDAGraphBuffers allocates: if it's larger here than
        # at the engine, populate()'s cudaMemcpyAsync reads past the source
        # buffer and segfaults. ``None`` => fall back to ``self.config.vocab_size``
        # (the model's LM-head dim) for backward compat; pass the engine's
        # value (typically ``len(tokenizer)``) from LLM.__init__ to be safe.
        self._engine_vocab_size = engine_vocab_size

        super().__init__(
            model_name_or_path=model_name_or_path,
            dtype=dtype, device=device,
            num_gpu_blocks=num_gpu_blocks, block_size=block_size,
            trust_remote_code=trust_remote_code,
            revision=revision,
            max_batch_size=max_batch_size,
            max_blocks_per_seq=max_blocks_per_seq,
            kv_cache_dtype=kv_cache_dtype,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            quantization=quantization,
            eos_token_ids=eos_token_ids,
        )

        self.sampler = Sampler()

        # ---- DISTRIBUTED KV REGISTRATION (RDMA) ----------------------------
        # MUST run after the model load (super().__init__ built self.kv_cache)
        # and BEFORE any CUDA-graph capture below: capture bakes device
        # pointers into the recorded launches, so a pool registered after
        # capture could never be addressed by a captured graph. The hook is
        # transactional — any failure rolls back every registration made in
        # this call and raises, so capture is never reached unsealed.
        #
        # `_rdma_sealed` starts False and is set True only by the hook, and the
        # capture gate below RAISES when rdma_enabled() && !_rdma_sealed — so
        # deleting the hook call is detected rather than silently passing.
        self._rdma_sealed = False
        self._rdma_handles: list = []
        # The slot space is declared on EVERY process, before any arena or
        # forward. It used to be set only inside `_register_kv_for_rdma`, after
        # that method's `rdma_enabled()` early return. So a serving process
        # without RDMA (every benchmark node) never declared it. V4's
        # `_decode_pad` then fell back to T_pad and its convoy graphs never
        # replayed: one benchmark run logged "slot space=0, pad=2176" on every
        # prefill-bearing step.
        self._declare_slot_space()
        # A probe pool is registered only once it has been replaced by the sized
        # pool (`_measure_memory`, below): the NIC must know the pool the graphs
        # will address, and the probe's graphs are released before serving.
        if not self._kv_probe_pending:
            # a fixed pool size: no probe pool, so no values to check (b); the
            # candidate lanes stay native and the log says why, one line each
            self._decide_kv_lanes(None, None)
            self._register_kv_for_rdma()

        # EP Phase 0 (the expert dispatcher):
        # when TND_EP_WORLD_SIZE is explicitly set, create the process-wide
        # EpDispatcher and attach it to every sparse MoE layer NOW — after the
        # model load inside super().__init__ (the loader already sharded the
        # experts from the same env) and BEFORE any CUDA-graph capture below
        # (capture bakes the EP op calls into the graph). Idempotent: a model
        # that already carries a dispatcher (the parity rig attaches its own)
        # is left untouched. No env => no-op, byte-identical to pre-EP. See
        # tnd._ep_runner for the contract + max_tokens deduction.
        self._ep_dispatcher = maybe_attach_ep_dispatcher(
            self.model,
            max_batch_size=max_batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        # Under EP with peers: the ranks agree the bound of their exchange pads, here,
        # the first point where they can talk and before any forward (`_agree_ep_start`).
        self._agree_ep_start()
        # TND_EP_LOAD_STATS=1: the group's expert-load counter (moe_lb). Here,
        # before capture, for the same reason as the dispatcher: the counting op
        # must be inside the captured graphs. None unless asked for.
        self._ep_load_stats = maybe_attach_expert_load(self.model, self._ep_dispatcher)

        # TP Phase 0 (dense tensor parallelism): same
        # seam, same reasons — when TND_TP_WORLD_SIZE is explicitly set, create
        # the process-wide TpGroup and attach it to the model here, after the
        # load (the loader already sharded every weight from the same env, and
        # the KV pool in BaseModelRunner is already sized with this rank's KV
        # heads) and BEFORE capture, so the collectives are baked into the
        # graph. Idempotent against the parity rig's own attach; no env =>
        # no-op. See tnd._tp_runner for the contract.
        self._tp_group = maybe_attach_tp_group(self.model, config=self.config)
        # T4: rank-0 batch broadcast + the capture barrier the graph warmup
        # below uses. None when TP is off, so nothing changes single-process.
        if self._tp_group is not None:
            from tnd.config import tp_rank, tp_world_size
            self._tp_batch_channel = maybe_open_tp_batch_channel(
                world=tp_world_size(), rank=tp_rank())
        else:
            self._tp_batch_channel = None

        # A model that can return only the rows the sampler reads (one per request,
        # `select_sampled_logits`) is asked to, before anything runs: the startup probe's
        # dummy steps then measure the transient the server will see.
        if getattr(self.model, "supports_sampled_rows", False):
            self.model.sampled_rows_only = True
        # Read by the forward before any graph exists: the startup probe's dummy
        # prefill steps run before `_setup_graphs` (`_measure_memory`).
        self._enable_cuda_graph = enable_cuda_graph
        self._use_cuda_graph = False
        self._graph_runner: CUDAGraphRunner | None = None
        # True when the decode warmup recorded none of the runner's decode graphs on
        # purpose (`decode_graphs_skip_reason`; DeepSeek-V4 records its own). Every
        # decode step then runs the model's eager forward. Pad mode (serve.py, llm.py)
        # keys off the model's `mtp_skips_load_decode_graphs`, not off this flag.
        self._decode_graphs_skipped = False
        self._graph_host = None
        self._step_plan = None
        self._verify_graph_runner = None
        self._prefill_graph_runner = None
        self._overlap_mode = False
        self._graph_prep_done = False
        if self._kv_probe_pending:
            self._measure_memory()
            self._register_kv_for_rdma()
        self._setup_graphs()

    def _setup_graphs(self, probe: bool = False) -> None:
        """Build the decode graph runner and capture every graph family on the
        current KV cache. ``probe``: the cache is the startup probe pool
        (`_measure_memory`); the graphs are measured and then released, so the
        RDMA gate, the replay prices and the graph planner wait for the real
        pool."""
        # CUDA graph for decode. Enabled when CUDA available and the C++
        # CUDAGraphBuffers torch class is registered. Graph captures over
        # the v1 path; the runtime gate later in _forward() additionally
        # requires ``max_seq_len ≤ _FLASHINFER_MIN_SEQ_LEN`` so short-ctx
        # decode uses graph+v1 and long-ctx uses FlashInfer eager.
        #
        # FP8 KV is now graph-safe (T-TRT-KV-FP8-GRAPHS): per-layer scales are
        # passed as length-1 fp32 device tensor slices of kv_cache.k_scale.
        # The captured graph records the pointer at capture time; replays
        # re-read the live value behind it, so post-init calibration takes
        # effect on subsequent decode steps without recapture.

        # MLA decode is now CUDA-graph captured too (v46): the DeepSeek forward
        # is model-agnostic to the captured machinery (q_nope/q_pe are computed
        # INSIDE the captured forward from hidden_states), and a graph-mode
        # FlashInferMLADecodeRunner (persistent CSR/out buffers) is passed as
        # ``mla_template`` below. Greedy MLA replays the graph; non-greedy MLA
        # falls back to eager (the use_graph gate excludes sampling cohorts for
        # MLA in v1).
        # A MODEL MAY REFUSE CAPTURE, and one does. Graph capture pays off only
        # when the captured graph is REPLAYED; a decode step whose shapes change
        # every step can never replay, so it re-captures instead and pays the
        # full capture cost forever.
        #
        # Measured 2026-09-08, DeepSeek-V4-Flash on a B300: captures per request
        # came out at exactly n-1 for n = 1, 2, 4, 8, 16, 32 -- one per decode
        # step -- at ~777 ms each. That was 773 ms/token end-to-end against a
        # 282 ms model step, i.e. the graph runner was ~64% of served latency
        # and bought nothing. V4's paged decode sizes its window and entry
        # gathers from the sequence positions, so the shapes are data-dependent
        # by construction.
        #
        # The model declares this, not the server: shape stability is a property
        # of the forward pass, and the runner cannot see it.
        _model_allows_graph = getattr(self.model, "supports_cuda_graph", True)
        # A model that plans its own attention (gpt-oss) never runs the standard FlashInfer decode
        # runner, so its graphs need no FlashInfer bucket bank and the dual-stream overlap is off
        # for it (below). gpt-oss's `supports_cuda_graph` is True unless
        # TND_GPT_OSS_DECODE_GRAPH=0 (an A/B override).
        _own_attention = bool(getattr(self.model, "plans_own_attention", False))
        self._use_cuda_graph = (
            self._enable_cuda_graph
            and self.device.startswith("cuda")
            and _cuda_graph_buffers_available()
            and _model_allows_graph
        )
        if self._enable_cuda_graph and not _model_allows_graph:
            logger.info(
                "CUDA graph capture disabled: %s declares "
                "supports_cuda_graph=False (its decode shapes are "
                "data-dependent, so a captured graph would be re-captured "
                "every step rather than replayed)",
                type(self.model).__name__)
        self._graph_runner: CUDAGraphRunner | None = None
        # The C++ graph planner (tnd.graph_family): built once every graph family
        # is captured and priced; None without one (no graphs, a collective
        # forward, or a _paged_core without GraphPlanner). `_step_plan` is the
        # current step's plan, read once per step (`_take_plan`).
        self._graph_host = None
        self._step_plan = None

        # GATE: CUDA graph capture must never begin with an unsealed MR set.
        # `_register_kv_for_rdma()` sets `_rdma_sealed` only after every
        # registration succeeded AND seal_registrations() ran; a deleted hook
        # call, or a hook that failed, leaves it False — and capture bakes the
        # pools' device pointers into the recorded launches, so capturing here
        # would produce graphs addressing pools the NIC does not know about.
        from tnd import kv_cache as _distributed_ops

        if _distributed_ops.rdma_enabled() and not self._rdma_sealed and not probe:
            raise RuntimeError(
                "RDMA KV registration must seal before CUDA graph capture: "
                "_register_kv_for_rdma() did not run or did not complete. "
                "Refusing to capture a graph over unregistered KV pools."
            )

        if self._use_cuda_graph:
            try:
                # Use the engine's vocab_size for bitmask sizing when provided
                # (matches what BatchAssembler writes). Model's config.vocab_size
                # is the padded LM-head dim and can be larger than what the
                # engine uses (e.g. Qwen2.5-1.5B: 151936 vs 151665), which would
                # cause CUDAGraphBuffers::populate to memcpy past the source.
                graph_vocab_size = (
                    self._engine_vocab_size
                    if self._engine_vocab_size is not None
                    else self.config.vocab_size
                )
                # fp8 FI-graph is safe via scales_version recapture (the fp8-KV
                # FlashInfer design) — no fp8 gate.
                # None for a model that plans its own attention: its layers never read the
                # FlashInfer bucket runners, and CUDAGraphRunner plans it through its own hooks.
                fi_template = (None if _own_attention
                               else getattr(self.kv_cache, "_flashinfer_runner", None))
                # The bucket list: powers of two, or the convoy ladder under the EP convoy
                # (`decode_graph_buckets`). V4 captures every
                # bucket once more per selecting lane width, which the line prices.
                _lanes_fn = getattr(self.model, "decode_lane_families", None)
                _bs = int(getattr(getattr(self, "_kvb", None), "block_size", 0) or 0)
                _lanes = (int(_lanes_fn(self.max_blocks_per_seq, _bs))
                          if callable(_lanes_fn) and _bs > 0 else 0)
                _buckets, _why = decode_graph_buckets(
                    self.max_batch_size, convoy_attached(), lane_families=_lanes)
                logger.info("auto-config: decode graph buckets = %s -- %s", list(_buckets), _why)
                self._graph_runner = CUDAGraphRunner(
                    model=self.model,
                    kv_cache=self.kv_cache,
                    max_batch_size=self.max_batch_size,
                    max_blocks_per_seq=self.max_blocks_per_seq,
                    vocab_size=graph_vocab_size,
                    device=self.device,
                    buckets=_buckets,
                    flashinfer_template=fi_template,
                    mla_template=getattr(self.kv_cache, "_mla_runner", None),
                    eos_token_ids=self.eos_token_ids,
                    max_num_batched_tokens=getattr(
                        self, "max_num_batched_tokens", 0,
                    ),
                    collective_forward=(self._ep_dispatcher is not None
                                        or self._tp_group is not None),
                )
                _fi = fi_template is not None
                _mla = getattr(self.kv_cache, "_mla_runner", None) is not None
                fi_msg = (" + MLA buckets" if _mla else (" + FI buckets" if _fi else ""))
                logger.info(
                    f"CUDA graph runner ready — buckets {self._graph_runner.buckets}{fi_msg}"
                )
            except Exception as e:
                logger.warning(f"CUDA graph init failed ({e}); falling back to eager")
                self._use_cuda_graph = False
                self._graph_runner = None
                _report = getattr(self.model, "report_decode_graphs", None)
                if callable(_report) and _model_allows_graph:
                    _report([], [], f"CUDA graph init failed ({e})")
        else:
            logger.info("CUDA graphs disabled (C++ CUDAGraphBuffers unavailable or disabled)")
            _report = getattr(self.model, "report_decode_graphs", None)
            if callable(_report) and _model_allows_graph:
                _report([], [], "CUDA graphs disabled for this runner (enable_cuda_graph off, "
                                "not a CUDA device, or no C++ CUDAGraphBuffers)")

        # #7 verify-graph (v41): captures the pure-verify (bs=B, K+1) target
        # forward + per-position argmax as a CUDA graph. Lazily built on the
        # first pure-verify step (K is derived from the step). None on the
        # default path. Disable for A/B with TND_DISABLE_VERIFY_GRAPH=1.
        self._verify_graph_runner = None
        self._verify_graph_disabled = (
            os.environ.get("TND_DISABLE_VERIFY_GRAPH", "0") == "1"
        )

        # L1-C dual-stream prefill/decode overlap (TND_OVERLAP_MODE=1).
        # When ON, MIXED batches (decode rows + prefill rows in one schedule)
        # are SPLIT into a decode sub-batch (runs as graph replay on the main
        # stream) and a prefill sub-batch (runs eager on a side stream). The
        # two forwards execute concurrently on the GPU; we sync at sampling
        # before combining outputs. Removes the de-graph tax on MIXED steps
        # (35.6ms eager → 7.68ms graphed + overlapped prefill); targets
        # saturation/TTFT under continuous arrivals. See
        # the 2026-06-21 prefill-graph design (L1-C).
        #
        # Pre-req: `_flashinfer_prefill_runner` allocates its OWN workspace
        # under this mode (see model_runner_base.py) — sharing with the decode
        # runner would race on concurrent kernel launches.
        #
        # Safety gates: disabled when MLA is active (no MLA-prefill stream-
        # safe path yet), and when CUDA graphs are off (the
        # graph replay is the win — without it, both forwards are eager and
        # there's no de-graph tax to recover). Also disabled under expert
        # parallelism: the split runs a graphed decode forward (M = bucket*k)
        # beside an eager prefill forward (M = its own tokens*k), two dispatch
        # sequences no other rank shares -- the LOCKSTEP-M trap
        # (python/tnd/_ep_runner.py). V4-Flash EP8 logged "L1-C dual-stream
        # overlap ENABLED" on the 2026-09-24 run that trapped.
        #
        # Steps with verify rows split by the same rule as steps without them when
        # the model makes the accept decision on the device (DeepSeek-V4 MTP,
        # `_splits_verify_step`). Its verify rows are decode rows (phase R of
        # plan-2026-11-10), so the cut at the decode token count keeps them in the
        # decode half. It reads no per-position argmax back mid-forward (M1a), so the
        # decode half defers its result like any other, and the join returns the
        # accept decision (`_join_verify`), deferred on the async loop too. The
        # FlashInfer decode workspace each half's graphs use is its own
        # (`v4_fi_sparse_decode.capture_family`).
        from tnd.config import overlap_decode_priority_enabled
        # Never for a model that plans its own attention (gpt-oss): its eager prefill would plan
        # and run its sink runners on the side stream while the decode graph replays its
        # graph-mode runners on the main stream, over one shared FlashInfer float workspace.
        # Before decode graphs gpt-oss never had the overlap (it requires a graph runner).
        self._overlap_mode = overlap_mode_allowed(
            use_cuda_graph=self._use_cuda_graph,
            has_graph_runner=self._graph_runner is not None,
            has_mla_runner=getattr(self.kv_cache, "_mla_runner", None) is not None,
        ) and not _own_attention
        # Lazy: both side streams are created on the first MIXED step that takes
        # the overlap path. Stream-priority arbitration (resolved 2026-07-09,
        # was the "revisit if profiling shows prefill starving decode" TODO):
        #
        #   * The prefill side stream stays at DEFAULT priority (0), which is
        #     CUDA's LOWEST — it cannot be demoted below the main stream, so the
        #     only way to separate the two is to promote decode, not demote
        #     prefill.
        #   * The decode graph CAN replay on a dedicated stream at HIGH priority
        #     (``priority=-1``) when ``TND_OVERLAP_DECODE_PRIORITY=1``, but this
        #     is **OFF by default**. The 2026-07-09 A100/Qwen2.5-1.5B A/B
        #     measured it neutral on ITL/throughput and +16% worse on TTFT p50
        #     at the R=12 knee: on the shipped single-prefill graph path, decode
        #     CTAs winning SM arbitration only delays prefill admission — the
        #     graphed decode was not being starved at default priority, so there
        #     is no decode-side gain to offset the TTFT cost. Kept as an opt-in
        #     experiment flag for P2-driver-era re-testing (multi-prefill
        #     pressure may change the contention regime).
        self._overlap_decode_priority = overlap_decode_priority_enabled()
        # The route of each mixed step (whole or split), chosen per step from a price
        # measured at load (`tnd.mixed_route`, `price_mixed_routes`); until the price is in,
        # the static rule. ``TND_MIXED_ROUTE`` overrides.
        from tnd.mixed_route import MixedRouteChooser, mixed_route_mode
        self._mixed_mode = mixed_route_mode()
        self._mixed_chooser = (MixedRouteChooser()
                               if self._overlap_mode and self._mixed_mode == "auto" else None)
        # Enqueue decode BEFORE prefill inside _forward_overlap. The host is
        # serial, so the side enqueued second does not reach the GPU until the
        # first has finished its host time -- measured 18.45 ms for prefill vs
        # 3.20 ms for decode on H100 (2026-08-04), i.e. decode was arriving at
        # t = 18.45 ms of every MIXED step while stream concurrency sat at 5.5%.
        # Default ON; set TND_OVERLAP_DECODE_FIRST=0 for the A/B.
        self._overlap_decode_first = os.environ.get(
            "TND_OVERLAP_DECODE_FIRST", "1"
        ) in ("1", "true", "True", "yes")
        # TND_OVERLAP_PROFILE=1: per-phase timing of _forward_overlap MIXED
        # steps (host enqueue vs sync), aggregated and printed every 50 steps.
        self._ovl_prof = os.environ.get("TND_OVERLAP_PROFILE", "0") == "1"
        # pf_enq is split by execution path: a run where the prefill graph
        # fires on only some steps averages the two together, and the average
        # is not the cost of either (2026-08-11: 596 graph replays over 1100
        # mixed steps, one pf_enqueue figure of 24.27 ms for both).
        self._ovl_stats = {"n": 0, "pf_enq": 0.0, "dec_enq": 0.0,
                           "sync": 0.0, "pf_graph_hits": 0,
                           "pf_enq_graph": 0.0, "pf_enq_eager": 0.0}
        # TND_TORCH_PROFILE=<skip>:<count>[:decode] — op-level torch.profiler over `count`
        # prompt-bearing steps (either mixed route, or prompt-only), or over decode-only
        # steps with `:decode`, after skipping `skip` of them (skip past the admission
        # ramp, ~300 steps at conc 128).
        # Prints one block to stderr, with a kernel table per step half sorted by
        # device time, and never profiles again. It adds profiler overhead: do not
        # set it in a benchmark cell you score. None when unset; the step hooks in
        # `_forward_routed` and `_forward_overlap` then cost one attribute test.
        # python/tnd/model_runner_torch_profile.py
        self._tp = TorchStepProfile.from_env(device=str(self.device))
        self._prefill_stream: "torch.cuda.Stream | None" = None
        self._decode_stream: "torch.cuda.Stream | None" = None
        # L1-C Phase A — prefill CUDA-graph runner. When TND_OVERLAP_MODE=1 +
        # the kv_cache has a FlashInfer prefill runner, capture the prefill
        # forward + greedy sample as a graph per seq_len bucket. Without this,
        # the side-stream eager prefill (~3-5 ms CPU enqueue through 28 layers)
        # masks the GPU concurrency window vs the decode graph (~10 µs CPU
        # enqueue) → no real overlap (2026-06-21 prefill-graph measurement).
        self._prefill_graph_runner = None
        if self._overlap_mode:
            logger.info(
                "L1-C dual-stream overlap ENABLED (TND_OVERLAP_MODE default=1; "
                "opt out with TND_OVERLAP_MODE=0). MIXED batches split into "
                "decode-graph (main stream) + prefill-graph (side stream); "
                "sync at sampling."
            )
            fi_pf = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
            if fi_pf is not None and getattr(fi_pf, "_kv_dtype", None) is torch.float8_e4m3fn:
                # A captured prefill graph bakes the scalar k/v scales into its run()
                # call and nothing recaptures it when `update_scales` changes them
                # (the decode graph has `scales_version` for that). fp8 KV therefore runs
                # its paged prefill eager, on the side stream under overlap.
                logger.info(
                    "L1-C dual-stream: prefill CUDA graph OFF under fp8 KV (scales are "
                    "baked at capture, no recapture on update_scales); paged prefill "
                    "runs eager on the side stream."
                )
            elif fi_pf is not None:
                try:
                    from tnd.prefill_cuda_graph import PrefillCUDAGraphRunner, PROMPT_GRAPH_ROWS
                    # Plan W2.5: the token buckets come from the step's prompt-token budget, the
                    # row count from the engine's prompt-row cap (`max_prefill_seqs`, published
                    # by `tnd.serve`), else PROMPT_GRAPH_ROWS.
                    _pf_rows = int(os.environ.get("TND_MAX_PREFILL_SEQS", "0") or 0)
                    self._prefill_graph_runner = PrefillCUDAGraphRunner(
                        model=self.model,
                        kv_cache=self.kv_cache,
                        max_blocks_per_seq=self.max_blocks_per_seq,
                        vocab_size=(
                            self._engine_vocab_size
                            if self._engine_vocab_size is not None
                            else self.config.vocab_size
                        ),
                        device=self.device,
                        top_tokens=self._probe_rows(),
                        max_rows=_pf_rows if _pf_rows > 0 else PROMPT_GRAPH_ROWS,
                        flashinfer_prefill_template=fi_pf,
                        eos_token_ids=self.eos_token_ids,
                        # OWN pool — must NOT share the decode graph's.
                        # Graphs captured into one memory pool share their
                        # internal allocations, so two of them may never be
                        # REPLAYED CONCURRENTLY: their intermediates alias. L1-C
                        # replays the decode graph on the main stream and this
                        # one on the side stream, which is exactly that pattern.
                        # Inert today only because the prefill graph never fires
                        # (its gate rejects every real row; prefill-graph
                        # review, 2026-08-11). The moment
                        # that gate is widened this is an illegal memory access
                        # on the first mixed step; measured 2026-08-11.
                        # Costs a second pool's worth of memory.
                        graph_pool=None,
                    )
                    # Capture happens later (after the decode graph warmup) to
                    # share the graph pool's growth.
                except Exception as e:
                    logger.warning(
                        "Prefill graph runner init failed (%s); L1-C falls "
                        "back to eager prefill on the side stream", e,
                    )
                    self._prefill_graph_runner = None
            else:
                logger.info(
                    "L1-C dual-stream: no FlashInfer prefill runner attached "
                    "(eager paged_attention path); prefill graph disabled, "
                    "side-stream eager fallback only."
                )

        # Decode-graph WARMUP (correctness fix): pre-capture ALL decode-graph
        # buckets with dummy data at init, so the lazy capture never fires
        # DURING a live request. Lazy capture corrupts the in-flight request's
        # KV → garbage first-generate output on some prompts (deterministic;
        # a residual of the v36 slot_mapping.fill_(-1) fix — capture is still
        # not safe to run while a request is live). Pre-capturing every bucket
        # up front means no capture ever happens during serving (the engine
        # only ever replays these buckets), which is also how vLLM/SGLang avoid
        # this. One-time init cost. Opt out with TND_DISABLE_GRAPH_WARMUP=1.
        _warm = (
            self._graph_runner is not None
            and os.environ.get("TND_DISABLE_GRAPH_WARMUP", "0") != "1"
        )
        # EVERY EP RANK ENTERS THE WARMUP TOGETHER. Its first forward runs a
        # cross-rank kernel (DeepGEMM MegaMoE waits for its peers on the device
        # and traps after a few seconds); the ranks reach this line 4-82 s apart
        # because each maps its own KV pool. The tag says whether this rank warms
        # up, so a rank that skips while its peers warm up raises on every rank
        # instead of leaving them waiting. Outside the try: a rank that cannot
        # meet its peers must not serve.
        _ep_warmup_barrier(
            self, _EP_BARRIER_DECODE_WARMUP if _warm else _EP_BARRIER_NO_WARMUP)
        # EVERY TP RANK MEETS BEFORE THE FIRST CAPTURE, for the same reason: the
        # ranks finish loading minutes apart, and the per-bucket capture barrier
        # waits only 30 s (`tp_capture_rendezvous`). Outside the try, like the EP
        # barrier: a rank that cannot meet its peers must not serve.
        if _warm:
            tp_capture_rendezvous(self)
        self._decode_graphs_skipped = False
        if _warm:
            # THE GRAPH PLANNER is made before the captures (not started), so the
            # model's families record size by size through it and the room it
            # checks is the KV grower's.
            # The probe's graphs are measured, then released: no planner.
            _host = None
            if not probe:
                _host = graph_family.new_host(self)
                if _host is not None:
                    _host.room = self._graph_room_bytes
                    # the worth rule (graph_planner.h)
                    _host.kv_bytes = self._graph_kv_bytes
                    _host.reach_tokens = self._graph_reach_tokens
            try:
                with torch.inference_mode():
                    _prep = getattr(self.model, "prepare_for_graph_capture", None)
                    if callable(_prep) and not self._graph_prep_done:
                        # e.g. V4 runs FlashInfer's fused MoE once per bucket shape so
                        # its JIT/autotune happen here, not inside the capture. Once
                        # per process: the probe's captures already ran it, and none
                        # of it depends on the KV pool.
                        _prep(self._graph_runner.buckets)
                        self._graph_prep_done = True
                    _skip_why = self._warm_decode_graphs(_host)
                _req = list(self._graph_runner.buckets)
                _got = list(self._graph_runner.captured_buckets)
                # What is missing and why, from the capture reports (`missing_bucket_reasons`):
                # a failed capture, a room refusal, the planner's slot cap.
                _missing = (self._graph_runner.missing_buckets_text()
                            if len(_got) < len(_req) else "")
                if _skip_why is None:
                    # The CAPTURED buckets: the requested list named sizes that never
                    # recorded as "pre-captured" (gpt-oss-120b, 1x H100, 2026-12-08).
                    logger.info(
                        "CUDA graph warmup complete — pre-captured buckets %s%s "
                        "(avoids lazy capture corrupting a live request)",
                        tuple(_got),
                        f" ({len(_got)} of {len(_req)} requested; "
                        f"{self._graph_runner.missing_buckets_fate()})" if _missing else "",
                    )
                log_gpu_memory("after graph capture")
                if self._decode_graphs_skipped:
                    logger.info("graph family (decode graphs): recorded rows none -- not "
                                "recorded on purpose (see the line above); decode steps run "
                                "the model's forward, which replays the model's own decode "
                                "graphs, and sample outside them")
                else:
                    logger.info("graph family (decode graphs): recorded rows %s%s",
                                _got or "none",
                                f"; not recorded {_missing}" if _missing else "")
                # A model that names its own decode path (gpt-oss: graphs or eager, window ring)
                _report = getattr(self.model, "report_decode_graphs", None)
                if callable(_report):
                    _report(_req, _got, _missing or self._graph_runner.capture_root_error)
                # A model that graphs its own prefill and decode (DeepSeek-V4: every
                # decode graph, the runner records none for it) captures those HERE,
                # once the decode warmup has bound its arenas -- never inside a request.
                capture_model_owned_graphs(self.model, _host)
                from tnd import graph_pool as _graph_pool
                logger.info("%s", _graph_pool.summary())
                # The probe's graphs are measured, then released
                # (`_measure_memory`): no prices, no planner.
                # Best-fit split prices: one
                # dummy replay per captured bucket. Not when the forward holds an
                # EP/TP collective: ranks would price buckets differently, split
                # differently, and stop meeting in the collective.
                if not probe and not self._graph_runner._collective_forward:
                    self._graph_runner.measure_replay_costs(self._replay_cost_key_inputs())
                # THE GRAPH PLANNER (csrc/core/graph_planner.h): every
                # family registers its recordings and load-time prices; from
                # here on the C++ planner chooses each step's replays and the
                # runners only execute them.
                if not probe:
                    self._graph_host = graph_family.build_host(self, _host)
                    if self._graph_host is not None:
                        self._graph_host.room = self._graph_room_bytes
                        self._graph_host.probe = self._capture_probe
                        # a recording while serving tells the KV grower what it took
                        self._graph_host.on_capture = self._graph_captured
                # The warmups and captures above ran forwards that are not
                # traffic; the graph-hit counts start with the first request.
                GRAPH_HITS.reset()
            except Exception as e:
                logger.warning(
                    "CUDA graph warmup failed (%s); graphs will capture lazily "
                    "(first-generate output may be corrupted on some prompts)", e,
                )

            # Requested vs CAPTURED — read AFTER warmup, because
            # CUDAGraphRunner.__init__ captures nothing and capture_all is what
            # fills the banks. serve.py warns before the runner exists, so it
            # can only compare against the default bucket tuple, which is false
            # in both directions. This is the check with the facts in hand.
            # It is a WARNING, not an ERROR: `serve._resolve_max_num_seqs`
            # reads `captured_buckets` next and lowers a cap auto-config chose
            # to the top captured bucket (one `auto-config:` line). Only an
            # operator-set cap stays above it and pays the eager cost below.
            _got = self._graph_runner.captured_buckets
            if _got and self._graph_runner.max_batch_size > _got[-1]:
                logger.warning(
                    "max_num_seqs=%d exceeds the largest bucket that "
                    "actually CAPTURED (%d; requested %s, captured %s). "
                    "Every decode batch above %d runs EAGER unless the cap "
                    "is lowered — measured 2026-08-11 on H100/14B, that is "
                    "1.80 ms -> 28.86 ms of host time per mixed step. Look "
                    "above for the capture failure that caused it.",
                    self._graph_runner.max_batch_size, _got[-1],
                    list(self._graph_runner.buckets), list(_got), _got[-1],
                )
            elif not _got and not getattr(self, "_decode_graphs_skipped", False):
                # (skipped on purpose: `_warm_decode_graphs` said why)
                logger.error(
                    "NO decode CUDA graph captured (requested buckets %s). "
                    "All decode runs eager.",
                    list(self._graph_runner.buckets),
                )

            # A POISONED POOL IS NOT AN EAGER FALLBACK — IT IS A DEAD PROCESS.
            #
            # "All decode runs eager" above is a legitimate, supported state:
            # a capture that fails and unwinds cleanly costs host time and
            # nothing else. But when the failed capture never released the
            # shared pool, the CUDA generator is still flagged as capturing,
            # so the eager path this would fall back to raises "Offset
            # increment outside graph capture encountered unexpectedly" in
            # `sampler.sample` on the FIRST request.
            #
            # Serving anyway is what made this expensive. On 2026-09-25 three
            # 8xH200 benchmark runs logged the line above, bound their
            # port, announced ready, and died on request 1 — ~60 minutes of
            # flagship GPU each, reported to the operator as an anonymous
            # "model forward raised". Refusing here costs the same node
            # seconds after warmup instead, and names the capture that did it.
            _fatal = _capture_refusal_reason(self._graph_runner) or _family_poison_reason()
            if _fatal is not None:
                raise RuntimeError(_fatal)

        # L1-C Phase A prefill-graph warmup (after the decode warmup so they
        # share the same graph pool's growth ordering). Failures are graceful:
        # the runner clears itself, the eager side-stream fallback is used.
        if (
            self._prefill_graph_runner is not None
            and os.environ.get("TND_DISABLE_GRAPH_WARMUP", "0") != "1"
        ):
            try:
                with torch.inference_mode():
                    self._prefill_graph_runner.capture_all(
                        barrier=_tp_capture_barrier_for(self))
                logger.info(
                    "L1-C prefill graph warmup complete — buckets %s",
                    self._prefill_graph_runner.buckets,
                )
            except Exception as e:
                logger.warning(
                    "Prefill graph warmup failed (%s); L1-C falls back to "
                    "eager prefill on the side stream", e,
                )
                self._prefill_graph_runner = None
                if "device fault" in str(e):
                    raise
        if not probe:
            self._drop_probe_prefill_hold()

    def _drop_probe_prefill_hold(self) -> None:
        """Free the probe's prefill graph runner that `_measure_memory` kept alive
        once the served pool's graphs are captured and before the KV pool settles, so the
        settle sees its memory free."""
        if getattr(self, "_probe_prefill_hold", None) is None:
            return
        self._probe_prefill_hold = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _measure_memory(self) -> None:
        """Size the KV pool from what this server needs besides its blocks,
        measured now on the probe pool `BaseModelRunner.__init__` built.

        1. Prefill transient: dummy prompt steps of R/4, R/2 and R rows at
           position 0, then two prompts of R/2 (R = `_probe_rows`). Each step's
           peak is the allocator's high-water mark above what was allocated
           before it; the forward's own read-back of the sampled tokens is the
           only sync.
        2. Graphs and buffers: every graph family captures on the probe pool, as
           it will on the real one. Device memory with them, minus device memory
           once they and the probe pool are released, minus the pool's own
           bytes, is what the real captures will take again.
        3. Context: one dummy prompt walked R rows at a time on a pool that
           holds a full-length sequence (`_walk_context`), until the peak stops
           rising.
        4. The pool: ``total * util - used - setup - prefill`` bytes of blocks
           (`compute_auto_num_gpu_blocks` with ``reserve_bytes``).

        The model supplies only its forward and its graph families, plus
        ``unbind_kv_cache`` when it binds arenas to the cache on its first
        forward (DeepSeek-V4, V4.1)."""
        from tnd import memory_probe as mp
        from tnd.config import (compute_auto_num_gpu_blocks, default_gpu_memory_utilization,
                                first_map_keeps_captures, start_pool_utilization)
        from tnd.kv_growth import first_map_blocks, kv_growth_keeps_util_share
        t0 = time.perf_counter()
        dev = torch.device(self.device)
        bs = int(self._kvb.block_size)
        rows = self._probe_rows()
        params = SamplingParams(temperature=0.0, max_new_tokens=1)
        vocab = int(self._engine_vocab_size or self.config.vocab_size)

        # Each measured step's allocator footprint: the segments it maps from an empty
        # cache (`memory_probe.prefill_reserve_with_footprint`). Its live peak alone
        # left the pool too close: 42 cache flushes per deep prompt step on 1x B200
        # (2026-11-22).
        foot: list = []

        # the largest segment a measured mixed step mapped (`_probe_mixed_step`): one more such
        # allocation is reserved on top of the footprint (`prefill_reserve_with_footprint`)
        largest: list = []

        def measure(run, segments: bool = False) -> int:
            """The live peak of ``run()`` from an emptied cache; its footprint goes to
            ``foot``; with ``segments`` the largest segment it mapped to ``largest``."""
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
            rbase = torch.cuda.memory_reserved(dev)
            before = ({sg["address"] for sg in torch.cuda.memory_snapshot()}
                      if segments else set())
            with torch.inference_mode():
                run()
            if segments:
                torch.cuda.synchronize(dev)
                largest.append(max((int(sg["total_size"]) for sg in torch.cuda.memory_snapshot()
                                    if sg["address"] not in before), default=0))
            # What the step leaves allocated is not transient: the walk's first step
            # binds the walk pool's arenas inside its forward (6.72 GiB counted at
            # 8,192 rows before this was taken off).
            kept = max(0, torch.cuda.memory_allocated(dev) - base)
            foot.append(max(0, torch.cuda.max_memory_reserved(dev) - rbase - kept))
            return torch.cuda.max_memory_allocated(dev) - base

        def step(n: int, start: int, prompts: int = 1) -> int:
            batch = mp.prompt_batch(n, start, bs, self.max_blocks_per_seq, vocab, prompts)

            def run():
                self._bind_request_slots(batch)
                self._bind_window_ring(batch, derive=True)
                self._forward_impl(batch, params)
            return measure(run)

        # the mixed step at the walk's depth (`_probe_mixed_step`): [(context, prompt rows,
        # decode rows, live peak, footprint)]
        mixed: list = []

        # the most KV tokens the serving pool could hold (`_probe_mixed_step` shares them out
        # over its decode rows): set before the walk, from the memory free then
        pool_tokens = [0]

        def mixed_at(walked: int, pool_blocks: int) -> None:
            mixed.extend(self._probe_mixed_step(walked, pool_blocks, rows, vocab, params,
                                                measure, foot, pool_tokens[0], largest))

        def used() -> int:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(dev)
            return total - free

        # 1. prefill on the probe pool; the first step binds the arenas and
        # compiles, so it is not measured. `growth`: how far the allocator's
        # cache grew over the measured steps (logged, not reserved:
        # `memory_probe.prefill_reserve`).
        step(min(bs, rows), 0)
        # the lanes' storage formats, decided before anything is measured: the
        # probe pool is rebuilt when a lane leaves the model dtype, so every
        # measurement below sees the layout that will serve
        self._decide_kv_lanes(lambda: step(rows, 0), lambda: step(min(bs, rows), 0))
        used()
        # what the probe's later steps leave allocated is read from here (`held` below)
        held0 = torch.cuda.memory_allocated(dev)
        # whether a chunk that starts past position 0 runs on this model (the
        # chunk-safety guard in `_forward_impl`)
        ctx_ok = (getattr(self.model, "handles_context_prefill", False)
                  or getattr(self.kv_cache, "_flashinfer_prefill_runner", None) is not None)
        # THE STARTUP CACHE: steps 1-3 below measure
        # numbers that are a function of the GPU model, the software, the model and the
        # runner's sizes. An entry with this start's key gives them without the fit steps,
        # the probe's graph captures (which the real captures repeat) and the context walk.
        cache_key, cache_path, cached = self._probe_cache(rows, vocab, ctx_ok)
        cached_hit = cached is not None
        t_measure = time.perf_counter()
        if cached_hit:
            fit = [(int(r), int(b)) for r, b in cached["fit"]]
            other = [(str(n), int(b)) for n, b in cached["other"]]
            walk = [(int(a), int(b)) for a, b in cached["walk"]]
            growth, setup = int(cached["growth"]), int(cached["setup"])
            live, prefill = int(cached["live"]), int(cached["prefill"])
            foot = [int(cached["footprint"])]
            mixed = [tuple(int(v) for v in m) for m in cached.get("mixed", [])]
            allowance = int(cached.get("allowance", 0))
            # what step 2 releases on a measured start: the probe pool and its arenas
            self._release_kv()
            used()
            # The measured start's fit steps, captures and walk left tensors allocated that
            # this start has not made yet (1x B200, V4-Flash: 1.40 GiB). The pool must not
            # take their memory, or this start's pool is larger than a measured start's and
            # the state, once made in a served step, comes out of the prompt step's margin.
            held = torch.cuda.memory_allocated(dev) - held0
            extra = max(0, int(cached.get("held_at_pool", 0)) - held)
        else:
            foot.clear()            # the measured steps only, not the binding and lane steps
            r0 = torch.cuda.memory_reserved(dev)
            fit = [(r, step(r, 0)) for r in sorted({max(1, rows // 4), max(1, rows // 2), rows})]
            other = [("2 prompts", step(rows // 2, 0, prompts=2))] if rows >= 2 else []
            growth = torch.cuda.memory_reserved(dev) - r0
            # 2. graphs and buffers
            self._setup_graphs(probe=True)
            u1 = used()
            probe_bytes = self._kv_pool_bytes(self.num_gpu_blocks)
            # the probe's prefill graph runner stays alive until the served pool's
            # prefill graphs are captured (`_drop_probe_prefill_hold`). Freed here, the served
            # 128 bucket's warm-up faulted in FlashInfer paged prefill on every cold start
            # with overlap on (1x B200, 2026-12-07; kept alive: 2 of 2 served). What it holds
            # is counted back into `setup` (what a start without the hold measured) and kept
            # out of `held_at_pool`, so cached entries mean what they meant before.
            hold = self._prefill_graph_runner
            hold_res, hold_alloc = hold.footprint() if hold is not None else (0, 0)
            self._release_kv()
            self._probe_prefill_hold = hold
            u2 = used()
            setup = max(0, u1 - u2 - probe_bytes + hold_res)
            # 3. context. The pool can never hold more than the memory free now beyond the
            # captures and the prompt-only reserve: the decode rows' shared-out context
            # (`memory_probe.mixed_step_shape`).
            fit_live = mp.prefill_reserve(rows, fit, [p for _, p in other])
            pool_tokens[0] = (max(0, torch.cuda.mem_get_info(dev)[0] - setup - fit_live)
                              // max(1, self._kv_pool_bytes(1)) * bs)
            walk, g = self._walk_context(rows, step, mixed_at) if ctx_ok else ([], 0)
            growth = max(0, growth, g)
            # the mixed step's live peak and footprint are measured needs like the walk's
            # (its footprint went to `foot` in `measure`)
            other = other + [(f"depth {p}+{d}", lv) for _c, p, d, _cd, lv, _f, _l in mixed]
            live = mp.prefill_reserve(rows, fit, [p for _, p in other] + [p for _, p in walk])
            measured = any(m[2] > 0 for m in mixed)
            allowance = max((m[6] for m in mixed), default=0) if measured else 0
            prefill = mp.prefill_reserve_with_footprint(live, foot, [p for _, p in walk],
                                                        mixed_measured=measured,
                                                        allowance=allowance)
            extra = 0
            cached = {"fit": fit, "other": other, "walk": walk, "growth": growth, "setup": setup,
                      "live": live, "prefill": prefill, "footprint": max(foot, default=0),
                      "mixed": [list(m) for m in mixed], "allowance": allowance,
                      "held_at_pool": torch.cuda.memory_allocated(dev) - held0 - hold_alloc}
            if cache_key is not None:
                from tnd import startup_cache as sc
                sc.store("memory_probe", cache_key, cache_path, cached,
                         time.perf_counter() - t_measure, describe=f"{rows} rows")
        # read again at the KV growth's settle (`_settle_probe_cache`)
        self._probe_cache_state = {"key": cache_key, "path": cache_path, "value": cached,
                                   "hit": cached_hit, "held0": held0}
        if extra:
            logger.info("startup cache: memory_probe: %.2f GiB the measured start held after its "
                        "probe is kept out of the pool", extra / mp.GIB)
        # 4. the pool
        free, total = torch.cuda.mem_get_info(dev)
        util = self.gpu_memory_utilization
        util = default_gpu_memory_utilization(total) if util is None else util
        keep_share, _ = kv_growth_keeps_util_share(
            types.SimpleNamespace(gpu_memory_utilization=self.gpu_memory_utilization))
        # A model with per-request state outside the KV blocks (`allocate_request_state`)
        # has that state in `used_bytes`, which the default util never priced: price the
        # start pool from free memory when `Grower` ignores util anyway.
        pool_util = start_pool_utilization(
            util, holds_request_state=callable(getattr(self.model, "allocate_request_state", None)),
            keeps_util_share=keep_share)
        n = compute_auto_num_gpu_blocks(
            self._kvb.sizing_config, block_size=bs, dtype=self._kvb.size_dtype,
            free_bytes=free, total_bytes=total, used_bytes=total - free,
            gpu_memory_utilization=pool_util, max_batch_size=self.max_batch_size,
            max_blocks_per_seq=self.max_blocks_per_seq,
            max_num_batched_tokens=self.max_num_batched_tokens,
            per_block_bytes=self._kvb.arena_bytes_per_block,
            reserve_bytes=setup + prefill + extra)
        # Under TP every rank must build the SAME pool, and each one measured
        # its own free memory, so take the minimum before anything is
        # allocated. A rank with fewer blocks has a lower `trash_block`, and
        # the compressor feed's exchange writes another rank's trash id into
        # this rank's arena (`tp_agree_pool_blocks` has the full story).
        _tp_ch = getattr(self, "_tp_batch_channel", None)
        if _tp_ch is not None:
            from tnd._tp_runner import tp_agree_pool_blocks
            from tnd.config import tp_rank
            n = tp_agree_pool_blocks(_tp_ch, tp_rank(), n)
        self.memory_probe = mp.MemoryProbe(
            rows=rows, fit_points=fit, other_peaks=other, walk=walk,
            reserved_growth=growth, prefill_bytes=prefill, setup_bytes=setup, blocks=n,
            live_bytes=live, footprint=max(foot, default=0), mixed=list(mixed),
            allowance=int(allowance),
            seconds=time.perf_counter() - t0,
            budget={"total": total, "util": util, "budget": int(total * util),
                    "used": total - free})
        logger.info("%s", self.memory_probe.line() + (
            f" [fit points, walk, reserves and graph bytes from the startup cache, {cache_path}]"
            if cached_hit else ""))
        self._prefill_reserve_bytes = prefill
        # the model's own first-chunk log compares its peak with this
        self.model._prefill_reserve = prefill
        STEP_PROFILE.reset()
        # The capacity: every block the GPU could hold if nothing but the setup
        # needed memory. Address space only; the first map (`first_map_blocks`) is
        # mapped now, `Grower.settle` maps the rest after the last capture.
        first = first_map_blocks(n, setup, self._kv_pool_bytes(1),
                                 first_map_keeps_captures(util, pool_util, keep_share))
        space = self._kv_space(n, (free - setup) // self._kv_pool_bytes(1), first=first)
        if space is not None and first < n:
            logger.info("KV pool: %d of the %d blocks the probe priced mapped before the graph "
                        "captures; the GPU share outside util %.2f is kept or the pool was priced "
                        "from free memory, so the captures' price (%.2f GiB) stays free "
                        "until the pool settles after them",
                        first, n, util, setup / mp.GIB)
            n = first
        self.num_gpu_blocks = n
        try:
            self._build_kv_cache(space.capacity if space is not None else n, space=space)
            # State a model builds per pool on its first forward (gpt-oss: the sink
            # runners; DeepSeek-V4.1: V41PagedRunner's arenas) is built here, before
            # KV growth reads free memory and before host-tier attachment queries
            # `host_tier_spec`. A model that captures graphs builds it during capture;
            # one that captures none (e.g. window_planes > 0 or --no-cuda-graph) would
            # otherwise leave arenas unbound until the first request, crashing host-tier
            # startup or allocating inside the one-step margin
            # (`TndGptOssForCausalLM.prepare_kv_cache`, `V41ServeModel.prepare_kv_cache`).
            prepare = getattr(self.model, "prepare_kv_cache", None)
            if callable(prepare):
                before = torch.cuda.mem_get_info(dev)[0]
                prepare(self.kv_cache)
                logger.info("KV pool: %s prepared its per-pool state on the serving pool: %.2f GiB",
                            type(self.model).__name__,
                            (before - torch.cuda.mem_get_info(dev)[0]) / mp.GIB)
        except torch.cuda.OutOfMemoryError as e:
            # `compute_auto_num_gpu_blocks` raises a starved pool to its floor and lets the
            # engine try. When the whole card cannot hold even that next to the measured
            # reserves, the try ends here: Qwen3-14B (27.51 GB) on one 32 GB RTX 5090,
            # 2026-12-17, the 512-block floor left no room for FlashInfer's 384 MB
            # workspaces. Stop with the numbers, not an allocator traceback.
            self._release_kv()
            from tnd.config import KVPoolStarved
            raise KVPoolStarved(
                f"the model does not fit this GPU with a usable KV pool: {n} blocks of "
                f"{self._kv_pool_bytes(1) * 1024 / mp.GIB:.2f} MiB ({n * int(self._kvb.block_size)} "
                f"tokens) plus the measured reserves ({(setup + prefill) / mp.GIB:.2f} GiB) "
                f"do not fit in {free / mp.GIB:.2f} GiB free after the weights "
                f"({total / mp.GIB:.2f} GiB card). Use more GPUs (tensor parallelism), a "
                f"GPU with more memory, or a smaller model. ({e})") from None
        if space is not None:
            from tnd.kv_growth import Grower, device_memory
            logger.info("KV pool: %d blocks mapped of %d reserved (the allocation line above "
                        "counts the reserved address space; memory is mapped per block)",
                        n, space.capacity)
            self._kv_grower = Grower(
                space, self.memory_probe, util, mem=device_memory(dev),
                set_blocks=lambda b: setattr(self, "num_gpu_blocks", int(b)), block_size=bs,
                step_rows=self._step_rows(rows))
        self._kv_probe_pending = False
        log_gpu_memory("after kv (measured)", self.device)

    def _replay_cost_key_inputs(self) -> dict | None:
        """What the decode graphs' replay prices depend on beyond the graph runner's own sizes
        (`CUDAGraphRunner.replay_cost_key`): the checkpoint (`startup_cache.model_identity`),
        the dtype, the KV layout and the parallel layout. None when a fact cannot be read:
        the prices are then measured and not cached."""
        from tnd import startup_cache as sc
        from tnd.config import ep_world_size, tp_world_size
        try:
            args = getattr(self, "_load_args", None) or {}
            spec = getattr(self, "kv_spec", None)
            bs = int(self._kvb.block_size)
            return {
                "checkpoint": sc.model_identity(args.get("model_name_or_path"),
                                                args.get("revision")),
                "quantization": args.get("quantization"),
                "dtype": str(getattr(self, "dtype", None)),
                "block_size": bs,
                "kv_bytes_per_block": self._kv_pool_bytes(1),
                "kv_spec": spec.summary(bs) if spec is not None else None,
                "lanes": [[d.lane, d.format]
                          for d in (getattr(self, "kv_lane_decisions", None) or [])],
                "parallel": [ep_world_size(), tp_world_size()],
            }
        except Exception as e:  # noqa: BLE001 -- no key: measure, keep nothing
            logger.warning("startup cache: decode_graph_replay_costs: no key (%s: %s); measuring",
                           type(e).__name__, e)
            return None

    def _probe_cache(self, rows: int, vocab: int, ctx_ok: bool) -> tuple:
        """``(key, path, value)`` of this start's memory-probe entry in the startup cache
        (`tnd.startup_cache.lookup`); ``value`` None on a miss. ``(None, None, None)`` when
        the probe is not cached: the cache is off, or tensor parallelism (its ranks capture
        and size the pool together, and there is no agreement round for a hit yet).

        The key holds every file of the ``tnd`` package, every set ``TND_*`` flag but the
        per-run ones, ``PYTORCH_CUDA_ALLOC_CONF``, the model's config, the runner's sizes,
        the KV spec after the lane decision and the parallel layout. Under expert
        parallelism a hit counts only when every rank hit (`agree_all_ok`): a rank that
        skips the probe's captures and walk while a peer runs them would leave the peer
        waiting inside a forward's exchange."""
        from tnd import startup_cache as sc
        from tnd.config import ep_rank, ep_world_size, tp_world_size
        if sc.mode() == "off" or tp_world_size() > 1 or getattr(self, "_tp_batch_channel", None):
            return None, None, None
        try:
            cfg = self.config.to_dict() if hasattr(self.config, "to_dict") else dict(vars(self.config))
            cfg = {k: v for k, v in cfg.items() if not k.startswith("_") and "name_or_path" not in k}
            spec = getattr(self, "kv_spec", None)
            bs = int(self._kvb.block_size)
            inputs = {
                "model": type(self.model).__name__,
                "config": cfg,
                "dtype": str(getattr(self, "dtype", None)),
                "rows": int(rows), "vocab": int(vocab), "ctx_ok": bool(ctx_ok),
                "block_size": bs, "max_batch_size": int(self.max_batch_size),
                "max_blocks_per_seq": int(self.max_blocks_per_seq),
                "max_num_batched_tokens": int(self.max_num_batched_tokens or 0),
                "kv_bytes_per_block": self._kv_pool_bytes(1),
                "kv_spec": spec.summary(bs) if spec is not None else None,
                "lanes": [[d.lane, d.format] for d in (getattr(self, "kv_lane_decisions", None) or [])],
                "ep": [ep_world_size(), ep_rank()],
            }
            if self._serves_pairs():
                # the mixed step measured MTP pairs (`_probe_mixed_step`); an MTP-off key
                # keeps its form
                inputs["decode_tokens"] = 2
            env_names = [n for n in os.environ if n.startswith("TND_")] + ["PYTORCH_CUDA_ALLOC_CONF"]
            key, path, value = sc.lookup("memory_probe", inputs, code=sc.tnd_package_files(),
                                         env_names=env_names, device=self.device)
        except Exception as e:  # noqa: BLE001 -- no key: measure, keep nothing
            logger.warning("startup cache: memory_probe: no key (%s: %s); measuring",
                           type(e).__name__, e)
            key = path = value = None
        from tnd._ep_load_agree import agree_all_ok, runner_exchange
        exchange = runner_exchange(self)
        if exchange is not None:
            hit = agree_all_ok(exchange, value is not None, torch.device(self.device))
            if value is not None and not hit:
                logger.info("startup cache: memory_probe: this rank has an entry but a peer "
                            "does not; every EP rank measures")
                value = None
        if value is not None:
            logger.info("startup cache: hit memory_probe [%d rows] -- the probe's fit steps, "
                        "graph captures and context walk are skipped (%s)", rows, path)
        return key, path, value

    def _release_for_prompt_step(self, batch: dict) -> bool:
        """Release the allocator's free cached blocks before a prompt step whose measured
        margin the free device memory does not hold. Returns whether it released.

        The startup probe measures each step's footprint from an EMPTY cache
        (`_measure_memory`'s ``measure``), and the KV growth keeps that much free
        (`memory_probe.step_margin`). A served step finds the cache holding the blocks of the
        steps before it, cut for other shapes (16,384 against 16,386 rows, one prompt against
        six). It takes cached blocks first; when a request fits none, the allocator frees the
        fully free segments and retries, but the segments the step already split stay, with
        free tails too short for the next request. 1x B200, V4-Flash, `keep` 5.99 GiB against a
        5.94 GiB footprint: three steps ran out of memory holding 4.9-5.5 GiB at a 256-512 MiB
        request with 0.17-0.23 GiB free (2026-11-23). Released first,
        the step allocates as the probe measured it.

        Only when free memory is short of the step's margin (so the step would have to reuse
        the cache): the release waits for the device, which a step that fits the free memory
        does not need to pay. ``TND_RELEASE_BEFORE_PROMPT=0`` turns it off (an A/B).

        NOT WHEN THE CACHE ALREADY HOLDS A PROMPT STEP AT LEAST THIS LARGE (`_note_prompt_cache`).
        Once the KV pool has grown to leave one step's margin, free memory is short of it after
        every prompt step: the margin sits in the cache, as the segments of the step before.
        Releasing them and allocating them again cost every prompt step one device sync, the
        frees and 7-12 fresh device allocations (1x B200 trace, 8,192-row steps: released on
        100 % of `q_nc` prompt steps). Those segments were cut by a step of at least this
        step's rows, so this step's requests fit them as the probe measured; a smaller or
        equal step reuses them. A larger step, or a cache something else released since
        (`torch.cuda.memory_reserved` fell), is released as before. The check reads the
        allocator's counters only, no driver call."""
        self._last_release = False
        probe = getattr(self, "memory_probe", None)
        nd = int(batch.get("num_decodes", 0) or 0)
        # The decode region's TOKENS, not its rows: a verify row carries 1 + K tokens
        # (`num_decode_tokens`, the bridge's and `batch_to_dict_`'s key; one per row when
        # absent). Counting rows made a verify-only step look like a prompt step and
        # wait for the device here, inside the async launch.
        ndt = int(batch.get("num_decode_tokens", nd) or nd)
        p = int(batch.get("num_tokens", 0) or 0) - ndt
        if (probe is None or p <= 0 or not _RELEASE_BEFORE_PROMPT
                or not str(self.device).startswith("cuda")):
            return False
        if self._prompt_cache_covers(p + nd):
            return False
        from tnd.memory_probe import step_margin
        need = step_margin(min(p, int(probe.rows)), probe, p + ndt)
        free = torch.cuda.mem_get_info(self.device)[0]
        if free >= need:
            return False
        torch.cuda.empty_cache()
        self._last_release = True
        self._prompt_cache_held = None
        return True

    def _prompt_cache_covers(self, rows: int) -> bool:
        """True when the allocator's cache still holds the segments of a prompt step of at
        least ``rows`` rows (`_note_prompt_cache`): nothing has released them since, so the
        reserved bytes did not fall below what they were after that step."""
        held = getattr(self, "_prompt_cache_held", None)
        if not _RELEASE_REUSE_CACHE or held is None or int(rows) > held[0]:
            return False
        return int(torch.cuda.memory_reserved(self.device)) >= held[1]

    def _note_prompt_cache(self, batch: dict) -> None:
        """After a prompt step's forward is launched: its transient tensors are back in the
        allocator's cache (stream-ordered, on this stream). Remember the most rows a prompt
        step has run since the cache was last released, and the reserved bytes now, for
        `_release_for_prompt_step`. A decode-only step changes nothing."""
        if not _RELEASE_BEFORE_PROMPT or not str(getattr(self, "device", "")).startswith("cuda"):
            return
        nd = int(batch.get("num_decodes", 0) or 0)
        rows = int(batch.get("num_tokens", 0) or 0)
        if rows - nd <= 0:
            return
        held = getattr(self, "_prompt_cache_held", None)
        reserved = int(torch.cuda.memory_reserved(self.device))
        if held is not None and reserved >= held[1]:
            rows = max(rows, held[0])
        self._prompt_cache_held = (rows, reserved)

    def _step_rows(self, rows: int) -> int:
        """The most rows one step can carry: ``rows`` prompt rows (the probe's, the
        per-step prefill budget) plus one row per running request, within the step
        token cap. One B200, V4-Flash: min(8,192, 4,096 + 128) = 4,224. The step cap
        alone (8,192, the parser default) is no bound: the prefill budget stops the
        prompt rows at 4,096 first."""
        cap = int(self.max_num_batched_tokens or 0) or (int(rows) + int(self.max_batch_size))
        return min(cap, int(rows) + int(self.max_batch_size))

    def _kv_space(self, n: int, cap: int, first: int | None = None):
        """A `tnd.kv_growth.KvSpace` for a pool of ``n`` blocks that can grow to
        ``cap``, or None, with the reason logged, when the pool stays fixed
        (the growable KV pool's rule). ``first``: the blocks mapped now
        (`kv_growth.first_map_blocks`; default ``n``)."""
        from tnd import kv_cache as distributed_ops
        from tnd.config import tp_world_size
        from tnd.kv_growth import KvSpace, load_vmm_lib
        k = self._kvb
        why, lib = None, None
        if cap <= n:
            why = "no memory past the measured blocks"
        elif distributed_ops.rdma_enabled():
            why = "RDMA registers a fixed range"
        elif getattr(self, "_tp_group", None) is not None and tp_world_size() > 1:
            why = ("TP: rank 0 schedules the ids every rank writes, and growth has no "
                   "agreement round yet")
        elif k.arena_bytes_per_block is not None and not k.v4_ratios and not k.kv_lora_rank:
            why = "the model allocates its own KV arenas"
        else:
            lib = load_vmm_lib()
            if lib is None:
                why = "no libtnd_alloc.so with tnd_vmm_arena_*"
        if why is not None:
            logger.info("KV pool: fixed at %d blocks (%s)", n, why)
            return None
        return KvSpace(cap, n if first is None else min(int(first), n), self.device, lib)

    def attach_kv_engine(self, grow, cap=None, keep_util_share: bool = True,
                         why: str = "", budget=None) -> None:
        """Hand the KV growth policy the engine's ``grow(n) -> bool`` and
        ``cap(rows)``: `_paged_core.EngineCore.grow_blocks` /
        `set_prefill_memory_cap`, or the same pair on `_tnd_server.Server`. A
        fixed pool ignores it.

        ``keep_util_share`` False: nobody set ``gpu_memory_utilization`` and no
        collective allocates after startup, so the pool grows now into all free
        memory beyond one prompt step's measured margin (`kv_growth.Grower.settle`).
        ``why`` names the reason in the startup line. ``budget``: the engine's
        prompt-memory API (``set_prompt_memory_ladder``, ``set_prompt_memory_room``,
        ``prompt_memory_decision``), so it picks each step's prompt rows from the
        memory the KV pool leaves (`kv_growth.Grower.attach_budget`)."""
        # The variants no load-time step reaches, on this rank alone (no exchange), on every
        # path: a served step that compiles stalls its EP group, and on one GPU its batch.
        self._warm_kernel_variants()
        # The MoE tile classes a served step can reach (plan W6.4). Called through the class,
        # as `_serves_pairs` is, so a runner stub that drives this method needs no copy of it.
        GenerationModelRunner._warm_moe_tiles(self)
        if keep_util_share and self._ep_warm_wanted():
            # Under EP the grower keeps the util share, so `_measure_serve_step` (which
            # warms the serving kernels on one GPU) does not run. The warm part runs here
            # instead, in lockstep on every rank, before the pool grows
            # (so no rank compiles inside a served step). Every rank calls
            # attach_kv_engine with the same `keep_util_share`, so every rank warms.
            self._warm_serve_steps_ep()
        if self._kv_grower is not None:
            if not keep_util_share:
                self._measure_serve_step()
            self._log_stream_buffers()
            # After the serving-step measure: it sets the grower's keep, and the probe-cache
            # settle adds the bytes a start from the cache has not used yet on top of it.
            self._settle_probe_cache()
            # A hybrid linear-attention model (`needs_slot_owner_table`) keeps its full prompt
            # chunk where the start-up price table has no price for it: its 8,192-row chunk
            # was 10-14 % cheaper per prompt token than 4,096 (1x H200, Qwen3.6, run
            #), and a missing price halved it. Every other
            # model keeps the half-budget floor measured on DeepSeek-V4-Flash.
            self._kv_grower.attach(
                grow, cap, keep_util_share=keep_util_share, why=why, budget=budget,
                no_price_floor="top" if self.needs_slot_owner_table() else "half")
            if not keep_util_share:
                log_gpu_memory("after kv growth", self.device)

    @staticmethod
    def stream_buffers_line() -> str:
        """What the per-stream buffers hold before the KV pool settles: the streams
        `tnd.graph_pool.stable_stream` made, and, when that module is loaded, the FlashInfer
        sparse decode workspace sets (`tnd.kernels.v4_fi_sparse_decode._ws`: one per stream
        that ran the kernel eagerly, keyed ``(device, stream)``, plus one for captured calls,
        keyed ``(device, None)``). Read here so the kernel file stays as it is. A start whose
        memory probe was measured and a start whose probe came from the startup cache must
        print the same counts."""
        import sys
        from tnd.graph_pool import stable_streams
        names = [n for n, _ in stable_streams()]
        line = f"streams: {len(names)} stable ({', '.join(names) or 'none'})"
        fi = sys.modules.get("tnd.kernels.v4_fi_sparse_decode")
        ws = getattr(fi, "_ws", None) if fi is not None else None
        if isinstance(ws, dict):
            eager = sum(1 for k in ws if k[1] is not None)
            nbytes = sum(int(w.numel()) + int(c.numel()) for w, c in ws.values())
            line += (f"; FlashInfer sparse decode workspace sets: {eager} eager + "
                     f"{len(ws) - eager} for captured calls, {nbytes / (1 << 30):.2f} GiB")
        return line

    def _log_stream_buffers(self) -> None:
        try:
            logger.info("KV growth: before the pool settles, %s", self.stream_buffers_line())
        except Exception as e:  # noqa: BLE001 -- a log line never stops the start
            logger.warning("KV growth: stream buffer line failed (%s: %s)", type(e).__name__, e)

    def _settle_probe_cache(self) -> None:
        """Before the KV growth settles: the memory-probe entry's ``nonpool_at_settle``, the
        device memory a measured start uses at this point besides its KV pool (allocator
        cache emptied). A measured start writes it into its entry; a start whose probe came
        from the entry keeps the bytes it does not use yet out of the pool's growth
        (``Grower.keep``), so it ends with the measured start's pool. Those bytes are state the
        probe's walk and captures made (1x B200, V4-Flash: about 1.2 GiB of tensors plus graph
        pool slack); a start from the entry makes it later, in a served step, and without
        this it would come out of the prompt step's margin. Device memory, not the allocator's
        count: the measured start's graph pools also hold more reserved, unallocated bytes
        (2026-11-23, `sc3`: kept by allocated bytes, the pool came out 4.6 % larger)."""
        st = getattr(self, "_probe_cache_state", None)
        self._probe_cache_state = None
        g = self._kv_grower
        if not st or st.get("value") is None or g is None:
            return
        dev = torch.device(self.device)
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(dev)
        nonpool = int(total - free) - int(g.space.mapped_bytes())
        if st["hit"]:
            want = st["value"].get("nonpool_at_settle")
            extra = max(0, int(want) - nonpool) if want is not None else 0
            if extra:
                g.keep += extra
                logger.info("startup cache: memory_probe: the KV growth keeps %.2f GiB more free: "
                            "the measured start used %.2f GiB besides its pool at this point, this "
                            "one %.2f", extra / (1 << 30), int(want) / (1 << 30), nonpool / (1 << 30))
        elif st.get("key") is not None:
            from tnd import startup_cache as sc
            try:
                sc.write_entry(st["path"], st["key"], dict(st["value"], nonpool_at_settle=nonpool))
            except Exception as e:  # noqa: BLE001 -- the entry stays without it
                logger.warning("startup cache: memory_probe: could not add nonpool_at_settle (%s)", e)

    def _measure_serve_step(self) -> None:
        """Measure what the serve loop's steps take from free memory, on the served pool
        and before it grows, and hand it to the grower (`Grower.measured_serve_step`).

        The probe's margin (`memory_probe.step_margin`) is the live peak of a greedy
        `_forward_impl` on the load thread. The serve loop calls `forward_launch` /
        `forward_collect` from its own thread, samples, and mixes decode rows into prompt
        steps. 1x H100, gpt-oss-120b, growth left 0.27 GiB free for a
        0.26 GiB margin. The first served step took 0.10 GiB more device memory (0.07 GiB
        outside torch, 0.03 GiB in torch), then its 198 MiB logits allocation found
        164 MiB free and failed.

        4x B300, V4-Flash, copy2 died at its first launch of
        `_topk_entries_wide_kernel` (`Triton Error [CUDA]: out of memory` in
        `load_binary`). Growth had kept exactly the 16.16 GiB margin, and loading a kernel
        module takes device memory that margin never counted.

        So the steps of `memory_probe.serve_steps` run here through `forward_launch`, with
        the default request's sampling: a prompt chunk, a context walk to the probe's
        deepest chunk with a decode row at its end, one-token prompts, a decode step at the
        row cap, and the decode rows beside a prompt chunk. Thread one runs them once and
        keeps for good what any first serving step builds: every kernel module those step
        kinds launch (Triton binaries, DeepGEMM JIT, FlashInfer), library handles, stores.
        Warming beats a slack term: a loaded module costs nothing later, and the bytes it
        took are already gone from the free memory growth reads. Thread two runs
        them again and is read, step by step (`memory_probe.serve_step_cost`): the reserved
        peak above what the step left behind, and free memory not given back. Thread one
        has exited by then, as the serve thread will, so what thread two leaves behind is
        what the serve thread will add.

        A step that runs out of memory here, before the pool grows, cannot run while
        serving either: the start stops with the readings. Another failure keeps the
        probe's margin and says so."""
        import threading
        from tnd import memory_probe as mp
        g = self._kv_grower
        dev = torch.device(self.device)
        rows = int(g.rows)
        vocab = int(self._engine_vocab_size or self.config.vocab_size)
        cap = int(self.max_num_batched_tokens or 0) or g.step_rows
        steps: list = []
        params = SamplingParams()

        def reading() -> tuple[int, int, int]:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            return (int(torch.cuda.mem_get_info(dev)[0]), int(torch.cuda.memory_reserved(dev)),
                    int(torch.cuda.memory_allocated(dev)))

        def run(measure: bool) -> list:
            out = []
            for label, batch in steps:
                f0, _, a0 = reading()
                torch.cuda.reset_peak_memory_stats(dev)
                # These batches come from memory_probe.serve_steps, not the engine, so they
                # carry no window_block_table: a window-ring model (gpt-oss) builds its ring
                # arrays itself, as the startup probe does (derive=True). Without this the
                # measurement raised and growth kept only the probe margin.
                self._derive_window_ring = True
                try:
                    self.forward_launch(batch, params, None, 0)
                finally:
                    self._derive_window_ring = False
                self.forward_collect(0)
                torch.cuda.synchronize(dev)
                peak, live = (int(torch.cuda.max_memory_reserved(dev)),
                              int(torch.cuda.max_memory_allocated(dev)) - a0)
                f1, r1, _ = reading()
                if measure:
                    out.append((label, mp.serve_step_cost(f0, f1, peak, r1), live))
            return out

        def on_thread(measure: bool, name: str) -> list:
            box: dict = {}

            def body():
                try:
                    box["out"] = run(measure)
                except BaseException as e:  # noqa: BLE001 -- re-raised on the caller's thread
                    box["err"] = e
            t = threading.Thread(target=body, name=name, daemon=True)
            t.start()
            t.join()
            if "err" in box:
                raise box["err"]
            return box["out"]

        steps_before = g.steps
        free_before = reading()[0]
        try:
            walk = getattr(g.probe, "walk", None) or []
            steps.extend(mp.serve_steps(rows, int(self.max_batch_size),
                                        int(self._kvb.block_size), int(self.max_blocks_per_seq),
                                        vocab, cap, int(self.num_gpu_blocks),
                                        depth=int(walk[-1][0]) if walk else 0,
                                        pairs=self._serves_pairs()))
            on_thread(False, "tnd-serve-step-first")
            first = free_before - reading()[0]
            logger.info("KV growth: kernels warmed before the pool grows, by %d serving steps "
                        "through forward_launch (every Triton, DeepGEMM and FlashInfer module "
                        "these steps launch is loaded now; they kept %.2f GiB): %s",
                        len(steps), max(0, first) / mp.GIB,
                        "; ".join(lbl for lbl, _ in steps))
            got = on_thread(True, "tnd-serve-step-read")
        except torch.cuda.OutOfMemoryError as e:
            free, total = torch.cuda.mem_get_info(dev)
            raise RuntimeError(
                f"KV pool: a serving step ran out of GPU memory before the pool grew "
                f"({self.num_gpu_blocks} blocks mapped, free {free / mp.GIB:.2f} GiB of "
                f"{total / mp.GIB:.2f} GiB, allocated "
                f"{torch.cuda.memory_allocated(dev) / mp.GIB:.2f} GiB, probe margin "
                f"{g.margin / mp.GIB:.2f} GiB). The server would accept requests and serve "
                f"none, so it stops here. Steps: {', '.join(lbl for lbl, _ in steps)}. "
                f"{e}") from e
        except Exception as e:  # noqa: BLE001 -- the probe's margin still applies
            logger.warning("KV growth reserve = %.2f GiB -- the probe's margin only: the "
                           "serving steps could not be measured (%s: %s)",
                           g.margin / mp.GIB, type(e).__name__, e)
            return
        finally:
            g.steps = steps_before
            STEP_PROFILE.reset()
        keep = g.measured_serve_step([c for _, c, _ in got])
        transient, persistent = g.serve_step
        top = max(got, key=lambda s: s[1][0])
        logger.info("KV growth: serving steps on a fresh thread: %s; the first serving thread "
                    "kept %.2f GiB for good",
                    "; ".join(f"{lbl}: transient {c[0] / mp.GIB:.2f} GiB, live peak "
                              f"{live / mp.GIB:.2f} GiB, left allocated {c[1] / mp.GIB:.2f} GiB"
                              for lbl, c, live in got),
                    max(0, first) / mp.GIB)
        logger.info("KV growth reserve = %.2f GiB -- measured peak of a %d-token prompt step "
                    "(the serve loop's steps through forward_launch on a fresh thread with "
                    "default sampling, after a first thread kept the one-time state: largest "
                    "transient %.2f GiB at the %s, as reserved bytes so allocator rounding and "
                    "fragmentation count; left allocated %.2f GiB; probe margin %.2f GiB; "
                    "reserve = max(transient, probe margin) + left allocated)",
                    keep / mp.GIB, rows, transient / mp.GIB, top[0], persistent / mp.GIB,
                    g.margin / mp.GIB)

    #: The served-step warm's wall time on this rank, seconds (None: it did not run). The
    #: server hands it to the EP convoy as the busy bound's seed
    #: (`Server.set_convoy_busy_seed_ms`).
    ep_serve_warm_seconds = None

    def _ep_warm_wanted(self) -> bool:
        """Run the served-step warm under EP (`_warm_serve_steps_ep`)? Yes when this rank
        exchanges with peers (EP world above 1, a dispatcher attached) and no tensor
        parallelism runs beside it (its followers replay rank 0's batches; not covered).
        ``TND_EP_SERVE_WARM=0`` skips it, for the A/B only. The same answer on every rank:
        each reads the launcher's environment and the same model."""
        from tnd.config import ep_world_size, tp_world_size
        if os.environ.get("TND_EP_SERVE_WARM", "1").strip() == "0":
            logger.warning("EP serve warm: skipped (TND_EP_SERVE_WARM=0): a served step may "
                           "compile kernels while its peers wait")
            return False
        return (ep_world_size() > 1 and tp_world_size() <= 1
                and getattr(self, "_ep_dispatcher", None) is not None)

    def _warm_kernel_variants(self) -> None:
        """Compile the model's kernel variants that no load-time step reaches, before the
        server is ready (`tnd.kernels.v4_variant_warm`, DeepSeek-V4: the model's
        ``warm_kernel_variants``). 4x B300, V4-Flash, EP4, 099c3bd64: after the EP serve warm
        the measured cells compiled 82 Triton variants inside served steps (3.44 s), each one
        stalling the group. Rank-local: no exchange, so no lockstep. A model without the
        method, a CPU device, or ``TND_KERNEL_VARIANT_WARM=0`` (for the A/B only) skips it; a
        failure is logged and the start goes on (the variant then compiles when served)."""
        warm = getattr(self.model, "warm_kernel_variants", None)
        if warm is None or torch.device(self.device).type != "cuda":
            return
        if os.environ.get("TND_KERNEL_VARIANT_WARM", "1").strip() == "0":
            logger.warning("kernel variant warm: skipped (TND_KERNEL_VARIANT_WARM=0): a served "
                           "step may compile a variant no load-time step reached")
            return
        try:
            line = warm(torch.device(self.device), block_size=int(self._kvb.block_size),
                        max_blocks_per_seq=int(self.max_blocks_per_seq),
                        max_rows=int(self.max_batch_size),
                        max_tokens=int(self.max_num_batched_tokens or 0) or 1)
        except Exception as e:  # noqa: BLE001 -- the variants then compile when served
            logger.warning("kernel variant warm: stopped (%s: %s); a served step may compile "
                           "a variant no load-time step reached", type(e).__name__, e)
            return
        logger.info("%s", line)

    def _moe_warm_m_max(self) -> int:
        """The most tokens one step can carry through a MoE layer: the step token cap, else
        the grower's most rows per step, else the probe's prompt rows plus the decode rows
        (`_step_rows`). The same bound `_measure_serve_step` uses; no new constant."""
        cap = int(self.max_num_batched_tokens or 0)
        if cap:
            return cap
        rows = int(getattr(getattr(self, "_kv_grower", None), "step_rows", 0) or 0)
        if rows:
            return rows
        return self._step_rows(int(getattr(getattr(self, "memory_probe", None), "rows", 0) or 0))

    @staticmethod
    def _moe_tile_warm_refusal(layer) -> str | None:
        """Why ``fused_experts`` is not this MoE layer's entry, or None when it is. The warm
        runs ``fused_experts``; a layer on another entry has its own warm or none."""
        if not getattr(layer, "_use_fused", False):
            return "the layer runs the per-expert loop (TND_DISABLE_FUSED_MOE), not fused_experts"
        if getattr(layer, "_ep_dispatcher", None) is not None or getattr(layer, "ep_world", 1) > 1:
            return ("expert parallelism runs fused_experts_slots behind an exchange "
                    "(the EP serve warm covers those steps)")
        if getattr(layer, "_int4_resident", False):
            return "packed-int4 experts run fused_experts_w4a16"
        return None

    def _warm_moe_tiles(self) -> None:
        """Run ``fused_experts`` once for every tile config and Triton variant the lookup can
        pick for 1 .. the step's token cap, before the server is ready, so no served step
        compiles a MoE kernel (plan W6.4).

        1x B200, Qwen3-30B-A3B bf16 (E=128, N=768): the load captured decode buckets up to
        128 and ran the probe step at the prompt budget. `_default_rule_config` has six tile
        classes below 8,192 tokens, so a served prompt step of M = 300 compiled a class that
        no load-time step ran. A tuned table (H100, borrowed by H200) has the same gap at
        its own M keys. `tnd.kernels.fused_moe_triton.moe_tile_classes` lists the configs the
        lookup returns, with the smallest M for each launch variant (the aligner arm and
        Triton's specialisation of `EM` and `num_valid_tokens`).

        The layer is a `DeepseekMoE` (Qwen3-MoE, Qwen3.x-MoE, DeepSeek-V2/V3): its real
        `w1`/`w2` (and FP8 scales), so the strides and dtypes are the served ones, with zero
        activations and routing that spreads over the experts. The decode graph buckets
        already ran their variants, so those are left out. Rank-local, no exchange. The tensor
        parallel layer runs the same entry on its own shard. A layer on another entry
        (expert parallelism, packed int4, the per-expert loop) is skipped and the log says
        why. A CPU device and a model with no such layer do nothing. A failure is logged and
        the start goes on: the class then compiles when served.

        Triton keeps each compiled kernel on disk, so the first start on a node pays each
        compile once and a later start loads them. The log line measures that time."""
        if torch.device(self.device).type != "cuda" or not isinstance(self.model, torch.nn.Module):
            return
        moe_cls = getattr(sys.modules.get("tnd.models.deepseek"), "DeepseekMoE", None)
        layers = [m for m in self.model.modules() if moe_cls and isinstance(m, moe_cls)]
        if not layers:
            return
        try:
            self._run_moe_tile_warm(layers)
        except Exception as e:  # noqa: BLE001 -- the class then compiles when served
            logger.warning("moe tile warm-up: stopped (%s: %s); a served step may compile a "
                           "tile class no load-time step reached", type(e).__name__, e)

    def _run_moe_tile_warm(self, layers) -> None:
        """The body of `_warm_moe_tiles`: group the layers by expert shape (one layer each
        stands for the group), plan the tile classes and run them."""
        from tnd.kernels.fused_moe_triton import fused_experts, moe_tile_classes
        dev = torch.device(self.device)
        refusals: dict = {}
        groups: dict = {}
        for layer in layers:
            why = self._moe_tile_warm_refusal(layer)
            if why is not None:
                refusals[why] = refusals.get(why, 0) + 1
                continue
            # What the first CUDA forward does, outside inference mode as it does: stack the
            # experts, and move FP8 stacks that a post-load `model.to` left behind.
            layer._ensure_stacked()
            layer._fp8_device_sync(torch.empty(0, device=dev))
            key = (tuple(layer.w1.shape), tuple(layer.w1.stride()), layer.w1.dtype,
                   bool(layer._fp8_resident), int(layer.top_k))
            groups.setdefault(key, layer)
        for why, n in refusals.items():
            logger.info("moe tile warm-up: skipped %d layer(s): %s", n, why)
        ran = tuple(getattr(getattr(self, "_graph_runner", None), "captured_buckets", ()) or ())
        m_max = self._moe_warm_m_max()
        with torch.inference_mode():
            for (w1_shape, _strides, _w1_dtype, fp8, top_k), layer in groups.items():
                t0 = time.perf_counter()
                E, two_I, K = w1_shape
                dtype = layer.gate.weight.dtype
                if dtype not in (torch.float16, torch.bfloat16):
                    dtype = self.dtype
                classes = moe_tile_classes(E, two_I // 2, K, top_k, m_max, fp8=fp8, ran_ms=ran)
                run = sorted({m for c in classes for m in c.ms})
                for m in run:
                    x = torch.zeros(m, K, dtype=dtype, device=dev)
                    ids = (torch.arange(m * top_k, device=dev, dtype=torch.int32)
                           % E).view(m, top_k)
                    w = torch.full((m, top_k), 1.0 / top_k, dtype=dtype, device=dev)
                    fused_experts(x, layer.w1, layer.w2, w, ids, scales=layer._fp8_scales())
                torch.cuda.synchronize(dev)
                logger.info(
                    "moe tile warm-up: %d configs, M = %s, %.0f ms (E=%d, I=%d, K=%d, %s%s; "
                    "step cap %d tokens; decode graph buckets %s already ran)",
                    sum(1 for c in classes if c.ms), run, (time.perf_counter() - t0) * 1e3,
                    E, two_I // 2, K, str(dtype).replace("torch.", ""),
                    " fp8 weights" if fp8 else "", m_max, list(ran))

    def _warm_serve_steps_ep(self) -> None:
        """Run, once and in lockstep on every EP rank, the steps a served step can take, on
        the served KV pool and before it grows, so every kernel they launch (Triton,
        DeepGEMM, FlashInfer) is compiled and loaded before the server is ready.

        4x B300, V4-Flash, EP4, rank 1's first served chunk (16,384
        rows at position 16,384) compiled three `_compressor_feed_kernel` variants for 51 s.
        The load-time walk had compiled the kernel on a 2,126-block pool; the served pool had
        169,559 blocks. On one GPU `_measure_serve_step` warms these steps; under EP it did
        not run.

        Every forward here exchanges with the peers, so the ranks first agree on the inputs
        (the smallest pool, prompt rows per step and walk depth over the ranks), every rank
        builds the same steps (`tnd._ep_warm.ep_warm_steps`, each stamped with the convoy's
        agreement for it), and a barrier lines them up (DeepGEMM's MegaMoE traps a rank
        that waits seconds for a late peer). A step that raises stops the start on this
        rank: its peers would otherwise wait inside an exchange it never makes.

        The wall time is ``ep_serve_warm_seconds``: the convoy's busy bound starts from it."""
        import threading
        import time
        from tnd import _ep_warm as ew
        from tnd._ep_load_agree import (agree_all_ok, agree_barrier, agree_min,
                                        runner_exchange)
        dev = torch.device(self.device)
        exchange = runner_exchange(self)
        g = self._kv_grower
        probe = getattr(self, "memory_probe", None)
        rows = int(getattr(g, "rows", 0) or getattr(probe, "rows", 0)
                   or self.max_num_batched_tokens or 0)
        walk = getattr(probe, "walk", None) or []
        depth = int(walk[-1][0]) if walk else 0
        rows = agree_min(exchange, rows, dev)
        blocks = agree_min(exchange, int(self.num_gpu_blocks), dev)
        depth = agree_min(exchange, depth, dev)
        vocab = int(self._engine_vocab_size or self.config.vocab_size)
        cap = int(self.max_num_batched_tokens or 0) or rows
        static = getattr(self.model, "lockstep_route_static_tokens", lambda: None)()
        merge = ew.merge_context_on()
        steps, why = [], ""
        try:
            # Under MTP with pad mode (`_serves_pairs`) every decode row is a pair and every
            # step with a real row is an MTP convoy step: the steps are built as pairs, so
            # each runs `_lockstep_mtp_step` with its MTP exchange, as served steps do.
            # A model with an agreed exchange-pad bound (V4, `_agree_ep_start`) warms that
            # many decode rows, the same on every rank; others their own row count, as before.
            decodes = int(getattr(self.model, "_ep_pad_bound", 0) or self.max_batch_size)
            steps = ew.ep_warm_steps(rows, decodes, int(self._kvb.block_size),
                                     int(self.max_blocks_per_seq), vocab, cap, blocks, depth,
                                     routes=ew.warm_routes(static), merge_context=merge,
                                     pairs=GenerationModelRunner._serves_pairs(self))
        except Exception as e:  # noqa: BLE001 -- every rank learns it below
            why = f"{type(e).__name__}: {e}"
        if not agree_all_ok(exchange, not why, dev):
            logger.warning("EP serve warm: not run -- a rank could not build its steps (%s); "
                           "a served step may compile kernels while its peers wait",
                           why or "another rank")
            return
        # A model that keeps its window in planes gets the plane table the engine sends with
        # every served step (`mixed_route.window_plane_table`; pad rows own no plane), so the
        # warm launches the plane-bound kernels a served step launches.
        n_planes = (int(getattr(self.model, "window_planes", 0) or 0)
                    if getattr(self.model, "uses_window_planes", False) else 0)
        if n_planes:
            from tnd import mixed_route as mxr
            plane_of: dict = {}
            for _label, _cls, batch in steps:
                batch["window_plane_table"] = mxr.window_plane_table(
                    batch, int(self._kvb.block_size), plane_of, n_planes)
                ew.clear_pad_planes(batch)
        params = SamplingParams()
        times: list = []
        box: dict = {}
        set_plan = getattr(self.model, "set_ep_lockstep", None)

        def body():
            try:
                for label, _cls, batch in steps:
                    t = time.perf_counter()
                    self._derive_window_ring = True
                    try:
                        self.forward_launch(batch, params, None, 0)
                    finally:
                        self._derive_window_ring = False
                    self.forward_collect(0)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    times.append((time.perf_counter() - t, label))
            except BaseException as e:  # noqa: BLE001 -- re-raised on the caller's thread
                box["err"] = e

        steps_before = getattr(g, "steps", None)
        agree_barrier(exchange, 0x5741524D, dev)  # "WARM": every rank starts together
        t0 = time.perf_counter()
        try:
            t = threading.Thread(target=body, name="tnd-ep-serve-warm", daemon=True)
            t.start()
            t.join()
        finally:
            if g is not None and steps_before is not None:
                g.steps = steps_before
            if set_plan is not None:
                set_plan(None)
            STEP_PROFILE.reset()
        if "err" in box:
            e = box["err"]
            raise RuntimeError(
                f"EP serve warm: step {len(times) + 1} of {len(steps)} "
                f"({steps[len(times)][0]}) failed on this rank; its peers wait in an "
                f"exchange it will not make, so the start stops here: "
                f"{type(e).__name__}: {e}") from e
        secs = time.perf_counter() - t0
        self.ep_serve_warm_seconds = secs
        slow = max(times) if times else (0.0, "none")
        classes = sorted({c for _, c, _ in steps})
        missing = [c for c in ew.SERVED_STEP_CLASSES if c not in classes]
        logger.info("EP serve warm: %d steps on the served pool (%d blocks, %d-row prompt steps, "
                    "walk to position %d, routes %s) in %.1f s on every rank in lockstep; "
                    "slowest step %.2f s (%s); classes %s%s", len(steps), blocks, rows, depth,
                    list(ew.warm_routes(static)), secs, slow[0], slow[1], ", ".join(classes),
                    f"; not built here: {', '.join(missing)}" if missing else "")

    def _walk_context(self, rows: int, step, mixed=None) -> tuple[list, int]:
        """``([(start, peak)], cache growth)`` of one dummy prompt run ``rows``
        tokens at a time from position 0 on a pool holding one full-length
        sequence, until the peak stops rising (`tnd.memory_probe.walk_flat`) or
        the sequence ends. Starting at 0 is required: a chunk reads what the
        earlier chunks wrote (DeepSeek-V4 refuses a context whose blocks hold
        no indexer keys).

        A pool that does not fit is halved until it does; below two chunks
        there is no walk (empty list, and the startup line says so).

        Under expert parallelism every walked chunk is a forward whose MoE layers
        exchange with the peers, so every rank must walk the same chunks
        (`tnd._ep_load_agree`): a pool that does not fit on one rank is halved on
        every rank, and the walk stops only when every rank's peak stopped rising.
        An out-of-memory inside a walked forward stops the load with a message:
        the peers are waiting inside that forward's exchanges, and a halved walk
        would pair its first exchange with the wrong one of theirs.

        The allocator's cache is emptied before every walked chunk, so the walk does not
        fill the GPU with cached blocks. In (4x B300
        V4-Flash) each GPU reached 99.6 % full during the walk, PyTorch released its cache
        and retried after an out-of-memory, and every later driver mapping call ran about
        25x slower; whether the two are linked is unproven. The peak a chunk
        returns is
        ``torch.cuda.max_memory_allocated``, the live tensors' high-water mark. The cache
        does not enter it, so the peaks, `prefill_reserve` and the depth caps seeded from
        the walk do not change. Only the second return value falls: it is the cache
        growth, which `MemoryProbe.line` logs and nothing else reads.

        ``mixed(walked, pool_blocks)``, when given, runs once after the last walked chunk,
        on the same pool (its prefix is the walked KV): the mixed step
        (`_probe_mixed_step`)."""
        from tnd._ep_load_agree import agree_all_ok, agree_walk_continue, runner_exchange
        from tnd.memory_probe import walk_flat
        t_walk = time.perf_counter()
        dev = torch.device(self.device)
        bs = int(self._kvb.block_size)
        n = int(self.max_blocks_per_seq)
        exchange = runner_exchange(self)
        while n * bs >= 2 * rows:
            built = True
            try:
                self.num_gpu_blocks = n
                self._build_kv_cache(n)
            except torch.cuda.OutOfMemoryError:
                built = False
            if exchange is not None:
                built = agree_all_ok(exchange, built, dev)
            if not built:
                self._release_kv()
                logger.info("memory probe: a %d-block pool for the context walk does not "
                            "fit%s; halving it", n,
                            "" if exchange is None else " on every EP rank")
                n //= 2
                continue
            try:
                step(min(bs, rows), 0)          # binds the arenas
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
                r0 = torch.cuda.memory_reserved(dev)
                peaks = []
                device_peak = None  # most device memory in use at the end of a chunk
                for start in range(0, n * bs - rows + 1, rows):
                    torch.cuda.synchronize(dev)
                    torch.cuda.empty_cache()
                    peaks.append((start, step(rows, start)))
                    try:
                        free, total = torch.cuda.mem_get_info(dev)
                        device_peak = max(device_peak or 0, total - free)
                    except Exception:  # noqa: BLE001 -- a reading must not stop the walk
                        pass
                    flat = walk_flat([p for _, p in peaks])
                    if exchange is not None:
                        flat = not agree_walk_continue(exchange, flat, dev)
                    if flat:
                        break
                grew = torch.cuda.memory_reserved(dev) - r0
                if mixed is not None:
                    mixed(peaks[-1][0] + rows, n)
                logger.info("memory probe: context walk of %d chunks of %d rows, deepest chunk "
                            "from position %d, in %.1f s; device memory in use at most %s "
                            "at a chunk's end (allocator cache emptied before each chunk)",
                            len(peaks), rows, peaks[-1][0], time.perf_counter() - t_walk,
                            "not readable" if device_peak is None
                            else f"{device_peak / (1 << 30):.2f} GiB")
                return peaks, grew
            except torch.cuda.OutOfMemoryError:
                if exchange is not None:
                    raise RuntimeError(
                        f"memory probe: a walked chunk of {rows} rows ran out of GPU memory "
                        f"on a {n}-block pool under expert parallelism. The peers wait "
                        "inside that forward's exchanges, so the walk cannot be halved on "
                        "one rank. Lower --max-prefill-tokens (the walked rows), or set "
                        "--num-gpu-blocks to skip the walk.")
                logger.info("memory probe: a %d-block pool for the context walk does not "
                            "fit; halving it", n)
            finally:
                self._release_kv()
            n //= 2
        return [], 0

    def _probe_mixed_step(self, walked: int, pool_blocks: int, rows: int, vocab: int, params,
                          measure, foot: list, pool_tokens: int, largest: list) -> list:
        """``[(prompt end, prompt rows, decode rows, decode context, live peak, footprint, largest
        allocation)]`` of the startup probe's mixed step, run on the walk's pool after its last chunk: the
        budget's ``rows`` prompt rows as a later chunk at the walk's depth, beside the most
        decode rows one step can carry, each reading the KV pool's capacity shared out over
        them (`memory_probe.mixed_step_shape`, `memory_probe.mixed_batch`), as ONE forward
        (`_forward_impl`, the merged route). The step carries the window-plane table and the
        binds a served step does.

        Why: the prompt-only walk does not see what decode rows beside a large chunk add.
        4x B300, V4-Flash, 2026-11-23: 16,384 prompt rows + 13-29 decode rows at 51k-213k
        context ran out of memory 11 times in four servers, each holding 5.9-7.4 GiB at a
        1 GiB request against a probe peak of 5.93 GiB. A decode row in a merged step costs
        about 1 KB per ratio-4 entry of its context (the FlashMLA workspace gathers every
        entry of every row).

        ``TND_PROBE_MIXED_DECODES`` (comma list of decode-row counts) measures other counts
        (an A/B or a diagnosis; each reads the pool's capacity shared out over its own
        rows); unset: the most rows only. Not run (empty): under tensor or expert
        parallelism (every rank would have to run the dummy step in lockstep), a pool too
        small for the shape, or an out-of-memory in the step (logged)."""
        from tnd import memory_probe as mp
        from tnd import mixed_route as mr
        from tnd.config import ep_world_size, tp_world_size
        dev = torch.device(self.device)
        bs = int(self._kvb.block_size)
        max_rows = int(self.max_batch_size)
        cap = int(self.max_num_batched_tokens or 0) or (int(rows) + max_rows)
        # under MTP every served decode row is two positions: the step's decode rows are pairs
        pairs = self._serves_pairs()
        dt = 2 if pairs else 1
        why = None
        if (tp_world_size() > 1 or ep_world_size() > 1
                or getattr(self, "_tp_batch_channel", None) is not None):
            why = "tensor or expert parallelism"
        shape = (None if why else
                 mp.mixed_step_shape(walked, rows, max_rows, cap, pool_blocks, bs, pool_tokens,
                                     dt))
        if why is None and shape is None:
            why = (f"the walk pool's {pool_blocks} blocks cannot hold {rows} prompt rows and "
                   f"{min(max_rows - 1, (cap - rows) // dt)} decode rows beside a "
                   f"{walked}-token prefix")
        if why is not None:
            logger.info("memory probe: mixed step not measured (%s)", why)
            return []
        c, d_max, _ = shape
        raw = os.environ.get("TND_PROBE_MIXED_DECODES", "").strip()
        ds = (sorted({max(1, min(d_max, int(x))) for x in raw.split(",") if x.strip()})
              if raw else [d_max])
        n_planes = (int(getattr(self.model, "window_planes", 0) or 0)
                    if getattr(self.model, "uses_window_planes", False) else 0)
        # The ladder's rungs at the walk's depth: the budget's rows and its floor
        # (`memory_probe.probe_rungs`), each prompt-only and beside the decode rows, so the
        # budget prices every rung from a measured line, not a scaled top
        # (`memory_probe.rung_margin`).
        out = []
        for r in mp.probe_rungs(rows, bs):
            for d in [0] + ds:
                c_dec = max(bs, min(c, int(pool_tokens) // d) // bs * bs) if d else bs
                b = mp.mixed_batch(r, c, d, c_dec, bs, self.max_blocks_per_seq, vocab,
                                   c // bs, c // bs + d, pairs=pairs)
                if n_planes:
                    b["window_plane_table"] = mr.window_plane_table(b, bs, {}, n_planes)

                def run(b=b):
                    self._validate_batch_indices(b)
                    self._take_plan(b)
                    self._bind_window_planes(b)
                    self._bind_request_slots(b)
                    self._bind_window_ring(b, derive=True)
                    self._forward_impl(b, params)
                try:
                    live = measure(run, segments=True)
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.synchronize(dev)
                    torch.cuda.empty_cache()
                    logger.warning("memory probe: the step of %d prompt rows to %d + %d decode "
                                   "rows at %d ran out of memory on the probe pool (%s); not "
                                   "measured", r, c, d, c_dec, str(e).splitlines()[0][:160])
                    continue
                out.append((int(c), int(r), int(d), int(c_dec if d else 0), int(live),
                            int(foot[-1]), int(largest[-1])))
        if out:
            logger.info("memory probe: steps at the walk's depth, prompt rows to %d (the pool "
                        "holds at most %d tokens): %s", c, pool_tokens, "; ".join(
                            f"{p} prompt + {d} decode rows: live {lv / mp.GIB:.2f} GiB, "
                            f"footprint {ft / mp.GIB:.2f} GiB, largest {lg / 2**20:.0f} MiB"
                            for _c, p, d, _cd, lv, ft, lg in out))
        return out

    def _release_kv(self) -> None:
        """Drop the current KV cache and everything bound to it: the graph
        runners, the model's arenas and graphs (``unbind_kv_cache``), the
        cache's attention runners. The allocator returns their memory."""
        import gc
        torch.cuda.synchronize(self.device)
        self._graph_runner = None
        self._prefill_graph_runner = None
        self._verify_graph_runner = None
        self._use_cuda_graph = False
        unbind = getattr(self.model, "unbind_kv_cache", None)
        if callable(unbind):
            unbind()
        # The graphs captured into the shared graph pools are gone: the next captures
        # take fresh handles (`tnd.graph_pool`).
        from tnd.graph_pool import reset_shared_pools
        reset_shared_pools()
        if self.kv_host_tier is not None:
            self.kv_host_tier.close()
            self.kv_host_tier = None
        self.kv_cache = None
        gc.collect()
        torch.cuda.empty_cache()

    def release_kv_for_sleep(self) -> int:
        """POST /sleep (`tnd.sleep_mode`): drop the KV cache, its graphs and
        everything bound to it, as the startup probe does (`_release_kv`). Remembers the
        block count, which the C++ engine still counts, and whether graphs were on.
        Called only after the server drained and its driver parked.

        A growable pool (`tnd.kv_growth.KvSpace` under `self._kv_grower`) is released
        too: the grower drops its space, and the reservation is unmapped when the last
        view over it dies (`VmmLib.wrap`'s finalizer). The grower itself stays, with the
        engine it was attached to, its measured margin and its prompt budget; wake hands
        it a new space (`rebuild_kv_after_sleep`)."""
        self._sleep_kv_blocks = int(self.num_gpu_blocks)
        self._sleep_graphs = bool(self._use_cuda_graph)
        g = self._kv_grower
        self._sleep_kv_space = None
        if g is not None and g.space is not None:
            # (capacity, lib): the reservation is shaped for the capacity, as at start-up.
            self._sleep_kv_space = (int(g.space.capacity), g.space.lib)
            g.space = None
        self._release_kv()
        return self._sleep_kv_blocks

    def rebuild_kv_after_sleep(self) -> None:
        """POST /wake_up: rebuild the KV cache at the block count it had at sleep (the
        engine's pool, which never changed), with the start-up calls: a growable pool
        gets a new `KvSpace` of the same capacity with every block the engine counts
        mapped, built by `_build_kv_cache(capacity, space=...)`, and the grower takes it;
        a fixed pool is `_build_kv_cache(n)`. Then the model's per-pool state
        (`prepare_kv_cache`), the RDMA registration and the graphs again: the weights and
        the KV cache sit at new addresses, so every graph captured before the sleep is
        stale. GPU-unverified (plan §5)."""
        n = int(getattr(self, "_sleep_kv_blocks", self.num_gpu_blocks))
        self.num_gpu_blocks = n
        saved = getattr(self, "_sleep_kv_space", None)
        g = self._kv_grower
        if saved is not None and g is not None:
            from tnd.kv_growth import KvSpace
            capacity, lib = saved
            space = KvSpace(capacity, n, self.device, lib)
            self._build_kv_cache(capacity, space=space)
            g.space = space
            # The free memory the grower last read is from before the sleep.
            g.refused = None
            self._sleep_kv_space = None
        else:
            self._build_kv_cache(n)
        prepare = getattr(self.model, "prepare_kv_cache", None)
        if callable(prepare):
            prepare(self.kv_cache)
        self._register_kv_for_rdma()
        if getattr(self, "_sleep_graphs", False):
            self._setup_graphs()

    def enable_kv_host_tier(self, gib, max_copy_per_step=None,
                            min_pools: float = 0.0, share: int = 1,
                            session_tokens: int | None = None, pin_policy: str = "start",
                            plane_conversations: int | None = None,
                            plane_conversations_why: str = "",
                            tail_blocks: int | None = None):
        """Build the host-RAM tier over this runner's KV pool
        (`tnd.kv_host_tier.build_host_tier`). ``gib``: host GiB, None = auto from
        free RAM, 0 = off. ``min_pools``: build nothing when the size holds fewer
        GPU pools of blocks (the server's no-flag default). ``share``: how many
        processes of one server share this node's RAM (EP ranks on one node);
        each takes at most 1/share of the free room. ``session_tokens``: bounds
        an auto size to the sessions the pool cannot hold
        (`tnd.kv_host_tier.session_host_tokens`). ``plane_conversations``: the
        conversations the tier's window-plane slots are sized for
        (`tnd.kv_host_tier.host_plane_slots`); None = this runner's rows
        (``max_batch_size``). ``tail_blocks``: the engine's tail planes per
        request; None = the C++ serve loop's value
        (`tnd.kv_host_tier.plane_tail_blocks`). Both are for DeepSeek-V4's window planes.
        A model that keeps state checkpoint planes (``model.host_tier_tensors()``,
        Qwen3.5/3.6) gets a planes space sized by `tnd.kv_host_tier.host_state_plane_slots`
        instead, and `_step_copies` runs its copies. Returns the tier or
        None. Call after the pool exists and before the first step; give the
        engine the tier's slot count with `tnd.kv_host_tier.enable_on_engine`."""
        from tnd.kv_host_tier import build_host_tier, host_tier_spec_for
        if self.kv_host_tier is not None:
            self.kv_host_tier.close()
            self.kv_host_tier = None
        if gib != 0 and self.kv_cache is not None:
            prepare = getattr(self.model, "prepare_kv_cache", None)
            if callable(prepare):
                try:
                    host_tier_spec_for(self.kv_cache, self.model)
                except RuntimeError:
                    prepare(self.kv_cache)
                except (NotImplementedError, ValueError):
                    pass
        cap = max_copy_per_step   # None: staging sized from the pool (stage_rows)
        if plane_conversations is None and getattr(self, "max_batch_size", None):
            plane_conversations = int(self.max_batch_size)
            plane_conversations_why = f"the runner's {plane_conversations} rows"
        self.kv_host_tier = build_host_tier(
            self.kv_cache, gib=gib, max_copy_per_step=cap, model=self.model,
            device=self.device, spec=getattr(self, "kv_spec", None), min_pools=min_pools,
            share=share, session_tokens=session_tokens, pin_policy=pin_policy,
            plane_conversations=plane_conversations,
            plane_conversations_why=plane_conversations_why, tail_blocks=tail_blocks)
        return self.kv_host_tier

    def enqueue_host_restores(self, jobs) -> None:
        """Hand newly emitted detached host-tier restore jobs to the background
        restore worker without blocking the step thread."""
        tier = self.kv_host_tier
        if tier is None or not jobs:
            return
        for job in jobs:
            tier.enqueue_restore(
                job["req_id"],
                job["restore_slots"],
                job["restore_blocks"],
                job.get("restore_plane_slots", ()),
                job.get("restore_planes", ()),
                prereq=job.get("prereq"),
            )

    def poll_completed_restores(self) -> list[int]:
        """Non-blocking poll of finished background host-tier restores."""
        tier = self.kv_host_tier
        if tier is None:
            return []
        return tier.poll_completed_restores()

    def _decide_kv_lanes(self, fill, bind) -> list:
        """Decide each lane's storage format at load (`tnd.kv_spec.decide_lane_storage`)
        and log one line per candidate lane: ``KV lane <name>: stored <format> ...``.

        The probe pool was built with every ``auto`` candidate lane native
        (`tnd.kv_spec.AWAITING_PROBE`), so the values ``fill()`` (one prompt step of
        the probe's rows) leaves in it are what the model's writers produce, not what
        a compact store rounded them to. The model's ``kv_lane_samples`` reads them;
        check (b) runs on them. When a lane changes format the model takes the
        decision (``set_kv_lane_formats``), the probe pool is rebuilt in the new
        layout and ``bind()`` binds its arenas. A model without ``kv_lane_samples``
        has no values to check, so its candidate lanes stay native."""
        from tnd.kv_spec import (AWAITING_PROBE, decide_lane_storage, decided_formats,
                                 kv_storage_mode)
        spec = getattr(self, "kv_spec", None)
        if spec is None:
            return []
        mode = kv_storage_mode()
        pending = any(ln.reason == AWAITING_PROBE for ln in spec.lanes)
        fn = getattr(self.model, "kv_lane_samples", None)
        samples = {} if fill is not None else None
        if callable(fn) and pending and fill is not None:
            try:
                fill()
                samples = fn()
            except Exception as e:  # noqa: BLE001 -- a probe never stops the load
                logger.warning("KV lane probe: no values (%s: %s); every candidate lane "
                               "stays native", type(e).__name__, e)
                samples = {}
        new, decisions = decide_lane_storage(
            spec, samples, self.device,
            block_size=getattr(getattr(self, "_kvb", None), "block_size", 128),
        )
        # Under expert parallelism the ranks decide alike: a rank whose lane
        # changes format rebuilds its probe pool and runs one more forward
        # (``bind``), and that forward's MoE layers exchange with the peers.
        from tnd._ep_load_agree import agree_lane_decisions, agree_setting, runner_exchange
        exchange = runner_exchange(self)
        if exchange is not None:
            dev = torch.device(self.device)
            from tnd.kv_spec import KV_STORAGE_MODES
            agree_setting(exchange, "TND_KV_STORAGE", KV_STORAGE_MODES.index(mode), dev)
            if mode == "auto":
                new, decisions = agree_lane_decisions(exchange, new, decisions, dev)
        for d in decisions:
            logger.info("%s", d.line())
        self.kv_lane_decisions = decisions
        self.kv_formats_detected = {d.lane: (d.detected, d.samples, d.declared)
                                    for d in decisions if d.detected}
        if mode != "auto" or all(spec.lane(d.lane).format == d.format for d in decisions):
            if mode == "auto":
                self.kv_spec = new          # reasons now name the failed check
            return decisions
        setter = getattr(self.model, "set_kv_lane_formats", None)
        if callable(setter):
            setter(decided_formats(decisions))
            spec_fn = getattr(self.model, "kv_cache_spec", None)
            built = spec_fn(self._kvb.block_size) if callable(spec_fn) else new
            if built.bytes_per_block(self._kvb.block_size) != new.bytes_per_block(
                    self._kvb.block_size):
                logger.warning("KV lanes: the model's spec after the decision (%d B/block) "
                               "differs from the decision's (%d B/block); the model's is "
                               "built", built.bytes_per_block(self._kvb.block_size),
                               new.bytes_per_block(self._kvb.block_size))
            new = built
        else:
            logger.info("KV lanes: the model takes no lane decision (no set_kv_lane_formats);"
                        " every lane stays native")
            return decisions
        self.kv_spec = new
        if self._kvb.arena_bytes_per_block is not None:
            self._kvb.arena_bytes_per_block = new.bytes_per_block(self._kvb.block_size)
        logger.info("%s", new.summary(self._kvb.block_size))
        n = self.num_gpu_blocks
        self._release_kv()
        self.num_gpu_blocks = n
        self._build_kv_cache(n)
        bind()
        return decisions

    def _declare_slot_space(self) -> None:
        """Tell a model that keeps per-request state how many request slots
        the engine has (`max_num_seqs`). V4 keys its MTP state by slot and
        bounds the 1-token forward of a prefill-bearing EP convoy step by it
        (`V4ForCausalLM._decode_pad`). It must run before the model builds its
        arenas and before the first forward. It does not depend on RDMA."""
        model = self.model
        if callable(getattr(model, "set_spec_slot_space", None)):
            model.set_spec_slot_space(int(self.max_batch_size))
            # The slot space changes what one block costs: V4 keeps its HCA
            # accumulators per request once it has slots, not per block.
            # `BaseModelRunner.__init__` read that cost before this call, so
            # re-read it here. `_measure_memory` sizes the served pool from it.
            kvb = getattr(self, "_kvb", None)
            per_block = getattr(model, "kv_bytes_per_block", None)
            if kvb is not None and kvb.arena_bytes_per_block is not None and callable(per_block):
                spec_fn = getattr(model, "kv_cache_spec", None)
                if callable(spec_fn):
                    self.kv_spec = spec_fn(kvb.block_size)
                    kvb.arena_bytes_per_block = self.kv_spec.bytes_per_block(kvb.block_size)
                else:
                    kvb.arena_bytes_per_block = int(per_block(kvb.block_size))

    def _agree_ep_start(self) -> None:
        """Under expert parallelism with peers, for a model that pads its exchanges by a
        request-slot bound (DeepSeek-V4: `set_ep_pad_bound`), agree that bound: the group's
        smallest ``max_batch_size`` (the pre-load ``--max-num-seqs``), handed to the model
        as the bound of its exchange pads (``W_mtp``, the per-kind convoy route's 1-token
        forward; `V4ForCausalLM._decode_pad`). Everything else keeps this rank's own value:
        the slot space, its arrays and slot check, Mega MoE's decode buffer, the decode
        buckets.

        The pre-load value is per rank (the V4 pool estimate needs the checkpoint on disk,
        the GPUs may differ). With the MTP block NOT built, ranks may hold different ones;
        they then pad to one width instead of stopping, as before. With the block built they
        must hold the same one (below): the eager decode warm (`warm_decode_eager`), the
        dispatcher's ``max_tokens`` and Mega MoE's buffer still read the rank's own value.
        Under MTP the server caps the engine's ``max_num_seqs`` at the agreed bound
        (`tnd.serve.cap_ep_max_num_seqs`), so real rows never exceed it.

        Before the bound, in the same place, the ranks agree what decides their forwards'
        exchanges under DeepSeek-V4 MTP (`agree_settings`, one exchange): whether the MTP
        block is built (``TND_V4_MTP``), whether the entry asked for MTP
        (``--mtp-speculative``, ``mtp_requested``) and, with the block built, whether the
        ragged forward is on (`deepseek_v4_runner.ragged_off_by`) and the pre-load
        ``max_batch_size``. The vector has four items on every rank, whatever is built. A
        mismatch stops every
        rank here with one error naming each setting and each rank's value, before any
        forward: a rank with the block would otherwise make one more exchange per forward
        than its peers from the memory probe on. Then, from the agreed values, the same on
        every rank, `tnd.config.mtp_under_ep_refusal` stops every rank together where MTP
        has no convoy road (the `LLM` API, a bare ``TND_V4_MTP=1``, the ragged forward
        off). An entry that names none (``mtp_entry`` None: tests, other callers) skips the
        refusal; the agreement still runs.

        Collectives, the first of the load on every rank of such a model (two exchanges),
        right after the dispatcher attaches and before any forward. Every rank of an EP
        group loads the same model, so every rank reaches them or none does. Any other
        model, one GPU, or an EP world of 1: no exchange and no change."""
        setter = getattr(self.model, "set_ep_pad_bound", None)
        if not callable(setter):
            return
        from tnd._ep_load_agree import agree_min, agree_settings, runner_exchange
        exchange = runner_exchange(self)
        if exchange is None:
            return
        from tnd.config import ep_world_size, mtp_under_ep_refusal
        from tnd.models.deepseek_v4_runner import ragged_off_by
        dev = torch.device(self.device)
        built = bool(getattr(self.model, "spec_active", False))
        entry = getattr(self, "_mtp_entry", None)
        requested = bool(getattr(self, "_mtp_requested", False))
        off = ragged_off_by()
        items = [(MTP_BUILT_SETTING, int(built)),
                 (MTP_REQUESTED_SETTING, -1 if entry is None else int(requested)),
                 (MTP_RAGGED_SETTING, 1 if off is None else 0),
                 (MTP_SLOTS_SETTING, int(self.max_batch_size))]
        # the ragged forward and the slot space matter only with the block built, which is
        # checked first: every rank reads the same rows, so every rank checks the same
        # settings. MTP off: unequal slot spaces stay allowed (one agreed pad width below).
        agree_settings(exchange, items, dev,
                       check=lambda rows: [0, 1] if not rows[0][0] else [0, 1, 2, 3])
        if entry is not None:
            why = mtp_under_ep_refusal(entry, requested, ep_world_size(), built, off)
            if why is not None:
                raise RuntimeError(why)
        own = int(self.max_batch_size)
        bound = agree_min(exchange, own, dev)
        setter(bound)
        if bound != own:
            logger.info("EP exchange pad bound: %d (the group's smallest max_num_seqs before "
                        "the load; this rank's own %d keeps sizing its slots and buffers)",
                        bound, own)

    def _register_kv_for_rdma(self) -> None:
        """Transactionally register every persistent GPU KV root, then seal.

        Called once from ``__init__`` right after ``BaseModelRunner`` returns —
        which covers BOTH of its early returns (the MLA arm at
        model_runner_base.py:270 and the V4 arm at :319) because both return
        INTO this constructor. Idempotent per-run: ``rdma_enabled()`` is False
        on every CPU-only / non-RDMA process, where this returns before
        touching anything (byte-identical to pre-RDMA).

        Tensors, not wrappers: ``PagedKVCache``/``V4PagedWindow``/
        ``V4PagedCompressor`` have no ``__dlpack__``, so the hook passes the
        TENSOR attributes (``.cache``, ``.pool``, ``.acc``/``.m``/``.l``). The
        V4 entry pools are ALIASES of ``kv_cache.pools[r]`` (the cache owns
        them) and the indexer lane aliases ``kv_cache.index_pool`` — both are
        deduped natively by CUDA ``BUFFER_ID`` + exact range, so they are
        deliberately not registered a second time here.
        """
        from tnd import kv_cache as distributed_ops

        if not distributed_ops.rdma_enabled():
            return
        if (getattr(self.model, "uses_window_planes", False)
                and callable(getattr(self.model, "bind_window_planes", None))):
            # A peer pulls KV by block id; with DeepSeek-V4-Flash's window
            # planes a block's window rows live in a plane, so it would pull
            # the wrong rows.
            raise RuntimeError(
                "TND_V4_WINDOW_PLANES=1 cannot be combined with RDMA KV transfer: a "
                "transfer by block id would move the wrong window rows. Turn one off.")

        registrations: list = []

        def _try_reg(tensor, label: str) -> None:
            try:
                registrations.append(
                    distributed_ops.register_kv_cache(tensor, label)
                )
            except Exception:
                # Roll back everything this call registered, then re-raise:
                # the constructor must not leave a half-registered MR set
                # behind for graph capture to bake into a captured graph.
                for handle in reversed(registrations):
                    distributed_ops.deregister_kv_cache(handle)
                raise

        # ArenaOwnedKVCache FIRST, before the hasattr('cache') branch:
        # it SUBCLASSES PagedKVCache and keeps a 1-block dummy `cache`, so
        # hasattr(kv_cache, 'cache') is True for it. Registering the dummy
        # would be a lie — the model's own arenas are the real KV storage.
        from tnd.kv_cache import ArenaOwnedKVCache

        if isinstance(self.kv_cache, ArenaOwnedKVCache):
            raise RuntimeError(
                "ArenaOwnedKVCache holds a 1-block dummy tensor; its KV arenas "
                "are owned by the model. RDMA registration of the dummy is "
                "refused — register the model's arenas instead."
            )

        # Standard PagedKVCache / MLAPagedKVCache: pass the TENSOR attribute.
        if hasattr(self.kv_cache, "cache") and self.kv_cache.cache is not None:
            _try_reg(self.kv_cache.cache, "kv_cache")

        # V4: one MR per ratio pool + the indexer pool, enumerated at runtime
        # (no hardcoded ratio list — ratio 0 has no pool and is skipped).
        if hasattr(self.kv_cache, "pools"):
            for ratio, pool in self.kv_cache.pools.items():
                _try_reg(pool, f"v4_pool_r{ratio}")
            if getattr(self.kv_cache, "index_pool", None) is not None:
                _try_reg(self.kv_cache.index_pool, "v4_index_pool")
            if getattr(self.kv_cache, "index_mx4_pool", None) is not None:
                # the MXFP4 copies the DeepGEMM decode score reads: a block pulled
                # without them would score its stale bytes
                _try_reg(self.kv_cache.index_mx4_pool, "v4_index_mx4_pool")

        # V4 window + compressors: materialize EAGERLY, before capture — a
        # tensor born inside torch.cuda.graph() capture cannot be replayed.
        # `self.model` is ALWAYS set (model_runner_base.py:68), and this method
        # only runs for the V4 model when it declares `_window`
        # (deepseek_v4_runner.py:336: _window(self, kv_cache, device, dtype)).
        model = self.model
        # DECLARE THE SLOT SPACE FIRST. A model keeping per-sequence state
        # across steps sizes its arenas from this, and `_window` below is where
        # V4 builds them -- telling it afterwards would size them from the block
        # pool and key them from the slot, which is the mismatch this fixes.
        if callable(getattr(model, "set_spec_slot_space", None)):
            model.set_spec_slot_space(int(self.max_batch_size))
        if callable(getattr(model, "_window", None)):
            model._window(self.kv_cache, self.device, self.dtype)
            win = getattr(model, "_win", None)
            if win is not None:
                # The window ARENA tensors, not the V4PagedWindow wrapper. An
                # fp8 window is three of them; registering only the payload
                # would let a peer pull values with no exponents.
                for i, arena in enumerate(win.arenas() if hasattr(win, "arenas")
                                          else [win.pool]):
                    _try_reg(arena, "v4_window" if i == 0 else f"v4_window_{i}")
            for ratio, comp in getattr(model, "_comps", {}).items():
                if ratio == "index":
                    # Alias of comps[r].indexer_lane (== kv_cache.index_pool):
                    # already registered, deduped natively by BUFFER_ID.
                    continue
                # The compressor-OWNED fp32 ring accumulators. `comp.entries`
                # is the cache's pool (already registered); the shadow buffers
                # alloc_shadow() creates do NOT exist yet unless spec is active.
                _try_reg(comp.acc, f"v4_comp_acc_r{ratio}")
                _try_reg(comp.m, f"v4_comp_m_r{ratio}")
                _try_reg(comp.l, f"v4_comp_l_r{ratio}")
                for buf_name in ("shadow_acc", "shadow_m", "shadow_l"):
                    buf = getattr(comp, buf_name, None)
                    if buf is not None:
                        _try_reg(buf, f"v4_comp_{buf_name}_r{ratio}")
            for spec_name in ("_spec_draft", "_spec_reject"):
                spec = getattr(model, spec_name, None)
                if spec is not None:
                    _try_reg(spec, f"v4{spec_name}")

        # Pin the cache's backing against reallocation. PagedKVCache and
        # MLAPagedKVCache define freeze_for_rdma(); V4PagedKVCache has no
        # resize() at all, so it has nothing to arm (getattr keeps that a
        # no-op rather than an AttributeError).
        freeze = getattr(self.kv_cache, "freeze_for_rdma", None)
        if callable(freeze):
            freeze()

        self._rdma_handles = registrations
        distributed_ops.seal_registrations()
        self._rdma_sealed = True

    def teardown_distributed(self) -> None:
        """Deregister every RDMA MR this runner created. Idempotent.

        ORDERING: fence the device, drop the CUDA graphs, then the MRs — a
        graph replays pointers into the registered pools, so tearing the MRs
        down under a live graph (or under a kernel already enqueued on a side
        stream) would leave device work addressing unregistered memory. Raises on a
        failed deregistration (``kDeregFailed``): the MR is still registered
        and its backing was NOT freed, so the process must stop serving rather
        than continue against a quarantine it cannot observe.
        """
        from tnd import kv_cache as distributed_ops

        handles = getattr(self, "_rdma_handles", None)
        if not handles:
            return
        # 1. Fence the device BEFORE dropping anything: a kernel already
        #    enqueued on `_prefill_stream` / `_decode_stream` (or the main
        #    stream) can still be reading a registered pool, and
        #    `ibv_dereg_mr` under a live kernel is exactly the "MR describes
        #    memory the NIC no longer owns" case the native pool refuses to
        #    enter. Device-wide synchronize covers every stream on this device;
        #    best-effort, because a fence failure must not mask the
        #    deregistration failure that is this method's actual contract.
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001 — see above
            pass
        # 2. Drop the graph runners (their captured pointers die with them).
        self._graph_runner = None
        self._verify_graph_runner = None
        self._prefill_graph_runner = None
        # 3. Deregister; raises RuntimeError on kDeregFailed. A handle leaves
        # `remaining` only after its own deregistration succeeded, so on a
        # failure the still-registered set (the failed handle and every one
        # after it) stays on the runner and `_rdma_sealed` stays True — the
        # MRs are still live, and a retry or a report can name them.
        remaining = list(handles)
        try:
            while remaining:
                distributed_ops.deregister_kv_cache(remaining[0])
                remaining.pop(0)
        finally:
            self._rdma_handles = list(remaining)
            self._rdma_sealed = bool(remaining)

    # ------------------------------------------------------------------
    # Async serve loop (TND_ASYNC_SCHED=1, csrc/server/serve_loop.cpp
    # step_once_async). The C++ loop launches step k+1 before it collects step
    # k, so a request can be scheduled again before its last token reaches the
    # host. Such a row is marked `row_token_in_flight`; its token is read from
    # the LAST-TOKEN STORE, a device tensor indexed by the scheduler's request
    # index (`req_indices`) that every launched step writes its sampled tokens
    # into. Gather and scatter run on the step's stream, so step k+1's gather
    # always sees step k's scatter. The store grows on demand: the scheduler's
    # request index has no fixed bound, and both ops run eager, outside graphs.
    # Modelled on SGLang's FutureMap.output_tokens_buf (overlap_utils.py).
    # ------------------------------------------------------------------

    def _ensure_last_token_store(self, max_slot: int) -> torch.Tensor:
        store = getattr(self, "_last_token_store", None)
        if store is None or store.numel() <= max_slot:
            size = max(1024, 2 * (max_slot + 1))
            grown = torch.zeros(size, dtype=torch.long, device=self.device)
            if store is not None:
                grown[: store.numel()].copy_(store)
            self._last_token_store = grown
        return self._last_token_store

    def _store_last_tokens(self, req_idx: np.ndarray, tokens: torch.Tensor, n: int) -> None:
        """Write a launched step's sampled tokens into the last-token store.

        An EP convoy pad row has no request: its `req_index` is -1
        (batch_assembler.h). Writing it made `index_copy_` assert on the device
        ("index out of bounds") on every pad-carrying rank, and the ranks that
        were still alive then timed out in Mega MoE's NVLink barrier. Only rows
        with a request are stored."""
        store = self._ensure_last_token_store(int(req_idx.max()) if n else 0)
        if not n:
            return
        keep = req_idx >= 0
        if keep.all():
            store.index_copy_(
                0, torch.from_numpy(req_idx).to(self.device, non_blocking=True),
                tokens[:n].to(torch.long))
        elif keep.any():
            rows = torch.from_numpy(np.nonzero(keep)[0]).to(self.device, non_blocking=True)
            store.index_copy_(
                0, torch.from_numpy(req_idx[keep]).to(self.device, non_blocking=True),
                tokens[:n].index_select(0, rows).to(torch.long))

    def _h2d_long(self, host) -> torch.Tensor:
        """One int64 step input on the device, from the batch's host array.

        An input of 64 KiB or more (`pinned_for`): copied in the array's own dtype
        from pinned memory, non-blocking, and widened on the device. A smaller one:
        ``.to(device, dtype=long, non_blocking=True)`` from pageable memory, which
        CUDA stages without waiting. A pageable copy above 64 KiB may wait for the
        stream to drain first; under the async serve loop that wait is the previous
        step's device time, paid inside this step's launch. Measured at 128 decode
        rows on 1x B200 (V4-Flash, a 3.66 MB block table): the host held 21.5 ms in
        the copy and the GPU idled 2.3 ms a step (nsys, 2026-11-22).
        Same values on either road. ``TND_RUNNER_PINNED_INPUTS=1`` pins every input,
        ``=0`` none."""
        t = torch.from_numpy(np.asarray(host))
        # `self.device` is whatever the caller passed: `tnd.serve` passes the
        # string "cuda" (model_runner_base.py stores it as given).
        if pinned_for(t.nbytes) and torch.device(self.device).type == "cuda":
            pin = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            pin.copy_(t)
            return pin.to(self.device, non_blocking=True).to(torch.long)
        return t.to(device=self.device, dtype=torch.long, non_blocking=True)

    #: The persistent device block table of `_h2d_block_table` and the stream it is used on.
    #: ``{stream: [rows, cols] int64}``; None until the first narrow upload.
    _bt_full = None

    def _h2d_block_table(self, host, max_seq_len: int) -> torch.Tensor:
        """A pure-decode step's block table on the device, int64, at its full width, from an
        upload of only the columns the step reads (`narrow_bt_cols`).

        The columns are copied into one persistent ``[rows, cols]`` device table; the
        columns past them keep what earlier steps wrote there, valid block ids or 0,
        which the block manager's contract already allows (a row's tail is stale,
        `BlockManager::write_block_table_row`) and which `narrow_bt_on`'s model reads
        only under a mask. The width stays the table's, so graph keys built from it do
        not change. Measured at 128 decode rows on 1x B200 (V4-Flash, 7,158 columns,
        ~30 read): the full upload was a 3,664,896-byte copy, 105-111 us of the stream
        between two graphs (nsys, 2026-11-23). Falls back to
        `_h2d_long` when every column is read.

        One table per CUDA stream, so steps on one stream write it in stream order and a
        step on another stream never races them. The first version kept ONE table and
        refused every stream but the first that wrote it: a load-time decode step on a
        side stream (the mixed-route price, the memory probe) took the table, and every
        served step after it uploaded the full width (still 102 us at 128 rows on 1x B200,
        nsys 2026-11-23)."""
        t = np.asarray(host)
        rows, cols = (int(t.shape[0]), int(t.shape[1])) if t.ndim == 2 else (0, 0)
        bs = int(getattr(getattr(self, "_kvb", None), "block_size", 0) or 0)
        need = narrow_bt_cols(int(max_seq_len), bs, cols)
        if need >= cols or rows == 0:
            return self._h2d_long(host)
        buf = self._bt_table(rows, cols)
        buf[:rows, :need].copy_(self._h2d_long(np.ascontiguousarray(t[:, :need])))
        return buf[:rows]

    def _narrow_bt_need(self, host, max_seq_len: int) -> int:
        """The columns `_h2d_block_table` uploads for this host table (`narrow_bt_cols`)."""
        t = np.asarray(host)
        if t.ndim != 2 or t.shape[0] == 0:
            return int(t.shape[-1]) if t.ndim else 0
        bs = int(getattr(getattr(self, "_kvb", None), "block_size", 0) or 0)
        return narrow_bt_cols(int(max_seq_len), bs, int(t.shape[1]))

    def _bt_table(self, rows: int, cols: int) -> torch.Tensor:
        """The persistent ``[>= rows, cols]`` int64 block table of the current stream."""
        dev = torch.device(self.device)
        stream = torch.cuda.current_stream(dev).cuda_stream if dev.type == "cuda" else dev.type
        tables = self._bt_full
        if tables is None:
            tables = self._bt_full = {}
        buf = tables.get(stream)
        if buf is None or buf.shape[0] < rows or buf.shape[1] != cols:
            n = max(rows, int(getattr(self, "max_num_seqs", rows) or rows))
            buf = tables[stream] = torch.zeros(n, cols, dtype=torch.long, device=dev)
        return buf

    def _h2d_packed(self, batch: dict, num_reqs: int, num_tokens: int, narrow_seq_len: int = 0):
        """The eager step's seven int64 inputs on the device from ONE copy.

        The arrays are widened into one pinned int64 buffer on the host and copied
        with one non-blocking H2D copy; the device tensors are views into it. The
        old path made a pageable int32 copy and a widening kernel per array: 14
        device ops, ~5 us each between two decode graph replays on a B200
        (nsys, 2026-11-22). The in-flight rows' indices ride in the
        same buffer, so their gather costs no extra copy. The pinned buffer comes
        from torch's caching host allocator, which does not hand it out again
        until the copy that reads it has run. Opt-in, ``TND_RUNNER_PACKED_INPUTS=1``
        (measured neutral on the device step). Returns ``(token_ids, positions, slot_mapping, block_table,
        seq_lens, query_start_loc, sample_indices)``."""
        bt_host = np.asarray(batch["block_table"][:num_reqs])
        # ``narrow_seq_len`` > 0: the block table rides narrow (`_narrow_bt_need` columns) and is
        # copied into the stream's persistent full-width table on the device, as
        # `_h2d_block_table` does on the unpacked path
        need = self._narrow_bt_need(bt_host, narrow_seq_len) if narrow_seq_len > 0 else 0
        bt_cols = int(bt_host.shape[1]) if bt_host.ndim == 2 else 0
        narrow = 0 < need < bt_cols and bt_host.shape[0] > 0
        parts = [np.asarray(batch["token_ids"][:num_tokens]),
                 np.asarray(batch["positions"][:num_tokens]),
                 np.asarray(batch["slot_mapping"][:num_tokens]),
                 np.ascontiguousarray(bt_host[:, :need]) if narrow else bt_host,
                 np.asarray(batch["seq_lens"][:num_reqs]),
                 np.asarray(batch["query_start_loc"][:num_reqs + 1]),
                 np.asarray(batch["sample_indices"][:num_reqs])]
        flat = slots = None
        store = getattr(self, "_last_token_store", None)
        flags = batch.get("row_token_in_flight") if store is not None else None
        if flags is not None:
            f = np.asarray(flags)[:num_reqs].astype(bool)
            if f.any():
                rows = np.nonzero(f)[0]
                slots = np.asarray(batch["req_indices"])[:num_reqs][rows]
                # an in-flight row is a one-token row: its flat token index is its query start
                flat = parts[5][rows]
                check_in_flight_rows(rows, flat, slots, parts[5], num_reqs)
                store = self._ensure_last_token_store(int(slots.max()))
                parts += [flat, slots]
        # Each part starts on a 512-byte boundary, as a tensor of its own from the caching
        # allocator would. Triton specialises a pointer argument on 16-byte alignment: with
        # parts packed back to back (8-byte aligned) the served j4 cell recompiled
        # `_compressor_feed_kernel` four times inside one 52.8 s step (2026-11-22, `win3`).
        sizes = [int(a.size) for a in parts]
        offs, o = [], 0
        for n in sizes:
            offs.append(o)
            o += -(-n // _PACK_ALIGN) * _PACK_ALIGN
        host = torch.empty(max(o, 1), dtype=torch.int64,
                           pin_memory=torch.device(self.device).type == "cuda")
        hn = host.numpy()
        for a, n, o in zip(parts, sizes, offs):
            np.copyto(hn[o:o + n].reshape(a.shape), a, casting="unsafe")
        dev = host.to(self.device, non_blocking=True)
        out = [dev[o:o + n].view(a.shape) for a, n, o in zip(parts, sizes, offs)]
        if flat is not None:
            out[0].index_copy_(0, out[7], store.index_select(0, out[8]))
        if narrow:
            rows = int(bt_host.shape[0])
            table = self._bt_table(rows, bt_cols)
            table[:rows, :need].copy_(out[3])
            out[3] = table[:rows]
        return tuple(out[:7])

    def _in_flight_inputs(self, batch: dict, num_reqs: int):
        """``(flat_idx, slots, store)`` for this step's in-flight rows, or None."""
        if getattr(self, "_last_token_store", None) is None:
            return None
        flags = batch.get("row_token_in_flight")
        if flags is None:
            return None
        f = np.asarray(flags)[:num_reqs].astype(bool)
        if not f.any():
            return None
        rows = np.nonzero(f)[0]
        slots = np.asarray(batch["req_indices"])[:num_reqs][rows].astype(np.int64)
        # The in-flight token is the row's first: a one-token row's only token,
        # or group 0 of a verify row scheduled behind a frame (the assembler
        # flags any row with nothing to copy from the host). Its flat index is
        # the row's query start.
        flat = np.asarray(batch["query_start_loc"])[rows].astype(np.int64)
        check_in_flight_rows(rows, flat, slots, batch["query_start_loc"], num_reqs)
        store = self._ensure_last_token_store(int(slots.max()))
        return (
            torch.from_numpy(flat).to(self.device, non_blocking=True),
            torch.from_numpy(slots).to(self.device, non_blocking=True),
            store,
        )

    def _with_carry_key(self, batch: dict, slot: int = 0) -> dict:
        """`forward_launch`'s view of a step: on a step with verify rows of a model
        that accepts on the device, a copy with `SPEC_WRITE_CARRY` set, so the
        model writes the shift carry (plan-2026-11-15 §5), and `SPEC_ASYNC_SLOT`
        (the launch's slot, for the select-fault copy). Every other step is
        handed back as is. A copy, not a write: the C++ bridge reuses the dict.
        "Verify rows" is the mask the forward verifies by (`_spec_verify_mask`,
        ``spec_k > 0``), not `num_spec_rows`, which counts the decode region
        only (review-2026-11-20-a4 F6)."""
        if not _accepts_on_device(self.model):
            return batch
        if self._spec_verify_mask(batch, int(batch.get("num_reqs", 0) or 0)) is None:
            return batch
        return dict(batch, **{SPEC_WRITE_CARRY: 1, SPEC_ASYNC_SLOT: int(slot)})

    def _store_verify_tokens(self, out: dict, req_idx: np.ndarray) -> None:
        """THE TOKEN FEED for rows behind a verify frame (plan-2026-11-15 §5).

        `_store_last_tokens` wrote each row's sampler token; for a verify row that
        is not the token its request's next row feeds. Write
        ``emitted[r, accepted[r] - 1]``, the last token the verify row kept, into
        the store at the row's request index: the token the sync loop's host list
        holds at the position the next row starts from after the fix-up. The
        device pair is in verify-row order; verify row r is batch row ``v[r]``
        with ``v = flatnonzero(mask)`` (the mapping `spec_accept_outputs` uses).
        Device ops behind the forward, one pinned non-blocking index copy; no
        host read. A step without an accept decision writes nothing."""
        pair = out.get("spec_accept")
        if pair is None:
            return
        (accepted, emitted), mask = pair
        v = np.flatnonzero(np.asarray(mask, dtype=bool)[:req_idx.shape[0]])
        idx = req_idx[v].astype(np.int64)
        if idx.size != int(emitted.shape[0]) or (idx < 0).any():
            raise RuntimeError(
                f"verify rows {v.tolist()} have request indices {idx.tolist()}; the "
                f"model reported {int(emitted.shape[0])} verify rows")
        from tnd.models.deepseek_v4_attention import _to_device
        tok = emitted.gather(1, (accepted.long() - 1).unsqueeze(1)).squeeze(1)
        self._last_token_store.index_copy_(
            0, _to_device(torch.from_numpy(idx), torch.device(self.device)), tok.long())

    @torch.inference_mode()
    def forward_launch(self, batch: dict, sampling_params: SamplingParams,
                       output_token_ids=None, slot: int = 0) -> None:
        """Enqueue one step and return without waiting for the GPU.

        Writes the sampled tokens into the last-token store, then copies tokens
        and finished flags into pinned host buffer `slot` with a non-blocking
        copy and records an event. `forward_collect(slot)` waits on it. A step
        whose path materialises on the host anyway (logprobs) is stored as is.

        TND_STEP_PROFILE: records ``bridge_launch`` (see python/tnd/step_profile.py).
        The sync path's ``bridge_step`` cannot be recorded here, because this
        function returns before the GPU work it enqueued has finished; the
        device side is `bridge_collect`, in `forward_collect`.
        """
        _pin_thread_device(self.device)
        _kv_diag_mark("launch")
        # TND_STEP_TRACE: the launch's entry, before the lock (`_trace_marks`' "lock")
        _tr = bool(STEP_PROFILE.trace_path)
        _tt0 = time.perf_counter() if _tr else 0.0
        with self._forward_lock:
            # A model that saves state for an out-of-memory retry drops the previous
            # step's copies before this step can fail (Qwen3.5/3.6-MoE).
            _begin = getattr(self.model, "begin_served_step", None)
            if _begin is not None:
                _begin()
            # Clock starts inside the lock, as in `forward`: lock wait is a
            # caller property, not a per-row cost of this step.
            _prof = STEP_PROFILE.enabled
            _l0 = time.perf_counter() if _prof else 0.0
            # TND_STEP_TRACE: host marks of the launch's sections (`_trace_marks`)
            _tm = [("lock", time.perf_counter())] if _tr else None
            # The step's kind and the launch's consecutive sections
            # (python/tnd/step_profile.py). `_forward_impl` cuts the first three.
            _ep = batch.get("ep_lockstep")
            _gp = _ep is not None and bool(int(_ep[3]))
            _own = owns_prompt_row(batch) if _prof else None
            _sp = self._launch_split = STEP_PROFILE.begin_launch(
                int(batch.get("num_reqs", 0) or 0),
                step_kind(_gp, _own) if _prof else None)
            self._ensure_last_token_store(0)
            batch = self._with_carry_key(self._spec_view(batch), slot)
            self._validate_batch_indices(batch)
            self._take_plan(batch)
            self._bind_window_planes(batch)
            self._bind_request_slots(batch)
            self._bind_window_ring(batch, derive=getattr(self, "_derive_window_ring", False))
            if _tm is not None:
                _tm.append(("bind", time.perf_counter()))
            if self._kv_grower is not None:
                self._kv_grower.tick()
            if _tm is not None:
                _tm.append(("grow", time.perf_counter()))
            _missed = self._step_copies(batch)      # the "tier" section: the host tier, then the checkpoints
            if _tm is not None:
                _tm.append(("tier", time.perf_counter()))
            self._release_for_prompt_step(batch)
            if _tm is not None:
                _tm.append(("release", time.perf_counter()))
            # EARLY COLLECT (tnd/step_hooks.py, ServeLoop::collect_early): the serve
            # loop's callable that collects the step in flight. A model that fires it
            # from its layer loop gets it armed; any other model is collected here,
            # before its forward, after the step's host preparation above.
            _early = getattr(self, "_early_collect", None)
            if _early is not None:
                if getattr(self.model, "fires_early_collect", False):
                    _step_hooks.arm(_early)
                else:
                    _early()
            # The same route rule as `forward`. Verify steps reach here only when
            # the scheduler admits speculation on the async loop (set_spec_overlap_ok,
            # which the serve loop sets when serve.async_spec_choice grants the
            # async loop under MTP, the default since 2026-11-26). Such a step,
            # whole or split, writes the shift carry (`_with_carry_key`; on the
            # split its decode half does), its kept token into the store
            # (`_store_verify_tokens`) and copies its accept decision to pinned
            # memory (`_copy_accept_to_host`, A5). A split step's join hands the
            # accept decision over on the device (`_join_verify`).
            try:
                # TND_SYNC_TRACE (tnd/sync_trace.py): the device syncs of a prompt
                # step, by Python stack. Off: one attribute check.
                _st = None
                if SYNC_TRACE.armed or STEP_CPROFILE.armed:
                    _pr, _pt, _ds = prompt_shape(batch)
                    _info = {"prompt_rows": _pr, "prompt_tokens": _pt, "deepest_start": _ds,
                             "decode_rows": int(batch.get("num_decodes", 0) or 0)}
                    if SYNC_TRACE.armed and SYNC_TRACE.wants(_pt, _ds):
                        _st = SYNC_TRACE.step(_info)
                    elif STEP_CPROFILE.armed and STEP_CPROFILE.wants(_pr, _pt, _ds):
                        _st = STEP_CPROFILE.step(_info)
                if _st is None:
                    out = self._forward_routed(batch, sampling_params, output_token_ids,
                                               materialize=False)
                else:
                    with _st:
                        out = self._forward_routed(batch, sampling_params, output_token_ids,
                                                   materialize=False)
                if _early is not None:
                    _step_hooks.fire()          # the forward never reached its point
            finally:
                self._launch_split = None       # never read by a later sync forward
                if _early is not None:
                    _step_hooks.disarm()
            # the step's transients are back in the cache (`_release_for_prompt_step`)
            self._note_prompt_cache(batch)
            if self.kv_host_tier is not None:
                # Rotated-out conversations: copied on the tier's side stream
                # while the GPU runs the forward just dispatched.
                self.kv_host_tier.after_launch()
            if _tm is not None:
                _tm.append(("fwd", time.perf_counter()))
            if _sp is not None:
                # no cut yet: the runner's own decode graph served the step
                _sp.cut("launch_sample" if _sp.cuts else "launch_graph")
            if self._step_plan is not None:
                self._step_plan.drop_marks()    # parts the plan timed that did not run
            if _missed:
                out = self._drop_missed_rows(out, _missed)
            req_ids = np.asarray(out["req_ids"]).astype(np.uint64).copy()
            req_idx = np.asarray(out["req_indices"]).astype(np.int64).copy()
            n = int(req_ids.shape[0])
            tokens, finished = out["tokens"], out["finished"]
            if not torch.is_tensor(tokens):
                tokens = torch.from_numpy(np.asarray(tokens, dtype=np.int64)).to(self.device)
                finished = torch.from_numpy(np.asarray(finished, dtype=bool)).to(self.device)
            self._store_last_tokens(req_idx, tokens, n)
            self._store_verify_tokens(out, req_idx)
            accept = self._copy_accept_to_host(out, slot)
            # Two pinned output buffers, one per slot. Slot s is reused only
            # after forward_collect(s) has waited on its event, so a resize
            # here never races a pending copy.
            pins = getattr(self, "_async_pins", None)
            if pins is None:
                pins = self._async_pins = [None, None]
            if pins[slot] is None or pins[slot][0].numel() < n:
                cap = max(n, 1024)
                pins[slot] = (torch.empty(cap, dtype=torch.int32, pin_memory=True),
                              torch.empty(cap, dtype=torch.bool, pin_memory=True))
            tok_pin, fin_pin = pins[slot]
            tok_pin[:n].copy_(tokens[:n].to(torch.int32), non_blocking=True)
            fin_pin[:n].copy_(finished[:n].to(torch.bool), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            if not hasattr(self, "_async_pending"):
                self._async_pending = {}
            # The batch is gone by the time `forward_collect` runs, so carry the
            # two classifications it needs to split its own wall the same way.
            _npf = rows_past_one_token_decode(batch)
            # The whole step (launch to collect) is filed under its kind in
            # `forward_collect` from this stamp.
            _stamp = (STEP_PROFILE.stamp(_l0, step_kind(_gp, _own), n,
                                         int(batch.get("num_decodes", 0) or 0))
                      if _prof else None)
            self._async_pending[slot] = (req_ids, n, ev, _npf, _gp, _own, accept, _stamp)
            if _tm is not None and _stamp is not None:
                # the trace line's launch sections and allocator deltas (`_trace_marks`)
                _tm.append(("out", time.perf_counter()))
                _stamp.marks = _trace_marks(_tt0, _tm, STEP_PROFILE.alloc_delta())
                _rt = getattr(self, "_last_route", None)
                if _rt is not None:
                    _stamp.marks["route"] = _rt         # a mixed step's route (`_forward_routed`)
                if getattr(self, "_last_release", False):
                    _stamp.marks["released"] = 1        # `_release_for_prompt_step`
            if _prof:
                if _sp is not None:
                    _sp.cut("launch_store")
                _lms = (time.perf_counter() - _l0) * 1e3
                STEP_PROFILE.record_bridge(
                    "bridge_launch", int(batch.get("num_reqs", 0) or 0),
                    _lms, _npf, _gp, _own)
                if _stamp is not None:
                    _stamp.launch_ms = _lms
                    if STEP_PROFILE.trace_path:
                        # after the launch wall above: the trace's own cost stays out of it
                        _pl = plan_from_batch(batch)
                        _stamp.shape = prompt_shape(
                            batch, _pl.pad_rows if _pl is not None else ())
        _kv_diag_mark("after_launch")

    def set_early_collect(self, fn) -> None:
        """The serve loop's early-collect callable (`tnd.step_hooks`), or None."""
        self._early_collect = fn

    def _plan_ep_exchanges(self, ep_plan, batch: dict) -> None:
        """Hand the model's plan of this convoy step's exchanges to the exchange
        ledger (`tnd._ep_ledger`). A model without ``ep_exchange_plan`` gives none:
        the step then cannot be drained after an out-of-memory, and the group
        stops as before. Integer bookkeeping only."""
        fn = getattr(self.model, "ep_exchange_plan", None)
        if fn is None:
            _EP_LEDGER.refuse(f"{type(self.model).__name__} reports no exchange plan")
            return
        if _tp_world() > 1:
            _EP_LEDGER.refuse("tensor-parallel collectives run beside the exchanges and "
                              "are not counted")
            return
        got = fn(ep_plan, batch)
        if got is not None:
            _EP_LEDGER.plan(*got)

    def recover_after_oom(self) -> None:
        """After a forward raised a CUDA out-of-memory (`tnd.serve.free_after_forward_oom`
        calls this before it empties the allocator cache): drop the per-step state the
        failed forward left behind, so the next step starts clean. The engine has
        already undone the step.
        Failure path only."""
        self._launch_split = None
        plan = getattr(self, "_step_plan", None)
        if plan is not None and hasattr(plan, "drop_marks"):
            plan.drop_marks()
        fn = getattr(getattr(self, "model", None), "recover_after_oom", None)
        if fn is not None:
            fn()

    def forward_collect(self, slot: int = 0) -> dict:
        """Wait for launched step `slot`; return its tokens as numpy arrays.

        TND_STEP_PROFILE: records ``bridge_collect``, the host's wait on the
        step's event. It is the only phase on the async path that ends after a
        device sync, so it is where the step's device time appears.
        """
        req_ids, n, ev, npf, gp, own, accept, stamp = self._async_pending.pop(slot)
        _prof = STEP_PROFILE.enabled
        _kv_diag_mark("collect", f"slot {slot}, {n} rows")
        _tt0 = time.perf_counter()
        ev.synchronize()
        _done = time.perf_counter()
        _kv_diag_mark("after_collect")
        if _prof:
            STEP_PROFILE.record_bridge("bridge_collect", n, (_done - _tt0) * 1e3, npf, gp, own)
            STEP_PROFILE.end_step(stamp, _tt0, _done)
        # refusals the launch counted on the device instead of a host read (V4:
        # `deepseek_v4_attention.refuse_later`); the step's work is done, no wait
        chk = getattr(self.model, "check_deferred", None)
        if chk is not None:
            chk()
        tok_pin, fin_pin = self._async_pins[slot]
        out = {
            "req_ids": req_ids,
            "tokens": tok_pin[:n].numpy().copy(),
            "finished": fin_pin[:n].numpy().copy(),
        }
        if accept is not None:
            out.update(self._accept_from_host(slot, accept, out))
        if _prof:
            # `ev.synchronize()` above ran with the GIL released. The C++ bridge
            # (forward_bridge.cpp, GilHoldMark) takes this out of `gil_hold_collect`;
            # the wait itself is `bridge_collect`.
            out["gil_released_ms"] = (_done - _tt0) * 1e3
        return out

    def _copy_accept_to_host(self, out: dict, slot: int):
        """THE ACCEPT RESULT TO THE HOST on the async loop (plan-2026-11-15 §5, A5).

        A verify step's ``(accepted [Bv], emitted [Bv, K+1])`` are on the device;
        on a graph replay they are views of static buffers that the next replay
        of the same key overwrites. So the copy is queued here, inside the
        launch, behind the forward and before the step's event: one packed
        int32 device-to-pinned copy into slot ``slot``'s own buffer, no host
        wait. Slot ``slot`` is reused only after `forward_collect(slot)` waited
        on its event, so a resize here never races a pending copy.

        Returns ``(rows, width)`` for `_accept_from_host` (``rows``: the batch
        rows of the verify rows, from the step's host mask, which the batch
        dict no longer holds at collect), or None for a step without an accept
        decision (every plain step)."""
        pair = out.get("spec_accept")
        if pair is None:
            return None
        (accepted, emitted), mask = pair
        rows = _verify_rows_of(mask, len(out["req_ids"]), emitted)
        width = int(emitted.shape[1])
        need = rows.size * (1 + width)
        pins = getattr(self, "_accept_pins", None)
        if pins is None:
            pins = self._accept_pins = [None, None]
        if pins[slot] is None or pins[slot].numel() < need:
            # Pinned on a GPU (an async copy needs it); a CPU run copies in place.
            pins[slot] = torch.empty(max(need, 4096), dtype=torch.int32,
                                     pin_memory=torch.device(self.device).type == "cuda")
        packed = torch.cat([accepted.reshape(-1).to(torch.int32),
                            emitted.reshape(-1).to(torch.int32)])
        pins[slot][:need].copy_(packed, non_blocking=True)
        return rows, width

    def _accept_from_host(self, slot: int, accept: tuple, out: dict) -> dict:
        """`forward_collect`'s half of `_copy_accept_to_host`, after the step's
        event: the landed pair put into batch order (`accept_in_batch_order`),
        new arrays, so the pinned buffer may be reused. Then the select-fault
        counters this step's selecting replay queued into its slot's buffer
        (`V4ForCausalLM.check_async_select_faults`): landed by the same event,
        and no later launch writes that buffer before this collect returns."""
        rows, width = accept
        bv = rows.size
        flat = self._accept_pins[slot][:bv * (1 + width)].numpy()
        check = getattr(self.model, "check_async_select_faults", None)
        if check is not None:
            check(slot)
        return accept_in_batch_order(out["tokens"], out["finished"], rows, flat[:bv],
                                     flat[bv:].reshape(bv, width))

    def _take_plan(self, batch: dict) -> None:
        """Read this step's graph plan (one struct unpack) and run the capture
        protocol when the plan says work waits; hand the plan to a model that
        executes its own families (DeepSeek-V4)."""
        host = self._graph_host
        plan = graph_family.read_plan(batch, host) if host is not None else None
        if plan is not None and (plan.pending or host._waiting):
            host.service(plan)
        self._step_plan = plan
        if host is not None:
            self.model._step_plan = plan

    def _graph_room_bytes(self) -> int:
        """Device bytes a new recording may take: free memory plus the
        allocator's cached free blocks, minus the floor the KV pool keeps.

        With a growable pool the floor is the grower's (`Grower.capture_room`):
        the measured margin of one prompt step, and while it keeps it the GPU
        share outside ``gpu_memory_utilization``. A fixed pool keeps the measured
        prefill reserve."""
        room = self._graph_room_measured()
        # A/B and gate only: a cap that
        # forces the planner to choose; unset by default
        cap = os.environ.get("TND_GRAPH_ROOM_CAP_GIB")
        return min(room, int(float(cap) * 2**30)) if cap else room

    def _capture_probe(self) -> dict:
        """What frames a recording made while serving (`graph_family.PlannerHost.probe`):
        ``inflight``, per step launched and not yet collected (`forward_launch`), its
        rows, prompt rows and whether the device finished it; ``tier``, the host
        tier's pinning totals (empty without a tier). A part that cannot be read is
        None. Reads only."""
        out: dict = {"inflight": [], "tier": {}}
        try:
            for slot, p in sorted(getattr(self, "_async_pending", {}).items()):
                try:
                    done = bool(p[2].query())
                except Exception:  # noqa: BLE001
                    done = None
                out["inflight"].append({"slot": slot, "n": int(p[1]), "npf": int(p[3]),
                                        "done": done})
        except Exception:  # noqa: BLE001
            out["inflight"] = None
        try:
            if self.kv_host_tier is not None:
                tot = {"register_s": 0.0, "fault_s": 0.0, "chunks": 0}
                for sp in self.kv_host_tier.spaces:
                    if sp.lazy is not None:
                        for k in tot:
                            tot[k] += sp.lazy.counters[k]
                out["tier"] = tot
        except Exception:  # noqa: BLE001
            out["tier"] = None
        return out

    def _warm_decode_graphs(self, host) -> str | None:
        """The decode warmup: record the runner's decode graphs (through the graph planner
        when there is one, else `capture_all`), or, when `decode_graphs_skip_reason` gives a
        reason, record none and run `warm_decode_eager` once. Either way the first forward on
        the KV cache has run, so the model-owned families find their arenas bound. Sets
        ``_decode_graphs_skipped``, which sends every decode step to the model's eager
        forward (`_forward_impl`); a model that records its own decode graphs replays them
        there. Returns the reason, or None when the graphs were recorded."""
        why = decode_graphs_skip_reason(self.model, self._graph_runner)
        self._decode_graphs_skipped = why is not None
        if why is None:
            if not self._decode_graphs_through_planner(host):
                self._graph_runner.capture_all(barrier=_tp_capture_barrier_for(self))
            return None
        rows = int(max(self._graph_runner.buckets))
        try:
            warm_decode_eager(self._graph_runner)
        except Exception as e:  # noqa: BLE001 -- the model-owned captures must still run
            # Before the skip a failed bucket was absorbed by `capture_all` and the
            # model-owned families still captured. Keep that: they run next and each
            # refuses on its own (with its reason) if the arenas did not get bound.
            logger.warning("decode graphs not captured at load: %s; the eager %d-row warmup "
                           "forward that binds the KV cache failed (%s: %s); the model-owned "
                           "graph captures are still attempted", why, rows, type(e).__name__,
                           str(e).splitlines()[0][:200] if str(e) else "")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return why
        logger.info("the runner's decode graphs not captured: %s; the warmup ran one eager "
                    "%d-row forward to bind the KV cache", why, rows)
        return why

    def _decode_graphs_through_planner(self, host) -> bool:
        """Capture the runner's decode graphs through the graph planner's load
        protocol (`CUDAGraphRunner.load_through_planner`) when there is a planner
        and `graph_family.build_host` would give them a family (the model does not
        refuse them). False: the caller runs `capture_all`."""
        gr = self._graph_runner
        if host is None or gr is None or not hasattr(gr, "load_through_planner"):
            return False
        if getattr(host, "group", None) is not None:
            # Expert parallelism: `capture_all` records every bucket in the same
            # order on every rank, as before the planner; `register_graph_family`
            # then keeps the buckets every rank holds.
            return False
        ok = getattr(self.model, "cuda_graph_ok", None)
        if callable(ok) and not ok(1):
            return False
        limit = (getattr(self.model, "graph_ctx_limit", None)
                 if hasattr(self.model, "cuda_graph_ok") else None)
        gr.load_through_planner(host, limit if limit is not None else 2**31 - 1)
        return True

    def _graph_captured(self, nbytes: int) -> None:
        """`graph_family.PlannerHost.on_capture`: a recording while serving took ``nbytes``
        of device memory (negative: drops gave it back). The KV grower's prompt room
        follows it (`kv_growth.Grower.note_capture`)."""
        g = self._kv_grower
        if g is not None:
            g.note_capture(int(nbytes))

    def _graph_kv_bytes(self) -> int:
        """Bytes the KV pool would hold if no more graphs recorded: what it maps
        now plus the room it would grow into (`Grower.capture_room`). 0 for a
        fixed pool: a byte a graph does not take never reaches it. The graph
        planner's worth rule weighs a recording's bytes against this
        (`GraphPlanner.set_kv_bytes`)."""
        g = self._kv_grower
        if g is None:
            return 0
        return int(g.space.mapped_bytes()) + max(0, int(self._graph_room_measured()))

    def _graph_reach_tokens(self) -> int:
        """Tokens the KV pool holds now: no request longer than this can run yet,
        so a graph family that serves only longer contexts is left for the planner
        to record while serving (`graph_family.capture_at_load` ``reach_from``).
        0: unknown (no check)."""
        g = self._kv_grower
        bs = g.block_size if g is not None else int(getattr(self.kv_cache, "block_size", 0) or 0)
        return int(self.num_gpu_blocks or 0) * int(bs or 0)

    def _graph_room_measured(self) -> int:
        free, total = torch.cuda.mem_get_info(self.device)
        cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        g = self._kv_grower
        if g is not None:
            keep = None
            if g.grow_engine is None:
                # load time, before the server's `attach_kv_engine`: the share
                # choice it will make (`kv_growth_keeps_util_share`)
                import types
                from tnd.kv_growth import kv_growth_keeps_util_share
                keep, _ = kv_growth_keeps_util_share(
                    types.SimpleNamespace(gpu_memory_utilization=self.gpu_memory_utilization))
            return int(g.capture_room(free, cached, total, keep_util_share=keep))
        return int(free + cached - int(self._prefill_reserve_bytes))

    def graph_planner_handle(self):
        """The planner to attach to the engine (`EngineCore.set_graph_planner`,
        `_tnd_server.Server.set_graph_planner`), or None."""
        return self._graph_host.handle() if self._graph_host is not None else None

    def lockstep_route_static_tokens(self):
        """The token rule to hand `_tnd_server.Server.set_lockstep_route`, or None
        when the model takes no priced lockstep route (convoy wire v7; DeepSeek-V4
        under EP: `V4ForCausalLM.lockstep_route_static_tokens`). Read once, at serve
        start."""
        fn = getattr(self.model, "lockstep_route_static_tokens", None)
        return fn() if callable(fn) else None

    def needs_request_slots(self) -> bool:
        """True when the model keeps state per request and binds it by the
        engine's request slot (`_bind_request_slots`). The engine must then
        hand slots out: `EngineCore.set_request_slots(True)` /
        `_tnd_server.Server.set_request_slots(True)`, before any request."""
        return (callable(getattr(self.model, "bind_request_slots", None))
                and (bool(getattr(self.model, "spec_slots_available", False))
                     or bool(getattr(self.model, "keeps_request_state", False))))

    def needs_slot_owner_table(self) -> bool:
        """True when the model takes the engine's slot owner table in
        `bind_request_slots` (``takes_slot_owner``; the hybrid linear-attention
        model). The engine must then build it: `EngineCore.set_slot_owner_table(True)`
        / `_tnd_server.Server.set_slot_owner_table(True)`, with request slots on."""
        return self.needs_request_slots() and bool(getattr(self.model, "takes_slot_owner", False))

    def _serves_pairs(self) -> bool:
        """True when every decode row this server runs is two positions: an MTP pair, or a
        row without a draft padded to two (DeepSeek-V4 MTP with no collective in the
        forward). serve.py and llm.py turn the C++ assembler's pad mode on by the same
        predicate (`mtp_skips_load_decode_graphs`). The steps this runner builds by hand at
        load (`price_mixed_routes`, `_probe_mixed_step`, `_measure_serve_step`) then build
        their decode rows as pairs (`memory_probe._row_batch`)."""
        fn = getattr(getattr(self, "model", None), "mtp_skips_load_decode_graphs", None)
        return bool(callable(fn) and fn())

    def _model_merges(self, batch: dict) -> bool:
        """The static rule: the model runs this mixed step (decode rows and prefill
        rows) whole (DeepSeek-V4's `merges_mixed_step`: one ragged forward from 4,096
        prompt tokens) -- one forward, one sampler, one `.cpu()` -- instead of the
        two-stream split (`_forward_overlap`). The fallback of `_mixed_route`."""
        merges = getattr(self.model, "merges_mixed_step", None)
        return merges is not None and merges(batch) is True

    def _verifies_in_one_forward(self) -> bool:
        """True when a verify row runs inside this runner's forward: a FlashInfer
        paged-prefill runner is attached, or the model runs its own verify step
        (DeepSeek-V4 MTP, `handles_spec_verify`). serve.py (`_fi_one_forward`)
        and worker.py (`_fi_verify_one_forward`) test the same two things."""
        kv_cache = getattr(self, "kv_cache", None)
        return (
            getattr(kv_cache, "_flashinfer_prefill_runner", None) is not None
            or bool(getattr(getattr(self, "model", None), "handles_spec_verify", False))
        )

    def _spec_verify_mask(self, batch: dict, num_reqs: int):
        """This step's verify rows as a [num_reqs] bool array, or None if it has none.

        The C++ scheduler writes `spec_k`, the number of draft tokens at the end
        of each row. A row with `spec_k > 0` is a verify row. The mask is taken
        from it only when this runner verifies in one forward
        (`_verifies_in_one_forward`). Without that, serve.py and worker.py set
        no mask (worker.py verifies with K+1 single-token decodes instead), so
        the mask stays None, as it did before `spec_k` existed.

        A batch without `spec_k` (a dict built by hand in a test, a TP
        follower's rebuilt dict) falls back to the caller's `is_spec_verify`.
        """
        spec_k = batch.get("spec_k")
        if spec_k is None:
            source = batch.get("is_spec_verify")
        else:
            source = np.asarray(spec_k) > 0 if self._verifies_in_one_forward() else None
        if source is None:
            return None
        mask = np.asarray(source, dtype=bool)[:num_reqs]
        return mask if mask.any() else None

    def _take_spec_accept(self, spec_verify_mask):
        """The model's own accept decision for this step's verify rows (M1a,
        `V4ForCausalLM.take_spec_accept`), on the device; None when the step has
        no verify row or the model does not decide acceptance itself."""
        take = getattr(self.model, "take_spec_accept", None)
        if spec_verify_mask is None or take is None:
            return None
        return take()

    def _attach_per_position_argmax(self, out: dict, per_position_argmax,
                                    spec_verify_mask) -> None:
        """#7 S4: one [K+1] int32 argmax array per verify row and None for the
        other rows, so the list lines up with the batch rows; plus the model's own
        drafts for those rows when it reports them. The spec callers (serve.py,
        worker.py) feed both to `verify_greedy`. Absent unless the step had
        verify rows: the default path is untouched."""
        if per_position_argmax is None:
            return
        it = iter(per_position_argmax)
        out["per_position_argmax"] = [next(it) if v else None for v in spec_verify_mask]
        take = getattr(self.model, "take_spec_drafts", None)
        md = take() if take is not None else None
        if md is not None:
            out["spec_drafts"] = np.asarray(md, dtype=np.int32)

    def _spec_view(self, batch: dict) -> dict:
        """`legacy_spec_view` for this runner's model. Applied once per step,
        before the split decision, so `_splits_mixed_step`, `_forward_overlap`
        and `_forward_impl` all read the same counts."""
        return legacy_spec_view(
            batch, bool(getattr(getattr(self, "model", None), "handles_spec_verify", False)))

    def _splits_mixed_step(self, batch: dict) -> bool:
        """The step takes the two-stream split (`_forward_overlap`) by the static
        rule: overlap mode is on, the step has decode rows and prefill rows, its
        verify rows can be cut (`_verify_rows_allow_split`), and the model does not
        run it as one forward (`_model_merges`)."""
        mixed = batch.get("num_decodes", 0) > 0 and batch.get("num_prefills", 0) > 0
        if not (self._overlap_mode and mixed):
            return False
        if not self._verify_rows_allow_split(batch):
            return False
        return not self._model_merges(batch)

    def _verify_rows_allow_split(self, batch: dict) -> bool:
        """Can the split cut this step correctly? True for a step without verify
        rows (an MTP step whose decode rows are all padded rows included: its
        decode half is a decode-only step of such rows). For one with verify rows,
        what `_splits_verify_step` says."""
        mask = self._spec_verify_mask(batch, int(batch.get("num_reqs", 0) or 0))
        if mask is None:
            return True
        return self._splits_verify_step(batch, mask)

    def _splits_verify_step(self, batch: dict, mask) -> bool:
        """A mixed step with verify rows can be cut in two halves when the model
        makes the accept decision on the device (`_accepts_on_device`: its verify
        reads nothing back mid-forward) and every verify row is a decode row, so
        the cut at the decode token count keeps them in the decode half. Any other
        such step stays whole."""
        if not _accepts_on_device(getattr(self, "model", None)):
            return False
        return not np.asarray(mask, dtype=bool)[int(batch["num_decodes"]):].any()

    def _mixed_route(self, batch: dict) -> tuple[str, bool]:
        """``(route, timed)`` of a mixed step that may take either route: ``"whole"``
        (`_forward_impl`) or ``"split"`` (`_forward_overlap`). ``TND_MIXED_ROUTE`` forces
        a route or the static rule (`_model_merges`); by default `tnd.mixed_route`
        chooses from the price measured at load (`price_mixed_routes`), and ``timed``
        asks the caller to time the step for the chooser's online correction (only once
        a price exists). A model that must keep the static rule for this step
        (`mixed_route_free` False: V4 under expert parallelism) keeps it. The price's
        prompt size is the step's tokens past its decode region (`_split_point`: two per
        MTP pair or padded row), its decode size the decode rows."""
        mode = getattr(self, "_mixed_mode", "static")
        if mode in ("whole", "split"):
            return mode, False
        static_whole = self._model_merges(batch)
        ch = getattr(self, "_mixed_chooser", None)
        free = getattr(self.model, "mixed_route_free", None)
        if ch is None or mode == "static" or (free is not None and not free(batch)):
            return ("whole" if static_whole else "split"), False
        nd, ndt = _split_point(batch)
        nt = int(batch.get("num_tokens", 0) or 0)
        ctx = int(batch.get("max_seq_len", 0) or 0)
        return ch.choose(nt - ndt, nd, ctx, static_whole), ch.timed

    def price_mixed_routes(self) -> None:
        """Price both routes of a mixed step at load, per shape, and hand the table to the
        chooser (`tnd.mixed_route.RoutePrice`).

        Called once the KV pool has settled and before the server serves (`tnd.serve`,
        `tnd.LLM`). For each context bucket C of `mixed_route.ctx_grid`, each prompt point P
        and each decode-row point D: one dummy mixed step on live KV (`mixed_route.price_batch`:
        D decode rows at position C and a prompt part of P tokens, over a prefix of C tokens
        walked from position 0 into the pool's first blocks; under MTP each decode row is a
        pair, `_serves_pairs`, its speculative writes on the trash slot), timed whole and
        split with
        `tnd.gpu_timing.eager_ms`: started on an idle GPU, the host's launch and every device
        wait inside the step included, the cost a served step pays (a V4 step waits on the
        device inside its launch, so no timing of it is GPU-bound; 1x B200: 220-900 ms of
        enqueue against 32-72 ms of device time with `gpu_ms`'s pre-roll). One startup-cache
        entry per bucket (`tnd.startup_cache.measured`, written when no unexplained CPU
        throttling hit it; a fixed quota is part of the key): a start with the same GPU model, software, flags and
        sizes reads it and runs nothing. The walk runs only when a bucket has no entry, before
        the cache's watch opens.

        Not priced (the static rule decides, as before the price): no chooser
        (``TND_MIXED_ROUTE`` set, or the split is off), tensor or expert parallelism, a model
        that refuses the choice (`mixed_route_free`), a pool too small for the smallest
        bucket. A failure is logged and leaves the static rule.

        The memory budget. A model that counts its own step transient
        (``step_transient_bytes``: Qwen3.5/3.6-MoE, whose steps gather each row's
        linear-attention state and run 256 experts' grouped-GEMM workspace) is never asked to
        run a step that cannot fit: each walk chunk is cut to the rows that fit in free memory
        (`mixed_route.walk_rows`), and a shape whose larger route needs more than is free is
        not run (`mixed_route.shape_bytes`, logged with both numbers). A bucket whose walk or
        every shape cannot fit is not measured and not cached; its steps take the nearest
        measured bucket, and with none the static rule decides. 1x H100 NVL held to 80 GB, Qwen3.6-35B-A3B,
        113 rows, 2026-12-08: the walk's first chunk ran out of memory with 12 MiB free and the
        whole price fell back. A model without the count runs every shape as before.

        One shape is left unpriced,
        and logged with its reason, when it runs out of memory, when the step refuses
        (a deferred refusal or a select fault, drained after each shape so none reaches a
        served step), or when a pair step would capture a verify graph the load did not."""
        ch = getattr(self, "_mixed_chooser", None)
        if ch is None or ch.table is not None:
            return
        from tnd import mixed_route as mr
        from tnd.config import ep_world_size, tp_world_size
        dev = torch.device(self.device)
        bs = int(self._kvb.block_size)
        budget = int(self._probe_rows())
        max_rows = int(self.max_batch_size)
        cap = int(self.max_num_batched_tokens or 0) or (budget + max_rows)
        vocab = int(self._engine_vocab_size or self.config.vocab_size)
        # under MTP every served decode row is two positions: the dummy steps use pairs
        pairs = self._serves_pairs()
        dt = 2 if pairs else 1
        P = mr.prompt_grid(min(budget, cap - dt), bs)
        D = mr.decode_grid(max_rows)
        C = mr.ctx_grid((int(self.max_blocks_per_seq) - 1) * bs, bs)
        pool = int(getattr(self, "num_gpu_blocks", 0) or 0)
        while C and mr.blocks_needed(C[-1], P[-1], D[-1], bs) > pool:
            C.pop()
        why = None
        if dev.type != "cuda":
            why = "not a CUDA device"
        elif tp_world_size() > 1 or getattr(self, "_tp_batch_channel", None) is not None:
            why = "tensor parallelism: every rank would have to run the dummy steps together"
        elif ep_world_size() > 1:
            why = "expert parallelism: the split does not run there"
        elif not C:
            why = f"the pool's {pool} blocks cannot hold the smallest bucket's dummy steps"
        else:
            free = getattr(self.model, "mixed_route_free", None)
            sample = mr.price_batch(C[0], P[0], 1, bs, self.max_blocks_per_seq, vocab,
                                    C[-1] // bs, C[-1] // bs + D[-1], pairs=pairs)
            if free is not None and not free(sample):
                why = f"{type(self.model).__name__} keeps its own rule (mixed_route_free)"
        if why is not None:
            logger.info("mixed route price: not measured (%s); the static rule decides", why)
            return
        import copy

        from tnd import gpu_timing
        from tnd import memory_probe as mp
        from tnd import startup_cache as sc
        t0 = time.perf_counter()
        hits0 = (copy.deepcopy(GRAPH_HITS._n), copy.deepcopy(GRAPH_HITS._sizes),
                 copy.deepcopy(GRAPH_HITS._why))
        params = SamplingParams(temperature=0.0, max_new_tokens=1)
        dec_base = C[-1] // bs
        pp_base = dec_base + D[-1]
        spec = getattr(self, "kv_spec", None)
        common = {
            "model": type(self.model).__name__,
            "config": sc.config_digest(self.config),
            "dtype": str(getattr(self, "dtype", None)),
            "block_size": bs, "max_blocks_per_seq": int(self.max_blocks_per_seq),
            "max_batch_size": max_rows, "token_cap": cap, "budget": budget,
            "kv_bytes_per_block": self._kv_pool_bytes(1),
            "kv_spec": spec.summary(bs) if spec is not None else None,
            "lanes": [[d.lane, d.format] for d in (getattr(self, "kv_lane_decisions", None) or [])],
            "P": P, "D": D, "dec_base": dec_base, "pp_base": pp_base,
        }
        if pairs:
            # a table of pair steps is not one of one-token rows (an MTP-off key keeps its form)
            common["decode_tokens"] = 2
        code, env_names = sc.tnd_package_files(), sc.server_env_names()

        # A model that keeps its window in planes gets the plane table the engine would send
        # (`mixed_route.window_plane_table`); without one every window row of the step goes
        # to the store's trash row and a split step faulted (plan §7.1).
        n_planes = (int(getattr(self.model, "window_planes", 0) or 0)
                    if getattr(self.model, "uses_window_planes", False) else 0)
        plane_of: dict = {}

        def prep(batch):
            # what `forward_launch` does before the forward, for a hand-built step
            if n_planes:
                batch["window_plane_table"] = mr.window_plane_table(batch, bs, plane_of, n_planes)
            self._validate_batch_indices(batch)
            self._take_plan(batch)
            self._bind_window_planes(batch)
            self._bind_request_slots(batch)

        walked = [0]
        skipped: list = []
        # (C, P, D, need, free): shapes the model's own count says cannot fit now; never run
        no_room: list = []
        step_bytes = getattr(self.model, "step_transient_bytes", None)

        class _NoRoom(Exception):
            pass

        def free_now() -> int:
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            return int(torch.cuda.mem_get_info(dev)[0])
        unpriced: list = []         # (C, P, D, why): shapes left to the static rule, not OOM
        # timed calls per route and shape (after one untimed call): the median is kept
        REPS = 3
        lazy = getattr(self.model, "verify_capture_missing", None) if pairs else None

        def why_not(b) -> str | None:
            # a pair step whose verify graph was not captured at load would capture it here,
            # in memory the pool was not sized for
            key = lazy(int(b["num_decodes"]), int(b["max_seq_len"])) if lazy else None
            return None if key is None else f"verify graph {key} not captured at load"

        cur = [None]            # the shape being priced, for the failure messages

        def drain() -> None:
            # what the step left for the next served step to raise: the key-coverage
            # refusals counted on the device and the select-fault counters its selecting
            # replays queued (V4). Raised here, they mark this shape, not a request.
            # Both are read even when the first raises, so neither is left for the next
            # shape; the first error is the one raised.
            first = None
            for name in ("check_deferred", "_check_select_faults"):
                fn = getattr(self.model, name, None)
                if callable(fn):
                    try:
                        fn()
                    except (NotImplementedError, RuntimeError) as e:
                        first = first or e
            if first is not None:
                raise first

        def drain_quietly(where: str) -> None:
            try:
                drain()
            except (NotImplementedError, RuntimeError) as e:
                logger.warning("mixed route price: %s left a refusal behind (%s: %s); dropped",
                               where, type(e).__name__, str(e)[:200])

        def walk_to(c: int) -> None:
            # the live KV: one sequence from position 0, a budget of rows at a time, into
            # blocks 0 .. c/bs - 1 (`memory_probe.prompt_batch`, as `_walk_context` does)
            while walked[0] < c:
                n = min(budget, c - walked[0])
                if step_bytes is not None:
                    free = free_now()
                    fit = mr.walk_rows(step_bytes, n, walked[0], free, bs)
                    if fit <= 0:
                        raise _NoRoom(
                            f"the walk to {c} tokens: one {bs}-token chunk from position "
                            f"{walked[0]} needs {step_bytes(0, [bs], int(walked[0] > 0)) / 2**20:.0f}"
                            f" MiB, {free / 2**20:.0f} MiB free beside the KV pool")
                    n = fit
                b = mp.prompt_batch(n, walked[0], bs, self.max_blocks_per_seq, vocab, 1)
                prep(b)
                self._forward_impl(b, params)
                walked[0] += n
            torch.cuda.synchronize(dev)

        def measure_bucket(c: int) -> dict:
            ms = {r: [] for r in mr.ROUTES}
            enq = {r: [] for r in mr.ROUTES}
            used = []
            for i, p in enumerate(P):
                row_ms = {r: [] for r in mr.ROUTES}
                row_enq = {r: [] for r in mr.ROUTES}
                row_d = []
                for j, d in enumerate(D):
                    dd, _ = mr.shape_rows(c, p, d, max_rows, cap, dt)
                    row_d.append(dd)
                    b = (mr.price_batch(c, p, dd, bs, self.max_blocks_per_seq, vocab,
                                        dec_base, pp_base, pairs=pairs) if dd >= 1 else None)
                    why = why_not(b) if b is not None else None
                    if why is not None:
                        unpriced.append((c, p, dd, why))
                    if b is None or why is not None:
                        for r in mr.ROUTES:
                            row_ms[r].append(None)
                            row_enq[r].append(None)
                        continue
                    # from an empty cache, as the probe measured the margin the pool left:
                    # blocks the shapes before cut for other sizes would leave a large shape
                    # short (`_release_for_prompt_step`)
                    free = free_now()
                    if step_bytes is not None:
                        need = mr.shape_bytes(step_bytes, c, p, dd)["need"]
                        if need > free:
                            no_room.append((c, p, dd, need, free))
                            for r in mr.ROUTES:
                                row_ms[r].append(None)
                                row_enq[r].append(None)
                            continue
                    cur[0] = (c, p, dd)
                    prep(b)
                    got = {}
                    try:
                        # alternate which route goes first, so a drift in clocks favours neither
                        for r in (mr.ROUTES if (i + j) % 2 == 0 else mr.ROUTES[::-1]):
                            if r == "whole":
                                def run(b=b):
                                    self._forward_impl(b, params, None, materialize=False)
                            else:
                                def run(b=b):
                                    self._forward_overlap(b, params, None, materialize=False)
                            got[r] = gpu_timing.eager_ms(run, REPS)
                        # A device error (an illegal access) raises at this synchronize,
                        # before the drain, and stops the price below.
                        torch.cuda.synchronize(dev)
                        try:
                            drain()
                        except (NotImplementedError, RuntimeError) as e:
                            # a refusal or a select fault the step counted: no price, the
                            # static rule decides this shape
                            got = {}
                            unpriced.append((c, p, dd, f"the step refused: {str(e)[:120]}"))
                    except NotImplementedError as e:
                        got = {}
                        unpriced.append((c, p, dd, f"the step refused: {str(e)[:120]}"))
                    except torch.cuda.OutOfMemoryError:
                        # this shape does not fit beside the pool now: no price (the static
                        # rule decides it), the rest of the grid goes on
                        got = {}
                        torch.cuda.synchronize(dev)
                        torch.cuda.empty_cache()
                        drain_quietly(f"the out-of-memory shape C{c}/P{p}/D{dd}")
                        skipped.append((c, p, dd))
                    for r in mr.ROUTES:
                        t = got.get(r)
                        row_ms[r].append(None if t is None else round(t.ms, 4))
                        row_enq[r].append(None if t is None else round(t.enqueue_ms, 3))
                for r in mr.ROUTES:
                    ms[r].append(row_ms[r])
                    enq[r].append(row_enq[r])
                used.append(row_d)
            torch.cuda.synchronize(dev)
            mine = sum(1 for x in no_room if x[0] == c)
            if mine and all(t is None for r in mr.ROUTES for row in ms[r] for t in row):
                # nothing fitted: raise rather than return, so the startup cache keeps no
                # empty table for a later start that has the memory
                raise _NoRoom(f"no shape of the {c}-token bucket ran: {mine} need more than "
                              f"the free memory beside the KV pool")
            return {"P": P, "D": D, "ms": ms, "enq_ms": enq, "d_used": used,
                    "timing": f"eager_ms median of {REPS}"}

        buckets = {}
        broken = None
        try:
            with torch.inference_mode():
                keys = {c: dict(common, C=int(c)) for c in C}
                missing = [c for c in C
                           if sc.lookup("mixed_route_price", keys[c], code=code,
                                        env_names=env_names, device=self.device)[2] is None]
                if missing:
                    try:
                        walk_to(max(missing))
                    except _NoRoom:
                        pass        # each bucket's own walk below says which ones cannot run
                for c in C:
                    def measure(c=c):
                        walk_to(c)          # walked above unless another process wrote first
                        return measure_bucket(c)
                    try:
                        buckets[c] = sc.measured(
                            "mixed_route_price", keys[c], measure, code=code,
                            env_names=env_names, device=self.device, describe=f"ctx {c}")
                    except _NoRoom as e:
                        # this bucket is not measured (nothing cached); the others still are,
                        # and its steps take the nearest measured bucket, as for a bucket the
                        # pool cannot hold (no bucket at all: the static rule)
                        logger.warning("mixed route price: ctx %d not measured (%s)", c, e)
        except Exception as e:  # noqa: BLE001 -- the static rule stays
            logger.warning("mixed route price: failed at shape (C, P, D) = %s (%s: %s); the "
                           "static rule decides", cur[0], type(e).__name__, str(e)[:300])
            buckets = {}
        finally:
            try:
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
                drain_quietly("the price")
            except Exception as e:  # noqa: BLE001 -- raised below, after the state is reset
                broken = e
            self._step_plan = None
            if getattr(self, "_graph_host", None) is not None:
                self.model._step_plan = None
            # A pair step's accept decision and drafts are the dummy rows', not a request's.
            # Its other speculative writes went to the trash slot (no `spec_slots` key).
            if pairs:
                self.model._spec_last_accept = self.model._spec_last_drafts = None
            # the dummy steps are not served steps: they leave no count or profile behind
            GRAPH_HITS._n, GRAPH_HITS._sizes, GRAPH_HITS._why = hits0
            STEP_PROFILE.reset()
        if broken is not None:
            # a device error (an illegal access) leaves the CUDA context unusable: stop the
            # start here rather than serve on it
            raise RuntimeError(f"mixed route price: the GPU did not drain after the price, "
                               f"last shape (C, P, D) = {cur[0]} "
                               f"({type(broken).__name__}: {str(broken)[:200]}); the CUDA "
                               f"context is unusable") from broken
        if no_room:
            logger.warning("mixed route price: %d shapes need more than the free memory beside "
                           "the pool by the model's own count and were not run (the static "
                           "rule decides them): %s", len(no_room), ", ".join(
                               f"C{c}/P{p}/D{d} needs {n / 2**20:.0f} MiB, {f / 2**20:.0f} MiB "
                               f"free" for c, p, d, n, f in no_room))
        if not buckets:
            return
        table = mr.RoutePrice(buckets)
        ch.set_table(table)
        logger.info("mixed route price: %d shapes in %d context buckets in %.1f s (walked %d "
                    "tokens of live KV; decode rows %s); the chooser starts from it",
                    len(P) * len(D) * len(buckets), len(buckets), time.perf_counter() - t0,
                    walked[0], "MTP pairs, two positions each" if pairs else "one token each")
        for line in table.lines():
            logger.info("mixed route price: %s", line)
        # The KV growth's floor rung comes from this table (`kv_growth.priced_floor_rows`).
        grower = getattr(self, "_kv_grower", None)
        if grower is not None:
            grower.set_step_price(mr.prompt_step_ms(table))
        if skipped:
            logger.warning("mixed route price: %d shapes did not fit in free memory beside the "
                           "pool and have no price (the static rule decides them): %s",
                           len(skipped), ", ".join(f"C{c}/P{p}/D{d}" for c, p, d in skipped))
        if unpriced:
            logger.warning("mixed route price: %d shapes have no price (the static rule decides "
                           "them): %s", len(unpriced),
                           "; ".join(f"C{c}/P{p}/D{d}: {w}" for c, p, d, w in unpriced))

    def _forward_routed(self, batch: dict, sampling_params, output_token_ids,
                        materialize: bool = True) -> dict:
        """One step through its route: a mixed step (decode and prefill rows, the
        split on, and verify rows only where `_verify_rows_allow_split` lets them
        split) whole or split (`_mixed_route`), any other step whole. A step the
        chooser decided is timed with two CUDA events on this stream (before the
        first kernel, after the join), read at a later step without a host wait
        (`MixedRouteChooser.poll`)."""
        mixed = (self._overlap_mode
                 and batch.get("num_decodes", 0) > 0 and batch.get("num_prefills", 0) > 0
                 and self._verify_rows_allow_split(batch))
        route, timed = self._mixed_route(batch) if mixed else ("whole", False)
        # the step trace names a mixed step's route (`forward_launch`'s launch marks)
        self._last_route = route if mixed else None
        ch = getattr(self, "_mixed_chooser", None)
        if ch is not None and ch.pending:
            ch.poll()
        # TND_TORCH_PROFILE window: a step with prompt rows, on either route (or a
        # decode-only step, for a `:decode` window), while
        # `self._tp` is set (python/tnd/model_runner_torch_profile.py). The profiler
        # starts before the chooser's start event and stops after its end event, so
        # neither the start nor the report (a device sync and a print) lands inside
        # the step time the chooser fits.
        # getattr: a runner built without __init__ (the MTP CPU tests' `__new__`
        # runners) has no profiler, as an unset TND_TORCH_PROFILE.
        tp = getattr(self, "_tp", None)
        in_window = tp is not None and tp.begin_step(
            batch, _tp_kind(int(batch.get("num_decodes", 0) or 0), route))
        ev0 = None
        if timed and ch is not None:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        # TND_STEP_TRACE: a served step is open, so the model's MTP line is written
        # (`StepProfile.served_step`); a step built by hand at load never comes here.
        # The flag is set and cleared, not saved and restored: both callers hold
        # `_forward_lock`, so this call cannot nest.
        _tr = bool(STEP_PROFILE.trace_path)
        if _tr:
            STEP_PROFILE.served_step = True
        try:
            if route == "split":
                out = self._forward_overlap(batch, sampling_params, output_token_ids,
                                            materialize=materialize)
            else:
                out = self._forward_impl(batch, sampling_params, output_token_ids,
                                         materialize=materialize)
        except BaseException:
            if in_window:
                tp.abort()
                self._tp = None
            raise
        finally:
            if _tr:
                STEP_PROFILE.served_step = False
        if ev0 is not None:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            nd, ndt = _split_point(batch)       # the prompt size `_mixed_route` priced
            ch.record(ev0, ev1, route, int(batch.get("num_tokens", 0) or 0) - ndt, nd,
                      int(batch.get("max_seq_len", 0) or 0))
        if in_window and tp.end_step():
            self._tp = None
        return out

    def _validate_batch_indices(self, batch: dict) -> None:
        """Host-side bounds check on every index the forward will gather with.

        The logic lives in `tnd.batch_validation` (torch-free, numpy only, so
        it is testable without a GPU); this method just supplies the three
        bounds the runner knows. See that module for why a device-side gather
        assert is worth a few microseconds of numpy to prevent.
        """
        validate_batch_indices(
            batch,
            vocab_size=self._engine_vocab_size
            or getattr(self.config, "vocab_size", 0)
            or 0,
            max_position=getattr(self.config, "max_position_embeddings", 0) or 0,
            num_gpu_blocks=getattr(self, "num_gpu_blocks", 0) or 0,
            trash_block=getattr(getattr(self, "model", None), "_trash_block", None),
        )

    @torch.inference_mode()
    def forward(
        self,
        batch: dict,
        sampling_params: SamplingParams,
        output_token_ids: list[list[int]] | None = None,
    ) -> dict:
        """Run model forward pass on a batch from the C++ engine.

        Thread-safe via `_forward_lock` (see __init__ for rationale).
        Concurrent callers serialize; production servers should drive a
        single inference thread instead. See _forward_impl for the actual
        forward logic and batch contract.
        """
        # THE CALLING THREAD'S CURRENT DEVICE IS NOT THE RANK'S DEVICE.
        #
        # `torch.cuda.set_device` is THREAD-LOCAL. serve.py calls it once on the
        # MAIN thread, so the weights load on `cuda:<tp_rank>` -- but the C++
        # ServeLoop runs the forward bridge on its own DRIVER thread
        # (csrc/server/py_module.cpp: "Start the driver thread, then block in
        # the HTTP accept loop. GIL released so the driver thread's forward
        # bridge can re-acquire it"), where the current device is still the
        # process default, cuda:0.
        #
        # Two consequences, and the flag only fixes one. An explicit
        # `--device cuda:N` makes every `.to(device=self.device)` land right,
        # but a kernel that launches on the CURRENT device -- Triton,
        # FlashInfer, any `torch.empty` inside the model with no device= --
        # still targets cuda:0 while holding cuda:N data. Pinning the thread is
        # what covers that half.
        #
        # Measured on 8xH200 at TP=8: rank 7 died in `_vocab_parallel_embed`
        # with "index is on cuda:0, different from other tensors on cuda:7".
        # Rank 0 was unaffected (0 == 0), which is why every TP=1 run and the
        # torchrun-driven TP=2 parity rig -- which never crosses the driver
        # thread -- stayed green.
        _pin_thread_device(self.device)
        if _SYNC_DEBUG and not getattr(self, "_sync_dbg_on", False) and getattr(self, "_steps_seen", 0) > 50:
            # TND_SYNC_DEBUG=1 (diagnostic): torch warns once per call site that
            # waits for the device, so the server log names every host sync of
            # a serving step. Armed after 50 steps (warmups and captures done).
            import warnings
            warnings.simplefilter("default")
            torch.cuda.set_sync_debug_mode(1)
            self._sync_dbg_on = True
        self._steps_seen = getattr(self, "_steps_seen", 0) + 1
        with self._forward_lock:
            # A model that saves state for an out-of-memory retry drops the previous
            # step's copies before this step can fail (Qwen3.5/3.6-MoE).
            _begin = getattr(self.model, "begin_served_step", None)
            if _begin is not None:
                _begin()
            # TND_STEP_PROFILE: wall the whole bridge step — validation,
            # dispatch, model forward, sampler and the `.cpu()` materialization
            # — as the C++ ServeLoop experiences it. Lock WAIT is deliberately
            # excluded: contention is a caller property, not a per-row cost of
            # this step. See python/tnd/step_profile.py for what the printed
            # slope/intercept mean (the v71 ~46 ms/seq attribution).
            _prof = STEP_PROFILE.enabled
            _t0 = time.perf_counter() if _prof else 0.0
            batch = self._spec_view(batch)
            self._validate_batch_indices(batch)
            self._take_plan(batch)
            self._bind_window_planes(batch)
            self._bind_request_slots(batch)
            self._bind_window_ring(batch, derive=getattr(self, "_derive_window_ring", False))
            if self._kv_grower is not None:
                self._kv_grower.tick()
            # Host tier (plan-2026-11-16 B3): spill the blocks this step hands to
            # new owners, then restore host hits, before any KV write or read of
            # the step and outside every captured graph. GPU events only. The
            # state checkpoint copies follow it (`_step_copies`).
            _missed = self._step_copies(batch)
            self._release_for_prompt_step(batch)
            # L1-C dispatch: MIXED batches with overlap_mode enabled take the
            # dual-stream split path (`_forward_routed`: `_verify_rows_allow_split`,
            # then `_mixed_route`).
            out = self._forward_routed(batch, sampling_params, output_token_ids)
            if _missed:
                out = self._drop_missed_rows(out, _missed)
            self._note_prompt_cache(batch)      # `_release_for_prompt_step`
            chk = getattr(self.model, "check_deferred", None)
            if chk is not None:
                chk()                           # the step is materialized: its counts landed
            if self.kv_host_tier is not None:
                self.kv_host_tier.after_launch()    # between two steps of the sync path
            if self._step_plan is not None:
                self._step_plan.drop_marks()    # parts the plan timed that did not run
            if _prof:
                _ms = (time.perf_counter() - _t0) * 1e3
                _rows = int(batch.get("num_reqs", 0) or 0)
                if STEP_PROFILE.trace_path:
                    # one row for the sync step: no launch/collect split, so the
                    # whole wall stands for both (`collect_ms` 0)
                    _pl = plan_from_batch(batch)
                    _tep = batch.get("ep_lockstep")
                    STEP_PROFILE.trace_step(
                        _t0,
                        step_kind(_tep is not None and bool(int(_tep[3])),
                                  owns_prompt_row(batch)),
                        int(batch.get("num_decodes", 0) or 0),
                        prompt_shape(batch, _pl.pad_rows if _pl is not None else ()),
                        _ms, 0.0, _ms)
                if _rows:
                    STEP_PROFILE.record("bridge_step", _rows, _ms)
                    # Pure-decode steps are the clean regression population:
                    # every row costs one token, so slope = ms per sequence.
                    if rows_past_one_token_decode(batch) == 0:
                        STEP_PROFILE.record("bridge_decode", _rows, _ms)
                    # EP convoy: a step on which ANY rank prefills. Every rank's
                    # decode rows wait behind it, so n here against this rank's
                    # own prefill forwards is the cost of unaligned prefills.
                    _ep = batch.get("ep_lockstep")
                    if _ep is not None and int(_ep[3]):
                        STEP_PROFILE.record("bridge_group_prefill", _rows, _ms)
            return out

    # -----------------------------------------------------------------
    # L1-C dual-stream overlap — MIXED-batch split (see __init__ for the
    # design rationale and safety gates).
    # -----------------------------------------------------------------

    def _sample_pf_graph_logits(self, logits, prefill_sub: dict, sampling_params):
        """Draw the prompt row's token from the logits its graph replay left behind.

        The captured forward is the same one a greedy row replays. Only the draw
        differs: it runs here, outside the graph, on the same `Sampler` call the
        eager path makes, so a sampling request gets the same distribution with or
        without the graph. Returns ``(token int32[1], finished bool[1])``.
        """
        rows_cpu = row_sampling_inputs(prefill_sub)
        if rows_cpu is not None:
            rows_t = RowSampling.from_host(rows_cpu, logits.size(0), logits.device)
            tok, fin = self.sampler.sample_rows(logits, rows_t, None)
        else:
            tok, fin = self.sampler.sample(logits, sampling_params, None)
        if self.eos_token_ids and not getattr(sampling_params, "ignore_eos", False):
            for eid in self.eos_token_ids:
                fin |= tok == eid
        return tok.to(torch.int32), fin

    def _batch_slice_decode_only(self, batch: dict) -> dict:
        """Slice the batch dict to decode rows only [0:num_decodes).

        The BatchAssembler orders rows decode-first then prefill. A 1-token decode
        row contributes one query token; a verify row (a decode row since phase R
        of plan-2026-11-10) contributes ``1 + spec_k``. So the decode sub-batch is
        the [0:num_decodes) prefix in every per-row array and the [0:ndt) prefix of
        the flat query buffers, ``ndt`` from `_split_point`. Without verify rows ndt ==
        nd, and the sub-batch is exactly what it was before verify rows could split.
        """
        nd, ndt = _split_point(batch)
        sub = {
            "token_ids": batch["token_ids"][:ndt],
            "positions": batch["positions"][:ndt],
            "slot_mapping": batch["slot_mapping"][:ndt],
            "block_table": batch["block_table"][:nd],
            "seq_lens": batch["seq_lens"][:nd],
            "query_start_loc": _decode_qsl(batch, nd, ndt),
            "req_ids": batch["req_ids"][:nd],
            "req_indices": batch["req_indices"][:nd],
            "req_slots": (None if batch.get("req_slots") is None
                          else batch["req_slots"][:nd]),
            # FlashInfer decode graph dispatch reads this — keep the parent's
            # value (an upper bound for the decode sub-batch, which is safe).
            "max_seq_len": int(batch.get("max_seq_len", 0)),
            "num_reqs": nd,
            "num_tokens": ndt,
            "num_decodes": nd,
            "num_prefills": 0,
            "sample_indices": _decode_sample_indices(batch, nd, ndt),
        }
        if batch.get("logit_bitmasks") is not None:
            sub["logit_bitmasks"] = batch["logit_bitmasks"][:nd]
            if "grammar_rows" in batch:  # the whole step's count: an upper bound per part
                sub["grammar_rows"] = batch["grammar_rows"]
        _copy_per_row_keys(batch, sub, 0, nd)
        _copy_spec_keys(batch, sub, (0, nd), ndt)
        # An async verify step's two step keys (`_with_carry_key`) go to the half that
        # holds the verify rows: it writes the shift carry and queues its select-fault
        # copy into the step's slot buffer, which `forward_collect(slot)` reads.
        for key in (SPEC_WRITE_CARRY, SPEC_ASYNC_SLOT):
            if key in batch:
                sub[key] = batch[key]
        return sub

    def _batch_slice_prefill_only(self, batch: dict) -> dict:
        """Slice the batch dict to prefill rows only [num_decodes:num_reqs).

        Per-row arrays start at index nd; flat query buffers start at ndt (the
        decode rows occupied [0:ndt) of the flat token layout, `_split_point`).
        The new query_start_loc and sample_indices are rebased to 0 (sub-batch
        local indexing).
        """
        nd, ndt = _split_point(batch)
        nr = int(batch["num_reqs"])
        nt = int(batch["num_tokens"])
        npref = nr - nd
        qsl = batch["query_start_loc"]
        sub = {
            "token_ids": batch["token_ids"][ndt:nt],
            "positions": batch["positions"][ndt:nt],
            "slot_mapping": batch["slot_mapping"][ndt:nt],
            "block_table": batch["block_table"][nd:nr],
            "seq_lens": batch["seq_lens"][nd:nr],
            "query_start_loc": (np.asarray(qsl)[nd:] - ndt).astype(np.int32),
            "req_ids": batch["req_ids"][nd:nr],
            "req_indices": batch["req_indices"][nd:nr],
            "req_slots": (None if batch.get("req_slots") is None
                          else batch["req_slots"][nd:nr]),
            "num_reqs": npref,
            "num_tokens": nt - ndt,
            "num_decodes": 0,
            "max_seq_len": int(batch.get("max_seq_len", 0)),
            "num_prefills": npref,
        }
        if batch.get("sample_indices") is not None:
            sub["sample_indices"] = (
                np.asarray(batch["sample_indices"])[nd:nr] - ndt
            ).astype(np.int32)
        if batch.get("logit_bitmasks") is not None:
            sub["logit_bitmasks"] = batch["logit_bitmasks"][nd:nr]
            if "grammar_rows" in batch:
                sub["grammar_rows"] = batch["grammar_rows"]
        # The convoy's agreement rides along: convoy pad rows sit at the end of
        # the prefill rows, and `plan_from_batch(sub)` finds them in this
        # sub-batch's own `req_indices`, so the model still leaves them out.
        if "ep_lockstep" in batch:
            sub["ep_lockstep"] = batch["ep_lockstep"]
        _copy_per_row_keys(batch, sub, nd, nr)
        _copy_spec_keys(batch, sub, (nd, nr), 0)
        return sub

    def _forward_overlap(
        self,
        batch: dict,
        sampling_params: SamplingParams,
        output_token_ids: list[list[int]] | None = None,
        materialize: bool = True,
    ) -> dict:
        """L1-C dual-stream MIXED-batch split with **deferred materialization**.

        The whole point of L1-C is to overlap prefill compute on a side CUDA
        stream with the decode-graph replay on the main stream. Doing a host
        sync inside ``_forward_impl`` (the ``.cpu().numpy()`` at the end of
        every return path) would force Python to wait for the side stream's
        kernels to flush BEFORE we get a chance to enqueue the main stream's
        graph replay — turning the dual-stream design into a sequential one.

        Solution (Option A): call ``_forward_impl(..., materialize=False)`` so
        both forwards return GPU tensors and Python keeps moving. Enqueue
        prefill kernels on the side stream, then enqueue decode-graph replay
        on the main stream — both run concurrently on the GPU. After both
        streams' work is recorded, sync, ``torch.cat`` the outputs on the
        main stream (the cat kernel waits for the side stream via
        ``wait_stream``), then do ONE ``.cpu().numpy()`` materialization.

        A step with verify rows reaches here only when its verify reads nothing
        back mid-forward (a model that makes the accept decision on the device,
        `_splits_verify_step`); the join then returns the accept decision
        (`_join_verify`). On the async loop the decode half also writes the shift
        carry (`_batch_slice_decode_only` carries the step keys). MLA, no-graph,
        and non-fp32 storage modes are gated out by ``self._overlap_mode`` in
        ``__init__``.
        """
        nd = int(batch["num_decodes"])
        # WHERE EACH HALF RUNS. Default (`overlap_prefill_on_main`): the prefill
        # half on the main stream, where every prompt-only and merged step
        # allocates the same transient, and the decode half on a decode stream.
        # The allocator caches blocks per stream, so a prefill half on a side
        # stream made the GPU hold the transient twice (`overlap_prefill_on_main`). Off: the
        # old placement, prefill on `_prefill_stream`.
        pf_main = getattr(self, "_overlap_pf_main", None)
        if pf_main is None:
            pf_main = self._overlap_pf_main = overlap_prefill_on_main()
        if self._prefill_stream is None and not pf_main:
            self._prefill_stream = torch.cuda.Stream(device=self.device)
        # Decode stream: HIGH priority (priority=-1; torch clamps to the
        # device's stream-priority range) when the flag is on; created at the
        # default priority when the prefill half takes the main stream. Flag
        # off and prefill on the side stream leaves ``_decode_stream is None``
        # and the decode half on the main stream, as before.
        if (self._overlap_decode_priority or pf_main) and self._decode_stream is None:
            self._decode_stream = torch.cuda.Stream(
                device=self.device, priority=-1 if self._overlap_decode_priority else 0
            )

        decode_sub = self._batch_slice_decode_only(batch)
        prefill_sub = self._batch_slice_prefill_only(batch)

        if output_token_ids is not None:
            decode_oti = output_token_ids[:nd]
            prefill_oti = output_token_ids[nd:]
        else:
            decode_oti = None
            prefill_oti = None

        main_stream = torch.cuda.current_stream(device=self.device)

        # Side stream waits for ALL preceding main-stream work (previous step's
        # KV writes, sampling, etc.) before it starts. Without this, prefill
        # may read stale KV that the main stream hasn't flushed.
        if not pf_main:
            self._prefill_stream.wait_stream(main_stream)

        # Same ordering for the decode stream (when active): the decode
        # populate/replay below must run AFTER all prior main-stream work (the
        # previous step's KV writes and sampling) — moving decode off the main
        # stream removes the implicit in-order guarantee, so make it explicit.
        if self._decode_stream is not None:
            self._decode_stream.wait_stream(main_stream)

        # Enqueue prefill kernels on the side stream. materialize=False means
        # this returns GPU tensors without doing a `.cpu()` host sync — Python
        # immediately continues to enqueue the decode-graph replay below.
        # Choose prefill execution path: PrefillCUDAGraphRunner (Phase A —
        # single cudaGraphLaunch, ~10 µs CPU enqueue → genuine overlap with
        # the decode graph) when the conditions allow, otherwise eager
        # _forward_impl (~3-5 ms CPU enqueue — no GPU overlap, the MVP fallback).
        pf_runner = self._prefill_graph_runner
        pf_n = int(prefill_sub["num_reqs"])
        # The prompt graph takes up to `max_rows` prompt rows of up to its top bucket's tokens in
        # all, and each row may start past position 0: a later chunk of a long prompt, or a
        # prompt after a prefix-cache hit (plan W2.5). Each row's context length is a
        # replay input, so neither shape needs an eager step any more.
        pf_query_tokens = int(prefill_sub["num_tokens"])
        # The prefill rows' own sampling settings decide how their tokens are drawn. Greedy
        # rows take the argmax inside the captured graph. Sampling rows (top_k/top_p/temperature)
        # replay the same forward and draw their tokens outside the graph, from the logits the
        # graph leaves in a static buffer.
        pf_rows = row_sampling_inputs(prefill_sub) if pf_n >= 1 else None
        if pf_rows is not None:
            pf_greedy, pf_cohort = mixed_graph_cohort(pf_rows, pf_n)
        else:
            pf_greedy, pf_cohort = decode_graph_cohort(sampling_params, prefill_oti)
        pf_sampled = False
        # Why the prompt half has no graph, or None when it has one. The mixed
        # GRAPH_HITS record below prints it as `prefill:<why>`.
        pf_why = None
        if pf_runner is None:
            pf_why = "no_runner"
        elif (pf_why := pf_runner.refusal(pf_n, pf_query_tokens)) is not None:
            pass
        elif bool((np.asarray(prefill_sub["seq_lens"])[:pf_n] <= 0).any()):
            pf_why = "empty_row"
        elif _grammar_active(prefill_sub, sampling_params):
            # The argmax graph takes no bitmask, and a sampled row draws outside it
            # without one: a grammar row masks before it draws, so it runs eager.
            pf_why = "grammar"
        elif not pf_greedy:
            if pf_rows is not None and prefill_oti is not None:
                pf_cohort = None    # `Sampler.sample_rows` refuses a penalty history
            if pf_cohort is None:
                # a penalty history, or a negative temperature, has no captured cohort
                pf_why = "sampling_cohort"
            elif getattr(sampling_params, "logprobs", None) is not None or \
                    getattr(sampling_params, "prompt_logprobs", None):
                pf_why = "logprobs"
            elif seed_inputs(prefill_sub, sampling_params)[1]:
                pf_why = "seeded"
            else:
                pf_sampled = True
        elif pf_rows is not None and prefill_oti is not None \
                and sampling_params.penalties_active:
            pf_why = "sampling_cohort"      # a greedy row with a penalty history stays eager
        use_pf_graph = pf_why is None
        # Whether the prompt graph really ran: `run` can still refuse (below).
        pf_hit = [use_pf_graph]

        # STREAM CHOICE. The side stream exists so a ~25 ms EAGER prefill
        # enqueue overlaps the decode graph replay. A captured prefill graph
        # costs ~1 ms of host time, so it has nothing to hide — and replaying
        # two captured graphs concurrently on two streams STALLS the engine
        # (measured 2026-08-11: 156 mixed steps in 25 minutes, no error, client
        # timeout). Graph replay therefore goes on the main stream, serialised;
        # the eager fallback keeps the side stream, where overlap is real.
        # "On the main stream" serialises the two replays only while the decode
        # half is on the main stream too. Since `overlap_prefill_on_main` (#1005,
        # 2026-11-22) the decode half replays on `_decode_stream`, so the main
        # stream alone no longer orders them: the prefill graph ran BESIDE the
        # decode graph, and the step's collect event (`forward_launch`) never
        # completed (RTX PRO 6000, dense 7B, greedy ~1,100-token
        # prompts, c64 hung at 67 of 128 requests, every run). So a prefill graph
        # replay on the main stream now joins `_decode_stream` explicitly
        # (`_serialise_pf_graph` below): after the decode half when decode is
        # enqueued first, before it otherwise. An EAGER prefill half takes no
        # such wait and still overlaps the decode half.
        # TND_PREFILL_GRAPH_SIDE_STREAM=1 restores concurrent replay for A/B.
        _pf_graph_side = os.environ.get("TND_PREFILL_GRAPH_SIDE_STREAM", "0") == "1"

        def _enqueue_prefill():
            # tells a model that weighs its own prefill graphs that a decode
            # replay runs beside this half (V4 `_forward_paged`)
            _m = getattr(self, "model", None)
            if _m is not None:
                _m._concurrent_decode = True
                # The stream the decode half is on. A model that replays its OWN
                # captured graphs on this half (V4: prefill, chunk, P-bound select
                # graphs) waits for it first, so two captured graphs never run at
                # once -- the rule the STREAM CHOICE note above sets for
                # `pf_runner` and `v4_fi_sparse_decode._buffers` relies on.
                # ponytail: only orders decode-first steps; under
                # TND_OVERLAP_DECODE_FIRST=0 the decode replay is not enqueued yet.
                _m._decode_join = (self._decode_stream or main_stream) \
                    if self._overlap_decode_first else None
            try:
                return _enqueue_prefill_inner()
            finally:
                if _m is not None:
                    _m._concurrent_decode = False
                    _m._decode_join = None

        def _enqueue_prefill_inner():
            stream = (
                self._prefill_stream
                if (not pf_main and (not use_pf_graph or _pf_graph_side))
                else main_stream
            )
            # The two graphs run one after the other (STREAM CHOICE above): a
            # prefill graph replay on the main stream while the decode half is
            # on its own stream. `dec_graph` is filled once the decode half is
            # enqueued, so it tells which half reaches the GPU first.
            _serialise_pf_graph = (use_pf_graph and stream is main_stream
                                   and self._decode_stream is not None)
            _decode_before = bool(dec_graph)
            if _serialise_pf_graph and _decode_before:
                # decode first: the prefill graph starts after the decode half
                main_stream.wait_stream(self._decode_stream)
            try:
                return _run_prefill_half(stream)
            finally:
                if _serialise_pf_graph and not _decode_before:
                    # prefill first: the decode half starts after the prefill graph
                    self._decode_stream.wait_stream(main_stream)

        pf_why_run = [None]

        def _run_prefill_half(stream):
            with torch.cuda.stream(stream):
                if use_pf_graph:
                    pg_out = pf_runner.run(
                        token_ids_cpu=np.asarray(prefill_sub["token_ids"]),
                        positions_cpu=np.asarray(prefill_sub["positions"]),
                        slot_mapping_cpu=np.asarray(prefill_sub["slot_mapping"]),
                        block_table_cpu=np.asarray(prefill_sub["block_table"]),
                        seq_lens_cpu=np.asarray(prefill_sub["seq_lens"]),
                        query_start_loc_cpu=np.asarray(prefill_sub["query_start_loc"]),
                        ignore_eos=bool(getattr(sampling_params, "ignore_eos", False)),
                        **({"return_logits": True} if pf_sampled else {}),
                    )
                    if pg_out is None:
                        # The rows do not fit a captured graph (`PrefillCUDAGraphRunner.run`).
                        pf_hit[0] = False
                        pf_why_run[0] = "run_refused"
                        return self._forward_impl(
                            prefill_sub, sampling_params, prefill_oti,
                            materialize=False,
                        )
                    if pf_sampled:
                        next_tok_gpu, finished_gpu = self._sample_pf_graph_logits(
                            pg_out[2], prefill_sub, sampling_params)
                    else:
                        next_tok_gpu, finished_gpu = pg_out
                    return {
                        "req_ids": np.asarray(prefill_sub["req_ids"]).astype(np.uint64),
                        "req_indices": np.asarray(prefill_sub["req_indices"]).astype(np.int32),
                        "tokens": next_tok_gpu,
                        "finished": finished_gpu,
                    }
                # Eager side-stream fallback (the MVP path).
                return self._forward_impl(
                    prefill_sub, sampling_params, prefill_oti, materialize=False,
                )

        dec_graph: list = []
        dec_why: list = []

        def _enqueue_decode():
            # Graph replay when the gates allow, else eager. Cheap to enqueue:
            # measured 3.10-3.20 ms against prefill's 18.45-18.55 ms. When the
            # priority flag is on, the whole populate -> cast -> replay chain
            # runs inside the HIGH-priority decode stream (one stream context
            # keeps that chain in-order); flag off runs it on the main stream.
            # `_concurrent_prefill` tells a model that times its decode replays
            # that a prefill half shares the GPU with this one (V4 `_decode_rows`).
            _m = getattr(self, "model", None)
            if _m is not None:
                _m._concurrent_prefill = True
            if self._step_plan is not None and self._decode_stream is not None:
                self._step_plan.stream = self._decode_stream.cuda_stream
            try:
                if self._decode_stream is not None:
                    with torch.cuda.stream(self._decode_stream):
                        out = self._forward_impl(
                            decode_sub, sampling_params, decode_oti,
                            materialize=False,
                        )
                else:
                    out = self._forward_impl(
                        decode_sub, sampling_params, decode_oti, materialize=False,
                    )
            finally:
                if _m is not None:
                    _m._concurrent_prefill = False
            # read now: the prefill half's `_forward_impl` rewrites the flag
            dec_graph.append(getattr(self, "_decode_replayed", False) or (
                getattr(_m, "records_graph_hits", False)
                and bool(getattr(_m, "_last_decode_graph", False))))
            dec_why.append(getattr(self, "_decode_graph_why", None))
            return out

        # TND_TORCH_PROFILE: while its window records, each half runs inside a labelled
        # profiler range, so the block prints a kernel table for the prompt half and one
        # for the decode graph. Outside the window `labelled` returns the function itself.
        tp = getattr(self, "_tp", None)
        if tp is not None:
            _enqueue_prefill = tp.labelled(PROMPT_LABEL, _enqueue_prefill)
            _enqueue_decode = tp.labelled(DECODE_LABEL, _enqueue_decode)

        # ENQUEUE ORDER -- the host is SERIAL, and that is the whole point.
        # Whichever side is enqueued first reaches the GPU first; the other
        # waits out the first one's host time before it is even submitted.
        #
        # Measured on H100 2026-08-04 with prefill enqueued first:
        #
        #     pf_enqueue 18.45 ms | dec_enqueue 3.20 ms | sync 187.12 ms
        #
        # so decode did not reach the GPU until t = 18.45 ms of every MIXED
        # step, and stream concurrency measured 5.5%. The comment that used to
        # sit here read "this decode enqueue happens while the side stream is
        # still computing" -- true, but it does not follow that decode is
        # SUBMITTED early: Python cannot start enqueuing decode until it has
        # finished enqueuing prefill.
        #
        # Decode first puts the latency-critical half on the GPU at t ~= 0,
        # where it executes DURING prefill's ~18 ms enqueue window.
        #
        # Safety is unchanged by the order:
        #   * `_prefill_stream.wait_stream(main_stream)` above was recorded
        #     BEFORE either enqueue, so the prefill stream never waits on this
        #     step's decode in either order;
        #   * the two halves write disjoint KV slots (disjoint slot_mapping),
        #     which is the same assumption the pre-existing concurrency relies
        #     on;
        #   * `main_stream.wait_stream(...)` below still fences both before the
        #     cat, so the single materialization point is unchanged.
        #
        # A/B with TND_OVERLAP_DECODE_FIRST=0.
        _t0 = time.perf_counter_ns() if self._ovl_prof else 0
        if self._overlap_decode_first:
            decode_out = _enqueue_decode()
            _t_dec = time.perf_counter_ns() if self._ovl_prof else 0
            prefill_out = _enqueue_prefill()
            _t_pf = time.perf_counter_ns() if self._ovl_prof else 0
            # Keep the profile fields meaning what their names say regardless
            # of order: pf_enq is always prefill's host time, dec_enq decode's.
            _dec_ns, _pf_ns = _t_dec - _t0, _t_pf - _t_dec
        else:
            prefill_out = _enqueue_prefill()
            _t_pf = time.perf_counter_ns() if self._ovl_prof else 0
            decode_out = _enqueue_decode()
            _t_dec = time.perf_counter_ns() if self._ovl_prof else 0
            _pf_ns, _dec_ns = _t_pf - _t0, _t_dec - _t_pf
        _t1 = _t0 + _pf_ns          # preserves _t1-_t0 == prefill host time
        _t2 = _t1 + _dec_ns         # preserves _t2-_t1 == decode host time
        # GRAPH_HITS (tnd.graph_fit): a MIXED step is a graph hit when its decode
        # half replayed a graph (this runner's, or the model's own) and every row
        # of its prefill half did (this runner's prefill graph, or the model's own
        # recordings, `_last_prefill_graph`). Both halves have run on the host.
        _m = getattr(self, "model", None)
        _dec_hit = bool(dec_graph and dec_graph[0])
        _pf_hit = pf_hit[0] or (getattr(_m, "records_graph_hits", False)
                                 and bool(getattr(_m, "_last_prefill_graph", False)))
        # An eager mixed step names the half that missed and why: `prefill:<why>`,
        # `decode:<why>`, or both joined by `+`.
        _why = None
        if not (_dec_hit and _pf_hit):
            _parts = []
            if not _pf_hit:
                _parts.append("prefill:" + (pf_why_run[0] or pf_why or "model_eager"))
            if not _dec_hit:
                _parts.append("decode:" + ((dec_why[0] if dec_why else None) or "unknown"))
            _why = "+".join(_parts)
        GRAPH_HITS.record(
            "mixed", _dec_hit and bool(_pf_hit),
            int(batch.get("num_tokens", 0) or 0), _why)

        _t2 = time.perf_counter_ns() if self._ovl_prof else 0
        # Main stream's subsequent ops (the cat below) wait for the side
        # stream's prefill output before reading from it. Pure cross-stream
        # event; no host sync.
        if not pf_main:
            main_stream.wait_stream(self._prefill_stream)
        # And on the decode stream (when active): this orders the cat below
        # after the decode replay, AND — because it makes ALL later main-stream
        # work depend on the replay — orders every subsequent step after this
        # step's writes to the static graph buffers (WAR safety for the next
        # step's populate).
        if self._decode_stream is not None:
            main_stream.wait_stream(self._decode_stream)

        # GPU-side cat on the main stream — produces fresh tensors (copies),
        # so the static graph buffers the decode path returned are safe to
        # reuse on the next step's graph replay.
        tokens_gpu = torch.cat(
            [decode_out["tokens"], prefill_out["tokens"]], dim=0,
        )
        finished_gpu = torch.cat(
            [decode_out["finished"], prefill_out["finished"]], dim=0,
        )

        joined = self._join_unmaterialised(decode_out, prefill_out,
                                           (tokens_gpu, finished_gpu), materialize)
        if joined is not None:
            return joined

        # SINGLE materialization point. Python blocks here until both streams'
        # work + the cat kernel complete. This is the only host sync in the
        # whole overlap path.
        if self._ovl_prof:
            tokens_np = tokens_gpu.cpu().numpy().astype(np.int32)
            _t3 = time.perf_counter_ns()
            st = self._ovl_stats
            st["n"] += 1
            st["pf_enq"] += (_t1 - _t0) / 1e6
            st["dec_enq"] += (_t2 - _t1) / 1e6
            st["sync"] += (_t3 - _t2) / 1e6
            if use_pf_graph:
                st["pf_graph_hits"] += 1
                st["pf_enq_graph"] += (_t1 - _t0) / 1e6
            else:
                st["pf_enq_eager"] += (_t1 - _t0) / 1e6
            if st["n"] % 50 == 0:
                n = st["n"]
                n_g = st["pf_graph_hits"]
                n_e = n - n_g
                line = (
                    f"[TND_OVERLAP_PROFILE] mixed_steps={n} "
                    f"pf_enqueue={st['pf_enq']/n:.2f}ms "
                    f"dec_enqueue={st['dec_enq']/n:.2f}ms "
                    f"sync_materialize={st['sync']/n:.2f}ms "
                    f"pf_graph_hits={n_g}"
                )
                if n_g:
                    line += f" pf_enq_graph={st['pf_enq_graph']/n_g:.2f}ms"
                if n_e:
                    line += f" pf_enq_eager={st['pf_enq_eager']/n_e:.2f}ms"
                print(line, file=sys.stderr, flush=True)
            return {
                "req_ids": np.concatenate(
                    [decode_out["req_ids"], prefill_out["req_ids"]]
                ).astype(np.uint64),
                "req_indices": np.concatenate(
                    [decode_out["req_indices"], prefill_out["req_indices"]]
                ).astype(np.int32),
                "tokens": tokens_np,
                "finished": finished_gpu.cpu().numpy(),
            }
        return {
            "req_ids": np.concatenate(
                [decode_out["req_ids"], prefill_out["req_ids"]]
            ).astype(np.uint64),
            "req_indices": np.concatenate(
                [decode_out["req_indices"], prefill_out["req_indices"]]
            ).astype(np.int32),
            "tokens": tokens_gpu.cpu().numpy().astype(np.int32),
            "finished": finished_gpu.cpu().numpy(),
        }

    @classmethod
    def _join_unmaterialised(cls, decode_out: dict, prefill_out: dict, sampled,
                             materialize: bool):
        """The joined result when it is not the plain materialised one, else None:
        a split step with verify rows (`_join_verify`), or the async serve loop's
        deferred result (``materialize=False``: the caller copies the tokens out
        itself, with a non-blocking copy and an event, `forward_launch`)."""
        if decode_out.get("spec_accept") is not None:
            return cls._join_verify(decode_out, prefill_out, sampled, materialize)
        if materialize:
            return None
        return {
            "req_ids": np.concatenate(
                [decode_out["req_ids"], prefill_out["req_ids"]]).astype(np.uint64),
            "req_indices": np.concatenate(
                [decode_out["req_indices"], prefill_out["req_indices"]]).astype(np.int32),
            "tokens": sampled[0],
            "finished": sampled[1],
        }

    @staticmethod
    def _join_verify(decode_out: dict, prefill_out: dict, sampled, materialize: bool) -> dict:
        """The joined result of a split step with verify rows: what `_forward_impl`
        returns for the unsplit step, with the decode half's verify mask extended
        over the prompt rows (none of which verifies). ``sampled``: the
        concatenated ``(tokens, finished)`` on the device. Materialised: through
        `spec_accept_outputs`, ONE device-to-host copy. Deferred (the async loop's
        `forward_launch`): `_deferred_out`, the accept pair still on the device,
        which `forward_launch` stores and copies to pinned memory itself."""
        accept, mask = decode_out["spec_accept"]
        n_pf = len(prefill_out["req_ids"])
        mask_all = np.concatenate([np.asarray(mask, dtype=bool), np.zeros(n_pf, dtype=bool)])
        ids = (np.concatenate([decode_out["req_ids"], prefill_out["req_ids"]]),
               np.concatenate([decode_out["req_indices"], prefill_out["req_indices"]]))
        if not materialize:
            return _deferred_out(ids, sampled, accept, mask_all)
        return spec_accept_outputs(ids, sampled, mask_all, accept)

    def _spec_slot_kwarg(self, batch, num_reqs: int) -> dict:
        """`{"spec_slots": int32[num_reqs]}` when the model wants it, else `{}`.

        Only built for a model that advertises `spec_slots_available` -- every
        other model's forward signature does not take the argument, and a kwarg
        it does not accept is a TypeError at the first step.

        The copy goes through pinned memory with `non_blocking=True`
        (`_to_device`), so it does not wait for the stream:
        `torch.as_tensor(slots, device=cuda)` copied from pageable memory and
        waited, a host sync before every MTP verify replay (2026-11-20 Nsight
        capture). The pin itself costs host time (the caching host allocator's
        event query and record); whether the change saves host time on the sync
        loop is unmeasured.
        """
        slots = self._spec_slots_np(batch, num_reqs)
        if slots is None:
            return {}
        # Only a speculating DeepSeek-V4 gets here, so its module is loaded.
        from tnd.models.deepseek_v4_attention import _to_device
        return {"spec_slots": _to_device(torch.from_numpy(slots), torch.device(self.device))}

    def _hand_host_inputs(self, batch, num_reqs: int = 0, num_tokens: int = 0,
                          verify_mask=None) -> None:
        """Give a model that reads them (`takes_host_rows`, DeepSeek-V4) host
        copies of the step's row offsets and positions (`_host_rows`) and of the
        verify mask it gets on the device (`_host_verify_mask`, numpy, or None).
        Without them its forward reads them back from the device, and a
        device-to-host read waits for every kernel queued before it: under the
        async serve loop, the previous step. ``batch=None`` clears both, after
        the forward. A model without the flag gets nothing."""
        model = self.model
        if not getattr(model, "takes_host_rows", False):
            return
        if batch is None:
            model._host_rows = model._host_verify_mask = model._spec_carry = None
            model._select_faults_slot = None
            return
        model._host_rows = (np.asarray(batch["query_start_loc"][:num_reqs + 1]),
                            np.asarray(batch["positions"][:num_tokens]))
        model._host_verify_mask = verify_mask
        model._spec_carry = spec_carry_host(batch, num_reqs)
        model._select_faults_slot = batch.get(SPEC_ASYNC_SLOT)

    def mark_spec_rollback(self, batch, rows, drafts=None) -> None:
        """The batch rows ``rows`` committed fewer tokens than the model accepted
        on the device (an EOS cut, `serve.finish_verify_rows`): tell the model to
        restore their compressors from the shadow on their next row, and to use
        ``drafts`` (one token per row) as their next draft
        (`V4ForCausalLM.mark_spec_rollback`). One small host-to-device write, on
        cut rows only.

        A no-op for a model that makes no accept decision of its own. A model
        that does (`take_spec_accept`) and has no such hook, or has no request
        slots to name the rows by, is an error: its device state would
        disagree with what the host committed, silently."""
        mark = getattr(self.model, "mark_spec_rollback", None)
        if mark is None:
            if hasattr(self.model, "take_spec_accept"):
                raise RuntimeError(
                    f"{type(self.model).__name__} accepts drafts on the device and has "
                    "no mark_spec_rollback: an EOS cut would leave its state one "
                    "token ahead of the request")
            return
        n = int(batch.get("num_reqs", 0) or 0)
        slots = self._spec_slots_np(batch, n)
        if slots is None:
            raise RuntimeError(
                f"{type(self.model).__name__}: a verify row was cut and the model "
                "has no request slots to name it by (spec_slots_available / "
                "spec_active); its state would stay one token ahead of the request")
        mark(np.asarray(slots)[np.asarray(rows, dtype=np.int64)], drafts)

    def _spec_slots_np(self, batch, num_reqs: int):
        """`spec_slots_host` for this runner's model: host int32 ``[num_reqs]``,
        or None when the model keeps no per-request speculative state. Read
        only under MTP: without it every step would copy the slots to the
        device for nothing."""
        model = self.model
        if not (getattr(model, "spec_slots_available", False)
                and getattr(model, "spec_active", False)):
            return None
        return spec_slots_host(batch, num_reqs, int(model._spec_slot_space))

    def _window_plane_kwarg(self, batch, num_reqs: int) -> dict:
        """`{"window_plane_table": int32[num_reqs, max_blocks]}` when the engine
        runs window planes and the model stores its window in them, else `{}`.

        The table is the block table mapped through the C++ block manager's
        `plane_of` (-1 = no plane). DeepSeek-V4.1 reads and writes its window
        K/V through it.
        """
        if not getattr(self.model, "uses_window_planes", False):
            return {}
        if callable(getattr(self.model, "bind_window_planes", None)):
            return {}       # bound once for the whole step (`_bind_window_planes`)
        wpt = batch.get("window_plane_table")
        if wpt is None or not num_reqs:
            return {}
        return {"window_plane_table": torch.as_tensor(
            np.asarray(wpt[:num_reqs]).astype(np.int32), device=self.device)}

    def _bind_window_planes(self, batch: dict) -> None:
        """Bind the step's plane table once, before any forward or graph replay
        of the step, for a model whose captured graphs read its window through
        a map it owns (DeepSeek-V4-Flash, `bind_window_planes`).

        Once per step and on the current stream, so the overlap split's side
        stream (which waits for this stream first) and the decode graph read
        the same map. A step with no plane table binds an empty one: its
        writes go to the store's trash row.

        The bind keeps the block-table columns up to ``max_seq_len``. That is
        the larger of ``max(seq_lens)`` and the batch's ``max_seq_len``: on an
        async verify step (async loop under MTP) a row behind a verify frame can
        write one block past its seq_len, and the assembler puts that upper
        end in ``max_seq_len`` (review-2026-11-20-a3 M1). On every other step
        the two are equal; a batch without the key binds by ``seq_lens``.
        """
        bind = getattr(self.model, "bind_window_planes", None)
        if not callable(bind) or not getattr(self.model, "uses_window_planes", False):
            return
        n = int(batch.get("num_reqs", 0) or 0)
        wpt = batch.get("window_plane_table")
        if wpt is None or n == 0:
            bind(None, None)
            return
        t = int(batch.get("num_tokens", 0) or 0)
        reach = max(int(np.asarray(batch["seq_lens"][:n]).max()),
                    int(batch.get("max_seq_len", 0) or 0))
        bind(np.asarray(batch["block_table"][:n]), np.asarray(wpt[:n]),
             np.asarray(batch["slot_mapping"][:t]), max_seq_len=reach)

    def _bind_window_ring(self, batch: dict, *, derive: bool = False) -> None:
        """Hand the model this step's window-ring arrays once, before the forward, when
        its KV cache has a window ring (gpt-oss, `tnd.kv_cache.WindowRingKV`).

        The engine sends ``window_block_table`` / ``window_seq_lens`` /
        ``window_slot_mapping`` once `enable_window_ring` turned its ring on. A batch
        the engine did not assemble (the startup memory probe: ``derive=True``) has none;
        its rows then take rings ``row % rings`` and the model builds the arrays itself.
        A served batch without them means the engine runs no ring, and the window layers
        would read KV that was never written there: refused."""
        kv = self.kv_cache
        bind = getattr(self.model, "bind_window_ring", None)
        ring = getattr(kv, "window_ring", None)
        if ring is None or not callable(bind):
            return
        n = int(batch.get("num_reqs", 0) or 0)
        if n == 0:
            return
        wbt = batch.get("window_block_table")
        if wbt is None and not derive:
            raise RuntimeError(
                "the KV cache keeps a window ring, but this batch carries no "
                "window_block_table: the engine was not given set_window_ring "
                "(GenerationModelRunner.enable_window_ring)")
        bind(kv, query_start_loc=np.asarray(batch["query_start_loc"][:n + 1]),
             seq_lens=np.asarray(batch["seq_lens"][:n]),
             num_decodes=int(batch.get("num_decodes", 0) or 0),
             window_block_table=wbt, window_seq_lens=batch.get("window_seq_lens"),
             window_slot_mapping=batch.get("window_slot_mapping"),
             rings=None if wbt is not None else np.arange(n) % ring.max_seqs)

    def window_ring_layout(self):
        """The model's `tnd.kv_spec.WindowRingLayout` when its KV cache keeps a window
        ring, else None."""
        ring = getattr(self.kv_cache, "window_ring", None)
        return ring.layout if ring is not None else None

    def enable_window_ring(self, engine) -> int:
        """Turn the window ring on in ``engine`` (`_paged_core.EngineCore` or
        `_tnd_server.Server`: ``set_window_ring``) to match this runner's window pool.
        Call once, before any request. Prefix caching may be on: the engine backs each
        hit off by `WindowRingLayout.refill_blocks` and re-runs them to refill the ring.
        Returns R, the ring blocks per request, 0 without a ring.

        Refuses an engine whose R differs from the pool's (the pool would be indexed
        past its end) and an engine with no ``set_window_ring`` (an older build)."""
        ring = getattr(self.kv_cache, "window_ring", None)
        if ring is None:
            return 0
        setter = getattr(engine, "set_window_ring", None)
        if setter is None:
            raise RuntimeError(
                f"{type(engine).__name__} has no set_window_ring; this model's window layers "
                f"keep their KV in a ring pool the engine must index. Rebuild the C++ module.")
        # window_layers sizes the engine's hit back-off (the re-run that refills the
        # ring after a prefix hit); the engine refuses prefix caching without it.
        r = int(setter(ring.layout.window, ring.layout.step_tokens,
                       len(ring.layout.window_layers)))
        if r != ring.ring_blocks:
            raise RuntimeError(f"window ring: the engine gives {r} blocks per request, the "
                               f"window pool was built for {ring.ring_blocks}")
        logger.info("auto-config: window KV ring = on, %s", ring.layout.describe(ring.block_size))
        return r

    @staticmethod
    def _request_slots(batch: dict):
        """Each row's request slot: the scheduler's bounded ``req_slots`` (one
        per admitted request, below ``max_num_seqs``). A batch without it (a
        probe, a hand-built batch) falls back to ``req_indices``, which is
        bounded only while no request waits."""
        slots = batch.get("req_slots")
        return batch.get("req_indices") if slots is None else slots

    def _bind_request_slots(self, batch: dict) -> None:
        """Bind the step's rows to their request slots once, before any forward
        or graph replay of the step, for a model that keeps state per request
        and reaches it through a map it owns (DeepSeek-V4-Flash's HCA
        accumulators, `bind_request_slots`).

        Like `_bind_window_planes`: once per step and on the current stream,
        so the halves of the overlap split and a captured graph replay with
        the step's addresses, and no per-row slot travels through the forward.
        """
        bind = getattr(self.model, "bind_request_slots", None)
        if not callable(bind):
            return
        n = int(batch.get("num_reqs", 0) or 0)
        ri = self._request_slots(batch)
        if n == 0 or ri is None:
            return
        qsl = np.asarray(batch["query_start_loc"][:n + 1])
        # a row's first position is the count of tokens computed before it; its
        # length the positions up to seq_len (a padded MTP row's pad is not one)
        starts = np.asarray(batch["positions"])[qsl[:-1]]
        args = (np.asarray(batch["block_table"][:n]), np.asarray(ri[:n]),
                starts, np.asarray(batch["seq_lens"][:n]) - starts)
        # An async verify step moves its rows behind a verify frame on the
        # device (the shift carry): those rows' blocks are bound past the host
        # range, and their slots are not emptied at the host start.
        carry = spec_carry_host(batch, n)
        # The engine's slot owner table (`needs_slot_owner_table`): only for a model
        # that takes it, and only on a batch the engine built; warm-up and probe
        # batches carry none, and the model then builds the table itself.
        kw = {}
        owner = batch.get("slot_owner")
        if owner is not None and getattr(self.model, "takes_slot_owner", False):
            kw["owner"] = owner
        if carry is None or carry[1] is None:
            bind(*args, **kw)
        else:
            bind(*args, moved=carry[1].astype(bool), **kw)

    def _step_copies(self, batch: dict) -> frozenset:
        """A served step's copies that run before its forward, in this order: the KV host
        tier's (`KVHostTier.run_step`: spills, then restores), then the state checkpoints'
        (`_copy_state_checkpoints`). Returns the request ids whose restore missed.

        The order is a rule. The scheduler hands out a plane before it takes the step's
        host copy lists (`SchedulerCore::hand_restore_planes_`, then `take_host_copies`).
        When a save takes a plane from an older block, the tier's list spills the older
        block's state from that plane. That spill must read the plane before this step's
        save overwrites it, and it must read the plane's tag (`tokens`) before the save
        sets the new one. The other way round, the tier copies the NEW state under the OLD
        block's hash, and a later hit on the old block restores another prompt's state.
        A restore from the host fills a plane the same step's prefix hit then copies into
        its slot, so that copy must come after the tier's restore too. Both orders are
        stream order on the forward stream: nothing waits here."""
        if self.kv_host_tier is not None:
            self.kv_host_tier.run_step(batch)
        return self._copy_state_checkpoints(batch)

    def _copy_state_checkpoints(self, batch: dict) -> frozenset:
        """A served step's state checkpoint copies
        (`TndQwen3XMoeForCausalLM.copy_state_checkpoints_for_batch`): each row's slot into the
        plane the scheduler named for its save, then each named plane into a prefix hit's
        slot. After the rows are bound to their slots and before the forward, and after the
        KV host tier's copies of the step (`_step_copies`). Called at the
        two served-step entries (`forward`, `forward_launch`) and not in
        `_bind_request_slots`, which warm-up and probe batches also run: those carry no real
        request. A model without the hook, or with checkpoints off, costs one attribute read.

        Returns the request ids whose restore missed (empty on every hit). Those rows are
        rewound through `undo_failed_rows(requeue=2)` before the forward (C++ recomputes them
        from token 0) and `_drop_missed_rows` removes them from the step's output. The
        forward still runs their rows (the batch layout is fixed), on a state nobody reads."""
        fn = getattr(self.model, "copy_state_checkpoints_for_batch", None)
        if fn is None:
            return _NO_MISSED_ROWS
        misses: list = []
        fn(batch, misses)
        if not misses:
            return _NO_MISSED_ROWS
        self.model.undo_missed_restores(misses)
        logger.warning(
            "state_checkpoint_restore_miss: %d row(s) of this step rewound to recompute from "
            "token 0 (request ids %s)", len(misses), [m[0] for m in misses])
        return frozenset(m[0] for m in misses)

    @staticmethod
    def _drop_missed_rows(out: dict, missed: frozenset) -> dict:
        """Remove the rows of `missed` request ids from a step's output dict
        (`req_ids`, `req_indices`, `tokens`, `finished`, and the logprob arrays
        `logprob_token_ids`, `logprobs`, `logprob_ranks` when the step has them). The C++
        side reads tokens by request id, so a shorter output is valid. A step with an accept
        decision, per-position verify argmaxes, or the materialized verify outputs
        (`accepted_counts`, `spec_emitted`, `spec_verify`) refuses: its verify rows are
        positional and stay full length."""
        if not missed:
            return out
        verify_keys = ("spec_accept", "per_position_argmax", "accepted_counts",
                       "spec_emitted", "spec_verify")
        present = [k for k in verify_keys if out.get(k) is not None]
        if present:
            raise RuntimeError("state_checkpoint_restore_miss on a step with speculative "
                               f"verify outputs ({', '.join(present)}) is not supported")
        ids = np.asarray(out["req_ids"])
        keep = np.flatnonzero(~np.isin(ids, np.fromiter(missed, dtype=ids.dtype)))
        res = dict(out)
        for k in ("req_ids", "req_indices", "tokens", "finished",
                  "logprob_token_ids", "logprobs", "logprob_ranks"):
            v = res.get(k)
            if v is None:
                continue
            if torch.is_tensor(v):
                # `keep` is host-side. A CPU tensor indexes with it directly. A device
                # tensor gets a pinned index and a non-blocking copy, so the miss path
                # adds no blocking pageable transfer.
                if v.device.type == "cpu":
                    v = v[torch.from_numpy(keep)]
                else:
                    idx = torch.from_numpy(keep).pin_memory().to(v.device, non_blocking=True)
                    v = v[idx]
            else:
                v = np.asarray(v)[keep]
            res[k] = v
        return res

    def _forward_impl(
        self,
        batch: dict,
        sampling_params: SamplingParams,
        output_token_ids: list[list[int]] | None = None,
        materialize: bool = True,
    ) -> dict:
        """Run model forward pass on a batch from the C++ engine.

        Args:
            batch: Dict from PagedAttentionEngine.step() containing:
                - token_ids: [num_tokens] np.ndarray
                - block_table: [num_reqs, max_blocks_per_seq] np.ndarray
                - slot_mapping: [num_tokens] np.ndarray
                - seq_lens: [num_reqs] np.ndarray
                - query_start_loc: [num_reqs + 1] np.ndarray
                - req_ids: [num_reqs] np.ndarray
                - num_reqs, num_tokens, num_decodes, num_prefills: int
            sampling_params: Sampling configuration.
            output_token_ids: Per-request previously generated tokens for
                repetition penalty. List of length num_reqs.

        Returns:
            Dict with:
                - req_ids: [num_reqs] np.ndarray (uint64)
                - tokens: [num_reqs] np.ndarray (int32) - sampled next tokens
                - finished: [num_reqs] np.ndarray (bool)
                - logits: [num_reqs, vocab_size] torch.Tensor (optional)
        """
        # EP lockstep: a model that runs several forwards per step gets the
        # convoy's per-step agreement (None off the convoy, which also clears
        # the previous step's). See python/tnd/_ep_runner.py.
        ep_plan = plan_from_batch(batch)
        set_plan = getattr(self.model, "set_ep_lockstep", None)
        if set_plan is not None:
            set_plan(ep_plan)
        # One call per convoy step on every rank, so the stats' window swap lands
        # on the same step everywhere (`ExpertLoadStats.begin_step`).
        load_stats = getattr(self, "_ep_load_stats", None)
        if load_stats is not None and ep_plan is not None:
            load_stats.begin_step(ep_plan.has_prefill)
        if ep_plan is not None:
            # The exchanges this step owes the peers, for the exchange ledger
            # (`tnd._ep_ledger`): planned after the load counter's window
            # exchange above, which the ledger does not count, so an
            # out-of-memory before this line is never drained.
            self._plan_ep_exchanges(ep_plan, batch)
        num_reqs = batch["num_reqs"]
        num_tokens = batch["num_tokens"]
        num_decodes = batch["num_decodes"]
        num_prefills = batch["num_prefills"]

        if num_reqs == 0:
            return {
                "req_ids": np.array([], dtype=np.uint64),
                "tokens": np.array([], dtype=np.int32),
                "finished": np.array([], dtype=bool),
            }

        # #7 spec-decode S4 — verify forward returns per-position logits.
        # A verify row is a row with `spec_k > 0` (the scheduler's per-row draft
        # count); a batch without `spec_k` falls back to the caller's
        # ``is_spec_verify`` mask (`_spec_verify_mask`). For each verify row the
        # scheduler scheduled K+1 query positions (the last confirmed token + K
        # drafts), and we must return the target model's per-position argmax
        # ``t[0..K]`` for those K+1 positions so verify_greedy (S5) can accept
        # or reject drafts. With no verify row the mask is None and the forward
        # is the legacy path.
        spec_verify_mask = self._spec_verify_mask(batch, num_reqs)
        # The decode region's token rows and its rows with drafts. Read with the
        # defaults a batch without them implies (one token per decode row, no
        # drafts in the decode region). A model without `handles_spec_verify`
        # reaches here through `legacy_spec_view` (`forward`, `forward_launch`),
        # so for it num_spec_rows is 0 and num_decodes counts 1-token rows only.
        num_decode_tokens = int(batch.get("num_decode_tokens", num_decodes))
        num_spec_rows = int(batch.get("num_spec_rows", 0))

        # This runner is generation-only. EMBED requests must never reach
        # here — they go through ``EmbeddingModelRunner``. Crash early if
        # an upstream consumer routes them wrong, rather than silently
        # running them through the sampler.
        if int(batch.get("num_embed_reqs", 0)) > 0:
            raise RuntimeError(
                "GenerationModelRunner received an EMBED request. Route "
                "task='embed' requests through EmbeddingModelRunner / "
                "Embedder instead."
            )

        # Decode-only path: CUDA graph replay (fixed shapes, no kernel-launch overhead).
        # K4.3c: graph dispatch covers BOTH attention paths.
        #   - max_seq_len ≤ _FLASHINFER_MIN_SEQ_LEN → captured v1 graph
        #   - max_seq_len > _FLASHINFER_MIN_SEQ_LEN → captured FlashInfer graph
        # Mixed prefill+decode steps still fall through to eager.
        max_seq_len = int(batch.get("max_seq_len", 0))
        from tnd.attention import (  # avoid cycle
            _FLASHINFER_MIN_SEQ_LEN, _FP8_FLASHINFER_MIN_SEQ_LEN,
        )
        # fp8 KV: a much higher FlashInfer floor for the EAGER FI-vs-v1
        # choice only (design §2.6). v1-fp8 collapses at head_dim=128
        # (microbench: 23x slower than FlashInfer-fa2-fp8), so in-bucket fp8
        # decode must always take the FI-graph regardless of max_seq_len —
        # scales are baked at capture time and versioned-recaptured on change
        # (CUDAGraphRunner.run), which is what makes that safe. The seq_len
        # floor still matters when no FI-graph is available for this call
        # (mixed prefill+decode, oversized batch, graphs disabled): short-ctx
        # eager fp8 stays on v1 (graph+v1 beat eager FI decisively on
        # A100/TinyLlama at short context — 993 vs 673 gen tok/s), long-ctx
        # eager fp8 crosses over to FI past TND_FP8_FI_MIN_SEQ_LEN.
        _is_fp8_kv = (
            getattr(self.kv_cache, "cache", None) is not None
            and self.kv_cache.cache.dtype is torch.float8_e4m3fn
        )
        _fi_min_seq_len = _FP8_FLASHINFER_MIN_SEQ_LEN if _is_fp8_kv else _FLASHINFER_MIN_SEQ_LEN
        # Only enable FI-graph when the graph runner has FI buckets configured.
        # Computed before flashinfer_active — fp8 folds it into that switch.
        fi_graph_available = (
            self._graph_runner is not None
            and getattr(self._graph_runner, "_fi_template", None) is not None
        )
        # ponytail: fi_graph_available is a per-model capability flag, not
        # batch-shape aware, so a mixed-batch/oversized-batch fp8 eager
        # fallback also skips the seq_len floor whenever this model has an
        # FI-graph configured (not just in-bucket calls). Left as-is: v1-fp8's
        # head_dim=128 collapse is shape-driven, not context-length-driven,
        # so FI-over-v1 is not a measured regression for that eager corner —
        # tighten with a batch-shape check if bench ever shows otherwise.
        # False for a model that plans its own attention (gpt-oss): nothing below then plans
        # or replays through the standard decode runner for it.
        flashinfer_active = standard_flashinfer_active(
            self.model, self.kv_cache, max_seq_len=max_seq_len, fi_min_seq_len=_fi_min_seq_len,
            is_fp8_kv=_is_fp8_kv, fi_graph_available=fi_graph_available)
        # MLA decode graph (v46): the MLA latent path routes through
        # kv_cache._mla_runner; _flashinfer_runner stays None so flashinfer_active
        # is False for MLA. MLA graph is greedy-only in v1 (non-greedy MLA → eager).
        mla_active = (
            isinstance(self.kv_cache, MLAPagedKVCache)
            and getattr(self.kv_cache, "_mla_runner", None) is not None
            and num_decodes > 0
        )
        mla_graph_available = (
            self._graph_runner is not None
            and getattr(self._graph_runner, "_mla_template", None) is not None
        )
        # A4: logprobs need the full-vocab logits, which the captured graph
        # discards (it returns only tokens+finished). B2: a per-request seed
        # needs the eager Gumbel path (the graph still samples with unseeded
        # multinomial). Both force eager; min_p (A2) stays capturable via the
        # sampling_cohort tuple below.
        want_logprobs = getattr(sampling_params, "logprobs", None) is not None
        row_seeds, want_seed = seed_inputs(batch, sampling_params)
        # WHICH RUNNER OWNS THE DECODE PART. With the graph planner, the plan's
        # family says it: this runner's decode graphs serve contexts up to their
        # family's limit (DeepSeek-V4: no selection below graph_ctx_limit), and the
        # plan's route says whether a graph pays at all. Without a planner the
        # model decides from `max_seq_len`, a host int the step dict carries.
        plan = self._step_plan
        _gfam = getattr(self._graph_runner, "_plan_fam", None)
        if plan is not None and _gfam is not None:
            _plan_dec = (plan if plan.decode_fam == _gfam and plan.decode_n == num_decodes
                         and plan.decode_route != graph_family.EAGER else None)
            _ctx_ok = _plan_dec is not None
        else:
            _plan_dec = None
            _graph_ok = getattr(self.model, "cuda_graph_ok", None)
            _ctx_ok = _graph_ok is None or _graph_ok(max_seq_len)
        use_graph = (
            self._use_cuda_graph
            and self._graph_runner is not None
            and num_prefills == 0
            and num_decodes > 0
            and num_decodes <= self.max_batch_size
            and _ctx_ok
            # The warmup recorded no decode graph on purpose (DeepSeek-V4, which records
            # its own: `_warm_decode_graphs`). A replay would capture inside a live
            # request, so the step runs the model's forward, which replays the model's
            # graphs, and samples eagerly.
            and not getattr(self, "_decode_graphs_skipped", False)
            # These graphs take one token per row: never a padded or verify row.
            and num_tokens == num_decodes
            and (not flashinfer_active or fi_graph_available)
            and (not mla_active or mla_graph_available)
            and not want_logprobs
            and not want_seed
            # #7 S4: a spec-verify step needs per-position logits, which the
            # captured graph discards (returns only tokens+finished). Force
            # eager. Load-bearing for a model with `handles_spec_verify`: its
            # verify rows are decode rows, so a verify-only step has
            # num_prefills == 0 (plan-2026-11-10 phase R).
            and spec_verify_mask is None
            # EP convoy: when any rank prefills, every rank runs eager. A
            # decode-only rank already at T_group has no pad rows, so its own
            # num_prefills is 0 (tnd._ep_runner.group_prefills). With no peer
            # (EP world 1) there is no other rank to stay in step with.
            and not (group_prefills(ep_plan) and ep_world_size() > 1)
        )

        is_greedy, sampling_cohort = decode_graph_cohort(
            sampling_params, output_token_ids)
        # A MIXED step: rows carry different sampling settings, and
        # sampling_params holds only row 0's. Each row is sampled with its own.
        rows_cpu = row_sampling_inputs(batch)
        if rows_cpu is not None:
            is_greedy, sampling_cohort = mixed_graph_cohort(rows_cpu, num_reqs)

        captured_tokens: torch.Tensor | None = None
        captured_finished: torch.Tensor | None = None
        sampled_logits: torch.Tensor | None = None

        logit_bitmasks_cpu = batch.get("logit_bitmasks")

        # MLA graph is greedy-only in v1; non-greedy MLA falls through to eager.
        # Under EP/TP a non-greedy step runs eager: its sampling graph would be
        # captured lazily on this rank alone (cuda_graph.py refuses that), and
        # skipping here saves a warning per step.
        _lazy_sampling_ok = not getattr(self._graph_runner, "_collective_forward", False)
        if use_graph and (is_greedy or (sampling_cohort is not None and not mla_active
                                        and _lazy_sampling_ok)):
            try:
                from tnd.attention import use_cascade_attention
                _ncb = int(batch.get("num_cascade_blocks", 0))
                should_cascade = bool(batch.get("should_cascade", 0))
                head_size = getattr(self.kv_cache, "head_dim", 0)
                python_feasible = (
                    use_cascade_attention(_ncb, num_decodes)
                    and head_size in (64, 128)
                    and self.kv_cache.block_size == 16
                    and self.kv_cache.dtype is not torch.float8_e4m3fn
                    and _cops.available("paged_attention_cascade_graph")
                )

                cg_cascade_active = False
                cg_cbt_cpu = None
                cg_ncb = 0
                if should_cascade and python_feasible:
                    cg_cascade_active = True
                    # The step dict does not export the assembler's
                    # common_block_table buffer; by construction
                    # (batch_assembler.cpp Gap 3) it equals the FCFS-first
                    # decode row's first _ncb block-table entries — the same
                    # source the eager cascade path reads below.
                    cg_cbt_cpu = np.asarray(batch["block_table"])[0, :_ncb]
                    cg_ncb = _ncb

                if _plan_dec is not None:
                    _plan_dec.begin_decode()
                next_tok, fin_i32 = self._graph_runner.run(
                    token_ids_cpu=np.asarray(batch["token_ids"][:num_tokens]),
                    positions_cpu=np.asarray(batch["positions"][:num_tokens]),
                    slot_mapping_cpu=np.asarray(batch["slot_mapping"][:num_tokens]),
                    block_table_cpu=np.asarray(batch["block_table"][:num_reqs]),
                    seq_lens_cpu=np.asarray(batch["seq_lens"][:num_reqs]),
                    query_start_loc_cpu=np.asarray(batch["query_start_loc"][:num_reqs + 1]),
                    sample_indices_cpu=np.asarray(batch["sample_indices"][:num_reqs]),
                    logit_bitmasks_cpu=logit_bitmasks_cpu,
                    # The same step-wide grammar test the eager path uses below: without a
                    # grammar the graph skips the bitmask copy once its buffer is all ones.
                    grammar_active=_grammar_active(batch, sampling_params),
                    # A cascade step reads the table beyond the common prefix: keep it whole.
                    block_table_cols=(None if cg_cascade_active else graph_block_table_cols(
                        self.model, np.asarray(batch["seq_lens"][:num_reqs]),
                        self.kv_cache.block_size, np.asarray(batch["block_table"]).shape[1])),
                    flashinfer_active=flashinfer_active,
                    mla_active=mla_active,
                    sampling_cohort=sampling_cohort,
                    row_sampling_cpu=(
                        rows_cpu if sampling_cohort == ROW_SAMPLING_COHORT else None),
                    in_flight=self._in_flight_inputs(batch, num_reqs),
                    cascade_active=cg_cascade_active,
                    common_block_table_cpu=cg_cbt_cpu,
                    num_cascade_blocks=cg_ncb,
                    plan=_plan_dec,
                    spec_slots_cpu=self._spec_slots_np(batch, num_reqs),
                )
                if _plan_dec is not None:
                    _plan_dec.end_decode(route=self._graph_runner.last_route)
                captured_tokens = next_tok
                captured_finished = fin_i32
                if ep_plan is not None:
                    _EP_LEDGER.complete()   # the replay was the step's one forward
            except Exception as e:
                if _plan_dec is not None:
                    _plan_dec.drop_marks()
                if ep_plan is not None and type(e).__name__ == "OutOfMemoryError":
                    # Under the EP convoy an eager retry would make this step's
                    # exchanges a second time if the replay already ran. The
                    # ledger knows whether it did; the forward callback drains
                    # what is left and the serve loop undoes the step.
                    raise
                logger.warning(f"CUDA graph replay failed ({e}); falling back to eager")
                captured_tokens = None
                captured_finished = None

        # #7 verify-graph (v41): a PURE-verify step (every row is a verify row,
        # no decode/prompt-prefill rows, uniform K+1 query len) replays the
        # captured target forward + per-position argmax instead of the eager
        # forward — the verify forward was 57% of spec-decode wall (~36 ms
        # eager). Lazily captures per (num_verify) bucket; falls through to the
        # eager verify path on any failure (kept correct). Off by default
        # (requires spec_verify_mask) and with TND_DISABLE_VERIFY_GRAPH=1.
        _vg_runner = getattr(self, "_verify_graph_runner", None)
        if (
            captured_tokens is None
            and sampled_logits is None
            and spec_verify_mask is not None
            and not getattr(self, "_verify_graph_disabled", False)
            and getattr(self, "_use_cuda_graph", False)
            # The verify graph bakes the scalar k/v scales of an fp8 cache with no
            # recapture; fp8 KV verifies eagerly (tnd.kv_spec.fp8_kv_refusal keeps
            # --ngram-speculative off it at startup).
            and getattr(self.kv_cache, "dtype", None) is not torch.float8_e4m3fn
            and num_prefills > 0
            and num_decodes == 0
            and num_reqs > 0
            and (_vg_k := _verify_graph_uniform_k(batch, num_reqs, num_tokens)) is not None
            and (_vg_runner is None or _vg_runner.K == _vg_k)
            and int(spec_verify_mask.sum()) == num_reqs   # all rows are verify
            and getattr(self.kv_cache, "_flashinfer_prefill_runner", None) is not None
            and getattr(sampling_params, "logprobs", None) is None
            and not _has_non_greedy_verify(sampling_params, rows_cpu, spec_verify_mask, num_reqs)
        ):
            try:
                if _vg_runner is None:
                    from tnd.verify_cuda_graph import VerifyCUDAGraphRunner
                    self._verify_graph_runner = VerifyCUDAGraphRunner(
                        self.model, self.kv_cache,
                        self.kv_cache._flashinfer_prefill_runner, _vg_k, self.device,
                    )
                    _vg_runner = self._verify_graph_runner
                ppa_flat = _vg_runner.run(
                    token_ids_cpu=np.asarray(batch["token_ids"][:num_tokens]),
                    positions_cpu=np.asarray(batch["positions"][:num_tokens]),
                    slot_mapping_cpu=np.asarray(batch["slot_mapping"][:num_tokens]),
                    block_table_cpu=np.asarray(batch["block_table"][:num_reqs]),
                    seq_lens_cpu=np.asarray(batch["seq_lens"][:num_reqs]),
                    num_verify=num_reqs,
                )
                qsl_cpu = np.asarray(batch["query_start_loc"][:num_reqs + 1])
                ppa = [
                    np.asarray(ppa_flat[int(qsl_cpu[i]):int(qsl_cpu[i + 1])],
                               dtype=np.int32)
                    for i in range(num_reqs)
                ]
                return {
                    "req_ids": np.asarray(batch["req_ids"][:num_reqs]).astype(np.uint64),
                    "req_indices": np.asarray(batch["req_indices"][:num_reqs]).astype(np.int32),
                    "tokens": np.zeros(num_reqs, dtype=np.int32),
                    "finished": np.zeros(num_reqs, dtype=bool),
                    "per_position_argmax": ppa,
                }
            except Exception as e:
                logger.warning(
                    f"verify CUDA graph failed ({e}); falling back to eager verify"
                )

        # GRAPH_HITS (tnd.graph_fit): a pure-decode step is a decode-graph hit when
        # this runner's graph replayed it; otherwise it runs the model eagerly, and
        # a model that counts its own forwards (DeepSeek-V4's selecting graphs)
        # says itself whether it replayed one.
        self._decode_replayed = captured_tokens is not None
        # Why this step's decode rows missed the graph (None: they replayed it).
        # A mixed step reads it into its GRAPH_HITS record as `decode:<why>`.
        self._decode_graph_why = None if captured_tokens is not None else (
            _decode_graph_miss(
                self._use_cuda_graph and self._graph_runner is not None, num_prefills,
                num_decodes, self.max_batch_size, _ctx_ok, _plan_dec is None
                and plan is not None and _gfam is not None,
                getattr(self, "_decode_graphs_skipped", False), num_tokens,
                flashinfer_active and not fi_graph_available,
                mla_active and not mla_graph_available, want_logprobs, want_seed,
                spec_verify_mask is not None,
                group_prefills(ep_plan) and ep_world_size() > 1, use_graph,
                is_greedy or (sampling_cohort is not None and not mla_active
                              and _lazy_sampling_ok)))
        if num_prefills == 0 and num_decodes > 0 and spec_verify_mask is None:
            if captured_tokens is not None:
                GRAPH_HITS.record("decode", True, num_decodes)
            elif sampled_logits is None and not getattr(self.model, "records_graph_hits", False):
                GRAPH_HITS.record("decode", False, num_decodes)

        spec_accept = None
        spec_verify_packed = None
        spec_verify_k_v = None
        per_position_argmax = None
        if captured_tokens is None and sampled_logits is None:
            # Eager path (prefill present, long-ctx decode → FlashInfer, or
            # graph disabled/failed). max_seq_len already fetched above.
            _sp = getattr(self, "_launch_split", None)
            _kind = _sp.kind if _sp is not None else None
            if _sp is not None:
                _sp.cut("launch_prep")
            _narrow = (num_prefills == 0 and spec_verify_mask is None
                       and narrow_bt_on(self.model))
            if packed_inputs_on() and torch.device(self.device).type == "cuda":
                (token_ids, positions, slot_mapping, block_table, seq_lens,
                 query_start_loc, sample_indices) = self._h2d_packed(
                    batch, num_reqs, num_tokens, max_seq_len if _narrow else 0)
            else:
                token_ids = self._h2d_long(batch["token_ids"][:num_tokens])
                _inflight = self._in_flight_inputs(batch, num_reqs)
                if _inflight is not None:
                    _flat, _slots, _store = _inflight
                    token_ids.index_copy_(0, _flat, _store.index_select(0, _slots))
                positions = self._h2d_long(batch["positions"][:num_tokens])
                slot_mapping = self._h2d_long(batch["slot_mapping"][:num_tokens])
                if _narrow:
                    block_table = self._h2d_block_table(batch["block_table"][:num_reqs],
                                                        max_seq_len)
                else:
                    block_table = self._h2d_long(batch["block_table"][:num_reqs])
                seq_lens = self._h2d_long(batch["seq_lens"][:num_reqs])
                query_start_loc = self._h2d_long(batch["query_start_loc"][:num_reqs + 1])
                sample_indices = self._h2d_long(batch["sample_indices"][:num_reqs])

            # The model runs lm_head on the rows this step samples, not on every token row:
            # a prompt chunk of T rows then builds [num_reqs, vocab] logits instead of
            # [T, vocab] (gpt-oss-120b, vocab 201,088, T = 512: 196 MiB against 0.4 MiB).
            # A request that asks for prompt logprobs keeps every row of the step.
            narrow_head = (getattr(self.model, "takes_sample_indices", False) is True
                           and not getattr(sampling_params, "prompt_logprobs", None))
            rows_plan = None            # None: the model returns one row per request
            sample_rows_t = None
            head_rows = sample_indices
            if narrow_head and spec_verify_mask is not None:
                rows_plan = LogitRows(batch["sample_indices"][:num_reqs],
                                      batch["query_start_loc"][:num_reqs + 1],
                                      spec_verify_mask)
                head_rows = self._h2d_long(rows_plan.gather)
                sample_rows_t = self._h2d_long(rows_plan.sample_rows)

            # K4.3: when FlashInfer will fire, prepare() once BEFORE the
            # model forward. Each layer's decode_attention then invokes
            # run_only() (kernel-only). For mixed prefill+decode steps,
            # only the decode portion of block_table/seq_lens is relevant —
            # decode rows are placed first (BatchAssembler reorders).
            if flashinfer_active and num_decodes > 0:
                bt_dec = block_table[:num_decodes]
                sl_dec = seq_lens[:num_decodes]
                bt_i32 = bt_dec.to(torch.int32) if bt_dec.dtype != torch.int32 else bt_dec
                sl_i32 = sl_dec.to(torch.int32) if sl_dec.dtype != torch.int32 else sl_dec
                # Host lengths (the same array `seq_lens` was copied from): plan() then reads
                # no device tensor back, so the step does not wait for the stream.
                self.kv_cache._flashinfer_runner.prepare(
                    bt_i32, sl_i32,
                    seq_lens_cpu=np.asarray(batch["seq_lens"][:num_decodes]))

            # MLA decode prepare — beside the Standard FlashInfer prepare site,
            # gated on the MLA latent cache (separate call site, design 7.2
            # item 6 / item 3). For the decode rows the MLA runner plans the
            # FlashInfer BatchMLAPagedAttentionWrapper over the decode segment's
            # block_table/seq_lens; the DeepSeek layer's forward_decode then
            # calls run_only() (kernel-only). scale=None -> the runner/model
            # use their own MLA sm_scale (1/sqrt(P+R) × mscale² per design 7.1);
            # the wrapper.plan() default matches the model layer's scale. The
            # plan is invalidated after the forward so the next step re-plans.
            mla_runner = getattr(self.kv_cache, "_mla_runner", None)
            if (
                isinstance(self.kv_cache, MLAPagedKVCache)
                and mla_runner is not None
                and num_decodes > 0
            ):
                bt_dec = block_table[:num_decodes]
                sl_dec = seq_lens[:num_decodes]
                bt_i32 = bt_dec.to(torch.int32) if bt_dec.dtype != torch.int32 else bt_dec
                sl_i32 = sl_dec.to(torch.int32) if sl_dec.dtype != torch.int32 else sl_dec
                # FlashInfer MLA bakes sm_scale into plan(); pass the model's
                # MLA scale (1/sqrt(P+R) × mscale²) so decode uses the correct
                # temperature, not the runner's 1/sqrt(Lkv+R) fallback.
                mla_scale = getattr(self.model, "sm_scale", None)
                mla_runner.prepare(bt_i32, sl_i32, scale=mla_scale)

            # MLA PAGED PREFILL prepare — plan the prefill wrapper whenever a
            # prefill row carries context it did not bring this step
            # (kv_len > q_len, i.e. a prefix-cache hit or a resumed chunk).
            # Without a plan the DeepSeek layer keeps its materialized-SDPA
            # arms, which attend only the current step's tokens; with one it
            # reads the paged latent and sees the cached prefix too. Cold
            # prefill (every row kv_len == q_len) deliberately does NOT plan:
            # SDPA is the faster arm there and the default path stays unchanged.
            if (
                isinstance(self.kv_cache, MLAPagedKVCache)
                and mla_runner is not None
                and hasattr(mla_runner, "prepare_prefill")
                and num_prefills > 0
            ):
                from tnd.flashinfer_attention import (
                    mla_prefill_needs_paged_kv,
                    mla_qo_indptr,
                )
                from tnd.config import mla_paged_prefill_mode

                bt_pre = block_table[num_decodes:]
                sl_pre = seq_lens[num_decodes:]
                qsl_pre = query_start_loc[num_decodes:]
                mode = mla_paged_prefill_mode()
                want = mode == "always" or (
                    mode == "auto"
                    and mla_prefill_needs_paged_kv(sl_pre, qsl_pre)
                )
                if want:
                    bt_p_i32 = (
                        bt_pre.to(torch.int32)
                        if bt_pre.dtype != torch.int32 else bt_pre
                    )
                    sl_p_i32 = (
                        sl_pre.to(torch.int32)
                        if sl_pre.dtype != torch.int32 else sl_pre
                    )
                    mla_runner.prepare_prefill(
                        bt_p_i32,
                        sl_p_i32,
                        mla_qo_indptr(qsl_pre),
                        scale=getattr(self.model, "sm_scale", None),
                    )
                else:
                    mla_runner._prefill_plan_valid = False
            elif mla_runner is not None and hasattr(mla_runner, "prepare_prefill"):
                # No prefill rows this step — retire any plan from a prior step
                # so a stale one can never be run against.
                mla_runner._prefill_plan_valid = False

            # #7 V3/V4: thread the verify mask into the model forward so verify
            # (prefill-classified) rows route to the paged-prefill runner, and
            # call the prefill runner's prepare() ONCE per step (V4) beside the
            # decode prepare() above. The model's verify branch is gated on the
            # runner's ``_plan_valid`` (set True only by this prepare()); when no
            # verify rows are present (``spec_verify_mask is None`` — the default
            # for every non-spec caller) this block is skipped entirely and the
            # forward is byte-identical to the legacy path.
            verify_mask_t: torch.Tensor | None = None
            num_verify = 0
            prefill_runner = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
            # A model that runs its own verify step (DeepSeek-V4's two-row MTP
            # step, `handles_spec_verify`) takes the mask without any FlashInfer
            # plan: it addresses its own arenas.
            model_verifies = bool(getattr(self.model, "handles_spec_verify", False))
            if spec_verify_mask is not None and (prefill_runner is not None or model_verifies):
                verify_mask_t = torch.from_numpy(
                    np.ascontiguousarray(spec_verify_mask)
                ).to(device=self.device, dtype=torch.bool, non_blocking=True)
                num_verify = int(spec_verify_mask.sum())

            if spec_verify_mask is not None and prefill_runner is not None:
                # V4 PREPARE (host-side, once per step, outside any captured
                # region — verify is eager). The verify rows are a subset of the
                # prefill segment; gather their block_table rows and FULL paged
                # seq_lens (HAZARD: causal=True end-aligns the K+1 query window to
                # the KV end, so seq_lens MUST be the full paged length
                # prefix_len + K+1 = the C++ assembler's seq_lens for the row,
                # NOT the prefix). Build qo_indptr from the verify rows' actual
                # K+1 query counts (robust to any future ragged window).
                verify_idx = np.nonzero(spec_verify_mask)[0]
                verify_idx_t = torch.from_numpy(
                    np.ascontiguousarray(verify_idx)
                ).to(device=self.device, dtype=torch.long, non_blocking=True)
                bt_ver = block_table.index_select(0, verify_idx_t).to(torch.int32)
                sl_ver = seq_lens.index_select(0, verify_idx_t).to(torch.int32)
                qsl_cpu_v = np.asarray(batch["query_start_loc"][:num_reqs + 1])
                qo_lens = (
                    qsl_cpu_v[verify_idx + 1] - qsl_cpu_v[verify_idx]
                ).astype(np.int32)
                qo_indptr = np.zeros(num_verify + 1, dtype=np.int32)
                qo_indptr[1:] = np.cumsum(qo_lens)
                qo_indptr_t = torch.from_numpy(qo_indptr).to(
                    device=self.device, dtype=torch.int32, non_blocking=True
                )
                # scale=None -> runner defaults to 1/sqrt(head_dim), the same
                # scaling the decode runner.prepare() and the model layer use.
                prefill_runner.prepare(
                    bt_ver, sl_ver, qo_indptr_t, scale=None,
                    seq_lens_cpu=np.asarray(batch["seq_lens"][:num_reqs])[verify_idx],
                    qo_indptr_cpu=qo_indptr)

            # P1 (plan 2026-06-15): route REGULAR prompt-prefill rows through
            # the same paged-prefill runner when TND_PREFILL_BACKEND=flashinfer.
            # Skip when a verify mask is already driving the prefill runner
            # (the two would clobber each other's plan()). Mixed prefill+decode
            # steps are supported (P1.1): the decode runner's prepare() above
            # already covered the decode rows; this branch also fires when
            # `num_decodes > 0`, and llama.py routes per-segment.
            from tnd.attention import flashinfer_prefill_active
            use_paged_prefill = (
                flashinfer_prefill_active()
                and prefill_runner is not None
                and spec_verify_mask is None
                and num_prefills > 0
            )
            if use_paged_prefill:
                bt_pre = block_table[num_decodes : num_decodes + num_prefills].to(
                    torch.int32
                )
                sl_pre = seq_lens[num_decodes : num_decodes + num_prefills].to(
                    torch.int32
                )
                qsl_cpu_p = np.asarray(
                    batch["query_start_loc"][num_decodes : num_reqs + 1]
                )
                qo_lens_p = (qsl_cpu_p[1:] - qsl_cpu_p[:-1]).astype(np.int32)
                qo_indptr_p = np.zeros(num_prefills + 1, dtype=np.int32)
                qo_indptr_p[1:] = np.cumsum(qo_lens_p)
                qo_indptr_pt = torch.from_numpy(qo_indptr_p).to(
                    device=self.device, dtype=torch.int32, non_blocking=True
                )
                prefill_runner.prepare(
                    bt_pre, sl_pre, qo_indptr_pt, scale=None,
                    seq_lens_cpu=np.asarray(
                        batch["seq_lens"][num_decodes:num_decodes + num_prefills]),
                    qo_indptr_cpu=qo_indptr_p)
            elif (num_prefills > 0 and spec_verify_mask is None
                  and not context_prefill_is_attended(self.model, self.kv_cache)):
                # Chunk-safety guard (chunked prefill for generation). A
                # model that attends its own context rows says so with
                # `handles_context_prefill = True` (DeepSeek-V4) and skips it;
                # so does an MLA model whose paged prefill arm is planned for
                # this step (`context_prefill_is_attended`). A
                # prefill row with cached context (kv_len > q_len — chunk 2+ of
                # a chunked prefill, or a prefix-cache fast-forward) is only
                # computed correctly by the paged-prefill runner. Every
                # fallback arm (varlen/eager/sdpa, fp8-KV, unsupported
                # head_dim) attends the chunk's own tokens only — silently
                # wrong. Fail loudly instead.
                qsl_g = np.asarray(batch["query_start_loc"][num_decodes : num_reqs + 1])
                q_lens_g = qsl_g[1:] - qsl_g[:-1]
                sl_g = np.asarray(
                    seq_lens[num_decodes : num_decodes + num_prefills].cpu()
                    if hasattr(seq_lens, "cpu") else
                    seq_lens[num_decodes : num_decodes + num_prefills]
                )
                if (sl_g > q_lens_g).any():
                    raise RuntimeError(
                        "chunked/context prefill rows require the FlashInfer "
                        "paged-prefill backend (kv_len > q_len detected on a "
                        "prefill row while the fallback varlen/sdpa path is "
                        "active — it is prefix-blind and would compute wrong "
                        "attention). Enable flashinfer prefill "
                        "(TND_PREFILL_BACKEND=flashinfer, supported "
                        "head_dim/page_size) or disable chunked prefill "
                        "(TND_MAX_PREFILL_TOKENS unset) / prefix caching."
                    )


            # Cascade (shared-prefix) decode: stash the decode-segment shared
            # prefix on the kv_cache so decode_attention_cuda routes eligible
            # eager steps through paged_attention_cascade. Engine-authoritative
            # (D-017): `batch["should_cascade"]` is computed by the C++
            # BatchAssembler from tuned thresholds + the tri-state mode
            # resolved from TND_ENABLE_CASCADE at EngineCore construction.
            # Python only adds kernel-capability feasibility via
            # `use_cascade_attention` (head_size / block_size / dtype limits
            # aren't visible to the engine). Decode rows are first (assembler
            # reorder); a prefix-cached prefix is the leading block run of
            # every sharing row, so row 0's first ncb blocks ARE the shared
            # prefix. num_cascade_blocks is the C++ assembler's ref_cnt-based
            # count. Eager path only — the graphed path routes cascade
            # through paged_attention_cascade_graph (see cuda_graph.py).
            from tnd.attention import use_cascade_attention
            self.kv_cache._cascade_common_bt = None
            self.kv_cache._cascade_num_blocks = 0
            if bool(batch.get("should_cascade", 0)) and num_prefills == 0 and num_decodes > 0:
                _ncb = int(batch.get("num_cascade_blocks", 0))
                if use_cascade_attention(_ncb, num_decodes):
                    self.kv_cache._cascade_common_bt = (
                        block_table[0, :_ncb].to(torch.int32).contiguous())
                    self.kv_cache._cascade_num_blocks = _ncb
            # bridge_model: the model call alone. Under TND_STEP_PROFILE_SYNC=1
            # both marks wait for the device, so bridge_step - bridge_model is
            # the runner's own prep cost outside the model call: H2D input
            # prep, plan/cascade setup, logits slicing, spec argmax, grammar,
            # the sampler and materialization. It does NOT isolate the sampler.
            # The host copies of the row offsets and positions (and the verify
            # mask) go to the model inside the try below (`_hand_host_inputs`).
            if _sp is not None:
                _sp.cut("launch_inputs")
            # bridge_model_gpu: the model call's DEVICE time, from two events read
            # on a later step (no sync here). None when the profile is off.
            _dv = STEP_PROFILE.device.start("bridge_model_gpu", num_reqs, _kind)
            with STEP_PROFILE.span("bridge_model", num_reqs, _kind):
                try:
                    # Inside the try: its finally clears what this hands over.
                    self._hand_host_inputs(batch, num_reqs, num_tokens,
                                           None if verify_mask_t is None else spec_verify_mask)
                    logits = self.model(
                        token_ids=token_ids,
                        positions=positions,
                        kv_cache=self.kv_cache,
                        slot_mapping=slot_mapping,
                        block_table=block_table,
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                        num_decodes=num_decodes,
                        num_prefills=num_prefills,
                        max_seq_len=max_seq_len,
                        spec_verify_mask=verify_mask_t,
                        num_verify=num_verify,
                        **({"sample_indices": head_rows} if narrow_head else {}),
                        # Each row's slot in the model's per-request state (V4's
                        # MTP draft), from the C++ scheduler: bounded by
                        # max_num_seqs, never shared by two running requests,
                        # and not the first block id, which two sequences
                        # sharing a prefix block both have.
                        **self._spec_slot_kwarg(batch, num_reqs),
                        **self._window_plane_kwarg(batch, num_reqs),
                    )
                    if ep_plan is not None:
                        _EP_LEDGER.complete()   # the model made every exchange of the step
                finally:
                    # Invalidate the FlashInfer plan so the next step is forced
                    # to call prepare() again (each step has different shapes).
                    # But do NOT invalidate if we are using graph mode since graph runner does this
                    if self.kv_cache._flashinfer_runner is not None and not use_graph:
                        self.kv_cache._flashinfer_runner._plan_valid = False
                    self._hand_host_inputs(None)
                    # Same for the verify prefill runner (V4 calls prepare() each
                    # step; invalidate so a stale plan never leaks into the next).
                    if prefill_runner is not None:
                        prefill_runner._plan_valid = False
                    # MLA decode runner — same prepare-outside / invalidate-after
                    # lifecycle (MLA is eager-only, so no graph-mode skip). Beside
                    # the FlashInfer invalidation above.
                    if mla_runner is not None:
                        mla_runner._plan_valid = False
            STEP_PROFILE.device.stop(_dv)
            if _sp is not None:
                _sp.cut("launch_model")

            # Sample from last token of each request (indices precomputed in C++).
            if narrow_head:
                # the model ran lm_head on the sampled rows only (`takes_sample_indices`)
                sampled_logits = logits if sample_rows_t is None else logits[sample_rows_t]
            else:
                sampled_logits = select_sampled_logits(
                    logits, sample_indices, num_tokens, num_reqs,
                    getattr(self.model, "sampled_rows_only", False))  # [num_reqs, vocab_size]

            # #7 spec-decode S4 — per-position argmax for verify requests.
            # The forward holds the logits of ALL K+1 query positions of each
            # verify request; the legacy path discards all but
            # logits[sample_indices]. Here we instead slice each verify
            # request's contiguous K+1 logit rows and take the fp32 argmax per
            # position -> t[0..K]. A model with `takes_sample_indices` returns
            # exactly those rows (`LogitRows`); another returns every token row
            # and `query_start_loc` finds them. This is computed from the
            # RAW (pre-grammar) logits: Phase 1 forbids grammar+spec, and the
            # acceptance rule (verify_greedy) compares the target argmax to the
            # draft token id, which must be the pre-mask model argmax. The grammar
            # bitmask below is skipped for verify rows. Non-verify rows are
            # untouched and keep flowing through sample_indices.
            # M1a: a model that makes the accept decision itself (DeepSeek-V4
            # MTP, `take_spec_accept`) hands it over on the device, and the
            # per-position argmax is not taken. Any other one-forward verify
            # (n-gram on a FlashInfer runner) keeps it; with a narrow head
            # (`rows_plan`) its rows are found through `LogitRows`.
            spec_accept = self._take_spec_accept(spec_verify_mask)
            spec_verify_packed = None
            spec_verify_k_v = None
            per_position_argmax = None
            if spec_accept is None and spec_verify_mask is not None:
                use_packed_verify = (
                    _has_non_greedy_verify(
                        sampling_params, rows_cpu, spec_verify_mask, num_reqs
                    )
                    or (
                        batch.get("spec_k") is not None
                        and logits.is_cuda
                        and _cops.available("spec_verify")
                    )
                )
                if use_packed_verify:
                    spec_verify_packed, spec_verify_k_v = _spec_verify_packed(
                        batch, num_reqs, logits, spec_verify_mask, rows_plan,
                        sampling_params, rows_cpu, row_seeds,
                        getattr(self, "eos_token_ids", None),
                        want_seed=want_seed,
                    )
                else:
                    per_position_argmax = _per_position_argmax(
                        batch, num_reqs, logits, spec_verify_mask, rows_plan,
                    )

            # A4: snapshot raw logits (pre-grammar-mask) so returned logprobs
            # reflect the true model distribution (HF/vLLM parity). Clone
            # because the grammar mask below mutates sampled_logits in place.
            raw_logits_for_lp = (
                sampled_logits.clone() if want_logprobs else None
            )

            # Optional boundary diagnostic for bug T-sampler-fp16-nan.
            # Off by default to keep the hot path lean (a [B, V] reduction
            # with one D2H sync is in the 5-20 us range, not free). When the
            # client reports a fresh inf/nan repro, set
            # TND_DETECT_NONFINITE=1 to pinpoint which req_id leaked from
            # the model forward — the sanitiser in Sampler.sample will keep
            # the batch alive but only this diagnostic identifies the
            # offending request.
            if os.environ.get("TND_DETECT_NONFINITE", "0") == "1":
                if not bool(torch.isfinite(sampled_logits).all().item()):
                    bad_row_mask = (~torch.isfinite(sampled_logits)).any(dim=-1)
                    bad_idx = torch.nonzero(bad_row_mask, as_tuple=False).flatten().tolist()
                    req_ids_arr = np.asarray(batch["req_ids"][:num_reqs])
                    bad_req_ids = [int(req_ids_arr[i]) for i in bad_idx if i < num_reqs]
                    logger.warning(
                        "model_runner: non-finite logits emerged from "
                        "model forward for %d/%d request(s) (req_ids=%s, "
                        "dtype=%s). Sampler.sample() will sanitize but "
                        "this points at fp16/bf16 overflow inside the "
                        "model — try smaller batch, fp32 lm_head, or "
                        "bf16 weights.",
                        len(bad_req_ids), num_reqs, bad_req_ids,
                        str(sampled_logits.dtype),
                    )

            # Apply grammar penalty in eager path if requested. Skip entirely
            # when no grammar is active in this call — the C++ batch assembler
            # always populates a bitmask (0xFF = all tokens allowed) and the
            # kernel would happily mask nothing, but calling it on every step
            # is pure overhead. v25.5 made the kernel dtype-aware (fp32 / fp16
            # / bf16) so no cast is needed at the boundary.
            grammar_active = _grammar_active(batch, sampling_params)
            # #7 S4: Phase 1 forbids grammar + spec-decode in the same request —
            # the greedy-argmax acceptance rule cannot honour a grammar FSM
            # mask (accepted draft tokens could violate it). The per-position
            # argmax above is already computed from PRE-grammar logits; hard
            # assert the mutual exclusion so a misconfigured request fails loud.
            if spec_verify_mask is not None and grammar_active:
                raise RuntimeError(
                    "spec-decode + grammar (json_schema/regex) are mutually "
                    "exclusive in Phase 1; a verify batch carried a grammar "
                    "constraint."
                )
            if (
                grammar_active
                and logit_bitmasks_cpu is not None
                and _cops.available("apply_grammar_penalty")
            ):
                bitmasks = torch.from_numpy(logit_bitmasks_cpu).to(
                    device=self.device, non_blocking=True
                )
                _cops.apply_grammar_penalty(sampled_logits, bitmasks)

        # v24: when the captured graph already produced (next_tokens, finished),
        # skip the eager sampler entirely. Single D2H of the [num_reqs] int32
        # tokens + finished mask. Otherwise, fall through to eager sampler.
        if captured_tokens is not None:
            # ignore_eos (bench-only): the captured greedy graph bakes the EOS
            # check into _static_finished_i32. Override to all-False so the
            # request runs to its length cap. This is post-replay (graph stays
            # the fast path); the engine still retires on max_new_tokens.
            ignore_eos = getattr(sampling_params, "ignore_eos", False)
            if not materialize:
                # L1-C deferred materialization: return GPU tensors so the
                # caller (_forward_overlap) can combine across streams and
                # materialize ONCE after the post-sync. ignore_eos is applied
                # GPU-side via torch.zeros_like to keep the side stream free
                # of host syncs.
                finished_gpu = (
                    torch.zeros_like(captured_finished)
                    if ignore_eos else captured_finished
                )
                return {
                    "req_ids": np.asarray(batch["req_ids"][:num_reqs]),
                    "req_indices": np.asarray(batch["req_indices"][:num_reqs]),
                    "tokens": captured_tokens,
                    "finished": finished_gpu,
                }
            # M3 `d2h` phase (step_profile.py): one branch on a flag read at import.
            _d2h_t0 = time.perf_counter() if STEP_PROFILE.enabled else 0.0
            tokens_np = captured_tokens.cpu().numpy()
            fin_np = captured_finished.cpu().numpy().astype(bool, copy=False)
            if _d2h_t0:
                self._record_d2h(num_reqs, _d2h_t0)
            if ignore_eos:
                fin_np = np.zeros_like(fin_np)
            return {
                "req_ids": np.asarray(batch["req_ids"][:num_reqs]),
                "req_indices": np.asarray(batch["req_indices"][:num_reqs]),
                "tokens": tokens_np,
                "finished": fin_np,
            }

        # B2: per-request seed tensor + token positions for reproducible
        # Gumbel sampling. Unseeded cohorts keep torch.multinomial unchanged.
        # want_seed forces the eager path, so `positions`/`sample_indices`
        # from the eager block above are guaranteed defined here.
        #
        # The per-row array is authoritative when present. Broadcasting one
        # scalar across the batch was the defect: `sampling_params.seed` is the
        # cohort opener's, so concurrent rows with distinct seeds all received
        # the opener's, and `sampler._murmur_hash32` takes no row identifier --
        # two rows sharing a seed at the same position draw a byte-identical
        # Gumbel vector. The scalar path remains for the in-process engine,
        # which has one seed per cohort by construction.
        seeds_t = None
        seed_mask_t = None
        sample_positions = None
        if want_seed:
            seeds_t, seed_mask_t = row_seeds_tensor(
                row_seeds, sampling_params, sampled_logits.size(0),
                sampled_logits.device,
            )
            if seeds_t is not None:
                sample_positions = positions[sample_indices].to(torch.int64)

        # Eager sampler path (non-greedy or graph fallback).
        if rows_cpu is not None:
            rows_t = RowSampling.from_host(
                rows_cpu, sampled_logits.size(0), sampled_logits.device)
            next_tokens, finished = self.sampler.sample_rows(
                sampled_logits, rows_t, output_token_ids,
                seeds=seeds_t, positions=sample_positions, seed_mask=seed_mask_t,
            )
        else:
            next_tokens, finished = self.sampler.sample(
                sampled_logits, sampling_params, output_token_ids,
                seeds=seeds_t, positions=sample_positions, seed_mask=seed_mask_t,
            )

        # Check EOS (skipped under ignore_eos — bench-only full-length decode).
        if self.eos_token_ids and not getattr(
            sampling_params, "ignore_eos", False
        ):
            for eid in self.eos_token_ids:
                finished |= next_tokens == eid

        # Convert back to numpy for C++ engine (or skip under L1-C deferred
        # materialization — see `materialize` param + forward()'s overlap
        # dispatch). req_ids / req_indices are CPU-side already; the GPU
        # syncs are tokens.cpu() and finished.cpu().
        req_ids = np.asarray(batch["req_ids"][:num_reqs]).copy()
        req_indices = np.asarray(batch["req_indices"][:num_reqs]).copy()

        if not materialize:
            # L1-C dual-stream: defer the .cpu() materialization to the caller
            # (_forward_overlap) so this side-stream forward returns without
            # syncing the host thread. Logprobs and the per-position argmax are
            # NOT supported here (logprobs would force a host sync inside this
            # function and serialize the streams); a verify step splits only
            # when the model hands its accept decision over on the device
            # (`_splits_verify_step`). Caller must not set them.
            deferred_accept = spec_accept
            if deferred_accept is None and spec_verify_packed is not None:
                emitted_dev = spec_verify_packed[:, 1:-1]
                _cfg_k = getattr(self, "_num_spec_tokens", None)
                if _cfg_k is None:
                    _cfg_k = batch.get("num_spec_tokens")
                target_w = max(int(emitted_dev.shape[1]), int(_cfg_k or 0) + 1)
                if target_w > int(emitted_dev.shape[1]):
                    pad_dev = torch.full(
                        (int(emitted_dev.shape[0]), target_w - int(emitted_dev.shape[1])),
                        -1, dtype=emitted_dev.dtype, device=emitted_dev.device,
                    )
                    emitted_dev = torch.cat([emitted_dev, pad_dev], dim=1)
                deferred_accept = (
                    spec_verify_packed[:, 0],
                    emitted_dev,
                )
            return _deferred_out((req_ids, req_indices), (next_tokens, finished),
                                 deferred_accept, spec_verify_mask)

        # M3 `d2h` phase (step_profile.py): the blocking copies below, logprobs
        # included. One branch on a flag read at import.
        _d2h_t0 = time.perf_counter() if STEP_PROFILE.enabled else 0.0
        if spec_accept is not None:
            out = spec_accept_outputs((req_ids, req_indices), (next_tokens, finished),
                                      spec_verify_mask, spec_accept)
        elif spec_verify_packed is not None:
            _cfg_k = getattr(self, "_num_spec_tokens", None)
            if _cfg_k is None:
                _cfg_k = batch.get("num_spec_tokens")
            out = _spec_verify_packed_outputs(
                (req_ids, req_indices), (next_tokens, finished),
                spec_verify_mask, spec_verify_packed, spec_verify_k_v,
                num_spec_tokens=_cfg_k,
            )
        else:
            out = {
                "req_ids": req_ids.astype(np.uint64),
                "req_indices": req_indices.astype(np.int32),
                "tokens": next_tokens.cpu().numpy().astype(np.int32),
                "finished": finished.cpu().numpy(),
            }
            self._attach_per_position_argmax(out, per_position_argmax, spec_verify_mask)

        # A4: top-k logprobs from the raw (pre-grammar) distribution. One
        # batched D2H for the three small [B,k+1]/[B] tensors.
        if want_logprobs:
            lp_ids, lp_vals, lp_ranks = Sampler.compute_logprobs(
                raw_logits_for_lp, next_tokens, sampling_params.logprobs
            )
            out["logprob_token_ids"] = lp_ids.cpu().numpy()
            out["logprobs"] = lp_vals.cpu().numpy()
            out["logprob_ranks"] = lp_ranks.cpu().numpy()

        if _d2h_t0:
            self._record_d2h(num_reqs, _d2h_t0)
        return out

    def _record_d2h(self, rows: int, t0: float) -> None:
        """Record one step's `d2h` (step_profile.py), plus its step-kind variant
        when this step's launch split carries one. Called only with the profile on."""
        _lsp = getattr(self, "_launch_split", None)
        STEP_PROFILE.record_kinded("d2h", rows, (time.perf_counter() - t0) * 1e3,
                                   _lsp.kind if _lsp is not None else None)


# Backward-compat alias — existing callers (worker.py, tests that patch
# tnd.llm.ModelRunner, external consumers) keep working. New code should
# use `GenerationModelRunner` explicitly.
ModelRunner = GenerationModelRunner


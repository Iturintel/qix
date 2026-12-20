"""Single-driver inference worker.

Background
----------
``c2843c3`` (v25.4) wrapped ``LLM.generate()`` in ``_generate_lock`` to
close a NaN race between concurrent callers (mixed-thread req_ids in
one batch, FlashInfer plan workspace overwritten mid-step). The lock is
correct but it serialises N concurrent callers — observed by the
testing team as the 2 800 → 1 250 gen tok/s drop on Qwen-1.5B
(`docs/conclusions/2026-05-18_bug3_throughput_regression.md`).

The path the v25.4 changelog recommended for production servers is
"one inference thread that pulls from a queue". This module
internalises that pattern so callers do not have to know about it:

* ``InferenceWorker.submit(prompts, params) -> Future[list[str]]``
  enqueues a submission and returns immediately.
* A single daemon thread (``_drive``) owns the engine, the model
  runner, and the KV cache. Every call to ``engine.step`` /
  ``runner.forward`` happens on that thread.
* Submissions sharing identical sampling parameters fan into one
  continuous-batching cohort; submissions with different parameters
  take turns, one cohort at a time. The C++ scheduler still sees a
  single driver, so the v25.4 invariant is preserved.

Lifecycle
---------
* Construction starts the driver thread (daemon).
* ``submit`` is safe from any thread; back-pressure blocks until queue
  has room.
* ``Future.cancel()`` instructs the worker to call ``engine.abort()``
  on the next step.
* ``close()`` requests a graceful shutdown — drains in-flight cohorts
  (up to ``shutdown_timeout``), then aborts the remainder and joins
  the thread.
* If the driver thread crashes, every pending future is failed with
  the exception and subsequent ``submit`` calls raise
  ``WorkerDeadError``.

This module is intentionally framework-agnostic — it depends only on
``PagedAttentionEngine``, ``ModelRunner``, and ``Tokenizer``. The
``LLM`` class is a thin facade on top.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from tnd import served_gc, session_log
from tnd.config import _validate_request_size
from tnd.sampler import SamplingParams

if TYPE_CHECKING:
    from tnd.engine import PagedAttentionEngine
    from tnd.model_runner import ModelRunner
    from tnd.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


def _freeze_static_heap(label: str = "") -> None:
    """Move all currently-live objects into a permanent GC generation (A3).

    After the model weights, KV cache, and C++ engine are constructed, the
    only per-step allocations are small, short-lived batch dicts. Freezing
    the static heap means the cyclic collector never re-traverses the
    millions of weight/cache objects, so the decode hot loop is never
    paused by a full gen-2 GC — a tail-latency win at zero steady cost.

    Mirrors vLLM (``vllm/v1/engine/core.py`` does ``gc.collect()`` +
    ``gc.freeze()`` once after warmup) and SGLang. Opt out with
    ``TND_DISABLE_GC_FREEZE=1`` for A/B measurement.
    """
    if os.environ.get("TND_DISABLE_GC_FREEZE", "0") == "1":
        return
    try:
        gc.collect()
        gc.freeze()
        logger.info(
            "gc.freeze() applied%s — decode loop is GC-isolated",
            f" [{label}]" if label else "",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("gc.freeze() skipped: %s", exc)


def _build_logprob_entry(ids_row, vals_row, rank) -> dict:
    """Per-token logprob record from the runner's columnar arrays (A4).

    Column 0 is the sampled token (sampled-first invariant from
    Sampler.compute_logprobs); columns 1.. are the top-k. Shape matches
    OpenAI ``logprobs.content[i]`` plus a 1-indexed ``rank`` field
    (rank==1 means the sampled token was the argmax).
    """
    ids = [int(x) for x in ids_row]
    vals = [float(x) for x in vals_row]
    return {
        "token_id": ids[0],
        "logprob": vals[0],
        "rank": int(rank),
        "top": list(zip(ids[1:], vals[1:])),
    }


class WorkerError(RuntimeError):
    """Base for worker-side errors."""


class WorkerDeadError(WorkerError):
    """submit() called after the worker has stopped (crash or close)."""


class QueueFullError(WorkerError):
    """submit() backpressure timeout: queue exceeded max_queue_depth."""


class _SubmissionFuture(Future):
    """``concurrent.futures.Future`` with cancellation that works at any
    state, not just ``PENDING``.

    Standard ``Future.cancel()`` returns ``False`` once the future is
    ``RUNNING`` (PEP 3148). We need callers to be able to abort
    in-flight inference too, so this subclass sets a separate
    ``cancel_requested`` flag that the worker observes between engine
    steps. The standard ``cancel()`` is still attempted for the
    pre-admission case (no engine work to abort) so well-behaved
    callers see ``cancelled() == True`` immediately when they cancel
    before the worker has admitted the submission.
    """

    def __init__(self):
        super().__init__()
        self._cancel_requested = False

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    def cancel(self) -> bool:  # noqa: D401
        self._cancel_requested = True
        # Best-effort: try the standard cancel for the still-PENDING case.
        try:
            super().cancel()
        except Exception:  # noqa: BLE001
            pass
        return True


# ---------------------------------------------------------------------------
# Internal state objects


def _row_argmax(ppa, i: int):
    """Verify row ``i``'s per-position argmax from the runner's list (None for a
    row it did not verify, or no list at all)."""
    if ppa is None or i >= len(ppa):
        return None
    row = ppa[i]
    return None if row is None else np.asarray(row, dtype=np.int32)


def _cut_to_max_new(out_ids: list, finished: bool, active):
    """A verify row's emit list cut so the request never passes its
    ``max_new_tokens`` (an empty list when it had no room left), and whether it
    finishes. ``active`` None or no limit: unchanged."""
    if active is None:
        return out_ids, finished
    max_new = active.submission.effective_params.max_new_tokens
    if not (max_new and max_new > 0):
        return out_ids, finished
    already = len(active.output_token_ids)
    out_ids = out_ids[:max(max_new - already, 0)]
    return out_ids, finished or already + len(out_ids) >= max_new


def _cohort_key(params: SamplingParams) -> tuple:
    """Equality key for "which cohort can this submission join".

    ``max_new_tokens`` is per-request (the C++ scheduler enforces it)
    and ``stop_token_ids`` is a set which we normalise to a sorted
    tuple so two callers that pass logically-identical stops do not
    end up in separate cohorts because one used a list and the other
    a set.

    Every per-cohort *sampling scalar* must be in this key: a captured
    CUDA graph and a single ``effective_params`` are shared by the whole
    cohort, so two submissions differing in any of these would otherwise
    silently sample with the wrong value. ``logprobs``/``prompt_logprobs``
    are keyed so a logprobs request never joins a non-logprobs
    captured-graph cohort (keeping the graph fast path for plain traffic).

    NOT keyed: ``seed`` (B2) — it varies *within* a cohort and is carried
    as a per-row tensor; keying it would shatter cohorts to size 1.
    """
    return (
        float(params.temperature),
        float(params.top_p),
        int(params.top_k),
        float(params.repetition_penalty),
        float(params.frequency_penalty),
        float(params.presence_penalty),
        float(params.min_p),
        params.json_schema or "",
        params.regex or "",
        bool(params.json_object),
        params.grammar or "",
        int(params.logprobs or 0),
        int(params.prompt_logprobs or 0),
        tuple(sorted(params.stop_token_ids)),
    )


@dataclass
class _Submission:
    """One submit() call. Owns the caller-facing Future."""

    submission_id: int
    prompts: list[str]
    params: SamplingParams                     # caller-supplied (may lack EOS)
    effective_params: SamplingParams           # cohort params (EOS added)
    grammar_state: object | None               # _GrammarState or None
    future: Future
    enqueued_at: float
    started_at: float | None = None
    # Per-prompt buckets, filled as requests finish. results[i] is the
    # decoded text for prompts[i]. None until finished.
    results: list[str | None] = field(default_factory=list)
    pending: int = 0
    cancelled_count: int = 0
    # Per-submission cumulative token counts — populated during the
    # decode loop so generate_summary logs do not need to re-walk popped
    # _ActiveRequest objects.
    prompt_token_count: int = 0
    output_token_count: int = 0
    # A4: per-prompt logprobs (list of per-token dicts), filled at finish.
    logprobs_results: list = field(default_factory=list)
    # A7: wall-clock of this submission's first emitted token (TTFT source).
    first_token_at: float | None = None
    # Test hook (TND_EXPOSE_OUTPUT_TOKENS=1): per-prompt raw output token ids,
    # filled at finish. Off by default — the spec-decode parity test needs the
    # exact token stream, which decode()->text loses. None on the hot path.
    output_token_ids_results: list | None = None


@dataclass
class _ActiveRequest:
    """One in-flight request the engine is decoding."""

    req_id: int
    submission: _Submission
    prompt_index: int                          # which prompt within the submission
    output_token_ids: list[int] = field(default_factory=list)
    # A4: per-token logprob dicts {token_id, logprob, rank, top:[(id,lp),...]}.
    output_logprobs: list = field(default_factory=list)
    finished: bool = False
    cancelled: bool = False


# ---------------------------------------------------------------------------
# Worker


class InferenceWorker:
    """Single-thread driver shared across all concurrent callers.

    The worker owns the engine, the model runner, and the KV cache.
    Submissions are gathered from any number of caller threads, fanned
    into same-params cohorts, and driven through the engine on the
    worker thread. Results are delivered through ``concurrent.futures.Future``.

    Args:
        engine: The C++ paged attention engine.
        runner: The PyTorch model runner.
        tokenizer: HuggingFace tokenizer wrapper (must expose ``encode``,
            ``decode``, ``eos_token_id``).
        grammar_factory: Optional callable
            ``(SamplingParams) -> grammar_state | None`` used per
            submission. ``LLM`` passes ``LLM._get_grammar_state``.
        max_queue_depth: Backpressure threshold for the pending queue.
            ``submit`` blocks (or times out) when reached.
        idle_poll_s: How long the driver thread sleeps when there is
            nothing to do.
        rank_ctx: Optional ``RankContext`` for distributed placement. When it
            is not None AND ``distributed_ops`` is given AND
            ``distributed_ops.rdma_enabled()``, the driver thread binds itself
            to the rank's CUDA device + cpuset before running any engine work
            and unbinds it on exit. Both parameters default to None: the
            CPU-only / non-distributed path is byte-identical to pre-RDMA.
        distributed_ops: The ``tnd.kv_cache`` adapter module (see its
            ``distributed_ops`` section). Passed explicitly rather than
            imported here so the worker never pulls the native extension into
            a process that did not ask for it.
    """

    def __init__(
        self,
        engine: PagedAttentionEngine,
        runner: ModelRunner,
        tokenizer: Tokenizer,
        grammar_factory=None,
        *,
        max_queue_depth: int = 1024,
        idle_poll_s: float = 0.05,
        max_blocks_per_seq: int | None = None,
        block_size: int | None = None,
        metrics=None,
        proposer=None,
        num_spec_tokens: int = 0,
        rank_ctx=None,
        distributed_ops=None,
    ):
        self._engine = engine
        self._runner = runner
        self._tokenizer = tokenizer
        self._grammar_factory = grammar_factory
        # #7 spec-decode S5: the draft proposer (SpeculativeProposer) and K.
        # When ``proposer`` is None / ``num_spec_tokens`` is 0 the decode loop
        # runs the plain single-token path — byte-identical to every existing
        # caller. ``add_request`` reads ``_num_spec_tokens`` (via getattr) so
        # the C++ scheduler reserves K+1 query positions per verify step.
        self._proposer = proposer
        self._num_spec_tokens = int(num_spec_tokens) if proposer is not None else 0
        # #7 spec-decode telemetry: running totals so a bench / the parity test
        # can report mean accepted length. spec_verify_steps counts verify rows
        # processed; spec_accepted_tokens sums (accepted) drafts (NOT counting
        # the always-emitted recovered/bonus token). Both stay 0 off the spec path.
        self._spec_verify_steps = 0
        self._spec_accepted_tokens = 0
        self._spec_emitted_tokens = 0
        # A7: optional MetricsCollector (Prometheus). All hooks are gated on
        # `self._metrics is not None` so the no-metrics hot path is untouched.
        self._metrics = metrics
        self._max_queue_depth = int(max_queue_depth)
        self._idle_poll_s = float(idle_poll_s)
        # Per-seq context cap (= max_blocks_per_seq * block_size). Used at
        # admission time to reject requests whose total context would
        # exceed engine capacity. When either is None, we skip the check
        # — caller bypassed the LLM-level plumbing and is on its own.
        self._max_blocks_per_seq = max_blocks_per_seq
        self._block_size = block_size

        # Distributed placement (None, None on every non-distributed run).
        # The driver thread binds through these in _drive(); submitters never
        # touch them.
        self._rank_ctx = rank_ctx
        self.distributed_ops = distributed_ops

        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_idle = threading.Condition(self._lock)

        # Two-queue design:
        # ``_queue`` is the bounded inbox — submitters wait here for room
        # against ``max_queue_depth``. The driver moves items off this
        # queue as fast as it can.
        # ``_deferred`` is unbounded and holds items whose cohort key
        # does not match the current cohort. Their max_queue_depth slot
        # is released the moment they leave ``_queue`` so a submitter is
        # never starved by mismatched-cohort items piling up.
        self._queue: deque[_Submission] = deque()
        self._deferred: deque[_Submission] = deque()
        self._next_submission_id = 0
        self._next_req_id = 0

        # Driver-thread-owned state below. Read by submitters via locked
        # snapshots; mutated only by the driver thread (except where noted).
        self._active: dict[int, _ActiveRequest] = {}
        self._current_cohort_key: tuple | None = None
        self._current_cohort_params: SamplingParams | None = None
        self._current_cohort_subs: list[_Submission] = []
        self._last_model_output: dict | None = None

        self._stop_event = threading.Event()
        self._shutdown_started = False
        self._crash_exception: BaseException | None = None
        self._steps_run = 0
        self._submissions_completed = 0

        # #7 spec-decode V4: the verify forward is driven by a SINGLE paged-KV
        # prefill (one forward over each verify request's K+1 query window
        # against the confirmed paged prefix) when the FlashInfer paged-prefill
        # runner is attached — i.e. (head_dim, page_size) is in
        # FLASHINFER_SUPPORTED. When it is NOT attached (unsupported config, no
        # FlashInfer, or non-CUDA), verify falls back to the K+1-SEQUENTIAL path
        # (``_verify_per_position_argmax``). Cache the decision once: the runner
        # attachment is fixed for the worker's lifetime.
        self._fi_verify_one_forward = (
            getattr(getattr(runner, "kv_cache", None),
                    "_flashinfer_prefill_runner", None) is not None
            # DeepSeek-V4 runs its own two-row verify step (MTP): the same
            # one-forward contract, no FlashInfer plan.
            or bool(getattr(getattr(runner, "model", None), "handles_spec_verify", False))
        )

        # A3 + H2: freeze the static heap (model weights + KV cache +
        # engine were all constructed before this worker), switch automatic
        # collection off, and collect between steps (`_gc_after_step`) through
        # the same `IdleCollector` the served path uses. The decode loop is never
        # interrupted by a collection inside a step.
        logger.info("%s", served_gc.freeze_after_warm("InferenceWorker"))
        self._gc_idle = served_gc.IdleCollector()
        self._gc_steps = 0

        self._thread = threading.Thread(
            target=self._drive,
            name="tnd-inference-worker",
            daemon=True,
        )
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API

    def submit(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        *,
        timeout: float | None = None,
    ) -> Future:
        """Enqueue a submission and return a Future for the result.

        The Future resolves to ``list[str]`` (one entry per input
        prompt). On cancellation, the worker calls
        ``engine.abort(req_id)`` for every request in the submission
        on its next step.

        Raises:
            WorkerDeadError: the worker thread has stopped.
            QueueFullError: backpressure — queue is at max_queue_depth
                and ``timeout`` expired.
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        if sampling_params is None:
            sampling_params = SamplingParams(temperature=0)

        # Add EOS into the effective sampling params used for the cohort.
        # Skip under ignore_eos (bench-only): the cohort must run to its length
        # cap, so EOS must NOT enter the stop set (the sampler stops on any id
        # in stop_token_ids).
        stop_ids = set(sampling_params.stop_token_ids)
        if (
            self._tokenizer.eos_token_id is not None
            and not getattr(sampling_params, "ignore_eos", False)
        ):
            stop_ids.add(self._tokenizer.eos_token_id)
        # FULL field copy — every SamplingParams field must be forwarded or
        # it is silently dropped for the cohort/grammar-factory path. The
        # cohort key (above) already partitions on all per-cohort scalars.
        effective = SamplingParams(
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            top_k=sampling_params.top_k,
            max_new_tokens=sampling_params.max_new_tokens,
            repetition_penalty=sampling_params.repetition_penalty,
            frequency_penalty=sampling_params.frequency_penalty,
            presence_penalty=sampling_params.presence_penalty,
            min_p=sampling_params.min_p,
            stop_token_ids=list(stop_ids),
            json_schema=sampling_params.json_schema,
            regex=sampling_params.regex,
            json_object=sampling_params.json_object,
            grammar=sampling_params.grammar,
            logprobs=sampling_params.logprobs,
            prompt_logprobs=sampling_params.prompt_logprobs,
            seed=sampling_params.seed,
            ignore_eos=getattr(sampling_params, "ignore_eos", False),
        )
        # Grammar compilation happens on the caller thread — it is CPU
        # and benefits from not blocking the driver. ``LLM`` passes its
        # ``_get_grammar_state`` which is already serialised internally.
        grammar_state = (
            self._grammar_factory(effective) if self._grammar_factory else None
        )

        future = _SubmissionFuture()
        # Leave the future PENDING until the worker admits the submission.
        # The standard Future.set_running_or_notify_cancel() runs there.
        # Before admission, callers can cancel via the standard API.
        # After admission, cancellation goes through cancel_requested.

        deadline = None if timeout is None else time.monotonic() + timeout
        with self._not_full:
            while len(self._queue) >= self._max_queue_depth:
                if self._stop_event.is_set() or self._crash_exception is not None:
                    raise WorkerDeadError(
                        "worker has stopped"
                    ) from self._crash_exception
                if deadline is None:
                    self._not_full.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise QueueFullError(
                            f"queue depth {len(self._queue)} >= "
                            f"max_queue_depth {self._max_queue_depth}"
                        )
                    self._not_full.wait(timeout=remaining)
            if self._stop_event.is_set() or self._crash_exception is not None:
                raise WorkerDeadError(
                    "worker has stopped"
                ) from self._crash_exception
            sub_id = self._next_submission_id
            self._next_submission_id += 1
            sub = _Submission(
                submission_id=sub_id,
                prompts=list(prompts),
                params=sampling_params,
                effective_params=effective,
                grammar_state=grammar_state,
                future=future,
                enqueued_at=time.perf_counter(),
                results=[None] * len(prompts),
                logprobs_results=[None] * len(prompts),
                pending=len(prompts),
            )
            # Tokenize on the caller thread — same rationale as grammar.
            sub._tokenized = [self._tokenizer.encode(p) for p in sub.prompts]
            self._queue.append(sub)
            self._not_idle.notify_all()
        return future

    def generate(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
    ) -> list[str]:
        """Synchronous wrapper for callers that want a blocking call."""
        return self.submit(prompts, sampling_params).result()

    def close(self, timeout: float | None = 30.0) -> None:
        """Request a graceful shutdown.

        In-flight cohorts get up to ``timeout`` seconds to drain
        naturally. Anything still active when the timeout fires is
        aborted via ``engine.abort`` and its futures are cancelled.
        Subsequent calls to ``submit`` raise ``WorkerDeadError``.
        """
        with self._lock:
            if self._shutdown_started:
                # second call to close() — still ensure the thread is joined
                pass
            self._shutdown_started = True
            self._not_idle.notify_all()
            self._not_full.notify_all()
        # Wait for the worker to drain or for timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._thread.is_alive():
            if deadline is None:
                self._thread.join(timeout=0.5)
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._thread.join(timeout=min(remaining, 0.5))
            with self._lock:
                if not self._active and not self._queue:
                    self._stop_event.set()
                    self._not_idle.notify_all()
        # Hard stop: tell the driver to exit even if anything is still active
        with self._lock:
            self._stop_event.set()
            self._not_idle.notify_all()
        self._thread.join(timeout=timeout if timeout else None)
        if self._thread.is_alive():
            # The join timed out: steps can still run, and an automatic collection inside one
            # is the pause `served_gc` removes. A later `close()` unfreezes after the exit.
            logger.warning("close(): the driver thread is still running; automatic "
                           "garbage collection stays off")
            return
        # A3: undo the gc.freeze() so this worker's static heap (model + KV
        # cache) becomes collectable again — matters for long-lived processes
        # that construct/destroy multiple LLMs. Also turns automatic collection
        # back on when `freeze_after_warm` turned it off.
        served_gc.unfreeze()

    # ------------------------------------------------------------------
    # Introspection (cheap, lock-protected snapshots)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive() and self._crash_exception is None

    @property
    def queue_depth(self) -> int:
        """Length of the bounded inbox (counts against max_queue_depth)."""
        with self._lock:
            return len(self._queue)

    @property
    def deferred_depth(self) -> int:
        """Number of submissions waiting for a compatible cohort to open."""
        with self._lock:
            return len(self._deferred)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def steps_run(self) -> int:
        return self._steps_run

    # ------------------------------------------------------------------
    # Driver loop

    def _drive(self) -> None:
        # Distributed placement: THIS thread is the one that runs engine work
        # (every engine.step / runner.forward), so THIS is the thread that must
        # be bound to the rank's CUDA device + cpuset — not the submitter's.
        # Both handles are None on the CPU-only default, where the whole block
        # is skipped and _drive is byte-identical to pre-RDMA.
        _placement_handle = None
        if self._rank_ctx is not None and self.distributed_ops is not None \
                and self.distributed_ops.rdma_enabled():
            _placement_handle = self.distributed_ops.bind_thread(self._rank_ctx)
        try:
            while True:
                if self._stop_event.is_set() and not self._active:
                    # Drain remaining queued submissions as failures (close requested)
                    self._fail_queued(WorkerDeadError("worker closed"))
                    return
                self._drain_cancellations()
                self._maybe_admit()
                if not self._active:
                    with self._not_idle:
                        if (
                            not self._queue
                            and not self._deferred
                            and not self._active
                            and not self._stop_event.is_set()
                        ):
                            self._not_idle.wait(timeout=self._idle_poll_s)
                    continue
                self._step_once()
        except BaseException as exc:  # noqa: BLE001 — propagate to all callers
            self._crash_exception = exc
            self._fail_all(exc)
            logger.exception("inference worker crashed")
            raise
        finally:
            if _placement_handle is not None:
                self.distributed_ops.unbind_thread(_placement_handle)

    # ------------------------------------------------------------------
    # Admission

    def _maybe_admit(self) -> None:
        """Move submissions from the bounded ``_queue`` into the current
        cohort or into ``_deferred``. Establishes a new cohort from
        ``_deferred`` when ``_active`` is empty.

        FIFO across the two queues: ``_deferred`` items always run
        before later ``_queue`` items when their cohort opens.
        """
        # Step 1: if the cohort is empty, pick the next from _deferred (if
        # any) so deferred items eventually run.
        if not self._active and self._current_cohort_key is None and self._deferred:
            first = self._deferred.popleft()
            if not first.future.cancelled():
                self._current_cohort_key = _cohort_key(first.effective_params)
                self._current_cohort_params = first.effective_params
                self._current_cohort_subs = []
                self._admit_submission(first)
                # Pull any other deferred items that match the new cohort.
                still_deferred: deque[_Submission] = deque()
                while self._deferred:
                    nxt = self._deferred.popleft()
                    if nxt.future.cancelled():
                        continue
                    if _cohort_key(nxt.effective_params) == self._current_cohort_key:
                        self._admit_submission(nxt)
                    else:
                        still_deferred.append(nxt)
                self._deferred = still_deferred

        # Step 2: drain ``_queue`` into either the active cohort or
        # ``_deferred``. Hold the lock only long enough to pop each item;
        # this releases the max_queue_depth slot as soon as we take
        # ownership, so submitters waiting on ``_not_full`` make progress.
        while True:
            with self._not_full:
                if not self._queue:
                    break
                sub = self._queue.popleft()
                self._not_full.notify_all()
            if sub.future.cancelled():
                continue
            key = _cohort_key(sub.effective_params)
            if self._current_cohort_key is None:
                self._current_cohort_key = key
                self._current_cohort_params = sub.effective_params
                self._current_cohort_subs = []
                self._admit_submission(sub)
            elif key == self._current_cohort_key:
                self._admit_submission(sub)
            else:
                self._deferred.append(sub)

    def _admit_submission(self, sub: _Submission) -> None:
        if not sub.future.set_running_or_notify_cancel():
            # Caller cancelled while we were deferring.
            return
        sub.started_at = time.perf_counter()
        tokenized = sub._tokenized  # type: ignore[attr-defined]
        sub.prompt_token_count = sum(len(t) for t in tokenized)

        # Defense-in-depth against requests whose context would exceed
        # max_blocks_per_seq * block_size — the C++ scheduler accepts them
        # but the attention kernel crashes on block_table OOB reads. LLM-
        # level validators already catch this on the public API; this
        # guard covers direct InferenceWorker callers (e.g. an HTTP serving
        # stack). Reject the whole submission up front — a partial admit
        # would leave the engine with some-but-not-all of the cohort.
        if (self._max_blocks_per_seq is not None
                and self._block_size is not None):
            try:
                for tokens in tokenized:
                    _validate_request_size(
                        num_prompt_tokens=len(tokens),
                        max_new_tokens=sub.effective_params.max_new_tokens,
                        max_blocks_per_seq=self._max_blocks_per_seq,
                        block_size=self._block_size,
                    )
            except ValueError as exc:
                if not sub.future.done():
                    sub.future.set_exception(exc)
                return

        for i, tokens in enumerate(tokenized):
            req_id = self._next_req_id
            self._next_req_id += 1
            try:
                self._engine.add_request(
                    req_id,
                    tokens,
                    sub.effective_params.max_new_tokens,
                    sub.grammar_state,
                    # #7 spec-decode: K draft tokens per decode step. 0 (default,
                    # attribute unset until S5 wires the proposer) keeps the
                    # scheduler on the plain single-token decode path.
                    num_spec_tokens=getattr(self, "_num_spec_tokens", 0),
                )
            except Exception as exc:  # noqa: BLE001
                # Engine refused the request (e.g. too few free blocks at
                # this exact moment). Fail the whole submission rather
                # than partially admit.
                if not sub.future.done():
                    sub.future.set_exception(exc)
                return
            session_log.log_request(
                request_id=req_id,
                num_prompt_tokens=len(tokens),
                max_new_tokens=sub.effective_params.max_new_tokens,
                task="generate",
                sampling_params=sub.effective_params,
                grammar=sub.grammar_state is not None,
            )
            self._active[req_id] = _ActiveRequest(
                req_id=req_id,
                submission=sub,
                prompt_index=i,
            )
        self._current_cohort_subs.append(sub)

    def _drain_cancellations(self) -> None:
        """Abort engine-side requests for any submission whose Future
        was cancelled by the caller. Runs every loop iteration so the
        wait is bounded by one engine step."""
        for active in list(self._active.values()):
            if active.cancelled or active.finished:
                continue
            fut = active.submission.future
            cancelled = getattr(fut, "cancel_requested", False) or fut.cancelled()
            if cancelled:
                try:
                    self._engine.abort(active.req_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "engine.abort(%d) failed: %s", active.req_id, exc
                    )
                active.cancelled = True
                self._finish_request(active.req_id, was_cancelled=True)

    # ------------------------------------------------------------------
    # Step

    def _step_once(self) -> None:
        # Consume the previous step's model output exactly once. If
        # anything between here and the next forward() raises, the next
        # iteration must not feed the same output back into the engine.
        prev = self._last_model_output
        self._last_model_output = None

        batch = self._engine.step(prev)

        for fid in batch.get("finished_ids", ()):
            self._finish_request(int(fid), was_cancelled=False)

        if batch["num_reqs"] == 0:
            # If active is also empty, the cohort fully drained — clear
            # cohort state so the next admission can establish a fresh
            # cohort. If active is non-empty we're in a preempted state
            # (KV-cache pressure caused the scheduler to defer this step);
            # keep the cohort key so the deferred requests rejoin when
            # the scheduler re-admits them.
            if not self._active:
                self._current_cohort_key = None
                self._current_cohort_params = None
                self._current_cohort_subs = []
            return

        params = self._current_cohort_params
        assert params is not None, "active requests with no cohort params"

        # #7 spec-decode S5: when a proposer is wired, identify which requests
        # in THIS batch are doing a verify step (the C++ scheduler reserved K+1
        # query positions: prompt-tail/last-confirmed token + K draft slots).
        # For those requests, propose K greedy drafts with the draft model and
        # INJECT them into the batch's token stream so the target verify forward
        # conditions on prompt + d[0..j-1] at each of the K+1 positions. Returns
        # per-batch-index draft arrays (None for non-verify rows). When no
        # proposer is set OR no row is a verify step, this is a no-op and the
        # batch flows through unchanged — the default path is untouched.
        spec_drafts = None
        if self._proposer is not None and self._num_spec_tokens > 0:
            spec_drafts = self._prepare_verify_batch(batch)

        # Penalties (rep/freq/pres) all consume the per-request output-token
        # history; assemble it whenever ANY penalty is active (A1 union gate).
        batch_output_tokens = None
        if params.penalties_active:
            req_ids_in_batch = np.asarray(batch["req_ids"][:batch["num_reqs"]])
            batch_output_tokens = [
                self._active[int(rid)].output_token_ids
                if int(rid) in self._active
                else []
                for rid in req_ids_in_batch
            ]

        step_t0 = time.perf_counter() if self._metrics is not None else 0.0
        # #7 spec-decode S5/V4: a PURE-verify batch (every row is a verify row)
        # is driven ENTIRELY by sequential single-token target decode inside
        # _apply_verify_accept ONLY in the FALLBACK (no paged-prefill runner)
        # path — running the monolithic batch forward over those rows first
        # would write WRONG KV via the prefix-ignoring prefill path (and,
        # batched, corrupts cross-request positions). In that case skip
        # runner.forward and synthesise the model_output shell; the sequential
        # decode writes correct KV for every verify position.
        #
        # V4: when the paged-prefill runner IS attached, the verify forward is
        # the ONE paged-KV prefill inside runner.forward (it reads the confirmed
        # prefix correctly and writes correct KV), so we MUST run it — do NOT
        # skip. ``_apply_verify_accept`` then consumes per_position_argmax.
        num_reqs_b = int(batch["num_reqs"])
        pure_verify = (
            spec_drafts is not None
            and num_reqs_b > 0
            and not self._fi_verify_one_forward
            and all(spec_drafts[i] is not None for i in range(num_reqs_b))
        )
        if pure_verify:
            model_output = {
                "req_ids": np.asarray(batch["req_ids"][:num_reqs_b]).astype(np.uint64),
                "req_indices": np.asarray(batch["req_indices"][:num_reqs_b]).astype(np.int32),
                "tokens": np.zeros(num_reqs_b, dtype=np.int32),
                "finished": np.zeros(num_reqs_b, dtype=bool),
            }
        else:
            model_output = self._runner.forward(batch, params, batch_output_tokens)
        self._steps_run += 1

        # #7 spec-decode S5: greedy verify+accept. For each verify row run K+1
        # sequential target decodes -> t[0..K], apply the greedy acceptance rule,
        # and build the unified per-request emitted_token_ids list[list[int]]
        # (verify rows get accepted+1 tokens; plain rows get their single sampled
        # token). The S3 ragged consumer below then feeds accepted_counts + CSR
        # back through the engine. No-op unless this step contained a verify row.
        if spec_drafts is not None:
            self._apply_verify_accept(batch, model_output, spec_drafts)

        req_ids_arr = model_output["req_ids"]
        # A4: optional per-token logprobs columnar arrays from the runner.
        lp_vals = model_output.get("logprobs")
        want_lp = lp_vals is not None
        lp_ids = model_output.get("logprob_token_ids") if want_lp else None
        lp_ranks = model_output.get("logprob_ranks") if want_lp else None
        now = time.perf_counter() if self._metrics is not None else 0.0

        # #7 spec-decode ragged path: the verify forward (S4/S5) returns
        # 'emitted_token_ids' (list[list[int]], one variable-length list per
        # request = accepted+1 real tokens). Build the CSR that the C++ engine's
        # ragged update_from_output consumes (flat token array + per-request
        # accepted_counts + length-N+1 offset array) and append ALL emitted
        # tokens per request. Absent => legacy single-token path (unchanged).
        emitted = model_output.get("emitted_token_ids")
        if emitted is not None:
            num_reqs = req_ids_arr.shape[0]
            accepted_counts = np.empty(num_reqs, dtype=np.int32)
            offsets = np.empty(num_reqs + 1, dtype=np.int32)
            flat: list[int] = []
            offsets[0] = 0
            for i in range(num_reqs):
                ids = emitted[i]
                accepted_counts[i] = len(ids)
                flat.extend(int(t) for t in ids)
                offsets[i + 1] = len(flat)
                rid = int(req_ids_arr[i])
                active = self._active.get(rid)
                if active is not None and not active.finished:
                    for tok in ids:
                        active.output_token_ids.append(int(tok))
                    active.submission.output_token_count += len(ids)
                    if (
                        self._metrics is not None
                        and active.submission.first_token_at is None
                        and ids
                    ):
                        active.submission.first_token_at = now
                        self._metrics.observe_ttft(
                            now - (active.submission.started_at
                                   or active.submission.enqueued_at)
                        )
            # Rewrite the stashed output into the ragged shape the engine expects.
            model_output["tokens"] = np.asarray(flat, dtype=np.int32)
            model_output["accepted_counts"] = accepted_counts
            model_output["new_token_offsets"] = offsets
        else:
            tokens_arr = model_output["tokens"]
            for i in range(req_ids_arr.shape[0]):
                rid = int(req_ids_arr[i])
                active = self._active.get(rid)
                if active is not None and not active.finished:
                    active.output_token_ids.append(int(tokens_arr[i]))
                    active.submission.output_token_count += 1
                    if want_lp:
                        active.output_logprobs.append(
                            _build_logprob_entry(lp_ids[i], lp_vals[i], lp_ranks[i])
                        )
                    # A7: TTFT — stamp the submission's first emitted token once.
                    if (
                        self._metrics is not None
                        and active.submission.first_token_at is None
                    ):
                        active.submission.first_token_at = now
                        self._metrics.observe_ttft(
                            now - (active.submission.started_at
                                   or active.submission.enqueued_at)
                        )

        # A7: step latency + inter-token throughput (gated; no-op by default).
        if self._metrics is not None:
            self._metrics.observe_step(
                now - step_t0, n_tokens=int(req_ids_arr.shape[0])
            )

        # Only stash for the next step once the forward succeeded.
        self._last_model_output = model_output

        self._gc_after_step(model_output)

    def _gc_after_step(self, model_output: dict) -> None:
        """Collect between steps (H2), as `tnd.serve` does.

        The step index advances once per forward step. A step is idle when every
        row it ran finished. A worker bound to a rank (``rank_ctx``) never counts
        a step as idle: each rank schedules its own batch, so only the forced
        index, a function of the step index alone, is the same on every rank."""
        self._gc_steps += 1
        fin = model_output.get("finished")
        idle = (self._rank_ctx is None and fin is not None and len(fin) > 0
                and bool(np.all(np.asarray(fin))))
        self._gc_idle.after_step(self._gc_steps, idle)

    # ------------------------------------------------------------------
    # #7 spec-decode S5 — propose / verify / accept

    def _prepare_verify_batch(self, batch: dict):
        """Identify verify rows and propose K drafts for each.

        A batch row is a VERIFY step iff the C++ scheduler gave it draft slots:
        ``spec_k[i] > 0`` (`verify_rows_from_spec_k`; the row is the
        last-confirmed token + K draft slots, never a chunk of the prompt). A
        batch without ``spec_k`` has no verify rows.

        For each verify row a proposer that drafts from the request's tokens
        (``proposer_needs_context``) drives ``K`` greedy drafts, injected into
        the batch's token stream (positions lo+1..lo+K). A model that drafts for
        itself (V4 MTP) needs neither: its draft slots keep the assembler's 0
        and the model fills them.

        One-forward verify (a FlashInfer paged-prefill runner, or a model with
        ``handles_spec_verify``): ``model_runner`` takes the verify rows from the
        same ``spec_k`` and returns per-position argmax in ``model_output``. No
        mask is written here.

        Fallback (no one-forward verify): TND's varlen prefill attends only
        WITHIN the query window and does NOT read the paged-KV prefix, so the
        verify forward is instead driven as K+1 SEQUENTIAL single-token target
        decodes (the decode path DOES attend the paged prefix at q_len=1) in
        ``_apply_verify_accept`` — verified token-identical to a fresh full
        prefill. The runner then sees no verify mask (``_spec_verify_mask``).

        Returns a ``list`` of length ``num_reqs`` whose entry ``i`` is a dict
        ``{drafts, base_pos, slots, positions, block_table_row, ctx}`` for verify
        row ``i`` or ``None`` for a non-verify row. Returns ``None`` if no row
        was a verify step (caller skips the verify path; batch untouched).
        """
        from tnd.speculative import verify_rows_from_spec_k

        num_reqs = int(batch["num_reqs"])
        K = self._num_spec_tokens
        req_ids = np.asarray(batch["req_ids"][:num_reqs])
        verify_rows = [i for i in verify_rows_from_spec_k(batch, num_reqs, K)
                       if self._live_request(int(req_ids[i])) is not None]
        if not verify_rows:
            return None
        qsl = np.asarray(batch["query_start_loc"][: num_reqs + 1])
        slot_mapping = np.asarray(batch["slot_mapping"][: int(batch["num_tokens"])])
        positions = np.asarray(batch["positions"][: int(batch["num_tokens"])])
        token_ids = np.asarray(batch["token_ids"][: int(batch["num_tokens"])])
        block_table = np.asarray(batch["block_table"][:num_reqs])

        drafts = self._drafts_into_batch(batch, verify_rows, req_ids, qsl)
        spec_meta: list = [None] * num_reqs
        for v, i in enumerate(verify_rows):
            lo = int(qsl[i])
            hi = int(qsl[i + 1])  # = lo + K + 1
            # Window input tokens: position lo holds the last-confirmed token
            # (assembler-copied); positions lo+1..lo+K are the K drafts.
            window = np.empty(K + 1, dtype=np.int64)
            window[0] = int(token_ids[lo])
            window[1:] = np.asarray(drafts[v], dtype=np.int64)
            spec_meta[i] = {
                "drafts": np.asarray(drafts[v], dtype=np.int64),
                "window": window,
                "slots": np.asarray(slot_mapping[lo:hi], dtype=np.int64),
                "positions": np.asarray(positions[lo:hi], dtype=np.int64),
                "block_table_row": np.asarray(block_table[i], dtype=np.int64),
            }
        return spec_meta

    def _drafts_into_batch(self, batch: dict, verify_rows, req_ids, qsl) -> np.ndarray:
        """The K drafts of each verify row, [num_verify, K].

        A proposer that drafts from the request's tokens
        (``proposer_needs_context``) gets them, and its drafts go into the
        rows' draft slots in a copy of the token array (the C++ buffer is
        aliased via py::cast base). A self-drafting model (V4 MTP) gets
        neither: its slots keep the assembler's 0, the model fills them from
        its own store, and the placeholders here are zeros."""
        from tnd.speculative import proposer_needs_context

        K = self._num_spec_tokens
        if not proposer_needs_context(self._proposer):
            return np.zeros((len(verify_rows), K), dtype=np.int64)
        drafts = self._proposer.propose(
            [self._request_context(int(req_ids[i])) for i in verify_rows],
            np.asarray([int(req_ids[i]) for i in verify_rows], dtype=np.int64),
        )
        token_ids_mut = np.array(batch["token_ids"][: int(batch["num_tokens"])], dtype=np.int64)
        for v, i in enumerate(verify_rows):
            token_ids_mut[int(qsl[i]) + 1:int(qsl[i + 1])] = np.asarray(drafts[v], dtype=np.int64)
        batch["token_ids"] = token_ids_mut
        return drafts

    def _live_request(self, rid: int):
        """The active, unfinished request with this id, or None."""
        active = self._active.get(rid)
        return None if active is None or active.finished else active

    def _request_context(self, rid: int) -> list[int]:
        """A request's prompt and its output so far: what a proposer drafts from."""
        active = self._active[rid]
        prompt = active.submission._tokenized[active.prompt_index]  # type: ignore[attr-defined]
        return list(prompt) + list(active.output_token_ids)

    @torch.inference_mode()
    def _verify_per_position_argmax(self, meta: dict) -> np.ndarray:
        """FALLBACK verify driver: K+1 SEQUENTIAL single-token target decodes.

        Reachable ONLY when the FlashInfer paged-prefill runner is NOT attached
        — i.e. (head_dim, page_size) is not in FLASHINFER_SUPPORTED. The default
        V4 path is the ONE paged-KV prefill verify in model_runner (see
        ``_apply_verify_accept``); this sequential driver exists solely as the
        unsupported-config fallback (there is no SDPA paged-prefix prefill yet).

        TND's varlen prefill ignores the paged-KV prefix, so the verify forward
        cannot be a single varlen window. The decode path (q_len=1) attends the
        full paged prefix correctly, so we feed the window's K+1 tokens one at a
        time at their C++-assigned slots/positions, writing each token's KV
        before reading the next position's logits. ``t[j]`` = fp32 argmax of the
        target logits after feeding window[j]. This writes correct KV for ALL
        K+1 verify positions and yields the per-position argmax the greedy
        acceptance rule needs.
        """
        runner = self._runner
        dev = runner.device
        kv = runner.kv_cache
        fi = getattr(kv, "_flashinfer_runner", None)
        window = meta["window"]
        slots = meta["slots"]
        positions = meta["positions"]
        bt_row = meta["block_table_row"]
        block_table = torch.as_tensor(bt_row, dtype=torch.long, device=dev).unsqueeze(0)
        K1 = len(window)
        out = np.empty(K1, dtype=np.int32)
        for j in range(K1):
            pos = int(positions[j])
            seq_len = pos + 1
            tok_t = torch.as_tensor([int(window[j])], dtype=torch.long, device=dev)
            pos_t = torch.as_tensor([pos], dtype=torch.long, device=dev)
            slot_t = torch.as_tensor([int(slots[j])], dtype=torch.long, device=dev)
            seq_lens_t = torch.as_tensor([seq_len], dtype=torch.long, device=dev)
            qsl_t = torch.as_tensor([0, 1], dtype=torch.long, device=dev)
            if fi is not None:
                fi.prepare(block_table.to(torch.int32), seq_lens_t.to(torch.int32))
            try:
                logits = runner.model(
                    token_ids=tok_t,
                    positions=pos_t,
                    kv_cache=kv,
                    slot_mapping=slot_t,
                    block_table=block_table,
                    seq_lens=seq_lens_t,
                    query_start_loc=qsl_t,
                    num_decodes=1,
                    num_prefills=0,
                    max_seq_len=seq_len,
                )
            finally:
                if fi is not None:
                    fi._plan_valid = False
            out[j] = int(torch.argmax(logits[-1].to(torch.float32)).item())
        return out

    def _apply_verify_accept(self, batch: dict, model_output: dict, spec_meta):
        """Verify + greedy accept; build the ragged emit list.

        V4 (paged-prefill available): consume ``model_output['per_position_argmax']``
        — the per-position argmax t[0..K] produced by the ONE paged-KV prefill
        verify forward (model_runner). One forward, all K+1 positions, attending
        the confirmed prefix.

        Fallback (no paged-prefill runner): run ``_verify_per_position_argmax``
        (K+1 SEQUENTIAL target decodes -> t[0..K], correct KV) per verify row.

        Either way, ``verify_greedy`` then yields the emit list (accepted drafts
        + recovered/bonus token, EOS-truncated). For non-verify rows keep the
        single sampled token from the batch forward. Attach the unified
        ``emitted_token_ids`` so the S3 ragged consumer appends a variable number
        of tokens per request and the engine advances ``num_computed`` by
        ``accepted+1``.
        """
        from tnd.speculative import verify_greedy

        num_reqs = int(batch["num_reqs"])
        tokens_arr = np.asarray(model_output["tokens"])
        finished_arr = np.asarray(model_output["finished"], dtype=bool).copy()
        req_ids = np.asarray(model_output["req_ids"])
        eos_ids = self.eos_token_ids
        # A self-drafting model (V4 MTP) reports the drafts it verified, one per
        # verify row in batch order; the proposer's were placeholders.
        model_drafts = model_output.get("spec_drafts")
        md_iter = iter(np.asarray(model_drafts, dtype=np.int64).reshape(-1, self._num_spec_tokens)) \
            if model_drafts is not None else None

        emitted: list[list[int]] = []
        for i in range(num_reqs):
            meta = spec_meta[i] if i < len(spec_meta) else None
            if meta is not None:
                t, d = self._verify_inputs(i, meta, model_output, md_iter)
                _acc, emitted_ids, vfin = verify_greedy(
                    [t],
                    d.reshape(1, -1),
                    eos_ids=eos_ids,
                )
                out_ids = [int(x) for x in emitted_ids[0]]
                finished_here = bool(vfin[0])
                # Enforce max_new_tokens: a verify step emits accepted+1 tokens,
                # which can OVERSHOOT the cap (plain decode emits exactly one and
                # stops precisely). Truncate the emit list so num_output never
                # exceeds max_new_tokens — matching plain greedy token-for-token
                # at the boundary (vLLM truncates accepted tokens at max likewise).
                out_ids, finished_here = _cut_to_max_new(
                    out_ids, finished_here, self._active.get(int(req_ids[i])))
                # A step must emit >= 1 token to make progress (the engine
                # requires accepted_counts >= 1). If the cap left no room the
                # request was already at max and will be finished by the engine;
                # emit the single recovered token t[0] and mark finished so the
                # ragged path stays well-formed.
                if not out_ids:
                    out_ids = [int(t[0])]
                    finished_here = True
                emitted.append(out_ids)
                # verify_greedy's EOS verdict (or the max-cap) overrides the batch
                # forward's finished[i] (from the discarded bonus-position token).
                finished_arr[i] = finished_here
                self._spec_verify_steps += 1
                self._spec_emitted_tokens += len(out_ids)
                self._spec_accepted_tokens += max(0, len(out_ids) - 1)
            else:
                # Plain decode / prefill row — its single sampled token. The
                # runner already applied EOS to model_output['finished'][i].
                emitted.append([int(tokens_arr[i])])

        model_output["emitted_token_ids"] = emitted
        model_output["finished"] = finished_arr

    def _verify_inputs(self, i: int, meta: dict, model_output: dict, md_iter):
        """The per-position argmax ``t[0..K]`` and the drafts of verify row ``i``,
        for `verify_greedy`.

        - A model that decided acceptance on the device (DeepSeek-V4 MTP, M1a):
          ``spec_emitted[i]`` holds the tokens and ``accepted_counts[i]`` the
          count; `drafts_from_accept` gives drafts that make `verify_greedy`
          yield the same tokens, under this worker's own EOS and length rules.
        - The one-forward verify path: the runner's per-position argmax (one
          [K+1] array per verify row, None for the others), the model's drafts
          if it reports them, else the proposer's.
        - Fallback: K+1 sequential single-token target decodes."""
        from tnd.speculative import drafts_from_accept

        em = model_output.get("spec_emitted")
        if em is not None:
            t = np.asarray(em[i], dtype=np.int32)
            acc = int(model_output["accepted_counts"][i])
            return t, drafts_from_accept(t, acc, self._num_spec_tokens)
        t = _row_argmax(model_output.get("per_position_argmax"), i)
        if t is None:
            t = self._verify_per_position_argmax(meta)
        return t, (meta["drafts"] if md_iter is None else next(md_iter))

    @property
    def eos_token_ids(self):
        """EOS id(s) for greedy verify truncation (matches the runner's check)."""
        eos = self._tokenizer.eos_token_id
        if eos is None:
            return []
        return [int(eos)] if not isinstance(eos, (list, tuple)) else [int(e) for e in eos]

    def _finish_request(self, req_id: int, *, was_cancelled: bool) -> None:
        active = self._active.pop(req_id, None)
        if active is None or active.finished:
            return
        active.finished = True
        # #7 spec-decode S5: release the request's draft-KV blocks back to the
        # proposer's pool so a long run does not exhaust draft KV. No-op when no
        # proposer is wired (default path).
        if self._proposer is not None:
            try:
                self._proposer.free_request(int(req_id))
            except Exception:  # noqa: BLE001
                pass
        sub = active.submission
        if was_cancelled:
            sub.cancelled_count += 1
            sub.results[active.prompt_index] = None
        else:
            try:
                sub.results[active.prompt_index] = self._tokenizer.decode(
                    active.output_token_ids
                )
            except Exception as exc:  # noqa: BLE001
                # Detokenisation errors must not crash the worker —
                # surface the failure on the submission's future instead.
                if not sub.future.done():
                    sub.future.set_exception(exc)
                return
            # A4: hand the per-token logprobs to the submission carrier.
            if active.output_logprobs:
                sub.logprobs_results[active.prompt_index] = active.output_logprobs
            # Test hook: capture the raw output token ids (gated, off by default).
            if os.environ.get("TND_EXPOSE_OUTPUT_TOKENS", "0") == "1":
                if sub.output_token_ids_results is None:
                    sub.output_token_ids_results = [None] * len(sub.prompts)
                sub.output_token_ids_results[active.prompt_index] = list(
                    active.output_token_ids
                )
        sub.pending -= 1
        if sub.pending == 0:
            self._complete_submission(sub)

    def _complete_submission(self, sub: _Submission) -> None:
        elapsed = time.perf_counter() - (sub.started_at or sub.enqueued_at)
        cancel_requested = (
            getattr(sub.future, "cancel_requested", False)
            or sub.future.cancelled()
        )
        if sub.future.done():
            # Already finalised (e.g. exception during admit/decode).
            pass
        elif sub.cancelled_count == len(sub.prompts) or cancel_requested:
            sub.future.set_exception(CancelledError())
        else:
            # A4: stash logprobs on the Future so generate_with_details can
            # read them without changing the Future's list[str] result.
            if any(lp is not None for lp in sub.logprobs_results):
                try:
                    sub.future._tnd_logprobs_results = sub.logprobs_results
                except Exception:  # noqa: BLE001
                    pass
            # Test hook: expose raw output token ids on the future when captured.
            if sub.output_token_ids_results is not None:
                try:
                    sub.future._tnd_output_token_ids = sub.output_token_ids_results
                except Exception:  # noqa: BLE001
                    pass
            sub.future.set_result(sub.results)

        session_log.log_generate_summary(
            num_prompts=len(sub.prompts),
            duration_s=elapsed,
            prompt_tokens=sub.prompt_token_count,
            output_tokens=sub.output_token_count,
            sampling_params=sub.effective_params,
        )
        # A7: per-request observation (queue wait + end-to-end + token counts).
        if self._metrics is not None:
            queue_s = (sub.started_at or sub.enqueued_at) - sub.enqueued_at
            self._metrics.observe_request(
                queue_s=max(queue_s, 0.0),
                total_s=elapsed,
                prompt_tokens=sub.prompt_token_count,
                output_tokens=sub.output_token_count,
            )
        self._submissions_completed += 1

    # ------------------------------------------------------------------
    # Shutdown / failure helpers

    def _fail_queued(self, exc: BaseException) -> None:
        with self._not_full:
            for sub in self._queue:
                if not sub.future.done():
                    sub.future.set_exception(exc)
            self._queue.clear()
            for sub in self._deferred:
                if not sub.future.done():
                    sub.future.set_exception(exc)
            self._deferred.clear()
            self._not_full.notify_all()

    def _fail_all(self, exc: BaseException) -> None:
        for active in self._active.values():
            sub = active.submission
            if not sub.future.done():
                sub.future.set_exception(exc)
        self._active.clear()
        self._fail_queued(exc)


# Module-level convenience for tests / scripts that want a worker without
# a full LLM object. The runtime cost of constructing this directly is
# the same as via LLM; it just skips the tokenizer/model-loader wiring.
def make_worker(*args, **kwargs) -> InferenceWorker:
    return InferenceWorker(*args, **kwargs)


# Default opt-out env var. Set ``TND_DISABLE_INFERENCE_WORKER=1`` to fall
# back to the legacy in-thread driver in ``LLM.generate``.
def worker_disabled() -> bool:
    return os.environ.get("TND_DISABLE_INFERENCE_WORKER", "0") == "1"

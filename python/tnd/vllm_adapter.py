"""vLLM v1 scheduler adapter — runs TND's C++ GIL-free SchedulerCore +
BlockManager as vLLM's scheduler.

This module owns the single authoritative ``TndScheduler`` class.  System/DEB
installs import it directly; the self-contained ``tnd_vllm_scheduler`` wheel
ships this same module and exposes ``tnd_vllm.scheduler.TndScheduler`` as a thin
identity-preserving compatibility export.  See
``integrations/vllm-tnd-scheduler/README.md`` for client installation.

Validation: integrations/vllm-tnd-scheduler/RESULTS.md.

Scope (sync path, validated, token-exact vs vLLM's default Scheduler):
generate-only, single full-attention KV group, prefix caching OFF. The sync
path is byte-identical to the prior implementation when async_scheduling=False.

Async scheduling (depth-one; A2-gate PASSED 2026-07-16 — token-exact vs stock
async, Qwen2.5-7B/A100, offline batch, natural EOS; server-workload A/B still
pending): when scheduler_config.async_scheduling
is True, overlap mode activates — schedule() calls step_begin (which invokes
mark_scheduled_ahead + commit_scheduled in C++, advancing num_computed_tokens at
schedule time) and update_from_output() calls step_end (folding the prior step's
output). Depth-one only: single outstanding step, generate-only, single KV group,
no prefix cache, no speculative. Validated on vLLM 0.23.0.

EOS/stop-token finish handled; stop-strings / LoRA / spec-decode /
structured-output / multimodal / multi-KV-group are not (the relevant ABC
methods are no-ops).

vLLM compatibility: validated on **0.23.x – 0.24.x**. All vLLM imports + version
detection live in ``tnd._vllm_compat``; this module stays version-agnostic by
depending on the capability flags it derives (currently
``SCHEDULE_TAKES_THROTTLE_PREFILLS``). See that module for the 0.23→0.24 delta.
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

# Single source of vLLM symbols + version/capability detection (keeps this adapter
# free of hard-coded vLLM module paths and version numbers).
from tnd._vllm_compat import (
    CachedRequestData,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
    NewRequestData,
    PauseState,
    SCHEDULE_TAKES_THROTTLE_PREFILLS,
    SchedulerInterface,
    SchedulerOutput,
    VLLM_VERSION_STR,
    assert_supported,
)

# Core engine extension — ships inside the tnd package (same import path
# engine.py uses). The standard TND install places tnd/_paged_core*.so on disk.
from tnd._paged_core import EngineCore  # noqa: E402

logger = logging.getLogger(__name__)
# TND_SCHED_DEBUG=1 enables init-time + per-fold marker logging (cheap) needed
# for the fail-closed engagement gate ('overlap mode ACTIVATED').
# TND_SCHED_TRACE=1 additionally enables the per-step O(reqs*blocks) block-
# collision scan + A3 counter dump — pure diagnostic overhead on the hot path.
# Production vllm_accel runs set TND_SCHED_DEBUG=1 (gate) but NOT
# TND_SCHED_TRACE=1 (avoids ~11-16 scans/step * 100 requests * block list).
_DBG = os.environ.get("TND_SCHED_DEBUG") == "1"
_TRACE = os.environ.get("TND_SCHED_TRACE") == "1"


def _dbg(msg: str) -> None:
    if _DBG:
        print(f"[TndScheduler] {msg}", file=sys.stderr, flush=True)


class TndScheduler(SchedulerInterface):
    """TND C++ SchedulerCore adapter for vLLM v1.

    Async scheduling support: depth-one, A2-gate parity PASSED (2026-07-16). When
    async_scheduling=True and overlap_mode=True, schedule() calls step_begin
    (which calls mark_scheduled_ahead + commit_scheduled in C++) and
    update_from_output() calls step_end. Depth-one only: single outstanding
    step, generate-only, single KV group, no prefix cache, no speculative.
    Validated on vLLM 0.23.0.
    """
    # ---- construction -----------------------------------------------------
    def __init__(
        self,
        vllm_config,
        kv_cache_config,
        structured_output_manager,
        block_size: int,
        hash_block_size: int,
        mm_registry=None,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        # Fail loud (not obscurely mid-step) if the installed vLLM exposes a
        # SchedulerInterface we haven't validated. See tnd._vllm_compat.
        assert_supported()

        # Reject unsupported multi-KV cache group configurations fail-fast.
        # TndScheduler and C++ EngineCore currently support only a single
        # full-attention KV cache group. When models require multiple KV cache
        # groups (e.g. hybrid sliding-window/full attention or multi-tier KV pools),
        # emitting a single-group block tuple (blk,) causes worker block_table
        # index out of range crashes (IndexError: tuple index out of range) during
        # execution. Fail loud at construction rather than failing mid-traffic or
        # silently masquerading as accelerated.
        num_kv_groups = None
        if kv_cache_config is not None:
            num_kv_groups = getattr(kv_cache_config, "num_kv_cache_groups", None)
            if num_kv_groups is None:
                kv_groups = getattr(kv_cache_config, "kv_cache_groups", None)
                if kv_groups is not None:
                    try:
                        num_kv_groups = len(kv_groups)
                    except TypeError:
                        pass
        if num_kv_groups is not None and num_kv_groups > 1:
            raise NotImplementedError(
                f"TndScheduler does not support multi-KV cache groups "
                f"(configured num_kv_cache_groups={num_kv_groups}). "
                f"TND C++ EngineCore requires a single KV group."
            )
        cc = vllm_config.cache_config
        sc = vllm_config.scheduler_config

        # DESIGN NOTE: Async Scheduling Support
        # vLLM 0.23.0's step_with_batch_queue is SINGLE-THREADED: schedule() and
        # update_from_output() are called sequentially in the same method, not
        # concurrently. The overlap is CPU vs GPU via execute_model(non_block=True)
        # + batch_queue parking a Future. This adapter does NOT add any thread-safety
        # or concurrent access to scheduler state — all existing mutex protection in
        # the C++ EngineCore stays intact.
        #
        # When async_scheduling=True: set_overlap_mode(True) activates the C++ overlap
        # path. schedule() calls step_begin → mark_scheduled_ahead (increments output
        # placeholders) + commit_scheduled (advances the C++ num_computed_tokens at
        # SCHEDULE TIME and caches crossed blocks). update_from_output() calls
        # step_end → update_from_output in C++ (folds the prior step's output,
        # decrements output placeholders). The Python vLLM Request is a SEPARATE
        # copy of these counters and the worker reads it via CachedRequestData, so
        # schedule() ALSO advances the Python num_computed_tokens (both modes) and
        # mirrors stock AsyncScheduler's num_output_placeholders bookkeeping in
        # async mode — see the schedule() advance block.
        #
        # Depth-one only: single outstanding step, generate-only, single KV group,
        # no prefix cache, no speculative. A2-gate parity PASSED 2026-07-16
        # (token-exact vs stock async at 7B). Server-workload A/B pending (A4).
        self._async_mode = getattr(sc, "async_scheduling", False)

        # vLLM owns the physical KV cache; size TND's accounting arena to match
        # vLLM's profiled block count (NOT a TND default), or block ids diverge
        # from the worker's KV tensor.
        num_gpu_blocks = int(cc.num_gpu_blocks)
        max_num_seqs = int(sc.max_num_seqs)
        max_num_batched = int(getattr(sc, "max_num_batched_tokens", 0) or 8192)
        max_model_len = int(getattr(vllm_config.model_config, "max_model_len", 0) or 0)
        max_blocks_per_seq = (
            max(1, -(-max_model_len // block_size)) if max_model_len else num_gpu_blocks
        )

        # 8-arg ctor (csrc/core/engine_core.cpp). enable_caching=False (P1 scope).
        self._core = EngineCore(
            num_gpu_blocks,      # num_blocks
            int(block_size),     # block_size
            max_num_seqs,        # max_num_seqs
            max_num_batched,     # max_num_tokens
            max_blocks_per_seq,  # max_blocks_per_seq
            False,               # enable_caching
            0,                   # sliding_window
            0,                   # vocab_size
        )
        self._core.set_overlap_mode(self._async_mode)
        if self._async_mode:
            _dbg("async_scheduling=True: overlap mode ACTIVATED (depth-one, A2-gate passed)")

        # vLLM reads scheduler.connector at v1/engine/core.py (not in the ABC).
        self.connector = None

        self._block_size = int(block_size)
        self._id_to_u64: dict[str, int] = {}
        self._u64_to_id: dict[int, str] = {}
        self._next_u64 = 1
        self._reqs: dict[str, object] = {}
        self._announced: dict[str, int] = {}
        # A3.3: rids preempted by the C++ core and not yet rescheduled. On their
        # next appearance they go out as RESUMED cached requests (resumed_req_ids
        # + full all_token_ids) so the worker rebuilds state — the stock
        # _make_cached_request_data contract.
        self._preempted: set[str] = set()
        self._prev_batch_ids: set[str] = set()
        self._dbg_global_block_owner: dict[int, str] = {} if _DBG else None
        self._n_preempted_total = 0
        self._n_soft_drops_total = 0
        self._n_resumed_total = 0
        self._n_folds = 0
        self._first = True
        self._pause = PauseState.UNPAUSED
        self._finished_ids: set[str] = set()
        self._n = 0
        _dbg(f"__init__ num_gpu_blocks={num_gpu_blocks} block_size={block_size} "
             f"max_num_seqs={max_num_seqs} max_blocks_per_seq={max_blocks_per_seq}")

    # ---- helpers ----------------------------------------------------------
    def _intern(self, req_id: str) -> int:
        u = self._id_to_u64.get(req_id)
        if u is None:
            u = self._next_u64
            self._next_u64 += 1
            self._id_to_u64[req_id] = u
            self._u64_to_id[u] = req_id
        return u

    @staticmethod
    def _is_stop(req, last_token_id) -> bool:
        """Mirror vLLM check_stop's EOS/stop-token test (min_tokens-gated;
        v1/core/sched/utils.py:100-111). Stop-strings are detokenizer-side, not
        handled here."""
        sp = req.sampling_params
        if req.num_output_tokens < getattr(sp, "min_tokens", 0):
            return False
        if last_token_id == sp.eos_token_id:
            # vLLM check_stop gates the EOS branch with `not ignore_eos`
            # (v1/core/sched/utils.py). ignore_eos=True (e.g. benchmarks that
            # pin output length via the HTTP API without min_tokens) must NOT
            # terminate on EOS, or the request stops at 1 output token.
            if getattr(sp, "ignore_eos", False):
                return False
            return True
        return last_token_id in (sp.stop_token_ids or ())

    # ---- core loop --------------------------------------------------------
    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # `throttle_prefills` is a vLLM ≥0.24 backpressure hint asking the
        # scheduler to skip admitting NEW prefills this step. vLLM 0.23 calls
        # schedule() with no args (the default applies); 0.24 passes the kwarg —
        # one widened signature serves both (SCHEDULE_TAKES_THROTTLE_PREFILLS
        # records which contract is live). TND's C++ EngineCore owns admission and
        # this generate-only scope is token-exact regardless of the hint, so it is
        # accepted-and-not-yet-threaded; honoring it (decode-only step) is a
        # follow-up once the core exposes a prefill-throttle step.
        if self._pause == PauseState.PAUSED_ALL:
            return self._empty_output()
        is_first = self._first
        # ASYNC: use step_begin() from the VERY FIRST call. step_initial_raw()
        # schedules+assembles but never calls commit_scheduled(), and overlap mode
        # skips the output-time num_computed advance — so after a step_initial
        # prefill the C++ num_computed stays 0 and the NEXT step_begin (which in
        # async runs BEFORE the prefill's output folds) re-schedules the whole
        # prompt as a duplicate "prefill" → the worker gets a prompt-length batch
        # for a cached request → garbage positions (FA2 varlen device assert,
        # A2-gate run 2026-07-16). step_begin_raw = the same schedule+assemble
        # plus mark_scheduled_ahead + commit_scheduled, which is exactly the
        # schedule-time advance async needs. SYNC keeps step_initial (byte-
        # identical path preserved).
        if self._first and not self._async_mode:
            batch = self._core.step_initial()
        else:
            batch = self._core.step_begin()
        self._first = False
        out = self._to_scheduler_output(batch)

        # Mirror vLLM Scheduler._update_after_schedule — advance num_computed_tokens
        # at schedule time in BOTH modes, or the worker re-prefills forever (hang).
        #
        # The vLLM Python Request and the C++ RequestState are SEPARATE copies of
        # this counter: commit_scheduled() advances the C++ copy for C++ decisions;
        # the worker's positions come from THIS Python copy via
        # CachedRequestData.num_computed_tokens (gpu_model_runner._update_states
        # overwrites req_state.num_computed_tokens from it every step). Skipping
        # the Python advance in async mode (the old "don't double-advance" guard)
        # fed the worker stale prefill-time counts → wrong positions from the
        # second decode step. Stock vLLM advances the Python request in both modes;
        # so do we.
        #
        # ASYNC additionally mirrors AsyncScheduler._update_after_schedule: any
        # request that SAMPLES this step (not a mid-prompt prefill chunk) gains one
        # output placeholder. The worker needs num_output_tokens + placeholders in
        # CachedRequestData or it truncates its own in-flight sampled tokens
        # (gpu_model_runner._update_states del req_state.output_token_ids[nout:]).
        # Placeholders stay 0 in sync mode — sync path byte-identical.
        for rid, n in out.num_scheduled_tokens.items():
            req = self._reqs.get(rid)
            if req is None:
                continue
            req.num_computed_tokens += n
            if self._async_mode:
                # stock is_prefill_chunk: ncomp < num_tokens + placeholders
                # ANTI-LIVELOCK (depth-2, v4.3.23): add a placeholder when the
                # request has fewer than 2 outstanding in-flight frame slots
                # (num_output_placeholders < 2 = the batch_queue_size=2 cap).
                # MUST mirror the C++ cap at scheduler_core.cpp:266-271 and
                # mark_scheduled_ahead at scheduler_core.cpp:789-792 EXACTLY —
                # a Python cap of 1 while C++ caps at 2 desyncs the placeholder
                # counts; the worker reads `nout + placeholders` to size its
                # in-flight fetch (vllm_adapter.py:525-528) and under-reports
                # -> gpu_model_runner._update_states truncates the worker's
                # in-flight sampled tokens (req_state.output_token_ids[nout:]).
                #
                # Depth-one (v4.3.22) used `== 0` (cap 1); request was ABSENT
                # from req_ids on skipped steps, the adapter's
                # _handle_soft_drops (line 438) misclassified it as dropped
                # (_announced[rid]=0), and on its NEXT reappearance triggered
                # the resumed path (full all_token_ids resend + worker rebuild
                # every decode cycle). That soft-drop -> resume churn was the
                # +47% ITL p99 mechanism in one measured run. Depth-2 keeps the
                # request PRESENT on every schedule() call so soft-drops never
                # fire. Churn dies by construction.
                # Sync mode: placeholders stay 0, byte-identical.
                if req.num_output_placeholders < 2 and (
                    req.num_computed_tokens >= (
                        req.num_tokens + req.num_output_placeholders
                    )
                ):
                    req.num_output_placeholders += 1

        if self._n < 40:
            _dbg(f"schedule#{self._n}: batch_reqs={len(out.num_scheduled_tokens)} "
                 f"running={self._core.num_running()} waiting={self._core.num_waiting()}")
        self._n += 1
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        # Works for both sync and async (depth-one) paths. In async mode, this
        # may be called for a PRIOR step while schedule() has already been called
        # for the NEXT step. The step_end() C++ call folds the prior step's output
        # and decrements output placeholders (mark_scheduled_ahead incremented them
        # in step_begin). Python-side append_output_token_ids and _is_stop operate
        # on the correct req objects by ID, so they are order-independent. No
        # Python-side placeholder tracking is needed for depth-one.
        mro = model_runner_output
        self._n_folds += 1
        if _TRACE:
            violation = self._core.debug_validate_block_refs()
            if violation:
                raise RuntimeError(
                    f"BLOCK CORRUPTION at fold #{self._n_folds}: {violation}")
        if _TRACE and self._n_folds % 100 == 0:
            # DEPTH-2 DESYNC GUARD (v4.3.23): log Python vs C++ placeholder
            # counts per co-scheduled request to surface a Python<->C++ cap
            # mismatch loudly in the FIRST fold of the server log. A desync
            # under-reports `nout + placeholders` to the worker and silently
            # truncates in-flight sampled tokens (gpu_model_runner
            # _update_states `del req_state.output_token_ids[nout:]`).
            py_ph = {rid: getattr(r, 'num_output_placeholders', 0)
                     for rid, r in self._reqs.items()}
            _dbg(f"A3 counters: finishing={self._core.num_finishing()} "
                 f"stale_frames={self._core.stale_frames_dropped()} "
                 f"preempted={self._n_preempted_total} "
                 f"soft_drops={self._n_soft_drops_total} "
                 f"resumed={self._n_resumed_total} "
                 f"py_ph={py_ph}")
        req_ids = mro.req_ids
        toks = np.array(
            [s[-1] if s else 0 for s in mro.sampled_token_ids], dtype=np.int32
        )
        u64 = np.array([self._id_to_u64[r] for r in req_ids], dtype=np.uint64)
        finished = np.zeros(len(req_ids), dtype=bool)
        res = self._core.step_end(u64, toks, finished)  # fold tokens, advance TND
        fin_u64 = res.get("finished_ids")
        len_finished = {
            self._u64_to_id[int(x)] for x in (fin_u64 if fin_u64 is not None else [])
        }

        outs = []
        eos_finished = set()
        for i, rid in enumerate(req_ids):
            tlist = list(mro.sampled_token_ids[i])
            req = self._reqs.get(rid)
            if req is not None and tlist:
                req.append_output_token_ids(tlist)
                if self._async_mode:
                    # mirror AsyncScheduler._update_request_with_output: fold
                    # decrements the in-flight placeholder(s) this step created.
                    req.num_output_placeholders = max(
                        0, req.num_output_placeholders - len(tlist)
                    )
            o = EngineCoreOutput(request_id=rid, new_token_ids=tlist)
            if rid in len_finished:
                o.finish_reason = FinishReason.LENGTH
            elif req is not None and tlist and self._is_stop(req, tlist[-1]):
                o.finish_reason = FinishReason.STOP
                eos_finished.add(rid)
            outs.append(o)

        for rid in eos_finished:  # stopped before TND's length limit -> free in TND
            u = self._id_to_u64.get(rid)
            if u is not None:
                self._core.abort_request(u)

        finished_now = len_finished | eos_finished
        for rid in finished_now:
            self._reqs.pop(rid, None)
            self._announced.pop(rid, None)
        self._finished_ids |= finished_now
        return {0: EngineCoreOutputs(outputs=outs, finished_requests=finished_now)}

    def add_request(self, request) -> None:
        rid = request.request_id
        u = self._intern(rid)
        self._reqs[rid] = request
        max_out = int(getattr(request.sampling_params, "max_tokens", 0) or 0)
        self._core.add_request(u, list(request.prompt_token_ids), max_out, "generate")

    def finish_requests(self, request_ids, finished_status):
        if request_ids is None:
            ids = list(self._id_to_u64.keys())
        elif isinstance(request_ids, str):
            ids = [request_ids]
        else:
            ids = list(request_ids)
        aborted = []
        for r in ids:
            u = self._id_to_u64.get(r)
            if u is not None:
                self._core.abort_request(u)
                aborted.append((r, 0))
        return aborted

    # ---- marshalling ------------------------------------------------------
    def _empty_output(self, preempted: set | None = None) -> SchedulerOutput:
        # Empty batch but STILL drain/report finished ids — else
        # has_finished_requests() stays True and vLLM busy-loops schedule().
        fin = self._finished_ids
        self._finished_ids = set()
        return SchedulerOutput(
            scheduled_new_reqs=[], scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={}, total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0], preempted_req_ids=preempted or set(),  # A3.3
            finished_req_ids=fin, free_encoder_mm_hashes=[], new_block_ids_to_zero=None,
        )

    def _handle_preempted(self, batch) -> set:
        """A3.3: fold the C++ core's preemption victims into the Python mirror.

        The C++ side already reset its num_computed to 0 and freed the blocks
        (preemption is gated on zero in-flight placeholders under overlap, so
        the free is safe). Mirror on the vLLM Request: reset num_computed_tokens,
        reset the announced-block watermark (the resume re-announces the full
        fresh table), and arm the resumed-request contract for the next
        appearance. Returns the rids for SchedulerOutput.preempted_req_ids.
        """
        arr = batch.get("preempted_req_ids")
        if arr is None or len(arr) == 0:
            return set()
        prept = set()
        for u in arr:
            rid = self._u64_to_id.get(int(u))
            if rid is None:
                continue
            prept.add(rid)
            self._preempted.add(rid)
            self._announced[rid] = 0
            req = self._reqs.get(rid)
            if req is not None:
                req.num_computed_tokens = 0
        self._n_preempted_total += len(prept)
        if prept:
            _dbg(f"preempted={sorted(prept)} total={self._n_preempted_total}")
        return prept

    def _handle_soft_drops(self, current_ids: set) -> None:
        """A3.3 corollary: a request can be silently absent from a step's
        schedule WITHOUT going through the C++ preemption path — e.g. blocks
        are exhausted, no eligible eviction victim exists this step (every
        candidate has an in-flight placeholder), so admission simply defers
        it for one step; the request stays RUNNING in the C++ core with its
        blocks intact. vLLM's OWN worker does not distinguish this from a
        real preemption: gpu_model_runner._update_states looks up
        `all_token_ids[req_id]` for ANY request missing from a step's
        CachedRequestData once async scheduling is on (its own comment: "the
        request was either preempted and resumed later, OR was not scheduled
        in the previous step"). Mirror that generality here, or the worker
        KeyErrors the moment a soft-dropped request reappears (observed under
        KV-pressure storms: A100 pressure/async run, 2026-07-16).

        Unlike a true C++ preemption, num_computed_tokens is NOT reset here —
        the C++ side never touched it. Only the announced-block watermark
        resets, so the request's next appearance resends its FULL current
        block table (required for the worker's replace-not-append handling
        of a resumed_req_ids entry).
        """
        dropped = self._prev_batch_ids - current_ids
        for rid in dropped:
            if rid in self._preempted or rid not in self._reqs:
                continue
            # A soft-absent request (e.g. budget exhausted, phase decouple defer,
            # or no-eviction-victim KV pressure) stays RUNNING in C++ but misses
            # this step's req_ids. Do NOT add it to self._preempted (which would
            # arm the resumed contract and trigger a full all_token_ids resend).
            # Do NOT reset self._announced[rid] = 0 (its blocks were not freed).
            self._n_soft_drops_total += 1
        if dropped:
            _dbg(f"soft-dropped={sorted(dropped & set(self._reqs))} "
                 f"total={self._n_soft_drops_total}")
        self._prev_batch_ids = current_ids

    def _to_scheduler_output(self, batch) -> SchedulerOutput:
        preempted = self._handle_preempted(batch)
        n = int(batch.get("num_reqs", 0))
        req_u64 = batch.get("req_ids") if n > 0 else None
        current_ids = ({self._u64_to_id[int(req_u64[i])] for i in range(n)}
                       if n > 0 else set())
        self._handle_soft_drops(current_ids)
        if n == 0:
            return self._empty_output(preempted)

        req_u64 = batch["req_ids"]
        qsl = batch["query_start_loc"]
        seq_lens = batch["seq_lens"]
        block_table = batch["block_table"]

        num_scheduled = {}
        new_reqs = []
        cached_ids, cached_new_blocks, cached_ncomp, cached_nout = [], [], [], []
        resumed_ids: set[str] = set()
        resumed_all_tokens: dict[str, list] = {}
        _dbg_block_owner: dict[int, str] = {} if _TRACE else None

        for i in range(n):
            rid = self._u64_to_id[int(req_u64[i])]
            num_scheduled[rid] = int(qsl[i + 1] - qsl[i])
            nblk = max(1, -(-int(seq_lens[i]) // self._block_size))
            blk = [int(b) for b in block_table[i][:nblk]]
            if _TRACE:
                for b in blk:
                    prev_owner = _dbg_block_owner.get(b)
                    if prev_owner is not None and prev_owner != rid:
                        _dbg(f"BLOCK COLLISION block={b} claimed by both "
                             f"{prev_owner} and {rid} in the SAME batch!")
                    _dbg_block_owner[b] = rid
            if rid not in self._announced:          # NEW
                self._announced[rid] = nblk
                new_reqs.append(NewRequestData.from_request(self._reqs[rid], (blk,)))
            else:                                    # CACHED (running)
                prev = self._announced[rid]
                delta = blk[prev:nblk]
                # Always sync the announced watermark to the actual current block
                # table length. For soft-absent requests (missed >1 step), the
                # delta catches up any blocks allocated during the absence.
                self._announced[rid] = nblk
                req = self._reqs[rid]
                is_resumed = rid in self._preempted
                if is_resumed:                       # RESUMED after preemption
                    # Stock contract: resumed_req_ids + the full token list so
                    # the worker rebuilds its per-request state from scratch.
                    self._preempted.discard(rid)
                    resumed_ids.add(rid)
                    resumed_all_tokens[rid] = list(req.all_token_ids)
                    self._n_resumed_total += 1
                    _dbg(f"resumed={rid} total={self._n_resumed_total} "
                         f"len_all_tok={len(resumed_all_tokens[rid])} "
                         f"nout={req.num_output_tokens} ncomp={req.num_computed_tokens}")
                cached_ids.append(rid)
                cached_new_blocks.append((delta,) if delta else None)
                cached_ncomp.append(int(req.num_computed_tokens))
                if is_resumed:
                    # gpu_model_runner._update_states rebuilds output_token_ids
                    # as resumed_token_ids[-num_output_tokens:] straight from
                    # all_token_ids — which holds ONLY folded (confirmed)
                    # tokens. Reporting the placeholder-inflated count here
                    # (the non-resumed branch below) makes that slice run past
                    # what all_token_ids actually contains; Python's negative
                    # slice silently clamps instead of raising, so the worker
                    # ends up with a too-short output_token_ids and computes
                    # the wrong input position on the NEXT step — read as a
                    # garbage token id into the embedding table (observed:
                    # KV-pressure storm, device-side assert in
                    # vocab_parallel_embedding, A100 2026-07-16). A resumed
                    # entry's nout must match len(resumed_all_tokens) exactly.
                    cached_nout.append(int(req.num_output_tokens))
                else:
                    # Stock _make_cached_request_data reports nout + in-flight
                    # placeholders; a bare (stale) nout makes the async worker
                    # truncate the sampled tokens it is holding for this request.
                    cached_nout.append(
                        int(req.num_output_tokens)
                        + int(getattr(req, "num_output_placeholders", 0))
                    )

        cached = CachedRequestData(
            req_ids=cached_ids, resumed_req_ids=resumed_ids, new_token_ids=[],
            all_token_ids=resumed_all_tokens, new_block_ids=cached_new_blocks,
            num_computed_tokens=cached_ncomp, num_output_tokens=cached_nout,
        ) if cached_ids else CachedRequestData.make_empty()

        fin = self._finished_ids
        self._finished_ids = set()
        # num_common_prefix_blocks feeds vLLM v1's NATIVE cascade attention
        # (flash_attn.py: use_cascade = common_prefix_len > 0, ON by default).
        # We hardcode [0] because this scope runs the C++ EngineCore with
        # enable_caching=False (see __init__): caching OFF => the BlockManager
        # never dedups shared prefixes => batch["num_cascade_blocks"] is always 0
        # and NO physical blocks are shared across requests. Reporting >0 here
        # would point vLLM's cascade kernel at non-shared blocks (WRONG output).
        # vLLM already does shared-prefix cascade natively under its DEFAULT
        # scheduler, so porting TND's paged_attention_cascade op into a vLLM
        # attention backend is redundant -> NO-GO (D-033).
        # To let vLLM's cascade fire UNDER TndScheduler (only meaningful once
        # caching is enabled for this path): set num_common_prefix_blocks=
        # [int(batch.get("num_cascade_blocks", 0))] (single element = our one KV
        # group) AND first validate on GPU that TND's shared blocks are the SAME
        # physical vLLM blocks + byte-exact parity holds. Tracked P2, GPU-gated.
        return SchedulerOutput(
            scheduled_new_reqs=new_reqs, scheduled_cached_reqs=cached,
            num_scheduled_tokens=num_scheduled,
            total_num_scheduled_tokens=int(sum(num_scheduled.values())),
            scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0], preempted_req_ids=preempted,  # A3.3
            finished_req_ids=fin, free_encoder_mm_hashes=[], new_block_ids_to_zero=None,
        )

    # ---- counts / status --------------------------------------------------
    def get_num_unfinished_requests(self) -> int:
        return self._core.num_running() + self._core.num_waiting()

    def has_finished_requests(self) -> bool:
        return bool(self._finished_ids)  # live, not sticky (else busy-loop)

    def get_request_counts(self):
        return (self._core.num_running(), self._core.num_waiting())

    # ---- no-ops (out of scope) --------------------------------------------
    def get_grammar_bitmask(self, scheduler_output):
        return None

    def update_draft_token_ids(self, draft_token_ids):
        pass

    def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
        pass

    def reset_encoder_cache(self):
        pass

    def make_stats(self, *a, **k):
        return None

    def shutdown(self):
        self._core = None

    # ---- gaps -------------------------------------------------------------
    @property
    def pause_state(self) -> PauseState:
        return self._pause

    def set_pause_state(self, pause_state: PauseState) -> None:
        self._pause = pause_state

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        return self._core.reset_prefix_cache()

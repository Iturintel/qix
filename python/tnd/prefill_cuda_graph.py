"""L1-C Phase A — prefill CUDA-graph runner.

Captures the **single-row prefill forward + greedy argmax** as a CUDA graph
bucketed by sequence length. Replay collapses the prefill CPU enqueue from
~3-5 ms (Python iteration through 28 transformer layers) to one
``cudaGraphLaunch`` call (~10 μs), restoring genuine overlap with the decode
graph replay on the main stream for L1-C dual-stream operation.

See ``docs/plans/2026-06-21_l1c_prefill_cuda_graph.md`` for the design.

This runner is OPT-IN — instantiated only by ``GenerationModelRunner.__init__``
when ``TND_OVERLAP_MODE=1`` AND CUDA graphs are enabled AND the model has a
``FlashInferPrefillRunner`` attached. Construction failures log + return None;
``_forward_overlap`` falls back to the existing eager side-stream prefill in
that case (functional parity with the MVP).

Phase 1 scope (this file):
    * Single-row prefill (``num_prefills=1``).
    * Greedy argmax (matches the decode runner's ``_forward_and_sample``
      greedy path; sampling cohort captures are a follow-on).
    * Standard (non-MLA) attention. ``_forward_overlap`` already gates L1-C
      off when MLA is active.

Out of scope (future phases):
    * Multi-row prefill graphs (bucket by total prefill tokens) — rare in
      the current scheduler.
    * Sampling cohort variants — mirror ``_capture_sampling`` from the
      decode runner.
    * MLA prefill capture.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from tnd import _cuda_ops as _cops
from tnd.cuda_graph import _cuda_graph_buffers_available, _rope_cache_len
from tnd.graph_pool import warmup_stream
from tnd.kv_cache import PagedKVCache

if TYPE_CHECKING:
    from tnd.flashinfer_attention import FlashInferPrefillRunner


logger = logging.getLogger(__name__)


# Default seq_len buckets. The smallest bucket should exceed
# _FLASHINFER_MIN_SEQ_LEN (384) so FlashInfer paged-prefill is chosen during
# capture; the largest matches typical 2k context. Workloads with prefills
# below the smallest bucket are routed to eager (caller's fallback).
_DEFAULT_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 2048)

# The FI prefill workspace size — large enough for the largest bucket. The
# top-level prefill runner is allocated with the same sizing under
# TND_OVERLAP_MODE=1 (see model_runner_base.py); we share it across all
# per-bucket runners since only one bucket replays per step (single-row
# dispatch) — no concurrent workspace contention.
_FI_PREFILL_WORKSPACE_MB = 512  # ample for in=2048 single-row prefill


def _sticky_fault(e: BaseException) -> str:
    """The CUDA device fault named in ``e`` (illegal access, launch failure, ...), or "" for an
    error that leaves the context usable. Out of memory is not one here: a bucket that does not
    fit falls back to eager prefill, as before."""
    from tnd.flashinfer_toolchain import device_fault
    fault = device_fault(str(e))
    return "" if fault in ("", "out of memory") else fault


class PrefillCUDAGraphRunner:
    """Per-bucket prefill CUDA-graph runner for L1-C dual-stream operation.

    See module docstring + design doc for context.
    """

    # -----------------------------------------------------------------
    # Construction
    # -----------------------------------------------------------------

    def __init__(
        self,
        model: nn.Module,
        kv_cache: PagedKVCache,
        max_blocks_per_seq: int,
        vocab_size: int,
        device: str = "cuda",
        seq_len_buckets: tuple[int, ...] = _DEFAULT_BUCKETS,
        flashinfer_prefill_template: "FlashInferPrefillRunner | None" = None,
        eos_token_ids: int | list[int] | None = None,
        graph_pool: int | None = None,
    ):
        if not _cuda_graph_buffers_available():
            raise RuntimeError(
                "torch.classes.tnd_paged.CUDAGraphBuffers not found — cannot "
                "build the prefill CUDA-graph runner (the same C++ static-buffer "
                "class the decode runner uses)."
            )
        if flashinfer_prefill_template is None:
            raise RuntimeError(
                "PrefillCUDAGraphRunner requires a FlashInfer prefill template "
                "(``kv_cache._flashinfer_prefill_runner``). The standard "
                "paged-prefill path is the only one currently graphed."
            )

        if getattr(flashinfer_prefill_template, "_kv_dtype", None) is torch.float8_e4m3fn:
            raise RuntimeError(
                "PrefillCUDAGraphRunner: fp8 KV is not graphed. run() bakes the scalar "
                "k/v scales at capture and nothing recaptures on update_scales "
                "(GenerationModelRunner skips this runner under fp8 KV)."
            )

        self.model = model
        self.kv_cache = kv_cache
        self.max_blocks_per_seq = max_blocks_per_seq
        self.vocab_size = vocab_size
        self.device = device

        # Filter + sort buckets; max bucket caps at max_blocks_per_seq*block_size
        # so positions don't exceed the captured page table coverage.
        cap = max_blocks_per_seq * kv_cache.block_size
        bset = sorted({b for b in seq_len_buckets if b <= cap})
        if not bset:
            raise RuntimeError(
                f"No prefill buckets <= per-seq cap {cap}; seq_len_buckets="
                f"{seq_len_buckets!r}, max_blocks_per_seq={max_blocks_per_seq}, "
                f"block_size={kv_cache.block_size}."
            )
        self._all_buckets = tuple(bset)
        # Buckets that capture successfully — populated by capture_all().
        self._buckets: list[int] = []

        # RoPE position seed clamp (Phase 0 fix; see CUDAGraphRunner).
        self._rope_cache_len = _rope_cache_len(model)

        # Per-bucket FI prefill runners share ONE workspace (single-row,
        # single bucket per step → no concurrent use).
        from tnd.flashinfer_attention import FlashInferPrefillRunner
        t = flashinfer_prefill_template
        ws_bytes = _FI_PREFILL_WORKSPACE_MB * 1024 * 1024
        self._fi_shared_workspace = torch.zeros(
            ws_bytes, dtype=torch.uint8, device=device,
        )
        self._fi_prefill_template = t
        self._fi_prefill_runners: dict[int, "FlashInferPrefillRunner"] = {}

        # Buffers: reuse the C++ CUDAGraphBuffers class (already sized for
        # max_batch_size + max_blocks_per_seq). We only use rows [:max_bucket]
        # of the per-token arrays; row [0:1] of the block_table.
        # max_batch_size for these buffers == max bucket (we only need one
        # row's worth of tokens up to max_bucket).
        max_bucket = self._all_buckets[-1]
        self._buffers = _cops.make_graph_buffers(
            max_bucket,  # max_batch_size dim — we use as "max prefill tokens"
            max_blocks_per_seq,
            kv_cache.block_size,
            vocab_size,
        )

        # int32 views from the C++ buffers (stable across replays).
        self._i32_token_ids = self._buffers.token_ids()
        self._i32_positions = self._buffers.positions()
        self._i32_slot_mapping = self._buffers.slot_mapping()
        self._i32_block_table = self._buffers.block_table()
        self._i32_seq_lens = self._buffers.seq_lens()
        self._i32_query_start_loc = self._buffers.query_start_loc()
        self._i32_sample_indices = self._buffers.sample_indices()

        # int64 mirrors (model.embed wants int64). For prefill, num_tokens=bucket,
        # but per-row arrays (block_table, seq_lens, sample_indices) are length 1.
        self._long_token_ids = torch.zeros(max_bucket, dtype=torch.long, device=device)
        self._long_positions = torch.zeros(max_bucket, dtype=torch.long, device=device)
        self._long_slot_mapping = torch.zeros(max_bucket, dtype=torch.long, device=device)
        self._long_block_table = torch.zeros(
            1, max_blocks_per_seq, dtype=torch.long, device=device,
        )
        self._long_seq_lens = torch.zeros(1, dtype=torch.long, device=device)
        self._long_query_start_loc = torch.zeros(2, dtype=torch.long, device=device)

        # Static outputs (length 1 — single sampled token + finished flag).
        self._static_next_tokens = torch.zeros(1, dtype=torch.int32, device=device)
        self._static_finished_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        # Dynamic sample index — written by run() before each replay so the
        # captured graph samples from the row's REAL last query position
        # (``seq_len - 1``), not the bucket's last padded slot. Without this,
        # the graph would only be useful when seq_len == bucket exactly,
        # which almost never happens in practice. ``index_select`` over a
        # static-address index buffer is CUDA-graph capturable.
        self._sample_pos = torch.zeros(1, dtype=torch.long, device=device)

        # EOS constant.
        if eos_token_ids is None:
            eos_list: list[int] = []
        elif isinstance(eos_token_ids, int):
            eos_list = [int(eos_token_ids)]
        else:
            eos_list = [int(x) for x in eos_token_ids]
        self._eos_ids_const = torch.tensor(
            eos_list if eos_list else [-1], dtype=torch.int32, device=device,
        )
        self._has_eos = len(eos_list) > 0

        # Graph memory pool. Share with the decode runner's pool when given
        # (lets the two pre-capture-warmed pools share their allocations).
        # When None we allocate a new pool — same effect, just more memory.
        self._pool = (
            graph_pool if graph_pool is not None
            else torch.cuda.graph_pool_handle()
        )
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}

    @property
    def buckets(self) -> tuple[int, ...]:
        """Buckets that captured successfully. Populated after capture_all()."""
        return tuple(self._buckets)

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _build_fi_prefill_runner(self, bucket: int) -> "FlashInferPrefillRunner":
        """Construct (or reuse) a graph-mode FI prefill runner for this bucket."""
        if bucket in self._fi_prefill_runners:
            return self._fi_prefill_runners[bucket]
        from tnd.flashinfer_attention import FlashInferPrefillRunner
        t = self._fi_prefill_template
        runner = FlashInferPrefillRunner(
            max_num_seqs=1,  # single-row prefill
            max_blocks_per_seq=self.max_blocks_per_seq,
            page_size=t.page_size,
            num_qo_heads=t.num_qo_heads,
            num_kv_heads=t.num_kv_heads,
            head_dim=t.head_dim,
            dtype=t.dtype,
            device=self.device,
            enable_cuda_graph=True,
            shared_workspace=self._fi_shared_workspace,
            kv_dtype=t._kv_dtype,
        )
        self._fi_prefill_runners[bucket] = runner
        return runner

    def _cast_i32_to_i64(self, bucket: int) -> None:
        """Copy int32 GPU buffers into int64 mirrors (pre-graph, eager).

        ``bucket`` here = number of prefill query tokens (the row's seq_len).
        ``block_table``/``seq_lens``/``query_start_loc`` are per-row, fixed.
        """
        self._long_token_ids[:bucket].copy_(self._i32_token_ids[:bucket])
        self._long_positions[:bucket].copy_(self._i32_positions[:bucket])
        self._long_slot_mapping[:bucket].copy_(self._i32_slot_mapping[:bucket])
        self._long_block_table[:1].copy_(self._i32_block_table[:1])
        self._long_seq_lens[:1].copy_(self._i32_seq_lens[:1])
        self._long_query_start_loc[:2].copy_(self._i32_query_start_loc[:2])

    @torch.inference_mode()
    def _forward_and_sample(self, bucket: int) -> None:
        """Captured body: full-row forward + greedy argmax on the row's REAL
        last query position (``seq_len - 1``), read from the dynamic
        ``self._sample_pos`` static-address buffer. Writes ``_static_next_tokens[0]``
        and ``_static_finished_i32[0]``.

        Layout (capture time):
          * num_tokens = bucket (the captured row's full padded length)
          * num_decodes = 0, num_prefills = 1
          * sample position = self._sample_pos[0] (long, written by run() at
            replay time so the graph adapts to any seq_len <= bucket).
        """
        token_ids = self._long_token_ids[:bucket]
        positions = self._long_positions[:bucket]
        slot_mapping = self._long_slot_mapping[:bucket]
        block_table = self._long_block_table[:1]
        seq_lens = self._long_seq_lens[:1]
        query_start_loc = self._long_query_start_loc[:2]
        _, hidden_states = self.model(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=0,
            num_prefills=1,
            max_seq_len=bucket,
            skip_lm_head=True,
        )

        # Sample from the row's REAL last query position — index_select with
        # a static-address index buffer IS graph-capturable, so replay can
        # adjust the sampled position to ``seq_len - 1`` without recapture.
        # Without this, the graph would bake in ``logits[bucket - 1]`` which
        # is a PADDED position for any seq_len < bucket (wrong token).
        last_hidden_state = hidden_states.index_select(0, self._sample_pos)
        # compute_logits, never lm_head directly: under TP the head is this
        # rank's vocab column shard, so the all-gather (and the pad-column
        # trim) live in compute_logits. Calling the module here would sample
        # from [1, V/N] and produce a wrong token id on every rank.
        last_logits = self.model.compute_logits(last_hidden_state)
        next_tokens = last_logits.argmax(dim=-1).to(torch.int32)  # [1] int32

        if self._has_eos:
            finished = (
                next_tokens.unsqueeze(1) == self._eos_ids_const.unsqueeze(0)
            ).any(dim=1)
        else:
            finished = torch.zeros(1, dtype=torch.bool, device=self.device)

        self._static_next_tokens[:1].copy_(next_tokens)
        self._static_finished_i32[:1].copy_(finished.to(torch.int32))

    @torch.inference_mode()
    def _capture_bucket(self, bucket: int) -> None:
        """Warmup + capture a CUDA graph for this seq_len bucket."""
        logger.info("Capturing prefill CUDA graph for seq_len=%d", bucket)

        # Build the per-bucket FI prefill runner BEFORE seeding (its
        # workspace is shared; .prepare() runs the wrapper's plan() to
        # configure the CSR for this seq_len).
        runner = self._build_fi_prefill_runner(bucket)

        token_ids = self._long_token_ids[:bucket]
        positions = self._long_positions[:bucket]
        slot_mapping = self._long_slot_mapping[:bucket]
        block_table = self._long_block_table[:1]
        seq_lens = self._long_seq_lens[:1]
        query_start_loc = self._long_query_start_loc[:2]

        # Capture seed: positions [0..bucket-1] clamped against RoPE cache.
        # seq_lens = [bucket] (this row's full context for plan() sizing).
        # block_table fills with 0 (block 0 = valid placeholder during capture).
        # slot_mapping = -1 → reshape_and_cache is a no-op during capture
        # (the slot<0 guard prevents block-0 KV corruption — the v36 fix).
        with torch.no_grad():
            seed_pos = bucket - 1
            if self._rope_cache_len is not None:
                seed_pos = min(seed_pos, self._rope_cache_len - 1)
            seed_pos = max(seed_pos, 0)

            token_ids.fill_(1)
            # Use a ramp for positions (0..bucket-1 clamped) so RoPE indexes
            # validly across all positions in the bucket.
            positions.copy_(
                torch.arange(bucket, device=self.device, dtype=torch.long)
                .clamp(max=seed_pos)
            )
            slot_mapping.fill_(-1)
            block_table.fill_(0)
            seq_lens.fill_(bucket)
            query_start_loc.copy_(
                torch.tensor([0, bucket], device=self.device, dtype=torch.long)
            )

        # qo_indptr: single-row prefill of `bucket` query tokens → [0, bucket].
        # The captured graph is locked to this shape; runtime replay also passes
        # [0, bucket] so the wrapper's CSR matches the captured kernel's plan.
        # Real-row queries [seq_len:bucket] are padded (slot_mapping=-1, no-op
        # KV write); the model still computes their logits but we never sample
        # from them (``self._sample_pos`` points at ``seq_len - 1``).
        bt_i32 = block_table.to(torch.int32)
        sl_i32 = seq_lens.to(torch.int32)
        qo_indptr = torch.tensor(
            [0, bucket], dtype=torch.int32, device=self.device,
        )
        runner.prepare(bt_i32, sl_i32, qo_indptr)

        # Swap kv_cache._flashinfer_prefill_runner → bucket runner so the
        # model's attention layer routes through it during capture.
        original_runner = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        try:
            stream = warmup_stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample(bucket)
            torch.cuda.current_stream(device=self.device).wait_stream(stream)
            torch.cuda.synchronize(device=self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                self._forward_and_sample(bucket)

            self._graphs[bucket] = graph
        finally:
            self.kv_cache._flashinfer_prefill_runner = original_runner
            runner._plan_valid = False

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def capture_all(self, barrier=None) -> None:
        """Pre-capture all buckets. Failures are logged + skipped (graceful
        degradation — fallback to eager prefill for that seq_len).

        ``barrier(bucket)`` mirrors ``CUDAGraphRunner.capture_all``: under TP it
        is the host all-ranks barrier, called after each bucket so no rank races
        ahead into the next capture's collectives. ``None`` (single-process) is
        byte-identical to the pre-TP loop.
        """
        # Reverse order (large → small) so the graph pool stays compact.
        for bucket in reversed(self._all_buckets):
            try:
                self._capture_bucket(bucket)
                self._buckets.append(bucket)
                if barrier is not None:
                    barrier(bucket)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                fault = _sticky_fault(e)
                if fault:
                    # An illegal access or a launch failure leaves the CUDA context unusable:
                    # every later launch fails with it. Falling back to eager here moved the
                    # failure to an unrelated step (`price_mixed_routes`).
                    raise RuntimeError(
                        f"PrefillCUDAGraphRunner: capture of seq_len={bucket} hit a CUDA "
                        f"device fault ({fault}); the CUDA context is unusable, so the start "
                        f"stops here: {e}") from e
                logger.warning(
                    "Prefill graph capture failed for seq_len=%d (%s); "
                    "this bucket will fall back to eager prefill on the "
                    "side stream.", bucket, e,
                )
        # Sort ascending for `_pick_bucket` linear search.
        self._buckets.sort()
        if not self._buckets:
            raise RuntimeError(
                "PrefillCUDAGraphRunner: all bucket captures failed; "
                "no prefill graphs available."
            )

    def footprint(self) -> tuple[int, int]:
        """(reserved, allocated) bytes this runner holds on the GPU: its private graph pool's
        segments and its shared FlashInfer workspace. The C++ graph buffers are not in the
        caching allocator and are not counted (tens of MiB). `GenerationModelRunner.
        _measure_memory` keeps the probe's runner alive past the probe and counts
        this back into what the probe measured."""
        pool = tuple(self._pool) if isinstance(self._pool, (tuple, list)) else self._pool
        reserved = allocated = 0
        for seg in torch.cuda.memory_snapshot():
            sid = seg.get("segment_pool_id")
            if (tuple(sid) if isinstance(sid, (tuple, list)) else sid) != pool:
                continue
            reserved += int(seg.get("total_size", 0))
            allocated += int(seg.get("allocated_size", 0))
        ws = int(self._fi_shared_workspace.numel() * self._fi_shared_workspace.element_size())
        return reserved + ws, allocated + ws

    def _pick_bucket(self, seq_len: int) -> int | None:
        """Smallest captured bucket >= seq_len. None if seq_len exceeds max."""
        for b in self._buckets:
            if b >= seq_len:
                return b
        return None

    @torch.inference_mode()
    def run(
        self,
        token_ids_cpu: np.ndarray,        # [seq_len] int32
        positions_cpu: np.ndarray,        # [seq_len] int32
        slot_mapping_cpu: np.ndarray,     # [seq_len] int32
        block_table_cpu: np.ndarray,      # [1, max_blocks_per_seq] int32
        seq_len: int,
        ignore_eos: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Replay the appropriate bucket's captured graph.

        Returns ``(next_tok GPU int32[1], finished GPU bool[1])`` or ``None``
        when the captured graph cannot serve the request and the caller must
        fall back to eager prefill on the side stream. ``None`` is returned if
        either:
          * ``seq_len`` exceeds the largest captured bucket, or
          * the request carries a cached prefix (``len(token_ids) != seq_len``).
            The graph is hardwired for a FRESH full prefill — it copies
            ``token_ids[:seq_len]`` into a ``seq_len``-sized buffer and aligns
            FlashInfer for ``query_tokens == context_len``. A cached-prefix row
            feeds only the uncached query suffix (``len(token_ids) < seq_len``),
            so replaying the graph would copy a short source into a long dest
            (RuntimeError) and mis-align attention. The caller's gate already
            screens these out; this is a defensive backstop.
        """
        bucket = self._pick_bucket(seq_len)
        if bucket is None:
            return None
        # Defensive: the captured graph assumes a fresh full prefill where the
        # query buffer spans the whole context. A cached-prefix row supplies
        # only the query suffix — bail to eager rather than copy-overflow.
        if int(np.asarray(token_ids_cpu).shape[0]) != seq_len:
            return None

        # Populate the static int32 buffers from the caller's CPU arrays.
        # The actual row is `seq_len` long; bucket >= seq_len. We pad the
        # tail [seq_len:bucket] of token_ids/positions/slot_mapping with
        # safe no-op values:
        #   * token_ids: 0 (any valid token — model.embed will run but its
        #     output won't be sampled since we read logits[seq_len-1], not
        #     logits[bucket-1]).
        #   * positions: 0 (anything in [0, rope_cache_len) is fine).
        #   * slot_mapping: -1 (reshape_and_cache no-op via the slot<0 guard).
        # block_table / seq_lens are per-row (length 1) — used as-is.
        i32_tok = self._i32_token_ids
        i32_pos = self._i32_positions
        i32_slot = self._i32_slot_mapping
        i32_bt = self._i32_block_table
        i32_sl = self._i32_seq_lens
        i32_qsl = self._i32_query_start_loc

        # Stage from numpy → GPU int32 (non-blocking on the current stream).
        # Slices of length `seq_len`; tail padded.
        src_tok = torch.from_numpy(np.ascontiguousarray(token_ids_cpu[:seq_len]))
        src_pos = torch.from_numpy(np.ascontiguousarray(positions_cpu[:seq_len]))
        src_slot = torch.from_numpy(np.ascontiguousarray(slot_mapping_cpu[:seq_len]))
        src_bt = torch.from_numpy(np.ascontiguousarray(block_table_cpu[:1]))
        i32_tok[:seq_len].copy_(src_tok.to(self.device, dtype=torch.int32, non_blocking=True))
        i32_pos[:seq_len].copy_(src_pos.to(self.device, dtype=torch.int32, non_blocking=True))
        i32_slot[:seq_len].copy_(src_slot.to(self.device, dtype=torch.int32, non_blocking=True))
        i32_bt[:1].copy_(src_bt.to(self.device, dtype=torch.int32, non_blocking=True))
        # Pad tail of per-token arrays to keep captured kernels happy.
        if seq_len < bucket:
            i32_tok[seq_len:bucket].fill_(0)
            i32_pos[seq_len:bucket].fill_(0)
            i32_slot[seq_len:bucket].fill_(-1)  # slot<0 guard → no-op KV write
        # seq_lens[0] = bucket (NOT seq_len): Because FlashInfer prefill uses
        # causal end-alignment, we must pass the bucket size to plan/prepare so
        # query row i aligns to i + 1. Real queries [0:seq_len] only attend
        # to the first seq_len slots (which are the real ones written to KV cache);
        # padded queries attend past it but are never sampled. Setting this to
        # seq_len shifts the alignment to seq_len - bucket + i + 1, which misses
        # the tail or goes negative.
        i32_sl[:1].fill_(bucket)
        # query_start_loc = [0, bucket] (captured graph reads this fixed range;
        # the model computes over the full bucket of queries).
        i32_qsl[0] = 0
        i32_qsl[1] = bucket

        # Cast to int64 mirrors (the model's embed wants long).
        self._cast_i32_to_i64(bucket)

        # DYNAMIC SAMPLE INDEX: point at the row's last REAL query position
        # (``seq_len - 1``). Written to a static-address tensor that the
        # captured graph's ``index_select`` reads at replay time. This is
        # what lets ONE captured graph per bucket serve ANY seq_len <= bucket.
        self._sample_pos.fill_(seq_len - 1)

        # Re-prepare the FI prefill runner with the real (block_table, seq_lens)
        # for this step. The wrapper's CSR is rewritten into its persistent
        # buffers; the captured kernel reads from those buffers at the same
        # addresses (so attention sees the row's real context, not the
        # bucket's padded length).
        runner = self._fi_prefill_runners[bucket]
        bt_i32 = self._i32_block_table[:1]
        sl_i32 = self._i32_seq_lens[:1]
        # qo_indptr=[0, bucket] (NOT seq_len): the captured graph was traced
        # with this query-count, and the wrapper's plan() needs the same shape
        # at replay. Padded queries [seq_len:bucket] compute logits but are
        # not sampled (``_sample_pos`` targets ``seq_len - 1``). Attention
        # over the row's REAL KV context is controlled by seq_lens=[seq_len].
        qo_indptr = torch.tensor(
            [0, bucket], dtype=torch.int32, device=self.device,
        )
        runner.prepare(bt_i32, sl_i32, qo_indptr)
        # Swap the kv_cache runner pointer for the duration of replay.
        original_runner = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        try:
            self._graphs[bucket].replay()
        finally:
            self.kv_cache._flashinfer_prefill_runner = original_runner
            runner._plan_valid = False

        if ignore_eos:
            self._static_finished_i32.zero_()

        # Return views into the static outputs (caller must copy / consume
        # before the next replay overwrites them).
        return (
            self._static_next_tokens[:1].clone(),
            self._static_finished_i32[:1].to(torch.bool),
        )

"""The prompt CUDA graph: the prompt half of a mixed step as one graph replay (plan W2.5).

`PrefillCUDAGraphRunner` captures the forward of the prompt rows plus a greedy argmax, one graph
per **token bucket** (the total prompt tokens of the step, rounded up). A replay costs one
``cudaGraphLaunch`` instead of the host launching every kernel of every layer: run
(1x H200, Qwen3.6-35B-A3B) logged 131.8 ms of host launch per mixed step against
167.4 ms of GPU time, with all 24,992 mixed steps eager.

**Row layout.** Every graph has ``max_rows + 1`` rows:

- the real rows of the step, first (up to ``max_rows``);
- zero-length filler rows, so the row count is the same at every replay;
- one pad row last, which owns the bucket's unused tokens (token 0, position 0,
  ``slot_mapping`` -1: no KV write). Its KV context is its own length, on pages that all name
  block 0, so its attention reads valid memory. Its outputs are never read.

A real row may start past position 0: a later chunk of a long prompt, or a prompt after a
prefix-cache hit. Each row's context length is a replay input (``seq_lens``), and FlashInfer's
plan runs before each replay with the replay's host lengths (`FlashInferPrefillRunner.
_prepare_graph_from_host`), so no tensor shape depends on it.

**Inputs.** One static int64 device block holds every input (`_StaticInputs`). Each replay packs
it on the host in one of two pinned copies, used in turn, and uploads it with one non-blocking
copy. A model that keeps per-request state reads the row layout from ``model.prompt_graph_rows``
(set around the warm-up and capture forwards) and saves the state of rows that continue one
before each replay (``model.before_prompt_graph``, Qwen3.5/3.6).

**Auto-configuration.** The token buckets are a ladder from the step's prompt-token budget
(`prompt_graph_buckets`); the row count comes from the engine's prompt-row cap, else
`PROMPT_GRAPH_ROWS`. The FlashInfer workspace is priced from the rows, the context and the top
bucket (`tnd.config._fi_workspace_bytes`). The graph pool is captured during the memory probe,
so the probe measures it before the KV pool is sized.

Not graphed: fp8 KV (the k/v scales are baked at capture), models that plan their own attention
(the runner is built only with a FlashInfer prefill template).
"""
from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from tnd.cuda_graph import _rope_cache_len
from tnd.graph_pool import warmup_stream
from tnd.kv_cache import PagedKVCache

if TYPE_CHECKING:
    from tnd.flashinfer_attention import FlashInferPrefillRunner


logger = logging.getLogger(__name__)


#: Real prompt rows one prompt graph takes when the engine sets no prompt-row cap
#: (``max_prefill_seqs`` 0). UNMEASURED: the eager reason ``rows_past_bucket`` counts the mixed
#: steps that carried more rows (plan W2.5).
PROMPT_GRAPH_ROWS = 4
#: Each token bucket is this fraction of the next larger one. UNMEASURED (plan W2.5): a smaller
#: ratio captures fewer graphs, a larger one pads fewer tokens.
PROMPT_GRAPH_RATIO = 0.75
#: The smallest bucket is the top bucket divided by this. UNMEASURED (plan W2.5).
PROMPT_GRAPH_FLOOR_DIV = 16
#: Buckets below the top are multiples of this: the delta-rule chunk of the Qwen3.5/3.6 linear
#: layers (`tnd.models.qwen3_x_moe.DELTA_CHUNK`), so a bucket never ends in a short chunk.
PROMPT_GRAPH_ALIGN = 64


def prompt_graph_buckets(top: int, cap: int) -> tuple[int, ...]:
    """The token buckets of the prompt graph: ``top`` (the most prompt tokens one step carries,
    `ModelRunnerBase._probe_rows`), then each bucket `PROMPT_GRAPH_RATIO` of the next, rounded
    up to `PROMPT_GRAPH_ALIGN`, down to ``top / PROMPT_GRAPH_FLOOR_DIV``. ``cap`` is the most
    tokens one row's page table can cover; no bucket exceeds it (the pad row needs a page per
    ``page_size`` tokens). 8,192 gives 11 buckets: 512, 640, 832, 1,152, 1,472, 1,984, 2,624,
    3,456, 4,608, 6,144, 8,192."""
    top = min(int(top), int(cap))
    if top <= 0:
        return ()
    align = PROMPT_GRAPH_ALIGN

    def up(x: float) -> int:
        return min(top, max(align, int(math.ceil(x / align)) * align))

    floor = up(top / PROMPT_GRAPH_FLOOR_DIV)
    out = {top, floor}
    b = top * PROMPT_GRAPH_RATIO
    while b > floor:
        out.add(up(b))
        b *= PROMPT_GRAPH_RATIO
    return tuple(sorted(out))


def _sticky_fault(e: BaseException) -> str:
    """The CUDA device fault named in ``e`` (illegal access, launch failure, ...), or "" for an
    error that leaves the context usable. Out of memory is not one here: a bucket that does not
    fit falls back to eager prefill, as before."""
    from tnd.flashinfer_toolchain import device_fault
    fault = device_fault(str(e))
    return "" if fault in ("", "out of memory") else fault


class _StaticInputs:
    """Every input of the prompt graph in one int64 block, ``[tokens | positions | slots |
    block table | seq_lens | query_start_loc | sample rows]``, sized for the top bucket. The
    device block is what the captured graph reads; ``views`` slices it. Two pinned host copies
    are packed in turn, so the host never writes a copy the previous upload may still read."""

    def __init__(self, top: int, rows: int, max_blocks: int, device):
        self.top, self.rows, self.max_blocks = int(top), int(rows), int(max_blocks)
        g = self.rows + 1
        self.sizes = (self.top, self.top, self.top, g * self.max_blocks, g, g + 1, self.rows)
        n = sum(self.sizes)
        self.device_block = torch.zeros(n, dtype=torch.int64, device=device)
        pin = torch.device(device).type == "cuda"
        self.host = [torch.zeros(n, dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        # The upload that last read each host copy. Packing a copy waits for its event: on the
        # async step loop the host can run two steps ahead of the device.
        self._read = [torch.cuda.Event() if pin else None for _ in range(2)]
        self._turn = 0
        self.views = self._split(self.device_block)

    def _split(self, block: torch.Tensor):
        tok, pos, slot, bt, sl, qsl, sample = block.split(self.sizes)
        return tok, pos, slot, bt.view(self.rows + 1, self.max_blocks), sl, qsl, sample

    def pack(self, bucket: int, token_ids, positions, slot_mapping, block_table, seq_lens,
             query_start_loc, page_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Pack one step's real rows (host arrays) into the next pinned copy and upload it.
        Returns the graph's host ``(seq_lens, qo_indptr)`` for FlashInfer's plan."""
        turn = self._turn
        self._turn ^= 1
        host = self.host[turn]
        if self._read[turn] is not None:
            self._read[turn].synchronize()
        tok, pos, slot, bt, sl, qsl, sample = (v.numpy() for v in self._split(host))
        qsl_r = np.asarray(query_start_loc, dtype=np.int64).reshape(-1)
        n, real = qsl_r.shape[0] - 1, int(qsl_r[-1])
        tok[:real], pos[:real], slot[:real] = token_ids[:real], positions[:real], \
            slot_mapping[:real]
        tok[real:bucket], pos[real:bucket], slot[real:bucket] = 0, 0, -1
        g = self.rows + 1
        pad = bucket - real
        bt[:] = 0
        width = min(self.max_blocks, np.asarray(block_table).shape[1])
        bt[:n, :width] = np.asarray(block_table)[:n, :width]
        sl[:] = 0
        sl[:n] = np.asarray(seq_lens, dtype=np.int64)[:n]
        sl[g - 1] = pad                       # the pad row attends to its own pages (block 0)
        qsl[:n + 1] = qsl_r
        qsl[n + 1:] = real
        qsl[g] = bucket
        sample[:] = 0
        sample[:n] = qsl_r[1:] - 1
        self.device_block.copy_(host, non_blocking=True)
        if self._read[turn] is not None:
            self._read[turn].record()
        qo = qsl[:g + 1].astype(np.int32)
        return sl.astype(np.int32), qo


class PrefillCUDAGraphRunner:
    """The prompt CUDA graph, one graph per token bucket (module docstring)."""

    def __init__(
        self,
        model: nn.Module,
        kv_cache: PagedKVCache,
        max_blocks_per_seq: int,
        vocab_size: int,
        device: str = "cuda",
        top_tokens: int = 0,
        max_rows: int = PROMPT_GRAPH_ROWS,
        flashinfer_prefill_template: "FlashInferPrefillRunner | None" = None,
        eos_token_ids: int | list[int] | None = None,
        graph_pool: int | None = None,
        token_buckets: tuple[int, ...] | None = None,
    ):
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
        if int(max_rows) < 1:
            raise ValueError(f"PrefillCUDAGraphRunner: max_rows must be >= 1, got {max_rows}")

        self.model = model
        self.kv_cache = kv_cache
        self.max_blocks_per_seq = max_blocks_per_seq
        self.vocab_size = vocab_size
        self.device = device
        self.max_rows = int(max_rows)
        self.page_size = int(kv_cache.block_size)

        # A bucket never exceeds one row's page table: the pad row may own every token.
        cap = max_blocks_per_seq * kv_cache.block_size
        ladder = token_buckets if token_buckets is not None else prompt_graph_buckets(
            int(top_tokens) or cap, cap)
        bset = sorted({int(b) for b in ladder if 0 < int(b) <= cap})
        if not bset:
            raise RuntimeError(
                f"No prompt graph buckets <= per-row cap {cap}; buckets={ladder!r}, "
                f"top_tokens={top_tokens}, max_blocks_per_seq={max_blocks_per_seq}, "
                f"block_size={kv_cache.block_size}.")
        self._all_buckets = tuple(bset)
        # Buckets that capture successfully, ascending — populated by capture_all().
        self._buckets: list[int] = []

        self._rope_cache_len = _rope_cache_len(model)

        # One FlashInfer workspace for every bucket's wrapper: one bucket replays per step.
        # Priced like the engine's own prompt workspace: by rows x pages and by the top bucket's
        # query tokens (`_fi_workspace_bytes`).
        from tnd.config import _fi_workspace_bytes
        self._fi_shared_workspace = torch.zeros(
            _fi_workspace_bytes(self.max_rows + 1, max_blocks_per_seq, self._all_buckets[-1]),
            dtype=torch.uint8, device=device)
        self._fi_prefill_template = flashinfer_prefill_template
        self._fi_prefill_runners: dict[int, "FlashInferPrefillRunner"] = {}

        self._inputs = _StaticInputs(self._all_buckets[-1], self.max_rows, max_blocks_per_seq,
                                     device)

        # Static outputs, one entry per real row. Filler rows sample token 0's logits; their
        # entries are never read.
        self._static_next_tokens = torch.zeros(self.max_rows, dtype=torch.int32, device=device)
        self._static_finished_i32 = torch.zeros(self.max_rows, dtype=torch.int32, device=device)
        # The real rows' logits, [max_rows, vocab], written by the captured forward. A request
        # that samples (top_k/top_p/temperature) reads them after the replay and draws its token
        # outside the graph. Allocated by the first warm-up forward, before any capture, so the
        # buffer never lives in the graph pool.
        self._static_last_logits: torch.Tensor | None = None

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
            max_num_seqs=self.max_rows + 1,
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

    def _views(self, bucket: int):
        tok, pos, slot, bt, sl, qsl, sample = self._inputs.views
        return tok[:bucket], pos[:bucket], slot[:bucket], bt, sl, qsl, sample

    @torch.inference_mode()
    def _forward_and_sample(self, bucket: int) -> None:
        """Captured body: the forward of every row of the bucket, then the greedy argmax at each
        real row's last token (``sample`` rows of the static block, written per replay).
        Writes ``_static_next_tokens``, ``_static_finished_i32`` and ``_static_last_logits``."""
        tok, pos, slot, bt, sl, qsl, sample = self._views(bucket)
        _, hidden_states = self.model(
            token_ids=tok,
            positions=pos,
            kv_cache=self.kv_cache,
            slot_mapping=slot,
            block_table=bt,
            seq_lens=sl,
            query_start_loc=qsl,
            num_decodes=0,
            num_prefills=self.max_rows + 1,
            max_seq_len=bucket,
            skip_lm_head=True,
        )
        # compute_logits, never lm_head directly: under TP the head is this rank's vocab column
        # shard, so the all-gather (and the pad-column trim) live in compute_logits.
        last_logits = self.model.compute_logits(hidden_states.index_select(0, sample))
        next_tokens = last_logits.argmax(dim=-1).to(torch.int32)
        if self._static_last_logits is None:
            self._static_last_logits = torch.empty_like(last_logits)
        self._static_last_logits.copy_(last_logits)
        if self._has_eos:
            finished = (next_tokens.unsqueeze(1) == self._eos_ids_const.unsqueeze(0)).any(dim=1)
        else:
            finished = torch.zeros_like(next_tokens, dtype=torch.bool)
        self._static_next_tokens.copy_(next_tokens)
        self._static_finished_i32.copy_(finished.to(torch.int32))

    def _plan(self, runner, seq_lens_cpu: np.ndarray, qo_indptr_cpu: np.ndarray) -> None:
        """FlashInfer's plan for this replay, from host lengths (no device read)."""
        _, _, _, bt, sl, qsl, _ = self._inputs.views
        runner.prepare(bt.to(torch.int32), sl.to(torch.int32), qsl.to(torch.int32),
                       seq_lens_cpu=seq_lens_cpu, qo_indptr_cpu=qo_indptr_cpu)

    @torch.inference_mode()
    def _capture_bucket(self, bucket: int) -> None:
        """Warm up and capture the graph of one bucket. The seed puts every token in the pad
        row: the real rows and filler rows are empty, every ``slot_mapping`` is -1 (no KV
        write) and every page names block 0."""
        logger.info("Capturing prompt CUDA graph for %d tokens, %d rows", bucket,
                    self.max_rows + 1)
        runner = self._build_fi_prefill_runner(bucket)
        sl_h, qo_h = self._inputs.pack(
            bucket, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64),
            np.zeros((0, self.max_blocks_per_seq), np.int64), np.zeros(0, np.int64),
            np.zeros(1, np.int64), self.page_size)
        _, pos, _, _, _, _, _ = self._views(bucket)
        # Pad positions: a ramp clamped below the RoPE cache, so every rotary index is valid.
        seed = bucket - 1
        if self._rope_cache_len is not None:
            seed = min(seed, self._rope_cache_len - 1)
        pos.copy_(torch.arange(bucket, device=self.device, dtype=torch.long).clamp(max=max(seed, 0)))
        self._plan(runner, sl_h, qo_h)

        original_runner = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        had_flag = hasattr(self.model, "prompt_graph_rows")
        self.model.prompt_graph_rows = True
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
            if had_flag:
                self.model.prompt_graph_rows = False
            else:
                del self.model.prompt_graph_rows

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def capture_all(self, barrier=None) -> None:
        """Pre-capture all buckets. Failures are logged + skipped (graceful
        degradation — fallback to eager prefill for that bucket).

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
            except Exception as e:  # noqa: BLE001 -- a bucket that fails falls back to eager
                import traceback
                traceback.print_exc()
                fault = _sticky_fault(e)
                if fault:
                    # An illegal access or a launch failure leaves the CUDA context unusable:
                    # every later launch fails with it. Falling back to eager here moved the
                    # failure to an unrelated step (`price_mixed_routes`).
                    raise RuntimeError(
                        f"PrefillCUDAGraphRunner: capture of {bucket} tokens hit a CUDA "
                        f"device fault ({fault}); the CUDA context is unusable, so the start "
                        f"stops here: {e}") from e
                logger.warning(
                    "Prompt graph capture failed for %d tokens (%s); "
                    "prompts of this size run eager.", bucket, e,
                )
        self._buckets.sort()
        if not self._buckets:
            raise RuntimeError(
                "PrefillCUDAGraphRunner: all bucket captures failed; "
                "no prefill graphs available."
            )

    def footprint(self) -> tuple[int, int]:
        """(reserved, allocated) bytes this runner holds on the GPU: its private graph pool's
        segments, its shared FlashInfer workspace and its static input block. `GenerationModelRunner.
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
        own = sum(int(t.numel() * t.element_size())
                  for t in (self._fi_shared_workspace, self._inputs.device_block))
        return reserved + own, allocated + own

    def _pick_bucket(self, tokens: int) -> int | None:
        """Smallest captured bucket >= tokens. None if tokens exceed the largest."""
        for b in self._buckets:
            if b >= tokens:
                return b
        return None

    def refusal(self, num_rows: int, tokens: int) -> str | None:
        """Why a replay cannot take ``num_rows`` prompt rows of ``tokens`` tokens in all, or
        None when it can. The mixed step's gate prints it as the eager reason."""
        if num_rows < 1:
            return "no_prefill_row"
        if num_rows > self.max_rows:
            return "rows_past_bucket"
        if tokens <= 0:
            return "empty_row"
        if self._pick_bucket(tokens) is None:
            return "past_bucket"
        return None

    @torch.inference_mode()
    def run(
        self,
        token_ids_cpu: np.ndarray,        # [tokens] the real rows' query tokens
        positions_cpu: np.ndarray,        # [tokens]
        slot_mapping_cpu: np.ndarray,     # [tokens]
        block_table_cpu: np.ndarray,      # [rows, max_blocks_per_seq]
        seq_lens_cpu: np.ndarray,         # [rows] each row's context length after this step
        query_start_loc_cpu: np.ndarray,  # [rows + 1] row bounds in the tokens, from 0
        ignore_eos: bool = False,
        return_logits: bool = False,
    ) -> tuple | None:
        """Replay the graph of the smallest bucket that holds the rows' tokens.

        Returns ``(next_tokens GPU int32[rows], finished GPU bool[rows])`` (plus the rows'
        logits ``[rows, vocab]`` under ``return_logits``), or ``None`` when no captured graph
        can take the rows (`refusal`): the caller runs them eager."""
        qsl = np.asarray(query_start_loc_cpu, dtype=np.int64).reshape(-1)
        n, tokens = int(qsl.shape[0]) - 1, int(qsl[-1]) if qsl.shape[0] else 0
        if self.refusal(n, tokens) is not None:
            return None
        if int(np.asarray(token_ids_cpu).shape[0]) != tokens or int(qsl[0]) != 0:
            return None
        bucket = self._pick_bucket(tokens)
        sl_h, qo_h = self._inputs.pack(
            bucket, np.asarray(token_ids_cpu), np.asarray(positions_cpu),
            np.asarray(slot_mapping_cpu), np.asarray(block_table_cpu), np.asarray(seq_lens_cpu),
            qsl, self.page_size)
        hook = getattr(self.model, "before_prompt_graph", None)
        if hook is not None:
            _, pos, slot, bt, _, _, _ = self._inputs.views
            hook(pos[:tokens], slot[:tokens], bt[:n],
                 (qsl, np.asarray(positions_cpu, dtype=np.int64)[:tokens]))
        runner = self._fi_prefill_runners[bucket]
        self._plan(runner, sl_h, qo_h)
        original_runner = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        try:
            self._graphs[bucket].replay()
        finally:
            self.kv_cache._flashinfer_prefill_runner = original_runner
            runner._plan_valid = False

        if ignore_eos:
            self._static_finished_i32.zero_()
        # Clones: the next replay rewrites the static outputs.
        out = (self._static_next_tokens[:n].clone(), self._static_finished_i32[:n].to(torch.bool))
        if return_logits:
            return out + (self._static_last_logits[:n].clone(),)
        return out

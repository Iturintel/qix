"""CUDA graph capture/replay for the spec-decode VERIFY forward (#7 / v41).

The spec-decode target verify is a paged-prefill forward over each request's
K+1 query tokens (each query attending the confirmed paged prefix + the earlier
queries, causal). Run eager it is launch-bound — ~36 ms/step on a 1.5B target
vs ~6.6 ms for a graphed decode (profile: verify is 57% of spec-decode wall
after the draft was graphed in v40). This runner captures the whole target
forward + per-position argmax as a CUDA graph, replayed in one launch.

Mechanism (grounded in SGLang `flashinfer_backend.py` / TRT-LLM
`attention_backend/flashinfer.py`):
the K+1-per-request verify is a uniform-shape batch — K is a fixed config int
and bs is fixed per bucket, so `qo_indptr` is a constant-stride progression and
every shape is static. The ONLY per-step variation is the growing paged-KV
prefix, which FlashInfer's `use_cuda_graph=True` prefill wrapper absorbs by
re-planning into persistent fixed-address CSR buffers (the eager `plan()` runs
OUTSIDE the captured region; only `run()` is captured).

Requires the pure-verify fast path in `LlamaAttention._verify_split_prefill`
(every prefill row is a verify row → a single `run_only(q)` with no host
`.tolist()` syncs) so the forward is capturable.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tnd.flashinfer_attention import FlashInferPrefillRunner
    from tnd.kv_cache import PagedKVCache

logger = logging.getLogger(__name__)


class VerifyCUDAGraphRunner:
    """Captures + replays the ``(B, K)`` pure-verify forward as a CUDA graph.

    Keyed by ``(num_verify, K)`` with a single shared CUDA graph memory pool
    (``self._pool``) and a single shared FlashInfer workspace
    (``prefill_template._workspace``), so adaptive-K governor shifts reuse one
    graph pool instead of reallocating separate pools or logging warnings.
    """

    supports_bucketed_k = True

    def __init__(
        self,
        model: nn.Module,
        kv_cache: "PagedKVCache",
        prefill_template: "FlashInferPrefillRunner",
        num_spec_tokens: int,
        device: str = "cuda",
        *,
        graph_pool=None,
    ):
        k_init = int(num_spec_tokens)
        if k_init < 1:
            raise ValueError(f"num_spec_tokens must be >= 1, got {num_spec_tokens!r}")
        self.model = model
        self.kv_cache = kv_cache
        self._template = prefill_template
        self.K = k_init
        self.qlen = self.K + 1
        self.device = device
        self.max_blocks_per_seq = prefill_template.max_blocks_per_seq
        self.page_size = prefill_template.page_size
        # Capture with the MAX paged length so the captured grid covers full
        # KV capacity; replay with a smaller real prefix just processes fewer
        # blocks (matches CUDAGraphRunner._capture_fi).
        self._capture_seq_len = self.max_blocks_per_seq * self.page_size

        if graph_pool is not None:
            self._pool = graph_pool
        elif str(device).startswith("cuda"):
            self._pool = torch.cuda.graph_pool_handle()
        else:
            self._pool = None
        self._graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._runners: dict[tuple[int, int], "FlashInferPrefillRunner"] = {}
        self._buffers: dict[tuple[int, int], dict] = {}

    @property
    def graph_pool(self):
        """The single CUDA graph memory pool shared across all ``(B, K)`` buckets."""
        return self._pool

    @property
    def captured_buckets(self) -> tuple[tuple[int, int], ...]:
        """Sorted ``(B, K)`` buckets captured so far."""
        return tuple(sorted(self._graphs.keys()))

    def bucket_key(
        self, num_verify: int, num_spec_tokens: int | None = None,
    ) -> tuple[int, int]:
        """Validate and normalize a ``(B, K)`` verify bucket key."""
        B = int(num_verify)
        K = self.K if num_spec_tokens is None else int(num_spec_tokens)
        if B < 1:
            raise ValueError(f"num_verify must be >= 1, got {num_verify!r}")
        if K < 1:
            raise ValueError(f"num_spec_tokens must be >= 1, got {K!r}")
        return (B, K)

    def has_bucket(
        self, num_verify: int, num_spec_tokens: int | None = None,
    ) -> bool:
        """True when ``(B, K)`` is already captured."""
        return self.bucket_key(num_verify, num_spec_tokens) in self._graphs

    # -- internals -----------------------------------------------------------
    def _build_runner(self, B: int) -> "FlashInferPrefillRunner":
        """A graph-mode prefill runner sized for B verify rows (shares the
        template's workspace — verify + decode never run concurrently)."""
        from tnd.flashinfer_attention import FlashInferPrefillRunner

        t = self._template
        return FlashInferPrefillRunner(
            max_num_seqs=B,
            max_blocks_per_seq=t.max_blocks_per_seq,
            page_size=t.page_size,
            num_qo_heads=t.num_qo_heads,
            num_kv_heads=t.num_kv_heads,
            head_dim=t.head_dim,
            dtype=t.dtype,
            device=self.device,
            enable_cuda_graph=True,
            shared_workspace=t._workspace,
            kv_dtype=t._kv_dtype,
        )

    def _alloc_buffers(self, B: int, K: int | None = None) -> dict:
        k = self.K if K is None else int(K)
        qlen = k + 1
        n = B * qlen
        dev = self.device
        mb = self.max_blocks_per_seq
        # qo_indptr / query_start_loc are constant for fixed (B, K): the per-row
        # K+1 query lengths cumulated → [0, K+1, 2(K+1), ..., B(K+1)].
        qo = torch.arange(0, (B + 1) * qlen, qlen, device=dev)
        qo_cpu = np.arange(0, (B + 1) * qlen, qlen, dtype=np.int32)
        buf = {
            # model-forward inputs (int64 — embed/index_select need torch.long)
            "token_ids": torch.zeros(n, dtype=torch.long, device=dev),
            "positions": torch.zeros(n, dtype=torch.long, device=dev),
            "slot_mapping": torch.zeros(n, dtype=torch.long, device=dev),
            "block_table": torch.zeros(B, mb, dtype=torch.long, device=dev),
            "seq_lens": torch.zeros(B, dtype=torch.long, device=dev),
            "query_start_loc": qo.to(torch.long),       # constant
            "verify_mask": torch.ones(B, dtype=torch.bool, device=dev),  # constant
            # prefill-runner prepare() inputs (int32)
            "block_table_i32": torch.zeros(B, mb, dtype=torch.int32, device=dev),
            "seq_lens_i32": torch.zeros(B, dtype=torch.int32, device=dev),
            "qo_indptr_i32": qo.to(torch.int32),         # constant
            "qo_indptr_cpu": qo_cpu,                     # constant host mirror
            # captured output: per-position argmax over [n, vocab]
            "out_argmax": torch.zeros(n, dtype=torch.int32, device=dev),
        }
        if str(dev).startswith("cuda") and torch.cuda.is_available():
            buf["h_token_ids"] = torch.empty(n, dtype=torch.int32, pin_memory=True)
            buf["h_positions"] = torch.empty(n, dtype=torch.int32, pin_memory=True)
            buf["h_slot_mapping"] = torch.empty(n, dtype=torch.int32, pin_memory=True)
            buf["h_block_table"] = torch.empty(B, mb, dtype=torch.int32, pin_memory=True)
            buf["h_seq_lens"] = torch.empty(B, dtype=torch.int32, pin_memory=True)
        return buf

    def _forward_argmax(self, B: int, buf: dict) -> None:
        """The captured region: target forward over the B*(K+1) verify tokens
        + fp32 per-position argmax into the static output buffer."""
        logits = self.model(
            token_ids=buf["token_ids"],
            positions=buf["positions"],
            kv_cache=self.kv_cache,
            slot_mapping=buf["slot_mapping"],
            block_table=buf["block_table"],
            seq_lens=buf["seq_lens"],
            query_start_loc=buf["query_start_loc"],
            num_decodes=0,
            num_prefills=B,
            max_seq_len=0,  # inert for pure verify (routes via spec_verify_mask)
            spec_verify_mask=buf["verify_mask"],
            num_verify=B,
        )
        # fp32 argmax — matches the eager per-position argmax tie-break
        # (model_runner.py:430-432) so the captured tokens are bit-identical.
        am = torch.argmax(logits.to(torch.float32), dim=-1).to(torch.int32)
        buf["out_argmax"].copy_(am)

    def _capture(self, B: int, K: int | None = None) -> None:
        key = self.bucket_key(B, K)
        B, k = key
        logger.info("Capturing verify CUDA graph for bucket (B=%d, K=%d) in shared pool", B, k)
        runner = self._build_runner(B)
        buf = self._alloc_buffers(B, k)

        # Seed dummy: seq_lens=max paged length (grid covers full capacity),
        # slot_mapping=-1 makes reshape_and_cache a no-op during capture (the
        # kernel skips slot<0) so warmup/capture never clobber live KV — same
        # guard the decode graph relies on. block_table=0 is a valid placeholder.
        with torch.no_grad():
            buf["token_ids"].fill_(1)
            buf["positions"].fill_(self._capture_seq_len - 1)
            buf["slot_mapping"].fill_(-1)
            buf["block_table"].fill_(0)
            buf["seq_lens"].fill_(self._capture_seq_len)
            buf["block_table_i32"].fill_(0)
            buf["seq_lens_i32"].fill_(self._capture_seq_len)

        # Plan the graph-mode runner for the capture shape (outside capture), from
        # host lengths so plan() reads no device buffer back (plan W2.5 item 1).
        runner.prepare(
            buf["block_table_i32"], buf["seq_lens_i32"], buf["qo_indptr_i32"],
            scale=None,
            seq_lens_cpu=np.full(B, self._capture_seq_len, dtype=np.int32),
            qo_indptr_cpu=buf["qo_indptr_cpu"],
        )

        orig = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        try:
            from tnd.graph_pool import warmup_stream
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_argmax(B, buf)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                self._forward_argmax(B, buf)

            self._graphs[key] = graph
            self._runners[key] = runner
            self._buffers[key] = buf
        finally:
            self.kv_cache._flashinfer_prefill_runner = orig
            runner._plan_valid = False

    # -- public --------------------------------------------------------------
    @torch.inference_mode()
    def run(
        self,
        token_ids_cpu: np.ndarray,      # [B*(K+1)] int32 — injected draft window
        positions_cpu: np.ndarray,      # [B*(K+1)] int32
        slot_mapping_cpu: np.ndarray,   # [B*(K+1)] int32
        block_table_cpu: np.ndarray,    # [B, max_blocks] int32
        seq_lens_cpu: np.ndarray,       # [B] int32 — FULL paged length per row
        num_verify: int,
        num_spec_tokens: int | None = None,
    ) -> np.ndarray:
        """Replay the captured ``(B, K)`` verify forward; return per-position argmax
        ``[B*(K+1)]`` int32 (host). Lazily captures the ``(num_verify, K)`` bucket
        into the shared CUDA graph pool on first use.

        When ``num_spec_tokens`` is omitted, ``K`` is inferred from
        ``token_ids_cpu.shape[0] // num_verify - 1`` (matching ``self.K`` for
        single-K callers and seamlessly bucketing adaptive-K shifts).
        """
        B = int(num_verify)
        if B < 1:
            raise ValueError(f"num_verify must be >= 1, got {num_verify!r}")
        n_tokens = int(token_ids_cpu.shape[0])
        if num_spec_tokens is not None:
            K = int(num_spec_tokens)
            if K < 1:
                raise ValueError(f"num_spec_tokens must be >= 1, got {num_spec_tokens!r}")
            qlen = K + 1
            if n_tokens != B * qlen:
                raise ValueError(
                    f"verify graph expects {B * qlen} query tokens (B={B} × (K+1)={qlen}), "
                    f"got {n_tokens}"
                )
        else:
            if n_tokens % B != 0:
                raise ValueError(
                    f"verify graph expects uniform B*(K+1) query tokens for B={B}, "
                    f"got {n_tokens}"
                )
            qlen = n_tokens // B
            if qlen < 2:
                raise ValueError(
                    f"verify graph expects K+1 >= 2 query tokens per row (B={B}), "
                    f"got {n_tokens}"
                )
            K = qlen - 1

        key = (B, K)
        if key not in self._graphs:
            self._capture(B, K)

        buf = self._buffers[key]
        runner = self._runners[key]

        def _t(arr, dtype):
            a = np.ascontiguousarray(arr)
            return torch.from_numpy(a if a.dtype == dtype else a.astype(dtype))

        tok_t = _t(token_ids_cpu, np.int32)
        pos_t = _t(positions_cpu, np.int32)
        slot_t = _t(slot_mapping_cpu, np.int32)
        bt_i32 = _t(block_table_cpu, np.int32)
        sl_i32 = _t(seq_lens_cpu, np.int32)
        bt_cols = int(bt_i32.shape[1])
        mb = self.max_blocks_per_seq
        if bt_cols > mb:
            raise ValueError(
                f"block_table_cpu has {bt_cols} columns, exceeding max_blocks_per_seq={mb}"
            )

        # Populate static buffers (pinned non-blocking H2D on CUDA, direct copy on CPU/mock).
        if "h_token_ids" in buf:
            buf["h_token_ids"].copy_(tok_t)
            buf["h_positions"].copy_(pos_t)
            buf["h_slot_mapping"].copy_(slot_t)
            buf["h_seq_lens"].copy_(sl_i32)
            buf["token_ids"].copy_(buf["h_token_ids"], non_blocking=True)
            buf["positions"].copy_(buf["h_positions"], non_blocking=True)
            buf["slot_mapping"].copy_(buf["h_slot_mapping"], non_blocking=True)
            buf["seq_lens"].copy_(buf["h_seq_lens"], non_blocking=True)
            buf["seq_lens_i32"].copy_(buf["h_seq_lens"], non_blocking=True)
            h_bt = buf["h_block_table"][:, :bt_cols]
            h_bt.copy_(bt_i32)
            buf["block_table"][:, :bt_cols].copy_(h_bt, non_blocking=True)
            buf["block_table_i32"][:, :bt_cols].copy_(h_bt, non_blocking=True)
        else:
            buf["token_ids"].copy_(tok_t)
            buf["positions"].copy_(pos_t)
            buf["slot_mapping"].copy_(slot_t)
            buf["seq_lens"].copy_(sl_i32)
            buf["seq_lens_i32"].copy_(sl_i32)
            buf["block_table"][:, :bt_cols].copy_(bt_i32)
            buf["block_table_i32"][:, :bt_cols].copy_(bt_i32)

        orig = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        try:
            # plan() OUTSIDE the captured region — rewrites the persistent CSR
            # buffers in place for this step's real paged prefix.
            runner.prepare(
                buf["block_table_i32"], buf["seq_lens_i32"], buf["qo_indptr_i32"],
                scale=None,
                seq_lens_cpu=np.ascontiguousarray(seq_lens_cpu, dtype=np.int32),
                qo_indptr_cpu=buf["qo_indptr_cpu"],
            )
            self._graphs[key].replay()
        finally:
            self.kv_cache._flashinfer_prefill_runner = orig
            runner._plan_valid = False

        return buf["out_argmax"].cpu().numpy().copy()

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
    """Captures + replays the bs=B, K+1 pure-verify forward as a CUDA graph.

    One captured graph per ``num_verify`` bucket (B). For single-request
    spec-decode (the supported/parity-gated case) only B=1 is ever captured.
    """

    def __init__(
        self,
        model: nn.Module,
        kv_cache: "PagedKVCache",
        prefill_template: "FlashInferPrefillRunner",
        num_spec_tokens: int,
        device: str = "cuda",
    ):
        self.model = model
        self.kv_cache = kv_cache
        self._template = prefill_template
        self.K = int(num_spec_tokens)
        self.qlen = self.K + 1
        self.device = device
        self.max_blocks_per_seq = prefill_template.max_blocks_per_seq
        self.page_size = prefill_template.page_size
        # Capture with the MAX paged length so the captured grid covers full
        # KV capacity; replay with a smaller real prefix just processes fewer
        # blocks (matches CUDAGraphRunner._capture_fi).
        self._capture_seq_len = self.max_blocks_per_seq * self.page_size

        self._pool = torch.cuda.graph_pool_handle()
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._runners: dict[int, "FlashInferPrefillRunner"] = {}
        self._buffers: dict[int, dict] = {}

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

    def _alloc_buffers(self, B: int) -> dict:
        n = B * self.qlen
        dev = self.device
        mb = self.max_blocks_per_seq
        # qo_indptr / query_start_loc are constant for fixed (B, K): the per-row
        # K+1 query lengths cumulated → [0, K+1, 2(K+1), ..., B(K+1)].
        qo = torch.arange(0, (B + 1) * self.qlen, self.qlen, device=dev)
        return {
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
            # captured output: per-position argmax over [n, vocab]
            "out_argmax": torch.zeros(n, dtype=torch.int32, device=dev),
        }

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

    def _capture(self, B: int) -> None:
        logger.info(f"Capturing verify CUDA graph for num_verify={B}, K={self.K}")
        runner = self._build_runner(B)
        buf = self._alloc_buffers(B)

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

        # Plan the graph-mode runner for the capture shape (outside capture).
        runner.prepare(
            buf["block_table_i32"], buf["seq_lens_i32"], buf["qo_indptr_i32"],
            scale=None,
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

            self._graphs[B] = graph
            self._runners[B] = runner
            self._buffers[B] = buf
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
    ) -> np.ndarray:
        """Replay the captured verify forward; return per-position argmax
        ``[B*(K+1)]`` int32 (host). Lazily captures the (num_verify) bucket on
        first use."""
        B = int(num_verify)
        n = B * self.qlen
        if token_ids_cpu.shape[0] != n:
            raise ValueError(
                f"verify graph expects {n} query tokens (B={B} × (K+1)={self.qlen}), "
                f"got {token_ids_cpu.shape[0]}"
            )
        if B not in self._graphs:
            self._capture(B)

        buf = self._buffers[B]
        runner = self._runners[B]

        def _t(arr, dtype):
            a = np.ascontiguousarray(arr)
            return torch.from_numpy(a if a.dtype == dtype else a.astype(dtype))

        # Populate static buffers (H2D; copy_ casts int32 source → int64 dest).
        buf["token_ids"].copy_(_t(token_ids_cpu, np.int32))
        buf["positions"].copy_(_t(positions_cpu, np.int32))
        buf["slot_mapping"].copy_(_t(slot_mapping_cpu, np.int32))
        buf["block_table"].copy_(_t(block_table_cpu, np.int32))
        buf["seq_lens"].copy_(_t(seq_lens_cpu, np.int32))
        bt_i32 = _t(block_table_cpu, np.int32)
        sl_i32 = _t(seq_lens_cpu, np.int32)
        buf["block_table_i32"].copy_(bt_i32)
        buf["seq_lens_i32"].copy_(sl_i32)

        orig = getattr(self.kv_cache, "_flashinfer_prefill_runner", None)
        self.kv_cache._flashinfer_prefill_runner = runner
        try:
            # plan() OUTSIDE the captured region — rewrites the persistent CSR
            # buffers in place for this step's real paged prefix.
            runner.prepare(
                buf["block_table_i32"], buf["seq_lens_i32"], buf["qo_indptr_i32"],
                scale=None,
            )
            self._graphs[B].replay()
        finally:
            self.kv_cache._flashinfer_prefill_runner = orig
            runner._plan_valid = False

        return buf["out_argmax"].cpu().numpy().copy()

"""Pluggable attention backends — the thin, additive ABC seam.

The design is binding: one interface covers both the paged MHA and the MLA backends.

This module is the documented mapping that proves a single interface covers
today's decode/prefill path (``StandardAttentionBackend``) and the first real
plugin (``MLAAttentionBackend`` — DeepSeek-V2/V3 latent KV). It is a **soft
enabler**: the existing free functions in ``tnd.attention`` are NOT rewritten —
``StandardAttentionBackend`` delegates to them unchanged, so Llama/Qwen/Mistral/
BERT are byte-for-byte on their current code path.

**Import-leaf invariant (design §7.2 item 5).** Top-level imports are limited to
``abc``, ``typing``, ``torch``, and ``tnd.config`` types. Everything else —
``tnd.attention`` free functions, ``tnd.kv_cache`` MLA classes, the MLA backend's
dependencies — is lazy-imported *inside* methods / the factory, so nothing on the
existing import chain pulls a heavier dependency through ``attention_backend``.
"""

from abc import ABC, abstractmethod
from typing import ClassVar, Optional, Tuple

import torch

__all__ = [
    "AttentionBackend",
    "StandardAttentionBackend",
    "MLAAttentionBackend",
    "get_attention_backend",
]


class AttentionBackend(ABC):
    """Static capability/shape metadata + the run-time kernel surface.

    Mirrors vLLM's split (a tiny ``AttentionBackend`` for static metadata +
    ``AttentionImpl`` for the kernel + ``AttentionMetadataBuilder`` for the
    prepare-outside-graph step) and SGLang's ``out_graph``/``in_graph`` naming,
    adapted to TND's C++-assembles-batch / Python-runs-kernel boundary.

    ``cudagraph_support`` is a coarse capability flag:
    ``"ALWAYS"`` (Standard decode is CUDA-graph captured) /
    ``"NEVER"`` (MLA v1 is eager-only) / ``"UNIFORM_DECODE"`` (future).
    """

    # ---- static capability / shape metadata (mirrors vLLM AttentionBackend) ----
    cudagraph_support: ClassVar[str] = "ALWAYS"

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        """Stable identifier for logging / introspection."""
        ...

    @staticmethod
    def is_mla() -> bool:
        """True iff this backend uses the MLA latent-KV layout. Default False."""
        return False

    @staticmethod
    @abstractmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        """Per-layer KV-cache tensor shape this backend expects."""
        ...

    # ---- run-time kernel surface (declared here so the seam is a complete
    # interface; concrete backends override with their own signatures — the
    # Standard and MLA shapes differ, see the subclasses / design §2). ----
    def prepare(self, *args, **kwargs) -> None:
        """Prepare-outside-graph metadata (e.g. the FlashInfer plan)."""
        raise NotImplementedError

    def write_kv(self, *args, **kwargs) -> None:
        """Write K/V (Standard) or the compressed latent (MLA) to the paged cache."""
        raise NotImplementedError

    def forward_decode(self, *args, **kwargs) -> torch.Tensor:
        """Decode-step attention (one query token per sequence)."""
        raise NotImplementedError

    def forward_prefill(self, *args, **kwargs) -> torch.Tensor:
        """Prefill attention over variable-length (CSR-packed) sequences."""
        raise NotImplementedError


class StandardAttentionBackend(AttentionBackend):
    """Delegates to the existing ``tnd.attention`` free functions unchanged.

    Zero behavior change to the standard (GQA/MHA) decode/prefill path. This is
    the reference mapping proving the interface covers today's code, and the
    future home for FP8/TP (plan #5/#1). Consumers in v1: the new MLA code path
    selecting via the factory, plus the CPU structure test. The live
    ``model_runner`` forward/prepare path still calls the free functions
    directly — this backend is not threaded into the hot loop (design §7.2 #6).

    All ``tnd.attention`` imports happen *inside* the methods so this module
    stays an import-leaf.
    """

    cudagraph_support: ClassVar[str] = "ALWAYS"

    @staticmethod
    def get_name() -> str:
        return "standard"

    @staticmethod
    def is_mla() -> bool:
        return False

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        """Current paged layout: ``(num_blocks, num_kv_heads, block_size, head_size)``."""
        return (num_blocks, num_kv_heads, block_size, head_size)

    # ---- prepare-OUTSIDE-graph ----
    def prepare(
        self,
        kv_cache,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        scale: Optional[float] = None,
        *,
        max_seq_len: int = 0,
    ) -> None:
        """Run the FlashInfer ``plan()`` step when a runner is attached.

        No-op when ``kv_cache._flashinfer_runner`` is ``None`` (the built-in /
        SDPA paths need no out-of-graph prepare). Pure delegation — no new
        behavior.
        """
        runner = getattr(kv_cache, "_flashinfer_runner", None)
        if runner is not None:
            runner.prepare(block_table, seq_lens, scale)

    # ---- KV write ----
    def write_kv(
        self,
        layer_idx: int,
        kv_cache,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Delegate to ``tnd.attention.write_kv_cache`` unchanged."""
        from tnd.attention import write_kv_cache

        write_kv_cache(layer_idx, kv_cache, key, value, slot_mapping)

    # ---- kernels (run INSIDE graph for Standard decode) ----
    def forward_decode(
        self,
        layer_idx: int,
        kv_cache,
        query: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        num_queries_per_kv: int,
        scale: Optional[float] = None,
        max_seq_len: int = 0,
    ) -> torch.Tensor:
        """Delegate to ``tnd.attention.decode_attention`` unchanged."""
        from tnd.attention import decode_attention

        return decode_attention(
            query,
            kv_cache,
            layer_idx,
            block_table,
            seq_lens,
            num_queries_per_kv,
            max_seq_len=max_seq_len,
            scale=scale,
        )

    def forward_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_prefills: int,
        num_queries_per_kv: int,
        is_causal: bool = True,
    ) -> torch.Tensor:
        """Delegate to ``tnd.attention.prefill_attention`` unchanged."""
        from tnd.attention import prefill_attention

        return prefill_attention(
            query,
            key,
            value,
            query_start_loc,
            num_prefills,
            num_queries_per_kv,
            is_causal=is_causal,
        )


class MLAAttentionBackend(AttentionBackend):
    """First real plugin — DeepSeek-V2/V3 latent-KV (MLA) path.

    Self-contained: no existing model touches it. Decode runs the absorbed-MQA
    kernel through a ``FlashInferMLADecodeRunner`` (``run_only``); prefill
    materializes per-head K/V and runs SDPA MHA where the value head dim may
    differ from the qk head dim (``Ev != E``). v1 is eager-only.

    ``runner`` is the ``FlashInferMLADecodeRunner`` attached to the MLA cache as
    ``kv_cache._mla_runner`` (may be ``None`` on a host-only / unsupported build;
    decode then errors loud rather than silently misrouting).
    """

    cudagraph_support: ClassVar[str] = "NEVER"  # MLA graph capture is a follow-up

    def __init__(self, runner=None):
        self.runner = runner

    @staticmethod
    def get_name() -> str:
        return "mla"

    @staticmethod
    def is_mla() -> bool:
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> Tuple[int, ...]:
        """MLA per-layer latent shape ``(num_blocks, block_size, head_size)``.

        For the MLA cache, ``head_size`` is the latent width ``kv_lora_rank +
        qk_rope_head_dim`` (e.g. 512 + 64 = 576) and there is **no** KV-head
        dimension — a single latent tensor per token.
        """
        return (num_blocks, block_size, head_size)

    # ---- prepare-OUTSIDE-graph (FlashInfer MLA wrapper plan) ----
    def prepare(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        scale: Optional[float] = None,
    ) -> None:
        """Build the FlashInfer MLA decode plan for this step.

        Mirrors the Standard FlashInfer prepare-outside-graph split. No-op when
        no runner is attached (host-only / unsupported-dims build).
        """
        if self.runner is not None:
            self.runner.prepare(block_table, seq_lens, scale=scale)

    # ---- KV write (latent only) ----
    def write_kv(
        self,
        layer_idx: int,
        mla_cache,
        latent: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Write the per-token latent ``[T, Lkv+R]`` into the MLA cache."""
        from tnd.attention import write_mla_kv_cache

        write_mla_kv_cache(layer_idx, mla_cache, latent, slot_mapping)

    # ---- decode (absorbed MQA) ----
    def forward_decode(
        self,
        layer_idx: int,
        mla_cache,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
    ) -> torch.Tensor:
        """Absorbed-MQA decode → latent-space output ``[bs, H, Lkv]``.

        The model layer feeds already-absorbed ``ql_nope`` (Lkv-wide, after
        ``W_UK``) and the RoPE ``q_pe``; this returns the latent-space attention
        output, which the model layer then projects with ``W_UV`` + ``o_proj``.
        """
        if self.runner is None:
            raise RuntimeError(
                "MLAAttentionBackend.forward_decode: no FlashInfer MLA runner "
                "attached (kv_cache._mla_runner is None). MLA decode requires "
                "flashinfer.mla.BatchMLAPagedAttentionWrapper on a CUDA build "
                "with supported (kv_lora_rank, qk_rope_head_dim)."
            )
        return self.runner.run_only(ql_nope, q_pe, mla_cache, layer_idx)

    # ---- prefill (materialized MHA, unequal qk/v head dims) ----
    def forward_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_prefills: int,
        scale: float,
        is_causal: bool = True,
    ) -> torch.Tensor:
        """Per-sequence SDPA MHA over CSR-packed prefill tokens.

        ``query``/``key`` are ``[T, H, E]`` (E = qk head dim, e.g. 192) and
        ``value`` is ``[T, H, Ev]`` (Ev = v head dim, e.g. 128, may differ from
        E). ``F.scaled_dot_product_attention`` supports ``Ev != E`` and the
        output inherits the value head dim, so the result is ``[T, H, Ev]``.
        Iterates over sequences via ``query_start_loc`` (no GQA repeat — MLA
        materializes a full head per query head).
        """
        import torch.nn.functional as F

        if num_prefills == 0:
            return torch.empty_like(value)

        # Move offsets to CPU once to avoid per-sequence GPU syncs.
        if query_start_loc.is_cuda:
            qsl_cpu = query_start_loc.cpu().numpy()
        else:
            qsl_cpu = query_start_loc.numpy()

        outputs = []
        for i in range(num_prefills):
            start = int(qsl_cpu[i])
            end = int(qsl_cpu[i + 1])

            q = query[start:end]  # [S, H, E]
            k = key[start:end]    # [S, H, E]
            v = value[start:end]  # [S, H, Ev]

            # SDPA wants [batch=1, H, S, E].
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)

            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, scale=scale,
            )  # [1, H, S, Ev]
            outputs.append(out.squeeze(0).transpose(0, 1))  # [S, H, Ev]

        return torch.cat(outputs, dim=0)  # [T, H, Ev]


def get_attention_backend(hf_config, kv_cache) -> AttentionBackend:
    """Select the attention backend for a model.

    Returns ``MLAAttentionBackend`` when the HF config declares
    ``kv_lora_rank > 0`` (DeepSeek-V2/V3 latent KV), else
    ``StandardAttentionBackend``. The MLA backend is constructed with the
    runner attached to the MLA cache (``kv_cache._mla_runner``); the factory
    only reads it via ``getattr`` so a host-only cache (no runner) is safe.

    Import-leaf: the MLA branch is the only consumer of ``MLAAttentionBackend``
    here, and both backend classes already live in this module, so no lazy model
    import is required — but the heavy MLA dependencies remain lazy inside the
    backend's own methods.
    """
    if getattr(hf_config, "kv_lora_rank", 0) > 0:
        return MLAAttentionBackend(getattr(kv_cache, "_mla_runner", None))
    return StandardAttentionBackend()

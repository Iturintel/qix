"""Paged KV cache management on GPU."""

import torch

from tnd.kv_growth import kv_full


class PagedKVCache:
    """Manages paged KV cache tensors on GPU.

    Layout: [num_layers, 2, num_blocks, num_kv_heads, block_size, head_dim]
    Dimension 1: 0 = key, 1 = value.

    The per-block per-head sub-layout is [block_size, head_dim] (contiguous),
    matching the access pattern of the CUDA paged attention kernel:
        k[token_in_block * head_size + d]
    and the reshape_and_cache kernel:
        k_dst[block_offset * head_size + d] = k_src[d]
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        space=None,
    ):
        """``space``: a `tnd.kv_growth.KvSpace` when the pool can grow;
        ``num_blocks`` is then its capacity, and only the space's mapped blocks
        have memory (the growable KV pool, `tnd.kv_growth`)."""
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.device = device
        self.space = space

        self.cache = kv_full(
            space, (num_layers, 2, num_blocks, num_kv_heads, block_size, head_dim),
            2, dtype, device,
        )

        # Per-layer dequant scales for fp8 KV.
        #
        # GPU side (`k_scale` / `v_scale`): `float32[num_layers]`. The fp8
        # paged-attention + reshape-and-cache kernels read scales from a
        # per-layer slice of this backing tensor (`k_scale[layer_idx:layer_idx+1]`,
        # zero-copy view). The slice's `data_ptr` is stable across CUDA graph
        # captures — `update_scales()` mutates the backing tensor in-place via
        # `.copy_()`, so the captured kernel launch's recorded pointer keeps
        # resolving to the live calibrated value on every replay. This is what
        # makes CUDA-graph decode safe under fp8 (T-TRT-KV-FP8-GRAPHS).
        #
        # CPU mirror (`k_scale_cpu` / `v_scale_cpu`): `list[float]` kept in
        # sync by `update_scales()`. Diagnostic / inspection only; the hot
        # path no longer reads it. Init to 1.0 so the "auto" path is
        # bit-identical.
        self.k_scale = torch.ones(num_layers, dtype=torch.float32, device=device)
        self.v_scale = torch.ones(num_layers, dtype=torch.float32, device=device)
        self.k_scale_cpu: list[float] = [1.0] * num_layers
        self.v_scale_cpu: list[float] = [1.0] * num_layers

        # Bumped by update_scales(). FlashInfer's fp8 decode/prefill runners
        # read k_scale_cpu/v_scale_cpu as plain Python floats at call time
        # (flashinfer_attention.py run_only) — captured INSIDE a CUDA graph
        # (the fp8-KV FlashInfer design) that call bakes
        # the float into the recorded kernel launch, unlike the v1 kernel's
        # pointer-stable GPU-tensor-slice scale. CUDAGraphRunner compares this
        # counter against what was live at its last FI-bucket capture and
        # drops + lazily recaptures on mismatch. fp16/auto never calls
        # update_scales(), so this stays 0 there.
        self.scales_version: int = 0

        # Set by freeze_for_rdma() once this cache's backing tensor has been
        # registered as an RDMA memory region. A registered MR pins the
        # allocation's address and length for its whole lifetime, so resize()
        # (which allocates a fresh tensor and frees the old one) MUST refuse
        # afterwards — otherwise the MR would describe freed memory. Unset on
        # every non-distributed run, where resize() is byte-identical.
        self._rdma_frozen: bool = False

    def freeze_for_rdma(self) -> None:
        """Pin this cache's backing tensor against reallocation for RDMA.

        After this call, `resize()` raises; the registered MR's address and
        length stay valid for the process lifetime (or until the pool is torn
        down by `deregister_kv_cache`). Called by the registration hook in
        `GenerationModelRunner` immediately after `register_kv_cache` succeeds.
        """
        self._rdma_frozen = True

    def update_scales(self, k_scales, v_scales) -> None:
        """Write per-layer fp8 KV scales to BOTH the GPU tensor and the CPU mirror.

        Use this exclusively to mutate scales — direct writes to `self.k_scale`
        will desynchronize the CPU mirror used by the attention hot path.

        The write is in-place (``self.k_scale.copy_(...)``), so the backing
        tensor's ``data_ptr`` is stable across calibration calls. CUDA graph
        captures of fp8 paged-attention / reshape-and-cache kernels record a
        per-layer slice pointer at capture time and re-read the live value at
        every replay — T-TRT-KV-FP8-GRAPHS. ``self.k_scale_cpu`` is still
        maintained for callers that prefer the host-side mirror, but the
        attention / reshape op call sites use the GPU tensor directly.

        Args:
            k_scales, v_scales: length-`num_layers` sequences (list / np.array /
              torch.Tensor on CPU or GPU). float-castable per element.
        """
        k_list = [float(x) for x in k_scales]
        v_list = [float(x) for x in v_scales]
        if len(k_list) != self.num_layers or len(v_list) != self.num_layers:
            raise ValueError(
                f"update_scales: expected length {self.num_layers}, got "
                f"k={len(k_list)}, v={len(v_list)}"
            )
        self.k_scale_cpu = k_list
        self.v_scale_cpu = v_list
        # Single H2D copy keeps GPU mirror in sync without per-layer launches.
        self.k_scale.copy_(torch.tensor(k_list, dtype=torch.float32, device=self.device))
        self.v_scale.copy_(torch.tensor(v_list, dtype=torch.float32, device=self.device))
        # After the copies land: signals any captured FI-fp8 graph (which
        # baked the OLD floats) is stale — see the field comment in __init__.
        self.scales_version += 1

    def key_cache(self, layer_idx: int) -> torch.Tensor:
        """Return per-layer key cache: [num_blocks, num_kv_heads, block_size, head_dim]."""
        return self.cache[layer_idx, 0]

    def value_cache(self, layer_idx: int) -> torch.Tensor:
        """Return per-layer value cache: [num_blocks, num_kv_heads, block_size, head_dim]."""
        return self.cache[layer_idx, 1]

    def write(
        self,
        layer_idx: int,
        slot_mapping: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Write K/V to cache at positions specified by slot_mapping.

        Python fallback. Prefer torch.ops.tnd_paged.reshape_and_cache when available.

        Args:
            layer_idx: Transformer layer index.
            slot_mapping: [num_tokens] flat slot indices (block_id * block_size + offset).
            key: [num_tokens, num_kv_heads, head_dim].
            value: [num_tokens, num_kv_heads, head_dim].
        """
        block_ids = slot_mapping // self.block_size
        block_offsets = slot_mapping % self.block_size
        # cache[layer, kv, block, head, slot, dim] = key[token, head, dim]
        self.cache[layer_idx, 0, block_ids, :, block_offsets, :] = key
        self.cache[layer_idx, 1, block_ids, :, block_offsets, :] = value

    def read_decode(
        self,
        layer_idx: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather K/V for decode requests from the paged cache.

        Python fallback for decode attention. Produces variable-shape tensors
        (incompatible with CUDA graph capture). Prefer the CUDA paged
        attention kernel when available.

        Args:
            layer_idx: Transformer layer index.
            block_table: [batch, max_blocks_per_seq] block IDs per request.
            seq_lens: [batch] total sequence length per request.
            max_seq_len: Precomputed max(seq_lens). If 0, computed here (GPU sync).

        Returns:
            key: [batch, max_seq_len, num_kv_heads, head_dim]
            value: [batch, max_seq_len, num_kv_heads, head_dim]
        """
        batch_size = block_table.shape[0]
        if max_seq_len <= 0:
            max_seq_len = seq_lens.max().item()
        max_blocks_needed = (max_seq_len + self.block_size - 1) // self.block_size

        # Gather blocks: [batch, max_blocks_needed, num_kv_heads, block_size, head_dim]
        block_ids = block_table[:, :max_blocks_needed].clamp(min=0)
        k_blocks = self.cache[layer_idx, 0][block_ids]
        v_blocks = self.cache[layer_idx, 1][block_ids]

        # Permute to [batch, max_blocks_needed, block_size, num_kv_heads, head_dim]
        # then flatten block dimensions to [batch, max_blocks_needed*block_size, num_kv_heads, head_dim]
        k_flat = k_blocks.permute(0, 1, 3, 2, 4).reshape(
            batch_size, -1, self.num_kv_heads, self.head_dim)
        v_flat = v_blocks.permute(0, 1, 3, 2, 4).reshape(
            batch_size, -1, self.num_kv_heads, self.head_dim)

        # Trim to max_seq_len
        k_flat = k_flat[:, :max_seq_len]
        v_flat = v_flat[:, :max_seq_len]

        return k_flat, v_flat

    def memory_bytes(self) -> int:
        return self.cache.nelement() * self.cache.element_size()

    def resize(self, new_num_blocks: int) -> None:
        """Grow the cache to ``new_num_blocks`` blocks, preserving existing contents.

        Used by Track B2 (T-TRT-KV-VMM-ENGINE / spec §2.5). Allocates a fresh
        cache tensor at the new size, copies the old contents (one
        cudaMemcpy across HBM), and frees the old tensor.

        Under the VMM allocator this is cheaper than the default
        ``cudaMalloc`` path because:
          * The freed old tensor's physical pages stay mapped (the pool
            never cuMemUnmaps on free — see ``CudaVmmPool::free``).
          * The new tensor's overlap with previously-freed memory is
            satisfied from already-mapped physical pages (no
            ``cuMemCreate`` for those bytes).
          * Only the NEW physical bytes (= sizeof(new)-sizeof(old) under
            steady-state growth) require fresh ``cuMemCreate`` + ``cuMemMap``.
        Under the default PyTorch allocator the full alloc + copy + free
        cycle pays the standard cost.

        True in-place resize (extending the backing of an existing
        allocation without a memcpy) is a follow-on — it requires a new
        ``tnd_alloc_resize`` C API entry point that grows the pool record
        in-place.

        Shrinking is intentionally not supported: shrinking with active
        block-table references would orphan blocks; that's a separate feature.

        Args:
            new_num_blocks: target block count. Must be >= ``self.num_blocks``.

        Raises:
            ValueError if ``new_num_blocks < self.num_blocks``.
            RuntimeError if the cache was frozen for RDMA
            (``freeze_for_rdma``) — a registered MR pins the current
            allocation, so reallocating it would orphan the registration.
        """
        if getattr(self, "_rdma_frozen", False):
            raise RuntimeError(
                "Cannot resize an RDMA-registered KV cache: the backing "
                "tensor is a registered memory region and its address/length "
                "were captured at registration time. Reallocate before "
                "registering, or deregister first."
            )
        if new_num_blocks < self.num_blocks:
            raise ValueError(
                f"PagedKVCache.resize: shrink not supported "
                f"(have {self.num_blocks}, asked {new_num_blocks})"
            )
        if new_num_blocks == self.num_blocks:
            return
        old = self.cache
        new = torch.zeros(
            (self.num_layers, 2, new_num_blocks, self.num_kv_heads,
             self.block_size, self.head_dim),
            dtype=self.dtype, device=self.device,
        )
        # Preserve K and V contents for layers 0..num_layers, dim-2 0..old_num_blocks.
        # We slice across the block axis (dim 2) — the layout puts blocks before
        # heads/slots so this is a contiguous copy.
        new[:, :, :self.num_blocks].copy_(old)
        self.cache = new
        self.num_blocks = new_num_blocks
        # Free the old tensor proactively. Under the VMM allocator this returns
        # the pages to the pool (kept mapped — pool's design); under the default
        # allocator it goes back to the caching pool.
        del old

    def host_tier_spec(self, model=None):
        """Declarative `tnd.kv_host_tier.HostTierSpec` for this dense paged pool.

        If ``model`` defines ``host_tier_spec(kv_cache)``, delegates to it (for
        example, hybrid models adding state checkpoint planes). Otherwise
        returns the dense block pool, preserving legacy ``host_tier_tensors`` /
        ``host_tier_tags`` hooks and recording ``refill_tokens`` when a window
        ring is attached."""
        if model is not None:
            fn = getattr(model, "host_tier_spec", None)
            if callable(fn):
                return fn(self)
        from tnd.kv_host_tier import (
            HostTierSpec, StateCheckpointPolicy, WindowPlanePolicy, dense_pool_tensors,
        )
        spaces = {"blocks": dense_pool_tensors(self)}
        extra = getattr(model, "host_tier_tensors", None)
        for name, tensors in (extra() if callable(extra) else {}).items():
            if name != "planes" or not tensors:
                raise ValueError(
                    f"{type(model).__name__}.host_tier_tensors: the only extra index "
                    f"space is a non-empty 'planes', got {name!r} with {len(tensors)} tensor(s)"
                )
            spaces[name] = list(tensors)
        plane_policy = None
        if "planes" in spaces:
            tag_hook = getattr(model, "host_tier_tags", None)
            tags = (tag_hook() if callable(tag_hook) else {}) or {}
            if "planes" in tags:
                toks, why = model.host_tier_plane_session()
                plane_policy = StateCheckpointPolicy(
                    tags=tags["planes"], session_tokens=int(toks), session_why=str(why),
                )
            else:
                plane_policy = WindowPlanePolicy()
        ring = getattr(self, "window_ring", None)
        refill_tokens = 0
        if ring is not None and hasattr(ring, "layout") and callable(
                getattr(ring.layout, "refill_blocks", None)):
            refill_tokens = int(ring.layout.refill_blocks(self.block_size)) * int(self.block_size)
        space = getattr(self, "space", None)
        mapped = (lambda: space.blocks) if getattr(space, "blocks", None) is not None else None
        return HostTierSpec(
            family="dense",
            spaces=spaces,
            logical_gpu_blocks=int(self.num_blocks),
            mapped_blocks=mapped,
            plane_policy=plane_policy,
            refill_tokens=refill_tokens,
        )


class WindowRingKV:
    """The window layers' KV pool of a model with a window ring (gpt-oss).

    `tnd.kv_spec.WindowRingLayout` says which layers are window layers. Each request
    owns ring ``r`` of ``ring_blocks`` (R) blocks, ring block ids
    ``[r * R, r * R + R)``, handed out by the C++ block manager
    (`BlockManager::enable_window_ring`); the batch carries the ring's block table,
    lengths and slot mapping (``window_block_table`` / ``window_seq_lens`` /
    ``window_slot_mapping``). ``cache`` is a `PagedKVCache` of the window layers
    only, ``max_seqs x R`` blocks, indexed by `WindowRingLayout.kv_index`. Fixed
    size: it never grows with the block pool."""

    def __init__(self, layout, *, max_seqs: int, block_size: int, num_kv_heads: int,
                 head_dim: int, dtype, device):
        self.layout = layout
        self.max_seqs = int(max_seqs)
        self.block_size = int(block_size)
        self.ring_blocks = int(layout.ring_blocks(block_size))
        self.cache = PagedKVCache(
            num_layers=len(layout.window_layers), num_kv_heads=num_kv_heads,
            head_dim=head_dim, num_blocks=self.max_seqs * self.ring_blocks,
            block_size=block_size, dtype=dtype, device=device)

    def memory_bytes(self) -> int:
        return self.cache.memory_bytes()


class ArenaOwnedKVCache(PagedKVCache):
    """The runner's cache handle for a model that owns its KV arenas.

    DeepSeek-V4 (`V4ForCausalLM`) reads none of the generic K/V cache: it takes
    `num_blocks` and `block_size` from this object and allocates its window pool,
    compressor accumulators and entry arenas itself on the first forward
    (`deepseek_v4_runner._window`). Allocating the generic cache anyway cost
    43 layers x K,V x 512 x 128 x 2 B = 10.75 MiB per block that nothing read
    -- 21.5 GiB at 2,048 blocks on the 2026-09-14 runs.

    This subclass keeps every attribute the runner, the graph runner and
    `serve.py` touch (`num_blocks`, `block_size`, `dtype`, `k_scale`,
    `_flashinfer_runner`, ...) but backs `cache` with a one-block tensor, and
    reports `memory_bytes()` as the model's own arena bytes so the log and the
    auto-sizer describe what is actually resident.
    """

    def __init__(self, num_layers, num_kv_heads, head_dim, num_blocks, block_size,
                 dtype, device, *, arena_bytes_per_block: int):
        super().__init__(num_layers=num_layers, num_kv_heads=num_kv_heads,
                         head_dim=head_dim, num_blocks=1, block_size=block_size,
                         dtype=dtype, device=device)
        self.num_blocks = int(num_blocks)
        self.arena_bytes_per_block = int(arena_bytes_per_block)

    def memory_bytes(self) -> int:
        return self.arena_bytes_per_block * self.num_blocks

    def resize(self, new_num_blocks: int) -> None:        # the arenas are the model's
        self.num_blocks = int(new_num_blocks)

    def host_tier_spec(self, model=None):
        """Delegate host-tier declaration to the owning model's ``host_tier_spec``."""
        if model is None:
            raise ValueError(
                f"{type(self).__name__} needs the model to declare its arena host_tier_spec"
            )
        fn = getattr(model, "host_tier_spec", None)
        if not callable(fn):
            raise NotImplementedError(
                f"kv host tier: {type(model).__name__} does not implement host_tier_spec "
                f"for {type(self).__name__}"
            )
        return fn(self)

class MLAPagedKVCache:
    """Manages a paged latent KV cache for Multi-head Latent Attention (MLA).

    Sibling to :class:`PagedKVCache`. DeepSeek-V2/V3-style MLA stores a single
    compressed latent per token instead of a (key, value) pair with a head
    dimension. There is no K/V split and no head dimension in the cache.

    Layout: [num_layers, num_blocks, block_size, kv_lora_rank + qk_rope_head_dim]

    The trailing latent width is ``latent_dim = kv_lora_rank + qk_rope_head_dim``:
        * ``[..., :kv_lora_rank]``  → compressed KV (``ckv``), what W_UK/W_UV
          absorb against.
        * ``[..., kv_lora_rank:]``  → the RoPE'd positional key piece (``kpe``),
          a single MQA head broadcast to all query heads.

    These two trailing slices are exactly what FlashInfer's
    ``BatchMLAPagedAttentionWrapper.run(q_nope, q_pe, ckv_cache, kpe_cache)``
    consumes (the validated SGLang strided-slice pattern — one buffer, two views,
    no whole-cache ``.contiguous()``).

    This class deliberately does NOT expose ``key_cache()`` / ``value_cache()`` /
    ``num_kv_heads`` so that any accidental routing through the standard
    ``decode_attention_cuda`` dispatch fails loud and immediately. The
    ``_flashinfer_runner`` / ``_flashinfer_prefill_runner`` attributes are set to
    ``None`` so the standard if-chain's ``getattr``/attribute accesses stay safe;
    the live MLA runner is attached at ``_mla_runner`` by the model runner.
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        space=None,
    ):
        self.num_layers = num_layers
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.latent_dim = kv_lora_rank + qk_rope_head_dim
        self.dtype = dtype
        self.device = device
        # A `tnd.kv_growth.KvSpace` when the pool can grow (see PagedKVCache).
        self.space = space

        self.cache = kv_full(
            space, (num_layers, num_blocks, block_size, self.latent_dim),
            1, dtype, device,
        )

        # Attention-backend / runner handles. The standard FlashInfer dispatch
        # checks these via getattr; keeping them None guarantees the standard
        # if-chain never fires for an MLA cache. The MLA runner is attached at
        # _mla_runner by model_runner_base; _attn_backend holds the
        # MLAAttentionBackend.
        self._flashinfer_runner = None
        self._flashinfer_prefill_runner = None
        self._mla_runner = None
        self._attn_backend = None

        # See PagedKVCache._rdma_frozen. MLA defines NO resize() at all (the
        # latent arena is sized once at construction), so the flag has no
        # in-class guard to arm today; it exists so a future resize() (or a
        # caller) can honour the same "registered MR pins the allocation"
        # contract without a second source of truth.
        self._rdma_frozen: bool = False

    def freeze_for_rdma(self) -> None:
        """Pin this cache's backing tensor against reallocation for RDMA.

        Same contract as :meth:`PagedKVCache.freeze_for_rdma`. This class has
        no ``resize`` method (its ``cache`` is allocated once), so the flag is
        a marker for future resize paths — it is set on registration so the
        invariant is recorded on the object rather than only in the hook.
        """
        self._rdma_frozen = True

    def latent_cache(self, layer_idx: int) -> torch.Tensor:
        """Return the per-layer latent cache: [num_blocks, block_size, latent_dim] (zero-copy)."""
        return self.cache[layer_idx]

    def ckv_cache(self, layer_idx: int) -> torch.Tensor:
        """Return the compressed-KV view: [num_blocks, block_size, kv_lora_rank]."""
        return self.cache[layer_idx][..., : self.kv_lora_rank]

    def kpe_cache(self, layer_idx: int) -> torch.Tensor:
        """Return the RoPE'd positional-key view: [num_blocks, block_size, qk_rope_head_dim]."""
        return self.cache[layer_idx][..., self.kv_lora_rank :]

    def write(
        self,
        layer_idx: int,
        slot_mapping: torch.Tensor,
        latent: torch.Tensor,
    ) -> None:
        """Write the per-token latent to cache at positions given by slot_mapping.

        Python fallback. Prefer torch.ops.tnd_paged.reshape_and_cache_mla when
        available. A ``slot < 0`` sentinel skips the token (embed/pad convention,
        consistent with the v36 graph fix).

        Args:
            layer_idx: Transformer layer index.
            slot_mapping: [num_tokens] flat slot indices (block_id * block_size + offset).
            latent: [num_tokens, latent_dim].
        """
        valid = slot_mapping >= 0
        if valid.all():
            slots = slot_mapping
            src = latent
        else:
            slots = slot_mapping[valid]
            src = latent[valid]
        block_ids = slots // self.block_size
        block_offsets = slots % self.block_size
        # cache[layer, block, slot, dim] = latent[token, dim]
        self.cache[layer_idx, block_ids, block_offsets, :] = src

    def memory_bytes(self) -> int:
        return self.cache.nelement() * self.cache.element_size()

    def host_tier_spec(self, model=None):
        """Declarative `tnd.kv_host_tier.HostTierSpec` for the MLA latent pool.

        Layout is ``[num_layers, num_blocks, block_size, latent_dim]`` (block
        axis 1). Supports growable ``KvSpace`` pools via ``mapped_blocks``."""
        if model is not None:
            fn = getattr(model, "host_tier_spec", None)
            if callable(fn):
                return fn(self)
        from tnd.kv_host_tier import HostTierSpec, PoolTensor
        space = getattr(self, "space", None)
        mapped = (lambda: space.blocks) if getattr(space, "blocks", None) is not None else None
        return HostTierSpec(
            family="mla",
            spaces={"blocks": [PoolTensor("latent", lambda: self.cache, axis=1)]},
            logical_gpu_blocks=int(self.num_blocks),
            mapped_blocks=mapped,
        )


# ---------------------------------------------------------------------------
# DeepSeek-V4 per-ratio compressed KV pools (wave 1 — additive, no changes to
# MLAPagedKVCache above).
#
# Reference: docs/models/reference/deepseek-v4-flash/model.py:473-474
#   kv_cache_size = window_size + (max_seq_len // ratio if ratio else 0)
#   — per-layer cache = window + compressed when ratio > 0; window-only when 0.
#
# Reference: docs/models/reference/deepseek-v4-flash/model.py:518-533
#   Prefill (start_pos == 0): split-rotate into the window ring:
#     if seqlen <= win:  kv_cache[:bsz, :seqlen] = kv
#     else:  cutoff = seqlen % win
#            kv_cache[:bsz, cutoff:win], kv_cache[:bsz, :cutoff] =
#                kv[:, -win:].split([win - cutoff, cutoff], dim=1)
#   Decode (start_pos > 0): ring write at start_pos % win:
#     kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
# ---------------------------------------------------------------------------

import math as _math
from typing import List, Tuple, Literal

# Pool kind identifiers used in the per-layer map.
#   "window"    — sliding-window ring (every layer, including ratio==0 layers)
#   "compress"  — per-ratio compressed KV pool (ratio 4 or 128)
#   "index"     — indexer's own compressed KV pool (ratio 4 only)
PoolKind = Literal["window", "compress", "index"]


class V4WindowPool:
    """Fixed-size sliding-window KV ring pool — one ring per layer.

    Memory model (reference model.py:473, 518-533):
      * Each layer reserves ``ceil(window / block_size)`` blocks per sequence.
      * The ring has ``window`` token slots; decode writes at ``start_pos % window``
        and prefill splits-rotates the first ``window`` tokens into the ring.

    The pool is a flat tensor ``[num_layers, max_seqs, window, entry_width]``
    so each (layer, seq) ring is a contiguous slice.  ``block_size`` is kept
    for budget arithmetic and future paged allocation but the ring itself is
    a simple circular buffer — the block grid is ``ceil(window / block_size)``
    blocks per (layer, seq).

    This class is the Python budget/shape mirror the C++ V4PoolAllocator is
    tested against.  It does NOT replace the GPU paged cache.
    """

    def __init__(
        self,
        num_layers: int,
        window: int = 128,
        entry_width: int = 512,
        block_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        max_seqs: int = 1,
        device: torch.device | str | None = None,
    ):
        if window <= 0:
            raise ValueError("window must be > 0")
        if block_size <= 0:
            raise ValueError("block_size must be > 0")
        self.num_layers = num_layers
        self.window = window
        self.entry_width = entry_width
        self.block_size = block_size
        self.dtype = dtype
        self.max_seqs = max_seqs
        self.blocks_per_seq_per_layer = _math.ceil(window / block_size)
        # [num_layers, max_seqs, window, entry_width]
        self.cache = torch.zeros(
            num_layers, max_seqs, window, entry_width, dtype=dtype, device=device
        )

    # -- ring write helpers (mirror model.py:518-533) -------------------------

    def write_prefill(self, layer_idx: int, seq_idx: int, kv: torch.Tensor) -> None:
        """Prefill split-rotate into the window ring (model.py:518-523).

        ``kv`` is ``[seqlen, entry_width]``.  When ``seqlen <= window`` the
        tokens land at the front.  When ``seqlen > window`` only the last
        ``window`` tokens are kept, split-rotated so that the oldest in-window
        token is at index ``cutoff`` and the sequence wraps around.
        """
        seqlen = kv.size(0)
        win = self.window
        ring = self.cache[layer_idx, seq_idx]
        if seqlen <= win:
            ring[:seqlen] = kv
        else:
            cutoff = seqlen % win
            if cutoff == 0:
                ring[:] = kv[-win:]
            else:
                tail = kv[-win:]
                ring[cutoff:win] = tail[: win - cutoff]
                ring[:cutoff] = tail[win - cutoff:]

    def write_decode(self, layer_idx: int, seq_idx: int, start_pos: int, kv: torch.Tensor) -> None:
        """Decode ring write at ``start_pos % window`` (model.py:530)."""
        self.cache[layer_idx, seq_idx, start_pos % self.window] = kv

    # -- budget arithmetic ----------------------------------------------------

    def blocks_per_seq(self) -> int:
        """Total blocks per sequence across all layers."""
        return self.num_layers * self.blocks_per_seq_per_layer

    def memory_bytes(self) -> int:
        return self.cache.nelement() * self.cache.element_size()


class V4CompressedPool:
    """Per-ratio compressed KV pool — one entry per ``ratio`` tokens.

    One pool instance per DISTINCT compression ratio (4 and 128).  Multiple
    layers sharing the same ratio map into this pool at different
    ``layer_idx_in_pool`` offsets, so the per-layer map entry is
    ``("compress", layer_idx_in_pool)``.

    Memory model (reference model.py:473):
      kv_cache_size = max_seq_len // ratio
      Each compressed entry is ``entry_width`` elements (head_dim=512 for the
      attention compressor; index_head_dim=128 for the indexer's own
      compressor).

    The pool tensor is ``[num_layers_at_ratio, max_seqs, max_seq_len // ratio,
    entry_width]``.

    Prefix-cache invariant (documented for the C++ side):
      A compressed block at index ``k`` covers exactly ``ratio * block_size``
      contiguous tokens ``[k * ratio * B, (k + 1) * ratio * B)`` when paged at
      ``block_size`` granularity.  Reuse is legal only at committed full-block
      boundaries.  At ratio 4 the online compressor carries cross-block
      ``kv_state`` (model.py:300-359), so a compressed block is NOT a pure
      function of its own token window — the state is stored alongside the
      block (store-vs-recompute: we store).
    """

    def __init__(
        self,
        ratio: int,
        num_layers_at_ratio: int,
        entry_width: int = 512,
        block_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        max_seqs: int = 1,
        max_seq_len: int = 1_048_576,
        device: torch.device | str | None = None,
    ):
        if ratio <= 0:
            raise ValueError("ratio must be > 0 for a compressed pool")
        if num_layers_at_ratio <= 0:
            raise ValueError("num_layers_at_ratio must be > 0")
        self.ratio = ratio
        self.num_layers_at_ratio = num_layers_at_ratio
        self.entry_width = entry_width
        self.block_size = block_size
        self.dtype = dtype
        self.max_seqs = max_seqs
        self.max_seq_len = max_seq_len
        self.num_entries = max_seq_len // ratio
        # [num_layers_at_ratio, max_seqs, num_entries, entry_width]
        self.cache = torch.zeros(
            num_layers_at_ratio, max_seqs, self.num_entries, entry_width,
            dtype=dtype, device=device,
        )

    def write(self, layer_idx_in_pool: int, seq_idx: int, entry_idx: int, kv: torch.Tensor) -> None:
        """Write one compressed entry at ``entry_idx = start_pos // ratio``."""
        self.cache[layer_idx_in_pool, seq_idx, entry_idx] = kv

    def read(self, layer_idx_in_pool: int, seq_idx: int, entry_idx: int) -> torch.Tensor:
        return self.cache[layer_idx_in_pool, seq_idx, entry_idx]

    # -- budget arithmetic ----------------------------------------------------

    def entries_per_seq(self) -> int:
        return self.num_entries

    def blocks_per_seq(self) -> int:
        """Blocks per sequence at ``block_size`` granularity.

        Each entry is one token-slot; ``block_size`` entries fit per block.
        """
        return _math.ceil(self.num_entries / self.block_size) * self.num_layers_at_ratio

    def memory_bytes(self) -> int:
        return self.cache.nelement() * self.cache.element_size()

    def per_token_bytes(self) -> int:
        """Per-token memory across all layers in this pool.

        Each entry covers ``ratio`` tokens and is ``entry_width * elem_size``
        bytes, so per-token = ``entry_width * elem_size / ratio`` per layer.
        """
        elem = self.cache.element_size()
        return self.num_layers_at_ratio * (self.entry_width * elem // self.ratio)


# ---------------------------------------------------------------------------
# Per-layer pool map builder
# ---------------------------------------------------------------------------

def build_v4_pool_map(
    compress_ratios: List[int],
    head_dim: int = 512,
    index_head_dim: int = 128,
    window: int = 128,
    block_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    max_seqs: int = 1,
    max_seq_len: int = 1_048_576,
    device: torch.device | str | None = None,
) -> Tuple[V4WindowPool, dict, List[Tuple[PoolKind, int]]]:
    """Build the V4 pool set + per-layer map from ``compress_ratios``.

    Returns ``(window_pool, compressed_pools, layer_map)`` where:
      * ``window_pool`` — a single :class:`V4WindowPool` for ALL layers
        (including the MTP trailing entry, which is window-only).
      * ``compressed_pools`` — ``{ratio: V4CompressedPool}`` for each distinct
        non-zero ratio.  Ratio-4 layers also get an indexer pool stored under
        the key ``("index", 4)``.
      * ``layer_map`` — ``[(pool_kind, layer_idx_in_pool), ...]`` indexed by
        layer_id (0-based).  Each entry is either:
          ``("window", layer_id)``  — window-only layer (ratio == 0)
          ``("compress", idx)``     — compressed KV at this pool offset
          plus a parallel ``index_map`` for ratio-4 layers' indexer pools.

    The MTP trailing entry (last element of ``compress_ratios``, ratio == 0)
    is one more window-only layer — present but Phase-3 (not activated).
    """
    n_total = len(compress_ratios)
    if n_total == 0:
        raise ValueError("compress_ratios must not be empty")

    # Count layers per distinct ratio
    distinct_ratios = sorted(set(r for r in compress_ratios if r > 0))
    ratio_counts: dict[int, int] = {}
    for r in compress_ratios:
        if r > 0:
            ratio_counts[r] = ratio_counts.get(r, 0) + 1

    # Build the window pool for ALL layers (including MTP)
    window_pool = V4WindowPool(
        num_layers=n_total,
        window=window,
        entry_width=head_dim,
        block_size=block_size,
        dtype=dtype,
        max_seqs=max_seqs,
        device=device,
    )

    # Build one compressed pool per distinct ratio
    compressed_pools: dict = {}
    for r in distinct_ratios:
        compressed_pools[r] = V4CompressedPool(
            ratio=r,
            num_layers_at_ratio=ratio_counts[r],
            entry_width=head_dim,
            block_size=block_size,
            dtype=dtype,
            max_seqs=max_seqs,
            max_seq_len=max_seq_len,
            device=device,
        )
    # Indexer pool: only ratio-4 layers have an Indexer (model.py:468-469)
    if 4 in distinct_ratios:
        compressed_pools[("index", 4)] = V4CompressedPool(
            ratio=4,
            num_layers_at_ratio=ratio_counts[4],
            entry_width=index_head_dim,
            block_size=block_size,
            dtype=dtype,
            max_seqs=max_seqs,
            max_seq_len=max_seq_len,
            device=device,
        )

    # Per-layer map: (pool_kind, layer_idx_in_pool)
    layer_map: List[Tuple[PoolKind, int]] = []
    # Parallel indexer map (same length, None for non-index layers)
    index_map: List[int | None] = []

    compress_offsets: dict[int, int] = {r: 0 for r in distinct_ratios}
    index_offset = 0

    for layer_id, ratio in enumerate(compress_ratios):
        if ratio == 0:
            layer_map.append(("window", layer_id))
            index_map.append(None)
        else:
            idx = compress_offsets[ratio]
            compress_offsets[ratio] += 1
            layer_map.append(("compress", idx))
            if ratio == 4:
                index_map.append(index_offset)
                index_offset += 1
            else:
                index_map.append(None)

    # Attach the index_map to the returned compressed_pools dict for easy access
    compressed_pools["_index_map"] = index_map
    return window_pool, compressed_pools, layer_map


def v4_per_token_budget(
    compress_ratios: List[int],
    head_dim: int = 512,
    index_head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Compute the per-token KV memory budget in bytes for a V4 config.

    = sum over layers of (compressed_kv_per_token + indexer_per_token)
      where compressed_kv_per_token = head_dim * elem_size / ratio
            indexer_per_token       = index_head_dim * elem_size / 4  (ratio-4 only)

    This is the pure arithmetic the budget test asserts — it does not allocate.
    """
    elem = torch.tensor([], dtype=dtype).element_size()
    total = 0
    for ratio in compress_ratios:
        if ratio > 0:
            total += head_dim * elem // ratio
            if ratio == 4:
                total += index_head_dim * elem // 4
    return total


def v4_window_budget(
    compress_ratios: List[int],
    window: int = 128,
    head_dim: int = 512,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Fixed window KV budget: ``num_hidden_layers * window * head_dim * elem``.

    Uses ``len(compress_ratios) - 1`` hidden layers (the last entry is MTP).
    """
    elem = torch.tensor([], dtype=dtype).element_size()
    n_hidden = len(compress_ratios) - 1
    return n_hidden * window * head_dim * elem


class V4PagedKVCache:
    """Per-layer compressed latent KV pools for DeepSeek-V4 (CSA + HCA).

    Sibling to :class:`MLAPagedKVCache`, not a replacement: V2/V3/GLM keep the
    uniform layout, which is correct for them.

    WHY THIS EXISTS. V2/V3 MLA stores one latent per token on every layer, so
    ``MLAPagedKVCache`` can hold a single tensor
    ``[num_layers, num_blocks, block_size, latent_dim]`` and stride it uniformly.
    V4 compresses by a **different ratio on every layer** (``compress_ratios``):
    0 means uncompressed, 4 is CSA, 128 is HCA. A uniform stride cannot express
    that. Keeping one anyway costs ~8x the memory on V4-Flash (43.0 KiB/token
    against 5.41 at the true entry width 512) and is the difference between a
    1M-token sequence costing 5.4 GiB and 43 GiB.

    THE LAYOUT. One pool per distinct NON-ZERO ratio. The pool for ratio ``r``
    holds only the layers at that ratio and gives each logical block
    ``entries_per_block(r) = block_size // r`` entries. Ratio-0 layers are
    window-only and get NO pool (the ``entries_per_block(0) = block_size``
    arithmetic is kept for tests, but nothing allocates or reads pool 0).
    Every pool is indexed by the SAME logical block id -- only the depth
    differs -- so the C++ ``BlockManager`` and its free list are untouched.
    That single-id-space property is what keeps 2c out of the C++ core.

    THE INDEXER POOL. Ratio-4 layers also persist one lightning-indexer key per
    closed entry, ``index_head_dim`` wide. Pass ``index_head_dim`` and the cache
    owns that arena too -- row-identical to the ratio-4 pool, allocated with it,
    and counted by ``bytes_per_token``/``pool_bytes`` -- so ``V4PagedCompressor``
    binds its indexer lane to budgeted, eager storage instead of growing an
    unbudgeted tensor at first write (a CUDA-graph capture hazard).

    THE CONSTRAINT THIS ENFORCES. A logical block must hold a whole number of
    compressed entries. With ``block_size=16`` (TND's default) a ratio-128 layer
    would get 16/128 = 0.125 entries per block, which is not a layout -- it is a
    silently wrong stride. So ``block_size % max_ratio == 0`` is required and a
    violation raises here, before anything is allocated. TND's default block size
    is too small for V4: 128 or 256 is required.

    THE WINDOW POOL. Compressed layers discard the detail the recent-token
    branch needs (``sliding_window`` = 128 on both variants), so an
    uncompressed window arena is carried per sequence, for every layer, on
    top of the pools. The SERVING path passes ``sliding_window=0`` (see
    :func:`build_v4_kv_cache`): the runner's ``V4PagedWindow`` block-addressed
    arena is the live window storage there, and a window tensor in this cache
    would be dead -- allocated, never read. A non-zero ``sliding_window`` is
    the standalone-rig mode, where this cache owns the window itself.

    Nothing fills these pools yet -- the compression kernels are 2d and the
    attention that reads them is 2f. This item makes the layout exist and be
    addressable.
    """

    def __init__(
        self,
        compress_ratios,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        entry_width: int,
        sliding_window: int = 0,
        max_num_seqs: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        allocate: bool = True,
        index_head_dim: int | None = None,
        spare_blocks: int = 0,
        space=None,
        index_mx4: bool = False,
        index_format: str = "native",
        entries_format: str = "native",
        rope_dim: int = 0,
    ):
        """``index_format``: the indexer keys' storage format (`tnd.kv_spec`,
        plan-2026-11-17 S2). ``"native"``: ``index_pool`` in ``dtype``.
        ``"mxfp4"``: no ``index_pool``; the keys live ONLY in ``index_mx4_pool``
        (68 B a 128-wide key), and ``index_mx4`` (a copy beside native keys) is off.

        ``index_mx4``: also own ``index_mx4_pool``, the MXFP4 copies of the
        indexer keys the DeepGEMM decode score reads (`tnd.kernels.v4_index_dg`):
        ``[n_csa, num_blocks + spare, entries_per_block(4) * (index_head_dim / 2 +
        index_head_dim / 32)]`` uint8, 68 B a key at 128 dims beside the 256 of the
        bf16 key. Counted by ``bytes_per_token`` and ``pool_bytes``.

        ``space``: a `tnd.kv_growth.KvSpace` when the pool can grow. Then
        ``num_blocks`` is the space's capacity, the trash block sits past it, and
        the runner's own arenas (`V4ForCausalLM._window`) come from the same
        space (the growable KV pool, `tnd.kv_growth`).

        ``spare_blocks``: extra blocks allocated in every pool PAST the
        allocator's ids ``0 .. num_blocks-1``. The runner needs one: its
        batched prefill writes and the CUDA-graph runner's dummy rows discard
        into block ``num_blocks`` (``trash_block``), which no sequence owns.
        ``num_blocks`` stays the block manager's count; ``pool_bytes`` counts
        the spare (it is real memory), ``bytes_per_token`` does not (it is
        per token)."""
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if spare_blocks < 0:
            raise ValueError(f"spare_blocks must be >= 0, got {spare_blocks}")
        ratios = list(compress_ratios)
        # `compress_ratios` carries one entry per layer PLUS one for the MTP head
        # (num_nextn_predict_layers). Flash: 44 entries for 43 layers. Taking the
        # whole list would count the MTP entry as a real layer and inflate the
        # per-token cost by 11.9% -- the error in the scope plan's own table.
        if len(ratios) < num_layers:
            raise ValueError(
                f"compress_ratios has {len(ratios)} entries but the model has "
                f"{num_layers} layers -- cannot decide a ratio for every layer."
            )
        self.trailing_ratios = ratios[num_layers:]
        ratios = ratios[:num_layers]
        if any((not isinstance(r, int)) or r < 0 for r in ratios):
            raise ValueError(f"compress_ratios must be non-negative ints, got {ratios}")

        self.ratios = ratios
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.spare_blocks = int(spare_blocks)
        self.block_size = block_size
        self.entry_width = entry_width
        self.sliding_window = sliding_window
        self.max_num_seqs = max_num_seqs
        self.dtype = dtype
        self.device = device
        self.space = space

        compressed = [r for r in ratios if r]
        self.max_ratio = max(compressed) if compressed else 1
        if compressed and block_size % self.max_ratio != 0:
            raise ValueError(
                f"block_size={block_size} cannot represent compress_ratios: the "
                f"largest ratio is {self.max_ratio}, so a logical block would hold "
                f"{block_size / self.max_ratio:g} compressed entries. A block must "
                f"hold a whole number of entries or the pool stride is silently "
                f"wrong. Require block_size % {self.max_ratio} == 0 -- use "
                f"{self.max_ratio} or a multiple of it (TND's default 16 is too "
                f"small for DeepSeek-V4)."
            )

        # layer -> (ratio, row within that ratio's pool)
        self.layer_slot: dict[int, tuple[int, int]] = {}
        counts: dict[int, int] = {}
        for li, r in enumerate(ratios):
            row = counts.get(r, 0)
            self.layer_slot[li] = (r, row)
            counts[r] = row + 1
        self.ratio_layer_counts = dict(sorted(counts.items()))

        self.pools: dict[int, "torch.Tensor"] = {}
        if allocate:
            # Ratio 0 gets NO pool: ratio-0 layers are window-only (the
            # stack builds them with no compressor and no indexer), and the
            # runner skips them (`if not r: continue`). A pools[0] tensor
            # would be dead storage -- allocated, counted by bytes_per_token,
            # never read by anyone.
            for r, n in self.ratio_layer_counts.items():
                if not r:
                    continue
                if entries_format == "fp8_page":
                    # FlashMLA's V4 page per block (`tnd.kv_storage.Fp8PageLane`)
                    from tnd.kv_spec import fp8_page_bytes
                    self.pools[r] = kv_full(
                        space, (n, num_blocks + self.spare_blocks,
                                fp8_page_bytes(self.entries_per_block(r), entry_width,
                                               rope_dim)),
                        1, torch.uint8, device)
                    continue
                self.pools[r] = kv_full(
                    space, (n, num_blocks + self.spare_blocks,
                            self.entries_per_block(r), entry_width),
                    1, dtype, device,
                )

        # THE INDEXER POOL. Every ratio-4 (CSA) layer also runs the lightning
        # indexer's own compressor at ``index_head_dim`` (128 on V4), and its
        # per-entry keys must persist or nothing can score closed blocks past
        # index_topk. When ``index_head_dim`` is given the cache OWNS that
        # arena -- one row per CSA layer, the SAME row the ratio-4 pool gives
        # the layer -- so ``bytes_per_token``/``pool_bytes`` count it and
        # ``V4PagedCompressor`` can bind its indexer lane to this storage
        # eagerly instead of lazily allocating a second arena at first write
        # (invisible to the two budget methods, so any pool sized from them
        # overcommits the device by ~1.3 KiB/token on Flash; and a tensor born
        # mid-forward cannot be replayed by a captured CUDA graph). Left None,
        # the cache carries no indexer storage and the budgets describe the
        # attention KV alone -- the pinned 5.41 KiB/token Flash figure.
        self.index_head_dim = index_head_dim
        n_csa = self.ratio_layer_counts.get(4, 0)
        if index_head_dim is not None:
            if index_head_dim <= 0:
                raise ValueError(
                    f"index_head_dim must be positive, got {index_head_dim}")
            if not n_csa:
                raise ValueError(
                    "index_head_dim was given but no layer compresses at "
                    "ratio 4; a model without CSA layers has no lightning "
                    "indexer, so budgeting its pool would be a lie")
        if entries_format not in ("native", "fp8_page"):
            raise ValueError(f"entries_format {entries_format!r}: 'native' or 'fp8_page'")
        self.entries_format = entries_format
        self.rope_dim = int(rope_dim)
        if index_format not in ("native", "mxfp4"):
            raise ValueError(f"index_format {index_format!r}: 'native' or 'mxfp4'")
        self.index_format = index_format if index_head_dim is not None else "native"
        keys_mx4 = self.index_format == "mxfp4"
        if keys_mx4:
            index_mx4 = True               # the pages below ARE the keys
        self.index_pool = None
        if allocate and index_head_dim is not None and not keys_mx4:
            self.index_pool = kv_full(
                space, (n_csa, num_blocks + self.spare_blocks,
                        self.entries_per_block(4), index_head_dim),
                1, dtype, device,
            )
        self.index_mx4 = bool(index_mx4 and index_head_dim is not None)
        self.index_mx4_pool = None
        if allocate and self.index_mx4:
            self.index_mx4_pool = kv_full(
                space, (n_csa, num_blocks + self.spare_blocks,
                        self.entries_per_block(4) * self._mx4_key_bytes()),
                1, torch.uint8, device,
            )

        self.window = None
        if allocate and sliding_window and max_num_seqs:
            self.window = torch.zeros(
                (num_layers, max_num_seqs, sliding_window, entry_width),
                dtype=dtype, device=device,
            )

        # Guarantee the standard FlashInfer dispatch never fires for a V4 cache,
        # the same fail-loud contract MLAPagedKVCache uses.
        self._flashinfer_runner = None
        self._flashinfer_prefill_runner = None
        self._mla_runner = None
        self._attn_backend = None

    # ---- layout arithmetic -------------------------------------------------

    @property
    def trash_block(self) -> int | None:
        """The first spare block's id -- where the runner discards writes it
        must not land anywhere live -- or None when no spare was allocated."""
        return self.num_blocks if self.spare_blocks else None

    def _mx4_key_bytes(self) -> int:
        """One MXFP4 indexer key: ``index_head_dim / 2`` code bytes + one scale byte
        per 32 dims (`tnd.kernels.v4_index_dg.entry_bytes`)."""
        return self.index_head_dim // 2 + self.index_head_dim // 32

    def entries_per_block(self, ratio: int) -> int:
        """KV entries one logical block occupies in the pool for ``ratio``."""
        return self.block_size if ratio == 0 else self.block_size // ratio

    def ratio_of(self, layer_idx: int) -> int:
        return self.layer_slot[layer_idx][0]

    def bytes_per_token(self) -> float:
        """Per-token KV cost across all layers, in bytes.

        This is the number 2c exists to move, and the gates are stated
        against it. It is EXACTLY :func:`v4_per_token_budget` for the same
        ratios/entry_width/index_head_dim/dtype, by construction: ratio-0
        layers are skipped (they allocate no pool -- their KV lives in the
        window arena), so the value is ``sum(n * w / r for r > 0) + indexer
        term`` -- the same terms, the same weights, as the pure-arithmetic
        budget the pool sizer uses.

        The ratio-0 pools this method used to count were DEAD storage --
        allocated, never read by anything -- and cost 2.0 KiB/token on
        V4-Flash ({0:2, 4:21, 128:20}) at the true entry width 512; they are
        removed, and the figure dropped with them. A pool sized from this
        number now allocates exactly what ``pool_bytes`` reports.

        The figure scales with the declared ``entry_width`` -- 512 on both V4
        variants (the 64 rope dims are INSIDE head_dim, not additive) -- so
        at width 512, bf16, V4-Flash is 5.41 KiB/token
        (21*512*2//4 + 20*512*2//128 = 5,536 B/token).

        When the cache owns the indexer pool (``index_head_dim`` set) the
        lightning-indexer keys are counted too -- ``index_head_dim * elem / 4``
        per CSA layer, the same term :func:`v4_per_token_budget` carries -- so
        a pool sized from this number cannot oversubscribe the device by the
        indexer arena (~1.3 KiB/token on Flash).
        """
        elem = torch.empty((), dtype=self.dtype).element_size()
        w = self.entry_width * elem
        if self.entries_format == "fp8_page":
            from tnd.kv_spec import fp8_page_bytes
            total = sum(n * fp8_page_bytes(self.entries_per_block(r), self.entry_width,
                                           self.rope_dim) / self.block_size
                        for r, n in self.ratio_layer_counts.items() if r)
        else:
            total = sum(n * w / r
                        for r, n in self.ratio_layer_counts.items() if r)
        if self.index_head_dim is not None and self.index_format == "native":
            total += (self.ratio_layer_counts.get(4, 0)
                      * self.index_head_dim * elem / 4)
        if self.index_mx4:
            total += self.ratio_layer_counts.get(4, 0) * self._mx4_key_bytes() / 4
        return total

    def window_bytes_per_seq(self) -> int:
        """Fixed per-sequence window cost, in bytes -- standalone rigs only.

        The serving path passes ``sliding_window=0`` (see
        :func:`build_v4_kv_cache`) and the runner's ``V4PagedWindow`` owns the
        window arena, so this is 0 there. A cache built with a non-zero
        ``sliding_window`` owns its window and reports this cost.
        """
        if not (self.sliding_window and self.num_layers):
            return 0
        return (self.num_layers * self.sliding_window * self.entry_width
                * torch.empty((), dtype=self.dtype).element_size())

    def pool_bytes(self) -> int:
        total = sum(p.numel() * p.element_size() for p in self.pools.values())
        if self.index_pool is not None:
            total += self.index_pool.numel() * self.index_pool.element_size()
        if self.index_mx4_pool is not None:
            total += self.index_mx4_pool.numel()
        return total

    # ---- views -------------------------------------------------------------
    def latent_cache(self, layer_idx: int):
        """``[num_blocks, entries_per_block, entry_width]`` for one layer (zero-copy)."""
        r, row = self.layer_slot[layer_idx]
        if not r:
            raise ValueError(
                f"layer {layer_idx} is ratio-0 (window-only); its KV lives in "
                f"the window arena, not a pool -- there is no pool for ratio 0")
        return self.pools[r][row]

    def window_cache(self, layer_idx: int):
        """``[max_num_seqs, sliding_window, entry_width]`` for one layer, or None."""
        if self.window is None:
            return None
        return self.window[layer_idx]

    # ---- paged addressing ---------------------------------------------------

    def flat_pool(self, ratio: int):
        """A ratio's pool viewed as ``[n_layers, num_blocks * entries_per_block, width]``.

        Flattening is what lets attention gather with a single slot index -- the
        same shape of address TND already uses for ``slot_mapping``.
        """
        p = self.pools[ratio]
        n_layers, nb, epb, w = p.shape
        return p.reshape(n_layers, nb * epb, w)

    def entry_slots(self, ratio: int, block_ids, n_entries: int, device=None):
        """Flat pool slots for a sequence's first ``n_entries`` compressed entries.

        A logical block spans ``block_size`` TOKENS, so at ratio ``r`` it holds
        ``block_size // r`` entries. Compressed entry ``i`` covers tokens
        ``[i*r, (i+1)*r)``, so it lives in logical block ``i // epb`` at offset
        ``i % epb``, and its flat slot is

            block_ids[i // epb] * epb + (i % epb)

        The stride is ``epb``, NOT ``block_size``. Using block_size would address
        a ratio-4 pool as if each block held 128 entries when it holds 32 --
        landing four blocks away, inside another sequence's KV, with every index
        still in range and nothing raised.
        """
        import torch as _t

        epb = self.entries_per_block(ratio)
        if n_entries <= 0:
            return _t.zeros(0, dtype=_t.long, device=device)
        idx = _t.arange(n_entries, device=device)
        blk = idx // epb
        off = idx % epb
        if not isinstance(block_ids, _t.Tensor):
            block_ids = _t.as_tensor(block_ids, device=device)
        need = int(blk[-1].item()) + 1
        if block_ids.numel() < need:
            raise IndexError(
                f"{n_entries} entries at ratio {ratio} span {need} logical "
                f"blocks but the sequence holds {block_ids.numel()}. The block "
                f"table and the entry count disagree; gathering anyway would "
                f"read another sequence's KV.")
        return (block_ids.to(device=device)[blk].long() * epb + off).long()

    def host_tier_spec(self, model=None):
        """Declarative `tnd.kv_host_tier.HostTierSpec` for DeepSeek-V4.

        Delegates to ``model.host_tier_spec(self)`` when available, else builds
        the spec from `tnd.kv_host_tier.v4_host_tier_spec`."""
        if model is None:
            raise ValueError("a DeepSeek-V4 cache needs the model for its window arena")
        fn = getattr(model, "host_tier_spec", None)
        if callable(fn):
            return fn(self)
        from tnd.kv_host_tier import v4_host_tier_spec
        return v4_host_tier_spec(self, model)


# ---------------------------------------------------------------------------
# V4 cache factory + the ONE ratio-recovery helper
# ---------------------------------------------------------------------------

def v4_ratios_sliced(config, num_layers: int | None = None) -> list[int] | None:
    """compress_ratios recovered from config.json if the HF class dropped it,
    sliced to num_layers (drops the trailing MTP entry), or None for non-V4.

    THE ONE DEFINITION. ``config.py`` has no second copy: its ``_v4_ratios``
    lazily aliases this helper (``tnd.kv_cache`` imports only torch at module
    scope, so the lazy import cannot cycle). Nothing else may define a second
    copy -- the previous model_runner_base twin sliced differently (it did
    not cut the trailing MTP entry) and a cache built from it over-charged
    the budget by ~11.9%.
    """
    try:
        from tnd.models.deepseek_v4 import compress_ratios_of
        ratios = compress_ratios_of(config)
    except Exception:
        return None
    if not ratios:
        return None
    if num_layers is None:
        num_layers = getattr(config, "num_hidden_layers", None)
    if num_layers is not None:
        ratios = list(ratios)[:num_layers]
    return ratios


def build_v4_kv_cache(
    config,
    num_layers: int,
    num_gpu_blocks: int,
    block_size: int,
    head_dim: int | None,
    max_batch_size: int,
    dtype: torch.dtype,
    device: str,
    spare_blocks: int = 1,
    space=None,
    index_mx4: bool = False,
    spec=None,
):
    """Build the DeepSeek-V4 per-ratio paged KV cache (CSA + HCA + indexer).

    ``spec``: the model's cache spec (`V4ForCausalLM.kv_cache_spec`,
    `tnd.kv_spec`). Given, it decides the indexer lanes: the MXFP4 copies exist
    when the spec has an ``index_keys_mx4`` lane, and the keys' own format is the
    ``index_keys`` lane's (``index_mx4`` is then ignored).

    ``index_mx4``: also the MXFP4 indexer-key pool of the DeepGEMM decode score
    (`V4ForCausalLM.index_mx4_on`, decided at load from the GPU and DeepGEMM).

    ONE SPARE BLOCK (``spare_blocks=1``): every pool gets block ``num_gpu_blocks``
    past the allocator's ids -- the runner's trash block. `V4ForCausalLM._window`
    binds its compressors onto these pools and needs somewhere to discard the
    batched prefill's pad rows and the CUDA-graph runner's dummy rows; without
    the spare it refuses to bind (a private arena would be the double
    allocation this builder exists to remove).

    The construction the server takes is the one the tests exercise. A V4
    config MUST yield a cache that OWNS the lightning indexer arena:
    ``V4ForCausalLM._compressors`` binds both its entry pools and its indexer
    lane to the cache's tensors, and when they are None the compressor
    self-allocates arenas the budget never counted. The generic
    :class:`PagedKVCache` has no ``index_pool``, so without this branch the
    attribute is always missing on a real V4 load.

    ``head_dim`` is the per-entry latent width (``entry_width`` -- the
    compressor's entry width; ``V4ForCausalLM._compressors`` enforces the
    match when it binds the pools). A ratio that cannot divide ``block_size``
    raises in :class:`V4PagedKVCache` -- loud and intended, since silently
    striding a partial entry corrupts the pool.

    NO WINDOW HERE: ``sliding_window=0`` deliberately. The serving path's
    window is the runner-owned ``V4PagedWindow`` block-addressed arena (built
    in ``V4ForCausalLM._window`` from this cache's num_blocks/block_size), so
    a window tensor in this cache would be dead -- allocated, never read. A
    standalone rig that wants the cache to own its window passes
    ``sliding_window``/``max_num_seqs`` to :class:`V4PagedKVCache` directly.
    """
    if not head_dim:
        raise ValueError(
            "DeepSeek-V4 needs a positive head_dim (the per-entry latent "
            f"width); got {head_dim!r}. Without it the per-ratio pools have no "
            "entry width and the cache cannot be sized."
        )
    from tnd.models.deepseek_v4 import v4_field

    ratios = v4_ratios_sliced(config, num_layers)
    index_format = "native"
    entries_format, rope_dim = "native", 0
    if spec is not None:
        index_mx4 = spec.lane("index_keys_mx4") is not None
        lane = spec.lane("index_keys")
        index_format = lane.format if lane is not None else "native"
        ent = next((ln for ln in spec.lanes if ln.name.startswith("entries_r")), None)
        if ent is not None:
            entries_format, rope_dim = ent.format, ent.rope
    return V4PagedKVCache(
        compress_ratios=ratios,
        num_layers=num_layers,
        num_blocks=num_gpu_blocks,
        block_size=block_size,
        entry_width=head_dim,
        sliding_window=0,
        max_num_seqs=max_batch_size,
        dtype=dtype,
        device=device,
        index_head_dim=int(v4_field(config, "index_head_dim", 128) or 128),
        spare_blocks=spare_blocks,
        space=space,
        index_mx4=index_mx4,
        index_format=index_format,
        entries_format=entries_format,
        rope_dim=rope_dim,
    )


# ---------------------------------------------------------------------------
# distributed_ops — the Python adapter over the native distributed backend.
#
# This is the ONLY Python surface of `_tnd_distributed` (the pybind module built
# by csrc/distributed/distributed_bindings.cpp when TND_ENABLE_RDMA=ON). It is
# imported BY NAME as a module: ``from tnd import kv_cache as distributed_ops``.
# Callers (serve.py, worker.py, model_runner.py) receive that module object;
# none of them imports ``_tnd_distributed`` directly, so the CPU-only default
# (module absent) is a single `ImportError` here rather than a load-order
# problem in each caller.
#
# CPU-only default: `_native` is None, ``rdma_enabled()`` is False and every
# other entry point either returns a safe no-op or raises the explicit
# "not loaded" RuntimeError. Nothing in this section runs at import time.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised on both branches by the rank-context tests
    from tnd import _tnd_distributed as _native
except ImportError:  # noqa: BLE001 - absence is the CPU-only default
    _native = None


def rdma_enabled() -> bool:
    """True when the native distributed backend is loaded and usable.

    The gate every distributed code path checks BEFORE doing anything: when
    this is False the pre-RDMA behavior must be byte-identical.
    """
    return _native is not None


def build_rank_context(manifest_path: str):
    """Parse the rank mesh at ``manifest_path`` and return this process's
    ``RankContext`` (global/local/group rank, cuda_ordinal, GPU/NIC identity,
    immutable mesh ``epoch_id``).

    Raises RuntimeError when the native backend is not loaded — the caller
    asked for distributed placement explicitly (TND_DISTRIBUTED_MANIFEST is
    set), so silently falling back to an unbound device is NOT allowed.
    """
    if _native is None:
        raise RuntimeError(
            "tnd_distributed_native not loaded: cannot build a RankContext "
            "(build with TND_ENABLE_RDMA=ON and make _tnd_distributed "
            "importable, or unset TND_DISTRIBUTED_MANIFEST)"
        )
    return _native.build_rank_context(manifest_path)


def register_kv_cache(tensor, label: str):
    """Register ``tensor``'s backing allocation as an RDMA memory region.

    ``tensor`` MUST be a ``torch.Tensor`` (or anything exposing
    ``__dlpack__``); the native side consumes its DLPack capsule and owns the
    backing until deregistration. Passing a wrapper object (PagedKVCache,
    V4PagedWindow, V4PagedCompressor) raises TypeError in the native layer —
    callers pass the tensor attribute (``.cache``, ``.pool``, ``.acc``/``.m``/
    ``.l``) instead.

    Returns an opaque handle for :func:`deregister_kv_cache`.
    """
    if _native is None:
        raise RuntimeError("tnd_distributed_native not loaded")
    return _native.register_kv_cache(tensor, label)


def deregister_kv_cache(handle) -> None:
    """Tear down one registration.

    Returns None on success. Raises RuntimeError when the native
    ``ibv_dereg_mr`` failed: the MR is still registered, the backing was NOT
    freed, and the process MUST stop serving (the failure propagates through
    ModelRunner.teardown() to the C++ fatal handler). There is deliberately no
    TeardownResult enum here — a caller that could branch on it could proceed
    to free memory a live MR still points at.
    """
    if _native is None:
        raise RuntimeError("tnd_distributed_native not loaded")
    return _native.deregister_kv_cache(handle)


def seal_registrations() -> None:
    """Close the registration set: no further registrations this process.

    Must be called BEFORE any CUDA graph capture, so a captured graph can
    never record a pointer into a pool that is registered afterwards. No-op
    when the native backend is absent.
    """
    if _native is None:
        return
    _native.seal_registrations()


def bind_thread(rank_ctx):
    """Bind the CALLING thread to the rank's CUDA device + cpuset.

    Returns an opaque handle for :func:`unbind_thread` (None when the native
    backend is absent). Must be called on the thread that will run engine
    work — the ServeLoop driver thread and the InferenceWorker's ``_drive``
    thread — never on the Python caller's thread.
    """
    if _native is None:
        return None
    return _native.bind_thread(rank_ctx)


def unbind_thread(handle) -> None:
    """Release a handle from :func:`bind_thread`. No-op when handle is None."""
    if _native is None:
        return
    if handle is not None:
        _native.unbind_thread(handle)

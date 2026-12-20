"""Shared init for the generation and embedding model runners.

Both runners need: a loaded HF model, dimensions for the paged KV cache,
an optional FlashInfer decode runner, and a serialization lock for
multi-thread safety. They diverge in what they do with the forward pass
(sampling vs pooling) and what task-specific machinery they own (Sampler
+ CUDA graph runner for generation; Pooler for embedding).

This base class is intentionally minimal — it does NOT define ``forward``;
each subclass implements its own. Subclasses MUST keep ``self.model``,
``self.config``, ``self.kv_cache``, ``self.device``, ``self.dtype``, and
``self._forward_lock`` available so existing helpers (attention.py,
flashinfer_attention.py, the C++ engine's expectations) keep working.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
import types

import torch

from tnd import flashinfer_toolchain
from tnd._ep_runner import ep_reserve_bytes
from tnd.config import tp_wiring_requested
from tnd.generation_config import resolve_eos_token_ids
from tnd.kv_cache import PagedKVCache, build_v4_kv_cache, v4_ratios_sliced
from tnd.model_loader import load_model
from tnd.model_runner_memlog import log_gpu_memory

logger = logging.getLogger(__name__)


def _probe_fp8_paged_prefill(*, num_qo_heads: int, num_kv_heads: int, head_dim: int,
                             block_size: int, model_dtype: torch.dtype,
                             device: str) -> str | None:
    """Run FlashInfer's paged prefill once over a tiny fp8 cache. ``None`` = it works,
    else the reason it does not (the caller logs it and leaves the prefill runner None).

    The row is the one a prefix hit or chunk 2+ makes: ``block_size`` tokens already in the
    cache and 2 new query tokens, so ``kv_len > q_len``. K and V hold 1.0, which e4m3 stores
    exactly at scale 1.0. Every softmax weight row sums to 1, so a correct kernel returns 1.0
    in every element whatever the query is. The check catches a wrong dtype or scale path
    (non-finite output, or a value away from 1.0), not only a missing kwarg.

    Construction and plan() alone do not exercise the kernel: a FlashInfer whose ``run()``
    lacks ``k_scale``/``v_scale`` fails only when called. Mirrors the decode probe above it.
    """
    from tnd.flashinfer_attention import FlashInferPrefillRunner

    cache = runner = None
    try:
        cache = PagedKVCache(
            num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_dim, num_blocks=1,
            block_size=block_size, dtype=torch.float8_e4m3fn, device=device)
        cache.cache.fill_(1.0)
        runner = FlashInferPrefillRunner(
            max_num_seqs=1, max_blocks_per_seq=1, page_size=block_size,
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
            dtype=model_dtype, device=device, enable_cuda_graph=False,
            kv_dtype=torch.float8_e4m3fn)
        runner.prepare(
            torch.zeros((1, 1), dtype=torch.int32, device=device),
            torch.full((1,), block_size, dtype=torch.int32, device=device),
            torch.tensor([0, 2], dtype=torch.int32, device=device))
        out = runner.run_only(
            torch.ones(2, num_qo_heads, head_dim, dtype=model_dtype, device=device),
            cache, layer_idx=0)
        worst = float((out.float() - 1.0).abs().max().item())
        if not worst < 0.05:      # also false for NaN
            return (f"the probe row (K = V = 1.0) came back with max |out - 1.0| = {worst} "
                    f"(expected < 0.05)")
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    finally:
        del runner, cache


class BaseModelRunner:
    """Owns the model + paged KV cache + FlashInfer runner.

    Concurrent ``forward()`` calls from multiple host threads would race
    on the shared ``kv_cache._flashinfer_runner`` (single instance with
    stateful ``_plan_valid``/``_actual_n``). The ``_forward_lock`` is a
    correctness backstop — production servers should drive a single
    inference thread that pulls requests from a queue.
    """

    #: A subclass that measures its memory at startup (`GenerationModelRunner`):
    #: with an AUTO pool on CUDA, `__init__` builds a small probe pool and the
    #: subclass sizes the real one from what it measured. Off here, so the
    #: embedding runner keeps the formula sizing (`_resolve_num_gpu_blocks`).
    _measures_memory = False

    #: A runner whose batches carry decode steps. Off in `EmbeddingModelRunner`: embedding
    #: requests retire after one prefill step, never reach `paged_attention_v1`, so the
    #: ARCH-1 start check (`_check_v1_decode_fits`) has nothing to refuse there.
    _serves_decode = True

    def __init__(
        self,
        model_name_or_path: str,
        dtype: str = "auto",
        device: str = "cuda",
        num_gpu_blocks: int | None = None,
        block_size: int = 16,
        trust_remote_code: bool = False,
        revision: str | None = None,
        max_batch_size: int = 128,
        max_blocks_per_seq: int = 128,
        kv_cache_dtype: str = "auto",
        max_num_batched_tokens: int = 0,
        gpu_memory_utilization: float | None = None,
        quantization: str | None = None,
        eos_token_ids: list[int] | None = None,
    ):
        self.device = device
        self.max_batch_size = max_batch_size
        self.max_blocks_per_seq = max_blocks_per_seq
        self.gpu_memory_utilization = gpu_memory_utilization
        # Engine's per-step prefill token cap. Drives the FlashInfer
        # paged-prefill ``batch_prefill_tmp_v`` workspace (which scales with
        # total prefill tokens in one call, not max_blocks_per_seq). 0 =
        # caller did not supply it; the workspace falls back to decode-only
        # sizing (backward-compat for callers that never coalesce prefills).
        self.max_num_batched_tokens = max_num_batched_tokens

        # Load model + HF config
        # The same call again reloads the weights after a level-2 sleep (`reload_model`).
        self._load_args = dict(model_name_or_path=model_name_or_path, dtype=dtype,
                               device=device, trust_remote_code=trust_remote_code,
                               revision=revision, quantization=quantization)
        self.model, self.config = load_model(**self._load_args)

        # Which token ids end a sequence. `config.eos_token_id` alone is not
        # the answer: Qwen2.5-Instruct names one id there and two in
        # generation_config.json, and Hugging Face reads the latter first.
        # A caller that has already resolved a snapshot directory (serve.py)
        # passes the wider set in; `model_name_or_path` is only a directory on
        # the local-path call style, so it is tried but not relied on.
        _eos = resolve_eos_token_ids(
            model_dir=(
                model_name_or_path
                if os.path.isdir(str(model_name_or_path))
                else None
            ),
            config=self.config,
        )
        self.eos_token_ids: list[int] = list(
            dict.fromkeys(list(eos_token_ids or []) + _eos.ids)
        )
        logger.info("eos ids: %s", _eos.describe())

        num_layers = self.config.num_hidden_layers
        num_kv_heads = getattr(
            self.config, "num_key_value_heads", self.config.num_attention_heads,
        )
        num_qo_heads = self.config.num_attention_heads
        head_dim = getattr(
            self.config, "head_dim",
            self.config.hidden_size // self.config.num_attention_heads,
        )

        # TP Phase 0 (dense tensor parallelism): under
        # TND_TP_WORLD_SIZE the attention weights this rank loaded carry only
        # H/N query heads and H_kv/N KV heads, so the KV pool and the
        # FlashInfer runners must be sized with the RANK-LOCAL counts — the
        # device tensors shrink by N. Block metadata (ids, tables, prefix
        # cache) is head-count-free and stays identical on every rank, which is
        # what the rank-0 broadcast relies on. ``kv_sizing_config`` is the same
        # HF config with the local KV-head count, so the AUTO sizer's per-block
        # byte formula (config._per_block_kv_bytes) keeps matching what
        # PagedKVCache actually allocates instead of over-charging by N.
        kv_sizing_config = self.config
        # Gate on the MODEL actually being sharded, not on the env alone: only
        # the architectures that build sharded modules (llama.py today) expose
        # `.tp`. A model class without TP support under TND_TP_WORLD_SIZE=2
        # would otherwise get a KV pool sized for half the heads it really has.
        model_tp = getattr(self.model, "tp", None)
        if tp_wiring_requested() and model_tp is not None:
            tp = model_tp
            num_kv_heads = tp.num_kv_heads
            num_qo_heads = tp.num_heads
            head_dim = tp.head_dim
            if tp.world > 1:
                kv_sizing_config = copy.copy(self.config)
                kv_sizing_config.num_key_value_heads = num_kv_heads
                kv_sizing_config.head_dim = head_dim
        # A model whose KV pool holds only some of its layers (Qwen3.5/3.6-MoE: the
        # full-attention layers, `kv_pool_layers`) is sized from a config with that layer
        # count, so the per-block formula matches the PagedKVCache built below.
        _pool_layers = int(getattr(self.model, "kv_pool_layers", 0) or 0)
        if _pool_layers and _pool_layers != num_layers:
            kv_sizing_config = copy.copy(kv_sizing_config)
            kv_sizing_config.num_hidden_layers = _pool_layers

        model_dtype = next(self.model.parameters()).dtype
        self.dtype = model_dtype

        # A model that keeps a fixed state per request outside the KV blocks (Qwen3.5/3.6-MoE's
        # linear-attention layers, `allocate_request_state`) allocates it now, one row per
        # request slot, so the pool sizing below (formula or measured) sees it as used memory.
        _alloc_state = getattr(self.model, "allocate_request_state", None)
        if callable(_alloc_state):
            _store = _alloc_state(int(self.max_batch_size), device, block_size=int(block_size))
            logger.info("request state allocated outside the KV pool: %d slots, %.2f GiB",
                        int(self.max_batch_size), _store.memory_bytes() / 2**30)

        # Resolve the KV storage dtype. "auto" preserves today's behavior
        # (compute dtype == storage dtype). "fp8_e4m3fn" halves KV memory
        # (1 byte per element vs fp16/bf16's 2) — the FP8 KV kernels handle
        # quantize-on-write + dequant-on-read with per-layer calibrated scales.
        if kv_cache_dtype == "auto":
            kv_dtype = model_dtype
        elif kv_cache_dtype == "fp8_e4m3fn":
            if not hasattr(torch, "float8_e4m3fn"):
                raise RuntimeError(
                    "kv_cache_dtype='fp8_e4m3fn' requires torch with float8_e4m3fn "
                    "(torch>=2.1)."
                )
            kv_dtype = torch.float8_e4m3fn
            from tnd.kv_spec import fp8_kv_refusal
            _refusal = fp8_kv_refusal(self.config)
            if _refusal is not None:
                raise ValueError(_refusal)
        else:
            raise ValueError(
                f"kv_cache_dtype must be 'auto' or 'fp8_e4m3fn', got {kv_cache_dtype!r}"
            )

        # ---- Auto-size the KV pool (vLLM/SGLang style) -----------------------
        # The model weights are now resident, so a mem probe taken here already
        # accounts for them. When ``num_gpu_blocks`` is None / 0 (the AUTO
        # sentinel) we size the pool to ``gpu_memory_utilization`` of total GPU
        # memory minus weights minus a safety headroom (FlashInfer workspace +
        # CUDA-graph pool + peak activations). The resolved count is stored on
        # ``self.num_gpu_blocks`` so callers (LLM, serve.py) can hand the SAME
        # number to the C++ engine / BlockManager — Python KV cache and C++
        # BlockManager MUST agree on the block count.
        #
        # NB: pass the RESOLVED ``kv_dtype`` (not ``model_dtype``) so per-block
        # bytes match the cache element size. Under ``fp8_e4m3fn`` storage is
        # 1 B/elem vs 2 B for fp16/bf16; passing ``model_dtype`` here would
        # under-size the pool to half its true capacity, defeating the fp8
        # memory win.
        # A model that owns its KV arenas (DeepSeek-V4) reports its own bytes
        # per block; when set, ``per_block_bytes`` overrides the dtype formula.
        if hasattr(self.model, "index_mx4_on"):
            # the bounds of a selecting decode step, for the DeepGEMM indexer route's
            # pool decision: rows up to the padded bucket of twice the batch (an MTP
            # verify step selects over 2 B rows), context up to the select-graph
            # bucket over the block table (both powers of two; too high only
            # keeps the pool where it may not be needed)
            _pow2 = lambda n: 1 << max(0, int(n) - 1).bit_length()  # noqa: E731
            self.model.index_dg_limits = (_pow2(2 * self.max_batch_size),
                                          _pow2(max_blocks_per_seq * block_size))

        # MLA latent KV cannot be fp8 (explicit non-goal); the fallback MUST be
        # decided BEFORE _resolve_num_gpu_blocks or the sizer prices the latent
        # pool at 1 B/elem while MLAPagedKVCache allocates model_dtype (2 B/elem)
        # — an exact 2x over-allocation. Same class of bug the V4 arm guards
        # against one call down ("price the per-ratio pools at model_dtype").
        kv_lora_rank = getattr(self.config, "kv_lora_rank", 0) or 0
        if kv_lora_rank > 0 and kv_cache_dtype == "fp8_e4m3fn":
            logger.warning(
                "kv_cache_dtype='fp8_e4m3fn' is not supported for MLA latent "
                "KV (kv_lora_rank=%d); falling back to %s for the latent "
                "cache. MLA + fp8 is an explicit non-goal in this stack.",
                kv_lora_rank, model_dtype,
            )
            kv_dtype = model_dtype

        # ---- The cache spec: what the model says its KV cache holds ----------
        # (`tnd.kv_spec`, plan-2026-11-17 S0). The sizer, the builder below and
        # the host tier read their bytes from it. A model that allocates its own
        # lanes (DeepSeek-V4, V4.1: ``model_owned``) gets an arena-owned handle,
        # and the pool is sized from the spec's bytes per block.
        from tnd.kv_spec import declared_spec
        self.kv_spec = declared_spec(
            self.model, self.config, block_size=block_size, num_layers=num_layers,
            num_kv_heads=num_kv_heads, head_dim=head_dim, dtype=model_dtype,
            kv_dtype=kv_dtype)
        arena_bytes_per_block = (self.kv_spec.bytes_per_block(block_size)
                                 if self.kv_spec.model_owned else None)
        logger.info("%s", self.kv_spec.summary(block_size))

        # V4 fallback (model does NOT report bytes/block): price the per-ratio
        # pools at ``model_dtype`` (fp8 KV is a non-goal for V4), else the sizer
        # would auto-size to ~2x what ``build_v4_kv_cache`` allocates. ``_v4_ratios``
        # is reused by the early-out below.
        _v4_ratios = v4_ratios_sliced(self.config)
        # Serializes forward() across HTTP worker threads (the C++ server fans
        # request callbacks onto multiple threads; the captured CUDA-graph
        # buffers + FlashInfer plan state are single-instance and not
        # re-entrant). The MLA early-out sets this before its own return; the
        # Standard path sets it here at the tail of __init__.
        self._forward_lock = threading.Lock()

        # Everything `_build_kv_cache` needs, kept so a runner that measures its
        # memory at startup (`_measures_memory`) can build the cache twice: a
        # small probe pool first, the sized pool after (`GenerationModelRunner`).
        self._kvb = types.SimpleNamespace(
            num_layers=num_layers, num_kv_heads=num_kv_heads,
            num_qo_heads=num_qo_heads, head_dim=head_dim, block_size=block_size,
            kv_dtype=kv_dtype, model_dtype=model_dtype,
            kv_cache_dtype=kv_cache_dtype, kv_lora_rank=kv_lora_rank,
            v4_ratios=_v4_ratios, arena_bytes_per_block=arena_bytes_per_block,
            sizing_config=kv_sizing_config,
            size_dtype=model_dtype if _v4_ratios else kv_dtype,
        )
        self.memory_probe = None
        if self._measures_memory and self._auto_on_cuda(num_gpu_blocks):
            # AUTO on CUDA: build a probe pool; the subclass measures what the
            # server needs besides KV and sizes the real pool from that
            # (`GenerationModelRunner._measure_memory`).
            num_gpu_blocks = self._probe_pool_blocks()
            self._kv_probe_pending = True
        else:
            self._kv_probe_pending = False
            num_gpu_blocks = self._resolve_num_gpu_blocks(
                requested=num_gpu_blocks,
                per_block_bytes=arena_bytes_per_block,
                block_size=block_size,
                dtype=model_dtype if _v4_ratios else kv_dtype,
                max_num_batched_tokens=max_num_batched_tokens,
                hf_config=kv_sizing_config,
            )
        self.num_gpu_blocks = num_gpu_blocks
        self._build_kv_cache(num_gpu_blocks)
        if not self._kv_probe_pending:
            prepare = getattr(self.model, "prepare_kv_cache", None)
            if callable(prepare):
                prepare(self.kv_cache)

    def reload_model(self):
        """A freshly loaded copy of the model, from the source and with the arguments
        the runner started with. POST /wake_up after a level-2 sleep copies its weights
        into the parked storages (`tnd.sleep_mode.WeightParking.unpark`)."""
        model, _ = load_model(**self._load_args)
        return model

    def _build_kv_cache(self, num_gpu_blocks: int, space=None) -> None:
        """Allocate `self.kv_cache` with ``num_gpu_blocks`` blocks and attach its
        attention runners (MLA latent, DeepSeek-V4 per-ratio, or the paged K/V
        cache with FlashInfer). Called once from `__init__`, and a second time by
        a runner that measured its memory on a probe pool first.

        ``space``: a `tnd.kv_growth.KvSpace` for a pool that can grow. Then
        ``num_gpu_blocks`` is its capacity: every array is shaped for it, and only
        the space's mapped blocks have memory (`tnd.kv_growth`). The
        model-owned arenas (`ArenaOwnedKVCache`) never take one."""
        k = self._kvb
        num_layers, num_kv_heads, num_qo_heads = k.num_layers, k.num_kv_heads, k.num_qo_heads
        head_dim, block_size, kv_dtype = k.head_dim, k.block_size, k.kv_dtype
        model_dtype, kv_cache_dtype, kv_lora_rank = k.model_dtype, k.kv_cache_dtype, k.kv_lora_rank
        _v4_ratios, arena_bytes_per_block = k.v4_ratios, k.arena_bytes_per_block
        device, max_batch_size = self.device, self.max_batch_size
        max_blocks_per_seq = self.max_blocks_per_seq

        # ---- MLA early-out (DeepSeek-V2/V3/R1 latent KV) ----
        # When the model carries an MLA latent KV head (kv_lora_rank>0) the
        # paged cache is a single latent tensor, NOT a K/V-split GQA cache, and
        # decode runs through FlashInfer's BatchMLAPagedAttentionWrapper rather
        # than the Standard decode if-chain. Build the latent cache + attach the
        # MLA decode runner, then SKIP the entire FlashInfer-attach block below
        # (design 7.2 item 1): DeepSeek's derived head_dim (hidden/heads) is in
        # FLASHINFER_SUPPORTED, so without this early-out a real
        # FlashInferDecodeRunner would attach to the MLA cache and break the
        # "Standard if-chain never fires for MLA" invariant.
        # The builder follows the spec's family (`self.kv_spec`); a runner built
        # without one (tests that fill `_kvb` by hand) keeps the config tests.
        fam = getattr(getattr(self, "kv_spec", None), "family", None)
        if fam == "mla" or (fam is None and kv_lora_rank and kv_lora_rank > 0):
            from tnd.kv_cache import MLAPagedKVCache

            qk_rope_head_dim = self.config.qk_rope_head_dim
            self.kv_cache = MLAPagedKVCache(
                num_layers=num_layers,
                num_blocks=num_gpu_blocks,
                block_size=block_size,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                dtype=model_dtype,
                device=device,
                space=space,
            )

            logger.info(
                f"MLA latent KV cache allocated: {num_layers} layers, "
                f"{num_gpu_blocks} blocks × {block_size} slots, "
                f"latent_dim={kv_lora_rank + qk_rope_head_dim}, "
                f"{self.kv_cache.memory_bytes() / (1024**3):.2f} GB"
            )

            # FlashInfer MLA decode runner — wraps
            # flashinfer.mla.BatchMLAPagedAttentionWrapper. Attached as
            # ``kv_cache._mla_runner`` (separate attr from the Standard
            # ``_flashinfer_runner``, which MLAPagedKVCache.__init__ pins to
            # None so the Standard dispatch never fires). v1: eager only —
            # CUDA graph is fenced off in model_runner.py.
            try:
                from tnd.flashinfer_attention import (
                    mla_available,
                    FlashInferMLADecodeRunner,
                    FLASHINFER_MLA_SUPPORTED,
                )
                if (
                    device.startswith("cuda")
                    and mla_available()
                    and (kv_lora_rank, qk_rope_head_dim) in FLASHINFER_MLA_SUPPORTED
                ):
                    # With no nvcc and no prebuilt kernel, refuse here: the
                    # except below would otherwise serve without the runner.
                    flashinfer_toolchain.require_kernels()
                    self.kv_cache._mla_runner = FlashInferMLADecodeRunner(
                        max_num_seqs=max_batch_size,
                        max_blocks_per_seq=max_blocks_per_seq,
                        page_size=block_size,
                        num_heads=self.config.num_attention_heads,
                        kv_lora_rank=kv_lora_rank,
                        qk_rope_head_dim=qk_rope_head_dim,
                        dtype=model_dtype,
                        device=device,
                    )
                    logger.info(
                        f"FlashInfer MLA decode runner ready "
                        f"(num_heads={self.config.num_attention_heads}, "
                        f"kv_lora_rank={kv_lora_rank}, "
                        f"qk_rope_head_dim={qk_rope_head_dim}, "
                        f"page_size={block_size})"
                    )
                else:
                    logger.info(
                        f"FlashInfer MLA unavailable or unsupported config "
                        f"(kv_lora_rank={kv_lora_rank}, "
                        f"qk_rope_head_dim={qk_rope_head_dim}); MLA decode "
                        f"runner not attached"
                    )
            except flashinfer_toolchain.KernelUnavailable:
                raise
            except Exception as e:
                logger.warning(
                    f"FlashInfer MLA init failed ({e}); MLA decode runner "
                    f"not attached"
                )
                self.kv_cache._mla_runner = None

            # Attach the MLA attention backend (import-leaf factory home).
            from tnd.attention_backend import MLAAttentionBackend
            self.kv_cache._attn_backend = MLAAttentionBackend(
                self.kv_cache._mla_runner
            )

            return

        # ---- DeepSeek-V4 early-out (per-ratio CSA/HCA + lightning indexer) ----
        # V4 does NOT carry an MLA latent head (kv_lora_rank=None), so the MLA
        # early-out above never fires and the generic cache below would be
        # built instead. That generic PagedKVCache has no ``index_pool``, so
        # ``V4ForCausalLM._compressors`` sees None and the eager indexer arena
        # never exists. When the config carries ``compress_ratios`` (read back
        # from config.json by ``v4_ratios_sliced`` -- the HF class drops it), build
        # the per-ratio cache and skip the FlashInfer-attach block below: V4
        # decode runs through its own compressed attention, never the Standard
        # if-chain, and V4PagedKVCache.__init__ pins the runners to None to
        # enforce that. Same shape as the MLA early-out.
        if fam == "v4" or (fam is None and _v4_ratios):
            # V4 + fp8 is a non-goal, same call as MLA latent KV (MLA + fp8 is
            # already a documented non-goal in
            # specs/DESIGN_TRT_KV_CACHE_LOWLEVEL.md; V4 follows it): the
            # per-ratio compressed pools run in ``model_dtype`` regardless of
            # ``kv_cache_dtype``, and the sizer above already priced them at
            # ``model_dtype``. Warn so the caller knows the flag is ignored on
            # this path -- without the guard the pool would silently be bf16
            # while every log line says fp8.
            if kv_cache_dtype == "fp8_e4m3fn":
                logger.warning(
                    "kv_cache_dtype='fp8_e4m3fn' is not supported for V4 "
                    "per-ratio compressed KV (compress_ratios=%s); falling "
                    "back to %s for the per-ratio pools. V4 + fp8 follows "
                    "MLA latent KV in treating fp8 KV as an explicit non-goal "
                    "in this stack.",
                    _v4_ratios, model_dtype,
                )
            # The indexer keys' format comes from the spec (`spec=`); the older
            # `index_mx4` argument (an MXFP4 copy beside bf16 keys) is asked only of
            # a runner built without a spec.
            _mx4_fn = (None if getattr(self, "kv_spec", None) is not None
                       else getattr(self.model, "index_mx4_on", None))
            self.kv_cache = build_v4_kv_cache(
                self.config,
                num_layers=num_layers,
                num_gpu_blocks=num_gpu_blocks,
                block_size=block_size,
                head_dim=head_dim,
                max_batch_size=max_batch_size,
                dtype=model_dtype,
                device=device,
                space=space,
                index_mx4=bool(_mx4_fn(block_size)) if callable(_mx4_fn) else False,
                spec=getattr(self, "kv_spec", None),
            )
            logger.info(
                f"V4 paged KV cache allocated: {num_layers} layers, "
                f"{num_gpu_blocks} blocks × {block_size} slots, "
                f"{self.kv_cache.pool_bytes() / (1024**3):.2f} GB "
                f"(ratios={self.kv_cache.ratios}, "
                f"indexer={'on' if self.kv_cache.index_pool is not None else 'off'})"
            )
            log_gpu_memory("after kv", self.device)
            return

        # Allocate paged KV cache. Embedding-only paths (BERT encoder via the
        # fast path) won't write into it, but a decoder-as-embedder forward
        # uses the same prefill kernels that need it.
        if arena_bytes_per_block is not None:
            from tnd.kv_cache import ArenaOwnedKVCache

            self.kv_cache = ArenaOwnedKVCache(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_blocks=num_gpu_blocks,
                block_size=block_size,
                dtype=kv_dtype,
                device=device,
                arena_bytes_per_block=arena_bytes_per_block,
            )
            logger.info(
                f"KV arenas are the model's own: {num_gpu_blocks} blocks × "
                f"{block_size} slots at {arena_bytes_per_block / 2**20:.2f} MiB/block "
                f"= {self.kv_cache.memory_bytes() / (1024**3):.2f} GB (allocated by the "
                f"model on its first forward; the generic cache is a one-block handle)"
            )
        else:
            # gpt-oss's window ring (`tnd.kv_spec.window_ring_layout`): the block
            # pool holds the full-attention layers only, and the window layers keep
            # their last window in a fixed ring pool (`tnd.kv_cache.WindowRingKV`).
            ring = getattr(self.model, "window_ring", None)
            pool_layers = len(ring.full_layers) if ring is not None else num_layers
            # Qwen3.5/3.6-MoE: only the full-attention layers keep KV in the pool.
            pool_layers = int(getattr(self.model, "kv_pool_layers", 0) or pool_layers)
            self.kv_cache = PagedKVCache(
                num_layers=pool_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                num_blocks=num_gpu_blocks,
                block_size=block_size,
                dtype=kv_dtype,
                device=device,
                space=space,
            )

            logger.info(
                f"KV cache allocated: {pool_layers} layers, "
                f"{num_gpu_blocks} blocks × {block_size} slots, "
                f"{self.kv_cache.memory_bytes() / (1024**3):.2f} GB"
            )
            if ring is not None:
                from tnd.kv_cache import WindowRingKV
                self.kv_cache.window_ring = WindowRingKV(
                    ring, max_seqs=max_batch_size, block_size=block_size,
                    num_kv_heads=num_kv_heads, head_dim=head_dim, dtype=kv_dtype,
                    device=device)
                logger.info(
                    "KV window ring pool allocated: %d window layers x %d rings x %d blocks "
                    "x %d slots = %.2f GiB (fixed); the block pool above holds the %d "
                    "full-attention layers only (%.2f GiB, %d B per token)",
                    len(ring.window_layers), max_batch_size,
                    self.kv_cache.window_ring.ring_blocks, block_size,
                    self.kv_cache.window_ring.memory_bytes() / 2**30, pool_layers,
                    self.kv_cache.memory_bytes() / 2**30,
                    self.kv_cache.memory_bytes() // max(1, num_gpu_blocks * block_size))

        # FlashInfer decode runner — when available. Attaches itself onto
        # ``kv_cache`` so attention.py:decode_attention_cuda can pick it up
        # via ``kv_cache._flashinfer_runner``.
        #
        # FlashInfer paged-prefill runner (verify-attention, #7 spec-decode V3)
        # — attached as ``kv_cache._flashinfer_prefill_runner``. It SHARES the
        # decode runner's uint8 workspace: the decode and verify segments are
        # separate kernel launches within a step (never concurrent), so one
        # buffer is safe. If a future change runs them on separate CUDA streams
        # concurrently, they need separate workspaces. ``None`` unless
        # FlashInfer is available AND (head_dim, page_size) is supported — a
        # verify request on an unsupported config falls back to the
        # K+1-sequential path (worker.py).
        #
        # Under fp8 KV (``kv_cache_dtype='fp8_e4m3fn'``) both runners attach,
        # each gated on a capability PROBE first
        # (the fp8-KV FlashInfer design). The decode
        # probe needs a FlashInfer build whose ``run()`` accepts scalar
        # ``k_scale``/``v_scale`` kwargs; its failure leaves the decode runner
        # None (the in-tree paged_attention_v1 fallback). The paged-PREFILL probe
        # (`_probe_fp8_paged_prefill`) runs one row that carries cached context;
        # its failure leaves ONLY the prefill runner None, and `tnd.serve` then
        # turns prefix caching and chunked prefill off and forces atomic prefill,
        # because without this runner a row with kv_len > q_len has no correct
        # attention arm (`model_runner.py` raises on it).
        #
        # History: the prefill runner stayed None under fp8 until 2026-11-22. A
        # run on A100/TinyLlama (2026-07-02) measured that attaching it routes
        # ALL cold prefills through paged reads of the QUANTIZED cache instead of
        # varlen over the fresh fp16/bf16 K/V: fp8 steady 993 -> 683 tok/s and
        # greedy agreement 81.25% -> 71.88%. It also woke the L1-C prefill CUDA
        # graph, whose plan() was not fp8-aware (5x capture failures, an fp8 x
        # overlap deadlock through the eager side-stream fallback). Now: the
        # prefill graph stays OFF under fp8 (`GenerationModelRunner` skips it:
        # a captured graph bakes the scalar k/v scales and has no recapture on
        # `update_scales`), and all prefill rows read the paged cache. Sending
        # cold rows (kv_len == q_len) to a bf16 fresh-K/V arm instead is the open
        # follow-up (plan-2026-11-15 section 0.2.10): the varlen arm is
        # `flash_attn_varlen_func` only when the optional `flash_attn` package is
        # installed (`attention.py:13-16`) and a per-sequence SDPA loop otherwise.
        # Backend: bf16 q with e4m3 KV resolves to FlashInfer fa2, because FA3
        # needs an fp8 query for fp8 KV (flashinfer/utils.py
        # `is_fa3_backend_supported`, v0.6.13 :423-427, v0.6.18 :463-467). `run()`
        # folds k_scale into sm_scale (prefill.py v0.6.13 :2400) and multiplies
        # the output by v_scale unless it is the float 1.0 (:2566).
        self.kv_cache._flashinfer_runner = None
        self.kv_cache._flashinfer_prefill_runner = None
        # Why the prefill runner is absent under fp8 KV ("" when attached or not fp8).
        # `tnd.serve` prints it beside the prefix-caching and chunked-prefill decision.
        self.kv_cache._fp8_paged_prefill_note = ""
        try:
            from tnd.flashinfer_attention import (
                flashinfer_available, FlashInferDecodeRunner,
                FlashInferPrefillRunner, FLASHINFER_SUPPORTED,
            )
            # None under "auto" -> the runner resolves kv_dtype to the compute
            # dtype itself (plan()'s kv_data_type stays model_dtype), so the
            # non-fp8 attach below is byte-identical to before this change.
            fi_kv_dtype = kv_dtype if kv_dtype is torch.float8_e4m3fn else None
            if (
                device.startswith("cuda")
                and flashinfer_available()
                and (head_dim, block_size) in FLASHINFER_SUPPORTED
            ):
                # With no nvcc and no prebuilt kernel, refuse here: the except
                # below would otherwise fall back to paged_attention_v1 and serve
                # slower without saying why (tnd.flashinfer_toolchain).
                flashinfer_toolchain.require_kernels()
                fp8_probe_ok = True
                if fi_kv_dtype is torch.float8_e4m3fn:
                    # Throwaway 1-seq/1-page runners + a tiny 1-block fp8
                    # PagedKVCache. Construction and plan() alone don't
                    # exercise the real kernel — an installed FlashInfer whose
                    # run() lacks k_scale/v_scale only fails once actually
                    # CALLED (TypeError on the unexpected kwargs), so probe
                    # run_only() against the tiny cache and require finite
                    # output. Mirrors the CUDA-graph warmup's dummy-data
                    # pattern in cuda_graph.py. Runners + cache are discarded
                    # after the probe; never attached to the real kv_cache.
                    _decode_probe = None
                    _prefill_probe = None
                    _probe_cache = None
                    try:
                        _probe_cache = PagedKVCache(
                            num_layers=1, num_kv_heads=num_kv_heads,
                            head_dim=head_dim, num_blocks=1,
                            block_size=block_size, dtype=torch.float8_e4m3fn,
                            device=device,
                        )
                        _decode_probe = FlashInferDecodeRunner(
                            max_num_seqs=1, max_blocks_per_seq=1,
                            page_size=block_size,
                            num_qo_heads=num_qo_heads,
                            num_kv_heads=num_kv_heads, head_dim=head_dim,
                            dtype=model_dtype, device=device,
                            enable_cuda_graph=False, kv_dtype=fi_kv_dtype,
                        )
                        _decode_probe.prepare(
                            torch.zeros((1, 1), dtype=torch.int32, device=device),
                            torch.ones((1,), dtype=torch.int32, device=device),
                        )
                        _decode_query = torch.zeros(
                            1, num_qo_heads, head_dim,
                            dtype=model_dtype, device=device,
                        )
                        _decode_out = _decode_probe.run_only(
                            _decode_query, _probe_cache, layer_idx=0,
                        )
                        if not torch.isfinite(_decode_out).all():
                            raise RuntimeError(
                                "fp8 decode probe produced non-finite output"
                            )
                    except Exception as e:
                        fp8_probe_ok = False
                        logger.warning(
                            "kv_cache_dtype='fp8_e4m3fn': FlashInfer capability "
                            "probe failed (%s); decode runner disabled. Falls "
                            "back to in-tree paged_attention_v1.", e,
                        )
                    finally:
                        # Free the transient workspace (the probe runner owns
                        # one) and the tiny probe cache before the real
                        # runner is constructed below.
                        del _decode_probe, _prefill_probe, _probe_cache

                # Paged-prefill capability under fp8: a second probe, because the
                # decode kernel and the prefill kernel are separate FlashInfer
                # modules (separate JIT builds, separate run() paths).
                fp8_prefill_ok = True
                if fi_kv_dtype is torch.float8_e4m3fn:
                    if not fp8_probe_ok:
                        fp8_prefill_ok = False
                        self.kv_cache._fp8_paged_prefill_note = (
                            "the FlashInfer fp8 decode probe failed, so no FlashInfer "
                            "runner attached")
                    else:
                        _why = _probe_fp8_paged_prefill(
                            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads,
                            head_dim=head_dim, block_size=block_size,
                            model_dtype=model_dtype, device=device)
                        if _why is not None:
                            fp8_prefill_ok = False
                            self.kv_cache._fp8_paged_prefill_note = (
                                f"the FlashInfer fp8 paged-prefill probe failed ({_why})")
                            logger.warning(
                                "kv_cache_dtype='fp8_e4m3fn': %s; paged-prefill runner "
                                "NOT attached. Prefix caching and chunked prefill will be "
                                "turned off by the serve gate.",
                                self.kv_cache._fp8_paged_prefill_note)

                if fp8_probe_ok:
                    # workspace_mb scales with max_batch_size × max_blocks_per_seq
                    # (PR #41) for the decode plan AND with max_num_batched_tokens
                    # for the paged-prefill batch_prefill_tmp_v scratch. The latter
                    # dominates when the server coalesces a concurrent admit burst
                    # (c>=16) into ONE paged-prefill call: ~36 KB/token observed, so
                    # an 8192-token batch needs ~288 MB. The shared workspace below
                    # must fit BOTH the decode runner and the prefill runner, so
                    # size it for the prefill cap here. The old 64 MB floor
                    # overflowed (Buffer overflow allocating batch_prefill_tmp_v).
                    from tnd.config import _fi_workspace_bytes  # avoid cycle
                    workspace_mb = (
                        _fi_workspace_bytes(
                            max_batch_size,
                            max_blocks_per_seq,
                            self.max_num_batched_tokens,
                        )
                        // (1024 * 1024)
                    )
                    self.kv_cache._flashinfer_runner = FlashInferDecodeRunner(
                        max_num_seqs=max_batch_size,
                        max_blocks_per_seq=max_blocks_per_seq,
                        page_size=block_size,
                        num_qo_heads=num_qo_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        dtype=model_dtype,
                        device=device,
                        enable_cuda_graph=False,
                        workspace_mb=workspace_mb,
                        kv_dtype=fi_kv_dtype,
                    )
                    # Verify-attention paged-prefill runner — workspace allocation
                    # depends on TND_OVERLAP_MODE:
                    #
                    #   OFF (default): share the decode runner's workspace. The two
                    #     wrappers never run concurrently within a step on a single
                    #     stream (decode and prefill are sequenced via the
                    #     model_runner._forward dispatch chain), so one buffer is
                    #     safe and saves ~workspace_mb of GPU memory.
                    #
                    #   ON (L1-C dual-stream): the prefill wrapper runs on a side
                    #     CUDA stream concurrent with the decode-graph replay on
                    #     the main stream. Sharing the workspace would race —
                    #     FlashInfer wrappers read/write their workspace during
                    #     scheduling and execution. Give the prefill wrapper its
                    #     OWN workspace of the same size. Memory cost: ~workspace_mb
                    #     extra (typically ~288 MB on max_num_batched_tokens=8192).
                    from tnd.config import overlap_enabled  # avoid cycle
                    _overlap_on = overlap_enabled()
                    if not fp8_prefill_ok:
                        # fp8 KV and the paged-prefill probe failed: the decode runner
                        # stays, the prefill runner does not (note set above).
                        logger.info(
                            "FlashInfer decode runner ready under fp8 KV "
                            f"(GQA {num_qo_heads}:{num_kv_heads}, "
                            f"head_dim={head_dim}, page_size={block_size}); "
                            "paged-prefill runner not attached"
                        )
                    elif _overlap_on:
                        self.kv_cache._flashinfer_prefill_runner = FlashInferPrefillRunner(
                            max_num_seqs=max_batch_size,
                            max_blocks_per_seq=max_blocks_per_seq,
                            page_size=block_size,
                            num_qo_heads=num_qo_heads,
                            num_kv_heads=num_kv_heads,
                            head_dim=head_dim,
                            dtype=model_dtype,
                            device=device,
                            enable_cuda_graph=False,  # verify is eager-only
                            workspace_mb=workspace_mb,  # own workspace
                            kv_dtype=fi_kv_dtype,
                        )
                        logger.info(
                            "L1-C overlap ON (TND_OVERLAP_MODE default=1, opt "
                            "out with =0): FlashInfer prefill runner uses its "
                            "OWN workspace (%d MB) for safe concurrent use with "
                            "the decode runner on the side stream.",
                            workspace_mb,
                        )
                    else:
                        self.kv_cache._flashinfer_prefill_runner = FlashInferPrefillRunner(
                            max_num_seqs=max_batch_size,
                            max_blocks_per_seq=max_blocks_per_seq,
                            page_size=block_size,
                            num_qo_heads=num_qo_heads,
                            num_kv_heads=num_kv_heads,
                            head_dim=head_dim,
                            dtype=model_dtype,
                            device=device,
                            enable_cuda_graph=False,
                            shared_workspace=self.kv_cache._flashinfer_runner._workspace,
                            kv_dtype=fi_kv_dtype,
                        )
                    if fp8_prefill_ok:
                        logger.info(
                            f"FlashInfer decode + paged-prefill runners ready "
                            f"(GQA {num_qo_heads}:{num_kv_heads}, head_dim={head_dim}, "
                            f"page_size={block_size}"
                            + (", fp8 KV: bf16/fp16 query over e4m3 pages (fa2), "
                               "prefill CUDA graph off" if fi_kv_dtype is not None else "")
                            + ")"
                        )
            elif device.startswith("cuda") and flashinfer_available():
                logger.info(
                    f"FlashInfer available but unsupported config "
                    f"(head_dim={head_dim}, page_size={block_size}); "
                    f"using in-tree paged_attention_v1 "
                    f"(verify falls back to K+1-sequential)"
                )
        except flashinfer_toolchain.KernelUnavailable:
            raise
        except torch.cuda.OutOfMemoryError:
            # The pool took the memory FlashInfer's workspaces need. Falling back to
            # paged_attention_v1 hides that: the start-up probe (`_walk_context`) halves its
            # pool only on an out-of-memory, and v1 then refused at 40,960 tokens on sm_120
            # (Qwen3-14B on one RTX 5090, 2026-12-17: a 640-block probe pool left 13 MiB
            # for two 384 MB workspaces). Raise it so the caller sizes a smaller pool.
            self.kv_cache._flashinfer_runner = None
            self.kv_cache._flashinfer_prefill_runner = None
            raise
        except Exception as e:
            logger.warning(
                f"FlashInfer init failed ({e}); using in-tree paged_attention_v1"
            )
            self.kv_cache._flashinfer_runner = None
            self.kv_cache._flashinfer_prefill_runner = None
            self.kv_cache._fp8_paged_prefill_note = f"FlashInfer init failed ({e})"
        if (kv_dtype is torch.float8_e4m3fn
                and self.kv_cache._flashinfer_prefill_runner is None
                and not self.kv_cache._fp8_paged_prefill_note):
            self.kv_cache._fp8_paged_prefill_note = (
                f"FlashInfer is unavailable here (not installed, not a CUDA device, or "
                f"(head_dim, page_size) = ({head_dim}, {block_size}) is outside "
                f"FLASHINFER_SUPPORTED)")
        self._check_v1_decode_fits()

    def _check_v1_decode_fits(self) -> None:
        """Refuse at start when no decode kernel can serve this context on this GPU (ARCH-1).

        `paged_attention_v1` stages one fp32 logit per token of the whole block table in shared
        memory: ``(head_dim + block_size * max_blocks_per_seq) * 4`` bytes. Qwen3-8B at 40,960
        tokens needs 164,352 B; sm_86, sm_89 and sm_120 allow 101,376 B per thread block. When
        it does not fit, FlashInfer must serve decode: this sets
        ``kv_cache._v1_decode_fits = False`` so `model_runner.standard_flashinfer_active` plans
        the FlashInfer runner on every step (fp8 KV included). With no FlashInfer runner to do
        that, it raises the message from `tnd.attention.v1_decode_refusal` instead of letting the
        first decode step fail inside the kernel (abort() in the torch-free build).

        Skipped where decode never reaches v1: a runner that never decodes (the embedding
        runner, ``_serves_decode = False``), the model-owned arenas and a model that plans its
        own attention (gpt-oss). The device limit comes from torch
        (`device_smem_optin_bytes`); with no CUDA device it is unknown and nothing is refused.
        """
        from tnd.attention import paged_attention_v1_fits, v1_decode_refusal
        from tnd.kv_cache import ArenaOwnedKVCache

        kv = self.kv_cache
        kv._v1_decode_fits = True
        if (not getattr(self, "_serves_decode", True)
                or isinstance(kv, ArenaOwnedKVCache)
                or getattr(self.model, "plans_own_attention", False)
                or not str(self.device).startswith("cuda")):
            return
        try:
            idx = torch.device(self.device).index
            if idx is None:
                idx = torch.cuda.current_device()
        except Exception:
            idx = 0
        nb = int(self.max_blocks_per_seq)
        kv._v1_decode_fits = paged_attention_v1_fits(kv.head_dim, kv.block_size, nb, idx)
        refusal = v1_decode_refusal(kv, nb, idx)
        if refusal is not None:
            raise RuntimeError(refusal)
        if not kv._v1_decode_fits:
            logger.info(
                "paged_attention_v1 does not fit this GPU's shared memory at "
                "max_blocks_per_seq=%d; the FlashInfer decode runner serves every decode step",
                nb)


    def _auto_on_cuda(self, requested) -> bool:
        """An AUTO pool (``num_gpu_blocks`` None or 0) on a CUDA device."""
        return ((requested is None or int(requested) <= 0)
                and str(self.device).startswith("cuda") and torch.cuda.is_available())

    def _probe_rows(self) -> int:
        """The most prefill rows one step can carry: the per-step prefill budget
        when one is set (``max_prefill_tokens``, else ``TND_MAX_PREFILL_TOKENS``,
        which `tnd.serve` publishes before it builds the runner), never more
        than the step's token budget nor one full-length sequence."""
        seq = self.max_blocks_per_seq * self._kvb.block_size
        cap = min(int(self.max_num_batched_tokens or 0) or seq, seq)
        budget = (int(getattr(self, "_max_prefill_tokens", 0) or 0)
                  or int(os.environ.get("TND_MAX_PREFILL_TOKENS", "0") or 0))
        return max(1, min(cap, budget) if budget > 0 else cap)

    def _probe_pool_blocks(self) -> int:
        """Blocks of the first probe pool: one prompt of `_probe_rows` tokens,
        or two of half that (`tnd.memory_probe.prompt_batch`)."""
        return -(-self._probe_rows() // self._kvb.block_size) + 1

    def _kv_pool_bytes(self, num_blocks: int) -> int:
        """Bytes ``num_blocks`` KV blocks cost, priced as the sizer prices them."""
        k = self._kvb
        per = k.arena_bytes_per_block
        if not per:
            spec = getattr(self, "kv_spec", None)
            if spec is not None:
                per = spec.bytes_per_block(k.block_size)
            else:
                from tnd.config import _per_block_kv_bytes, _resolve_compute_dtype_size
                per = _per_block_kv_bytes(k.sizing_config, k.block_size,
                                          _resolve_compute_dtype_size(k.size_dtype))
        return int(per) * int(num_blocks)

    def _window_ring_bytes(self) -> int:
        """Bytes of the window ring pool `_build_kv_cache` allocates beside the
        block pool (0 without a ring): ``max_batch_size x R`` blocks of every
        window layer's K and V."""
        ring = getattr(self.model, "window_ring", None)
        if ring is None:
            return 0
        k = self._kvb
        elem = torch.empty((), dtype=k.kv_dtype).element_size()
        return ring.ring_pool_bytes(self.max_batch_size, k.block_size,
                                    2 * k.num_kv_heads * k.head_dim * elem)

    def _resolve_num_gpu_blocks(
        self,
        requested: int | None,
        block_size: int,
        dtype,
        max_num_batched_tokens: int,
        hf_config=None,
        per_block_bytes: int | None = None,
    ) -> int:
        """Return the KV block count, auto-sizing when ``requested`` is AUTO.

        ``requested`` is the caller's ``num_gpu_blocks``: a positive int forces
        a static pool (returned as-is); ``None`` or ``0`` means AUTO — probe GPU
        memory NOW (model weights are already resident) and size the pool to
        ``gpu_memory_utilization`` of total memory via
        ``compute_auto_num_gpu_blocks``.

        Falls back to ``_AUTO_BLOCKS_FALLBACK`` (the old static default) when
        CUDA is unavailable or ``torch.cuda.mem_get_info`` fails, so CPU-only
        tests and probe failures never crash here.

        ``hf_config`` defaults to ``self.config``; TP passes a copy carrying
        the RANK-LOCAL KV-head count so the per-block byte formula matches the
        sharded tensors this rank allocates.
        """
        from tnd.config import (
            _AUTO_BLOCKS_FALLBACK,
            compute_auto_num_gpu_blocks,
            default_gpu_memory_utilization,
        )

        if requested is not None and int(requested) > 0:
            return int(requested)  # explicit static pool — honour it verbatim

        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            logger.info(
                "num_gpu_blocks AUTO requested but device=%s has no CUDA; "
                "falling back to static %d blocks",
                self.device, _AUTO_BLOCKS_FALLBACK,
            )
            return _AUTO_BLOCKS_FALLBACK

        try:
            torch.cuda.synchronize(self.device)
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        except Exception as e:  # noqa: BLE001 - probe must never crash init
            logger.warning(
                "torch.cuda.mem_get_info failed (%s); falling back to static "
                "%d blocks", e, _AUTO_BLOCKS_FALLBACK,
            )
            return _AUTO_BLOCKS_FALLBACK

        used_bytes = total_bytes - free_bytes
        util = self.gpu_memory_utilization
        if util is None:
            util = default_gpu_memory_utilization(total_bytes)

        log_gpu_memory("after weights", self.device)

        # ---- EP reserve ---------------------------------------------------
        # The EpDispatcher is created AFTER this probe (model_runner.py, once
        # BaseModelRunner.__init__ returns) and cudaMallocs its packet slabs
        # OUTSIDE the torch allocator, so the `free_bytes` just measured
        # counts memory the dispatcher is about to take. Sizing KV against the
        # unreserved figure is what put a V4-Flash EP8 rank at 79.16 GiB of
        # 79.18 on H100-80: NCCL then could not get its channel buffers, all
        # nine CUDA-graph captures failed and the first forward OOMed.
        # ep_reserve_bytes() returns 0 whenever EP is not wired, so the
        # single-GPU path is byte-identical.
        ep_reserve = ep_reserve_bytes(
            self.model,
            max_batch_size=self.max_batch_size,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        if ep_reserve > 0:
            free_bytes = max(0, free_bytes - ep_reserve)
            used_bytes = total_bytes - free_bytes
            logger.info(
                "EP reserve: holding back %.2f GiB of the KV budget for the "
                "EpDispatcher slabs this rank has not allocated yet "
                "(free %.1f GB -> %.1f GB).",
                ep_reserve / 1024**3,
                (free_bytes + ep_reserve) / 1024**3, free_bytes / 1024**3,
            )

        # ---- model-owned reserve -------------------------------------------
        # Bytes a model allocates outside the block pool after this point
        # (DeepSeek-V4.1's window-plane pool, `prefill_reserve_bytes`). Only
        # on this formula path: a runner that measures its memory at startup
        # (`_measures_memory`) sees those bytes in its measurement instead.
        _pr = getattr(self.model, "prefill_reserve_bytes", None)
        prefill_reserve = int(_pr(max_num_batched_tokens)) if callable(_pr) else 0
        if prefill_reserve > 0:
            free_bytes = max(0, free_bytes - prefill_reserve)
            used_bytes = total_bytes - free_bytes
            logger.info(
                "model reserve: holding back %.2f GiB of the KV budget for "
                "what the model allocates outside the block pool "
                "(free %.1f GB -> %.1f GB).",
                prefill_reserve / 1024**3,
                (free_bytes + prefill_reserve) / 1024**3, free_bytes / 1024**3,
            )
        # ---- window ring pool -----------------------------------------------
        # gpt-oss's window layers keep their KV in a fixed pool of
        # ``max_batch_size x R`` blocks outside the block pool (`WindowRingKV`).
        # The per-block formula counts the full layers only, so the ring pool
        # is held back here. A runner that measures its memory sees it instead.
        ring_bytes = self._window_ring_bytes()
        if ring_bytes > 0:
            free_bytes = max(0, free_bytes - ring_bytes)
            used_bytes = total_bytes - free_bytes
            logger.info("window ring reserve: holding back %.2f GiB of the KV budget for "
                        "the window layers' ring pool", ring_bytes / 1024**3)
        # MLA models size the latent cache; pass the HF config through so the
        # per-block formula uses (kv_lora_rank + qk_rope_head_dim) not 2*K&V.
        # compute_auto_num_gpu_blocks reads kv_lora_rank straight off hf_config
        # (no MLAConfig object needed), matching the runner's MLA early-out.
        n_blocks = compute_auto_num_gpu_blocks(
            self.config if hf_config is None else hf_config,
            block_size=block_size,
            dtype=dtype,
            free_bytes=free_bytes,
            total_bytes=total_bytes,
            used_bytes=used_bytes,
            gpu_memory_utilization=util,
            max_batch_size=self.max_batch_size,
            max_blocks_per_seq=self.max_blocks_per_seq,
            max_num_batched_tokens=max_num_batched_tokens,
            per_block_bytes=per_block_bytes,
        )
        logger.info(
            "num_gpu_blocks AUTO: %d blocks (util=%.2f, total=%.1f GB, "
            "used_after_weights=%.1f GB, free=%.1f GB, block_size=%d, "
            "pool tokens=%d)",
            n_blocks, util, total_bytes / 1024**3, used_bytes / 1024**3,
            free_bytes / 1024**3, block_size, n_blocks * block_size,
        )
        return n_blocks

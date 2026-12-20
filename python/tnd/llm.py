"""High-level LLM inference API powered by TND's C++ paged attention engine.

Usage:
    from tnd import LLM, SamplingParams

    llm = LLM("meta-llama/Llama-3.1-8B-Instruct")
    outputs = llm.generate(["Hello, world!", "What is AI?"])
    for text in outputs:
        print(text)

Architecture:
    User → LLM.generate()
        → Tokenizer (encode prompts)
        → PagedAttentionEngine (C++ core: scheduling + batch assembly)
        → ModelRunner (PyTorch forward pass with paged attention)
        → Sampler (logits → tokens)
        → Tokenizer (decode tokens)
    → User
"""

from __future__ import annotations

import logging
import os
import threading
import time

import torch

import numpy as np

from concurrent.futures import Future

from transformers import AutoConfig

from tnd import session_log
from tnd.config import (
    CacheConfig,
    EngineConfig,
    SchedulerConfig,
    _default_max_blocks_per_seq,
    _validate_request_size,
)
from tnd.engine import PagedAttentionEngine
from tnd.model_runner import GenerationModelRunner
from tnd.observability import MetricsCollector
from tnd.sampler import SamplingParams
from tnd.tokenizer import Tokenizer
from tnd.worker import InferenceWorker, worker_disabled, _freeze_static_heap

logger = logging.getLogger(__name__)


class GenerationOutput:
    """Output from a single generation request."""

    def __init__(self, request_id: int, prompt: str, prompt_tokens: list[int]):
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_tokens = prompt_tokens
        self.output_tokens: list[int] = []
        self.text: str = ""
        self.finished: bool = False
        # A4: per-token logprobs (list of dicts), populated by
        # generate_with_details when SamplingParams.logprobs is set.
        self.logprobs: list | None = None

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_tokens)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_tokens)


def _refuse_draft_model_under_a_plugin_config(draft_model: str | None) -> None:
    """Stop when a draft model is asked for while a plugin config is named.

    ``LLM(draft_model=...)`` loads the draft model by name, with the builtin reader.
    A configured MODEL_SOURCE provider opens and approves only the main model, so the
    draft model would load without that check (D46 section 3, R-23). v1.0
    refuses it; v1.1 reads it through the provider's file calls.

    The test is that ``TND_PLUGIN_CONFIG`` is set, whatever kinds the config names
    (P20). It runs before ``tnd._plugins.model_root`` loads the plugins, so that no
    library is opened for a start-up that is refused anyway; narrowing it to a config
    that selects a model source is not done (P21). With the variable unset this is
    one environment read.
    """
    if not draft_model:
        return
    path = os.environ.get("TND_PLUGIN_CONFIG", "")
    if not path:
        return
    raise RuntimeError(
        f"draft_model={draft_model!r} is refused: the plugin config {path} is set "
        "(TND_PLUGIN_CONFIG), and a draft model loads by name without the model "
        "source's open. Remove draft_model, or run without the plugin config "
        "(v1.1 routes the draft model through the model source)."
    )


class LLM:
    """High-level LLM inference engine.

    Combines:
    - TND C++ core (scheduling, block management, batch assembly)
    - PyTorch model runner (forward pass with paged attention)
    - HuggingFace tokenizer
    """

    def __init__(
        self,
        model: str,
        dtype: str = "auto",
        device: str = "cuda",
        num_gpu_blocks: int | None = None,
        block_size: int | None = None,
        gpu_memory_utilization: float | None = None,
        max_num_seqs: int = 256,
        max_num_batched_tokens: int = 8192,
        max_blocks_per_seq: int | None = None,
        enable_prefix_caching: bool = True,
        kv_cache_dtype: str = "auto",
        quantization: str | None = None,
        trust_remote_code: bool = False,
        use_vmm_allocator: bool = False,
        enable_lpm_scheduling: bool | None = None,
        max_prefill_tokens: int = 0,
        enable_cuda_graph: bool = True,
        draft_model: str | None = None,
        num_speculative_tokens: int = 4,
        ngram_speculative: bool = False,
        ngram_min: int = 1,
        ngram_max: int = 4,
        mtp_speculative: bool = False,
        use_worker: bool | None = None,
        worker_max_queue_depth: int = 1024,
        enable_metrics: bool = True,
        kv_host_tier_gib: float | str = 0,
    ):
        """Initialize LLM engine.

        Args:
            model: HuggingFace model ID or local path.
            dtype: Model dtype.
            device: Device.
            num_gpu_blocks: KV cache blocks on GPU. ``None``/0 (default) =
                AUTO: size the pool to ``gpu_memory_utilization`` of total GPU
                memory after the weights load (vLLM/SGLang style). A positive
                int forces a static pool.
            gpu_memory_utilization: Auto-sizing target fraction of total GPU
                memory (weights + KV + workspace + graph pool). Default 0.85.
                Ignored when ``num_gpu_blocks`` is a positive int.
            block_size: Tokens per cache block. ``None`` (default) derives the
                block size from the model's `tnd.kv_spec.CacheSpec` (16 for
                dense/MLA, 128 for DeepSeek-V4). An explicit value must be a
                positive multiple of `CacheSpec.min_block_size()`.
            max_num_seqs: Maximum concurrent sequences.
            max_num_batched_tokens: Maximum tokens per batch.
            max_prefill_tokens: Per-step budget for prefill tokens (0 = unbounded
                by class; the plain token budget still applies). Bounds how much
                prompt work one step can carry alongside its decodes.
            max_blocks_per_seq: Maximum blocks per sequence.
            enable_prefix_caching: Enable prefix cache sharing.
            kv_cache_dtype: KV cache storage dtype. "auto" follows the model compute
                dtype (default, bit-identical to prior behavior). "fp8_e4m3fn" halves
                KV memory; requires the FP8 KV kernels (P2/P3) to be correct
                end-to-end — P1 scaffold only.
            use_vmm_allocator: when True, the KV cache and runner-internal
                tensors are routed through ``CudaVmmPool`` via a scoped
                ``torch.cuda.MemPool`` (T-TRT-KV-VMM-ENGINE / spec §2.5).
                Cheaper alloc/free traffic on steady-state inference; removes
                the need to LD_PRELOAD libtnd_preload.so for TND's own runs.
                Default OFF — opt-in until soak-tested across the bench fleet.
                Failure to install the pool (missing libtnd_alloc.so, torch<2.5,
                no CUDA) downgrades to a warning + the default PyTorch
                allocator; LLM construction still succeeds.
            trust_remote_code: Trust remote code in HuggingFace models.
            draft_model: Smaller model for speculative decoding (e.g., "Qwen/Qwen2.5-0.5B-Instruct").
            num_speculative_tokens: Number of tokens to speculate per step (K).
            kv_host_tier_gib: pinned host RAM for evicted prefix-cache blocks
                (`tnd.kv_host_tier`). 0 (default) = off; "auto" = free RAM minus
                max(16 GiB, 20 % of RAM); a number = that many GiB. Needs prefix
                caching and an engine with ``enable_host_tier``.
        """
        # Before the first read of either model.
        _refuse_draft_model_under_a_plugin_config(draft_model)
        # A configured plugin MODEL_SOURCE opens the model before the first read, and every
        # read below uses its local root. With no plugin config: unchanged.
        from tnd._plugins import model_root as _plugin_model_root
        model, _ = _plugin_model_root(model)
        logger.info(f"Initializing TND LLM with model: {model}")

        session_log.log_llm_init(
            model=model,
            dtype=dtype,
            device=device,
            extra={
                "num_gpu_blocks": num_gpu_blocks,
                "block_size": block_size,
                "max_num_seqs": max_num_seqs,
                "max_num_batched_tokens": max_num_batched_tokens,
                "max_blocks_per_seq": max_blocks_per_seq,
                "enable_prefix_caching": enable_prefix_caching,
                "kv_cache_dtype": kv_cache_dtype,
                "enable_lpm_scheduling": enable_lpm_scheduling,
                "enable_cuda_graph": enable_cuda_graph,
                "draft_model": draft_model,
                "num_speculative_tokens": num_speculative_tokens,
                "use_vmm_allocator": use_vmm_allocator,
            },
        )

        # Tokenizer
        self.tokenizer = Tokenizer(model, trust_remote_code=trust_remote_code)

        # Stash constructor args for the LLM.embed() back-compat shim.
        # New code should use ``tnd.Embedder`` directly — but callers
        # written against the pre-split API (single ``LLM`` instance for
        # both generate and embed) still exist in the field. See the
        # ``embed()`` method at the bottom of this class.
        self._compat_model = model
        self._compat_dtype = dtype
        self._compat_device = device
        self._compat_trust_remote_code = trust_remote_code
        self._compat_embedder: "Embedder | None" = None

        # Resolve max_blocks_per_seq before the engine spins up: the C++
        # scheduler and CUDAGraphBuffers both size their per-seq buffers from
        # this value, and ``max_blocks_per_seq * block_size`` is the hard cap
        # on per-sequence context. ``AutoConfig.from_pretrained`` reads only
        # ``config.json`` (no weights), so the double-load with
        # ``ModelRunner.load_model`` below is cheap. See
        # ``docs/performance/v25_8_regression_audit_2026-05-25.md`` §4.4 for
        # why hardcoded defaults were wrong.
        #
        # DeepSeek-V4.1 is refused first, with the list of what is missing:
        # transformers 5.18 does not know `deepseek_v41`, so AutoConfig would
        # fail with an error that names neither the model nor the gap.
        from transformers import PretrainedConfig
        from tnd.models.deepseek_v41 import refuse_deepseek_v41
        raw_config, _ = PretrainedConfig.get_config_dict(
            model, trust_remote_code=trust_remote_code,
        )
        refuse_deepseek_v41(raw_config, model)
        from tnd.models.deepseek_v41 import is_v41_raw_config
        if is_v41_raw_config(raw_config):   # only reached with TND_V41_SERVE=1
            from tnd.models.deepseek_v41_serve import hf_config_for
            hf_config = hf_config_for(raw_config, model)
        else:
            hf_config = AutoConfig.from_pretrained(
                model, trust_remote_code=trust_remote_code,
            )
        from tnd.kv_spec import resolve_config_block_size
        _requested_block_size = block_size
        block_size, _cache_spec = resolve_config_block_size(hf_config, block_size)
        if _requested_block_size is None:
            logger.info(
                "block_size resolved to %d (%s cache spec, min_block_size=%d)",
                block_size, _cache_spec.family, _cache_spec.min_block_size(),
            )
        if max_blocks_per_seq is None:
            max_blocks_per_seq = _default_max_blocks_per_seq(
                hf_config, block_size,
            )
            logger.info(
                "max_blocks_per_seq auto-derived: %d blocks "
                "(model.max_position_embeddings=%s, block_size=%d, "
                "per-seq token cap=%d)",
                max_blocks_per_seq,
                getattr(hf_config, "max_position_embeddings", "unknown"),
                block_size,
                max_blocks_per_seq * block_size,
            )
        # Stash both halves of the cap so submission validators can read
        # them without recomputing from EngineConfig (which buries it).
        self._max_blocks_per_seq = max_blocks_per_seq
        self._block_size = block_size

        # Build the model runner FIRST so the KV pool can auto-size. When
        # ``num_gpu_blocks`` is None/0 (the AUTO default), BaseModelRunner
        # probes GPU memory after the weights load and sizes the pool to
        # ``gpu_memory_utilization`` of total memory; the resolved count lands
        # on ``runner.num_gpu_blocks``. The C++ engine's BlockManager MUST size
        # from the SAME number as the Python KV cache the runner just
        # allocated, so we read it back and feed it into the EngineConfig below.
        #
        # For embedding, use the ``Embedder`` class in ``tnd.embedder``.
        # Route the runner's GPU allocations (model weights, KV cache,
        # workspace) through CudaVmmPool when use_vmm_allocator is set.
        # ``maybe_vmm_alloc_context`` is a no-op when disabled or setup fails.
        from tnd.vmm_allocator import maybe_vmm_alloc_context
        with maybe_vmm_alloc_context(use_vmm_allocator):
            if mtp_speculative:
                # DeepSeek-V4's MTP head drafts one token per step and the model
                # verifies it itself (`V4ForCausalLM._decode_pairs`). The block
                # is built only on request (`tnd.config.set_mtp_env`).
                from tnd.config import set_mtp_env
                set_mtp_env()
                num_speculative_tokens = 1
            # Qwen3.5/3.6-MoE state checkpoints: `LLM` never wires them (no
            # `declare_state_checkpoint_entry`), so its prefix caching stays refused and
            # planes allocated here would only shrink the KV pool. An operator's value wins.
            from tnd.models.qwen3_x_moe import STATE_CHECKPOINTS_ENV
            if os.environ.get(STATE_CHECKPOINTS_ENV, "") == "":
                os.environ[STATE_CHECKPOINTS_ENV] = "0"
            self.runner = GenerationModelRunner(
                model_name_or_path=model,
                dtype=dtype,
                device=device,
                num_gpu_blocks=num_gpu_blocks,
                block_size=block_size,
                trust_remote_code=trust_remote_code,
                enable_cuda_graph=enable_cuda_graph,
                max_batch_size=max_num_seqs,
                max_blocks_per_seq=max_blocks_per_seq,
                max_num_batched_tokens=max_num_batched_tokens,
                engine_vocab_size=self.tokenizer.vocab_size,
                gpu_memory_utilization=gpu_memory_utilization,
                kv_cache_dtype=kv_cache_dtype,
                quantization=quantization,
                max_prefill_tokens=int(max_prefill_tokens or 0) or None,
                # DeepSeek-V4 MTP under EP with peers needs tnd-serve's convoy; this API
                # runs none, so the runner refuses it at load, on every rank together,
                # after the ranks agreed what each built (`_agree_ep_start`)
                mtp_entry="llm",
                mtp_requested=bool(mtp_speculative),
            )

        # Single source of truth for the block count (auto-probe or override).
        num_gpu_blocks = self.runner.num_gpu_blocks

        # Decided here, after the runner, because only the built model can say
        # how it keys its speculative state.
        from tnd.speculative import mtp_prefix_caching
        enable_prefix_caching = mtp_prefix_caching(
            mtp_speculative, enable_prefix_caching, self.runner.model)
        # A model whose per-request state a prefix-cache hit cannot restore
        # (Qwen3.5/3.6-MoE's linear-attention layers) runs without prefix caching.
        _pc_refusal = getattr(self.runner.model, "prefix_caching_refusal", None)
        if _pc_refusal and enable_prefix_caching:
            logger.info("prefix caching = off -- %s", _pc_refusal)
            enable_prefix_caching = False
        # gpt-oss's window ring (`GenerationModelRunner.enable_window_ring`): one ring per
        # request, so at most the rings the pool holds. Prefix caching stays on: the
        # engine backs each hit off and re-runs its last blocks to refill the ring.
        _ring = getattr(getattr(self.runner, "kv_cache", None), "window_ring", None)
        if _ring is not None:
            if enable_prefix_caching:
                logger.info("auto-config: prefix caching = on -- %s",
                            _ring.layout.prefix_caching_note(_ring.block_size))
            max_num_seqs = min(int(max_num_seqs), _ring.max_seqs)

        # C++ paged attention engine (scheduling + batch assembly). Sized from
        # the SAME block count the runner's KV cache used.
        engine_config = EngineConfig(
            cache=CacheConfig(
                num_gpu_blocks=num_gpu_blocks,
                block_size=block_size,
                enable_prefix_caching=enable_prefix_caching,
                kv_cache_dtype=kv_cache_dtype,
            ),
            scheduler=SchedulerConfig(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                enable_lpm_scheduling=enable_lpm_scheduling,
                max_prefill_tokens=int(max_prefill_tokens),
            ),
            max_blocks_per_seq=max_blocks_per_seq,
            vocab_size=self.tokenizer.vocab_size,
        )
        self.engine = PagedAttentionEngine(engine_config)
        # The C++ graph planner (tnd.graph_family): every batch the engine
        # assembles carries its plan; an older _paged_core has no setter.
        _gp = getattr(getattr(self, "runner", None), "graph_planner_handle", lambda: None)()
        if _gp is not None and hasattr(self.engine._core, "set_graph_planner"):
            self.engine._core.set_graph_planner(_gp)
        # DeepSeek-V4 MTP: every decode row gets two positions (a row without a
        # draft is padded by the assembler), so the model runs one decode road. Only
        # where the model records no 1-token decode graph (`mtp_skips_load_decode_graphs`).
        if (mtp_speculative and hasattr(self.engine._core, "set_pad_decode_rows")
                and getattr(self.runner.model, "mtp_skips_load_decode_graphs",
                            lambda: False)()):
            self.engine._core.set_pad_decode_rows(True)
            logger.info("MTP pad mode on: a decode row without a draft runs as two "
                        "positions beside the verify rows")
        # Host-RAM tier of the prefix cache
        # B3): pinned host copies of evicted cached blocks. Off by default until
        # the full benchmark matrix has run.
        self.kv_host_tier = None
        from tnd.kv_host_tier import parse_host_tier_gib
        _tier_gib = parse_host_tier_gib(kv_host_tier_gib)
        if _tier_gib != 0:
            if not enable_prefix_caching:
                raise ValueError("kv_host_tier_gib needs enable_prefix_caching=True: the tier "
                                 "keeps evicted cached prefixes, and there are none")
            from tnd.kv_host_tier import enable_on_engine
            # The plane slots are sized from this engine's tail planes: it does
            # not read TND_PLANE_TAIL_BLOCKS (only the C++ serve loop does).
            _tails = getattr(self.engine._core, "plane_tail_blocks", None)
            self.kv_host_tier = self.runner.enable_kv_host_tier(
                _tier_gib, tail_blocks=int(_tails()) if callable(_tails) else None)
            if self.kv_host_tier is not None:
                enable_on_engine(self.engine._core, self.kv_host_tier)
                _sink = getattr(self.engine._core, "set_host_restore_cost", None)
                if _sink is not None:
                    self.kv_host_tier.cost_sink = _sink
                _sink = getattr(self.engine._core, "set_host_spill_cost", None)
                if _sink is not None:
                    self.kv_host_tier.spill_cost_sink = _sink
        # KV growth: the runner maps more blocks
        # between steps and hands them to this engine; an older _paged_core
        # has no grow_blocks and the pool stays fixed.
        _attach = getattr(getattr(self, "runner", None), "attach_kv_engine", None)
        if _attach is not None and hasattr(self.engine._core, "grow_blocks"):
            # The caller's gpu_memory_utilization is a cap; without one the pool
            # grows into what one prompt step leaves free (tnd.serve has the rule).
            from types import SimpleNamespace
            from tnd.kv_growth import kv_growth_keeps_util_share
            _keep, _why = kv_growth_keeps_util_share(
                SimpleNamespace(gpu_memory_utilization=gpu_memory_utilization), env={})
            _core = self.engine._core
            _attach(_core.grow_blocks, _core.set_prefill_memory_cap,
                    keep_util_share=_keep, why=_why,
                    budget=_core if hasattr(_core, "prompt_memory_decision") else None)
        # A model that keeps state per request binds it by the engine's
        # request slot (GenerationModelRunner.needs_request_slots).
        _slots = getattr(getattr(self, "runner", None), "needs_request_slots", None)
        if _slots is not None and _slots():
            self.engine._core.set_request_slots(True)
            # The hybrid linear-attention model takes its slot owner table from
            # the engine (GenerationModelRunner.needs_slot_owner_table). An older
            # core without the call leaves the model to build the table itself.
            _owner = getattr(self.engine._core, "set_slot_owner_table", None)
            if _owner is not None and self.runner.needs_slot_owner_table():
                _owner(True)
        if _ring is not None:
            self.runner.enable_window_ring(self.engine._core)
        # The route of a mixed step, priced per shape once the pool has settled
        # (GenerationModelRunner.price_mixed_routes; the static rule where it refuses).
        _price = getattr(getattr(self, "runner", None), "price_mixed_routes", None)
        if _price is not None:
            _price()

        # Draft model for speculative decoding
        self.draft_runner = None
        self.num_spec_tokens = num_speculative_tokens
        # #7 spec-decode S5: the proposer that drives the draft model for K
        # greedy drafts per verify step. Built only when a draft model is
        # configured; None on the default (non-spec) path so the worker's
        # decode loop is byte-identical for every existing caller.
        self._proposer = None
        if draft_model:
            logger.info(f"Loading draft model for speculation: {draft_model}")
            # Draft model gets its own KV cache but shares the same block count
            draft_blocks = max(num_gpu_blocks // 4, 256)
            from tnd.vmm_allocator import maybe_vmm_alloc_context
            with maybe_vmm_alloc_context(use_vmm_allocator):
                self.draft_runner = GenerationModelRunner(
                    model_name_or_path=draft_model,
                    dtype=dtype,
                    device=device,
                    num_gpu_blocks=draft_blocks,
                    block_size=block_size,
                    trust_remote_code=trust_remote_code,
                    # The proposer drives the draft model's bs=1 cached-decode
                    # steps through this runner's captured CUDA graph (the
                    # SpeculativeProposer._draft_decode_token path), replacing the
                    # ~hundreds of eager kernel launches per draft token that made
                    # spec-decode launch-bound (profile: 62k cudaLaunchKernel for a
                    # 48-token spec generate, CPU 595ms ≫ CUDA 392ms). The draft's
                    # only un-graphed forward is the first-round full prefill
                    # (graphs are decode-only). Inherits the LLM's graph setting so
                    # TND_DISABLE / eager A-B still works.
                    enable_cuda_graph=enable_cuda_graph,
                    max_batch_size=max_num_seqs,
                    max_blocks_per_seq=max_blocks_per_seq,
                    max_num_batched_tokens=max_num_batched_tokens,
                    engine_vocab_size=self.tokenizer.vocab_size,
                    kv_cache_dtype=kv_cache_dtype,
                )
            from tnd.speculative import SpeculativeProposer
            self._proposer = SpeculativeProposer(
                self.draft_runner,
                self.num_spec_tokens,
                eos_token_ids=self.tokenizer.eos_token_id,
            )
        elif mtp_speculative:
            if not getattr(self.runner.model, "handles_spec_verify", False):
                raise ValueError(
                    "mtp_speculative=True needs a model with an MTP block that verifies "
                    "its own drafts (DeepSeek-V4 with TND_V4_MTP=1); this model has none.")
            from tnd.speculative import ModelDraftProposer
            logger.info("Speculative drafting: the model's MTP head (K=1)")
            self._proposer = ModelDraftProposer(num_spec_tokens=1)
        elif ngram_speculative:
            # #7 v42: n-gram / prompt-lookup drafting — a FREE draft (suffix
            # match against the request's own context, no draft model / KV).
            # Reuses the entire verify pipeline (graphed paged-prefill verify +
            # ragged accept); only the proposer differs. The net-win lever the
            # draft-model path can't reach at bs=1: a spec step costs just the
            # ~8ms graphed verify producing up to K+1 tokens, so it clears
            # non-spec on input-grounded / repetitive traffic.
            logger.info(
                "Speculative drafting: n-gram / prompt-lookup "
                f"(K={self.num_spec_tokens}, n={ngram_min}..{ngram_max})"
            )
            from tnd.ngram_proposer import NgramProposer
            self._proposer = NgramProposer(
                self.num_spec_tokens,
                min_ngram=ngram_min,
                max_ngram=ngram_max,
                eos_token_ids=self.tokenizer.eos_token_id,
            )

        self._next_request_id = 0

        # The C++ scheduler, model runner, and KV cache are all *single-driver*
        # state — concurrent generate() calls from multiple Python threads
        # would race on the shared request queue (mixed-thread req_ids in
        # each step's batch) and on FlashInfer's shared `_plan_valid` /
        # workspace. Serialize generate() to make the public API safe for
        # naive parallel callers (e.g. an HTTP /v1/batch handler that spawns
        # threads per request). For real throughput-oriented multiplexing,
        # drive the engine from one inference thread that pulls from a queue.
        self._generate_lock = threading.Lock()

        # XGrammar compiler is built lazily on first structured-generation
        # request so importing tnd (and running plain text generation) does
        # not require the xgrammar wheel to be installed.
        self._grammar_compiler = None
        self._grammar_tokenizer_info = None
        # Compile lock — xgrammar GrammarCompiler is not documented as
        # thread-safe; the worker is single-threaded, but
        # _get_grammar_state runs on caller threads so we need a guard.
        self._grammar_lock = threading.Lock()

        # Production-grade default: drive the engine from a single
        # internal worker thread fed by a multi-producer queue.
        # Concurrent callers no longer contend on _generate_lock — they
        # fan into the worker's same-params cohorts and get full
        # continuous batching. Override with ``use_worker=False`` or
        # ``TND_DISABLE_INFERENCE_WORKER=1`` to use the legacy in-thread
        # driver (kept for debugging / A-B comparison).
        if use_worker is None:
            use_worker = not worker_disabled()
        self._use_worker = bool(use_worker)

        # A7: Prometheus collector. Wire the engine-stats callback so
        # running/waiting/KV-util gauges refresh lazily at scrape time — no
        # per-step C++ calls on the hot path. If prometheus_client is absent
        # the collector is a no-op; drop it to None so the worker's per-step
        # metric hooks are skipped entirely (zero hot-path overhead).
        self._metrics = MetricsCollector(model) if enable_metrics else None
        if self._metrics is not None and not self._metrics.enabled:
            self._metrics = None
        if self._metrics is not None:
            _total_blocks = num_gpu_blocks
            _engine = self.engine
            self._metrics.engine_stats_fn = lambda: (
                _engine.num_running, _engine.num_waiting,
                _engine.num_free_blocks, _total_blocks,
            )

        if self._use_worker:
            self._worker = InferenceWorker(
                self.engine,
                self.runner,
                self.tokenizer,
                grammar_factory=self._get_grammar_state,
                max_queue_depth=worker_max_queue_depth,
                max_blocks_per_seq=self._max_blocks_per_seq,
                block_size=self._block_size,
                metrics=self._metrics,
                # #7 spec-decode S5: when a draft model is configured, hand the
                # proposer + K to the worker so its decode loop runs the
                # propose -> verify -> accept path. None / 0 keep the worker on
                # the plain single-token decode path (default, untouched).
                proposer=self._proposer,
                num_spec_tokens=(
                    self.num_spec_tokens if self._proposer is not None else 0
                ),
            )
        else:
            self._worker = None
            # A3: the worker freezes the static heap itself; on the legacy
            # in-thread path do it here after the model + engine are built.
            _freeze_static_heap("LLM")

    def _ensure_grammar_compiler(self):
        if self._grammar_compiler is not None:
            return self._grammar_compiler
        try:
            import xgrammar
        except ImportError as e:
            raise RuntimeError(
                "Structured generation (json_schema/json_object/regex/grammar) "
                "requires the 'xgrammar' package. Install it with: pip install "
                "xgrammar"
            ) from e

        vocab = [
            self.tokenizer.hf_tokenizer.decode([i])
            for i in range(self.tokenizer.vocab_size)
        ]
        stop_token_ids = []
        if self.tokenizer.eos_token_id is not None:
            stop_token_ids.append(self.tokenizer.eos_token_id)

        tokenizer_info = xgrammar.TokenizerInfo(
            vocab,
            stop_token_ids=stop_token_ids,
        )
        # Cache tokenizer_info separately: xgrammar's GrammarCompiler does not
        # expose it back as a public attribute (verified on xgrammar 0.1.32),
        # but the C++ GrammarState constructor needs both serialized blobs.
        self._grammar_tokenizer_info = tokenizer_info
        # cache_enabled (vLLM trick): identical grammars are not recompiled —
        # the biggest latency win for structured workloads. Guarded so an
        # older xgrammar without the kwarg still constructs.
        try:
            self._grammar_compiler = xgrammar.GrammarCompiler(
                tokenizer_info, cache_enabled=True,
            )
        except TypeError:
            self._grammar_compiler = xgrammar.GrammarCompiler(tokenizer_info)
        return self._grammar_compiler

    def _get_grammar_state(self, sampling_params: SamplingParams):
        """Compile JSON schema or Regex into a C++-compatible GrammarState.

        Thread-safe: the underlying xgrammar GrammarCompiler is treated
        as not concurrent-safe, so we guard with a lock. Callers (e.g.
        the InferenceWorker) invoke this on submitter threads.
        """
        sp = sampling_params
        if not (sp.json_schema or sp.regex or sp.json_object or sp.grammar):
            return None

        with self._grammar_lock:
            compiler = self._ensure_grammar_compiler()
            try:
                if sp.json_schema:
                    compiled_grammar = compiler.compile_json_schema(sp.json_schema)
                elif sp.json_object:
                    # Any valid JSON (objects, arrays at root) — sglang $$ANY$$
                    # path. compile_builtin_json_grammar() is the true any-JSON
                    # entrypoint; fall back to object-only schema on older wheels.
                    if hasattr(compiler, "compile_builtin_json_grammar"):
                        compiled_grammar = compiler.compile_builtin_json_grammar()
                    else:
                        compiled_grammar = compiler.compile_json_schema(
                            '{"type": "object"}'
                        )
                elif sp.grammar:
                    compiled_grammar = compiler.compile_grammar(sp.grammar)  # EBNF
                else:
                    compiled_grammar = compiler.compile_regex(sp.regex)
            except Exception as e:  # noqa: BLE001 — surface a clear field error
                raise ValueError(
                    f"Failed to compile grammar spec: {e}"
                ) from e
            cg_json = compiled_grammar.serialize_json()
            ti_json = self._grammar_tokenizer_info.serialize_json()

        from tnd._paged_core import GrammarState as _GrammarState
        return _GrammarState.from_serialized(cg_json, ti_json)

    def generate(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
    ) -> list[str]:
        """Generate completions for one or more prompts.

        Thread-safe under both backends:

        * Default (``use_worker=True``): callers submit to the
          ``InferenceWorker`` queue; one driver thread does the engine
          work, fanning concurrent submissions into same-params
          cohorts. This is the recommended production path.
        * Legacy (``use_worker=False`` or
          ``TND_DISABLE_INFERENCE_WORKER=1``): callers serialise on
          ``_generate_lock`` and each runs its own engine loop. The
          v25.4 NaN-race-fix path.

        Args:
            prompts: Single prompt string or list of prompts.
            sampling_params: Sampling configuration. Defaults to greedy decoding.

        Returns:
            List of generated text strings (one per input prompt).
        """
        if self._use_worker:
            return self._worker.generate(prompts, sampling_params)
        with self._generate_lock:
            return self._generate_impl(prompts, sampling_params)

    def submit(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
        *,
        timeout: float | None = None,
    ) -> Future:
        """Async submission. Returns a ``concurrent.futures.Future`` that
        resolves to a ``list[str]`` (one entry per prompt).

        Only available when the worker is enabled (the default). Use
        ``Future.result()`` to block, ``Future.cancel()`` to abort, and
        ``Future.add_done_callback`` for asyncio bridging.

        Raises:
            RuntimeError: the LLM was constructed with ``use_worker=False``.
            tnd.worker.WorkerDeadError: the worker has stopped.
            tnd.worker.QueueFullError: backpressure timeout elapsed.
        """
        if not self._use_worker:
            raise RuntimeError(
                "LLM.submit() requires the inference worker. Construct "
                "LLM(..., use_worker=True) or unset TND_DISABLE_INFERENCE_WORKER."
            )
        return self._worker.submit(prompts, sampling_params, timeout=timeout)

    def close(self, timeout: float | None = 30.0) -> None:
        """Drain and stop the inference worker (if enabled).

        Safe to call multiple times. Idempotent on the legacy path.
        """
        if self._worker is not None:
            self._worker.close(timeout=timeout)

    def __enter__(self) -> "LLM":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        # Best-effort daemon-thread shutdown so a leaked LLM does not
        # keep the process alive at exit. Never raise from __del__.
        try:
            self.close(timeout=5.0)
        except Exception:  # noqa: BLE001
            pass

    def _generate_impl(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
    ) -> list[str]:
        if isinstance(prompts, str):
            prompts = [prompts]

        if sampling_params is None:
            sampling_params = SamplingParams(temperature=0)

        # Tokenize and submit requests
        outputs: dict[int, GenerationOutput] = {}
        for prompt in prompts:
            req_id = self._next_request_id
            self._next_request_id += 1

            tokens = self.tokenizer.encode(prompt)
            _validate_request_size(
                num_prompt_tokens=len(tokens),
                max_new_tokens=sampling_params.max_new_tokens,
                max_blocks_per_seq=self._max_blocks_per_seq,
                block_size=self._block_size,
            )
            grammar_state = self._get_grammar_state(sampling_params)
            self.engine.add_request(req_id, tokens, sampling_params.max_new_tokens, grammar=grammar_state)
            session_log.log_request(
                request_id=req_id,
                num_prompt_tokens=len(tokens),
                max_new_tokens=sampling_params.max_new_tokens,
                task="generate",
                sampling_params=sampling_params,
                grammar=grammar_state is not None,
            )
            outputs[req_id] = GenerationOutput(req_id, prompt, tokens)

        # Add stop tokens. FULL field copy — dropping a field here silently
        # disables that feature on the legacy (use_worker=False) path.
        stop_ids = set(sampling_params.stop_token_ids)
        if self.tokenizer.eos_token_id is not None:
            stop_ids.add(self.tokenizer.eos_token_id)
        sampling_params = SamplingParams(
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
        )

        # Inference loop: engine schedules → model runs → engine updates
        model_output = None
        num_finished = 0
        total_requests = len(prompts)
        step_count = 0
        t0 = time.perf_counter()

        penalties_active = sampling_params.penalties_active

        while num_finished < total_requests:
            # C++ engine: schedule requests + assemble batch.
            # The result dict includes finished_ids — the C++ scheduler now
            # also enforces max_output_tokens, so the Python loop no longer
            # checks finish conditions per-request or calls abort().
            batch = self.engine.step(model_output)

            # Drain finished IDs that the engine signalled this step (from
            # the *previous* forward's tokens — finishes are detected inside
            # update_from_output, which step() runs before scheduling).
            for fid in batch.get("finished_ids", ()):
                fid = int(fid)
                if fid in outputs and not outputs[fid].finished:
                    outputs[fid].finished = True
                    num_finished += 1

            if batch["num_reqs"] == 0:
                if num_finished < total_requests:
                    # Engine has nothing scheduled but some requests are still
                    # outstanding — abnormal exit.
                    break
                break

            step_count += 1

            # Repetition-penalty path is the only place we still need
            # per-request output-token history in Python. At temperature=0
            # this is skipped entirely.
            batch_output_tokens = None
            if penalties_active:
                req_ids_in_batch = np.asarray(batch["req_ids"][:batch["num_reqs"]])
                batch_output_tokens = [
                    outputs[int(rid)].output_tokens if int(rid) in outputs else []
                    for rid in req_ids_in_batch
                ]

            # PyTorch: run model forward pass + sample.
            model_output = self.runner.forward(
                batch, sampling_params, batch_output_tokens
            )

            # Append generated tokens. We still track them in Python so
            # detokenisation at the end has them locally; the C++ engine
            # has its own copy in `req.token_ids`. (Future v23b: pull
            # tokens lazily from C++ at the end and skip this list-append
            # in the hot path entirely.)
            tokens_arr = model_output["tokens"]
            req_ids_arr = model_output["req_ids"]
            for i in range(req_ids_arr.shape[0]):
                rid = int(req_ids_arr[i])
                ent = outputs.get(rid)
                if ent is not None and not ent.finished:
                    ent.output_tokens.append(int(tokens_arr[i]))

        elapsed = time.perf_counter() - t0
        total_output_tokens = sum(o.num_output_tokens for o in outputs.values())
        total_prompt_tokens = sum(o.num_prompt_tokens for o in outputs.values())
        logger.info(
            f"Generation complete: {total_requests} requests, "
            f"{total_output_tokens} output tokens, "
            f"{step_count} steps, {elapsed:.2f}s "
            f"({total_output_tokens / max(elapsed, 1e-9):.1f} tok/s)"
        )
        session_log.log_generate_summary(
            num_prompts=total_requests,
            duration_s=elapsed,
            prompt_tokens=total_prompt_tokens,
            output_tokens=total_output_tokens,
            sampling_params=sampling_params,
        )

        # Decode and return in original order
        results = []
        for i, prompt in enumerate(prompts):
            req_id = self._next_request_id - len(prompts) + i
            out = outputs[req_id]
            out.text = self.tokenizer.decode(out.output_tokens)
            results.append(out.text)

        return results

    def generate_with_details(
        self,
        prompts: str | list[str],
        sampling_params: SamplingParams | None = None,
    ) -> list[GenerationOutput]:
        """Like generate() but returns full GenerationOutput objects.

        When ``SamplingParams.logprobs`` is set, each output's ``.logprobs`` is
        a list of per-token dicts ``{token_id, logprob, rank, top:[(id,lp)...]}``
        (column 0 / ``token_id`` is the sampled token; ``rank==1`` means it was
        the argmax). Requires the worker backend (the default).
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        if not self._use_worker:
            raise NotImplementedError(
                "generate_with_details requires the inference worker "
                "(use_worker=True / default)."
            )

        fut = self._worker.submit(prompts, sampling_params)
        texts = fut.result()
        lp_results = getattr(fut, "_tnd_logprobs_results", None)

        outputs: list[GenerationOutput] = []
        for i, prompt in enumerate(prompts):
            out = GenerationOutput(-1, prompt, self.tokenizer.encode(prompt))
            out.text = texts[i] if texts and i < len(texts) else ""
            out.finished = True
            if lp_results is not None and i < len(lp_results):
                out.logprobs = lp_results[i]
            outputs.append(out)
        return outputs


    @property
    def num_running(self) -> int:
        return self.engine.num_running

    @property
    def num_waiting(self) -> int:
        return self.engine.num_waiting

    @property
    def num_free_blocks(self) -> int:
        return self.engine.num_free_blocks

    # ------------------------------------------------------------------
    # Backward-compat shim: LLM.embed() → tnd.Embedder
    # ------------------------------------------------------------------
    #
    # Before the LLM/Embedder split (2026-05), the unified ``LLM`` class
    # carried both ``generate()`` and ``embed()``. The split kept LLM
    # generation-only and moved the embedding API to a new ``Embedder``
    # class so each runner has a straight-line forward path. Callers
    # written against the old API still call ``llm.embed(texts)`` —
    # notably QuantizerCore's ``vector_engine.embedding.tnd_embedding``,
    # which is vendored as the agent's bundled tnd code.
    #
    # This shim lazily constructs a sibling ``Embedder`` (sharing the
    # same model/device/dtype) on first call and delegates. It pays a
    # full second model load (the LLM's GenerationModelRunner and the
    # Embedder's EmbeddingModelRunner cannot share weights — they have
    # different forward paths). Callers that care about VRAM should
    # migrate to constructing ``tnd.Embedder`` directly and dropping
    # the generation-only ``LLM``.
    def embed(self, prompts):
        """Compute embeddings via a sibling ``Embedder``.

        DEPRECATED: prefer ``from tnd import Embedder`` and call
        ``Embedder.embed()`` directly. This shim exists so unmigrated
        callers continue to work; it allocates a second model + engine
        on first call and emits a ``DeprecationWarning``.

        Args:
            prompts: A single string or list of strings to embed.

        Returns:
            ``np.ndarray`` of shape ``(N, embed_dim)``, L2-normalized,
            from the Embedder's pooler.
        """
        import warnings
        warnings.warn(
            "tnd.LLM.embed() is deprecated and will be removed in a "
            "future release. Use tnd.Embedder for embedding workloads.",
            DeprecationWarning,
            stacklevel=2,
        )
        # Validate prompt sizes BEFORE the expensive sibling-Embedder
        # construction. Embedding requests don't autoregress, so
        # max_new_tokens=0. Mirrors the validation in generate().
        if isinstance(prompts, str):
            _prompts_list = [prompts]
        else:
            _prompts_list = list(prompts)
        for _p in _prompts_list:
            _tokens = self.tokenizer.encode(_p)
            _validate_request_size(
                num_prompt_tokens=len(_tokens),
                max_new_tokens=0,
                max_blocks_per_seq=self._max_blocks_per_seq,
                block_size=self._block_size,
            )
        if self._compat_embedder is None:
            from tnd.embedder import Embedder
            logger.info(
                "LLM.embed() compat shim: constructing sibling Embedder "
                "for model=%s (this allocates a second engine; consider "
                "switching the caller to tnd.Embedder directly).",
                self._compat_model,
            )
            self._compat_embedder = Embedder(
                model=self._compat_model,
                dtype=self._compat_dtype,
                device=self._compat_device,
                trust_remote_code=self._compat_trust_remote_code,
            )
        return self._compat_embedder.embed(prompts)

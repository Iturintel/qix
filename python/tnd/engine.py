"""Thin Python wrapper around the C++ paged attention engine core."""

from __future__ import annotations

import numpy as np

from tnd import session_log
from tnd.config import EngineConfig

try:
    from tnd._paged_core import EngineCore as _EngineCore
    from tnd._paged_core import GrammarState as _GrammarState
    _IMPORT_ERROR: ImportError | None = None
except ImportError as e:
    _EngineCore = None
    _GrammarState = None
    _IMPORT_ERROR = e


class PagedAttentionEngine:
    """Paged attention engine with C++ hot path.

    Python responsibilities:
    - User-facing API (add_request, abort, step)
    - Configuration and initialization
    - Policy callbacks (optional)
    """

    def __init__(self, config: EngineConfig | None = None):
        if _EngineCore is None:
            import os
            import sys
            from pathlib import Path

            pkg_dir = Path(__file__).resolve().parent
            so_candidates = sorted(pkg_dir.glob("_paged_core*.so"))
            if so_candidates:
                so_state = "present but failed to load: " + ", ".join(
                    p.name for p in so_candidates
                )
            else:
                so_state = f"no _paged_core*.so file found in {pkg_dir}"

            raise ImportError(
                "tnd._paged_core could not be imported.\n"
                f"  package dir: {pkg_dir}\n"
                f"  extension:   {so_state}\n"
                f"  python:      {sys.version.split()[0]} ({sys.implementation.cache_tag})\n"
                f"  LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '<unset>')}\n"
                "If the .so is missing: rebuild with "
                "`cmake -DTND_BUILD_TESTS=ON .. && make _paged_core` and put "
                "the build dir on PYTHONPATH (see docs/user/build-from-source.md).\n"
                "If the .so is present: the underlying loader error is in the "
                "chained traceback below — common causes are an ABI mismatch "
                "(extension built for a different Python), libtnd_paged_core.so "
                "missing from LD_LIBRARY_PATH, or unavailable CUDA libs."
            ) from _IMPORT_ERROR

        if config is None:
            config = EngineConfig()

        self._config = config
        # ``num_gpu_blocks`` is None/0 in the AUTO default. The C++ EngineCore
        # needs a concrete positive int. The model-runner-driven paths (LLM,
        # serve.py) resolve AUTO via a GPU mem-probe and write the concrete
        # count back into CacheConfig before constructing this engine, so they
        # never hit None here. Direct EngineCore users (engine-only benchmarks,
        # CPU tests that build an EngineConfig() by hand and never load a model)
        # have no model to probe — fall back to the static default so they keep
        # working without a GPU.
        from tnd.config import _AUTO_BLOCKS_FALLBACK

        num_blocks = config.cache.num_gpu_blocks
        if not num_blocks or int(num_blocks) <= 0:
            num_blocks = _AUTO_BLOCKS_FALLBACK
        self._core = _EngineCore(
            num_blocks=num_blocks,
            block_size=config.cache.block_size,
            max_num_seqs=config.scheduler.max_num_seqs,
            max_num_tokens=config.scheduler.max_num_batched_tokens,
            max_blocks_per_seq=config.max_blocks_per_seq,
            enable_caching=config.cache.enable_prefix_caching,
            sliding_window=config.cache.sliding_window,
            vocab_size=getattr(config, "vocab_size", 0),
        )

        # Wire priority scheduling if configured
        if config.scheduler.scheduling_policy == "priority":
            self._core.set_priority_fn(lambda view: view["arrival_time"])

        # Wire chunked prefill if configured
        if config.scheduler.max_prefill_tokens > 0:
            self._core.set_max_prefill_tokens(config.scheduler.max_prefill_tokens)
        # Prefill-admission cap (see SchedulerConfig.max_prefill_seqs)
        if getattr(config.scheduler, "max_prefill_seqs", 0) > 0:
            self._core.set_max_prefill_seqs(config.scheduler.max_prefill_seqs)

        # Wire eviction policy
        if config.scheduler.eviction_policy != "lru":
            if config.scheduler.eviction_policy == "lrfu":
                self._core.set_eviction_half_life(float(config.scheduler.eviction_half_life))
                self._core.set_eviction_depth(bool(config.scheduler.eviction_depth))
            self._core.set_eviction_policy(config.scheduler.eviction_policy)

        # KV admission. None fields take
        # the auto value (tnd.config.resolve_kv_admission): LPM + fit cap +
        # linger 1 with prefix caching on and one engine; off otherwise.
        from tnd.config import resolve_kv_admission
        sch = config.scheduler
        lpm, fit, linger = resolve_kv_admission(sch, config.cache.enable_prefix_caching)
        self.kv_admission = (lpm, fit, linger)
        if lpm:
            self._core.enable_lpm_scheduling(True)
        if fit:
            self._core.set_fit_cap(True)
            if linger > 0 and config.cache.enable_prefix_caching:
                self._core.set_fit_cap_linger_steps(int(linger))
        if lpm:
            if getattr(sch, "lpm_age_steps", 0) > 0:
                self._core.set_lpm_age_steps(int(sch.lpm_age_steps))
            if getattr(sch, "lpm_hold", False):
                self._core.set_lpm_hold(True)
        # Stay set: on by default with LPM + fit cap + caching; an explicit
        # kv_stay_set=True engages whenever fit cap + caching are on.
        stay = getattr(sch, "kv_stay_set", None)
        if stay is None:
            stay = bool(lpm and fit and config.cache.enable_prefix_caching)
        if stay and fit and config.cache.enable_prefix_caching:
            self._core.set_kv_stay_rounds(float(getattr(sch, "kv_stay_rounds", 0.0) or 0.0))
            self._core.set_kv_stay_set(True)

        # Pre-allocated output buffers for step()
        max_seqs = config.scheduler.max_num_seqs
        self._out_req_ids = np.zeros(max_seqs, dtype=np.uint64)
        self._out_tokens = np.zeros(max_seqs, dtype=np.int32)
        self._out_finished = np.zeros(max_seqs, dtype=bool)
        self._has_output = False

        try:
            free_blocks = int(self._core.num_free_blocks())
        except Exception:  # noqa: BLE001 — logging must never fault the engine
            free_blocks = None
        session_log.log_engine_init(config, free_blocks=free_blocks)

    def add_request(self, request_id: int, token_ids: list[int],
                    max_new_tokens: int = 128,
                    grammar: _GrammarState | None = None,
                    *,
                    task: str | None = None,
                    num_spec_tokens: int = 0) -> None:
        """Add a new request to the engine.

        ``task`` is keyword-only and defaults to ``"generate"``. Branch
        `autoresearch/embeddings-frame-a/02-continue` still ships the
        C++-side ``TaskType`` enum from commit f0e29e2, so we forward
        ``task`` through to the C++ binding (5-arg signature). On develop
        proper the C++ surface no longer takes ``task`` — this layer's
        merge ate develop's Python wrapper changes (kwarg-only `task`,
        session_log call, grammar=positional) but kept our branch's C++,
        so the wrapper must keep passing ``task``.

        ``"embed"`` is accepted on the C++ side; the Python embedding path
        lives in ``tnd.Embedder`` (the 2026-05-20 split removed it from
        ``tnd.LLM``). When using this engine through ``Embedder``, callers
        pass ``task="embed"`` here; through ``LLM`` the default
        ``task="generate"`` applies.
        """
        effective_task = task if task is not None else "generate"
        token_array = np.array(token_ids, dtype=np.int32)
        session_log.log_request(
            request_id=request_id,
            num_prompt_tokens=int(token_array.size),
            max_new_tokens=max_new_tokens,
            grammar=grammar is not None,
        )
        self._core.add_request(
            request_id, token_array, max_new_tokens, effective_task, grammar,
            num_spec_tokens,
        )

    def load_tokenizer(self, path: str) -> None:
        """Load tokenizer.json from a path."""
        self._core.load_tokenizer(path)

    def add_request_string(self, request_id: int, prompt: str,
                           max_new_tokens: int = 128,
                           task: str = "generate") -> None:
        """Add a new request from string prompt.

        Requires ``load_tokenizer`` to be called first. ``task`` matches
        the C++ binding's 4th positional argument on this branch.
        """
        self._core.add_request_string(request_id, prompt, max_new_tokens, task)

    def step(self, model_output: dict | None = None) -> dict:
        """Run one scheduling + assembly iteration.

        Args:
            model_output: Dict with 'req_ids', 'tokens', 'finished' arrays
                         from the previous model forward pass. None for first step.

                         Speculative-decode (#7) ragged path: when the dict also
                         carries 'accepted_counts' (per-request count of NEW real
                         tokens, = accepted+1) and 'new_token_offsets' (CSR offset
                         array of length num_reqs+1 into the flat 'tokens' array),
                         the engine appends a VARIABLE number of tokens per request
                         and advances num_computed by accepted_counts[i] (not the
                         K+1 scheduled). Absent => legacy single-token-per-req path.

        Returns:
            Dict with assembled batch tensors (block_table, slot_mapping, etc.)
        """
        if model_output is not None:
            return self._core.step(
                model_output["req_ids"] if "req_ids" in model_output else np.array([], dtype=np.uint64),
                model_output["tokens"] if "tokens" in model_output else np.array([], dtype=np.int32),
                model_output["finished"] if "finished" in model_output else np.array([], dtype=bool),
                model_output.get("req_indices", None),
                model_output.get("accepted_counts", None),
                model_output.get("new_token_offsets", None),
            )
        else:
            return self._core.step_initial()

    def abort(self, request_id: int) -> None:
        """Abort a request."""
        self._core.abort_request(request_id)

    def drain_finished(self) -> list[int]:
        """Return and clear list of finished request IDs."""
        return list(self._core.drain_finished())

    @property
    def num_running(self) -> int:
        return self._core.num_running()

    @property
    def num_waiting(self) -> int:
        return self._core.num_waiting()

    def set_priority_fn(self, fn) -> None:
        """Set a custom priority function for scheduling.

        Args:
            fn: Callable that takes a request view dict and returns a float priority.
                Lower values = higher priority.
        """
        self._core.set_priority_fn(fn)

    @property
    def num_free_blocks(self) -> int:
        return self._core.num_free_blocks()

    def prefix_cache_stats(self) -> dict:
        """Prefix-cache hit counters since engine start.

        Returns ``{"queries": int, "hits": int}`` — block-hash lookups
        attempted and how many resolved to a cached block. Both stay 0 while
        prefix caching is off. hit rate = hits / queries when queries > 0.
        """
        return dict(self._core.prefix_cache_stats())

"""Prometheus metrics collector for TND (A7).

vLLM-matched metric names + bucket boundaries (so existing Grafana
dashboards bind) with a single-process / single-engine simplification — the
TND worker is one driver thread, so there is no DP/multiprocess label
machinery.

``prometheus_client`` is a SOFT dependency: if it is not installed every
method is a cheap no-op (``self.enabled is False``), so local darwin (no
prometheus) and minimal installs keep working. Each collector owns a fresh
``CollectorRegistry`` so constructing multiple LLMs in one process never
double-registers the global default registry.

Reference: vLLM ``vllm/v1/metrics/loggers.py`` (names + buckets) and SGLang
``observability/metrics_collector.py`` (the multi-observe ITL trick).
"""

from __future__ import annotations

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
    )
    _HAVE_PROM = True
except ImportError:  # local darwin / minimal install
    _HAVE_PROM = False

# vLLM-matched buckets (loggers.py). Fine low-end resolution because TND TTFT
# is frequently sub-100 ms.
_TTFT_BUCKETS = [0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5,
                 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0,
                 640.0, 2560.0]
_ITL_BUCKETS = [0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75,
                1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0]
_REQ_LAT_BUCKETS = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10, 15, 20, 30, 40,
                    50, 60, 120, 240, 480, 960, 1920, 7680]
_ITER_TOK_BUCKETS = [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                     16384]


class MetricsCollector:
    """Optional, injected Prometheus collector.

    Construct with the served model name. Wire ``engine_stats_fn`` to a
    callable returning ``(num_running, num_waiting, num_free_blocks,
    total_blocks)`` so the running/waiting/KV-util gauges are refreshed lazily
    at scrape time (no per-step C++ engine calls on the hot path).
    """

    def __init__(self, model_name: str, *, registry=None):
        self.enabled = _HAVE_PROM
        self._lv = {"model_name": model_name}
        # Refreshed at render() time; set by the LLM to read engine state.
        self.engine_stats_fn = None
        if not self.enabled:
            self._registry = None
            return

        self._registry = registry if registry is not None else CollectorRegistry()
        reg = self._registry
        L = ["model_name"]

        def H(name, doc, buckets):
            return Histogram(name, doc, labelnames=L, buckets=buckets, registry=reg)

        self.ttft = H("vllm:time_to_first_token_seconds",
                      "Histogram of time to first token in seconds.", _TTFT_BUCKETS)
        self.itl = H("vllm:inter_token_latency_seconds",
                     "Histogram of inter-token latency in seconds.", _ITL_BUCKETS)
        self.step_latency = H("tnd:engine_step_seconds",
                              "Histogram of engine step latency in seconds.", _ITL_BUCKETS)
        self.queue = H("vllm:request_queue_time_seconds",
                       "Histogram of time spent in WAITING phase for request.", _REQ_LAT_BUCKETS)
        self.e2e = H("vllm:e2e_request_latency_seconds",
                     "Histogram of e2e request latency in seconds.", _REQ_LAT_BUCKETS)
        self.iter_tokens = H("vllm:iteration_tokens_total",
                             "Histogram of number of tokens per engine_step.", _ITER_TOK_BUCKETS)

        self.g_running = Gauge("vllm:num_requests_running",
                               "Number of requests in model execution batches.", L, registry=reg)
        self.g_waiting = Gauge("vllm:num_requests_waiting",
                               "Number of requests waiting to be processed.", L, registry=reg)
        self.g_kv = Gauge("vllm:kv_cache_usage_perc",
                          "KV-cache usage. 1 means 100 percent usage.", L, registry=reg)

        self.c_prompt = Counter("vllm:prompt_tokens",
                                "Number of prefill tokens processed.", L, registry=reg)
        self.c_gen = Counter("vllm:generation_tokens",
                             "Number of generation tokens processed.", L, registry=reg)
        self.c_success = Counter("vllm:request_success",
                                 "Count of successfully processed requests.",
                                 L + ["finished_reason"], registry=reg)

    # ---- hot-path observe calls (gated by the worker on self._metrics) ----
    def observe_ttft(self, ttft_s: float) -> None:
        if self.enabled:
            self.ttft.labels(**self._lv).observe(ttft_s)

    def observe_step(self, step_latency_s: float, n_tokens: int = 0) -> None:
        """One engine step: latency + iteration-token count + ITL.

        Each active request advances exactly one token per step, so the step
        period IS the inter-token latency for each of the ``n_tokens`` requests
        advanced this step. Uses SGLang's multi-observe trick to bump the ITL
        histogram by ``n_tokens`` with a single bucket walk.
        """
        if not self.enabled:
            return
        self.step_latency.labels(**self._lv).observe(step_latency_s)
        if n_tokens > 0:
            self.iter_tokens.labels(**self._lv).observe(n_tokens)
            self.c_gen.labels(**self._lv).inc(n_tokens)
            self._multi_observe_itl(step_latency_s, n_tokens)

    def _multi_observe_itl(self, interval_s: float, n_tokens: int) -> None:
        # SGLang fast path: one _sum.inc + one bucket bump by n_tokens, instead
        # of n_tokens individual .observe() calls. Relies on prometheus_client
        # private attrs (_sum/_buckets/_upper_bounds); fall back to a loop.
        try:
            h = self.itl.labels(**self._lv)
            h._sum.inc(interval_s * n_tokens)
            for i, bound in enumerate(h._upper_bounds):
                if interval_s <= bound:
                    h._buckets[i].inc(n_tokens)
                    break
        except Exception:  # noqa: BLE001 — private API drift; degrade gracefully
            h = self.itl.labels(**self._lv)
            for _ in range(n_tokens):
                h.observe(interval_s)

    def observe_request(self, *, queue_s: float, total_s: float,
                        prompt_tokens: int, output_tokens: int,
                        reason: str = "stop") -> None:
        if not self.enabled:
            return
        self.queue.labels(**self._lv).observe(max(queue_s, 0.0))
        self.e2e.labels(**self._lv).observe(total_s)
        self.c_prompt.labels(**self._lv).inc(prompt_tokens)
        self.c_success.labels(model_name=self._lv["model_name"],
                              finished_reason=reason).inc()

    # ---- scrape-time gauge refresh ----------------------------------------
    def _refresh_gauges(self) -> None:
        if not self.enabled or self.engine_stats_fn is None:
            return
        try:
            running, waiting, free_blocks, total_blocks = self.engine_stats_fn()
            self.g_running.labels(**self._lv).set(running)
            self.g_waiting.labels(**self._lv).set(waiting)
            if total_blocks:
                self.g_kv.labels(**self._lv).set(1.0 - free_blocks / total_blocks)
        except Exception:  # noqa: BLE001 — never let a scrape break the engine
            pass

    def render(self):
        """Return ``(body_bytes, content_type)`` for a ``/metrics`` route."""
        if not self.enabled:
            return b"", "text/plain"
        self._refresh_gauges()
        return generate_latest(self._registry), CONTENT_TYPE_LATEST

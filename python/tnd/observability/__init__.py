"""Observability scaffold for TND (A7).

Prometheus metrics with vLLM-matched names + buckets, exposed via a
``MetricsCollector`` that is a soft dependency on ``prometheus_client`` — if
the package is absent every method is a no-op, so local/minimal installs and
the GC-frozen hot path keep working.
"""

from tnd.observability.metrics_collector import MetricsCollector

__all__ = ["MetricsCollector"]

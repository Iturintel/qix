"""TensorNativeDriver — C++-first paged attention inference engine."""

# Before anything can compile a Triton kernel: pick a ptxas that can target this
# GPU and write it into the variable Triton reads (tnd/triton_toolchain.py).
# Every entry point imports this package first -- LLM(), `python -m tnd.serve`,
# tnd-serve's Python ranks and the GPU tests -- so this is the one place that
# covers them all. No GPU or no Triton: it returns at once. It never raises and
# never creates a CUDA context (it reads the GPU through NVML).
from tnd import triton_toolchain as _triton_toolchain

_triton_toolchain.apply()

from tnd.config import CacheConfig, EngineConfig, ModelConfig, SchedulerConfig
from tnd.engine import PagedAttentionEngine

__all__ = [
    "PagedAttentionEngine",
    "EngineConfig",
    "CacheConfig",
    "SchedulerConfig",
    "ModelConfig",
    "SamplingParams",
    "LLM",
    "Embedder",
]


# Lazy imports for GPU-dependent modules (torch, transformers).
def __getattr__(name: str):
    if name == "SamplingParams":
        from tnd.sampler import SamplingParams
        return SamplingParams
    if name == "LLM":
        from tnd.llm import LLM
        return LLM
    if name == "Embedder":
        from tnd.embedder import Embedder
        return Embedder
    raise AttributeError(f"module 'tnd' has no attribute {name!r}")

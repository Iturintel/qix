"""Embedding head + registry for ``task='embed'`` requests."""

from tnd.embedding.pooler import Pooler, PoolingStrategy
from tnd.embedding.registry import POOLING_REGISTRY, resolve_pooling_config

__all__ = [
    "Pooler",
    "PoolingStrategy",
    "POOLING_REGISTRY",
    "resolve_pooling_config",
]

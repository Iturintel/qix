"""Gated DeltaNet forward kernels, vendored from flash-linear-attention (MIT).

Upstream: https://github.com/fla-org/flash-linear-attention at commit
fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5 (the repository has no releases, so the commit is the
version). Forward paths only; see `README.md` in this directory for what was kept, dropped and
changed.

Importing this package needs neither `fla` nor Triton: each name loads its module on first use,
so a Triton-less host can import `tnd.kernels.gdn` and fall back to the torch path.

Public names:

- `chunk_gated_delta_rule`: prefill. Chunked (64 tokens) delta rule over ``[B, T, H, K]`` inputs,
  with ``cu_seqlens`` for packed variable-length batches.
- `fused_recurrent_gated_delta_rule`: decode. One program per (sequence, value head, V block)
  walks the tokens one by one.
- `l2norm_fwd`: ``x / sqrt(sum(x^2) + eps)`` over the last dim.
- `rmsnorm_gated`: gated RMSNorm, ``rmsnorm(x) * w * silu(z)`` by default.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    'chunk_gated_delta_rule': 'tnd.kernels.gdn.chunk',
    'chunk_gdn': 'tnd.kernels.gdn.chunk',
    'fused_recurrent_gated_delta_rule': 'tnd.kernels.gdn.fused_recurrent',
    'fused_recurrent_gdn': 'tnd.kernels.gdn.fused_recurrent',
    'l2norm_fwd': 'tnd.kernels.gdn.l2norm',
    'rmsnorm_gated': 'tnd.kernels.gdn.layernorm_gated',
    'layer_norm_fwd': 'tnd.kernels.gdn.layernorm_gated',
}

UPSTREAM_REPO = 'https://github.com/fla-org/flash-linear-attention'
UPSTREAM_COMMIT = 'fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5'

__all__ = sorted(_EXPORTS) + ['UPSTREAM_COMMIT', 'UPSTREAM_REPO']


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'tnd.kernels.gdn' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value

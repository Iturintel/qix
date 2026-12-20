"""The window ring's prefix-hit refill (`tnd.kv_spec.WindowRingLayout.refill_blocks`).

After a prefix hit, gpt-oss's window layers start with an empty ring, so the engine
re-runs the last ``refill_blocks`` blocks of the hit. These tests pin the count and
prove, on a toy model with the same layer pattern, that it is the fewest tokens that
leave every window layer's ring exact: ``N * (W - 1)`` (N = window layers, W = window).
"""
from __future__ import annotations

import torch

from tnd.kv_spec import WindowRingLayout


def _layout(num_layers: int, window: int) -> WindowRingLayout:
    # gpt-oss's own pattern: window layers on the even indices, full layers on the odd.
    win = tuple(i for i in range(num_layers) if i % 2 == 0)
    full = tuple(i for i in range(num_layers) if i % 2 == 1)
    return WindowRingLayout(window=window, window_layers=win, full_layers=full)


def test_refill_blocks_gpt_oss_120b():
    """gpt-oss-120b: 36 layers, 18 window layers, W = 128, B = 16 -> 143 blocks, 2,288
    tokens. The block count is ceil(N * (W - 1) / B), the formula
    `BlockManager::enable_window_ring` uses (block_manager.cpp)."""
    ring = _layout(36, 128)
    assert len(ring.window_layers) == 18
    assert ring.refill_blocks(16) == 143
    assert ring.refill_blocks(16) * 16 == 2288
    for n_layers, w, b in ((36, 128, 16), (24, 128, 16), (6, 4, 2), (6, 4, 3), (4, 128, 64)):
        r = _layout(n_layers, w)
        n = len(r.window_layers)
        assert r.refill_blocks(b) == -(-(n * (w - 1)) // b)


def _attend(q, k, v, lo, hi):
    s = (q @ k[lo:hi + 1].T) / k.shape[1] ** 0.5
    return torch.softmax(s, dim=-1) @ v[lo:hi + 1]


def _run(ring, weights, x0, start, ref_kv, garbage):
    """One pass over tokens ``start..P-1`` of a toy model with ``ring``'s layer pattern.

    ``ref_kv`` None: the reference pass (start must be 0), every layer exact. Otherwise
    a restart after a prefix hit, as the engine runs it: a full layer reads the cached
    (exact) K/V of every position and writes nothing; a window layer reads ``garbage``
    (an earlier owner's ring) for positions before ``start``. Returns per-layer (K, V)
    over all P positions."""
    P = x0.shape[0]
    W = ring.window
    x = x0[start:].clone()
    out = []
    for li, (wq, wk, wv) in enumerate(weights):
        q, k_new, v_new = x @ wq, x @ wk, x @ wv
        if li in ring.full_layers and ref_kv is not None:
            k, v = ref_kv[li]
        else:
            k = garbage[li][0].clone() if ref_kv is not None else torch.zeros(P, k_new.shape[1], dtype=x.dtype)
            v = garbage[li][1].clone() if ref_kv is not None else torch.zeros(P, v_new.shape[1], dtype=x.dtype)
            k[start:], v[start:] = k_new, v_new
        rows = []
        for i, t in enumerate(range(start, P)):
            lo = max(0, t - W + 1) if li in ring.window_layers else 0
            rows.append(_attend(q[i:i + 1], k, v, lo, t))
        x = x + torch.cat(rows)
        out.append((k, v))
    return out


def test_refill_span_is_exact_and_minimal():
    """Restarting ``refill_blocks * B`` tokens before the hit end leaves every window
    layer's K/V exact over the W - 1 positions the next step reads. Restarting one
    token fewer than N * (W - 1) back leaves the last window layer wrong: the count is
    the minimum for an exact output, not a safety margin."""
    torch.manual_seed(0)
    ring = _layout(6, 4)                     # N = 3 window layers, W = 4
    B, P, D = 2, 24, 8
    n, W = len(ring.window_layers), ring.window
    weights = [tuple(torch.randn(D, D, dtype=torch.float64) for _ in range(3))
               for _ in range(ring.num_layers)]
    x0 = torch.randn(P, D, dtype=torch.float64)
    ref = _run(ring, weights, x0, 0, None, None)
    garbage = [(torch.randn(P, D, dtype=torch.float64) * 5, torch.randn(P, D, dtype=torch.float64) * 5)
               for _ in range(ring.num_layers)]
    keep = slice(P - (W - 1), P)             # the ring positions the next step reads

    def ring_exact(start: int) -> bool:
        got = _run(ring, weights, x0, start, ref, garbage)
        return all(torch.allclose(got[li][j][keep], ref[li][j][keep], rtol=0, atol=1e-12)
                   for li in ring.window_layers for j in (0, 1))

    refill_tokens = ring.refill_blocks(B) * B
    assert refill_tokens >= n * (W - 1)
    assert ring_exact(P - refill_tokens)
    assert ring_exact(P - n * (W - 1))
    assert not ring_exact(P - n * (W - 1) + 1)

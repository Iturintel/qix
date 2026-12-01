#!/usr/bin/env python3
"""`tnd.dsa_index.low_index_key` / `topk_low_index` built in place
(the forward out-of-memory fix).

The in-place key must give the same int64 keys, the same top-k ids and the same
values (sign of zero included) as the torch chain it replaced, on scores with
ties, ``-0.0``, ``+-inf`` and NaN (a NaN's key may differ in its payload bits;
it still sorts above +inf). On a GPU its peak above the input must be at
most 3.1x the fp32 scores; the chain's was 7.25x (928 MiB against 384 MiB at
1,024 x 32,768 on an RTX 5080).
"""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
torch = pytest.importorskip("torch")
from tnd.dsa_index import low_index_key, topk_low_index  # noqa: E402


def chain_key(s):
    """The key as it was built before 2026-11-17 (``s`` with -0.0 folded)."""
    bits = s.view(torch.int32).to(torch.int64)
    bits = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    idx = torch.arange(s.shape[-1], device=s.device, dtype=torch.int64)
    return bits * (1 << 32) + ((1 << 32) - 1 - idx)


def chain_topk(score, k):
    s = score.float() + 0.0
    _, i = chain_key(s).topk(k, dim=-1)
    return s.gather(-1, i), i


def scores(rows, kc, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    s = torch.randn(rows, kc, device=device, generator=g)
    sign = torch.where(torch.rand(rows, kc, device=device, generator=g) < 0.5, -1.0, 1.0)
    s = torch.relu(s) * sign                       # many +0.0 and -0.0: ties
    s[:, 5::97] = float("-inf")
    s[:, 9::131] = float("inf")
    s[:, 11::173] = float("nan")
    s[:, 13::7] = 0.25                              # equal non-zero scores
    return s


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_keys_ids_and_values_equal_the_chain(device):
    s = scores(64, 3000, device)
    assert torch.equal(low_index_key(s + 0.0), chain_key(s + 0.0))
    # ``s + 0.0`` may rewrite a NaN's payload on CUDA; the in-place fold keeps
    # the input's NaN bits. Every NaN still keys above +inf in both, so the
    # top-k ids below are equal; the keys are compared off the NaNs.
    ok = ~torch.isnan(s)
    assert torch.equal(low_index_key(s, fold_neg_zero=True)[ok], chain_key(s + 0.0)[ok])
    v0, i0 = chain_topk(s, 512)
    v1, i1 = topk_low_index(s, 512)
    assert torch.equal(i0, i1)
    assert torch.equal(torch.isnan(v0), torch.isnan(v1))
    ok = ~torch.isnan(v0)
    assert torch.equal(v0[ok], v1[ok])
    assert torch.equal(torch.signbit(v0[ok]), torch.signbit(v1[ok]))


@pytest.mark.parametrize("device", DEVICES)
def test_the_input_is_not_changed(device):
    s = scores(8, 500, device)
    before = s.clone()
    topk_low_index(s, 16)
    low_index_key(s, fold_neg_zero=True)
    assert torch.equal(torch.isnan(s), torch.isnan(before))
    ok = ~torch.isnan(s)
    assert torch.equal(s[ok], before[ok]) and torch.equal(torch.signbit(s[ok]), torch.signbit(before[ok]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_peak_is_at_most_three_times_the_scores():
    s = scores(512, 32768, "cuda")                 # 64 MiB of fp32 scores
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = topk_low_index(s, 512)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    ratio = peak / (s.numel() * 4)
    assert ratio <= 3.1, f"peak {peak / 2**20:.0f} MiB = {ratio:.2f}x the scores"

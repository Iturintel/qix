"""The prompt top-k's CUDA route (CPU): which calls `topk_entries` hands to
``tnd_paged::v4_prompt_topk`` (csrc/models/v4_prompt_topk.cu), what it passes, and
the bf16 key property the Triton route's bit-16 stop rests on.

The op is SGLang's streaming top-k adapted to TND's order key and tie rule. On 1x
B200 at one deep prompt tile (1,820 rows x 36,864 entries, k = 512) it takes ~0.1 ms
against 0.55 ms (fp32) / 0.80 ms (bf16) for the two-pass Triton route
(benchmarks/bench_v4_prompt_wide_topk.py). Here a stub stands in for the op: it
checks the arguments the wrapper builds and answers with `_topk_entries_chain`.
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd.kernels import v4_index_score as vs  # noqa: E402


class _StubOp:
    """`v4_prompt_topk(score, n_vis, offset, flat, sel, ent)` on the CPU: checks the
    wrapper's contract and writes the chain's answer."""

    def __init__(self):
        self.calls = []

    def __call__(self, score, n_vis, offset, flat, sel, ent):
        B, Kc = score.shape
        assert n_vis.dtype == torch.int32 and n_vis.is_contiguous() and n_vis.shape == (B,)
        assert sel.dtype == torch.int64 and sel.is_contiguous() and sel.shape[0] == B
        assert (ent is None) == (flat is None)
        assert score.stride(-1) == 1
        self.calls.append((score.dtype, tuple(score.shape), n_vis.clone()))
        vis = torch.arange(Kc)[None, :] < n_vis.long()[:, None]
        a, b = vs._topk_entries_chain(score.float(), sel.shape[1], vis, offset, flat)
        sel.copy_(a)
        if ent is not None:
            ent.copy_(b)


@pytest.fixture
def stub(monkeypatch):
    op = _StubOp()
    monkeypatch.setattr(vs, "prompt_topk_op", lambda: op)
    monkeypatch.delenv("TND_V4_PROMPT_TOPK", raising=False)
    return op


def test_the_op_takes_eligible_calls_and_gets_int32_counts(stub):
    """The case the change makes true: a wide fp32 or bf16 row with no ``valid`` mask
    goes to the op; ``n_vis`` arrives int32 and contiguous whatever it came as, a
    missing one as every row's full width; the answer is the chain's."""
    g = torch.Generator().manual_seed(0)
    s = torch.randint(-5, 6, (6, 4100), generator=g).float() * 0.5     # many ties
    nv64 = torch.tensor([0, 9, 1, 9, 511, 9, 512, 9, 4000, 9, 4100, 9])[::2]  # int64, strided
    flat = torch.randperm(5000, generator=g)[:4100]
    for score in (s, s.to(torch.bfloat16)):
        assert vs.prompt_topk_takes(score, 512, None, flat, False)
        sel, ent = vs._topk_entries_cuda(score, 512, 3, flat, nv64)
        vis = torch.arange(4100)[None, :] < nv64[:, None]
        want, went = vs._topk_entries_chain(score.float(), 512, vis, 3, flat)
        assert torch.equal(sel, want) and torch.equal(ent, went)
    sel, _ = vs._topk_entries_cuda(s, 512, 0, None, None)
    assert torch.equal(stub.calls[-1][2], torch.full((6,), 4100, dtype=torch.int32))
    assert torch.equal(sel, vs._topk_entries_chain(s, 512)[0])


def test_calls_the_op_does_not_take(stub, monkeypatch):
    """Boundaries: an arbitrary ``valid`` mask, the first pass of the two-pass route
    (``keep_pos_inf``), rows below `PROMPT_TOPK_MIN_KC`, k past 2,048, fp16 scores,
    float arena rows, the switch at ``triton``, and a build without the op."""
    s = torch.zeros(4, vs.PROMPT_TOPK_MIN_KC)
    v = torch.ones(4, vs.PROMPT_TOPK_MIN_KC, dtype=torch.bool)
    assert vs.prompt_topk_takes(s, 512, None, None, False)
    assert not vs.prompt_topk_takes(s, 512, v, None, False)
    assert not vs.prompt_topk_takes(s, 512, None, None, True)
    assert not vs.prompt_topk_takes(s[:, :-1], 512, None, None, False)
    assert not vs.prompt_topk_takes(torch.zeros(4, 4096), 2049, None, None, False)
    assert not vs.prompt_topk_takes(s.half(), 512, None, None, False)
    assert not vs.prompt_topk_takes(s, 512, None, torch.zeros(vs.PROMPT_TOPK_MIN_KC), False)
    assert not vs.prompt_topk_takes(s[:0], 512, None, None, False)
    monkeypatch.setenv("TND_V4_PROMPT_TOPK", "triton")
    assert not vs.prompt_topk_takes(s, 512, None, None, False)
    monkeypatch.setenv("TND_V4_PROMPT_TOPK", "cuda")
    monkeypatch.setattr(vs, "prompt_topk_op", lambda: None)
    assert not vs.prompt_topk_takes(s, 512, None, None, False)


def test_every_bf16_key_has_its_signs_low_16_bits():
    """The Triton route's bit-16 stop (`_topk_slots`, ``LOW`` = 16): over all 65,536 bf16
    bit patterns, the order key's low 16 bits are all 0 for a score >= +0 (-0.0 folded
    onto +0.0) and all 1 below, so the k-th key is its high 16 bits plus its sign's low
    bits. A key fold that broke this would make the bf16 search pick the wrong ids."""
    from tnd.dsa_index import low_index_key
    bits = torch.arange(1 << 16, dtype=torch.int32) << 16          # every bf16 as fp32 bits
    x = bits.view(torch.float32)
    hi = (low_index_key(x[None, :].clone(), fold_neg_zero=True)[0] >> 32).to(torch.int64)
    key = (hi ^ (1 << 31)) & 0xFFFFFFFF                            # the unsigned order key
    nan = torch.isnan(x)
    neg = (key >> 31) == 0
    low = key & 0xFFFF
    assert bool(((low == 0xFFFF) == neg)[~nan].all())
    assert bool(((low == 0) == ~neg)[~nan].all())
    rebuilt = ((key >> 16) << 16) | torch.where(neg, 0xFFFF, 0)
    assert torch.equal(rebuilt[~nan], key[~nan])

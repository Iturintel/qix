"""The prompt score's DeepGEMM route (default on), and the top-k's visible-count mask (CPU).

`tnd.kernels.v4_index_dg_prompt` (unset or ``TND_V4_PROMPT_SCORE=dg``; ``=tnd`` turns it
off) scores the V4 indexer's prompt rows with DeepGEMM's MXFP4 MQA logits: about 3x TND's kernel on 1x B200 at a
deep tile (1,820 x 36,864: 289.7 against 906.7 us). DeepGEMM leaves the columns past a
row's visible count unwritten, so the top-k masks them (``topk_entries(n_vis=)``,
the kernel's ``HAS_NV``; `_with_n_vis` on the torch routes).
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd.kernels import v4_index_dg_prompt as dgp  # noqa: E402
from tnd.kernels import v4_index_score as vs  # noqa: E402


def _narrow(s, k, v, off, keep_pos_inf):
    return vs._topk_entries_chain(s, k, v, off, keep_pos_inf=keep_pos_inf)


def test_the_wide_route_masks_each_row_past_its_visible_count():
    """The case the change makes true: with ``n_vis`` the wide route picks only
    entries a row can see, as the chain does with the equal mask; garbage in the
    unwritten columns (here +inf) never wins."""
    g = torch.Generator().manual_seed(7)
    s = torch.randint(-4, 5, (6, 300), generator=g).float() * 0.5
    nv = torch.tensor([0, 1, 16, 63, 200, 300])
    garbage = torch.arange(300)[None, :] >= nv[:, None]
    s = s.masked_fill(garbage, float("inf"))
    want, _ = vs._topk_entries_chain(s, 16, vs._with_n_vis(None, nv, s), 3)
    got, _ = vs.topk_entries_wide(s, 16, offset=3, part=64, narrow=_narrow, n_vis=nv)
    assert torch.equal(got, want)
    assert not ((got >= 0) & (got - 3 >= nv[:, None])).any()


def test_with_n_vis_combines_with_a_mask_and_passes_none_through():
    """Boundary: no count keeps the mask as it is; a count and a mask both apply."""
    s = torch.zeros(2, 5)
    v = torch.tensor([[True, False, True, True, True], [True] * 5])
    assert vs._with_n_vis(v, None, s) is v
    got = vs._with_n_vis(v, torch.tensor([3, 0]), s)
    assert got.tolist() == [[True, False, True, False, False], [False] * 5]


def test_the_route_is_wanted_by_default_and_tnd_turns_it_off(monkeypatch):
    """The case the change makes true (2026-11-22): unset, the DeepGEMM score is
    wanted; ``dg`` (any case, or empty) means the same; ``tnd`` keeps TND's kernel."""
    monkeypatch.delenv("TND_V4_PROMPT_SCORE", raising=False)
    assert dgp.prompt_dg_on()
    for v in ("dg", "DG", ""):
        monkeypatch.setenv("TND_V4_PROMPT_SCORE", v)
        assert dgp.prompt_dg_on(), v
    monkeypatch.setenv("TND_V4_PROMPT_SCORE", "tnd")
    assert not dgp.prompt_dg_on()


def test_the_route_is_not_taken_off_cuda_or_off_shape(monkeypatch):
    """Boundary, the check a CPU can make: wanted by default, a CPU tensor still takes
    TND's route, and an unsupported head shape names its reason."""
    q, k = torch.zeros(2, 64, 128), torch.zeros(10, 128)
    monkeypatch.delenv("TND_V4_PROMPT_SCORE", raising=False)
    assert not dgp.wanted(q, k)                              # CPU tensors
    monkeypatch.setenv("TND_V4_PROMPT_SCORE", "tnd")
    assert not dgp.wanted(q, k)
    assert "64 x 128" in dgp._route_reason(0, 32, 128)


def test_bf16_tiles_hold_twice_the_rows():
    """The DeepGEMM route's score is bf16, so a 256 MB tile holds twice the rows of TND's
    fp32 tile: at 131k context (36,864 entries) 1,820 -> 3,640, so 9 -> 5 tiles of a
    16,384-row chunk. Boundaries: never more than the call's rows, never fewer than 1."""
    from tnd.dsa_index import score_tile_rows
    assert score_tile_rows(16384, 36864, 4) == 1820
    assert score_tile_rows(16384, 36864, 2) == 3640
    assert score_tile_rows(100, 36864, 2) == 100
    assert score_tile_rows(16384, 1 << 30, 2) == 1
    assert score_tile_rows(0, 36864, 2) == 1


def test_score_passes_int32_counts_and_deepgemms_schedule(monkeypatch):
    """`score` hands DeepGEMM int32 contiguous row ends (an int64 or strided ``n_vis`` is
    converted, a missing one is the full width) and the schedule it computed for those
    rows: the logits call gets ``schedule_meta``."""
    import sys
    import types
    calls = {}

    def meta(ks, ke, kv_tokens, heads):
        calls["meta"] = (ks.clone(), ke.clone(), kv_tokens, heads)
        return torch.full((3,), 7, dtype=torch.int32)

    def logits(q, kv, w, ks, ke, max_k, schedule_meta=None):
        assert ke.dtype == torch.int32 and ke.is_contiguous()
        calls["logits"] = (ke.clone(), max_k, schedule_meta)
        return torch.zeros(ke.shape[0], max_k, dtype=torch.bfloat16)

    monkeypatch.setitem(sys.modules, "deep_gemm", types.SimpleNamespace(
        get_mqa_logits_metadata=meta, fp8_fp4_mqa_logits=logits))
    n, H, Kc = 6, 64, 300
    prep = types.SimpleNamespace(
        q=(torch.zeros(n, H, 64, dtype=torch.int8), torch.zeros(n, H, dtype=torch.int32)),
        kv=(torch.zeros(Kc, 64, dtype=torch.int8), torch.zeros(Kc, dtype=torch.int32)),
        w=torch.zeros(n, H, dtype=torch.bfloat16), Kc=Kc,
        zeros=torch.zeros(n, dtype=torch.int32), full=torch.full((n,), Kc, dtype=torch.int32))
    nv = torch.tensor([5, 0, 9, 0, 300, 0, 17, 0])[::2]                 # int64, strided
    out = dgp.score(prep, slice(1, 4), nv[1:4])
    assert out.shape == (3, Kc)
    assert torch.equal(calls["meta"][1], torch.tensor([9, 300, 17], dtype=torch.int32))
    assert calls["meta"][2:] == (Kc, H)
    assert torch.equal(calls["logits"][2], torch.full((3,), 7, dtype=torch.int32))
    dgp.score(prep, slice(0, 2), None)
    assert torch.equal(calls["logits"][0], torch.full((2,), Kc, dtype=torch.int32))

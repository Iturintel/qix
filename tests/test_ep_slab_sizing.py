"""EP dispatcher slab sizing — the arithmetic that decides whether a rank fits.

The ``EpDispatcher`` ctor cudaMallocs its packet slabs from
``C = max_tokens*top_k`` (``csrc/distributed/ep_dispatcher.cpp:99-135``). Those
slabs are the largest non-weight allocation an EP rank makes and they are
INVISIBLE to ``torch.cuda.memory_allocated`` because they are raw ``cudaMalloc``.

Two things are tested here, both CPU-only:

* :func:`ep_dispatcher_slab_bytes` reproduces the C++ ctor term for term. If
  someone adds a slab there and not here, the KV reservation silently
  under-reserves — so the V4-Flash H100 figure is pinned as a literal.
* :func:`resolve_ep_max_tokens` never grows the bound and never tightens on
  an unproven one. Under-sizing ``C`` makes the C++ ``TORCH_CHECK(M <=
  capacity_)`` abort a live step, so "tighten only when provable" is a
  correctness property, not a preference.

Context: run 1790058506 (2026-09-22, 8xH100-80) sized the dispatcher at
max_tokens=8192 and the rank ended at 79.16 GiB of 79.18 with 6 MiB free.
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

from tnd._ep_runner import (  # noqa: E402
    ep_dispatcher_slab_bytes,
    ep_reserve_bytes,
    resolve_ep_max_tokens,
)

_GIB = 1024 ** 3

# The geometry of the failing run, read off its log:
#   EpDispatcher INIT rank 0/8: E=256 E_loc=32 top_k=6 hidden=4096
#   max_tokens=8192 capacity C=49152 (N*C rows/slab)
V4_WORLD, V4_TOPK, V4_HIDDEN, V4_MAXTOK = 8, 6, 4096, 8192


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Every sizing input comes from env; none may leak between tests."""
    for k in ("TND_EP_MAX_TOKENS", "TND_MAX_PREFILL_TOKENS",
              "TND_SPEC_TOKENS", "TND_EP_WORLD_SIZE", "TND_EP_RANK"):
        monkeypatch.delenv(k, raising=False)


# ---- slab arithmetic ------------------------------------------------------

def test_slab_bytes_matches_the_cpp_ctor_term_for_term():
    """4 bf16 x-slabs + 7 int32/fp32 rows arrays + inv, at rows = N*C."""
    c = V4_MAXTOK * V4_TOPK
    rows = V4_WORLD * c
    expected = (4 * rows * V4_HIDDEN * 2) + (7 * rows * 4) + (c * 4)
    assert ep_dispatcher_slab_bytes(
        V4_WORLD, V4_TOPK, V4_HIDDEN, V4_MAXTOK) == expected


def test_v4_flash_ep8_slabs_are_12_gib_on_the_failing_config():
    """The literal that explains the OOM: 12 GiB of cudaMalloc per rank."""
    got = ep_dispatcher_slab_bytes(V4_WORLD, V4_TOPK, V4_HIDDEN, V4_MAXTOK)
    assert got == 12_896_108_544
    assert 12.0 < got / _GIB < 12.02


def test_halving_max_tokens_halves_the_slabs():
    """C is linear in max_tokens, so the sizing knob is the memory knob."""
    big = ep_dispatcher_slab_bytes(V4_WORLD, V4_TOPK, V4_HIDDEN, 8192)
    small = ep_dispatcher_slab_bytes(V4_WORLD, V4_TOPK, V4_HIDDEN, 4096)
    assert small * 2 == pytest.approx(big, rel=1e-6)


def test_slabs_grow_with_world_size():
    """rows = N*C, so a wider EP group costs MORE per rank, not less — the
    term an aggregate-VRAM fit model cannot see."""
    n4 = ep_dispatcher_slab_bytes(4, V4_TOPK, V4_HIDDEN, V4_MAXTOK)
    n8 = ep_dispatcher_slab_bytes(8, V4_TOPK, V4_HIDDEN, V4_MAXTOK)
    assert n8 > n4
    # Everything scales with N except `inv`, which is C*4 regardless — so
    # doubling the world doubles the cost minus exactly one inv array.
    inv = V4_MAXTOK * V4_TOPK * 4
    assert n8 == 2 * n4 - inv


# ---- bound resolution -----------------------------------------------------

def test_no_published_budgets_keeps_the_loose_deduction():
    """Default path is byte-identical to pre-change: max(mnt, batch)."""
    assert resolve_ep_max_tokens(512, 8192) == 8192
    assert resolve_ep_max_tokens(16384, 8192) == 16384


def test_explicit_override_wins(monkeypatch):
    monkeypatch.setenv("TND_EP_MAX_TOKENS", "2560")
    assert resolve_ep_max_tokens(512, 8192) == 2560


@pytest.mark.parametrize("bad", ["0", "-1", "abc", "  "])
def test_bad_override_is_loud_or_ignored(monkeypatch, bad):
    """A blank is 'unset'; a present-but-unusable value must never silently
    fall through to a different number than the operator asked for."""
    monkeypatch.setenv("TND_EP_MAX_TOKENS", bad)
    if bad.strip() == "":
        assert resolve_ep_max_tokens(512, 8192) == 8192
    else:
        with pytest.raises(ValueError, match="TND_EP_MAX_TOKENS"):
            resolve_ep_max_tokens(512, 8192)


def test_tightens_from_published_prefill_and_spec_budgets(monkeypatch):
    """The V4 case: prefill 2048 + 512 decode rows x (1+0 spec) = 2560,
    well under the 8192 batched-tokens cap."""
    monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", "2048")
    monkeypatch.setenv("TND_SPEC_TOKENS", "0")
    assert resolve_ep_max_tokens(512, 8192) == 2560


def test_spec_rows_widen_the_bound(monkeypatch):
    """A verify row escapes prefill_budget and carries 1+K tokens, so the
    bound must account for K or the slab under-sizes."""
    monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", "2048")
    monkeypatch.setenv("TND_SPEC_TOKENS", "3")
    assert resolve_ep_max_tokens(512, 8192) == 2048 + 512 * 4


def test_never_tightens_without_the_spec_width(monkeypatch):
    """Unknown verify-row width => unprovable bound => keep the loose one."""
    monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", "2048")
    assert resolve_ep_max_tokens(512, 8192) == 8192


def test_never_grows_past_the_batched_tokens_cap(monkeypatch):
    """When the 'tight' formula exceeds the loose cap the cap still wins —
    the scheduler's token_budget is the hard ceiling."""
    monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", "8192")
    monkeypatch.setenv("TND_SPEC_TOKENS", "0")
    assert resolve_ep_max_tokens(512, 8192) == 8192


def test_prefill_off_keeps_the_loose_bound(monkeypatch):
    """prefill_budget <= 0 means chunked prefill is off: a single step may
    carry the whole batched-tokens budget as prefill."""
    monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", "0")
    monkeypatch.setenv("TND_SPEC_TOKENS", "0")
    assert resolve_ep_max_tokens(512, 8192) == 8192


# ---- reservation ----------------------------------------------------------

class _FakeMoE:
    n_routed, top_k, hidden_size = 256, 6, 4096

    def attach_ep_dispatcher(self, d):  # probed by _moe_modules
        pass


class _FakeModel:
    def __init__(self):
        self.layer = _FakeMoE()

    def modules(self):
        return [self, self.layer]


def test_reserve_is_zero_when_ep_is_off():
    """Non-EP init must be byte-identical — no reservation, no behaviour."""
    assert ep_reserve_bytes(
        _FakeModel(), max_batch_size=512, max_num_batched_tokens=8192) == 0


def test_reserve_matches_the_slab_arithmetic(monkeypatch):
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "8")
    monkeypatch.setenv("TND_EP_RANK", "0")
    got = ep_reserve_bytes(
        _FakeModel(), max_batch_size=512, max_num_batched_tokens=8192)
    assert got == ep_dispatcher_slab_bytes(8, 6, 4096, 8192)


def test_reserve_follows_the_tightened_bound(monkeypatch):
    """Reservation and construction must use the SAME max_tokens, or the KV
    sizer holds back memory the dispatcher never takes (or the reverse)."""
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "8")
    monkeypatch.setenv("TND_EP_RANK", "0")
    monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", "2048")
    monkeypatch.setenv("TND_SPEC_TOKENS", "0")
    got = ep_reserve_bytes(
        _FakeModel(), max_batch_size=512, max_num_batched_tokens=8192)
    assert got == ep_dispatcher_slab_bytes(8, 6, 4096, 2560)

"""Regression tests for TndScheduler._is_stop() — the vLLM check_stop contract.

Guards the fix for the silent, severe bug where the adapter terminated a request
on the first EOS token even when sampling_params.ignore_eos=True (producing 1
output token instead of the requested max_tokens). vLLM's own check_stop
(v1/core/sched/utils.py) gates the EOS branch with `not ignore_eos`; the adapter
replaces vLLM's scheduler, so its _is_stop must mirror that logic exactly.

_is_stop is a pure staticmethod, so a SimpleNamespace stub `req` covers the full
contract. The module imports vllm + the compiled tnd._paged_core at import time,
so both are import-gated (present in CI, absent on dev laptops).
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
pytest.importorskip("tnd._paged_core")

from tnd.vllm_adapter import TndScheduler  # noqa: E402

EOS = 151645  # arbitrary EOS token id
STOP = 999  # arbitrary custom stop token id


def _req(
    *,
    last_is_eos_field=EOS,
    ignore_eos=False,
    min_tokens=0,
    stop_token_ids=None,
    num_output_tokens=5,
):
    """Build a minimal req stub mirroring the vLLM Request/SamplingParams shape
    that _is_stop touches: req.num_output_tokens + req.sampling_params.*."""
    sp = SimpleNamespace(
        eos_token_id=last_is_eos_field,
        ignore_eos=ignore_eos,
        min_tokens=min_tokens,
        stop_token_ids=stop_token_ids,
    )
    return SimpleNamespace(num_output_tokens=num_output_tokens, sampling_params=sp)


def test_ignore_eos_true_does_not_stop_on_eos():
    """THE FIX: ignore_eos=True must NOT terminate on an EOS token."""
    req = _req(ignore_eos=True)
    assert TndScheduler._is_stop(req, EOS) is False


def test_ignore_eos_false_stops_on_eos():
    """Default behavior: ignore_eos=False stops on EOS (unchanged)."""
    req = _req(ignore_eos=False)
    assert TndScheduler._is_stop(req, EOS) is True


def test_ignore_eos_absent_defaults_to_stopping_on_eos():
    """Backward-compat: a sampling_params without ignore_eos behaves as before
    (getattr default False) — stops on EOS."""
    sp = SimpleNamespace(eos_token_id=EOS, min_tokens=0, stop_token_ids=None)
    req = SimpleNamespace(num_output_tokens=5, sampling_params=sp)
    assert TndScheduler._is_stop(req, EOS) is True


def test_min_tokens_gate_blocks_eos_stop():
    """min_tokens gate short-circuits before the EOS check."""
    req = _req(ignore_eos=False, min_tokens=10, num_output_tokens=3)
    assert TndScheduler._is_stop(req, EOS) is False


def test_min_tokens_gate_satisfied_allows_eos_stop():
    req = _req(ignore_eos=False, min_tokens=3, num_output_tokens=3)
    assert TndScheduler._is_stop(req, EOS) is True


def test_custom_stop_token_stops():
    """A custom stop token terminates regardless of EOS."""
    req = _req(stop_token_ids=(STOP,))
    assert TndScheduler._is_stop(req, STOP) is True


def test_ignore_eos_does_not_suppress_custom_stop_tokens():
    """ignore_eos gates ONLY the EOS branch — custom stop tokens still stop,
    mirroring vLLM check_stop (the stop_token_ids branch has no ignore_eos gate)."""
    req = _req(ignore_eos=True, stop_token_ids=(STOP,))
    assert TndScheduler._is_stop(req, STOP) is True


def test_non_stop_token_continues():
    req = _req(stop_token_ids=(STOP,))
    assert TndScheduler._is_stop(req, 42) is False


def test_stop_token_ids_none_does_not_crash():
    """stop_token_ids=None must be treated as empty (no crash)."""
    req = _req(stop_token_ids=None)
    assert TndScheduler._is_stop(req, 42) is False

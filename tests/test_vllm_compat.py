"""Unit tests for tnd._vllm_compat — the vLLM version-compatibility shim.

The pure capability/guard helpers are tested WITHOUT vLLM (or the built
_paged_core .so) by loading the module file directly and passing stub interface
classes, so they run in any environment. A gated block additionally checks the
real installed SchedulerInterface when vLLM happens to be importable.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

# Load python/tnd/_vllm_compat.py in isolation (avoids tnd/__init__, which pulls
# torch/_paged_core). The module's vLLM imports are try/except-wrapped, so this
# succeeds even where vLLM is not installed.
_COMPAT_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "python" / "tnd" / "_vllm_compat.py"
)
_spec = importlib.util.spec_from_file_location("tnd_vllm_compat_under_test", _COMPAT_PATH)
compat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compat)


class _IfaceV023:
    """Stub with vLLM 0.23-shaped schedule() (no throttle_prefills) + all members."""

    def schedule(self):  # noqa: D401
        ...

    # every other member the adapter relies on
    def update_from_output(self, *a):
        ...

    def add_request(self, *a):
        ...

    def finish_requests(self, *a):
        ...

    def get_num_unfinished_requests(self):
        ...

    def has_finished_requests(self):
        ...

    def get_request_counts(self):
        ...

    def make_stats(self, *a, **k):
        ...

    def shutdown(self):
        ...

    def reset_prefix_cache(self, *a, **k):
        ...

    def set_pause_state(self, *a):
        ...

    def get_grammar_bitmask(self, *a):
        ...

    def reset_encoder_cache(self):
        ...

    pause_state = property(lambda self: None)


class _IfaceV024(_IfaceV023):
    """vLLM 0.24-shaped: schedule() gains the optional throttle_prefills param."""

    def schedule(self, throttle_prefills: bool = False):
        ...


class _IfaceFuture(_IfaceV023):
    """A hypothetical future interface that DROPPED a member the adapter needs."""

    # remove get_request_counts to simulate a breaking rename/removal
    get_request_counts = property(lambda self: (_ for _ in ()).throw(AttributeError))


def test_schedule_flag_detects_0_23_vs_0_24():
    assert compat.schedule_takes_throttle_prefills(_IfaceV023) is False
    assert compat.schedule_takes_throttle_prefills(_IfaceV024) is True


def test_schedule_flag_handles_none():
    # vLLM absent → interface is None → flag is False, never raises.
    assert compat.schedule_takes_throttle_prefills(None) is False


def test_check_supported_passes_for_both_validated_shapes():
    for iface in (_IfaceV023, _IfaceV024):
        ok, missing = compat.check_supported(iface)
        assert ok is True, missing
        assert missing == []


def test_check_supported_none_reports_all_missing():
    ok, missing = compat.check_supported(None)
    assert ok is False
    assert set(missing) == set(compat._REQUIRED_MEMBERS)


def test_check_supported_flags_missing_member():
    class _Broken:
        # deliberately implements almost nothing
        def schedule(self):
            ...

    ok, missing = compat.check_supported(_Broken)
    assert ok is False
    assert "update_from_output" in missing


def test_version_string_is_nonempty():
    # Always resolvable to *some* string ("0" when vLLM is absent).
    assert isinstance(compat.VLLM_VERSION_STR, str)
    assert compat.VLLM_VERSION_STR


@pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="vLLM not installed"
)
def test_real_installed_interface_is_supported():
    # When vLLM is actually present, its SchedulerInterface must satisfy the guard
    # and the throttle_prefills flag must agree with the installed version.
    import importlib.metadata as md

    from packaging.version import Version

    ok, missing = compat.check_supported(compat.SchedulerInterface)
    assert ok is True, f"installed vLLM interface missing {missing}"

    ver = Version(md.version("vllm"))
    expected = ver >= Version("0.24.0")
    assert compat.SCHEDULE_TAKES_THROTTLE_PREFILLS == expected

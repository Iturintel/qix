"""`--auto-config` prices DeepSeek-V4-Flash's KV pool for the layout the engine will run.

Before: `_apply_auto_config` ran ~100 lines before `v4_window_planes_auto`. The flag was unset
when the pool was estimated, so the estimate priced a full 54,392 B/token window, then the engine
ran window planes (10,360 B/token plus a plane store). With a long `--expected-seq-len` that
under-counted the rows (B300, 200k tokens: 1.5 M tokens of pool instead of 7.7 M). Now the
decision is taken first, and the plane store is subtracted from the pool.

    PYTHONPATH=python python3 -m pytest tests/test_serve_v4_auto_planes.py -v
"""
import argparse
import json
import logging
import os
import types

import pytest

pytest.importorskip("torch")
serve = pytest.importorskip("tnd.serve")

_HERE = os.path.dirname(os.path.abspath(__file__))
_FLASH = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")
B300 = {"name": "NVIDIA B300", "cc": "10.3", "vram_gb": 287.4, "bandwidth_gbs": 8000.0, "sms": 148}
GiB = 1024 ** 3
# V4-Flash checkpoint 60d8d70: 8.40 GiB replicated, 140.25 GiB routed experts (one GPU holds all).
WEIGHTS = int(8.40 * GiB) + int(140.25 * GiB)
PLANE_ENV = ("TND_V4_WINDOW_PLANES", "TND_V4_WINDOW_PLANES_CACHED", "TND_WINDOW_PLANES",
             "TND_MAX_PREFILL_TOKENS", "TND_V4_MTP", "TND_V4_WINDOW_FP8",
             "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE")


def _args(**kw):
    base = dict(model="deepseek-ai/DeepSeek-V4-Flash", model_revision=None,
                trust_remote_code=False, expected_seq_len=0, expected_sessions=0,
                max_num_seqs=64, max_prefill_tokens=None, max_num_batched_tokens=8192,
                quantization=None, gpu_memory_utilization=0.9, block_size=None,
                expert_parallel_size=1, tensor_parallel_size=1)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def flash(monkeypatch):
    with open(_FLASH) as fh:
        raw = json.load(fh)
    for k in PLANE_ENV:
        monkeypatch.delenv(k, raising=False)
    for k, _d, _ in serve._V4_TP_KNOBS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(serve, "_v41_hf_config",
                        lambda model, revision=None: types.SimpleNamespace(**raw))
    monkeypatch.setattr(serve, "_read_config_json", lambda model, revision=None: raw)
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B300))
    monkeypatch.setattr(serve, "_checkpoint_weight_bytes", lambda model, revision, ep=1: WEIGHTS)
    import tnd.kv_cache
    monkeypatch.setattr(tnd.kv_cache, "rdma_enabled", lambda: False)
    yield monkeypatch
    for k in PLANE_ENV:      # auto-config writes these straight into os.environ
        os.environ.pop(k, None)


def _rows(args):
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    return args.max_num_seqs


# --- the plane counts: one rule for the start-up publication and the estimate ----------------

def test_plane_counts_default_to_two_cached_per_row(flash):
    planes, stages, cached = serve._v4_plane_counts(64, 32768, 128)
    assert (cached, planes, stages) == (128, 4 * 64 + 128, 32768 // 128 + 1)


def test_stages_round_the_step_up_to_whole_windows(flash):
    assert serve._v4_plane_counts(8, 129, 128)[1] == 3     # ceil(129 / 128) + 1


def test_expected_sessions_raise_cached_but_never_lower_it(flash):
    assert serve._v4_plane_counts(64, 8192, 128, expected_sessions=500)[2] == 500
    assert serve._v4_plane_counts(64, 8192, 128, expected_sessions=10)[2] == 128


def test_the_operators_cached_wins_over_the_hint(flash):
    flash.setenv("TND_V4_WINDOW_PLANES_CACHED", "7")
    assert serve._v4_plane_counts(64, 8192, 128, expected_sessions=500)[2] == 7


def test_negative_cached_is_refused(flash):
    flash.setenv("TND_V4_WINDOW_PLANES_CACHED", "-1")
    with pytest.raises(SystemExit):
        serve._v4_plane_counts(64, 8192, 128)


# --- the store ------------------------------------------------------------------------------

def _state(flash, on):
    """W6 (index state kept only at resume points) on or off: the fused compressor
    writers patched away (the CPU rule of `state_planes_engaged` on any host), and the
    A/B override ``TND_V4_STATE_PLANES=0`` for off."""
    from tnd.models import deepseek_v4_paged_window as pw
    flash.setattr(pw, "fused_ring_writers", lambda: "")
    if on:
        flash.delenv("TND_V4_STATE_PLANES", raising=False)
    else:
        flash.setenv("TND_V4_STATE_PLANES", "0")


@pytest.mark.parametrize("state_on", [False, True])
def test_store_bytes_follow_plane_pool_bytes_on_the_real_config(flash, state_on):
    # 64 rows; 8192 < 16384 + 64, so the step cap becomes 2 x 16384 = 32768 -> 257 stages.
    _state(flash, state_on)
    flash.setenv("TND_V4_WINDOW_PLANES", "1")
    planes, stages = 4 * 64 + 2 * 64, 32768 // 128 + 1
    hf = types.SimpleNamespace(**json.load(open(_FLASH)))
    want = ((planes + stages) * 128 + 1) * 43 * 1024      # 43 layers x 1,024 B (bf16, 512 lanes)
    if state_on:
        # W6: state_r4 + index_state, 322,560 B on every plane and stage plus the trash row
        want += (planes + stages + 1) * 322_560
    assert serve._v4_plane_store_bytes(hf, _args(), 128, 64) == want


def test_a_bigger_step_cap_gives_a_bigger_store(flash):
    hf = types.SimpleNamespace(**json.load(open(_FLASH)))
    small = serve._v4_plane_store_bytes(hf, _args(max_num_batched_tokens=32768), 128, 64)
    large = serve._v4_plane_store_bytes(hf, _args(max_num_batched_tokens=262144), 128, 64)
    assert large > small


# --- the estimate ---------------------------------------------------------------------------

@pytest.mark.parametrize("state_on", [False, True])
def test_auto_config_decides_planes_before_it_prices_the_pool(flash, caplog, state_on):
    _state(flash, state_on)
    with caplog.at_level(logging.INFO):
        args = _args(expected_seq_len=200_000)
        _rows(args)
    assert os.environ["TND_V4_WINDOW_PLANES"] == "1"
    msg = next(r.getMessage() for r in caplog.records if "DeepSeek-V4 measured" in r.getMessage())
    kv = 6880 if state_on else 9400       # W6 takes the CSA state's 2,520 B/token to the planes
    assert f"kv={kv} B/token" in msg and "window planes, store" in msg and "request rings" in msg


def test_planes_hold_more_long_rows_than_per_token_windows(flash):
    """200k-token sequences on one B300: the per-token window sustains a handful of rows; the
    planes sustain several times as many. The old order priced the first for both."""
    planes_rows = _rows(_args(expected_seq_len=200_000))
    os.environ.pop("TND_V4_WINDOW_PLANES")      # auto-config set it; monkeypatch must not save it
    flash.setenv("TND_V4_WINDOW_PLANES", "0")
    full_rows = _rows(_args(expected_seq_len=200_000))
    assert planes_rows >= 4 * full_rows > 0


def test_operator_zero_keeps_the_per_token_window(flash, caplog):
    flash.setenv("TND_V4_WINDOW_PLANES", "0")
    with caplog.at_level(logging.INFO):
        _rows(_args(expected_seq_len=200_000))
    msg = next(r.getMessage() for r in caplog.records if "DeepSeek-V4 measured" in r.getMessage())
    assert "kv=53432 B/token" in msg and "window planes" not in msg
    assert os.environ["TND_V4_WINDOW_PLANES"] == "0"


def test_the_store_comes_out_of_the_pool(flash):
    """A store that takes most of the card leaves fewer rows than the same card with no store."""
    flash.setattr(serve, "_v4_plane_store_bytes", lambda hf, args, bs, rows: 0)
    free = _rows(_args(expected_seq_len=200_000))
    flash.setattr(serve, "_v4_plane_store_bytes", lambda hf, args, bs, rows: 60_000_000_000)
    squeezed = _rows(_args(expected_seq_len=200_000))
    assert 0 < squeezed < free


def test_default_rows_do_not_change_at_the_default_expected_length(flash):
    """1,225-token rows: the pool is far above the top decode graph either way, so planes
    change the log and not the cap."""
    on = _rows(_args())
    os.environ.pop("TND_V4_WINDOW_PLANES")      # auto-config set it; monkeypatch must not save it
    flash.setenv("TND_V4_WINDOW_PLANES", "0")
    off = _rows(_args())
    assert on == off == serve._max_graph_bucket()


# --- the warning ----------------------------------------------------------------------------

def test_sessions_that_cannot_fit_are_named(flash, caplog):
    with caplog.at_level(logging.WARNING):
        _rows(_args(expected_seq_len=200_000, expected_sessions=120))
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "--expected-sessions 120" in text and "evicted" in text


def test_no_warning_without_a_hint_or_when_it_fits(flash, caplog):
    with caplog.at_level(logging.WARNING):
        _rows(_args(expected_seq_len=200_000))
        _rows(_args(expected_seq_len=1_000, expected_sessions=10))
    assert not [r for r in caplog.records if "--expected-sessions" in r.getMessage()]


# --- the declared client concurrency bounds the rows ----------------------------------------

def test_declared_sessions_bound_the_rows_on_a_bucket(flash, caplog):
    """120 sessions over an EP4 convoy: 30 per rank, x2 for the router's re-pin watermark, + 1
    convoy pad row = 61 -> the 64-row bucket, not 128. One GPU with 20 sessions -> 32. No
    sessions: the pool's rows, as before."""
    assert _rows(_args()) == serve._max_graph_bucket()
    assert _rows(_args(expected_sessions=20)) == 32
    flash.setenv("TND_EP_WORLD_SIZE", "4")
    flash.setattr(serve, "_checkpoint_weight_bytes",
                  lambda model, revision, ep=1: int(8.40 * GiB) + int(140.25 * GiB) // 4)
    with caplog.at_level(logging.INFO):
        assert _rows(_args(expected_sessions=120, expert_parallel_size=4)) == 64
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "row ceiling = 64 -- --expected-sessions 120" in text and "UNMEASURED" in text
    # More sessions than the ceiling holds leave the ceiling where it was.
    assert _rows(_args(expected_sessions=400, expert_parallel_size=4)) == serve._max_graph_bucket()

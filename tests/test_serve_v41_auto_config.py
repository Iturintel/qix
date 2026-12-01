"""`--auto-config` on DeepSeek-V4.1: the row cap from the per-GPU budget, the V4 chunk budget,
B300 bandwidth.

V4.1's HF adapter drops `compress_ratios` on purpose, so `--auto-config` read it as a dense model:
it sized `max_num_seqs` from 81,920 B of KV per token (V4.1 holds 24,424) and chose the
Qwen-tuned chunk budget of 512 or 1024 tokens instead of V4's 2,048. Until 2026-10-26 it then
kept the serve default of 64 rows on every layout. The cap now comes from
`deepseek_v41_budget.rank_budget`, the budget the fit check refuses layouts with, capped at 128.
The KV token slots below are the rows of the V4.1 support matrix.

    PYTHONPATH=python python3.11 -m pytest tests/test_serve_v41_auto_config.py -v
"""
import argparse
import json
import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
serve = pytest.importorskip("tnd.serve")

_FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "deepseek_v41",
                    "config.json")
B300_PROFILE = {"name": "NVIDIA B300", "cc": "10.3", "vram_gb": 287.4, "bandwidth_gbs": 8000.0,
                "sms": 148}
# The repo's GPU table says 180 GB (`scripts/providers/bench_plan_core.py`), the tight B200 row.
B200_PROFILE = {"name": "NVIDIA B200", "cc": "10.0", "vram_gb": 180.0, "bandwidth_gbs": 8000.0,
                "sms": 148}


def _args(**kw):
    base = dict(model="v41-fixture", model_revision=None, trust_remote_code=False,
                expected_seq_len=0, max_num_seqs=64, max_prefill_tokens=None,
                quantization=None, gpu_memory_utilization=None, expert_parallel_size=1,
                block_size=None, max_blocks_per_seq=None, max_num_batched_tokens=8192)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def v41(monkeypatch):
    from tnd.models.deepseek_v41_serve import hf_config_for
    with open(_FIX) as fh:
        raw = json.load(fh)
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B300_PROFILE))
    monkeypatch.setattr(serve, "_v41_hf_config", lambda model, revision=None: hf_config_for(raw, model))
    for name in ("TND_MAX_PREFILL_TOKENS", "TND_EP_WORLD_SIZE", "TND_OVERLAP_MODE",
                 "TND_V41_WINDOW_PLANES", "TND_V41_WINDOW_PLANES_CACHED",
                 "TND_V41_ENGRAM_OFFLOAD", "TND_EP_LOAD_STATS", "TND_V41_ONE_FORWARD"):
        monkeypatch.delenv(name, raising=False)
    # The budget holds back the V4.1 graph pools where the tree has V4.1's graph module
    # (perf/v41-next; `serve._v41_runtime_reserve`). With them off, these numbers hold on a tree
    # with or without it (4x B300 node, 2026-10-26: 35 rows instead of 41 with the decode
    # graphs counted). The graph lines have their own tests (test_serve_v41_runtime_reserve.py).
    monkeypatch.setenv("TND_V41_DECODE_GRAPHS", "0")


def test_v41_on_4xb300_gets_the_ceiling_and_the_v4_chunk_budget(v41):
    # 3,770,590 KV token slots per rank hold ~3,078 rows of 1,225 tokens; the ceiling is 128.
    args = _args(expert_parallel_size=4)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs == 128
    assert args.max_prefill_tokens == 2048
    assert os.environ["TND_MAX_PREFILL_TOKENS"] == "2048"
    os.environ.pop("TND_MAX_PREFILL_TOKENS")


def test_v41_on_4xb200_is_bound_by_its_kv_pool(v41, monkeypatch):
    # At 0.90 of 180 GB a rank holds 342,934 KV token slots once the runtime's own memory is
    # held back (prefill 3.18 GB + runtime 1.47 GB on a tree without V4.1 graphs): the ceiling
    # at 1,225-token sequences, 41 rows at 8,192.
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B200_PROFILE))
    args = _args(expert_parallel_size=4, gpu_memory_utilization=0.90)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs == 128
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)
    longer = _args(expert_parallel_size=4, expected_seq_len=8192, gpu_memory_utilization=0.90)
    serve._apply_auto_config(longer, explicit_max_num_seqs=False)
    assert longer.max_num_seqs == 41          # 342,934 // 8,192
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)
    # At 0.85 the same card has no KV left: the serve default stays and the fit check refuses
    # the layout. With the flat 2.95 GB headroom it read 32,873 slots, which the engine's
    # measured pool would never have held.
    tight = _args(expert_parallel_size=4, gpu_memory_utilization=0.85)
    serve._apply_auto_config(tight, explicit_max_num_seqs=False)
    assert tight.max_num_seqs == 64
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_v41_reads_the_budget_at_the_fit_checks_default_utilization(v41, monkeypatch):
    # With no --gpu-memory-utilization, the fit check and the KV sizer fill
    # `default_gpu_memory_utilization(total)` of the card: 0.91 on 180 GB. The cap must come
    # from the same budget, not from a lower flat value that leaves part of this card unpriced
    # (0.85 left 10.8 GB; at 0.90 the cap is 41 rows of 8,192 tokens against the default's 50).
    from tnd.config import default_gpu_memory_utilization
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B200_PROFILE))
    util = default_gpu_memory_utilization(int(B200_PROFILE["vram_gb"] * 1e9))
    assert util > 0.90
    caps = {}
    for name, given in (("default", None), ("same", util), ("flat", 0.90)):
        args = _args(expert_parallel_size=4, expected_seq_len=8192, gpu_memory_utilization=given)
        serve._apply_auto_config(args, explicit_max_num_seqs=False)
        caps[name] = args.max_num_seqs
        os.environ.pop("TND_MAX_PREFILL_TOKENS", None)
    assert caps["default"] == caps["same"]
    assert caps["default"] > caps["flat"]


def test_v41_window_planes_are_held_back_at_the_ceiling(v41, monkeypatch):
    # 768 planes (6 per row at 128 rows) leave 4xB200 at 180 GB and 0.85 no KV: the support
    # matrix refuses that row. Without the planes the same layout gets 26 rows.
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B200_PROFILE))
    monkeypatch.setenv("TND_V41_WINDOW_PLANES", "1")
    args = _args(expert_parallel_size=4, gpu_memory_utilization=0.85)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs == 64            # unchanged; the fit check refuses it before the load
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_v41_under_ep_turns_the_expert_load_counter_on(v41):
    # Measured on 4xB200 EP4 (2026-10-26): byte-identical output, every rank agreed.
    args = _args(expert_parallel_size=4)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert os.environ.get("TND_EP_LOAD_STATS") == "1"
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_v41_on_one_rank_leaves_the_counter_unset(v41):
    args = _args()
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert "TND_EP_LOAD_STATS" not in os.environ
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_an_operators_counter_setting_wins(v41, monkeypatch):
    monkeypatch.setenv("TND_EP_LOAD_STATS", "0")
    args = _args(expert_parallel_size=4)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert os.environ["TND_EP_LOAD_STATS"] == "0"
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_v41_layout_without_kv_keeps_the_serve_default(v41):
    # One B300 cannot hold V4.1's weights (1,308 GB); the fit check refuses it later.
    args = _args()
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs == 64
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_an_explicit_chunk_budget_and_row_cap_win(v41):
    args = _args(max_num_seqs=128, max_prefill_tokens=1024)
    serve._apply_auto_config(args, explicit_max_num_seqs=True)
    assert (args.max_num_seqs, args.max_prefill_tokens) == (128, 1024)


def test_a_dense_model_still_gets_the_dense_estimate(monkeypatch):
    """Qwen-class config: unchanged. Pool estimate from the dense formula, generic budget."""
    from transformers import PretrainedConfig
    hf = PretrainedConfig(architectures=["Qwen2ForCausalLM"], hidden_size=3584,
                          num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4,
                          intermediate_size=18944, vocab_size=152064)
    hf.model_type = "qwen2"
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B300_PROFILE))
    monkeypatch.setattr(serve, "_v41_hf_config", lambda model, revision=None: hf)
    monkeypatch.delenv("TND_MAX_PREFILL_TOKENS", raising=False)
    args = _args()
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs > 64           # the dense estimate raised it
    assert args.max_prefill_tokens == 1024  # generic: rows >= 256 -> 1024 (`_auto_chunk_budget`)
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)


def test_b300_has_a_bandwidth_when_the_driver_reports_no_clock(monkeypatch):
    import types
    import torch
    props = types.SimpleNamespace(name="NVIDIA B300", total_memory=int(287.4e9), major=10,
                                  minor=3, multi_processor_count=148)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    assert serve._device_profile()["bandwidth_gbs"] == 8000.0

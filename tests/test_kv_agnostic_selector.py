"""CPU tests for model-agnostic KV cache geometry and the load-time analytical selector.

Covers:
- 4-axis LaneSpec metadata (stride_tokens, overlap_tokens, retention <-> space validation);
- CacheSpec.min_block_size and CacheSpec.resolve_block_size across dense, MLA, DeepSeek-V4,
  DeepSeek-V4.1, and custom strides;
- LLM.__init__ and resolve_config_block_size automatic block_size derivation and mismatch
  rejection;
- Load-time analytical selector (tnd.kv_selector): Pareto auto-accept for MXFP4 keys,
  fallback cliff rejection naming phase/kernel/delta, non-exact rejection, roofline breakeven
  capacity math and needed speedup reporting, worth_rule_safe OOM reserve invariant across
  tight vs roomy reserves, in-memory and disk cache reuse, and TND_KV_ANALYTICAL_SELECT=0
  override;
- Public export literal_hits hygiene on kv_selector and kv_spec.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "python"))

from tnd import kv_selector as KSEL  # noqa: E402
from tnd import kv_spec as KS  # noqa: E402
from tnd.kv_selector import (  # noqa: E402
    AnalyticalVerdict,
    PhaseTiming,
    analytical_select_enabled,
    clear_selector_cache,
    evaluate_lane_format,
    register_phase_probe,
    registered_phase_probe,
    roofline_breakeven,
    select_lane_format,
    worth_rule_safe,
)
from tnd.kv_spec import (  # noqa: E402
    FP8_PAGE,
    FP32,
    MXFP4,
    NATIVE,
    RETENTION_FOR_SPACE,
    CacheSpec,
    LaneSpec,
    cache_spec_from_config,
    decide_lane_storage,
    dense_cache_spec,
    mla_cache_spec,
    resolve_config_block_size,
    v4_cache_spec,
)
from tnd.kv_storage import round_trip_rows  # noqa: E402

GiB = 1024 ** 3
_V4_FLASH_CFG = _HERE / "fixtures" / "deepseek_v4_flash" / "config.json"
_V41_CFG = _HERE / "fixtures" / "deepseek_v41" / "config.json"


@pytest.fixture(autouse=True)
def _clean_selector_state(monkeypatch):
    KS._load_readers()
    clear_selector_cache()
    monkeypatch.delenv("TND_KV_STORAGE", raising=False)
    monkeypatch.delenv("TND_KV_STORAGE_LANES", raising=False)
    monkeypatch.delenv("TND_KV_ANALYTICAL_SELECT", raising=False)
    monkeypatch.delenv("TND_KV_SELECTOR_CACHE_DIR", raising=False)
    yield
    clear_selector_cache()


# ---- 4-axis LaneSpec metadata & retention invariants --------------------------

def test_lane_retention_auto_derivation_and_mismatch_validation():
    for space, expected in RETENTION_FOR_SPACE.items():
        ln = LaneSpec("x", 2, 64, format=FP32, space=space, ratio=0, fixed_entries=2)
        assert ln.retention == expected

    # Explicit consistent retention passes
    ln = LaneSpec("k", 2, 64, dtype=torch.bfloat16, space="blocks", retention="prefix_persistent")
    assert ln.retention == "prefix_persistent"

    # Every mismatched (space, retention) pair raises ValueError
    mismatches = [
        ("blocks", "boundary_resume"),
        ("blocks", "active_ephemeral"),
        ("planes", "prefix_persistent"),
        ("planes", "active_ephemeral"),
        ("requests", "prefix_persistent"),
        ("requests", "boundary_resume"),
    ]
    for space, retention in mismatches:
        with pytest.raises(ValueError, match="requires space="):
            LaneSpec("bad", 1, 32, format=FP32, space=space, retention=retention)

    with pytest.raises(ValueError, match="unknown retention"):
        LaneSpec("bad", 1, 32, format=FP32, space="blocks", retention="forever")

    with pytest.raises(ValueError, match="overlap_tokens"):
        LaneSpec("bad", 1, 32, format=FP32, overlap_tokens=-1)

    with pytest.raises(ValueError, match="ratio"):
        LaneSpec("bad", 1, 32, format=FP32, ratio=-4)


def test_lane_stride_tokens_and_with_lane_space_transition():
    blk_r1 = LaneSpec("k", 2, 64, dtype=torch.bfloat16, space="blocks", ratio=1)
    blk_r4 = LaneSpec("e4", 2, 64, dtype=torch.bfloat16, space="blocks", ratio=4, overlap_tokens=4)
    blk_fixed = LaneSpec("s_blk", 2, 64, format=FP32, space="blocks", ratio=0, fixed_entries=6)
    pln_fixed = LaneSpec("s_pln", 2, 64, format=FP32, space="planes", ratio=0, fixed_entries=6)
    req_fixed = LaneSpec("s_req", 2, 64, format=FP32, space="requests", ratio=0, fixed_entries=3)

    assert blk_r1.stride_tokens == 1
    assert blk_r4.stride_tokens == 4 and blk_r4.overlap_tokens == 4
    assert blk_fixed.stride_tokens == 1
    assert pln_fixed.stride_tokens == 0
    assert req_fixed.stride_tokens == 0

    spec = CacheSpec("t", (blk_r1,))
    moved = spec.with_lane("k", space="planes")
    assert moved.lane("k").space == "planes"
    assert moved.lane("k").retention == "boundary_resume"


def test_v4_cache_spec_populates_overlap_and_retention():
    spec = v4_cache_spec(
        n_window_rows=4,
        head_dim=512,
        rope_dim=64,
        ratio_counts={4: 2, 128: 2},
        index_head_dims={4: 128},
        window_space="planes",
        state_space="planes",
        hca_state_in_blocks=False,
    )
    assert spec.lane("window").overlap_tokens == 0
    assert spec.lane("window").retention == "boundary_resume"
    assert spec.lane("entries_r4").overlap_tokens == 4
    assert spec.lane("entries_r4").retention == "prefix_persistent"
    assert spec.lane("state_r4").overlap_tokens == 4
    assert spec.lane("state_r4").retention == "boundary_resume"
    assert spec.lane("index_keys").overlap_tokens == 4
    assert spec.lane("index_keys").retention == "prefix_persistent"
    assert spec.lane("entries_r128").overlap_tokens == 0
    assert spec.lane("entries_r128").retention == "prefix_persistent"
    assert spec.lane("state_r128").overlap_tokens == 0
    assert spec.lane("state_r128").retention == "active_ephemeral"


# ---- CacheSpec.min_block_size & resolve_block_size ----------------------------

def test_min_block_size_across_families_and_custom_strides():
    dense = dense_cache_spec(num_layers=4, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16)
    mla = mla_cache_spec(num_layers=4, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
    v4 = v4_cache_spec(
        n_window_rows=6, head_dim=512, rope_dim=64,
        ratio_counts={4: 2, 128: 2}, index_head_dims={4: 128},
    )
    custom_64 = CacheSpec("custom", (LaneSpec("e64", 2, 128, ratio=64, dtype=torch.bfloat16),))
    custom_24 = CacheSpec("custom", (LaneSpec("e24", 2, 128, ratio=24, dtype=torch.bfloat16),))
    custom_12 = CacheSpec("custom", (
        LaneSpec("e4", 2, 128, ratio=4, dtype=torch.bfloat16),
        LaneSpec("e12", 2, 128, ratio=12, dtype=torch.bfloat16),
    ))

    assert dense.min_block_size() == 16
    assert mla.min_block_size() == 16
    assert v4.min_block_size() == 128
    assert custom_64.min_block_size() == 64
    assert custom_24.min_block_size() == 48       # lcm(16, 24)
    assert custom_12.min_block_size(kernel_page_align=1) == 12

    assert dense.resolve_block_size(None) == 16
    assert mla.resolve_block_size(None) == 16
    assert v4.resolve_block_size(None) == 128
    assert v4.resolve_block_size(256) == 256
    assert custom_64.resolve_block_size(None) == 64
    assert custom_64.resolve_block_size(128) == 128

    with pytest.raises(ValueError, match="128"):
        v4.resolve_block_size(16)
    with pytest.raises(ValueError, match="128"):
        v4.resolve_block_size(64)
    with pytest.raises(ValueError, match="64"):
        custom_64.resolve_block_size(32)
    with pytest.raises(ValueError, match="16"):
        dense.resolve_block_size(8)
    with pytest.raises(ValueError, match="16"):
        dense.resolve_block_size(0)


def test_resolve_config_block_size_on_fixtures():
    v4_cfg = types.SimpleNamespace(**json.loads(_V4_FLASH_CFG.read_text()))
    bs, spec = resolve_config_block_size(v4_cfg, None)
    assert bs == 128 and spec.family == "v4" and spec.min_block_size() == 128
    with pytest.raises(ValueError, match="128"):
        resolve_config_block_size(v4_cfg, 16)

    # Use V41Config.from_dict (pure Python, no transformers import) so this core test
    # passes on CPU-only runners where transformers is not installed.
    from tnd.models.deepseek_v41 import V41Config
    v41_raw = json.loads(_V41_CFG.read_text())
    v41_obj = V41Config.from_dict(v41_raw)
    v41_hf = types.SimpleNamespace(
        v41=v41_obj,
        model_type=v41_raw["model_type"],
        architectures=v41_raw["architectures"],
        sliding_window=v41_obj.window_size,
    )
    bs41, spec41 = resolve_config_block_size(v41_hf, None)
    assert bs41 == 128 and spec41.family == "v41"

    # Raw V4.1 and V4 configs with dense dims but without .v41 / compress_ratios must
    # still resolve to 128 rather than falling through to dense_cache_spec (16).
    raw_v41 = types.SimpleNamespace(
        model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"],
        num_hidden_layers=40, num_attention_heads=64, num_key_value_heads=1,
        head_dim=512, sliding_window=128,
    )
    bs41_raw, spec41_raw = resolve_config_block_size(raw_v41, None)
    assert bs41_raw == 128 and spec41_raw.family == "v41"

    raw_v4 = types.SimpleNamespace(
        model_type="deepseek_v4", architectures=["DeepseekV4ForCausalLM"],
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        head_dim=64, hidden_size=512,
    )
    bs4_raw, spec4_raw = resolve_config_block_size(raw_v4, None)
    assert bs4_raw == 128 and spec4_raw.family == "v4"

    # Invalid requested <= 0 with a model object must raise ValueError cleanly without
    # passing 0 into model.kv_cache_spec.
    seen_probe_bs: list[int] = []

    class _ModelWithSpec:
        def kv_cache_spec(self, block_size, **_kw):
            assert block_size > 0
            seen_probe_bs.append(block_size)
            return CacheSpec("custom", (LaneSpec("e64", 1, 64, ratio=64, dtype=torch.bfloat16),))

    with pytest.raises(ValueError, match="64"):
        resolve_config_block_size(raw_v4, 0, model=_ModelWithSpec())
    assert seen_probe_bs and seen_probe_bs[-1] > 0

    dense_cfg = types.SimpleNamespace(
        num_hidden_layers=28, num_attention_heads=12, num_key_value_heads=2,
        head_dim=128, hidden_size=1536,
    )
    bs_d, spec_d = resolve_config_block_size(dense_cfg, None)
    assert bs_d == 16 and spec_d.family == "dense"


def test_llm_init_resolves_block_size_from_cache_spec(monkeypatch):
    # Support transformers-free core-test environments by stubbing transformers only
    # when absent; restore sys.modules cleanly afterwards.
    stubbed_transformers = False
    try:
        import transformers  # noqa: F401
    except ModuleNotFoundError:
        stubbed_transformers = True
        fake_tf = types.ModuleType("transformers")

        class _FakePretrainedConfig:
            @classmethod
            def get_config_dict(cls, *_a, **_kw):
                return {}, None

        class _FakeAutoConfig:
            @classmethod
            def from_pretrained(cls, *_a, **_kw):
                return types.SimpleNamespace()

        fake_tf.AutoConfig = _FakeAutoConfig
        fake_tf.PretrainedConfig = _FakePretrainedConfig
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        monkeypatch.delitem(sys.modules, "tnd.llm", raising=False)

    try:
        from tnd import llm as llm_mod

        sig = inspect.signature(llm_mod.LLM.__init__)
        assert sig.parameters["block_size"].default is None

        def _run_llm(cfg, block_size=None):
            seen: dict = {}

            def fake_runner(*args, **kwargs):
                seen["runner_block_size"] = kwargs["block_size"]
                r = MagicMock()
                r.num_gpu_blocks = 64
                r.kv_cache = MagicMock(window_ring=None)
                r.graph_planner_handle = lambda: None
                r.needs_request_slots = lambda: False
                r.price_mixed_routes = lambda: None
                r.attach_kv_engine = None
                return r

            def fake_engine(ecfg):
                seen["engine_block_size"] = ecfg.cache.block_size
                return MagicMock()

            with patch.object(llm_mod, "AutoConfig") as mock_ac, \
                 patch("transformers.PretrainedConfig.get_config_dict", return_value=({}, None)), \
                 patch.object(llm_mod, "Tokenizer") as mock_tok, \
                 patch.object(llm_mod, "GenerationModelRunner", side_effect=fake_runner), \
                 patch.object(llm_mod, "PagedAttentionEngine", side_effect=fake_engine), \
                 patch.object(llm_mod, "InferenceWorker", MagicMock()), \
                 patch.object(llm_mod, "worker_disabled", return_value=True):
                mock_ac.from_pretrained.return_value = cfg
                mock_tok.return_value = MagicMock(vocab_size=32000, eos_token_id=2)
                inst = llm_mod.LLM(model="dummy", block_size=block_size)
            return inst, seen

        dense_cfg = types.SimpleNamespace(
            num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
            head_dim=64, hidden_size=512, max_position_embeddings=4096,
        )
        inst_d, seen_d = _run_llm(dense_cfg)
        assert inst_d._block_size == 16
        assert seen_d["runner_block_size"] == 16 and seen_d["engine_block_size"] == 16

        v4_cfg = types.SimpleNamespace(**json.loads(_V4_FLASH_CFG.read_text()))
        inst_v4, seen_v4 = _run_llm(v4_cfg)
        assert inst_v4._block_size == 128
        assert seen_v4["runner_block_size"] == 128 and seen_v4["engine_block_size"] == 128

        inst_v4_256, seen_v4_256 = _run_llm(v4_cfg, block_size=256)
        assert inst_v4_256._block_size == 256 and seen_v4_256["engine_block_size"] == 256

        with pytest.raises(ValueError, match="128"):
            _run_llm(v4_cfg, block_size=16)
    finally:
        if stubbed_transformers:
            sys.modules.pop("tnd.llm", None)


# ---- Load-time analytical selector --------------------------------------------

def _index_lane() -> LaneSpec:
    return LaneSpec(
        "index_keys", 21, 128, ratio=4, dtype=torch.bfloat16,
        declared=MXFP4, readers=("index_score", "index_gather"),
        overlap_tokens=4, retention="prefix_persistent",
    )


def _entries_lane() -> LaneSpec:
    return LaneSpec(
        "entries_r4", 21, 512, ratio=4, rope=64, dtype=torch.bfloat16,
        declared=FP8_PAGE, readers=("sparse_attn_page", "entries_gather"),
        overlap_tokens=4, retention="prefix_persistent",
    )


def test_pareto_auto_accept_mxfp4_keys_and_decide_lane_storage(monkeypatch):
    lane = _index_lane()
    probes = {
        ("index_score", MXFP4): lambda ln, dev: (
            PhaseTiming("decode", MXFP4, "index_score_gathered_mxfp4", 1.20, 1.18,
                        native_kernel="index_score_gathered_native"),
        ),
        ("index_gather", MXFP4): lambda ln, dev: (
            PhaseTiming("prefill", MXFP4, "mx4_gather", 0.40, 0.42,
                        native_kernel="native_index_gather"),
        ),
    }
    verdict = evaluate_lane_format(lane, MXFP4, "cpu", exact=True, probes=probes)
    assert verdict.accept is True
    assert verdict.mode == "pareto"
    assert verdict.bytes_before == 256 and verdict.bytes_after == 68
    assert verdict.step_delta_ms == pytest.approx(0.0, abs=1e-6)
    assert verdict.cliff_phase is None
    assert "accept [pareto]" in verdict.line()

    # Wire end-to-end through decide_lane_storage with empty MEASURED_SAFE
    assert KS.MEASURED_SAFE == {}
    monkeypatch.setitem(KS._READERS, ("index_score", MXFP4), lambda dev: "")
    monkeypatch.setitem(KS._READERS, ("index_gather", MXFP4), lambda dev: "")
    g = torch.Generator().manual_seed(0)
    on_grid = round_trip_rows(MXFP4, torch.randn(32, 128, generator=g).to(torch.bfloat16))
    spec = CacheSpec("v4", (lane,))
    new_spec, decisions = decide_lane_storage(
        spec, {"index_keys": (on_grid, 0)}, "cpu", probes=probes,
    )
    assert new_spec.lane("index_keys").format == MXFP4
    assert len(decisions) == 1 and decisions[0].format == MXFP4
    assert decisions[0].verdict is not None and decisions[0].verdict.mode == "pareto"
    assert "analytical selector [pareto]" in decisions[0].line()


def test_fallback_cliff_rejection_names_exact_phase_and_kernel(monkeypatch):
    lane = _entries_lane()
    probes = {
        ("sparse_attn_page", FP8_PAGE): lambda ln, dev: (
            PhaseTiming("decode", FP8_PAGE, "fp8_page_unpack_fallback", 0.20, 3.50,
                        native_kernel="sparse_attn_2src_native"),
            PhaseTiming("ragged", FP8_PAGE, "sparse_attn_2src_fp8_page", 0.50, 0.51,
                        native_kernel="sparse_attn_2src_native"),
        ),
        ("entries_gather", FP8_PAGE): lambda ln, dev: (
            PhaseTiming("prefill", FP8_PAGE, "gather_workspace_fp8_page", 0.40, 0.40,
                        native_kernel="gather_workspace_native"),
        ),
    }
    verdict = evaluate_lane_format(lane, FP8_PAGE, "cpu", exact=True, probes=probes)
    assert verdict.accept is False
    assert verdict.mode == "cliff"
    assert verdict.cliff_phase == "decode"
    assert "fp8_page_unpack_fallback" in verdict.culprit
    assert "sparse_attn_2src_native" in verdict.culprit
    assert "+3.300 ms" in verdict.reason
    assert "cliff in decode" in verdict.line()

    # Tiny noise below min_cliff_ms (0.05 ms) does not trigger a false cliff
    noise_verdict = evaluate_lane_format(
        lane, FP8_PAGE, "cpu", exact=True,
        timings=(
            PhaseTiming("write", FP8_PAGE, "tiny_pack", 0.01, 0.02),
            PhaseTiming("decode", FP8_PAGE, "sparse_attn_2src_fp8_page", 2.00, 1.99),
        ),
    )
    assert noise_verdict.accept is True and noise_verdict.mode == "pareto"

    # Wired through decide_lane_storage keeps lane native with cliff detail
    monkeypatch.setitem(KS._READERS, ("sparse_attn_page", FP8_PAGE), lambda dev: "")
    monkeypatch.setitem(KS._READERS, ("entries_gather", FP8_PAGE), lambda dev: "")
    spec = CacheSpec("v4", (lane,))
    new_spec, decisions = decide_lane_storage(
        spec, None, "cpu", assume_exact=True, probes=probes,
    )
    assert new_spec.lane("entries_r4").format == NATIVE
    assert decisions[0].why.startswith("(d) analytical selector rejected [cliff]")
    assert "fp8_page_unpack_fallback" in decisions[0].why


def test_non_exact_and_no_savings_rejection():
    lane = _index_lane()
    v_non_exact = evaluate_lane_format(
        lane, MXFP4, "cpu", exact=False,
        timings=(PhaseTiming("decode", MXFP4, "k", 1.0, 1.0),),
    )
    assert v_non_exact.accept is False and v_non_exact.mode == "exactness"

    v_lossy_ok = evaluate_lane_format(
        lane, MXFP4, "cpu", exact=False, allow_lossy=True,
        timings=(PhaseTiming("decode", MXFP4, "k", 1.0, 1.0),),
    )
    assert v_lossy_ok.accept is True and v_lossy_ok.mode == "pareto"

    # FP32 is larger than native bf16 -> rejected with no_savings
    v_larger = evaluate_lane_format(
        lane, FP32, "cpu", exact=True,
        timings=(PhaseTiming("decode", FP32, "k", 1.0, 1.0),),
    )
    assert v_larger.accept is False and v_larger.mode == "no_savings"


def test_roofline_breakeven_math_and_needed_speedup():
    # +4% step overhead (0.08 ms on 2.0 ms), below cliff ratio (1.04x < 1.25x)
    # Case 1: working set fits in native capacity -> p_evict = 0 -> reject & report speedup needed
    rr_fit = roofline_breakeven(
        step_delta_ms=0.08,
        native_step_ms=2.0,
        bytes_before=256,
        bytes_after=68,
        working_set_bytes=8 * GiB,
        native_capacity_bytes=10 * GiB,
        restore_ms=2.0,
        recompute_ms=8.0,
        pareto_eps=0.01,
    )
    assert rr_fit.worthy is False
    assert rr_fit.eviction_prob == 0.0
    assert rr_fit.eviction_benefit_ms == 0.0
    # Pareto budget is 1% of 2.0 ms = 0.02 ms -> needs 0.06 ms speedup
    assert rr_fit.needed_speedup_ms == pytest.approx(0.06, abs=1e-6)
    assert rr_fit.needed_speedup_pct == pytest.approx(0.03, abs=1e-6)
    assert "0.060 ms" in rr_fit.reason

    # Case 2: working set 20 GiB > native 10 GiB; compact capacity = 10 * 256/68 = 37.65 GiB
    # saved_excess = min(10, 27.65) = 10 -> p_evict = 10/20 = 0.5
    # min(restore=2.0, recompute=8.0) = 2.0 -> benefit = 1.0 ms > 0.08 ms -> accept!
    rr_over = roofline_breakeven(
        step_delta_ms=0.08,
        native_step_ms=2.0,
        bytes_before=256,
        bytes_after=68,
        working_set_bytes=20 * GiB,
        native_capacity_bytes=10 * GiB,
        restore_ms=2.0,
        recompute_ms=8.0,
        pareto_eps=0.01,
    )
    assert rr_over.worthy is True
    assert rr_over.eviction_prob == pytest.approx(0.5, abs=1e-6)
    assert rr_over.eviction_cost_ms == pytest.approx(2.0, abs=1e-6)
    assert rr_over.eviction_benefit_ms == pytest.approx(1.0, abs=1e-6)

    # Case 3: end-to-end via evaluate_lane_format
    lane = _entries_lane()
    slow_timings = (
        PhaseTiming("decode", FP8_PAGE, "sparse_attn_2src_fp8_page", 2.00, 2.08,
                    native_kernel="sparse_attn_2src_native"),
    )
    v_rej = evaluate_lane_format(lane, FP8_PAGE, "cpu", exact=True, timings=slow_timings)
    assert v_rej.accept is False and v_rej.mode == "roofline"
    assert v_rej.needed_speedup_ms == pytest.approx(0.06, abs=1e-6)

    v_acc = evaluate_lane_format(
        lane, FP8_PAGE, "cpu", exact=True, timings=slow_timings,
        working_set_bytes=20 * GiB, native_capacity_bytes=12 * GiB,
        restore_ms=3.0, recompute_ms=10.0,
    )
    assert v_acc.accept is True and v_acc.mode == "roofline"


def test_worth_rule_safe_oom_invariant_tight_vs_roomy_reserves():
    # Tight B200-like reserve (4.33 GiB) vs 4.98 GiB eager peak -> unsafe (needs 5.73 GiB at 1.15x)
    v_b200 = worth_rule_safe(
        prompt_reserve_bytes=int(4.33 * GiB),
        eager_peak_bytes=int(4.98 * GiB),
        eager_delta_ms=0.8,
        saved_kv_bytes=int(3.2 * GiB),
        bytes_per_token=9400,
    )
    assert v_b200.oom_safe is False
    assert v_b200.safe is False
    assert bool(v_b200) is False
    assert v_b200.reserve_headroom_bytes < 0
    assert "unsafe" in v_b200.line()

    # Roomy B300-like reserve (12.0 GiB) vs 4.98 GiB eager peak -> safe
    v_b300 = worth_rule_safe(
        prompt_reserve_bytes=int(12.0 * GiB),
        eager_peak_bytes=int(4.98 * GiB),
        eager_delta_ms=0.8,
        saved_kv_bytes=int(3.2 * GiB),
        bytes_per_token=9400,
        kv_pool_bytes=int(64.0 * GiB),     # 5% KV share gained
        step_ms=40.0,                       # 2% step latency share lost
    )
    assert v_b300.oom_safe is True
    assert v_b300.worth_kv_gain is True
    assert v_b300.safe is True
    assert bool(v_b300) is True
    assert v_b300.saved_tokens == int(int(3.2 * GiB) // 9400)
    assert "safe" in v_b300.line()

    # OOM-safe but poor latency/KV economics -> rejected on worth_kv_gain
    v_bad_trade = worth_rule_safe(
        prompt_reserve_bytes=int(12.0 * GiB),
        eager_peak_bytes=int(4.98 * GiB),
        eager_delta_ms=4.0,                 # 10% latency loss
        saved_kv_bytes=int(1.0 * GiB),      # 1.56% KV gain
        bytes_per_token=9400,
        kv_pool_bytes=int(64.0 * GiB),
        step_ms=40.0,
    )
    assert v_bad_trade.oom_safe is True
    assert v_bad_trade.worth_kv_gain is False
    assert v_bad_trade.safe is False


def test_selector_memory_and_disk_cache_hits(tmp_path):
    lane = _index_lane()
    calls = {"score": 0, "gather": 0}

    def score_probe(ln, dev):
        calls["score"] += 1
        return (PhaseTiming("decode", MXFP4, "mx4_score", 1.0, 1.0),)

    def gather_probe(ln, dev):
        calls["gather"] += 1
        return (PhaseTiming("prefill", MXFP4, "mx4_gather", 0.5, 0.5),)

    probes = {
        ("index_score", MXFP4): score_probe,
        ("index_gather", MXFP4): gather_probe,
    }

    v1 = evaluate_lane_format(lane, MXFP4, "cpu", exact=True, probes=probes, cache_dir=tmp_path)
    assert v1.accept is True and v1.cached is False
    assert calls == {"score": 1, "gather": 1}

    # Second call hits in-memory cache
    v2 = evaluate_lane_format(lane, MXFP4, "cpu", exact=True, probes=probes, cache_dir=tmp_path)
    assert v2.accept is True and v2.cached is True
    assert calls == {"score": 1, "gather": 1}

    # Clear memory cache -> third call hits disk cache
    clear_selector_cache()
    v3 = evaluate_lane_format(lane, MXFP4, "cpu", exact=True, probes=probes, cache_dir=tmp_path)
    assert v3.accept is True and v3.cached is True
    assert v3.bytes_before == v1.bytes_before and v3.bytes_after == v1.bytes_after
    assert calls == {"score": 1, "gather": 1}

    # Different block_size changes lane_geom key -> cache miss
    v4 = evaluate_lane_format(
        lane, MXFP4, "cpu", exact=True, probes=probes, block_size=256, cache_dir=tmp_path,
    )
    assert v4.accept is True and v4.cached is False
    assert calls == {"score": 2, "gather": 2}


def test_analytical_select_env_override_disables_selector(monkeypatch):
    lane = _index_lane()
    calls = {"n": 0}

    def fast_probe(ln, dev):
        calls["n"] += 1
        return (PhaseTiming("decode", MXFP4, "mx4_score", 1.0, 0.99),)

    probes = {
        ("index_score", MXFP4): fast_probe,
        ("index_gather", MXFP4): fast_probe,
    }
    monkeypatch.setitem(KS._READERS, ("index_score", MXFP4), lambda dev: "")
    monkeypatch.setitem(KS._READERS, ("index_gather", MXFP4), lambda dev: "")

    assert analytical_select_enabled() is True
    monkeypatch.setenv("TND_KV_ANALYTICAL_SELECT", "0")
    assert analytical_select_enabled() is False

    # select_lane_format returns override without running probes
    v = select_lane_format(lane, MXFP4, "cpu", exact=True, probes=probes)
    assert v.accept is False and v.mode == "override" and calls["n"] == 0

    # decide_lane_storage falls back strictly to MEASURED_SAFE (which is empty)
    spec = CacheSpec("v4", (lane,))
    new_spec, ds = decide_lane_storage(spec, None, "cpu", assume_exact=True, probes=probes)
    assert new_spec.lane("index_keys").format == NATIVE
    assert ds[0].why.startswith("(d)") and "not measured safe" in ds[0].why
    assert calls["n"] == 0


def test_default_probes_registered_and_cpu_safe():
    for key in (
        ("index_score", MXFP4),
        ("index_gather", MXFP4),
        ("sparse_attn_page", FP8_PAGE),
        ("entries_gather", FP8_PAGE),
    ):
        fn = registered_phase_probe(*key)
        assert callable(fn), f"missing default probe for {key}"

    # Calling default probes on CPU returns unprobed cleanly (no CUDA crash)
    v = evaluate_lane_format(_index_lane(), MXFP4, "cpu", exact=True)
    assert v.accept is False and v.mode == "unprobed"


def test_selector_edge_cases_zero_baseline_nan_lambda_keys_and_device_scope(monkeypatch):
    lane = _index_lane()

    # Zero native baseline with positive compact time must not falsely Pareto-accept
    v_zero = evaluate_lane_format(
        lane, MXFP4, "cpu", exact=True,
        timings=(PhaseTiming("decode", MXFP4, "mx4_slow", 0.0, 0.03),),
    )
    assert v_zero.accept is False and v_zero.mode == "roofline"
    assert v_zero.step_delta_pct == float("inf")

    # Non-finite timings or worth_rule_safe inputs raise ValueError
    with pytest.raises(ValueError, match="finite"):
        PhaseTiming("decode", MXFP4, "bad", float("nan"), 1.0)
    with pytest.raises(ValueError, match="finite"):
        PhaseTiming("decode", MXFP4, "bad", 1.0, float("inf"))
    with pytest.raises(ValueError, match="finite"):
        worth_rule_safe(10 * GiB, 4 * GiB, float("nan"), GiB, 1024)
    with pytest.raises(ValueError, match="finite"):
        worth_rule_safe(10 * GiB, 4 * GiB, 0.5, GiB, float("nan"))

    # Two distinct lambdas on different lines must not collide in the verdict cache
    v_fast = evaluate_lane_format(
        lane, MXFP4, "cpu", exact=True,
        probes={
            ("index_score", MXFP4): lambda ln, dev: (PhaseTiming("decode", MXFP4, "ok", 1.0, 1.0),),
            ("index_gather", MXFP4): lambda ln, dev: (PhaseTiming("prefill", MXFP4, "ok", 0.5, 0.5),),
        },
    )
    v_cliff = evaluate_lane_format(
        lane, MXFP4, "cpu", exact=True,
        probes={
            ("index_score", MXFP4): lambda ln, dev: (PhaseTiming("decode", MXFP4, "slow", 1.0, 4.0),),
            ("index_gather", MXFP4): lambda ln, dev: (PhaseTiming("prefill", MXFP4, "ok", 0.5, 0.5),),
        },
    )
    assert v_fast.accept is True and v_fast.mode == "pareto"
    assert v_cliff.accept is False and v_cliff.mode == "cliff" and v_cliff.cached is False

    # Multi-GPU CUDA helpers must enter torch.cuda.device(dev) and synchronize(dev)
    entered: list = []
    synced: list = []

    class _DevCtx:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            entered.append(self.d)
            return self

        def __exit__(self, *_exc):
            return False

    class _FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            pass

        def elapsed_time(self, _other):
            return 0.42

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: _DevCtx(d))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: synced.append(d))
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)

    dev = KSEL._cuda_ready("cuda:1")
    assert dev == torch.device("cuda:1")
    ms = KSEL._cuda_median_ms(lambda: None, device=dev, warmup=1, iters=3)
    assert ms == pytest.approx(0.42)
    assert all(d == torch.device("cuda:1") for d in entered)
    assert len(entered) == 2 and synced and all(d == torch.device("cuda:1") for d in synced)


def test_no_public_literal_leaks():
    prep_path = _ROOT / "oss" / "prepare_public.py"
    checked = [
        _ROOT / "python" / "tnd" / "kv_selector.py",
        _ROOT / "python" / "tnd" / "kv_spec.py",
        _ROOT / "python" / "tnd" / "llm.py",
        _ROOT / "benchmarks" / "v4_entry_lane_agreement.py",
        _HERE / "test_kv_agnostic_selector.py",
    ]
    if prep_path.is_file():
        spec = importlib.util.spec_from_file_location("_tnd_prepare_public", prep_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        for path in checked:
            if path.is_file():
                hits = mod.literal_hits(path.read_text(encoding="utf-8"), "py")
                assert hits == [], f"literal_hits in {path.name}: {hits}"
    else:
        # Exported public tree omits oss/: verify runtime log lines stay clean prose.
        v = evaluate_lane_format(
            _index_lane(), MXFP4, "cpu", exact=True,
            timings=(PhaseTiming("decode", MXFP4, "mx4_score", 1.0, 1.0),),
        )
        assert "docs/" not in v.line() and "plan-" not in v.line()


def test_sparse_attn_page_probe_key_tracks_fi_decode_env():
    fn = KSEL._probe_sparse_attn_page_fp8
    k_on = KSEL._probe_id(fn, env={"TND_V4_FI_DECODE": "1", "TND_V4_FI_DECODE_FP8_PAGE": "1"})
    k_page_off = KSEL._probe_id(fn, env={"TND_V4_FI_DECODE": "1", "TND_V4_FI_DECODE_FP8_PAGE": "0"})
    k_fi_off = KSEL._probe_id(fn, env={"TND_V4_FI_DECODE": "0", "TND_V4_FI_DECODE_FP8_PAGE": "1"})
    assert len({k_on, k_page_off, k_fi_off}) == 3

    # Toggle env on a probe carrying a dynamic __selector_kernel_id__: no stale cache reuse.
    calls = []

    def dyn_probe(ln, dev, *, env=None):
        calls.append((env or {}).get("TND_V4_FI_DECODE_FP8_PAGE", "1"))
        if (env or {}).get("TND_V4_FI_DECODE_FP8_PAGE", "1") == "0":
            return (PhaseTiming("decode", FP8_PAGE, "sparse_attn_2src_fp8_page", 0.30, 0.70,
                                native_kernel="fi_sparse_decode_native"),)
        return (PhaseTiming("decode", FP8_PAGE, "fi_sparse_decode_fp8_page", 0.30, 0.30,
                            native_kernel="fi_sparse_decode_native"),)

    dyn_probe.__selector_kernel_id__ = KSEL._sparse_attn_page_fp8_kernel_id
    lane = _entries_lane()
    probes = {
        ("sparse_attn_page", FP8_PAGE): dyn_probe,
        ("entries_gather", FP8_PAGE): lambda ln, dev: (
            PhaseTiming("prefill", FP8_PAGE, "gather_workspace_fp8_page", 0.40, 0.40,
                        native_kernel="gather_workspace_native"),
        ),
    }
    v_on = evaluate_lane_format(
        lane, FP8_PAGE, "cpu", exact=True, probes=probes,
        env={"TND_V4_FI_DECODE_FP8_PAGE": "1"},
    )
    v_off = evaluate_lane_format(
        lane, FP8_PAGE, "cpu", exact=True, probes=probes,
        env={"TND_V4_FI_DECODE_FP8_PAGE": "0"},
    )
    assert v_on.accept is True and v_on.mode == "pareto" and v_on.cached is False
    assert v_off.accept is False and v_off.mode == "cliff" and v_off.cached is False
    assert calls == ["1", "0"]


def test_integrated_v4_flash_selector_and_state_planes_reach_3655_5_b_per_tok(monkeypatch):
    # Pure-Python V4-Flash geometry (3 ratio-0 layers, 21 CSA ratio-4, 20 HCA ratio-128).
    cfg = types.SimpleNamespace(
        model_type="deepseek_v4",
        head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        compress_ratios=[0] * 3 + [4] * 21 + [128] * 20,
    )
    monkeypatch.setenv("TND_V4_WINDOW_PLANES", "1")
    monkeypatch.setenv("TND_V4_MTP", "0")
    monkeypatch.setenv("TND_V4_WINDOW_FP8", "0")
    monkeypatch.setenv("TND_V4_INDEX_DG", "0")
    monkeypatch.delenv("TND_V4_STATE_PLANES", raising=False)

    bs, spec = resolve_config_block_size(cfg, None)
    assert bs == 128
    # Native storage with Track 2's default state planes: 6,880 B/tok.
    assert spec.bytes_per_block(bs) == 6_880 * 128

    # Register mock readers + Pareto probes: analytical selector accepts MXFP4 + FP8_PAGE
    # automatically with MEASURED_SAFE empty -> 3,655.5 B/tok (467,904 B/block).
    assert KS.MEASURED_SAFE == {}
    for key in (
        ("index_score", MXFP4), ("index_gather", MXFP4),
        ("sparse_attn_page", FP8_PAGE), ("entries_gather", FP8_PAGE),
    ):
        monkeypatch.setitem(KS._READERS, key, lambda dev: "")
    probes = {
        ("index_score", MXFP4): lambda ln, dev: (
            PhaseTiming("decode", MXFP4, "index_score_gathered_mxfp4", 0.50, 0.48),
        ),
        ("index_gather", MXFP4): lambda ln, dev: (
            PhaseTiming("prefill", MXFP4, "mx4_gather", 0.25, 0.25),
        ),
        ("sparse_attn_page", FP8_PAGE): lambda ln, dev: (
            PhaseTiming("decode", FP8_PAGE, "fi_sparse_decode_fp8_page", 0.30, 0.30,
                        native_kernel="fi_sparse_decode_native"),
            PhaseTiming("ragged", FP8_PAGE, "sparse_attn_2src_fp8_page", 0.50, 0.50),
        ),
        ("entries_gather", FP8_PAGE): lambda ln, dev: (
            PhaseTiming("prefill", FP8_PAGE, "gather_workspace_fp8_page", 0.40, 0.40),
        ),
    }
    decided_spec, decisions = decide_lane_storage(
        spec, None, "cpu", assume_exact=True, probes=probes, block_size=bs,
    )
    assert decided_spec.lane("index_keys").format == MXFP4
    assert all(
        decided_spec.lane(f"entries_r{r}").format == FP8_PAGE for r in (4, 128)
    )
    assert decided_spec.bytes_per_block(bs) == 467_904
    assert decided_spec.bytes_per_block(bs) / bs == pytest.approx(3655.5)
    assert any(d.lane == "index_keys" and d.verdict is not None for d in decisions)
    assert any(d.lane == "entries_r4" and d.verdict is not None for d in decisions)


def test_selector_reader_accuracy_fail_closed_and_clean_probe_tables(tmp_path, monkeypatch):
    # Clean probe table builders produce finite, bit-exact packed/native pairs on CPU
    mx_native, mx_packed = KSEL._make_mxfp4_probe_tables(
        "index_keys", n_blocks=10, epb=8, width=128, dtype=torch.bfloat16, device="cpu",
        tile_blocks=4,
    )
    assert bool(torch.isfinite(mx_native).all())
    b_ids = torch.arange(10, dtype=torch.long).repeat_interleave(8)
    e_ids = torch.arange(8, dtype=torch.long).repeat(10)
    assert torch.equal(mx_packed.load(0, b_ids, e_ids), mx_native)

    fp8_native, fp8_packed = KSEL._make_fp8_page_probe_tables(
        "entries_r4", n_blocks=10, epb=8, width=512, rope=64, dtype=torch.bfloat16, device="cpu",
        tile_blocks=4,
    )
    assert bool(torch.isfinite(fp8_native).all())
    assert torch.equal(fp8_packed.load(0, b_ids, e_ids), fp8_native)

    # check_reader_accuracy accepts matching outputs and rejects divergence / NaN / shape mismatch
    ref = torch.randn(4, 16, dtype=torch.bfloat16)
    assert KSEL.check_reader_accuracy(ref.clone(), ref, phase="decode", kernel_name="k") == 0.0
    bad = ref.clone()
    bad[0, 0] = bad[0, 0] + 1.0
    with pytest.raises(KSEL.ReaderAccuracyError, match="diverges"):
        KSEL.check_reader_accuracy(bad, ref, phase="decode", kernel_name="k")
    nan_t = ref.clone()
    nan_t[0, 0] = float("nan")
    with pytest.raises(KSEL.ReaderAccuracyError, match="non-finite"):
        KSEL.check_reader_accuracy(nan_t, ref, phase="decode", kernel_name="k")
    with pytest.raises(KSEL.ReaderAccuracyError, match="shape"):
        KSEL.check_reader_accuracy(ref[:2], ref, phase="decode", kernel_name="k")

    # Fast compact reader that raises ReaderAccuracyError fails closed to NATIVE
    lane = _entries_lane()

    def bad_reader_probe(ln, dev):
        KSEL.check_reader_accuracy(bad, ref, phase="decode", kernel_name="broken_fp8_reader")
        return (PhaseTiming("decode", FP8_PAGE, "broken_fp8_reader", 1.0, 0.5),)

    probes = {
        ("sparse_attn_page", FP8_PAGE): bad_reader_probe,
        ("entries_gather", FP8_PAGE): lambda ln, dev: (
            PhaseTiming("prefill", FP8_PAGE, "gather_ok", 0.5, 0.4),
        ),
    }
    # Named reduction tolerances exist and replace inline unexplained 2e-2 literals
    assert KSEL.REDUCTION_READER_RTOL == pytest.approx(2e-2)
    assert KSEL.REDUCTION_READER_ATOL == pytest.approx(2e-2)
    sel_src = (_ROOT / "python" / "tnd" / "kv_selector.py").read_text(encoding="utf-8")
    assert "rtol=2e-2" not in sel_src and "atol=2e-2" not in sel_src

    v_exc = evaluate_lane_format(lane, FP8_PAGE, "cpu", exact=True, probes=probes)
    assert v_exc.accept is False and v_exc.mode == "accuracy"
    assert "broken_fp8_reader" in v_exc.reason
    assert "cliff in" not in v_exc.line()

    # Fast PhaseTiming with accuracy_ok=False also fails closed before Pareto/cliff gates
    v_flag = evaluate_lane_format(
        lane, FP8_PAGE, "cpu", exact=True,
        timings=(
            PhaseTiming("decode", FP8_PAGE, "fast_but_wrong", 1.0, 0.5,
                        max_abs_err=0.75, accuracy_ok=False),
        ),
    )
    assert v_flag.accept is False and v_flag.mode == "accuracy"
    assert "fast_but_wrong" in v_flag.culprit and "0.75" in v_flag.reason
    flag_line = v_flag.line()
    assert "cliff in" not in flag_line
    assert "accuracy mismatch in decode" in flag_line

    # End-to-end decide_lane_storage keeps lane native on accuracy rejection
    monkeypatch.setitem(KS._READERS, ("sparse_attn_page", FP8_PAGE), lambda dev: "")
    monkeypatch.setitem(KS._READERS, ("entries_gather", FP8_PAGE), lambda dev: "")
    new_spec, ds = decide_lane_storage(
        CacheSpec("v4", (lane,)), None, "cpu", assume_exact=True, probes=probes,
    )
    assert new_spec.lane("entries_r4").format == NATIVE
    assert ds[0].why.startswith("(d) analytical selector rejected [accuracy]")

    # Cache schema version bumped to 2; schema-1 disk files are ignored
    assert KSEL._CACHE_SCHEMA_VERSION == 2
    good_probes = {
        ("index_score", MXFP4): lambda ln, dev: (
            PhaseTiming("decode", MXFP4, "mx4_ok", 1.0, 0.9, max_abs_err=0.001, accuracy_ok=True),
        ),
        ("index_gather", MXFP4): lambda ln, dev: (
            PhaseTiming("prefill", MXFP4, "mx4_g", 0.5, 0.5, max_abs_err=0.0, accuracy_ok=True),
        ),
    }
    idx_lane = _index_lane()
    v_fresh = evaluate_lane_format(
        idx_lane, MXFP4, "cpu", exact=True, probes=good_probes, cache_dir=tmp_path,
    )
    assert v_fresh.accept is True and v_fresh.timings[0].max_abs_err == pytest.approx(0.001)
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["schema"] == 2
    payload["schema"] = 1
    files[0].write_text(json.dumps(payload), encoding="utf-8")
    clear_selector_cache()
    v_reprobed = evaluate_lane_format(
        idx_lane, MXFP4, "cpu", exact=True, probes=good_probes, cache_dir=tmp_path,
    )
    assert v_reprobed.cached is False and v_reprobed.accept is True



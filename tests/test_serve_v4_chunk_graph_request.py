"""Which chunk-graph sizes `tnd.serve` asks the DeepSeek-V4 runner for, with
`TND_V4_CHUNK_GRAPHS` unset.

The runner reads an unset `TND_V4_CHUNK_GRAPHS` as on (the default since 2026-10-13).
`begin_auto_prefill_budget` used to read it as off, so `--max-prefill-tokens auto` with the
variable unset never asked for the 8,192/4,096/2,048-row chunk graphs. The runner then
captured its derived set up to the 2,048 pre-build budget, and auto mode stayed at 2,048.

Both now read `deepseek_v4_env.chunk_graphs_on`. `begin_auto_prefill_budget` runs before
the model is known, so `_apply_auto_config` drops the request on any model that is not V4.

Each case runs the two steps in serve order, `begin_auto_prefill_budget` then
`_apply_auto_config`, on the repo's config fixtures:

  * V4-Flash + `--max-prefill-tokens auto`: the request stands;
  * V4-Flash with no flag: V4's fixed 16,384 default turns auto mode off and drops it;
  * V4.1 and a dense model: dropped, the V4 runner never runs.

CPU only: the device, the checkpoint size and the HF config are stubbed.

    PYTHONPATH=python python3 -m pytest tests/test_serve_v4_chunk_graph_request.py -v
"""
import argparse
import json
import os
import types

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
serve = pytest.importorskip("tnd.serve")

_HERE = os.path.dirname(os.path.abspath(__file__))
_FLASH = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")
_V41 = os.path.join(_HERE, "fixtures", "deepseek_v41", "config.json")
B300 = {"name": "NVIDIA B300", "cc": "10.3", "vram_gb": 287.4, "bandwidth_gbs": 8000.0,
        "sms": 148}
GiB = 1024 ** 3
ROWS = "TND_V4_CHUNK_GRAPH_ROWS"
# Everything either step reads or writes in os.environ.
ENV = (ROWS, "TND_V4_CHUNK_GRAPHS", "TND_MAX_PREFILL_TOKENS", "TND_PREFILL_CHUNK_BUCKETS",
       "TND_V4_WINDOW_PLANES", "TND_V4_WINDOW_PLANES_CACHED", "TND_WINDOW_PLANES",
       "TND_V4_MTP", "TND_V4_WINDOW_FP8", "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE",
       "TND_OVERLAP_MODE", "TND_V41_WINDOW_PLANES", "TND_V41_WINDOW_PLANES_CACHED",
       "TND_V41_ENGRAM_OFFLOAD", "TND_EP_LOAD_STATS", "TND_V41_ONE_FORWARD")


def _args(model, flag):
    return argparse.Namespace(
        model=model, model_revision=None, trust_remote_code=False, expected_seq_len=0,
        expected_sessions=0, max_num_seqs=64, max_prefill_tokens=flag,
        max_num_batched_tokens=8192, quantization=None, gpu_memory_utilization=0.9,
        block_size=None, max_blocks_per_seq=None, expert_parallel_size=1,
        tensor_parallel_size=1)


@pytest.fixture
def clean_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    for k, _d, _ in getattr(serve, "_V4_TP_KNOBS", ()):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(serve, "_device_profile", lambda: dict(B300))
    # V4.1's budget would otherwise hold back its decode-graph pools; not what this tests.
    monkeypatch.setenv("TND_V41_DECODE_GRAPHS", "0")
    yield monkeypatch
    for k in ENV:            # both steps write straight into os.environ
        os.environ.pop(k, None)


@pytest.fixture
def flash(clean_env):
    with open(_FLASH) as fh:
        raw = json.load(fh)
    clean_env.setattr(serve, "_v41_hf_config",
                      lambda model, revision=None: types.SimpleNamespace(**raw))
    clean_env.setattr(serve, "_read_config_json", lambda model, revision=None: raw)
    clean_env.setattr(serve, "_checkpoint_weight_bytes",
                      lambda model, revision, ep=1: int(148.65 * GiB))
    import tnd.kv_cache
    clean_env.setattr(tnd.kv_cache, "rdma_enabled", lambda: False)
    return clean_env


@pytest.fixture
def v41(clean_env):
    from tnd.models.deepseek_v41_serve import hf_config_for
    with open(_V41) as fh:
        raw = json.load(fh)
    clean_env.setattr(serve, "_v41_hf_config",
                      lambda model, revision=None: hf_config_for(raw, model))
    return clean_env


@pytest.fixture
def dense(clean_env):
    # Qwen2.5-7B's shape, the dense case `test_serve_max_num_seqs_auto.py` uses.
    clean_env.setattr(serve, "_v41_hf_config", lambda model, revision=None: None)
    clean_env.setattr(serve, "_estimate_pool_tokens", lambda *a, **k: 900_000)
    import transformers
    clean_env.setattr(transformers.AutoConfig, "from_pretrained",
                      lambda *a, **k: types.SimpleNamespace(
                          num_hidden_layers=28, num_key_value_heads=4,
                          num_attention_heads=28, hidden_size=3584,
                          intermediate_size=18944, vocab_size=152064))
    return clean_env


def _serve_order(args):
    """The two steps as `tnd.serve.main` runs them."""
    serve.begin_auto_prefill_budget(args)
    asked = os.environ.get(ROWS)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    return asked


def test_v4_auto_asks_for_the_auto_sizes_with_the_variable_unset(flash):
    args = _args("deepseek-ai/DeepSeek-V4-Flash", serve.AUTO_PREFILL_BUDGET)
    assert _serve_order(args) == "8192,4096,2048"
    assert os.environ.get(ROWS) == "8192,4096,2048", "V4 keeps the request"
    assert args.auto_chunk_graph_rows and args.auto_prefill_budget


def test_v4_with_no_flag_keeps_its_fixed_budget_and_no_request(flash):
    args = _args("deepseek-ai/DeepSeek-V4-Flash", None)
    assert _serve_order(args) == "8192,4096,2048", "asked before the model is known"
    assert ROWS not in os.environ, "V4's own default turns auto mode off"
    assert not args.auto_prefill_budget


def test_v4_with_chunk_graphs_off_asks_for_nothing(flash):
    flash.setenv("TND_V4_CHUNK_GRAPHS", "0")
    args = _args("deepseek-ai/DeepSeek-V4-Flash", serve.AUTO_PREFILL_BUDGET)
    assert _serve_order(args) is None
    assert ROWS not in os.environ


def test_v41_drops_the_request(v41):
    args = _args("v41-fixture", serve.AUTO_PREFILL_BUDGET)
    assert _serve_order(args) == "8192,4096,2048"
    assert ROWS not in os.environ, "only the V4 runner reads it"
    assert not args.auto_chunk_graph_rows


def test_a_dense_model_with_no_flag_drops_the_request(dense):
    args = _args("Qwen/Qwen2.5-7B-Instruct", None)
    args.quantization = "skip"            # non-None: skip the quant branch
    assert _serve_order(args) == "8192,4096,2048"
    assert ROWS not in os.environ, "only the V4 runner reads it"
    assert not args.auto_chunk_graph_rows

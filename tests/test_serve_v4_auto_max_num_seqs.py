"""`--auto-config` sizes DeepSeek-V4's `max_num_seqs` from measured quantities, not a dense guess.

The dense estimate priced V4-Flash at ~25 GB of weights (it has no term for the 256 routed
experts; the checkpoint holds 148.65 GiB) and 88,064 B of KV per token, guessed a 2,627,477-token
pool where a one-GPU replica got 945,920, and chose max_num_seqs 1,024: above the top decode
graph (128), so batches of 129+ rows padded to a 1,024-row graph or ran eager, and under the EP
convoy every 1-token forward padded its dispatch to 1,024 rows.

    PYTHONPATH=python python3 -m pytest tests/test_serve_v4_auto_max_num_seqs.py -v
"""
import argparse
import json
import os
import struct
import sys
import types

import pytest

pytest.importorskip("torch")
serve = pytest.importorskip("tnd.serve")
# No `transformers` import: the config comes through TND's own seam,
# `serve._v41_hf_config` (patched in the `flash` fixture below), so this file
# runs on the GPU-free job, which installs pytest, numpy and cpu torch only.
# The module-level `importorskip("transformers")` that stood here imported a
# dependency no test in this file uses, and a skip fails `CORE_TESTS.txt`.

_HERE = os.path.dirname(os.path.abspath(__file__))
_FLASH = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")
B300 = {"name": "NVIDIA B300", "cc": "10.3", "vram_gb": 287.4, "bandwidth_gbs": 8000.0, "sms": 148}
H100 = {"name": "NVIDIA H100", "cc": "9.0", "vram_gb": 85.0, "bandwidth_gbs": 3350.0, "sms": 132}
GiB = 1024 ** 3
# V4-Flash checkpoint 60d8d70, from its 46 safetensors headers (2026-10-15):
# 8.40 GiB replicated, 140.25 GiB routed experts, 3.35 GiB of them MTP-only.
DENSE_B, EXPERTS_B = int(8.40 * GiB), int(140.25 * GiB)


def _hdr(**sizes):
    """A safetensors header: tensor name -> byte range of that size."""
    out, off = {"__metadata__": {"format": "pt"}}, 0
    for name, n in sizes.items():
        out[name.replace("__", ".")] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    return out


def test_experts_split_over_ep_and_the_rest_is_replicated():
    h = [_hdr(**{"layers__0__attn__wq__weight": 100, "layers__0__ffn__experts__0__w1__weight": 400}),
         _hdr(**{"layers__0__ffn__experts__1__w1__scale": 400, "embed__weight": 50})]
    assert serve._weight_bytes_per_gpu(h, 1) == 950
    assert serve._weight_bytes_per_gpu(h, 4) == 150 + 800 // 4


def test_mtp_tensors_count_only_when_mtp_loads():
    h = [_hdr(**{"mtp__0__ffn__experts__0__w1__weight": 64, "head__weight": 8})]
    assert serve._weight_bytes_per_gpu(h, 1) == 8
    assert serve._weight_bytes_per_gpu(h, 1, include_mtp=True) == 72


def test_checkpoint_bytes_come_from_the_headers_of_files_on_disk(tmp_path):
    for i, sizes in enumerate(({"a__weight": 10, "x__experts__3__w2__weight": 40},
                               {"b__weight": 6})):
        header = json.dumps(_hdr(**sizes)).encode()
        data = b"\0" * sum(sizes.values())
        (tmp_path / f"model-0000{i}.safetensors").write_bytes(
            struct.pack("<Q", len(header)) + header + data)
    assert serve._checkpoint_weight_bytes(str(tmp_path), None, 1) == 56
    assert serve._checkpoint_weight_bytes(str(tmp_path), None, 4) == 16 + 40 // 4
    assert serve._checkpoint_weight_bytes(str(tmp_path / "missing"), None, 1) is None


def test_the_cap_lands_on_a_graph_bucket():
    assert [serve._graph_bucket_at_most(n) for n in (0, 1, 3, 100, 128, 772)] == [1, 1, 2, 64, 128, 128]


def test_config_kv_bytes_equal_the_models_own():
    """One definition: the config-only number auto-config uses before the model exists is the
    number the runner sizes the block pool from once it does.

    Both sides must be in the same mode to be comparable. `v4_kv_bytes_per_block_from_config`
    prices a SERVER, whose HCA accumulators are per request in `V4PagedCompressor.ring_slots`
    and so sit outside the block pool (`hca_state_in_blocks=False`). The model prices them in
    the blocks until the engine tells it how many request slots exist, which is what
    `set_spec_slot_space` does on the serving path. Without that call the model is a rig and
    legitimately costs more per block -- 44,480 against 44,096 on this fixture, the 384 B of
    HCA state. This test compared the two modes until 2026-11-16 and read the difference as a
    defect; it had been failing on `develop` and on `pre-develop`, where nothing ran it.
    """
    import torch
    sys.path.insert(0, _HERE)
    from test_v4_decode_indexer import BS, CFG
    from tnd.models.deepseek_v4_runner import V4ForCausalLM, v4_kv_bytes_per_block_from_config
    cfg = types.SimpleNamespace(**CFG)
    m = V4ForCausalLM(cfg, max_seq_len=512, dtype=torch.float32)

    rig = m.kv_bytes_per_block(BS)           # no slots yet: HCA state in the blocks
    m.set_spec_slot_space(8)                 # what the engine tells it on a serving start
    served = m.kv_bytes_per_block(BS)
    assert v4_kv_bytes_per_block_from_config(cfg, BS) == served > 0
    # The rig pays for the same state a second time, inside the blocks. Pinning the sign
    # keeps the two modes from silently swapping places.
    assert rig > served
    from tnd.models.deepseek_v4_runner import v4_cache_spec_from_config
    assert v4_cache_spec_from_config(cfg, BS) == m.kv_cache_spec(BS)


def _flash_args(**kw):
    base = dict(model="deepseek-ai/DeepSeek-V4-Flash", model_revision=None,
                trust_remote_code=False, expected_seq_len=0, max_num_seqs=64,
                max_prefill_tokens=None, quantization=None, gpu_memory_utilization=0.9,
                block_size=None, expert_parallel_size=1, tensor_parallel_size=1)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def flash(monkeypatch):
    with open(_FLASH) as fh:
        raw = json.load(fh)
    hf = types.SimpleNamespace(**raw)          # auto-config reads attributes only
    monkeypatch.setattr(serve, "_v41_hf_config", lambda model, revision=None: hf)
    monkeypatch.delenv("TND_MAX_PREFILL_TOKENS", raising=False)
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    monkeypatch.delenv("TND_TP_WORLD_SIZE", raising=False)
    for _k, _d, _ in serve._V4_TP_KNOBS:
        monkeypatch.delenv(_k, raising=False)
    monkeypatch.delenv("TND_V4_MTP", raising=False)
    # Clean env so auto-config's window-plane + state-plane defaults (6,880 B/token) apply
    # and never leak `TND_V4_WINDOW_PLANES` into later test modules.
    from tnd.models import deepseek_v4_paged_window as _pw
    monkeypatch.delenv("TND_V4_WINDOW_PLANES", raising=False)
    monkeypatch.delenv(_pw.STATE_PLANES_ENV, raising=False)
    yield monkeypatch
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)
    os.environ.pop("TND_V4_WINDOW_PLANES", None)


def _ckpt(monkeypatch):
    """Per-GPU bytes of the real V4-Flash checkpoint, as the header reader returns them."""
    monkeypatch.setattr(serve, "_checkpoint_weight_bytes",
                        lambda model, revision, ep=1: DENSE_B + EXPERTS_B // max(1, ep))


def test_v4_flash_on_b300_gets_the_top_decode_graph_not_1024(flash):
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    _ckpt(flash)
    args = _flash_args()
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs == 128


def test_ep_ranks_see_their_expert_shard(flash):
    """EP through either switch: the flag or the env the bench harness sets per rank."""
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    seen = []
    flash.setattr(serve, "_checkpoint_weight_bytes",
                  lambda model, revision, ep=1: seen.append(ep) or DENSE_B + EXPERTS_B // ep)
    serve._apply_auto_config(_flash_args(expert_parallel_size=4), explicit_max_num_seqs=False)
    flash.setenv("TND_EP_WORLD_SIZE", "8")
    args = _flash_args()
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert seen == [4, 8]
    assert args.max_num_seqs == 128


def test_a_card_the_pool_cannot_fill_gets_a_smaller_bucket(flash):
    """EP8 on 85 GB cards: 25.9 GiB of weights per GPU leaves a pool of ~5.44M tokens at
    6,880 B/token (state on planes). That fits 128 rows of 32k tokens (165 fit) but fewer
    than 128 rows of 64k tokens (82 fit), and under `TND_V4_STATE_PLANES=0` (9,400 B/token)
    fewer than 128 rows of 32k; the cap is the largest bucket it does hold, never an odd number."""
    flash.setattr(serve, "_device_profile", lambda: dict(H100))
    _ckpt(flash)
    args = _flash_args(expert_parallel_size=8, expected_seq_len=65536)
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs in (1, 2, 4, 8, 16, 32, 64)
    flash.setenv("TND_V4_STATE_PLANES", "0")
    args_off = _flash_args(expert_parallel_size=8, expected_seq_len=32768)
    serve._apply_auto_config(args_off, explicit_max_num_seqs=False)
    assert args_off.max_num_seqs in (1, 2, 4, 8, 16, 32, 64)


def test_no_checkpoint_on_disk_keeps_the_top_decode_graph(flash):
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    flash.setattr(serve, "_checkpoint_weight_bytes", lambda model, revision, ep=1: None)
    args = _flash_args()
    serve._apply_auto_config(args, explicit_max_num_seqs=False)
    assert args.max_num_seqs == 128


def test_an_explicit_row_cap_still_wins(flash):
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    _ckpt(flash)
    args = _flash_args(max_num_seqs=32)
    serve._apply_auto_config(args, explicit_max_num_seqs=True)
    assert args.max_num_seqs == 32


def test_tp_ranks_see_their_expert_shard_too(flash):
    """V4 index-shards its routed experts over the TP ranks exactly as EP does
    (`tnd.config.v4_tp_shard`), and `V4MoE` refuses the two together. Before
    2026-10-27 auto-config passed only the EP world, so a TP=4 run priced all
    256 routed experts onto every GPU -- 140.25 GiB of V4-Flash's 148.65 counted
    four times over -- and asked for far fewer rows than the rank can hold."""
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    seen = []
    flash.setattr(serve, "_checkpoint_weight_bytes",
                  lambda model, revision, ep=1: seen.append(ep) or DENSE_B + EXPERTS_B // ep)
    serve._apply_auto_config(_flash_args(tensor_parallel_size=4), explicit_max_num_seqs=False)
    flash.setenv("TND_TP_WORLD_SIZE", "8")
    serve._apply_auto_config(_flash_args(), explicit_max_num_seqs=False)
    assert seen == [4, 8]


def test_the_larger_of_the_two_worlds_prices_the_experts(flash):
    """One shard count serves both switches; the layer never splits twice."""
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    seen = []
    flash.setattr(serve, "_checkpoint_weight_bytes",
                  lambda model, revision, ep=1: seen.append(ep) or DENSE_B + EXPERTS_B // ep)
    serve._apply_auto_config(_flash_args(expert_parallel_size=4, tensor_parallel_size=1),
                             explicit_max_num_seqs=False)
    serve._apply_auto_config(_flash_args(expert_parallel_size=1, tensor_parallel_size=4),
                             explicit_max_num_seqs=False)
    assert seen == [4, 4]


def test_tp_knobs_are_logged_and_an_override_warns(flash, caplog):
    """A TP run says which measured defaults it keeps, and warns when one was changed:
    auto-config sets none of them, so a silent change is the defect this catches."""
    import logging
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    _ckpt(flash)
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        serve._apply_auto_config(_flash_args(tensor_parallel_size=4), explicit_max_num_seqs=False)
    kept = [r for r in caplog.records if "keeps its measured defaults" in r.message]
    assert kept and "TND_V4_TP_DECODE_SP=0" in kept[0].getMessage()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                and "changed from the measured default" in r.message]

    caplog.clear()
    flash.setenv("TND_V4_TP_DPA", "1")
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        serve._apply_auto_config(_flash_args(tensor_parallel_size=4), explicit_max_num_seqs=False)
    warned = [r for r in caplog.records if "changed from the measured default" in r.message]
    assert warned and "TND_V4_TP_DPA=1" in warned[0].getMessage()


def test_one_gpu_says_nothing_about_tp(flash, caplog):
    import logging
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    _ckpt(flash)
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        serve._apply_auto_config(_flash_args(), explicit_max_num_seqs=False)
    assert not [r for r in caplog.records if "measured defaults" in r.message]


def test_an_explicit_value_that_matches_the_default_is_not_an_override(flash, caplog):
    """`TND_V4_TP_DPA=0` is the default spelled out, so it does not warn.
    `TND_PREFILL_ITL_TARGET_MS=0` is not: unset, the serve loop derives a target for the
    depth cap, and 0 turns it off, so it warns as an override."""
    import logging
    flash.setattr(serve, "_device_profile", lambda: dict(B300))
    _ckpt(flash)
    flash.setenv("TND_V4_TP_DPA", "0")
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        serve._apply_auto_config(_flash_args(tensor_parallel_size=4), explicit_max_num_seqs=False)
    assert not [r for r in caplog.records if "changed from the measured default" in r.message]
    kept = [r for r in caplog.records if "keeps its measured defaults" in r.message]
    assert kept and "TND_V4_TP_DPA=0" in kept[0].getMessage()

    caplog.clear()
    flash.setenv("TND_PREFILL_ITL_TARGET_MS", "0")
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        serve._apply_auto_config(_flash_args(tensor_parallel_size=4), explicit_max_num_seqs=False)
    warned = [r for r in caplog.records if "changed from the measured default" in r.message]
    assert warned and "TND_PREFILL_ITL_TARGET_MS=0" in warned[0].getMessage()

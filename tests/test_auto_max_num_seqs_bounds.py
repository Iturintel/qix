"""`max_num_seqs` is bounded by what the box actually provides.

Three bounds, all observed: the KV pool the model and card really produced,
the largest CUDA-graph bucket that really captured, and the CSR kernel limit.
The pool term is the model-and-hardware signal — Qwen2.5-14B and Qwen2.5-7B
derive different caps on the same H100 because their KV geometry differs.

GPU-free: `_resolve_max_num_seqs` is arithmetic over integers.
"""
import argparse

import pytest

serve = pytest.importorskip("tnd.serve")


def _args(expected_seq_len=1225, max_num_seqs=64):
    return argparse.Namespace(
        expected_seq_len=expected_seq_len, max_num_seqs=max_num_seqs,
    )


# Measured 2026-08-12 on H100 80GB, recorded in
# docs/model_runner/evidence/2026-08-12-h100-versus-scaling/README.md.
H100_14B_POOL_TOKENS = 170892   # -> 139 sustainable rows at 1225 tok/seq
H100_7B_POOL_TOKENS = 884140    # -> 721 sustainable rows


def test_pool_is_the_model_and_hardware_term():
    """Same card, two models, two caps — from the real pool, not a constant."""
    cap_14b = serve._resolve_max_num_seqs(
        _args(), H100_14B_POOL_TOKENS, auto=True, captured_max=1024)
    cap_7b = serve._resolve_max_num_seqs(
        _args(), H100_7B_POOL_TOKENS, auto=True, captured_max=1024)

    assert cap_14b == 139, cap_14b
    assert cap_7b == 721, cap_7b
    # 14B peaks at concurrency 128 in the measured scan and loses throughput at
    # 256; its derived cap must land near the peak, not above it.
    assert cap_14b < 256


def test_captured_bucket_caps_the_derived_value():
    """A cap above the largest captured bucket makes decode run eager."""
    cap = serve._resolve_max_num_seqs(
        _args(), H100_7B_POOL_TOKENS, auto=True, captured_max=256)
    assert cap == 256, cap


def test_zero_captured_max_does_not_clamp():
    """No runner to ask (graphs off / warmup skipped) -> bound not applied."""
    cap = serve._resolve_max_num_seqs(
        _args(), H100_7B_POOL_TOKENS, auto=True, captured_max=0)
    assert cap == 721, cap


def test_csr_kernel_limit_is_the_backstop():
    """A pool that sustains more rows than the CSR kernel handles is clamped."""
    huge = 1225 * 5000
    cap = serve._resolve_max_num_seqs(
        _args(), huge, auto=True, captured_max=0)
    assert cap == serve._MAX_SUPPORTED_ROWS == 1024, cap


def test_explicit_warning_reads_the_captured_bucket(caplog):
    """The explicit-flag warning must compare against what captured."""
    # Requested 256, bucket 256 captured fine -> no bucket warning.
    caplog.clear()
    serve._resolve_max_num_seqs(
        _args(max_num_seqs=256), H100_7B_POOL_TOKENS,
        auto=False, captured_max=256)
    assert "run EAGER" not in caplog.text

    # Requested 256, only 128 captured -> warn, and say it is an observation.
    caplog.clear()
    serve._resolve_max_num_seqs(
        _args(max_num_seqs=256), H100_7B_POOL_TOKENS,
        auto=False, captured_max=128)
    assert "run EAGER" in caplog.text
    assert "largest captured CUDA-graph" in caplog.text


def test_decode_graph_top_bucket_pays_for_itself_in_kv():
    """A pool that holds 200 rows gets a 256-row top bucket only when the graph memory above the
    128-row family (6,358 MiB measured at 128 rows, scaled by rows) costs fewer rows of KV than
    the 72 rows the bucket adds. A pool of <= 128 rows keeps 128; the CSR limit caps the top."""
    from tnd.cuda_graph import decode_graph_top_bucket
    g128, MiB = serve._V4_DECODE_GRAPH_BYTES_AT_128, 1024 ** 2
    ceil = serve._MAX_SUPPORTED_ROWS
    # 167k-token coding sessions at ~10 KiB/token: ~1.6 GiB of KV per row, 6,358 MiB is ~4 rows.
    top, extra, why = decode_graph_top_bucket(200, 167_000 * 10_360, g128, ceiling=ceil)
    assert (top, extra) == (256, g128), why
    # 1,225-token rows at 10 MiB each: the same graphs displace ~636 rows, more than 72.
    top, extra, why = decode_graph_top_bucket(200, 10 * MiB, g128, ceiling=ceil)
    assert (top, extra) == (128, 0) and "capped at 128" in why, why
    # 600 rows at 60 MiB: 1,024 does not pay (742 rows displaced, 472 added), 512 does (318, 384).
    assert decode_graph_top_bucket(600, 60 * MiB, g128, ceiling=ceil)[0] == 512
    assert decode_graph_top_bucket(128, 10**12, g128, ceiling=ceil)[0] == 128
    assert decode_graph_top_bucket(5000, 10**12, g128, ceiling=ceil)[0] == ceil == 1024


def test_auto_config_cap_lowers_to_the_captured_top(caplog):
    """An auto-config cap above the top captured bucket is lowered to it; an operator's is kept.

    Seen 2026-11-23, Qwen3-30B-A3B on 1x H200 (runs 20261123161944, 20261123205820): auto-config
    chose 1,024, only buckets up to 128 captured, and every larger decode batch ran eager."""
    import logging
    caplog.set_level(logging.INFO, logger=serve.logger.name)
    cap = serve._resolve_max_num_seqs(
        _args(max_num_seqs=1024), H100_7B_POOL_TOKENS,
        auto=False, captured_max=128, explicit=False)
    assert cap == 128, cap
    assert "auto-config: max_num_seqs=128 (lowered from 1024" in caplog.text
    assert "did not capture" in caplog.text

    cap = serve._resolve_max_num_seqs(
        _args(max_num_seqs=1024), H100_7B_POOL_TOKENS,
        auto=False, captured_max=128, explicit=True)
    assert cap == 1024, cap

    # The chunk auto-config chose with 1,024 rows (1,024 tokens) is recomputed for 128 rows on a
    # high-bandwidth card (512); a chunk auto-config did not choose is kept.
    import os
    args = _args(max_num_seqs=1024)
    args.max_prefill_tokens = 1024
    args._auto_chunk_bandwidth_gbs = serve._BW_QUANT_THRESHOLD_GBS + 1
    old_env = os.environ.get("TND_MAX_PREFILL_TOKENS")
    try:
        serve._resolve_max_num_seqs(args, H100_7B_POOL_TOKENS, auto=False, captured_max=128,
                                    explicit=False)
        assert args.max_prefill_tokens == 512, args.max_prefill_tokens
        assert os.environ["TND_MAX_PREFILL_TOKENS"] == "512"
        assert "auto-config: max_prefill_tokens=512 (recomputed for max_num_seqs=128" in caplog.text
    finally:
        if old_env is None:
            os.environ.pop("TND_MAX_PREFILL_TOKENS", None)
        else:
            os.environ["TND_MAX_PREFILL_TOKENS"] = old_env
    kept = _args(max_num_seqs=1024)
    kept.max_prefill_tokens = 1024
    serve._resolve_max_num_seqs(kept, H100_7B_POOL_TOKENS, auto=False, captured_max=128,
                                explicit=False)
    assert kept.max_prefill_tokens == 1024

def test_decode_graph_ladder_adds_buckets_above_128():
    """Qwen3-30B-A3B on 1x H200 (run 20261122230113): top rung 665, 96 KiB of KV per token at
    1,225 tokens per row, and 468 MiB recorded by the 1..128 family. Each midpoint split pays
    until the gaps are 67 rows wide, so a 129-row batch replays 195 rows, not 665."""
    from tnd.cuda_graph import decode_graph_ladder
    MiB = 1024 ** 2
    ladder, extra, why = decode_graph_ladder(665, 98304 * 1225, 468 * MiB, 255)
    assert ladder == (195, 262, 329, 396, 463, 530), why
    assert extra == int(468 * MiB / 255 * sum(ladder))
    assert "UNMEASURED" in why and "396 (saves 134.25" in why


def test_decode_graph_fill_below_splits_the_default_gaps_where_padding_costs_more():
    """Same Qwen3 H200 inputs: between the default rungs the 64..128 gap splits at 96, 80 and
    112, the 32..64 gap at 48 and the 16..32 gap at 24, so 65 rows replay 80 rows, not 128.
    With 16-token rows (1.5 MiB of KV each) no graph pays, and unknown inputs add nothing."""
    from tnd.cuda_graph import decode_graph_fill_below
    MiB = 1024 ** 2
    rungs = (1, 2, 4, 8, 16, 32, 64, 128)
    fill, extra, why = decode_graph_fill_below(rungs, 98304 * 1225, 468 * MiB, 255)
    assert fill == (24, 48, 80, 96, 112), why
    assert extra == int(468 * MiB / 255 * sum(fill)) and "UNMEASURED" in why
    assert decode_graph_fill_below(rungs, 98304 * 16, 468 * MiB, 255)[0] == ()
    assert decode_graph_fill_below(rungs, 0, 468 * MiB, 255)[0] == ()


def test_decode_graph_ladder_adds_none_when_graphs_cost_more_kv_than_padding():
    """Rows of 16 tokens hold 1.5 MiB of KV: one 396-row graph displaces ~485 rows, more than
    the 134 padded rows per step it saves, so the ladder stays [..128, top]. Unknown inputs add
    nothing either."""
    from tnd.cuda_graph import decode_graph_ladder
    MiB = 1024 ** 2
    ladder, extra, why = decode_graph_ladder(665, 98304 * 16, 468 * MiB, 255)
    assert (ladder, extra) == ((), 0) and "no bucket between 128 and 665 pays" in why, why
    assert decode_graph_ladder(665, 0, 468 * MiB, 255)[0] == ()
    assert decode_graph_ladder(129, 98304 * 1225, 468 * MiB, 255)[0] == ()

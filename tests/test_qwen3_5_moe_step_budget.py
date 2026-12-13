"""The start-up mixed-route pricer's memory budget for Qwen3.6-35B-A3B, on a CPU.

`GenerationModelRunner.price_mixed_routes` runs dummy mixed steps after the KV pool has grown.
On 1x H100 NVL held to 80 GB (113 rows, 6.84 GiB of linear-attention state, a 272,576-token
pool, 2026-12-08) its first walk chunk ran out of memory with 12 MiB free and the whole price
fell back. The pricer now asks the model what a step needs (`step_transient_bytes`: the
linear-attention state each row gathers, the 256-expert grouped-GEMM workspace) and runs only
what fits in free memory (`mixed_route.walk_rows`, `mixed_route.shape_bytes`).

The config is Qwen/Qwen3.6-35B-A3B's text config (plan §1); nothing is loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd import mixed_route as mr  # noqa: E402
from tnd.models.qwen3_5_moe import (  # noqa: E402
    linear_state_bytes_per_request, step_transient_bytes)

MIB = 1 << 20
Q36 = SimpleNamespace(
    model_type="qwen3_5_moe_text", num_hidden_layers=40,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
    hidden_size=2048, vocab_size=248320, num_attention_heads=16, num_key_value_heads=2,
    head_dim=256, linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
    linear_num_key_heads=16, linear_num_value_heads=32, num_experts=256, num_experts_per_tok=8,
    moe_intermediate_size=512, shared_expert_intermediate_size=512)
BM = 64        # the grouped GEMM's row tile for large M (`fused_moe_triton._static_default_config`)


def step_bytes(d, lens, cont):
    return step_transient_bytes(Q36, decode_rows=d, prefill_lens=lens, continuing_prefills=cont,
                                moe_block_m=BM)["total"]


def test_the_count_holds_the_linear_state_and_the_expert_workspace():
    # one slot: 30 x (conv window 8,192 x 4 x 2 B + recurrent 32 x 128 x 128 x 4 B + 4 B)
    per_slot = linear_state_bytes_per_request(Q36)
    assert per_slot == 30 * (8192 * 4 * 2 + 32 * 128 * 128 * 4 + 4) == 64_880_760
    # 113 decode rows gather their recurrent state: 3 live copies of 2 MiB a row, per layer
    dec = step_transient_bytes(Q36, decode_rows=113, moe_block_m=BM)
    assert dec["linear_decode"] >= 3 * 113 * 2 * MIB
    assert dec["total"] >= dec["linear"] > 3 * 113 * 2 * MIB
    # the experts: T x top-8 x (2I + I + H) bf16 caches, and the aligner pads 256 x (tile - 1)
    pre = step_transient_bytes(Q36, decode_rows=0, prefill_lens=[512], moe_block_m=BM)
    assert pre["moe"] >= 512 * 8 * (1024 + 512 + 2048) * 2 + 2 * 256 * (BM - 1) * 4
    tile1 = step_transient_bytes(Q36, decode_rows=0, prefill_lens=[512], moe_block_m=1)["moe"]
    assert pre["moe"] - tile1 == 2 * 256 * (BM - 1) * 4
    # a prompt row from position > 0 copies its slot's state first (`LinearStateStore.save`)
    cont = step_transient_bytes(Q36, decode_rows=0, prefill_lens=[512], continuing_prefills=1,
                                moe_block_m=BM)
    assert cont["total"] - pre["total"] == cont["saved"] == per_slot
    # the layers run one after another: the total is the stream, the save and the largest phase
    assert cont["total"] == cont["saved"] + cont["stream"] + max(
        cont["linear"], cont["full"], cont["moe"], cont["logits"])


def test_a_dummy_step_is_split_into_its_rows():
    assert mr.shape_parts(2032, 512, 32) == (32, [512], 1)      # a later chunk from 1,520
    assert mr.shape_parts(512, 512, 8) == (8, [512], 0)         # a whole prompt from 0
    assert mr.shape_parts(4096, 16384, 2) == (2, [4096] * 4, 0)  # fresh prompts of at most C
    got = mr.shape_bytes(step_bytes, 2032, 512, 112)
    # split: the two forwards are live together on two streams
    assert got["split"] == step_bytes(112, [], 0) + step_bytes(0, [512], 1)
    assert got["whole"] == step_bytes(112, [512], 1)
    # timed back to back on one cache: the decode half's stream cannot reuse the main stream's
    # blocks, so the price asks for the larger main-stream peak plus the decode half
    assert got["need"] == max(got["whole"], step_bytes(0, [512], 1)) + step_bytes(112, [], 0)
    assert got["need"] >= max(got["whole"], got["split"])


def test_the_h100_start_runs_no_step_that_cannot_fit():
    """The 80 GB H100 start: budget 512 prompt rows, 113 rows, one context bucket of 2,032
    tokens, 12 MiB free beside the grown pool when the walk ran out of memory."""
    budget, max_rows, bs = 512, 113, 16
    P = mr.prompt_grid(budget, bs)
    D = mr.decode_grid(max_rows)
    C = mr.ctx_grid(127 * bs, bs)
    assert (P, D, C) == ([256, 512], [2, 8, 32, 113], [2032])
    # the walk's first chunk does not fit in 12 MiB: not run, and the price is not measured
    assert mr.walk_rows(step_bytes, budget, 0, 12 * MIB, bs) == 0
    # with more free memory the walk chunk is cut to the most block rows that fit
    free = step_bytes(0, [300], 0)
    n = mr.walk_rows(step_bytes, budget, 0, free, bs)
    assert n % bs == 0 and 0 < n < budget
    assert step_bytes(0, [n], 0) <= free < step_bytes(0, [n + bs], 0)
    assert mr.walk_rows(step_bytes, budget, 0, 10 * 2**30, bs) == budget
    # a walk chunk past position 0 also holds the saved state of its slot
    assert mr.walk_rows(step_bytes, budget, 512, step_bytes(0, [budget], 0), bs) < budget
    # the grid at a given free memory: every shape run fits, every shape not run does not
    cap = budget + max_rows
    free = 512 * MIB
    ran, skipped = [], []
    for p in P:
        for d in D:
            dd, _ = mr.shape_rows(C[0], p, d, max_rows, cap)
            need = mr.shape_bytes(step_bytes, C[0], p, dd)["need"]
            (ran if need <= free else skipped).append((p, dd, need))
    assert ran and skipped
    assert all(n <= free for *_, n in ran) and all(n > free for *_, n in skipped)
    # the most decode rows beside the budget's prompt rows is the largest shape: > 1 GiB
    assert max(n for *_, n in skipped) == mr.shape_bytes(step_bytes, 2032, 512, 112)["need"] > 1 << 30

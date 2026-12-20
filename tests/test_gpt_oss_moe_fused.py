"""`tnd.kernels.gpt_oss_moe_fused` against the torch ops it replaced in `GptOssMxFp4Experts.forward`,
on a CPU under Triton's interpreter. Run it in the /kernel-preflight image:

    TRITON_INTERPRET=1 python3 -m pytest -q tests/test_gpt_oss_moe_fused.py

Four checks. The first two need Triton and `TRITON_INTERPRET=1` (a kernel run on a CPU); the last two
run everywhere and run the Triton kernels too when CUDA, or Triton's interpreter, is there:

* each kernel alone, T in {1, 7, 64}, 8 experts, top-4, bf16, against the old torch ops (`old_*`
  below, copied from the forward before the change) and against fp32 arithmetic on the same
  inputs. Both GEMM outputs are strided views of padded buffers, as the sm_90 GEMM returns them;
  the widths span two column tiles, the second one ragged.
* the whole block (`GptOssMxFp4Experts.forward`, torch oracle GEMMs), fp32 and bf16, against the
  old ops run around the same oracle GEMMs.

Tolerances. The kernels compute in fp32 and round once. The old ops round to bf16 after every op,
so they drift from fp32 further than the kernels do:

* kernel against fp32: one bf16 rounding, `rtol = 2**-7` (one ulp at the worst point of a binade),
  `atol = 1e-5`;
* kernel against the old bf16 ops: `atol = 2**-4`, `rtol = 2**-6`. The old path rounds `gate + bias`
  (values up to 7, ulp 2**-5) and multiplies that error by `up + 1` (up to 8). Over 200 random seeds
  of these shapes the worst old-vs-fused gap used 84 % of this bound (torch emulation, 2026-11-25);
* the bf16 block: `atol = rtol = 2**-6`, atol scaled by the output's largest magnitude: a one-ulp
  change in the bf16 hidden state passes through GEMM2, whose outputs cancel. Worst of 50 seeds: 33 %
  of the bound (torch emulation, 2026-11-25);
* the fp32 block: `rtol = 1e-4`, `atol = 1e-5` scaled the same way; only the sum order differs.
* `route_permute` on random expert ids with one expert that gets no row, over several routing
  blocks: it equals, in dtype, shape and value, the torch ops the forward ran before it (stable
  sort, row-to-token map, `row_offsets`, gather of `x`). Exact equality, no tolerance.
* `route_permute` on a one-token input.
"""
from __future__ import annotations

import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover - no Triton wheel here
    HAVE_TRITON = False

needs_triton_interpreter = pytest.mark.skipif(
    not (HAVE_TRITON and os.environ.get("TRITON_INTERPRET") == "1"),
    reason="needs Triton and TRITON_INTERPRET=1; run it in the /kernel-preflight image")

from tnd.kernels import gpt_oss_moe_fused as fused                     # noqa: E402
from tnd.models.gpt_oss import (                                       # noqa: E402
    SWIGLU_ALPHA, GptOssMxFp4Experts, clamped_swiglu, grouped_experts,
)

E, TOP_K, LIMIT = 8, 4, 7.0
OLD_TOL = dict(atol=2.0 ** -4, rtol=2.0 ** -6)
ONE_ROUNDING = dict(atol=1e-5, rtol=2.0 ** -7)


def old_epilogue1(gate_up, bias, order, flat_expert, limit):
    """The forward's torch ops after GEMM1, before the change."""
    sorted_expert = flat_expert.index_select(0, order)
    gate_up = gate_up + bias.index_select(0, sorted_expert).to(gate_up.dtype)
    return clamped_swiglu(gate_up, limit)


def old_epilogue2(out_rows, bias, order, flat_expert, router_weights, tokens, top_k, dtype):
    """The forward's torch ops after GEMM2, before the change."""
    token_of_row = torch.div(order, top_k, rounding_mode="floor")
    sorted_expert = flat_expert.index_select(0, order)
    out_rows = out_rows + bias.index_select(0, sorted_expert).to(out_rows.dtype)
    scale = router_weights.reshape(-1).index_select(0, order).to(torch.float32)
    out_rows = out_rows.to(torch.float32) * scale.unsqueeze(1)
    out = torch.zeros(tokens, out_rows.shape[1], dtype=torch.float32)
    out.index_add_(0, token_of_row, out_rows)
    return out.to(dtype)


def routing(tokens: int, gen: torch.Generator):
    """Random top-4 routing: distinct experts per token, softmaxed weights, the stable sort."""
    expert_ids = torch.stack([torch.randperm(E, generator=gen)[:TOP_K] for _ in range(tokens)])
    weights = torch.softmax(torch.randn(tokens, TOP_K, generator=gen), dim=-1)
    flat_expert = expert_ids.reshape(-1)
    order = torch.argsort(flat_expert, stable=True)
    return expert_ids, weights, flat_expert, order


@needs_triton_interpreter
@pytest.mark.parametrize("tokens", [1, 7, 64])
def test_each_kernel_matches_the_old_ops_and_fp32(tokens):
    gen = torch.Generator().manual_seed(1000 + tokens)
    inter, hidden = 600, 520                   # two 512-wide column tiles each, the 2nd ragged
    rows = tokens * TOP_K
    expert_ids, weights, flat_expert, order = routing(tokens, gen)

    # GEMM1's output as a strided view of a padded buffer; x4 so both clamps engage.
    gate_up = (torch.randn(rows, 2 * inter + 64, generator=gen) * 4).bfloat16()[:, :2 * inter]
    gu_bias = (torch.randn(E, 2 * inter, generator=gen) * 0.5).bfloat16()
    got, pair_to_row = fused.bias_clamped_swiglu(gate_up, gu_bias, order, flat_expert,
                                                 SWIGLU_ALPHA, LIMIT, torch.bfloat16)
    assert torch.equal(pair_to_row, torch.argsort(order))          # the inverse permutation
    want_fp32 = old_epilogue1(gate_up.float(), gu_bias.float(), order, flat_expert, LIMIT)
    torch.testing.assert_close(got.float(), want_fp32, **ONE_ROUNDING)
    torch.testing.assert_close(got, old_epilogue1(gate_up, gu_bias, order, flat_expert, LIMIT),
                               **OLD_TOL)

    # GEMM2's output: [R, H] inside [R, pad128(H)], as moe_gemm.grouped_gemm_w4a16_sm90 returns it.
    y = torch.randn(rows, 640, generator=gen).bfloat16()[:, :hidden]
    dn_bias = (torch.randn(E, hidden, generator=gen) * 0.1).bfloat16()
    out = fused.bias_scale_gather(y, dn_bias, pair_to_row, flat_expert, weights.reshape(-1),
                                  TOP_K, torch.bfloat16)
    assert out.shape == (tokens, hidden) and out.dtype == torch.bfloat16
    want_fp32 = old_epilogue2(y.float(), dn_bias.float(), order, flat_expert, weights, tokens,
                              TOP_K, torch.float32)
    torch.testing.assert_close(out.float(), want_fp32, **ONE_ROUNDING)
    torch.testing.assert_close(out, old_epilogue2(y, dn_bias, order, flat_expert, weights, tokens,
                                                  TOP_K, torch.bfloat16), **OLD_TOL)


@needs_triton_interpreter
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_whole_block_matches_the_old_epilogues(dtype):
    """`GptOssMxFp4Experts.forward` takes the fused path here; the reference wraps the old ops
    around the same oracle GEMMs. H = 96 and 2I = 192 pad to 128 and 256, so both GEMM outputs are
    strided views."""
    hidden, inter, tokens = 96, 96, 7
    gen = torch.Generator().manual_seed(5)
    experts = GptOssMxFp4Experts(num_experts=E, hidden_size=hidden, intermediate_size=inter,
                                 swiglu_limit=LIMIT)

    def stack(n, k):
        return (torch.randint(0, 256, (E, n, k // 32, 16), dtype=torch.uint8, generator=gen),
                torch.randint(118, 128, (E, n, k // 32), dtype=torch.uint8, generator=gen),
                torch.randn(E, n, generator=gen) * 0.1)

    gu, dn = stack(2 * inter, hidden), stack(hidden, inter)
    experts.load(gate_up_blocks=gu[0], gate_up_scales=gu[1], gate_up_bias=gu[2],
                 down_blocks=dn[0], down_scales=dn[1], down_bias=dn[2])
    x = torch.randn(tokens, hidden, generator=gen).to(dtype)
    expert_ids, weights, flat_expert, order = routing(tokens, gen)
    assert fused.fused_ok(x)                   # else this compares the torch path with itself

    got = experts(x, expert_ids, weights, allow_oracle=True)

    offsets = experts.row_offsets(flat_expert)
    x_sorted = x.index_select(0, torch.div(order, TOP_K, rounding_mode="floor"))
    gate_up = grouped_experts(x_sorted, experts.gate_up_blocks, experts.gate_up_scales, offsets,
                              2 * inter, allow_oracle=True)
    h = old_epilogue1(gate_up, experts.gate_up_bias, order, flat_expert, LIMIT)
    out_rows = grouped_experts(h.to(dtype).contiguous(), experts.down_blocks, experts.down_scales,
                               offsets, hidden, allow_oracle=True)
    want = old_epilogue2(out_rows, experts.down_bias, order, flat_expert, weights, tokens, TOP_K,
                         dtype)
    assert got.shape == (tokens, hidden) and got.dtype == dtype
    scale = float(want.float().abs().max())
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, atol=1e-5 * scale, rtol=1e-4)
    else:
        torch.testing.assert_close(got, want, atol=2.0 ** -6 * scale, rtol=2.0 ** -6)


def old_routing(experts, x, flat_expert):
    """The forward's torch ops before `route_permute`: stable sort, row-to-token map, offsets from
    the model's own `row_offsets`, and the gather of `x`."""
    order = torch.argsort(flat_expert, stable=True)
    token_of_row = torch.div(order, TOP_K, rounding_mode="floor")
    offsets = experts.row_offsets(flat_expert)
    return x.index_select(0, token_of_row), order, token_of_row, offsets


def assert_routing_equal(got, want):
    """Same dtype, shape and values for `x_sorted`, `order`, `token_of_row` and `offsets`."""
    for name, g, w in zip(("x_sorted", "order", "token_of_row", "offsets"), got, want):
        assert g.dtype == w.dtype and g.shape == w.shape, name
        assert torch.equal(g.cpu(), w), name


def check_route_permute(x, expert_ids):
    """`route_permute` against the old ops. The torch path always; the Triton path too when
    CUDA, or Triton's interpreter, is present."""
    experts = GptOssMxFp4Experts(num_experts=E, hidden_size=x.shape[1], intermediate_size=64,
                                 swiglu_limit=LIMIT)
    flat_expert = expert_ids.reshape(-1)
    want = old_routing(experts, x, flat_expert)
    assert_routing_equal(fused._route_permute_torch(x, flat_expert, TOP_K, E), want)
    assert_routing_equal(fused.route_permute(x, flat_expert, TOP_K, E), want)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x_dev = x.to(dev)
    if fused.fused_ok(x_dev):
        got = fused._route_permute_triton(x_dev, flat_expert.to(dev), TOP_K, E)
        assert all(t.device == x_dev.device for t in got)
        assert_routing_equal(got, want)
        assert_routing_equal(fused.route_permute(x_dev, flat_expert.to(dev), TOP_K, E), want)


def test_route_permute_equals_the_old_ops_with_an_expert_that_gets_no_rows():
    gen = torch.Generator().manual_seed(11)
    empty_expert = 3
    # Three full routing blocks and a ragged fourth, so a slot's rank spans blocks.
    tokens = 3 * fused.ROUTE_BLOCK_R // TOP_K + 3
    expert_ids = torch.randint(0, E - 1, (tokens, TOP_K), generator=gen)
    expert_ids[expert_ids >= empty_expert] += 1          # experts 0..7 except 3; repeats allowed
    x = torch.randn(tokens, 40, generator=gen).bfloat16()
    offsets = old_routing(GptOssMxFp4Experts(E, 40, 64), x, expert_ids.reshape(-1))[3]
    assert offsets[empty_expert + 1] == offsets[empty_expert]    # the empty expert owns no row
    assert offsets[E] == tokens * TOP_K
    check_route_permute(x, expert_ids)


def test_route_permute_takes_a_one_token_input():
    # Expert 5 twice: the second slot must stay behind the first.
    expert_ids = torch.tensor([[5, 2, 5, 0]])
    x = torch.randn(1, 40, generator=torch.Generator().manual_seed(3)).bfloat16()
    check_route_permute(x, expert_ids)
    want = fused._route_permute_torch(x, expert_ids.reshape(-1), TOP_K, E)
    assert want[1].tolist() == [3, 1, 0, 2]              # slots by expert: 0, 2, 5, 5

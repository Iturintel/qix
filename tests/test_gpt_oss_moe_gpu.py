"""gpt-oss's MoE block on a real H100 / H200 (step G1a gate). Tier 3, on a GPU node.

This is the half of the block that a CPU cannot reach. `tests/test_gpt_oss_moe.py` pins the
arithmetic against a brute-force oracle; this file pins what only a Hopper card can answer:

1. **The kernel arm equals the oracle arm.** The same block runs twice on the same weights, once
   through `torch.ops.tnd_paged.moe_grouped_gemm_w4a16_sm90` and once through the torch oracle. The
   only difference between the two runs is the two grouped GEMMs, so a mismatch is the kernel's.
   This is also the first execution of that kernel anywhere (G2b).
2. **The whole block replays inside a captured CUDA graph**, with a different routing on the replay.
   That is the claim `scatter_add_` and device-side `offsets` exist to support: no step in the block
   synchronises with the host, so a decode step can live in a graph.

Shapes are gpt-oss-120b's own: hidden 2880, intermediate 2880, so gate_up is `[E, 5760, 1440]` and
down is `[E, 2880, 1440]`. 8 of the 128 experts keep the weights at about 99 MB.

Skips unless the op exists (an sm_90a build) and the GPU is compute capability 9, so it never runs
on the CPU job. It is deliberately NOT in `tests/CORE_TESTS.txt`, which forbids a skip.
"""

import unittest.mock as mock

import pytest
import torch

from tnd.kernels import moe_gemm
from tnd.models import gpt_oss
from tnd.models.gpt_oss import GptOssMxFp4Experts

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
         and moe_gemm.available()),
    reason="needs an H100 / H200 and a build with moe_grouped_gemm_w4a16_sm90",
)

E, HIDDEN, INTER, TOP_K = 8, 2880, 2880, 4


def built_experts(seed: int = 0) -> GptOssMxFp4Experts:
    """A loaded block on the GPU, at gpt-oss-120b's expert geometry.

    Scale bytes stay in 118..127 (2**-9 .. 2**0), the range `test_moe_gemm_sm90_gpu.py` uses to keep
    the products inside bf16.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    experts = GptOssMxFp4Experts(num_experts=E, hidden_size=HIDDEN, intermediate_size=INTER)
    experts.load(
        gate_up_blocks=torch.randint(0, 256, (E, 2 * INTER, HIDDEN // 2), dtype=torch.uint8,
                                     device="cuda", generator=g),
        gate_up_scales=torch.randint(118, 128, (E, 2 * INTER, HIDDEN // 32), dtype=torch.uint8,
                                     device="cuda", generator=g),
        gate_up_bias=torch.randn(E, 2 * INTER, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1,
        down_blocks=torch.randint(0, 256, (E, HIDDEN, INTER // 2), dtype=torch.uint8,
                                  device="cuda", generator=g),
        down_scales=torch.randint(118, 128, (E, HIDDEN, INTER // 32), dtype=torch.uint8,
                                  device="cuda", generator=g),
        down_bias=torch.randn(E, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g) * 0.1,
    )
    return experts


def routing(tokens: int, per_expert: list[int] | None = None, seed: int = 1):
    """`(x, expert_ids, router_weights)` on the GPU. `per_expert` pins how many rows each expert gets."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g)
    if per_expert is None:
        ids = torch.randint(0, E, (tokens, TOP_K), dtype=torch.int64, device="cuda", generator=g)
    else:
        assert sum(per_expert) == tokens * TOP_K, "per_expert must cover every routed row"
        flat = torch.cat([torch.full((n,), e, dtype=torch.int64, device="cuda")
                          for e, n in enumerate(per_expert)])
        ids = flat.reshape(tokens, TOP_K)
    weights = torch.softmax(torch.randn(tokens, TOP_K, device="cuda", generator=g), dim=-1)
    return x, ids, weights


def oracle(experts, x, ids, weights) -> torch.Tensor:
    """The same block with its kernel hidden, so the torch arm runs on the same device."""
    with mock.patch.object(gpt_oss, "kernel_available", return_value=False):
        return experts(x, ids, weights, allow_oracle=True)


def check(got: torch.Tensor, want: torch.Tensor) -> None:
    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), want.float().flatten(), dim=0)
    assert cos.item() >= 0.999, cos.item()
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2,
                               atol=2e-2 * want.float().abs().max().item())


@pytest.mark.parametrize("tokens,per_expert", [
    (1, [4, 0, 0, 0, 0, 0, 0, 0]),          # one token, one expert: the decode row
    (8, [3, 0, 1, 7, 0, 2, 5, 14]),         # three experts get nothing
    (64, None),                             # random routing across all 8
])
def test_the_kernel_arm_equals_the_oracle_arm(tokens, per_expert):
    experts = built_experts()
    x, ids, weights = routing(tokens, per_expert)
    got = experts(x, ids, weights)                      # the sm_90 kernel
    check(got, oracle(experts, x, ids, weights))        # the torch oracle, same device


def test_the_block_replays_inside_a_cuda_graph_with_a_new_routing():
    """The claim `scatter_add_` and device-side offsets exist for: no host sync in the block."""
    experts = built_experts()
    tokens = 16
    x, ids, weights = routing(tokens, seed=2)
    experts(x, ids, weights)                            # warm up outside the capture
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = experts(x, ids, weights)

    # Same shapes, a different expert for every row: the permutation and the offsets both move.
    new_ids = (ids + 1) % E
    ids.copy_(new_ids)
    graph.replay()
    torch.cuda.synchronize()
    check(out, oracle(experts, x, ids, weights))


def test_the_experts_stay_four_bit_on_the_card():
    """Memory is the reason the weights are never dequantized: bf16 would be 3.8x this."""
    experts = built_experts()
    packed = experts.gate_up_blocks.numel() + experts.down_blocks.numel()
    scales = experts.gate_up_scales.numel() + experts.down_scales.numel()
    assert experts.gate_up_blocks.dtype == torch.uint8
    assert experts.gate_up_scales.dtype == torch.uint8
    # Stored padded to the kernel's 128 granularity (2880 -> 2944), so 4.5 % over the real count.
    pad = moe_gemm.pad128
    weights = E * (pad(2 * INTER) * pad(HIDDEN) + pad(HIDDEN) * pad(INTER))
    assert packed == weights // 2, (packed, weights)
    assert scales == weights // 32, (scales, weights)

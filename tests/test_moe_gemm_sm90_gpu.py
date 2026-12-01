"""The Hopper grouped expert GEMM on a real H100 / H200 (step G2a gate). Tier 3, on a GPU node.

Checks the kernel against the torch oracle (dequant_mxfp4 + fp32 matmul) at gpt-oss-120b's
expert shapes, with experts that get no rows, and inside a captured CUDA graph. Skips unless
the op exists (an sm_90a build) and the GPU is compute capability 9.x.
"""

import pytest
import torch

from tnd.kernels import moe_gemm

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9 and moe_gemm.available()),
    reason="needs an H100 / H200 and a build with moe_grouped_gemm_w4a16_sm90",
)

# gpt-oss-120b: hidden 2880; gate_up N = 5760, down N = 2880. 8 of its 128 experts keep the test small.
SHAPES = [(8, 5760, 2880), (8, 2880, 2880)]


def _case(E, N, K, rows_per_expert, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.randint(118, 128, (E, N, K // 32), dtype=torch.uint8, device="cuda", generator=g)
    R = sum(rows_per_expert)
    x = torch.randn(R, K, dtype=torch.bfloat16, device="cuda", generator=g)
    offsets = torch.tensor([0] + list(torch.tensor(rows_per_expert).cumsum(0).tolist()),
                           dtype=torch.int64, device="cuda")
    return x, w, s, offsets


def _check(got, want):
    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), want.float().flatten(), dim=0)
    assert cos.item() >= 0.999, cos.item()
    torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2 * want.float().abs().max().item())


@pytest.mark.parametrize("E,N,K", SHAPES)
@pytest.mark.parametrize("rows", [[1, 0, 0, 0, 0, 0, 0, 0], [3, 0, 1, 7, 0, 2, 5, 1], [512] * 8])
def test_equals_the_dequant_oracle(E, N, K, rows):
    x, w, s, offsets = _case(E, N, K, rows)
    wp, folded = moe_gemm.prepare_mxfp4_for_sm90(w, s)   # N and K 2880 pad to 2944
    got = moe_gemm.grouped_gemm_w4a16_sm90(x, wp, folded, offsets, N)
    assert got.shape == (x.shape[0], N)
    _check(got, moe_gemm.reference_grouped_mxfp4(x, w, s, offsets))


def test_replays_inside_a_cuda_graph():
    """No host sync: the call captures, and a replay with new row counts is still right."""
    E, N, K = SHAPES[1]
    x, w, s, offsets = _case(E, N, K, [4] * 8)
    wp, folded = moe_gemm.prepare_mxfp4_for_sm90(w, s)
    moe_gemm.grouped_gemm_w4a16_sm90(x, wp, folded, offsets, N)  # warm up outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = moe_gemm.grouped_gemm_w4a16_sm90(x, wp, folded, offsets, N)
    offsets.copy_(torch.tensor([0, 0, 8, 8, 16, 16, 24, 32, 32], device="cuda"))  # same R, new split
    graph.replay()
    torch.cuda.synchronize()
    _check(out, moe_gemm.reference_grouped_mxfp4(x, w, s, offsets))

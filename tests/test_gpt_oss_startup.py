"""gpt-oss start-up: the per-expert repack gives the same bytes as the whole-stack repack.

`load_expert_stack_on` is what the weight load runs on a GPU; here it runs on the CPU, where its
result must equal `load_expert_stack` byte for byte. CPU only.
"""
import pytest
import torch

from tnd.models.gpt_oss import load_expert_stack, load_expert_stack_on


def _stack(e: int, n: int, k: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (e, n, k // 32, 16), dtype=torch.uint8, generator=g)
    scales = torch.randint(100, 140, (e, n, k // 32), dtype=torch.uint8, generator=g)
    bias = torch.randn(e, n, generator=g).to(torch.bfloat16)
    return blocks, scales, bias


@pytest.mark.parametrize("interleaved, n, k", [(True, 40, 96), (False, 136, 64)])
def test_per_expert_repack_equals_whole_stack(interleaved, n, k):
    blocks, scales, bias = _stack(3, n, k, seed=n + k)
    want = load_expert_stack(blocks, scales, bias, interleaved_gate_up=interleaved)
    got = load_expert_stack_on("cpu", blocks, scales, bias, interleaved_gate_up=interleaved)
    for w, g in zip(want, got):
        assert g.dtype == w.dtype and g.shape == w.shape
        assert torch.equal(g.view(torch.uint8) if g.dtype != torch.uint8 else g,
                           w.view(torch.uint8) if w.dtype != torch.uint8 else w)


def test_per_expert_repack_refuses_mismatched_experts():
    blocks, scales, bias = _stack(3, 40, 64, seed=1)
    with pytest.raises(ValueError, match="disagree on E"):
        load_expert_stack_on("cpu", blocks, scales[:2], bias, interleaved_gate_up=True)

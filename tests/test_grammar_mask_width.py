"""the grammar mask is read at its own row width, not the logits'.

The graph buffers size the mask from the tokenizer's vocab (Qwen2.5: 4,740 words); the logits
are the LM head's width (151,936 = 4,748 words). The kernels derived the mask's stride from the
logits, so every row after the first read another row's mask, and the last row read past the
buffer (compute-sanitizer, 1x B200, 2026-12-07). A token past the mask is LM-head padding and is
never chosen. Needs a CUDA GPU and the built ops; skipped otherwise.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
import tnd.sampler  # noqa: E402,F401  (loads libtnd_paged_cuda.so: registers torch.ops.tnd_paged)
from tnd import _cuda_ops as cops  # noqa: E402

V, WORDS = 128, 3          # logits: 4 words; mask: 3 words (96 tokens)


def _case(dtype):
    logits = torch.zeros(2, V, dtype=dtype, device="cuda")
    logits[:, 120] = 50.0                      # padding past the mask: must never win
    logits[:, 5], logits[:, 70] = 1.0, 2.0
    mask = torch.zeros(2, WORDS, dtype=torch.int32, device="cuda")
    mask[0, 0] = 1 << 5                        # row 0: token 5 only
    mask[1, 2] = 1 << 6                        # row 1: token 70 only
    return logits, mask


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_greedy_reads_each_rows_own_mask(dtype):
    if not cops.available("fused_greedy_sample"):
        pytest.skip("fused_greedy_sample not built")
    logits, mask = _case(dtype)
    eos = torch.tensor([-1], dtype=torch.int32, device="cuda")
    nt = torch.zeros(2, dtype=torch.int32, device="cuda")
    fi = torch.zeros(2, dtype=torch.int32, device="cuda")
    cops.fused_greedy_sample(logits, mask, eos, nt, fi)
    assert nt.tolist() == [5, 70]


def test_the_penalty_masks_each_row_by_its_own_mask_and_the_padding():
    if not cops.available("apply_grammar_penalty"):
        pytest.skip("apply_grammar_penalty not built")
    logits, mask = _case(torch.float32)
    cops.apply_grammar_penalty(logits, mask)
    assert logits.argmax(dim=1).tolist() == [5, 70]


def test_the_sampler_reads_each_rows_own_mask():
    ops = getattr(torch.ops, "tnd_paged", None)
    if ops is None or not hasattr(ops, "fused_sample"):
        pytest.skip("torch op fused_sample not built")
    logits, mask = _case(torch.float32)
    cuda = dict(device="cuda")
    nt = torch.zeros(2, dtype=torch.int32, **cuda)
    fi = torch.zeros(2, dtype=torch.int32, **cuda)
    ops.fused_sample(logits, mask,
                     torch.ones(2, **cuda), torch.ones(2, dtype=torch.int32, **cuda),   # top_k=1
                     torch.ones(2, **cuda), torch.zeros(2, **cuda),
                     torch.ones(2, dtype=torch.int64, **cuda), torch.zeros(2, dtype=torch.int64, **cuda),
                     torch.tensor([-1], dtype=torch.int32, **cuda), nt, fi)
    assert nt.tolist() == [5, 70]

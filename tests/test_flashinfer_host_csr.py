"""D1: the FlashInfer plans can be built from host lengths, with no blocking device read.

CPU only. The host CSR (`host_paged_csr`) and the size-known gather (`gather_csr_indices`) must
give exactly what `block_table_to_csr` gives, for ragged, empty, single-row and zero-length rows.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd import flashinfer_attention as fa  # noqa: E402

CASES = [
    [5, 33, 16, 1, 70],   # ragged
    [],                   # no rows
    [17],                 # one row
    [0, 16, 0, 31],       # zero-length rows
]


@pytest.mark.parametrize("lens", CASES)
def test_the_host_csr_equals_the_device_builder(lens):
    page = 16
    cols = 8
    n = len(lens)
    bt = torch.arange(n * cols, dtype=torch.int32).reshape(n, cols) + 100
    sl = torch.tensor(lens, dtype=torch.int32)
    ref_indptr, ref_indices, ref_last = fa.block_table_to_csr(bt, sl, page)

    indptr, last = fa.host_paged_csr(np.asarray(lens, dtype=np.int32), page)
    assert indptr.dtype == np.int32 and last.dtype == np.int32
    assert indptr.tolist() == ref_indptr.tolist()
    assert last.tolist() == ref_last.tolist()

    indices = fa.gather_csr_indices(bt, torch.from_numpy(indptr), int(indptr[-1]))
    assert indices.dtype == torch.int32
    assert indices.tolist() == ref_indices.tolist()


def test_the_prefill_plan_takes_both_host_arrays_or_neither():
    runner = fa.FlashInferPrefillRunner.__new__(fa.FlashInferPrefillRunner)
    bt = torch.zeros(1, 4, dtype=torch.int32)
    sl = torch.ones(1, dtype=torch.int32)
    qo = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError):
        runner.prepare(bt, sl, qo, seq_lens_cpu=np.ones(1, dtype=np.int32))
    with pytest.raises(ValueError):
        runner.prepare(bt, sl, qo, qo_indptr_cpu=np.array([0, 1], dtype=np.int32))

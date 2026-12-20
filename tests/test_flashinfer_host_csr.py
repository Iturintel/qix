"""D1: the FlashInfer plans can be built from host lengths, with no blocking device read.

CPU only. The host CSR (`host_paged_csr`) and the size-known gather (`gather_csr_indices`) must
give exactly what `block_table_to_csr` gives, for ragged, empty, single-row and zero-length rows.
Plan W2.5 item 1: the graph-mode prompt `prepare` hands `plan()` those host arrays, padded to the
static buffers' length, and reads nothing back from the device.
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


class _GraphWrapper:
    """Stands in for FlashInfer's paged-prefill wrapper built with ``use_cuda_graph=True``.

    Its ``plan`` does what FlashInfer's does: it reads the qo_indptr, kv indptr and last_page_len
    arguments back to the host (``.to("cpu")``, a blocking copy when the argument is a device
    tensor) and copies all four arrays into the static buffers the captured kernel reads. Each
    call is recorded: ``host_args`` counts the three read-back arguments that are host tensors
    (FlashInfer's ``.to("cpu")`` is free on those), and ``qo``/``kv``/``last``/``indices`` are the
    static buffers' contents after the copy."""

    def __init__(self, qo_buf, indptr_buf, indices_buf, last_buf, host_tensors):
        self.bufs = (qo_buf, indptr_buf, indices_buf, last_buf)
        self.host_tensors = host_tensors
        self.calls = []

    def plan(self, qo_indptr, kv_indptr, indices, last_page_len, *args, **kw):
        qo_buf, indptr_buf, indices_buf, last_buf = self.bufs
        host_args = sum(any(a is h for h in self.host_tensors)
                        for a in (qo_indptr, kv_indptr, last_page_len))
        qo_buf.copy_(qo_indptr)
        indptr_buf.copy_(kv_indptr)
        last_buf.copy_(last_page_len)
        indices_buf[: len(indices)].copy_(indices)
        self.calls.append(dict(
            host_args=host_args, args=args, kw=kw, qo=qo_buf.clone(), kv=indptr_buf.clone(),
            last=last_buf.clone(), indices=indices_buf.clone(),
            arg_dtypes=[a.dtype for a in (qo_indptr, kv_indptr, last_page_len)]))


def _graph_runner(monkeypatch, max_num_seqs=4, cols=8):
    """A graph-mode `FlashInferPrefillRunner` over CPU buffers and a `_GraphWrapper`; no
    FlashInfer needed. `_host_tensor` is wrapped to remember the host tensors it makes."""
    host_tensors: list = []
    real = fa._host_tensor

    def recording(arr):
        t = real(arr)
        host_tensors.append(t)
        return t

    monkeypatch.setattr(fa, "_host_tensor", recording)
    r = fa.FlashInferPrefillRunner.__new__(fa.FlashInferPrefillRunner)
    r.enable_cuda_graph = True
    r.max_num_seqs, r.max_blocks_per_seq, r.page_size = max_num_seqs, cols, 16
    r.num_qo_heads, r.num_kv_heads, r.head_dim = 8, 2, 64
    r.dtype = r._kv_dtype = torch.bfloat16
    r._sink_window_left = None
    r._qo_indptr_buf = torch.zeros(max_num_seqs + 1, dtype=torch.int32)
    r._indptr_buf = torch.zeros(max_num_seqs + 1, dtype=torch.int32)
    r._indices_buf = torch.zeros(max_num_seqs * cols, dtype=torch.int32)
    r._last_page_len_buf = torch.zeros(max_num_seqs, dtype=torch.int32)
    r._wrapper = _GraphWrapper(r._qo_indptr_buf, r._indptr_buf, r._indices_buf,
                               r._last_page_len_buf, host_tensors)
    r._backend_logged = True      # `_log_resolved_backend` needs a real wrapper
    r._plan_valid = False
    return r


# Two rows. Row 0 continues a prompt: 40 tokens of context, 8 new ones, so its queries start at
# position 32 (start > 0). Row 1 is fresh: 20 tokens of context, 20 new ones.
GRAPH_LENS, GRAPH_QO = [40, 20], [0, 8, 28]


def _graph_inputs():
    bt = torch.arange(2 * 8, dtype=torch.int32).reshape(2, 8) + 100
    return (bt, torch.tensor(GRAPH_LENS, dtype=torch.int32),
            torch.tensor(GRAPH_QO, dtype=torch.int32))


def test_the_graph_prompt_plan_from_host_matches_the_device_derived_arrays(monkeypatch):
    bt, sl, qo = _graph_inputs()
    old = _graph_runner(monkeypatch)
    old.prepare(bt, sl, qo)
    new = _graph_runner(monkeypatch)
    n = new.prepare(bt, sl, qo, seq_lens_cpu=np.asarray(GRAPH_LENS, dtype=np.int32),
                    qo_indptr_cpu=np.asarray(GRAPH_QO, dtype=np.int32))
    assert n == 2
    (want,), (got,) = old._wrapper.calls, new._wrapper.calls
    # What plan() got, padded to the static buffers' length: padded rows own no query and no block.
    assert got["qo"].tolist() == [0, 8, 28, 28, 28]
    assert got["kv"].tolist() == [0, 3, 5, 5, 5]
    assert got["last"].tolist() == [8, 4, 0, 0]
    assert got["indices"][:5].tolist() == [100, 101, 102, 108, 109]
    for key in ("qo", "kv", "last"):
        assert got[key].tolist() == want[key].tolist(), key
    assert got["indices"][:5].tolist() == want["indices"][:5].tolist()
    assert got["args"] == want["args"] and got["kw"] == want["kw"]
    assert got["arg_dtypes"] == [torch.int32] * 3
    assert got["kw"]["disable_split_kv"] is True and got["kw"]["causal"] is True
    assert new._plan_valid is True


class _NoValueReadback:
    """Fails any read of a tensor's values back to the host while active: `tolist`, `item`,
    `bool`, `int`, `index`, `float`, `numpy`, `cpu` and `__array__`. On a GPU each waits for every
    kernel queued before it."""

    NAMES = ("tolist", "item", "__bool__", "__int__", "__index__", "__float__", "numpy", "cpu",
             "__array__")

    def __enter__(self):
        self.saved = {n: getattr(torch.Tensor, n) for n in self.NAMES}

        def refuse(name):
            def f(self, *a, **k):
                raise AssertionError(f"prepare read a tensor back to the host: Tensor.{name}")
            return f
        for n in self.NAMES:
            setattr(torch.Tensor, n, refuse(n))
        return self

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(torch.Tensor, n, f)


def test_the_graph_prompt_plan_from_host_reads_nothing_back_from_the_device(monkeypatch):
    bt, sl, qo = _graph_inputs()
    host = _graph_runner(monkeypatch)
    with _NoValueReadback():
        host.prepare(bt, sl, qo, seq_lens_cpu=np.asarray(GRAPH_LENS, dtype=np.int32),
                     qo_indptr_cpu=np.asarray(GRAPH_QO, dtype=np.int32))
    # plan()'s three `.to("cpu")` arguments are host tensors, pinned where CUDA exists.
    (call,) = host._wrapper.calls
    assert call["host_args"] == 3
    assert all(h.is_pinned() == torch.cuda.is_available() for h in host._wrapper.host_tensors)
    # Control: without host lengths plan() gets the device buffers, which FlashInfer reads back.
    dev = _graph_runner(monkeypatch)
    dev.prepare(bt, sl, qo)
    assert dev._wrapper.calls[0]["host_args"] == 0
    # A host length list that does not describe the block table's rows is refused.
    with pytest.raises(ValueError):
        host.prepare(bt, sl, qo, seq_lens_cpu=np.asarray([40], dtype=np.int32),
                     qo_indptr_cpu=np.asarray([0, 8], dtype=np.int32))

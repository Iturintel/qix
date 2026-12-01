"""The model runner runs ``lm_head`` on the rows it samples, not on every token row.

A prompt chunk of T rows used to build [T, vocab] logits and keep one row per request.
On gpt-oss-120b (vocab 201,088) a 512-row chunk allocated 196 MiB of bf16 logits for
the 0.4 MiB it kept, and that allocation ran out of memory on the first prompt step of
run 20261122015817. The runner now hands the model the rows it samples
(`takes_sample_indices`, `LogitRows`).

Both tests drive the real `GenerationModelRunner._forward_impl` over a tiny random Llama
on CPU, once with the narrow head and once with the model's old full-width path
(`takes_sample_indices` off). They assert the rows `lm_head` was asked for, and that the
sampled tokens and the verify per-position argmax are identical.
"""

import os
import sys
import threading
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python")
if _PY in sys.path:
    sys.path.remove(_PY)
sys.path.insert(0, _PY)

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.model_runner import GenerationModelRunner, LogitRows  # noqa: E402
from tnd.models.llama import TndLlamaForCausalLM  # noqa: E402
from tnd.sampler import Sampler, SamplingParams  # noqa: E402

BLOCK = 16
VOCAB = 256


def _model():
    from transformers import LlamaConfig
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
        rms_norm_eps=1e-6, tie_word_embeddings=False)
    torch.manual_seed(0)
    return TndLlamaForCausalLM(cfg).to(torch.float32).eval(), cfg


def _runner(model, cfg):
    kv = PagedKVCache(num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
                      head_dim=cfg.hidden_size // cfg.num_attention_heads, num_blocks=16,
                      block_size=BLOCK, dtype=torch.float32, device="cpu")
    kv._flashinfer_runner = None
    r = types.SimpleNamespace(
        model=model, kv_cache=kv, device="cpu", sampler=Sampler(), config=cfg,
        max_batch_size=8, max_blocks_per_seq=16, _use_cuda_graph=False, _graph_runner=None,
        _step_plan=None, eos_token_ids=[], _last_token_store=None, _launch_split=None)
    for name in ("_forward_impl", "_h2d_long", "_in_flight_inputs", "_spec_slot_kwarg",
                 "_window_plane_kwarg"):
        setattr(r, name, types.MethodType(getattr(GenerationModelRunner, name), r))
    return r


def _batch(lens, verify=None):
    """Fresh sequences of the given prompt lengths, one block each, in one varlen step."""
    n = len(lens)
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    total = int(qsl[-1])
    rng = np.random.default_rng(1)
    batch = {
        "num_reqs": n, "num_tokens": total, "num_decodes": 0, "num_prefills": n,
        "token_ids": rng.integers(1, VOCAB, total).astype(np.int64),
        "positions": np.concatenate([np.arange(k) for k in lens]).astype(np.int64),
        "slot_mapping": np.concatenate(
            [i * BLOCK + np.arange(k) for i, k in enumerate(lens)]).astype(np.int64),
        "block_table": np.arange(n, dtype=np.int64).reshape(n, 1),
        "seq_lens": np.asarray(lens, dtype=np.int64),
        "query_start_loc": qsl,
        "sample_indices": (qsl[1:] - 1),
        "req_ids": np.arange(10, 10 + n, dtype=np.uint64),
        "req_indices": np.arange(n, dtype=np.int32),
        "max_seq_len": max(lens),
    }
    if verify is not None:
        batch["is_spec_verify"] = np.asarray(verify, dtype=bool)
    return batch


def _step(narrow, batch):
    """One greedy step; returns the step's output and the rows `lm_head` produced."""
    model, cfg = _model()
    model.takes_sample_indices = narrow
    runner = _runner(model, cfg)
    head_rows = []
    model.lm_head.register_forward_hook(lambda m, i, o: head_rows.append(tuple(o.shape)))
    with torch.inference_mode():
        out = runner._forward_impl(batch, SamplingParams(temperature=0))
    return out, head_rows


def test_a_prompt_step_runs_lm_head_on_one_row_per_request():
    batch = _batch([5, 3])                      # 8 token rows, 2 sampled rows
    narrow, narrow_rows = _step(True, batch)
    full, full_rows = _step(False, batch)
    assert narrow_rows == [(2, VOCAB)]
    assert full_rows == [(8, VOCAB)]
    assert narrow["tokens"].tolist() == full["tokens"].tolist()


def test_a_verify_request_keeps_every_row_of_its_window():
    # request 0: a 3-token prompt; request 1: a verify window of K + 1 = 5 rows
    batch = _batch([3, 5], verify=[False, True])
    narrow, narrow_rows = _step(True, batch)
    full, full_rows = _step(False, batch)
    assert narrow_rows == [(6, VOCAB)]          # 1 sampled row + the 5 verify rows
    assert full_rows == [(8, VOCAB)]
    assert narrow["tokens"].tolist() == full["tokens"].tolist()
    assert narrow["per_position_argmax"][0] is None
    np.testing.assert_array_equal(
        narrow["per_position_argmax"][1], full["per_position_argmax"][1])
    rows = LogitRows(batch["sample_indices"], batch["query_start_loc"],
                     batch["is_spec_verify"])
    assert rows.gather.tolist() == [2, 3, 4, 5, 6, 7]
    assert rows.sample_rows.tolist() == [0, 5]

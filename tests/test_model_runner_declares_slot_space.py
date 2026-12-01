"""The model runner declares the request-slot space on every process, RDMA or not.

`set_spec_slot_space` used to be called only inside `_register_kv_for_rdma`, after its
`rdma_enabled()` early return. A serving process without RDMA (every benchmark node) never
declared it, so V4's `_decode_pad` fell back to the prefill pad and the EP convoy's decode
graphs never replayed: logged "slot space=0, pad=2176" on every
prefill-bearing step.
"""
from __future__ import annotations

import ast
import inspect
import os
import sys
import textwrap

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
mr = pytest.importorskip("tnd.model_runner")


class _Model:
    def __init__(self):
        self.declared = []

    def set_spec_slot_space(self, n):
        self.declared.append(n)


def _runner(model, max_batch_size=128):
    r = mr.GenerationModelRunner.__new__(mr.GenerationModelRunner)
    r.model, r.max_batch_size = model, max_batch_size
    return r


def test_the_slot_space_is_declared_without_rdma(monkeypatch):
    from tnd import kv_cache as distributed_ops
    monkeypatch.setattr(distributed_ops, "rdma_enabled", lambda: False)
    m = _Model()
    _runner(m)._declare_slot_space()
    assert m.declared == [128]


def test_a_model_without_the_hook_is_left_alone():
    _runner(object())._declare_slot_space()


def test_the_constructor_declares_it_before_the_rdma_hook():
    src = textwrap.dedent(inspect.getsource(mr.GenerationModelRunner.__init__))
    calls = [n.func.attr for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr in ("_declare_slot_space", "_register_kv_for_rdma")]
    assert "_declare_slot_space" in calls, "the constructor never declares the slot space"
    first = src.index("self._declare_slot_space()")
    assert first < src.index("self._register_kv_for_rdma()")


def test_the_v4_decode_pad_uses_the_declared_space():
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    m = V4ForCausalLM.__new__(V4ForCausalLM)
    torch.nn.Module.__init__(m)
    _runner(m)._declare_slot_space()
    assert m._decode_pad(2176) == 128

"""DeepSeek-V4 MTP: `V4ForCausalLM.mark_spec_rollback` copies its slots and drafts to
the device without a host wait (phase A6 of
the async MTP reserve-for-accept work; found in passing during the A5 review).

WHY. On the async serve loop the EOS cut of step k-1 runs at its collect, after step
k was launched. `mark_spec_rollback` built its two operands with
`torch.as_tensor(...).to(device)`: a copy from pageable memory, which waits for the
stream, so the collect waited for step k. Now both go through `_rollback_operand`,
which calls `_to_device` (pinned memory, `non_blocking=True`), as
`GenerationModelRunner._spec_slot_kwarg` does.

WHAT IS PINNED HERE, on the CPU (the method of tests/test_mtp_verify_host_waits.py):
- on a CUDA device, `_rollback_operand` makes one pin and one `.to(cuda,
  non_blocking=True)` per host operand and never `torch.as_tensor(..., device=)`;
  a tensor already on the device is cast there, not copied through the host;
- `mark_spec_rollback` builds both operands through `_rollback_operand`, never
  through a pageable `.to(device)`;
- the values the model writes are those of the old code: the reject flag of the
  named slots set, the drafts written, -1 sent to the trash slot, with slots given
  as a list, an int32 numpy array or a tensor.

NOT COVERED: whether the pinned copy really does not wait on a GPU (CUDA behaviour),
and the pinned block's lifetime (PyTorch's caching host allocator). T10 runs the
rollback on the device (an RTX 5090 run, 2026-11-20).

``PYTHONPATH=python python tests/test_a6_rollback_copy_cpu.py``
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import tnd.models.deepseek_v4_runner as v4  # noqa: E402

CUDA = torch.device("cuda")


class _CopyWatch:
    """Patches `Tensor.pin_memory` and `Tensor.to` so a CUDA copy can be observed on
    a CPU-only host: a pin is recorded and returns the tensor; a `.to` to a CUDA
    device is recorded and returns the tensor; `torch.as_tensor(..., device=)` and
    a CUDA `.to` without `non_blocking=True` raise."""

    def __init__(self):
        self.pins, self.tos = [], []
        real_to, real_as = torch.Tensor.to, torch.as_tensor

        def pin(t):
            self.pins.append(t.clone())
            return t

        def to(t, *a, **kw):
            dev = a[0] if a and isinstance(a[0], (torch.device, str)) else kw.get("device")
            if dev is not None and torch.device(dev).type == "cuda":
                if not kw.get("non_blocking"):
                    raise AssertionError(f"a blocking copy to {dev}")
                self.tos.append((t.clone(), kw))
                return t
            return real_to(t, *a, **kw)

        def as_tensor(*a, **kw):
            if kw.get("device") is not None:
                raise AssertionError(f"torch.as_tensor with device={kw['device']}: a pageable copy")
            return real_as(*a, **kw)
        self.patches = [mock.patch.object(torch.Tensor, "pin_memory", pin),
                        mock.patch.object(torch.Tensor, "to", to),
                        mock.patch.object(torch, "as_tensor", as_tensor)]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()


class RollbackOperandTest(unittest.TestCase):
    def test_host_ints_are_pinned_and_copied_without_blocking(self):
        for values in ([3, 1], np.array([3, 1], dtype=np.int32), torch.tensor([3, 1])):
            with self.subTest(kind=type(values).__name__), _CopyWatch() as w:
                v4._rollback_operand(values, torch.long, CUDA)
            self.assertEqual(1, len(w.pins))
            self.assertEqual(([3, 1], torch.long), (w.pins[0].tolist(), w.pins[0].dtype))
            self.assertEqual(1, len(w.tos))
            self.assertTrue(w.tos[0][1]["non_blocking"])

    def test_a_tensor_on_the_device_is_cast_there(self):
        on_dev = torch.tensor([5, 6], dtype=torch.int32)
        out = v4._rollback_operand(on_dev, torch.long, on_dev.device)
        self.assertEqual(([5, 6], torch.long), (out.tolist(), out.dtype))
        # no trip through the host: on a GPU `.cpu()` would wait for the stream
        with mock.patch.object(torch.Tensor, "pin_memory",
                               side_effect=AssertionError("pinned a device tensor")), \
                mock.patch.object(torch.Tensor, "cpu",
                                  side_effect=AssertionError("read a device tensor back")):
            v4._rollback_operand(on_dev, torch.long, on_dev.device)

    def test_cpu_device_same_values_and_no_pin(self):
        with mock.patch.object(torch.Tensor, "pin_memory",
                               side_effect=AssertionError("pin_memory on a CPU device")):
            out = v4._rollback_operand(np.array([7, 9], dtype=np.int32), torch.int32,
                                       torch.device("cpu"))
        self.assertEqual(([7, 9], torch.int32), (out.tolist(), out.dtype))


def _model(n_slots=6, trash=5):
    """The attributes `mark_spec_rollback` reads, on the CPU."""
    return types.SimpleNamespace(
        _spec_reject=torch.zeros(n_slots, dtype=torch.bool),
        _spec_draft=torch.full((n_slots,), -1, dtype=torch.long),
        _spec_slot_space=n_slots - 1, _spec_trash_slot=trash)


class MarkSpecRollbackTest(unittest.TestCase):
    def test_both_operands_go_through_the_non_blocking_helper(self):
        calls = []
        real = v4._rollback_operand

        def watch(values, dtype, dev):
            calls.append((np.asarray(values).tolist(), dtype))
            return real(values, dtype, dev)
        m = _model()
        with mock.patch.object(v4, "_rollback_operand", watch):
            v4.V4ForCausalLM.mark_spec_rollback(m, np.array([2, 0], dtype=np.int32),
                                                np.array([41, 42]))
        self.assertEqual([([2, 0], torch.long), ([41, 42], torch.long)], calls)

    def test_on_a_cuda_model_no_blocking_copy_is_made(self):
        """The model's tensors say CUDA; every copy must be the pinned, non-blocking
        one. `index_fill_` / `index_copy_` are replaced: they would need a GPU."""
        m = types.SimpleNamespace(
            _spec_reject=mock.MagicMock(device=CUDA), _spec_draft=mock.MagicMock(
                device=CUDA, dtype=torch.long), _spec_slot_space=0, _spec_trash_slot=5)
        with _CopyWatch() as w:
            v4.V4ForCausalLM.mark_spec_rollback(m, [4, 1], [70, 71])
        self.assertEqual([[4, 1], [70, 71]], [p.tolist() for p in w.pins])
        self.assertEqual(2, len(w.tos))
        m._spec_reject.index_fill_.assert_called_once()
        m._spec_draft.index_copy_.assert_called_once()

    def test_values_are_the_old_codes(self):
        for slots in ([2, -1], np.array([2, -1], dtype=np.int32), torch.tensor([2, -1])):
            with self.subTest(kind=type(slots).__name__):
                m = _model()
                v4.V4ForCausalLM.mark_spec_rollback(m, slots, np.array([33, 44]))
                self.assertEqual([False, False, True, False, False, True],
                                 m._spec_reject.tolist())
                self.assertEqual([-1, -1, 33, -1, -1, 44], m._spec_draft.tolist())

    def test_no_drafts_sets_the_flag_only(self):
        m = _model()
        v4.V4ForCausalLM.mark_spec_rollback(m, [1])
        self.assertEqual([False, True, False, False, False, False], m._spec_reject.tolist())
        self.assertEqual([-1] * 6, m._spec_draft.tolist())


if __name__ == "__main__":
    unittest.main()

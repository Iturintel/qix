"""DeepSeek-V4 MTP: the verify step makes no host wait before its replay for the
mask or the spec slots (the async MTP reserve-for-accept work, A4,
"a prerequisite found by the Nsight capture").

THE TWO WAITS (2026-11-20 Nsight capture
at c16 on an RTX 5090, finding F5).
- The verify mask. The model runner holds it on the host (numpy) and copies it
  to the device. `V4ForCausalLM.forward` then turned the device tensor back into
  a host list with `.tolist()` (`_host_mask`): a device-to-host copy plus a
  stream sync on every verify step. Now the runner also hands the host copy
  (`GenerationModelRunner._hand_host_inputs` -> `V4ForCausalLM._host_verify_mask`)
  and `_host_mask` reads that.
- The spec slots. `GenerationModelRunner._spec_slot_kwarg` built the slot tensor
  with `torch.as_tensor(slots, device=cuda)`: a copy from pageable memory that
  waits for the stream. Now it goes through `_to_device` (pinned memory,
  `non_blocking=True`).

WHAT IS PINNED HERE, on the CPU:
- through the REAL `GenerationModelRunner._forward_impl` around the tiny V4 with
  its MTP block (`tests/v4_mtp_accept_driver.py`), over prompts, verify steps and
  steps that mix both: no read of the device verify mask, ever (the mask the
  model gets is wrapped so that any read raises), and the model holds the
  runner's host mask during the call and nothing after it;
- the tokens, draft store, reject flags and MTP window K/V are those of the same
  scenario where the model reads the device mask (bit for bit);
- `_host_mask`: the host copy wins, a host copy of another length raises, the
  device tensor is still read when no host copy is given;
- `_spec_slot_kwarg`: on a CUDA device, one pin and one `non_blocking=True` copy
  of the same values, no `torch.as_tensor(..., device=...)`; on the CPU, the same
  values and no pin;
- a model without `takes_host_rows` gets no host attributes;
- a raise entering the model's profile span, or while the model's arguments
  are built, leaves neither host attribute set (review C2).

NOT COVERED: any GPU timing, whether the pinned copy really does not wait (CUDA
behaviour), the lifetime of the pinned block (PyTorch's caching host allocator).
GPU scripts run on an RTX 5090 on 2026-11-20 measured the
first two.

``PYTHONPATH=python python tests/test_mtp_verify_host_waits.py``
"""
from __future__ import annotations

import copy
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

import v4_mtp_accept_driver as drv  # noqa: E402
import tnd.models.deepseek_v4_runner as v4  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402

# Six requests on the model's own drafts: prompts arriving beside verify rows, a
# chunked prompt, and pure verify steps between them.
SCENARIO = {"eos": [], "steps": 24, "consumer": "serve", "reqs": [
    {"rid": 1, "prompt_len": 9, "max_new": 14},
    {"rid": 2, "prompt_len": 11, "max_new": 12},
    {"rid": 3, "prompt_len": 6, "arrive": 2, "chunk": 3, "max_new": 12},
    {"rid": 4, "prompt_len": 13, "arrive": 1, "max_new": 10},
    {"rid": 5, "prompt_len": 8, "arrive": 4, "max_new": 12},
    {"rid": 6, "prompt_len": 10, "arrive": 3, "max_new": 12}]}


class DeviceRead(AssertionError):
    pass


class NoReadMask(torch.Tensor):
    """A verify mask that raises on every way of reading its values on the host.
    `len()` and `.shape` stay readable: they are host metadata."""

    def _no(self, *a, **k):
        raise DeviceRead("the device verify mask was read on the host")

    tolist = item = cpu = numpy = __bool__ = __iter__ = __int__ = __index__ = _no

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        # Indexing or a torch op on the mask would compute from its values;
        # in the served path it only travels to `_host_mask`.
        if getattr(func, "__name__", "") in ("__len__", "__get__", "dim", "size"):
            return super().__torch_function__(func, types_, args, kwargs or {})
        raise DeviceRead(f"the device verify mask was used: {getattr(func, '__name__', func)}")


class _Watch:
    """Wraps `V4ForCausalLM.forward`: hands the model a `NoReadMask` view of the
    verify mask (optional) and records, per call, the mask and the host mask the
    model held."""

    def __init__(self, guard: bool):
        self.guard, self.calls = guard, []
        self.orig = v4.V4ForCausalLM.forward

    def __call__(self, model, *a, **kw):
        m = kw.get("spec_verify_mask")
        host = getattr(model, "_host_verify_mask", None)
        self.calls.append((None if m is None else m.clone(),
                           None if host is None else np.array(host, copy=True)))
        if self.guard and m is not None:
            kw["spec_verify_mask"] = m.as_subclass(NoReadMask)
        return self.orig(model, *a, **kw)


def _run(watch: _Watch, ignore_host: bool = False):
    """The scenario through the real runner; the trace and the runner's model."""
    built = []
    real_build = drv.build_runner

    def build(eos):
        r = real_build(eos)
        built.append(r.model)
        return r
    def forward(model, *a, **kw):        # a function, so it binds like the method
        return watch(model, *a, **kw)
    patches = [mock.patch.object(v4.V4ForCausalLM, "forward", forward),
               mock.patch.object(drv, "build_runner", build)]
    if ignore_host:
        real = v4._host_mask
        patches.append(mock.patch.object(v4, "_host_mask", lambda m, host=None: real(m)))
    for p in patches:
        p.start()
    try:
        trace = drv.run(copy.deepcopy(SCENARIO))
    finally:
        for p in reversed(patches):
            p.stop()
    return trace, built[-1]


class VerifyMaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.watch = _Watch(guard=True)
        cls.trace, cls.model = _run(cls.watch)

    def test_the_scenario_has_verify_steps_and_mixed_steps(self):
        masks = [m for m, _ in self.watch.calls if m is not None]
        self.assertGreaterEqual(len(masks), 5)
        self.assertTrue(any(not bool(m.all()) for m in masks), "no step mixes verify and other rows")
        self.assertTrue(any(bool(m.all()) for m in masks), "no pure verify step")

    def test_the_model_holds_the_runners_host_mask_during_the_call(self):
        for i, (m, host) in enumerate(self.watch.calls):
            if m is None:
                self.assertIsNone(host, f"call {i}: a host mask without a device mask")
                continue
            self.assertIsNotNone(host, f"call {i}: no host mask handed")
            self.assertEqual(m.tolist(), [bool(v) for v in host], f"call {i}")

    def test_nothing_is_left_on_the_model_after_the_call(self):
        self.assertIsNone(getattr(self.model, "_host_verify_mask", None))
        self.assertIsNone(getattr(self.model, "_host_rows", None))

    def test_same_result_as_reading_the_device_mask(self):
        ref, _ = _run(_Watch(guard=False), ignore_host=True)
        self.assertEqual(ref["outputs"], self.trace["outputs"])
        self.assertEqual(len(ref["steps"]), len(self.trace["steps"]))
        for k, (a, b) in enumerate(zip(ref["steps"], self.trace["steps"])):
            self.assertEqual(a["rows"], b["rows"], f"step {k}")
            for key in ("draft", "reject", "mtp_kv"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"step {k} {key}")


class HostMaskTest(unittest.TestCase):
    def test_the_host_copy_wins_and_the_device_is_not_read(self):
        dev = torch.tensor([True, False, True]).as_subclass(NoReadMask)
        self.assertEqual([True, False, True],
                         v4._host_mask(dev, np.array([True, False, True])))

    def test_a_host_copy_of_another_batch_raises(self):
        dev = torch.tensor([True, False]).as_subclass(NoReadMask)
        with self.assertRaisesRegex(ValueError, "another batch"):
            v4._host_mask(dev, np.array([True, False, True]))

    def test_no_host_copy_reads_the_tensor(self):
        self.assertEqual([False, True], v4._host_mask(torch.tensor([False, True])))
        self.assertIsNone(v4._host_mask(None, np.array([True])))


def _runner(device: str, model=None):
    r = object.__new__(GenerationModelRunner)
    r.model = model or types.SimpleNamespace(spec_slots_available=True, spec_active=True,
                                             _spec_slot_space=4)
    r.device = device
    return r


class SpecSlotCopyTest(unittest.TestCase):
    BATCH = {"spec_slots": np.array([1, -1, 3], dtype=np.int32)}

    def test_cuda_device_pins_and_copies_without_blocking(self):
        pins, tos = [], []

        def pin(t):
            pins.append(t.clone())
            return t

        def to(t, *a, **kw):
            tos.append((a, kw))
            return t

        def as_tensor(*a, **kw):
            raise AssertionError(f"torch.as_tensor called with {kw}: a pageable copy")
        with mock.patch.object(torch.Tensor, "pin_memory", pin), \
                mock.patch.object(torch.Tensor, "to", to), \
                mock.patch.object(torch, "as_tensor", as_tensor):
            kw = _runner("cuda")._spec_slot_kwarg(self.BATCH, 3)
        self.assertEqual(1, len(pins))
        self.assertEqual([1, 4, 3], pins[0].tolist())
        self.assertEqual(torch.int32, pins[0].dtype)
        self.assertEqual([((torch.device("cuda"),), {"non_blocking": True})], tos)
        self.assertEqual([1, 4, 3], kw["spec_slots"].tolist())

    def test_cpu_device_same_values_and_no_pin(self):
        def pin(t):
            raise AssertionError("pin_memory on a CPU device")
        with mock.patch.object(torch.Tensor, "pin_memory", pin):
            kw = _runner("cpu")._spec_slot_kwarg(self.BATCH, 3)
        t = kw["spec_slots"]
        self.assertEqual(([1, 4, 3], torch.int32, "cpu"), (t.tolist(), t.dtype, t.device.type))

    def test_no_kwarg_without_mtp(self):
        m = types.SimpleNamespace(spec_slots_available=False, spec_active=False)
        self.assertEqual({}, _runner("cuda", m)._spec_slot_kwarg(self.BATCH, 3))


class Boom(RuntimeError):
    pass


class HandOverOnErrorTest(unittest.TestCase):
    """An exception between the hand-over and the end of the model call leaves
    neither host attribute set on the model (review C2: the hand-over sits inside
    the `try` whose `finally` clears it)."""

    @staticmethod
    def _verify_step():
        """A runner whose two requests are prefilled, and the batch of their
        first verify step."""
        r = drv.build_runner([])
        reqs = [drv.Req({"rid": 1, "prompt_len": 9}, 0), drv.Req({"rid": 2, "prompt_len": 7}, 1)]
        order, batch = drv.make_batch([(rq, rq.row()) for rq in reqs])
        drv._fold_step(order, r.forward(batch, drv.SamplingParams(temperature=0), None))
        order, batch = drv.make_batch([(rq, rq.row()) for rq in reqs])
        assert all(row[0] == "verify" for _, row in order)
        return r, batch

    def _assert_cleared(self, r):
        self.assertIsNone(getattr(r.model, "_host_verify_mask", None))
        self.assertIsNone(getattr(r.model, "_host_rows", None))

    def test_a_raise_entering_the_model_span(self):
        import tnd.model_runner as mr
        r, batch = self._verify_step()
        real = mr.STEP_PROFILE.span

        def span(name, *a, **kw):
            if name == "bridge_model":
                raise Boom("span")
            return real(name, *a, **kw)
        with mock.patch.object(mr.STEP_PROFILE, "span", span), self.assertRaises(Boom):
            r.forward(batch, drv.SamplingParams(temperature=0), None)
        self._assert_cleared(r)

    def test_a_raise_building_the_model_arguments(self):
        r, batch = self._verify_step()
        with mock.patch.object(GenerationModelRunner, "_spec_slot_kwarg",
                               side_effect=Boom("slots")), self.assertRaises(Boom):
            r.forward(batch, drv.SamplingParams(temperature=0), None)
        self._assert_cleared(r)


class HandOverTest(unittest.TestCase):
    def test_a_model_without_the_flag_gets_nothing(self):
        m = types.SimpleNamespace()
        r = _runner("cpu", m)
        r._hand_host_inputs({"query_start_loc": np.array([0, 1]), "positions": np.array([5])},
                            1, 1, np.array([True]))
        r._hand_host_inputs(None)
        self.assertEqual({}, vars(m))

    def test_set_then_cleared(self):
        m = types.SimpleNamespace(takes_host_rows=True)
        r = _runner("cpu", m)
        mask = np.array([True, False])
        r._hand_host_inputs({"query_start_loc": np.array([0, 2, 3, 9]),
                             "positions": np.arange(9)}, 2, 3, mask)
        self.assertIs(mask, m._host_verify_mask)
        self.assertEqual([0, 2, 3], m._host_rows[0].tolist())
        self.assertEqual([0, 1, 2], m._host_rows[1].tolist())
        r._hand_host_inputs(None)
        self.assertIsNone(m._host_verify_mask)
        self.assertIsNone(m._host_rows)


if __name__ == "__main__":
    unittest.main()

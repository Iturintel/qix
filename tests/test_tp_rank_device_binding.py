"""A TP rank's forward must run on that rank's GPU, from ANY thread.

The defect this pins, measured on 8xH200 at TP=8::

    RuntimeError: Expected all tensors to be on the same device, but got index
    is on cuda:0, different from other tensors on cuda:7
      tnd/models/deepseek.py:235 in _vocab_parallel_embed

Two facts produced it, and both have to be fixed for the run to work:

1. ``--device`` defaults to the bare string ``"cuda"``, which torch resolves
   against the CURRENT device of the thread evaluating it.
2. ``torch.cuda.set_device`` is THREAD-LOCAL. ``serve.py`` calls it on the main
   thread, so the weights land on ``cuda:<tp_rank>`` -- but the C++ ServeLoop
   runs the forward bridge on its own driver thread, where the current device
   is still ``cuda:0``.

Rank 0 was unaffected (0 == 0). Every TP=1 run was unaffected. The TP=2 parity
rig (``tests/test_ep_parity_deepseek.py``) was unaffected because torchrun
children call the model directly and never cross the driver thread. So the
whole existing suite was green while no rank above 0 could serve a token.

**These tests therefore run the forward FROM A NON-MAIN THREAD**, which is the
only shape that reproduces it. They need no GPU: the device-resolution half is
a pure function, and the thread-pinning half is asserted behaviourally through
a fake ``torch.cuda`` rather than by grepping the source.

    python3 -m pytest tests/test_tp_rank_device_binding.py -v
"""
from __future__ import annotations

import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


# ---------------------------------------------------------------------------
# 1. resolve_tp_device -- the pure half
# ---------------------------------------------------------------------------
class ResolveTpDeviceTest(unittest.TestCase):
    """`serve.resolve_tp_device` names the index so no thread has to guess."""

    @staticmethod
    def _fn():
        from tnd.serve import resolve_tp_device
        return resolve_tp_device

    def test_bare_cuda_at_tp8_becomes_the_rank_device(self):
        """The defect, in one line: rank 7 must get cuda:7, not 'cuda'."""
        resolve = self._fn()
        for rank in range(8):
            self.assertEqual(resolve("cuda", 8, rank), f"cuda:{rank}")

    def test_rank_zero_also_gets_an_index(self):
        """Rank 0 is where the bug HIDES, so it must not be special-cased.

        'cuda' happens to resolve to cuda:0 on the driver thread, so rank 0
        works either way -- and that accident is exactly why the defect
        survived. Making rank 0 explicit keeps the ranks uniform, so a future
        reader cannot conclude from rank 0's behaviour that bare 'cuda' is fine.
        """
        self.assertEqual(self._fn()("cuda", 8, 0), "cuda:0")

    def test_tp1_is_left_alone(self):
        """One rank has no ambiguity; rewriting it changes the single-GPU path."""
        self.assertEqual(self._fn()("cuda", 1, 0), "cuda")

    def test_an_explicit_device_is_never_overridden(self):
        """`--device cuda:3` was the only workaround before this existed."""
        self.assertEqual(self._fn()("cuda:3", 8, 7), "cuda:3")

    def test_non_cuda_devices_pass_through(self):
        resolve = self._fn()
        for dev in ("cpu", "meta"):
            self.assertEqual(resolve(dev, 8, 5), dev)

    def test_whitespace_does_not_defeat_the_match(self):
        self.assertEqual(self._fn()(" cuda ", 4, 2), "cuda:2")


# ---------------------------------------------------------------------------
# 2. _pin_thread_device -- the half a flag cannot cover
# ---------------------------------------------------------------------------
class _FakeCuda:
    """Records `set_device` per thread, the way torch actually scopes it."""

    def __init__(self, available: bool = True):
        self._available = available
        self.calls: list[tuple[str, object]] = []
        self._lock = threading.Lock()

    def is_available(self) -> bool:
        return self._available

    def set_device(self, device) -> None:
        with self._lock:
            self.calls.append((threading.current_thread().name, device))

    def devices_set_on(self, thread_name: str) -> list:
        return [d for (t, d) in self.calls if t == thread_name]


class PinThreadDeviceTest(unittest.TestCase):
    """The runner pins its OWN thread, once, and never fails a forward over it."""

    def setUp(self):
        import torch

        from tnd import model_runner

        self.torch = torch
        self.mr = model_runner
        self._real_cuda = torch.cuda
        self.fake = _FakeCuda()
        torch.cuda = self.fake                      # noqa: SLF001 — test seam
        # Each test gets a clean thread-local, or an earlier pin leaks in.
        self.mr._thread_device = threading.local()

    def tearDown(self):
        self.torch.cuda = self._real_cuda

    def _pin_on_new_thread(self, device, name="driver-thread", times=1):
        """Call `_pin_thread_device` `times` from one fresh non-main thread."""
        errors: list[BaseException] = []

        def body():
            try:
                for _ in range(times):
                    self.mr._pin_thread_device(device)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        t = threading.Thread(target=body, name=name)
        t.start()
        t.join(10)
        self.assertFalse(t.is_alive(), "pin thread hung")
        if errors:
            raise errors[0]
        return name

    def test_a_foreign_thread_is_pinned_to_the_runners_device(self):
        """THE REGRESSION. The driver thread must adopt cuda:7, not cuda:0."""
        name = self._pin_on_new_thread("cuda:7")
        self.assertEqual(
            self.fake.devices_set_on(name), ["cuda:7"],
            "the forward's thread was never pinned to the rank's device -- "
            "this is the 8xH200 rank-7 failure",
        )

    def test_the_pin_happens_once_per_thread(self):
        """Once per forward is the hot path; it must not re-enter the driver."""
        name = self._pin_on_new_thread("cuda:7", times=25)
        self.assertEqual(
            self.fake.devices_set_on(name), ["cuda:7"],
            "set_device was called more than once on one thread",
        )

    def test_each_thread_is_pinned_separately(self):
        """set_device is thread-local, so the memo must be too.

        A module-level `_pinned = True` would make the FIRST thread pin and
        every later one silently skip -- the original bug, reintroduced behind
        a cache.
        """
        self._pin_on_new_thread("cuda:7", name="driver-a")
        self._pin_on_new_thread("cuda:7", name="driver-b")
        self.assertEqual(self.fake.devices_set_on("driver-a"), ["cuda:7"])
        self.assertEqual(self.fake.devices_set_on("driver-b"), ["cuda:7"])

    def test_a_device_change_on_one_thread_is_honoured(self):
        """The memo keys on the device, not merely on "have I run"."""
        errors: list[BaseException] = []

        def body():
            try:
                self.mr._pin_thread_device("cuda:1")
                self.mr._pin_thread_device("cuda:2")
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        t = threading.Thread(target=body, name="switcher")
        t.start(); t.join(10)
        if errors:
            raise errors[0]
        self.assertEqual(
            self.fake.devices_set_on("switcher"), ["cuda:1", "cuda:2"])

    def test_cpu_device_is_a_no_op(self):
        name = self._pin_on_new_thread("cpu", name="cpu-thread")
        self.assertEqual(self.fake.devices_set_on(name), [])

    def test_no_cuda_build_is_a_no_op(self):
        self.torch.cuda = _FakeCuda(available=False)
        name = self._pin_on_new_thread("cuda:7", name="nocuda-thread")
        self.assertEqual(self.torch.cuda.devices_set_on(name), [])

    def test_a_failing_set_device_does_not_kill_the_forward(self):
        """A pin that cannot happen is a warning, not a dead in-flight batch.

        `forward` raising here would drain every in-flight request to
        failed{engine_unavailable} and exit the server non-zero -- a far worse
        outcome than running on the wrong device and saying so.
        """
        class Exploding(_FakeCuda):
            def set_device(self, device):
                raise RuntimeError("invalid device ordinal")

        self.torch.cuda = Exploding()
        self._pin_on_new_thread("cuda:7", name="boom-thread")  # must not raise


# ---------------------------------------------------------------------------
# 3. `forward` ITSELF pins -- the call site, asserted by running it
# ---------------------------------------------------------------------------
class _StubRunner:
    """The smallest object `ModelRunner.forward` will accept.

    `forward` is called as an unbound function against this, so the test
    exercises the REAL code path -- including the pin call site -- without
    loading a model. A stub whose `_forward_impl` records the calling thread
    is enough to prove both that the forward ran and that it ran pinned.
    """

    def __init__(self, device):
        self.device = device
        self._forward_lock = threading.Lock()
        self._overlap_mode = False
        self.impl_calls = 0

    def _validate_batch_indices(self, batch):
        return None

    def _forward_impl(self, batch, sampling_params, output_token_ids):
        self.impl_calls += 1
        return {"ok": True}


class ForwardPinsItsThreadTest(unittest.TestCase):
    """The regression that a deleted pin call must not survive.

    Section 2 tests `_pin_thread_device` in isolation, so removing the single
    line in `forward` that CALLS it left every one of them green -- the helper
    was still correct, and nothing used it. Mutating the call site is what
    exposed that, so this class runs `forward` itself.
    """

    def setUp(self):
        import torch

        from tnd import model_runner

        self.torch = torch
        self.mr = model_runner
        self._real_cuda = torch.cuda
        self.fake = _FakeCuda()
        torch.cuda = self.fake
        self.mr._thread_device = threading.local()

    def tearDown(self):
        self.torch.cuda = self._real_cuda

    def test_forward_pins_the_thread_it_runs_on(self):
        runner = _StubRunner("cuda:7")
        forward = self.mr.GenerationModelRunner.forward
        out, errors = {}, []

        def body():
            try:
                out["r"] = forward(runner, {}, None, None)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        t = threading.Thread(target=body, name="cpp-driver")
        t.start(); t.join(30)
        self.assertFalse(t.is_alive(), "forward hung")
        if errors:
            raise errors[0]

        self.assertEqual(out["r"], {"ok": True})
        self.assertEqual(runner.impl_calls, 1, "the forward body never ran")
        self.assertEqual(
            self.fake.devices_set_on("cpp-driver"), ["cuda:7"],
            "forward() did not pin its own thread -- remove the "
            "_pin_thread_device call and rank 7 gathers cuda:0 indices "
            "against cuda:7 weights, which is the 8xH200 failure",
        )

    def test_the_pin_precedes_the_forward_body(self):
        """Order matters: pinning after the work is pinning nothing.

        The body records the devices already set when it runs, so a pin moved
        below `_forward_impl` leaves this list empty.
        """
        seen: list[list] = []

        class OrderingStub(_StubRunner):
            def _forward_impl(inner, batch, sampling_params, output_token_ids):  # noqa: N805
                seen.append(self.fake.devices_set_on("cpp-driver"))
                return {"ok": True}

        runner = OrderingStub("cuda:5")
        forward = self.mr.GenerationModelRunner.forward
        t = threading.Thread(
            target=lambda: forward(runner, {}, None, None), name="cpp-driver")
        t.start(); t.join(30)

        self.assertEqual(
            seen, [["cuda:5"]],
            "the device was not pinned before the forward body executed",
        )


# ---------------------------------------------------------------------------
# 4. The two halves compose
# ---------------------------------------------------------------------------
class CompositionTest(unittest.TestCase):
    """What an operator actually gets: `--device cuda` at TP=8, rank 7."""

    def test_resolved_device_is_what_the_foreign_thread_pins_to(self):
        import torch

        from tnd import model_runner
        from tnd.serve import resolve_tp_device

        device = resolve_tp_device("cuda", 8, 7)
        self.assertEqual(device, "cuda:7")

        real_cuda, fake = torch.cuda, _FakeCuda()
        torch.cuda = fake
        model_runner._thread_device = threading.local()
        try:
            t = threading.Thread(
                target=lambda: model_runner._pin_thread_device(device),
                name="cpp-driver",
            )
            t.start(); t.join(10)
        finally:
            torch.cuda = real_cuda

        self.assertEqual(
            fake.devices_set_on("cpp-driver"), ["cuda:7"],
            "the rank's device did not survive the hop to the driver thread",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

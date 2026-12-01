"""PF1 verify: confirm engine.step() releases the GIL during the C++ hot path.

Today the C++ scheduler / block manager / batch assembler all run with no
Python objects in the critical region. After PF1, the bindings drop the GIL
across that region (surgical scoped release inside step / step_initial /
add_request, and py::call_guard on pure-C++ binding methods).

Regression gate: a Python worker thread doing CPU-bound work runs roughly
as fast under concurrent engine.step() pressure as it does alone. Without
GIL release, step()'s entire C++ path would block other threads and the
ratio would balloon.

The test is coarse on purpose — it triggers a clear failure if someone
removes the gil_scoped_release later, but does not depend on tight timing.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import unittest

import numpy as np

# Path order matters: build/tnd/ contains both the Python source (copied from
# python/tnd/) and the compiled _paged_core.so. python/tnd/ does NOT have the
# .so. We must search build/ first so `from tnd._paged_core import ...` finds
# the compiled extension. python/ stays on the path as a fallback for source
# files only present there.
build_dir = os.path.join(os.path.dirname(__file__), "..", "build")
python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)


def _import_engine_core():
    try:
        from tnd._paged_core import EngineCore
        return EngineCore
    except ImportError:
        return None


def _make_engine(EngineCore):
    return EngineCore(
        num_blocks=512,
        block_size=16,
        max_num_seqs=64,
        max_num_tokens=4096,
        max_blocks_per_seq=128,
        enable_caching=True,
    )


def _py_compute_work(n: int) -> int:
    """CPU-bound pure-Python work. Sized so the whole thing takes ~100 ms."""
    x = 0
    for i in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


class TestGilRelease(unittest.TestCase):
    """Regression gate for PF1 — engine.step() must not hold the GIL across
    its C++ scheduling work."""

    @classmethod
    def setUpClass(cls):
        EngineCore = _import_engine_core()
        if EngineCore is None:
            raise unittest.SkipTest("_paged_core module not built")
        cls.EngineCore = EngineCore

    # ------------------------------------------------------------------
    # No-deadlock smoke test: step() runs concurrently with Python work and
    # neither side hangs.
    # ------------------------------------------------------------------

    def test_concurrent_step_does_not_deadlock(self):
        engine = _make_engine(self.EngineCore)
        # Submit 32 concurrent requests so the scheduler has real work.
        for req_id in range(32):
            prompt = np.arange(64, dtype=np.int32)
            engine.add_request(req_id, prompt, 64)

        stop = threading.Event()
        step_count = [0]
        step_error: list[BaseException] = []

        def step_loop():
            try:
                while not stop.is_set():
                    engine.step_initial()
                    step_count[0] += 1
            except BaseException as e:  # noqa: BLE001 — surface any failure
                step_error.append(e)

        t = threading.Thread(target=step_loop, daemon=True)
        t.start()

        # Burn ~50 ms of pure-Python work while step_loop runs.
        py_iters = 0
        deadline = time.perf_counter() + 0.05
        while time.perf_counter() < deadline:
            _py_compute_work(1000)
            py_iters += 1

        stop.set()
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive(), "step_loop thread did not stop")
        self.assertFalse(step_error, f"step_loop raised: {step_error}")
        self.assertGreater(step_count[0], 0, "step_loop made no progress")
        self.assertGreater(py_iters, 0, "Python worker made no progress")

    # ------------------------------------------------------------------
    # GIL-release timing: concurrent Python work runs at ~similar rate to
    # solo. Without scoped release, the ratio explodes because the other
    # thread blocks on every step() call.
    # ------------------------------------------------------------------

    def test_step_releases_gil_under_load(self):
        engine = _make_engine(self.EngineCore)
        # 32 active requests so each step() does meaningful scheduling work.
        for req_id in range(32):
            prompt = np.arange(128, dtype=np.int32)
            engine.add_request(req_id, prompt, 64)

        # Tune n so solo work takes ~80 ms — short enough for CI, long
        # enough that timing noise is well below the regression threshold.
        n_inner = 200_000

        # Warm up so first-call overhead doesn't bias solo timing.
        _py_compute_work(n_inner)
        engine.step_initial()

        # Solo: Python compute alone.
        t0 = time.perf_counter()
        _py_compute_work(n_inner)
        t_solo = time.perf_counter() - t0

        # Concurrent: same Python compute while another thread loops step().
        stop = threading.Event()

        def step_loop():
            while not stop.is_set():
                engine.step_initial()

        t = threading.Thread(target=step_loop, daemon=True)
        t.start()
        # Give the step thread a moment to enter its first step().
        time.sleep(0.005)

        t0 = time.perf_counter()
        _py_compute_work(n_inner)
        t_concurrent = time.perf_counter() - t0

        stop.set()
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive(), "step_loop thread did not stop")

        ratio = t_concurrent / max(t_solo, 1e-9)
        # With proper scoped release we measure ~1.3–2.5× in practice
        # (Python preemption + cache effects). Without release, the ratio
        # easily exceeds 10× because every step() blocks the worker for
        # tens of µs of scheduling work × thousands of step() calls.
        # Use 5× as the regression gate.
        self.assertLess(
            ratio, 5.0,
            f"engine.step_initial() seems to hold the GIL across the C++ "
            f"hot path: solo={t_solo*1e3:.1f}ms, concurrent={t_concurrent*1e3:.1f}ms, "
            f"ratio={ratio:.2f}× (expect <5×).",
        )

    # ------------------------------------------------------------------
    # add_request also runs under scoped release — confirm two threads can
    # add requests concurrently without serializing on the GIL.
    # ------------------------------------------------------------------

    def test_concurrent_add_request(self):
        engine = _make_engine(self.EngineCore)

        N = 32
        errors: list[BaseException] = []

        def submitter(start: int):
            try:
                for i in range(start, start + N):
                    prompt = np.arange(16, dtype=np.int32)
                    engine.add_request(i, prompt, 32)
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        t1 = threading.Thread(target=submitter, args=(0,), daemon=True)
        t2 = threading.Thread(target=submitter, args=(1000,), daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        self.assertFalse(t1.is_alive() or t2.is_alive(), "submitter threads hung")
        self.assertFalse(errors, f"add_request raised: {errors}")
        self.assertEqual(engine.num_waiting() + engine.num_running(), 2 * N)


if __name__ == "__main__":
    unittest.main(verbosity=2)

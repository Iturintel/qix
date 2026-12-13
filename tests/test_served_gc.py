"""GPU-free tests for Python's collector on the served path (python/tnd/served_gc.py).

Under the EP convoy a pause on one rank's driver thread longer than its host slack
(about 9 ms of a 10.9 ms decode step, 4x B300 EP4) stalls every rank. The library path
froze its heap after warm-up (tnd.worker, item A3); the served path never did. These
tests pin the three parts of the fix: the freeze itself, the pause monitor that measures
what is left, and the place in tnd.serve where the freeze runs.
"""
from __future__ import annotations

import ast
import gc
import os
import unittest

from tnd import served_gc


class FreezeAfterWarm(unittest.TestCase):
    def tearDown(self):
        served_gc.unfreeze()
        gc.enable()

    def test_moves_the_warm_heap_out_of_reach_and_turns_automatic_collection_off(self):
        gc.unfreeze()
        warm = []
        for i in range(2000):           # a heap with cycles, as a model's modules have
            node = {"i": i}
            node["self"] = node
            warm.append(node)
        line = served_gc.freeze_after_warm("test", env={})
        self.assertGreaterEqual(gc.get_freeze_count(), len(warm))
        self.assertFalse(gc.isenabled(), "no automatic collection may start inside a served step")
        self.assertIn("gc.freeze() applied [test]", line)
        # unfreeze() gives the teardown the collector it had before
        served_gc.unfreeze()
        self.assertEqual(gc.get_freeze_count(), 0)
        self.assertTrue(gc.isenabled())
        # the A/B switch the library path reads skips both
        line = served_gc.freeze_after_warm("test", env={"TND_DISABLE_GC_FREEZE": "1"})
        self.assertEqual(gc.get_freeze_count(), 0)
        self.assertTrue(gc.isenabled())
        self.assertIn("skipped", line)


class IdleCollectorBetweenSteps(unittest.TestCase):
    def tearDown(self):
        gc.enable()

    def test_collects_at_the_first_idle_due_step_or_the_forced_one(self):
        runs = []
        c = served_gc.IdleCollector(interval=4, collect=lambda: runs.append(1))
        gc.enable()                                     # automatic collection on: never collects
        self.assertFalse(c.after_step(4, idle=True))
        gc.disable()
        self.assertFalse(c.after_step(3, idle=True))    # not due yet
        self.assertFalse(c.after_step(4, idle=False))   # due, but busy
        self.assertFalse(c.after_step(5, idle=False))
        self.assertTrue(c.after_step(6, idle=True))     # first idle step on or after 4
        self.assertFalse(c.after_step(7, idle=True))    # next due is 8, on every rank
        self.assertTrue(c.after_step(8, idle=True))
        for step in range(9, 16):                       # busy through 12 and past it
            self.assertFalse(c.after_step(step, idle=False))
        self.assertTrue(c.after_step(16, idle=False))   # due 12 + interval 4: forced
        self.assertEqual((len(runs), c.collections, c.forced), (3, 3, 1))
        with self.assertRaises(ValueError):
            served_gc.IdleCollector(interval=0)


class TheStepCallbackCollectsBetweenSteps(unittest.TestCase):
    def test_the_served_forward_callback_drives_the_idle_collector(self):
        """H2: `make_forward_cb` calls `IdleCollector.after_step` once per step. A
        step that finished every row is idle; an EP convoy step never is."""
        import numpy as np
        try:
            from tnd.serve import make_forward_cb
        except ImportError as exc:  # torch missing: the serving module cannot load
            self.skipTest(f"tnd.serve not importable: {exc}")

        class _Runner:
            eos_token_ids = None

            def forward(self, batch, sp, ids):
                return {"req_ids": np.array([1]), "tokens": np.array([5]),
                        "finished": np.array([batch["done"]])}

        cb = make_forward_cb(_Runner())
        ran = []
        cb.gc_idle._collect = lambda: ran.append(1)
        cb.gc_idle.interval = cb.gc_idle._due = 2
        was = gc.isenabled()
        gc.disable()
        try:
            # Steps 1-3 busy, step 4 idle but an EP step, step 5 idle: the due
            # collection (step 2) is forced at step 4, the next due is 6.
            for done, ep in ((False, None), (False, None), (False, None),
                             (True, {}), (True, None)):
                cb({"num_reqs": 1, "done": done, "ep_lockstep": ep}, {}, None)
        finally:
            if was:
                gc.enable()
        self.assertEqual((len(ran), cb.gc_idle.forced), (1, 1))


class TheLibraryWorkerCollectsBetweenSteps(unittest.TestCase):
    def test_the_worker_step_drives_the_idle_collector_and_never_idles_a_rank(self):
        """`InferenceWorker._gc_after_step` feeds the same `IdleCollector`
        as the served callback, and `_step_once` calls it after the forward."""
        import types

        import numpy as np
        from tnd.worker import InferenceWorker

        ran = []
        stub = types.SimpleNamespace(
            _rank_ctx=None, _gc_steps=0,
            _gc_idle=served_gc.IdleCollector(interval=2, collect=lambda: ran.append(1)))
        was = gc.isenabled()
        gc.disable()
        try:
            # Step 1 not due; step 2 due but busy; step 3 every row finished: idle.
            for fin in ([False], [False], [True]):
                InferenceWorker._gc_after_step(stub, {"finished": np.array(fin)})
            self.assertEqual((len(ran), stub._gc_steps), (1, 3))
            # A rank-bound worker is never idle: step 4 is due and busy, so only
            # the forced index (due 4 + interval 2 = step 6) collects.
            stub._rank_ctx = object()
            for _ in (4, 5):
                InferenceWorker._gc_after_step(stub, {"finished": np.array([True])})
            self.assertEqual(len(ran), 1)
            InferenceWorker._gc_after_step(stub, {"finished": np.array([True])})
            self.assertEqual((len(ran), stub._gc_idle.forced), (2, 1))
        finally:
            if was:
                gc.enable()
        # The wiring: `_step_once` calls `_gc_after_step`, `__init__` the freeze.
        import inspect
        self.assertIn("self._gc_after_step(", inspect.getsource(InferenceWorker._step_once))
        self.assertIn("served_gc.freeze_after_warm(", inspect.getsource(InferenceWorker.__init__))


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class GcPausesByGeneration(unittest.TestCase):
    def test_times_each_collection_and_counts_the_ones_past_the_slack(self):
        clk = _Clock()
        p = served_gc.GcPauses(clock=clk)
        # a stop with no start (installed mid-collection) is not a sample
        p("stop", {"generation": 2})
        for gen, ms in ((0, 0.2), (0, 0.3), (1, 1.5), (2, 25.0)):
            p("start", {"generation": gen})
            clk.t += ms / 1e3
            p("stop", {"generation": gen, "collected": 0, "uncollectable": 0})
        s = p.summary()
        self.assertEqual((s["gen0"]["n"], s["gen1"]["n"], s["gen2"]["n"]), (2, 1, 1))
        self.assertAlmostEqual(s["gen2"]["max_ms"], 25.0, places=6)
        self.assertAlmostEqual(s["gen0"]["total_ms"], 0.5, places=6)
        self.assertEqual(s["over_slack"], 1)          # only the 25 ms one exceeds 9 ms
        line = p.line()
        self.assertTrue(line.startswith("[TND_GC] gen0 n=2"))
        self.assertIn("max=25.000ms", line)
        self.assertTrue(line.endswith(": 1"))
        # on with TND_STEP_PROFILE=1 only; installed, it sees a real collection
        self.assertIsNone(served_gc.GcPauses.from_env(env={}))
        q = served_gc.GcPauses.from_env(env={"TND_STEP_PROFILE": "1"})
        try:
            self.assertIn(q, gc.callbacks)
            gc.collect()                                # a real generation-2 collection
            self.assertGreaterEqual(q.summary()["gen2"]["n"], 1)
        finally:
            q.uninstall()
        self.assertNotIn(q, gc.callbacks)
        q.uninstall()                                   # twice is harmless


_SERVE = os.path.join(os.path.dirname(__file__), "..", "python", "tnd", "serve.py")


def _calls(fn: ast.FunctionDef):
    """(line, dotted name) of every call in `fn`, nested defs excluded."""
    out = []

    def name(f):
        if isinstance(f, ast.Name):
            return f.id
        if isinstance(f, ast.Attribute):
            return f"{name(f.value)}.{f.attr}"
        return ""

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Call):
                out.append((child.lineno, name(child.func)))
            walk(child)

    walk(fn)
    return out


class ServedPathFreezes(unittest.TestCase):
    def test_after_the_served_step_warm_before_the_driver_starts(self):
        with open(_SERVE, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_serve_tnd")
        calls = _calls(fn)

        def first(dotted):
            lines = [ln for ln, nm in calls if nm == dotted]
            self.assertTrue(lines, f"_serve_tnd never calls {dotted}")
            return min(lines)

        warm = first("_attach")                         # runs the served-step warm
        freeze = first("served_gc.freeze_after_warm")
        driver = first("serve_thread.start")            # server.serve() starts the driver
        unfreeze = first("served_gc.unfreeze")
        teardown = first("_teardown_runner")
        self.assertLess(warm, freeze)
        self.assertLess(freeze, driver)
        self.assertLess(driver, unfreeze)
        self.assertLess(unfreeze, teardown)


if __name__ == "__main__":
    unittest.main()

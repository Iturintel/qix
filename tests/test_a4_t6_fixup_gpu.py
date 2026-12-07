"""T6, the gate of phase A4 of
the async MTP reserve-for-accept work. GPU only.

THE CLAIM (the plan's law 1): for every verify row behind a verify frame,
fixup(build(c + 1), carry, table) = build(c + gain). So the async loop's step, built on
the host at the lower bound and moved on the device, gives bitwise the logits, window
and compressor arenas, shadows, `_spec_draft` and `_spec_reject` of the sync loop's
step built at the true start, and both replay the same captured verify graph.

HOW. The tiny dummy V4 (tokens depend on the context) is loaded through `LLM` with MTP,
prefix caching off and a fixed pool of 64 blocks; its own engine stays idle. The test
drives the model runner directly with step dicts laid out as the C++ assembler lays them
out (`tests/a4_fixup_util.make_batch`; the C++ fields are pinned by the C++ tests and by
`test_a4_fixup_cpu.EngineCoreBatchTest`). Why not `serve.py`: when this test was written
(A4) the serve path refused the async loop under MTP; since 2026-11-26 it is the default
there. Why not `_paged_core.EngineCore`: the host arm needs the sync
loop's row for the same state and a forced accept or reject, which a second engine
cannot be steered to at a chosen position; the hand-built rows put R1 and R2 exactly at
125 and 126 mod 128. Two settings differ from a served run: `TND_V4_RAGGED=0` (the
checks read what the per-kind verify forward is handed) and `sampled_rows_only = False`
(the arms compare both rows of every verify row). The served ragged road is covered by
tests/test_v4_ragged_spec.py.

The split. Steps N and N+1 of ``low``, ``past``, ``edge`` and ``boundary`` (assembler
layout) are mixed steps. With `TND_V4_RAGGED=0` the model never merges one
(`merges_mixed_step`), so since 055d4ed38 both loops split them over two streams
(`GenerationModelRunner._forward_overlap`) unless the runner's route rule keeps them
whole (`_mixed_route`: ``TND_MIXED_ROUTE=whole``, or a load-time price). A split step is
two model calls, the decode half (the verify rows) and the prompt half. Each arm's
logits are the calls joined (`a4_fixup_util.step_logits`), and
`test_both_arms_took_the_same_route` asserts both arms made the same calls. So by
default this gate compares the async loop's SPLIT step against the sync loop's SPLIT
step; run it once more with ``TND_MIXED_ROUTE=whole`` for whole against whole. It never
compares a split step against a whole one (tests/test_v4_mtp_split_gpu.py does, by
tokens, over served prompts). The JSON report's ``model_calls`` says which ran.

- Host arm: the sync loop's calls (`GenerationModelRunner.forward`), rows at the true
  start, group 0 from the host.
- Fixed arm: the async loop's calls (`forward_launch` / `forward_collect`), rows behind a
  verify frame at c + 1 with nothing copied, flagged in flight and for the shift, the
  trash block after each verify row's list, `max_seq_len` at the upper end.

Scenarios and checks: `A4Checks` in tests/test_a4_fixup_cpu.py.
- ``low`` (c = 125, 126): accept and reject at a block boundary and at 127 mod 128, in
  the assembler's layout and with the verify rows not first and in the middle (F4); the
  non-selecting verify graph.
- ``past`` (c = B - 3, B - 2 for the first block boundary B past `graph_ctx_limit`; 637,
  638 for limit 515): the same cases on the SELECTING verify graph.
- ``edge`` (c = limit - 3, both reject): only the async row's upper end passes the limit;
  the host arm runs with the same ``max_seq_len``, so both take the selecting graph. A
  host arm with its natural value (non-selecting) is printed as an OBSERVATION only
  (the question of the A1 probe T1), not part of the verdict.
Not vacuous: without the shift, without the feed, or with a wrong carry the results
differ, and the fix-up is seen to move R1's positions. A host-against-host repeat checks
that the kernels reproduce; if it fails the run is INVALID, not a fail of A4.

Here only (GPU):
- each verify step of both arms replayed exactly one captured graph, the same key and
  CUDAGraph object in both arms, with no capture and no eager forward during the step;
  ``low`` and ``boundary`` on the non-selecting lane, ``past`` and ``edge`` on the selecting lane that
  `select_kmax_for` names; every key needed was captured at load (F9);
- zero select faults in every arm;
- the async order on the device: a spin kernel queued before step N keeps it pending
  while the host enqueues step N+1, and the test asserts it was still pending when that
  enqueue returned (a host wait anywhere in launch N+1 would fail it);
- with ``TND_V4_WINDOW_PLANES`` on (the run script's second run), the same through the
  plane store.

Run with the sm_120 switches on an RTX 5090: TND_V4_MOE_KERNEL=tiled
TND_V4_INDEX_KERNEL=0 (as run on 2026-11-20).
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)


def _tree() -> str:
    return os.environ.get("A4_TREE") or os.path.dirname(_HERE)


for _sub in ("scripts", "python"):
    _p = os.path.join(_tree(), _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import a4_fixup_util as U  # noqa: E402
import test_a4_fixup_cpu as C  # noqa: E402

#: How long `GpuIO.hold` keeps the device busy before step N: long enough that the
#: host enqueues all of step N and step N+1 while step N still waits behind it.
HOLD_MS = 300


def _gpu_ready() -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "no CUDA device visible"
    try:
        import transformers  # noqa: F401
        import triton  # noqa: F401
        import tnd._paged_core  # noqa: F401
        import make_dummy_v4  # noqa: F401
    except ImportError as e:
        return False, f"import failed: {e}"
    return True, ""


def _sleep_cycles_per_ms() -> float:
    """Clock cycles of `torch.cuda._sleep` per millisecond on this GPU, timed once."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = 20_000_000
    torch.cuda.synchronize()
    start.record()
    torch.cuda._sleep(n)
    end.record()
    end.synchronize()
    return n / max(start.elapsed_time(end), 1e-3)


class GpuIO:
    """The runner calls of `Scenario` on the GPU: the sync loop's `forward`, the async
    loop's `forward_launch` / `forward_collect`, and the async-order tools: ``hold``
    queues a spin kernel of `HOLD_MS` before step N, ``mark`` records an event after
    step N, ``pending`` asks (without waiting) whether it has completed.

    DIAGNOSIS (attempt 2, after attempt 1 found step N complete in every fixed arm):
    between ``hold`` and ``pending`` every call of the functions in `TRACED` is timed on
    the host, with whether the hold's end event had completed before and after it
    (`Event.query`, no wait). The first call during which the hold completes, and that
    lasts about as long as the hold, is where the host waited for the stream. ``diag``
    returns the trace, the hold's measured GPU length and the two launches' host times."""

    #: (owner, method) pairs timed during a fixed arm; owner "runner", "model" or "sampler".
    TRACED = (("runner", "_validate_batch_indices"), ("runner", "_take_plan"),
              ("runner", "_bind_window_planes"), ("runner", "_forward_impl"),
              ("runner", "_in_flight_inputs"), ("runner", "_store_last_tokens"),
              ("runner", "_store_verify_tokens"), ("runner", "_spec_slot_kwarg"),
              ("runner", "_hand_host_inputs"), ("runner", "_splits_mixed_step"),
              ("model", "_pairs_into"), ("model", "_forward_paged"),
              ("model", "_decode_pairs"), ("model", "_verify_carry"),
              ("model", "_shift_from_carry"), ("model", "_write_shift_carry"),
              ("model", "_check_select_faults"), ("model", "_clear_admitted_reject"),
              ("model", "_take_plane_table"), ("model", "_window"),
              ("sampler", "sample"), ("sampler", "sample_rows"))

    def __init__(self, runner, sp):
        self.r, self.sp = runner, sp
        self.cycles = int(_sleep_cycles_per_ms() * HOLD_MS)
        self.tracing, self.trace, self.launches = False, [], []
        self._hold_events = None
        self._t_hold = 0.0
        self._instrument()

    def _instrument(self):
        import inspect
        import time
        owners = {"runner": self.r, "model": self.r.model, "sampler": self.r.sampler}
        for who, name in self.TRACED:
            obj = owners[who]
            if not callable(getattr(type(obj), name, None)):
                continue

            # The class attribute is looked up at each call, so a test that patches the
            # class (the sync trip wire) still sees its patch.
            # Bound through the descriptor protocol, so a staticmethod (`Sampler.sample`)
            # gets no instance argument.
            def wrapped(*a, _obj=obj, _n=name, _name=f"{who}.{name}", **kw):
                fn = inspect.getattr_static(type(_obj), _n).__get__(_obj, type(_obj))
                if not self.tracing:
                    return fn(*a, **kw)
                end = self._hold_events[1]
                d0, t0 = end.query(), time.perf_counter()
                try:
                    return fn(*a, **kw)
                finally:
                    t1 = time.perf_counter()
                    self.trace.append((_name, round((t0 - self._t_hold) * 1e3, 2),
                                       round((t1 - t0) * 1e3, 2), d0, end.query()))
            setattr(obj, name, wrapped)

    def sync(self, batch):
        return self.r.forward(batch, self.sp, None)

    def launch(self, batch, slot):
        import time
        t0 = time.perf_counter()
        self.r.forward_launch(batch, self.sp, None, slot=slot)
        if self.tracing:
            end = self._hold_events[1]
            self.launches.append((slot, round((time.perf_counter() - t0) * 1e3, 2),
                                  end.query()))

    def collect(self, slot):
        return self.r.forward_collect(slot)

    def hold(self):
        import time
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.cuda._sleep(self.cycles)
        end.record()
        self._hold_events, self._t_hold = (start, end), time.perf_counter()
        self.trace, self.launches, self.tracing = [], [], True

    def mark(self):
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def pending(self, ev):
        self.tracing = False
        return not ev.query()

    def diag(self):
        """After the arm's sync: the hold's GPU length (ms), the launches' host times, the
        trace, and the first traced call during which the hold completed."""
        if self._hold_events is None:
            return None
        start, end = self._hold_events
        first = next(((n, at, ms) for n, at, ms, d0, d1 in self.trace if d1 and not d0), None)
        return {"hold_gpu_ms": round(start.elapsed_time(end), 2),
                "launches_ms_holddone": self.launches,
                "hold_completed_during": first, "trace": self.trace}


def _order_figure(d: dict) -> str:
    """The hold's GPU length, each launch's host time and whether the hold had ended when
    it returned, and the traced call during which the hold ended."""
    return (f"hold {d.get('hold_gpu_ms')} ms; launches (slot, ms, hold ended) "
            f"{d.get('launches_ms_holddone')}; hold ended during {d.get('hold_completed_during')}")


def build_llm(model_dir: str):
    from tnd import LLM
    import make_dummy_v4 as D
    k = D.knobs_of(model_dir) if hasattr(D, "knobs_of") else D.KNOBS
    return LLM(model_dir, dtype="bfloat16", device="cuda", block_size=k["block_size"],
               max_num_seqs=k["max_num_seqs"], max_num_batched_tokens=k["max_prefill_tokens"],
               max_prefill_tokens=k["max_prefill_tokens"],
               max_blocks_per_seq=k["max_model_len"] // k["block_size"],
               enable_prefix_caching=False, mtp_speculative=True,
               num_gpu_blocks=64, use_worker=False)


def needed_verify_keys(m, limit: int) -> dict:
    """``{(bucket, lane width): why}`` for every verify step the scenarios run (2 or 3
    verify rows) at every ``max_seq_len`` they reach. A width None is the non-selecting
    graph."""
    g = m._verify_graphs
    out = {}
    scen = {"low": (125, 126)}
    scen["past"] = U.limit_lengths(limit)
    scen["edge"] = U.edge_lengths(limit)
    for name, (l1, l2) in scen.items():
        c = max(l1, l2)
        # step N: 2 verify rows at c + 2; step N+1: 3 rows up to c + 4; the verify-only
        # chain: 2 rows up to c + 6 (two moved steps).
        for rows, msls in ((2, tuple(range(c + 2, c + 7))), (3, (c + 2, c + 3, c + 4))):
            for msl in msls:
                kmax = None if m.cuda_graph_ok(msl) else m.select_kmax_for(msl)
                if msl > limit and kmax is None:
                    out[("no lane", msl)] = f"{name}: max_seq_len {msl} has no selecting bucket"
                    continue
                out[(g.bucket_for(rows), kmax)] = f"{name}: {rows} verify rows, max_seq_len {msl}"
    return out


class T6(C.A4Checks, unittest.TestCase):
    selecting = True

    @classmethod
    def setUpClass(cls):
        ok, why = _gpu_ready()
        model_dir = os.environ.get("A4_DUMMY_DIR")
        if ok and not model_dir:
            ok, why = False, "A4_DUMMY_DIR (a tiny dummy, make_dummy_v4.py --out) unset"
        if not ok:
            # The run script sets A4_REQUIRE_GPU=1, so a gate run cannot pass by skipping.
            if os.environ.get("A4_REQUIRE_GPU") == "1":
                raise RuntimeError(f"T6 cannot run: {why}")
            raise unittest.SkipTest(why)
        from tnd.sampler import SamplingParams
        # `A4Checks` compares what the verify forward is handed (`VerifyInputSpy`), so
        # the mixed steps take the per-kind road, as in the CPU twin (`C.PER_KIND`).
        cls.env = mock.patch.dict(os.environ, C.PER_KIND)
        cls.env.start()
        # unittest skips tearDownClass when setUpClass raises; a class cleanup always runs.
        cls.addClassCleanup(cls.env.stop)
        cls.llm = build_llm(model_dir)
        cls.r = r = cls.llm.runner
        m = r.model
        # The arms compare BOTH rows of every verify row (`U.flat_rows`): the p+1 row
        # feeds the accept decision. The served runner asks for one row per request
        # (`GenerationModelRunner.__init__` sets `sampled_rows_only`), which keeps only
        # the draft row; the full layout is what the CPU twin compares.
        m.sampled_rows_only = False
        cls._check_model(m, r)
        cls.planes = bool(getattr(m, "uses_window_planes", False))
        cls.cols = int(m._bt_like[0])
        cls.sp = SamplingParams(temperature=0, max_new_tokens=8, ignore_eos=True)
        cls.io, cls.vocab = GpuIO(r, cls.sp), (2, 258)
        cls.replays0 = m._verify_graphs.replays
        cls.run_cases()
        cls._planted_control()
        cls._write_report()

    @classmethod
    def _planted_control(cls):
        """The chain's first case again with a host wait planted in launch N+1: after
        the store write, a `.item()` on a fresh device tensor (test-side only)."""
        from tnd.model_runner import GenerationModelRunner as GMR
        real = GMR._store_verify_tokens
        cls.planted_called = False

        def waiting(self, out, req_idx):
            real(self, out, req_idx)
            cls.planted_called = True
            torch.zeros(1, device=self.device).add_(1).item()

        @contextlib.contextmanager
        def planted():
            with mock.patch.object(GMR, "_store_verify_tokens", waiting):
                yield
        c = cls.cases["chain_chain_ar_ra"]
        g_a = {1: c["host"].gains[0], 2: c["host"].gains[1]}
        cls.planted = c["scenario"].chain_fixed_arm(c["start"], c["drafts"], g_a,
                                                    during_n1=planted)

    @classmethod
    def _check_model(cls, m, r):
        if not getattr(m, "spec_active", False):
            raise RuntimeError("the model has no MTP block (mtp_speculative did not take)")
        if getattr(r.kv_cache, "space", None) is not None:
            raise RuntimeError("the KV pool is growable; a snapshot would read unmapped memory")
        if getattr(m, "_verify_graphs", None) is None:
            raise RuntimeError("no verify graphs (TND_V4_VERIFY_GRAPH=0?)")
        if os.environ.get("A4_EXPECT_PLANES") == "1" and not getattr(m, "uses_window_planes",
                                                                      False):
            raise RuntimeError("A4_EXPECT_PLANES=1 but the model keeps its window in the "
                               "blocks (TND_V4_WINDOW_PLANES did not take)")
        if getattr(m, "_select_graphs", None) is None:
            raise RuntimeError("no selecting graphs (TND_V4_SELECT_GRAPHS=0?): the past and "
                               "edge scenarios need them")
        # A4 review F9: every key the test replays was captured at load.
        limit = int(m.graph_ctx_limit)
        need = needed_verify_keys(m, limit)
        missing = {k: why for k, why in need.items() if k not in m._verify_graphs._graphs}
        if missing:
            raise RuntimeError(
                f"verify graph keys not captured at load (graph_ctx_limit {limit}): "
                f"{missing}; captured: {sorted(m._verify_graphs._graphs, key=str)}")
        print(f"[T6] graph_ctx_limit {limit}; verify keys used: {sorted(need, key=str)}; "
              f"window planes: {bool(getattr(m, 'uses_window_planes', False))}", flush=True)

    @classmethod
    def _write_report(cls):
        out = os.environ.get("A4_OUT")
        if not out:
            return
        import json
        rep = {"limit": cls.limit, "planes": cls.planes, "observations": cls.observations,
               "planted_control": {"pending": cls.planted.pending, "diag": cls.planted.diag},
               "cases": {n: {"kind": c["kind"], "gains": c["host"].gains,
                             "host_key": [x.get("key") for x in c["host"].verify_in],
                             "fixed_key": [x.get("key") for x in c["fixed"].verify_in],
                             "pending": c["fixed"].pending, "diag": c["fixed"].diag,
                             "prefills": [c["host"].prefills, c["fixed"].prefills],
                             "model_calls": [c["host"].calls, c["fixed"].calls],
                             "msl": [c["host"].msl_n1, c["fixed"].msl_n1]}
                         for n, c in cls.cases.items()}}
        tag = "planes" if cls.planes else "blocks"
        with open(os.path.join(out, f"t6_{tag}.json"), "w") as f:
            json.dump(rep, f, indent=1, default=str)

    @classmethod
    def tearDownClass(cls):
        llm = getattr(cls, "llm", None)
        if llm is not None:
            import make_dummy_v4 as D
            try:
                llm.close()
            finally:
                D.release_gpu()

    # -- which graph ran --
    def _one_replay(self, name, arm, calls):
        self.assertEqual([c["kind"] for c in calls], ["graph"],
                         f"{name} {arm}: not exactly one replay, no eager forward: "
                         f"{[(c['kind'], c.get('key')) for c in calls]}")
        c = calls[0]
        self.assertNotEqual(c["graph_id"], id(None), f"{name} {arm}: no graph before the run")
        self.assertEqual(c["graph_id"], c["graph_id_after"], f"{name} {arm}: captured mid-step")
        self.assertEqual(c["replays"], 1, f"{name} {arm}: replays {c['replays']}")
        return c["key"]

    def test_both_arms_replayed_the_same_captured_verify_graph(self):
        m = self.r.model
        for name, c in self.cases.items():
            for step in ("verify_in_n", "verify_in"):
                hk = self._one_replay(name, f"host {step}", getattr(c["host"], step))
                fk = self._one_replay(name, f"fixed {step}", getattr(c["fixed"], step))
                self.assertEqual(hk, fk, f"{name} {step}: host {hk}, fixed {fk}")
                self.assertEqual(getattr(c["host"], step)[0]["graph_id"],
                                 getattr(c["fixed"], step)[0]["graph_id"],
                                 f"{name} {step}: another graph object")
            want = m.select_kmax_for(c["fixed"].msl_n1)
            self.assertEqual(c["fixed"].verify_in[0]["key"][1], want,
                             f"{name}: lane of step N+1 for max_seq_len {c['fixed'].msl_n1}")

    def test_each_scenario_ran_the_graph_it_is_for(self):
        # ``boundary`` runs at c = 127 (step N+1 up to context 131), far under
        # `graph_ctx_limit` (515 on the tiny dummy): the non-selecting graph, like ``low``.
        for name, c in self.cases.items():
            lane = c["fixed"].verify_in[0]["key"][1]
            if c["kind"] in ("low", "chain", "boundary"):
                self.assertLessEqual(c["fixed"].msl_n1, self.limit,
                                     f"{name}: max_seq_len past graph_ctx_limit")
                self.assertIsNone(lane, f"{name}: the {c['kind']} scenario left the "
                                        f"non-selecting graph")
            else:
                self.assertIsNotNone(lane, f"{name}: the {c['kind']} scenario did not select")
        nat = self.edge_natural.verify_in[0]["key"][1]
        self.assertIsNone(nat, "edge observation: the natural host arm should not select")

    def test_both_arms_took_the_same_route(self):
        # The gate compares like with like only when both loops ran each step the same
        # way: whole (one model call) or split (two, `_forward_overlap`). Steps N and N+1
        # of a scenario in the assembler's layout are mixed steps; which route they take
        # is the runner's decision (`_mixed_route`), so this asserts the arms agree and
        # not which route it was. The layouts with the verify rows not first have no
        # decode region and the chain is decode-only: those never split.
        for name, c in self.cases.items():
            self.assertEqual(c["host"].calls, c["fixed"].calls,
                             f"{name}: the arms took different routes (model calls of N, N+1)")
            mixed = (c["kind"] in ("low", "past", "edge", "boundary")
                     and not name.endswith(("_not_first", "_middle")))
            allowed = ([1, 1], [2, 2]) if mixed else ([1, 1],)
            self.assertIn(c["fixed"].calls, allowed, f"{name}: model calls of N, N+1")

    def _chain_cases(self):
        return {n: c for n, c in self.cases.items() if c["kind"].startswith("chain")}

    def test_chain_steps_are_decode_only(self):
        # The serve loop launches a step behind an in-flight one only when it has no
        # prompt row (`ServeLoop::step_once_async`, batch_.num_prefills == 0).
        self.assertTrue(self._chain_cases())
        for name, c in self._chain_cases().items():
            for arm in ("host", "fixed"):
                self.assertEqual(c[arm].prefills, [0, 0], f"{name} {arm}: num_prefills of N, N+1")

    def test_chain_step_n_was_still_queued_when_step_n1_was_enqueued(self):
        # The async order on the device (review F3): `GpuIO.hold` keeps the GPU busy, so
        # if launch N or launch N+1 had waited for the stream anywhere, step N would be
        # done by the time launch N+1 returned.
        for name, c in self._chain_cases().items():
            d = c["fixed"].diag or {}
            self.assertTrue(c["fixed"].pending, f"{name}: step N had completed before "
                                                f"launch N+1 returned; {_order_figure(d)}")

    def test_chain_launch_n_returned_before_the_hold_ended(self):
        for name, c in self._chain_cases().items():
            d = c["fixed"].diag or {}
            launches = d.get("launches_ms_holddone") or []
            self.assertTrue(launches and not launches[0][2],
                            f"{name}: launch N waited for the stream; {_order_figure(d)}")

    def test_control_a_planted_wait_in_launch_n1_is_seen(self):
        # A host wait planted test-side in launch N+1 (`_planted_wait`): the order check
        # must see step N complete, or it could not fail.
        self.assertFalse(self.planted.pending, _order_figure(self.planted.diag or {}))
        self.assertTrue(self.planted_called, "the planted wait never ran")

    def test_prompt_bearing_steps_order_is_recorded_not_asserted(self):
        # Steps N and N+1 of the low, past and edge scenarios carry prompt rows. The serve
        # loop launches such a step only after collecting the previous one, so no overlap
        # is claimed for them; the figures are printed and written to the JSON report.
        for name, c in self.cases.items():
            if not c["kind"].startswith("chain"):
                print(f"[T6 ORDER, recorded, not asserted: prompt-bearing steps] {name}: "
                      f"pending={c['fixed'].pending}; {_order_figure(c['fixed'].diag or {})}",
                      flush=True)

    def test_the_verify_graph_replayed_in_every_arm(self):
        self.assertGreater(self.r.model._verify_graphs.replays, self.replays0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

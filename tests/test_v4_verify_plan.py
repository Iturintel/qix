"""DeepSeek-V4's MTP verify step under the graph planner (the C++ graph
planner), CPU-only.

`V4ForCausalLM._decode_pairs` (the verify rows of `_decode_rows`) replays the
recording the step's plan names, timed, and keeps its old rule (the smallest
bucket that holds the rows) when the plan names none of its verify recordings
for these rows. `_VerifyGraphs.register` declares one planner family per lane
width with no eager price. The tests hand the
model explicit `tnd.graph_family.StepPlan` bytes and a stub graph bank: no planner,
no GPU.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "python"))

from tnd import graph_family as gf  # noqa: E402
import tnd.models.deepseek_v4_runner as R  # noqa: E402

_V = 11                 # vocabulary of the stub logits
_FAM = 5                # the planner family id the tests give the verify lane
_W = 2048               # a selecting lane width


def _plan(*, verify_fam=_FAM, verify_n=3, route=gf.COVER, rec=(2,), rec_up=gf.NONE, host=None,
          ring=4):
    """A StepPlan with only a verify part, packed as graph_planner.h lays it out."""
    raw = gf._STEP.pack(1, gf.NONE, 0, 1, 0, -1, -1, 0, 0, gf.NONE, b"\0" * 16, 0.0, 0.0, 0,
                        12.5, ring, verify_n, verify_fam, route, len(rec), rec_up,
                        bytes(rec) + b"\xff" * (8 - len(rec)))
    return gf.StepPlan(raw, b"", host)


class _Planner:
    def __init__(self):
        self.calls = []

    def begin(self, ring, stream):
        self.calls.append(("begin", ring))

    def end(self, ring, stream, clean, route):
        self.calls.append(("end", ring, clean))

    def discard(self, ring):
        self.calls.append(("discard", ring))


class _Bank:
    """What `_decode_pairs` reads of `_VerifyGraphs`: the gate, the buckets, run."""

    def __init__(self, buckets=(1, 2, 4, 8)):
        self.buckets = list(buckets)
        self.families = {}
        self.runs = []

    @staticmethod
    def can_replay(ids):
        return True

    def bucket_for(self, B):
        return next((b for b in self.buckets if b >= B), None)

    def run(self, model, B, ids0, pos_g, sl_g, bt1, slots=None, kmax=None, Bb=None):
        self.runs.append((B, kmax, Bb))
        return _out(B)


def _out(B):
    return (torch.zeros(2 * B, _V), torch.zeros(B, dtype=torch.long),
            torch.ones(B, dtype=torch.int32), torch.zeros(B, 2, dtype=torch.int32))


def _model(bank, plan=None, concurrent=False, kmax=_W):
    m = R.V4ForCausalLM.__new__(R.V4ForCausalLM)
    torch.nn.Module.__init__(m)
    m._trash_block = 0
    m._check_select_faults = lambda: None
    m._verify_graphs = bank
    m._step_plan = plan
    m._concurrent_prefill = concurrent
    m.eager = []
    m._verify_graph_kmax = lambda max_seq_len: (True, kmax)   # the present rule's width

    def eager(ids0, pos_g, sl_g, bt1, max_seq_len, slots=None, select_kmax=None):
        m.eager.append(int(ids0.shape[0]))
        return _out(int(ids0.shape[0]))
    m._verify_rows = eager
    return m


def _lane(bank, slots, kmax=_W):
    fam = R._VerifyFamily(kmax)
    fam.fam = _FAM
    fam.slots = dict(slots)
    bank.families[_FAM] = fam
    return fam


def _step(m, B=3):
    ids = torch.arange(2 * B)
    pos = torch.arange(2 * B) + 100
    sl = torch.arange(2 * B) + 1000
    bt = torch.ones(B, 4, dtype=torch.int32)
    return m._decode_step(ids, pos, sl, bt, 102, groups=2)


def test_the_plan_s_recording_replays_timed():
    bank = _Bank()
    _lane(bank, {0: 1, 1: 2, 2: 8})
    host = types.SimpleNamespace(planner=_Planner())
    m = _model(bank, _plan(rec=(2,), host=host))
    _step(m)
    assert bank.runs == [(3, _W, 8)]            # the plan's 8, not the smallest-bucket 4
    assert host.planner.calls == [("begin", 4), ("end", 4, True)]
    assert m.eager == [] and m._last_verify_graph


def test_beside_the_split_s_prefill_half_the_sample_is_not_clean():
    bank = _Bank()
    _lane(bank, {2: 8})
    host = types.SimpleNamespace(planner=_Planner())
    m = _model(bank, _plan(rec=(2,), host=host), concurrent=True)
    _step(m)
    assert host.planner.calls[-1] == ("end", 4, False)


def test_without_a_plan_for_these_rows_the_smallest_bucket():
    """No plan, a plan made for another row count, or a family that is not one
    of this model's: the rule before the planner, untimed."""
    host = types.SimpleNamespace(planner=_Planner())
    for plan in (None, _plan(verify_n=5, host=host), _plan(verify_fam=9, host=host)):
        bank = _Bank()
        _lane(bank, {2: 8})
        m = _model(bank, plan)
        _step(m)
        assert bank.runs == [(3, _W, None)], plan
    assert host.planner.calls == []


def test_a_plan_with_no_single_recording_falls_back_and_never_runs_eager():
    """The planner never routes a verify step eager (no eager price). An entry
    with no recording, or a split this cut does not run, releases its slot and
    takes the old rule."""
    for route, rec in ((gf.EAGER, ()), (gf.COVER, (2, 1))):
        bank = _Bank()
        _lane(bank, {1: 2, 2: 8})
        host = types.SimpleNamespace(planner=_Planner())
        m = _model(bank, _plan(route=route, rec=rec, host=host))
        _step(m)
        assert host.planner.calls == [("discard", 4)]
        assert bank.runs == [(3, _W, None)] and m.eager == []


def test_a_plan_for_another_lane_width_falls_back():
    """The planned family's width is not the one the present rule takes for this
    context (a width with no captured key, or a context bucket that is not a
    multiple of the indexer ratio): the slot is released and the old rule runs
    the old rule's width."""
    for rule_kmax in (None, 4096):
        bank = _Bank()
        _lane(bank, {2: 8}, kmax=_W)
        host = types.SimpleNamespace(planner=_Planner())
        m = _model(bank, _plan(rec=(2,), host=host), kmax=rule_kmax)
        _step(m)
        assert host.planner.calls == [("discard", 4)], rule_kmax
        assert bank.runs == [(3, rule_kmax, None)], rule_kmax


def test_a_replay_that_raises_releases_its_slot():
    class _Raising(_Bank):
        def run(self, *a, **k):
            raise ValueError("verify replay bucket 8 for 9 rows")

    bank = _Raising()
    _lane(bank, {2: 8})
    host = types.SimpleNamespace(planner=_Planner())
    m = _model(bank, _plan(rec=(2,), host=host))
    with pytest.raises(ValueError):
        _step(m)
    assert host.planner.calls == [("begin", 4), ("discard", 4)]


def test_a_drop_that_raises_is_logged_and_the_planner_is_told():
    """`PlannerHost._drop`: an executor that cannot drop (a family that does not
    adapt) must not turn a retire answer into a raise on every later step."""
    told = []
    planner = types.SimpleNamespace(recording_dropped=lambda f, s: told.append((f, s)))
    host = gf.PlannerHost(planner, 64)
    host.executors[3] = R._VerifyFamily(None)
    host.names[3] = "verify lane width none"
    host._drop(3, 1)
    assert told == [(3, 1)]


class _Host:
    def __init__(self, limit=64):
        self.max_rows = 256
        self.limit = limit
        self.fams = []
        self.recs = []
        self.seeds = []
        self.planner = self

    def add_family(self, executor, name, kind, ctx_limit, quantum, max_rows, **kw):
        if len(self.fams) >= self.limit:
            raise ValueError("GraphPlanner: more than 64 families")
        self.fams.append((name, kind, ctx_limit, quantum, max_rows, kw))
        return len(self.fams) - 1

    def add_recording(self, fam, rows, capture_ms=0.0, warm_ms=0.0, nbytes=0):
        self.recs.append((fam, rows))
        return sum(1 for f, _ in self.recs if f == fam) - 1

    def seed(self, *a):
        self.seeds.append(a)


def _registered_bank():
    g = R._VerifyGraphs([1, 4, 16])
    bt = torch.zeros(1, 4, dtype=torch.int32)
    for key in ((1, None), (4, None), (16, None), (4, 2048), (16, 2048), (16, 4096)):
        g._graphs[key] = object()
        g._buf[key] = {"bt1": bt}
    return g


def _v4(limit=8191):
    return types.SimpleNamespace(graph_ctx_limit=limit, _indexed_ratio=lambda: 4, _comps={},
                                 _select_faults_host=None)


def test_register_declares_one_family_per_lane_width_without_an_eager_price():
    g = _registered_bank()
    host = _Host()
    g.register(_v4(), host)
    assert [(n, k, c, q, mr) for n, k, c, q, mr, _ in host.fams] == [
        ("verify lane width none", "verify", 8191, 1, 256),
        ("verify lane width 2048", "verify", 8192, 1, 256),
        ("verify lane width 4096", "verify", 16384, 1, 256)]
    assert all(kw == {"split_ok": False, "adapt": False} for *_, kw in host.fams)
    assert host.recs == [(0, 1), (0, 4), (0, 16), (1, 4), (1, 16), (2, 16)]
    assert {f: (fam.kmax, fam.slots) for f, fam in g.families.items()} == {
        0: (None, {0: 1, 1: 4, 2: 16}), 1: (2048, {0: 4, 1: 16}), 2: (4096, {0: 16})}
    # no eager seed (a CPU bank takes no replay price either)
    assert not any(slots == [] for _, slots, *_ in host.seeds)


def test_a_full_planner_leaves_the_rest_on_the_old_rule_and_does_not_raise():
    g = _registered_bank()
    host = _Host(limit=1)
    g.register(_v4(), host)
    assert list(g.families) == [0]


# ---- load: the verify prices are measured at capture, registered in `build_host` ----
#
# 2026-11-22, 1x B200 (a tiny-sessions verify-family run):
# `_VerifyGraphs.register` ran its price replays inside `graph_family.build_host`,
# outside `torch.inference_mode()`. Each replay copies into static buffers the
# capture made under it, so every price raised, then `_zero_select_faults` raised
# with nothing to catch it: the planner never started, for any family. The verify
# family now follows the decode lanes: `capture_verify_graphs` measures the prices
# right after its captures, under the captures' inference mode, and `register`
# only hands the stored numbers to the planner. CPU tensors made under inference
# mode raise the same way as CUDA ones, so these tests run the real load path on
# the CPU: `model_runner.capture_model_owned_graphs`, `capture_verify_graphs`,
# `_VerifyGraphs.measure`, `prices`, `run`, `_zero_select_faults`, `build_host`,
# `register_graph_families`, `register`, `PlannerHost`, and the built
# `GraphPlanner` when `_paged_core` is on the path. Stood in: the CUDA capture
# (it builds the static buffers the way `_capture` does), the graph's replay (a
# no-op), the CUDA-event timer, and the planner when there is no build.

def _graph_planner():
    """The built `tnd._paged_core.GraphPlanner`, or None (see `test_graph_planner_api`)."""
    import glob
    import tnd
    dirs = [os.environ.get("TND_BUILD_DIR", "")] + sorted(glob.glob(os.path.join(_ROOT, "build*")))
    for d in dirs:
        for sub in (d, os.path.join(d, "tnd")):
            if d and glob.glob(os.path.join(sub, "_paged_core*")) and sub not in tnd.__path__:
                tnd.__path__.append(sub)
    try:
        from tnd._paged_core import GraphPlanner
    except ImportError:
        return None
    return GraphPlanner


class _StandInPlanner:
    """What `PlannerHost` and the registrations call of `GraphPlanner`, for a
    machine without the build. `costs()`: ``D`` per priced recording's rows and
    ``n_graph`` the graph seeds, as the planner reports them."""

    def __init__(self):
        self.kinds, self.recs, self.seeds, self.version = [], {}, [], 0

    @property
    def n_families(self):
        return len(self.kinds)

    def add_family(self, kind, ctx_limit, quantum, max_rows, **kw):
        self.kinds.append(kind)
        return len(self.kinds) - 1

    def add_recording(self, fam, rows, capture_ms=0.0, warm_ms=0.0, nbytes=0):
        self.recs.setdefault(fam, []).append(rows)
        return len(self.recs[fam]) - 1

    def seed(self, fam, slots, real_rows, ms):
        self.seeds.append((fam, tuple(slots), real_rows, ms))

    def use_cuda_events(self):
        return False

    def set_adapt(self, on):
        pass

    def set_overlap(self, on):
        pass

    def start(self, threaded=True):
        self.version = 1

    def stop(self):
        pass

    def costs(self, fam):
        graph = [(sl, ms) for f, sl, _, ms in self.seeds if f == fam and sl]
        D = {self.recs[fam][s]: ms for sl, ms in graph for s in sl}
        return dict(D=D, F=0.0, p=0.0, rho=0.0, E0=0.0, Fe=0.0, a=0.0, n_graph=len(graph))


_LOAD_KEYS = ((1, None), (4, None), (16, None), (4, 2048), (16, 2048), (16, 4096))


class _LoadV4(R.V4ForCausalLM):
    """V4 with MTP on and the stack's derived values given: graph limit 8191
    tokens, indexer ratio 4, the six verify keys of `_LOAD_KEYS`. Its prompt and
    selecting graph families capture nothing here."""
    graph_ctx_limit = 8191
    spec_active = True
    supports_cuda_graph = True

    def _indexed_ratio(self):
        return 4

    def _verify_capture_refusal(self):
        return None

    def verify_graph_keys(self, cols, block_size):
        return list(_LOAD_KEYS)

    def capture_prefill_graphs(self, host=None):
        pass

    def capture_select_graphs(self, host=None):
        pass


class _Replay:
    """A captured CUDA graph's replay, CPU stand-in. The real one writes only the
    graph's own memory, outside autograd, so a no-op is faithful here."""

    def __init__(self):
        self.n = 0

    def replay(self):
        self.n += 1


def _capture_on_cpu(g, m, keys, like):
    """`_VerifyGraphs.capture_all` on the CPU: the static buffers `_capture` makes
    (`_alloc`, then the outputs), under whatever mode the caller holds."""
    for key in keys:
        Bb = key[0]
        buf = g._alloc(m, Bb, like)
        buf["logits"] = torch.zeros(2 * Bb, _V)
        buf["drafts"] = torch.zeros(Bb, dtype=torch.long)
        buf["accepted"] = torch.zeros(Bb, dtype=torch.int32)
        buf["emitted"] = torch.zeros(Bb, 2, dtype=torch.int32)
        g._graphs[key], g._buf[key] = _Replay(), buf
        g.capture_ms_at[key], g.warm_ms_at[key], g.bytes_at[key] = 50.0, 20.0, 1 << 20


def _load_model():
    """A model as load leaves it before the captures; the fault counters made
    under inference mode, as the warm-up forwards make them."""
    with torch.inference_mode():
        m = _LoadV4.__new__(_LoadV4)
        torch.nn.Module.__init__(m)
        m._select_graphs = m._chunk_graphs = None
        m._trash_block = 0
        m._spec_slot_space, m._spec_trash_slot = 8, 8
        m.vocab_size = 97
        m._bt_like = (4, torch.int32)
        m.stack = types.SimpleNamespace(_rope_plain=torch.empty(65536, 1),
                                        _rope_compressed=torch.empty(65536, 1),
                                        lm_head=types.SimpleNamespace(weight=torch.empty(1)))
        m._win = types.SimpleNamespace(block_size=16)
        m._comps = {"index": types.SimpleNamespace(select_faults=torch.ones(2, dtype=torch.int64))}
        m._select_faults_host = torch.ones(2, dtype=torch.int64)
        g = R._VerifyGraphs([1, 4, 16])
        g.capture_all = lambda model, keys, like: _capture_on_cpu(g, model, keys, like)
        m._verify_graphs = g
    return m, g


def _cpu_timer(fn, reps=3):
    """`graph_fit.time_replays` without CUDA events: the same 1 + ``reps`` calls."""
    for _ in range(1 + reps):
        fn()
    return 1.5


def _host_with_a_decode_family():
    """A `PlannerHost`, not started, holding one decode family as the load-time
    captures leave it (`capture_at_load` registers those before `build_host`)."""
    GP = _graph_planner()
    host = gf.PlannerHost(GP() if GP is not None else _StandInPlanner(), 256)
    fam = host.add_family(types.SimpleNamespace(), "decode lane width 2048", "decode",
                          8192, 1, 256, adapt=False)
    for b in (1, 4, 16):
        s = host.planner.add_recording(fam, b)
        host.planner.seed(fam, [s], 0, 2.0 + 0.1 * b)
        host.planner.seed(fam, [s], b, 2.0 + 0.2 * b)
    return host, fam


class _Lines:
    """The runner's log records, to read the load lines."""

    def __init__(self):
        import logging
        self.records = []
        self.h = logging.Handler()
        self.h.emit = self.records.append
        self.level = R.logger.level
        R.logger.setLevel(logging.INFO)
        R.logger.addHandler(self.h)

    def close(self):
        R.logger.removeHandler(self.h)
        R.logger.setLevel(self.level)

    def find(self, text):
        return [r for r in self.records if text in r.getMessage()]


def _captures(m, host):
    """The model runner's capture step: `capture_model_owned_graphs`, which holds
    inference mode around each model hook."""
    from tnd.model_runner import capture_model_owned_graphs
    capture_model_owned_graphs(m, host)


def _build(m, host):
    runner = types.SimpleNamespace(model=m, _graph_runner=None, _overlap_mode=False)
    assert not torch.is_inference_mode_enabled()      # as the model runner calls it
    return gf.build_host(runner, host)


def _assert_all_priced(host, g):
    for fam, vf in g.families.items():       # every recording seeded: two graph seeds each
        c = host.planner.costs(fam)
        assert c["n_graph"] == 2 * len(vf.slots), (fam, c)
        assert c["D"] == {b: 1.5 for b in vf.slots.values()}, (fam, c)


def test_the_verify_prices_are_measured_at_capture_and_the_planner_starts(monkeypatch):
    import tnd.graph_fit
    monkeypatch.setattr(tnd.graph_fit, "time_replays", _cpu_timer)
    m, g = _load_model()
    host, dec = _host_with_a_decode_family()
    lines = _Lines()
    try:
        _captures(m, host)
        assert set(g.price_at) == set(_LOAD_KEYS)                 # measured at capture
        assert all(r.n == 8 for r in g._graphs.values())          # 2 x (1 + 3) replays per key
        assert m._comps["index"].select_faults.tolist() == [0, 0]
        assert m._select_faults_host.tolist() == [0, 0]
        assert not g.families                                    # not registered yet
        assert _build(m, host) is host
        assert host.planner.version >= 1                         # started
        assert host.planner.n_families == 4                      # decode + 3 verify widths
        assert sorted(f.kmax or 0 for f in g.families.values()) == [0, 2048, 4096]
        _assert_all_priced(host, g)
        assert all(r.n == 8 for r in g._graphs.values())          # build_host replayed nothing
        done = lines.find("V4 verify graphs: 6 recordings in 3 planner families, 6 seeded")
        assert len(done) == 1 and "0 NOT priced" in done[0].getMessage()
        assert done[0].levelname == "INFO" and not lines.find("no replay price")
    finally:
        lines.close()
        host.planner.stop()


def test_register_runs_no_graph_and_writes_no_tensor(monkeypatch):
    """The rule the 2026-11-22 failure broke: with the prices stored, `register`
    seeds every recording and never replays (a replay, a price run or a fault
    clear here raises), as `_SelectGraphs.register` does. A key with no stored
    price is a recording the planner prices from its neighbours."""
    m, g = _load_model()
    with torch.inference_mode():
        _capture_on_cpu(g, m, _LOAD_KEYS, torch.zeros(1, 4, dtype=torch.int32))
    g.price_at = {k: (1.5, 1.5) for k in _LOAD_KEYS if k != (16, 4096)}

    def no(*a, **k):
        raise AssertionError("register ran a graph or wrote a tensor")

    for r in g._graphs.values():
        r.replay = no
    monkeypatch.setattr(R._VerifyGraphs, "run", no)
    monkeypatch.setattr(R._VerifyGraphs, "prices", no)
    monkeypatch.setattr(R, "_zero_select_faults", no)
    host, dec = _host_with_a_decode_family()
    lines = _Lines()
    try:
        assert _build(m, host) is host and host.planner.version >= 1
        assert host.planner.n_families == 4
        for fam, vf in g.families.items():
            want = sum(2 for b in vf.slots.values() if (b, vf.kmax) in g.price_at)
            assert host.planner.costs(fam)["n_graph"] == want, fam
        assert m._comps["index"].select_faults.tolist() == [1, 1]
        line = lines.find("NOT priced")
        assert len(line) == 1 and "5 seeded with load prices, 1 NOT priced" in line[0].getMessage()
        assert line[0].levelname == "WARNING"
    finally:
        lines.close()
        host.planner.stop()


def test_build_host_registers_under_inference_mode():
    """The guard: no family is expected to replay in `build_host`, but one that
    writes a tensor made under inference mode there does not raise."""
    with torch.inference_mode():
        made = torch.ones(2)

    class _Model:
        def register_graph_families(self, host):
            made.zero_()
            host.add_family(types.SimpleNamespace(), "a family", "decode", 8192, 1, 256,
                            adapt=False)

    host, dec = _host_with_a_decode_family()
    try:
        runner = types.SimpleNamespace(model=_Model(), _graph_runner=None, _overlap_mode=False)
        assert gf.build_host(runner, host) is host and host.planner.version >= 1
        assert made.tolist() == [0.0, 0.0]
    finally:
        host.planner.stop()


def test_a_verify_registration_that_raises_leaves_the_planner_on_for_the_rest(monkeypatch):
    """One raise in the verify registration must not turn the planner off for
    the families registered before it. A width that raises fails closed alone
    (the next width registers); a raise past the widths keeps the families."""
    import tnd.graph_fit
    monkeypatch.setattr(tnd.graph_fit, "time_replays", _cpu_timer)
    seed = R._VerifyGraphs._seed

    def seed_raising_at_2048(self, host, fam, slot, key):
        if key[1] == 2048:
            raise RuntimeError("a seed that raised")
        return seed(self, host, fam, slot, key)

    monkeypatch.setattr(R._VerifyGraphs, "_seed", seed_raising_at_2048)
    m, g = _load_model()
    host, dec = _host_with_a_decode_family()
    lines = _Lines()
    try:
        _captures(m, host)
        assert _build(m, host) is host and host.planner.version >= 1
        assert sorted(f.kmax or 0 for f in g.families.values()) == [0, 4096]
        assert len(lines.find("verify lane width 2048 failed to register")) == 1
        assert lines.find("NOT priced")[-1].levelname == "WARNING"
    finally:
        lines.close()
        host.planner.stop()

    def raising(self, model, host):
        raise RuntimeError("the whole verify registration")

    monkeypatch.setattr(R._VerifyGraphs, "register", raising)
    m, g = _load_model()
    host, dec = _host_with_a_decode_family()
    lines = _Lines()
    try:
        _captures(m, host)
        assert _build(m, host) is host and host.planner.version >= 1
        assert host.planner.n_families == 1 and dec in host.executors and not g.families
        assert len(lines.find("the V4 verify families failed to register")) == 1
    finally:
        lines.close()
        host.planner.stop()

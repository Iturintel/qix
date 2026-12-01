"""The C++ graph planner through its pybind surface (`tnd._paged_core.GraphPlanner`).

§10.13 test 15: the load-time API, the step plan
the batch assembler attaches (`batch["graph_plan"]`, parsed by `tnd.graph_family`),
and the capture protocol's calls. Needs a host build of `_paged_core`
(`make _paged_core`); the directory holding it is found under the repo's build
dirs or `TND_BUILD_DIR`.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "python"))


def planner_module():
    """`tnd._paged_core` with GraphPlanner, or skip. The build tree's extension is
    added to the `tnd` package path behind the source tree's modules."""
    import tnd
    dirs = [os.environ.get("TND_BUILD_DIR", "")] + sorted(glob.glob(os.path.join(_ROOT, "build*")))
    for d in dirs:
        for sub in (d, os.path.join(d, "tnd")):
            if d and glob.glob(os.path.join(sub, "_paged_core*.so")) and sub not in tnd.__path__:
                tnd.__path__.append(sub)
    try:
        from tnd import _paged_core
    except ImportError as e:
        pytest.skip(f"no _paged_core build ({e})")
    if not hasattr(_paged_core, "GraphPlanner"):
        pytest.skip("this _paged_core has no GraphPlanner")
    return _paged_core


def _decode_planner(pc, buckets=(1, 2, 4, 8), F=10.0, p=0.15, rho=0.05, E0=80.0):
    g = pc.GraphPlanner()
    fam = g.add_family("decode", 16384, 1, 64)
    slots = [g.add_recording(fam, b, capture_ms=100.0, nbytes=1000) for b in buckets]
    for s, b in zip(slots, buckets):
        g.seed(fam, [s], 0, F + p * b)
        g.seed(fam, [s], b, F + p * b + rho * b)
    g.seed(fam, [], buckets[0], E0)
    g.seed(fam, [], buckets[-1], E0)
    return g, fam, dict(zip(slots, buckets))


def test_load_time_api_and_the_plan():
    pc = planner_module()
    g, fam, rows = _decode_planner(pc)
    assert g.version == 0
    g.start(threaded=False)
    assert g.version == 1 and g.n_families == 1
    route, slots, rec_up, alt, cover_ms = g.plan(fam, 5)
    assert route == 1 and [rows[s] for s in slots] == [8] and rows[rec_up] == 8
    assert cover_ms == pytest.approx(11.2, abs=1e-3)
    assert g.family_for("decode", 9000) == fam and g.family_for("decode", 20000) == -1
    c = g.costs(fam)
    assert c["D"] == pytest.approx({1: 10.15, 2: 10.3, 4: 10.6, 8: 11.2}, abs=1e-3)
    assert c["rho"] == pytest.approx(0.05, abs=1e-5) and c["E0"] == pytest.approx(80.0)
    assert g.report()["publishes"] == 1
    assert g.take_work() == []
    assert g.room(12345, 1 << 30)[0] == "refused"
    g.stop()


def test_the_step_plan_bytes_parse_in_python():
    pc = planner_module()
    from tnd import graph_family as gf
    g, fam, rows = _decode_planner(pc)
    g.start(threaded=False)
    n = 5
    qsl = np.arange(n + 1, dtype=np.int32)
    pos = np.full(n, 9000, dtype=np.int32)
    raw, rows_raw = g.plan_step(n, qsl, pos, 9001)
    host = gf.PlannerHost(g, 64)
    plan = gf.StepPlan(raw, rows_raw, host)
    assert plan.version == 1 and plan.decode_fam == fam and plan.decode_n == n
    assert plan.decode_route == gf.COVER and [rows[s] for s in plan.decode_pieces()] == [8]
    assert plan.decode_pred_ms == pytest.approx(11.2 + 5 * 0.05, abs=1e-3)
    assert plan.rows() == {} and plan.decode_ring == -1        # no CUDA events here
    plan.begin_decode()
    plan.end_decode()                                          # untimed: no-ops
    # a later chunk with no chunk family: an eager row plan
    qsl2 = np.array([0, 300], dtype=np.int32)
    raw, rows_raw = g.plan_step(0, qsl2, np.full(300, 4096, dtype=np.int32), 4396)
    plan = gf.StepPlan(raw, rows_raw, host)
    r = plan.rows()[(4096, 300)]
    assert r.kind == 0 and r.fam == gf.NONE and r.pieces() == ()


def test_draft_rows_get_no_row_plan():
    """`num_draft_rows`: the decode rows that carry drafts (MTP verify rows) after
    the 1-token rows get no row plan; the decode plan still covers the 1-token
    rows only. Left at 0, a 2-token row is planned like any multi-token row."""
    pc = planner_module()
    from tnd import graph_family as gf
    g, fam, rows = _decode_planner(pc)
    g.start(threaded=False)
    host = gf.PlannerHost(g, 64)
    # 3 one-token rows, 2 verify rows of 2 tokens, one later chunk of 300 rows
    qsl = np.array([0, 1, 2, 3, 5, 7, 307], dtype=np.int32)
    pos = np.concatenate([np.full(3, 9000), [5000, 5001, 6000, 6001],
                          np.full(300, 4096)]).astype(np.int32)
    raw, rows_raw = g.plan_step(3, qsl, pos, 9001, num_draft_rows=2)
    plan = gf.StepPlan(raw, rows_raw, host)
    assert plan.decode_fam == fam and plan.decode_n == 3
    assert plan.n_row_plans == 1 and list(plan.rows()) == [(4096, 300)]
    raw, rows_raw = g.plan_step(3, qsl, pos, 9001)
    plan = gf.StepPlan(raw, rows_raw, host)
    assert plan.decode_n == 3 and plan.n_row_plans == 3
    assert set(plan.rows()) == {(5000, 2), (6000, 2), (4096, 300)}


def test_verify_rows_read_their_family_from_the_step_plan():
    """The verify part: the draft rows'
    own family, one recording, priced, read back through `tnd.graph_family`."""
    pc = planner_module()
    from tnd import graph_family as gf
    assert gf._STEP.size == 64
    g, fam, rows = _decode_planner(pc)
    vf = g.add_family("verify", 16384, 1, 64, split_ok=False, adapt=False)
    vrows = {}
    for b in (1, 2, 4, 8, 16):
        s = g.add_recording(vf, b, capture_ms=100.0, nbytes=1000)
        vrows[s] = b
        g.seed(vf, [s], 0, 20.0 + 0.3 * b)
        g.seed(vf, [s], b, 20.0 + 0.3 * b + 0.1 * b)
    g.start(threaded=False)
    host = gf.PlannerHost(g, 64)
    # 2 one-token rows, then 5 verify rows of 2 tokens
    qsl = np.array([0, 1, 2, 4, 6, 8, 10, 12], dtype=np.int32)
    pos = np.full(12, 9000, dtype=np.int32)
    raw, rows_raw = g.plan_step(2, qsl, pos, 9002, num_draft_rows=5)
    plan = gf.StepPlan(raw, rows_raw, host)
    assert plan.decode_fam == fam and plan.decode_n == 2
    assert plan.verify_fam == vf and plan.verify_n == 5
    assert plan.verify_route == gf.COVER
    assert [vrows[s] for s in plan.verify_pieces()] == [8]
    assert plan.verify_pred_ms == pytest.approx(20.0 + 0.3 * 8 + 0.1 * 5, abs=1e-3)
    assert not plan.flags & gf.VERIFY_EXPLORED
    assert plan.verify_ring == -1                              # no CUDA events here
    plan.begin_verify()
    plan.end_verify()                                          # untimed: no-ops
    # no verify rows: no verify part
    raw, _ = g.plan_step(2, qsl[:3], pos[:2], 9001)
    plan = gf.StepPlan(raw, b"", host)
    assert plan.verify_fam == gf.NONE and plan.verify_ring == -1 and plan.verify_pieces() == ()


def test_the_engine_attaches_the_plan_to_every_batch():
    pc = planner_module()
    from tnd import graph_family as gf
    g, fam, rows = _decode_planner(pc)
    g.start(threaded=False)
    eng = pc.EngineCore(num_blocks=64, block_size=16, max_num_seqs=8, max_num_tokens=256,
                        max_blocks_per_seq=16)
    eng.set_graph_planner(g.handle())
    for rid in (1, 2, 3):
        eng.add_request(rid, np.arange(1, 6, dtype=np.int32), 4)
    b = eng.step_initial()
    host = gf.PlannerHost(g, 8)
    p0 = gf.read_plan(b, host)
    assert p0.decode_fam == gf.NONE                              # prompts only: no decode rows
    assert b["row_plans"].shape == (3, 32)
    assert {k: (r.kind, r.route) for k, r in p0.rows().items()} == {(0, 5): (0, gf.EAGER)}
    out_ids = np.asarray(b["req_ids"]).astype(np.uint64)
    b = eng.step(out_ids, np.full(3, 7, dtype=np.int32), np.zeros(3, dtype=bool),
                 np.asarray(b["req_indices"]).astype(np.int32))
    plan = gf.read_plan(b, host)
    assert plan is not None and plan.decode_fam == fam and plan.decode_n == 3
    assert [rows[s] for s in plan.decode_pieces()] == [4]
    eng.set_graph_planner(None)
    b = eng.step(np.asarray(b["req_ids"]).astype(np.uint64), np.full(3, 7, dtype=np.int32),
                 np.zeros(3, dtype=bool), np.asarray(b["req_indices"]).astype(np.int32))
    assert gf.read_plan(b, host) is None

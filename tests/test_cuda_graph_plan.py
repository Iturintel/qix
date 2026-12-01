"""The generic decode graphs execute the C++ planner's cover (CPU).

§10.6. `CUDAGraphRunner.run` replays the
buckets the plan names (`plan.decode_pieces()` through its slot map): several
pieces through `_run_split`, one piece as the bucket. It chooses nothing; a step
the plan cannot drive (a sampling cohort, another bank) replays the smallest
bucket that holds it. The runner is built with ``__new__``: the plan branch is
reached before any CUDA buffer is touched.
"""
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "python"))
sys.path.insert(0, _HERE)
pytest.importorskip("torch")

from test_v4_decode_best_fit import make_plan  # noqa: E402
from tnd.cuda_graph import CUDAGraphRunner  # noqa: E402


class _Split(Exception):
    pass


def _runner():
    r = CUDAGraphRunner.__new__(CUDAGraphRunner)
    r.max_batch_size = 16
    r.buckets = [1, 2, 4, 8, 16]
    r._graphs = {b: object() for b in r.buckets}
    r._graphs_fi, r._graphs_mla = {}, {}
    r._plan_bank = (False, False)
    r._slot_bucket = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16}
    r._fi_is_fp8_kv = False

    def split(cover, *a):
        raise _Split(cover)
    r._run_split = split
    return r


def _run(r, n, plan, **kw):
    z = np.zeros(n, dtype=np.int32)
    return r.run(token_ids_cpu=z, positions_cpu=z, slot_mapping_cpu=z,
                 block_table_cpu=np.zeros((n, 4), dtype=np.int32), seq_lens_cpu=z + 1,
                 query_start_loc_cpu=np.arange(n + 1, dtype=np.int32),
                 sample_indices_cpu=np.arange(n, dtype=np.int32), plan=plan, **kw)


def test_a_planned_split_replays_its_buckets_in_order():
    r = _runner()
    with pytest.raises(_Split) as e:
        _run(r, 5, make_plan(decode_fam=0, decode_n=5, route=1, rec=(2, 0)))
    assert e.value.args[0] == (4, 1) and r.last_route == 1


def test_a_sampling_step_keeps_the_smallest_bucket_and_reports_no_route():
    r = _runner()
    r._sampling_cohort = None
    r._sampling_graphs, r._sampling_graphs_fi = {}, {}
    r._collective_forward = True             # stop at the lazy-capture refusal
    with pytest.raises(RuntimeError, match="refusing lazy sampling-graph capture"):
        _run(r, 5, make_plan(decode_fam=0, decode_n=5, route=1, rec=(2, 0)),
             sampling_cohort=(1.0, 1.0, -1, 0.0))
    # a sampling graph is not what the family priced: its sample is dropped
    assert r.last_route is None


def test_a_step_on_another_bank_reports_no_route():
    r = _runner()
    r._graphs_fi = {b: object() for b in r.buckets}
    with pytest.raises(Exception):
        _run(r, 5, make_plan(decode_fam=0, decode_n=5, route=1, rec=(2, 0)),
             flashinfer_active=True)
    assert r.last_route is None


def test_end_decode_without_a_route_discards_the_sample():
    from tnd import graph_family

    calls = []

    class _P:
        def end(self, *a):
            calls.append(("end",) + a)

        def discard(self, ring):
            calls.append(("discard", ring))

    class _H:
        planner = _P()

    plan = make_plan(decode_fam=0, decode_n=5, route=1, rec=(2, 0))
    plan.host, plan.decode_ring = _H(), 7
    plan.end_decode(route=None)
    assert calls == [("discard", 7)] and plan.decode_ring == -1


def test_drop_marks_releases_the_verify_slot_too():
    """A verify part the step never ran (the merged ragged MTP step) is released
    with the step's other untimed parts."""
    calls = []

    class _P:
        def discard(self, ring):
            calls.append(ring)

    class _H:
        planner = _P()

    plan = make_plan(verify_fam=3, verify_n=4, verify_rec=(1,), verify_ring=9)
    plan.host = _H()
    assert plan.verify_ring == 9 and plan.verify_pieces() == (1,)
    plan.drop_marks()
    assert calls == [9] and plan.verify_ring == -1

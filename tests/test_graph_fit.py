"""tnd.graph_fit: graph-hit counts (CPU only). The cover arithmetic moved to C++:
tests/test_graph_planner.cpp (the PLAN law against brute force, parity with G2)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.graph_fit import GraphHits


def test_hits_count_per_kind_and_flush_one_json_line():
    h = GraphHits()
    h.record("decode", True, 16)
    h.record("decode", True, 16)
    h.record("decode", False, 9)
    h.record("later_chunk", False, 5708)
    lines = []
    h.flush(out=lines.append)
    assert lines[0].startswith("[TND_GRAPH_HITS] kind=decode graph=2 of 3")
    js = [l for l in lines if l.startswith("[TND_GRAPH_HITS_JSON] ")]
    assert len(js) == 1
    d = json.loads(js[0].split(" ", 1)[1])
    assert d["decode"]["graph"] == 2 and d["decode"]["eager"] == 1
    assert d["decode"]["top_sizes"][0] == [16, 2]
    assert d["later_chunk"] == {"graph": 0, "eager": 1, "distinct_sizes": 1,
                                "top_sizes": [[5708, 1]], "eager_why": {"unattributed": 1}}
    h.reset()
    lines.clear()
    h.flush(out=lines.append)
    assert lines == []

"""a prompt step that runs ragged whatever its later
chunks' key coverage says never reads that coverage back from the device.

`_ChunkGraphSet.covered` is a device sync (`bool(keyed.all())`). On a served 1x B200
every q_nc prompt step synced there, 1.4 ms into its launch, although the step then ran
one ragged forward that ignores the answer. CPU only: the toy V4 of
`test_v4_chunk_prefill_road`, a stand-in chunk-graph set that offers a cut for every
later chunk and counts the coverage reads.
"""
from __future__ import annotations

import copy
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
import test_v4_ragged_forward as rf  # noqa: E402
from tnd.models.deepseek_v4_runner import ragged_regardless  # noqa: E402


class _CutsEverything:
    """A chunk-graph set with a cut for every later chunk; `covered` counts its reads."""

    def __init__(self):
        self.reads = 0

    def bucket_for(self, p, s):
        return (s, 1 << 20)

    def has(self, key, pad=None):
        return True

    def covered(self, model, bt_row, p):
        self.reads += 1
        return True


def _with_cuts(name):
    m = road._model()
    for rows in rf.MIXES[name][0]:
        rf._step(m, rows, rf.OFF)
    cg = _CutsEverything()
    m._chunk_graphs = cg
    m._chunk_peak_logged = True          # the once-per-process reserve check is not this test
    return m, cg


def test_the_rule():
    # ragged-capable and wanted: an eager prompt, a row with no cut, or a merged step
    # decides the route without the coverage bits
    assert ragged_regardless(True, False, True, 1, 1, 2, 0)
    assert ragged_regardless(True, False, False, 1, 2, 0, 1)
    assert ragged_regardless(True, True, False, 1, 1, 0, 3)
    # every later chunk has a cut, no eager prompt, not merged: the bits decide
    assert not ragged_regardless(True, False, False, 2, 2, 0, 1)
    # the ragged forward off, or a step of one kind (one forward either way)
    assert not ragged_regardless(False, True, True, 0, 1, 1, 1)
    assert not ragged_regardless(True, True, True, 0, 1, 0, 0)


def test_a_ragged_prompt_step_reads_no_coverage():
    """Two fresh prompts (eager: no prefill graphs here) and a later chunk that has a
    cut: the step runs ragged, `covered` is never called, and the logits equal the
    same step without the stand-in set."""
    m, cg = _with_cuts("two_fresh_prompts_and_a_chunk")
    ref = copy.deepcopy(m)
    ref._chunk_graphs = None
    rows = rf.MIXES["two_fresh_prompts_and_a_chunk"][1]
    with rf._Calls() as calls:
        got, last = rf._step(m, rows, rf.ON)
    want, _ = rf._step(ref, rows, rf.ON)
    assert calls.count("prefill_ragged") == 1
    assert cg.reads == 0
    torch.testing.assert_close(got[last], want[last], rtol=rf.TOL, atol=rf.TOL)


def test_a_step_the_bits_decide_still_reads_them():
    """The boundary: with the ragged forward off the later chunk's cut is a candidate
    replay, so its coverage is read once (here the stand-in has no graphs to replay,
    so the per-kind road is not run past the read)."""
    m, cg = _with_cuts("two_context_rows")
    rows = rf.MIXES["two_context_rows"][1]
    try:
        rf._step(m, rows, rf.OFF)
    except Exception:  # noqa: BLE001 -- the stand-in replays nothing
        pass
    assert cg.reads == 2


def test_step_hooks_fire_once_and_disarm():
    from tnd import step_hooks as sh
    calls = []
    sh.arm(lambda: calls.append(1))
    assert sh.armed()
    sh.fire()
    sh.fire()                                   # once
    assert calls == [1] and not sh.armed()
    sh.arm(lambda: calls.append(2))
    sh.disarm()
    sh.fire()
    assert calls == [1]
    assert not sh.early_collect_on({}) and sh.early_collect_on({"TND_EARLY_COLLECT": "1"})
    assert sh.early_collect_layer({}) == 4 and sh.early_collect_layer({"TND_EARLY_COLLECT_LAYER": "2"}) == 2


def test_a_prompt_step_fires_the_early_collect_after_its_first_layers():
    """The V4 prefill layer loop fires the armed early collect once, when layers
    0 .. N-1 are queued (TND_EARLY_COLLECT_LAYER=N); unarmed it does nothing."""
    from unittest import mock

    from tnd import step_hooks as sh
    from tnd.models.deepseek_v4_attention import V4Attention
    m = road._model()
    layers_at_fire, seen = [], [0]
    orig = V4Attention.forward

    def counting(attn, *a, **k):
        seen[0] += 1
        return orig(attn, *a, **k)
    with mock.patch.object(V4Attention, "forward", counting), \
            mock.patch.dict(os.environ, {"TND_EARLY_COLLECT_LAYER": "2"}):
        sh.arm(lambda: layers_at_fire.append(seen[0]))
        try:
            rf._step(m, [(0, 0, 97)], rf.OFF)
        finally:
            sh.disarm()
        assert layers_at_fire == [2]
        rf._step(m, [(1, 0, 40)], rf.OFF)          # nothing armed: nothing fires
        assert layers_at_fire == [2]
    assert getattr(m, "fires_early_collect", False)

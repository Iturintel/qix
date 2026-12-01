"""DeepSeek-V4 takes a step's row offsets and first positions from the host.

`V4ForCausalLM.forward` used to read ``query_start_loc`` and the rows' first positions
back from the device (`.tolist()`) at the top of every step that carries a multi-token
row. On a GPU each read waits for every kernel queued before it, so under the async
serve loop (`TND_ASYNC_SCHED=1`, step k+1 launched while step k runs) the host could not
enqueue step k+1 until step k had finished. The model runner now hands the host copies
it already holds (`_host_rows`, `takes_host_rows`).

Pinned here, on the CPU toy V4 of `test_v4_ragged_forward`: for every mix of rows, on the
ragged and the per-kind route, with `_host_rows` set the step makes exactly the two
`.tolist()` reads fewer (the offsets and the first positions), and its logits and arenas
equal those of the step that reads the tensors.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_ragged_forward as rf  # noqa: E402


def _host_rows(rows):
    pos, qsl = [], [0]
    for _, lo, hi in rows:
        pos += list(range(lo, hi))
        qsl.append(qsl[-1] + hi - lo)
    return np.asarray(qsl, dtype=np.int32), np.asarray(pos, dtype=np.int64)


class HostRowsTest(unittest.TestCase):
    def test_no_device_read_and_same_step(self):
        for env in (rf.ON, rf.OFF):
            for name, (history, rows) in rf.MIXES.items():
                with self.subTest(mix=name, ragged=env["TND_V4_RAGGED"]):
                    m = rf.road._model()
                    for h in history:
                        rf._step(m, h, rf.OFF)
                    a, b = copy.deepcopy(m), copy.deepcopy(m)
                    a._host_rows = _host_rows(rows)
                    reads = {"a": 0, "b": 0}
                    real = torch.Tensor.tolist
                    who = ["a"]

                    def spy(t, *args, **kw):
                        reads[who[0]] += 1
                        return real(t, *args, **kw)
                    with mock.patch.object(torch.Tensor, "tolist", spy):
                        out_a, last = rf._step(a, rows, env)
                        who[0] = "b"
                        out_b, _ = rf._step(b, rows, env)
                    self.assertEqual(reads["b"] - 2, reads["a"], f"{name}: {reads}")
                    torch.testing.assert_close(out_a[last], out_b[last], rtol=0, atol=0)
                    rf._assert_same_arenas(self, a, b, name, 0.0)


if __name__ == "__main__":
    unittest.main()

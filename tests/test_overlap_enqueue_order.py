"""`_forward_overlap` must enqueue decode before prefill.

The host is SERIAL. Whichever half is enqueued first reaches the GPU first; the
other is not even submitted until the first has finished its host time.

Measured on H100 2026-08-04 with prefill enqueued first:

    pf_enqueue 18.45 ms | dec_enqueue 3.20 ms | sync_materialize 187.12 ms

so the latency-critical decode half did not reach the GPU until t = 18.45 ms of
every MIXED step, while stream concurrency measured 5.5%. The code's own comment
claimed decode was enqueued "while the side stream is still computing" -- true,
but it does not follow that decode is SUBMITTED early.

These tests pin the ORDER and the profile-field semantics without a GPU: the
real `_forward_overlap` is driven with both halves stubbed out.
"""
import types
import unittest
from unittest import mock

import numpy as np


class _Recorder:
    """Stands in for the two `_forward_impl` halves and records call order."""

    def __init__(self):
        self.calls = []

    def __call__(self, batch, sampling_params, oti, materialize=True):
        # decode sub-batch has num_prefills == 0; prefill sub-batch has
        # num_decodes == 0. That is how _batch_slice_* build them.
        kind = "decode" if int(batch.get("num_prefills", 0)) == 0 else "prefill"
        self.calls.append(kind)
        return {
            "req_ids": [], "req_indices": [],
            "tokens": _FakeTensor(), "finished": _FakeTensor(),
        }


class _FakeTensor:
    def cpu(self):
        return self

    def numpy(self):
        import numpy as np
        return np.zeros(0, dtype="int32")

    def astype(self, *_a, **_k):
        import numpy as np
        return np.zeros(0, dtype="int32")


def _order_for(decode_first: str):
    """Run the real _forward_overlap with both halves stubbed; return call order.

    torch is patched at the MODULE attribute (`MR.torch`), not in sys.modules --
    patching sys.modules forces numpy to re-import and raises
    "cannot load module more than once per process".
    """
    from tnd import model_runner as MR

    fake_torch = mock.MagicMock()
    fake_torch.cuda.Stream.return_value = mock.MagicMock()
    fake_torch.cuda.current_stream.return_value = mock.MagicMock()
    fake_torch.cat.return_value = _FakeTensor()

    rec = _Recorder()
    self = types.SimpleNamespace(
        device="cuda:0",
        _prefill_stream=mock.MagicMock(),
        _decode_stream=None,
        _overlap_decode_priority=False,
        _overlap_decode_first=(decode_first == "1"),
        _prefill_graph_runner=None,
        _ovl_prof=False,
        _ovl_stats={"n": 0, "pf_enq": 0.0, "dec_enq": 0.0,
                    "sync": 0.0, "pf_graph_hits": 0},
        _forward_impl=rec,
        # Torch-profile seam (model_runner.py:303). With TND_TORCH_PROFILE
        # unset the real runner initialises these to (0, 0) and the block is
        # inert, so the stub mirrors the disabled state rather than the flag.
        _tp_skip=0,
        _tp_count=0,
        _tp_step=0,
        _tp=None,
        # no graph plan (the runner sets it per step; `_forward_overlap` reads it)
        _step_plan=None,
        # the join of the two halves (`_join_unmaterialised`, perf/mtp's split with verify rows)
        _join_unmaterialised=MR.GenerationModelRunner._join_unmaterialised,
    )
    self._batch_slice_decode_only = (
        lambda b: MR.GenerationModelRunner._batch_slice_decode_only(self, b))
    self._batch_slice_prefill_only = (
        lambda b: MR.GenerationModelRunner._batch_slice_prefill_only(self, b))

    nd, npf, nt = 4, 2, 24
    batch = {
        "num_decodes": nd, "num_reqs": nd + npf, "num_tokens": nt,
        "num_prefills": npf,
        "token_ids": np.zeros(nt, np.int32),
        "positions": np.zeros(nt, np.int32),
        "slot_mapping": np.zeros(nt, np.int32),
        "block_table": np.zeros((nd + npf, 4), np.int32),
        "seq_lens": np.full(nd + npf, 10, np.int32),
        "query_start_loc": np.array([0, 1, 2, 3, 4, 14, 24], np.int32),
        "req_ids": np.arange(nd + npf, dtype=np.uint64),
        "req_indices": np.arange(nd + npf, dtype=np.int32),
        "max_seq_len": 10,
    }
    with mock.patch.object(MR, "torch", fake_torch):
        MR.GenerationModelRunner._forward_overlap(
            self, batch,
            types.SimpleNamespace(temperature=0.0, ignore_eos=False), None,
        )
    return rec.calls


class OverlapEnqueueOrder(unittest.TestCase):
    def test_decode_is_enqueued_first_by_default(self):
        self.assertEqual(
            _order_for("1")[:2], ["decode", "prefill"],
            "decode must reach the GPU before prefill's ~18 ms host enqueue")

    def test_flag_restores_the_old_order_for_ab(self):
        self.assertEqual(_order_for("0")[:2], ["prefill", "decode"])

    def test_both_halves_are_still_enqueued_exactly_once(self):
        for flag in ("0", "1"):
            calls = _order_for(flag)
            self.assertEqual(sorted(calls), ["decode", "prefill"], flag)


if __name__ == "__main__":
    unittest.main()

"""Generic row-sharded table exchange across EP ranks (tnd.models.row_exchange).

Plan: the V4.1-Flash 8x B300 placement design, Phase 2.

What is pinned (CPU; ranks are threads):
1. Wire codecs: bf16/fp16 rows are exact; FP8 (E4M3, E8M0 per 16 or 32) and FP4
   (E2M1 + E8M0 per 32, or E4M3 per 16) round-trip representable values exactly
   and stay within their format's error bound otherwise; MXFP4 rows decode
   identically through TND's checkpoint decoder (``dequant_mxfp4``).
2. RowShardExchange over 3 ranks equals a whole-table lookup: exactly for bf16
   rows, and exactly ``decode(encode(row))`` for a quantised format. Duplicates
   are asked once; a rank with no ids keeps the lockstep (``dummy``); ids outside
   the table decode to zeros; a call over capacity is refused.
3. NcclTransport moves any dtype as bytes through ``all_to_all_bytes`` (here a
   fake over threads) and returns the same dtype and shape.

    /opt/homebrew/bin/python3.11 -m pytest tests/test_ep_row_exchange.py -v
"""
from __future__ import annotations

import os
import sys
import threading
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _run_ranks(world, fn):
    """Run fn(rank) on `world` threads; return the results in rank order."""
    out, errs = [None] * world, []

    def go(r):
        try:
            out[r] = fn(r)
        except BaseException as e:  # noqa: BLE001 - surfaced below
            errs.append(e)

    th = [threading.Thread(target=go, args=(r,)) for r in range(world)]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=60)
    if errs:
        raise errs[0]
    return out


@unittest.skipIf(torch is None, "torch not installed")
class Codecs(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(5)

    def test_half_codecs_are_exact(self):
        from tnd.models.row_exchange import codec_for
        x = torch.randn(7, 64, generator=self.g).to(torch.bfloat16)
        for name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
            c = codec_for(name)
            w = c.encode(x)
            self.assertEqual(w.shape, (7, c.row_bytes(64)))
            self.assertTrue(torch.equal(c.decode(w, 64), x.to(dt)))

    def test_fp8_round_trips_representable_values_and_bounds_the_rest(self):
        from tnd.models.row_exchange import FP8Codec
        for group in (16, 32):
            c = FP8Codec(group)
            exact = torch.tensor([[1.0, -2.0, 0.5, 448.0] * (64 // 4)]) * 2.0 ** -3
            self.assertTrue(torch.equal(c.decode(c.encode(exact), 64).float(), exact))
            x = torch.randn(9, 64, generator=self.g) * 10
            err = (c.decode(c.encode(x), 64).float() - x).abs().reshape(9, -1, group)
            amax = x.abs().reshape(9, -1, group).amax(-1, keepdim=True)
            self.assertTrue(bool((err <= amax * 2.0 ** -4 + 1e-6).all()), group)
            self.assertEqual(c.row_bytes(64), 64 + 64 // group)

    def test_fp4_g32_decodes_through_the_checkpoint_decoder(self):
        from tnd.models.deepseek_v4_quant import dequant_mxfp4
        from tnd.models.row_exchange import FP4Codec
        c = FP4Codec(32)
        x = torch.randn(5, 64, generator=self.g) * 3
        w = c.encode(x)
        ref = dequant_mxfp4(w[:, :32].contiguous(), w[:, 32:].contiguous().view(torch.float8_e8m0fnu))
        self.assertTrue(torch.equal(c.decode(w, 64), ref))

    def test_fp4_round_trips_representable_values_and_bounds_the_rest(self):
        from tnd.models.row_exchange import FP4Codec
        for group, bound in ((32, 1 / 3), (16, 0.2)):
            c = FP4Codec(group)
            exact = torch.tensor([[0.0, 0.5, -1.0, 1.5, 2.0, -3.0, 4.0, 6.0] * (64 // 8)])
            self.assertTrue(torch.equal(c.decode(c.encode(exact), 64).float(), exact), group)
            x = torch.randn(9, 64, generator=self.g)
            err = (c.decode(c.encode(x), 64).float() - x).abs().reshape(9, -1, group)
            amax = x.abs().reshape(9, -1, group).amax(-1, keepdim=True)
            self.assertTrue(bool((err <= amax * bound + 1e-6).all()), group)
            self.assertEqual(c.row_bytes(64), 32 + 64 // group)

    def test_fp4_midpoints_take_the_even_code(self):
        from tnd.models.row_exchange import FP4Codec
        # A group max of 6 makes the scale exactly 1 for both scale formats.
        mids = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
        even = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0]
        x = torch.tensor([mids * 4 + [-v for v in mids] * 4])
        want = torch.tensor([even * 4 + [-v for v in even] * 4])
        for group in (16, 32):
            c = FP4Codec(group)
            self.assertTrue(torch.equal(c.decode(c.encode(x), 64).float(), want), group)

    def test_fp4_builds_no_constant_tensors(self):
        # torch.tensor(list, device=cuda) is a host->device copy, which CUDA-graph
        # capture refuses; encode and decode must not call it.
        from unittest import mock

        from tnd.models.row_exchange import FP4Codec
        x = torch.randn(3, 64, generator=self.g)
        for group in (16, 32):
            c = FP4Codec(group)
            with mock.patch("torch.tensor", side_effect=AssertionError("torch.tensor called")):
                c.decode(c.encode(x), 64)

    def test_zero_rows_stay_zero_and_bad_arguments_are_refused(self):
        from tnd.models.row_exchange import FP4Codec, FP8Codec, codec_for
        for c in (FP8Codec(32), FP8Codec(16), FP4Codec(32), FP4Codec(16)):
            z = torch.zeros(2, 64)
            self.assertTrue(torch.equal(c.decode(c.encode(z), 64).float(), z))
        with self.assertRaises(ValueError):
            FP8Codec(8)
        with self.assertRaises(ValueError):
            codec_for("int3")
        with self.assertRaises(ValueError):
            FP8Codec(32).encode(torch.zeros(1, 48))


class _Spy:
    """ListTransport-shaped wrapper counting the ids each rank asks for."""

    def __init__(self, inner, asked_log):
        self.inner, self.world, self.rank, self.log = inner, inner.world, inner.rank, asked_log

    def exchange(self, send):
        if send and send[0].dtype == torch.long:
            self.log[self.rank] = int(sum(int((t >= 0).sum()) for t in send))
        return self.inner.exchange(send)


@unittest.skipIf(torch is None, "torch not installed")
class Exchange(unittest.TestCase):
    W, ROWS, D = 3, 50, 32

    def setUp(self):
        g = torch.Generator().manual_seed(9)
        self.table = torch.randn(self.ROWS, self.D, generator=g).to(torch.bfloat16)
        self.part = -(-self.ROWS // self.W)

    def _group(self, codec, capacity=64, log=None):
        from tnd.models.deepseek_v41_engram_ep import ThreadTransport
        from tnd.models.row_exchange import RowShardExchange, table_server
        tr = ThreadTransport.group(self.W, timeout=20)
        if log is not None:
            tr = [_Spy(t, log) for t in tr]
        xs = []
        for r in range(self.W):
            shard = self.table[r * self.part:(r + 1) * self.part]
            xs.append(RowShardExchange(
                tr[r], num_rows=self.ROWS, part=self.part, capacity=capacity,
                serve=table_server(shard, codec), decode=lambda w, c=codec: c.decode(w, self.D),
                row_bytes=codec.row_bytes(self.D)))
        return xs

    def test_equals_a_whole_table_lookup(self):
        from tnd.models.row_exchange import codec_for
        ids = [torch.tensor([[3, 49, 3], [17, 0, 33]]), torch.tensor([1, 2, 48, 25]),
               torch.tensor([10])]
        for name in ("bf16", "fp8_g32", "fp4_g16"):
            codec = codec_for(name)
            xs = self._group(codec)
            got = _run_ranks(self.W, lambda r: xs[r](ids[r]))
            whole = codec.decode(codec.encode(self.table.float()), self.D)
            for r in range(self.W):
                self.assertTrue(torch.equal(got[r], whole[ids[r]]), f"{name} rank {r}")

    def test_duplicates_are_asked_once_and_an_empty_rank_keeps_the_lockstep(self):
        from tnd.models.row_exchange import codec_for
        log = [None] * self.W
        xs = self._group(codec_for("bf16"), log=log)
        ids = [torch.tensor([7, 7, 7, 40, 40]), torch.tensor([], dtype=torch.long),
               torch.tensor([1, 1])]

        def call(r):
            if ids[r].numel() == 0:
                xs[r].dummy()
                return None
            return xs[r](ids[r])

        got = _run_ranks(self.W, call)
        self.assertEqual(log, [2, 0, 1])
        self.assertEqual([x.calls for x in xs], [1, 1, 1])
        self.assertTrue(torch.equal(got[0], self.table[ids[0]]))

    def test_out_of_range_ids_decode_to_zeros_and_capacity_is_enforced(self):
        from tnd.models.row_exchange import codec_for
        xs = self._group(codec_for("bf16"), capacity=4)
        ids = torch.tensor([-1, 5, 50, 12])
        got = _run_ranks(self.W, lambda r: xs[r](ids))
        want = self.table[torch.tensor([0, 5, 0, 12])].clone()
        want[0] = 0
        want[2] = 0
        self.assertTrue(torch.equal(got[0], want))
        with self.assertRaisesRegex(ValueError, "capacity"):
            xs[0](torch.arange(5))

    def test_geometry_is_checked(self):
        from tnd.models.deepseek_v41_engram_ep import ThreadTransport
        from tnd.models.row_exchange import RowShardExchange
        with self.assertRaises(ValueError):
            RowShardExchange(ThreadTransport.group(2)[0], num_rows=10, part=4, capacity=8,
                             serve=lambda l: l, decode=lambda w: w, row_bytes=1)


@unittest.skipIf(torch is None, "torch not installed")
class Nccl(unittest.TestCase):
    """NcclTransport against a fake all_to_all_bytes (threads, byte semantics)."""

    def _fake(self, world):
        from tnd.models.deepseek_v41_engram_ep import ThreadTransport
        tr = ThreadTransport.group(world, timeout=20)

        class Disp:
            def __init__(self, r):
                self.r = r

            def world_size(self):
                return world

            def rank(self):
                return self.r

        def a2a(d, send, recv):
            self.assertEqual((send.dtype, recv.dtype), (torch.uint8, torch.uint8))
            self.assertEqual(send.numel() % world, 0)
            got = tr[d.r].exchange(list(send.view(world, -1).unbind(0)))
            recv.copy_(torch.stack(got).view(-1))

        return [Disp(r) for r in range(world)], a2a

    def test_any_dtype_travels_as_bytes(self):
        from tnd.models.row_exchange import NcclTransport
        disp, a2a = self._fake(2)
        ts = [NcclTransport(d, a2a) for d in disp]
        sends = [torch.arange(6, dtype=torch.long).view(2, 3) + 100 * r for r in range(2)]
        got = _run_ranks(2, lambda r: ts[r].all_to_all(sends[r]))
        self.assertEqual(got[0].dtype, torch.long)
        self.assertTrue(torch.equal(got[0], torch.stack([sends[0][0], sends[1][0]])))
        self.assertTrue(torch.equal(got[1], torch.stack([sends[0][1], sends[1][1]])))

    def test_a_row_exchange_over_the_nccl_transport(self):
        from tnd.models.row_exchange import NcclTransport, RowShardExchange, codec_for, table_server
        disp, a2a = self._fake(2)
        table = torch.randn(20, 32).to(torch.bfloat16)
        codec = codec_for("fp8_g16")
        xs = [RowShardExchange(NcclTransport(disp[r], a2a), num_rows=20, part=10, capacity=8,
                               serve=table_server(table[r * 10:(r + 1) * 10], codec),
                               decode=lambda w: codec.decode(w, 32), row_bytes=codec.row_bytes(32))
              for r in range(2)]
        ids = [torch.tensor([19, 0, 19]), torch.tensor([5, 11])]
        got = _run_ranks(2, lambda r: xs[r](ids[r]))
        whole = codec.decode(codec.encode(table.float()), 32)
        for r in range(2):
            self.assertTrue(torch.equal(got[r], whole[ids[r]]))


if __name__ == "__main__":
    unittest.main()

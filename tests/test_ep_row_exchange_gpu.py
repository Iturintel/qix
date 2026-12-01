"""The generic EP row exchange and DeepSeek-V4.1 under EP, on NVIDIA GPUs.

Plan: the V4.1-Flash 8x B300 placement design, Phase 2.
CPU twins: tests/test_ep_row_exchange.py, tests/test_ep_v41_serving.py.

What is pinned. Every case skips without CUDA. The EP cases also skip when the
build has no ``torch.classes.tnd_ep.EpDispatcher``. They FAIL when the dispatcher
is there but ``all_to_all_bytes`` is not: that is a stale build, not a CPU box.

1. Codecs on CUDA: encode and decode equal the CPU codec bit for bit, and a
   captured CUDA graph of encode + decode replays equal to eager on new rows.
2. World 1, one GPU, a real ``EpDispatcher``:
   - ``all_to_all_bytes`` copies the bytes;
   - it refuses CPU, non-uint8, unequal and aliased buffers;
   - ``RowShardExchange`` over ``NcclTransport`` equals a whole-table lookup;
   - a captured exchange replays equal to eager on new ids.
3. World N: spawned processes, real NCCL, every GPU up to 8.
   - ``all_to_all_bytes`` delivers every peer's segment bit for bit.
   - ``RowShardExchange`` equals a whole-table lookup of ``decode(encode(row))``
     for bf16, fp8_g16, fp8_g32, fp4_g16 and fp4_g32. The ids include duplicates
     and ids outside the table, and the last rank has no ids.
   - A captured exchange replays equal to eager on new ids.
   - V4.1's ``EngramExchange`` over ``EngramTable`` shards equals the whole table.
4. V4.1 under EP, 2 GPUs. A tiny V4.1 loads through ``load_model`` with
   ``TND_EP_WORLD_SIZE=2``, so each rank holds half the experts and half of each
   Engram table. ``_ep_runner.maybe_attach_ep_dispatcher`` wires it, as serving
   does. One lockstep step runs through ``V41ServeModel``. Each rank's logits must
   match a world-1 run of its own batch: the same load path and the same MoE
   kernels, with whole tables.

    python3 -m pytest tests/test_ep_row_exchange_gpu.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(os.path.dirname(_HERE), "build"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

CODECS = ("bf16", "fp8_g16", "fp8_g32", "fp4_g16", "fp4_g32")
D = 64
BS = 16


def _cuda() -> bool:
    return torch is not None and torch.cuda.is_available()


def _load_ep() -> tuple[bool, str]:
    """Load the EP ops from a build dir or the installed package (the DEB's
    ``libtnd_paged_cuda.so``, loaded by ``tnd.sampler``)."""
    if not _cuda():
        return False, "no CUDA"
    import glob
    for pat in ("libtnd_ep*.so", "libtnd_paged_cuda*.so"):
        for so in sorted(glob.glob(os.path.join(_BUILD_DIR, pat))):
            try:
                torch.ops.load_library(so)
            except Exception:  # noqa: BLE001 - a stale or duplicate library
                pass
    try:
        import tnd.sampler  # noqa: F401 - loads libtnd_paged_cuda.so from the install paths
    except Exception:  # noqa: BLE001
        pass
    from tnd import _ep_ops
    if not _ep_ops.dispatcher_available():
        return False, "torch.classes.tnd_ep.EpDispatcher is not registered (a build without EP)"
    return True, ""


_EP_OK, _EP_SKIP = _load_ep() if torch is not None else (False, "torch not installed")


def _require_bytes_op(test):
    from tnd import _ep_ops
    test.assertTrue(_ep_ops.available("all_to_all_bytes"),
                    "EpDispatcher is registered but all_to_all_bytes is not: the build "
                    "predates the op")


def _free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _file_barrier(out_dir: str, tag: str, rank: int, world: int, timeout_s: float = 300.0):
    """Barrier through sentinel files (no c10d), as in tests/test_ep_loopback.py."""
    import glob
    import time
    open(os.path.join(out_dir, f".barrier-{tag}-{rank}"), "w").close()
    deadline = time.time() + timeout_s
    while len(glob.glob(os.path.join(out_dir, f".barrier-{tag}-*"))) < world:
        if time.time() > deadline:
            raise TimeoutError(f"barrier {tag!r}: {world} ranks did not arrive in {timeout_s}s")
        time.sleep(0.05)


def _spawn(test, worker, world, *args):
    """Run ``worker(rank, world, out_dir, *args)`` on ``world`` processes; return
    each rank's JSON report."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(_free_port())
    os.environ["TND_EP_BOOTSTRAP_PORT"] = str(_free_port())
    with tempfile.TemporaryDirectory(prefix="ep-rowx-") as out_dir:
        torch.multiprocessing.spawn(worker, args=(world, out_dir, *args), nprocs=world, join=True)
        reports = []
        for r in range(world):
            with open(os.path.join(out_dir, f"rank{r}.json")) as f:
                reports.append(json.load(f))
    return reports


def _rank_env(rank: int, world: int) -> None:
    torch.cuda.set_device(rank)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank))


def _whole(codec, table, ids, num_rows):
    """What a lookup must return: decode(encode(row)), zeros outside the table."""
    full = codec.decode(codec.encode(table.float()), D)
    ok = (ids >= 0) & (ids < num_rows)
    out = full[torch.where(ok, ids, torch.zeros_like(ids))]
    return torch.where(ok.unsqueeze(-1), out, torch.zeros_like(out))


def _exchange(transport, codec, shard, num_rows, part, capacity):
    from tnd.models.row_exchange import RowShardExchange, table_server
    return RowShardExchange(transport, num_rows=num_rows, part=part, capacity=capacity,
                            serve=table_server(shard, codec),
                            decode=lambda w, c=codec: c.decode(w, D), row_bytes=codec.row_bytes(D))


def _capture(fn, warmup: int = 3):
    """Warm up on a side stream, then capture ``fn()``; returns (graph, output)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


# ---------------------------------------------------------------------------
# 1. Codecs on CUDA
# ---------------------------------------------------------------------------

@unittest.skipUnless(_cuda(), "no CUDA")
class CodecsOnCuda(unittest.TestCase):
    def _rows(self, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(37, D, generator=g) * 4
        x[0] = 0
        x[1] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * (D // 8))
        return x

    def test_cuda_equals_cpu_bit_for_bit(self):
        from tnd.models.row_exchange import codec_for
        x = self._rows(1)
        for name in CODECS:
            c = codec_for(name)
            w_cpu, w_gpu = c.encode(x), c.encode(x.cuda())
            self.assertTrue(torch.equal(w_gpu.cpu(), w_cpu), f"{name}: encode")
            self.assertTrue(torch.equal(c.decode(w_gpu, D).cpu(), c.decode(w_cpu, D)), f"{name}: decode")

    def test_a_captured_round_trip_replays_equal_to_eager(self):
        from tnd.models.row_exchange import codec_for
        for name in CODECS:
            c = codec_for(name)
            static = self._rows(2).cuda()
            g, out = _capture(lambda: c.decode(c.encode(static), D))
            new = self._rows(3).cuda()
            want = c.decode(c.encode(new), D)
            static.copy_(new)
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, want), name)


# ---------------------------------------------------------------------------
# 2. World 1: one GPU, a real dispatcher
# ---------------------------------------------------------------------------

@unittest.skipUnless(_EP_OK, _EP_SKIP)
class World1(unittest.TestCase):
    ROWS = 50

    def setUp(self):
        from tnd import _ep_ops
        _require_bytes_op(self)
        torch.cuda.set_device(0)
        self.d = _ep_ops.make_ep_dispatcher(1, 0, 8, 2, 128, 16)

    def tearDown(self):
        torch.cuda.synchronize()
        del self.d

    def test_bytes_are_copied(self):
        from tnd import _ep_ops
        send = torch.randint(0, 256, (4096,), dtype=torch.uint8, device="cuda")
        recv = torch.zeros_like(send)
        _ep_ops.all_to_all_bytes(self.d, send, recv)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(recv, send))

    def test_bad_buffers_are_refused(self):
        from tnd import _ep_ops
        ok = torch.zeros(64, dtype=torch.uint8, device="cuda")
        bad = [
            (torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8)),   # CPU
            (torch.zeros(16, device="cuda"), torch.zeros(16, device="cuda")),             # float32
            (ok, torch.zeros(32, dtype=torch.uint8, device="cuda")),                      # unequal
            (ok, ok),                                                                     # aliased
        ]
        for send, recv in bad:
            with self.assertRaises(RuntimeError):
                _ep_ops.all_to_all_bytes(self.d, send, recv)

    def test_exchange_equals_a_whole_table_lookup(self):
        from tnd.models.row_exchange import NcclTransport, codec_for
        g = torch.Generator().manual_seed(4)
        table = torch.randn(self.ROWS, D, generator=g).to(torch.bfloat16).cuda()
        ids = torch.tensor([3, 49, 3, -1, 17, 50, 0, 17], device="cuda")
        for name in CODECS:
            c = codec_for(name)
            x = _exchange(NcclTransport(self.d), c, table, self.ROWS, self.ROWS, 16)
            self.assertTrue(torch.equal(x(ids), _whole(c, table, ids, self.ROWS)), name)

    def test_a_captured_exchange_replays_equal_to_eager(self):
        from tnd.models.row_exchange import NcclTransport, codec_for
        g = torch.Generator().manual_seed(5)
        table = torch.randn(self.ROWS, D, generator=g).to(torch.bfloat16).cuda()
        for name in ("bf16", "fp8_g32", "fp4_g16"):
            c = codec_for(name)
            x = _exchange(NcclTransport(self.d), c, table, self.ROWS, self.ROWS, 16)
            static = torch.randint(0, self.ROWS, (12,), generator=g).cuda()
            graph, out = _capture(lambda: x(static))
            new = torch.randint(-2, self.ROWS + 2, (12,), generator=g).cuda()
            want = x(new)
            static.copy_(new)
            graph.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, want), name)
            del graph


# ---------------------------------------------------------------------------
# 3. World N: spawned processes over NCCL
# ---------------------------------------------------------------------------

def _world_n_worker(rank: int, world: int, out_dir: str) -> None:
    from tnd import _ep_ops
    from tnd.models.deepseek_v41_engram_ep import EngramExchange
    from tnd.models.deepseek_v41_layers import EngramTable
    from tnd.models.row_exchange import NcclTransport, codec_for

    _rank_env(rank, world)
    dev = torch.device("cuda", rank)
    d = _ep_ops.make_ep_dispatcher(world, rank, 8 * world, 2, 128, 64)
    report = {"rank": rank}

    # Bytes: segment p of rank q carries (arange * (q + 1) + p) mod 256.
    seg = 1000
    j = torch.arange(seg, device=dev, dtype=torch.int32)
    send = torch.cat([((j * (rank + 1) + p) % 256).to(torch.uint8) for p in range(world)])
    recv = torch.empty_like(send)
    _ep_ops.all_to_all_bytes(d, send, recv)
    torch.cuda.synchronize()
    want = torch.cat([((j * (q + 1) + rank) % 256).to(torch.uint8) for q in range(world)])
    assert torch.equal(recv, want), f"rank {rank}: all_to_all_bytes segments"
    report["bytes"] = True

    # Every codec over a table split by rows; the last rank asks for nothing.
    rows = 1000
    part = -(-rows // world)
    g = torch.Generator().manual_seed(7)
    table = (torch.randn(rows, D, generator=g) * 3).to(torch.bfloat16).to(dev)
    shard = table[rank * part:(rank + 1) * part]
    ask = torch.Generator().manual_seed(100 + rank)
    ids = torch.cat([torch.randint(-5, rows + 5, (40,), generator=ask),
                     torch.tensor([rank, rank, rows - 1, rows - 1])]).to(dev)
    tr = NcclTransport(d)
    for name in CODECS:
        c = codec_for(name)
        x = _exchange(tr, c, shard, rows, part, 64)
        if rank == world - 1:
            x.dummy(dev)
        else:
            assert torch.equal(x(ids), _whole(c, table, ids, rows)), f"rank {rank}: {name}"
        assert x.calls == 1
    report["codecs"] = list(CODECS)

    # V4.1's Engram: stored FP8 rows, exact.
    full = EngramTable(rows, D).to(dev)
    with torch.no_grad():
        full.weight.copy_((torch.randn(rows, D, generator=g) * 3).to(torch.float8_e4m3fn).to(dev))
        full.scale.copy_(torch.randint(120, 130, (rows, D // 32), generator=g)
                         .to(torch.uint8).view(torch.float8_e8m0fnu).to(dev))
    t = EngramTable(rows, D, shard=(rank, world)).to(dev)
    hi = min(t.hi, rows)
    with torch.no_grad():
        t.weight[: hi - t.lo].copy_(full.weight[t.lo:hi])
        t.scale[: hi - t.lo].copy_(full.scale[t.lo:hi])
    ex = EngramExchange(tr, t, capacity=64)
    eids = torch.randint(0, rows, (10, 4), generator=ask).to(dev)
    assert torch.equal(ex(eids), full(eids)), f"rank {rank}: engram"
    report["engram"] = True

    # Capture: every rank captures the same exchange in lockstep, then replays.
    c = codec_for("fp4_g16")
    x = _exchange(tr, c, shard, rows, part, 64)
    static = torch.randint(0, rows, (32,), generator=ask).to(dev)
    _file_barrier(out_dir, "pre-capture", rank, world)
    graph, out = _capture(lambda: x(static))
    _file_barrier(out_dir, "post-capture", rank, world)
    new = torch.randint(-3, rows + 3, (32,), generator=ask).to(dev)
    want = x(new)
    _file_barrier(out_dir, "pre-replay", rank, world)
    static.copy_(new)
    graph.replay()
    torch.cuda.synchronize()
    _file_barrier(out_dir, "post-replay", rank, world)
    assert torch.equal(out, want), f"rank {rank}: captured exchange"
    report["captured"] = True

    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(report, f)
    # A captured graph holds this rank's NCCL comm: destroy it before the dispatcher.
    del graph
    torch.cuda.synchronize()
    del d


@unittest.skipUnless(_EP_OK, _EP_SKIP)
class WorldN(unittest.TestCase):
    def test_every_gpu_exchanges_rows(self):
        _require_bytes_op(self)
        world = min(torch.cuda.device_count(), 8)
        if world < 2:
            self.skipTest("needs 2 or more GPUs")
        for r in _spawn(self, _world_n_worker, world):
            self.assertEqual(
                (r["bytes"], r["codecs"], r["engram"], r["captured"]),
                (True, list(CODECS), True, True), r["rank"])


# ---------------------------------------------------------------------------
# 4. V4.1 under EP
# ---------------------------------------------------------------------------

def _v41_batch(toks, bt, T, dev):
    n = toks.numel()
    sm = torch.tensor([int(bt[p // BS]) * BS + p % BS for p in range(n)])
    pads = list(range(1, 1 + T - n))
    ids = torch.cat([toks, torch.zeros(T - n, dtype=torch.long)])
    pos = torch.cat([torch.arange(n), torch.zeros(T - n, dtype=torch.long)])
    slots = torch.cat([sm, torch.full((T - n,), -1)])
    bts = torch.stack([bt] + [torch.full((4,), -1, dtype=torch.int32)] * (T - n))
    qsl = torch.tensor([0, n] + [n + k + 1 for k in range(T - n)])
    return ([t.to(dev) for t in (ids, pos, slots, bts, qsl)], frozenset(pads))


def _v41_load(ckpt_dir, world, rank, dev, hasher):
    from unittest import mock

    from tnd import _ep_runner
    from tnd.model_loader import load_model
    env = {"TND_V41_SERVE": "1", "TND_EP_WORLD_SIZE": str(world), "TND_EP_RANK": str(rank)}
    with mock.patch.dict(os.environ, env), \
            mock.patch("tnd.models.deepseek_v41_serve.build_hasher", return_value=hasher):
        model, _ = load_model(ckpt_dir, dtype="auto", device=str(dev))
        disp = _ep_runner.maybe_attach_ep_dispatcher(model, max_batch_size=12,
                                                     max_num_batched_tokens=12)
    return model, disp


def _v41_worker(rank: int, world: int, out_dir: str, ckpt_dir: str) -> None:
    from test_deepseek_v41_serve_wiring import _tiny

    from tnd._ep_runner import EpLockstepPlan
    _rank_env(rank, world)
    dev = torch.device("cuda", rank)
    _, cfg, hasher = _tiny()
    g = torch.Generator().manual_seed(4)
    seqs = [torch.randint(0, cfg.vocab_size, (n,), generator=g) for n in (12, 9)]
    bts = [torch.tensor([1, 2, 3, 4], dtype=torch.int32), torch.tensor([5, 6, 7, 8], dtype=torch.int32)]
    pool = types.SimpleNamespace(num_blocks=16, block_size=BS)
    toks, bt = seqs[rank], bts[rank]

    # World 1: this rank's batch alone, whole tables, the same MoE kernels.
    lone, d1 = _v41_load(ckpt_dir, 1, 0, dev, hasher)
    assert lone.model.engram_lookup is None
    (ids, pos, sm, btab, qsl), _ = _v41_batch(toks, bt, toks.numel(), dev)
    with torch.inference_mode():
        want = lone(ids, pos, kv_cache=pool, slot_mapping=sm, block_table=btab,
                    query_start_loc=qsl)[int(qsl[1]) - 1].float().cpu()
    del lone, d1
    torch.cuda.synchronize()

    # World 2: half the experts, half of each Engram table, one lockstep step.
    model, d2 = _v41_load(ckpt_dir, world, rank, dev, hasher)
    assert model.model.engram_lookup, "no Engram exchange was built"
    (ids, pos, sm, btab, qsl), pads = _v41_batch(toks, bt, 12, dev)
    model.set_ep_lockstep(EpLockstepPlan(12, 1, False, True, pads))
    with torch.inference_mode():
        got = model(ids, pos, kv_cache=pool, slot_mapping=sm, block_table=btab,
                    query_start_loc=qsl)[int(qsl[1]) - 1].float().cpu()
    torch.cuda.synchronize()
    calls = sum(e.calls for e in model.model.engram_lookup.values())
    diff = (got - want).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(got, want, dim=0).item()
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump({"rank": rank, "max_abs": diff, "scale": want.abs().max().item(), "cos": cos,
                   "argmax": [int(got.argmax()), int(want.argmax())], "engram_calls": calls,
                   "experts": model.load_report["experts"]}, f)
    del model, d2
    torch.cuda.synchronize()


@unittest.skipUnless(_EP_OK, _EP_SKIP)
class V41UnderEp(unittest.TestCase):
    def test_each_rank_matches_a_world1_run(self):
        from test_deepseek_v41_serve_wiring import _tiny, _write_checkpoint
        from test_deepseek_v41_weights import SyntheticCheckpoint
        _require_bytes_op(self)
        if torch.cuda.device_count() < 2:
            self.skipTest("needs 2 GPUs")
        sc = SyntheticCheckpoint("test_from_a_mapping")
        sc.setUp()
        raw, cfg, _ = _tiny()
        with tempfile.TemporaryDirectory(prefix="v41-ckpt-") as ckpt_dir:
            _write_checkpoint(ckpt_dir, sc.ckpt, raw)
            reports = _spawn(self, _v41_worker, 2, ckpt_dir)
        n_local = cfg.n_routed_experts // 2
        for r in reports:
            msg = json.dumps(r)
            self.assertEqual(r["experts"], cfg.n_layers * n_local * 3, msg)
            self.assertGreater(r["cos"], 0.9999, msg)
            self.assertLessEqual(r["max_abs"], 1e-2 * max(r["scale"], 1.0), msg)
            self.assertEqual(r["argmax"][0], r["argmax"][1], msg)
        self.assertEqual(reports[0]["engram_calls"], reports[1]["engram_calls"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""EP Phase 0 — dispatch/combine loopback, BITWISE (T3 acceptance).

From the approved plan (the EP phase 0 dispatcher design,
task T3): "EP=2 loopback: dispatch → identity → combine reconstructs input
**bitwise** (no GEMM); EP=1 same test on the same code." The identity GEMM
stand-in passes the expert packet through unmodified, so the only numerics
under test are the perm-scatter pack, both all-to-alls, and the weighted
scatter-add in ``ep_combine`` (fp32 accumulate, ascending slot order — the
``ep_dispatcher.h`` weight contract: the router weight travels in the packet
and is applied EXACTLY ONCE, by the combine).

Implementation contract asserted here (``csrc/distributed/ep_dispatcher.h``):

- ``ep_dispatch`` returns non-owning views ``(recv_x [N*c_step,K] bf16,
  recv_w fp32 [N*c_step], recv_local_ids int32 [N*c_step])`` with
  c_step = T·top_k of THIS call (<= the dispatcher capacity
  C = max_tokens·top_k — the slabs stay max-sized; only the view extent and
  the tail fill scale with the step) — valid until the next dispatch on the
  same dispatcher.
- **Packed layout** (what the slots GEMM consumes): the received wire
  staging is compacted on-device into source-major order — source s's rows
  are ``[recv_offsets[s], recv_offsets[s] + recv_counts[s])`` — and the tail
  ``[recv_offsets[N], N*c_step)`` carries ``x = 0, w = 0, local_id = C`` (the
  capacity sentinel the padded aligner skips: C > any real local id).
- **Order**: the pack is a STABLE counting sort (ascending original order
  inside every segment — deterministic), but the assertions here stay
  order-free anyway: packet payloads are compared as MULTISETS of
  (x-row, w, local_id) triples (world=1) or against rank-constant patterns
  (world=2, where order is irrelevant by construction). The combine output
  is order-independent (gathered via ``inv`` in original token order) —
  bitwise assertions stay.
- EP=1 runs the SAME ops; the collective degenerates to the self-segment
  local permute copy. No branch anywhere.

How bitwise equality is made exact (and why it is a fair gate):

- **One-hot router weights** (``w[:, 0] = 1``, rest 0): every combine term is
  ``1·x`` or ``0·x`` — exact in ANY accumulation precision.
- **Power-of-two weights** (``w[j] = 2^-(j+1)``, ``w[k-1] = 2^-(k-1)`` — sums
  to exactly 1.0): every term is an exponent-shifted copy of ``x`` and every
  partial sum fits fp32's 24-bit mantissa (bf16 payload: 8 mantissa bits + ≤5
  exponent spread), so the fp32-accumulating combine is bitwise regardless of
  the (fixed, ascending) add order. A bf16-accumulating combine would fail
  this case on purpose — the T3 gate is "bitwise".

Anti-mock discipline (plan composition rule 5 / Law 4): the receive slab is
filled with a NaN sentinel before the measured dispatch and asserted
overwritten afterwards — at world ≥ 1 every one of the N·c_step packet rows
is written (real rows by the compaction, the padding tail by the sentinel
fill). At world=2 the hard proof that real bytes crossed ranks: each rank's
hidden rows are a rank-distinct bf16-exact pattern, and every rank asserts
the PEER's pattern arrived in its packed packet, bitwise.

Also covered: the C padding-sentinel contract (the packed tail, world=2),
world=1's exactly-full packet (the view is c_step == M rows, all real — no
tail at world=1), dispatch/packet multiset determinism,
combine bitwise determinism, the capacity edge (T == max_tokens, c_step == C),
T = 1, and
CUDA-graph capture of the dispatch+combine sequence (warmup → capture →
replay with new inputs == eager), the kernel-level de-risk for T6's
NCCL-in-graph capture.

The world=2 case spawns two processes with ``torch.multiprocessing.spawn``
(torchrun-compatible env: MASTER_ADDR/MASTER_PORT + TND_EP_BOOTSTRAP_PORT
from the parent, RANK/WORLD_SIZE/LOCAL_RANK set in each child) and needs 2
GPUs — the Phase-0 target box is one a2-highgpu-2g (2× A100-40).

    pytest tests/test_ep_loopback.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

_N_EXPERTS = 64
_HIDDEN = 128


def _load_ep_library() -> tuple[bool, str]:
    import glob

    import torch

    loaded_any = False
    for pat in ("libtnd_ep*.so", "libtnd_paged_cuda*.so"):
        for so in sorted(glob.glob(os.path.join(_BUILD_DIR, pat))):
            try:
                torch.ops.load_library(so)
                loaded_any = True
            except Exception:  # noqa: BLE001 — wrong arch/stale build
                pass
    try:
        from tnd import _ep_ops
        if _ep_ops.dispatcher_available():
            return True, ""
        return False, "torch.classes.tnd_ep.EpDispatcher not registered"
    except Exception as e:  # noqa: BLE001
        detail = "" if loaded_any else f" (no EP library found under {_BUILD_DIR})"
        return False, (
            f"tnd._ep_ops unavailable: {e}{detail}; "
            "build with -DTND_ENABLE_EP=ON (T1)"
        )


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        return _load_ep_library()
    except Exception as e:  # noqa: BLE001
        return False, f"setup error: {e}"


_OK, _SKIP = _capabilities()


def _make_dispatcher(world_size: int, rank: int, n_experts: int, top_k: int,
                     hidden: int, max_tokens: int):
    from tnd import _ep_ops

    return _ep_ops.make_ep_dispatcher(
        world_size, rank, n_experts, top_k, hidden, max_tokens)


def _ep_dispatch(dispatcher, hidden, topk_ids, topk_w):
    from tnd import _ep_ops

    return _ep_ops.ep_dispatch(dispatcher, hidden, topk_ids, topk_w)


def _ep_combine(dispatcher, packet_out):
    from tnd import _ep_ops

    return _ep_ops.ep_combine(dispatcher, packet_out)


# ----------------------------------------------------------------------
# Test data helpers.
# ----------------------------------------------------------------------
def _onehot_weights(t: int, k: int, device):
    """w[:, 0] = 1, rest 0 — combine returns Σ w_j·x = x in ANY precision."""
    import torch

    w = torch.zeros(t, k, dtype=torch.float32, device=device)
    w[:, 0] = 1.0
    return w


def _pow2_weights(t: int, k: int, device):
    """w[j] = 2^-(j+1) for j < k-1 and w[k-1] = 2^-(k-1) — sums to exactly
    1.0, so the fp32-accumulating combine is bitwise-exact (module docstring)."""
    import torch

    coeffs = [0.5 ** (j + 1) for j in range(k - 1)] + [0.5 ** (k - 1)]
    assert abs(sum(coeffs) - 1.0) == 0.0, "power-of-two weights must sum to 1"
    w = torch.tensor(coeffs, dtype=torch.float32, device=device)
    return w.unsqueeze(0).expand(t, k).contiguous()


def _distinct_ids_np(rng, t: int, k: int, e: int):
    import numpy as np

    scores = rng.random((t, e))
    ids = np.argsort(scores, axis=1)[:, :k]
    return np.ascontiguousarray(ids.astype(np.int32))


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _row_triples(recv_x, recv_w, recv_ids, m: int):
    """Multiset of (x-row bits, w, local_id) over the first m packet rows —
    the order-free packet payload (the pack is stable/deterministic, but the
    assertions stay order-free by construction)."""
    from collections import Counter

    import torch

    x = recv_x[:m].cpu().view(torch.int16).numpy()
    w = recv_w[:m].cpu().numpy()
    ids = recv_ids[:m].cpu().numpy()
    return Counter(
        (x[j].tobytes(), float(w[j]), int(ids[j])) for j in range(m))


def _file_barrier(out_dir: str, tag: str, rank: int, world: int,
                  timeout_s: float = 300.0) -> None:
    """Crude multi-process barrier via sentinel files (no c10d dependency)."""
    import glob
    import time

    open(os.path.join(out_dir, f".barrier-{tag}-{rank}"), "w").close()
    deadline = time.time() + timeout_s
    while len(glob.glob(os.path.join(out_dir, f".barrier-{tag}-*"))) < world:
        if time.time() > deadline:
            raise TimeoutError(
                f"barrier {tag!r}: {world} ranks did not arrive in {timeout_s}s")
        time.sleep(0.05)


# ----------------------------------------------------------------------
# World=1: same-process loopback over the degenerate (local-permute) path.
# ----------------------------------------------------------------------
@unittest.skipUnless(_OK, _SKIP)
class TestEpLoopbackWorld1(unittest.TestCase):

    def _run_loopback(self, t: int, k: int, max_tokens: int, weights_kind: str,
                      seed: int) -> None:
        import numpy as np
        import torch

        dev = "cuda"
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        dispatcher = _make_dispatcher(1, 0, _N_EXPERTS, k, _HIDDEN, max_tokens)
        m = t * k  # real packet rows at world=1 (single source, exactly full)
        # The view is [N*c_step] with c_step = m <= C = max_tokens*k — the
        # slab stays max-sized; only the view extent scales with the step.

        hidden = torch.randn(t, _HIDDEN, device=dev, dtype=torch.bfloat16) * 0.5
        ids = torch.from_numpy(_distinct_ids_np(rng, t, k, _N_EXPERTS)).to(dev)
        if weights_kind == "onehot":
            w = _onehot_weights(t, k, dev)
        else:
            w = _pow2_weights(t, k, dev)
        assert ids.dtype == torch.int32 and ids.is_contiguous()
        assert w.dtype == torch.float32 and w.is_contiguous()

        # Prime the dispatcher once so the persistent recv slab exists, then
        # poison it with a NaN sentinel (anti-mock: the measured dispatch must
        # really write the slab — the views are valid until the next dispatch).
        rx1, _rw1, _rid1 = _ep_dispatch(dispatcher, hidden, ids, w)
        self.assertEqual(tuple(rx1.shape), (m, _HIDDEN),
                         "world=1: recv_x must be [N*c_step, K] (step-M-scaled)")
        rx1.fill_(float("nan"))

        recv_x, recv_w, recv_ids = _ep_dispatch(dispatcher, hidden, ids, w)
        self.assertEqual(recv_x.data_ptr(), rx1.data_ptr(),
                         "dispatcher must reuse its persistent recv slab")
        self.assertEqual(tuple(recv_w.shape), (m,))
        self.assertEqual(tuple(recv_ids.shape), (m,))
        self.assertEqual(recv_w.dtype, torch.float32)
        self.assertEqual(recv_ids.dtype, torch.int32)

        # Sentinel overwritten on every packet row → the op really ran.
        self.assertFalse(bool(recv_x.isnan().any()),
                         "recv slab still holds the NaN sentinel — no real write")

        # Payload (order-free): the real rows [0, m) must be the SAME multiset
        # of (x-row, w, local-id) triples as the slot expansion of the inputs.
        expect_x = hidden.repeat_interleave(k, dim=0)
        self.assertEqual(
            _row_triples(recv_x, recv_w, recv_ids, m),
            _row_triples(expect_x, w.reshape(-1), ids.reshape(-1), m),
            "world=1 packet payload must equal the slot expansion as a multiset",
        )
        # Real rows carry real local ids. At world=1 the view is exactly full
        # (recv_offsets[1] == m == N*c_step — no tail rows exist); the
        # C-sentinel padding tail is asserted by the world=2 case below.
        self.assertLess(int(recv_ids[:m].max()), _N_EXPERTS,
                        "world=1: real rows must hold real local expert ids")
        self.assertEqual(int(recv_ids.numel()), m,
                         "world=1: the packet view must end at N*c_step")

        # Identity GEMM stand-in: pass the packet through, combine must
        # reconstruct the input BITWISE.
        out = _ep_combine(dispatcher, recv_x)
        self.assertEqual(tuple(out.shape), (t, _HIDDEN))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(out, hidden),
            f"combine must reconstruct the input bitwise ({weights_kind} weights)",
        )

        # Determinism: same inputs → same packet multiset + bitwise-identical
        # combine output (the combine gathers via inv in original token order,
        # so it is deterministic even where the pack order is not).
        det_out = out.clone()
        rx_b, rw_b, rid_b = _ep_dispatch(dispatcher, hidden, ids, w)
        out_b = _ep_combine(dispatcher, rx_b)
        self.assertEqual(
            _row_triples(rx_b, rw_b, rid_b, m),
            _row_triples(expect_x, w.reshape(-1), ids.reshape(-1), m),
            "dispatch packet multiset must be deterministic for identical inputs",
        )
        self.assertTrue(torch.equal(out_b, det_out),
                        "combine must be bitwise deterministic for identical inputs")

    def test_onehot_weights_bitwise(self):
        self._run_loopback(t=8, k=6, max_tokens=16, weights_kind="onehot",
                           seed=0xD1)

    def test_pow2_weights_bitwise(self):
        """fp32-accumulating combine is bitwise under power-of-two weights
        that sum to exactly 1 (the documented fp32-accumulate contract)."""
        self._run_loopback(t=8, k=6, max_tokens=16, weights_kind="pow2",
                           seed=0xD2)

    def test_pow2_weights_k2_bitwise(self):
        self._run_loopback(t=12, k=2, max_tokens=16, weights_kind="pow2",
                           seed=0xD3)

    def test_single_token(self):
        self._run_loopback(t=1, k=6, max_tokens=4, weights_kind="onehot",
                           seed=0xD4)

    def test_capacity_edge_no_padding(self):
        """T == max_tokens: c_step == C — the packet is exactly the slab-full
        capacity case (at world=1: exactly full, no tail)."""
        self._run_loopback(t=16, k=6, max_tokens=16, weights_kind="onehot",
                           seed=0xD5)

    def test_graph_capture_bitwise(self):
        """dispatch+combine inside a CUDA graph: replay with new inputs must
        match the eager result (combine bitwise; packet as a multiset) — the
        kernel-level T6 de-risk."""
        import numpy as np
        import torch

        t, k, max_tokens = 8, 6, 8
        m = t * k
        rng = np.random.default_rng(0xD6)
        torch.manual_seed(0xD6)
        dispatcher = _make_dispatcher(1, 0, _N_EXPERTS, k, _HIDDEN, max_tokens)

        static_h = torch.randn(t, _HIDDEN, device="cuda", dtype=torch.bfloat16)
        static_ids = torch.from_numpy(
            _distinct_ids_np(rng, t, k, _N_EXPERTS)).to("cuda")
        static_w = _onehot_weights(t, k, "cuda")

        with torch.inference_mode():
            # Warmup on the capture side-stream discipline (mirrors
            # test_moe_fused_graph_capturable): run eagerly before capture.
            for _ in range(3):
                rx, _rw, _rid = _ep_dispatch(dispatcher, static_h, static_ids,
                                             static_w)
                _ep_combine(dispatcher, rx)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_rx, g_rw, g_rid = _ep_dispatch(
                    dispatcher, static_h, static_ids, static_w)
                g_out = _ep_combine(dispatcher, g_rx)

            # Eager reference on NEW data (fills the dispatcher slabs), then
            # replay over the same new data and compare against the clones.
            new_h = torch.randn(t, _HIDDEN, device="cuda", dtype=torch.bfloat16)
            e_rx, e_rw, e_rid = _ep_dispatch(dispatcher, new_h, static_ids,
                                             static_w)
            e_out = _ep_combine(dispatcher, e_rx).clone()
            e_triples = _row_triples(e_rx, e_rw, e_rid, m)

            static_h.copy_(new_h)
            graph.replay()
            torch.cuda.synchronize()

        self.assertEqual(
            _row_triples(g_rx, g_rw, g_rid, m), e_triples,
            "graph-replayed dispatch packet must equal the eager packet (multiset)")
        self.assertTrue(torch.equal(g_out, e_out),
                        "graph-replayed combine must match eager bitwise")

        # Teardown order (T0-spike gotcha): the graph's cudaGraphExec handles
        # reference the NCCL comm — destroy them BEFORE the dispatcher, or
        # ncclCommDestroy/finalize can hang when the frame drops its locals.
        del graph
        torch.cuda.synchronize()


# ----------------------------------------------------------------------
# World=2: two spawned processes, real all-to-all over NCCL.
# ----------------------------------------------------------------------
def _loopback_world2_worker(rank: int, world: int, out_dir: str,
                            run_id: str) -> None:
    """Child body (top-level for multiprocessing spawn pickling).

    Fixed deterministic routing: T=4 tokens, k=2, token t routes to experts
    (t, E_loc + t) — one slot to each rank per token — so every rank keeps 4
    slots and sends 4 slots to the peer, and each rank-constant hidden pattern
    makes the packet content order-free by construction. The PACKED packet
    holds source p's 4 slots at rows [p*T, (p+1)*T) (recv_counts are uniform
    here) and the tail [world*T, N*c_step) is sentinel padding (x=0, w=0,
    id=C) — with max_tokens > T on purpose, so c_step (= M) < C and the
    step-M-scaled view/tail contract is what the assertions pin.
    """
    import json

    import torch

    torch.cuda.set_device(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)

    e = _N_EXPERTS
    k, t, hidden_dim = 2, 4, _HIDDEN
    e_loc = e // world
    # max_tokens > T on purpose: c_step = T*k < C = max_tokens*k, so the
    # step-M-scaled view/tail contract (NOT the max-sized slab) is what the
    # assertions below pin — the old capacity-fixed contract would expose
    # world*C rows here.
    max_tokens = t + 3
    m = t * k          # c_step of this call
    cap = max_tokens * k  # construction capacity C (the padding sentinel)
    dev = torch.device("cuda", rank)

    dispatcher = _make_dispatcher(world, rank, e, k, hidden_dim, max_tokens)

    # bf16-exact rank pattern: value = rank*2 + (col % 16)/16 (dyadic → exact).
    col = (torch.arange(hidden_dim, dtype=torch.float32) % 16.0) / 16.0
    patterns = [(r * 2.0 + col).to(torch.bfloat16) for r in range(world)]
    hidden = patterns[rank].unsqueeze(0).repeat(t, 1).contiguous().to(dev)
    patterns = [p.to(dev) for p in patterns]

    ids = torch.tensor(
        [[tok, e_loc + tok] for tok in range(t)], dtype=torch.int32, device=dev)
    w = _onehot_weights(t, k, dev)

    # Anti-mock sentinel (same discipline as the world=1 case; every one of
    # the N*c_step packet rows is rewritten — real rows by the compaction, the
    # padding tail by the sentinel fill).
    rx1, _rw1, _rid1 = _ep_dispatch(dispatcher, hidden, ids, w)
    assert tuple(rx1.shape) == (world * m, hidden_dim), (
        f"rank {rank}: recv_x must be [N*c_step, K] (step-M-scaled), got "
        f"{tuple(rx1.shape)}")
    rx1.fill_(float("nan"))
    recv_x, recv_w, recv_ids = _ep_dispatch(dispatcher, hidden, ids, w)
    assert recv_x.data_ptr() == rx1.data_ptr(), "persistent recv slab"
    assert not bool(recv_x[: world * m].isnan().any()), "sentinel not overwritten"

    # Packed-packet expectations (identical on every rank for this routing):
    # each source sends exactly T slots here, so recv_offsets = [0, T, 2T] —
    # rows [p*T, (p+1)*T) = source p's slots (the rank-constant pattern makes
    # order irrelevant), and the tail [world*T, N*c_step) = padding
    # (x=0, w=0, id=C with C = max_tokens*k — the construction capacity, NOT
    # c_step: the sentinel must stay a constant > any real local id).
    for p in range(world):
        seg = slice(p * t, p * t + t)
        expect_rows = patterns[p].unsqueeze(0).expand(t, hidden_dim)
        assert torch.equal(recv_x[seg], expect_rows), (
            f"rank {rank}: packed rows for source {p} are not its pattern "
            "(peer rows prove real bytes crossed)")
        # Valid local ids are the source's dest-here slots as a multiset:
        # experts 0..3 → local 0..3 on either rank.
        got_ids = recv_ids[seg].cpu().sort().values
        assert got_ids.tolist() == [0, 1, 2, 3], (
            f"rank {rank}: source {p} local ids {got_ids.tolist()} != [0,1,2,3]")
        # One-hot weights: every slot destined for rank 0 is a j=0 slot
        # (w=1.0); destined for rank 1 a j=1 slot (w=0.0).
        want_w = 1.0 if rank == 0 else 0.0
        assert bool((recv_w[seg] == want_w).all()), (
            f"rank {rank}: source {p} weights must all be {want_w}")
    tail = slice(world * t, world * m)
    assert torch.equal(recv_x[tail], torch.zeros(
        world * m - world * t, hidden_dim, dtype=torch.bfloat16, device=dev)), (
        f"rank {rank}: packet tail padding x rows must be zero")
    assert bool((recv_ids[tail] == cap).all()), (
        f"rank {rank}: packet tail ids must be the C sentinel (C == {cap})")
    assert bool((recv_w[tail] == 0.0).all()), (
        f"rank {rank}: packet tail weights must be zero")

    # Bytes-from-peer count for the parent report (Law 4 proof).
    peer_seg = recv_x[(1 - rank) * t:(1 - rank) * t + t]
    peer_rows = int((peer_seg == patterns[1 - rank].unsqueeze(0))
                    .all(dim=-1).sum().item())
    assert peer_rows == t, (
        f"rank {rank}: expected {t} rows from the peer, found {peer_rows}")

    # Identity → combine reconstructs the rank's own input bitwise.
    out = _ep_combine(dispatcher, recv_x)
    assert torch.equal(out, hidden), (
        f"rank {rank}: combine did not reconstruct the input bitwise")

    # ---- CUDA-graph capture of the dispatch+combine pair (NCCL in graph).
    # Both ranks capture/replay the identical op sequence in lockstep (NCCL
    # graph-capture requirement); file barriers keep the phases aligned.
    static_h = hidden.clone()
    static_ids = ids.clone()
    static_w = w.clone()
    with torch.inference_mode():
        for _ in range(3):  # warmup (also warms the NCCL channels)
            rx, _rw, _rid = _ep_dispatch(dispatcher, static_h, static_ids,
                                         static_w)
            _ep_combine(dispatcher, rx)
        torch.cuda.synchronize()
        _file_barrier(out_dir, f"{run_id}-pre-capture", rank, world)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_rx, _g_rw, _g_rid = _ep_dispatch(dispatcher, static_h, static_ids,
                                               static_w)
            g_out = _ep_combine(dispatcher, g_rx)
        _file_barrier(out_dir, f"{run_id}-post-capture", rank, world)

        # Eager reference on new data, then replay over it.
        new_h = (hidden + 1.0).contiguous()  # still a bf16-exact pattern + 1
        e_rx, _e_rw, _e_rid = _ep_dispatch(dispatcher, new_h, static_ids,
                                           static_w)
        e_out = _ep_combine(dispatcher, e_rx).clone()
        e_rx_seg = e_rx[: world * m].clone()
        _file_barrier(out_dir, f"{run_id}-pre-replay", rank, world)
        static_h.copy_(new_h)
        graph.replay()
        torch.cuda.synchronize()
        _file_barrier(out_dir, f"{run_id}-post-replay", rank, world)

    assert torch.equal(g_rx[: world * m], e_rx_seg), (
        f"rank {rank}: graph-replayed dispatch != eager (patterns are "
        "rank-constant, so the packet comparison is order-free)")
    assert torch.equal(g_out, e_out), (
        f"rank {rank}: graph-replayed combine != eager")

    report = {
        "rank": rank,
        "peer_rows": peer_rows,
        "combine_bitwise": True,
        "sentinel_overwritten": True,
        "graph_replay_bitwise": True,
    }
    with open(os.path.join(out_dir, f"loopback-rank{rank}.json"), "w") as f:
        json.dump(report, f)

    # Teardown order (T0-spike gotcha): the captured graph's cudaGraphExec
    # handles reference this rank's NCCL comm — destroy them BEFORE the
    # dispatcher, or ncclCommDestroy/finalize hangs at interpreter exit.
    del graph
    torch.cuda.synchronize()
    del dispatcher


@unittest.skipUnless(_OK, _SKIP)
class TestEpLoopbackWorld2(unittest.TestCase):

    def test_world2_loopback_bitwise(self):
        import json
        import tempfile
        import uuid

        import torch

        if torch.cuda.device_count() < 2:
            self.skipTest("world=2 loopback needs 2 GPUs (a2-highgpu-2g)")

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(_free_port())
        os.environ["TND_EP_BOOTSTRAP_PORT"] = str(_free_port())
        run_id = uuid.uuid4().hex[:12]
        with tempfile.TemporaryDirectory(prefix="ep-loopback-") as out_dir:
            torch.multiprocessing.spawn(
                _loopback_world2_worker,
                args=(2, out_dir, run_id),
                nprocs=2,
                join=True,
            )
            for rank in (0, 1):
                with open(os.path.join(out_dir, f"loopback-rank{rank}.json")) as f:
                    report = json.load(f)
                self.assertEqual(report["peer_rows"], 4,
                                 f"rank {rank}: peer-byte proof failed")
                self.assertTrue(report["combine_bitwise"])
                self.assertTrue(report["sentinel_overwritten"])
                self.assertTrue(report["graph_replay_bitwise"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

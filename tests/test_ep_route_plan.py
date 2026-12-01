"""EP Phase 0 — ``plan_dispatch`` vs Python oracle (T2 acceptance).

Validates the CUDA route-plan kernel behind ``ep_plan_only`` against a slow,
unambiguous CPU reference. The ground truth is the implementation contract in
``csrc/distributed/ep_dispatcher.h`` (realizing the approved plan
the EP phase 0 dispatcher design):

- ``RoutePlan`` is flat SoA, all int32 device-resident. ``ep_plan_only``
  returns SIX tensors as non-owning views: ``send_counts[N]``,
  ``send_offsets[N+1]``, ``recv_counts[N]``, ``recv_offsets[N+1]``,
  ``perm[N*M]``, ``wts[N*M]`` (fp32), with M = T·top_k of the call.
- ``ExpertToRank`` is deduced: ``rank(e) = e // E_loc``, ``E_loc = E / N``
  (E % N != 0 aborts loudly in the ctor — tested here).
- **Wire layout**: N per-peer segments at the fixed stride M — wire slot
  ``j`` belongs to segment ``j // M`` (destination rank), and is VALID iff
  ``(j % M) < send_counts[j // M]`` ("elsewhere it is stale capacity").
  ``perm[j]`` maps a valid wire slot to its original token-slot in
  ``[0, M)``; ``send_offsets``/``recv_offsets`` describe the canonical packed
  layout (prefix sums) for the oracle.
- **Order**: intra-segment ``perm`` order is atomic-cursor order, NOT stable
  (``ep_dispatcher.h``); the oracle therefore compares counts/offsets
  EXACTLY (deterministic) and ``perm`` as per-segment multisets plus a
  bijection over ``[0, M)`` — the exact semantics, no order assumption.
- ``wts`` is the send-order weight slab written by the most recent
  ``ep_dispatch`` pack; plan itself needs no weights, so before any dispatch
  it is all zeros (asserted here — this test never dispatches).
- **LOCKSTEP-M**: every rank must call with the same M per step; the plan
  finalize kernel traps on mismatch. All cases below use the same T on every
  rank per case (ids differ, M doesn't). The dispatcher's ctor ``top_k``
  must equal the tensor's k (TORCH_CHECK) — one dispatcher per (world, k).

World simulation (single process, per the T2 acceptance "single proc, EP=1
and mocked EP=2"): one ``EpDispatcher`` per rank is created IN THIS PROCESS
and the world is exercised by giving each rank's dispatcher its own slice of
random ``topk_ids`` — ``recv_counts`` then only matches the oracle if the
fixed-size counts all-gather really exchanged the per-rank histograms.
Because ``ncclCommInitRank`` and the counts exchange are collective, the
per-rank constructors and ``ep_plan_only`` calls run on one thread per rank
(joined with a timeout so an NCCL rendezvous failure fails the test instead
of hanging pytest). NCCL assigns every rank of a communicator a DISTINCT
GPU — two ranks sharing a device abort init with "Duplicate GPU detected"
/ ncclInvalidUsage (across processes too) — so cases whose world exceeds
the local GPU count skip loudly; they run where the hardware allows. Rendezvous: MASTER_ADDR/MASTER_PORT env plus
``TND_EP_BOOTSTRAP_PORT`` (the implementation's own bootstrap port; without
it it derives MASTER_PORT+1).

Op calls go through the sanctioned seam ``tnd._ep_ops`` (mirrors
``tnd._cuda_ops``), which resolves the holder-method vs free-op convention
once — both are registered by ``csrc/distributed/ep_torch_bindings.cpp``.

Skipped cleanly when there is no CUDA build or the ``tnd_ep`` library is
absent (``-DTND_ENABLE_EP=OFF`` / T1 not merged on this host).

    pytest tests/test_ep_route_plan.py -v
"""
from __future__ import annotations

import os
import sys
import threading
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

_N_EXPERTS = 64        # DeepSeek-V2-Lite (benchmarks/tune_moe.py:17)
_HIDDEN = 128          # plan never touches the payload; any K works
_NCCL_JOIN_TIMEOUT_S = 180

# RoutePlan field order returned by ep_plan_only (ep_dispatcher.cpp:370-375).
_PLAN_FIELDS = (
    "send_counts", "send_offsets", "recv_counts", "recv_offsets", "perm", "wts",
)


def _load_ep_library() -> tuple[bool, str]:
    """dlopen the EP op library from the build tree and resolve the class.

    T1 appends the EP sources to ``TND_PAGED_CUDA_SOURCES`` (the plan's CMake
    note), so ``tnd_ep`` registers from libtnd_paged_cuda; a separate
    libtnd_ep*.so is also accepted. Mirrors the ``torch.ops.load_library``
    glob in tests/test_mla_graph_decode.py.
    """
    import glob

    import torch

    loaded_any = False
    for pat in ("libtnd_ep*.so", "libtnd_paged_cuda*.so"):
        for so in sorted(glob.glob(os.path.join(_BUILD_DIR, pat))):
            try:
                torch.ops.load_library(so)
                loaded_any = True
            except Exception:  # noqa: BLE001 — wrong arch/stale build; keep looking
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


def _ep_plan_only(dispatcher, topk_ids):
    from tnd import _ep_ops

    return _ep_ops.ep_plan_only(dispatcher, topk_ids)


# ----------------------------------------------------------------------
# Python oracle — the slow, unambiguous reference.
# ----------------------------------------------------------------------
def oracle_route_plan(per_rank_topk_ids: list, world_size: int,
                      n_experts: int) -> list:
    """Reference RoutePlan counts for every rank (host loops, no GPU).

    ``per_rank_topk_ids[r]`` is an array-like ``[T_r, k]`` of expert ids.
    Returns one dict per rank with numpy int32 arrays ``send_counts[N]``,
    ``send_offsets[N+1]``, ``recv_counts[N]``, ``recv_offsets[N+1]`` and the
    int64 ``dest[M_r]`` (destination rank per token-slot, row-major). The
    offsets are the canonical PACKED-layout prefix sums; the counts are all
    deterministic, so every one of these arrays must match EXACTLY. ``perm``
    is NOT produced here: its intra-segment order is the kernel's
    atomic-cursor order, so the test checks it as a per-segment multiset
    derived from ``dest`` (see ``_assert_wire_perm``).
    """
    import numpy as np

    e_loc = n_experts // world_size
    dests = []
    for ids in per_rank_topk_ids:
        flat = np.asarray(ids, dtype=np.int64).reshape(-1)
        dests.append(flat // e_loc)

    plans = []
    for r in range(world_size):
        dest = dests[r]
        send_counts = np.bincount(dest, minlength=world_size).astype(np.int32)
        send_offsets = np.zeros(world_size + 1, dtype=np.int32)
        send_offsets[1:] = np.cumsum(send_counts)
        # counts_a2a: rank r receives from rank s exactly what s sends to r.
        recv_counts = np.array(
            [int((dests[s] == r).sum()) for s in range(world_size)],
            dtype=np.int32,
        )
        recv_offsets = np.zeros(world_size + 1, dtype=np.int32)
        recv_offsets[1:] = np.cumsum(recv_counts)
        plans.append({
            "send_counts": send_counts,
            "send_offsets": send_offsets,
            "recv_counts": recv_counts,
            "recv_offsets": recv_offsets,
            "dest": dest,
        })
    return plans


def _distinct_ids(rng, t: int, k: int, e: int):
    """Random top-k routing with DISTINCT experts per token (realistic)."""
    import numpy as np

    scores = rng.random((t, e))
    ids = np.argsort(scores, axis=1)[:, :k]
    return np.ascontiguousarray(ids.astype(np.int32))


def _dup_ids(rng, t: int, k: int, e: int):
    """Random routing WITH replacement (duplicate experts per token allowed —
    harsher for the histogram/permute, impossible from a real top-k)."""
    import numpy as np

    return np.ascontiguousarray(rng.integers(0, e, size=(t, k), dtype=np.int32))


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _unpack_plan(tensors, world_size: int, m: int):
    """Map the 6-tensor hook return onto named fields and check the
    shape/dtype/contiguity contract (counts int32, wts fp32, all contiguous;
    perm/wts are wire-sized N*M)."""
    import torch

    tensors = list(tensors)
    if len(tensors) != 6:
        raise AssertionError(
            f"ep_plan_only returned {len(tensors)} tensors; expected 6 "
            f"({', '.join(_PLAN_FIELDS)}) per ep_dispatcher.cpp:370-375"
        )
    plan = dict(zip(_PLAN_FIELDS, tensors))
    n = world_size
    expected = {
        "send_counts": (n,), "send_offsets": (n + 1,),
        "recv_counts": (n,), "recv_offsets": (n + 1,),
        "perm": (n * m,), "wts": (n * m,),
    }
    for name, shape in expected.items():
        t = plan[name]
        assert tuple(t.shape) == shape, (
            f"{name}: shape {tuple(t.shape)} != expected {shape}")
        assert t.is_contiguous(), f"{name} must be contiguous (flat SoA rule)"
        want = torch.float32 if name == "wts" else torch.int32
        assert t.dtype == want, f"{name}: dtype {t.dtype} != {want}"
    return plan


@unittest.skipUnless(_OK, _SKIP)
class TestEpRoutePlanOracle(unittest.TestCase):
    """T2 gate: counts/offsets EXACT vs the oracle; perm as per-segment
    multisets (atomic-cursor order is the documented kernel contract)."""

    def _assert_counts_exact(self, plan: dict, oracle: dict, tag: str) -> None:
        import numpy as np

        for name in ("send_counts", "send_offsets", "recv_counts",
                     "recv_offsets"):
            got = plan[name].detach().cpu().numpy()
            want = oracle[name]
            self.assertTrue(
                np.array_equal(got, want),
                f"{tag}: {name} mismatch\n got: {got.tolist()}\nwant: {want.tolist()}",
            )

    def _assert_wire_perm(self, plan: dict, oracle: dict, world_size: int,
                          tag: str) -> None:
        """The full wire contract (ep_dispatcher.h): valid wire slots are a
        bijection onto [0, M) AND land in their destination segment (which
        makes the per-segment multisets equal by construction)."""
        import numpy as np

        dest = oracle["dest"]
        m = int(dest.shape[0])
        send_counts = plan["send_counts"].detach().cpu().numpy().astype(np.int64)
        perm = plan["perm"].detach().cpu().numpy().astype(np.int64)
        rows = world_size * m
        self.assertEqual(perm.shape[0], rows, f"{tag}: perm rows != N*M")

        wire = np.arange(rows, dtype=np.int64)
        seg = wire // m                      # destination segment of wire slot
        within = wire % m                    # slot index inside the segment
        valid = within < np.repeat(send_counts, m)
        vals = perm[valid]
        # Bijection: the valid wire slots carry every original slot exactly once.
        self.assertTrue(
            np.array_equal(np.sort(vals), np.arange(m, dtype=np.int64)),
            f"{tag}: valid perm entries are not a permutation of [0, M)",
        )
        # Segment consistency: original slot perm[j] is destined for segment(j).
        self.assertTrue(
            np.array_equal(dest[vals], seg[valid]),
            f"{tag}: perm places a slot in the wrong destination segment",
        )
        # Wts slab is untouched by plan (zeros before any ep_dispatch pack).
        wts = plan["wts"].detach().cpu().numpy()
        self.assertTrue(
            bool((wts == 0).all()),
            f"{tag}: wts must be zeros before any ep_dispatch (plan needs no "
            "weights — the pack writes this slab)",
        )

    # ------------------------------------------------------------------
    # Driver: one dispatcher per rank (per-rank thread at world > 1), one
    # top_k per call (the ctor top_k must equal the tensor k), same T on
    # every rank per case (LOCKSTEP-M), per-rank random ids (DP halves).
    # ------------------------------------------------------------------
    def _run_world_cases(self, world_size: int, top_k: int, cases: list,
                         seed: int) -> None:
        import numpy as np
        import torch

        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(_free_port())
        os.environ["TND_EP_BOOTSTRAP_PORT"] = str(_free_port())
        rng = np.random.default_rng(seed)
        n_devs = max(1, torch.cuda.device_count())
        max_tokens = max(t for t, _gen in cases)

        case_ids = [
            [gen(rng, t, top_k, _N_EXPERTS) for _ in range(world_size)]
            for t, gen in cases
        ]

        errors: list = [None] * world_size
        results: list = [None] * world_size

        if world_size > n_devs:
            # NCCL assigns every rank of a communicator a DISTINCT GPU:
            # two ranks sharing a device abort ncclCommInitRank with
            # "Duplicate GPU detected" / ncclInvalidUsage (init.cc) — across
            # processes too, not just in-process (proven on the a2-highgpu-2g
            # target with NCCL 2.28.9). So world > n_devs cannot run on this
            # host at all; skip loudly rather than fake the collective.
            self.skipTest(
                f"world={world_size} needs {world_size} distinct GPUs "
                f"(NCCL rejects duplicate GPUs in one communicator; this "
                f"host has {n_devs})")

        def work(rank: int) -> None:
            try:
                import torch as th

                th.cuda.set_device(rank % n_devs)
                dev = th.device("cuda", rank % n_devs)
                dispatcher = _make_dispatcher(
                    world_size, rank, _N_EXPERTS, top_k, _HIDDEN, max_tokens,
                )
                got = []
                for ids_np in case_ids:
                    ids = th.from_numpy(ids_np[rank]).to(dev)
                    assert ids.dtype == th.int32 and ids.is_contiguous()
                    tensors = _ep_plan_only(dispatcher, ids)
                    got.append([t.detach().cpu().clone() for t in tensors])
                results[rank] = got
            except Exception as e:  # noqa: BLE001
                errors[rank] = e

        if world_size == 1:
            work(0)
        else:
            threads = [
                threading.Thread(target=work, args=(r,), daemon=True)
                for r in range(world_size)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(_NCCL_JOIN_TIMEOUT_S)
            for r, t in enumerate(threads):
                self.assertFalse(
                    t.is_alive(),
                    f"rank {r}: ep_plan_only hung > {_NCCL_JOIN_TIMEOUT_S}s "
                    "(NCCL rendezvous failed?)",
                )
        for r, err in enumerate(errors):
            self.assertIsNone(err, f"rank {r} failed: {err!r}")

        for ci, (t, _gen) in enumerate(cases):
            m = t * top_k
            oracles = oracle_route_plan(case_ids[ci], world_size, _N_EXPERTS)
            for r in range(world_size):
                tag = f"world={world_size} rank={r} case T={t},k={top_k}"
                plan = _unpack_plan(results[r][ci], world_size, m)
                self._assert_counts_exact(plan, oracles[r], tag)
                self._assert_wire_perm(plan, oracles[r], world_size, tag)

    def test_world1_k6_matches_oracle(self):
        cases = [(1, _distinct_ids), (7, _distinct_ids), (33, _distinct_ids),
                 (64, _distinct_ids), (32, _dup_ids)]
        self._run_world_cases(1, 6, cases, seed=0xE1)

    def test_world1_k2_matches_oracle(self):
        cases = [(16, _distinct_ids), (32, _dup_ids)]
        self._run_world_cases(1, 2, cases, seed=0xE2)

    def test_world1_degenerate_layout(self):
        """world=1 extras: recv_* == send_* (the gather is a local copy) and
        the single segment is exactly full (all M wire slots valid)."""
        import numpy as np
        import torch

        t, k = 24, 6
        rng = np.random.default_rng(0xE3)
        ids_np = _distinct_ids(rng, t, k, _N_EXPERTS)
        os.environ["TND_EP_BOOTSTRAP_PORT"] = str(_free_port())
        dispatcher = _make_dispatcher(1, 0, _N_EXPERTS, k, _HIDDEN, t)
        ids = torch.from_numpy(ids_np).to("cuda")
        plan = _unpack_plan(_ep_plan_only(dispatcher, ids), 1, t * k)
        for a, b in (("send_counts", "recv_counts"),
                     ("send_offsets", "recv_offsets")):
            self.assertTrue(
                torch.equal(plan[a].cpu(), plan[b].cpu()),
                f"world=1: {a} must equal {b}",
            )
        self.assertEqual(int(plan["send_counts"][0]), t * k)
        # Every wire slot of the single segment is valid.
        oracle = oracle_route_plan([ids_np], 1, _N_EXPERTS)[0]
        self._assert_wire_perm(plan, oracle, 1, "world=1 degenerate")

    def test_world2_k6_matches_oracle(self):
        cases = [(1, _distinct_ids), (16, _distinct_ids), (64, _distinct_ids),
                 (32, _dup_ids)]
        self._run_world_cases(2, 6, cases, seed=0xE4)

    def test_world2_k2_matches_oracle(self):
        cases = [(16, _distinct_ids)]
        self._run_world_cases(2, 2, cases, seed=0xE5)

    def test_world4_k6_matches_oracle(self):
        cases = [(16, _distinct_ids), (24, _dup_ids)]
        self._run_world_cases(4, 6, cases, seed=0xE6)

    def test_skewed_single_destination(self):
        """Every slot routes to ONE rank (empty histogram bins elsewhere) —
        for both the first and the last destination, world 2 and 4."""
        import numpy as np

        for world_size in (2, 4):
            e_loc = _N_EXPERTS // world_size
            for dest_rank in (0, world_size - 1):
                lo, hi = dest_rank * e_loc, (dest_rank + 1) * e_loc

                def gen(r, t, k, e, _lo=lo, _hi=hi):
                    ids = r.integers(_lo, _hi, size=(t, k))
                    return np.ascontiguousarray(ids.astype(np.int32))

                self._run_world_cases(world_size, 6, [(8, gen)],
                                      seed=0xE7 + dest_rank)

    # ------------------------------------------------------------------
    # Init-time argument validation (composition rule 3: no silent fallback).
    # ------------------------------------------------------------------
    def test_init_aborts_loudly(self):
        """E % N != 0 and a rank outside [0, N) must abort at construction —
        the ctor's TORCH_CHECKs fire BEFORE the NCCL rendezvous
        (ep_dispatcher.cpp:57-73), so these return immediately."""
        with self.assertRaises(Exception, msg="E=64 % world=3 != 0 must abort"):
            _make_dispatcher(3, 0, _N_EXPERTS, 6, _HIDDEN, 16)
        with self.assertRaises(Exception, msg="rank >= world must abort"):
            _make_dispatcher(1, 1, _N_EXPERTS, 6, _HIDDEN, 16)
        with self.assertRaises(Exception, msg="world=0 must abort"):
            _make_dispatcher(0, 0, _N_EXPERTS, 6, _HIDDEN, 16)
        with self.assertRaises(Exception, msg="top_k > n_experts must abort"):
            _make_dispatcher(1, 0, _N_EXPERTS, 65, _HIDDEN, 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)

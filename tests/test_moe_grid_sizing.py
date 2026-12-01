"""EPIC-20 — cap the masked slots grid from the transport's capacity bound.

WHAT THIS PINS
--------------
The DeepEP low-latency arm feeds ``fused_experts_slots`` a capacity-sized
packet: ``C = E_local * max_recv`` slots, of which at most
``num_ranks * num_max_dispatch_tokens_per_rank * top_k`` can ever hold a real
row. ``invoke_fused_moe_kernel`` sized its launch grid from
``sorted_token_ids.shape[0]`` — the full capacity plus align padding. At the
GLM-5.2 decode shape (``E_local=32``, ``max_recv=1024``, static ``BM=64``)
that is 544 M-blocks launched for 32 that do work: a 17.0x
launched-to-useful ratio at every decode batch size 32..256.

EPIC-20 adds ``max_valid_rows`` (a HOST int, promised by the transport) to
the two slots drivers, and ``max_num_post`` to the launcher. The M-grid is
capped at ``max_valid_rows + E_loc * (BM - 1)`` rows. The claims:

1. **No live tile is lost.** ``num_post = sum_e ceil(m_e/BM) * BM
   <= sum_e m_e + E_loc*(BM-1) <= the cap``, so every block the aligner can
   make live is still launched. Asserted on the computed (row, expert) sets
   and on a fixture built to sit EXACTLY on the bound (``masked_m=[1,1,1,5]``
   with ``max_valid_rows=8`` makes ``num_post == cap == 20``), so dropping
   the ``E_loc*(BM-1)`` slack term goes red here, not in production.
2. **Fewer blocks are launched.** Asserted on block COUNTS recorded at the
   (stubbed) kernel launch, not on outputs — the GLM-5.2 arithmetic
   (544 -> 160 M-blocks) is pinned as an executable test.
3. **Bit-identical output.** Capped and uncapped runs write the same values
   to the same live rows; padding rows are written by no kernel in either.
4. **The common path is signature-identical.** Without the kwarg, the
   launcher receives no ``max_num_post`` entry at all (the ``_drop_kw`` house
   pattern), the validator runs zero times, and EM is the pre-EPIC-20 value.
   Call counts and kwargs presence, not a source grep.
5. **No device value crosses to the host.** A tensor bound is a loud
   TypeError — coercing it would be one D2H sync per MoE layer per step.

HOW IT RUNS WITHOUT A GPU
-------------------------
Same rig as ``test_moe_align_sentinel.py``: real torch, stub ``triton`` in
``sys.modules`` (via ``_module_stub_hygiene`` so a stale snapshot can never
pop the real module — INV-a-snapshot-at-import-is-stale-by-teardown), the
module loaded from its file path. Unlike that file, the REAL
``invoke_fused_moe_kernel`` runs here — it owns the grid math under test —
and only the ``fused_moe_kernel`` jit object underneath it is replaced, with
a recorder that emulates the kernel's pid loop: early-exit on
``pid_m * BM >= num_post``, then one row at a time in float64. The recorder
refuses to multiply a live row whose input holds a NaN, so a cap that drops
a live GEMM1 tile surfaces as a loud error at GEMM2, not as a finite-looking
wrong answer (the EPIC-16 M5 lesson: assert at the consumption site).

What only a GPU can settle — that the real Triton kernel is bit-identical
under the capped grid — is the ``@skipUnless(cuda)`` case at the bottom.

    python -m unittest tests.test_moe_grid_sizing -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _module_stub_hygiene import refresh_pristine, stub_module  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PY_DIR = REPO / "python"
FMT_PATH = PY_DIR / "tnd" / "kernels" / "fused_moe_triton.py"
FP8_PATH = PY_DIR / "tnd" / "kernels" / "fp8_moe_quant.py"

try:
    import torch
    _HAVE_TORCH, _WHY = True, ""
except Exception as exc:  # noqa: BLE001
    torch = None
    _HAVE_TORCH, _WHY = False, f"torch unavailable: {exc}"


def _cdiv(a, b):
    return -(-a // b)


# ----------------------------------------------------------------------
# Stub import graph. Every @triton.jit body is dead code here — the jit
# object itself is replaced by the recorder — so the decorator only has to
# accept a function and make an accidental real launch loud.
# ----------------------------------------------------------------------
class UninitialisedRowRead(AssertionError):
    """A GEMM was asked to multiply a live row nobody wrote.

    On the slots path the caches are ``torch.empty`` on purpose (padding rows
    are never read). If the grid cap ever dropped a live GEMM1 tile, the
    corresponding cache2 row would still be uninitialised when GEMM2 reads
    it. The recorder raises here instead of letting the NaN produce a
    finite-looking (or quietly poisoned) output.
    """


class _JitStub:
    def __init__(self, fn):
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "jit_stub")

    def __getitem__(self, grid):
        def _launch(*a, **k):
            raise AssertionError(
                f"stubbed triton kernel {self.__name__} was launched for "
                "real; the test forgot to replace a launcher")
        return _launch


def _build_stubs():
    triton_stub = stub_module("triton")
    triton_stub.jit = _JitStub
    triton_stub.cdiv = _cdiv
    triton_stub.next_power_of_2 = (
        lambda n: 1 << (max(int(n) - 1, 0)).bit_length())
    triton_stub.__version__ = "0.0.0-stub"

    tl_stub = stub_module("triton.language")
    tl_stub.constexpr = object()
    tl_stub.float16 = "stub:tl.float16"
    tl_stub.bfloat16 = "stub:tl.bfloat16"
    triton_stub.language = tl_stub

    tnd_pkg = stub_module("tnd")
    tnd_pkg.__path__ = [str(PY_DIR / "tnd")]
    kernels_pkg = stub_module("tnd.kernels")
    kernels_pkg.__path__ = [str(PY_DIR / "tnd" / "kernels")]

    tk_stub = stub_module("tnd.kernels.triton_kernels")

    def silu_and_mul_into(out, gate_up_2d, intermediate):
        """CPU twin: silu(gate) * up, elementwise, NaN-propagating.

        Unlike the sentinel test's twin this must NOT refuse NaN: on the
        slots path cache1's padding rows are legitimately unwritten and the
        real kernel walks them too. Elementwise means no cross-row mixing,
        so a padding-row NaN cannot leak into a live row here — the recorder
        guards the live rows at the GEMM2 read instead.
        """
        assert gate_up_2d.dim() == 2
        assert gate_up_2d.shape[1] == 2 * intermediate
        g = gate_up_2d[:, :intermediate].to(torch.float64)
        u = gate_up_2d[:, intermediate:].to(torch.float64)
        out.copy_((g / (1.0 + torch.exp(-g)) * u).to(out.dtype))
        return out

    tk_stub.silu_and_mul_into = silu_and_mul_into
    return triton_stub, tl_stub, tnd_pkg, kernels_pkg, tk_stub


_STUBS = _build_stubs() if _HAVE_TORCH else None
_STUBBED_MODULES = ("triton", "triton.language", "tnd", "tnd.kernels",
                    "tnd.kernels.triton_kernels", "tnd.kernels.fp8_moe_quant")
# Captured ONCE, at import, and re-captured via refresh_pristine at the top
# of every sandbox entry — a snapshot taken at import is stale by teardown
# (see _module_stub_hygiene's docstring for the 24-failure incident).
_PRISTINE_MODULES = {k: sys.modules.get(k) for k in _STUBBED_MODULES}
_FMT = None


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _sandbox():
    """Swap in the stub import graph, and put ``sys.modules`` back after."""
    refresh_pristine(_PRISTINE_MODULES, _STUBBED_MODULES)
    triton_stub, tl_stub, tnd_pkg, kernels_pkg, tk_stub = _STUBS
    try:
        sys.modules["triton"] = triton_stub
        sys.modules["triton.language"] = tl_stub
        sys.modules["tnd"] = tnd_pkg
        sys.modules["tnd.kernels"] = kernels_pkg
        sys.modules["tnd.kernels.triton_kernels"] = tk_stub
        cur = sys.modules.get("tnd.kernels.fp8_moe_quant")
        if cur is None or getattr(cur, "_tnd_test_stub", False):
            _load_by_path("tnd.kernels.fp8_moe_quant", FP8_PATH)
        yield
    finally:
        for k in _STUBBED_MODULES:
            v = _PRISTINE_MODULES.get(k)
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _fmt():
    """The module under test, loaded once against the stub import graph."""
    global _FMT
    if _FMT is None:
        _FMT = _load_by_path("tnd_fused_moe_triton_grid_probe", FMT_PATH)
        sys.modules.pop("tnd_fused_moe_triton_grid_probe", None)
    return _FMT


# ----------------------------------------------------------------------
# The kernel recorder: emulates fused_moe_kernel's pid loop faithfully
# enough to account for blocks, and (optionally) computes the GEMM one row
# at a time in float64 so results never depend on host BLAS blocking.
# ----------------------------------------------------------------------
class _KernelRecorder:
    def __init__(self, compute=True):
        self.compute = compute
        self.launches = []   # one dict per launch

    def __getitem__(self, grid):
        def _launch(*args, **kw):
            (A, B, Cout, topkw, sorted_ids, expert_ids, num_post_t,
             _b_scale) = args[:8]
            N, _K, EM, num_valid = args[8], args[9], args[10], args[11]
            BM, BN = kw["BLOCK_SIZE_M"], kw["BLOCK_SIZE_N"]
            top_k, mul = kw["top_k"], kw["MUL_ROUTED_WEIGHT"]
            num_pid_m, num_pid_n = _cdiv(EM, BM), _cdiv(N, BN)
            if not isinstance(EM, int):
                raise TypeError(
                    f"EM reached the launch as {type(EM).__name__}; a "
                    "non-int EM means a device value leaked into the grid")
            # The launch/EM contract the cap analysis rests on: the kernel's
            # own num_pid_m (from its EM argument) must equal the launched
            # M extent, or the group swizzle decomposes pids differently
            # than the grid provides.
            if grid[0] != num_pid_m * num_pid_n:
                raise AssertionError(
                    f"grid {grid[0]} != cdiv(EM={EM},{BM}) * cdiv(N={N},{BN})"
                    f" = {num_pid_m * num_pid_n}")
            npost = int(num_post_t.reshape(-1)[0])
            rows, live_m = [], 0
            for pid_m in range(num_pid_m):
                if pid_m * BM >= npost:
                    continue    # the kernel's early return, emulated
                live_m += 1
                ids = sorted_ids[pid_m * BM: pid_m * BM + BM]
                e = int(expert_ids[pid_m])
                for r in ids[ids < num_valid].tolist():
                    rows.append(r)
                    if not self.compute or kw.get("WEIGHT_FP8"):
                        continue
                    a = A[r // top_k].to(torch.float64)
                    if not torch.isfinite(a).all():
                        raise UninitialisedRowRead(
                            f"live row {r} read a NaN input — a live tile "
                            "was never computed upstream")
                    acc = B[e].to(torch.float64) @ a
                    if mul:
                        acc = acc * float(topkw.reshape(-1)[r])
                    Cout[r] = acc.to(Cout.dtype)
            self.launches.append({
                "grid": grid[0], "EM": EM, "m_blocks": num_pid_m,
                "n_blocks": num_pid_n, "live_m_blocks": live_m,
                "rows": frozenset(rows), "npost": npost,
            })
        return _launch


class _InvokeSpy:
    """Wraps the REAL invoke_fused_moe_kernel; records the kwargs names."""

    def __init__(self, real):
        self.real = real
        self.kwarg_names = []   # one sorted list per call

    def __call__(self, *a, **k):
        self.kwarg_names.append(sorted(k.keys()))
        return self.real(*a, **k)


def _cpu_align_padded(slot_expert_ids, block_size, num_experts):
    """CPU twin of moe_align_block_size_padded (sentinel == num_experts)."""
    flat = slot_expert_ids.reshape(-1).to(torch.int64)
    C = flat.numel()
    bad = flat[(flat < 0) | (flat > num_experts)]
    if bad.numel():
        raise AssertionError(
            f"ids {sorted(set(bad.tolist()))} outside [0, {num_experts}] "
            "would index tokens_cnts out of bounds in the real stage1")
    max_padded = C + num_experts * (block_size - 1)
    sorted_ids = torch.full((max_padded,), C, dtype=torch.int32)
    expert_ids = torch.zeros((_cdiv(max_padded, block_size),),
                             dtype=torch.int32)
    cur = 0
    for e in range(num_experts):
        rows = (flat == e).nonzero(as_tuple=True)[0]
        n = rows.numel()
        if n == 0:
            continue
        padded = _cdiv(n, block_size) * block_size
        sorted_ids[cur:cur + n] = rows.to(torch.int32)
        expert_ids[cur // block_size:(cur + padded) // block_size] = e
        cur += padded
    return sorted_ids, expert_ids, torch.tensor([cur], dtype=torch.int32)


class _CountingValidator:
    def __init__(self, real):
        self.real = real
        self.calls = 0

    def __call__(self, name, value):
        self.calls += 1
        return self.real(name, value)


class _PoisonTorch:
    """Every ``torch.empty`` the module makes comes back full of NaN."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *a, **k):
        return torch.full(*a, fill_value=float("nan"), **k)


_TOY_CONFIG = {"BLOCK_SIZE_M": 4, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 4,
               "GROUP_SIZE_M": 1}


class _Rig:
    """Patch the module for one call: recorder kernel, CPU aligner, spies."""

    def __init__(self, fmt, compute=True, poison_empty=False,
                 toy_config=False):
        self.fmt = fmt
        self.rec = _KernelRecorder(compute=compute)
        self.poison_empty = poison_empty
        self.toy_config = toy_config
        self._saved = {}

    def __enter__(self):
        fmt = self.fmt
        names = ["fused_moe_kernel", "moe_align_block_size_padded",
                 "invoke_fused_moe_kernel", "_require_host_int", "torch"]
        if self.toy_config:
            names += ["get_default_config", "get_fp8_config"]
        for n in names:
            self._saved[n] = getattr(fmt, n)
        fmt.fused_moe_kernel = self.rec
        fmt.moe_align_block_size_padded = _cpu_align_padded
        self.spy = _InvokeSpy(self._saved["invoke_fused_moe_kernel"])
        fmt.invoke_fused_moe_kernel = self.spy
        self.validator = _CountingValidator(self._saved["_require_host_int"])
        fmt._require_host_int = self.validator
        if self.poison_empty:
            fmt.torch = _PoisonTorch()
        if self.toy_config:
            fmt.get_default_config = lambda *a, **k: dict(_TOY_CONFIG)
            fmt.get_fp8_config = lambda *a, **k: dict(_TOY_CONFIG)
        return self

    def __exit__(self, *exc):
        for n, v in self._saved.items():
            setattr(self.fmt, n, v)
        return False


# ----------------------------------------------------------------------
# Fixtures. Toy slots packet: E_loc=4 experts, max_recv=8 -> C=32 slots.
# masked_m=[1,1,1,5] with BM=4 puts num_post at 4+4+4+8 = 20 — EXACTLY the
# cap for max_valid_rows=8 (20 = 8 + 4*(4-1)), so an off-by-one in the slack
# term drops a live block and goes red.
# ----------------------------------------------------------------------
E_LOC, MAX_RECV = 4, 8
C = E_LOC * MAX_RECV
K, I = 8, 4


def _slot_ids(masked_m):
    pos = torch.arange(MAX_RECV, dtype=torch.int32).reshape(1, -1)
    eid = torch.arange(E_LOC, dtype=torch.int32).reshape(-1, 1)
    real = pos < torch.tensor(masked_m, dtype=torch.int32).reshape(-1, 1)
    pad = torch.full((), E_LOC, dtype=torch.int32)
    return torch.where(real, eid, pad).reshape(-1)


def _live_row_mask(masked_m):
    return (torch.arange(C) % MAX_RECV) < torch.tensor(
        masked_m).repeat_interleave(MAX_RECV)


def _packet(masked_m, seed=0):
    torch.manual_seed(seed)
    hs = torch.randn(C, K, dtype=torch.float16)
    w1 = (torch.randn(E_LOC, 2 * I, K, dtype=torch.float32) * 0.1).to(
        torch.float16)
    w2 = (torch.randn(E_LOC, K, I, dtype=torch.float32) * 0.1).to(
        torch.float16)
    wts = torch.rand(C, dtype=torch.float32)
    return hs, w1, w2, wts, _slot_ids(masked_m)


# GLM-5.2 @ EP=8 shape for the launcher-level arithmetic (recorded, not
# computed — the weight is a zero-stride expand so nothing near 3 GB is
# allocated).
GLM = dict(E_loc=32, max_recv=1024, K=6144, I=2048)
GLM["C"] = GLM["E_loc"] * GLM["max_recv"]                       # 32768
GLM_BM = 64                                                     # static M>E
GLM_EM_FULL = GLM["C"] + GLM["E_loc"] * (GLM_BM - 1)            # 34784
GLM_BOUND = 8 * 128 * 8                                         # 8192 rows
GLM_CAP = GLM_BOUND + GLM["E_loc"] * (GLM_BM - 1)               # 10208
GLM_CONFIG = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
              "GROUP_SIZE_M": 8}


def _glm_invoke_args(fmt):
    """Launcher inputs at the GLM-5.2 GEMM1 shape, zero-stride where the
    launcher only reads shape/stride."""
    A = torch.zeros(1, 1, dtype=torch.float16).expand(GLM["C"], GLM["K"])
    B = torch.zeros(1, 2 * GLM["I"], 1, dtype=torch.float16).expand(
        GLM["E_loc"], 2 * GLM["I"], GLM["K"])
    Cout = torch.zeros(1, 1, dtype=torch.float16).expand(
        GLM["C"], 2 * GLM["I"])
    wts = torch.zeros(GLM["C"], dtype=torch.float32)
    sorted_ids = torch.full((GLM_EM_FULL,), GLM["C"], dtype=torch.int32)
    expert_ids = torch.zeros((_cdiv(GLM_EM_FULL, GLM_BM),), dtype=torch.int32)
    num_post = torch.tensor([2048], dtype=torch.int32)  # 32 live blocks
    return dict(A=A, B=B, C=Cout, topk_weights=wts,
                sorted_token_ids=sorted_ids, expert_ids=expert_ids,
                num_tokens_post_padded=num_post, num_valid_tokens=GLM["C"],
                mul_routed_weight=False, top_k=1, config=GLM_CONFIG,
                compute_type="stub:tl.float16")


# ----------------------------------------------------------------------
# 1. Launcher-level grid arithmetic — the quantified claim, executable.
# ----------------------------------------------------------------------
@unittest.skipUnless(_HAVE_TORCH, _WHY)
class GridCapArithmeticTest(unittest.TestCase):

    def _invoke(self, rig, **extra):
        kw = _glm_invoke_args(self.fmt)
        kw.update(extra)
        rig.spy(**kw)

    def setUp(self):
        with _sandbox():
            self.fmt = _fmt()

    def test_glm52_uncapped_grid_is_capacity_sized(self):
        with _sandbox(), _Rig(self.fmt, compute=False) as rig:
            self._invoke(rig)
        (rec,) = rig.rec.launches
        self.assertEqual(rec["EM"], 34784)
        self.assertEqual(rec["m_blocks"], 544)
        self.assertEqual(rec["n_blocks"], 64)
        self.assertEqual(rec["grid"], 544 * 64)
        self.assertEqual(rec["live_m_blocks"], 32)  # 17.0x launched/useful

    def test_glm52_capped_grid_shrinks_3_4x_and_covers_every_live_block(self):
        with _sandbox(), _Rig(self.fmt, compute=False) as rig:
            self._invoke(rig, max_num_post=GLM_CAP)
        (rec,) = rig.rec.launches
        self.assertEqual(rec["EM"], 10208)
        self.assertEqual(rec["m_blocks"], 160)      # 544 -> 160
        self.assertEqual(rec["grid"], 160 * 64)
        self.assertEqual(rec["live_m_blocks"], 32)  # nothing lost

    def test_cap_larger_than_capacity_is_the_identity(self):
        with _sandbox(), _Rig(self.fmt, compute=False) as rig:
            self._invoke(rig, max_num_post=10 ** 9)
        (rec,) = rig.rec.launches
        self.assertEqual(rec["EM"], 34784)
        self.assertEqual(rec["m_blocks"], 544)

    def test_cap_zero_still_launches_one_m_block(self):
        # cuLaunchKernel rejects a zero-block grid; the floor is one M-block.
        with _sandbox(), _Rig(self.fmt, compute=False) as rig:
            kw = _glm_invoke_args(self.fmt)
            kw["num_tokens_post_padded"] = torch.tensor([0], dtype=torch.int32)
            kw["max_num_post"] = 0
            rig.spy(**kw)
        (rec,) = rig.rec.launches
        self.assertEqual(rec["EM"], GLM_BM)
        self.assertEqual(rec["m_blocks"], 1)
        self.assertEqual(rec["live_m_blocks"], 0)

    def test_check_env_flag_verifies_the_promise(self):
        # A bound below the aligner's real num_post is a silent wrong answer
        # in production; with TND_MOE_CHECK_GRID_CAP=1 it is a loud one.
        from unittest import mock
        with _sandbox(), _Rig(self.fmt, compute=False) as rig, \
                mock.patch.dict(os.environ, {"TND_MOE_CHECK_GRID_CAP": "1"}):
            with self.assertRaises(AssertionError):
                self._invoke(rig, max_num_post=1024)   # npost is 2048
            self._invoke(rig, max_num_post=2048)       # holds -> no raise
        self.assertEqual(len(rig.rec.launches), 1)


# ----------------------------------------------------------------------
# 2. Host-int validation — the D2H-sync guard.
# ----------------------------------------------------------------------
@unittest.skipUnless(_HAVE_TORCH, _WHY)
class ValidationTest(unittest.TestCase):

    def setUp(self):
        with _sandbox():
            self.fmt = _fmt()

    def _slots(self, max_valid_rows):
        hs, w1, w2, wts, ids = _packet([1, 1, 1, 5])
        with _sandbox(), _Rig(self.fmt, toy_config=True):
            self.fmt.fused_experts_slots(
                hs, w1, w2, wts, ids, max_valid_rows=max_valid_rows)

    def test_tensor_bound_is_a_type_error(self):
        with self.assertRaises(TypeError):
            self._slots(torch.tensor(8))

    def test_bool_bound_is_a_type_error(self):
        with self.assertRaises(TypeError):
            self._slots(True)

    def test_float_bound_is_a_type_error(self):
        with self.assertRaises(TypeError):
            self._slots(8.0)

    def test_negative_bound_is_a_value_error(self):
        with self.assertRaises(ValueError):
            self._slots(-1)

    def test_launcher_rejects_a_tensor_bound_too(self):
        with _sandbox(), _Rig(self.fmt, compute=False) as rig:
            kw = _glm_invoke_args(self.fmt)
            kw["max_num_post"] = torch.tensor(10208)
            with self.assertRaises(TypeError):
                rig.spy(**kw)


# ----------------------------------------------------------------------
# 3. Slots-path accounting and numerics: capped == uncapped, with fewer
#    blocks, on the exact boundary fixture.
# ----------------------------------------------------------------------
@unittest.skipUnless(_HAVE_TORCH, _WHY)
class SlotsPathTest(unittest.TestCase):

    MASKED = [1, 1, 1, 5]        # 8 real rows; num_post = 20 with BM=4
    BOUND = 8                    # cap = 8 + 4*(4-1) = 20 == num_post exactly

    def setUp(self):
        with _sandbox():
            self.fmt = _fmt()

    def _run(self, masked_m, max_valid_rows, poison=False, seed=0):
        hs, w1, w2, wts, ids = _packet(masked_m, seed=seed)
        kw = {} if max_valid_rows is None else {
            "max_valid_rows": max_valid_rows}
        with _sandbox(), _Rig(self.fmt, poison_empty=poison,
                              toy_config=True) as rig:
            out = self.fmt.fused_experts_slots(hs, w1, w2, wts, ids, **kw)
        return out, rig

    def test_capped_launches_fewer_blocks_and_loses_no_work(self):
        _, base = self._run(self.MASKED, None)
        _, capped = self._run(self.MASKED, self.BOUND)
        for rec_b, rec_c in zip(base.rec.launches, capped.rec.launches):
            # EM_full = 32 + 4*3 = 44 -> 11 M-blocks; cap = 20 -> 5.
            self.assertEqual(rec_b["m_blocks"], 11)
            self.assertEqual(rec_c["m_blocks"], 5)
            # The boundary: every launched block is live under the cap.
            self.assertEqual(rec_b["live_m_blocks"], 5)
            self.assertEqual(rec_c["live_m_blocks"], 5)
            # The same rows were multiplied, launch by launch.
            self.assertEqual(rec_b["rows"], rec_c["rows"])
            self.assertEqual(rec_b["npost"], 20)
        self.assertEqual(len(base.rec.launches), 2)     # GEMM1 + GEMM2
        self.assertEqual(len(capped.rec.launches), 2)

    def test_output_is_bit_identical_on_a_padded_packet(self):
        out_b, _ = self._run(self.MASKED, None, poison=True)
        out_c, _ = self._run(self.MASKED, self.BOUND, poison=True)
        live = _live_row_mask(self.MASKED)
        self.assertTrue(torch.equal(out_b[live], out_c[live]))
        self.assertTrue(torch.isfinite(out_b[live]).all())

    def test_output_is_bit_identical_on_a_full_packet(self):
        full = [MAX_RECV] * E_LOC        # no padding at all
        out_b, base = self._run(full, None)
        out_c, capped = self._run(full, C)
        self.assertTrue(torch.equal(out_b, out_c))
        for rec_b, rec_c in zip(base.rec.launches, capped.rec.launches):
            self.assertEqual(rec_b["m_blocks"], rec_c["m_blocks"])
            self.assertEqual(rec_b["rows"], rec_c["rows"])

    def test_no_kernel_writes_a_padding_row(self):
        _, rig = self._run(self.MASKED, self.BOUND, poison=True)
        live_rows = set(torch.arange(C)[_live_row_mask(self.MASKED)].tolist())
        for rec in rig.rec.launches:
            self.assertTrue(set(rec["rows"]) <= live_rows)
            self.assertEqual(set(rec["rows"]), live_rows)

    def test_common_path_is_signature_identical(self):
        _, rig = self._run(self.MASKED, None)
        for names in rig.spy.kwarg_names:
            self.assertNotIn("max_num_post", names)
        self.assertEqual(rig.validator.calls, 0)
        for rec in rig.rec.launches:
            self.assertEqual(rec["EM"], C + E_LOC * (_TOY_CONFIG[
                "BLOCK_SIZE_M"] - 1))    # 44, the pre-EPIC-20 value

    def test_capped_path_validates_at_driver_and_at_both_launches(self):
        # 3 = once in fused_experts_slots + once per invoke_fused_moe_kernel
        # (the launcher is its own public seam; it must refuse a tensor even
        # when called directly, so it re-validates its max_num_post).
        _, rig = self._run(self.MASKED, self.BOUND)
        self.assertEqual(rig.validator.calls, 3)
        for names in rig.spy.kwarg_names:
            self.assertIn("max_num_post", names)


# ----------------------------------------------------------------------
# 4. The fp8 twin: the bound is forwarded and caps the same way.
# ----------------------------------------------------------------------
@unittest.skipUnless(_HAVE_TORCH, _WHY)
class Fp8TwinTest(unittest.TestCase):

    K8, I8 = 128, 128            # 128-multiples for the block-scale grid

    def setUp(self):
        with _sandbox():
            self.fmt = _fmt()

    def _fp8_packet(self):
        torch.manual_seed(0)
        hs = torch.randn(C, self.K8, dtype=torch.float16)
        w1 = torch.randn(E_LOC, 2 * self.I8, self.K8).to(torch.float8_e4m3fn)
        w2 = torch.randn(E_LOC, self.K8, self.I8).to(torch.float8_e4m3fn)
        s1 = torch.rand(E_LOC, 2 * self.I8 // 128, self.K8 // 128)
        s2 = torch.rand(E_LOC, self.K8 // 128, self.I8 // 128)
        wts = torch.rand(C, dtype=torch.float32)
        return hs, w1, w2, wts, _slot_ids([1, 1, 1, 5]), s1, s2

    def test_bf16_driver_forwards_the_bound_to_the_fp8_twin(self):
        hs, w1, w2, wts, ids, s1, s2 = self._fp8_packet()
        seen = {}

        def fake_twin(*a, **k):
            seen.update(k)
            return torch.zeros(C, self.K8, dtype=torch.float16)

        with _sandbox():
            saved = self.fmt.fused_experts_slots_fp8
            self.fmt.fused_experts_slots_fp8 = fake_twin
            try:
                self.fmt.fused_experts_slots(
                    hs, w1, w2, wts, ids, scales=(s1, s2), max_valid_rows=8)
            finally:
                self.fmt.fused_experts_slots_fp8 = saved
        self.assertEqual(seen.get("max_valid_rows"), 8)

    def test_fp8_twin_caps_its_own_grid(self):
        hs, w1, w2, wts, ids, s1, s2 = self._fp8_packet()
        with _sandbox(), _Rig(self.fmt, compute=False,
                              toy_config=True) as rig:
            self.fmt.fused_experts_slots_fp8(
                hs, w1, w2, wts, ids, s1, s2, max_valid_rows=8)
        for rec in rig.rec.launches:
            self.assertEqual(rec["EM"], 20)          # 8 + 4*(4-1)
            self.assertEqual(rec["m_blocks"], 5)
        self.assertEqual(len(rig.rec.launches), 2)

    def test_fp8_twin_common_path_is_signature_identical(self):
        hs, w1, w2, wts, ids, s1, s2 = self._fp8_packet()
        with _sandbox(), _Rig(self.fmt, compute=False,
                              toy_config=True) as rig:
            self.fmt.fused_experts_slots_fp8(hs, w1, w2, wts, ids, s1, s2)
        for names in rig.spy.kwarg_names:
            self.assertNotIn("max_num_post", names)
        self.assertEqual(rig.validator.calls, 0)


# ----------------------------------------------------------------------
# 5. GPU-gated: the real Triton kernel under the capped grid.
# ----------------------------------------------------------------------
@unittest.skipUnless(
    _HAVE_TORCH and torch is not None and torch.cuda.is_available(),
    "requires a CUDA device")
class GpuRealKernelTest(unittest.TestCase):
    """Bitwise identity of capped vs uncapped on the real kernels.

    Everything above runs against a CPU model of the kernel; this is the
    reading that turns the construction argument into a measurement. The
    grid cap does not change which tiles run or their tile-internal
    accumulation order, so torch.equal (not allclose) is the assertion.
    """

    def test_capped_slots_path_is_bitwise_identical(self):
        from tnd.kernels.fused_moe_triton import fused_experts_slots
        e_loc, max_recv, k, inter = 8, 64, 128, 64
        cap_rows = 2 * 16 * 4      # a transport-style bound: 128 rows
        torch.manual_seed(0)
        c = e_loc * max_recv
        hs = torch.randn(c, k, dtype=torch.float16, device="cuda")
        w1 = torch.randn(e_loc, 2 * inter, k, dtype=torch.float16,
                         device="cuda") * 0.1
        w2 = torch.randn(e_loc, k, inter, dtype=torch.float16,
                         device="cuda") * 0.1
        wts = torch.rand(c, dtype=torch.float32, device="cuda")
        masked = [5, 0, 17, 1, 9, 3, 0, 2]      # sum 37 <= 128
        pos = torch.arange(max_recv, device="cuda").reshape(1, -1)
        eid = torch.arange(e_loc, device="cuda").reshape(-1, 1)
        real = pos < torch.tensor(masked, device="cuda").reshape(-1, 1)
        ids = torch.where(real, eid, torch.full_like(eid, e_loc))
        ids = ids.reshape(-1).to(torch.int32)
        live = real.reshape(-1)
        out_b = fused_experts_slots(hs, w1, w2, wts, ids)
        out_c = fused_experts_slots(hs, w1, w2, wts, ids,
                                    max_valid_rows=cap_rows)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_b[live], out_c[live]))


if __name__ == "__main__":
    unittest.main()

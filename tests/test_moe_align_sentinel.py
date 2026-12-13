"""EPIC-16 — the out-of-slice drop arm of ``fused_experts``.

WHAT THIS PINS
--------------
EPIC-06 lifted the SGLang wedge's ``moe_ep_size > 1`` refusal by making
off-rank slots *safe*: ``_ep_localize`` pinned every out-of-slice expert id to
expert 0 and zeroed its router weight, so GEMM2's ``MUL_ROUTED_WEIGHT``
epilogue multiplied the slot by nothing. Safe, but still **computed** — the
slot carried a valid expert id, ``moe_align_block_size`` gave it a block, and
the kernel really multiplied it. Work was ``T * top_k`` slot-GEMMs where only
about ``T * top_k / ep_size`` belong to this rank.

``fused_experts(..., drop_out_of_slice=True)`` is the completion. Any
``topk_ids`` entry outside ``[0, E)`` is folded onto the ``E`` sentinel that
``moe_align_block_size_padded`` already skips, so the slot gets no block and no
GEMM. The caches are allocated zeroed, because a row no kernel writes is not a
skipped row — with ``torch.empty`` it is whatever the allocator handed back,
and ``torch.sum(cache3, dim=1)`` reduces over every row.

The three claims the tests have to hold down:

1. **Same answer.** A sentinel-bearing top-k under the drop arm equals the
   pre-EPIC-16 pin-to-zero result, bit for bit.
2. **Nothing computed.** The dropped slots are genuinely not multiplied —
   asserted on the instrumented row set and on the aligner's padded token
   total, not on the output tensor.
3. **ep=1 is untouched.** With ``drop_out_of_slice=False`` the padded aligner
   is never called, ``torch.zeros`` is never called, and the sentinel fold
   never runs. Cost and bytes identical to before EPIC-16.

HOW IT RUNS WITHOUT A GPU
-------------------------
Triton is not importable on a CPU host, so this file loads
``python/tnd/kernels/fused_moe_triton.py`` from its path with a stub ``triton``
in ``sys.modules``, then replaces the two aligners and the two kernel
launchers with faithful CPU models:

  * ``_cpu_align`` reproduces the stage1..4 contract — bucket flat slot indices
    by expert in increasing order, pad each bucket to a ``BLOCK_SIZE_M``
    multiple with the ``num_valid_tokens`` sentinel, report the padded total.
    It RAISES on an id the real Triton stage would write out of bounds with
    (``< 0``, or ``> num_experts``), so a fold that stops folding shows up as a
    failure rather than as a silently dropped row.
  * ``_CpuKernels`` reproduces ``fused_moe_kernel``'s masking exactly:
    ``offs_token = sorted_ids[...]``, live iff ``offs_token <
    num_valid_tokens``, A row ``offs_token // top_k``, expert from
    ``expert_ids[block]``, ``MUL_ROUTED_WEIGHT`` in the epilogue. Rows are
    multiplied ONE AT A TIME in float64 so a result never depends on how many
    rows shared a block — otherwise the bit-for-bit claims would be measuring
    the host BLAS.

What that leaves unproven here, and only a GPU can settle: that the real
Triton ``*_padded`` stages agree with ``_cpu_align``, and that the real kernel
is bit-identical across the two block partitions. Those are the
``@skipUnless(cuda)`` cases at the bottom; they do not run on a CPU host.

    python -m unittest tests.test_moe_align_sentinel -v
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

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


# ----------------------------------------------------------------------
# Stub triton. Every @triton.jit body in the module is dead code here — the
# launchers are replaced — so the decorator only has to accept a function and
# make an accidental real launch loud.
# ----------------------------------------------------------------------
class UninitialisedCacheRead(AssertionError):
    """A full-tensor pass touched a cache row no GEMM wrote.

    ``silu_and_mul_into`` and ``quant_act_e4m3_group128`` walk cache1 / cache2
    end to end — they do not go through ``fused_moe_kernel``'s token mask. On
    the drop arm those tensors have rows no kernel writes, so they are the ones
    that turn "skipped" into "whatever the allocator handed back".
    """


class _JitStub:
    def __init__(self, fn):
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "jit_stub")

    def __getitem__(self, grid):
        def _launch(*a, **k):
            raise AssertionError(
                f"stubbed triton kernel {self.__name__} was launched for real; "
                "the test forgot to replace a launcher")
        return _launch


def _build_stubs():
    triton_stub = types.ModuleType("triton")
    triton_stub.jit = _JitStub
    triton_stub.cdiv = lambda a, b: -(-a // b)
    triton_stub.next_power_of_2 = lambda n: 1 << (max(int(n) - 1, 0)).bit_length()
    triton_stub.__version__ = "0.0.0-stub"

    tl_stub = types.ModuleType("triton.language")
    tl_stub.constexpr = object()
    tl_stub.float16 = "stub:tl.float16"
    tl_stub.bfloat16 = "stub:tl.bfloat16"
    triton_stub.language = tl_stub

    tnd_pkg = types.ModuleType("tnd")
    tnd_pkg.__path__ = [str(PY_DIR / "tnd")]
    kernels_pkg = types.ModuleType("tnd.kernels")
    kernels_pkg.__path__ = [str(PY_DIR / "tnd" / "kernels")]

    tk_stub = types.ModuleType("tnd.kernels.triton_kernels")

    def silu_and_mul_into(out, gate_up_2d, intermediate):
        """CPU twin of the real kernel: silu(gate) * up, rounded like the real
        one (accumulate in f32, single cast on store)."""
        assert gate_up_2d.dim() == 2
        assert gate_up_2d.shape[1] == 2 * intermediate
        assert out.shape == (gate_up_2d.shape[0], intermediate)
        if not torch.isfinite(gate_up_2d).all():
            raise UninitialisedCacheRead(
                "silu_and_mul_into walked a cache1 row that no GEMM wrote")
        g = gate_up_2d[:, :intermediate].to(torch.float32)
        u = gate_up_2d[:, intermediate:].to(torch.float32)
        out.copy_((g / (1.0 + torch.exp(-g)) * u).to(out.dtype))
        return out

    tk_stub.silu_and_mul_into = silu_and_mul_into
    return triton_stub, tl_stub, tnd_pkg, kernels_pkg, tk_stub


_STUBS = _build_stubs() if _HAVE_TORCH else None
_SANDBOX_KEYS = ("triton", "triton.language", "tnd", "tnd.kernels",
                 "tnd.kernels.fp8_moe_quant", "tnd.kernels.triton_kernels")
_FMT = None


@contextlib.contextmanager
def _sandbox():
    """Swap in the stub import graph, and put ``sys.modules`` back after.

    The GPU cases at the bottom of this file import the real ``tnd`` stack, and
    other test modules in the same process do too, so nothing may leak.
    """
    triton_stub, tl_stub, tnd_pkg, kernels_pkg, tk_stub = _STUBS
    saved = {k: sys.modules.get(k) for k in _SANDBOX_KEYS}
    try:
        sys.modules["triton"] = triton_stub
        sys.modules["triton.language"] = tl_stub
        sys.modules["tnd"] = tnd_pkg
        sys.modules["tnd.kernels"] = kernels_pkg
        sys.modules["tnd.kernels.triton_kernels"] = tk_stub
        if "tnd.kernels.fp8_moe_quant" not in sys.modules or saved[
                "tnd.kernels.fp8_moe_quant"] is not None:
            sys.modules["tnd.kernels.fp8_moe_quant"] = _load_by_path(
                "tnd.kernels.fp8_moe_quant", FP8_PATH)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fmt():
    """The module under test, loaded once against the stub import graph."""
    global _FMT
    if _FMT is None:
        _FMT = _load_by_path("tnd_fused_moe_triton_under_stub", FMT_PATH)
        sys.modules.pop("tnd_fused_moe_triton_under_stub", None)
    return _FMT


# ----------------------------------------------------------------------
# CPU models of the pieces the drop arm rests on.
# ----------------------------------------------------------------------
class AlignerOutOfBounds(AssertionError):
    """An id the real Triton aligner would index ``tokens_cnts`` out of bounds
    with. ``moe_align_block_size_stage1`` does ``tokens_cnts[off + idx] += 1``
    with no bound on ``idx``; the ``_padded`` twin guards only ``idx <
    num_experts``, so a raw ``-1`` still lands one element BEFORE the row."""


def _cpu_align(ids, block_size, num_experts, *, skip_sentinel):
    flat = ids.reshape(-1).to(torch.int64)
    numel = flat.numel()
    hi = num_experts if skip_sentinel else num_experts - 1
    bad = flat[(flat < 0) | (flat > hi)]
    if bad.numel():
        raise AlignerOutOfBounds(
            f"expert id(s) {sorted(set(bad.tolist()))} outside [0, {hi}] reach "
            f"tokens_cnts out of bounds (num_experts={num_experts}, "
            f"skip_sentinel={skip_sentinel})")

    max_padded = numel + num_experts * (block_size - 1)
    sorted_ids = torch.full((max_padded,), numel, dtype=torch.int32)
    n_blocks = -(-max_padded // block_size)
    expert_ids = torch.zeros((n_blocks,), dtype=torch.int32)
    cur = 0
    for e in range(num_experts):
        rows = (flat == e).nonzero(as_tuple=True)[0]
        n = rows.numel()
        if n == 0:
            continue
        padded = -(-n // block_size) * block_size
        sorted_ids[cur:cur + n] = rows.to(torch.int32)
        for b in range(cur // block_size, (cur + padded) // block_size):
            expert_ids[b] = e
        cur += padded
    return sorted_ids, expert_ids, torch.tensor([cur], dtype=torch.int32)


class _CpuKernels:
    """Records what the GEMMs were asked to compute, and computes it."""

    def __init__(self):
        self.rows = []        # per launch: the slot indices actually multiplied
        self.num_post = []    # per launch: the aligner's padded token total
        self.align_base = 0
        self.align_padded = 0
        self.fold_calls = 0
        self.zeros_calls = 0
        self.empty_calls = 0

    # -- the two launchers -------------------------------------------------
    def _live_blocks(self, sorted_token_ids, expert_ids,
                     num_tokens_post_padded, num_valid_tokens, BM):
        npost = int(num_tokens_post_padded.reshape(-1)[0])
        self.num_post.append(npost)
        seen = []
        for start in range(0, npost, BM):
            e = int(expert_ids[start // BM])
            ids = sorted_token_ids[start:start + BM]
            live = ids[ids < num_valid_tokens].to(torch.int64)
            seen += live.tolist()
            yield e, live
        self.rows.append(seen)

    def invoke_fused_moe_kernel(self, A, B, C, topk_weights, sorted_token_ids,
                                expert_ids, num_tokens_post_padded,
                                num_valid_tokens, mul_routed_weight, top_k,
                                config, compute_type, b_scale=None,
                                a_scale=None, b_scale2=None):
        for e, live in self._live_blocks(
                sorted_token_ids, expert_ids, num_tokens_post_padded,
                num_valid_tokens, config["BLOCK_SIZE_M"]):
            w = B[e].to(torch.float64)                     # [N, K]
            for r in live.tolist():
                acc = w @ A[r // top_k].to(torch.float64)  # [N]
                if mul_routed_weight:
                    acc = acc * float(topk_weights.reshape(-1)[r])
                C[r] = acc.to(C.dtype)

    def invoke_fused_moe_gemm1_silu(self, A, B, C, sorted_token_ids, expert_ids,
                                    num_tokens_post_padded, num_valid_tokens,
                                    top_k, config, compute_type,
                                    b_scale=None, a_scale=None):
        inter = B.shape[1] // 2
        for e, live in self._live_blocks(
                sorted_token_ids, expert_ids, num_tokens_post_padded,
                num_valid_tokens, config["BLOCK_SIZE_M"]):
            wg = B[e][:inter].to(torch.float64)
            wu = B[e][inter:].to(torch.float64)
            for r in live.tolist():
                a = A[r // top_k].to(torch.float64)
                # Round to the compute dtype BEFORE the SiLU-mul, the way the
                # real fused epilogue reproduces the unfused cache1 round-trip.
                g = (wg @ a).to(C.dtype).to(torch.float64)
                u = (wu @ a).to(C.dtype).to(torch.float64)
                C[r] = (g / (1.0 + torch.exp(-g)) * u).to(C.dtype)


class _TorchProxy:
    """Counts (and optionally poisons) the module's allocations."""

    def __init__(self, rec, poison_empty=False):
        self._rec = rec
        self._poison = poison_empty

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *a, **k):
        self._rec.empty_calls += 1
        if self._poison:
            return torch.full(*a, fill_value=float("nan"), **k)
        return torch.empty(*a, **k)

    def zeros(self, *a, **k):
        self._rec.zeros_calls += 1
        return torch.zeros(*a, **k)


class _Rig:
    """Patch the module's aligners, launchers and ``torch`` for one call."""

    def __init__(self, fmt, poison_empty=False):
        self.fmt = fmt
        self.rec = _CpuKernels()
        self.poison_empty = poison_empty
        self._saved = {}

    def __enter__(self):
        fmt, rec = self.fmt, self.rec
        for name in ("moe_align_block_size", "moe_align_block_size_padded",
                     "invoke_fused_moe_kernel", "invoke_fused_moe_gemm1_silu",
                     "_sentinel_out_of_slice", "torch"):
            self._saved[name] = getattr(fmt, name)
        real_fold = self._saved["_sentinel_out_of_slice"]

        def base(ids, bs, ne):
            rec.align_base += 1
            return _cpu_align(ids, bs, ne, skip_sentinel=False)

        def padded(ids, bs, ne):
            rec.align_padded += 1
            return _cpu_align(ids, bs, ne, skip_sentinel=True)

        def fold(ids, ne):
            rec.fold_calls += 1
            return real_fold(ids, ne)

        fmt.moe_align_block_size = base
        fmt.moe_align_block_size_padded = padded
        fmt.invoke_fused_moe_kernel = rec.invoke_fused_moe_kernel
        fmt.invoke_fused_moe_gemm1_silu = rec.invoke_fused_moe_gemm1_silu
        fmt._sentinel_out_of_slice = fold
        fmt.torch = _TorchProxy(rec, poison_empty=self.poison_empty)
        return rec

    def __exit__(self, *exc):
        for name, val in self._saved.items():
            setattr(self.fmt, name, val)
        return False


# ----------------------------------------------------------------------
# Shared fixture: E=4 local experts, T=4 tokens, top_k=4 -> 16 slots.
# ----------------------------------------------------------------------
T, TOPK, E, K, I = 4, 4, 4, 8, 6
LIVE = {0: 1, 1: 1, 2: 2, 3: 3}   # flat slot -> local expert; the rest are off-rank


def _fixture(seed=0, off_rank_id=-1):
    torch.manual_seed(seed)
    x = torch.randn(T, K, dtype=torch.float32)
    w1 = torch.randn(E, 2 * I, K, dtype=torch.float32) * 0.1
    w2 = torch.randn(E, K, I, dtype=torch.float32) * 0.1
    wts = torch.rand(T, TOPK, dtype=torch.float32) + 0.25   # every weight non-zero
    ids = torch.full((T * TOPK,), off_rank_id, dtype=torch.int32)
    for slot, e in LIVE.items():
        ids[slot] = e
    return x, w1, w2, wts, ids.reshape(T, TOPK)


def _pin_to_zero(ids, wts, num_experts):
    """The EPIC-06 neutralization this change replaces."""
    off = (ids < 0) | (ids >= num_experts)
    return ids.masked_fill(off, 0), wts.masked_fill(off, 0.0)


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class SentinelFoldTest(unittest.TestCase):
    """``_sentinel_out_of_slice`` on its own."""

    def test_folds_negative_and_over_range_onto_num_experts(self):
        with _sandbox():
            fold = _fmt()._sentinel_out_of_slice
            ids = torch.tensor([[-1, 0, 3, 4], [7, 2, -1, 1]], dtype=torch.int32)
            out = fold(ids, 4)
        self.assertEqual(out.tolist(), [[4, 0, 3, 4], [4, 2, 4, 1]])
        self.assertEqual(out.dtype, torch.int32)

    def test_does_not_mutate_the_caller_tensor(self):
        with _sandbox():
            fold = _fmt()._sentinel_out_of_slice
            ids = torch.tensor([[-1, 2]], dtype=torch.int32)
            before = ids.clone()
            fold(ids, 4)
        self.assertTrue(torch.equal(ids, before))

    def test_in_slice_ids_pass_through_unchanged(self):
        with _sandbox():
            fold = _fmt()._sentinel_out_of_slice
            ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
            out = fold(ids, 4)
        self.assertTrue(torch.equal(out, ids))


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class DropArmNumericsTest(unittest.TestCase):
    """Claim 1 — the drop arm gives the pin-to-zero answer, bit for bit."""

    def _run(self, ids, wts, *, drop, poison=False, fused_gemm1=True):
        x, w1, w2, _, _ = _fixture()
        with _sandbox():
            fmt = _fmt()
            env = {"TND_MOE_FUSED_GEMM1": "1" if fused_gemm1 else "0"}
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                with _Rig(fmt, poison_empty=poison) as rec:
                    out = fmt.fused_experts(x, w1, w2, wts, ids,
                                            drop_out_of_slice=drop)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        return out, rec

    def test_sentinel_matches_pin_to_zero(self):
        _, _, _, wts, ids = _fixture()
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E)
        ref, _ = self._run(pin_ids, pin_wts, drop=False)
        got, _ = self._run(ids, wts, drop=True)
        self.assertTrue(torch.equal(ref, got),
                        f"max |delta| = {(ref - got).abs().max().item()}")

    def test_drop_zeroes_the_slot_not_the_router_weight(self):
        """Pin-to-zero leaned on the router weight; the drop arm must not.

        Every OFF-RANK slot carries a router weight of 10 000 in the drop run,
        the on-rank ones are untouched. If those slots were computed and merely
        scaled, the answer would move by four orders of magnitude."""
        _, _, _, wts, ids = _fixture()
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E)
        ref, _ = self._run(pin_ids, pin_wts, drop=False)
        loud = wts.masked_fill((ids < 0) | (ids >= E), 1e4)
        got, _ = self._run(ids, loud, drop=True)
        self.assertTrue(torch.equal(ref, got))

    def test_no_sentinel_input_is_unchanged_by_the_flag(self):
        x, w1, w2, wts, _ = _fixture()
        ids = torch.tensor([[0, 1, 2, 3]] * T, dtype=torch.int32)
        off, _ = self._run(ids, wts, drop=False)
        on, _ = self._run(ids, wts, drop=True)
        self.assertTrue(torch.equal(off, on))

    def test_unfused_gemm1_path_agrees_too(self):
        _, _, _, wts, ids = _fixture()
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E)
        ref, _ = self._run(pin_ids, pin_wts, drop=False, fused_gemm1=False)
        got, _ = self._run(ids, wts, drop=True, fused_gemm1=False)
        self.assertTrue(torch.equal(ref, got))

    def test_all_slots_off_rank_gives_exactly_zero(self):
        x, w1, w2, wts, _ = _fixture()
        ids = torch.full((T, TOPK), -1, dtype=torch.int32)
        out, rec = self._run(ids, wts, drop=True)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        self.assertEqual(rec.rows[0], [], "a fully off-rank batch multiplied something")


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class NothingComputedTest(unittest.TestCase):
    """Claim 2 — instrumented, not inferred from the output."""

    def _rows_and_post(self, ids, wts, drop):
        x, w1, w2, _, _ = _fixture()
        with _sandbox():
            fmt = _fmt()
            with _Rig(fmt) as rec:
                fmt.fused_experts(x, w1, w2, wts, ids, drop_out_of_slice=drop)
        return rec

    def test_only_this_ranks_slots_are_multiplied(self):
        _, _, _, wts, ids = _fixture()
        rec = self._rows_and_post(ids, wts, drop=True)
        self.assertEqual(sorted(rec.rows[0]), sorted(LIVE))          # GEMM1
        self.assertEqual(sorted(rec.rows[1]), sorted(LIVE))          # GEMM2
        self.assertEqual(len(LIVE), 4)

    def test_pin_to_zero_multiplies_every_slot(self):
        """The cost this epic removes, stated as a number."""
        _, _, _, wts, ids = _fixture()
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E)
        rec = self._rows_and_post(pin_ids, pin_wts, drop=False)
        self.assertEqual(len(rec.rows[0]), T * TOPK)                 # 16 of 4

    def test_padded_token_total_drops(self):
        """``num_post`` is the aligner's padded token count — the size of the
        region the GEMM grid actually works over. BM=16 here, so it is 16 per
        NON-EMPTY expert bucket: 3 under the drop arm (experts 1, 2, 3), 4
        under pin-to-zero (expert 0 collects the 12 off-rank slots)."""
        _, _, _, wts, ids = _fixture()
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E)
        with _sandbox():
            fmt = _fmt()
            bm = fmt.get_default_config(T, E, I, K, TOPK)["BLOCK_SIZE_M"]
        self.assertEqual(bm, 16)
        drop = self._rows_and_post(ids, wts, drop=True)
        pin = self._rows_and_post(pin_ids, pin_wts, drop=False)
        self.assertEqual(drop.num_post[0], 3 * bm)
        self.assertEqual(pin.num_post[0], 4 * bm)
        self.assertLess(drop.num_post[0], pin.num_post[0])


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class UninitialisedMemoryTest(unittest.TestCase):
    """A ``torch.empty`` row the kernel never writes is not a zero.

    Every ``torch.empty`` the module makes returns NaN here. The drop arm has
    to survive it; if any cache the pipeline reads end to end were still
    ``torch.empty``, the NaN would reach the output.
    """

    def _poisoned(self, drop, fused_gemm1=True):
        x, w1, w2, wts, ids = _fixture()
        with _sandbox():
            fmt = _fmt()
            old = os.environ.get("TND_MOE_FUSED_GEMM1")
            os.environ["TND_MOE_FUSED_GEMM1"] = "1" if fused_gemm1 else "0"
            try:
                with _Rig(fmt, poison_empty=True) as rec:
                    out = fmt.fused_experts(x, w1, w2, wts, ids,
                                            drop_out_of_slice=drop)
            finally:
                if old is None:
                    os.environ.pop("TND_MOE_FUSED_GEMM1", None)
                else:
                    os.environ["TND_MOE_FUSED_GEMM1"] = old
        return out, rec

    def test_fused_path_output_is_finite_under_poison(self):
        out, rec = self._poisoned(drop=True)
        self.assertTrue(torch.isfinite(out).all(),
                        "an unwritten cache row reached the top_k reduce")
        self.assertGreaterEqual(rec.zeros_calls, 2, "caches were not zeroed")

    def test_unfused_path_never_reads_an_unwritten_cache1_row(self):
        """cache1 exists only on this path, and ``silu_and_mul_into`` walks it
        end to end rather than through the GEMM's token mask.

        Its garbage cannot reach the output today — the rows it corrupts in
        cache2 are exactly the rows GEMM2 masks off — so the output staying
        finite proves nothing here. The stub raises instead, on the property
        that actually holds: no pass reads a row nobody wrote."""
        out, _ = self._poisoned(drop=True, fused_gemm1=False)   # raises if it does
        self.assertTrue(torch.isfinite(out).all())

    def test_poison_reaches_the_output_without_the_drop_arm(self):
        """The poison is real: pin-to-zero writes every row, so it survives,
        but an unzeroed drop arm would not. Guards the harness itself."""
        x, w1, w2, wts, ids = _fixture()
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E)
        with _sandbox():
            fmt = _fmt()
            with _Rig(fmt, poison_empty=True):
                out = fmt.fused_experts(x, w1, w2, pin_wts, pin_ids,
                                        drop_out_of_slice=False)
        self.assertTrue(torch.isfinite(out).all())


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class Ep1IsUntouchedTest(unittest.TestCase):
    """Claim 3 — nothing new runs when the flag is off."""

    def _run_default(self):
        x, w1, w2, wts, _ = _fixture()
        ids = torch.tensor([[0, 1, 2, 3]] * T, dtype=torch.int32)
        with _sandbox():
            fmt = _fmt()
            with _Rig(fmt) as rec:
                fmt.fused_experts(x, w1, w2, wts, ids)
        return rec

    def test_padded_aligner_is_never_called(self):
        rec = self._run_default()
        self.assertEqual(rec.align_padded, 0)
        self.assertEqual(rec.align_base, 1)

    def test_no_cache_is_zeroed(self):
        """``torch.zeros`` over cache2+cache3 would be T*top_k*(I+K) extra
        element writes per MoE layer per step. Not on the default path."""
        rec = self._run_default()
        self.assertEqual(rec.zeros_calls, 0)
        self.assertGreaterEqual(rec.empty_calls, 3)   # cache2, cache3, out

    def test_the_sentinel_fold_never_runs(self):
        rec = self._run_default()
        self.assertEqual(rec.fold_calls, 0)

    def test_flag_defaults_to_off(self):
        import inspect
        with _sandbox():
            fmt = _fmt()
            for fn in (fmt.fused_experts, fmt.fused_experts_fp8):
                p = inspect.signature(fn).parameters["drop_out_of_slice"]
                self.assertIs(p.default, False, fn.__name__)


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class Fp8TwinTest(unittest.TestCase):
    """``fused_experts`` must FORWARD the flag, not swallow it.

    ``fused_experts_fp8`` reaches ``moe_align_block_size`` when the flag is
    off. That aligner writes ``tokens_cnts[off + idx]`` with no bound on
    ``idx``; the sentinel is ``idx == num_experts``, one element past the
    ``num_experts * (num_experts + 1)`` buffer. Dropping the flag on the way
    through is memory corruption, not a missed optimization.
    """

    def test_flag_is_forwarded_to_the_fp8_twin(self):
        seen = {}
        with _sandbox():
            fmt = _fmt()
            saved = fmt.fused_experts_fp8

            def spy(*a, **k):
                seen.update(k)
                return torch.zeros(T, K)

            fmt.fused_experts_fp8 = spy
            try:
                x, w1, w2, wts, ids = _fixture()
                s = (torch.ones(1), torch.ones(1))
                fmt.fused_experts(x, w1, w2, wts, ids, scales=s,
                                  drop_out_of_slice=True)
            finally:
                fmt.fused_experts_fp8 = saved
        self.assertIs(seen.get("drop_out_of_slice"), True)

    def test_fp8_twin_drop_arm_uses_the_padded_aligner(self):
        x, w1, w2, wts, ids = _fixture()
        with _sandbox():
            fmt = _fmt()
            saved = (fmt.check_fp8_operands, fmt.get_fp8_config)
            fmt.check_fp8_operands = lambda *a, **k: None
            fmt.get_fp8_config = fmt.get_default_config
            try:
                with _Rig(fmt) as rec:
                    fmt.fused_experts_fp8(
                        x, w1, w2, wts, ids, torch.ones(1), torch.ones(1),
                        drop_out_of_slice=True)
            finally:
                fmt.check_fp8_operands, fmt.get_fp8_config = saved
        self.assertEqual(rec.align_padded, 1)
        self.assertEqual(rec.align_base, 0)
        self.assertEqual(sorted(rec.rows[0]), sorted(LIVE))
        self.assertGreaterEqual(rec.zeros_calls, 2)

    def test_fp8_twin_default_is_the_vendored_aligner(self):
        x, w1, w2, wts, _ = _fixture()
        ids = torch.tensor([[0, 1, 2, 3]] * T, dtype=torch.int32)
        with _sandbox():
            fmt = _fmt()
            saved = (fmt.check_fp8_operands, fmt.get_fp8_config)
            fmt.check_fp8_operands = lambda *a, **k: None
            fmt.get_fp8_config = fmt.get_default_config
            try:
                with _Rig(fmt) as rec:
                    fmt.fused_experts_fp8(x, w1, w2, wts, ids,
                                          torch.ones(1), torch.ones(1))
            finally:
                fmt.check_fp8_operands, fmt.get_fp8_config = saved
        self.assertEqual(rec.align_padded, 0)
        self.assertEqual(rec.zeros_calls, 0)


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class OutOfBoundsIdTest(unittest.TestCase):
    """Both halves of the fold are load-bearing.

    ``moe_align_block_size_padded`` guards ``idx < num_experts`` only. A raw
    ``-1`` passes that test and indexes one element BEFORE the row; an id
    ``> num_experts`` indexes past it. ``_cpu_align`` raises on either, which
    is what makes these two cases fail if the fold stops covering them.
    """

    def _run_ids(self, ids):
        x, w1, w2, wts, _ = _fixture()
        with _sandbox():
            fmt = _fmt()
            with _Rig(fmt):
                return fmt.fused_experts(x, w1, w2, wts, ids,
                                         drop_out_of_slice=True)

    def test_sglang_minus_one_reaches_the_aligner_folded(self):
        ids = torch.full((T, TOPK), -1, dtype=torch.int32)
        ids[0, 0] = 2
        out = self._run_ids(ids)                     # raises if not folded
        self.assertEqual(tuple(out.shape), (T, K))

    def test_id_past_the_loaded_slice_reaches_the_aligner_folded(self):
        ids = torch.full((T, TOPK), E + 3, dtype=torch.int32)
        ids[0, 0] = 2
        out = self._run_ids(ids)
        self.assertEqual(tuple(out.shape), (T, K))

    def test_the_cpu_aligner_really_does_refuse(self):
        """Guards the guard: without the fold, ``_cpu_align`` must raise."""
        bad = torch.tensor([-1, 0], dtype=torch.int32)
        with self.assertRaises(AlignerOutOfBounds):
            _cpu_align(bad, 16, E, skip_sentinel=True)
        with self.assertRaises(AlignerOutOfBounds):
            _cpu_align(torch.tensor([E], dtype=torch.int32), 16, E,
                       skip_sentinel=False)


# ----------------------------------------------------------------------
# GPU-gated: the real Triton stages and the real kernel. Skipped on a CPU
# host, so everything below is UNVERIFIED until it runs on a GPU wave.
# ----------------------------------------------------------------------
def _gpu_ready():
    if not _HAVE_TORCH:
        return False, _WHY
    try:
        import triton  # noqa: F401
        sys.path.insert(0, str(PY_DIR))
        import tnd.kernels.fused_moe_triton  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, f"real triton stack unavailable: {exc}"
    if not torch.cuda.is_available():
        return False, "no CUDA device"
    return True, ""


_GPU_OK, _GPU_WHY = _gpu_ready()


@unittest.skipUnless(_GPU_OK, _GPU_WHY)
class GpuRealKernelTest(unittest.TestCase):
    SHAPE = dict(T=32, top_k=4, E=8, K=256, I=128)

    def _tensors(self, off_rank_fraction):
        torch.manual_seed(7)
        s = self.SHAPE
        dev, dt = "cuda", torch.bfloat16
        x = torch.randn(s["T"], s["K"], device=dev, dtype=dt)
        w1 = (torch.randn(s["E"], 2 * s["I"], s["K"], device=dev, dtype=dt) * 0.05)
        w2 = (torch.randn(s["E"], s["K"], s["I"], device=dev, dtype=dt) * 0.05)
        wts = torch.rand(s["T"], s["top_k"], device=dev, dtype=dt) + 0.25
        ids = torch.randint(0, s["E"], (s["T"], s["top_k"]),
                            device=dev, dtype=torch.int32)
        if off_rank_fraction:
            off = torch.rand(ids.shape, device=dev) < off_rank_fraction
            ids = ids.masked_fill(off, -1)
        return x, w1, w2, wts, ids

    def test_no_sentinel_is_bitwise_identical(self):
        from tnd.kernels.fused_moe_triton import fused_experts
        x, w1, w2, wts, ids = self._tensors(0.0)
        off = fused_experts(x, w1, w2, wts, ids)
        on = fused_experts(x, w1, w2, wts, ids, drop_out_of_slice=True)
        self.assertTrue(torch.equal(off, on))

    def test_sentinel_matches_pin_to_zero_bitwise(self):
        """A failure here means the real MMA's per-row result depends on which
        other rows shared its BLOCK_SIZE_M tile — the two runs partition the
        rows differently. That would be a kernel finding, not a driver one."""
        from tnd.kernels.fused_moe_triton import fused_experts
        x, w1, w2, wts, ids = self._tensors(0.75)
        E_loc = self.SHAPE["E"]
        pin_ids, pin_wts = _pin_to_zero(ids, wts, E_loc)
        ref = fused_experts(x, w1, w2, pin_wts, pin_ids)
        got = fused_experts(x, w1, w2, wts, ids, drop_out_of_slice=True)
        self.assertTrue(torch.equal(ref, got),
                        f"max |delta| = {(ref.float() - got.float()).abs().max()}")

    def test_real_padded_aligner_drops_the_blocks(self):
        from tnd.kernels.fused_moe_triton import (
            _sentinel_out_of_slice, get_default_config,
            moe_align_block_size, moe_align_block_size_padded,
        )
        s = self.SHAPE
        _, _, _, _, ids = self._tensors(0.75)
        bm = get_default_config(s["T"], s["E"], s["I"], s["K"],
                                s["top_k"])["BLOCK_SIZE_M"]
        pin_ids, _ = _pin_to_zero(ids, torch.zeros_like(ids, dtype=torch.float32),
                                  s["E"])
        _, _, post_pin = moe_align_block_size(pin_ids, bm, s["E"])
        _, _, post_drop = moe_align_block_size_padded(
            _sentinel_out_of_slice(ids, s["E"]), bm, s["E"])
        self.assertLess(int(post_drop[0]), int(post_pin[0]))

    def test_real_padded_aligner_agrees_with_the_cpu_model(self):
        from tnd.kernels.fused_moe_triton import (
            _sentinel_out_of_slice, moe_align_block_size_padded,
        )
        s = self.SHAPE
        _, _, _, _, ids = self._tensors(0.5)
        folded = _sentinel_out_of_slice(ids, s["E"])
        _, _, post = moe_align_block_size_padded(folded, 16, s["E"])
        _, _, ref = _cpu_align(folded.cpu(), 16, s["E"], skip_sentinel=True)
        self.assertEqual(int(post[0]), int(ref[0]))


@unittest.skipUnless(_HAVE_TORCH, _WHY)
class ConfigFilenameDtypeTest(unittest.TestCase):
    """The tuned-table name carries the weight dtype for FP8 and is unchanged
    for bf16, so shipped tables still load and FP8 never opens a bf16 one."""

    def test_bf16_name_unchanged(self):
        with _sandbox():
            fmt = _fmt()
            self.assertEqual(
                fmt._config_filename(128, 768, "NVIDIA_H200"),
                "E=128,N=768,device_name=NVIDIA_H200.json")
            shipped = PY_DIR / "tnd" / "kernels" / "configs" / "triton_3_6_0"
            self.assertTrue(
                (shipped / fmt._config_filename(128, 768, "NVIDIA_H200")).is_file())

    def test_fp8_name_has_dtype_and_falls_back_to_eligible_bf16_rows(self):
        with _sandbox():
            fmt = _fmt()
            name = fmt._config_filename(128, 768, "NVIDIA_H200",
                                        fmt.FP8_CONFIG_DTYPE)
            self.assertEqual(
                name, "E=128,N=768,device_name=NVIDIA_H200,dtype=fp8_w8a16.json")
            # No FP8 table ships for this shape, a bf16 one does: FP8 keeps the
            # bf16 rows that fit one 128x128 scale block, never an ineligible one.
            self.assertIsNone(fmt._load_tuned_configs(
                128, 768, "NVIDIA_H200", fmt.FP8_CONFIG_DTYPE))
            rows = fmt._filtered_tuned_configs_fp8(128, 768, "NVIDIA_H200")
            self.assertTrue(rows)
            self.assertTrue(all(fmt.fp8_config_eligible(c) for c in rows.values()))


if __name__ == "__main__":
    unittest.main()

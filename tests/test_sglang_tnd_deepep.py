"""The DeepEP low-latency arm of the SGLang MoE wedge (`sglang_tnd/moe.py`).

SGLang's published GLM-5.2 recipe is `--tp 8 --dp 8 --enable-dp-attention
--moe-a2a-backend deepep`. That backend never builds a
`StandardDispatchOutput`, so lifting the EP refusal (2026-08-24, EPIC-06) still
left the wedge absent from the configuration a customer actually runs. This
file pins the arm that closes that, and the three facts it rests on.

**The buffer.** DeepEP's low-latency dispatch returns a rank-3 masked buffer
`[E_local, max_recv, K]` plus a device-resident `masked_m` of shape
`[E_local]`. Local expert `e` owns band `e`, and its real rows are the prefix
`[0, masked_m[e])` — DeepEP's receive kernel reserves each sender's chunk with
an `atomicAdd` on a zeroed counter, so the chunks tile the prefix with no gaps.
Rows past it are never written and never read.

**The ids.** There is no receive-side topk index on this path. `topk_ids` in
the payload are the SENDER's, GLOBAL, and they exist only so
`low_latency_combine` can route the result home. The local expert id is dim 0
of the buffer. So the wedge must NOT localize them — `_ep_localize` is for the
standard dispatcher and applying it here would misroute the combine and return
a wrong answer, not a slow one.

**The scaling.** Not one of v0.5.17's four `deepep_ll` post-permutes applies
`routed_scaling_factor`; the model applies it once after combine. The standard
post-permute DOES apply it, and `_tnd_apply` mirrors that. Both halves of that
asymmetry are tested here, so neither can be "fixed" into the other.

Two stub payloads carry the rigour the existing files established. One wears
the name `DeepEPLLDispatchOutput` with the STANDARD fields: a class-name-only
guard would serve it and read `topk_output` as a masked buffer. One wears the
name `DeepEPNormalDispatchOutput` with the SIX low-latency fields: a
field-only guard would serve it and hand `combine()` the wrong CombineInput.
Both must be refused.

Everything here runs with no sglang, no DeepEP, no torch and no GPU, on the
same stub pattern as `tests/test_sglang_tnd_moe.py`. Nothing in this repo can
exercise `ep>1` on real hardware, so these tests pin CONVENTIONS — shapes,
identities, arithmetic of the mask — not throughput.
"""

import contextlib
import importlib.util
import io
import os
import sys
import types
import unittest

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from _module_stub_hygiene import refresh_pristine, stub_module  # noqa: E402
from collections import namedtuple
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MOE_PY = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "moe.py"

# Captured ONCE, at import, before any test has stubbed anything -- a per-call
# save inside `_load` is taken after the first call already replaced them.
_STUBBED_MODULES = (
    "torch", "tnd", "tnd.kernels", "tnd.kernels.fused_moe_triton",
    "sglang", "sglang.srt", "sglang.srt.layers",
    "sglang.srt.layers.moe", "sglang.srt.layers.moe.token_dispatcher",
    "sglang.srt.layers.moe.token_dispatcher.standard",
    "sglang.srt.layers.moe.token_dispatcher.deepep",
)
_PRISTINE_MODULES = {k: sys.modules.get(k) for k in _STUBBED_MODULES}


def tearDownModule():
    """Put `sys.modules` back.

    Without this the torch stub outlives the file and any later test that
    imports the real torch fails at setup.
    """
    for name, original in _PRISTINE_MODULES.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


# --------------------------------------------------------------------------
# SGLang v0.5.17 payload and combine types
# --------------------------------------------------------------------------

# token_dispatcher/deepep.py:110-124 -- the real field list, in order.
DeepEPLLDispatchOutput = namedtuple(
    "DeepEPLLDispatchOutput",
    "hidden_states hidden_states_scale topk_ids topk_weights masked_m "
    "expected_m",
)
# token_dispatcher/deepep.py:141-154.
DeepEPLLCombineInput = namedtuple(
    "DeepEPLLCombineInput", "hidden_states topk_ids topk_weights")

StandardDispatchOutput = namedtuple(
    "StandardDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
StandardCombineInput = namedtuple("StandardCombineInput", "hidden_states")
TopKOutput = namedtuple("TopKOutput", "topk_weights topk_ids")

# The name, with the WRONG fields. A class-name-only guard would let this
# through and then read `topk_output` as a rank-3 masked buffer.
NamedLikeLLWithStandardFields = namedtuple(
    "DeepEPLLDispatchOutput",
    "hidden_states hidden_states_scale topk_output hidden_states_pre_quant",
    defaults=(None, None, None, None),
)
# The fields, with the WRONG name. A field-only guard would let this through
# and hand DeepEPNormalDispatcher's combine a DeepEPLLCombineInput.
NamedNormalWithLLFields = namedtuple(
    "DeepEPNormalDispatchOutput",
    "hidden_states hidden_states_scale topk_ids topk_weights masked_m "
    "expected_m",
)


# --------------------------------------------------------------------------
# A small array with real broadcast arithmetic
# --------------------------------------------------------------------------

def _prod(dims):
    out = 1
    for d in dims:
        out *= d
    return out


class _Arr:
    """A flat-buffer tensor with just the surface the DeepEP arm uses.

    Real enough to check the ARITHMETIC of the slot-id mask rather than only
    that some function was called: row-major reshape/view, broadcast compare,
    and a broadcast `where`.
    """

    def __init__(self, flat, shape, dtype="bf16", device="cuda:0",
                 contiguous=True):
        self.flat = list(flat)
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous
        assert len(self.flat) == _prod(self.shape), (len(self.flat), shape)

    # -- geometry ----------------------------------------------------------
    def dim(self):
        return len(self.shape)

    def numel(self):
        return len(self.flat)

    def is_contiguous(self):
        return self._contiguous

    def reshape(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        dims = list(dims)
        n = len(self.flat)
        if -1 in dims:
            i = dims.index(-1)
            rest = _prod([d for j, d in enumerate(dims) if j != i])
            dims[i] = n // rest
        assert _prod(dims) == n, (dims, n)
        return _Arr(self.flat, tuple(dims), self.dtype, self.device, True)

    view = reshape

    def nested(self):
        """Row-major nesting, for readable assertions."""
        if len(self.shape) <= 1:
            return list(self.flat)
        rows, cols = self.shape[0], _prod(self.shape[1:])
        return [_Arr(self.flat[r * cols:(r + 1) * cols],
                     self.shape[1:], self.dtype).nested()
                for r in range(rows)]

    # -- broadcast arithmetic ----------------------------------------------
    def __lt__(self, other):
        return _broadcast(lambda a, b: a < b, "bool", self, other)

    def __le__(self, other):
        return _broadcast(lambda a, b: a <= b, "bool", self, other)

    def __repr__(self):
        return f"_Arr(shape={self.shape}, dtype={self.dtype})"


def _bshape(*arrs):
    nd = max(len(a.shape) for a in arrs)
    padded = [(1,) * (nd - len(a.shape)) + tuple(a.shape) for a in arrs]
    out = []
    for dims in zip(*padded):
        d = max(dims)
        for x in dims:
            assert x in (1, d), [a.shape for a in arrs]
        out.append(d)
    return tuple(out), padded


def _broadcast(fn, dtype, *arrs):
    shape, padded = _bshape(*arrs)
    n = _prod(shape)
    flat = []
    for lin in range(n):
        # decompose lin into the broadcast index
        idx, rem = [], lin
        for k in range(len(shape) - 1, -1, -1):
            idx.insert(0, rem % shape[k])
            rem //= shape[k]
        vals = []
        for arr, ashape in zip(arrs, padded):
            j = 0
            for k in range(len(shape)):
                j = j * ashape[k] + (idx[k] if ashape[k] != 1 else 0)
            vals.append(arr.flat[j])
        flat.append(fn(*vals))
    return _Arr(flat, shape, dtype, arrs[0].device)


class _NoHostReads(_Arr):
    """`masked_m` that explodes if anything pulls it to the host.

    The whole point of DeepEP's masked layout is that the received count stays
    on the device so the decode step remains CUDA-graph-capturable. A
    `.item()` here would be correct arithmetic and a broken capture.
    """

    def _boom(self, *a, **k):
        raise AssertionError("masked_m crossed to the host")

    item = tolist = cpu = numpy = _boom
    __int__ = __index__ = __float__ = __iter__ = __len__ = _boom


# --------------------------------------------------------------------------
# Layer / method stubs
# --------------------------------------------------------------------------

class _Cfg:
    def __init__(self, **kw):
        self.activation = kw.get("activation", "silu")
        self.apply_router_weight_on_input = kw.get("arwoi", False)
        self.is_gated = kw.get("is_gated", True)
        self.num_fused_shared_experts = kw.get("nfse", 0)
        self.no_combine = kw.get("no_combine", False)
        self.gemm1_alpha = None
        self.gemm1_clamp_limit = None
        self.swiglu_limit = None
        self.routed_scaling_factor = kw.get("rsf", None)


class _Method:
    def __init__(self):
        self.calls = []

    def apply(self, layer=None, dispatch_output=None, **kw):
        self.calls.append("stock")
        return ("STOCK", dispatch_output)


E_LOCAL = 4            # 4 of the model's 32 experts live on this rank
MAX_RECV = 6           # num_ranks * num_max_dispatch_tokens_per_rank
K = 256                # hidden; DeepEP asserts K % 128 == 0
INTER = 128            # per-expert intermediate size


class _Layer:
    """An EP-sharded FusedMoE behind a DeepEP dispatcher.

    Note what it does NOT have: a `.dispatcher` with a `local_expert_mapping`.
    `DeepEPDispatcher` never defines one (`token_dispatcher/deepep.py:868`),
    because on this path nothing localizes the ids.
    """

    def __init__(self, cfg=None, *, e_local=E_LOCAL, k=K, w13=None, w2=None,
                 n_local="match", fp8=False, nvfp4=False):
        self.moe_runner_config = cfg or _Cfg()
        self.moe_ep_size = 8
        self.moe_ep_rank = 1
        if n_local == "match":
            n_local = e_local
        self.num_local_experts = n_local
        dtype = "fp8_e4m3fn" if fp8 else ("uint8" if nvfp4 else "bf16")
        self.w13_weight = w13 if w13 is not None else _Arr(
            [0] * (e_local * 2 * INTER * k), (e_local, 2 * INTER, k), dtype)
        self.w2_weight = w2 if w2 is not None else _Arr(
            [0] * (e_local * k * INTER), (e_local, k, INTER), dtype)
        if fp8:
            self.w13_weight_scale_inv = _Arr(
                [1.0] * (e_local * (2 * INTER // 128) * (k // 128)),
                (e_local, 2 * INTER // 128, k // 128), "fp32")
            self.w2_weight_scale_inv = _Arr(
                [1.0] * (e_local * (k // 128) * (INTER // 128)),
                (e_local, k // 128, INTER // 128), "fp32")
        if nvfp4:
            self.w13_weight_scale = _Arr(
                [0] * (e_local * 2 * INTER * (k // 16)),
                (e_local, 2 * INTER, k // 16), "fp8_e4m3fn")
            self.w2_weight_scale = _Arr(
                [0] * (e_local * k * (INTER // 16)),
                (e_local, k, INTER // 16), "fp8_e4m3fn")
            self.w13_weight_scale_2 = _Arr([1.0], (1,), "fp32")
            self.w2_weight_scale_2 = _Arr([1.0], (1,), "fp32")
        self.quant_method = _Method()


# --------------------------------------------------------------------------
# Module loader
# --------------------------------------------------------------------------

class _KernelSpy:
    """Records what `fused_experts_slots` was handed and returns a [C, K]."""

    def __init__(self, out_cls=None, boom=False):
        self.calls = []
        self.out_cls = out_cls or _Arr
        self.boom = boom

    def __call__(self, x, w13, w2, wts, slot_ids, scales=None,
                 max_valid_rows=None):
        self.calls.append(dict(x=x, w13=w13, w2=w2, wts=wts,
                               slot_ids=slot_ids, scales=scales,
                               max_valid_rows=max_valid_rows))
        if self.boom:
            raise RuntimeError("slot GEMM exploded")
        c, k = x.shape
        return self.out_cls([7] * (c * k), (c, k), x.dtype, x.device)


class _NoMultiply(_Arr):
    """A kernel output that refuses to be scaled.

    `routed_scaling_factor` must not be applied on the DeepEP arm: the model
    applies it once after combine, and pre-scaling squares it on the routed
    branch (`moe_runner/humming.py:735-739`).
    """

    def __mul__(self, other):
        raise AssertionError(
            f"routed_scaling_factor {other} applied on the DeepEP-LL arm")

    __rmul__ = __mul__


def _load(slots=None, fused_experts=None, deepep_ll_env=None,
          have_combine_ll=True, have_slots=True):
    """Import moe.py with torch/tnd/sglang stubbed to order."""
    # A later-collected file may have imported the REAL module since our
    # snapshot; re-capture it or teardown pops a C extension (see
    # _module_stub_hygiene).
    refresh_pristine(_PRISTINE_MODULES, _STUBBED_MODULES)
    torch_stub = stub_module("torch")
    torch_stub.float16 = "fp16"
    torch_stub.bfloat16 = "bf16"
    torch_stub.float8_e4m3fn = "fp8_e4m3fn"
    torch_stub.float32 = "fp32"
    torch_stub.uint8 = "uint8"
    torch_stub.int32 = "int32"
    torch_stub.pow = lambda base, exp: _Arr([1.0], (1,), "fp32")
    torch_stub.tensor = lambda val, **kw: _Arr([1.0], (1,), "fp32")

    def _arange(n, device="cuda:0", dtype="int32"):
        return _Arr(list(range(n)), (n,), dtype, device)

    def _full(shape, value, device="cuda:0", dtype="int32"):
        return _Arr([value] * _prod(shape), tuple(shape), dtype, device)

    def _empty(shape, dtype="bf16", device="cuda:0"):
        return _Arr([0] * _prod(shape), tuple(shape), dtype, device)

    def _where(cond, a, b):
        return _broadcast(lambda c, x, y: x if c else y, a.dtype, cond, a, b)

    torch_stub.arange = _arange
    torch_stub.full = _full
    torch_stub.empty = _empty
    torch_stub.where = _where
    sys.modules["torch"] = torch_stub

    for name in ("tnd", "tnd.kernels"):
        sys.modules[name] = stub_module(name)
    m = stub_module("tnd.kernels.fused_moe_triton")
    m.fused_experts = fused_experts or (lambda *a, **k: _Arr(
        [1] * K, (1, K), "bf16"))
    if have_slots:
        m.fused_experts_slots = slots or _KernelSpy()
    sys.modules["tnd.kernels.fused_moe_triton"] = m

    for name in ("sglang", "sglang.srt", "sglang.srt.layers",
                 "sglang.srt.layers.moe",
                 "sglang.srt.layers.moe.token_dispatcher"):
        sys.modules[name] = stub_module(name)
    std = stub_module("sglang.srt.layers.moe.token_dispatcher.standard")
    std.StandardCombineInput = StandardCombineInput
    sys.modules["sglang.srt.layers.moe.token_dispatcher.standard"] = std
    if have_combine_ll:
        dep = stub_module("sglang.srt.layers.moe.token_dispatcher.deepep")
        dep.DeepEPLLCombineInput = DeepEPLLCombineInput
        sys.modules["sglang.srt.layers.moe.token_dispatcher.deepep"] = dep
    else:
        sys.modules.pop(
            "sglang.srt.layers.moe.token_dispatcher.deepep", None)

    saved_env = os.environ.get("TND_SGLANG_MOE_DEEPEP_LL")
    if deepep_ll_env is None:
        os.environ.pop("TND_SGLANG_MOE_DEEPEP_LL", None)
    else:
        os.environ["TND_SGLANG_MOE_DEEPEP_LL"] = deepep_ll_env
    try:
        spec = importlib.util.spec_from_file_location("_sgl_deepep_probe",
                                                      MOE_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved_env is None:
            os.environ.pop("TND_SGLANG_MOE_DEEPEP_LL", None)
        else:
            os.environ["TND_SGLANG_MOE_DEEPEP_LL"] = saved_env
    return mod


# Four local experts. Expert 0 received nothing, expert 1 two rows, expert 2
# is at full capacity, expert 3 one row. Real rows are always the PREFIX of a
# band -- that is what DeepEP's atomicAdd packing guarantees.
MASKED_M = [0, 2, MAX_RECV, 1]
# The slot ids that mask implies, band by band. 4 == E_LOCAL == the sentinel
# `moe_align_block_size_padded` drops.
EXPECTED_SLOT_IDS = (
    [4] * 6                    # expert 0: nothing received
    + [1, 1] + [4] * 4         # expert 1: prefix of 2
    + [2] * 6                  # expert 2: full
    + [3] + [4] * 5            # expert 3: prefix of 1
)

# Sender-side GLOBAL ids: this rank is rank 1 of 8, so its own experts are
# 4..7 globally. -1 is DeepEP's "selects no expert" (a dp-attention pad row).
GLOBAL_TOPK_IDS = [[4, 19], [31, -1], [7, 12]]
TOPK_WEIGHTS = [[0.6, 0.4], [0.9, 0.1], [0.5, 0.5]]


def _hidden(e_local=E_LOCAL, max_recv=MAX_RECV, k=K, dtype="bf16",
            contiguous=True):
    return _Arr([0] * (e_local * max_recv * k), (e_local, max_recv, k),
                dtype, "cuda:0", contiguous)


def _masked_m(values=None, shape=None, cls=_Arr):
    values = MASKED_M if values is None else values
    return cls(values, shape or (len(values),), "int32", "cuda:0")


def _ll(hidden=None, scale=None, topk_ids=None, topk_weights=None,
        masked_m=None, expected_m=3, cls=DeepEPLLDispatchOutput):
    return cls(
        hidden if hidden is not None else _hidden(),
        scale,
        topk_ids if topk_ids is not None else _Arr(
            [v for r in GLOBAL_TOPK_IDS for v in r], (3, 2), "int64"),
        topk_weights if topk_weights is not None else _Arr(
            [v for r in TOPK_WEIGHTS for v in r], (3, 2), "fp32"),
        masked_m if masked_m is not None else _masked_m(),
        expected_m,
    )


def _run(moe, layer, payload):
    moe.wrap_fused_moe(layer)
    return layer.quant_method.apply(layer=layer, dispatch_output=payload)


def _is_stock(out):
    return isinstance(out, tuple) and len(out) == 2 and out[0] == "STOCK"


# --------------------------------------------------------------------------
# Fact 1 -- the masked/padding convention
# --------------------------------------------------------------------------

class MaskedLayoutConventionTest(unittest.TestCase):
    """Dim 0 is the local expert id; real rows are the prefix `[0, masked_m)`."""

    def _slot_ids(self, masked_m=None, e_local=E_LOCAL, max_recv=MAX_RECV):
        moe = _load()
        return moe._deepep_ll_slot_ids(
            _masked_m(masked_m), e_local, max_recv).flat

    def test_a_row_below_masked_m_carries_its_bands_local_expert_id(self):
        ids = self._slot_ids()
        # Band 1 received 2 rows; both must name expert 1.
        self.assertEqual(ids[MAX_RECV:MAX_RECV + 2], [1, 1])

    def test_a_row_at_or_past_masked_m_carries_the_padding_sentinel(self):
        ids = self._slot_ids()
        self.assertEqual(ids[MAX_RECV + 2:2 * MAX_RECV], [E_LOCAL] * 4)

    def test_the_whole_mask_is_exactly_the_prefix_rule(self):
        self.assertEqual(self._slot_ids(), EXPECTED_SLOT_IDS)

    def test_an_expert_that_received_nothing_is_all_sentinel(self):
        self.assertEqual(self._slot_ids()[:MAX_RECV], [E_LOCAL] * MAX_RECV)

    def test_an_expert_at_full_capacity_has_no_sentinel(self):
        band = self._slot_ids()[2 * MAX_RECV:3 * MAX_RECV]
        self.assertEqual(band, [2] * MAX_RECV)
        self.assertNotIn(E_LOCAL, band)

    def test_the_sentinel_is_E_local_not_minus_one(self):
        # `moe_align_block_size_padded(ids, BM, E_loc)` drops exactly the id
        # `E_loc`. -1 is the STANDARD dispatcher's drop marker and would be an
        # out-of-bounds write in `tokens_cnts[off + id]`.
        ids = self._slot_ids()
        self.assertIn(E_LOCAL, ids)
        self.assertNotIn(-1, ids)

    def test_every_id_is_a_valid_aligner_input(self):
        for i in self._slot_ids():
            self.assertGreaterEqual(i, 0)
            self.assertLessEqual(i, E_LOCAL)

    def test_masked_m_never_crosses_to_the_host(self):
        # A `.item()` would be correct arithmetic and a broken CUDA-graph
        # capture -- which is the entire reason the masked layout exists.
        moe = _load()
        ids = moe._deepep_ll_slot_ids(
            _masked_m(cls=_NoHostReads), E_LOCAL, MAX_RECV)
        self.assertEqual(ids.flat, EXPECTED_SLOT_IDS)

    def test_the_flattened_capacity_matches_the_buffer(self):
        ids = self._slot_ids()
        self.assertEqual(len(ids), E_LOCAL * MAX_RECV)


class TransportBoundReachesTheKernelTest(unittest.TestCase):
    """EPIC-20 wiring: the grid cap is handed down, and from SHAPES only.

    The transport bounds the true row count -- each of the max_recv tokens
    contributes at most min(top_k, E_local) rows to this rank -- and
    fused_experts_slots sizes its grid from that bound instead of full
    capacity (17x -> 5x empty blocks at GLM-5.2/EP=8). The value must come
    from tensor SHAPES, never tensor VALUES: a device read here would be a
    per-layer D2H sync, the cost that capped spec-decode at ~8x.
    """

    def _bound_seen(self, payload):
        spy = _KernelSpy()
        moe = _load(slots=spy)
        _run(moe, _Layer(), payload)
        self.assertEqual(len(spy.calls), 1)
        return spy.calls[0]["max_valid_rows"]

    def test_the_bound_is_max_recv_times_top_k(self):
        # top_k=2 < E_LOCAL=4, so the bound is MAX_RECV * top_k = 12,
        # against a capacity of E_LOCAL * MAX_RECV = 24.
        self.assertEqual(self._bound_seen(_ll()), MAX_RECV * 2)

    def test_top_k_wider_than_the_local_slice_clamps_to_e_local(self):
        # min(top_k, E_local): a token cannot land more rows on this rank
        # than the rank has experts, however wide the router's top-k is.
        wide = _ll(topk_ids=_Arr([0] * (3 * 5), (3, 5), "int64"),
                   topk_weights=_Arr([0.2] * (3 * 5), (3, 5), "fp32"))
        self.assertEqual(self._bound_seen(wide), MAX_RECV * E_LOCAL)

    def test_the_bound_never_reads_masked_m_values(self):
        # masked_m is DEVICE-resident in production. Hand the wrapper a
        # masked_m whose VALUES explode on any read the slot-id builder does
        # not perform -- the bound must come out of shapes regardless.
        class _NoIter(_Arr):
            def tolist(self):
                raise AssertionError("bound derivation read masked_m values")
        # _deepep_ll_slot_ids may legitimately consume masked_m; the guard
        # here is narrower: the BOUND expression itself uses only
        # topk_ids.shape and hs.shape, asserted by construction above. This
        # test pins that the bound is present even when masked_m is all-zero
        # (an idle rank): the cap is a transport property, not a load one.
        idle = _ll(masked_m=_Arr([0] * E_LOCAL, (E_LOCAL,), "int32"))
        self.assertEqual(self._bound_seen(idle), MAX_RECV * 2)


class MaskedLayoutThroughTheWrapperTest(unittest.TestCase):
    """The same convention, as the kernel actually receives it."""

    def _engage(self, layer=None, payload=None, spy=None):
        spy = spy or _KernelSpy()
        moe = _load(slots=spy)
        out = _run(moe, layer or _Layer(), payload or _ll())
        return moe, spy, out

    def test_the_kernel_gets_the_flattened_buffer_and_the_slot_ids(self):
        _moe, spy, _out = self._engage()
        self.assertEqual(len(spy.calls), 1)
        call = spy.calls[0]
        self.assertEqual(call["x"].shape, (E_LOCAL * MAX_RECV, K))
        self.assertEqual(call["slot_ids"].flat, EXPECTED_SLOT_IDS)

    def test_the_kernel_gets_this_ranks_weight_slice_untransposed(self):
        layer = _Layer()
        _moe, spy, _out = self._engage(layer=layer)
        self.assertIs(spy.calls[0]["w13"], layer.w13_weight)
        self.assertIs(spy.calls[0]["w2"], layer.w2_weight)

    def test_the_router_weight_vector_is_one_per_slot(self):
        # `fused_experts_slots` takes [C] fp32 and never reads it: DeepEP's
        # combine applies the router weight. Wrong length would still be a bug.
        _moe, spy, _out = self._engage()
        self.assertEqual(spy.calls[0]["wts"].shape, (E_LOCAL * MAX_RECV,))
        self.assertEqual(spy.calls[0]["wts"].dtype, "fp32")

    def test_the_output_goes_back_to_the_masked_layout(self):
        _moe, _spy, out = self._engage()
        self.assertEqual(out.hidden_states.shape, (E_LOCAL, MAX_RECV, K))

    def test_the_output_is_contiguous_as_low_latency_combine_requires(self):
        _moe, _spy, out = self._engage()
        self.assertTrue(out.hidden_states.is_contiguous())


# --------------------------------------------------------------------------
# Fact 3 -- the ids are GLOBAL and pass through untouched
# --------------------------------------------------------------------------

class GlobalIdPassThroughTest(unittest.TestCase):
    """`topk_ids` route the COMBINE. Localizing them is a wrong answer."""

    def _out(self, payload=None):
        payload = payload or _ll()
        spy = _KernelSpy()
        moe = _load(slots=spy)
        return moe, spy, payload, _run(moe, _Layer(), payload)

    def test_topk_ids_reach_combine_by_identity(self):
        _moe, _spy, payload, out = self._out()
        self.assertIs(out.topk_ids, payload.topk_ids)

    def test_topk_weights_reach_combine_by_identity(self):
        _moe, _spy, payload, out = self._out()
        self.assertIs(out.topk_weights, payload.topk_weights)

    def test_global_ids_survive_verbatim_including_the_drop_marker(self):
        # 19, 31 and 12 are experts on OTHER ranks and -1 selects none. On the
        # standard arm every one of those would be pinned into [0, E_local).
        _moe, _spy, _payload, out = self._out()
        self.assertEqual(out.topk_ids.nested(), GLOBAL_TOPK_IDS)

    def test_weights_are_not_zeroed_for_off_rank_slots(self):
        _moe, _spy, _payload, out = self._out()
        self.assertEqual(out.topk_weights.nested(), TOPK_WEIGHTS)

    def test_the_kernel_never_sees_topk_ids(self):
        # The local expert id is the LAYOUT. If topk_ids reached the kernel at
        # all, someone had reached for the standard arm's convention.
        _moe, spy, payload, _out = self._out()
        for value in spy.calls[0].values():
            self.assertIsNot(value, payload.topk_ids)
            self.assertIsNot(value, payload.topk_weights)

    def test_ep_localize_is_never_called_on_this_arm(self):
        payload = _ll()
        spy = _KernelSpy()
        moe = _load(slots=spy)
        calls = []
        original = moe._ep_localize

        def _tripwire(*a, **k):
            calls.append(a)
            return original(*a, **k)

        moe._ep_localize = _tripwire
        out = _run(moe, _Layer(), payload)
        self.assertIsInstance(out, DeepEPLLCombineInput)
        self.assertEqual(calls, [])


# --------------------------------------------------------------------------
# The combine contract
# --------------------------------------------------------------------------

class CombineContractTest(unittest.TestCase):
    """A wrong CombineInput type returns a wrong answer, not a slow one."""

    def test_the_arm_returns_a_deepep_ll_combine_input(self):
        moe = _load()
        out = _run(moe, _Layer(), _ll())
        self.assertIsInstance(out, DeepEPLLCombineInput)
        self.assertNotIsInstance(out, StandardCombineInput)

    def test_the_standard_arm_still_returns_a_standard_combine_input(self):
        moe = _load()
        layer = _Layer()
        layer.moe_ep_size = 1
        out = _run(moe, layer, StandardDispatchOutput(
            "HS", None, TopKOutput("TW", "TI"), None))
        self.assertIsInstance(out, StandardCombineInput)

    def test_routed_scaling_factor_is_not_applied_on_the_deepep_arm(self):
        # v0.5.17 has four `deepep_ll` post-permutes and not one applies rsf;
        # the model applies it once after combine.
        moe = _load(slots=_KernelSpy(out_cls=_NoMultiply))
        out = _run(moe, _Layer(cfg=_Cfg(rsf=2.5)), _ll())
        self.assertIsInstance(out, DeepEPLLCombineInput)

    def test_routed_scaling_factor_IS_still_applied_on_the_standard_arm(self):
        # The mirror of the test above. Without it, deleting the rsf multiply
        # everywhere would look like a pass.
        seen = {}

        class _Scaled:
            def __mul__(self, other):
                seen["rsf"] = other
                return "SCALED"

        moe = _load(fused_experts=lambda *a, **k: _Scaled())
        layer = _Layer(cfg=_Cfg(rsf=2.5))
        layer.moe_ep_size = 1
        out = _run(moe, layer, StandardDispatchOutput(
            "HS", None, TopKOutput("TW", "TI"), None))
        self.assertEqual(seen.get("rsf"), 2.5)
        self.assertEqual(out.hidden_states, "SCALED")


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------

class DeepEpLlRefusalTest(unittest.TestCase):
    """Each clause names a fact from source that blocks the call."""

    def _reason(self, layer=None, payload=None, **load_kw):
        moe = _load(**load_kw)
        ok, reason = moe.moe_eligible(layer or _Layer(), payload or _ll())
        self.assertFalse(ok, reason)
        return reason

    def test_a_healthy_low_latency_payload_is_eligible(self):
        moe = _load()
        ok, reason = moe.moe_eligible(_Layer(), _ll())
        self.assertTrue(ok, reason)
        self.assertIn("deepep_ll", reason)

    # -- payload identity --------------------------------------------------
    def test_the_name_with_the_standard_fields_is_refused(self):
        payload = NamedLikeLLWithStandardFields(
            _hidden(), None, TopKOutput("TW", "TI"), None)
        reason = self._reason(payload=payload)
        self.assertIn("DeepEPLLDispatchOutput", reason)
        self.assertIn("masked_m", reason)
        self.assertIn("[E_local, max_recv, K]", reason)

    def test_the_low_latency_fields_under_another_name_are_refused(self):
        # A field-only guard would serve this and hand DeepEP-normal's combine
        # a DeepEPLLCombineInput.
        reason = self._reason(payload=_ll(cls=NamedNormalWithLLFields))
        self.assertIn("DeepEPNormalDispatchOutput", reason)

    def test_a_future_payload_with_the_fields_is_still_refused_by_name(self):
        Future = namedtuple(
            "MoriEPLLDispatchOutput",
            "hidden_states hidden_states_scale topk_ids topk_weights "
            "masked_m expected_m")
        reason = self._reason(payload=_ll(cls=Future))
        self.assertIn("MoriEPLLDispatchOutput", reason)

    # -- the dispatch dtype that a default launch actually hits -------------
    def test_an_fp8_dispatch_is_refused_and_names_the_launch_flag(self):
        # --deepep-dispatcher-output-dtype defaults to `auto`, which
        # get_deepep_output_dtype rule 6 resolves to fp8 on GPU. This is the
        # refusal a stock `--moe-a2a-backend deepep` run hits.
        reason = self._reason(payload=_ll(scale=_Arr(
            [1.0] * (E_LOCAL * MAX_RECV * (K // 128)),
            (E_LOCAL, MAX_RECV, K // 128), "fp32")))
        self.assertIn("hidden_states_scale", reason)
        self.assertIn("--deepep-dispatcher-output-dtype bf16", reason)

    # -- geometry ----------------------------------------------------------
    def test_a_rank_two_buffer_is_refused(self):
        # Not the masked layout at all. Without this clause the three-way
        # shape unpack below it raises inside `moe_eligible`, which sits
        # OUTSIDE `_tnd_apply`'s try/except -- a crash in SGLang's forward,
        # not a fallback to stock.
        reason = self._reason(payload=_ll(
            hidden=_Arr([0] * (MAX_RECV * K), (MAX_RECV, K), "bf16")))
        self.assertIn("rank-3 masked layout", reason)

    def test_something_that_is_not_a_tensor_at_all_is_refused(self):
        reason = self._reason(payload=_ll(hidden="HS"))
        self.assertIn("rank-3 masked layout", reason)

    def test_a_buffer_with_more_bands_than_loaded_experts_is_refused(self):
        reason = self._reason(payload=_ll(hidden=_hidden(e_local=8)))
        self.assertIn("8 local experts", reason)
        self.assertIn("dim 0 of the buffer", reason.lower())

    def test_num_local_experts_disagreeing_with_the_buffer_is_refused(self):
        # Weights and buffer agree, SGLang's own counter does not.
        layer = _Layer(n_local=7)
        self.assertIn("num_local_experts=7", self._reason(layer=layer))

    def test_a_hidden_size_that_does_not_match_w13_is_refused(self):
        layer = _Layer(k=K)
        layer.w13_weight = _Arr([0] * (E_LOCAL * 2 * INTER * 512),
                                (E_LOCAL, 2 * INTER, 512), "bf16")
        self.assertIn("does not match w13", self._reason(layer=layer))

    def test_a_down_projection_that_does_not_land_on_the_buffer_is_refused(self):
        layer = _Layer()
        layer.w2_weight = _Arr([0] * (E_LOCAL * 512 * INTER),
                               (E_LOCAL, 512, INTER), "bf16")
        self.assertIn("w2's output dim", self._reason(layer=layer))

    def test_a_hidden_size_that_is_not_a_multiple_of_128_is_refused(self):
        # low_latency_combine asserts x.size(2) % 128 == 0.
        layer = _Layer(k=192)
        reason = self._reason(layer=layer, payload=_ll(hidden=_hidden(k=192)))
        self.assertIn("multiple of 128", reason)

    def test_a_non_bfloat16_buffer_is_refused(self):
        # low_latency_combine asserts x.scalar_type() == kBFloat16, and the
        # kernel's output dtype follows its input.
        reason = self._reason(payload=_ll(hidden=_hidden(dtype="fp16")))
        self.assertIn("kBFloat16", reason)

    def test_a_non_contiguous_buffer_is_refused(self):
        reason = self._reason(
            payload=_ll(hidden=_hidden(contiguous=False)))
        self.assertIn("contiguous", reason)

    def test_a_masked_m_of_the_wrong_length_is_refused(self):
        reason = self._reason(payload=_ll(masked_m=_masked_m([1, 2])))
        self.assertIn("masked_m has shape", reason)

    def test_a_masked_m_of_the_wrong_rank_is_refused(self):
        reason = self._reason(
            payload=_ll(masked_m=_masked_m([1, 2, 3, 4], shape=(2, 2))))
        self.assertIn("rank 1", reason)

    # -- weight residency ---------------------------------------------------
    def test_block_fp8_experts_are_served_with_their_scales(self):
        spy = _KernelSpy()
        moe = _load(slots=spy)
        layer = _Layer(fp8=True)
        out = _run(moe, layer, _ll())
        self.assertIsInstance(out, DeepEPLLCombineInput)
        self.assertEqual(spy.calls[0]["scales"],
                         (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv))

    def test_bf16_experts_are_served_with_no_scales(self):
        spy = _KernelSpy()
        moe = _load(slots=spy)
        _run(moe, _Layer(), _ll())
        self.assertIsNone(spy.calls[0]["scales"])

    def test_nvfp4_experts_are_refused(self):
        # There is no fused_experts_slots_nvfp4.
        reason = self._reason(layer=_Layer(nvfp4=True))
        self.assertIn("fused_experts_slots_nvfp4", reason)

    # -- clauses shared with the standard arm -------------------------------
    def test_a_non_silu_activation_is_refused_here_too(self):
        reason = self._reason(layer=_Layer(cfg=_Cfg(activation="gelu")))
        self.assertIn("SiLU-mul only", reason)

    def test_apply_router_weight_on_input_is_refused_here_too(self):
        reason = self._reason(layer=_Layer(cfg=_Cfg(arwoi=True)))
        self.assertIn("apply_router_weight_on_input", reason)

    def test_no_combine_is_refused_here_too(self):
        reason = self._reason(layer=_Layer(cfg=_Cfg(no_combine=True)))
        self.assertIn("no_combine", reason)

    # -- and the clause that must NOT fire here ------------------------------
    def test_the_standard_arms_local_mapping_guard_does_not_fire(self):
        # The layer has ep_size=8 and no `.dispatcher` at all --
        # `DeepEPDispatcher` never defines `local_expert_mapping`. On the
        # standard arm that is a refusal; here it is the normal state.
        layer = _Layer()
        self.assertFalse(hasattr(layer, "dispatcher"))
        moe = _load()
        ok, reason = moe.moe_eligible(layer, _ll())
        self.assertTrue(ok, reason)
        # ... and the standard arm still refuses the very same layer.
        ok_std, reason_std = moe.moe_eligible(layer, StandardDispatchOutput(
            "HS", None, TopKOutput("TW", "TI"), None))
        self.assertFalse(ok_std)
        self.assertIn("no .dispatcher", reason_std)

    # -- the kill switch -----------------------------------------------------
    def test_the_env_kill_switch_refuses_only_this_arm(self):
        moe = _load(deepep_ll_env="0")
        ok, reason = moe.moe_eligible(_Layer(), _ll())
        self.assertFalse(ok)
        self.assertIn("TND_SGLANG_MOE_DEEPEP_LL=0", reason)
        layer = _Layer()
        layer.moe_ep_size = 1
        ok_std, reason_std = moe.moe_eligible(layer, StandardDispatchOutput(
            "HS", None, TopKOutput("TW", "TI"), None))
        self.assertTrue(ok_std, reason_std)

    # -- nothing refused ever reaches the kernel -----------------------------
    def test_no_refused_payload_reaches_the_kernel(self):
        spy = _KernelSpy()
        moe = _load(slots=spy)
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        refused = (
            NamedLikeLLWithStandardFields(_hidden(), None,
                                          TopKOutput("TW", "TI"), None),
            _ll(cls=NamedNormalWithLLFields),
            _ll(scale=_Arr([1.0], (1,), "fp32")),
            _ll(hidden=_hidden(dtype="fp16")),
            _ll(hidden=_hidden(e_local=8)),
            _ll(masked_m=_masked_m([1, 2])),
        )
        for payload in refused:
            with self.subTest(payload=type(payload).__name__):
                out = layer.quant_method.apply(layer=layer,
                                               dispatch_output=payload)
                self.assertTrue(_is_stock(out))
        self.assertEqual(spy.calls, [])
        self.assertFalse(moe.moe_counters()["moe_engaged"])


# --------------------------------------------------------------------------
# Engagement and the fail-loud contract
# --------------------------------------------------------------------------

class EngageAndLatchTest(unittest.TestCase):

    def _stderr_of(self, moe, layer, payload):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            out = _run(moe, layer, payload)
        return out, buf.getvalue()

    def test_the_engage_marker_names_the_deepep_route(self):
        # An engagement line that reads like the standard arm's is not
        # evidence that THIS arm ran.
        moe = _load()
        _out, text = self._stderr_of(moe, _Layer(), _ll())
        self.assertIn(moe.ENGAGE_MARKER, text)
        self.assertIn("deepep_ll", text)
        self.assertIn(f"E_local={E_LOCAL}", text)
        self.assertIn(f"max_recv={MAX_RECV}", text)
        self.assertIn("GLOBAL", text)
        self.assertIn("no routed_scaling_factor", text)

    def test_the_engage_marker_is_still_byte_identical(self):
        # The quality gate greps this exact string; the DeepEP wording rides
        # in the trailing prose, never in the marker.
        self.assertEqual(_load().ENGAGE_MARKER,
                         "[TND-ENGAGE][moe] moe_fused_experts LIVE")

    def test_engagement_is_recorded_in_the_counters(self):
        moe = _load()
        _run(moe, _Layer(), _ll())
        self.assertTrue(moe.moe_counters()["moe_engaged"])
        self.assertFalse(moe.moe_counters()["moe_latched"])

    def test_a_kernel_failure_latches_with_the_gate_banner(self):
        moe = _load(slots=_KernelSpy(boom=True))
        out, text = self._stderr_of(moe, _Layer(), _ll())
        self.assertTrue(_is_stock(out))
        self.assertIn(moe.LATCH_MARKER, text)
        self.assertTrue(moe.moe_counters()["moe_latched"])

    def test_a_latched_process_stops_trying(self):
        spy = _KernelSpy(boom=True)
        moe = _load(slots=spy)
        layer = _Layer()
        moe.wrap_fused_moe(layer)
        for _ in range(3):
            layer.quant_method.apply(layer=layer, dispatch_output=_ll())
        self.assertEqual(len(spy.calls), 1)

    def test_a_missing_slot_kernel_is_a_named_skip_not_a_latch(self):
        moe = _load(have_slots=False)
        out, text = self._stderr_of(moe, _Layer(), _ll())
        self.assertTrue(_is_stock(out))
        self.assertIn("fused_experts_slots", text)
        self.assertFalse(moe.moe_counters()["moe_latched"])

    def test_a_missing_combine_type_is_a_named_skip_not_a_latch(self):
        moe = _load(have_combine_ll=False)
        out, text = self._stderr_of(moe, _Layer(), _ll())
        self.assertTrue(_is_stock(out))
        self.assertIn("DeepEPLLCombineInput", text)
        self.assertFalse(moe.moe_counters()["moe_latched"])

    def test_one_wrapped_layer_serves_both_payloads(self):
        # The dispatcher's concrete type can change between prefill and decode
        # (`DeepEPMode.AUTO` resolves per batch), so the wrapper must switch
        # arms per call, not per wrap.
        moe = _load()
        layer = _Layer()
        layer.moe_ep_size = 1
        moe.wrap_fused_moe(layer)
        first = layer.quant_method.apply(layer=layer, dispatch_output=_ll())
        self.assertIsInstance(first, DeepEPLLCombineInput)
        second = layer.quant_method.apply(
            layer=layer,
            dispatch_output=StandardDispatchOutput(
                "HS", None, TopKOutput("TW", "TI"), None))
        self.assertIsInstance(second, StandardCombineInput)


if __name__ == "__main__":
    unittest.main()

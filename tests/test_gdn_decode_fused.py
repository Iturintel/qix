"""The decode-only step of `Qwen3XGatedDeltaNet` in one merged GEMM and two kernels (plan W3.6a/b).

`Qwen3XGatedDeltaNet._forward_decode_fused` runs one GEMM over the four input projections
(`_merged_in_proj`), `conv_decode_update`, and `fused_gdn_decode`
(`python/tnd/kernels/gdn/fused_decode.py`: gates, delta rule, state update, bf16 cast, gated RMSNorm
and the `applied` mark). Each test builds a layer with Qwen3.6-35B-A3B's linear-attention shapes (the
config in `tests/test_qwen3_x_moe_step_budget.py`: 16 key heads, 32 value heads, head dims 128, conv
width 4, hidden 2048) and compares with `ref_gdn_decode_step`, a pure-torch step written from the
layer's math and not from its code.

Without Triton (macOS) the kernel tests skip, with the reason; the merge, the reference against the
layer's own torch branch, and the memory-price check still run.

Run: ``TRITON_INTERPRET=1 python3 -m pytest -q tests/test_gdn_decode_fused.py``. The module sets
``TRITON_INTERPRET=1`` itself when the variable is unset.
"""
from __future__ import annotations

import copy
import collections
import contextlib
import importlib
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("TRITON_INTERPRET", "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tests"))

torch = pytest.importorskip("torch")
F = torch.nn.functional

_WHY = ""
try:
    importlib.import_module("triton")
except Exception as exc:  # noqa: BLE001
    _WHY = f"Triton is not importable ({exc}); the GDN kernels need it (Linux only)"
if not _WHY and os.environ.get("TRITON_INTERPRET") != "1":
    _WHY = "TRITON_INTERPRET is not 1; these tests run the kernels on CPU tensors"
if not _WHY:
    from tnd.kernels.gdn import _utils as gdn_utils

    if not gdn_utils.INTERPRET:
        _WHY = "tnd.kernels.gdn was imported before TRITON_INTERPRET=1 was set"
def _interpreter_bf16_rtne_shim():
    """Triton 3.4's interpreter passes rounding_mode=None to _convert_float in cast_impl,
    truncating fp32 -> bf16 instead of round-to-nearest-even (RTNE) as GPU hardware and PyTorch do."""
    import numpy as np
    import triton.language as tl
    import triton.runtime.interpreter as interp

    orig = interp.InterpreterBuilder.cast_impl
    if getattr(orig, "_tnd_bf16_rtne_shim", False):
        return

    def patched(self, src, dst_type):
        s_ty, d_ty = src.dtype.scalar, dst_type.scalar
        if s_ty == tl.float32 and d_ty == tl.bfloat16:
            arr = np.ascontiguousarray(src.data, dtype=np.float32)
            u16 = torch.from_numpy(arr).to(torch.bfloat16).view(torch.uint16).numpy()
            return interp.TensorHandle(u16.reshape(np.shape(src.data)), d_ty)
        if s_ty == tl.bfloat16 and d_ty == tl.float32:
            arr = np.ascontiguousarray(src.data, dtype=np.uint16)
            f32 = torch.from_numpy(arr).view(torch.bfloat16).to(torch.float32).numpy()
            return interp.TensorHandle(f32.reshape(np.shape(src.data)), d_ty)
        return orig(self, src, dst_type)

    patched._tnd_bf16_rtne_shim = True
    interp.InterpreterBuilder.cast_impl = patched


if not _WHY:
    from test_fused_moe_triton_align import _interpreter_scalar_index_shim

    # The unfused path's recurrent kernel has a runtime loop bound, which Triton 3.4's interpreter
    # reads with int(array) and NumPy 2 refuses for a 1-element array. The fused kernel has no loop.
    _interpreter_scalar_index_shim()
    _interpreter_bf16_rtne_shim()

needs_triton = pytest.mark.skipif(bool(_WHY), reason=_WHY or "runs")

from test_qwen3_x_moe_step_budget import Q36  # noqa: E402  Qwen3.6-35B-A3B's text config

HID = Q36.hidden_size
HK, HV = Q36.linear_num_key_heads, Q36.linear_num_value_heads
DK, DV = Q36.linear_key_head_dim, Q36.linear_value_head_dim
KC = Q36.linear_conv_kernel_dim
KEY_DIM, VAL_DIM = HK * DK, HV * DV
C = 2 * KEY_DIM + VAL_DIM
SLOTS, BLOCK = 40, 128
EPS = 1e-6

OUT_TOL = dict(rtol=2e-2, atol=2e-2)       # a bf16 output
STATE_TOL = dict(rtol=1e-3, atol=1e-3)     # the fp32 recurrent state
# Neither path meets those bounds on every element. Measured 2026-12-17 in the kernel-preflight
# image (`TRITON_INTERPRET=1`), against this file's reference, worst of 1, 4 and 32 rows: the
# production path (`fused_decode=False`) and the fused path write the same state, 36,159 of
# 21,495,808 values (0.17 %) off by up to 0.01845 at 32 rows; out_proj inputs miss on at most 3 of
# 131,072, by up to 0.125. So the bounds above must hold for all but `MAX_OUTLIER_FRAC` of the
# elements, and no element may be off by more than the max below: about 3x the measured worst.
# The fused path is also held to the production path itself, within `MATCH_TOL`.
MAX_OUTLIER_FRAC = 5e-3
OUT_MAX_ABS = 0.375
STATE_MAX_ABS = 5e-2
MATCH_TOL = dict(rtol=1e-4, atol=1e-4)    # fused against the production path, same inputs


# ----------------------------------------------------------------------------- reference

def ref_gdn_decode_step(hidden, weights, conv_w, A_log, dt_bias, norm_w, conv_pool, ssm_pool,
                        applied, read, write, fresh, pos, *, merged_gemm: bool):
    """One decode step (one token a row) of one Gated DeltaNet layer, from the math.

    ``weights`` are the qkv, z, b and a projection weights. ``merged_gemm`` runs one GEMM over
    their concatenation (the fused path) or four (the earlier path), so the projection has the
    same bits as the path under test. Returns ``(out_proj input [n, value_dim], conv pool, state
    pool, applied)``; the pools are new tensors, the inputs are not touched. A row with
    ``fresh == 0`` reads neither of its slots (NaN-safe); a row whose slot already holds ``pos``
    (``done``) keeps its window and state and reads its output from them."""
    dtype = hidden.dtype
    n = hidden.shape[0]
    if merged_gemm:
        proj = F.linear(hidden, torch.cat(list(weights)))
        qkv, z, b, a = proj.split([C, VAL_DIM, HV, HV], dim=-1)
    else:
        qkv, z, b, a = (F.linear(hidden, w) for w in weights)
    live = fresh > 0
    done = (applied[read] == pos) & live
    stored = torch.where(live[:, None, None], conv_pool[read], torch.zeros_like(conv_pool[read]))
    shifted = torch.cat([stored[:, :, 1:], qkv[:, :, None].to(conv_pool.dtype)], dim=-1)
    win = torch.where(done[:, None, None], stored, shifted)                    # [n, C, K]
    x = F.silu((win.to(conv_w.dtype).float() * conv_w.float()).sum(-1)).to(dtype)   # [n, C]

    q, k, v = x.split([KEY_DIM, KEY_DIM, VAL_DIM], dim=-1)
    rep = HV // HK
    q = q.reshape(n, HK, DK).float().repeat_interleave(rep, dim=1)
    k = k.reshape(n, HK, DK).float().repeat_interleave(rep, dim=1)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * DK ** -0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    v = v.reshape(n, HV, DV).float()

    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())          # [n, HV]
    beta = b.float().sigmoid()
    g = torch.where(done[:, None], torch.zeros_like(g), g)
    beta = torch.where(done[:, None], torch.zeros_like(beta), beta)

    S = torch.where(live[:, None, None, None], ssm_pool[read], torch.zeros_like(ssm_pool[read]))
    S = S * g.exp()[..., None, None]
    delta = (v - (S * k[..., None]).sum(-2)) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]
    core = (S * q[..., None]).sum(-2).to(dtype).float()                         # [n, HV, DV]
    y = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + EPS) * norm_w.float()
    y = y * F.silu(z.float().reshape(n, HV, DV))

    new_conv, new_ssm, new_applied = conv_pool.clone(), ssm_pool.clone(), applied.clone()
    new_conv.index_copy_(0, write, win)
    new_ssm.index_copy_(0, write, S)
    new_applied.index_copy_(0, write, pos.to(torch.int32))
    return y.to(dtype).reshape(n, VAL_DIM), new_conv, new_ssm, new_applied


# ----------------------------------------------------------------------------- fixtures

def _make_layer(dtype):
    from tnd.models.qwen3_x_moe import Qwen3XGatedDeltaNet

    torch.manual_seed(17)
    layer = Qwen3XGatedDeltaNet(Q36, layer_idx=0, state_index=0).eval()
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name == "A_log":
                p.uniform_(-1.0, 1.0)
            elif name == "dt_bias":
                p.uniform_(-0.5, 0.5)
            elif name == "norm.weight":
                p.uniform_(0.7, 1.3)
            elif name == "conv1d.weight":
                p.normal_(std=0.5)
            else:
                p.normal_(std=HID ** -0.5)
    return layer.to(dtype)


def _scenario(n: int, dtype, seed: int, *, nan_in_fresh_slot: bool):
    """``n`` decode rows of one token each, from random pools. Row 0 starts a sequence (position
    0, so ``fresh == 0``); the others continue at positions 8, 11, ... (below one KV block). With
    four or more rows, row 2 is a step run again: its slot's ``applied`` already holds its
    position. Returns ``(store, hidden, slots, pos)``."""
    from tnd.models.qwen3_x_moe import LinearStateStore

    gen = torch.Generator().manual_seed(seed)
    slots = torch.randperm(SLOTS, generator=gen)[:n].tolist()
    pos = [0] + [5 + 3 * i for i in range(1, n)]
    store = LinearStateStore(layers=1, slots=SLOTS, conv_dim=C, conv_k=KC, value_heads=HV,
                             key_dim=DK, value_dim=DV, conv_dtype=dtype, device="cpu",
                             block_size=BLOCK)
    store.conv[0].copy_(torch.randn(SLOTS + 1, C, KC, generator=gen).to(dtype))
    store.ssm[0].copy_(torch.randn(SLOTS + 1, HV, DK, DV, generator=gen) * 0.1)
    for s, p in zip(slots, pos):
        store.applied[0, s] = p - 1
    if n >= 4:
        store.applied[0, slots[2]] = pos[2]
    if nan_in_fresh_slot:
        store.conv[0, slots[0]] = float("nan")
        store.ssm[0, slots[0]] = float("nan")
    hidden = torch.randn(n, HID, generator=gen).to(dtype)
    return store, hidden, slots, pos


@contextlib.contextmanager
def _branch(kernels: bool):
    """Run the layer on the kernel branch (``True``) or the torch branch (``False``)."""
    from tnd.models import qwen3_x_moe as mod

    saved = (mod._GDN_KERNELS, mod._GDN_KERNELS_ON_CPU)
    mod._GDN_KERNELS, mod._GDN_KERNELS_ON_CPU = (False if kernels else saved[0]), kernels
    try:
        yield
    finally:
        mod._GDN_KERNELS, mod._GDN_KERNELS_ON_CPU = saved


def _run(layer, store, hidden, slots, pos, *, kernels: bool, fused_decode: bool = True):
    """One forward of ``layer`` over the decode rows. Returns the input of ``out_proj`` and, on
    the kernel branch, how often each kernel of `_gdn_kernels` ran."""
    from tnd.models import qwen3_x_moe as mod

    n = hidden.shape[0]
    bt = torch.tensor([[10 * (s + 1)] for s in slots])
    store.bind(bt.numpy(), slots, pos, [1] * n)
    rows = mod.StepRows(store, torch.tensor(pos), torch.arange(n), bt, torch.arange(n + 1), n, 0)
    seen, calls = [], collections.Counter()
    hook = layer.out_proj.register_forward_pre_hook(lambda m, args: seen.append(args[0].clone()))
    try:
        with _branch(kernels), torch.no_grad():
            if kernels:
                names = ("chunk", "recurrent", "rmsnorm_gated", "conv_decode_update",
                         "fused_gdn_decode")

                def counting(name, fn):
                    def run(*a, **kw):
                        calls[name] += 1
                        return fn(*a, **kw)
                    return run

                mod._GDN_KERNELS = tuple(counting(nm, fn)
                                         for nm, fn in zip(names, mod._gdn_kernels()))
            layer(hidden, store, rows, fused_decode=fused_decode)
    finally:
        hook.remove()
    return seen[0], calls


def _reference(layer, store, hidden, slots, pos, *, merged_gemm: bool):
    read = write = torch.tensor(slots)
    return ref_gdn_decode_step(
        hidden, (layer.in_proj_qkv.weight, layer.in_proj_z.weight, layer.in_proj_b.weight,
                 layer.in_proj_a.weight), layer.conv1d.weight[:, 0, :], layer.A_log, layer.dt_bias,
        layer.norm.weight, store.conv[0], store.ssm[0], store.applied[0], read, write,
        (torch.tensor(pos) > 0).float(), torch.tensor(pos), merged_gemm=merged_gemm)


def _assert_mostly_close(got, want, tol, max_abs, what):
    """``tol`` holds for all but `MAX_OUTLIER_FRAC` of the elements, and no element is off by more
    than ``max_abs``. NaN must match NaN (a fresh row's slot is never read)."""
    got, want = got.float(), want.float()
    nan = torch.isnan(want)
    assert torch.equal(torch.isnan(got), nan), f"{what}: NaN pattern differs"
    diff = (got - want).abs().masked_fill(nan, 0.0)
    outside = diff > tol["atol"] + tol["rtol"] * want.abs().masked_fill(nan, 0.0)
    frac = outside.sum().item() / max(1, outside.numel())
    assert frac <= MAX_OUTLIER_FRAC, (
        f"{what}: {outside.sum().item()} of {outside.numel()} elements outside {tol} "
        f"({frac:.2e} > {MAX_OUTLIER_FRAC:.0e})")
    assert diff.max().item() <= max_abs, f"{what}: max |diff| {diff.max().item():.4g} > {max_abs}"


def _assert_matches(store, got_out, want, rows_label):
    want_out, want_conv, want_ssm, want_applied = want
    _assert_mostly_close(got_out, want_out, OUT_TOL, OUT_MAX_ABS, f"{rows_label}: out_proj input")
    _assert_mostly_close(store.ssm[0], want_ssm, STATE_TOL, STATE_MAX_ABS,
                         f"{rows_label}: recurrent state")
    torch.testing.assert_close(store.conv[0], want_conv, rtol=0, atol=0, equal_nan=True,
                               msg=lambda m: f"{rows_label}: conv windows\n{m}")
    assert torch.equal(store.applied[0], want_applied), f"{rows_label}: applied"


# ----------------------------------------------------------------------------- tests

def test_the_merged_projection_is_one_weight_that_the_four_modules_view():
    """`_merged_in_proj`: rows are qkv, z, b, a in order; each module's weight is a view of its rows
    (no bytes held twice, the prompt path reads the same memory); the state dict has no new key; a
    module that is not a plain bias-free Linear refuses the merge, and it stays refused."""
    layer = _make_layer(torch.bfloat16)
    mods = [layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a]
    before = [m.weight.detach().clone() for m in mods]
    keys = set(layer.state_dict())

    merged = layer._merged_in_proj()

    assert tuple(merged.shape) == (C + VAL_DIM + 2 * HV, HID)
    assert torch.equal(merged, torch.cat(before))
    off = 0
    for m, w in zip(mods, before):
        assert torch.equal(m.weight, w)
        assert m.weight.data_ptr() == merged.data_ptr() + off * HID * merged.element_size()
        off += w.shape[0]
    assert layer._merged_in_proj() is merged
    assert set(layer.state_dict()) == keys

    refused = _make_layer(torch.bfloat16)
    refused.in_proj_b = torch.nn.Linear(HID, HV, bias=True).to(torch.bfloat16)
    assert refused._merged_in_proj() is None
    assert refused._merged_in_proj() is None


def test_the_reference_matches_the_layers_torch_branch():
    """The reference against the layer's own torch branch (fp32, no Triton) over four rows: a fresh
    row, two that continue, and a row run again (`done`). It proves the reference, so the kernel
    tests below compare with something independent of the kernels."""
    layer = _make_layer(torch.float32)
    store, hidden, slots, pos = _scenario(4, torch.float32, 3, nan_in_fresh_slot=False)
    want = _reference(layer, store, hidden, slots, pos, merged_gemm=False)
    got, _ = _run(layer, store, hidden, slots, pos, kernels=False)
    torch.testing.assert_close(got, want[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(store.ssm[0], want[2], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(store.conv[0], want[1], rtol=1e-5, atol=1e-5)
    assert torch.equal(store.applied[0], want[3])


def test_the_fused_decode_allocations_stay_inside_the_step_price():
    """`step_transient_bytes` prices a decode-only step's linear layer at `proj + decode` bytes a
    row. The fused path holds the merged projection, the conv output, its done flag and `out`
    (49,284 B a row at bf16 on Qwen3.6), which must not exceed that price."""
    from tnd.models.qwen3_x_moe import step_transient_bytes

    rows, db = 113, 2
    fused_row = (C + VAL_DIM + 2 * HV) * db + C * db + VAL_DIM * db + 4
    assert fused_row == 49_284
    priced = step_transient_bytes(Q36, decode_rows=rows, moe_block_m=64, attention_scores=False,
                                  dtype_bytes=db, gdn_triton=True)
    assert priced["linear"] >= rows * fused_row


@needs_triton
@pytest.mark.parametrize("n", [1, 4, 32])
def test_fused_decode_matches_the_reference_in_two_kernels(n):
    """The fused path at 1, 4 and 32 rows, bf16, against the reference: the layer's input to
    `out_proj`, every state and window slot (a fresh row's slot holds NaN and must not be read) and
    `applied`. With four or more rows, row 2 is run again and keeps its window and state. The two
    kernels run once each; the recurrent and norm kernels of the earlier path do not run."""
    layer = _make_layer(torch.bfloat16)
    store, hidden, slots, pos = _scenario(n, torch.bfloat16, 100 + n, nan_in_fresh_slot=True)
    layer._merged_in_proj()
    want = _reference(layer, store, hidden, slots, pos, merged_gemm=True)
    done_row = slots[2] if n >= 4 else None
    kept = None if done_row is None else (store.conv[0, done_row].clone(),
                                          store.ssm[0, done_row].clone())

    got, calls = _run(layer, store, hidden, slots, pos, kernels=True)

    _assert_matches(store, got, want, f"fused, {n} rows")
    assert calls == {"conv_decode_update": 1, "fused_gdn_decode": 1}
    if kept is not None:
        assert torch.equal(store.conv[0, done_row], kept[0])
        assert torch.equal(store.ssm[0, done_row], kept[1])


@needs_triton
@pytest.mark.parametrize("n", [1, 4])
def test_the_fused_path_writes_what_the_production_path_writes(n):
    """The fused path against the production path (`fused_decode=False`) on the same inputs: the
    state within `MATCH_TOL`, the out_proj input within the bf16 bound. 1 and 4 rows only: the
    pair of 32-row layer runs does not fit the 2 GiB container of `/kernel-preflight`. At 32 rows
    both paths miss the reference identically (36,159 state values, max 0.01845; 2026-12-17)."""
    layer = _make_layer(torch.bfloat16)
    store, hidden, slots, pos = _scenario(n, torch.bfloat16, 300 + n, nan_in_fresh_slot=True)
    layer._merged_in_proj()
    old_store = copy.deepcopy(store)

    got, _ = _run(layer, store, hidden, slots, pos, kernels=True)
    old_got, _ = _run(layer, old_store, hidden, slots, pos, kernels=True, fused_decode=False)

    torch.testing.assert_close(store.ssm[0], old_store.ssm[0], equal_nan=True, **MATCH_TOL,
                               msg=lambda m: f"fused against production, {n} rows: state\n{m}")
    torch.testing.assert_close(store.conv[0], old_store.conv[0], rtol=0, atol=0, equal_nan=True,
                               msg=lambda m: f"fused against production, {n} rows: conv\n{m}")
    _assert_mostly_close(got, old_got, OUT_TOL, OUT_MAX_ABS,
                         f"fused against production, {n} rows: out_proj input")


@needs_triton
@pytest.mark.parametrize("n", [1, 4])
def test_the_unfused_path_still_matches_the_reference(n):
    """`fused_decode=False` (four GEMMs, `_decode_fused`, the cast and the gated norm) against the
    same reference, so the two paths are compared through it. It runs the recurrent and norm
    kernels the fused path replaces."""
    layer = _make_layer(torch.bfloat16)
    store, hidden, slots, pos = _scenario(n, torch.bfloat16, 200 + n, nan_in_fresh_slot=True)
    want = _reference(layer, store, hidden, slots, pos, merged_gemm=False)

    got, calls = _run(layer, store, hidden, slots, pos, kernels=True, fused_decode=False)

    _assert_matches(store, got, want, f"unfused, {n} rows")
    assert calls == {"conv_decode_update": 1, "recurrent": 1, "rmsnorm_gated": 1}

"""The vendored Gated DeltaNet kernels (`tnd.kernels.gdn`) against the torch path of Qwen3.5/3.6.

L1 of. Each test runs a kernel under
the Triton interpreter (``TRITON_INTERPRET=1``, CPU tensors, fp32) at small shapes and compares it
with a pure-torch reference of the same math. The reference functions are copied from
`python/tnd/models/qwen3_x_moe.py` on branch ``claude/qwen36-35b-a3b`` (`_l2norm`,
`chunk_gated_delta_rule`, the decode step of `Qwen3XGatedDeltaNet.forward`, `GatedRMSNorm`).

Run: ``TRITON_INTERPRET=1 python3 -m pytest -q tests/test_gdn_kernels.py``. The module sets
``TRITON_INTERPRET=1`` itself when the variable is unset. It skips when Triton is not importable.
"""
from __future__ import annotations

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

# The tests are collected everywhere and skipped, with the reason, where they cannot run.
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
if not _WHY:
    from test_fused_moe_triton_align import _interpreter_scalar_index_shim

    # Triton 3.4's interpreter reads a runtime loop bound with int(array); NumPy 2 refuses a
    # 1-element array there. The fwd_h, forward-substitution and recurrent loops all have one.
    _interpreter_scalar_index_shim()

    from tnd.kernels.gdn import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
        l2norm_fwd,
        layer_norm_fwd,
        rmsnorm_gated,
    )

pytestmark = pytest.mark.skipif(bool(_WHY), reason=_WHY or "runs")

# ----------------------------------------------------------------- torch reference (qwen3_x_moe.py)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def ref_chunk_gated_delta_rule(q, k, v, g, beta, initial_state, chunk_size: int = 64):
    """`qwen3_x_moe.chunk_gated_delta_rule`: one sequence, q/k already L2-normalised, repeated to
    the value heads and q scaled. ``q, k [L, H, Dk]``, ``v [L, H, Dv]``, ``g, beta [L, H]``,
    ``initial_state [H, Dk, Dv]``. Returns ``(out [L, H, Dv], state [H, Dk, Dv])``."""
    L = q.shape[0]
    q, k, v = (x.transpose(0, 1).float() for x in (q, k, v))
    beta, g = beta.transpose(0, 1).float(), g.transpose(0, 1).float()
    pad = (chunk_size - L % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    H, Lp = q.shape[0], q.shape[1]
    n = Lp // chunk_size
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(H, n, chunk_size, x.shape[-1])
                            for x in (q, k, k_beta, v_beta))
    g = g.reshape(H, n, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=-1)
    decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * decay
    intra = (q @ k.transpose(-1, -2)) * decay
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, decayed_k_beta, upper=False, unitriangular=True)
    state = initial_state.float()
    out = torch.empty_like(new_v)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(n):
        v_new = new_v[:, i] - k_cum[:, i] @ state
        out[:, i] = q[:, i] @ state + intra[:, i] @ v_new
        state = state * chunk_decay[:, i] + k[:, i].transpose(-1, -2) @ v_new
    out = out.reshape(H, Lp, -1)[:, :L].transpose(0, 1)
    return out, state


def ref_decode_step(S, q, k, v, g, beta):
    """The decode branch of `Qwen3XGatedDeltaNet.forward` for one token of each row.
    ``S [N, H, Dk, Dv]``, ``q, k [N, H, Dk]`` (prepared as above), ``v [N, H, Dv]``,
    ``g, beta [N, H]``. Returns ``(out [N, H, Dv], S)``."""
    S = S * g.exp()[..., None, None]
    kv_mem = (S * k[..., None]).sum(dim=-2)
    delta = (v - kv_mem) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]
    return (S * q[..., None]).sum(dim=-2), S


def ref_gated_rmsnorm(x, gate, weight, eps):
    """`qwen3_x_moe.GatedRMSNorm.forward`."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = weight * xf.to(dtype)
    return (out * F.silu(gate.float())).to(dtype)


def _prepare_qk(q, k, rep, scale):
    """The model's `_qkv_heads` math: L2-normalise, repeat key heads to value heads, scale q."""
    qr = _l2norm(q).repeat_interleave(rep, dim=-2) * scale
    kr = _l2norm(k).repeat_interleave(rep, dim=-2)
    return qr, kr


def _gate(a, A_log, dt_bias):
    return -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())


# Qwen3.6-35B-A3B linear layers: 16 key heads, 32 value heads, head dims 128. Scaled down in
# head count, kept at the real head dims so every K > 64 branch of the state kernel runs.
H, HV, K, V = 2, 4, 128, 128
REP = HV // H
SCALE = K ** -0.5
TOL = dict(rtol=1e-3, atol=1e-3)


def _inputs(T: int, gen: torch.Generator):
    q = torch.randn(T, H, K, generator=gen)
    k = torch.randn(T, H, K, generator=gen)
    v = torch.randn(T, HV, V, generator=gen)
    a = torch.randn(T, HV, generator=gen)
    beta = torch.randn(T, HV, generator=gen).sigmoid()
    A_log = torch.randn(HV, generator=gen) * 0.5 - 2.0
    dt_bias = torch.randn(HV, generator=gen) * 0.1
    return q, k, v, a, beta, A_log, dt_bias


@pytest.mark.parametrize("gate_in_kernel", [False, True])
def test_chunk_matches_torch_reference_varlen(gate_in_kernel):
    """Two packed prompts (70 and 45 tokens: a full chunk, a ragged chunk and a lone ragged chunk),
    each continuing from its own initial state, with GVA (4 value heads over 2 key heads)."""
    gen = torch.Generator().manual_seed(0)
    lens = [70, 45]
    T = sum(lens)
    q, k, v, a, beta, A_log, dt_bias = _inputs(T, gen)
    g = _gate(a, A_log, dt_bias)
    h0 = torch.randn(len(lens), HV, K, V, generator=gen) * 0.1
    cu = torch.tensor([0, lens[0], T], dtype=torch.long)

    kwargs = dict(use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias) if gate_in_kernel else {}
    o, ht = chunk_gated_delta_rule(
        q[None], k[None], v[None], (a if gate_in_kernel else g)[None], beta[None],
        scale=SCALE, initial_state=h0.clone(), output_final_state=True,
        use_qk_l2norm_in_kernel=True, cu_seqlens=cu, **kwargs,
    )
    assert o.shape == (1, T, HV, V) and ht.shape == (len(lens), HV, K, V)

    for n, (t0, t1) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        qr, kr = _prepare_qk(q[t0:t1], k[t0:t1], REP, SCALE)
        out_ref, s_ref = ref_chunk_gated_delta_rule(qr, kr, v[t0:t1], g[t0:t1], beta[t0:t1], h0[n])
        torch.testing.assert_close(o[0, t0:t1], out_ref, **TOL)
        torch.testing.assert_close(ht[n], s_ref, **TOL)


def test_chunk_varlen_with_a_host_built_chunk_list_equals_one_call_per_row():
    """Three prompt rows of 66, 1 and 40 tokens, each continuing from its own nonzero state, in one
    varlen call equal three calls of one row each: outputs and final states. The varlen call gets
    its `chunk_indices` from host row bounds, as `Qwen3XGatedDeltaNet._prompt_varlen` does once
    per step for every layer, so the kernel builds no chunk list and reads nothing from the device."""
    from tnd.kernels.gdn.index import prepare_chunk_indices

    gen = torch.Generator().manual_seed(3)
    lens = [66, 1, 40]
    T = sum(lens)
    q, k, v, a, beta, A_log, dt_bias = _inputs(T, gen)
    g = _gate(a, A_log, dt_bias)
    h0 = torch.randn(len(lens), HV, K, V, generator=gen) * 0.1
    cu = torch.tensor([0] + lens).cumsum(0)
    chunks = prepare_chunk_indices(cu, 64)
    assert chunks.tolist() == [[0, 0], [0, 1], [1, 0], [2, 0]]

    common = dict(scale=SCALE, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o, ht = chunk_gated_delta_rule(q[None], k[None], v[None], g[None], beta[None],
                                   initial_state=h0.clone(), cu_seqlens=cu, chunk_indices=chunks,
                                   **common)
    assert o.shape == (1, T, HV, V) and ht.shape == (len(lens), HV, K, V)
    for n, (t0, t1) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        o_n, ht_n = chunk_gated_delta_rule(q[None, t0:t1], k[None, t0:t1], v[None, t0:t1],
                                           g[None, t0:t1], beta[None, t0:t1],
                                           initial_state=h0[n:n + 1].clone(), **common)
        torch.testing.assert_close(o[:, t0:t1], o_n, **TOL)
        torch.testing.assert_close(ht[n], ht_n[0], **TOL)


def test_chunk_graph_mode_with_filler_rows_equals_one_call_per_row():
    """Graph mode (`use_graph=True`, the prompt CUDA graph's call, plan W2.5): two real rows of 66
    and 5 tokens, then two zero-length filler rows, packed into a 128-token buffer whose last 57
    tokens belong to no row. The kernel builds its chunk list on the device
    (`prepare_chunk_indices_static`), so `cu_seqlens` has `max_num_seqs + 1` entries. The real
    rows' outputs and final states equal one call per row."""
    gen = torch.Generator().manual_seed(5)
    lens, n_max, width = [66, 5], 4, 128
    q, k, v, a, beta, A_log, dt_bias = _inputs(width, gen)
    g = _gate(a, A_log, dt_bias)
    h0 = torch.randn(n_max, HV, K, V, generator=gen) * 0.1
    real = sum(lens)
    cu = torch.tensor([0, lens[0], real, real, real], dtype=torch.long)

    common = dict(scale=SCALE, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o, ht = chunk_gated_delta_rule(q[None], k[None], v[None], g[None], beta[None],
                                   initial_state=h0.clone(), cu_seqlens=cu, use_graph=True,
                                   max_num_seqs=n_max, **common)
    assert o.shape == (1, width, HV, V) and ht.shape == (n_max, HV, K, V)
    for n, (t0, t1) in enumerate(zip(cu[:3].tolist(), cu[1:3].tolist())):
        o_n, ht_n = chunk_gated_delta_rule(q[None, t0:t1], k[None, t0:t1], v[None, t0:t1],
                                           g[None, t0:t1], beta[None, t0:t1],
                                           initial_state=h0[n:n + 1].clone(), **common)
        torch.testing.assert_close(o[:, t0:t1], o_n, **TOL)
        torch.testing.assert_close(ht[n], ht_n[0], **TOL)


@pytest.mark.parametrize("gate_in_kernel", [False, True])
def test_fused_recurrent_matches_decode_step(gate_in_kernel):
    """Three rows, three tokens each, from random states: the kernel against the model's decode
    step applied token by token. The last token's state is also checked against the chunked
    reference, so the two torch references agree with each other."""
    gen = torch.Generator().manual_seed(1)
    N, T = 3, 3
    q, k, v, a, beta, A_log, dt_bias = _inputs(N * T, gen)
    q, k, v = q.view(N, T, H, K), k.view(N, T, H, K), v.view(N, T, HV, V)
    a, beta = a.view(N, T, HV), beta.view(N, T, HV)
    g = _gate(a, A_log, dt_bias)
    h0 = torch.randn(N, HV, K, V, generator=gen) * 0.1

    kwargs = dict(use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias) if gate_in_kernel else {}
    o, ht = fused_recurrent_gated_delta_rule(
        q, k, v, g=(a if gate_in_kernel else g), beta=beta, scale=SCALE,
        initial_state=h0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True, **kwargs,
    )

    S = h0.clone()
    for t in range(T):
        qr, kr = _prepare_qk(q[:, t], k[:, t], REP, SCALE)
        out_ref, S = ref_decode_step(S, qr, kr, v[:, t], g[:, t], beta[:, t])
        torch.testing.assert_close(o[:, t], out_ref, **TOL)
    torch.testing.assert_close(ht, S, **TOL)

    qr, kr = _prepare_qk(q[0], k[0], REP, SCALE)
    _, s_chunk = ref_chunk_gated_delta_rule(qr, kr, v[0], g[0], beta[0], h0[0])
    torch.testing.assert_close(S[0], s_chunk, **TOL)


def test_fused_recurrent_slot_indices_match_the_gather_scatter_path():
    """W3.3: the decode kernel reads and writes the state pool in place through slot indices.
    Five rows over a 7-slot pool, one token each:
    row 0 reads and writes slot 0; row 1 reads slot 1 and writes slot 4 (read != write);
    row 2 has `state_keep` 0 and a NaN slot (it starts from zero and must not read the slot);
    row 3 is a `done` row (g = 0, beta = 0: its state stays and its output is still made);
    row 4 has write index -1 (padded: the kernel skips it, so slot 5 stays as it was).
    Reference: gather the live rows' states, run the same kernel on the gathered copy in place, scatter
    with `index_copy_`: the path the model used before. Slot 6 is named by no row and must not change."""
    gen = torch.Generator().manual_seed(7)
    N, slots = 5, 7
    q, k, v, a, beta, A_log, dt_bias = _inputs(N, gen)
    g = _gate(a, A_log, dt_bias)
    g[3], beta[3] = 0.0, 0.0
    pool = torch.randn(slots, HV, K, V, generator=gen) * 0.1
    pool[2] = float("nan")
    before = pool.clone()
    read = torch.tensor([0, 1, 2, 3, 5], dtype=torch.int64)
    write = torch.tensor([0, 4, 2, 3, -1], dtype=torch.int32)
    keep = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
    live = [0, 1, 2, 3]
    tight = dict(rtol=1e-4, atol=1e-4)
    args = dict(scale=SCALE, inplace_final_state=True, use_qk_l2norm_in_kernel=True)

    pool_k = pool.clone()
    o_k, ht = fused_recurrent_gated_delta_rule(
        q[:, None], k[:, None], v[:, None], g=g[:, None], beta=beta[:, None], initial_state=pool_k,
        state_read_indices=read, state_write_indices=write, state_keep=keep, **args)
    assert ht.data_ptr() == pool_k.data_ptr(), "the kernel must write the pool it was given"

    # `* fresh` of the old path is NaN * 0 = NaN for row 2's slot; `where` is its NaN-safe form.
    gathered = pool.index_select(0, read[live])
    gathered = torch.where(keep[live][:, None, None, None] > 0, gathered, torch.zeros_like(gathered))
    o_r, _ = fused_recurrent_gated_delta_rule(
        q[live][:, None], k[live][:, None], v[live][:, None], g=g[live][:, None],
        beta=beta[live][:, None], initial_state=gathered, **args)
    pool_r = pool.clone()
    pool_r.index_copy_(0, write[live].long(), gathered)

    torch.testing.assert_close(o_k[live], o_r, **tight)
    for slot in (0, 2, 3, 4):
        torch.testing.assert_close(pool_k[slot], pool_r[slot], **tight)
    assert torch.isfinite(pool_k).all(), "row 2 read its NaN slot, or a skipped row wrote"
    assert torch.equal(pool_k[3], before[3]), "the done row's state moved"
    for slot in (1, 5, 6):  # read only, read by the skipped row, named by no row
        assert torch.equal(pool_k[slot], before[slot]), f"slot {slot} changed"


def test_fused_recurrent_slot_indices_reject_arguments_that_would_lose_the_update():
    """The state pool is written in place, so each of these would silently lose or misplace an
    update: a pool `input_guard` would copy, one index tensor without the other, an index tensor of
    the wrong length, and `state_keep` without indices. Each raises before any launch."""
    N, slots = 2, 3
    q, k = torch.randn(N, 1, H, K), torch.randn(N, 1, H, K)
    v, g, beta = torch.randn(N, 1, HV, V), torch.randn(N, 1, HV), torch.rand(N, 1, HV)
    pool = torch.zeros(slots, HV, K, V)
    idx = torch.tensor([0, 1])
    args = dict(g=g, beta=beta, inplace_final_state=True)

    def run(**kw):
        kw = {"initial_state": pool, "state_read_indices": idx, "state_write_indices": idx, **kw}
        return fused_recurrent_gated_delta_rule(q, k, v, **args, **kw)

    with pytest.raises(ValueError, match="contiguous"):
        run(initial_state=torch.zeros(HV, slots, K, V).transpose(0, 1))
    with pytest.raises(ValueError, match="together"):
        run(state_write_indices=None)
    with pytest.raises(ValueError, match="state_read_indices"):
        run(state_read_indices=idx[:1])
    with pytest.raises(ValueError, match="state_keep"):
        run(state_read_indices=None, state_write_indices=None, state_keep=torch.ones(N))


def test_l2norm_and_gated_rmsnorm_match_torch():
    """`l2norm_fwd` against `_l2norm`; `rmsnorm_gated` against `GatedRMSNorm` (norm, then weight,
    then silu(gate)), on rows of the value head size."""
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(7, HV, V, generator=gen)
    y, rstd = l2norm_fwd(x)
    torch.testing.assert_close(y, _l2norm(x), **TOL)
    assert rstd.shape == x.shape[:-1] and rstd.dtype == torch.float32

    z = torch.randn(7 * HV, V, generator=gen)
    w = torch.randn(V, generator=gen) * 0.1 + 1.0
    xr = x.reshape(-1, V)
    out = rmsnorm_gated(xr, w, z, eps=1e-6, norm_before_gate=True)
    torch.testing.assert_close(out, ref_gated_rmsnorm(xr, z, w, 1e-6), **TOL)


def test_layer_norm_gate_before_norm_with_a_width_that_is_not_a_power_of_two():
    """Copilot, PR 1254: with `is_rms_norm=False` and `norm_before_gate=False` the kernel gates the
    row first and then takes its mean. A width of 96 runs in a block of 128 lanes; the 32 lanes past
    the row must not enter the mean through the gate load (`other=0.`)."""
    gen = torch.Generator().manual_seed(5)
    width = 96
    x = torch.randn(5, width, generator=gen)
    z = torch.randn(5, width, generator=gen)
    w = torch.randn(width, generator=gen) * 0.1 + 1.0
    y, mean, _ = layer_norm_fwd(x, w, None, 1e-6, z=z, group_size=width,
                                norm_before_gate=False, is_rms_norm=False)
    gated = x * torch.nn.functional.silu(z)
    mu = gated.mean(-1, keepdim=True)
    var = ((gated - mu) ** 2).mean(-1, keepdim=True)
    torch.testing.assert_close(y, (gated - mu) * torch.rsqrt(var + 1e-6) * w, **TOL)
    torch.testing.assert_close(mean, mu[:, 0], **TOL)



# ----------------------------------------------------------------- layer level: kernel branch vs torch branch
#
# `Qwen3XGatedDeltaNet.forward` takes the kernel branch only on CUDA tensors. These tests set
# `_GDN_KERNELS_ON_CPU` so the branch runs on CPU tensors under the Triton interpreter, and
# compare it with the torch branch on one layer (fp32; the output tolerance is the bf16 one,
# because on a GPU the chunk path keeps q, k and its intermediates in bf16, as upstream FLA does).

import contextlib  # noqa: E402
import copy  # noqa: E402
from types import SimpleNamespace  # noqa: E402

OUT_TOL = dict(rtol=2e-2, atol=2e-2)
STATE_TOL = dict(rtol=1e-3, atol=1e-3)
HIDDEN, BLOCK, SLOT_COUNT = 64, 128, 4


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


def _layer_and_store():
    from tnd.models.qwen3_x_moe import LinearStateStore, Qwen3XGatedDeltaNet

    cfg = SimpleNamespace(hidden_size=HIDDEN, linear_num_value_heads=HV, linear_num_key_heads=H,
                          linear_key_head_dim=K, linear_value_head_dim=V,
                          linear_conv_kernel_dim=4, rms_norm_eps=1e-6)
    torch.manual_seed(11)
    layer = Qwen3XGatedDeltaNet(cfg, layer_idx=0, state_index=0).eval()
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if name == "A_log":
                p.uniform_(-1.0, 1.0)
            elif "norm" in name:
                p.uniform_(-0.3, 0.3)
            else:
                p.normal_(std=0.15)
    store = LinearStateStore(layers=1, slots=SLOT_COUNT, conv_dim=layer.conv_dim, conv_k=4,
                             value_heads=HV, key_dim=K, value_dim=V, conv_dtype=torch.float32,
                             device="cpu", block_size=BLOCK)
    return layer, store


def _step(layer, store, rows, kernels: bool, padded: bool = False):
    """One forward. ``rows``: ``[(slot, x [n, HIDDEN], first_position, is_decode)]``, decodes
    first. Returns the layer's output ``[T, HIDDEN]``."""
    from tnd.models.qwen3_x_moe import StepRows

    x = torch.cat([r[1] for r in rows])
    lens = [r[1].shape[0] for r in rows]
    starts = [r[2] for r in rows]
    positions = torch.cat([torch.arange(s, s + n) for s, n in zip(starts, lens)])
    qsl = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)))
    bt = torch.tensor([[10 * (r[0] + 1)] for r in rows])
    nd = sum(1 for r in rows if r[3])
    store.bind(bt.numpy(), [r[0] for r in rows], starts, lens)
    rows_info = StepRows(store, positions, torch.arange(x.shape[0]), bt, qsl, nd, len(rows) - nd)
    with _branch(kernels), torch.no_grad():
        return layer(x, store, rows_info)


def _assert_same_state(a, b, slots):
    for s in slots:
        torch.testing.assert_close(a.ssm[0, s], b.ssm[0, s], **STATE_TOL)
        torch.testing.assert_close(a.conv[0, s], b.conv[0, s], **STATE_TOL)
        assert int(a.applied[0, s]) == int(b.applied[0, s])


@pytest.mark.parametrize("n_rows", [1, 2, 3])
def test_layer_decode_kernel_branch_matches_torch_branch_and_a_done_row_keeps_its_state(n_rows):
    """Decode with 1, 2 and 3 rows. Row 0 first decodes alone at position 5, then the whole batch
    decodes position 5 with row 0's same input: row 0 is `done` (its slot already holds position 5),
    so its state must not move, bit for bit. Both branches agree on every output and state."""
    layer, store_t = _layer_and_store()
    gen = torch.Generator().manual_seed(21)
    rand = lambda n: torch.randn(n, HIDDEN, generator=gen)  # noqa: E731
    _step(layer, store_t, [(s, rand(5), 0, False) for s in range(n_rows)], kernels=False)
    store_k = copy.deepcopy(store_t)
    first = rand(1)
    out_t = _step(layer, store_t, [(0, first, 5, True)], kernels=False)
    out_k = _step(layer, store_k, [(0, first, 5, True)], kernels=True)
    torch.testing.assert_close(out_k, out_t, **OUT_TOL)
    _assert_same_state(store_k, store_t, [0])

    ssm_before, conv_before = store_k.ssm[0, 0].clone(), store_k.conv[0, 0].clone()
    batch = [(0, first, 5, True)] + [(s, rand(1), 5, True) for s in range(1, n_rows)]
    out_t = _step(layer, store_t, batch, kernels=False)
    out_k = _step(layer, store_k, batch, kernels=True)
    torch.testing.assert_close(out_k, out_t, **OUT_TOL)
    assert torch.equal(store_k.ssm[0, 0], ssm_before)
    assert torch.equal(store_k.conv[0, 0], conv_before)
    _assert_same_state(store_k, store_t, range(n_rows))


@pytest.mark.parametrize("n", [1, 63, 65])
def test_layer_prompt_chunks_kernel_branch_matches_torch_branch(n):
    """A prompt chunk of 1, 63 and 65 tokens that continues a nonzero state (a 6-token prompt came
    first), then one more chunk of 3 tokens. 63 and 65 sit either side of the kernel's 64-token
    chunk. A chunk of 1 token is a prompt row here, not a decode row."""
    layer, store_t = _layer_and_store()
    gen = torch.Generator().manual_seed(31)
    rand = lambda m: torch.randn(m, HIDDEN, generator=gen)  # noqa: E731
    _step(layer, store_t, [(0, rand(6), 0, False)], kernels=False)
    store_k = copy.deepcopy(store_t)
    start = 6
    for m in (n, 3):
        x = rand(m)
        out_t = _step(layer, store_t, [(0, x, start, False)], kernels=False)
        out_k = _step(layer, store_k, [(0, x, start, False)], kernels=True)
        torch.testing.assert_close(out_k, out_t, **OUT_TOL)
        _assert_same_state(store_k, store_t, [0])
        start += m


@pytest.mark.parametrize("kernels", [True, False])
def test_layer_prompt_graph_rows_match_the_eager_rows(kernels):
    """The prompt graph's layout (`StepRows._graph_rows`, plan W2.5): a row that continues a state
    (6 tokens came first, slot 0), a fresh row (slot 1), a zero-length filler row and a pad row of
    `slot_mapping` -1 tokens that fills the bucket of 128. Outputs of the real tokens and the state
    each real slot keeps equal the two rows run eager on the torch branch. The filler and pad rows
    write only the trash slot: slots 2 and 3 do not move."""
    from tnd.models.qwen3_x_moe import StepRows

    layer, store_t = _layer_and_store()
    gen = torch.Generator().manual_seed(51)
    rand = lambda m: torch.randn(m, HIDDEN, generator=gen)  # noqa: E731
    _step(layer, store_t, [(0, rand(6), 0, False), (2, rand(9), 0, False)], kernels=False)
    store_g = copy.deepcopy(store_t)
    a, b = rand(66), rand(5)
    want = _step(layer, store_t, [(0, a, 6, False), (1, b, 0, False)], kernels=False)

    bucket = 128
    real = a.shape[0] + b.shape[0]
    x = torch.cat([a, b, rand(bucket - real)])
    positions = torch.cat([torch.arange(6, 72), torch.arange(5),
                           torch.zeros(bucket - real, dtype=torch.long)])
    slot_mapping = torch.cat([torch.arange(real), torch.full((bucket - real,), -1)])
    qsl = torch.tensor([0, 66, real, real, bucket])
    bt = torch.tensor([[10], [20], [999], [999]])
    store_g.bind(bt.numpy(), [0, 1, -1, -1], [6, 0, 0, 0], [66, 5, 0, 0])
    untouched = [(store_g.ssm[0, s].clone(), store_g.conv[0, s].clone()) for s in (2, 3)]
    rows = StepRows(store_g, positions, slot_mapping, bt, qsl, 0, 4, graph_rows=True)
    with _branch(kernels), torch.no_grad():
        got = layer(x, store_g, rows)
    torch.testing.assert_close(got[:real], want, **OUT_TOL)
    _assert_same_state(store_g, store_t, [0, 1])
    for s, (ssm, conv) in zip((2, 3), untouched):
        assert torch.equal(store_g.ssm[0, s], ssm) and torch.equal(store_g.conv[0, s], conv)


# ----------------------------------------------------------------- fused decode (plan W3.6a/b)


def test_conv_decode_update_matches_the_torch_decode_conv():
    """`conv_decode_update` against the torch decode branch of `Qwen3XGatedDeltaNet.forward`, for
    four rows: a row that continues its window, a fresh row whose slot holds NaN (it must not be
    read), a row run again (`applied == pos`: its window must not move), and a row whose write
    slot differs from its read slot. Checks q, k, v in their three blocks and every slot."""
    from tnd.kernels.gdn import conv_decode_update

    gen = torch.Generator().manual_seed(41)
    kd, vd, Kc, slots = 8, 12, 4, 6
    C = 2 * kd + vd
    pool = torch.randn(slots, C, Kc, generator=gen)
    pool[1] = float("nan")
    applied = torch.tensor([3, -1, 7, 2, -1, -1], dtype=torch.int32)
    weight = torch.randn(C, Kc, generator=gen)
    read = torch.tensor([0, 1, 2, 3])
    write = torch.tensor([0, 1, 2, 4])
    fresh = torch.tensor([1.0, 0.0, 1.0, 1.0])
    pos = torch.tensor([4, 0, 7, 3], dtype=torch.int32)
    mixed = torch.randn(5, C, generator=gen)              # one extra row: a prompt token
    n = 4

    want_pool = pool.clone()
    stored = torch.nan_to_num(pool.index_select(0, read)) * fresh[:, None, None]
    done = (applied.index_select(0, read) == pos) & (fresh > 0)
    shifted = torch.cat([stored[:, :, 1:], mixed[:n, :, None]], dim=-1)
    win = torch.where(done[:, None, None], stored, shifted)
    x = F.silu((win * weight).sum(-1))
    want_pool.index_copy_(0, write, win)

    got_pool = pool.clone()
    qkv, got_done = conv_decode_update(mixed, n, got_pool, weight, read, write, fresh, applied,
                                       pos, kd, torch.float32)
    assert got_done.tolist() == [0, 0, 1, 0]
    torch.testing.assert_close(qkv[:n * kd].view(n, kd), x[:, :kd])
    torch.testing.assert_close(qkv[n * kd:2 * n * kd].view(n, kd), x[:, kd:2 * kd])
    torch.testing.assert_close(qkv[2 * n * kd:].view(n, vd), x[:, 2 * kd:])
    for s in (0, 2, 3, 4, 5):
        torch.testing.assert_close(got_pool[s], want_pool[s], equal_nan=True)
    torch.testing.assert_close(got_pool[1], want_pool[1])  # the fresh row's window, no NaN left


def test_fused_recurrent_row_frozen_keeps_the_state_and_reads_it():
    """`row_frozen`: a frozen row's slot is stored back bit for bit and its output is the stored
    state read with its query; an unfrozen row in the same launch matches the run without the flag."""
    gen = torch.Generator().manual_seed(43)
    N, slots = 2, 3
    q = torch.randn(N, 1, H, K, generator=gen)
    k = torch.randn(N, 1, H, K, generator=gen)
    v = torch.randn(N, 1, HV, V, generator=gen)
    g = torch.randn(N, 1, HV, generator=gen)
    beta = torch.randn(N, 1, HV, generator=gen)
    A_log = torch.rand(HV, generator=gen)
    dt_bias = torch.rand(HV, generator=gen)
    pool = torch.randn(slots, HV, K, V, generator=gen) * 0.1
    idx = torch.tensor([0, 2])
    kw = dict(use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias,
              use_beta_sigmoid_in_kernel=True, scale=K ** -0.5, state_read_indices=idx,
              state_write_indices=idx, state_keep=torch.ones(N), inplace_final_state=True,
              use_qk_l2norm_in_kernel=True)

    plain = pool.clone()
    o_plain, _ = fused_recurrent_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta,
                                                  initial_state=plain, **kw)
    frozen = pool.clone()
    o_frozen, _ = fused_recurrent_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=frozen,
        row_frozen=torch.tensor([1, 0], dtype=torch.int32), **kw)

    assert torch.equal(frozen[0], pool[0])
    torch.testing.assert_close(frozen[2], plain[2])
    torch.testing.assert_close(o_frozen[1], o_plain[1])
    qn = _l2norm(q[0, 0].repeat_interleave(HV // H, dim=0)) * K ** -0.5       # [HV, K]
    want = (pool[0] * qn[..., None]).sum(dim=-2)                              # [HV, V]
    torch.testing.assert_close(o_frozen[0, 0], want, rtol=1e-4, atol=1e-4)

"""The vendored Gated DeltaNet kernels (`tnd.kernels.gdn`) against the torch path of Qwen3.5/3.6.

L1 of. Each test runs a kernel under
the Triton interpreter (``TRITON_INTERPRET=1``, CPU tensors, fp32) at small shapes and compares it
with a pure-torch reference of the same math. The reference functions are copied from
`python/tnd/models/qwen3_5_moe.py` on branch ``claude/qwen36-35b-a3b`` (`_l2norm`,
`chunk_gated_delta_rule`, the decode step of `Qwen35GatedDeltaNet.forward`, `GatedRMSNorm`).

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
        rmsnorm_gated,
    )

pytestmark = pytest.mark.skipif(bool(_WHY), reason=_WHY or "runs")

# ----------------------------------------------------------------- torch reference (qwen3_5_moe.py)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def ref_chunk_gated_delta_rule(q, k, v, g, beta, initial_state, chunk_size: int = 64):
    """`qwen3_5_moe.chunk_gated_delta_rule`: one sequence, q/k already L2-normalised, repeated to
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
    """The decode branch of `Qwen35GatedDeltaNet.forward` for one token of each row.
    ``S [N, H, Dk, Dv]``, ``q, k [N, H, Dk]`` (prepared as above), ``v [N, H, Dv]``,
    ``g, beta [N, H]``. Returns ``(out [N, H, Dv], S)``."""
    S = S * g.exp()[..., None, None]
    kv_mem = (S * k[..., None]).sum(dim=-2)
    delta = (v - kv_mem) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]
    return (S * q[..., None]).sum(dim=-2), S


def ref_gated_rmsnorm(x, gate, weight, eps):
    """`qwen3_5_moe.GatedRMSNorm.forward`."""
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

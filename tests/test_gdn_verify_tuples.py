"""Tuple verify and replay of the GDN recurrent state (`tnd.kernels.gdn.verify_tuples`).

Three tests, each calling `fused_recurrent_verify_tuples` and `replay_verify_tuples` directly on CPU
tensors, which runs the pure-torch reference (`backend="reference"`).

The Triton kernels run inside the same tests only where they can: on a CUDA GPU with Triton, or on CPU
tensors with Triton under ``TRITON_INTERPRET=1`` (the kernel pre-flight sets it). The tests then
call the kernels with ``backend="kernel"`` and compare them with the reference (kernel and reference
add in a different order, so the comparison is ``assert_close``, not bit equality). On a host with
neither (a laptop without Triton) this part does not run, and the tests pass on the reference alone.

Run: ``python3 -m pytest -q tests/test_gdn_verify_tuples.py``.
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

torch = pytest.importorskip("torch")

from tnd.kernels.gdn import verify_tuples as vt  # noqa: E402  (after the path insert)

N, T, H, HV, K, V, S = 3, 4, 2, 4, 8, 16, 6
SCALE = K ** -0.5
SENTINEL = 7.0
RTOL, ATOL = 1e-4, 1e-5


def _kernel_device():
    """The device the kernels can run on here, or None when only the reference can run."""
    if not vt.HAS_TRITON:
        return None
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else None


def _case():
    """Random inputs on CPU: ``N`` rows of ``T`` positions over a pool of ``S`` slots."""
    gen = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    return dict(
        q=rand(N, T, H, K), k=rand(N, T, H, K), v=rand(N, T, HV, V),
        g=-torch.rand(N, T, HV, generator=gen),          # a log-decay is <= 0
        beta=torch.rand(N, T, HV, generator=gen),
        ssm=0.1 * rand(S, HV, K, V),
    )


def _to(case, device):
    return {name: t.to(device) for name, t in case.items()}


def _verify(c, slots, backend, **flags):
    """Run the verify; returns ``o`` and the three tuple tensors, pre-filled with a sentinel."""
    dev = c["ssm"].device
    u = torch.full((N, T, HV, V), SENTINEL, device=dev)
    kt = torch.full((N, T, HV, K), SENTINEL, device=dev)
    gt = torch.full((N, T, HV), SENTINEL, device=dev)
    o = vt.fused_recurrent_verify_tuples(
        c["q"], c["k"], c["v"], c["g"], c["beta"], SCALE, c["ssm"], slots.to(dev), u, kt, gt,
        use_qk_l2norm_in_kernel=True, backend=backend, **flags)
    return o, u, kt, gt


def _prefix_state(c, slots, tokens):
    """The state of each row after ``tokens`` tokens: the reference recurrence run on them alone."""
    n = slice(None, tokens)
    return vt.reference_recurrence(
        c["q"][:, n], c["k"][:, n], c["v"][:, n], c["g"][:, n], c["beta"][:, n], SCALE,
        c["ssm"][slots], use_qk_l2norm_in_kernel=True)[4]


def _naive(c, slots):
    """An independent float64 delta rule, one (row, head) at a time: ``o`` and ``u`` per position."""
    c = {name: t.double() for name, t in c.items()}
    o = torch.zeros(N, T, HV, V, dtype=torch.float64)
    u = torch.zeros(N, T, HV, V, dtype=torch.float64)
    for n in range(N):
        for hv in range(HV):
            h = c["ssm"][slots[n], hv].clone()                     # [K, V]
            for t in range(T):
                q, k = c["q"][n, t, hv // (HV // H)], c["k"][n, t, hv // (HV // H)]
                q = q / torch.sqrt(q @ q + 1e-6) * SCALE
                k = k / torch.sqrt(k @ k + 1e-6)
                h = h * torch.exp(c["g"][n, t, hv])
                u[n, t, hv] = c["beta"][n, t, hv] * (c["v"][n, t, hv] - k @ h)
                h = h + torch.outer(k, u[n, t, hv])
                o[n, t, hv] = q @ h
    return o, u


def test_replay_of_steps_0_to_a_equals_the_recurrence_after_a_plus_1_tokens():
    """Replaying positions ``0..a`` gives, bit for bit, the state the recurrence holds after
    ``a + 1`` tokens, for ``a`` in {0, 1, T-1}, with one step count per request, and into a
    separate destination slot. The Triton kernels, where they can run (see the module docstring),
    must land within ``assert_close`` of the same state; on a host without them that part is not run."""
    c = _case()
    slots, rows = torch.tensor([4, 0, 2]), torch.arange(N)
    _, u, kt, gt = _verify(c, slots, "reference")
    unused = [s for s in range(S) if s not in slots.tolist()]

    for a in (0, 1, T - 1):
        pool = c["ssm"].clone()
        vt.replay_verify_tuples(pool, u, kt, gt, slots, rows, torch.full((N,), a), backend="reference")
        assert torch.equal(pool[slots], _prefix_state(c, slots, a + 1))
        assert torch.equal(pool[unused], c["ssm"][unused])

    steps, dest = torch.tensor([T - 1, 0, 1]), torch.tensor([5, 1, 3])
    pool = c["ssm"].clone()
    vt.replay_verify_tuples(pool, u, kt, gt, slots, rows, steps, dest, backend="reference")
    for i in range(N):
        assert torch.equal(pool[dest[i]], _prefix_state(c, slots, int(steps[i]) + 1)[i])
    assert torch.equal(pool[slots], c["ssm"][slots])

    device = _kernel_device()
    if device is not None:
        ck = _to(c, device)
        _, uk, ktk, gtk = _verify(ck, slots, "kernel")
        for a in (0, 1, T - 1):
            pool = ck["ssm"].clone()
            vt.replay_verify_tuples(pool, uk, ktk, gtk, slots.to(device), rows.to(device),
                                    torch.full((N,), a, device=device), backend="kernel")
            torch.testing.assert_close(pool[slots.to(device)].cpu(), _prefix_state(c, slots, a + 1),
                                       rtol=RTOL, atol=ATOL)
        pool = ck["ssm"].clone()
        vt.replay_verify_tuples(pool, uk, ktk, gtk, slots.to(device), rows.to(device),
                                steps.to(device), dest.to(device), backend="kernel")
        for i in range(N):
            torch.testing.assert_close(pool[dest[i]].cpu(),
                                       _prefix_state(c, slots, int(steps[i]) + 1)[i],
                                       rtol=RTOL, atol=ATOL)


def test_verify_leaves_ssm_unchanged_and_matches_a_float64_delta_rule():
    """Verify never writes the pool, and its output and tuples match an independent float64 delta
    rule (the gate-in-kernel and sigmoid-in-kernel forms too). Where the Triton kernel can run (see
    the module docstring) it must match the reference; on a host without it that part is not run."""
    c = _case()
    slots = torch.tensor([4, 0, 2])
    before = c["ssm"].clone()
    o, u, kt, gt = _verify(c, slots, "reference")
    assert torch.equal(c["ssm"], before)

    o_naive, u_naive = _naive(c, slots)
    torch.testing.assert_close(o.double(), o_naive, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(u.double(), u_naive, rtol=RTOL, atol=ATOL)
    assert torch.equal(gt, c["g"])
    key = c["k"] / torch.sqrt((c["k"] ** 2).sum(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(kt, key.repeat_interleave(HV // H, dim=2), rtol=RTOL, atol=ATOL)

    # The in-kernel gate and beta sigmoid give the same run as passing their results.
    a_log, dt_bias, raw_g = torch.randn(HV), torch.randn(HV), torch.randn(N, T, HV)
    raw_beta = torch.randn(N, T, HV)
    gate = -torch.exp(a_log) * torch.nn.functional.softplus(raw_g + dt_bias)
    gated = dict(c, g=raw_g, beta=raw_beta)
    o_in, u_in, _, g_in = _verify(gated, slots, "reference", use_gate_in_kernel=True, A_log=a_log,
                                  dt_bias=dt_bias, use_beta_sigmoid_in_kernel=True)
    o_out, u_out, _, g_out = _verify(dict(c, g=gate, beta=torch.sigmoid(raw_beta)), slots, "reference")
    torch.testing.assert_close(g_in, gate, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(o_in, o_out, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(u_in, u_out, rtol=RTOL, atol=ATOL)
    assert torch.equal(c["ssm"], before)

    device = _kernel_device()
    if device is not None:
        ck = _to(c, device)
        ok, uk, ktk, gtk = _verify(ck, slots, "kernel")
        assert torch.equal(ck["ssm"].cpu(), before)
        for got, want in ((ok, o), (uk, u), (ktk, kt), (gtk, gt)):
            torch.testing.assert_close(got.cpu(), want, rtol=RTOL, atol=ATOL)
        o_in_k, _, _, g_in_k = _verify(_to(gated, device), slots, "kernel", use_gate_in_kernel=True,
                                       A_log=a_log.to(device), dt_bias=dt_bias.to(device),
                                       use_beta_sigmoid_in_kernel=True)
        torch.testing.assert_close(o_in_k.cpu(), o_in, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(g_in_k.cpu(), g_in, rtol=RTOL, atol=ATOL)


def test_pad_and_out_of_range_requests_touch_nothing():
    """A verify row with slot -1 reads and writes nothing (its tuple row keeps the sentinel). A
    replay request with slot -1, a slot or destination or tuple row out of range, or a negative step
    leaves the whole pool as it was; the last slot, which index -1 would wrap to, stays untouched.
    The Triton kernels, where they can run (see the module docstring), obey the same rules; on a
    host without them that part is not run."""
    backends = [("reference", torch.device("cpu"))]
    if _kernel_device() is not None:
        backends.append(("kernel", _kernel_device()))

    for backend, device in backends:
        c = _to(_case(), device)
        before = c["ssm"].clone()
        slots = torch.tensor([4, -1, 2], device=device)
        _, u, kt, gt = _verify(c, slots, backend)
        assert torch.equal(c["ssm"], before)
        assert bool((u[1] == SENTINEL).all() and (kt[1] == SENTINEL).all() and (gt[1] == SENTINEL).all())
        assert not bool((u[0] == SENTINEL).any() or (u[2] == SENTINEL).any())

        def replay(slot, row=0, step=T - 1, dest=None):
            def one(value):
                return torch.tensor([value], device=device)
            pool = before.clone()
            vt.replay_verify_tuples(pool, u, kt, gt, one(slot), one(row), one(step),
                                    None if dest is None else one(dest), backend=backend)
            return pool

        pool = before.clone()
        vt.replay_verify_tuples(pool, u, kt, gt, slots, torch.arange(N, device=device),
                                torch.full((N,), T - 1, device=device), backend=backend)
        assert torch.equal(pool[[0, 1, 3, 5]], before[[0, 1, 3, 5]])
        assert not torch.equal(pool[4], before[4]) and not torch.equal(pool[2], before[2])

        for pad in (replay(-1), replay(S), replay(4, step=-1), replay(4, dest=-1),
                    replay(4, dest=S), replay(4, row=-1), replay(4, row=N)):
            assert torch.equal(pad, before)

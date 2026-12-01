"""Positional attention kernels over RoPE: for one family of heads, the complex amplitudes
``c_f`` (one per rope pair) that score a wanted set of offsets above a threshold (the head's
sink) and every other offset below it.

A key row carries a constant "carrier" ``v_f = sqrt(|c_f|)`` on the real part of rope pair f
(unit norm over the pairs); the query carries ``u_f = c_f / sqrt(|c_f|)`` (unit norm too).
After RoPE the score of a query at position p against a row at position j is
``A * g(p - j)``, ``g(delta) = sum_f Re(c_f * exp(i * delta * theta_f))``, ``sum_f |c_f| = 1``,
with ``A`` the carrier's norm after the key norm (the query's norm is sqrt(head_dim), which
the 1/sqrt(head_dim) score scale cancels).

`design` maximises the margin ``m`` under
  * ``g(pos) >= s + m``            the wanted offsets beat the sink,
  * ``g(neg) <= s - m``            offsets that must lose to the sink whenever they exist,
  * ``g(a) - g(b) >= 2 m``         for ``pairs`` (a, b): a wanted offset against a row that
                                   exists only together with it (softmax margin, no sink),
  * ``s >= m``                     with ``zero_rows``: rows of another carrier family, on
                                   other rope pairs, score exactly 0.
"""
from __future__ import annotations

import json
import math

import torch


def thetas(rope_dim: int, compressed: bool, cfg: dict) -> torch.Tensor:
    """The layer's RoPE frequencies (fp64), from TND's own table builder."""
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    rs = cfg.get("rope_scaling", {})
    if compressed:
        f = precompute_freqs_cis(rope_dim, 2, rs.get("original_max_position_embeddings", 65536),
                                 float(cfg.get("compress_rope_theta", 160000.0)),
                                 rs.get("factor", 16.0), rs.get("beta_fast", 32.0),
                                 rs.get("beta_slow", 1.0))
    else:
        f = precompute_freqs_cis(rope_dim, 2, 0, float(cfg.get("rope_theta", 10000.0)))
    return torch.angle(f[1]).double()


def g_of(c: torch.Tensor, th: torch.Tensor, delta) -> torch.Tensor:
    """``g(delta)`` for complex amplitudes ``c`` ``[|F|]`` on frequencies ``th``."""
    ang = torch.as_tensor(delta).double()[:, None] * th[None, :]
    return (c.real[None] * torch.cos(ang) - c.imag[None] * torch.sin(ang)).sum(1)


def rope_name(rope_dim: int, compressed: bool, cfg: dict) -> str:
    """The readable identity of a layer's RoPE table (what `thetas` reads from the config):
    the rope dim and theta, and for a compressed layer the YaRN factor, original length and
    beta range. Part of a pattern file's name, so a file is found by what defines its
    problem, not by the float bits of a recomputed table."""
    if not compressed:
        return f"rope{rope_dim}-t{float(cfg.get('rope_theta', 10000.0)):g}"
    rs = cfg.get("rope_scaling", {})
    return (f"rope{rope_dim}-t{float(cfg.get('compress_rope_theta', 160000.0)):g}"
            f"-yarn{rs.get('factor', 16.0):g}-{rs.get('original_max_position_embeddings', 65536)}"
            f"-{rs.get('beta_fast', 32.0):g}-{rs.get('beta_slow', 1.0):g}")


def load(path: str):
    """``(c, s, m)`` of a checked-in pattern file."""
    with open(path) as f:
        d = json.load(f)
    return (torch.complex(torch.tensor(d["re"], dtype=torch.float64),
                          torch.tensor(d["im"], dtype=torch.float64)), d["s"], d["m"])


def save(path: str, c: torch.Tensor, s: float, m: float, name: str) -> None:
    with open(path, "w") as f:
        json.dump({"re": c.real.tolist(), "im": c.imag.tolist(), "s": s, "m": m, "name": name}, f)


def design(th: torch.Tensor, pos, neg=(), pairs=(), zero_rows: bool = True,
           center: float | None = None, grid: int = 256, iters: int = 300):
    """``(c [|F|] complex with sum |c| = 1, s, m)``. ``center``: the phases are fixed to
    peak there (a symmetric kernel, ``c_f = p_f * exp(-i * center * theta_f)``); None frees
    them. fp64 L-BFGS from a fixed start; the magnitudes are rounded to ``1/grid`` of the
    largest and the free phases to ``2 pi / grid`` before ``s`` and ``m`` are read from the
    rounded kernel. The builder never calls this: it reads the checked-in result
    (`dummy_v4_program.Program.kernel`); the result may differ across torch versions."""
    T = torch.as_tensor(list(pos)).double()
    C = torch.as_tensor(list(neg)).double()
    PA = torch.as_tensor([p[0] for p in pairs]).double()
    PB = torch.as_tensor([p[1] for p in pairs]).double()
    n = len(th)
    mid = float(T.mean()) if center is None else center
    logit = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    dphi = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    s = torch.full((), 0.3, dtype=torch.float64, requires_grad=True)
    params = [logit, s] + ([dphi] if center is None else [])

    def amps(lg, dp):
        return torch.polar(torch.softmax(lg, 0), -mid * th + dp)

    def margins(c, sv):
        parts = [g_of(c, th, T) - sv]
        if len(C):
            parts.append(sv - g_of(c, th, C))
        if len(PA):
            parts.append((g_of(c, th, PA) - g_of(c, th, PB)) / 2)
        if zero_rows:
            parts.append(sv.reshape(1))
        return torch.cat(parts)

    for beta in (30.0, 100.0, 300.0, 1000.0):
        opt = torch.optim.LBFGS(params, max_iter=iters, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-13, tolerance_change=1e-15)

        def closure():
            opt.zero_grad()
            loss = torch.logsumexp(-beta * margins(amps(logit, dphi), s), 0) / beta
            loss.backward()
            return loss
        opt.step(closure)
    with torch.no_grad():
        p = torch.softmax(logit, 0)
        p = torch.round(p / p.max() * grid) / grid
        p = p / p.sum()
        ph = torch.round(dphi / (2 * math.pi) * grid) * (2 * math.pi / grid)
        c = torch.polar(p, -mid * th + ph)
        tmin = float(g_of(c, th, T).min())
        lo = 0.0 if zero_rows else -1.0
        if len(C):
            lo = max(lo, float(g_of(c, th, C).max()))
        sv, m = (tmin + lo) / 2, (tmin - lo) / 2
        if len(PA):
            m = min(m, float((g_of(c, th, PA) - g_of(c, th, PB)).min()) / 2)
    return c, sv, m

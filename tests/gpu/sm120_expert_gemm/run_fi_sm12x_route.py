"""The `fi-sm12x` expert route on an sm_120 card: correctness, capture, and per-layer time.

Plan: §7. Needs an sm_120 GPU and
FlashInfer >= 0.7.6 (``cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4``); random weights, no checkpoint.

1. ``correct``: `v4_moe_fi_sm12x.grouped_gemm` against the torch transcription of DeepSeek's
   expert arithmetic (``act_quant`` ue8m0 per 128 + MXFP4 weights, fp32 matmul per expert,
   TF32 off) at V4-Flash widths (E 256, top-6, w1|w3 N 4096 K 4096, w2 N 4096 K 2048) and
   a 16-expert test model's (E 16). w2 takes the engine's real input: one distinct row per pair
   (``h_flat [T*S, inter]``, `deepseek_v4_stacked_experts.py` `forward`). Activations get a
   wide scale range (each 128-block times 2^randint(-12, 12), some blocks all zero), dropped
   pairs (ids -1 and E) including one at batch 1, and experts with no pairs. Pass rule per
   output: ``|got - ref| <= 2^-8 |ref| + 1e-5 max|ref|`` (bf16 rounding of the output plus the
   MMA's summation, which the plan measured at 1.5e-6 of the largest output).
   Then the whole layer (`V4StackedExperts.forward`, both GEMMs, SwiGLU, weighted sum) on
   ``fi-sm12x``, ``tiled-fp8`` (the same arithmetic with fp32 outputs) and ``tiled`` (TND's
   sm_120 default before this route) against the fp32 layer reference.
   ``layer``: the same three layer arms with weight scales small enough that w1|w3 stays inside the
   SwiGLU clamp (``--layer-scales``), since ``correct``'s random weights saturate it.
2. ``capture``: the layer forward captured in a CUDA graph at T 1 and 64; replay equals eager.
3. ``time`` (a microbenchmark, not a verdict): one layer's forward per call, every arm in one
   CUDA graph of 8 calls with 8 routings, replayed; median of 15 repetitions with min-max.
   Arms: ``fi-sm12x`` (Triton glue), ``fi-sm12x torch glue``, ``tiled`` (the tile at every
   size), ``gemv`` (the pair-GEMV).
4. ``eager``: wall time per eager forward call (host + device, synchronised) at prefill sizes.

    python run_fi_sm12x_route.py --out route.json [--stage correct,layer,capture,time,eager]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

ROT = 8
FLASH = dict(E=256, dim=4096, inter=2048, topk=6, limit=10.0)
E16 = dict(E=16, dim=4096, inter=2048, topk=6, limit=10.0)
# the 16-expert test model's narrow build (hidden 512, expert width 640, 8 experts) and a 256-wide variant: K / 128 is
# not a multiple of 4 there, so the activation scales end in padding (`act_scale_buffer`)
NARROW640 = dict(E=8, dim=512, inter=640, topk=6, limit=10.0)
NARROW256 = dict(E=8, dim=512, inter=256, topk=6, limit=10.0)
CONFIGS = {"v4flash": FLASH, "e16": E16, "narrow640": NARROW640, "narrow256": NARROW256}


def log(*a):
    print(*a, flush=True)


def gpu_state():
    def q(args):
        try:
            return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception as e:                                  # pragma: no cover
            return f"nvidia-smi failed: {e}"
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpus": q(["--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"]),
            "apps": q(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"])}


# ---- data and reference ------------------------------------------------------------------

def make_layer(cfg, gen, dev):
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    se = V4StackedExperts(cfg["E"], cfg["dim"], cfg["inter"], swiglu_limit=cfg["limit"],
                          layout="halves").to(dev)
    for name in ("w13_packed", "w2_packed"):
        b = getattr(se, name)
        b.copy_(torch.randint(0, 256, b.shape, generator=gen, dtype=torch.uint8, device=dev))
    for name in ("w13_scale", "w2_scale"):
        b = getattr(se, name)
        b.copy_(torch.randint(118, 131, b.shape, generator=gen, dtype=torch.uint8, device=dev))
    return se


def clone_layer(se, cfg, dev):
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    c = V4StackedExperts(cfg["E"], cfg["dim"], cfg["inter"], swiglu_limit=cfg["limit"],
                         layout="halves").to(dev)
    for name in ("w13_packed", "w13_scale", "w2_packed", "w2_scale"):
        getattr(c, name).copy_(getattr(se, name))
    return c


def wide_x(T, K, gen, dev, zero_blocks=True):
    """bf16 rows whose 128-blocks span 2^-12 .. 2^12, some blocks all zero."""
    x = torch.randn(T, K, generator=gen, device=dev)
    e = torch.randint(-12, 13, (T, K // 128, 1), generator=gen, device=dev).float()
    x = x.view(T, K // 128, 128) * torch.pow(2.0, e.cpu()).to(dev)     # no run-time compiled exp2
    if zero_blocks:
        z = torch.rand(T, K // 128, 1, generator=gen, device=dev) < 0.1
        x = torch.where(z, torch.zeros_like(x), x)
    return x.view(T, K).to(torch.bfloat16)


def make_ids(T, E, S, gen, dev, drop=True):
    ids = torch.rand(T, E, generator=gen, device=dev).topk(S, dim=1).indices.to(torch.int32)
    if drop:
        ids[0, 0] = -1                                  # a dropped pair, at batch 1 too
        if T >= 2:
            ids[1, 1] = E
    return ids.contiguous()


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant(packed_e, scale_e):
    lut = _E2M1.to(packed_e.device, torch.float32)
    v = torch.stack([lut[(packed_e & 0xF).long()], lut[(packed_e >> 4).long()]], dim=-1)
    v = v.reshape(packed_e.shape[0], -1)
    s = torch.ldexp(torch.ones((), device=packed_e.device), scale_e.to(torch.int32) - 127)
    return v * s.repeat_interleave(32, dim=1)


def act_deq(x):
    from tnd.kernels.v4_grouped_moe_tiled import act_quant_ue8m0_torch
    from tnd.fp_bits import e8m0_to_float32
    q, sa = act_quant_ue8m0_torch(x, 128)
    T, K = x.shape
    return (q.float().view(T, K // 128, 128) * e8m0_to_float32(sa).view(T, K // 128, 1)).view(T, K)


def reference(x, packed, scale, ids):
    """``[T*S, N]`` fp32: act_quant(x[t(p)]) @ dequant(w[e(p)])^T; zero for a dropped pair."""
    E = packed.shape[0]
    xf = act_deq(x)
    flat = ids.reshape(-1).long()
    out = torch.zeros(flat.numel(), packed.shape[1], dtype=torch.float32, device=x.device)
    for e in torch.unique(flat).tolist():
        if not 0 <= e < E:
            continue
        sel = (flat == e).nonzero().squeeze(1)
        out[sel] = xf[sel // ids.shape[1]] @ dequant(packed[e], scale[e]).t()
    return out


def ref_layer(x, se_orig, ids, wts, inter, limit):
    T, S = ids.shape
    gu = reference(x, se_orig["w13_packed"], se_orig["w13_scale"], ids)
    gate, up = gu[:, :inter], gu[:, inter:]
    up = up.clamp(-limit, limit)
    gate = gate.clamp(max=limit)
    h = (F.silu(gate) * up).to(torch.bfloat16)
    y = reference(h, se_orig["w2_packed"], se_orig["w2_scale"], ids.reshape(-1, 1))
    return (y.view(T, S, -1) * wts.unsqueeze(-1).float()).sum(1)


def check(got, ref):
    got, ref = got.double(), ref.double()
    diff = (got - ref).abs()
    m = ref.abs().max().item()
    bound = ref.abs() * 2.0 ** -8 + 1e-5 * max(m, 1e-30)
    return {"max_abs": diff.max().item(), "max_rel_to_max": diff.max().item() / max(m, 1e-30),
            "outside_bound": int((diff > bound).sum().item()), "n": got.numel(),
            "bit_equal_frac": (got == ref).float().mean().item()}


class kernel_env:
    """Run the stack's forward on one named route (`TND_V4_MOE_KERNEL`); ``tile_all``: the
    tile at every pair count (no pair-GEMV hand-off); ``torch_glue``: fi-sm12x with its glue
    in torch (`v4_moe_fi_sm12x.layer_torch`) instead of the Triton kernels."""
    def __init__(self, name, tile_all=False, torch_glue=False):
        self.name, self.tile_all, self.torch_glue = name, tile_all, torch_glue

    def __enter__(self):
        from tnd.models import deepseek_v4_stacked_experts as se
        from tnd.kernels import v4_moe_fi_sm12x as k
        self.old = (os.environ.get("TND_V4_MOE_KERNEL"), os.environ.get("TND_V4_MOE_TILED_MIN_PAIRS"),
                    se._TILED_MIN_PAIRS, k.HAVE_TRITON)
        os.environ["TND_V4_MOE_KERNEL"] = self.name
        if self.tile_all:
            os.environ["TND_V4_MOE_TILED_MIN_PAIRS"] = "0"
            se._TILED_MIN_PAIRS = 0
        if self.torch_glue:
            k.HAVE_TRITON = False

    def __exit__(self, *a):
        from tnd.models import deepseek_v4_stacked_experts as se
        from tnd.kernels import v4_moe_fi_sm12x as k
        for key, v in zip(("TND_V4_MOE_KERNEL", "TND_V4_MOE_TILED_MIN_PAIRS"), self.old[:2]):
            if v is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = v
        se._TILED_MIN_PAIRS = self.old[2]
        k.HAVE_TRITON = self.old[3]


# ---- stages -----------------------------------------------------------------------------

def stage_correct(dev, gen, rec, configs=("v4flash", "e16")):
    from tnd.kernels import v4_moe_fi_sm12x as k
    torch.backends.cuda.matmul.allow_tf32 = False
    out = rec["correct"] = []
    for cname, cfg in ((c, CONFIGS[c]) for c in configs):
        E, dim, inter, S = cfg["E"], cfg["dim"], cfg["inter"], cfg["topk"]
        se_t = make_layer(cfg, gen, dev)
        orig = {n: getattr(se_t, n).clone() for n in ("w13_packed", "w13_scale", "w2_packed", "w2_scale")}
        b13 = k.pack_weight_scales(orig["w13_scale"])
        b2 = k.pack_weight_scales(orig["w2_scale"])
        for T in (1, 2, 32, 128, 2048):
            x = wide_x(T, dim, gen, dev)
            ids = make_ids(T, E, S, gen, dev)
            used = torch.unique(ids[(ids >= 0) & (ids < E)]).numel()
            r = {"cfg": cname, "T": T, "pairs": T * S, "experts_with_pairs": used, "E": E,
                 "dropped_pairs": int(((ids < 0) | (ids >= E)).sum())}
            got = k.grouped_gemm(x, orig["w13_packed"], b13, ids).float().reshape(T * S, -1)
            ref = reference(x, orig["w13_packed"], orig["w13_scale"], ids)
            r["w13"] = check(got, ref)
            drop = ((ids.reshape(-1) < 0) | (ids.reshape(-1) >= E)).nonzero().squeeze(1)
            r["w13_dropped_rows_zero"] = bool((got[drop] == 0).all())
            # w2 on the engine's real input: one distinct row per pair
            h = wide_x(T * S, inter, gen, dev)
            ids2 = ids.reshape(T * S, 1).contiguous()
            got2 = k.grouped_gemm(h, orig["w2_packed"], b2, ids2).float().reshape(T * S, -1)
            ref2 = reference(h, orig["w2_packed"], orig["w2_scale"], ids2)
            r["w2"] = check(got2, ref2)
            r["w2_dropped_rows_zero"] = bool((got2[drop] == 0).all())
            # whole layer: fi-sm12x, tiled-fp8 (same arithmetic, fp32 outputs), tiled (bf16 act)
            wts = torch.softmax(torch.randn(T, S, generator=gen, device=dev), dim=1)
            xl = (torch.randn(T, dim, generator=gen, device=dev) * 0.5).to(torch.bfloat16)
            lref = ref_layer(xl, orig, ids, wts, inter, cfg["limit"])
            for arm, tile_all in (("tiled-fp8", True), ("tiled", True)):
                with kernel_env(arm, tile_all):
                    r[f"layer_{arm}"] = check(se_t(xl, ids, wts), lref)
            se_f = clone_layer(se_t, cfg, dev)
            with kernel_env("fi-sm12x"):
                lf = se_f(xl, ids, wts)
            with kernel_env("fi-sm12x", torch_glue=True):
                lt = se_f(xl, ids, wts)
            r["layer_fi-sm12x"] = check(lf, lref)
            r["layer_fi-sm12x_torchglue"] = check(lt, lref)
            r["fused_vs_torchglue"] = check(lf, lt)
            del se_f
            log(json.dumps(r))
            out.append(r)
        del se_t, orig, b13, b2
        torch.cuda.empty_cache()


def stage_layer(dev, gen, rec, lo, hi):
    """The whole layer again, with weight scale bytes in [lo, hi): small enough that the w1|w3
    outputs stay inside V4's SwiGLU clamp (10) instead of saturating it, as random weights with
    scales 118-130 do (w1|w3 outputs of 8,000-16,000 in ``correct``)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    out = rec["layer"] = []
    for cname, cfg in (("v4flash", FLASH), ("e16", E16)):
        se_t = make_layer(cfg, gen, dev)
        for name in ("w13_scale", "w2_scale"):
            b = getattr(se_t, name)
            b.copy_(torch.randint(lo, hi, b.shape, generator=gen, dtype=torch.uint8, device=dev))
        orig = {n: getattr(se_t, n).clone() for n in ("w13_packed", "w13_scale", "w2_packed", "w2_scale")}
        for T in (1, 32, 128, 2048):
            S = cfg["topk"]
            ids = make_ids(T, cfg["E"], S, gen, dev)
            wts = torch.softmax(torch.randn(T, S, generator=gen, device=dev), dim=1)
            xl = torch.randn(T, cfg["dim"], generator=gen, device=dev).to(torch.bfloat16)
            gu = reference(xl, orig["w13_packed"], orig["w13_scale"], ids)
            r = {"cfg": cname, "T": T, "scales": [lo, hi], "w13_out_absmax": gu.abs().max().item(),
                 "w13_out_frac_clamped": (gu.abs() > cfg["limit"]).float().mean().item()}
            lref = ref_layer(xl, orig, ids, wts, cfg["inter"], cfg["limit"])
            for arm, tile_all in (("tiled-fp8", True), ("tiled", True)):
                with kernel_env(arm, tile_all):
                    r[f"layer_{arm}"] = check(se_t(xl, ids, wts), lref)
            se_f = clone_layer(se_t, cfg, dev)
            with kernel_env("fi-sm12x"):
                r["layer_fi-sm12x"] = check(se_f(xl, ids, wts), lref)
            with kernel_env("fi-sm12x", torch_glue=True):
                r["layer_fi-sm12x_torchglue"] = check(se_f(xl, ids, wts), lref)
            del se_f
            log(json.dumps(r))
            out.append(r)
        del se_t, orig
        torch.cuda.empty_cache()


def stage_capture(dev, gen, rec):
    out = rec["capture"] = []
    for cname, cfg in (("v4flash", FLASH), ("e16", E16)):
        se_f = make_layer(cfg, gen, dev)
        for T in (1, 64):
            x = (torch.randn(T, cfg["dim"], generator=gen, device=dev) * 0.5).to(torch.bfloat16)
            ids = make_ids(T, cfg["E"], cfg["topk"], gen, dev)
            wts = torch.softmax(torch.randn(T, cfg["topk"], generator=gen, device=dev), dim=1)
            with kernel_env("fi-sm12x"):
                eager = se_f(x, ids, wts).clone()
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    se_f(x, ids, wts)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y = se_f(x, ids, wts)
                g.replay()
                torch.cuda.synchronize()
                again = se_f(x, ids, wts)
                r = {"cfg": cname, "T": T, "replay_equals_eager": bool(torch.equal(y, eager)),
                     "eager_repeat_equal": bool(torch.equal(again, eager))}
                # a second routing through the same graph: replay must follow the new ids
                ids.copy_(make_ids(T, cfg["E"], cfg["topk"], gen, dev))
                eager2 = se_f(x, ids, wts).clone()
                g.replay()
                torch.cuda.synchronize()
                r["replay_follows_new_ids"] = bool(torch.equal(y, eager2))
            log(json.dumps(r))
            out.append(r)
        del se_f
        torch.cuda.empty_cache()


def time_graph(fns, reps, iters):
    for f in fns:
        f()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for f in fns:
            f()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    g.replay()
    torch.cuda.synchronize()
    per = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        per.append(a.elapsed_time(b) * 1000.0 / (iters * len(fns)))
    del g
    return statistics.median(per), min(per), max(per)


def stage_time(dev, gen, rec, tokens_flash, tokens_e16, reps):
    out = rec["time"] = []
    for cname, cfg, tokens in (("v4flash", FLASH, tokens_flash), ("e16", E16, tokens_e16)):
        se_t = make_layer(cfg, gen, dev)
        se_f = clone_layer(se_t, cfg, dev)
        with kernel_env("fi-sm12x"):                  # build the fi layout outside any capture
            se_f(torch.zeros(1, cfg["dim"], dtype=torch.bfloat16, device=dev),
                 torch.zeros(1, cfg["topk"], dtype=torch.int32, device=dev),
                 torch.ones(1, cfg["topk"], device=dev))
        for T in tokens:
            P = T * cfg["topk"]
            xs = [(torch.randn(T, cfg["dim"], generator=gen, device=dev) * 0.5).to(torch.bfloat16)
                  for _ in range(ROT)]
            ids = [make_ids(T, cfg["E"], cfg["topk"], gen, dev, drop=False) for _ in range(ROT)]
            wts = [torch.softmax(torch.randn(T, cfg["topk"], generator=gen, device=dev), 1)
                   for _ in range(ROT)]
            iters = 20 if P <= 1024 else (5 if P <= 16384 else 2)
            r = {"cfg": cname, "T": T, "pairs": P, "gpu_before": gpu_state(), "arms_us": {}}
            arms = [("fi-sm12x", se_f, "fi-sm12x", False, False),
                    ("fi-sm12x torch glue", se_f, "fi-sm12x", False, True),
                    ("tiled", se_t, "tiled", True, False)]
            if T <= 64:
                arms.append(("gemv", se_t, "gemv", False, False))
            for nm, layer, kern, tile_all, tg in arms:
                try:
                    with kernel_env(kern, tile_all, tg):
                        m, lo, hi = time_graph(
                            [(lambda j=j, L=layer: L(xs[j], ids[j], wts[j])) for j in range(ROT)],
                            reps, iters)
                    r["arms_us"][nm] = {"median": m, "min": lo, "max": hi,
                                        "spread_pct": 100.0 * (hi - lo) / m}
                except Exception as e:
                    r["arms_us"][nm] = {"error": repr(e)[:300]}
                torch.cuda.empty_cache()
            r["gpu_after"] = gpu_state()
            log(json.dumps({k: v for k, v in r.items() if not k.startswith("gpu_")}))
            out.append(r)
        del se_t, se_f
        torch.cuda.empty_cache()


def stage_eager(dev, gen, rec, tokens, n):
    out = rec["eager"] = []
    cfg = FLASH
    se_t = make_layer(cfg, gen, dev)
    se_f = clone_layer(se_t, cfg, dev)
    for T in tokens:
        x = (torch.randn(T, cfg["dim"], generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        ids = make_ids(T, cfg["E"], cfg["topk"], gen, dev, drop=False)
        wts = torch.softmax(torch.randn(T, cfg["topk"], generator=gen, device=dev), 1)
        r = {"cfg": "v4flash", "T": T, "pairs": T * cfg["topk"], "gpu_before": gpu_state(), "wall_ms": {}}
        for nm, layer, kern, tile_all, tg in (("fi-sm12x", se_f, "fi-sm12x", False, False),
                                              ("fi-sm12x torch glue", se_f, "fi-sm12x", False, True),
                                              ("tiled", se_t, "tiled", True, False)):
            with kernel_env(kern, tile_all, tg):
                for _ in range(2):
                    layer(x, ids, wts)
                torch.cuda.synchronize()
                ts = []
                for _ in range(n):
                    t0 = time.perf_counter()
                    layer(x, ids, wts)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e3)
            r["wall_ms"][nm] = {"median": statistics.median(ts), "min": min(ts), "max": max(ts)}
        r["gpu_after"] = gpu_state()
        log(json.dumps({k: v for k, v in r.items() if not k.startswith("gpu_")}))
        out.append(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fi_sm12x_route.json")
    ap.add_argument("--stage", default="correct,capture,time,eager")
    ap.add_argument("--tokens-flash", default="1,2,3,4,5,6,8,12,16,24,32,48,64,128,512,2048")
    ap.add_argument("--tokens-e16", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--tokens-eager", default="128,512,2048,8192")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--configs", default="v4flash,e16", help="widths of the `correct` stage")
    ap.add_argument("--layer-scales", default="115,120",
                    help="weight scale bytes [lo, hi) of the `layer` stage")
    a = ap.parse_args()
    dev = torch.device("cuda")
    import flashinfer
    rec = {"device": torch.cuda.get_device_name(), "cc": torch.cuda.get_device_capability(),
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "flashinfer": getattr(flashinfer, "__version__", "?"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu_start": gpu_state()}
    from tnd.kernels import v4_moe_fi_sm12x as k
    rec["unavailable_reason"] = k.unavailable_reason(0)
    log("unavailable_reason:", repr(rec["unavailable_reason"]))
    gen = torch.Generator(device=dev).manual_seed(0)
    stages = a.stage.split(",")

    def save():
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=1)
    if "correct" in stages:
        stage_correct(dev, gen, rec, a.configs.split(",")); save()
    if "layer" in stages:
        lo, hi = (int(v) for v in a.layer_scales.split(","))
        stage_layer(dev, gen, rec, lo, hi); save()
    if "capture" in stages:
        stage_capture(dev, gen, rec); save()
    if "time" in stages:
        stage_time(dev, gen, rec, [int(t) for t in a.tokens_flash.split(",")],
                   [int(t) for t in a.tokens_e16.split(",")], a.reps); save()
    if "eager" in stages:
        stage_eager(dev, gen, rec, [int(t) for t in a.tokens_eager.split(",")], 10); save()
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["gpu_end"] = gpu_state()
    save()
    log("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())

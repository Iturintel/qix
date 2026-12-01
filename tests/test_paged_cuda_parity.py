"""Parity: torch-free `tnd._paged_cuda` (DLPack) vs `torch.ops.tnd_paged.*` (Phase 4 / 4a).

For each op, run the SAME kernel two ways — through torch's registered op (reference)
and through the torch-free DLPack pybind module — and assert identical output. This is
a PARITY test (test == ref), not a math-correctness test: both paths call the same
launcher, so even arbitrary-but-valid inputs must agree bit-for-bit.

Run on a CUDA box after building both `libtnd_paged_cuda` (torch shim) and `_paged_cuda`:
    PYTHONPATH=build python tests/test_paged_cuda_parity.py
"""
import glob
import json
import math
import os
import sys

import torch

# Register torch.ops.tnd_paged.* (reference) by loading the torch-linked lib directly —
# avoids importing the full `tnd` package (and its dep chain) just for the ops.
_lib = os.environ.get("TND_CUDA_LIB") or next(
    iter(glob.glob("build/**/libtnd_paged_cuda.so", recursive=True)), None)
assert _lib, "set TND_CUDA_LIB or run from repo root with build/"
torch.ops.load_library(_lib)

import _paged_cuda as pc  # torch-free module (PYTHONPATH must include build/tnd)

assert torch.cuda.is_available(), "needs a GPU"
DEV = "cuda"
OPS = torch.ops.tnd_paged
STREAM = torch.cuda.current_stream().cuda_stream


def dl(t):
    return t.__dlpack__()


def report(name, a, b, exact=False):
    a = a.float() if a.is_floating_point() else a
    b = b.float() if b.is_floating_point() else b
    if exact:
        ok = torch.equal(a, b)
        diff = 0.0 if ok else (a != b).sum().item()
    else:
        diff = (a - b).abs().max().item()
        ok = diff < 1e-3
    return {"op": name, "ok": bool(ok), "diff": diff}


def mk_attn(num_seqs=4, num_heads=8, head_size=64, block_size=16,
            num_blocks=64, seq_len=48, dtype=torch.float16):
    max_blocks = (seq_len + block_size - 1) // block_size
    q = torch.randn(num_seqs, num_heads, head_size, device=DEV, dtype=dtype)
    kc = torch.randn(num_blocks, num_heads, block_size, head_size, device=DEV, dtype=dtype)
    vc = torch.randn(num_blocks, num_heads, block_size, head_size, device=DEV, dtype=dtype)
    bt = torch.randint(0, num_blocks, (num_seqs, max_blocks), device=DEV, dtype=torch.int32)
    sl = torch.full((num_seqs,), seq_len, device=DEV, dtype=torch.int32)
    scale = 1.0 / math.sqrt(head_size)
    return dict(q=q, kc=kc, vc=vc, bt=bt, sl=sl, scale=scale, block_size=block_size,
                num_seqs=num_seqs, num_heads=num_heads, head_size=head_size,
                seq_len=seq_len, max_blocks=max_blocks)


results = []


# ---- 1. paged_attention_v1 --------------------------------------------------
def t_v1():
    a = mk_attn()
    o_ref = torch.empty_like(a["q"])
    OPS.paged_attention_v1(o_ref, a["q"], a["kc"], a["vc"], a["bt"], a["sl"],
                           a["scale"], a["block_size"], None, None)
    o_test = torch.empty_like(a["q"])
    pc.paged_attention_v1(dl(o_test), dl(a["q"]), dl(a["kc"]), dl(a["vc"]),
                          dl(a["bt"]), dl(a["sl"]), a["scale"], a["block_size"],
                          STREAM, None, None)
    torch.cuda.synchronize()
    results.append(report("paged_attention_v1", o_ref, o_test))


# ---- 2. paged_attention_v2 --------------------------------------------------
def t_v2():
    a = mk_attn(head_size=128, block_size=16, seq_len=48)
    max_seq_len = a["seq_len"]
    nparts = max(1, (max_seq_len + 511) // 512)
    ns, nh, hs = a["num_seqs"], a["num_heads"], a["head_size"]
    o_ref = torch.empty_like(a["q"])
    OPS.paged_attention_v2(o_ref, a["q"], a["kc"], a["vc"], a["bt"], a["sl"],
                           a["scale"], a["block_size"], max_seq_len)
    o_test = torch.empty_like(a["q"])
    es = torch.empty(ns, nh, nparts, device=DEV, dtype=torch.float32)
    ml = torch.empty(ns, nh, nparts, device=DEV, dtype=torch.float32)
    to = torch.empty(ns, nh, nparts, hs, device=DEV, dtype=a["q"].dtype)
    pc.paged_attention_v2(dl(o_test), dl(es), dl(ml), dl(to), dl(a["q"]), dl(a["kc"]),
                          dl(a["vc"]), dl(a["bt"]), dl(a["sl"]), a["scale"],
                          a["block_size"], max_seq_len, STREAM)
    torch.cuda.synchronize()
    results.append(report("paged_attention_v2", o_ref, o_test))


# ---- 3 & 4. cascade / cascade_graph ----------------------------------------
def _cascade_common(graph):
    a = mk_attn(head_size=128, block_size=16, seq_len=48)
    ns, nh, hs = a["num_seqs"], a["num_heads"], a["head_size"]
    num_cascade = 2
    cbt = torch.randint(0, 64, (num_cascade,), device=DEV, dtype=torch.int32)
    part = 512
    max_parts = (num_cascade + (part // a["block_size"]) - 1) // (part // a["block_size"]) + 1
    o_ref = torch.empty_like(a["q"])
    if graph:
        ncb_dev = torch.tensor([num_cascade], device=DEV, dtype=torch.int32)
        OPS.paged_attention_cascade_graph(o_ref, a["q"], a["kc"], a["vc"], a["bt"],
                                          a["sl"], cbt, ncb_dev, num_cascade,
                                          a["scale"], a["block_size"])
    else:
        OPS.paged_attention_cascade(o_ref, a["q"], a["kc"], a["vc"], a["bt"], a["sl"],
                                    cbt, num_cascade, a["scale"], a["block_size"])
    o_test = torch.empty_like(a["q"])
    es = torch.zeros(ns, nh, max_parts, device=DEV, dtype=torch.float32)
    ml = torch.full((ns, nh, max_parts), -math.inf, device=DEV, dtype=torch.float32)
    to = torch.zeros(ns, nh, max_parts, hs, device=DEV, dtype=a["q"].dtype)
    if graph:
        pc.paged_attention_cascade_graph(dl(o_test), dl(es), dl(ml), dl(to), dl(a["q"]),
                                         dl(a["kc"]), dl(a["vc"]), dl(a["bt"]), dl(a["sl"]),
                                         dl(cbt), dl(ncb_dev), num_cascade, a["scale"],
                                         a["block_size"], STREAM)
        name = "paged_attention_cascade_graph"
    else:
        pc.paged_attention_cascade(dl(o_test), dl(es), dl(ml), dl(to), dl(a["q"]),
                                   dl(a["kc"]), dl(a["vc"]), dl(a["bt"]), dl(a["sl"]),
                                   dl(cbt), num_cascade, a["scale"], a["block_size"], STREAM)
        name = "paged_attention_cascade"
    torch.cuda.synchronize()
    results.append(report(name, o_ref, o_test))


# ---- 5. reshape_and_cache ---------------------------------------------------
def t_reshape():
    nt, nkv, hs, bs, nb = 12, 8, 64, 16, 64
    key = torch.randn(nt, nkv, hs, device=DEV, dtype=torch.float16)
    val = torch.randn(nt, nkv, hs, device=DEV, dtype=torch.float16)
    sm = torch.randint(0, nb * bs, (nt,), device=DEV, dtype=torch.int32)
    kc0 = torch.zeros(nb, nkv, bs, hs, device=DEV, dtype=torch.float16)
    vc0 = torch.zeros(nb, nkv, bs, hs, device=DEV, dtype=torch.float16)
    kc_ref, vc_ref = kc0.clone(), vc0.clone()
    OPS.reshape_and_cache(key, val, kc_ref, vc_ref, sm, None, None)
    kc_test, vc_test = kc0.clone(), vc0.clone()
    pc.reshape_and_cache(dl(key), dl(val), dl(kc_test), dl(vc_test), dl(sm),
                         STREAM, None, None)
    torch.cuda.synchronize()
    results.append(report("reshape_and_cache.key", kc_ref, kc_test))
    results.append(report("reshape_and_cache.val", vc_ref, vc_test))


# ---- 6. reshape_and_cache_mla ----------------------------------------------
def t_reshape_mla():
    nt, ld, bs, nb = 12, 128, 16, 64
    latent = torch.randn(nt, ld, device=DEV, dtype=torch.float16)
    sm = torch.randint(0, nb * bs, (nt,), device=DEV, dtype=torch.int32)
    lc0 = torch.zeros(nb, bs, ld, device=DEV, dtype=torch.float16)
    lc_ref = lc0.clone()
    OPS.reshape_and_cache_mla(latent, lc_ref, sm)
    lc_test = lc0.clone()
    pc.reshape_and_cache_mla(dl(latent), dl(lc_test), dl(sm), STREAM)
    torch.cuda.synchronize()
    results.append(report("reshape_and_cache_mla", lc_ref, lc_test))


# ---- 7. block_table_to_csr --------------------------------------------------
def t_csr():
    ns, mbps, page = 6, 5, 16
    bt = torch.randint(0, 128, (ns, mbps), device=DEV, dtype=torch.int32)
    sl = torch.randint(1, mbps * page, (ns,), device=DEV, dtype=torch.int32)
    ip_ref, ix_ref, lp_ref = OPS.block_table_to_csr(bt, sl, page)
    ip = torch.empty(ns + 1, device=DEV, dtype=torch.int32)
    ix = torch.empty(ns * mbps, device=DEV, dtype=torch.int32)
    lp = torch.empty(ns, device=DEV, dtype=torch.int32)
    pc.block_table_to_csr(dl(bt), dl(sl), dl(ip), dl(ix), dl(lp), page, STREAM)
    torch.cuda.synchronize()
    results.append(report("block_table_to_csr.indptr", ip_ref, ip, exact=True))
    results.append(report("block_table_to_csr.last", lp_ref, lp, exact=True))
    n = ip_ref[-1].item()
    results.append(report("block_table_to_csr.indices", ix_ref[:n], ix[:n], exact=True))


# ---- 8. fused_greedy_sample -------------------------------------------------
def t_greedy():
    bs, vocab = 8, 512
    logits = torch.randn(bs, vocab, device=DEV, dtype=torch.float16)
    bm = torch.zeros(bs, (vocab + 31) // 32, device=DEV, dtype=torch.int32)
    eos = torch.tensor([2], device=DEV, dtype=torch.int32)
    nt_ref = torch.empty(bs, device=DEV, dtype=torch.int32)
    fi_ref = torch.zeros(bs, device=DEV, dtype=torch.int32)
    OPS.fused_greedy_sample(logits, bm, eos, nt_ref, fi_ref)
    nt_t = torch.empty(bs, device=DEV, dtype=torch.int32)
    fi_t = torch.zeros(bs, device=DEV, dtype=torch.int32)
    pc.fused_greedy_sample(dl(logits), dl(bm), dl(eos), dl(nt_t), dl(fi_t), STREAM)
    torch.cuda.synchronize()
    results.append(report("fused_greedy_sample.tok", nt_ref, nt_t, exact=True))
    results.append(report("fused_greedy_sample.fin", fi_ref, fi_t, exact=True))


# ---- 9. fused_sample --------------------------------------------------------
def t_sample():
    bs, vocab = 8, 512
    logits = torch.randn(bs, vocab, device=DEV, dtype=torch.float16)
    bm = torch.zeros(bs, (vocab + 31) // 32, device=DEV, dtype=torch.int32)
    temps = torch.ones(bs, device=DEV, dtype=torch.float32)
    topks = torch.full((bs,), vocab, device=DEV, dtype=torch.int32)
    topps = torch.ones(bs, device=DEV, dtype=torch.float32)
    minps = torch.zeros(bs, device=DEV, dtype=torch.float32)
    seeds = torch.arange(bs, device=DEV, dtype=torch.int64).to(torch.uint64)
    offs = torch.zeros(bs, device=DEV, dtype=torch.uint64)
    eos = torch.tensor([2], device=DEV, dtype=torch.int32)
    nt_ref = torch.empty(bs, device=DEV, dtype=torch.int32)
    fi_ref = torch.zeros(bs, device=DEV, dtype=torch.int32)
    OPS.fused_sample(logits, bm, temps, topks, topps, minps, seeds, offs, eos, nt_ref, fi_ref)
    nt_t = torch.empty(bs, device=DEV, dtype=torch.int32)
    fi_t = torch.zeros(bs, device=DEV, dtype=torch.int32)
    pc.fused_sample(dl(logits), dl(bm), dl(temps), dl(topks), dl(topps), dl(minps),
                    dl(seeds), dl(offs), dl(eos), dl(nt_t), dl(fi_t), STREAM)
    torch.cuda.synchronize()
    results.append(report("fused_sample.tok", nt_ref, nt_t, exact=True))
    results.append(report("fused_sample.fin", fi_ref, fi_t, exact=True))


# ---- 10. fused_penalties ----------------------------------------------------
def t_penalties():
    ns, vocab, mol = 6, 512, 16
    base = torch.randn(ns, vocab, device=DEV, dtype=torch.float32)
    ot = torch.randint(0, vocab, (ns, mol), device=DEV, dtype=torch.int32)
    ol = torch.randint(1, mol, (ns,), device=DEV, dtype=torch.int32)
    rep = torch.full((ns,), 1.2, device=DEV, dtype=torch.float32)
    freq = torch.full((ns,), 0.1, device=DEV, dtype=torch.float32)
    pres = torch.full((ns,), 0.1, device=DEV, dtype=torch.float32)
    lg_ref = base.clone()
    OPS.fused_penalties(lg_ref, ot, ol, rep, freq, pres)
    lg_test = base.clone()
    pc.fused_penalties(dl(lg_test), dl(ot), dl(ol), dl(rep), dl(freq), dl(pres), STREAM)
    torch.cuda.synchronize()
    results.append(report("fused_penalties", lg_ref, lg_test))


# ---- 11. batched_sampling ---------------------------------------------------
def t_batched():
    ns, vocab = 8, 512
    probs = torch.rand(ns, vocab, device=DEV, dtype=torch.float32)
    probs = probs / probs.sum(-1, keepdim=True)
    seeds = torch.arange(ns, device=DEV, dtype=torch.int64).to(torch.uint64)
    offs = torch.zeros(ns, device=DEV, dtype=torch.uint64)
    sp_ref = OPS.batched_sampling(probs, seeds, offs)
    sp_test = torch.empty(ns, device=DEV, dtype=torch.int32)
    pc.batched_sampling(dl(probs), dl(sp_test), dl(seeds), dl(offs), STREAM)
    torch.cuda.synchronize()
    results.append(report("batched_sampling", sp_ref.to(torch.int32), sp_test, exact=True))


# ---- 12. apply_grammar_penalty ---------------------------------------------
def t_grammar():
    bs, vocab = 8, 512
    base = torch.randn(bs, vocab, device=DEV, dtype=torch.float16)
    bm = torch.randint(0, 2**31 - 1, (bs, (vocab + 31) // 32), device=DEV, dtype=torch.int32)
    lg_ref = base.clone()
    OPS.apply_grammar_penalty(lg_ref, bm)
    lg_test = base.clone()
    pc.apply_grammar_penalty(dl(lg_test), dl(bm), STREAM)
    torch.cuda.synchronize()
    results.append(report("apply_grammar_penalty", lg_ref, lg_test))


TESTS = [t_v1, t_v2, lambda: _cascade_common(False), lambda: _cascade_common(True),
         t_reshape, t_reshape_mla, t_csr, t_greedy, t_sample, t_penalties,
         t_batched, t_grammar]

for t in TESTS:
    try:
        t()
    except Exception as e:  # noqa: BLE001
        results.append({"op": getattr(t, "__name__", "cascade"), "ok": False, "error": repr(e)})

n_ok = sum(1 for r in results if r.get("ok"))
print(json.dumps({"results": results, "passed": n_ok, "total": len(results),
                  "verdict": "PASS" if n_ok == len(results) else "FAIL"}, indent=2))
sys.exit(0 if n_ok == len(results) else 1)

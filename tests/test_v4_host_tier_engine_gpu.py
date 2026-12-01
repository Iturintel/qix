"""DeepSeek-V4 host tier on the GPU, driven by the real C++ engine
(the V4 host tier).

One multi-turn workload (6 sessions x 3 turns, in rounds) runs three times through
`PagedAttentionEngine` and a toy DeepSeek-V4 on the GPU:

- ``fits``: a 64-block pool that holds every conversation, tier off. The reference.
- ``off``: a 9-block pool, tier off. Later turns recompute.
- ``tier``: the 9-block pool with `KVHostTier` attached. Evicted blocks (and window
  planes) spill to pinned host RAM and come back on a hit.

The tier must give the reference's replies token for token, with restores > 0. The
engine runs request slots and the model a slot space, as the server runs
DeepSeek-V4-Flash, so the ratio-128 softmax ring is per request slot: the tensor list
before the plan copied it by block id, which fails here with a device-side index assert
in the spill's ``index_select``. With window planes on, the planes go to the host too,
and no step may read a block whose plane is missing (``coverage_misses`` 0). One request
runs at a time (``max_num_seqs`` 1), so the arms run every prompt suffix in the same
batch shapes; the model is fp32 so a near-tie in the greedy argmax is not decided by
bf16 rounding noise.

Cases: native storage and ``TND_KV_STORAGE=model`` (MXFP4 indexer keys, FP8 pages for
the entries and the window), each with window planes off and on. Each case runs in its
own process (this file run as a script), because ``TND_KV_STORAGE`` is read at import:

    python tests/test_v4_host_tier_engine_gpu.py <planes 0|1> <out.pt>

Needs a GPU and the compiled engine in ``build/`` (its ``tnd`` copy is what the arm
imports: rebuild, or ``cmake -E copy_directory python/tnd build/tnd``, after editing
``python/tnd``). About 10 s per case on an RTX 5080, under 1 GiB of GPU memory.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_BUILD = os.environ.get("TND_BUILD_DIR") or os.path.join(os.path.dirname(_HERE), "build")

BS = 128
VOCAB = 256
SESSIONS, TURNS = 6, 3
FIRST, FOLLOW, REPLY = 300, 40, 16
SLOTS = 1                       # one request at a time: equal batch shapes in every arm
PLANES, STAGES = 24, 4          # window planes (planes arm): C++ pool, model stages
SMALL, FITS = 9, 64             # pool blocks: small forces eviction, fits never evicts

CFG = dict(
    architectures=["DeepseekV4ForCausalLM"], compress_ratios=[0, 4, 128, 4, 0],
    num_hidden_layers=4, hidden_size=128, num_attention_heads=16, head_dim=128,
    qk_rope_head_dim=64, q_lora_rank=64, o_lora_rank=16, o_groups=2, sliding_window=BS,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=16, index_head_dim=64, index_topk=16, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=128, num_hash_layers=1,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=0)


def _tokens(seed, n):
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, VOCAB, (n,), generator=g).tolist()


def run_arm(kind: str, planes: bool) -> dict:
    import numpy as np
    import torch
    from unittest import mock
    from tnd import EngineConfig, PagedAttentionEngine
    from tnd.kv_host_tier import KVHostTier, enable_on_engine, v4_pool_tensors, copied_spaces
    from tnd.model_runner import GenerationModelRunner
    from tnd.models.deepseek_v4_runner import V4ForCausalLM

    blocks = FITS if kind == "fits" else SMALL
    cfg = EngineConfig()
    cfg.cache.num_gpu_blocks = blocks
    cfg.cache.block_size = BS
    cfg.cache.enable_prefix_caching = True
    cfg.scheduler.max_num_seqs = SLOTS
    cfg.scheduler.max_num_batched_tokens = 512
    cfg.max_blocks_per_seq = 8
    engine = PagedAttentionEngine(cfg)
    core = engine._core
    core.set_request_slots(True)
    if planes:
        core.set_window_planes(PLANES, BS)

    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0", "TND_V4_MTP": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=2048,
                          dtype=torch.float32).to("cuda")
    m._kernels_calibrated = True            # no per-process kernel timing choices
    m.set_spec_slot_space(SLOTS)
    if planes:
        m.set_window_planes(PLANES, STAGES)

    class Cache:
        num_blocks, block_size, dtype = blocks, BS, torch.float32

    runner = types.SimpleNamespace(model=m, _request_slots=GenerationModelRunner._request_slots)
    tier = None
    state = {"out": None}
    sessions = [{"prompt": _tokens(100 + s, FIRST), "turn": 0} for s in range(SESSIONS)]
    replies, cached = {}, {}
    rid_of = {}
    next_rid = [1]

    def submit(s):
        rid = next_rid[0]
        next_rid[0] += 1
        rid_of[rid] = s
        engine.add_request(rid, sessions[s]["prompt"], max_new_tokens=REPLY)
        replies[(s, sessions[s]["turn"])] = []

    # Rounds: every session's turn k is queued at once, and turn k + 1 only when every
    # session has finished turn k. Six conversations of 3-4 blocks then cycle through a
    # pool of 9, so each later turn finds its prefix evicted (and, with the tier, spilled).
    for s in range(SESSIONS):
        submit(s)
    steps, done, pending = 0, 0, []
    # Everything under inference mode, as the model runner runs a step: the arenas
    # the first forward builds are inference tensors, and the step's binds and the
    # tier's copies update them in place.
    infer = torch.inference_mode()
    infer.__enter__()
    while done < SESSIONS and steps < 5000:
        batch = engine.step(state["out"])
        state["out"] = None
        steps += 1
        for rid in np.asarray(batch.get("finished_ids", [])).tolist():
            s = rid_of.pop(int(rid))
            st = sessions[s]
            st["prompt"] = st["prompt"] + replies[(s, st["turn"])]
            st["turn"] += 1
            if st["turn"] >= TURNS:
                done += 1
            else:
                st["prompt"] = st["prompt"] + _tokens(1000 * s + st["turn"], FOLLOW)
                pending.append(s)
        if not rid_of and pending:
            for s in pending:
                submit(s)
            pending.clear()
        n = int(batch["num_reqs"])
        if n == 0:
            continue
        if tier is not None:
            tier.run_step(batch)
        t = int(batch["num_tokens"])
        GenerationModelRunner._bind_request_slots(runner, batch)
        kw = {}
        if planes:
            kw["window_plane_table"] = torch.as_tensor(
                np.asarray(batch["window_plane_table"][:n]).astype(np.int32))
        seq = np.asarray(batch["seq_lens"][:n])
        qsl = np.asarray(batch["query_start_loc"][:n + 1])
        dev = "cuda"
        out = m(torch.from_numpy(np.asarray(batch["token_ids"][:t]).astype(np.int64)).to(dev),
                torch.from_numpy(np.asarray(batch["positions"][:t]).astype(np.int64)).to(dev),
                kv_cache=Cache(),
                slot_mapping=torch.from_numpy(
                    np.asarray(batch["slot_mapping"][:t]).astype(np.int64)).to(dev),
                block_table=torch.from_numpy(
                    np.asarray(batch["block_table"][:n]).astype(np.int64)).to(dev),
                query_start_loc=torch.from_numpy(qsl.astype(np.int64)).to(dev),
                num_decodes=int(batch["num_decodes"]), num_prefills=int(batch["num_prefills"]),
                max_seq_len=int(seq.max()), **kw)
        si = torch.from_numpy(np.asarray(batch["sample_indices"][:n]).astype(np.int64)).to(dev)
        tok = out[si].float().argmax(-1).cpu().numpy().astype(np.int32)
        ids = np.asarray(batch["req_ids"][:n]).astype(np.uint64).copy()
        for i, rid in enumerate(ids.tolist()):
            s = rid_of[int(rid)]
            key = (s, sessions[s]["turn"])
            if key not in cached:
                # the first row of a request: the tokens the engine did not compute
                cached[key] = int(seq[i]) - int(qsl[i + 1] - qsl[i])
            if int(seq[i]) >= len(sessions[s]["prompt"]):
                replies[key].append(int(tok[i]))
        state["out"] = {"req_ids": ids, "tokens": tok, "finished": np.zeros(n, dtype=bool)}
        if kind == "tier" and tier is None:
            # The arenas exist after the first forward; nothing is cached yet, so no
            # copy is pending when the engine learns the slot counts.
            spaces = v4_pool_tensors(None, m)
            per_block = sum(p.block_bytes() for p in spaces["blocks"])
            host = {"blocks": 4 * FITS}
            if planes:
                host["planes"] = 8
            # The lazy host tier: staging of a few rows per space (lists
            # longer than that are copied in chunks), no per-step spill bound in the
            # core, and host memory pinned on first use in small chunks, so copies
            # cross registrations.
            import tnd.kv_host_tier as kh
            kh.PIN_WHOLE_BYTES = 64 << 10   # the 1-byte coverage marks: registered whole
            kh.PIN_FIRST_CHUNK = kh.PIN_MAX_CHUNK = 2 * per_block
            tier = KVHostTier(copied_spaces(spaces), host,
                              max_copy_per_step={"blocks": 3, "planes": 1})
            assert tier.pinned_bytes() == 0
            enable_on_engine(core, tier)
            state["names"] = {k: [p.name for p in v] for k, v in spaces.items()}
            state["per_block"] = per_block
    infer.__exit__(None, None, None)
    torch.cuda.synchronize()
    res = {"kind": kind, "planes": planes, "steps": steps, "replies": replies, "cached": cached,
           "lanes": {str(k): (c.packed.format if getattr(c, "packed", None) is not None
                              else "native") for k, c in m._comps.items()},
           "window_page": getattr(m._win, "page", None) is not None,
           "hca_ring_per_request": m._comps[128].ring_of is not None}
    if tier is not None:
        res["tier_counters"] = dict(tier.counters)
        res["pinned_bytes"] = tier.pinned_bytes()
        res["reserved_bytes"] = tier.reserved_bytes()
        res["registrations"] = {sp.name: sp.lazy.counters["chunks"] for sp in tier.spaces}
        res["align"] = {sp.name: sp.lazy.align for sp in tier.spaces}
        res["host_slots"] = {sp.name: sp.host_slots for sp in tier.spaces}
        res["host"] = {k: v for k, v in core.host_tier_stats().items()} \
            if isinstance(core.host_tier_stats(), dict) else str(core.host_tier_stats())
        res["names"] = state["names"]
        res["per_block"] = state["per_block"]
        tier.close()
    if planes:
        res["plane_stats"] = core.window_plane_stats()
    del m, engine
    torch.cuda.empty_cache()
    return res



def _main(planes: bool, out: str) -> None:
    sys.path.insert(0, _BUILD if os.path.isdir(os.path.join(_BUILD, "tnd")) else
                    os.path.join(os.path.dirname(_HERE), "python"))
    import torch
    res = {k: run_arm(k, planes) for k in ("fits", "off", "tier")}
    torch.save(res, out)
    print(json.dumps({"ok": True, "out": out}))


if __name__ == "__main__":
    _main(bool(int(sys.argv[1])), sys.argv[2])
else:
    import pytest

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available", allow_module_level=True)
    if not os.path.isdir(os.path.join(_BUILD, "tnd")):
        pytest.skip("needs the compiled engine (build/tnd)", allow_module_level=True)

    def _run(storage: str, planes: int) -> dict:
        out = os.path.join(tempfile.mkdtemp(), f"{storage}{planes}.pt")
        env = dict(os.environ, TND_KV_STORAGE=storage)
        env.pop("TND_KV_STORAGE_LANES", None)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), str(planes), out],
                           env=env, capture_output=True, text=True, timeout=1200)
        if r.returncode:
            raise AssertionError(f"{storage}/planes={planes} arm failed:\n{r.stderr[-3000:]}")
        return torch.load(out, weights_only=False)

    @pytest.mark.parametrize("planes", [0, 1], ids=["blocks", "planes"])
    @pytest.mark.parametrize("storage", ["native", "model"])
    def test_tier_replies_equal_the_pool_that_fits(storage, planes):
        r = _run(storage, planes)
        fits, off, tier = r["fits"], r["off"], r["tier"]
        assert tier["hca_ring_per_request"], "the ratio-128 ring should be per request slot"
        if storage == "model":
            assert tier["lanes"] == {"4": "fp8_page", "index": "mxfp4", "128": "fp8_page"}
            assert tier["window_page"]
        else:
            assert set(tier["lanes"].values()) == {"native"}
        assert set(tier["names"]["requests"]) == {"comps[128].m", "comps[128].l", "comps[128].acc"}
        # the small pool really evicts: tier off recomputes part of the later turns
        later = lambda a: sum(v for (s, t), v in a["cached"].items() if t > 0)
        assert later(off) < later(fits)
        # the tier brings the evicted prefixes back from the host
        host = tier["host"]
        assert host["restored"] > 0 and host["spilled"] > 0
        assert later(tier) > later(off)
        assert tier["tier_counters"]["restored"] >= host["restored"]
        # no spill dropped at a per-step bound; host memory pinned with use, in
        # more than one registration (the toy fills its small host, so all of it
        # ends pinned; the page rounding of each buffer's end is the excess)
        assert host["dropped_bound"] == 0
        assert 0 < tier["pinned_bytes"] <= tier["reserved_bytes"] + (64 << 10)
        assert tier["registrations"]["blocks"] > 1, (tier["align"], tier["host_slots"])
        if planes:
            assert host["plane_restored"] > 0
            assert host["plane_restore_failed"] == 0
            assert tier["plane_stats"]["coverage_misses"] == 0
        # token for token
        assert sorted(tier["replies"]) == sorted(fits["replies"])
        bad = {k: (fits["replies"][k], tier["replies"][k]) for k in fits["replies"]
               if tier["replies"][k] != fits["replies"][k]}
        assert not bad, f"{len(bad)} replies differ: {list(bad.items())[:2]}"

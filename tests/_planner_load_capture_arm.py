"""One arm of the planner load-capture GPU check (tests/test_v4_planner_load_capture_gpu.py).

``python tests/_planner_load_capture_arm.py <eager|fail|room> <out.pt>``. A toy
DeepSeek-V4 (the one of `tests/_kv_lane_capture_arm.py`) captures its prefill, chunk
and selecting families through the graph planner (`capture_prefill_graphs(host=)`,
`capture_select_graphs(host=)`;), then runs the
same 15 teacher-forced steps with the planner's plan attached to every step, as the
model runner attaches it (`GraphPlanner.plan_step` -> `graph_family.StepPlan`).

* ``fail``: the (128 rows, context 512) chunk capture and the (batch 2, lane 128)
  selecting capture each run a host-to-device copy inside the capture, which the
  capture refuses -- the 2026-11-17 B200 failure.
* ``room``: as if the startup probe had measured the largest size of every family
  at 1 TiB and the others at 1 byte (`graph_family.NEED`), with 1 MiB of room: the
  planner refuses the largest size without attempting it and records the others.
* ``worth``: the planner's worth rule: no
  forced chunk sizes (128, 256, 512 from a 512-row budget), a 1 GiB KV pool to weigh
  bytes against, and 400 tokens in the pool at load, so the 1,024 bucket (chunks
  ending past 512) is left for serving.
* ``eager``: no graph, the reference.

The planner is started unthreaded and without CUDA events, so the plans come from the
load-time prices only and do not change during the run.
"""
from __future__ import annotations

import json
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

FAIL_CHUNK = (128, 512)
FAIL_SELECT = (2, 128)


class _NoGraphs:
    """The model runner's decode family stand-in (contexts up to `graph_ctx_limit`):
    no recording, so those steps run eager as the runner's eager fallback does."""

    def capture(self, slot, rows, warm):
        raise RuntimeError("not captured in this test")

    def drop(self, slot):
        pass


def run(mode: str, out_path: str) -> None:
    os.environ.update({
        "TND_V4_MOE_KERNEL": "mx4", "TND_V4_MOE_FORCE_MX4": "1",
        "TND_V4_PREFILL_GRAPHS": "1", "TND_V4_PREFILL_GRAPH_S_BUCKETS": "128,256",
        "TND_V4_PREFILL_GRAPH_B_BUCKETS": "1,2",
        "TND_V4_CHUNK_GRAPHS": "1", "TND_V4_CHUNK_GRAPH_ROWS": "128,256",
        "TND_V4_CHUNK_GRAPH_CTX": "512,1024",
        "TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "512,1024",
        "TND_GRAPH_POOL_SHARE": "1",
    })
    if mode == "worth":
        # the worth rule is opt-in since 2026-11-17 (`graph_family.record_all`)
        os.environ["TND_GRAPH_RECORD_ALL"] = "0"
        import logging
        logging.basicConfig(level=logging.INFO)     # the family lines are INFO
        del os.environ["TND_V4_CHUNK_GRAPH_ROWS"]
        os.environ["TND_MAX_PREFILL_TOKENS"] = "512"
    import numpy as np

    sys.path.insert(0, _HERE)
    from test_graph_planner_api import planner_module   # finds the build's _paged_core

    from tnd import graph_family as gf
    from tnd import graph_pool
    GraphPlanner = planner_module().GraphPlanner
    from tnd.models import deepseek_v4_runner as R

    vocab, bs, cols = 256, 128, 8
    cfg = dict(
        architectures=["DeepseekV4ForCausalLM"], compress_ratios=[0, 4, 128, 4, 0],
        num_hidden_layers=4, hidden_size=128, num_attention_heads=16, head_dim=128,
        qk_rope_head_dim=64, q_lora_rank=64, o_lora_rank=16, o_groups=2, sliding_window=128,
        vocab_size=vocab, rope_theta=10000, compress_rope_theta=160000,
        rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                      "beta_fast": 32, "beta_slow": 1},
        index_n_heads=16, index_head_dim=64, index_topk=16, n_routed_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=128, num_hash_layers=1,
        n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
        swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
        num_nextn_predict_layers=0)

    class Cache:
        num_blocks, block_size, dtype = 32, bs, torch.bfloat16

    dev = "cuda"
    torch.manual_seed(0)
    m = R.V4ForCausalLM(types.SimpleNamespace(**cfg), max_seq_len=4096,
                        dtype=torch.bfloat16).to(dev)
    cache = Cache()
    m._kernels_calibrated = True
    host = None

    def fwd(rows, max_seq_len):
        ids, pos, sl, qsl, bts = [], [], [], [0], []
        for blocks, start, t in rows:
            n = len(t)
            p = list(range(start, start + n))
            ids += t
            pos += p
            sl += [blocks[q // bs] * bs + q % bs for q in p]
            qsl.append(qsl[-1] + n)
            bts.append(blocks + [blocks[-1]] * (cols - len(blocks)))
        nd = sum(1 for r in rows if len(r[2]) == 1)
        if host is not None:
            raw, rows_raw = host.planner.plan_step(nd, np.asarray(qsl, dtype=np.int32),
                                                   np.asarray(pos, dtype=np.int32), max_seq_len)
            m._step_plan = gf.read_plan({"graph_plan": raw, "row_plans": rows_raw}, host)
        with torch.inference_mode():
            out = m(torch.tensor(ids, device=dev), torch.tensor(pos, device=dev),
                    kv_cache=cache, slot_mapping=torch.tensor(sl, device=dev),
                    block_table=torch.tensor(bts, dtype=torch.long, device=dev),
                    query_start_loc=torch.tensor(qsl, device=dev),
                    num_prefills=len(rows) - nd, num_decodes=nd, max_seq_len=max_seq_len)
        return out[[q - 1 for q in qsl[1:]]].float()

    fwd([([31], 0, [1])], 1)
    m.prepare_for_graph_capture([1, 2, 4])
    families = {}
    if mode == "eager":
        m._select_graphs = None
    else:
        if mode == "fail":
            run0 = R._ChunkGraphs._run
            rec0 = R._SelectGraphs._record

            def bad_run(self, model, buf, C):
                if (self.rows, C) == FAIL_CHUNK and torch.cuda.is_current_stream_capturing():
                    torch.tensor([1.0, 2.0], device="cuda")      # refused inside a capture
                return run0(self, model, buf, C)

            def bad_record(self, model, key, buf, kmax):
                if key[:2] == FAIL_SELECT:
                    g = torch.cuda.CUDAGraph()
                    with R.graph_capture(g, pool=self._pool, stream=self._stream):
                        torch.tensor([1.0], device="cuda")
                return rec0(self, model, key, buf, kmax)

            R._ChunkGraphs._run = bad_run
            R._SelectGraphs._record = bad_record
        host = gf.PlannerHost(GraphPlanner(), 8)
        host.room = lambda: (1 << 20) if mode == "room" else (1 << 40)
        if mode == "worth":
            host.kv_bytes = lambda: 1 << 30
            host.reach_tokens = lambda: 400
        if mode == "room":
            for C in (512, 1024):
                gf.NEED[f"chunk context {C}"] = {256: 1 << 40, 128: 1}
            for w in (128, 256):
                gf.NEED[f"decode lane width {w}"] = {4: 1 << 40, 2: 1, 1: 1}
        host.add_family(_NoGraphs(), "decode graphs", "decode", m.graph_ctx_limit, 1, 8,
                        adapt=False)
        with torch.inference_mode():
            m.capture_prefill_graphs(host=host)
            m.capture_select_graphs(host=host)
        host.planner.set_adapt(False)
        host.planner.start(threaded=False)
        for fam, name in sorted(host.names.items()):
            if fam == 0:
                continue
            got = sorted(host.planner.slot_rows(fam, s) for s in range(64)
                         if host.planner.slot_rows(fam, s))
            families[name] = got
        for n in (2, 4):
            families[f"_plan_select_{n}"] = {}
            for fam, lane in m._select_graphs.lanes.items():
                route, slots, rec_up, _, _ = host.planner.plan(fam, n)
                families[f"_plan_select_{n}"][lane.kmax] = (
                    route, [host.planner.slot_rows(fam, s) for s in slots])
        families["_plan_chunk_128"] = {}
        for fam, f in m._chunk_graphs.families.items():
            route, slots, rec_up, _, _ = host.planner.plan(fam, 128)
            families["_plan_chunk_128"][f.C] = (
                route, [host.planner.slot_rows(fam, s) for s in slots])

    def dec_graph(rows):
        return [int(x) for x in fwd(rows, max(r[1] + 1 for r in rows)).argmax(-1)]

    g = torch.Generator().manual_seed(1)

    def rand(n):
        return torch.randint(0, vocab, (n,), generator=g).tolist()

    A, B, C, D, E = [1], [2, 3], [4, 5, 6, 7, 12], [8, 9], [10, 11]
    seq = {"A": rand(20), "B": rand(200), "C": rand(512), "D": rand(100), "E": rand(150)}
    logits, toks = [], {k: [] for k in seq}
    fg = torch.Generator().manual_seed(2)

    def take(name, lg):
        toks[name].append(int(lg.argmax()))
        seq[name].append(int(torch.randint(0, vocab, (1,), generator=fg)))

    lg = fwd([(B, 0, seq["B"]), (C, 0, seq["C"][:256])], 256)
    logits.append(lg)
    take("B", lg[0])
    lg = fwd([(A, 0, seq["A"])], 20)
    logits.append(lg)
    take("A", lg[0])
    lg = fwd([(B, 200, [seq["B"][-1]]), (C, 256, seq["C"][256:384])], 384)
    logits.append(lg)
    take("B", lg[0])
    lg = fwd([(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, 384, seq["C"][384:512])], 512)
    logits.append(lg)
    take("B", lg[0]); take("C", lg[1])
    for _ in range(3):
        t = dec_graph([(A, len(seq["A"]) - 1, [seq["A"][-1]])])
        toks["A"].append(t[0])
        seq["A"].append(int(torch.randint(0, vocab, (1,), generator=fg)))
        lg = fwd([(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, len(seq["C"]) - 1, [seq["C"][-1]])],
                 len(seq["C"]))
        logits.append(lg)
        take("B", lg[0]); take("C", lg[1])
    lg = fwd([(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, len(seq["C"]) - 1, [seq["C"][-1]]),
              (D, 0, seq["D"])], len(seq["C"]))
    logits.append(lg)
    take("B", lg[0]); take("C", lg[1]); take("D", lg[2])
    lg = fwd([(E, 0, seq["E"])], 150)
    logits.append(lg)
    take("E", lg[0])
    for _ in range(6):
        t = dec_graph([(A, len(seq["A"]) - 1, [seq["A"][-1]])])
        toks["A"].append(t[0])
        seq["A"].append(int(torch.randint(0, vocab, (1,), generator=fg)))
        rows = [(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, len(seq["C"]) - 1, [seq["C"][-1]]),
                (D, len(seq["D"]) - 1, [seq["D"][-1]]), (E, len(seq["E"]) - 1, [seq["E"][-1]])]
        lg = fwd(rows, max(r[1] + 1 for r in rows))
        logits.append(lg)
        for name, row in zip("BCDE", lg):
            take(name, row)

    res = {
        "tokens": toks,
        "logits": [x.cpu() for x in logits],
        "replays": {} if mode == "eager" else {"prefill": m._pf_graphs.replays,
                                               "chunk": m._chunk_graphs.replays,
                                               "select": m._select_graphs.replays},
        "families": families,
        "select_keys": [] if mode == "eager" else sorted(k[:2] for k in m._select_graphs._graphs),
        "select_failed": [] if mode == "eager" else sorted(k[:2] for k in m._select_graphs.failed),
        "chunk_rows": () if mode == "eager" else m._chunk_graphs.rows,
        "chunk_replays_by_rows": {} if mode == "eager" else {
            r: mm.replays for r, mm in m._chunk_graphs._by_rows.items()},
        "poison": list(gf.POISON),
        "pools": graph_pool.summary(),
    }
    torch.save(res, out_path)


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    run(mode, out)
    print(json.dumps({"ok": True, "mode": mode, "out": out}))

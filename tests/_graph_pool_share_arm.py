"""One arm of the shared-graph-pool GPU check (tests/test_graph_pool_share_gpu.py).

Run as a script: ``python tests/_graph_pool_share_arm.py <v4|v4eager|dense> <out.pt>``, with
``TND_GRAPH_POOL_SHARE`` set by the caller. Each arm runs in its own process, so the
caching allocator starts empty and the reserved-memory numbers of the two arms compare.

``v4``: a toy DeepSeek-V4 (dims large enough for the Triton kernels' 16-row tiles on
sm_120) with all four shared families captured the way `GenerationModelRunner`
captures them, in its order: the decode `CUDAGraphRunner` (contexts up to
`graph_ctx_limit`), then the prefill (B, S) graphs and the chunk graphs
(`capture_prefill_graphs`), then the selecting decode graphs (`capture_select_graphs`).
Then 15 teacher-forced steps that replay every family and mix them inside one
forward (a prompt beside selecting decode rows, a chunk 2+ beside one). ``v4eager``
runs the same steps with no graph, as the reference.

``dense``: TinyLlama-1.1B through `tnd.LLM` (decode `CUDAGraphRunner` only), greedy.

The output file holds the argmax tokens, every step's logits (v4), the replay counts
per family and the allocator's reserved / allocated bytes after the captures.
"""
from __future__ import annotations

import json
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

GIB = 2 ** 30


def _mem():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return {"reserved": torch.cuda.memory_reserved(), "allocated": torch.cuda.memory_allocated()}


def run_v4(out_path: str, eager: bool = False) -> None:
    os.environ.update({
        "TND_V4_MOE_KERNEL": "mx4", "TND_V4_MOE_FORCE_MX4": "1",
        "TND_V4_PREFILL_GRAPHS": "1", "TND_V4_PREFILL_GRAPH_S_BUCKETS": "128,256",
        "TND_V4_PREFILL_GRAPH_B_BUCKETS": "1,2",
        "TND_V4_CHUNK_GRAPHS": "1", "TND_V4_CHUNK_GRAPH_ROWS": "128",
        "TND_V4_CHUNK_GRAPH_CTX": "512,1024",
        "TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "512,1024",
    })
    from tnd import graph_pool
    from tnd.cuda_graph import CUDAGraphRunner
    from tnd.models.deepseek_v4_runner import V4ForCausalLM

    vocab, bs, cols = 256, 128, 8
    cfg = dict(
        architectures=["DeepseekV4ForCausalLM"], compress_ratios=[0, 4, 128, 4, 0],
        num_hidden_layers=4, hidden_size=128, num_attention_heads=16, head_dim=64,
        qk_rope_head_dim=16, q_lora_rank=64, o_lora_rank=16, o_groups=2, sliding_window=128,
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
    m = V4ForCausalLM(types.SimpleNamespace(**cfg), max_seq_len=4096,
                      dtype=torch.bfloat16).to(dev)
    cache = Cache()

    def fwd(rows, max_seq_len):
        """One step through `forward`; ``rows`` = [(blocks, start, tokens)]. Returns
        the last row's logits per sequence, as the model runner samples them."""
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
        with torch.inference_mode():
            out = m(torch.tensor(ids, device=dev), torch.tensor(pos, device=dev),
                    kv_cache=cache, slot_mapping=torch.tensor(sl, device=dev),
                    # int64, as the decode runner's capture left `_bt_like`: the
                    # prefill graphs' static block table takes that dtype
                    block_table=torch.tensor(bts, dtype=torch.long, device=dev),
                    query_start_loc=torch.tensor(qsl, device=dev),
                    num_prefills=len(rows) - nd, num_decodes=nd, max_seq_len=max_seq_len)
        return out[[q - 1 for q in qsl[1:]]].float()

    # bind the arenas and the block-table shape, as the runner's decode warm-up does
    fwd([([31], 0, [1])], 1)
    buckets = [1, 2, 4]
    m.prepare_for_graph_capture(buckets)
    mem0 = _mem()
    runner = None
    if eager:
        # the reference arm: no graph at all, every step on the eager roads
        m._select_graphs = None
        mem_dec = mem_pf = mem_all = mem0
    else:
        runner = CUDAGraphRunner(model=m, kv_cache=cache, max_batch_size=4,
                                 max_blocks_per_seq=cols, vocab_size=vocab, device=dev,
                                 buckets=tuple(buckets))
        with torch.inference_mode():
            runner.capture_all()
        mem_dec = _mem()
        with torch.inference_mode():
            m.capture_prefill_graphs()
        mem_pf = _mem()
        with torch.inference_mode():
            m.capture_select_graphs()
        mem_all = _mem()
        assert m._pf_graphs is not None and m._chunk_graphs is not None
        assert m._select_graphs._graphs

    import numpy as np

    def dec_graph(rows):
        """Decode rows (context <= graph_ctx_limit) through the runner's decode graph
        (the eager arm: through `forward`)."""
        n = len(rows)
        if runner is None:
            return [int(x) for x in fwd(rows, max(r[1] + 1 for r in rows)).argmax(-1)]
        tok = np.array([r[2][0] for r in rows], dtype=np.int32)
        pos = np.array([r[1] for r in rows], dtype=np.int32)
        sl = np.array([r[0][r[1] // bs] * bs + r[1] % bs for r in rows], dtype=np.int32)
        bt = np.array([r[0] + [r[0][-1]] * (cols - len(r[0])) for r in rows], dtype=np.int32)
        seq = np.array([r[1] + 1 for r in rows], dtype=np.int32)
        qsl = np.arange(n + 1, dtype=np.int32)
        with torch.inference_mode():
            # every bit set: no token masked (the engine's default bitmask)
            masks = np.full((n, (vocab + 31) // 32), -1, dtype=np.int32)
            t, _ = runner.run(tok, pos, sl, bt, seq, qsl, np.arange(n, dtype=np.int32), masks)
        return t.clone().tolist()

    g = torch.Generator().manual_seed(1)

    def rand(n):
        return torch.randint(0, vocab, (n,), generator=g).tolist()

    # sequences: A a 20-token prompt (then the decode graph); B a 200-token prompt; C a
    # 512-token prompt in three chunks (256 on the prefill graph, then two 128-row
    # chunks 2+); D and E prompts that join later, D beside decode rows
    A, B, C, D, E = [1], [2, 3], [4, 5, 6, 7, 12], [8, 9], [10, 11]
    seq = {"A": rand(20), "B": rand(200), "C": rand(512), "D": rand(100), "E": rand(150)}
    logits, toks = [], {k: [] for k in seq}

    # TEACHER-FORCED: the next input is a fixed token, the same in every arm, and the
    # argmax is only recorded. The V4 prefill kernels are not bitwise deterministic on
    # this GPU (two runs of one arm differ by up to 0.016 in a logit), so a greedy feed
    # can take a different branch at a near-tie in either arm; a fixed feed keeps the
    # two arms on the same inputs, and the logits compare within the noise.
    fg = torch.Generator().manual_seed(2)

    def take(name, lg):
        toks[name].append(int(lg.argmax()))
        seq[name].append(int(torch.randint(0, vocab, (1,), generator=fg)))

    # step 1: B's prompt and C's first chunk -> one (2, 256) prefill replay; C's
    # logits are mid-prompt, not sampled
    lg = fwd([(B, 0, seq["B"]), (C, 0, seq["C"][:256])], 256)
    logits.append(lg)
    take("B", lg[0])
    # step 2: A's prompt alone (a (1, 128) replay)
    lg = fwd([(A, 0, seq["A"])], 20)
    logits.append(lg)
    take("A", lg[0])
    # step 3: C's chunk 2 (rows 256-383) beside B's selecting decode row. The first
    # chunk 2+ of a process runs eager once (the reserve check).
    lg = fwd([(B, 200, [seq["B"][-1]]), (C, 256, seq["C"][256:384])], 384)
    logits.append(lg)
    take("B", lg[0])
    # step 4: C's chunk 3 (rows 384-511) beside B's selecting decode row: a chunk-graph
    # replay, then a selecting replay, in one forward
    lg = fwd([(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, 384, seq["C"][384:512])], 512)
    logits.append(lg)
    take("B", lg[0]); take("C", lg[1])
    # steps 5-7: A on the decode graph, then B and C on the selecting graph
    for _ in range(3):
        t = dec_graph([(A, len(seq["A"]) - 1, [seq["A"][-1]])])
        toks["A"].append(t[0])
        seq["A"].append(int(torch.randint(0, vocab, (1,), generator=fg)))
        lg = fwd([(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, len(seq["C"]) - 1, [seq["C"][-1]])],
                 len(seq["C"]))
        logits.append(lg)
        take("B", lg[0]); take("C", lg[1])
    # step 8: D's prompt beside B's and C's selecting decode rows (prefill graph, then
    # selecting graph, in one forward)
    lg = fwd([(B, len(seq["B"]) - 1, [seq["B"][-1]]), (C, len(seq["C"]) - 1, [seq["C"][-1]]),
              (D, 0, seq["D"])], len(seq["C"]))
    logits.append(lg)
    take("B", lg[0]); take("C", lg[1]); take("D", lg[2])
    # step 9: E's prompt alone, then steps 10-15: all four long sequences decode on the
    # selecting graph, A on the decode graph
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

    # ALIAS PROBE, after the run (it writes through stale static inputs, so nothing is
    # read afterwards): does replaying the other families overwrite a prefill graph's
    # output buffer? With one shared pool it can (that output may sit in blocks a
    # decode capture freed), which is why every family copies its output out before
    # the next replay. With a pool per family it cannot.
    alias = None
    if runner is not None:
        with torch.inference_mode():
            outs = {k: b["logits"] for k, b in m._pf_graphs._buf.items()}
            snap = {k: v.clone() for k, v in outs.items()}
            for gr in list(runner._graphs.values()) + list(m._select_graphs._graphs.values()):
                gr.replay()
            torch.cuda.synchronize()
            alias = sum(int(not torch.equal(outs[k], snap[k])) for k in outs)

    from tnd.graph_fit import GRAPH_HITS
    res = {
        "graph_hits": GRAPH_HITS.summary(),
        "tokens": toks,
        "logits": [x.cpu() for x in logits],
        "replays": {} if eager else {"prefill": m._pf_graphs.replays,
                                     "chunk": m._chunk_graphs.replays,
                                     "select": m._select_graphs.replays},
        "mem": {"before": mem0, "after_decode": mem_dec, "after_prefill_chunk": mem_pf,
                "after_select": mem_all},
        "pools": graph_pool.REGISTRY.families(),
        "share": graph_pool.share_enabled(),
        "gpu": torch.cuda.get_device_name(),
        "prefill_outputs_overwritten": alias,
    }
    torch.save(res, out_path)


def run_dense(out_path: str) -> None:
    """TinyLlama through `tnd.LLM`. The per-step token cap (96) is below the six
    prompts' total, so prompts are admitted over several steps beside decode rows:
    mixed steps, which take the overlap split (`_forward_overlap`) when it is on."""
    from tnd import LLM, SamplingParams
    from tnd import graph_pool
    llm = LLM("TinyLlama/TinyLlama-1.1B-Chat-v1.0", dtype="float16", device="cuda",
              num_gpu_blocks=256, block_size=16, max_num_seqs=8, max_num_batched_tokens=96)
    mem = _mem()
    runner = llm.runner
    counts = {"overlap_steps": 0, "decode_graph_replays": 0}
    ovl = runner._forward_overlap

    def counted_overlap(*a, **k):
        counts["overlap_steps"] += 1
        return ovl(*a, **k)

    runner._forward_overlap = counted_overlap
    gr = runner._graph_runner
    if gr is not None:
        run = gr.run

        def counted_run(*a, **k):
            counts["decode_graph_replays"] += 1
            return run(*a, **k)

        gr.run = counted_run
    prompts = [f"<|user|>\nWrite a short note about the number {i}.</s>\n<|assistant|>\n"
               for i in range(6)]
    params = SamplingParams(temperature=0, max_new_tokens=48)
    outs = llm.generate_with_details(prompts, params)
    torch.save({"tokens": [list(o.output_tokens) for o in outs], "texts": [o.text for o in outs],
                "mem": {"after_load": mem}, "counts": counts,
                "captured_buckets": list(gr.captured_buckets) if gr is not None else [],
                "pools": graph_pool.REGISTRY.families(), "share": graph_pool.share_enabled(),
                "gpu": torch.cuda.get_device_name()}, out_path)


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    {"v4": run_v4, "v4eager": lambda o: run_v4(o, eager=True), "dense": run_dense}[kind](out)
    print(json.dumps({"ok": True, "kind": kind, "out": out}))

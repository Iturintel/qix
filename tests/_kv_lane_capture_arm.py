"""One arm of the KV-lane capture check (tests/test_v4_kv_lane_capture_gpu.py).

``python tests/_kv_lane_capture_arm.py <graphs|eager> <out.pt>`` with
``TND_KV_STORAGE`` / ``TND_KV_STORAGE_LANES`` set by the caller. A toy DeepSeek-V4
captures its prefill, chunk and selecting families (`capture_prefill_graphs`,
`capture_select_graphs`) and runs the shared-pool arm's 15 teacher-forced steps,
which replay every family; ``eager`` runs the same steps with no graph. The steps
are those of `tests/_graph_pool_share_arm.py` (copied, minus the decode runner).
"""
from __future__ import annotations

import json
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402


def run_v4(out_path: str, eager: bool = False) -> None:
    """The shared-pool arm's toy V4 and steps, without the model runner's decode
    `CUDAGraphRunner` (it needs TND's CUDA library): the prefill, chunk and selecting
    families only. Head width 128 with 64 RoPE dims, so the window's fp8 kernels see
    whole 64-value scale groups."""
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
    m = V4ForCausalLM(types.SimpleNamespace(**cfg), max_seq_len=4096,
                      dtype=torch.bfloat16).to(dev)
    cache = Cache()
    # No load-time kernel timings: the mHC / attention / dense choices they make
    # differ from process to process on a noisy GPU, and the arms are compared bitwise
    m._kernels_calibrated = True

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
    runner = None
    capture_mem = {}
    if eager:
        m._select_graphs = None
    else:
        # the bytes each capture call takes from the allocator: the peak of allocated
        # bytes during the call above what was allocated before it (exact bytes, so a
        # packed arm's capture is compared with the native arm's to the byte;
        #), and the reserved growth (segments)
        def _mem(fn):
            torch.cuda.synchronize()
            a0, r0 = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            return {"peak_alloc": torch.cuda.max_memory_allocated() - a0,
                    "reserved": torch.cuda.memory_reserved() - r0}
        with torch.inference_mode():
            capture_mem["prefill_chunk"] = _mem(m.capture_prefill_graphs)
            capture_mem["select"] = _mem(m.capture_select_graphs)
        assert m._pf_graphs is not None and m._chunk_graphs is not None
        assert m._select_graphs._graphs
    mem0 = mem_dec = mem_pf = mem_all = None

    import numpy as np

    def dec_graph(rows):
        """Short-context decode rows through `forward` (the decode family is the model
        runner's, not captured here)."""
        return [int(x) for x in fwd(rows, max(r[1] + 1 for r in rows)).argmax(-1)]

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

    from tnd.graph_fit import GRAPH_HITS
    from tnd.kv_storage import FUSED_STORES, UNPACKS
    res = {
        "tokens": toks,
        "logits": [x.cpu() for x in logits],
        "replays": {} if eager else {"prefill": m._pf_graphs.replays,
                                     "chunk": m._chunk_graphs.replays,
                                     "select": m._select_graphs.replays},
        "lanes": {k: (getattr(c, "packed", None).format if getattr(c, "packed", None) is not None
                      else "native") for k, c in m._comps.items()},
        "window_page": getattr(m._win, "page", None) is not None,
        "unpacks": {"/".join(k): v for k, v in UNPACKS.items()},
        "fused_stores": {"/".join(k): v for k, v in FUSED_STORES.items()},
        "capture_mem": capture_mem,
    }
    torch.save(res, out_path)


if __name__ == "__main__":
    kind, out = sys.argv[1], sys.argv[2]
    run_v4(out, eager=(kind == "eager"))
    print(json.dumps({"ok": True, "kind": kind, "out": out}))

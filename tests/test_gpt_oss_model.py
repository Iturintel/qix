"""`TndGptOssForCausalLM` against Hugging Face's own `GptOssForCausalLM`, on a CPU.

Step G1a's gate (the Hopper gpt-oss / Qwen3-MoE work):
a tiny random-weight model equals a torch reference. The reference is HF's eager implementation,
not a second copy of TND's arithmetic, so a shared mistake cannot pass. It covers what gpt-oss adds
to a Llama: the attention sink, the sliding window on the even layers, YaRN with `truncate: false`,
biased q/k/v/o, the top-k router and the MXFP4 experts with the clamped SwiGLU.

The experts are random MXFP4 blocks and E8M0 scales; HF gets their dequantized fp32 form, laid out
as HF stores it (`gate_up_proj [E, H, 2I]`, gate and up interleaved on the last axis), and TND gets
the packed bytes through `GptOssMxFp4Experts.load`, which de-interleaves them. The window is 4
tokens and the page 4 slots, so every case crosses both a window edge and a page edge.

CPU only. Skips when transformers has no `GptOssForCausalLM` (it arrived in transformers 4.55).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "GptOssForCausalLM"):
    pytest.skip("this transformers has no GptOssForCausalLM", allow_module_level=True)

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.models.deepseek_v4_quant import dequant_mxfp4  # noqa: E402
from tnd.models.gpt_oss import TndGptOssForCausalLM, window_left_of  # noqa: E402

HIDDEN, INTER, HEADS, KV_HEADS, HEAD_DIM = 64, 64, 4, 2, 16
LAYERS, EXPERTS, TOP_K, VOCAB, WINDOW, PAGE = 2, 4, 2, 96, 4, 4


def hf_config(layers=LAYERS, window=WINDOW, vocab=VOCAB):
    cfg = transformers.GptOssConfig(
        vocab_size=vocab, hidden_size=HIDDEN, intermediate_size=INTER, head_dim=HEAD_DIM,
        num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, num_hidden_layers=layers,
        num_local_experts=EXPERTS, num_experts_per_tok=TOP_K, sliding_window=window,
        max_position_embeddings=131072, rms_norm_eps=1e-5, attention_bias=True,
        tie_word_embeddings=False,
        # gpt-oss's own rope, verbatim. With head_dim 16 the YaRN ramp runs from dimension
        # 2.02 to 4.35; `truncate: false` keeps those bounds and truncation would make them
        # 2 and 5, so a rope that ignored the key fails this test.
        rope_parameters={"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0,
                         "truncate": False, "original_max_position_embeddings": 4096,
                         "rope_theta": 150000.0},
    )
    cfg._attn_implementation = "eager"
    return cfg


def random_experts(gen):
    """One layer's six checkpoint tensors: MXFP4 blocks `[E, N, K/32, 16]`, E8M0 scales, biases."""
    def stack(n, k):
        blocks = torch.randint(0, 256, (EXPERTS, n, k // 32, 16), dtype=torch.uint8, generator=gen)
        scales = torch.randint(120, 125, (EXPERTS, n, k // 32), dtype=torch.uint8, generator=gen)
        return blocks, scales, torch.randn(EXPERTS, n, generator=gen) * 0.1
    gu_b, gu_s, gu_bias = stack(2 * INTER, HIDDEN)
    dn_b, dn_s, dn_bias = stack(HIDDEN, INTER)
    return dict(gate_up_blocks=gu_b, gate_up_scales=gu_s, gate_up_bias=gu_bias,
                down_blocks=dn_b, down_scales=dn_s, down_bias=dn_bias)


def dense(blocks, scales):
    """`[E, N, K/32, 16]` + `[E, N, K/32]` -> `[E, N, K]` fp32."""
    flat = blocks.reshape(blocks.shape[0], blocks.shape[1], -1)
    return torch.stack([dequant_mxfp4(flat[e], scales[e], block=32, out_dtype=torch.float32)
                        for e in range(flat.shape[0])])


def build_models(layers=LAYERS, window=WINDOW, vocab=VOCAB, prepare=None):
    """``prepare(hf)`` edits HF's weights before TND copies them (the long-range test
    plants a recall direction there)."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    cfg = hf_config(layers, window, vocab)
    hf = transformers.GptOssForCausalLM(cfg).float().eval()
    experts = [random_experts(gen) for _ in range(layers)]
    with torch.no_grad():
        for i, layer in enumerate(hf.model.layers):
            layer.self_attn.sinks.normal_(generator=gen)
            for lin in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                        layer.self_attn.o_proj):
                lin.bias.normal_(std=0.1, generator=gen)
            layer.mlp.router.bias.normal_(std=0.1, generator=gen)
            x = experts[i]
            # HF multiplies `hidden @ gate_up_proj[e]`, so it stores W^T; the checkpoint rows
            # (gate, up, gate, up, ...) become HF's interleaved last axis.
            layer.mlp.experts.gate_up_proj.copy_(dense(x["gate_up_blocks"], x["gate_up_scales"]).transpose(1, 2))
            layer.mlp.experts.gate_up_proj_bias.copy_(x["gate_up_bias"])
            layer.mlp.experts.down_proj.copy_(dense(x["down_blocks"], x["down_scales"]).transpose(1, 2))
            layer.mlp.experts.down_proj_bias.copy_(x["down_bias"])
        if prepare is not None:
            prepare(hf)

    tnd = TndGptOssForCausalLM(cfg).float().eval()
    sd = hf.state_dict()
    with torch.no_grad():
        tnd.embed_tokens.weight.copy_(sd["model.embed_tokens.weight"])
        tnd.norm.weight.copy_(sd["model.norm.weight"])
        tnd.lm_head.weight.copy_(sd["lm_head.weight"])
        for i, layer in enumerate(tnd.layers):
            p = f"model.layers.{i}."
            attn = layer.self_attn
            w = [sd[p + f"self_attn.{n}_proj.weight"] for n in "qkv"]
            b = [sd[p + f"self_attn.{n}_proj.bias"] for n in "qkv"]
            if attn.qkv_fused:
                attn.qkv_proj.weight.copy_(torch.cat(w))
                attn.qkv_proj.bias.copy_(torch.cat(b))
            else:
                for proj, wi, bi in zip((attn.q_proj, attn.k_proj, attn.v_proj), w, b):
                    proj.weight.copy_(wi)
                    proj.bias.copy_(bi)
            attn.o_proj.weight.copy_(sd[p + "self_attn.o_proj.weight"])
            attn.o_proj.bias.copy_(sd[p + "self_attn.o_proj.bias"])
            attn.sinks.copy_(sd[p + "self_attn.sinks"])
            layer.input_layernorm.weight.copy_(sd[p + "input_layernorm.weight"])
            layer.post_attention_layernorm.weight.copy_(sd[p + "post_attention_layernorm.weight"])
            layer.mlp.router.weight.copy_(sd[p + "mlp.router.weight"])
            layer.mlp.router.bias.copy_(sd[p + "mlp.router.bias"])
            layer.mlp.experts.load(**experts[i])
    return hf, tnd, experts


@pytest.fixture(scope="module")
def models():
    return build_models()


def hf_logits(hf, ids):
    with torch.no_grad():
        return hf(input_ids=torch.tensor([ids])).logits[0]


class Cache:
    """A CPU paged cache with one fixed block range per request, filled step by step.

    ``ring``: the model's window ring layout. The block pool then holds the full layers
    only and request ``r`` owns ring ``r`` of a `WindowRingKV` pool; each step binds the
    ring's arrays before the forward, as the runner does (`bind_window_ring`, rings named
    by request, arrays built by `window_ring_rows`)."""

    def __init__(self, n_requests, blocks_per_request=8, ring=None, layers=LAYERS):
        self.bpr = blocks_per_request
        self.ring = ring
        self.tables = {}  # request -> its block table, when it is not its own fixed range
        self.kv = PagedKVCache(num_layers=layers if ring is None else len(ring.full_layers),
                               num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                               num_blocks=n_requests * blocks_per_request, block_size=PAGE,
                               dtype=torch.float32, device="cpu")
        self.kv._flashinfer_runner = None
        if ring is not None:
            from tnd.kv_cache import WindowRingKV
            self.kv.window_ring = WindowRingKV(ring, max_seqs=n_requests, block_size=PAGE,
                                               num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                                               dtype=torch.float32, device="cpu")

    def step(self, tnd, rows):
        """`rows`: [(request, new_token_ids, tokens_already_cached[, refill_end])], decodes
        first. A position below ``refill_end`` gets slot -1, as the batch assembler gives
        a prefix hit's refill span (`BlockManager::window_ring_refill_end`)."""
        tokens, positions, slots, qsl, lens, tables, n_dec = self.arrays(tnd, rows)
        with torch.no_grad():
            return tnd(torch.tensor(tokens), torch.tensor(positions), self.kv, torch.tensor(slots),
                       torch.tensor(tables), torch.tensor(lens), torch.tensor(qsl),
                       n_dec, len(rows) - n_dec, max(lens))

    def arrays(self, tnd, rows):
        """The step's host arrays, as the batch assembler builds them; binds the ring step."""
        tokens, positions, slots, qsl, lens, tables = [], [], [], [0], [], []
        for req, new, cached, *refill in rows:
            table = self.tables.get(req, list(range(req * self.bpr, (req + 1) * self.bpr)))
            keep = refill[0] if refill else 0
            tokens += new
            positions += list(range(cached, cached + len(new)))
            slots += [table[p // PAGE] * PAGE + p % PAGE if p >= keep else -1
                      for p in range(cached, cached + len(new))]
            qsl.append(qsl[-1] + len(new))
            lens.append(cached + len(new))
            tables.append(table)
        n_dec = sum(1 for _, new, cached, *_ in rows if len(new) == 1 and cached > 0)
        if self.ring is not None:
            tnd.bind_window_ring(self.kv, query_start_loc=qsl, seq_lens=lens, num_decodes=n_dec,
                                 rings=[row[0] for row in rows])
        return tokens, positions, slots, qsl, lens, tables, n_dec

    def graph_step(self, tnd, rows, pieces, max_rows):
        """A pure decode step the way `CUDAGraphRunner.run` replays it: the runner binds the
        ring step for all rows, then each piece ``(first, n, bucket)`` runs rows ``[first,
        first + n)`` padded to ``bucket`` with the capture's seed rows (token 1, position 0,
        slot -1, block 0, length 1), inside `graph_ring_step`. Returns the real rows' logits."""
        tokens, positions, slots, _, lens, tables, n_dec = self.arrays(tnd, rows)
        assert n_dec == len(rows)
        out = []
        for first, n, bucket in pieces:
            pad = bucket - n
            sl = slice(first, first + n)
            width = len(tables[0])
            with tnd.graph_ring_step(self.kv, max_rows, rows=bucket, live=(first, n)), \
                    torch.no_grad():
                logits = tnd(torch.tensor(tokens[sl] + [1] * pad),
                             torch.tensor(positions[sl] + [0] * pad), self.kv,
                             torch.tensor(slots[sl] + [-1] * pad),
                             torch.tensor(tables[sl] + [[0] * width] * pad),
                             torch.tensor(lens[sl] + [1] * pad), torch.arange(bucket + 1),
                             bucket, 0, max(lens))
            out.append(logits[:n])
        return torch.cat(out)


def close(got, want):
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_the_yarn_rope_equals_hf_including_truncate_false():
    """`truncate: false` moves inv_freq by at most ~1e-3 here, too little for a 10-token logit
    comparison to see, so the rope is pinned directly: frequencies, attention scale and base."""
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
    cfg = hf_config()
    hf_rope = GptOssRotaryEmbedding(cfg)
    rope = TndGptOssForCausalLM(cfg).rotary
    assert rope.base == 150000.0 and rope.truncate is False
    torch.testing.assert_close(rope._compute_inv_freq(), hf_rope.inv_freq.float(), rtol=1e-6, atol=0)
    assert rope.mscale == pytest.approx(hf_rope.attention_scaling, rel=1e-9)


def test_the_window_layers_are_the_even_ones_and_keep_the_last_window_tokens():
    cfg = hf_config()
    assert [window_left_of(cfg, i) for i in range(LAYERS)] == [WINDOW - 1, -1]


def test_prefill_then_decode_match_hf(models):
    hf, tnd, _ = models
    ids = [5, 17, 3, 88, 41, 9, 60]                      # 7 tokens: past the 4-token window
    cache = Cache(1)
    close(cache.step(tnd, [(0, ids, 0)]), hf_logits(hf, ids))
    for nxt in (12, 70, 33):                              # three decode rows
        cached = len(ids)
        ids = ids + [nxt]
        got = cache.step(tnd, [(0, [nxt], cached)])
        close(got[-1], hf_logits(hf, ids)[-1])


def test_a_chunked_prefill_attends_its_cached_first_chunk(models):
    hf, tnd, _ = models
    ids = [7, 1, 90, 23, 44, 8, 15, 66, 2]
    cache = Cache(1)
    cache.step(tnd, [(0, ids[:5], 0)])
    close(cache.step(tnd, [(0, ids[5:], 5)]), hf_logits(hf, ids)[5:])


def test_a_mixed_step_of_one_decode_and_one_prefill_matches_hf(models):
    hf, tnd, _ = models
    a, b = [11, 4, 77, 30, 52, 19], [63, 8, 25, 91, 40]
    cache = Cache(2)
    cache.step(tnd, [(0, a, 0)])
    got = cache.step(tnd, [(0, [36], len(a)), (1, b, 0)])  # decode row first, as the assembler orders
    close(got[0], hf_logits(hf, a + [36])[-1])
    close(got[1:], hf_logits(hf, b))


def test_the_window_ring_gives_the_logits_of_the_full_cache(models):
    """W2 (plan §0.2.5): with the window ring the window layer keeps only a ring of
    R = ceil((W + S - 2) / B) + 1 = 2 blocks (8 slots for the 4-token window), and the
    logits equal the full-context cache's at every step: a prompt chunk longer than the
    ring (its early tokens are never written there), a chunk that starts past the window
    (it reads the ring's tokens before it), three decodes, then a mixed step of one decode
    and a 9-token prompt."""
    _, tnd, _ = models
    ring = tnd.window_ring
    assert ring is not None and ring.window_layers == (0,) and ring.full_layers == (1,)
    assert ring.ring_blocks(PAGE) == 2
    full, ringed = Cache(2), Cache(2, ring=ring)
    a, b = [7, 1, 90, 23, 44, 8, 15, 66, 2, 31, 50], [63, 8, 25, 91, 40, 5, 77, 12, 9]
    steps = [[(0, a[:7], 0)], [(0, a[7:], 7)]]
    ids = list(a)
    for nxt in (12, 70, 33):
        steps.append([(0, [nxt], len(ids))])
        ids.append(nxt)
    steps.append([(0, [36], len(ids)), (1, b, 0)])
    for rows in steps:
        close(ringed.step(tnd, rows), full.step(tnd, rows))
    # the window layer's KV lives in the ring pool, 2 rings x 2 blocks, nowhere else
    assert ringed.kv.window_ring.cache.num_blocks == 4
    assert ringed.kv.cache.shape[0] == 1


def test_a_prefix_hit_with_the_window_ring_backs_off_and_matches_hf():
    """The hit back-off (`BlockManager::window_ring_resume`) on a model with TWO window
    layers (4 layers: window 0 and 2, W = 4, B = 4). Request 1 shares 5 cached blocks of
    request 0's prompt. With the ring the engine starts it ceil(N (W - 1) / B) = 2 blocks
    before the hit end (position 12, not 20), re-runs positions 12..19 with slot -1 in the
    block pool (the full layers read the cached blocks) and the window layers refill the
    ring. Its logits equal HF's, and the shared blocks are untouched. Backing off one
    window only (ceil((W - 1) / B) = 1 block, position 16) is wrong once N > 1."""
    hf, tnd, _ = build_models(layers=4)
    ring = tnd.window_ring
    assert ring.window_layers == (0, 2) and ring.full_layers == (1, 3)
    assert ring.refill_blocks(PAGE) == 2
    a = [7, 1, 90, 23, 44, 8, 15, 66, 2, 31, 50, 12, 70, 33, 5, 61, 19, 84, 27, 3, 58, 46, 9, 72]
    b = a[:20] + [63, 8, 25, 91, 40]           # a 5-block hit (20 tokens), then its own
    hit_end = 20

    def second_request(start):
        cache = Cache(2, ring=ring, layers=4)
        close(cache.step(tnd, [(0, a, 0)]), hf_logits(hf, a))
        cache.tables[1] = list(range(5)) + list(range(8 + 5, 16))   # blocks 0-4 are shared
        shared = cache.kv.cache[:, :, :5].clone()
        got = cache.step(tnd, [(1, b[start:], start, hit_end)])[hit_end - start:]
        assert torch.equal(cache.kv.cache[:, :, :5], shared)        # no write into a shared block
        return cache, got

    start = hit_end - ring.refill_blocks(PAGE) * PAGE
    cache, got = second_request(start)
    close(got, hf_logits(hf, b)[hit_end:])
    ids = list(b)
    for nxt in (12, 70):                                             # decodes read the refilled ring
        got = cache.step(tnd, [(1, [nxt], len(ids))])
        ids.append(nxt)
        close(got[-1], hf_logits(hf, ids)[-1])
    _, short = second_request(hit_end - PAGE)
    assert not torch.allclose(short, hf_logits(hf, b)[hit_end:], rtol=1e-4, atol=1e-4)


def test_a_graph_decode_step_reads_the_ring_from_persistent_buffers_and_equals_eager():
    """W3: a captured decode step cannot hold the eager step's ring tensors, so
    `graph_ring_step` copies the bound step's ring rows into `GraphRingBuffers` and the forward
    reads only those buffers and the static inputs. On a CPU the forward inside the block is
    the graph's computation. Against the eager ring decode of the same rows, each step gives
    the same logits and leaves the same KV in both pools: three requests (one ring wrapped
    before the first decode, one started from a prefix hit's refill), one step padded to a
    bucket of 4, one split as `_run_split` splits it (rows 0-1 in a bucket of 2, row 2 in a
    bucket of 1), one single row padded to 2, over 6 steps so every ring wraps again. A
    seeded step (a capture's warmup) writes nothing."""
    _, tnd, _ = build_models(layers=4)
    ring = tnd.window_ring
    assert ring.ring_blocks(PAGE) == 2 and ring.refill_blocks(PAGE) == 2   # 8 ring slots
    max_rows = 4
    cache = Cache(max_rows, ring=ring, layers=4)
    a = [7, 1, 90, 23, 44, 8, 15, 66, 2, 31, 50, 12, 70, 33, 5]     # 15 tokens > 8 slots
    b = [63, 8, 25, 91, 40]
    c = a[:8] + [61, 19, 84]                                        # a 2-block hit, then its own
    cache.step(tnd, [(0, a, 0)])
    cache.step(tnd, [(1, b, 0)])
    cache.tables[2] = [0, 1] + list(range(2 * 8 + 2, 3 * 8))       # blocks 0-1 shared with a
    start = 8 - ring.refill_blocks(PAGE) * PAGE
    cache.step(tnd, [(2, c[start:], start, 8)])
    ids = {0: list(a), 1: list(b), 2: list(c)}

    def pools():
        return cache.kv.cache.clone(), cache.kv.window_ring.cache.cache.clone()

    def restore(saved):
        cache.kv.cache.copy_(saved[0])
        cache.kv.window_ring.cache.cache.copy_(saved[1])

    shapes = [([0, 1, 2], [(0, 3, 4)]), ([0, 1, 2], [(0, 2, 2), (2, 1, 1)]), ([1], [(0, 1, 2)])]
    for i in range(6):
        reqs, pieces = shapes[i % 3]
        rows = [(r, [(11 * i + 7 * r) % VOCAB], len(ids[r])) for r in reqs]
        before = pools()
        eager = cache.step(tnd, rows)
        eager_pools = pools()
        restore(before)
        graph = cache.graph_step(tnd, rows, pieces, max_rows)
        torch.testing.assert_close(graph, eager, rtol=0, atol=2e-5)
        for got, want in zip(pools(), eager_pools):
            torch.testing.assert_close(got, want, rtol=0, atol=2e-5)
        for r, new, _ in rows:
            ids[r] += new
    assert cache.kv._gpt_oss_ring_step.num_reqs == 1          # the bound eager step is back
    before = pools()
    with tnd.graph_ring_step(cache.kv, max_rows, rows=max_rows), torch.no_grad():
        tnd(torch.ones(max_rows, dtype=torch.long), torch.zeros(max_rows, dtype=torch.long),
            cache.kv, torch.full((max_rows,), -1), torch.zeros(max_rows, 8, dtype=torch.long),
            torch.ones(max_rows, dtype=torch.long), torch.arange(max_rows + 1), max_rows, 0, 1)
    assert all(torch.equal(x, y) for x, y in zip(pools(), before))


def test_the_sink_changes_the_output(models):
    """Pins that the sink reaches the softmax: zeroing it must move the logits."""
    _, tnd, _ = models
    ids = [5, 17, 3, 88, 41]
    before = Cache(1).step(tnd, [(0, ids, 0)])
    saved = [layer.self_attn.sinks.detach().clone() for layer in tnd.layers]
    try:
        with torch.no_grad():
            for layer in tnd.layers:
                layer.self_attn.sinks.fill_(-1e9)
        after = Cache(1).step(tnd, [(0, ids, 0)])
    finally:
        with torch.no_grad():
            for layer, s in zip(tnd.layers, saved):
                layer.self_attn.sinks.copy_(s)
    assert not torch.allclose(before, after, rtol=1e-3, atol=1e-3)


def test_a_checkpoint_on_disk_loads_through_model_loader_and_matches_hf(models, tmp_path):
    """G1a step 7's gate: a gpt-oss checkpoint as it ships (config.json with
    `quant_method: mxfp4`, experts as `*_blocks` / `*_scales` / `*_bias`, everything else 1:1)
    loads through `model_loader.load_model` — the quant gate, the registry, the safetensors walk
    and `GptOssMxFp4Residency` — and gives HF's logits."""
    import json
    from safetensors.torch import save_file
    from tnd.model_loader import load_model

    hf, _, experts = models
    cfg = hf.config.to_dict()
    cfg["architectures"] = ["GptOssForCausalLM"]
    cfg["quantization_config"] = {
        "quant_method": "mxfp4",
        "modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router",
                                   "model.embed_tokens", "lm_head"]}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    tensors = {k: v.detach().contiguous() for k, v in hf.state_dict().items()
               if ".mlp.experts." not in k}
    names = {"gate_up_blocks": "gate_up_proj_blocks", "gate_up_scales": "gate_up_proj_scales",
             "gate_up_bias": "gate_up_proj_bias", "down_blocks": "down_proj_blocks",
             "down_scales": "down_proj_scales", "down_bias": "down_proj_bias"}
    for i, x in enumerate(experts):
        for role, name in names.items():
            tensors[f"model.layers.{i}.mlp.experts.{name}"] = x[role].contiguous()
    save_file(tensors, str(tmp_path / "model.safetensors"))

    model, _ = load_model(str(tmp_path), dtype="float32", device="cpu")
    assert type(model).__name__ == "TndGptOssForCausalLM"
    assert model.layers[0].mlp.experts.gate_up_blocks.dtype == torch.uint8   # still packed
    ids = [5, 17, 3, 88, 41, 9, 60]
    close(Cache(1).step(model, [(0, ids, 0)]), hf_logits(hf, ids))


def test_gpt_oss_plans_its_own_attention_so_the_runner_skips_the_decode_runner(monkeypatch):
    """W1 (plan §0.2.4): gpt-oss declares `plans_own_attention`, and the runner's gate
    (`standard_flashinfer_active`) then never plans the standard FlashInfer decode runner, even
    with one attached and a long context. W3: decode graphs stay off unless the switch is set."""
    from types import SimpleNamespace
    from tnd.model_runner import standard_flashinfer_active

    assert TndGptOssForCausalLM.plans_own_attention is True
    monkeypatch.delenv("TND_GPT_OSS_DECODE_GRAPH", raising=False)
    model = TndGptOssForCausalLM(hf_config())
    kv = SimpleNamespace(_flashinfer_runner=object())          # a decode runner is attached
    step = dict(max_seq_len=38_000, fi_min_seq_len=1024, is_fp8_kv=False,
                fi_graph_available=False)
    assert standard_flashinfer_active(model, kv, **step) is False
    # The same step for a model without the attribute plans the decode runner, as before.
    assert standard_flashinfer_active(torch.nn.Linear(1, 1), kv, **step) is True
    # Decode graphs are on by default, window ring included (the ring's rows reach a replay
    # through `GraphRingBuffers`); `=0` is the A/B override that runs every step eager.
    assert model.window_ring is not None and model.supports_cuda_graph is True
    monkeypatch.setenv("TND_GPT_OSS_DECODE_GRAPH", "0")
    assert TndGptOssForCausalLM(hf_config()).supports_cuda_graph is False


def test_a_decode_graph_step_plans_the_mounted_sink_runners_once_then_restores_the_eager_ones():
    """W3 (plan §0.2.6): `graph_attention` mounts the graph-mode sink runners and marks the step
    planned (so `forward` skips its own plan on CUDA); `prepare_step` plans each mounted runner
    once with int32 inputs and the model's scale; on exit, also after a failed replay, the eager
    runners and the unplanned mark come back. Recording runners stand in for FlashInfer."""
    from types import SimpleNamespace

    class Recorder:
        def __init__(self, rows, blocks):
            self.max_num_seqs, self.max_blocks_per_seq, self.plans = rows, blocks, []

        def prepare(self, bt, sl, qo, scale):
            self.plans.append((bt.dtype, sl.dtype, qo.dtype, tuple(bt.shape), scale))

    model = TndGptOssForCausalLM(hf_config())
    eager = {w: Recorder(1, 1) for w in model.window_lefts}
    graph = {w: Recorder(8, 4) for w in model.window_lefts}
    kv = SimpleNamespace(block_size=PAGE, _gpt_oss_sink_runners=eager,
                         _gpt_oss_graph_sink_runners=graph)
    bt = torch.zeros(3, 4, dtype=torch.long)
    with model.graph_attention(kv, 8, 4) as mounted:
        assert mounted is graph and kv._gpt_oss_sink_runners is graph
        assert kv._gpt_oss_step_planned is True
        model.prepare_step(kv, bt, torch.ones(3, dtype=torch.long), torch.arange(4))
    want = (torch.int32, torch.int32, torch.int32, (3, 4), model.scaling)
    assert [r.plans for r in graph.values()] == [[want]] * len(graph)
    assert all(not r.plans for r in eager.values())
    assert kv._gpt_oss_sink_runners is eager and kv._gpt_oss_step_planned is False

    with pytest.raises(RuntimeError, match="replay failed"):
        with model.graph_attention(kv, 8, 4):
            raise RuntimeError("replay failed")
    assert kv._gpt_oss_sink_runners is eager and kv._gpt_oss_step_planned is False
    # Captured graphs hold the runners' buffer addresses, so a different size is refused.
    with pytest.raises(ValueError, match="were built for 8 rows x 4 blocks"):
        with model.graph_attention(kv, 16, 4):
            pass


def test_decode_attention_is_chosen_by_measurement_and_a_runner_pair_plans_one_runner_per_step(
        monkeypatch):
    """W9c (plan §0.2.13): auto-config picks gpt-oss's decode-attention path at start from a probe
    (`pick_decode_attention`): the decode path only when it agrees with the sink prefill wrapper
    and is faster. `TND_GPT_OSS_DECODE_ATTN` is an override only. With the decode path chosen, each
    eager window class holds both runners and `prepare_step(decode_only=...)` plans one of them."""
    from types import SimpleNamespace

    import numpy as np

    from tnd.models.gpt_oss import _SinkRunnerPair, decode_attn_override, pick_decode_attention

    assert pick_decode_attention(20.6, 4.1, 0.004, True)[0] == "decode"
    assert pick_decode_attention(20.6, 4.1, 0.5, True)[0] == "sink-prefill"      # disagrees
    assert pick_decode_attention(20.6, 4.1, 0.0, False)[0] == "sink-prefill"     # not finite
    assert pick_decode_attention(4.0, 4.1, 0.0, True)[0] == "sink-prefill"       # not faster
    monkeypatch.delenv("TND_GPT_OSS_DECODE_ATTN", raising=False)
    assert decode_attn_override() is None
    monkeypatch.setenv("TND_GPT_OSS_DECODE_ATTN", "decode")
    assert decode_attn_override() == "decode"

    class Recorder:
        _workspace = object()

        def __init__(self):
            self.plans, self.runs = 0, 0

        def prepare(self, bt, sl, qo, scale):
            self.plans += 1

        def run_only(self, q, kv, layer, sink=None):
            self.runs += 1
            return q

    model = TndGptOssForCausalLM(hf_config())
    assert model._decode_kernel_chosen() is True                      # the override
    monkeypatch.delenv("TND_GPT_OSS_DECODE_ATTN")
    assert model._decode_kernel_chosen() is False                     # not probed: sink prefill
    model._decode_attn = "decode"
    assert model._decode_kernel_chosen() is True                      # the probe's choice
    pairs = {w: _SinkRunnerPair(Recorder(), Recorder()) for w in model.window_lefts}
    kv = SimpleNamespace(block_size=PAGE, _gpt_oss_sink_runners=pairs)
    bt, sl, qo = torch.zeros(3, 4, dtype=torch.long), torch.ones(3, dtype=torch.long), torch.arange(4)
    model.prepare_step(kv, bt, sl, qo, decode_only=True)
    for pair in pairs.values():
        assert (pair.decode.plans, pair.prefill.plans) == (1, 0)
        pair.run_only(torch.zeros(1), kv, 0, sink=torch.zeros(1))
        assert (pair.decode.runs, pair.prefill.runs) == (1, 0)
    model.prepare_step(kv, bt, sl, qo, decode_only=False)
    assert all((p.decode.plans, p.prefill.plans) == (1, 1) for p in pairs.values())

    # A mixed step (plan-2026-11-26 row 2): the first `num_decodes` rows plan and run on the decode
    # runner, the prompt rows on the prefill runner with their query offsets rebased to 0, and the
    # output keeps the batch order.
    class Rows(Recorder):
        def prepare(self, bt, sl, qo, scale, **host):
            self.seen = (int(bt.shape[0]), qo.tolist())
            self.host = {k: v.tolist() for k, v in host.items()}

        def run_only(self, q, kv, layer, sink=None):
            return q + self.tag

    pairs = {}
    for w in model.window_lefts:
        pre, dec = Rows(), Rows()
        pre.tag, dec.tag = 100.0, 10.0
        pairs[w] = _SinkRunnerPair(pre, dec)
    kv = SimpleNamespace(block_size=PAGE, _gpt_oss_sink_runners=pairs)
    qo = torch.tensor([0, 1, 2, 5])                                  # 2 decode rows, 1 prompt of 3
    model.prepare_step(kv, bt, sl, qo, decode_only=False, num_decodes=2)
    q = torch.arange(5, dtype=torch.float32)
    for pair in pairs.values():
        assert pair.decode.seen == (2, [0, 1, 2])
        assert pair.prefill.seen == (1, [0, 3])
        assert pair.run_only(q, kv, 0, sink=torch.zeros(1)).tolist() == [10.0, 11.0, 102.0, 103.0, 104.0]
        assert pair.decode.host == {} and pair.prefill.host == {}     # no host lengths: device plan

    # With host lengths each runner plans from the host (no device read): the decode rows get
    # their seq_lens only, the prompt rows their seq_lens and rebased query offsets.
    pair = pairs[model.window_lefts[0]]
    pair.prepare(bt, sl, qo, scale=1.0, num_decodes=2,
                 seq_lens_cpu=np.array([7, 9, 40]), qo_indptr_cpu=np.array([0, 1, 2, 5]))
    assert pair.decode.host == {"seq_lens_cpu": [7, 9]}
    assert pair.prefill.host == {"seq_lens_cpu": [40], "qo_indptr_cpu": [0, 3]}
    # Host lengths that put a two-token row among the decode rows are refused: the decode kernel
    # reads one query token per row.
    with pytest.raises(RuntimeError, match="not one token each"):
        pair.prepare(bt, sl, torch.tensor([0, 2, 3, 5]), scale=1.0, num_decodes=2,
                     seq_lens_cpu=np.array([7, 9, 40]), qo_indptr_cpu=np.array([0, 2, 3, 5]))

    # The window ring (the served layout): the full class splits a mixed step and plans from the
    # step's host lengths; the window class plans its decode rows on the ring and the window
    # prefill runner plans the step's copy, each from the host lengths `bind_window_ring` kept.
    from tnd.models.gpt_oss import WindowRingStep

    pairs = {w: _SinkRunnerPair(Rows(), Rows()) for w in model.window_lefts}
    copy_runner = Rows()
    ring_bt, ring_sl = torch.zeros(2, 4, dtype=torch.long), torch.ones(2, dtype=torch.long)
    step = WindowRingStep(
        num_reqs=3, num_tokens=5, decode_tokens=2, prefill_tokens=3, window_slots=torch.zeros(5),
        decode_table=ring_bt, decode_seq_lens=ring_sl, decode_qsl=torch.arange(3),
        prefill_table=bt[:1], prefill_seq_lens=sl[:1], prefill_qsl=torch.tensor([0, 3]),
        host={"seq_lens": np.array([7, 9, 40]), "qsl": np.array([0, 1, 2, 5]),
              "decode_seq_lens": np.array([7, 9]), "prefill_seq_lens": np.array([40]),
              "prefill_qsl": np.array([0, 3])})
    kv = SimpleNamespace(block_size=PAGE, _gpt_oss_sink_runners=pairs, window_ring=object(),
                         _gpt_oss_ring_step=step, _gpt_oss_window_prefill_runner=copy_runner)
    model.prepare_step(kv, bt, sl, qo, decode_only=False, num_decodes=2)
    for window_left, pair in pairs.items():
        if window_left < 0:                                           # the full class: split
            assert pair.decode.host == {"seq_lens_cpu": [7, 9]}
            assert pair.prefill.host == {"seq_lens_cpu": [40], "qo_indptr_cpu": [0, 3]}
        else:                                                         # the window class: the ring
            assert pair.decode.seen == (2, [0, 1, 2])
            assert pair.decode.host == {"seq_lens_cpu": [7, 9]}
            assert getattr(pair.prefill, "seen", None) is None
    assert copy_runner.host == {"seq_lens_cpu": [40], "qo_indptr_cpu": [0, 3]}

    # `TND_GPT_OSS_SINK_SPLIT=0`: the whole mixed step plans and runs as one sink prefill call,
    # while a decode-only step still runs the decode runner (the A/B arm of plan §1c).
    monkeypatch.setenv("TND_GPT_OSS_SINK_SPLIT", "0")
    pair = _SinkRunnerPair(Rows(), Rows())
    pair.prefill.tag, pair.decode.tag = 100.0, 10.0
    pair.prepare(bt, sl, qo, scale=1.0, num_decodes=2)
    assert pair.prefill.seen == (3, [0, 1, 2, 5])                 # every row, one call
    assert getattr(pair.decode, "seen", None) is None             # the decode runner not planned
    assert pair.run_only(q, kv, 0, sink=torch.zeros(1)).tolist() == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert pair.decode.runs == 0
    pair.prepare(bt, sl, qo, scale=1.0, decode_only=True)         # unchanged by the switch
    assert pair.decode.seen == (3, [0, 1, 2, 5])
    monkeypatch.delenv("TND_GPT_OSS_SINK_SPLIT")


def test_the_loader_gate_reads_mxfp4_for_gpt_oss_only():
    from tnd.model_loader import _reject_unsupported_checkpoint_quant
    mxfp4 = {"quantization_config": {"quant_method": "mxfp4"}}
    _reject_unsupported_checkpoint_quant({**mxfp4, "architectures": ["GptOssForCausalLM"]}, "x/gpt-oss")
    for other in ({**mxfp4}, {**mxfp4, "architectures": ["Qwen3MoeForCausalLM"]}):
        with pytest.raises(RuntimeError, match="quant_method='mxfp4'"):
            _reject_unsupported_checkpoint_quant(other, "x/y")

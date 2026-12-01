"""`TndQwen3MoeForCausalLM` against a self-contained torch reference, on a CPU.

Step G8a of the Hopper gpt-oss / Qwen3-MoE work.

The reference below is written from Hugging Face's `modeling_qwen3_moe.py`, not from TND's code:
RMSNorm, q/k/v projection, an RMSNorm over `head_dim` on each q and k head, RoPE (rotate-half),
causal grouped-query attention over the whole sequence, `o_proj`, and `Qwen3MoeSparseMoeBlock`
(float32 softmax over every expert, top-k, divide by the sum only when `norm_topk_prob`, one
loop over experts). It takes TND's weights, so a difference is arithmetic, not loading.

CPU only, no transformers. Cases:
  1. the change made true: a prefill, then one step with a decode row and a new prefill row,
     equals the reference on both requests;
  2. a boundary: `decoder_sparse_step = 2` and `mlp_only_layers = [0]` leave dense exactly the
     layers Hugging Face leaves dense;
  3. one that shows first on a GPU: with `norm_topk_prob = False` the expert weights are the raw
     softmax values; and the expert ids reach the grouped GEMM as int32;
  4. the loader: a tiny safetensors checkpoint with Hugging Face's keys fills every parameter;
     under `TND_EP_WORLD_SIZE=2` rank 1 holds global experts 4..7 only.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.models import get_model_class  # noqa: E402
from tnd.models.llama import LlamaMLP  # noqa: E402
from tnd.models.deepseek import DeepseekMoE  # noqa: E402
from tnd.models.qwen3_moe import TndQwen3MoeForCausalLM, is_sparse_layer  # noqa: E402

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 64, 4, 2, 32   # head_dim != hidden / heads, as in Qwen3
LAYERS, EXPERTS, TOP_K, MOE_INTER, INTER, VOCAB, PAGE = 2, 8, 2, 48, 96, 128, 4
EPS, THETA = 1e-6, 1_000_000.0


def config(**overrides):
    cfg = dict(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], vocab_size=VOCAB,
               hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=MOE_INTER,
               num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
               num_hidden_layers=LAYERS, num_experts=EXPERTS, num_experts_per_tok=TOP_K,
               norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[],
               max_position_embeddings=4096, rms_norm_eps=EPS, rope_theta=THETA,
               attention_bias=False, use_sliding_window=False, tie_word_embeddings=False)
    cfg.update(overrides)
    return types.SimpleNamespace(**cfg)


def build(cfg, seed=0):
    torch.manual_seed(seed)
    model = TndQwen3MoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(torch.rand_like(p) + 0.5)   # not ones: a skipped norm must show
            elif name.endswith("qkv_proj.bias"):
                p.zero_()                           # Qwen3 has no attention bias
            else:
                p.normal_(std=0.2)
    return model


# ----------------------------------------------------------------------------- reference

def rms(x, w):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def rope(x, pos):
    """Rotate-half RoPE, `x [T, H, D]`."""
    d = x.shape[-1]
    inv = 1.0 / (THETA ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1).float()[:, None, :]
    sin = torch.cat([ang.sin(), ang.sin()], -1).float()[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def ref_moe_block(x, gate_w, experts, top_k, norm_topk_prob):
    """Hugging Face `Qwen3MoeSparseMoeBlock.forward`. `experts`: [(gate, up, down)]."""
    probs = F.softmax(x @ gate_w.T, dim=-1, dtype=torch.float32)
    w, idx = torch.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(x)
    for e, (g, u, d) in enumerate(experts):
        rows, slot = torch.where(idx == e)
        if rows.numel():
            h = F.silu(x[rows] @ g.T) * (x[rows] @ u.T)
            out.index_add_(0, rows, (h @ d.T) * w[rows, slot, None])
    return out


def split_experts(moe: DeepseekMoE):
    out = []
    for ex in moe.experts:
        g, u = ex.gate_up_proj.weight.split(ex.intermediate_size, dim=0)
        out.append((g, u, ex.down_proj.weight))
    return out


def ref_logits(model, cfg, ids):
    """Full-sequence forward of one request; `[T, vocab]`."""
    t = len(ids)
    pos = torch.arange(t)
    h = model.embed_tokens.weight[torch.tensor(ids)]
    mask = torch.full((t, t), float("-inf")).triu(1)
    for layer in model.layers:
        a = layer.self_attn
        x = rms(h, layer.input_layernorm.weight)
        q, k, v = (x @ a.qkv_proj.weight.T).split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        q = rope(rms(q.view(t, HEADS, HEAD_DIM), a.q_norm.weight), pos)
        k = rope(rms(k.view(t, KV_HEADS, HEAD_DIM), a.k_norm.weight), pos)
        v = v.view(t, KV_HEADS, HEAD_DIM)
        rep = HEADS // KV_HEADS
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = torch.einsum("thd,shd->hts", q, k) / HEAD_DIM ** 0.5 + mask
        o = torch.einsum("hts,shd->thd", s.softmax(-1), v).reshape(t, -1)
        h = h + o @ a.o_proj.weight.T
        x = rms(h, layer.post_attention_layernorm.weight)
        if layer.is_sparse:
            m = layer.mlp
            y = ref_moe_block(x, m.gate.weight, split_experts(m), cfg.num_experts_per_tok,
                              cfg.norm_topk_prob)
        else:
            g, u = layer.mlp.gate_up_proj.weight.split(layer.mlp.intermediate_size, dim=0)
            y = (F.silu(x @ g.T) * (x @ u.T)) @ layer.mlp.down_proj.weight.T
        h = h + y
    return rms(h, model.norm.weight) @ model.lm_head.weight.T


# ----------------------------------------------------------------------------- TND steps

class Cache:
    """A CPU paged cache with one fixed block range per request, filled step by step."""

    def __init__(self, cfg, n_requests, blocks_per_request=8):
        self.bpr = blocks_per_request
        self.kv = PagedKVCache(num_layers=cfg.num_hidden_layers, num_kv_heads=KV_HEADS,
                               head_dim=HEAD_DIM, num_blocks=n_requests * blocks_per_request,
                               block_size=PAGE, dtype=torch.float32, device="cpu")
        self.kv._flashinfer_runner = None

    def step(self, model, rows):
        """`rows`: [(request, new_token_ids, tokens_already_cached)], decodes first."""
        tokens, positions, slots, qsl, lens, tables = [], [], [], [0], [], []
        for req, new, cached in rows:
            tokens += new
            positions += list(range(cached, cached + len(new)))
            slots += [req * self.bpr * PAGE + p for p in range(cached, cached + len(new))]
            qsl.append(qsl[-1] + len(new))
            lens.append(cached + len(new))
            tables.append(list(range(req * self.bpr, (req + 1) * self.bpr)))
        n_dec = sum(1 for _, new, cached in rows if len(new) == 1 and cached > 0)
        with torch.no_grad():
            return model(torch.tensor(tokens), torch.tensor(positions), self.kv,
                         torch.tensor(slots), torch.tensor(tables), torch.tensor(lens),
                         torch.tensor(qsl), n_dec, len(rows) - n_dec, max(lens))


def close(got, want):
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------------------- tests

def test_prefill_then_a_mixed_decode_and_prefill_step_equal_the_reference():
    """Case 1. Request 0: 7-token prefill, then one decode token. Request 1: a 5-token prefill in
    the same step as request 0's decode. Pages are 4 slots, so both cross a page edge."""
    cfg = config()
    model = build(cfg)
    assert get_model_class("Qwen3MoeForCausalLM") is TndQwen3MoeForCausalLM
    assert all(layer.is_sparse and isinstance(layer.mlp, DeepseekMoE) for layer in model.layers)
    assert all(layer.self_attn.qk_norm for layer in model.layers)
    a, b = [5, 17, 3, 88, 41, 9, 60], [7, 101, 2, 33, 64]
    cache = Cache(cfg, 2)
    with torch.no_grad():
        close(cache.step(model, [(0, a, 0)]), ref_logits(model, cfg, a))
        out = cache.step(model, [(0, [12], len(a)), (1, b, 0)])
        close(out[0], ref_logits(model, cfg, a + [12])[-1])
        close(out[1:], ref_logits(model, cfg, b))


def test_sparse_step_and_mlp_only_layers_pick_the_dense_layers_hf_picks():
    """Case 2. HF: sparse when `idx not in mlp_only_layers and (idx + 1) % step == 0`."""
    cfg = config(num_hidden_layers=4, decoder_sparse_step=2, mlp_only_layers=[0, 2])
    assert [is_sparse_layer(cfg, i) for i in range(4)] == [False, True, False, True]
    cfg = config(num_hidden_layers=4, decoder_sparse_step=2, mlp_only_layers=[1])
    assert [is_sparse_layer(cfg, i) for i in range(4)] == [False, False, False, True]
    model = build(cfg)
    kinds = [type(layer.mlp) for layer in model.layers]
    assert kinds == [LlamaMLP, LlamaMLP, LlamaMLP, DeepseekMoE]
    assert model.layers[0].mlp.intermediate_size == INTER
    ids = [4, 9, 77, 1, 30]
    close(Cache(cfg, 1).step(model, [(0, ids, 0)]), ref_logits(model, cfg, ids))


def test_without_norm_topk_prob_the_weights_are_the_raw_softmax_and_ids_are_int32(monkeypatch):
    """Case 3. Renormalising when the checkpoint says not to scales every expert output by
    1 / sum(top-k probs), which only shows as wrong text. And the Triton grouped GEMM takes
    int32 expert ids: a CPU run never calls it, so stand in for it and read what it got."""
    cfg = config(norm_topk_prob=False)
    model = build(cfg)
    moe = model.layers[0].mlp
    x = torch.randn(6, HIDDEN)
    with torch.no_grad():
        w, idx = moe._route(x)
        probs = F.softmax(x @ moe.gate.weight.T, dim=-1, dtype=torch.float32)
        want_w, want_idx = torch.topk(probs, TOP_K, dim=-1)
        close(w, want_w)
        assert torch.equal(idx, want_idx)
        assert not torch.allclose(w.sum(-1), torch.ones(6), atol=1e-3)
        close(moe(x), ref_moe_block(x, moe.gate.weight, split_experts(moe), TOP_K, False))

    seen = {}

    def fake_fused_experts(x, w1, w2, topk_w, topk_idx, scales=None):
        seen["dtype"], seen["shape"] = topk_idx.dtype, tuple(topk_idx.shape)
        return torch.zeros_like(x)

    # A stand-in module, so the check runs where triton is not installed (the CPU core set).
    monkeypatch.setitem(sys.modules, "tnd.kernels.fused_moe_triton",
                        types.SimpleNamespace(fused_experts=fake_fused_experts))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(DeepseekMoE, "_fp8_device_sync", lambda self, x: None)
    with torch.no_grad():
        moe(x)
    assert seen == {"dtype": torch.int32, "shape": (6, TOP_K)}


@pytest.mark.parametrize("world", [1, 2])
def test_a_hf_checkpoint_loads_every_parameter_and_ep_rank_1_holds_experts_4_to_7(
        world, tmp_path, monkeypatch):
    """Case 4. Keys as Hugging Face writes them: `model.layers.N.mlp.gate.weight`,
    `model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight`, separate q/k/v."""
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from tnd.model_loader import _load_single_safetensors

    gen = torch.Generator().manual_seed(3)
    ckpt = {"model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, generator=gen),
            "model.norm.weight": torch.rand(HIDDEN, generator=gen),
            "lm_head.weight": torch.randn(VOCAB, HIDDEN, generator=gen)}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        for n, rows in (("q", HEADS * HEAD_DIM), ("k", KV_HEADS * HEAD_DIM), ("v", KV_HEADS * HEAD_DIM)):
            ckpt[p + f"self_attn.{n}_proj.weight"] = torch.randn(rows, HIDDEN, generator=gen)
        ckpt[p + "self_attn.o_proj.weight"] = torch.randn(HIDDEN, HEADS * HEAD_DIM, generator=gen)
        ckpt[p + "self_attn.q_norm.weight"] = torch.rand(HEAD_DIM, generator=gen)
        ckpt[p + "self_attn.k_norm.weight"] = torch.rand(HEAD_DIM, generator=gen)
        ckpt[p + "input_layernorm.weight"] = torch.rand(HIDDEN, generator=gen)
        ckpt[p + "post_attention_layernorm.weight"] = torch.rand(HIDDEN, generator=gen)
        ckpt[p + "mlp.gate.weight"] = torch.randn(EXPERTS, HIDDEN, generator=gen)
        for e in range(EXPERTS):
            for n, shape in (("gate", (MOE_INTER, HIDDEN)), ("up", (MOE_INTER, HIDDEN)),
                             ("down", (HIDDEN, MOE_INTER))):
                ckpt[p + f"mlp.experts.{e}.{n}_proj.weight"] = torch.randn(*shape, generator=gen)
    path = tmp_path / "model.safetensors"
    save_file(ckpt, str(path))

    if world == 2:
        monkeypatch.setenv("TND_EP_WORLD_SIZE", "2")
        monkeypatch.setenv("TND_EP_RANK", "1")
    else:
        monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
        monkeypatch.delenv("TND_EP_RANK", raising=False)
    cfg = config()
    with torch.device("meta"):                 # as load_model builds it
        model = TndQwen3MoeForCausalLM(cfg)
    _load_single_safetensors(model, str(path), torch.float32, "cpu", cfg)

    # What the walk did not fill is still on meta, and load_model would zero-fill it. For Qwen3
    # nothing may be left: `attention_bias: false` builds the QKV projection with no bias.
    unfilled = sorted(n for n, p in model.named_parameters() if p.is_meta)
    assert unfilled == [], unfilled
    assert model.layers[0].self_attn.qkv_proj.bias is None
    moe = model.layers[1].mlp
    assert len(moe.experts) == EXPERTS // world
    first = 4 if world == 2 else 0
    for local, ex in enumerate(moe.experts):
        g = ckpt[f"model.layers.1.mlp.experts.{first + local}.gate_proj.weight"]
        u = ckpt[f"model.layers.1.mlp.experts.{first + local}.up_proj.weight"]
        assert torch.equal(ex.gate_up_proj.weight, torch.cat([g, u]))
    a = model.layers[0].self_attn
    assert torch.equal(a.qkv_proj.weight, torch.cat([ckpt[f"model.layers.0.self_attn.{n}_proj.weight"]
                                                      for n in "qkv"]))
    assert torch.equal(moe.gate.weight, ckpt["model.layers.1.mlp.gate.weight"])


def test_what_is_not_built_is_refused():
    with pytest.raises(NotImplementedError, match="sliding"):
        TndQwen3MoeForCausalLM(config(use_sliding_window=True))
    with pytest.raises(NotImplementedError, match="shared expert"):
        TndQwen3MoeForCausalLM(config(shared_expert_intermediate_size=64))
    with pytest.raises(NotImplementedError, match="weight_block_size"):
        TndQwen3MoeForCausalLM(config(quantization_config={"quant_method": "fp8",
                                                           "weight_block_size": [1, 128]}))
    TndQwen3MoeForCausalLM(config(quantization_config={"quant_method": "fp8",
                                                       "weight_block_size": [128, 128]}))


def test_load_model_on_a_checkpoint_hf_would_write_equals_hfs_own_qwen3_moe(tmp_path):
    """The whole path, against Hugging Face's own `Qwen3MoeForCausalLM` (not a reference written here):
    `load_model` reads `config.json` and per-expert safetensors keys, builds the class, loads, and the
    logits agree. Verified 2026-11-22 on transformers 5.8.0: max abs difference 2.6e-6.
    Skips without transformers; the CPU core set does not run this file."""
    import json
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3MoeForCausalLM"):
        pytest.skip("this transformers has no Qwen3MoeForCausalLM")
    from safetensors.torch import save_file
    from tnd.model_loader import load_model

    c = config()
    hf_cfg = transformers.Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, moe_intermediate_size=MOE_INTER,
        num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM, num_experts=EXPERTS, num_experts_per_tok=TOP_K, norm_topk_prob=True,
        decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096, rms_norm_eps=EPS,
        rope_theta=THETA, tie_word_embeddings=False)
    hf_cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = transformers.Qwen3MoeForCausalLM(hf_cfg).float().eval()
    with torch.no_grad():
        for n, p in hf.named_parameters():
            p.copy_(torch.rand_like(p) + 0.5) if "norm" in n else p.normal_(std=0.2)
    # transformers 5 keeps the experts fused in memory; a checkpoint on disk has one key per expert.
    ckpt = {}
    for k, v in hf.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                ckpt[f"{k[:-len('gate_up_proj')]}{e}.gate_proj.weight"] = g.contiguous()
                ckpt[f"{k[:-len('gate_up_proj')]}{e}.up_proj.weight"] = u.contiguous()
        elif k.endswith("experts.down_proj"):
            for e in range(v.shape[0]):
                ckpt[f"{k[:-len('down_proj')]}{e}.down_proj.weight"] = v[e].contiguous()
        else:
            ckpt[k] = v.contiguous()
    cfg_json = hf_cfg.to_dict()
    cfg_json["architectures"] = ["Qwen3MoeForCausalLM"]
    (tmp_path / "config.json").write_text(json.dumps(cfg_json))
    save_file(ckpt, str(tmp_path / "model.safetensors"))

    model, _ = load_model(str(tmp_path), dtype="float32", device="cpu")
    assert type(model).__name__ == "TndQwen3MoeForCausalLM"
    ids = [5, 17, 3, 88, 41, 9, 60]
    with torch.no_grad():
        want = hf(input_ids=torch.tensor([ids])).logits[0]
    torch.testing.assert_close(Cache(c, 1).step(model.eval(), [(0, ids, 0)]), want, rtol=1e-4, atol=1e-4)


def test_a_qwen_style_fp8_config_keeps_bf16_tensors_and_still_refuses_an_fp8_weight_with_no_scale():
    """Qwen3's FP8 checkpoints list no `modules_to_not_convert`, yet keep the embedding, lm_head, router and norms
    in bf16 with no `_scale_inv`. Those load as they are. An FP8 weight with no scale is still refused."""
    from tnd.model_loader import _Fp8BlockQuant, _materialize_weight

    q = _Fp8BlockQuant((128, 128), ())
    bf = torch.randn(4, 4, dtype=torch.bfloat16)
    out = _materialize_weight({"embed_tokens.weight": bf}, "embed_tokens.weight", "t", q, torch.float32)
    assert torch.equal(out, bf.float())
    f8 = torch.randn(128, 128).to(torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="sibling"):
        _materialize_weight({"w.weight": f8}, "w.weight", "t", q, torch.float32)
    ok = _materialize_weight({"w.weight": f8, "w.weight_scale_inv": torch.ones(1, 1)}, "w.weight", "t", q,
                             torch.float32)
    assert ok.shape == (128, 128)


def test_flashinfer_decode_backend_is_auto_unless_the_ab_arm_asks_and_the_device_supports_it(monkeypatch):
    """The decode wrapper's `backend=` comes from `decode_backend_choice`. Unset means FlashInfer's
    own auto (fa2 for bf16 decode in 0.6.18); `fa2` is honoured anywhere; `fa3` needs sm_90 and
    fp16/bf16 q and KV, so a CPU run (no capability) and fp8 KV both get auto back, never fa3."""
    from tnd.flashinfer_attention import decode_backend_choice

    bf = torch.bfloat16
    monkeypatch.delenv("TND_FI_DECODE_BACKEND", raising=False)
    assert decode_backend_choice("cpu", bf, bf)[0] == "auto"
    monkeypatch.setenv("TND_FI_DECODE_BACKEND", "fa2")
    assert decode_backend_choice("cpu", bf, bf)[0] == "fa2"
    monkeypatch.setenv("TND_FI_DECODE_BACKEND", "fa3")
    assert decode_backend_choice("cpu", bf, bf)[0] == "auto"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert decode_backend_choice("cuda", bf, bf)[0] == "fa3"
    assert decode_backend_choice("cuda", bf, torch.float8_e4m3fn)[0] == "auto"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    assert decode_backend_choice("cuda", bf, bf)[0] == "auto"
    monkeypatch.setenv("TND_FI_DECODE_BACKEND", "trtllm")
    assert decode_backend_choice("cuda", bf, bf)[0] == "auto"

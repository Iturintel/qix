"""`TndQwen3_5MoeForCausalLM` (Qwen3.5/3.6-MoE) against Hugging Face transformers, on a CPU.

Plan

A tiny random `Qwen3_5MoeForConditionalGeneration` (4 layers: 3 linear-attention, 1 full; 8
experts, top 2; a 1-layer vision tower) is built by transformers in float32 with every
parameter randomised (so a skipped zero-centred norm shows). It is written to disk in the
layout the released Qwen/Qwen3.6-35B-A3B checkpoint uses (stacked experts
`mlp.experts.gate_up_proj [E, 2I, H]`, read from its safetensors header on 2026-12-08), and
loaded through `tnd.model_loader.load_model`. So each case covers the unwrap, the key map and
the forward together. Cases:

  1. a prompt, then a step with that request's decode row beside a second request's prompt,
     equals transformers' logits on both requests;
  2. a slot reused by a new request (new first block, position 0) starts from a zero state;
  3. a dead row of a padded CUDA-graph bucket (slot_mapping -1) changes no live state;
  4. a prompt run as two chunks through the linear-attention layer equals one run.

Needs transformers with `qwen3_5_moe` (>= 5.2); skipped without it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_5_moe")

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.model_loader import load_model  # noqa: E402
from tnd.models import get_model_class, get_text_tower_unwrap  # noqa: E402
from tnd.models.qwen3_5_moe import (  # noqa: E402
    StepRows, TndQwen3_5MoeForCausalLM, linear_state_bytes_per_request)

PAGE, SLOTS = 4, 4
TEXT = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
            linear_num_value_heads=4, moe_intermediate_size=32,
            shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            max_position_embeddings=4096,
            rope_parameters=dict(rope_type="default", rope_theta=10_000_000.0,
                                 partial_rotary_factor=0.25, mrope_section=[2, 1, 1],
                                 mrope_interleaved=True))
VISION = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """(transformers model, TND model) with the same weights, float32, CPU."""
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    torch.manual_seed(0)
    cfg = Qwen3_5MoeConfig(text_config=TEXT, vision_config=VISION)
    cfg.text_config._attn_implementation = "eager"
    hf = Qwen3_5MoeForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith("A_log"):
                p.uniform_(-1.0, 1.0)
            elif "norm" in name:
                p.uniform_(-0.3, 0.3)       # zero-centred norms multiply by 1 + w
            else:
                p.normal_(std=0.15)
    out = tmp_path_factory.mktemp("q36")
    sd = {k: v.contiguous() for k, v in hf.state_dict().items()}
    # the released checkpoint's stacked-expert keys (transformers holds them the same way)
    assert any(k.endswith("mlp.experts.gate_up_proj") for k in sd)
    save_file(sd, str(out / "model.safetensors"))
    raw = cfg.to_dict()
    raw["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    (out / "config.json").write_text(json.dumps(raw))
    model, text_cfg = load_model(str(out), dtype="float32", device="cpu")
    model.allocate_request_state(SLOTS, "cpu")
    return hf, model, text_cfg


class Cache:
    """A CPU paged cache of the full-attention layers, one fixed block range per request."""

    def __init__(self, model, n_requests=4, blocks_per_request=8):
        self.bpr = blocks_per_request
        self.kv = PagedKVCache(num_layers=model.kv_pool_layers, num_kv_heads=model.num_kv_heads,
                               head_dim=model.head_dim, num_blocks=n_requests * blocks_per_request,
                               block_size=PAGE, dtype=torch.float32, device="cpu")
        self.kv._flashinfer_runner = None

    def step(self, model, rows, slots, dead=()):
        """`rows`: [(request, new_token_ids, tokens_already_cached)], decodes first;
        `slots`: each row's engine request slot. `dead`: row indices to mark as CUDA-graph pad
        rows (slot_mapping -1)."""
        tokens, positions, smap, qsl, lens, tables = [], [], [], [0], [], []
        for i, (req, new, cached) in enumerate(rows):
            tokens += new
            positions += list(range(cached, cached + len(new)))
            smap += [-1 if i in dead else req * self.bpr * PAGE + p
                     for p in range(cached, cached + len(new))]
            qsl.append(qsl[-1] + len(new))
            lens.append(cached + len(new))
            tables.append(list(range(req * self.bpr, (req + 1) * self.bpr)))
        n_dec = sum(1 for _, new, cached in rows if len(new) == 1 and cached > 0)
        model.bind_request_slots(torch.tensor(tables).numpy(), list(slots))
        return model(torch.tensor(tokens), torch.tensor(positions), self.kv,
                     torch.tensor(smap), torch.tensor(tables), torch.tensor(lens),
                     torch.tensor(qsl), n_dec, len(rows) - n_dec, max(lens))


def ref(hf, ids):
    with torch.no_grad():
        return hf(input_ids=torch.tensor([ids])).logits[0]


def close(got, want):
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)


def test_unwrap_and_registry_resolve_the_text_tower(pair):
    _, model, text_cfg = pair
    assert get_text_tower_unwrap("Qwen3_5MoeForConditionalGeneration") is not None
    assert get_model_class("Qwen3_5MoeForCausalLM") is TndQwen3_5MoeForCausalLM
    assert isinstance(model, TndQwen3_5MoeForCausalLM)
    assert model.kv_pool_layers == 1 and model.num_linear_layers == 3
    # 3 layers x (conv window 128 x 4 x 2 B + recurrent 4 x 16 x 16 x 4 B + applied position 4 B)
    assert linear_state_bytes_per_request(text_cfg) == 3 * (128 * 4 * 2 + 4 * 16 * 16 * 4 + 4)
    # the block pool prices the one full-attention layer only: K and V, 2 heads x 32, 16 slots
    spec = model.kv_cache_spec(16, dtype=torch.float32)
    assert spec.bytes_per_block(16) == 1 * 2 * 2 * 32 * 16 * 4
    with pytest.raises(ValueError, match="fp8"):
        model.kv_cache_spec(16, dtype=torch.bfloat16, kv_dtype=torch.float8_e4m3fn)


def test_prefill_then_mixed_decode_and_prefill_equal_transformers(pair):
    """Case 1. Request 0: a 7-token prompt, then one decode token. Request 1: a 5-token prompt
    in the same step as request 0's decode. Pages are 4 slots, so both cross a page edge."""
    hf, model, _ = pair
    a, b = [5, 17, 3, 88, 41, 9, 60], [7, 101, 2, 33, 64]
    cache = Cache(model)
    close(cache.step(model, [(0, a, 0)], [0]), ref(hf, a))
    out = cache.step(model, [(0, [12], len(a)), (1, b, 0)], [0, 1])
    close(out[0], ref(hf, a + [12])[-1])
    close(out[1:], ref(hf, b))
    out = cache.step(model, [(0, [44], len(a) + 1), (1, [90], len(b))], [0, 1])
    close(out[0], ref(hf, a + [12, 44])[-1])
    close(out[1], ref(hf, b + [90])[-1])


def test_a_reused_slot_starts_from_zero_state(pair):
    """Case 2. Request 2 takes slot 0 after request 0 left it full of state; its first
    position is 0, so its logits are transformers' on its own tokens."""
    hf, model, _ = pair
    cache = Cache(model)
    a, c = [5, 17, 3, 88, 41, 9, 60], [11, 22, 33]
    cache.step(model, [(0, a, 0)], [0])
    cache.step(model, [(0, [12], len(a))], [0])
    assert bool(model._state.ssm[:, 0].abs().sum() > 0)
    close(cache.step(model, [(2, c, 0)], [0]), ref(hf, c))
    close(cache.step(model, [(2, [7], len(c))], [0])[0], ref(hf, c + [7])[-1])


def test_a_dead_graph_row_writes_only_the_trash_slot(pair):
    """Case 3. A padded decode row (slot_mapping -1) whose stale block table names a live
    request's first block must leave that request's state alone."""
    hf, model, _ = pair
    cache = Cache(model)
    a = [5, 17, 3, 88]
    cache.step(model, [(0, a, 0)], [0])
    conv0, ssm0 = model._state.conv[:, 0].clone(), model._state.ssm[:, 0].clone()
    # row 0 is a dead copy of request 0 (same first block), row 1 is request 1's prompt
    cache.step(model, [(0, [9], len(a)), (1, [3, 4, 5], 0)], [-1, 1], dead=(0,))
    assert torch.equal(model._state.conv[:, 0], conv0)
    assert torch.equal(model._state.ssm[:, 0], ssm0)
    close(cache.step(model, [(0, [12], len(a))], [0])[0], ref(hf, a + [12])[-1])


def test_two_chunks_through_a_linear_layer_equal_one_run(pair):
    """Case 4. The conv and recurrent state carry a prompt across a chunk boundary (a chunk
    of 6, then 7 more: the second starts mid-conv-window and mid delta-rule chunk)."""
    _, model, _ = pair
    layer = model.layers[0].linear_attn
    store = model._state
    torch.manual_seed(1)
    x = torch.randn(13, model.hidden_size)
    bt = torch.tensor([[8, 9, 10, 11]])

    def run(xs, start):
        n = xs.shape[0]
        store.bind(bt.numpy(), [2])
        rows = StepRows(store, torch.arange(start, start + n), torch.arange(n), bt,
                        torch.tensor([0, n]), 0, 1)
        with torch.no_grad():
            return layer(xs, store, rows)

    whole = run(x, 0)
    first = run(x[:6], 0)
    second = run(x[6:], 6)
    close(torch.cat([first, second]), whole)


def test_bind_leaves_one_slot_per_block_after_startup_batches(pair):
    """The start-up probe and pricing batches bind several slots to block 0. A request that
    later takes block 0 on one of those slots must be the only owner of block 0, or its rows
    would resolve to the lowest slot naming it (found by review, 2026-12-08)."""
    from tnd.models.qwen3_5_moe import LinearStateStore
    store = LinearStateStore(layers=1, slots=4, conv_dim=4, conv_k=4, value_heads=1, key_dim=2,
                             value_dim=2, conv_dtype=torch.float32, device="cpu")
    zeros = torch.zeros(3, 4, dtype=torch.int64).numpy()
    store.bind(zeros, [0, 1, 2])                      # a pricing batch: every row on block 0
    store.bind(torch.tensor([[0, 1]]).numpy(), [2])   # a real request: slot 2, block 0
    assert list(store.owner_host) == [-1, -1, 0, -1]
    assert torch.equal(store.owner, torch.tensor([-1, -1, 0, -1]))



class _OomAt:
    """Raise ``torch.OutOfMemoryError`` at the ``n``-th torch call of a forward that allocates.

    An out-of-memory comes from an allocation, so in-place writes (``index_copy_``, ``copy_``,
    ``__setitem__``: every name ending in ``_``) are not counted and never raise. ``n = 0``
    counts only: ``calls`` is then the number of allocating calls the forward made."""

    def __init__(self, n: int):
        from torch.overrides import TorchFunctionMode

        outer = self
        self.n, self.calls, self.fired = n, 0, False

        class _Mode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                name = getattr(func, "__name__", "")
                if not (name.endswith("_") or name == "__setitem__"):
                    outer.calls += 1
                    if outer.calls == outer.n:
                        outer.fired = True
                        raise torch.OutOfMemoryError("CUDA out of memory (injected by the test)")
                return func(*args, **(kwargs or {}))

        self.mode = _Mode()


def test_an_out_of_memory_retry_advances_the_linear_state_once(pair):
    """. A step that runs out of memory part-way and is run again (the serve loop's
    `undo_failed_rows` keeps a decode row running at the same position) must leave the
    linear layers' state as one clean run of that step does, at every point the forward can
    fail. The step holds a decode row (request 0) and a later prompt chunk (request 1, from
    position 3). Before the fix the linear layers that ran before the failure applied the
    step's tokens twice."""
    _, model, _ = pair
    a, b = [5, 17, 3, 88, 41, 9, 60], [7, 101, 2, 33, 64]
    step_a = [(0, a, 0), (1, b[:3], 0)]
    step_b = [(0, [12], len(a)), (1, b[3:], 3)]
    step_c = [(0, [44], len(a) + 1), (1, [90], len(b))]

    def fresh():
        model.allocate_request_state(SLOTS, "cpu")
        cache = Cache(model)
        cache.step(model, step_a, [0, 1])
        return cache

    cache = fresh()
    count = _OomAt(0)
    with count.mode:
        want_b = cache.step(model, step_b, [0, 1])
    want_conv, want_ssm = model._state.conv.clone(), model._state.ssm.clone()
    want_c = cache.step(model, step_c, [0, 1])
    assert count.calls > 50

    for n in range(1, count.calls + 1):
        cache = fresh()
        inject = _OomAt(n)
        with pytest.raises(torch.OutOfMemoryError):
            with inject.mode:
                cache.step(model, step_b, [0, 1])
        # what the runner does on the failure path (`GenerationModelRunner.recover_after_oom`)
        recover = getattr(model, "recover_after_oom", None)
        if recover is not None:
            recover()
        got_b = cache.step(model, step_b, [0, 1])
        assert torch.equal(got_b, want_b), f"logits differ after a failure at call {n}"
        assert torch.equal(model._state.conv, want_conv), f"conv state, failure at call {n}"
        assert torch.equal(model._state.ssm, want_ssm), f"recurrent state, failure at call {n}"
        assert torch.equal(cache.step(model, step_c, [0, 1]), want_c), f"next step, call {n}"


def test_a_failure_before_the_next_step_binds_keeps_the_last_step(pair):
    """, review finding 1. A step with a later prompt chunk succeeds and leaves its saved
    copy. The next step fails before its first forward (the runner calls `begin_served_step`
    first, then may run out of memory before it binds); recovering must not roll back the
    step that succeeded."""
    _, model, _ = pair
    model.allocate_request_state(SLOTS, "cpu")
    cache = Cache(model)
    b = [7, 101, 2, 33, 64]
    cache.step(model, [(1, b[:3], 0)], [1])
    cache.step(model, [(1, b[3:], 3)], [1])          # a later chunk: slot 1 is saved, then advanced
    after = model._state.ssm.clone(), model._state.conv.clone()
    model.begin_served_step()                         # the next served step starts ...
    model.recover_after_oom()                         # ... and fails before it binds
    assert torch.equal(model._state.ssm, after[0]) and torch.equal(model._state.conv, after[1])

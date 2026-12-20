"""`TndQwen3XMoeForCausalLM` (Qwen3.5/3.6-MoE) against Hugging Face transformers, on a CPU.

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
  4. a prompt run as two chunks through the linear-attention layer equals one run;
  5. a prompt padded to a CUDA-graph bucket (pad tokens: `slot_mapping` -1) gives the same
     outputs and leaves the same state as the bare prompt, and `StepRows` reads nothing back
     from the device while it builds the padded row.

Needs transformers with `qwen3_5_moe` (>= 5.2); skipped without it.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen3_5_moe")

from tnd.kv_cache import PagedKVCache  # noqa: E402
from tnd.model_loader import load_model  # noqa: E402
from tnd.models import get_model_class, get_text_tower_unwrap  # noqa: E402
from tnd.models.qwen3_x_moe import (  # noqa: E402
    StepRows, TndQwen3XMoeForCausalLM, linear_state_bytes_per_request, linear_state_store_rows)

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
    model.allocate_request_state(SLOTS, "cpu", block_size=PAGE)
    return hf, model, text_cfg


class Cache:
    """A CPU paged cache of the full-attention layers, one fixed block range per request."""

    def __init__(self, model, n_requests=4, blocks_per_request=8, host=False):
        self.bpr = blocks_per_request
        # Hand the forward its host rows as the runner does (`_hand_host_inputs`): H5.
        self.host = host
        self.kv = PagedKVCache(num_layers=model.kv_pool_layers, num_kv_heads=model.num_kv_heads,
                               head_dim=model.head_dim, num_blocks=n_requests * blocks_per_request,
                               block_size=PAGE, dtype=torch.float32, device="cpu")
        self.kv._flashinfer_runner = None

    def step(self, model, rows, slots, dead=(), tables=None):
        """`rows`: [(request, new_token_ids, tokens_already_cached)], decodes first;
        `slots`: each row's engine request slot. `dead`: row indices to mark as CUDA-graph pad
        rows (slot_mapping -1). `tables`: each row's block table (default: the request's own
        fixed block range); a prefix-cache hit shares the first blocks of another request."""
        tokens, positions, smap, qsl, lens = [], [], [], [0], []
        if tables is None:
            tables = [list(range(req * self.bpr, (req + 1) * self.bpr)) for req, _n, _c in rows]
        for i, (req, new, cached) in enumerate(rows):
            tokens += new
            positions += list(range(cached, cached + len(new)))
            smap += [-1 if i in dead else tables[i][p // PAGE] * PAGE + p % PAGE
                     for p in range(cached, cached + len(new))]
            qsl.append(qsl[-1] + len(new))
            lens.append(cached + len(new))
        n_dec = sum(1 for _, new, cached in rows if len(new) == 1 and cached > 0)
        starts = [cached for _r, _n, cached in rows]
        model.bind_request_slots(torch.tensor(tables).numpy(), list(slots), starts,
                                 [len(new) for _r, new, _c in rows])
        if self.host:
            model._host_rows = (np.asarray(qsl, dtype=np.int32),
                                np.asarray(positions, dtype=np.int64))
        try:
            return model(torch.tensor(tokens), torch.tensor(positions), self.kv,
                         torch.tensor(smap), torch.tensor(tables), torch.tensor(lens),
                         torch.tensor(qsl), n_dec, len(rows) - n_dec, max(lens))
        finally:
            model._host_rows = None


def ref(hf, ids):
    with torch.no_grad():
        return hf(input_ids=torch.tensor([ids])).logits[0]


def close(got, want):
    torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)


def test_unwrap_and_registry_resolve_the_text_tower(pair):
    _, model, text_cfg = pair
    assert get_text_tower_unwrap("Qwen3_5MoeForConditionalGeneration") is not None
    assert get_model_class("Qwen3_5MoeForCausalLM") is TndQwen3XMoeForCausalLM
    assert isinstance(model, TndQwen3XMoeForCausalLM)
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
        store.bind(bt.numpy(), [2], [start], [n])
        rows = StepRows(store, torch.arange(start, start + n), torch.arange(n), bt,
                        torch.tensor([0, n]), 0, 1)
        with torch.no_grad():
            return layer(xs, store, rows)

    whole = run(x, 0)
    first = run(x[:6], 0)
    second = run(x[6:], 6)
    close(torch.cat([first, second]), whole)


def test_a_prefix_hit_sharing_a_live_requests_first_block_keeps_its_own_slot(pair):
    """Case 5 (P3 fault, H100 screen 2026-12-11). Request 3 hits request 0's cached prefix:
    its block table starts with request 0's first block, and its slot holds the state after
    that prefix (a checkpoint restore, emulated by copying a cold run's slot). It then runs in
    the same steps as request 0's decode rows. Each row must read and write its own slot, so
    both equal transformers. A first-block key gave both rows one slot.

    The hit's tail is one token per step, a decode row: the CPU prompt path
    (`prefill_attention`, SDPA over the new tokens) does not read a cached prefix, so a longer
    tail cannot be checked against transformers on a CPU."""
    hf, model, _ = pair
    cache = Cache(model)
    a = [5, 17, 3, 88, 41, 9, 60, 23]                 # request 0: two full pages
    close(cache.step(model, [(0, a, 0)], [0]), ref(hf, a))
    # request 2 computes the shared prefix cold on slot 2; its state is the "checkpoint"
    cache.step(model, [(2, a[:PAGE], 0)], [2])
    store = model._state
    store.conv[:, 1].copy_(store.conv[:, 2])
    store.ssm[:, 1].copy_(store.ssm[:, 2])
    store.applied[:, 1].copy_(store.applied[:, 2])
    own_table = list(range(0, cache.bpr))
    hit_table = own_table[:1] + list(range(3 * cache.bpr + 1, 4 * cache.bpr))  # shares block 0
    collisions = store.key_collisions
    a0, b = list(a), a[:PAGE]
    for t0, t1 in ((12, 7), (44, 90), (3, 101), (61, 2)):   # crosses request 3's page edge
        out = cache.step(model, [(0, [t0], len(a0)), (3, [t1], len(b))], [0, 1],
                         tables=[own_table, hit_table])
        a0, b = a0 + [t0], b + [t1]
        close(out[0], ref(hf, a0)[-1])
        close(out[1], ref(hf, b)[-1])
    assert store.key_collisions == collisions


def test_bind_leaves_one_slot_per_block_after_startup_batches(pair):
    """The start-up probe and pricing batches bind several slots to block 0. A request that
    later takes block 0 on one of those slots must be the only owner of block 0, or its rows
    would resolve to the lowest slot naming it (found by review, 2026-12-08)."""
    from tnd.models.qwen3_x_moe import LinearStateStore
    store = LinearStateStore(layers=1, slots=4, conv_dim=4, conv_k=4, value_heads=1, key_dim=2,
                             value_dim=2, conv_dtype=torch.float32, device="cpu",
                             block_size=2)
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


@pytest.mark.parametrize("host", [False, True], ids=["device-rows", "host-rows"])
def test_an_out_of_memory_retry_advances_the_linear_state_once(pair, host):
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
        model.allocate_request_state(SLOTS, "cpu", block_size=PAGE)
        cache = Cache(model, host=host)
        cache.step(model, step_a, [0, 1])
        return cache

    cache = fresh()
    if host:
        model.begin_served_step()       # the runner's order: begin, bind, forward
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
    model.allocate_request_state(SLOTS, "cpu", block_size=PAGE)
    cache = Cache(model)
    b = [7, 101, 2, 33, 64]
    cache.step(model, [(1, b[:3], 0)], [1])
    cache.step(model, [(1, b[3:], 3)], [1])          # a later chunk: slot 1 is saved, then advanced
    after = model._state.ssm.clone(), model._state.conv.clone()
    model.begin_served_step()                         # the next served step starts ...
    model.recover_after_oom()                         # ... and fails before it binds
    assert torch.equal(model._state.ssm, after[0]) and torch.equal(model._state.conv, after[1])


class _NoDeviceRead:
    """Fails any read of a tensor's values back to the host while it is active: `tolist`,
    `item`, `bool`, `int`, `numpy`, `cpu` and `__array__`. On a GPU each of these waits for
    every kernel queued before it."""

    NAMES = ("tolist", "item", "__bool__", "__int__", "__index__", "__float__", "numpy",
             "cpu", "__array__")

    def __enter__(self):
        self.saved = {n: getattr(torch.Tensor, n) for n in self.NAMES}

        def refuse(name):
            def f(self, *a, **k):
                raise AssertionError(f"StepRows read a tensor back to the host: Tensor.{name}")
            return f
        for n in self.NAMES:
            setattr(torch.Tensor, n, refuse(n))
        return self

    def __exit__(self, *exc):
        for n, f in self.saved.items():
            setattr(torch.Tensor, n, f)


def _run_steps(model, host, guard):
    """Case 1, a chunked prompt, a dead pad row and a prefix hit on a fresh state, through one
    `StepRows` path. Returns every step's logits and the final linear state."""
    import tnd.models.qwen3_x_moe as q
    model.allocate_request_state(SLOTS, "cpu", block_size=PAGE)
    cache = Cache(model, host=host)
    real = q.StepRows.__init__

    def checked(self, *a, **k):
        if guard:
            with _NoDeviceRead():
                return real(self, *a, **k)
        return real(self, *a, **k)
    q.StepRows.__init__ = checked
    try:
        a, b = [5, 17, 3, 88, 41, 9, 60, 23], [7, 101, 2, 33, 64]
        own = [list(range(r * cache.bpr, (r + 1) * cache.bpr)) for r in range(4)]
        hit = own[0][:1] + own[3][1:]                     # shares request 0's first block
        out = [cache.step(model, [(0, a, 0), (1, b[:3], 0)], [0, 1]),
               cache.step(model, [(0, [12], len(a)), (1, b[3:], 3)], [0, 1]),   # later chunk
               cache.step(model, [(0, [44], len(a) + 1), (2, [9, 8, 7], 0)], [0, 2]),
               cache.step(model, [(0, [9], len(a) + 2), (1, [90], len(b))], [-1, 1],
                          dead=(0,)),                     # a dead pad row
               cache.step(model, [(0, [61], len(a) + 2), (3, a[PAGE:PAGE + 3], PAGE)],
                          [0, 3], tables=[own[0], hit])]   # a hit: starts on a block edge
    finally:
        q.StepRows.__init__ = real
    st = model._state
    return out, (st.conv.clone(), st.ssm.clone(), st.applied.clone())


def test_host_rows_give_the_same_logits_and_state_with_no_device_read(pair):
    """H5 ( lane G). With the runner's host rows, `StepRows` takes the row ranges and
    positions from the host and reads nothing back from the device; every logit and the whole
    linear state equal the device-read path bit for bit. The same guard fails the device-read
    path, so the guard does catch a read."""
    _, model, _ = pair
    want, want_state = _run_steps(model, host=False, guard=False)
    got, got_state = _run_steps(model, host=True, guard=True)
    for i, (g, w) in enumerate(zip(got, want)):
        assert torch.equal(g, w), f"logits of step {i} differ"
    for g, w in zip(got_state, want_state):
        assert torch.equal(g, w)
    with pytest.raises(AssertionError, match="read a tensor back"):
        _run_steps(model, host=False, guard=True)


def test_host_rows_refuse_a_served_step_that_skipped_bind(pair):
    """H5. The host-rows path drops the device-side binding check; its host check is
    `LinearStateStore.unbound`: a served step (`begin_served_step`) whose forward comes
    before `bind_request_slots` raises instead of reading the last step's owners."""
    _, model, _ = pair
    model.allocate_request_state(SLOTS, "cpu", block_size=PAGE)
    cache = Cache(model, host=True)
    cache.step(model, [(0, [5, 17, 3], 0)], [0])
    model.begin_served_step()
    model._host_rows = (np.asarray([0, 1], dtype=np.int32), np.asarray([3]))
    try:
        with pytest.raises(RuntimeError, match="without bind_request_slots"):
            model(torch.tensor([9]), torch.tensor([3]), cache.kv, torch.tensor([3]),
                  torch.tensor([list(range(cache.bpr))]), torch.tensor([4]),
                  torch.tensor([0, 1]), 1, 0, 4)
    finally:
        model._host_rows = None


def test_host_rows_for_another_batch_are_refused(pair):
    """H5. Host rows whose row or token count differs from the forward's describe another
    batch; indexing with them would read the wrong rows' positions."""
    _, model, _ = pair
    model.allocate_request_state(SLOTS, "cpu", block_size=PAGE)
    cache = Cache(model)
    model.bind_request_slots(np.asarray([list(range(cache.bpr))]), [0], [0], [3])
    model._host_rows = (np.asarray([0, 2], dtype=np.int32), np.asarray([0, 1]))
    try:
        with pytest.raises(ValueError, match="another batch"):
            model(torch.tensor([5, 17, 3]), torch.tensor([0, 1, 2]), cache.kv,
                  torch.tensor([0, 1, 2]), torch.tensor([list(range(cache.bpr))]),
                  torch.tensor([3]), torch.tensor([0, 3]), 0, 1, 3)
    finally:
        model._host_rows = None


def test_prompt_graph_rows_leave_the_state_of_the_bare_prompt(pair):
    """Case 5. A prompt graph's rows (`StepRows._graph_rows`, plan W2.5): 7 real tokens in one
    row, a zero-length filler row and a pad row that fills the bucket of 70, so the real tokens
    fill part of the first delta-rule chunk of 64. Pad tokens carry `slot_mapping` -1 and
    position 0, as `PrefillCUDAGraphRunner` writes them. The real row's outputs and the state
    its slot keeps (conv window, recurrent state, applied position) equal the bare prompt's.
    `StepRows` runs under `_NoDeviceRead`, as a graph capture requires."""
    _, model, _ = pair
    layer = model.layers[0].linear_attn
    store = model._state
    n, bucket = 7, 70
    assert bucket > 64 > n
    torch.manual_seed(3)
    x = torch.randn(n, model.hidden_size)
    bare_bt = torch.tensor([[16, 17, 18, 19]])
    graph_bt = torch.tensor([[24, 25, 26, 27], [0, 0, 0, 0], [0, 0, 0, 0]])

    store.bind(bare_bt.numpy(), [1], [0], [n])
    rows = StepRows(store, torch.arange(n), torch.arange(n), bare_bt, torch.tensor([0, n]), 0, 1)
    with torch.no_grad():
        want = layer(x, store, rows)
    slot = lambda s: (store.conv[0, s].clone(), store.ssm[0, s].clone(),   # noqa: E731
                      store.applied[0, s].clone())
    want_state = slot(1)

    padded = torch.cat([x, torch.randn(bucket - n, model.hidden_size)])   # pad rows: any value
    positions = torch.cat([torch.arange(n), torch.zeros(bucket - n, dtype=torch.long)])
    slot_mapping = torch.cat([torch.arange(n), torch.full((bucket - n,), -1)])
    store.bind(graph_bt.numpy(), [3, -1, -1], [0, 0, 0], [n, 0, 0])
    with _NoDeviceRead():
        rows = StepRows(store, positions, slot_mapping, graph_bt,
                        torch.tensor([0, n, n, bucket]), 0, 3, graph_rows=True)
    assert rows.continuing == []
    with torch.no_grad():
        got = layer(padded, store, rows)
    close(got[:n], want)
    for g, w in zip(slot(3), want_state):
        close(g, w)


def test_prompt_graph_rows_refuse_decode_rows(pair):
    _, model, _ = pair
    store = model._state
    bt = torch.tensor([[16, 17, 18, 19], [24, 25, 26, 27]])
    with pytest.raises(ValueError, match="prompt rows and no decode rows"):
        StepRows(store, torch.arange(4), torch.arange(4), bt, torch.tensor([0, 1, 4]), 1, 1,
                 graph_rows=True)


def _linear_step(layer, store, batch, kernels: bool):
    """One forward of a linear layer over `batch`, decodes first: `[(slot, x [n, hidden],
    first position, decode?, dead?)]`. A dead row is a CUDA-graph pad row: `slot_mapping` -1, no
    slot, and a stale block table that names slot 0's block. The kernel branch (`kernels`) runs the
    vendored Triton kernels on CPU tensors under the interpreter: one conv and one chunk launch
    for all prompt rows. The torch branch runs one prompt row at a time."""
    import tnd.models.qwen3_x_moe as q

    x = torch.cat([b[1] for b in batch])
    lens = [b[1].shape[0] for b in batch]
    starts = [b[2] for b in batch]
    positions = torch.cat([torch.arange(s, s + n) for s, n in zip(starts, lens)])
    slot_mapping = torch.cat([torch.full((n,), -1) if b[4] else torch.arange(n)
                              for b, n in zip(batch, lens)])
    qsl = torch.tensor([0] + lens).cumsum(0)
    bt = torch.tensor([[10 if b[4] else 10 * (b[0] + 1)] for b in batch])   # one block each
    nd = sum(1 for b in batch if b[3])
    store.bind(bt.numpy(), [-1 if b[4] else b[0] for b in batch], starts, lens)
    rows = StepRows(store, positions, slot_mapping, bt, qsl, nd, len(batch) - nd)
    saved = (q._GDN_KERNELS, q._GDN_KERNELS_ON_CPU)
    q._GDN_KERNELS, q._GDN_KERNELS_ON_CPU = (False if kernels else saved[0]), kernels
    try:
        with torch.no_grad():
            return layer(x, store, rows)
    finally:
        q._GDN_KERNELS, q._GDN_KERNELS_ON_CPU = saved


def test_prompt_rows_share_one_kernel_launch_and_equal_the_per_row_path(pair):
    """ (plan W2.5). A step with a decode row and two prompt rows (slot 0 continues
    a stored 6-token prompt with 70 tokens, which spans two delta-rule chunks; slot 1 starts
    with 5) runs one conv and one chunk launch for both prompt rows on the kernel branch.
    The outputs and the conv window, recurrent state and `applied` of every slot equal the
    torch branch, which runs one row at a time. Then the same with a dead pad row between the
    two prompt rows (its stale block table names slot 0): slot 0 keeps the live row's state.
    Runs only under `TRITON_INTERPRET=1` with Triton installed (`kernel-preflight` image)."""
    pytest.importorskip("triton")
    from tnd.kernels.gdn import _utils as gdn_utils
    if not gdn_utils.INTERPRET:
        pytest.skip("the kernel branch runs on CPU tensors only under TRITON_INTERPRET=1")
    from test_fused_moe_triton_align import _interpreter_scalar_index_shim
    _interpreter_scalar_index_shim()

    _, model, _ = pair
    layer = model.layers[0].linear_attn
    gen = torch.Generator().manual_seed(7)
    rand = lambda n: torch.randn(n, model.hidden_size, generator=gen)    # noqa: E731
    base = copy.deepcopy(model._state)
    _linear_step(layer, base, [(0, rand(6), 0, False, False), (3, rand(9), 0, False, False)],
                 kernels=False)

    for dead in (False, True):
        batch = [(3, rand(1), 9, True, False), (0, rand(70), 6, False, False),
                 (1, rand(5), 0, False, False)]
        if dead:
            batch.insert(2, (2, rand(3), 4, False, True))
        torch_store, kernel_store = copy.deepcopy(base), copy.deepcopy(base)
        want = _linear_step(layer, torch_store, batch, kernels=False)
        got = _linear_step(layer, kernel_store, batch, kernels=True)
        live = torch.cat([torch.full((b[1].shape[0],), not b[4]) for b in batch])
        torch.testing.assert_close(got[live], want[live], rtol=1e-3, atol=1e-3)
        for s in range(SLOTS):
            torch.testing.assert_close(kernel_store.ssm[0, s], torch_store.ssm[0, s],
                                       rtol=1e-3, atol=1e-3, msg=lambda m: f"slot {s} ssm: {m}")
            torch.testing.assert_close(kernel_store.conv[0, s], torch_store.conv[0, s],
                                       rtol=1e-3, atol=1e-3, msg=lambda m: f"slot {s} conv: {m}")
            assert int(kernel_store.applied[0, s]) == int(torch_store.applied[0, s]), s
        assert int(kernel_store.applied[0, 0]) == 75 and int(kernel_store.applied[0, 1]) == 4


def test_the_store_holds_the_rows_that_the_sizing_counts(pair):
    # `allocate_request_state` and `serve.py` price `linear_state_store_rows(slots)` rows: the
    # slots (two at least, for the start-up probe) plus the trash row. Copilot, PR 1254: both
    # counted the slots alone, 61.9 MiB short at 2 or more slots and 123.8 MiB short at 1.
    _, model, _ = pair
    assert model._state.conv.shape[1] == linear_state_store_rows(SLOTS)
    assert [linear_state_store_rows(n) for n in (1, 2, 5)] == [3, 3, 6]


def _moe_block(text_cfg, quantization_config):
    """A `Qwen3XSparseMoeBlock` built from a copy of the loaded text config."""
    import copy

    from tnd.models.qwen3_x_moe import Qwen3XSparseMoeBlock, qwen3_x_moe_config_view
    cfg = copy.deepcopy(text_cfg)
    cfg.quantization_config = quantization_config
    return Qwen3XSparseMoeBlock(qwen3_x_moe_config_view(cfg), 0)


def test_a_block_fp8_config_builds_per_expert_experts_and_other_methods_still_refuse(pair):
    """The FP8 checkpoint's `quantization_config` is accepted and keeps `DeepseekMoE`'s
    per-expert ModuleList; any other method raises and names itself."""
    _, _, text_cfg = pair
    fp8 = dict(quant_method="fp8", fmt="e4m3", activation_scheme="dynamic",
               weight_block_size=[128, 128])
    block = _moe_block(text_cfg, fp8)
    assert block._expert_layout == "per_expert"
    assert isinstance(block.experts, torch.nn.ModuleList) and len(block.experts) == 8
    assert _moe_block(text_cfg, None)._expert_layout == "stacked"
    with pytest.raises(NotImplementedError, match="awq"):
        _moe_block(text_cfg, dict(quant_method="awq", bits=4))
    with pytest.raises(NotImplementedError, match="fp8"):
        _moe_block(text_cfg, dict(quant_method="fp8"))        # no weight_block_size


def test_per_expert_experts_give_the_stacked_layouts_forward_and_a_missed_key_fails_loud(pair):
    """Weights copied from a stacked block into a per-expert block give the same output and
    the same `w1` / `w2`; an expert left at zero (its key matched nothing) raises."""
    _, _, text_cfg = pair
    fp8 = dict(quant_method="fp8", fmt="e4m3", activation_scheme="dynamic",
               weight_block_size=[128, 128])
    torch.manual_seed(1)
    stacked = _moe_block(text_cfg, None)
    per = _moe_block(text_cfg, fp8)
    with torch.no_grad():
        for p in stacked.parameters():
            p.normal_(std=0.15)
        per.gate.weight.copy_(stacked.gate.weight)
        per.shared_expert.load_state_dict(stacked.shared_expert.state_dict())
        per.shared_expert_gate.weight.copy_(stacked.shared_expert_gate.weight)
        for e, mlp in enumerate(per.experts):
            mlp.gate_up_proj.weight.copy_(stacked.experts.gate_up_proj[e])
            mlp.down_proj.weight.copy_(stacked.experts.down_proj[e])
    x = torch.randn(5, text_cfg.hidden_size)
    want = stacked(x)
    unloaded = _moe_block(text_cfg, fp8)
    with torch.no_grad():                     # what the loader leaves for a key it never matched
        for mlp in unloaded.experts:
            mlp.gate_up_proj.weight.zero_()
            mlp.down_proj.weight.zero_()
    with pytest.raises(RuntimeError, match="not loaded"):
        unloaded.process_weights_after_loading()
    torch.testing.assert_close(per(x), want, rtol=1e-5, atol=1e-5)
    per.process_weights_after_loading()
    stacked.process_weights_after_loading()
    torch.testing.assert_close(per.w1, stacked.w1)
    torch.testing.assert_close(per.w2, stacked.w2)

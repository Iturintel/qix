"""DeepSeek-V4.1 in the serving path, behind TND_V41_SERVE=1 (CPU).

Part of V4.1 serving, Phase B.

What is pinned:
1. Without the flag V4.1 is still refused; with it, a valid config passes and a
   broken one still raises.
2. The server's config adapter names V4.1, carries the fields the runner reads,
   and does NOT route V4.1 to the V4 KV cache.
3. ``V41ServeModel.kv_bytes_per_block`` equals the bytes the paged runner
   actually allocates per block.
4. End to end through ``tnd.model_loader.load_model``: a synthetic checkpoint in
   the real formats (FP8 32x32, packed FP4, FP8 Engram) loads exactly, the RoPE
   tables are rebuilt after ``to_empty``, and the served model's logits equal an
   eager ``V41Model`` loaded from the same tensors, bit for bit.
5. What is not built is refused by name: speculative verify rows (DSpark D2).
   Expert parallelism is served since placement plan Phase 2 (tests/test_ep_v41_serving.py).
6. serve.py reads V4.1's nested ``text_config``: the routed-expert count and the
   tensor-parallel refusal.

    /opt/homebrew/bin/python3.11 -m pytest tests/test_deepseek_v41_serve_wiring.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16
_FLAG = {"TND_V41_SERVE": "1"}


def _tiny():
    from deepseek_v41_reference import tiny_hf_config
    from tnd.models.deepseek_v41 import V41Config
    from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
    raw = tiny_hf_config()
    cfg = V41Config.from_dict(raw)
    hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(cfg.vocab_size)), 2,
                         cfg.vocab_size)
    return raw, cfg, hasher


@unittest.skipIf(torch is None, "torch not installed")
class Refusal(unittest.TestCase):
    def test_refused_without_the_flag(self):
        from tnd.models.deepseek_v41 import refuse_deepseek_v41
        raw, _, _ = _tiny()
        with mock.patch.dict(os.environ, {"TND_V41_SERVE": "0"}):
            with self.assertRaises(NotImplementedError):
                refuse_deepseek_v41(raw)

    def test_allowed_with_the_flag_but_a_broken_config_still_raises(self):
        from tnd.models.deepseek_v41 import refuse_deepseek_v41
        raw, _, _ = _tiny()
        with mock.patch.dict(os.environ, _FLAG):
            self.assertIsNone(refuse_deepseek_v41(raw))
            broken = json.loads(json.dumps(raw))
            del broken["text_config"]["compress_ratios"]
            with self.assertRaises(ValueError):
                refuse_deepseek_v41(broken)


@unittest.skipIf(torch is None, "torch not installed")
class ConfigAdapter(unittest.TestCase):
    def test_fields_and_not_the_v4_cache(self):
        from tnd.kv_cache import v4_ratios_sliced
        from tnd.models.deepseek_v41_serve import hf_config_for
        raw, cfg, _ = _tiny()
        hf = hf_config_for(raw, "tiny")
        self.assertEqual(hf.model_type, "deepseek_v41")
        self.assertEqual(hf.architectures, ["DeepseekV41ForCausalLM"])
        self.assertEqual((hf.num_hidden_layers, hf.hidden_size, hf.vocab_size),
                         (cfg.n_layers, cfg.dim, cfg.vocab_size))
        self.assertEqual((hf.num_attention_heads, hf.num_key_value_heads, hf.head_dim),
                         (cfg.n_heads, 1, cfg.head_dim))
        self.assertEqual(hf.max_position_embeddings, 64 * 4)   # YaRN original x factor
        self.assertIs(hf.v41, hf.v41)
        self.assertFalse(hasattr(hf, "compress_ratios"))
        self.assertIsNone(v4_ratios_sliced(hf))


@unittest.skipIf(torch is None, "torch not installed")
class ServeModel(unittest.TestCase):
    def setUp(self):
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel
        _, cfg, hasher = _tiny()
        self.model = V41ServeModel(V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256,
                                            eager_caches=False))

    def test_contract_attributes(self):
        self.assertTrue(self.model.handles_context_prefill)
        self.assertTrue(self.model.paged_context_prefill)
        self.assertFalse(self.model.supports_cuda_graph)
        self.assertFalse(hasattr(self.model.model, "window"), "eager caches were allocated")

    def test_bytes_per_block_equal_the_runner_allocation(self):
        pool = types.SimpleNamespace(num_blocks=8, block_size=BS)
        runner = self.model._runner_for(pool)
        arenas = [runner.tokens]
        for d in (runner.comp, runner.keys):
            arenas += list(d.values())
        for v in runner.pend.values():
            arenas += list(v)
        win = runner.window
        arenas += [win.vals, win.scales]
        allocated = sum(t.numel() * t.element_size() for t in arenas)
        # The runner sizes num_blocks + 1 blocks (the last is its trash block),
        # and the window arena adds one more slot: a bin for invalid writes.
        trash_slot = win.bytes_per_slot(win.n_layers, win.width)
        self.assertEqual(allocated,
                         self.model.kv_bytes_per_block(BS) * (pool.num_blocks + 1) + trash_slot)

    def test_the_pool_is_sized_once(self):
        self.model._runner_for(types.SimpleNamespace(num_blocks=8, block_size=BS))
        with self.assertRaises(RuntimeError):
            self.model._runner_for(types.SimpleNamespace(num_blocks=9, block_size=BS))

    def test_prepare_kv_cache_binds_arena_idempotently(self):
        from tnd.kv_cache import ArenaOwnedKVCache, PagedKVCache
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel

        _, cfg, hasher = _tiny()
        bs = int(cfg.window_size)
        for wp in (0, 1):
            m = V41ServeModel(V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256,
                                       eager_caches=False))
            if wp:
                m.set_window_planes(wp)
            # Non-arena caches are ignored.
            m.prepare_kv_cache(None)
            m.prepare_kv_cache(PagedKVCache(num_layers=1, num_kv_heads=1, head_dim=8,
                                            num_blocks=2, block_size=bs,
                                            dtype=torch.bfloat16, device="cpu"))
            self.assertIsNone(m._runner)

            arena = ArenaOwnedKVCache(
                num_layers=cfg.n_layers, num_kv_heads=1, head_dim=cfg.head_dim,
                num_blocks=6, block_size=bs, dtype=torch.bfloat16, device="cpu",
                arena_bytes_per_block=m.kv_bytes_per_block(bs),
            )
            m.prepare_kv_cache(arena)
            first = m._runner
            self.assertIsNotNone(first)
            self.assertEqual((first.num_blocks, first.block_size, first.window_planes), (6, bs, wp))
            # Idempotent on repeated calls with the same pool.
            m.prepare_kv_cache(arena)
            self.assertIs(m._runner, first)
            # Mismatched pool size still fails loud until unbind_kv_cache().
            other = ArenaOwnedKVCache(
                num_layers=cfg.n_layers, num_kv_heads=1, head_dim=cfg.head_dim,
                num_blocks=8, block_size=bs, dtype=torch.bfloat16, device="cpu",
                arena_bytes_per_block=m.kv_bytes_per_block(bs),
            )
            with self.assertRaises(RuntimeError):
                m.prepare_kv_cache(other)
            m.unbind_kv_cache()
            m.prepare_kv_cache(other)
            self.assertEqual(m._runner.num_blocks, 8)

    def test_speculative_verify_rows_are_refused(self):
        x = torch.zeros(3, dtype=torch.long)
        with self.assertRaisesRegex(NotImplementedError, r"\(DSpark drafting\) are not built"):
            self.model(x, torch.arange(3), kv_cache=types.SimpleNamespace(num_blocks=8, block_size=BS),
                       spec_verify_mask=torch.ones(1, dtype=torch.bool), num_verify=1)


@unittest.skipIf(torch is None, "torch not installed")
class CacheHits(unittest.TestCase):
    """The agent pattern: every turn re-sends the whole conversation (previous
    prompt + the model's reply + a new observation). The engine finds the
    previous turn's full blocks by hash and computes only the suffix. Here the
    block table shares those blocks exactly as a hit would, and each turn's
    suffix-only logits must equal a cold prefill of the whole conversation."""

    def setUp(self):
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel
        _, self.cfg, hasher = _tiny()
        torch.manual_seed(0)
        eager = V41Model(self.cfg, hasher, max_batch_size=1, max_seq_len=256)
        for p in eager.parameters():
            if p.dtype in (torch.bfloat16, torch.float32):
                torch.nn.init.normal_(p, std=0.05)
        self.eager = eager
        self.model = V41ServeModel(eager)
        self.pool = types.SimpleNamespace(num_blocks=64, block_size=BS)
        self.g = torch.Generator().manual_seed(11)

    def _call(self, toks, start, table):
        n = toks.numel()
        slots = torch.tensor([int(table[p // BS]) * BS + p % BS for p in range(start, start + n)])
        return self.model(toks, torch.arange(start, start + n), kv_cache=self.pool,
                          slot_mapping=slots, block_table=torch.tensor([table], dtype=torch.int32),
                          query_start_loc=torch.tensor([0, n]))[-1]

    def _cold(self, toks):
        self.eager.reset_caches()
        return self.eager(toks.unsqueeze(0), 0)[0]

    def test_a_growing_conversation_reuses_every_full_block(self):
        free = list(range(63, 0, -1))           # scattered, as an allocator hands them out
        table: list[int] = []
        conv = torch.randint(0, self.cfg.vocab_size, (37,), generator=self.g)
        computed = 0                             # tokens whose KV is resident
        prev_prompt = 0
        with torch.inference_mode():
            for turn in range(3):
                # The hit: every FULL block of what the previous turn computed,
                # keeping at least one token to compute (the scheduler's rewind).
                hit = min(computed // BS * BS, (conv.numel() - 1) // BS * BS)
                table = table[: hit // BS]
                while len(table) * BS < conv.numel() + 24:
                    table.append(free.pop())
                logits = self._call(conv[hit:], hit, table)
                self.assertTrue(torch.equal(logits, self._cold(conv)),
                                f"turn {turn}: a hit of {hit} tokens differs from a cold prefill")
                if turn:
                    self.assertGreater(hit, prev_prompt,
                                       f"turn {turn}: the hit must reach into the reply's blocks")
                prev_prompt = conv.numel()
                # The reply: 20 greedy tokens, then a new observation.
                reply = []
                tok = logits.argmax().view(1)
                for k in range(20):
                    reply.append(int(tok))
                    tok = self._call(tok, conv.numel() + k, table).argmax().view(1)
                computed = conv.numel() + len(reply)          # the last reply token is fed too
                obs = torch.randint(0, self.cfg.vocab_size, (11,), generator=self.g)
                conv = torch.cat([conv, torch.tensor(reply), obs])


def _write_checkpoint(d: str, ckpt: dict, raw: dict) -> None:
    from safetensors.torch import save_file
    keys = sorted(ckpt)
    shards = {"model-00001-of-00002.safetensors": [k for k in keys if not k.endswith(".scale")],
              "model-00002-of-00002.safetensors": [k for k in keys if k.endswith(".scale")]}
    where = {}
    for fn, ks in shards.items():
        save_file({k: ckpt[k].contiguous() for k in ks}, os.path.join(d, fn))
        where.update({k: fn for k in ks})
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as fh:
        json.dump({"weight_map": where}, fh)
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump(raw, fh)


@unittest.skipIf(torch is None, "torch not installed")
class EndToEndLoad(unittest.TestCase):
    """tnd.model_loader.load_model on a synthetic V4.1 checkpoint (CPU)."""

    def setUp(self):
        from test_deepseek_v41_weights import SyntheticCheckpoint
        self.sc = SyntheticCheckpoint()
        self.sc.setUp()
        self.raw, self.cfg, self.hasher = _tiny()
        self.dir = tempfile.TemporaryDirectory()
        _write_checkpoint(self.dir.name, self.sc.ckpt, self.raw)

    def tearDown(self):
        self.dir.cleanup()

    def _load(self, env=None):
        from tnd.model_loader import load_model
        with mock.patch.dict(os.environ, {**_FLAG, **(env or {})}), \
                mock.patch("tnd.models.deepseek_v41_serve.build_hasher", return_value=self.hasher):
            return load_model(self.dir.name, dtype="auto", device="cpu")

    def test_loads_exactly_and_serves_the_eager_logits(self):
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel
        from tnd.models.deepseek_v41_weights import load_v41_state
        model, hf = self._load()
        self.assertIsInstance(model, V41ServeModel)
        self.assertEqual(hf.model_type, "deepseek_v41")
        self.sc._check(model.model)   # every parameter exact; FP8 Engram kept as FP8

        eager = V41Model(self.cfg, self.hasher, max_batch_size=1, max_seq_len=256)
        load_v41_state(eager, self.sc.ckpt, self.sc.ckpt.__getitem__)
        for name in ("freqs_compressed", "freqs_plain"):
            self.assertTrue(torch.equal(getattr(model.model, name), getattr(eager, name)),
                            f"{name} was not rebuilt after to_empty")

        g = torch.Generator().manual_seed(3)
        x = torch.randint(0, self.cfg.vocab_size, (40,), generator=g)
        bt = torch.tensor([[5, 9, 2]], dtype=torch.int32)
        slots = torch.tensor([int(bt[0][p // BS]) * BS + p % BS for p in range(40)])
        pool = types.SimpleNamespace(num_blocks=16, block_size=BS)
        with torch.inference_mode():
            got = model(x, torch.arange(40), kv_cache=pool, slot_mapping=slots, block_table=bt,
                        query_start_loc=torch.tensor([0, 40]), spec_verify_mask=None,
                        num_verify=0)[-1]
            eager.reset_caches()
            want = eager(x.unsqueeze(0), 0)[0]
        self.assertTrue(torch.equal(got, want))

    def test_quantization_and_dtype_are_refused(self):
        from tnd.model_loader import load_model
        with mock.patch.dict(os.environ, _FLAG), \
                mock.patch("tnd.models.deepseek_v41_serve.build_hasher", return_value=self.hasher):
            with self.assertRaises(ValueError):
                load_model(self.dir.name, dtype="float16", device="cpu")
            with self.assertRaises(ValueError):
                load_model(self.dir.name, dtype="auto", device="cpu", quantization="fp8_e4m3fn")


@unittest.skipIf(torch is None, "torch not installed")
class ServeHelpers(unittest.TestCase):
    def setUp(self):
        self.raw, self.cfg, _ = _tiny()
        self.dir = tempfile.TemporaryDirectory()
        with open(os.path.join(self.dir.name, "config.json"), "w") as fh:
            json.dump(self.raw, fh)

    def tearDown(self):
        self.dir.cleanup()

    def test_routed_experts_and_tp_refusal_read_text_config(self):
        from tnd.serve import _declares_compress_ratios, _read_n_routed_experts
        self.assertEqual(_read_n_routed_experts(self.dir.name), self.cfg.n_routed_experts)
        self.assertTrue(_declares_compress_ratios(self.raw))
        self.assertFalse(_declares_compress_ratios({"model_type": "llama"}))
        self.assertTrue(_declares_compress_ratios({"compress_ratios": [0, 4]}))   # V4 unchanged

    def test_the_server_config_is_the_adapter_only_with_the_flag(self):
        from tnd.serve import _v41_hf_config
        with mock.patch.dict(os.environ, _FLAG):
            hf = _v41_hf_config(self.dir.name)
        self.assertEqual(hf.model_type, "deepseek_v41")
        self.assertEqual(hf.num_hidden_layers, self.cfg.n_layers)
        with mock.patch.dict(os.environ, {"TND_V41_SERVE": "0"}):
            self.assertIsNone(_v41_hf_config(self.dir.name))


if __name__ == "__main__":
    unittest.main()

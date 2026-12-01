"""MLA decode CUDA-graph parity — GPU, NO download (Phase 1 / v46).

Builds a tiny synthetic DeepSeek MLA model (random weights, MoE-as-dense,
rope_scaling=None) and proves the **MLA decode CUDA graph produces byte-identical
next tokens to the eager path** — the correctness gate for graph capture (TND has
a KV-corruption-during-capture history: v36/v43).

Flow: prefill 2 sequences into the MLA latent cache, then run one greedy decode
step both eager and via CUDAGraphRunner.run(mla_active=True); assert the argmax
tokens match. Also asserts cache memory is stable across repeated replays.

    TND_BUILD_DIR=.../build_t28 python -m pytest tests/test_mla_graph_decode.py -v
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        # Load the CUDA lib so torch.ops.tnd_paged.* + CUDAGraphBuffers register.
        import glob
        for so in glob.glob(os.path.join(_BUILD_DIR, "libtnd_paged_cuda*.so")):
            torch.ops.load_library(so)
            break
        from tnd.flashinfer_attention import mla_available
        if not mla_available():
            return False, "flashinfer.mla unavailable"
        if not hasattr(torch.classes.tnd_paged, "CUDAGraphBuffers"):
            return False, "CUDAGraphBuffers unavailable"
        import tnd.models.deepseek  # noqa: F401
        from tnd.cuda_graph import CUDAGraphRunner  # noqa: F401
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"setup error: {e}"


_OK, _SKIP = _capabilities()


def _make_config():
    """Tiny dense-MLA DeepSeek config (rope_scaling=None ⇒ sm_scale=1/sqrt(P+R))."""
    return types.SimpleNamespace(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=128,
        q_lora_rank=None,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        intermediate_size=512,
        rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        attention_bias=False,
        first_k_dense_replace=2,   # all-dense (no MoE) for this correctness test
        moe_intermediate_size=128,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        eos_token_id=0,
    )


@unittest.skipUnless(_OK, _SKIP)
class TestMLAGraphDecodeParity(unittest.TestCase):

    def setUp(self):
        import torch
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM
        from tnd.kv_cache import MLAPagedKVCache
        from tnd.flashinfer_attention import FlashInferMLADecodeRunner

        self.torch = torch
        self.dev = "cuda"
        self.dt = torch.float16
        self.cfg = _make_config()
        torch.manual_seed(1234)

        self.model = TndDeepseekV2ForCausalLM(self.cfg).to(self.dev, self.dt).eval()
        for p in self.model.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, 0.0, 0.02)
        if hasattr(self.model, "process_weights_after_loading"):
            self.model.process_weights_after_loading()

        self.page = 16
        self.max_blocks = 4
        self.num_blocks = 32
        self.cache = MLAPagedKVCache(
            num_layers=self.cfg.num_hidden_layers, num_blocks=self.num_blocks,
            block_size=self.page, kv_lora_rank=self.cfg.kv_lora_rank,
            qk_rope_head_dim=self.cfg.qk_rope_head_dim, dtype=self.dt, device=self.dev,
        )
        self.cache._mla_runner = FlashInferMLADecodeRunner(
            max_num_seqs=8, max_blocks_per_seq=self.max_blocks, page_size=self.page,
            num_heads=self.cfg.num_attention_heads, kv_lora_rank=self.cfg.kv_lora_rank,
            qk_rope_head_dim=self.cfg.qk_rope_head_dim, dtype=self.dt, device=self.dev,
        )

    def _prefill(self, prompts):
        """Prefill `prompts` (list of token-id lists); seq i uses block i."""
        import itertools
        torch = self.torch
        tok, pos, slot, bt_rows = [], [], [], []
        for i, p in enumerate(prompts):
            tok += list(p)
            pos += list(range(len(p)))
            slot += [i * self.page + j for j in range(len(p))]   # one block/seq
            bt_rows.append([i] + [0] * (self.max_blocks - 1))
        qsl = [0] + list(itertools.accumulate(len(p) for p in prompts))
        with torch.inference_mode():
            self.model(
                token_ids=torch.tensor(tok, dtype=torch.long, device=self.dev),
                positions=torch.tensor(pos, dtype=torch.long, device=self.dev),
                kv_cache=self.cache,
                slot_mapping=torch.tensor(slot, dtype=torch.int32, device=self.dev),
                block_table=torch.tensor(bt_rows, dtype=torch.int32, device=self.dev),
                seq_lens=torch.tensor([len(p) for p in prompts], dtype=torch.int32, device=self.dev),
                query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=self.dev),
                num_decodes=0, num_prefills=len(prompts), max_seq_len=max(len(p) for p in prompts),
            )

    def _decode_batch(self, prompts, new_tokens):
        """Build the per-step decode arrays for the token following each prompt."""
        import numpy as np
        bs = len(prompts)
        plen = [len(p) for p in prompts]
        token_ids = np.array(new_tokens, dtype=np.int32)
        positions = np.array(plen, dtype=np.int32)
        slot = np.array([i * self.page + plen[i] for i in range(bs)], dtype=np.int32)
        block_table = np.array([[i] + [0] * (self.max_blocks - 1) for i in range(bs)], dtype=np.int32)
        seq_lens = np.array([plen[i] + 1 for i in range(bs)], dtype=np.int32)
        qsl = np.arange(bs + 1, dtype=np.int32)
        sample_indices = np.arange(bs, dtype=np.int32)
        # all-ones bitmask = every token allowed (no grammar); int32 -1 == 0xFFFFFFFF.
        bm = np.full((bs, (self.cfg.vocab_size + 31) // 32), -1, dtype=np.int32)
        return dict(token_ids=token_ids, positions=positions, slot_mapping=slot,
                    block_table=block_table, seq_lens=seq_lens, query_start_loc=qsl,
                    sample_indices=sample_indices, logit_bitmasks=bm)

    def _eager_tokens(self, b):
        torch = self.torch
        r = self.cache._mla_runner
        bt = torch.from_numpy(b["block_table"]).to(self.dev)
        sl = torch.from_numpy(b["seq_lens"]).to(self.dev)
        r.prepare(bt.int(), sl.int(), scale=self.model.sm_scale)
        with torch.inference_mode():
            logits = self.model(
                token_ids=torch.from_numpy(b["token_ids"]).long().to(self.dev),
                positions=torch.from_numpy(b["positions"]).long().to(self.dev),
                kv_cache=self.cache,
                slot_mapping=torch.from_numpy(b["slot_mapping"]).int().to(self.dev),
                block_table=bt.int(), seq_lens=sl.int(),
                query_start_loc=torch.from_numpy(b["query_start_loc"]).int().to(self.dev),
                num_decodes=len(b["token_ids"]), num_prefills=0,
                max_seq_len=int(b["seq_lens"].max()),
            )
        r._plan_valid = False
        sidx = torch.from_numpy(b["sample_indices"]).long().to(self.dev)
        return logits[sidx].argmax(-1).cpu()

    def test_graph_matches_eager(self):
        torch = self.torch
        from tnd.cuda_graph import CUDAGraphRunner
        # 3 sequences → bucket 4 (1 padded row), so the partial-bucket slot-tail
        # path is exercised (Finding-1: a stale padded slot would clobber seq0).
        prompts = [[3, 5, 7, 9, 11], [2, 4, 6, 8], [10, 12, 14]]
        new_tokens = [11, 8, 14]
        self._prefill(prompts)
        b = self._decode_batch(prompts, new_tokens)

        # Eager reference (writes the new token's KV at its slot, reads prefix+new).
        eager = self._eager_tokens(b)

        # Graph path: build runner with mla_template, pre-capture, replay.
        runner = CUDAGraphRunner(
            model=self.model, kv_cache=self.cache, max_batch_size=8,
            max_blocks_per_seq=self.max_blocks, vocab_size=self.cfg.vocab_size,
            device=self.dev, mla_template=self.cache._mla_runner,
            eos_token_ids=self.cfg.eos_token_id,
        )
        with torch.inference_mode():
            runner.capture_all()
            # run() does in-place updates on the persistent buffers (allocated
            # inside capture_all's inference_mode → inference tensors); the real
            # model_runner.forward is @inference_mode, so mirror that here.
            next_tok, finished = runner.run(
                token_ids_cpu=b["token_ids"], positions_cpu=b["positions"],
                slot_mapping_cpu=b["slot_mapping"], block_table_cpu=b["block_table"],
                seq_lens_cpu=b["seq_lens"], query_start_loc_cpu=b["query_start_loc"],
                sample_indices_cpu=b["sample_indices"],
                logit_bitmasks_cpu=b["logit_bitmasks"], mla_active=True,
            )
        graph = next_tok.cpu()
        self.assertTrue(
            torch.equal(eager.int(), graph.int()),
            f"MLA graph tokens {graph.tolist()} != eager {eager.tolist()}",
        )

        # Stability: replay again, memory must not grow, tokens identical.
        torch.cuda.synchronize()
        mem0 = torch.cuda.memory_allocated()
        with torch.inference_mode():
            for _ in range(5):
                nt, _ = runner.run(
                    token_ids_cpu=b["token_ids"], positions_cpu=b["positions"],
                    slot_mapping_cpu=b["slot_mapping"], block_table_cpu=b["block_table"],
                    seq_lens_cpu=b["seq_lens"], query_start_loc_cpu=b["query_start_loc"],
                    sample_indices_cpu=b["sample_indices"],
                    logit_bitmasks_cpu=b["logit_bitmasks"], mla_active=True,
                )
        torch.cuda.synchronize()
        self.assertEqual(torch.cuda.memory_allocated(), mem0, "graph replay leaks memory")
        self.assertTrue(torch.equal(nt.cpu().int(), graph.int()), "replay nondeterministic")


if __name__ == "__main__":
    unittest.main(verbosity=2)

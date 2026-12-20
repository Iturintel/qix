"""Model-agnostic speculative verify tests across all 6 TND model families (Track C PR 3).

100% CPU, zero network/HF downloads, zero skips. Covers:

1. ``llama.py`` (``TndLlamaForCausalLM``):
   - Zero ``.tolist()`` D2H syncs on ``query_start_loc`` / ``spec_verify_mask`` when
     ``_host_rows`` / ``_host_verify_mask`` are provided via ``takes_host_rows``.
   - Full backwards compatibility when host arrays are omitted.
   - Mixed decode + verify + prompt logits match sequential decode & cold prefill.
   - Host-metadata mismatch and verify-row mismatch fail loudly.
2. ``qwen3_moe.py`` (``TndQwen3MoeForCausalLM``):
   - Lifted refusal guard admits pure-verify and mixed verify steps when a prepared
     paged-prefill runner is attached, matching sequential decode logits with zero
     ``.tolist()`` syncs on the host-rows path.
   - Preserves refusal for unsupported cases: missing/unplanned prefill runner,
     FP8 KV cache, ``num_verify <= 0``, and verify rows outside the prefill segment.
3. ``gpt_oss.py`` (``TndGptOssForCausalLM``)
   - Full-KV verify matches sequential decode logits across sliding-window + full layers.
   - Window-ring verify refuses ``max_step_tokens < 1 + K_max`` loudly.
   - ``configure_spec_window_ring(K_max)`` sizes ``max_step_tokens >= 1 + K_max`` so
     verify matches sequential decode AND subsequent decode after full/partial draft
     rejection remains exact with zero ring clobbering.
   - CUDA graph capture refuses verify without calling ``spec_verify_mask.tolist()``.
4. ``deepseek.py`` (``TndDeepseekV2ForCausalLM``):
   - ``handles_spec_verify`` stays ``False`` so MTP startup guards (``serve.py``, ``llm.py``)
     continue to refuse DeepSeek-V2/V3/R1, while ``_verifies_in_one_forward`` is ``True``
     for dense MLA and ``False`` when DSA sparse attention is enabled.
   - Absorbed paged-prefill verify matches full-prefill reference for both
     decode-labelled (``BatchAssembler``) and prefill-labelled verify rows, and
     satisfies strict causal masking + prefix dependence.
   - Mock ``_mla_runner`` path verifies ``prepare_prefill`` / ``run_prefill_only``,
     zero ``.tolist()`` syncs with host rows, and post-forward plan invalidation.
   - CUDA graph capture refuses verify when host arrays are ``None`` without calling
     ``spec_verify_mask.tolist()`` or ``query_start_loc.tolist()``.
5. ``qwen3_x_moe.py`` (``TndQwen3XMoeForCausalLM``):
   - Fail-closed by default: refuses ``spec_verify_mask`` with verify rows until the caller
     opts in via ``enable_spec_verify_rollback(True)``; ``LinearStateStore.begin_step()``
     and ``bind()`` raise ``RuntimeError`` loudly if unconsumed snapshots remain.
   - OOM / exception cleanup: mid-forward ``torch.OutOfMemoryError`` / ``RuntimeError``
     restores and clears newly created verify snapshots cleanly in ``forward()``, and
     ``LinearStateStore.restore()`` (``recover_after_oom()``) restores pre-draft index-0
     state and clears ``_verify_snapshots`` even when ``_saved`` / ``_saved_rows`` are
     empty so subsequent ``begin_served_step()`` / ``bind_request_slots()`` never wedge.
   - Hybrid (GDN linear + full attention) speculative verify logits match sequential
     1-token decode at every verify position.
   - ``rollback_spec_verify`` restores ``conv``, ``ssm``, and ``applied`` bit-exact
     (``torch.equal``) for both full pre-draft rollback (``accepted_count=0``) and
     every partial acceptance point (``accepted_count in 1..K``), runs scalar rollback
     under ``torch.inference_mode()``, skips invalid/trash slots, and agrees 1:1 with
     ``StepRows._lookup`` on dead / partially dead ``slot_mapping`` rows when
     ``host_rows is None`` (zero un-snapshotted live-slot mutation).
   - Post-rollback decode with a recovery token matches an un-speculated sequential
     decode run, and served ``host_rows`` verify batches execute with zero blocking D2H
     syncs on ``slot_mapping``, ``query_start_loc``, and ``spec_verify_mask``.
6. ``verify_cuda_graph.py`` (``VerifyCUDAGraphRunner``):
   - Backwards-compatible single-K constructor (``self.K``, ``self.qlen``).
   - ``(B, K)`` bucketing under adaptive-K shifts shares ONE CUDA graph pool and ONE
     FlashInfer workspace, logs zero warnings, replays cached buckets without recapture,
     supports narrow block tables, and rejects malformed shapes.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import types
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_PY = os.path.join(_HERE, "..", "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from tnd.kv_cache import MLAPagedKVCache, PagedKVCache, WindowRingKV  # noqa: E402
from tnd.models.deepseek import TndDeepseekV2ForCausalLM  # noqa: E402
from tnd.models.gpt_oss import TndGptOssForCausalLM  # noqa: E402
from tnd.models.llama import TndLlamaForCausalLM  # noqa: E402
from tnd.models.qwen3_moe import TndQwen3MoeForCausalLM  # noqa: E402
from tnd.models.qwen3_x_moe import TndQwen3XMoeForCausalLM  # noqa: E402
from tnd.verify_cuda_graph import VerifyCUDAGraphRunner  # noqa: E402


# ---------------------------------------------------------------------------
# Shared CPU test helpers
# ---------------------------------------------------------------------------


class _NoHostReadTensor(torch.Tensor):
    """Tensor subclass that raises if ``.tolist()``, ``.item()``, or ``.cpu()`` is called."""

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data.detach(), require_grad=False)

    def tolist(self):
        raise AssertionError("forbidden blocking D2H sync: Tensor.tolist()")

    def item(self):
        raise AssertionError("forbidden blocking D2H sync: Tensor.item()")

    def cpu(self, *args, **kwargs):
        raise AssertionError("forbidden blocking D2H sync: Tensor.cpu()")


class _FakeCudaNoHostReadTensor(_NoHostReadTensor):
    """CPU tensor subclass reporting ``is_cuda=True`` and forbidding ``.tolist()``."""

    @property
    def is_cuda(self) -> bool:
        return True


class _CpuPagedPrefillRunner:
    """Exact CPU paged-prefill causal GQA runner matching FlashInfer's verify contract."""

    def __init__(self):
        self._plan_valid = False
        self._block_table = None
        self._seq_lens = None
        self._qo_indptr = None
        self.run_calls = 0

    def prepare(self, block_table, seq_lens, qo_indptr):
        self._block_table = block_table
        self._seq_lens = seq_lens
        self._qo_indptr = [int(x) for x in qo_indptr]
        self._plan_valid = True

    def run_only(self, q: torch.Tensor, kv_cache: PagedKVCache, layer_idx: int) -> torch.Tensor:
        assert self._plan_valid
        self.run_calls += 1
        out = q.new_empty(q.shape)
        kc = kv_cache.key_cache(layer_idx)
        vc = kv_cache.value_cache(layer_idx)
        block_size = int(kv_cache.block_size)
        num_heads = int(q.shape[1])
        head_dim = int(q.shape[2])
        num_kv_heads = int(kc.shape[1])
        rep = num_heads // num_kv_heads
        scale = head_dim ** -0.5
        num_rows = len(self._qo_indptr) - 1
        for r in range(num_rows):
            lo, hi = self._qo_indptr[r], self._qo_indptr[r + 1]
            q_len = hi - lo
            kv_len = int(self._seq_lens[r])
            pos = torch.arange(kv_len, dtype=torch.long)
            blk = self._block_table[r, pos // block_size].to(torch.long)
            off = pos % block_size
            k_seq = kc[blk, :, off, :]
            v_seq = vc[blk, :, off, :]
            if rep > 1:
                k_seq = k_seq.repeat_interleave(rep, dim=1)
                v_seq = v_seq.repeat_interleave(rep, dim=1)
            qi = q[lo:hi].transpose(0, 1).float()
            ki = k_seq.transpose(0, 1).float()
            vi = v_seq.transpose(0, 1).float()
            scores = torch.matmul(qi, ki.transpose(-1, -2)) * scale
            prefix_len = kv_len - q_len
            q_pos = torch.arange(q_len).unsqueeze(-1) + prefix_len
            k_pos = torch.arange(kv_len).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0), float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out[lo:hi] = torch.matmul(attn, vi).transpose(0, 1).to(q.dtype)
        return out


def _dense_kv_cache(model, *, num_blocks=32, block_size=4, dtype=torch.float32):
    kv = PagedKVCache(
        num_layers=getattr(model, "kv_pool_layers", model.num_layers),
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        num_blocks=num_blocks,
        block_size=block_size,
        dtype=dtype,
        device="cpu",
    )
    kv._flashinfer_runner = None
    kv._flashinfer_prefill_runner = None
    return kv


def _init_weights(model, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "A_log" in name:
                p.uniform_(-1.0, 1.0)
            elif "norm" in name and name.endswith("weight"):
                p.uniform_(0.5, 1.2)
            elif name.endswith("bias"):
                p.normal_(std=0.05)
            else:
                p.normal_(std=0.12)
    return model.float().eval()


def _sequential_dense_logits(model, tokens, *, block_size=4, start_kv=None, bpr=8):
    """Run ``tokens`` one prefix + 1-token-at-a-time decode on a fresh cache; return [T, V]."""
    kv = start_kv if start_kv is not None else _dense_kv_cache(model, num_blocks=bpr, block_size=block_size)
    bt = torch.arange(bpr, dtype=torch.long).unsqueeze(0)
    out_rows = []
    # Prefill first token, then decode one by one so every position matches decode semantics.
    for pos_idx, tok in enumerate(tokens):
        is_dec = pos_idx > 0
        slot = torch.tensor([pos_idx], dtype=torch.long)
        logits = model(
            token_ids=torch.tensor([tok], dtype=torch.long),
            positions=torch.tensor([pos_idx], dtype=torch.long),
            kv_cache=kv,
            slot_mapping=slot,
            block_table=bt,
            seq_lens=torch.tensor([pos_idx + 1], dtype=torch.long),
            query_start_loc=torch.tensor([0, 1], dtype=torch.long),
            num_decodes=1 if is_dec else 0,
            num_prefills=0 if is_dec else 1,
            max_seq_len=pos_idx + 1,
        )
        out_rows.append(logits[0])
    return torch.stack(out_rows, dim=0)


# ---------------------------------------------------------------------------
# 1. Llama: zero .tolist() syncs via takes_host_rows + backwards compatibility
# ---------------------------------------------------------------------------


def _tiny_llama_cfg():
    return types.SimpleNamespace(
        model_type="llama",
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
    )


def test_llama_host_rows_zero_tolist_syncs_and_exact_mixed_verify():
    model = _init_weights(TndLlamaForCausalLM(_tiny_llama_cfg()), seed=11)
    assert getattr(model, "takes_host_rows", False) is True

    page = 4
    bpr = 6
    # Ground-truth sequential logits for req 0 (decode), req 1 (verify), req 2 (cold prompt)
    seq0 = [3, 9, 14, 21, 5, 11]        # prefix 5, then 1 decode token
    seq1 = [7, 13, 19, 2, 8, 4, 15, 6]  # prefix 5, then 1 confirmed + 2 drafts (q_len=3)
    seq2 = [10, 20, 30, 40]             # fresh 4-token prompt

    ref0 = _sequential_dense_logits(model, seq0, block_size=page, bpr=bpr)
    ref1 = _sequential_dense_logits(model, seq1, block_size=page, bpr=bpr)
    ref2 = _sequential_dense_logits(model, seq2, block_size=page, bpr=bpr)

    kv = _dense_kv_cache(model, num_blocks=3 * bpr, block_size=page)
    bt0 = list(range(0, bpr))
    bt1 = list(range(bpr, 2 * bpr))
    bt2 = list(range(2 * bpr, 3 * bpr))

    # Prefill req 0 (5 tokens) and req 1 (5 tokens)
    prefill_toks = seq0[:5] + seq1[:5]
    prefill_pos = list(range(5)) + list(range(5))
    prefill_slots = [bt0[p // page] * page + p % page for p in range(5)] + [
        bt1[p // page] * page + p % page for p in range(5)
    ]
    model(
        token_ids=torch.tensor(prefill_toks, dtype=torch.long),
        positions=torch.tensor(prefill_pos, dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.tensor(prefill_slots, dtype=torch.long),
        block_table=torch.tensor([bt0, bt1], dtype=torch.long),
        seq_lens=torch.tensor([5, 5], dtype=torch.long),
        query_start_loc=torch.tensor([0, 5, 10], dtype=torch.long),
        num_decodes=0,
        num_prefills=2,
        max_seq_len=5,
    )

    # Mixed step: row 0 = decode (1 tok), row 1 = verify (3 toks), row 2 = prompt (4 toks)
    runner = _CpuPagedPrefillRunner()
    runner.prepare(
        torch.tensor([bt1], dtype=torch.long),
        torch.tensor([8], dtype=torch.long),
        [0, 3],
    )
    kv._flashinfer_prefill_runner = runner

    step_toks = [seq0[5]] + seq1[5:8] + seq2
    step_pos = [5, 5, 6, 7, 0, 1, 2, 3]
    step_slots = (
        [bt0[5 // page] * page + 5 % page]
        + [bt1[p // page] * page + p % page for p in range(5, 8)]
        + [bt2[p // page] * page + p % page for p in range(4)]
    )
    bt = torch.tensor([bt0, bt1, bt2], dtype=torch.long)
    sl = torch.tensor([6, 8, 4], dtype=torch.long)
    qsl_np = np.array([0, 1, 4, 8], dtype=np.int32)
    mask_np = np.array([False, True, False], dtype=bool)

    # Wrap query_start_loc and spec_verify_mask in _NoHostReadTensor: ANY .tolist() fails!
    qsl_guarded = _NoHostReadTensor(torch.tensor(qsl_np, dtype=torch.long))
    mask_guarded = _NoHostReadTensor(torch.tensor(mask_np, dtype=torch.bool))

    model._host_rows = (qsl_np, np.asarray(step_pos, dtype=np.int64))
    model._host_verify_mask = mask_np
    try:
        logits_host = model(
            token_ids=torch.tensor(step_toks, dtype=torch.long),
            positions=torch.tensor(step_pos, dtype=torch.long),
            kv_cache=kv,
            slot_mapping=torch.tensor(step_slots, dtype=torch.long),
            block_table=bt,
            seq_lens=sl,
            query_start_loc=qsl_guarded,
            num_decodes=1,
            num_prefills=2,
            max_seq_len=8,
            spec_verify_mask=mask_guarded,
            num_verify=1,
        )
    finally:
        model._host_rows = None
        model._host_verify_mask = None

    assert runner.run_calls == model.num_layers
    torch.testing.assert_close(logits_host[0], ref0[5], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logits_host[1:4], ref1[5:8], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(logits_host[4:8], ref2, rtol=1e-4, atol=1e-4)

    # Backwards-compatible fallback when _host_rows / _host_verify_mask are NOT passed.
    logits_fallback = model(
        token_ids=torch.tensor(step_toks, dtype=torch.long),
        positions=torch.tensor(step_pos, dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.tensor(step_slots, dtype=torch.long),
        block_table=bt,
        seq_lens=sl,
        query_start_loc=torch.tensor(qsl_np, dtype=torch.long),
        num_decodes=1,
        num_prefills=2,
        max_seq_len=8,
        spec_verify_mask=torch.tensor(mask_np, dtype=torch.bool),
        num_verify=1,
    )
    assert torch.equal(logits_host, logits_fallback)

    # Mismatched host rows / verify mask fail loudly.
    model._host_rows = (np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int64))
    try:
        with pytest.raises(ValueError, match="host rows describe another batch"):
            model(
                token_ids=torch.tensor(step_toks, dtype=torch.long),
                positions=torch.tensor(step_pos, dtype=torch.long),
                kv_cache=kv,
                slot_mapping=torch.tensor(step_slots, dtype=torch.long),
                block_table=bt,
                seq_lens=sl,
                query_start_loc=torch.tensor(qsl_np, dtype=torch.long),
                num_decodes=1,
                num_prefills=2,
                max_seq_len=8,
                spec_verify_mask=torch.tensor(mask_np, dtype=torch.bool),
                num_verify=1,
            )
    finally:
        model._host_rows = None


# ---------------------------------------------------------------------------
# 2. Qwen3-MoE: lifted verify guard + safety refusals for unsupported configs
# ---------------------------------------------------------------------------


def _tiny_qwen3_moe_cfg():
    return types.SimpleNamespace(
        model_type="qwen3_moe",
        architectures=["Qwen3MoeForCausalLM"],
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        num_experts=6,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_bias=False,
        use_sliding_window=False,
        tie_word_embeddings=False,
    )


def test_qwen3_moe_spec_verify_admission_exactness_and_safety_refusals():
    model = _init_weights(TndQwen3MoeForCausalLM(_tiny_qwen3_moe_cfg()), seed=22)
    page, bpr = 4, 6
    seq = [4, 12, 18, 25, 31, 7, 15, 29]  # prefix 5, verify window 3 (K=2)
    ref = _sequential_dense_logits(model, seq, block_size=page, bpr=bpr)

    kv = _dense_kv_cache(model, num_blocks=bpr, block_size=page)
    bt = torch.arange(bpr, dtype=torch.long).unsqueeze(0)
    model(
        token_ids=torch.tensor(seq[:5], dtype=torch.long),
        positions=torch.arange(5, dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.arange(5, dtype=torch.long),
        block_table=bt,
        seq_lens=torch.tensor([5], dtype=torch.long),
        query_start_loc=torch.tensor([0, 5], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=5,
    )

    verify_kwargs = dict(
        token_ids=torch.tensor(seq[5:8], dtype=torch.long),
        positions=torch.tensor([5, 6, 7], dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.tensor([5, 6, 7], dtype=torch.long),
        block_table=bt,
        seq_lens=torch.tensor([8], dtype=torch.long),
        query_start_loc=torch.tensor([0, 3], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=8,
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )

    # Refusal 1: no paged-prefill runner attached -> fail loud, never prefix-blind.
    with pytest.raises(RuntimeError, match="prepared paged-prefill runner"):
        model(**verify_kwargs)

    # Refusal 2: attached runner not planned (_plan_valid=False).
    runner = _CpuPagedPrefillRunner()
    kv._flashinfer_prefill_runner = runner
    with pytest.raises(RuntimeError, match="prepared paged-prefill runner"):
        model(**verify_kwargs)

    # Refusal 3: num_verify <= 0 with non-None mask.
    runner.prepare(bt, torch.tensor([8], dtype=torch.long), [0, 3])
    with pytest.raises(RuntimeError, match="num_verify"):
        model(**dict(verify_kwargs, num_verify=0))

    # Refusal 4: verify rows outside prefill segment (num_prefills == 0).
    with pytest.raises(RuntimeError, match="prefill segment"):
        model(**dict(verify_kwargs, num_decodes=1, num_prefills=0))

    # Refusal 5: FP8 KV cache refused.
    orig_dtype = kv.dtype
    kv.dtype = torch.float8_e4m3fn
    try:
        with pytest.raises(RuntimeError, match="fp8_e4m3fn"):
            model(**verify_kwargs)
    finally:
        kv.dtype = orig_dtype

    # Admitted: prepared paged-prefill runner + zero .tolist() syncs via host rows.
    qsl_np = np.array([0, 3], dtype=np.int32)
    mask_np = np.array([True], dtype=bool)
    model._host_rows = (qsl_np, np.array([5, 6, 7], dtype=np.int64))
    model._host_verify_mask = mask_np
    try:
        got = model(
            **dict(
                verify_kwargs,
                query_start_loc=_NoHostReadTensor(torch.tensor(qsl_np, dtype=torch.long)),
                spec_verify_mask=_NoHostReadTensor(torch.tensor(mask_np, dtype=torch.bool)),
            )
        )
    finally:
        model._host_rows = None
        model._host_verify_mask = None

    assert got.shape == (3, 96)
    torch.testing.assert_close(got, ref[5:8], rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. gpt-oss: full-KV verify + window-ring max_step_tokens guard
# ---------------------------------------------------------------------------


def _tiny_gpt_oss_cfg(*, window=4, layers=2):
    return types.SimpleNamespace(
        model_type="gpt_oss",
        architectures=["GptOssForCausalLM"],
        vocab_size=96,
        hidden_size=64,
        intermediate_size=64,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=layers,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=window,
        layer_types=["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)],
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        attention_bias=True,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
    )


def _init_gpt_oss_model(cfg, seed=33):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    model = TndGptOssForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.uniform_(0.6, 1.2)
            elif name.endswith("bias"):
                p.normal_(std=0.05)
            else:
                p.normal_(std=0.12)
        for layer in model.layers:
            gu_b = torch.randint(0, 256, (cfg.num_local_experts, 2 * cfg.intermediate_size, cfg.hidden_size // 32, 16), dtype=torch.uint8, generator=gen)
            gu_s = torch.randint(120, 125, (cfg.num_local_experts, 2 * cfg.intermediate_size, cfg.hidden_size // 32), dtype=torch.uint8, generator=gen)
            gu_bias = torch.randn(cfg.num_local_experts, 2 * cfg.intermediate_size, generator=gen) * 0.05
            dn_b = torch.randint(0, 256, (cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size // 32, 16), dtype=torch.uint8, generator=gen)
            dn_s = torch.randint(120, 125, (cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size // 32), dtype=torch.uint8, generator=gen)
            dn_bias = torch.randn(cfg.num_local_experts, cfg.hidden_size, generator=gen) * 0.05
            layer.mlp.experts.load(
                gate_up_blocks=gu_b, gate_up_scales=gu_s, gate_up_bias=gu_bias,
                down_blocks=dn_b, down_scales=dn_s, down_bias=dn_bias,
            )
    return model


def test_gpt_oss_t8n_1735_full_kv_and_window_ring_verify():
    page = 2
    window = 4
    k_max = 3  # 1 confirmed + 3 drafts = 4 tokens per verify row
    cfg = _tiny_gpt_oss_cfg(window=window, layers=2)
    model = _init_gpt_oss_model(cfg, seed=33)

    # Sequence crossing multiple window and page boundaries:
    # prompt = 5 tokens (pos 0..4), verify window = 4 tokens (pos 5..8),
    # then all 3 drafts rejected -> recovery token at pos 6!
    prompt = [3, 11, 19, 27, 35]
    verify_toks = [41, 52, 63, 74]  # pos 5 (confirmed), pos 6,7,8 (drafts)
    recovery_tok = 88               # replaces rejected draft 52 at pos 6

    ref_verify = _sequential_dense_logits(model, prompt + verify_toks, block_size=page, bpr=12)
    ref_after_reject = _sequential_dense_logits(
        model, prompt + [verify_toks[0], recovery_tok], block_size=page, bpr=12,
    )

    # (a) Full KV cache (no window ring): verify logits match sequential decode reference.
    kv_full = _dense_kv_cache(model, num_blocks=12, block_size=page)
    bt_full = torch.arange(12, dtype=torch.long).unsqueeze(0)
    model(
        token_ids=torch.tensor(prompt, dtype=torch.long),
        positions=torch.arange(len(prompt), dtype=torch.long),
        kv_cache=kv_full,
        slot_mapping=torch.arange(len(prompt), dtype=torch.long),
        block_table=bt_full,
        seq_lens=torch.tensor([len(prompt)], dtype=torch.long),
        query_start_loc=torch.tensor([0, len(prompt)], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=len(prompt),
    )
    got_full = model(
        token_ids=torch.tensor(verify_toks, dtype=torch.long),
        positions=torch.arange(5, 9, dtype=torch.long),
        kv_cache=kv_full,
        slot_mapping=torch.arange(5, 9, dtype=torch.long),
        block_table=bt_full,
        seq_lens=torch.tensor([9], dtype=torch.long),
        query_start_loc=torch.tensor([0, 4], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=9,
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    assert got_full.shape == (4, cfg.vocab_size)
    torch.testing.assert_close(got_full, ref_verify[5:9], rtol=1e-4, atol=1e-4)

    # (b) Window ring with default step_tokens=1 (< 1 + K_max=4): MUST refuse.
    assert model.window_ring is not None
    assert model.window_ring.step_tokens == 1
    kv_bad = PagedKVCache(
        num_layers=len(model.window_ring.full_layers),
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        num_blocks=12,
        block_size=page,
        dtype=torch.float32,
        device="cpu",
    )
    kv_bad.window_ring = WindowRingKV(
        model.window_ring, max_seqs=2, block_size=page,
        num_kv_heads=model.num_kv_heads, head_dim=model.head_dim,
        dtype=torch.float32, device="cpu",
    )
    model.bind_window_ring(
        kv_bad, query_start_loc=[0, 5], seq_lens=[5], num_decodes=0, rings=[0],
    )
    model(
        token_ids=torch.tensor(prompt, dtype=torch.long),
        positions=torch.arange(5, dtype=torch.long),
        kv_cache=kv_bad,
        slot_mapping=torch.arange(5, dtype=torch.long),
        block_table=bt_full,
        seq_lens=torch.tensor([5], dtype=torch.long),
        query_start_loc=torch.tensor([0, 5], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=5,
    )
    model.bind_window_ring(
        kv_bad, query_start_loc=[0, 4], seq_lens=[9], num_decodes=0, rings=[0],
    )
    with pytest.raises(RuntimeError, match="gpt-oss speculative verify"):
        model(
            token_ids=torch.tensor(verify_toks, dtype=torch.long),
            positions=torch.arange(5, 9, dtype=torch.long),
            kv_cache=kv_bad,
            slot_mapping=torch.arange(5, 9, dtype=torch.long),
            block_table=bt_full,
            seq_lens=torch.tensor([9], dtype=torch.long),
            query_start_loc=torch.tensor([0, 4], dtype=torch.long),
            num_decodes=0,
            num_prefills=1,
            max_seq_len=9,
            spec_verify_mask=torch.tensor([True], dtype=torch.bool),
            num_verify=1,
        )

    # (c) Window ring configured with max_step_tokens >= 1 + K_max: admitted, exact verify,
    #     and exact next decode step after full draft rejection (zero ring clobbering!).
    layout_spec = model.configure_spec_window_ring(k_max)
    assert layout_spec.step_tokens == 1 + k_max
    assert layout_spec.ring_blocks(page) == 4  # ceil((4 + 4 - 2) / 2) + 1 = 4 > 3

    kv_ring = PagedKVCache(
        num_layers=len(layout_spec.full_layers),
        num_kv_heads=model.num_kv_heads,
        head_dim=model.head_dim,
        num_blocks=12,
        block_size=page,
        dtype=torch.float32,
        device="cpu",
    )
    kv_ring.window_ring = WindowRingKV(
        layout_spec, max_seqs=2, block_size=page,
        num_kv_heads=model.num_kv_heads, head_dim=model.head_dim,
        dtype=torch.float32, device="cpu",
    )
    model.bind_window_ring(
        kv_ring, query_start_loc=[0, 5], seq_lens=[5], num_decodes=0, rings=[0],
    )
    model(
        token_ids=torch.tensor(prompt, dtype=torch.long),
        positions=torch.arange(5, dtype=torch.long),
        kv_cache=kv_ring,
        slot_mapping=torch.arange(5, dtype=torch.long),
        block_table=bt_full,
        seq_lens=torch.tensor([5], dtype=torch.long),
        query_start_loc=torch.tensor([0, 5], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=5,
    )
    model.bind_window_ring(
        kv_ring, query_start_loc=[0, 4], seq_lens=[9], num_decodes=0, rings=[0],
    )
    got_ring = model(
        token_ids=torch.tensor(verify_toks, dtype=torch.long),
        positions=torch.arange(5, 9, dtype=torch.long),
        kv_cache=kv_ring,
        slot_mapping=torch.arange(5, 9, dtype=torch.long),
        block_table=bt_full,
        seq_lens=torch.tensor([9], dtype=torch.long),
        query_start_loc=torch.tensor([0, 4], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=9,
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    torch.testing.assert_close(got_ring, ref_verify[5:9], rtol=1e-4, atol=1e-4)

    # Reject all 3 drafts (only pos 5 accepted); next decode feeds recovery_tok at pos 6!
    # Ring block 1 (holding pos 2, 3) was NOT clobbered by pos 8 because R = 4.
    model.bind_window_ring(
        kv_ring, query_start_loc=[0, 1], seq_lens=[7], num_decodes=1, rings=[0],
    )
    got_after_reject = model(
        token_ids=torch.tensor([recovery_tok], dtype=torch.long),
        positions=torch.tensor([6], dtype=torch.long),
        kv_cache=kv_ring,
        slot_mapping=torch.tensor([6], dtype=torch.long),
        block_table=bt_full,
        seq_lens=torch.tensor([7], dtype=torch.long),
        query_start_loc=torch.tensor([0, 1], dtype=torch.long),
        num_decodes=1,
        num_prefills=0,
        max_seq_len=7,
    )
    torch.testing.assert_close(got_after_reject[0], ref_after_reject[6], rtol=1e-4, atol=1e-4)


def test_gpt_oss_capture_refuses_verify_without_host_mask():
    from tnd.models.gpt_oss import _validate_spec_verify_ring

    cfg = _tiny_gpt_oss_cfg(window=4, layers=2)
    model = _init_gpt_oss_model(cfg, seed=34)
    kv = _dense_kv_cache(model, num_blocks=8, block_size=2)
    bt = torch.arange(8, dtype=torch.long).unsqueeze(0)
    fake_cuda_pos = _FakeCudaNoHostReadTensor(torch.arange(4, dtype=torch.long))
    guarded_mask = _FakeCudaNoHostReadTensor(torch.tensor([True], dtype=torch.bool))
    guarded_qsl = _FakeCudaNoHostReadTensor(torch.tensor([0, 4], dtype=torch.long))

    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        # TndGptOssForCausalLM.forward must refuse capture explicitly without calling .tolist().
        model._host_verify_mask = None
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            model(
                token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                positions=fake_cuda_pos,
                kv_cache=kv,
                slot_mapping=torch.arange(4, dtype=torch.long),
                block_table=bt,
                seq_lens=torch.tensor([4], dtype=torch.long),
                query_start_loc=guarded_qsl,
                num_decodes=0,
                num_prefills=1,
                max_seq_len=4,
                spec_verify_mask=guarded_mask,
                num_verify=1,
            )

        # Even if _host_verify_mask was populated before capture, capturing clears host
        # buffers and still refuses explicitly instead of calling spec_verify_mask.tolist().
        model._host_verify_mask = np.array([True], dtype=bool)
        try:
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                model(
                    token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                    positions=fake_cuda_pos,
                    kv_cache=kv,
                    slot_mapping=torch.arange(4, dtype=torch.long),
                    block_table=bt,
                    seq_lens=torch.tensor([4], dtype=torch.long),
                    query_start_loc=guarded_qsl,
                    num_decodes=0,
                    num_prefills=1,
                    max_seq_len=4,
                    spec_verify_mask=guarded_mask,
                    num_verify=1,
                )
        finally:
            model._host_verify_mask = None

        # Direct _validate_spec_verify_ring guard also refuses capture without .tolist().
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            _validate_spec_verify_ring(
                kv, guarded_qsl, guarded_mask, 1, 0, 1,
                host_rows=None, host_verify_mask=None,
            )


# ---------------------------------------------------------------------------
# 4. DeepSeek MLA: _verifies_in_one_forward, absorbed causal verify & DSA guard
# ---------------------------------------------------------------------------


def _tiny_deepseek_cfg(*, dsa_top_k=0, q_lora_rank=16):
    return types.SimpleNamespace(
        model_type="deepseek_v2",
        vocab_size=96,
        hidden_size=48,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=24,
        q_lora_rank=q_lora_rank,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        scoring_func="softmax",
        topk_method="greedy",
        n_group=1,
        routed_scaling_factor=1.0,
        norm_topk_prob=True,
        rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        attention_bias=False,
        index_topk=dsa_top_k,
    )


def _mla_kv_cache(model, *, num_blocks=16, block_size=4):
    kv = MLAPagedKVCache(
        num_layers=model.num_layers,
        kv_lora_rank=model.config.kv_lora_rank,
        qk_rope_head_dim=model.config.qk_rope_head_dim,
        num_blocks=num_blocks,
        block_size=block_size,
        dtype=torch.float32,
        device="cpu",
    )
    kv._mla_runner = None
    return kv


def test_deepseek_mla_verifies_in_one_forward_causality_and_dsa_refusal():
    from tnd.model_runner import _accepts_on_device

    model = _init_weights(TndDeepseekV2ForCausalLM(_tiny_deepseek_cfg()), seed=44)
    # MTP refusal guard (serve.py:7531, llm.py:491): DeepSeek-V2/V3/R1 has no MTP block,
    # so handles_spec_verify MUST stay False while _verifies_in_one_forward is True.
    assert TndDeepseekV2ForCausalLM.handles_spec_verify is False
    assert model.handles_spec_verify is False
    assert getattr(model, "handles_spec_verify", False) is False
    assert getattr(model, "spec_active", False) is False
    assert getattr(model, "take_spec_drafts", None) is None
    assert _accepts_on_device(model) is False
    assert model._verifies_in_one_forward is True
    assert model.takes_host_rows is True

    page, bpr = 4, 6
    prefix = [5, 13, 21, 29, 37]
    verify_a = [41, 49, 57, 65]  # pos 5..8 (K=3)
    verify_b = [41, 49, 91, 92]  # same pos 5,6; DIFFERENT drafts at pos 7,8

    # Full-sequence prefill reference (materialized causal SDPA over all 9 tokens).
    kv_ref = _mla_kv_cache(model, num_blocks=bpr, block_size=page)
    bt = torch.arange(bpr, dtype=torch.long).unsqueeze(0)
    full_seq = prefix + verify_a
    ref_logits = model(
        token_ids=torch.tensor(full_seq, dtype=torch.long),
        positions=torch.arange(len(full_seq), dtype=torch.long),
        kv_cache=kv_ref,
        slot_mapping=torch.arange(len(full_seq), dtype=torch.long),
        block_table=bt,
        seq_lens=torch.tensor([len(full_seq)], dtype=torch.long),
        query_start_loc=torch.tensor([0, len(full_seq)], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=len(full_seq),
    )

    def _run_verify(prefix_toks, ver_toks, *, decode_labelled):
        kv = _mla_kv_cache(model, num_blocks=bpr, block_size=page)
        model(
            token_ids=torch.tensor(prefix_toks, dtype=torch.long),
            positions=torch.arange(len(prefix_toks), dtype=torch.long),
            kv_cache=kv,
            slot_mapping=torch.arange(len(prefix_toks), dtype=torch.long),
            block_table=bt,
            seq_lens=torch.tensor([len(prefix_toks)], dtype=torch.long),
            query_start_loc=torch.tensor([0, len(prefix_toks)], dtype=torch.long),
            num_decodes=0,
            num_prefills=1,
            max_seq_len=len(prefix_toks),
        )
        qsl_np = np.array([0, len(ver_toks)], dtype=np.int32)
        mask_np = np.array([True], dtype=bool)
        model._host_rows = (qsl_np, np.arange(len(prefix_toks), len(prefix_toks) + len(ver_toks), dtype=np.int64))
        model._host_verify_mask = mask_np
        try:
            return model(
                token_ids=torch.tensor(ver_toks, dtype=torch.long),
                positions=torch.arange(len(prefix_toks), len(prefix_toks) + len(ver_toks), dtype=torch.long),
                kv_cache=kv,
                slot_mapping=torch.arange(len(prefix_toks), len(prefix_toks) + len(ver_toks), dtype=torch.long),
                block_table=bt,
                seq_lens=torch.tensor([len(prefix_toks) + len(ver_toks)], dtype=torch.long),
                query_start_loc=_NoHostReadTensor(torch.tensor(qsl_np, dtype=torch.long)),
                num_decodes=1 if decode_labelled else 0,
                num_prefills=0 if decode_labelled else 1,
                max_seq_len=len(prefix_toks) + len(ver_toks),
                spec_verify_mask=_NoHostReadTensor(torch.tensor(mask_np, dtype=torch.bool)),
                num_verify=1,
            )
        finally:
            model._host_rows = None
            model._host_verify_mask = None

    # Both decode-labelled (BatchAssembler) and prefill-labelled verify match exact reference!
    got_dec_label = _run_verify(prefix, verify_a, decode_labelled=True)
    got_pre_label = _run_verify(prefix, verify_a, decode_labelled=False)
    torch.testing.assert_close(got_dec_label, ref_logits[5:9], rtol=1e-4, atol=1e-4)
    assert torch.equal(got_dec_label, got_pre_label)

    # Strict causality: changing drafts at pos 7,8 leaves logits at pos 5,6 unchanged
    # (within <= 1 fp32 ULP from MoE expert batch-size grouping) while changing pos 7,8.
    got_alt_draft = _run_verify(prefix, verify_b, decode_labelled=True)
    torch.testing.assert_close(got_alt_draft[:2], got_dec_label[:2], rtol=1e-5, atol=1e-5)
    assert float((got_alt_draft[2:] - got_dec_label[2:]).abs().max()) > 1e-3

    # Direct MLA causal mask check: mutating future draft slots in KV cache produces
    # literally 0.0 difference at earlier verify query positions!
    from tnd.models.deepseek import write_mla_kv_cache

    mla_layer = model.layers[0].self_attn
    kv_c1 = _mla_kv_cache(model, num_blocks=bpr, block_size=page)
    kv_c2 = _mla_kv_cache(model, num_blocks=bpr, block_size=page)
    torch.manual_seed(46)
    h_a = torch.randn(4, model.config.hidden_size)
    h_b = h_a.clone()
    h_b[2:] = torch.randn(2, model.config.hidden_size)
    # Seed prefix KV identically in both caches.
    prefix_latent = torch.randn(5, model.config.kv_lora_rank + model.config.qk_rope_head_dim)
    for kvc in (kv_c1, kv_c2):
        write_mla_kv_cache(0, kvc, prefix_latent, torch.arange(5, dtype=torch.long))
    with torch.no_grad():
        out_c1 = mla_layer(
            h_a, torch.arange(5, 9, dtype=torch.long), kv_c1,
            torch.arange(5, 9, dtype=torch.long), bt, torch.tensor([9], dtype=torch.long),
            torch.tensor([0, 4], dtype=torch.long), 0, 1, 9,
            spec_verify_paged=True, host_qsl=[0, 4],
        )
        out_c2 = mla_layer(
            h_b, torch.arange(5, 9, dtype=torch.long), kv_c2,
            torch.arange(5, 9, dtype=torch.long), bt, torch.tensor([9], dtype=torch.long),
            torch.tensor([0, 4], dtype=torch.long), 0, 1, 9,
            spec_verify_paged=True, host_qsl=[0, 4],
        )
    torch.testing.assert_close(out_c1[:2], out_c2[:2], rtol=0.0, atol=0.0)
    assert float((out_c1[2:] - out_c2[2:]).abs().max()) > 1e-3

    # Prefix sensitivity: mutating cached prefix changes logits at ALL verify positions.
    prefix_alt = [90, 13, 21, 29, 37]
    got_alt_prefix = _run_verify(prefix_alt, verify_a, decode_labelled=True)
    assert float((got_alt_prefix[0] - got_dec_label[0]).abs().max()) > 1e-3

    # Mock _mla_runner wiring: prepare_prefill called once, run_prefill_only per layer,
    # and _prefill_plan_valid invalidated in finally.
    class _MockMlaRunner:
        def __init__(self):
            self._prefill_plan_valid = False
            self.prepare_calls = []
            self.run_prefill_calls = 0

        def prepare_prefill(self, bt_p, sl_p, qo_p, scale=None):
            self.prepare_calls.append((tuple(bt_p.shape), sl_p.tolist(), qo_p.tolist(), scale))
            self._prefill_plan_valid = True
            return int(bt_p.shape[0])

        def prefill_plan_valid(self):
            return self._prefill_plan_valid

        def run_prefill_only(self, ql_nope, q_pe, kv_c, layer_idx):
            self.run_prefill_calls += 1
            return ql_nope.clone()

    kv_mock = _mla_kv_cache(model, num_blocks=bpr, block_size=page)
    mock_runner = _MockMlaRunner()
    kv_mock._mla_runner = mock_runner
    out_mock = model(
        token_ids=torch.tensor(verify_a, dtype=torch.long),
        positions=torch.arange(5, 9, dtype=torch.long),
        kv_cache=kv_mock,
        slot_mapping=torch.arange(5, 9, dtype=torch.long),
        block_table=bt,
        seq_lens=torch.tensor([9], dtype=torch.long),
        query_start_loc=torch.tensor([0, 4], dtype=torch.long),
        num_decodes=1,
        num_prefills=0,
        max_seq_len=9,
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    assert out_mock.shape == (4, 96)
    assert len(mock_runner.prepare_calls) == 1
    assert mock_runner.prepare_calls[0][1] == [9]
    assert mock_runner.prepare_calls[0][2] == [0, 4]
    assert mock_runner.run_prefill_calls == model.num_layers
    assert mock_runner._prefill_plan_valid is False

    # DSA sparse attention refuses speculative verify (not exact under dense absorbed MLA).
    with mock.patch.dict(os.environ, {"TND_ENABLE_DSA": "1"}):
        dsa_model = _init_weights(TndDeepseekV2ForCausalLM(_tiny_deepseek_cfg(dsa_top_k=4)), seed=45)
    assert dsa_model.handles_spec_verify is False
    assert dsa_model._verifies_in_one_forward is False
    with pytest.raises(RuntimeError, match="DSA sparse attention"):
        dsa_model(
            token_ids=torch.tensor(verify_a, dtype=torch.long),
            positions=torch.arange(5, 9, dtype=torch.long),
            kv_cache=_mla_kv_cache(dsa_model, num_blocks=bpr, block_size=page),
            slot_mapping=torch.arange(5, 9, dtype=torch.long),
            block_table=bt,
            seq_lens=torch.tensor([9], dtype=torch.long),
            query_start_loc=torch.tensor([0, 4], dtype=torch.long),
            num_decodes=0,
            num_prefills=1,
            max_seq_len=9,
            spec_verify_mask=torch.tensor([True], dtype=torch.bool),
            num_verify=1,
        )


def test_deepseek_mla_capture_refuses_verify_without_host_arrays():
    model = _init_weights(TndDeepseekV2ForCausalLM(_tiny_deepseek_cfg()), seed=47)
    page, bpr = 4, 6
    kv = _mla_kv_cache(model, num_blocks=bpr, block_size=page)
    bt = torch.arange(bpr, dtype=torch.long).unsqueeze(0)
    fake_cuda_pos = _FakeCudaNoHostReadTensor(torch.arange(5, 9, dtype=torch.long))
    guarded_mask = _FakeCudaNoHostReadTensor(torch.tensor([True], dtype=torch.bool))
    guarded_qsl = _FakeCudaNoHostReadTensor(torch.tensor([0, 4], dtype=torch.long))

    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        # (a) Capturing with host arrays None refuses explicitly without calling .tolist().
        model._host_verify_mask = None
        model._host_rows = None
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            model(
                token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                positions=fake_cuda_pos,
                kv_cache=kv,
                slot_mapping=torch.arange(5, 9, dtype=torch.long),
                block_table=bt,
                seq_lens=torch.tensor([9], dtype=torch.long),
                query_start_loc=guarded_qsl,
                num_decodes=0,
                num_prefills=1,
                max_seq_len=9,
                spec_verify_mask=guarded_mask,
                num_verify=1,
            )

        # (b) Even if host arrays were populated before capture, capturing clears them and
        #     refuses explicitly instead of calling spec_verify_mask.tolist().
        model._host_verify_mask = np.array([True], dtype=bool)
        model._host_rows = (
            np.array([0, 4], dtype=np.int32),
            np.arange(5, 9, dtype=np.int64),
        )
        try:
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                model(
                    token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                    positions=fake_cuda_pos,
                    kv_cache=kv,
                    slot_mapping=torch.arange(5, 9, dtype=torch.long),
                    block_table=bt,
                    seq_lens=torch.tensor([9], dtype=torch.long),
                    query_start_loc=guarded_qsl,
                    num_decodes=0,
                    num_prefills=1,
                    max_seq_len=9,
                    spec_verify_mask=guarded_mask,
                    num_verify=1,
                )
        finally:
            model._host_verify_mask = None
            model._host_rows = None

        # (c) When host_verify_mask is supplied but host_rows is None and query_start_loc is
        #     on a capturing CUDA stream, refuses explicitly without query_start_loc.tolist().
        model._host_verify_mask = np.array([True], dtype=bool)
        model._host_rows = None
        try:
            with pytest.raises(RuntimeError, match="CUDA graph capture.*query_start_loc"):
                model(
                    token_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                    positions=torch.arange(5, 9, dtype=torch.long),
                    kv_cache=kv,
                    slot_mapping=torch.arange(5, 9, dtype=torch.long),
                    block_table=bt,
                    seq_lens=torch.tensor([9], dtype=torch.long),
                    query_start_loc=guarded_qsl,
                    num_decodes=0,
                    num_prefills=1,
                    max_seq_len=9,
                    spec_verify_mask=guarded_mask,
                    num_verify=1,
                )
        finally:
            model._host_verify_mask = None
            model._host_rows = None


# ---------------------------------------------------------------------------
# 5. Qwen3.5/3.6-MoE: GDN snapshot + bit-exact rollback after draft rejection
# ---------------------------------------------------------------------------


def _tiny_qwen3_x_cfg():
    return types.SimpleNamespace(
        model_type="qwen3_5_moe_text",
        vocab_size=96,
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=24,
        num_experts=6,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rope_parameters=dict(rope_type="default", rope_theta=1_000_000.0, partial_rotary_factor=0.5),
    )


def _init_qwen3_x_model(seed=55, slots=4, page=4, *, enable_verify_rollback=False):
    model = TndQwen3XMoeForCausalLM(_tiny_qwen3_x_cfg())
    _init_weights(model, seed=seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.uniform_(-0.2, 0.2)
    model.allocate_request_state(slots, "cpu", block_size=page)
    if enable_verify_rollback:
        model.enable_spec_verify_rollback(True)
    return model


def _run_qwen3_x_step(model, kv, rows, slots, *, bpr=8, verify_mask=None, use_host_rows=False):
    """Run one Qwen3.5-MoE step. ``rows``: [(req_id, tok_ids, cached_len)], decodes first."""
    page = kv.block_size
    tokens, positions, smap, qsl, lens = [], [], [], [0], []
    tables = [list(range(req * bpr, (req + 1) * bpr)) for req, _, _ in rows]
    for i, (_req, new, cached) in enumerate(rows):
        tokens += new
        positions += list(range(cached, cached + len(new)))
        smap += [tables[i][p // page] * page + p % page for p in range(cached, cached + len(new))]
        qsl.append(qsl[-1] + len(new))
        lens.append(cached + len(new))
    n_dec = sum(
        1 for i, (_r, new, cached) in enumerate(rows)
        if len(new) == 1 and cached > 0 and (verify_mask is None or not verify_mask[i])
    )
    starts = [cached for _, _, cached in rows]
    model.bind_request_slots(
        np.asarray(tables, dtype=np.int64), list(slots), starts, [len(n) for _, n, _ in rows],
    )
    qsl_t = torch.tensor(qsl, dtype=torch.long)
    smap_t = torch.tensor(smap, dtype=torch.long)
    mask_t = None if verify_mask is None else torch.tensor(verify_mask, dtype=torch.bool)
    nv = 0 if verify_mask is None else sum(1 for v in verify_mask if v)
    if use_host_rows:
        model._host_rows = (np.asarray(qsl, dtype=np.int32), np.asarray(positions, dtype=np.int64))
        model._host_verify_mask = None if verify_mask is None else np.asarray(verify_mask, dtype=bool)
        qsl_t = _NoHostReadTensor(qsl_t)
        smap_t = _NoHostReadTensor(smap_t)
        if mask_t is not None:
            mask_t = _NoHostReadTensor(mask_t)
    try:
        return model(
            token_ids=torch.tensor(tokens, dtype=torch.long),
            positions=torch.tensor(positions, dtype=torch.long),
            kv_cache=kv,
            slot_mapping=smap_t,
            block_table=torch.tensor(tables, dtype=torch.long),
            seq_lens=torch.tensor(lens, dtype=torch.long),
            query_start_loc=qsl_t,
            num_decodes=n_dec,
            num_prefills=len(rows) - n_dec,
            max_seq_len=max(lens),
            spec_verify_mask=mask_t,
            num_verify=nv,
        )
    finally:
        model._host_rows = None
        model._host_verify_mask = None


def test_qwen3_x_moe_gdn_snapshot_and_bit_exact_rollback():
    page, bpr = 4, 8
    prompt = [4, 11, 22, 33, 44]
    verify_window = [55, 66, 77, 88]  # pos 5 (confirmed) + 3 drafts (pos 6, 7, 8)
    recovery_tok = 91

    # Build golden sequential reference: prompt, then decode each token of verify_window one by one,
    # capturing exact GDN state after 0, 1, 2, 3, 4 tokens of verify_window.
    ref_model = _init_qwen3_x_model(seed=55, slots=4, page=page)
    ref_kv = _dense_kv_cache(ref_model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(ref_model, ref_kv, [(0, prompt, 0)], [0], bpr=bpr)
    ref_states = [
        (
            ref_model._state.conv[:, 0].clone(),
            ref_model._state.ssm[:, 0].clone(),
            ref_model._state.applied[:, 0].clone(),
        )
    ]
    ref_verify_logits = []
    for j, tok in enumerate(verify_window):
        out = _run_qwen3_x_step(ref_model, ref_kv, [(0, [tok], len(prompt) + j)], [0], bpr=bpr)
        ref_verify_logits.append(out[0])
        ref_states.append(
            (
                ref_model._state.conv[:, 0].clone(),
                ref_model._state.ssm[:, 0].clone(),
                ref_model._state.applied[:, 0].clone(),
            )
        )
    ref_verify_logits = torch.stack(ref_verify_logits, dim=0)

    # Now test speculative verify + bit-exact rollback for EVERY accepted_count in 0..4!
    for accepted in range(len(verify_window) + 1):
        model = _init_qwen3_x_model(seed=55, slots=4, page=page, enable_verify_rollback=True)
        kv = _dense_kv_cache(model, num_blocks=4 * bpr, block_size=page)
        _run_qwen3_x_step(model, kv, [(0, prompt, 0)], [0], bpr=bpr)
        pre_conv = model._state.conv[:, 0].clone()
        pre_ssm = model._state.ssm[:, 0].clone()
        pre_applied = model._state.applied[:, 0].clone()

        got_verify = _run_qwen3_x_step(
            model, kv, [(0, verify_window, len(prompt))], [0],
            bpr=bpr, verify_mask=[True], use_host_rows=True,
        )
        assert model.verify_snapshot_slots == (0,)
        torch.testing.assert_close(got_verify, ref_verify_logits, rtol=1e-4, atol=1e-4)

        # Grab exact recorded snapshot at `accepted` before rollback consumes it.
        snap = model._state._verify_snapshots[0]
        snap_conv = snap.conv[:, accepted].clone()
        snap_ssm = snap.ssm[:, accepted].clone()
        snap_applied = snap.applied[:, accepted].clone()

        # Roll back (keep_snapshot=True first) -> mutate live state -> roll back again:
        # proves bit-exact restoration from snapshot with zero drift.
        rolled = model.rollback_spec_verify(0, accepted, keep_snapshot=True)
        assert rolled == 1
        assert model.verify_snapshot_slots == (0,)
        assert torch.equal(model._state.conv[:, 0], snap_conv)
        assert torch.equal(model._state.ssm[:, 0], snap_ssm)
        assert torch.equal(model._state.applied[:, 0], snap_applied)

        model._state.conv[:, 0].fill_(123.0)
        model._state.ssm[:, 0].fill_(-456.0)
        model._state.applied[:, 0].fill_(999)
        rolled = model.rollback_spec_verify(0, accepted)
        assert rolled == 1
        assert model.verify_snapshot_slots == ()
        assert torch.equal(model._state.conv[:, 0], snap_conv)
        assert torch.equal(model._state.ssm[:, 0], snap_ssm)
        assert torch.equal(model._state.applied[:, 0], snap_applied)

        want_conv, want_ssm, want_applied = ref_states[accepted]
        assert torch.equal(model._state.applied[:, 0], want_applied), f"applied mismatch at accepted={accepted}"
        if accepted == 0:
            # accepted=0 restores pre-draft state bit-for-bit.
            assert torch.equal(model._state.conv[:, 0], pre_conv)
            assert torch.equal(model._state.ssm[:, 0], pre_ssm)
            assert torch.equal(model._state.applied[:, 0], pre_applied)
            assert torch.equal(model._state.conv[:, 0], want_conv)
            assert torch.equal(model._state.ssm[:, 0], want_ssm)
        else:
            # Batched [4, D] linear projection vs 1-token [1, D] projection differs by <= 1 fp32 ULP.
            torch.testing.assert_close(model._state.conv[:, 0], want_conv, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(model._state.ssm[:, 0], want_ssm, rtol=1e-5, atol=1e-5)

    # Direct bit-exact recurrence check: when per-token projections are identical,
    # `_verify_linear_row` records states that match sequential decode in `forward` bit-for-bit!
    gdn_model = _init_qwen3_x_model(seed=56, slots=2, page=page)
    gdn = gdn_model.layers[0].linear_attn
    torch.manual_seed(77)
    x_seq = torch.randn(4, gdn.hidden_size)
    qkv_steps = [gdn.in_proj_qkv(x_seq[j : j + 1]) for j in range(4)]
    b_steps = [gdn.in_proj_b(x_seq[j : j + 1]) for j in range(4)]
    a_steps = [gdn.in_proj_a(x_seq[j : j + 1]) for j in range(4)]
    beta_steps = [b.float().sigmoid() for b in b_steps]
    g_steps = [-gdn.A_log.float().exp() * torch.nn.functional.softplus(a.float() + gdn.dt_bias.float()) for a in a_steps]

    # Run sequential 1-token decode on slot 0 and record exact states after 0..4 tokens.
    gdn_model._state.conv.zero_()
    gdn_model._state.ssm.zero_()
    gdn_model._state.applied.fill_(-1)
    exact_ref = [
        (gdn_model._state.conv[0, 0].clone(), gdn_model._state.ssm[0, 0].clone(), gdn_model._state.applied[0, 0].clone())
    ]
    for j in range(4):
        dec_rows = types.SimpleNamespace(
            num_decodes=1,
            read=torch.tensor([0], dtype=torch.long),
            write=torch.tensor([0], dtype=torch.long),
            fresh=torch.tensor([0.0 if j == 0 else 1.0], dtype=torch.float32),
            start_pos=torch.tensor([j], dtype=torch.long),
            end_pos=torch.empty(0, dtype=torch.int32),
            prefill_bounds=(),
            qsl=torch.tensor([0, 1], dtype=torch.long),
            graph=False,
            verify_prefill_mask=None,
            verify_prefill_slots=None,
            host_bounds=lambda: (),
        )
        gdn.forward(x_seq[j : j + 1], gdn_model._state, dec_rows, fused_decode=False)
        exact_ref.append(
            (gdn_model._state.conv[0, 0].clone(), gdn_model._state.ssm[0, 0].clone(), gdn_model._state.applied[0, 0].clone())
        )

    # Run `_verify_linear_row` on slot 1 with identical per-token projections and verify bit-exact rollback for 0..4.
    gdn_model._state.begin_verify_snapshot(1, num_tokens=4)
    ver_rows = types.SimpleNamespace(
        num_decodes=0,
        read=torch.tensor([1], dtype=torch.long),
        write=torch.tensor([1], dtype=torch.long),
        fresh=torch.tensor([0.0], dtype=torch.float32),
        start_pos=torch.tensor([0], dtype=torch.long),
        end_pos=torch.tensor([3], dtype=torch.int32),
        prefill_bounds=((0, 4),),
        qsl=torch.tensor([0, 4], dtype=torch.long),
        graph=False,
        verify_prefill_mask=(True,),
        verify_prefill_slots=(1,),
        host_bounds=lambda: ((0, 4),),
    )
    core_out = torch.empty(4, gdn.num_v_heads, gdn.head_v_dim, dtype=torch.float32)
    gdn._verify_linear_row(
        0, 0, 0, 4,
        torch.cat(qkv_steps, dim=0),
        torch.cat(g_steps, dim=0),
        torch.cat(beta_steps, dim=0),
        gdn.conv1d.weight[:, 0, :],
        gdn_model._state,
        0,
        ver_rows,
        core_out,
        x_seq.dtype,
    )
    for accepted in range(5):
        gdn_model._state.rollback_verify(1, accepted, keep_snapshot=True)
        assert torch.equal(gdn_model._state.conv[0, 1], exact_ref[accepted][0])
        assert torch.equal(gdn_model._state.ssm[0, 1], exact_ref[accepted][1])
        assert torch.equal(gdn_model._state.applied[0, 1], exact_ref[accepted][2])
    gdn_model._state.clear_verify_snapshots()

    # Verify continuation after partial draft rejection (accepted=2: pos 5,6 kept, pos 7,8 rejected):
    # next decode feeds recovery_tok at pos 7 and must match an un-speculated reference!
    ref_cont_model = _init_qwen3_x_model(seed=55, slots=4, page=page)
    ref_cont_kv = _dense_kv_cache(ref_cont_model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(ref_cont_model, ref_cont_kv, [(0, prompt, 0)], [0], bpr=bpr)
    _run_qwen3_x_step(ref_cont_model, ref_cont_kv, [(0, [verify_window[0]], 5)], [0], bpr=bpr)
    _run_qwen3_x_step(ref_cont_model, ref_cont_kv, [(0, [verify_window[1]], 6)], [0], bpr=bpr)
    want_next = _run_qwen3_x_step(ref_cont_model, ref_cont_kv, [(0, [recovery_tok], 7)], [0], bpr=bpr)

    spec_model = _init_qwen3_x_model(seed=55, slots=4, page=page, enable_verify_rollback=True)
    spec_kv = _dense_kv_cache(spec_model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(spec_model, spec_kv, [(0, prompt, 0)], [0], bpr=bpr)
    _run_qwen3_x_step(
        spec_model, spec_kv, [(0, verify_window, 5)], [0],
        bpr=bpr, verify_mask=[True], use_host_rows=True,
    )
    spec_model.rollback_spec_verify([0], [2])
    got_next = _run_qwen3_x_step(spec_model, spec_kv, [(0, [recovery_tok], 7)], [0], bpr=bpr)
    torch.testing.assert_close(got_next, want_next, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(spec_model._state.ssm[:, 0], ref_cont_model._state.ssm[:, 0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(spec_model._state.conv[:, 0], ref_cont_model._state.conv[:, 0], rtol=1e-5, atol=1e-5)
    assert torch.equal(spec_model._state.applied[:, 0], ref_cont_model._state.applied[:, 0])

    # Mixed batch: decode row (slot 1) + verify row (slot 0) + fresh prompt row (slot 2)
    # with zero .tolist() syncs on query_start_loc / spec_verify_mask.
    mix_model = _init_qwen3_x_model(seed=55, slots=4, page=page, enable_verify_rollback=True)
    mix_kv = _dense_kv_cache(mix_model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(mix_model, mix_kv, [(0, prompt, 0), (1, [8, 9, 10], 0)], [0, 1], bpr=bpr)
    pre_slot0 = (
        mix_model._state.conv[:, 0].clone(),
        mix_model._state.ssm[:, 0].clone(),
        mix_model._state.applied[:, 0].clone(),
    )
    mix_out = _run_qwen3_x_step(
        mix_model, mix_kv,
        [(1, [12], 3), (0, verify_window, 5), (2, [2, 3, 4], 0)],
        [1, 0, 2],
        bpr=bpr,
        verify_mask=[False, True, False],
        use_host_rows=True,
    )
    assert mix_out.shape == (1 + 4 + 3, 96)
    assert mix_model.verify_snapshot_slots == (0,)
    # Batch rollback skips None entries for non-verify rows and restores verify slot 0 bit-exact.
    assert mix_model.rollback_spec_verify([1, 0, 2], [None, 0, None]) == 1
    assert torch.equal(mix_model._state.conv[:, 0], pre_slot0[0])
    assert torch.equal(mix_model._state.ssm[:, 0], pre_slot0[1])
    assert torch.equal(mix_model._state.applied[:, 0], pre_slot0[2])

    # Error handling: missing snapshot raises KeyError; out-of-range accepted raises ValueError.
    with pytest.raises(KeyError, match="no speculative verify snapshot"):
        mix_model.rollback_spec_verify(0, 0)
    mix_model.snapshot_spec_verify(0, num_tokens=2)
    with pytest.raises(ValueError, match="accepted_count"):
        mix_model.rollback_spec_verify(0, 3)
    mix_model._state.clear_verify_snapshots()


def test_qwen3_x_moe_fail_closed_rollback_contract_and_dead_rows():
    page, bpr = 4, 8
    prompt = [4, 11, 22, 33, 44]
    verify_window = [55, 66, 77, 88]

    # (a) Default TndQwen3XMoeForCausalLM refuses spec_verify_mask fail-closed until
    #     enable_spec_verify_rollback(True) is called, leaving GDN state untouched.
    model = _init_qwen3_x_model(seed=57, slots=4, page=page)
    assert model._spec_verify_rollback_wired is False
    kv = _dense_kv_cache(model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(model, kv, [(0, prompt, 0)], [0], bpr=bpr)
    saved_conv = model._state.conv[:, 0].clone()
    saved_ssm = model._state.ssm[:, 0].clone()
    saved_applied = model._state.applied[:, 0].clone()

    with pytest.raises(RuntimeError, match="fail-closed.*rollback_spec_verify"):
        _run_qwen3_x_step(
            model, kv, [(0, verify_window, len(prompt))], [0],
            bpr=bpr, verify_mask=[True], use_host_rows=True,
        )
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], saved_conv)
    assert torch.equal(model._state.ssm[:, 0], saved_ssm)
    assert torch.equal(model._state.applied[:, 0], saved_applied)

    # All-False verify mask (zero verify rows) is NOT refused on a default model.
    _run_qwen3_x_step(
        model, kv, [(1, [6, 7, 8], 0)], [1],
        bpr=bpr, verify_mask=[False], use_host_rows=True,
    )
    assert model.verify_snapshot_slots == ()

    # (b) Opting in via enable_spec_verify_rollback(True) admits verify + bit-exact rollback.
    model.enable_spec_verify_rollback(True)
    assert model._spec_verify_rollback_wired is True
    _run_qwen3_x_step(
        model, kv, [(0, verify_window, len(prompt))], [0],
        bpr=bpr, verify_mask=[True], use_host_rows=True,
    )
    assert model.verify_snapshot_slots == (0,)

    # (c) Forgetting to call rollback_spec_verify before begin_step() OR bind() raises
    #     RuntimeError loudly and preserves the unconsumed snapshot instead of discarding it!
    with pytest.raises(RuntimeError, match="unconsumed speculative verify snapshot"):
        model.begin_served_step()
    assert model.verify_snapshot_slots == (0,)

    with pytest.raises(RuntimeError, match="unconsumed speculative verify snapshot"):
        model.bind_request_slots(
            np.asarray([list(range(bpr))], dtype=np.int64), [0], [len(prompt) + 1], [1],
        )
    assert model.verify_snapshot_slots == (0,)

    # Scalar rollback_spec_verify skips invalid (< 0) and trash slots cleanly (matching sequence
    # branch) and executes inside torch.inference_mode() even under torch.enable_grad().
    assert model.rollback_spec_verify(-1, 0) == 0
    assert model.rollback_spec_verify(model._state.trash, 0) == 0
    assert model.verify_snapshot_slots == (0,)

    seen_inference_mode = []
    orig_rb = model._state.rollback_verify

    def _spy_rb(*args, **kwargs):
        seen_inference_mode.append(torch.is_inference_mode_enabled())
        return orig_rb(*args, **kwargs)

    with mock.patch.object(model._state, "rollback_verify", side_effect=_spy_rb):
        with torch.enable_grad():
            assert model.rollback_spec_verify(0, 0) == 1
    assert seen_inference_mode == [True]
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], saved_conv)
    assert torch.equal(model._state.ssm[:, 0], saved_ssm)
    assert torch.equal(model._state.applied[:, 0], saved_applied)

    # Once consumed, begin_served_step() and bind_request_slots() succeed cleanly.
    model.begin_served_step()
    model.bind_request_slots(
        np.asarray([list(range(bpr))], dtype=np.int64), [0], [len(prompt)], [1],
    )

    # Disabling rollback opt-in re-arms the fail-closed guard.
    model.enable_spec_verify_rollback(False)
    with pytest.raises(RuntimeError, match="fail-closed.*rollback_spec_verify"):
        _run_qwen3_x_step(
            model, kv, [(0, verify_window, len(prompt))], [0],
            bpr=bpr, verify_mask=[True], use_host_rows=True,
        )

    # (d) Dead rows (slot_mapping < 0, e.g. warmup dummy rows) skip snapshot allocation
    #     and writes in forward(), leaving live slot state untouched and next bind clean!
    model.enable_spec_verify_rollback(True)
    bt0 = list(range(bpr))
    bt2 = list(range(2 * bpr, 3 * bpr))
    # Case 1: single dead warmup verify row even though slot 0 was bound.
    model.bind_request_slots(np.asarray([bt0], dtype=np.int64), [0], [len(prompt)], [len(verify_window)])
    model(
        token_ids=torch.tensor(verify_window, dtype=torch.long),
        positions=torch.arange(len(prompt), len(prompt) + len(verify_window), dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.full((len(verify_window),), -1, dtype=torch.long),
        block_table=torch.tensor([bt0], dtype=torch.long),
        seq_lens=torch.tensor([len(prompt) + len(verify_window)], dtype=torch.long),
        query_start_loc=torch.tensor([0, len(verify_window)], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=len(prompt) + len(verify_window),
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], saved_conv)
    assert torch.equal(model._state.ssm[:, 0], saved_ssm)
    assert torch.equal(model._state.applied[:, 0], saved_applied)
    model.begin_served_step()

    # Case 2: mixed live verify row (slot 0) + dead warmup verify row (slot 2, slot_mapping < 0).
    slot2_conv = model._state.conv[:, 2].clone()
    slot2_ssm = model._state.ssm[:, 2].clone()
    slot2_applied = model._state.applied[:, 2].clone()
    live_slots = [bt0[p // page] * page + p % page for p in range(len(prompt), len(prompt) + len(verify_window))]
    dead_slots = [-1] * len(verify_window)
    model.bind_request_slots(
        np.asarray([bt0, bt2], dtype=np.int64), [0, 2],
        [len(prompt), len(prompt)], [len(verify_window), len(verify_window)],
    )
    model(
        token_ids=torch.tensor(verify_window + verify_window, dtype=torch.long),
        positions=torch.tensor(
            list(range(len(prompt), len(prompt) + len(verify_window))) * 2, dtype=torch.long,
        ),
        kv_cache=kv,
        slot_mapping=torch.tensor(live_slots + dead_slots, dtype=torch.long),
        block_table=torch.tensor([bt0, bt2], dtype=torch.long),
        seq_lens=torch.tensor([len(prompt) + len(verify_window)] * 2, dtype=torch.long),
        query_start_loc=torch.tensor([0, len(verify_window), 2 * len(verify_window)], dtype=torch.long),
        num_decodes=0,
        num_prefills=2,
        max_seq_len=len(prompt) + len(verify_window),
        spec_verify_mask=torch.tensor([True, True], dtype=torch.bool),
        num_verify=2,
    )
    # Only live slot 0 got a snapshot; dead slot 2 allocated no snapshot and stayed untouched.
    assert model.verify_snapshot_slots == (0,)
    assert torch.equal(model._state.conv[:, 2], slot2_conv)
    assert torch.equal(model._state.ssm[:, 2], slot2_ssm)
    assert torch.equal(model._state.applied[:, 2], slot2_applied)
    assert model.rollback_spec_verify([0, 2], [0, None]) == 1
    assert model.verify_snapshot_slots == ()
    model.begin_served_step()


def test_qwen3_x_moe_verify_oom_and_exception_cleanup():
    page, bpr = 4, 8
    prompt0 = [4, 11, 22, 33, 44]
    prompt1 = [7, 14, 21, 28]
    verify_window = [55, 66, 77, 88]

    model = _init_qwen3_x_model(seed=58, slots=4, page=page, enable_verify_rollback=True)
    kv = _dense_kv_cache(model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(model, kv, [(0, prompt0, 0), (1, prompt1, 0)], [0, 1], bpr=bpr)
    pre0 = (
        model._state.conv[:, 0].clone(),
        model._state.ssm[:, 0].clone(),
        model._state.applied[:, 0].clone(),
    )
    pre1 = (
        model._state.conv[:, 1].clone(),
        model._state.ssm[:, 1].clone(),
        model._state.applied[:, 1].clone(),
    )

    # (a) Mid-forward torch.OutOfMemoryError after layers 0 & 1 already mutated verify slot 0
    #     and continuing non-verify prefill slot 1: forward() restores/clears verify snapshots,
    #     recover_after_oom() restores all continuing rows, and begin_served_step() succeeds.
    model.begin_served_step()
    with mock.patch.object(
        model.layers[2], "forward", side_effect=torch.OutOfMemoryError("simulated verify OOM"),
    ):
        with pytest.raises(torch.OutOfMemoryError, match="simulated verify OOM"):
            _run_qwen3_x_step(
                model, kv,
                [(0, verify_window, len(prompt0)), (1, [35, 42], len(prompt1))],
                [0, 1],
                bpr=bpr,
                verify_mask=[True, False],
                use_host_rows=True,
            )
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    model.recover_after_oom()
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    assert torch.equal(model._state.conv[:, 1], pre1[0])
    assert torch.equal(model._state.ssm[:, 1], pre1[1])
    assert torch.equal(model._state.applied[:, 1], pre1[2])
    # Next step MUST NOT wedge on begin_served_step() or bind_request_slots()!
    model.begin_served_step()
    out_retry = _run_qwen3_x_step(
        model, kv, [(0, verify_window, len(prompt0))], [0],
        bpr=bpr, verify_mask=[True], use_host_rows=True,
    )
    assert out_retry.shape == (len(verify_window), 96)
    assert model.verify_snapshot_slots == (0,)
    assert model.rollback_spec_verify(0, 0) == 1
    assert model.verify_snapshot_slots == ()

    # (b) Mid-forward non-OOM RuntimeError (caller does NOT call recover_after_oom()):
    #     forward() still restores slot 0 and clears its verify snapshot so next step succeeds.
    model.begin_served_step()
    with mock.patch.object(
        model.layers[1], "forward", side_effect=RuntimeError("simulated layer error"),
    ):
        with pytest.raises(RuntimeError, match="simulated layer error"):
            _run_qwen3_x_step(
                model, kv, [(0, verify_window, len(prompt0))], [0],
                bpr=bpr, verify_mask=[True], use_host_rows=True,
            )
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    model.begin_served_step()
    model.bind_request_slots(
        np.asarray([list(range(bpr))], dtype=np.int64), [0], [len(prompt0)], [1],
    )

    # (c) OOM on the 2nd verify row's begin_verify_snapshot cleans up the 1st row's snapshot!
    orig_begin = model._state.begin_verify_snapshot
    call_count = 0

    def _fail_second_snapshot(slot, num_tokens):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise torch.OutOfMemoryError("simulated snapshot alloc OOM")
        return orig_begin(slot, num_tokens)

    model.begin_served_step()
    with mock.patch.object(model._state, "begin_verify_snapshot", side_effect=_fail_second_snapshot):
        with pytest.raises(torch.OutOfMemoryError, match="simulated snapshot alloc OOM"):
            _run_qwen3_x_step(
                model, kv,
                [(0, verify_window, len(prompt0)), (1, verify_window, len(prompt1))],
                [0, 1],
                bpr=bpr,
                verify_mask=[True, True],
                use_host_rows=True,
            )
    assert model.verify_snapshot_slots == ()
    model.begin_served_step()

    # (d) Post-forward OOM (forward() returned normally with active verify snapshots, then e.g.
    #     sampler OOMs before rollback_spec_verify runs): recover_after_oom() restores index-0
    #     state and clears _verify_snapshots cleanly, EVEN when _saved/_saved_rows are empty!
    _run_qwen3_x_step(
        model, kv, [(0, verify_window, len(prompt0))], [0],
        bpr=bpr, verify_mask=[True], use_host_rows=True,
    )
    assert model.verify_snapshot_slots == (0,)
    assert not torch.equal(model._state.applied[:, 0], pre0[2])
    model.recover_after_oom()
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    model.begin_served_step()

    # Direct check: _saved and _saved_rows are BOTH empty (e.g. start_pos == 0 verify row or
    # pre-save failure) while _verify_snapshots holds slot 0 -> restore() still restores index 0
    # and unconditionally clears _verify_snapshots!
    model._state._saved = {}
    model._state._saved_rows = []
    model._state.begin_verify_snapshot(0, 3)
    model._state.conv[:, 0].fill_(77.0)
    model._state.ssm[:, 0].fill_(-88.0)
    model._state.applied[:, 0].fill_(123)
    assert model._state.restore() == 1
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    model.begin_served_step()


def test_qwen3_x_moe_host_rows_verify_zero_d2h_sync():
    page, bpr = 4, 8
    prompt = [4, 11, 22, 33, 44]
    verify_window = [55, 66, 77, 88]

    model = _init_qwen3_x_model(seed=59, slots=4, page=page, enable_verify_rollback=True)
    kv = _dense_kv_cache(model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(model, kv, [(0, prompt, 0)], [0], bpr=bpr)
    pre0 = (
        model._state.conv[:, 0].clone(),
        model._state.ssm[:, 0].clone(),
        model._state.applied[:, 0].clone(),
    )
    pre2 = (
        model._state.conv[:, 2].clone(),
        model._state.ssm[:, 2].clone(),
        model._state.applied[:, 2].clone(),
    )

    bt0 = list(range(bpr))
    bt2 = list(range(2 * bpr, 3 * bpr))
    live_slots = [bt0[p // page] * page + p % page for p in range(len(prompt), len(prompt) + len(verify_window))]
    pad_slots = [-1] * len(verify_window)
    qsl_np = np.array([0, len(verify_window), 2 * len(verify_window)], dtype=np.int32)
    pos_np = np.array(
        list(range(len(prompt), len(prompt) + len(verify_window))) * 2, dtype=np.int64,
    )
    mask_np = np.array([True, True], dtype=bool)

    # Served host_rows path: row 0 is live verify (slot 0), row 1 is pad/dead verify (slot -1).
    # Wrapping slot_mapping, query_start_loc, AND spec_verify_mask in _NoHostReadTensor
    # proves ZERO blocking D2H syncs (.tolist() / .item() / .cpu()) execute!
    model.begin_served_step()
    model.bind_request_slots(
        np.asarray([bt0, bt2], dtype=np.int64), [0, -1],
        [len(prompt), len(prompt)], [len(verify_window), len(verify_window)],
    )
    model._host_rows = (qsl_np, pos_np)
    model._host_verify_mask = mask_np
    try:
        out = model(
            token_ids=torch.tensor(verify_window + verify_window, dtype=torch.long),
            positions=torch.tensor(pos_np, dtype=torch.long),
            kv_cache=kv,
            slot_mapping=_NoHostReadTensor(torch.tensor(live_slots + pad_slots, dtype=torch.long)),
            block_table=torch.tensor([bt0, bt2], dtype=torch.long),
            seq_lens=torch.tensor([len(prompt) + len(verify_window)] * 2, dtype=torch.long),
            query_start_loc=_NoHostReadTensor(torch.tensor(qsl_np, dtype=torch.long)),
            num_decodes=0,
            num_prefills=2,
            max_seq_len=len(prompt) + len(verify_window),
            spec_verify_mask=_NoHostReadTensor(torch.tensor(mask_np, dtype=torch.bool)),
            num_verify=2,
        )
    finally:
        model._host_rows = None
        model._host_verify_mask = None

    assert out.shape == (2 * len(verify_window), 96)
    assert model.verify_snapshot_slots == (0,)
    assert torch.equal(model._state.conv[:, 2], pre2[0])
    assert torch.equal(model._state.ssm[:, 2], pre2[1])
    assert torch.equal(model._state.applied[:, 2], pre2[2])
    assert model.rollback_spec_verify([0, -1], [0, None]) == 1
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    model.begin_served_step()


def test_qwen3_x_moe_partial_dead_slot_mapping_liveness_agreement():
    page, bpr = 4, 8
    prompt = [4, 11, 22, 33, 44]
    verify_window = [55, 66, 77, 88]

    model = _init_qwen3_x_model(seed=60, slots=4, page=page, enable_verify_rollback=True)
    kv = _dense_kv_cache(model, num_blocks=4 * bpr, block_size=page)
    _run_qwen3_x_step(model, kv, [(0, prompt, 0), (1, [9, 10, 11], 0)], [0, 1], bpr=bpr)
    pre0 = (
        model._state.conv[:, 0].clone(),
        model._state.ssm[:, 0].clone(),
        model._state.applied[:, 0].clone(),
    )
    pre1 = (
        model._state.conv[:, 1].clone(),
        model._state.ssm[:, 1].clone(),
        model._state.applied[:, 1].clone(),
    )
    bt0 = list(range(bpr))
    bt1 = list(range(bpr, 2 * bpr))
    live_slots = [bt0[p // page] * page + p % page for p in range(len(prompt), len(prompt) + len(verify_window))]

    # (a) Partially dead slot_mapping [s0, s1, -1, -1] with host_rows=None:
    #     StepRows._lookup classifies row as live (slot_mapping[first_tok] >= 0) -> rows.write=[0].
    #     verify_prefill_slots MUST agree so slot 0 is snapshotted and rolls back bit-exact
    #     (ZERO un-snapshotted state mutation!).
    model.bind_request_slots(np.asarray([bt0], dtype=np.int64), [0], [len(prompt)], [len(verify_window)])
    partial_live_first = [live_slots[0], live_slots[1], -1, -1]
    model(
        token_ids=torch.tensor(verify_window, dtype=torch.long),
        positions=torch.arange(len(prompt), len(prompt) + len(verify_window), dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.tensor(partial_live_first, dtype=torch.long),
        block_table=torch.tensor([bt0], dtype=torch.long),
        seq_lens=torch.tensor([len(prompt) + len(verify_window)], dtype=torch.long),
        query_start_loc=torch.tensor([0, len(verify_window)], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=len(prompt) + len(verify_window),
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    assert model.verify_snapshot_slots == (0,)
    assert model.rollback_spec_verify(0, 0) == 1
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])

    # (b) Partially dead slot_mapping [-1, s1, s2, s3] with host_rows=None:
    #     StepRows._lookup classifies row as dead (slot_mapping[first_tok] < 0) -> rows.write=[trash].
    #     verify_prefill_slots MUST agree: NO snapshot allocated and live slot 0 stays untouched!
    partial_dead_first = [-1, live_slots[1], live_slots[2], live_slots[3]]
    model(
        token_ids=torch.tensor(verify_window, dtype=torch.long),
        positions=torch.arange(len(prompt), len(prompt) + len(verify_window), dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.tensor(partial_dead_first, dtype=torch.long),
        block_table=torch.tensor([bt0], dtype=torch.long),
        seq_lens=torch.tensor([len(prompt) + len(verify_window)], dtype=torch.long),
        query_start_loc=torch.tensor([0, len(verify_window)], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=len(prompt) + len(verify_window),
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])

    # (c) Stale _bound_row_slots ([1] from an earlier bind) with host_rows=None while block_table
    #     resolves req 0 -> slot 0: must use authoritative rows.write ([0]), snapshot slot 0
    #     (NOT stale slot 1), leave slot 1 untouched, and roll back slot 0 bit-exact!
    model.bind_request_slots(np.asarray([bt1], dtype=np.int64), [1], [3], [1])
    assert model._state._bound_row_slots == [1]
    model(
        token_ids=torch.tensor(verify_window, dtype=torch.long),
        positions=torch.arange(len(prompt), len(prompt) + len(verify_window), dtype=torch.long),
        kv_cache=kv,
        slot_mapping=torch.tensor(live_slots, dtype=torch.long),
        block_table=torch.tensor([bt0], dtype=torch.long),
        seq_lens=torch.tensor([len(prompt) + len(verify_window)], dtype=torch.long),
        query_start_loc=torch.tensor([0, len(verify_window)], dtype=torch.long),
        num_decodes=0,
        num_prefills=1,
        max_seq_len=len(prompt) + len(verify_window),
        spec_verify_mask=torch.tensor([True], dtype=torch.bool),
        num_verify=1,
    )
    assert model.verify_snapshot_slots == (0,)
    assert torch.equal(model._state.conv[:, 1], pre1[0])
    assert torch.equal(model._state.ssm[:, 1], pre1[1])
    assert torch.equal(model._state.applied[:, 1], pre1[2])
    assert model.rollback_spec_verify(0, 0) == 1
    assert model.verify_snapshot_slots == ()
    assert torch.equal(model._state.conv[:, 0], pre0[0])
    assert torch.equal(model._state.ssm[:, 0], pre0[1])
    assert torch.equal(model._state.applied[:, 0], pre0[2])
    model.begin_served_step()


# ---------------------------------------------------------------------------
# 6. VerifyCUDAGraphRunner: (B, K) bucketing + shared pool + zero warning spam
# ---------------------------------------------------------------------------


def test_verify_cuda_graph_runner_bk_bucketing_shared_pool_and_backwards_compat(caplog):
    shared_ws = torch.zeros(16, dtype=torch.uint8)
    template = types.SimpleNamespace(
        max_blocks_per_seq=8,
        page_size=16,
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=32,
        dtype=torch.float32,
        _workspace=shared_ws,
        _kv_dtype=None,
    )
    kv_cache = types.SimpleNamespace(_flashinfer_prefill_runner=None)

    def fake_model(token_ids, positions, kv_cache, slot_mapping, block_table, seq_lens,
                   query_start_loc, num_decodes, num_prefills, max_seq_len,
                   spec_verify_mask, num_verify):
        # Deterministic logits whose argmax is (token_ids + 7) % 32
        n = int(token_ids.shape[0])
        logits = torch.zeros(n, 32, dtype=torch.float32)
        target = (token_ids.long() + 7) % 32
        logits.scatter_(1, target.unsqueeze(1), 10.0)
        return logits

    class _FakePrefillRunner:
        def __init__(self, B, workspace):
            self.B = B
            self._workspace = workspace
            self._plan_valid = False
            self.prepared_qo = []

        def prepare(self, bt, sl, qo, scale=None, seq_lens_cpu=None, qo_indptr_cpu=None):
            self._plan_valid = True
            self.prepared_qo.append(qo_indptr_cpu.tolist())

    captured_pools = []

    class _FakeGraph:
        def __init__(self):
            self.fn = None
            self.replays = 0

        def replay(self):
            self.replays += 1
            self.fn()

    @contextlib.contextmanager
    def _fake_cuda_graph(graph_obj, pool=None):
        captured_pools.append(pool)
        yield

    class _FakeStream:
        def wait_stream(self, _other):
            pass

    @contextlib.contextmanager
    def _fake_stream_ctx(_s):
        yield

    pool_sentinel = ("shared_pool_sentinel", 42)
    built_runners = []

    with (
        mock.patch.object(torch.cuda, "graph_pool_handle", return_value=pool_sentinel) as pool_fn,
        mock.patch.object(torch.cuda, "CUDAGraph", _FakeGraph),
        mock.patch.object(torch.cuda, "graph", _fake_cuda_graph),
        mock.patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        mock.patch.object(torch.cuda, "stream", _fake_stream_ctx),
        mock.patch.object(torch.cuda, "synchronize"),
        mock.patch("tnd.graph_pool.warmup_stream", return_value=_FakeStream()),
    ):
        # Backwards-compatible 5-arg single-K constructor!
        runner = VerifyCUDAGraphRunner(fake_model, kv_cache, template, 4, "cpu")
        assert runner.K == 4
        assert runner.qlen == 5
        assert runner.supports_bucketed_k is True
        assert pool_fn.call_count == 0  # device="cpu" does not allocate a CUDA pool

        # With device="cuda" (still running CPU tensors via patched _alloc_buffers/pool):
        runner_shared = VerifyCUDAGraphRunner(
            fake_model, kv_cache, template, 4, "cpu", graph_pool=pool_sentinel,
        )
        assert runner_shared.graph_pool is pool_sentinel

        def _fake_build(B):
            r = _FakePrefillRunner(B, template._workspace)
            built_runners.append(r)
            return r

        runner_shared._build_runner = _fake_build

        # Capture replay closure by hooking _forward_argmax when _capture runs.
        orig_forward = runner_shared._forward_argmax

        def _capture_with_replay(B, K=None):
            key = runner_shared.bucket_key(B, K)
            VerifyCUDAGraphRunner._capture(runner_shared, B, K)
            b_val, _ = key
            buf = runner_shared._buffers[key]
            runner_shared._graphs[key].fn = lambda b=b_val, bf=buf: orig_forward(b, bf)

        runner_shared._capture = _capture_with_replay

        with caplog.at_level(logging.WARNING, logger="tnd.verify_cuda_graph"):
            # Adaptive-K governor shifts: (B=1, K=4) -> (B=1, K=2) -> (B=2, K=3) -> (B=1, K=4)
            def _step(B, K, seed_base, explicit_k=True, bt_cols=8):
                n = B * (K + 1)
                toks = np.arange(seed_base, seed_base + n, dtype=np.int32)
                pos = np.arange(n, dtype=np.int32)
                slots = np.arange(n, dtype=np.int32)
                bt = np.zeros((B, bt_cols), dtype=np.int32)
                sl = np.full(B, 16 + K + 1, dtype=np.int32)
                kw = {"num_spec_tokens": K} if explicit_k else {}
                out = runner_shared.run(toks, pos, slots, bt, sl, num_verify=B, **kw)
                np.testing.assert_array_equal(out, (toks + 7) % 32)
                return out

            _step(1, 4, 1, explicit_k=False)          # inferred K=4 (legacy 6-arg call)
            _step(1, 2, 10, explicit_k=False)         # governor shift K=4 -> K=2 (inferred)
            _step(2, 3, 20, explicit_k=True, bt_cols=4)  # explicit K=3 + narrow block table
            _step(1, 4, 30, explicit_k=True)          # cached bucket (1, 4) replay!

        # ZERO warnings on governor K shifts.
        assert [rec for rec in caplog.records if rec.levelno >= logging.WARNING] == []
        # Distinct (B, K) buckets captured cleanly.
        assert runner_shared.captured_buckets == ((1, 2), (1, 4), (2, 3))
        assert runner_shared.has_bucket(1, 4)
        assert runner_shared.has_bucket(1, 2)
        assert runner_shared.has_bucket(2, 3)
        assert not runner_shared.has_bucket(2, 4)
        # Bucket (1, 4) was captured ONCE and replayed TWICE.
        assert runner_shared._graphs[(1, 4)].replays == 2
        assert runner_shared._graphs[(1, 2)].replays == 1
        assert runner_shared._graphs[(2, 3)].replays == 1
        # EVERY bucket captured into the EXACT SAME shared CUDA graph pool and workspace!
        assert captured_pools == [pool_sentinel, pool_sentinel, pool_sentinel]
        assert all(r._workspace is shared_ws for r in built_runners)

        # Malformed shapes fail loudly.
        with pytest.raises(ValueError, match="uniform"):
            runner_shared.run(
                np.zeros(7, dtype=np.int32), np.zeros(7, dtype=np.int32),
                np.zeros(7, dtype=np.int32), np.zeros((2, 8), dtype=np.int32),
                np.full(2, 16, dtype=np.int32), num_verify=2,
            )
        with pytest.raises(ValueError, match="K\\+1 >= 2"):
            runner_shared.run(
                np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int32),
                np.zeros(2, dtype=np.int32), np.zeros((2, 8), dtype=np.int32),
                np.full(2, 16, dtype=np.int32), num_verify=2,
            )
        with pytest.raises(ValueError, match="expects"):
            runner_shared.run(
                np.zeros(6, dtype=np.int32), np.zeros(6, dtype=np.int32),
                np.zeros(6, dtype=np.int32), np.zeros((2, 8), dtype=np.int32),
                np.full(2, 16, dtype=np.int32), num_verify=2, num_spec_tokens=4,
            )

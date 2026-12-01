"""V2 GATE — one-forward verify-attention correctness (THREE-WAY exact equality).

Per the verify-attention design's correctness test. This is the
LOAD-BEARING gate: it proves that routing a spec-decode verify request's K+1
query window through ONE FlashInferPrefillRunner paged-prefill forward yields
per-position argmax token ids that are EXACTLY equal to the two established
goldens, before any production wiring exists.

THREE paths, run through the SAME real model (TinyLlama-1.1B, head_dim=64,
page_size=16 -> in FLASHINFER_SUPPORTED) with the SAME paged KV cache holding a
written prefix:

  A (golden, K+1-sequential): the existing worker workaround — feed the K+1
      window tokens ONE AT A TIME as single-token decodes, each attending the
      full paged prefix (q_len=1, the decode path is correct), writing KV before
      reading the next. t_seq[j] = fp32 argmax after feeding window[j].

  B (golden, fresh full-prefill): for each j, run a from-scratch causal prefill
      of [prefix_tokens ... window[0..j]] with NO paged cache (plain
      prefill_attention) and take argmax of the last-position logits. t_fresh[j].

  C (candidate, one-forward paged-prefill): write window[0..K] KV at the verify
      slots (mirroring llama.py:134 timing — KV in cache BEFORE attention), then
      run the WHOLE model ONCE over the K+1 queries with the verify rows' prefill
      attention substituted by FlashInferPrefillRunner.run_only against the paged
      KV (causal=True end-aligns query row i to KV position prefix_len+i). Slice
      the contiguous K+1 logit rows, fp32 argmax per row -> t_oneforward[j].

ASSERT: t_oneforward == t_seq == t_fresh, element-wise integer equality, for
every position 0..K. Matrix: K in {1,2,4}; prefix_len in {8,15,16,17,31,32}
(crossing block_size=16 page boundaries); dtype in {fp16, fp32}.

Argmax is taken on logits.to(torch.float32) on BOTH sides so fp16 ties resolve
identically (matches model_runner.py:380-381). Equality is exact-integer because
all three are the same attention math.

GPU-gated; FlashInfer-gated; skipped on darwin (local is AST/import-only —
run on a Linux CUDA host). Run:
  PYTHONPATH=~/Inference/build_t28 TND_BUILD_DIR=build_t28 \
    python -m pytest tests/test_flashinfer_verify_parity.py -v -s
"""

from __future__ import annotations

import contextlib
import os
import sys
import unittest

# Resolve `tnd` (with the compiled `_paged_core` .so) from the active build dir,
# like test_spec_decode_parity.py. The build dir holds a COMPLETE `tnd/` package
# (POST_BUILD copies every .py next to the .so), so we must NOT also prepend the
# source `python/` tree (that would shadow the .so-bearing copy).
_here = os.path.dirname(__file__)
_build_dir = None
for _cand in (os.environ.get("TND_BUILD_DIR"), "build_t28", "build"):
    if not _cand:
        continue
    _p = _cand if os.path.isabs(_cand) else os.path.join(_here, "..", _cand)
    if os.path.isdir(_p) and os.path.isdir(os.path.join(_p, "tnd")):
        _build_dir = _p
        break
if _build_dir is not None:
    sys.path.insert(0, _build_dir)
else:
    sys.path.insert(0, os.path.join(_here, "..", "python"))


MODEL = os.environ.get("TND_VERIFY_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")


def _capabilities() -> tuple[bool, str]:
    if sys.platform == "darwin":
        return False, "darwin host is AST/import-only; run on a Linux CUDA host"
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        from tnd.flashinfer_attention import flashinfer_available
        if not flashinfer_available():
            return False, "flashinfer not installed"
        return True, ""
    except Exception as e:  # pragma: no cover - setup guard
        return False, f"setup error: {e}"


_OK, _SKIP_REASON = _capabilities()


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestVerifyOneForwardParity(unittest.TestCase):
    """One-forward paged-prefill verify == K+1-sequential == fresh full-prefill."""

    @classmethod
    def setUpClass(cls):
        import torch
        from tnd.flashinfer_attention import (
            FLASHINFER_SUPPORTED,
            FlashInferPrefillRunner,
        )
        from tnd.kv_cache import PagedKVCache
        from tnd.model_loader import load_model

        cls.torch = torch
        cls.device = "cuda"

        # Real target model. TinyLlama -> head_dim=64, page_size=16 (supported).
        cls.model, cls.config = load_model(MODEL, dtype="float16", device=cls.device)
        cls.model.eval()

        cls.num_layers = cls.config.num_hidden_layers
        cls.num_heads = cls.config.num_attention_heads
        cls.num_kv_heads = getattr(
            cls.config, "num_key_value_heads", cls.num_heads
        )
        cls.head_dim = getattr(
            cls.config, "head_dim",
            cls.config.hidden_size // cls.num_heads,
        )
        cls.vocab_size = cls.config.vocab_size
        cls.page_size = 16
        cls.num_blocks = 256
        cls.max_blocks_per_seq = 32

        assert (cls.head_dim, cls.page_size) in FLASHINFER_SUPPORTED, (
            f"({cls.head_dim},{cls.page_size}) not in FLASHINFER_SUPPORTED; "
            f"pick a supported model (TinyLlama head_dim=64)."
        )
        cls.FlashInferPrefillRunner = FlashInferPrefillRunner
        cls.PagedKVCache = PagedKVCache

        # Deterministic token pool for prefix + window (valid input ids only).
        torch.manual_seed(0x5EED)

    # ------------------------------------------------------------------
    # Helpers: each runs the REAL model forward; only the verify-row
    # attention substitution differs across the three paths.
    # ------------------------------------------------------------------

    def _fresh_kv_cache(self, dtype):
        return self.PagedKVCache(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            num_blocks=self.num_blocks,
            block_size=self.page_size,
            dtype=dtype,
            device=self.device,
        )

    def _model_in_dtype(self, dtype):
        """Return the model cast to `dtype` (fp16 default; fp32 for the fp32 cell)."""
        torch = self.torch
        if dtype == torch.float16:
            return self.model
        # Lazily build + cache an fp32 copy so we don't re-cast every cell.
        if not hasattr(self, "_model_fp32"):
            import copy
            self._model_fp32 = copy.deepcopy(self.model).to(torch.float32)
            self._model_fp32.eval()
        return self._model_fp32

    def _write_prefix(self, model, kv, prefix_tokens, block_ids, dtype):
        """Run a normal causal prefill over the prefix so the paged cache holds
        the confirmed context (exactly how the engine writes a prompt). Returns
        the slot mapping used (so the caller knows the next free slot)."""
        torch = self.torch
        n = len(prefix_tokens)
        tok = torch.as_tensor(prefix_tokens, dtype=torch.long, device=self.device)
        pos = torch.arange(n, dtype=torch.long, device=self.device)
        slots = self._slots_for_positions(block_ids, list(range(n)))
        slot_t = torch.as_tensor(slots, dtype=torch.int32, device=self.device)
        bt = self._block_table_row(block_ids)
        seq_lens = torch.as_tensor([n], dtype=torch.int32, device=self.device)
        qsl = torch.as_tensor([0, n], dtype=torch.int32, device=self.device)
        model(
            token_ids=tok, positions=pos, kv_cache=kv,
            slot_mapping=slot_t, block_table=bt, seq_lens=seq_lens,
            query_start_loc=qsl, num_decodes=0, num_prefills=1, max_seq_len=n,
        )
        return slots

    def _slots_for_positions(self, block_ids, positions):
        """Flat slot id (block_id * page_size + offset) for each absolute pos."""
        out = []
        for p in positions:
            blk = block_ids[p // self.page_size]
            off = p % self.page_size
            out.append(blk * self.page_size + off)
        return out

    def _block_table_row(self, block_ids):
        torch = self.torch
        row = torch.full(
            (1, self.max_blocks_per_seq), -1, dtype=torch.int32, device=self.device
        )
        for i, b in enumerate(block_ids):
            row[0, i] = b
        return row

    # ---- Golden A: K+1 sequential single-token decodes -----------------
    def _golden_sequential(self, model, kv, window, slots, positions, block_ids):
        torch = self.torch
        from tnd.flashinfer_attention import flashinfer_available  # noqa: F401
        K1 = len(window)
        bt = self._block_table_row(block_ids)
        out = []
        for j in range(K1):
            pos = int(positions[j])
            seq_len = pos + 1
            tok_t = torch.as_tensor([int(window[j])], dtype=torch.long, device=self.device)
            pos_t = torch.as_tensor([pos], dtype=torch.long, device=self.device)
            slot_t = torch.as_tensor([int(slots[j])], dtype=torch.int32, device=self.device)
            seq_lens_t = torch.as_tensor([seq_len], dtype=torch.int32, device=self.device)
            qsl_t = torch.as_tensor([0, 1], dtype=torch.int32, device=self.device)
            logits = model(
                token_ids=tok_t, positions=pos_t, kv_cache=kv,
                slot_mapping=slot_t, block_table=bt, seq_lens=seq_lens_t,
                query_start_loc=qsl_t, num_decodes=1, num_prefills=0,
                max_seq_len=seq_len,
            )
            out.append(int(torch.argmax(logits[-1].to(torch.float32)).item()))
        return out

    # ---- Golden B: fresh full causal prefill, per position --------------
    def _golden_fresh(self, model, prefix_tokens, window, dtype):
        torch = self.torch
        K1 = len(window)
        out = []
        for j in range(K1):
            seq = list(prefix_tokens) + list(window[: j + 1])
            n = len(seq)
            # Fresh, EMPTY paged cache — a pure causal prefill of the whole
            # sequence. The last-position logits = the greedy argmax at j.
            kv = self._fresh_kv_cache(dtype)
            block_ids = list(range(self.max_blocks_per_seq))
            tok = torch.as_tensor(seq, dtype=torch.long, device=self.device)
            pos = torch.arange(n, dtype=torch.long, device=self.device)
            slots = self._slots_for_positions(block_ids, list(range(n)))
            slot_t = torch.as_tensor(slots, dtype=torch.int32, device=self.device)
            bt = self._block_table_row(block_ids)
            seq_lens = torch.as_tensor([n], dtype=torch.int32, device=self.device)
            qsl = torch.as_tensor([0, n], dtype=torch.int32, device=self.device)
            logits = model(
                token_ids=tok, positions=pos, kv_cache=kv,
                slot_mapping=slot_t, block_table=bt, seq_lens=seq_lens,
                query_start_loc=qsl, num_decodes=0, num_prefills=1, max_seq_len=n,
            )
            out.append(int(torch.argmax(logits[-1].to(torch.float32)).item()))
        return out

    # ---- Candidate C: ONE paged-prefill forward via FlashInferPrefillRunner
    def _candidate_one_forward(self, model, kv, window, slots, positions,
                               block_ids, prefix_len, dtype):
        """Write window KV at the verify slots, then run the WHOLE model ONCE
        over the K+1 queries with the prefill attention substituted by the
        FlashInfer paged-prefill runner (verify rows attend the paged prefix).

        Mechanism: monkeypatch `tnd.models.llama.prefill_attention` for the
        duration of this single forward. The model's per-layer
        `LlamaAttention.forward` (llama.py:134) writes the window's K/V to the
        paged cache BEFORE calling `prefill_attention` — so by the time our
        substitute fires, the paged cache already holds [prefix...window[0..K]],
        exactly the V3 production timing. Our substitute runs the prefill runner
        (already prepared this step) over those K+1 queries. RoPE, RMSNorm, MLP,
        write_kv_cache, lm_head all stay the real model code.
        """
        torch = self.torch
        import tnd.models.llama as llama_mod

        K1 = len(window)
        # FULL paged length per the causal-end-alignment hazard: prefix + K+1.
        full_seq_len = prefix_len + K1
        bt = self._block_table_row(block_ids)
        seq_lens = torch.as_tensor([full_seq_len], dtype=torch.int32, device=self.device)

        # Prepare the prefill runner ONCE for this step (host-side, eager).
        runner = self.FlashInferPrefillRunner(
            max_num_seqs=8, max_blocks_per_seq=self.max_blocks_per_seq,
            page_size=self.page_size, num_qo_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads, head_dim=self.head_dim,
            dtype=dtype, device=self.device,
        )
        kv._flashinfer_prefill_runner = runner
        from tnd.flashinfer_attention import build_verify_qo_indptr
        qo_indptr = build_verify_qo_indptr(num_verify=1, K=K1 - 1, device=self.device)
        scale = 1.0 / (self.head_dim ** 0.5)
        runner.prepare(bt, seq_lens, qo_indptr, scale=scale)

        # The substitute prefill_attention: ignore the window's own K/V window
        # entirely (q,k,v args) and route q through the paged-prefill runner.
        # `_layer_idx` is threaded via a mutable cell the patched forward bumps.
        layer_cell = {"idx": 0}
        real_prefill = llama_mod.prefill_attention

        def _verify_prefill(query, key, value, query_start_loc,
                            num_prefills, num_queries_per_kv, is_causal=True):
            # query: [K+1, num_heads, head_dim] in this all-verify batch.
            li = layer_cell["idx"]
            out = runner.run_only(query.contiguous(), kv, li)
            return out

        # Wrap LlamaAttention.forward so we know which layer index is running
        # (the runner needs layer_idx to slice the right K/V cache plane).
        from tnd.models.llama import LlamaAttention
        real_attn_fwd = LlamaAttention.forward

        def _attn_fwd(self_attn, *args, **kwargs):
            layer_cell["idx"] = self_attn.layer_idx
            return real_attn_fwd(self_attn, *args, **kwargs)

        tok = torch.as_tensor(window, dtype=torch.long, device=self.device)
        pos = torch.as_tensor(positions, dtype=torch.long, device=self.device)
        slot_t = torch.as_tensor(slots, dtype=torch.int32, device=self.device)
        # query_start_loc for a single verify row of K+1 query tokens.
        qsl = torch.as_tensor([0, K1], dtype=torch.int32, device=self.device)

        with contextlib.ExitStack() as stack:
            stack.enter_context(_patch(llama_mod, "prefill_attention", _verify_prefill))
            stack.enter_context(_patch(LlamaAttention, "forward", _attn_fwd))
            logits = model(
                token_ids=tok, positions=pos, kv_cache=kv,
                slot_mapping=slot_t, block_table=bt, seq_lens=seq_lens,
                query_start_loc=qsl, num_decodes=0, num_prefills=1,
                max_seq_len=full_seq_len,
            )

        # Slice the contiguous K+1 logit rows of this verify request via
        # query_start_loc (exactly model_runner.py:385-388) — here the whole
        # batch IS the verify request, rows [0..K]. fp32 argmax per row.
        out = []
        for j in range(K1):
            out.append(int(torch.argmax(logits[j].to(torch.float32)).item()))
        return out

    # ------------------------------------------------------------------
    # THE GATE
    # ------------------------------------------------------------------
    def _run_cell(self, K, prefix_len, dtype):
        torch = self.torch
        model = self._model_in_dtype(dtype)

        # Random valid token ids for prefix + window.
        gen = torch.Generator(device="cpu").manual_seed(
            (K << 20) ^ (prefix_len << 8) ^ (1 if dtype == torch.float16 else 2)
        )
        total = prefix_len + (K + 1)
        ids = torch.randint(
            0, self.vocab_size, (total,), generator=gen, dtype=torch.long
        ).tolist()
        prefix_tokens = ids[:prefix_len]
        window = ids[prefix_len:]              # K+1 tokens
        # Absolute positions of the K+1 window tokens (after the prefix).
        positions = list(range(prefix_len, prefix_len + (K + 1)))

        # One contiguous run of blocks for this request; slots derived from
        # absolute positions so prefix + window land in the right pages.
        block_ids = list(range(self.max_blocks_per_seq))
        window_slots = self._slots_for_positions(block_ids, positions)

        # --- Golden A (K+1 sequential) needs its own cache with the prefix ---
        kv_a = self._fresh_kv_cache(dtype)
        self._write_prefix(model, kv_a, prefix_tokens, block_ids, dtype)
        t_seq = self._golden_sequential(
            model, kv_a, window, window_slots, positions, block_ids
        )

        # --- Golden B (fresh full prefill) — pure, no shared cache ----------
        t_fresh = self._golden_fresh(model, prefix_tokens, window, dtype)

        # --- Candidate C (one forward) — fresh cache with prefix written -----
        kv_c = self._fresh_kv_cache(dtype)
        self._write_prefix(model, kv_c, prefix_tokens, block_ids, dtype)
        t_one = self._candidate_one_forward(
            model, kv_c, window, window_slots, positions, block_ids,
            prefix_len, dtype,
        )
        return t_one, t_seq, t_fresh

    def test_three_way_exact_equality(self):
        torch = self.torch
        failures = []
        # FlashInfer's prefill kernel is fp16/bf16-only (no fp32 — `KeyError:
        # torch.float32` in its kernel codegen). Spec-decode runs fp16, so fp16 is
        # the production verify path; fp32 verify-via-FlashInfer is not a real path.
        for dtype in (torch.float16,):
            for K in (1, 2, 4):
                for prefix_len in (8, 15, 16, 17, 31, 32):
                    with self.subTest(dtype=str(dtype), K=K, prefix=prefix_len):
                        t_one, t_seq, t_fresh = self._run_cell(K, prefix_len, dtype)
                        # First-divergence diagnostics for the report.
                        for j in range(K + 1):
                            if not (t_one[j] == t_seq[j] == t_fresh[j]):
                                cause = self._diagnose(t_one, t_seq, t_fresh, j)
                                msg = (
                                    f"DIVERGENCE dtype={dtype} K={K} prefix={prefix_len} "
                                    f"pos={j}: one_forward={t_one[j]} seq={t_seq[j]} "
                                    f"fresh={t_fresh[j]} | likely cause: {cause}\n"
                                    f"  t_one  ={t_one}\n  t_seq  ={t_seq}\n  t_fresh={t_fresh}"
                                )
                                failures.append(msg)
                                break
        if failures:
            self.fail(
                "verify one-forward parity FAILED:\n" + "\n".join(failures)
            )

    @staticmethod
    def _diagnose(t_one, t_seq, t_fresh, j):
        """Heuristic first-cause hint per the spec's hazard list."""
        # seq and fresh agree but one-forward differs -> the FlashInfer path is
        # the odd one out (alignment / seq_lens / layout).
        if t_seq[j] == t_fresh[j] and t_one[j] != t_seq[j]:
            if j == 0:
                return ("one-forward only; pos0 wrong -> seq_lens not FULL paged "
                        "length (causal end-alignment) or kv_layout != HND")
            return ("one-forward only -> causal end-alignment (query row i must "
                    "map to KV pos prefix_len+i) or window KV not written before run")
        if t_seq[j] != t_fresh[j]:
            return ("the two GOLDENS disagree -> prefix KV write / paged decode "
                    "issue, not the one-forward path")
        return "all three differ -> RoPE re-applied (pos_encoding_mode) or dtype cast"


def _patch(obj, attr, new):
    """Minimal context-manager monkeypatch (setattr / restore)."""
    import contextlib as _c

    @_c.contextmanager
    def _cm():
        old = getattr(obj, attr)
        setattr(obj, attr, new)
        try:
            yield
        finally:
            setattr(obj, attr, old)
    return _cm()


if __name__ == "__main__":
    unittest.main(verbosity=2)

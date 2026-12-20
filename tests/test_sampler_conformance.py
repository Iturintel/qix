"""CPU conformance and dispatch tests for Track C PR 2:
- Seeded Gumbel-argmax endpoint fix
- Sampler / row_filtered_probs / sample_rows_tokens conformance & NaN sanitization
- Stateless Philox-4x32-10 PRNG parity & bounds
- Lossless one-hot rejection sampling (verify_rejection_one_hot, verify_gpu_or_cpu)
- Packed [B, K_max + 3] layout, unpack_spec_verify, effective_argmax_from_verify
- CUDAGraphRunner fused_sample wiring, capture-safe RNG offset advance & fallback
- GenerationModelRunner non-greedy verify routing & VerifyCUDAGraphRunner greedy gate
"""

from __future__ import annotations

import types
from unittest import mock

import numpy as np
import pytest
import torch

from tnd import _cuda_ops as _cops
from tnd.cuda_graph import CUDAGraphRunner, ROW_SAMPLING_COHORT
from tnd.model_runner import (
    GenerationModelRunner,
    _has_non_greedy_verify,
    _spec_verify_packed,
    _spec_verify_packed_outputs,
)
from tnd.sampler import (
    RowSampling,
    Sampler,
    SamplingParams,
    _U32,
    _gumbel_argmax_seeded,
    row_filtered_probs,
    sample_rows_tokens,
)
from tnd.speculative import (
    SPEC_VERIFY_COL_ACCEPTED,
    SPEC_VERIFY_COL_TOKENS_START,
    drafts_from_accept,
    effective_argmax_from_verify,
    philox_uniform_f32,
    spec_verify_packed_cols,
    unpack_spec_verify,
    verify_greedy,
    verify_gpu_or_cpu,
    verify_rejection_one_hot,
)


# ---------------------------------------------------------------------------
# 1. Seeded Gumbel-argmax boundary hash (h = 0 and h = 0xFFFFFFFF)
# ---------------------------------------------------------------------------
def test_gumbel_argmax_seeded_never_picks_filtered_token_at_u32_endpoints():
    """h == _U32 previously produced u == 1.0 -> gumbel == +inf -> -inf + inf = NaN,
    allowing argmax to select a masked-out (-inf) token.
    """
    logprobs = torch.tensor(
        [
            [float("-inf"), -0.7, float("-inf"), -0.7],
            [float("-inf"), float("-inf"), 0.0, float("-inf")],
        ],
        dtype=torch.float32,
    )
    seeds = torch.tensor([11, 22], dtype=torch.int64)
    positions = torch.tensor([0, 1], dtype=torch.int64)

    # Force worst-case hashes: 0xFFFFFFFF on masked-out tokens, 0 on valid tokens.
    extreme_hash = torch.tensor(
        [
            [_U32, 0, _U32, 0],
            [_U32, _U32, 0, _U32],
        ],
        dtype=torch.int64,
    )
    with mock.patch("tnd.sampler._murmur_hash32", return_value=extreme_hash):
        toks = _gumbel_argmax_seeded(logprobs, seeds, positions)

    assert int(toks[0]) in (1, 3)
    assert int(toks[1]) == 2


def test_gumbel_argmax_seeded_deterministic_and_position_dependent():
    logprobs = torch.log_softmax(torch.tensor([[0.1, 0.2, 0.3, 0.4]]), dim=-1)
    s = torch.tensor([12345], dtype=torch.int64)
    p0 = torch.tensor([0], dtype=torch.int64)
    t_a = _gumbel_argmax_seeded(logprobs, s, p0)
    t_b = _gumbel_argmax_seeded(logprobs, s, p0)
    assert int(t_a[0]) == int(t_b[0])

    # Different positions across a sweep must produce multiple distinct tokens.
    draws = {
        int(_gumbel_argmax_seeded(logprobs, s, torch.tensor([pos]))[0])
        for pos in range(64)
    }
    assert len(draws) >= 3


# ---------------------------------------------------------------------------
# 2. Sampler conformance (greedy, filters, NaN/Inf sanitization, mixed rows)
# ---------------------------------------------------------------------------
def test_sampler_greedy_and_nonfinite_sanitization():
    sampler = Sampler()
    finite_logits = torch.tensor(
        [
            [-1.0, 1.0, 5.0, -5.0],
            [12.0, 10.0, 2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    toks, fin = sampler.sample(
        finite_logits, SamplingParams(temperature=0.0, stop_token_ids=[2])
    )
    assert toks.tolist() == [2, 0]
    assert fin.tolist() == [True, False]

    # Non-greedy with NaN/Inf must sanitize inline and produce valid draws (never NaN).
    bad_logits = torch.tensor(
        [
            [float("nan"), 1.0, 5.0, float("-inf")],
            [float("inf"), 10.0, 2.0, float("nan")],
        ],
        dtype=torch.float32,
    )
    toks_ng, _ = sampler.sample(
        bad_logits, SamplingParams(temperature=0.8, top_k=2, top_p=0.95, min_p=0.05)
    )
    assert all(0 <= int(t) < 4 for t in toks_ng.tolist())


def test_row_filtered_probs_and_sample_rows_conformance():
    logits = torch.tensor(
        [
            [1.0, 3.0, 2.0, 0.0, -5.0],
            [0.5, 0.5, 5.0, 0.5, 0.5],
            [2.0, 1.9, 1.8, -10.0, -10.0],
        ],
        dtype=torch.float32,
    )
    probs = row_filtered_probs(
        logits,
        temperature=torch.tensor([0.0, 1.0, 1.0]),
        top_p=torch.tensor([1.0, 1.0, 0.7]),
        top_k=torch.tensor([-1, 1, 3]),
        min_p=torch.tensor([0.0, 0.0, 0.1]),
    )
    # Row 0 (T=0) has finite probs with argmax 1 (sample_rows_tokens selects argmax).
    # Row 1 (top_k=1) puts mass 1.0 on argmax 2.
    assert int(probs[0].argmax()) == 1 and float(probs[0].sum()) == pytest.approx(1.0, abs=1e-5)
    assert int(probs[1].argmax()) == 2 and float(probs[1, 2]) == pytest.approx(1.0)
    # Row 2 drops tokens 3 and 4 via top_k / min_p / top_p.
    assert float(probs[2, 3]) == 0.0 and float(probs[2, 4]) == 0.0
    assert float(probs[2].sum()) == pytest.approx(1.0, abs=1e-5)

    torch.manual_seed(0)
    toks = sample_rows_tokens(
        logits,
        temperature=torch.tensor([0.0, 1.0, 1.0]),
        top_p=torch.tensor([1.0, 1.0, 0.7]),
        top_k=torch.tensor([-1, 1, 3]),
        min_p=torch.tensor([0.0, 0.0, 0.1]),
    )
    assert int(toks[0]) == 1
    assert int(toks[1]) == 2
    assert int(toks[2]) in (0, 1, 2)

    # Sampler.sample_rows parity with per-row seeded drawing.
    sampler = Sampler()
    rows = RowSampling(
        temperature=torch.tensor([0.0, 0.9, 0.7]),
        top_p=torch.tensor([1.0, 0.95, 0.8]),
        top_k=torch.tensor([-1, 3, 2]),
        min_p=torch.tensor([0.0, 0.05, 0.0]),
        all_greedy=False,
    )
    seeds = torch.tensor([7, 7, 9], dtype=torch.int64)
    pos = torch.tensor([0, 3, 5], dtype=torch.int64)
    t1, f1 = sampler.sample_rows(logits, rows, seeds=seeds, positions=pos)
    t2, f2 = sampler.sample_rows(logits, rows, seeds=seeds, positions=pos)
    assert t1.tolist() == t2.tolist()
    assert f1.tolist() == f2.tolist()
    assert int(t1[0]) == 1


# ---------------------------------------------------------------------------
# 3. Philox-4x32-10 CPU mirror bounds, determinism & uniformity
# ---------------------------------------------------------------------------
def test_philox_uniform_f32_bounds_grid_and_uniformity():
    vals = np.array(
        [philox_uniform_f32(0x123456789ABCDEF0, i, j, k)
         for i in range(500) for j in range(4) for k in range(2)],
        dtype=np.float64,
    )
    assert np.all(vals >= 0.0)
    assert np.all(vals < 1.0)
    # Exact 2^-24 dyadic grid.
    scaled = vals * 16777216.0
    assert np.all(scaled == np.floor(scaled))
    # Uniformity sanity: mean ~0.5, var ~1/12.
    assert abs(float(vals.mean()) - 0.5) < 0.02
    assert abs(float(vals.var()) - (1.0 / 12.0)) < 0.01
    # Distinctness across every lane (seed, offset, subseq, ctr).
    base = philox_uniform_f32(1, 2, 3, 4)
    assert base == philox_uniform_f32(1, 2, 3, 4)
    assert base != philox_uniform_f32(2, 2, 3, 4)
    assert base != philox_uniform_f32(1, 3, 3, 4)
    assert base != philox_uniform_f32(1, 2, 4, 4)
    assert base != philox_uniform_f32(1, 2, 3, 5)


# ---------------------------------------------------------------------------
# 4. Lossless one-hot rejection sampling & verify_gpu_or_cpu
# ---------------------------------------------------------------------------
def test_verify_rejection_one_hot_exact_marginal_distribution():
    """One-hot rejection sampling MUST preserve the exact target distribution
    p_target regardless of what draft token d_0 was proposed (lossless theorem).
    """
    logits0 = np.array([1.2, -0.3, 0.8, 0.1, -1.1, 0.4], dtype=np.float64)
    logits1 = np.array([-0.5, 0.9, 0.2, 1.3, 0.0, -0.8], dtype=np.float64)
    temp = 0.85

    def _softmax(x):
        z = (x - x.max()) / temp
        e = np.exp(z)
        return e / e.sum()

    p0_true = _softmax(logits0)
    n_trials = 20000
    draft_tok = 4  # deliberately low-probability draft to stress recovery path
    rng = np.random.default_rng(2026)

    # Batch all trials in one verify_rejection_one_hot call for speed.
    target_list = [np.stack([logits0, logits1], axis=0)] * n_trials
    draft_mat = np.full((n_trials, 1), draft_tok, dtype=np.int32)
    acc, emitted, fin = verify_rejection_one_hot(
        target_list, draft_mat, temperatures=temp, rng=rng,
    )

    counts = np.zeros(logits0.shape[0], dtype=np.float64)
    for i in range(n_trials):
        tok0 = emitted[i][0]
        counts[tok0] += 1.0
        if acc[i] == 1:
            # Rejected draft: recovery token MUST never equal draft_tok.
            assert tok0 != draft_tok
        else:
            assert acc[i] == 2 and tok0 == draft_tok
    assert not np.any(fin)

    p0_emp = counts / float(n_trials)
    l1_err = float(np.abs(p0_emp - p0_true).sum())
    assert l1_err < 0.025, f"marginal L1 error too large: {l1_err:.4f} ({p0_emp} vs {p0_true})"


def test_verify_gpu_or_cpu_variable_k_filters_eos_and_packed_roundtrip():
    """Verify ragged logit_offsets, variable spec_k=[0, 1, 3, 2], mixed greedy
    and filtered non-greedy rows, per-row ignore_eos, packed layout, and
    effective_argmax_from_verify round-trip through verify_greedy.
    """
    vocab = 8
    eos_id = 7
    # Row 0: k=0 (1 logit row), greedy -> token 3
    # Row 1: k=1 (2 logit rows), greedy, draft=[7] matches EOS, ignore_eos=False -> cut at EOS
    # Row 2: k=3 (4 logit rows), T=0.7, top_k=2, ignore_eos=True -> never finished on EOS
    # Row 3: k=2 (3 logit rows), T=0.9, top_p=0.8, min_p=0.1, with NaN logit sanitized
    logits = torch.full((1 + 2 + 4 + 3, vocab), -2.0, dtype=torch.float32)
    # Row 0 (offset 0)
    logits[0, 3] = 5.0
    # Row 1 (offset 1..2): draft[0]=7 matches argmax=7 (EOS), bonus argmax=4
    logits[1, eos_id] = 6.0
    logits[2, 4] = 6.0
    # Row 2 (offset 3..6): argmaxes are [7, 1, 2, 5] with high logits so drafts accept
    logits[3, eos_id] = 20.0
    logits[4, 1] = 20.0
    logits[5, 2] = 20.0
    logits[6, 5] = 20.0
    # Row 3 (offset 7..9): NaN in col 0, mass on cols 2 & 6
    logits[7, 0] = float("nan")
    logits[7, 2] = 4.0
    logits[7, 6] = 3.8
    logits[8, 1] = 5.0
    logits[9, 4] = 5.0

    logit_offsets = np.array([0, 1, 3, 7], dtype=np.int32)
    spec_k = np.array([0, 1, 3, 2], dtype=np.int32)
    k_max = 3
    draft_tokens = np.array(
        [
            [0, 0, 0],
            [eos_id, 0, 0],
            [eos_id, 1, 2],
            [2, 1, 0],
        ],
        dtype=np.int32,
    )
    temperatures = np.array([0.0, 0.0, 0.7, 0.9], dtype=np.float32)
    top_ks = np.array([-1, -1, 2, 3], dtype=np.int32)
    top_ps = np.array([1.0, 1.0, 1.0, 0.85], dtype=np.float32)
    min_ps = np.array([0.0, 0.0, 0.0, 0.1], dtype=np.float32)
    seeds = np.array([1, 2, 3, 4], dtype=np.int64)
    offsets = np.array([10, 20, 30, 40], dtype=np.int64)
    ignore_eos = np.array([0, 0, 1, 0], dtype=np.int32)

    packed = verify_gpu_or_cpu(
        logits, logit_offsets, draft_tokens, spec_k,
        temperatures=temperatures, top_ks=top_ks, top_ps=top_ps, min_ps=min_ps,
        seeds=seeds, offsets=offsets, ignore_eos=ignore_eos, eos_ids=[eos_id],
        return_packed=True,
    )
    assert isinstance(packed, torch.Tensor)
    assert packed.dtype == torch.int32
    assert tuple(packed.shape) == (4, spec_verify_packed_cols(k_max))
    assert packed.shape[1] == k_max + 3

    acc, emitted, fin = unpack_spec_verify(packed)
    assert int(acc[0]) == 1 and emitted[0] == [3] and not bool(fin[0])
    # Row 1: EOS cut at position 0 (accepted draft was EOS -> truncated to [7], finished=True)
    assert int(acc[1]) == 1 and emitted[1] == [eos_id] and bool(fin[1])
    # Tail zeroed past accepted_count in packed row 1.
    assert int(packed[1, SPEC_VERIFY_COL_TOKENS_START + 1]) == 0
    assert int(packed[1, SPEC_VERIFY_COL_TOKENS_START + 2]) == 0
    # Row 2: ignore_eos=True -> emits all 3 drafts + bonus without EOS cut!
    assert int(acc[2]) == 4 and emitted[2] == [eos_id, 1, 2, 5] and not bool(fin[2])
    # Row 3: NaN sanitized -> col 0 never chosen; valid count in [1, 3].
    assert 1 <= int(acc[3]) <= 3
    assert all(tok != 0 for tok in emitted[3])

    # effective_argmax_from_verify round-trip through verify_greedy must
    # reproduce the EXACT emitted sequence and finished bit for every row!
    eff_ppa = effective_argmax_from_verify(emitted, acc, spec_k)
    for i in range(4):
        k_i = int(spec_k[i])
        g_acc, g_em, g_fin = verify_greedy(
            [eff_ppa[i]],
            draft_tokens[i, :k_i].reshape(1, k_i),
            eos_ids=[] if ignore_eos[i] else [eos_id],
        )
        assert int(g_acc[0]) == int(acc[i])
        assert g_em[0] == emitted[i]
        assert bool(g_fin[0]) == bool(fin[i])


def test_verify_gpu_or_cpu_dispatches_to_cuda_op_when_available():
    """When logits reports is_cuda=True and _cops.available('spec_verify') is True,
    verify_gpu_or_cpu must invoke _cops.spec_verify with exact [B, K_max + 3] layout.
    """
    calls = []

    def _fake_spec_verify(
        logits, lo, dt, sk, temps, top_ks, top_ps, min_ps,
        seeds, offsets, ign, eos, packed_out,
    ):
        calls.append((logits, lo, dt, sk, temps, top_ks, top_ps, min_ps,
                      seeds, offsets, ign, eos, packed_out))
        # Write [accepted=2, tok0=5, tok1=6, tok2=0, hit_eos=1] into row 0.
        packed_out[0, SPEC_VERIFY_COL_ACCEPTED] = 2
        packed_out[0, SPEC_VERIFY_COL_TOKENS_START + 0] = 5
        packed_out[0, SPEC_VERIFY_COL_TOKENS_START + 1] = 6
        packed_out[0, -1] = 1

    # Subclass Tensor-like proxy on CPU that reports is_cuda=True and device=cpu
    # so we test the exact CUDA branch without requiring GPU hardware.
    base_logits = torch.zeros((3, 16), dtype=torch.float32)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    fake_logits = base_logits.as_subclass(_FakeCudaTensor)
    with (
        mock.patch.object(_cops, "available", side_effect=lambda op: op == "spec_verify"),
        mock.patch.object(_cops, "spec_verify", side_effect=_fake_spec_verify),
    ):
        acc, emitted, fin = verify_gpu_or_cpu(
            fake_logits,
            logit_offsets=[0],
            draft_tokens=np.array([[5, 9]], dtype=np.int32),
            spec_k=[2],
            temperatures=[0.7],
            top_ks=[4],
            top_ps=[0.9],
            min_ps=[0.05],
            seeds=[42],
            offsets=[7],
            ignore_eos=[0],
            eos_ids=[6],
        )

    assert len(calls) == 1
    args = calls[0]
    assert args[1].dtype == torch.int32     # logit_offsets
    assert args[2].dtype == torch.int32     # draft_tokens
    assert args[3].dtype == torch.int32     # spec_k
    assert args[4].dtype == torch.float32   # temperatures
    assert args[5].dtype == torch.int32     # top_ks
    assert args[6].dtype == torch.float32   # top_ps
    assert args[7].dtype == torch.float32   # min_ps
    assert args[8].dtype == torch.int64     # seeds
    assert args[9].dtype == torch.int64     # offsets
    assert args[10].dtype == torch.int32    # ignore_eos
    assert args[11].dtype == torch.int32    # eos_ids
    assert tuple(args[12].shape) == (1, 5)  # packed_out [B=1, K_max+3=5]
    assert acc.tolist() == [2]
    assert emitted == [[5, 6]]
    assert fin.tolist() == [True]


# ---------------------------------------------------------------------------
# 5. CUDAGraphRunner fused_sample wiring, RNG offset advance & fallback
# ---------------------------------------------------------------------------
def _make_stub_graph_runner(max_batch: int = 4, vocab: int = 16, eos_ids=(2,)):
    runner = object.__new__(CUDAGraphRunner)
    dev = torch.device("cpu")
    runner.device = dev
    runner.max_batch_size = max_batch
    runner._static_next_tokens = torch.zeros(max_batch, dtype=torch.int32, device=dev)
    runner._static_finished_i32 = torch.zeros(max_batch, dtype=torch.int32, device=dev)
    runner._u32_logit_bitmasks = torch.full(
        (max_batch, (vocab + 31) // 32), -1, dtype=torch.int32, device=dev,
    )
    runner._row_temperature = torch.zeros(max_batch, dtype=torch.float32, device=dev)
    runner._row_top_p = torch.ones(max_batch, dtype=torch.float32, device=dev)
    runner._row_top_k = torch.full((max_batch,), -1, dtype=torch.long, device=dev)
    runner._row_top_k_i32 = torch.full((max_batch,), -1, dtype=torch.int32, device=dev)
    runner._row_min_p = torch.zeros(max_batch, dtype=torch.float32, device=dev)
    runner._cohort_temperature = torch.zeros(max_batch, dtype=torch.float32, device=dev)
    runner._cohort_top_p = torch.ones(max_batch, dtype=torch.float32, device=dev)
    runner._cohort_top_k_i32 = torch.full((max_batch,), -1, dtype=torch.int32, device=dev)
    runner._cohort_min_p = torch.zeros(max_batch, dtype=torch.float32, device=dev)
    runner._cohort_filled = None
    runner._sample_seeds = torch.full((max_batch,), 77, dtype=torch.int64, device=dev)
    runner._sample_offsets = torch.arange(max_batch, dtype=torch.int64, device=dev)
    runner._sample_step = 0
    runner._eos_ids_const = torch.tensor(list(eos_ids), dtype=torch.int32, device=dev)
    runner._has_eos = len(eos_ids) > 0
    runner._capture_spec_kwargs = lambda bucket: {}
    logits = torch.zeros((max_batch, vocab), dtype=torch.float32, device=dev)
    logits[:, 2] = 5.0
    logits[1, 5] = 10.0
    runner.model = lambda **kw: logits
    return runner


def test_cuda_graph_runner_fused_sample_dispatch_and_rng_advance():
    runner = _make_stub_graph_runner(max_batch=4, vocab=16, eos_ids=(2,))
    captured_calls = []

    def _fake_fused_sample(
        per_req, bitmasks, temps, top_ks, top_ps, min_ps,
        seeds, offsets, eos_ids, next_tokens, finished,
    ):
        captured_calls.append(
            (temps.clone(), top_ks.clone(), top_ps.clone(), min_ps.clone(),
             seeds.clone(), offsets.clone())
        )
        next_tokens.copy_(torch.tensor([2, 5][: per_req.shape[0]], dtype=torch.int32))
        finished.copy_(torch.tensor([1, 0][: per_req.shape[0]], dtype=torch.int32))

    # Uniform cohort dispatch through fused_sample.
    with (
        mock.patch.object(_cops, "available", side_effect=lambda op: op == "fused_sample"),
        mock.patch.object(_cops, "fused_sample", side_effect=_fake_fused_sample),
    ):
        runner._advance_sample_rng(bucket=2)
        runner._forward_and_sample_with_temp(2, 0.7, 0.9, 8, 0.05)
        runner._advance_sample_rng(bucket=2)
        runner._forward_and_sample_with_temp(2, 0.7, 0.9, 8, 0.05)

    assert len(captured_calls) == 2
    assert captured_calls[0][0].tolist() == pytest.approx([0.7, 0.7])
    assert captured_calls[0][1].tolist() == [8, 8]
    assert captured_calls[0][2].tolist() == pytest.approx([0.9, 0.9])
    assert captured_calls[0][3].tolist() == pytest.approx([0.05, 0.05])
    # Offsets strictly advance per step on active bucket rows only!
    assert captured_calls[0][5].tolist() == [1, 2]
    assert captured_calls[1][5].tolist() == [2, 3]
    assert runner._sample_offsets[2:].tolist() == [2, 3]
    assert runner._static_next_tokens[:2].tolist() == [2, 5]
    assert runner._static_finished_i32[:2].tolist() == [1, 0]

    # ROW_SAMPLING_COHORT dispatch through fused_sample + _populate_row_sampling.
    runner._populate_row_sampling(
        {
            "temperature": np.array([0.0, 0.8], dtype=np.float32),
            "top_p": np.array([1.0, 0.85], dtype=np.float32),
            "top_k": np.array([-1, 4], dtype=np.int32),
            "min_p": np.array([0.0, 0.1], dtype=np.float32),
        },
        num_reqs=2,
        bucket=4,
    )
    assert runner._row_top_k_i32.tolist() == [-1, 4, -1, -1]
    assert runner._row_top_k.tolist() == [-1, 4, -1, -1]

    captured_calls.clear()
    with (
        mock.patch.object(_cops, "available", side_effect=lambda op: op == "fused_sample"),
        mock.patch.object(_cops, "fused_sample", side_effect=_fake_fused_sample),
    ):
        runner._forward_and_sample_with_temp(2, *ROW_SAMPLING_COHORT)
    assert len(captured_calls) == 1
    assert captured_calls[0][0].tolist() == pytest.approx([0.0, 0.8])
    assert captured_calls[0][1].tolist() == [-1, 4]


def test_cuda_graph_runner_fallback_when_fused_sample_unavailable():
    runner = _make_stub_graph_runner(max_batch=2, vocab=16, eos_ids=(2,))
    with mock.patch.object(_cops, "available", return_value=False):
        torch.manual_seed(0)
        runner._forward_and_sample_with_temp(2, 0.5, 0.9, 1, 0.0)
        assert runner._static_next_tokens[:2].tolist() == [2, 5]
        assert runner._static_finished_i32[:2].tolist() == [1, 0]

        runner._populate_row_sampling(
            {
                "temperature": np.array([0.0, 0.0], dtype=np.float32),
                "top_p": np.array([1.0, 1.0], dtype=np.float32),
                "top_k": np.array([-1, -1], dtype=np.int32),
                "min_p": np.array([0.0, 0.0], dtype=np.float32),
            },
            num_reqs=2,
            bucket=2,
        )
        runner._forward_and_sample_with_temp(2, *ROW_SAMPLING_COHORT)
        assert runner._static_next_tokens[:2].tolist() == [2, 5]
        assert runner._static_finished_i32[:2].tolist() == [1, 0]


# ---------------------------------------------------------------------------
# 6. model_runner non-greedy verify routing & VerifyCUDAGraphRunner gate
# ---------------------------------------------------------------------------
def test_has_non_greedy_verify_checks_only_verify_rows():
    mask = np.array([True, False], dtype=bool)
    assert not _has_non_greedy_verify(SamplingParams(temperature=0.0), None, mask, 2)
    assert _has_non_greedy_verify(SamplingParams(temperature=0.7), None, mask, 2)
    assert not _has_non_greedy_verify(SamplingParams(temperature=0.7), None, None, 2)
    # Mixed rows: verify row 0 is greedy (T=0), non-verify row 1 is T=1.0 -> False.
    rows_greedy_v = {"temperature": np.array([0.0, 1.0], dtype=np.float32)}
    assert not _has_non_greedy_verify(SamplingParams(temperature=1.0), rows_greedy_v, mask, 2)
    rows_sampled_v = {"temperature": np.array([0.5, 0.0], dtype=np.float32)}
    assert _has_non_greedy_verify(SamplingParams(temperature=0.0), rows_sampled_v, mask, 2)


def test_model_runner_forward_impl_routes_non_greedy_verify_and_bypasses_verify_graph():
    """Non-greedy verify batches MUST bypass VerifyCUDAGraphRunner, run lossless
    rejection verification via _spec_verify_packed, and populate both packed
    accept outputs and verify_greedy-compatible per_position_argmax.
    """
    vocab = 12
    eos_id = 11
    # Row 0: verify row with k=2 (tokens [10, d0=3, d1=4]), logits length 3
    # Row 1: plain decode row (token [2]), logits length 1
    logits_mat = torch.full((4, vocab), -3.0, dtype=torch.float32)
    logits_mat[0, 3] = 2.0
    logits_mat[0, 5] = 2.5
    logits_mat[1, 4] = 8.0
    logits_mat[2, 6] = 8.0
    logits_mat[3, 7] = 8.0

    vg_called = {"n": 0}

    class _FailIfCalledVerifyGraph:
        K = 2

        def run(self, **kw):
            vg_called["n"] += 1
            raise AssertionError("VerifyCUDAGraphRunner must not run on T > 0")

    def _build_stub():
        stub = types.SimpleNamespace(
            device=torch.device("cpu"),
            model=lambda **kw: logits_mat,
            kv_cache=types.SimpleNamespace(
                dtype=torch.float16,
                block_size=16,
                _flashinfer_runner=None,
                _flashinfer_prefill_runner=types.SimpleNamespace(
                    prepare=lambda *a, **kw: None
                ),
            ),
            sampler=Sampler(),
            eos_token_ids=[eos_id],
            max_batch_size=8,
            _use_cuda_graph=True,
            _graph_runner=None,
            _verify_graph_runner=_FailIfCalledVerifyGraph(),
            _verify_graph_disabled=False,
            _step_plan=None,
            _last_step_logits=None,
            _last_step_tokens=None,
            _prefill_graph_runner=None,
            _prefill_graphs_skipped=True,
            _decode_graphs_skipped=True,
            _is_mla=False,
            _last_ep_plan=None,
            _record_d2h=lambda *a, **kw: None,
            _spec_slots_np=lambda *a, **kw: None,
            _hand_host_inputs=lambda *a, **kw: None,
            _spec_verify_mask=lambda b, n: np.asarray(b["spec_k"][:n]) > 0,
            _take_spec_accept=lambda m: None,
            _attach_per_position_argmax=GenerationModelRunner._attach_per_position_argmax.__get__(
                object(), GenerationModelRunner
            ),
        )
        for name in (
            "_forward_impl", "_h2d_long", "_in_flight_inputs",
            "_spec_slot_kwarg", "_window_plane_kwarg",
        ):
            setattr(stub, name, getattr(GenerationModelRunner, name).__get__(stub))
        return stub

    batch = {
        "num_reqs": 2,
        "num_tokens": 4,
        "num_prefills": 1,
        "num_decodes": 1,
        "max_seq_len": 8,
        "req_ids": np.array([100, 101], dtype=np.uint64),
        "req_indices": np.array([0, 1], dtype=np.int32),
        "token_ids": np.array([10, 3, 4, 2], dtype=np.int32),
        "positions": np.array([5, 6, 7, 3], dtype=np.int32),
        "slot_mapping": np.array([0, 1, 2, 3], dtype=np.int32),
        "block_table": np.zeros((2, 2), dtype=np.int32),
        "seq_lens": np.array([8, 4], dtype=np.int32),
        "query_start_loc": np.array([0, 3, 4], dtype=np.int32),
        "sample_indices": np.array([2, 3], dtype=np.int32),
        "spec_k": np.array([2, 0], dtype=np.int32),
        "seeds": np.array([999, 999], dtype=np.int64),
    }
    sp = SamplingParams(temperature=0.8, top_k=4, top_p=0.95, seed=999)

    stub = _build_stub()
    with torch.inference_mode():
        out1 = stub._forward_impl(batch, sp, None, materialize=True)
        out2 = stub._forward_impl(batch, sp, None, materialize=True)

    assert vg_called["n"] == 0
    assert out1["spec_verify"].tolist() == [True, False]
    assert out1["accepted_counts"].tolist() == out2["accepted_counts"].tolist()
    assert out1["spec_emitted"].tolist() == out2["spec_emitted"].tolist()
    assert out1["spec_verify_packed"].shape == (1, 5)
    assert out1["per_position_argmax"][1] is None
    assert out1["per_position_argmax"][0].shape == (3,)

    # Verify serve.py verify_greedy compatibility on row 0.
    g_acc, g_em, g_fin = verify_greedy(
        [out1["per_position_argmax"][0]],
        np.array([[3, 4]], dtype=np.int32),
        eos_ids=[eos_id],
    )
    cnt0 = int(out1["accepted_counts"][0])
    assert int(g_acc[0]) == cnt0
    assert g_em[0] == out1["spec_emitted"][0, :cnt0].tolist()
    assert bool(g_fin[0]) == bool(out1["spec_hit_eos"][0])

    # Pure-verify non-greedy batch (all rows verify, uniform K=2) MUST also
    # bypass VerifyCUDAGraphRunner!
    pure_batch = {
        "num_reqs": 1,
        "num_tokens": 3,
        "num_prefills": 1,
        "num_decodes": 0,
        "max_seq_len": 8,
        "req_ids": np.array([100], dtype=np.uint64),
        "req_indices": np.array([0], dtype=np.int32),
        "token_ids": np.array([10, 3, 4], dtype=np.int32),
        "positions": np.array([5, 6, 7], dtype=np.int32),
        "slot_mapping": np.array([0, 1, 2], dtype=np.int32),
        "block_table": np.zeros((1, 2), dtype=np.int32),
        "seq_lens": np.array([8], dtype=np.int32),
        "query_start_loc": np.array([0, 3], dtype=np.int32),
        "sample_indices": np.array([2], dtype=np.int32),
        "spec_k": np.array([2], dtype=np.int32),
        "seeds": np.array([999], dtype=np.int64),
    }
    stub_pure = _build_stub()
    stub_pure.model = lambda **kw: logits_mat[:3]
    with torch.inference_mode():
        out_pure = stub_pure._forward_impl(pure_batch, sp, None, materialize=True)
    assert vg_called["n"] == 0
    assert int(out_pure["accepted_counts"][0]) == cnt0


# ---------------------------------------------------------------------------
# 7. Audit regression tests (CRITICAL, HIGH 1, HIGH 2, MEDIUM, LOW 2)
# ---------------------------------------------------------------------------
def test_spec_verify_packed_unseeded_greedy_and_non_greedy():
    """CRITICAL regression: _spec_verify_packed must gate row_seeds_tensor on
    want_seed so unseeded batches (no 'seeds' key and sampling_params.seed=None,
    or all -1 'seeds') never raise ValueError in either greedy (T=0) or
    non-greedy (T>0) packed verify paths.
    """
    vocab = 12
    eos_id = 11
    logits_mat = torch.full((4, vocab), -3.0, dtype=torch.float32)
    logits_mat[0, 3] = 5.0
    logits_mat[1, 4] = 5.0
    logits_mat[2, 6] = 5.0
    logits_mat[3, 7] = 5.0

    def _build_stub():
        stub = types.SimpleNamespace(
            device=torch.device("cpu"),
            model=lambda **kw: logits_mat,
            kv_cache=types.SimpleNamespace(
                dtype=torch.float16,
                block_size=16,
                _flashinfer_runner=None,
                _flashinfer_prefill_runner=types.SimpleNamespace(
                    prepare=lambda *a, **kw: None
                ),
            ),
            sampler=Sampler(),
            eos_token_ids=[eos_id],
            max_batch_size=8,
            _use_cuda_graph=False,
            _graph_runner=None,
            _verify_graph_runner=None,
            _verify_graph_disabled=True,
            _step_plan=None,
            _last_step_logits=None,
            _last_step_tokens=None,
            _prefill_graph_runner=None,
            _prefill_graphs_skipped=True,
            _decode_graphs_skipped=True,
            _is_mla=False,
            _last_ep_plan=None,
            _record_d2h=lambda *a, **kw: None,
            _spec_slots_np=lambda *a, **kw: None,
            _hand_host_inputs=lambda *a, **kw: None,
            _spec_verify_mask=lambda b, n: np.asarray(b["spec_k"][:n]) > 0,
            _take_spec_accept=lambda m: None,
            _attach_per_position_argmax=GenerationModelRunner._attach_per_position_argmax.__get__(
                object(), GenerationModelRunner
            ),
        )
        for name in (
            "_forward_impl", "_h2d_long", "_in_flight_inputs",
            "_spec_slot_kwarg", "_window_plane_kwarg",
        ):
            setattr(stub, name, getattr(GenerationModelRunner, name).__get__(stub))
        return stub

    # Batch with NO 'seeds' key at all, and sampling_params.seed = None.
    unseeded_batch = {
        "num_reqs": 2,
        "num_tokens": 4,
        "num_prefills": 1,
        "num_decodes": 1,
        "max_seq_len": 8,
        "req_ids": np.array([200, 201], dtype=np.uint64),
        "req_indices": np.array([0, 1], dtype=np.int32),
        "token_ids": np.array([10, 3, 4, 2], dtype=np.int32),
        "positions": np.array([5, 6, 7, 3], dtype=np.int32),
        "slot_mapping": np.array([0, 1, 2, 3], dtype=np.int32),
        "block_table": np.zeros((2, 2), dtype=np.int32),
        "seq_lens": np.array([8, 4], dtype=np.int32),
        "query_start_loc": np.array([0, 3, 4], dtype=np.int32),
        "sample_indices": np.array([2, 3], dtype=np.int32),
        "spec_k": np.array([2, 0], dtype=np.int32),
    }

    # 1) Non-greedy (T > 0), unseeded (seed=None, no 'seeds' key) through _forward_impl.
    stub = _build_stub()
    sp_non_greedy = SamplingParams(temperature=0.8, top_k=4, top_p=0.95, seed=None)
    with torch.inference_mode():
        out_ng = stub._forward_impl(unseeded_batch, sp_non_greedy, None, materialize=True)
    assert out_ng["spec_verify"].tolist() == [True, False]
    assert 1 <= int(out_ng["accepted_counts"][0]) <= 3

    # 2) Greedy (T = 0), unseeded (seed=None, no 'seeds' key) directly through _spec_verify_packed
    #    (which runs on CUDA whenever spec_k is present and _cops.available('spec_verify')).
    sp_greedy = SamplingParams(temperature=0.0, seed=None)
    packed_g, spec_k_g = _spec_verify_packed(
        unseeded_batch, 2, logits_mat, np.array([True, False], dtype=bool),
        None, sp_greedy, None, None, [eos_id], want_seed=False,
    )
    acc_g, em_g, fin_g = unpack_spec_verify(packed_g)
    assert acc_g.tolist() == [3]
    assert em_g == [[3, 4, 6]]
    assert fin_g.tolist() == [False]
    assert spec_k_g.tolist() == [2]

    # Also test default want_seed=None fallback inside _spec_verify_packed (greedy unseeded).
    packed_g2, _ = _spec_verify_packed(
        unseeded_batch, 2, logits_mat, np.array([True, False], dtype=bool),
        None, sp_greedy, None, None, [eos_id],
    )
    acc_g2, em_g2, _ = unpack_spec_verify(packed_g2)
    assert acc_g2.tolist() == [3] and em_g2 == [[3, 4, 6]]

    # 3) Explicit all -1 'seeds' array with cohort scalar seed=999 must NOT crash
    #    and must keep want_seed=False (per seed_inputs contract).
    all_unseeded_seeds = dict(unseeded_batch, seeds=np.array([-1, -1], dtype=np.int64))
    sp_opener_seeded = SamplingParams(temperature=0.8, top_k=4, top_p=0.95, seed=999)
    with torch.inference_mode():
        out_all_neg = stub._forward_impl(all_unseeded_seeds, sp_opener_seeded, None, materialize=True)
    assert out_all_neg["spec_verify"].tolist() == [True, False]

    # 4) Mixed batch: row 0 seeded (999), row 1 unseeded (-1) with seed=None.
    mixed_seeds = dict(unseeded_batch, seeds=np.array([999, -1], dtype=np.int64))
    with torch.inference_mode():
        out_m1 = stub._forward_impl(mixed_seeds, sp_non_greedy, None, materialize=True)
        out_m2 = stub._forward_impl(mixed_seeds, sp_non_greedy, None, materialize=True)
    assert out_m1["accepted_counts"][0] == out_m2["accepted_counts"][0]
    assert out_m1["spec_emitted"][0].tolist() == out_m2["spec_emitted"][0].tolist()


def test_radix_histogram_zoom_preserves_floor_on_repro_and_sweep():
    """HIGH 1 regression: mirrors fused_sample.cu & spec_verify.cu 4-level
    256-bin FP32 radix histogram zoom (with cross-level atomicAdd order
    variation). Before raising s_te_bits = max(s_te_bits, s_bin_min[b_win])
    before recursing, trial=340 (V=2048, sigma=2.5, seed=42, top_p=0.99,
    top_k=-1 or 1000) hit b_p == -1 at level 1 with s_te_bits stuck at 0u,
    dropping both top_p and top_k completely (keeping all 2048 tokens).
    """

    def _sim_radix_kernel(logits_f32: np.ndarray, top_k: int, top_p: float,
                          min_p: float, *, raise_floor_before_zoom: bool) -> tuple[int, np.ndarray]:
        v = int(logits_f32.shape[0])
        lmax = np.float32(np.max(logits_f32))
        e = np.exp((logits_f32 - lmax).astype(np.float32)).astype(np.float32)
        bits = e.view(np.uint32)
        te_bits = np.uint32(0) if min_p <= 0.0 else np.float32(min(min_p, 1.0)).view(np.uint32)
        prefix_bits = np.uint32(0)
        prefix_mask = np.uint32(0)
        rem_k = int(top_k)
        rem_mass = np.float32(0.0)
        active_k = (0 < top_k < v)
        active_p = (0.0 < top_p < 1.0)
        done = False
        shifts = (22, 14, 6, 0)
        masks = (0xFF, 0xFF, 0xFF, 0x3F)
        nbins_list = (256, 256, 256, 64)

        for level in range(4):
            if done:
                break
            shift, bmask, nbins = shifts[level], masks[level], nbins_list[level]
            hist_cnt = np.zeros(nbins, dtype=np.uint32)
            hist_mass = np.zeros(nbins, dtype=np.float32)
            bin_min = np.full(nbins, 0xFFFFFFFF, dtype=np.uint32)
            bin_max = np.zeros(nbins, dtype=np.uint32)
            if level == 0:
                nz = bits != 0
                zeros = int(np.sum(~nz))
                if zeros > 0:
                    hist_cnt[0] += zeros
                    bin_min[0] = 0
                bi_sel = bits[nz]
                e_sel = e[nz]
                b_sel = (bi_sel >> 22) & 0xFF
            else:
                sel = (bits & prefix_mask) == prefix_bits
                bi_sel = bits[sel]
                e_sel = e[sel]
                b_sel = (bi_sel >> shift) & bmask
            # Reverse order on odd levels to model GPU atomicAdd reordering across levels.
            if level % 2 == 1:
                bi_sel, e_sel, b_sel = bi_sel[::-1], e_sel[::-1], b_sel[::-1]
            for idx in range(len(b_sel)):
                b = int(b_sel[idx])
                hist_cnt[b] += 1
                hist_mass[b] = np.float32(hist_mass[b] + e_sel[idx])
                bi = int(bi_sel[idx])
                if bi < bin_min[b]:
                    bin_min[b] = bi
                if bi > bin_max[b]:
                    bin_max[b] = bi

            if level == 0 and active_p:
                z_hist = np.float32(0.0)
                for b in range(nbins - 1, -1, -1):
                    z_hist = np.float32(z_hist + hist_mass[b])
                rem_mass = np.float32(np.float32(top_p) * z_hist)

            b_k, acc_before_k, exact_k = -1, 0, False
            if active_k:
                acc = 0
                for b in range(nbins - 1, -1, -1):
                    c = int(hist_cnt[b])
                    if c == 0:
                        continue
                    if acc + c >= rem_k:
                        b_k, acc_before_k = b, acc
                        exact_k = (acc + c == rem_k) or (bin_min[b] == bin_max[b]) or (level == 3)
                        break
                    acc += c
                if b_k < 0:
                    active_k = False

            b_p, acc_before_p, exact_p = -1, np.float32(0.0), False
            if active_p:
                acc_m = np.float32(0.0)
                for b in range(nbins - 1, -1, -1):
                    c = int(hist_cnt[b])
                    if c == 0:
                        continue
                    m = hist_mass[b]
                    if np.float32(acc_m + m) >= rem_mass:
                        b_p, acc_before_p = b, acc_m
                        exact_p = (c == 1) or (bin_min[b] == bin_max[b]) or (level == 3)
                        break
                    acc_m = np.float32(acc_m + m)
                if b_p < 0:
                    active_p = False

            if active_k and active_p:
                if b_k > b_p:
                    active_p = False
                elif b_p > b_k:
                    active_k = False
                else:
                    if exact_k and exact_p:
                        if bin_min[b_k] > te_bits:
                            te_bits = bin_min[b_k]
                        done = True
                    elif exact_k:
                        if bin_min[b_k] > te_bits:
                            te_bits = bin_min[b_k]
                        active_k = False
                    elif exact_p:
                        if bin_min[b_p] > te_bits:
                            te_bits = bin_min[b_p]
                        active_p = False

            if not done:
                if not active_k and not active_p:
                    done = True
                elif active_k and not active_p and exact_k:
                    if bin_min[b_k] > te_bits:
                        te_bits = bin_min[b_k]
                    done = True
                elif active_p and not active_k and exact_p:
                    if bin_min[b_p] > te_bits:
                        te_bits = bin_min[b_p]
                    done = True
                else:
                    b_win = b_k if active_k else b_p
                    if bin_max[b_win] <= te_bits:
                        done = True
                    else:
                        if raise_floor_before_zoom and bin_min[b_win] > te_bits:
                            te_bits = bin_min[b_win]
                        if active_k:
                            rem_k -= acc_before_k
                        if active_p:
                            rem_mass = np.float32(rem_mass - acc_before_p)
                        prefix_bits = np.uint32(int(prefix_bits) | (b_win << shift))
                        prefix_mask = np.uint32(int(prefix_mask) | (bmask << shift))

        return int(te_bits), (bits >= te_bits)

    # Exact repro case: V=2048, sigma=2.5, seed=42, trial=340, top_p=0.99, top_k in (-1, 1000).
    rng = np.random.default_rng(42)
    x_repro = None
    for _ in range(341):
        x_repro = (rng.standard_normal(2048) * 2.5).astype(np.float32)

    ex64 = np.exp((x_repro - np.max(x_repro)).astype(np.float64))
    p64 = ex64 / ex64.sum()
    sp64 = np.sort(p64)[::-1]
    cs64 = np.cumsum(sp64)
    ref_kept_p = int(np.sum((cs64 - sp64) < 0.99))

    for tk in (-1, 1000):
        old_te, old_mask = _sim_radix_kernel(
            x_repro, tk, 0.99, 0.0, raise_floor_before_zoom=False
        )
        # Confirm the exact repro triggers the pre-fix bug (s_te_bits stuck at 0).
        assert old_te == 0 and int(old_mask.sum()) == 2048

        new_te, new_mask = _sim_radix_kernel(
            x_repro, tk, 0.99, 0.0, raise_floor_before_zoom=True
        )
        expected_kept = min(ref_kept_p, tk) if tk > 0 else ref_kept_p
        assert new_te > 0
        assert int(new_mask.sum()) == expected_kept

    # Randomized sweep across top_k, top_p, min_p interactions.
    sweep_rng = np.random.default_rng(20261219)
    for _ in range(40):
        x = (sweep_rng.standard_normal(2048) * float(sweep_rng.choice([0.5, 2.5, 4.0]))).astype(np.float32)
        tk = int(sweep_rng.choice([-1, 10, 200, 1000]))
        tp = float(sweep_rng.choice([0.5, 0.9, 0.99, 1.0]))
        mp = float(sweep_rng.choice([0.0, 0.01, 0.1]))
        _, got_mask = _sim_radix_kernel(x, tk, tp, mp, raise_floor_before_zoom=True)

        e = np.exp((x - np.max(x)).astype(np.float32)).astype(np.float64)
        p = e / e.sum()
        thr = 0.0
        if 0 < tk < 2048:
            thr = max(thr, float(np.partition(e, 2048 - tk)[2048 - tk]))
        if 0.0 < tp < 1.0:
            order = np.argsort(-e, kind="mergesort")
            sp_s = p[order]
            cs_s = np.cumsum(sp_s)
            keep_n = max(1, int(np.sum((cs_s - sp_s) < tp)))
            thr = max(thr, float(e[order[keep_n - 1]]))
        if mp > 0.0:
            thr = max(thr, mp)
        ref_mask = e >= thr
        assert abs(int(got_mask.sum()) - int(ref_mask.sum())) <= 1


def test_exact_prefix_scan_partition_and_rejected_draft_never_emitted():
    """HIGH 2 regression:
    1. Exact sequential warp + warp-base scan yields bit-for-bit
       excl(t+1) == incl(t), zero overlaps, zero gaps, zero zero-lane gaps
       across all 1024 threads and FLT_MIN target clamp.
    2. When a draft d_j is rejected even under degenerate residual mass,
       verify_rejection_one_hot / verify_gpu_or_cpu NEVER emits d_j (for V > 1)
       and effective_argmax_from_verify + verify_greedy never emits -1.
    """
    rng = np.random.default_rng(77)
    for _ in range(32):
        a = np.exp(rng.standard_normal(1024) * 4.0).astype(np.float32)
        a[rng.random(1024) < 0.4] = np.float32(0.0)
        warp_incl = np.zeros((32, 32), dtype=np.float32)
        for w in range(32):
            acc = np.float32(0.0)
            for lane in range(32):
                acc = np.float32(acc + a[w * 32 + lane])
                warp_incl[w, lane] = acc
        s_warp = np.zeros(32, dtype=np.float32)
        acc = np.float32(0.0)
        for w in range(32):
            acc = np.float32(acc + warp_incl[w, 31])
            s_warp[w] = acc
        m_total = s_warp[31]
        excls = np.zeros(1024, dtype=np.float32)
        incls = np.zeros(1024, dtype=np.float32)
        for t in range(1024):
            w, lane = t >> 5, t & 31
            wbase = s_warp[w - 1] if w > 0 else np.float32(0.0)
            wexcl = warp_incl[w, lane - 1] if lane > 0 else np.float32(0.0)
            excls[t] = np.float32(wbase + wexcl)
            incls[t] = np.float32(wbase + warp_incl[w, lane])
            assert incls[t] >= excls[t]
            if a[t] == 0.0:
                assert incls[t] == excls[t]
        assert excls[0] == np.float32(0.0)
        assert incls[1023] == m_total
        assert np.array_equal(
            excls[1:].view(np.uint32), incls[:-1].view(np.uint32)
        )

    # Degenerate residual rejection case: draft d_0=2 holds virtually all mass
    # (other logits = -inf / tiny), force rejection u_acc=1.0 -> MUST emit the
    # highest-logit residual token != 2 (token 5), NEVER d_0=2, and round-trip
    # cleanly through effective_argmax_from_verify + verify_greedy with no -1!
    logits_deg = np.full((3, 8), -1e4, dtype=np.float64)
    logits_deg[0, 2] = 1e4   # draft token d_0
    logits_deg[0, 5] = -5.0  # highest valid residual token != d_0
    logits_deg[1, 3] = 5.0
    logits_deg[2, 4] = 5.0

    acc, emitted, fin = verify_rejection_one_hot(
        [logits_deg],
        [np.array([2, 3], dtype=np.int32)],
        temperatures=0.001,  # tiny temp collapses residual softmax to 0.0
        uniforms_accept=[np.array([1.0, 1.0])],
        uniforms_sample=np.array([0.5]),
    )
    assert acc.tolist() == [1]
    assert emitted[0] == [5]
    assert emitted[0][0] != 2

    # Round-trip through effective_argmax_from_verify + verify_greedy must match
    # identically and never emit -1.
    eff = effective_argmax_from_verify(emitted, acc, np.array([2], dtype=np.int32))
    g_acc, g_em, g_fin = verify_greedy(eff, np.array([[2, 3]], dtype=np.int32))
    assert g_acc.tolist() == [1]
    assert g_em == [[5]]
    assert -1 not in g_em[0]
    assert not bool(g_fin[0])

    # All-equal -inf residual case (all non-draft logits equal): still never emits d_j=0.
    logits_all_neg = np.full((2, 4), float("-inf"), dtype=np.float64)
    logits_all_neg[0, 0] = 100.0
    acc2, em2, _ = verify_rejection_one_hot(
        [logits_all_neg],
        [np.array([0], dtype=np.int32)],
        temperatures=0.01,
        uniforms_accept=[np.array([1.0])],
        uniforms_sample=np.array([0.0]),
    )
    assert acc2.tolist() == [1]
    assert em2[0][0] != 0 and 0 <= em2[0][0] < 4


def test_spec_verify_packed_outputs_pads_to_configured_num_spec_tokens():
    """MEDIUM regression: when configured num_spec_tokens=4 exceeds step-local
    k_max=2, _spec_verify_packed_outputs pads spec_emitted to width 5
    (num_spec_tokens + 1) with -1 so worker.py._verify_inputs ->
    drafts_from_accept(t, acc, 4) + verify_greedy succeeds cleanly for every
    accepted_count in [1, k_i + 1].
    """
    eos_id = 99
    # Two verify rows with step-local k_max=2 (spec_k=[2, 1]) and one plain row.
    verify_mask = np.array([True, False, True], dtype=bool)
    req_ids = np.array([1, 2, 3], dtype=np.uint64)
    req_indices = np.array([0, 1, 2], dtype=np.int32)
    next_tokens = torch.tensor([10, 20, 30], dtype=torch.int32)
    finished = torch.tensor([False, False, False], dtype=torch.bool)
    # packed_out shape [Bv=2, k_max+3=5]: [acc, tok0, tok1, tok2, hit_eos]
    # Row 0 (k=2): accepted 3 tokens [11, 12, 13], no EOS
    # Row 2 (k=1): accepted 2 tokens [31, 99], hit EOS
    packed_out = torch.tensor(
        [
            [3, 11, 12, 13, 0],
            [2, 31, eos_id, 0, 1],
        ],
        dtype=torch.int32,
    )
    spec_k_v = np.array([2, 1], dtype=np.int32)

    out = _spec_verify_packed_outputs(
        (req_ids, req_indices),
        (next_tokens, finished),
        verify_mask,
        packed_out,
        spec_k_v,
        num_spec_tokens=4,
    )
    assert out["spec_emitted"].shape == (3, 5)  # num_spec_tokens + 1
    assert out["spec_emitted"][0].tolist() == [11, 12, 13, -1, -1]
    assert out["spec_emitted"][2].tolist() == [31, eos_id, 0, -1, -1]

    # Exact worker.py._verify_inputs -> drafts_from_accept + verify_greedy flow
    # with self._num_spec_tokens = 4:
    for row_idx, expected_toks, expected_fin in [
        (0, [11, 12, 13], False),
        (2, [31, eos_id], True),
    ]:
        t = np.asarray(out["spec_emitted"][row_idx], dtype=np.int32)
        acc = int(out["accepted_counts"][row_idx])
        d = drafts_from_accept(t, acc, 4)
        assert d.shape == (4,)
        g_acc, g_em, g_fin = verify_greedy([t], d.reshape(1, -1), eos_ids=[eos_id])
        assert int(g_acc[0]) == len(expected_toks)
        assert g_em[0] == expected_toks
        assert bool(g_fin[0]) is expected_fin

    # End-to-end through _forward_impl with stub._num_spec_tokens = 4 and step-local k_max = 2
    # (both materialize=True and materialize=False).
    logits_mat = torch.full((4, 12), -3.0, dtype=torch.float32)
    logits_mat[0, 3] = 5.0
    logits_mat[1, 4] = 5.0
    logits_mat[2, 6] = 5.0
    logits_mat[3, 7] = 5.0
    stub = types.SimpleNamespace(
        device=torch.device("cpu"),
        model=lambda **kw: logits_mat,
        kv_cache=types.SimpleNamespace(
            dtype=torch.float16,
            block_size=16,
            _flashinfer_runner=None,
            _flashinfer_prefill_runner=types.SimpleNamespace(prepare=lambda *a, **kw: None),
        ),
        sampler=Sampler(),
        eos_token_ids=[11],
        max_batch_size=8,
        _num_spec_tokens=4,
        _use_cuda_graph=False,
        _graph_runner=None,
        _verify_graph_runner=None,
        _verify_graph_disabled=True,
        _step_plan=None,
        _last_step_logits=None,
        _last_step_tokens=None,
        _prefill_graph_runner=None,
        _prefill_graphs_skipped=True,
        _decode_graphs_skipped=True,
        _is_mla=False,
        _last_ep_plan=None,
        _record_d2h=lambda *a, **kw: None,
        _spec_slots_np=lambda *a, **kw: None,
        _hand_host_inputs=lambda *a, **kw: None,
        _spec_verify_mask=lambda b, n: np.asarray(b["spec_k"][:n]) > 0,
        _take_spec_accept=lambda m: None,
        _attach_per_position_argmax=GenerationModelRunner._attach_per_position_argmax.__get__(
            object(), GenerationModelRunner
        ),
    )
    for name in (
        "_forward_impl", "_h2d_long", "_in_flight_inputs",
        "_spec_slot_kwarg", "_window_plane_kwarg",
    ):
        setattr(stub, name, getattr(GenerationModelRunner, name).__get__(stub))
    batch_k2 = {
        "num_reqs": 2,
        "num_tokens": 4,
        "num_prefills": 1,
        "num_decodes": 1,
        "max_seq_len": 8,
        "req_ids": np.array([300, 301], dtype=np.uint64),
        "req_indices": np.array([0, 1], dtype=np.int32),
        "token_ids": np.array([10, 3, 4, 2], dtype=np.int32),
        "positions": np.array([5, 6, 7, 3], dtype=np.int32),
        "slot_mapping": np.array([0, 1, 2, 3], dtype=np.int32),
        "block_table": np.zeros((2, 2), dtype=np.int32),
        "seq_lens": np.array([8, 4], dtype=np.int32),
        "query_start_loc": np.array([0, 3, 4], dtype=np.int32),
        "sample_indices": np.array([2, 3], dtype=np.int32),
        "spec_k": np.array([2, 0], dtype=np.int32),
    }
    sp_k2 = SamplingParams(temperature=0.8, top_k=4, top_p=0.95, seed=42)
    with torch.inference_mode():
        out_mat = stub._forward_impl(batch_k2, sp_k2, None, materialize=True)
        out_def = stub._forward_impl(batch_k2, sp_k2, None, materialize=False)
    assert out_mat["spec_emitted"].shape == (2, 5)
    assert out_mat["spec_emitted"][0, 3:].tolist() == [-1, -1]
    t0 = np.asarray(out_mat["spec_emitted"][0], dtype=np.int32)
    acc0 = int(out_mat["accepted_counts"][0])
    d0 = drafts_from_accept(t0, acc0, 4)
    g_acc0, g_em0, _ = verify_greedy([t0], d0.reshape(1, -1), eos_ids=[11])
    assert int(g_acc0[0]) == acc0
    assert g_em0[0] == t0[:acc0].tolist()
    # Deferred materialize=False handoff must also pad emitted_dev to width 5 with -1.
    (_, emitted_dev), _ = out_def["spec_accept"]
    assert tuple(emitted_dev.shape) == (1, 5)
    assert emitted_dev[0, 3:].tolist() == [-1, -1]


def test_negative_temperature_samples_unscaled_matching_sampler():
    """LOW 2 regression: raw_temp < 0 must sample unscaled (T = 1.0) rather
    than collapsing to greedy argmax, aligning spec_verify.cu,
    verify_rejection_one_hot, _has_non_greedy_verify, fused_sample.cu, and
    python/tnd/sampler.py.
    """
    mask = np.array([True, False], dtype=bool)
    assert _has_non_greedy_verify(SamplingParams(temperature=-1.0), None, mask, 2)
    assert _has_non_greedy_verify(
        SamplingParams(temperature=0.0),
        {"temperature": np.array([-0.5, 0.0], dtype=np.float32)},
        mask,
        2,
    )

    # With equal logits [0, 0, 0, 0] and temperature=-1.0:
    # greedy would ALWAYS pick token 0; unscaled T=1.0 samples uniformly over [0..3].
    logits_flat = np.zeros((2, 4), dtype=np.float64)
    draws = set()
    for trial in range(64):
        _, em, _ = verify_gpu_or_cpu(
            torch.tensor(logits_flat, dtype=torch.float32),
            logit_offsets=[0],
            draft_tokens=np.array([[0]], dtype=np.int32),
            spec_k=[1],
            temperatures=[-1.0],
            seeds=[1234],
            offsets=[trial],
        )
        draws.add(em[0][0])
    assert len(draws) >= 3, f"expected unscaled sampling across tokens, got {draws}"

    # Verify exact parity between temperature=-1.0 and temperature=1.0 under fixed Philox seed.
    logits_nontriv = torch.tensor(
        [[1.2, 0.4, -0.5, 0.9], [0.1, 0.8, 0.2, -0.3]], dtype=torch.float32
    )
    out_neg = verify_gpu_or_cpu(
        logits_nontriv, [0], np.array([[1]], dtype=np.int32), [1],
        temperatures=[-2.5], seeds=[42], offsets=[7], return_packed=True,
    )
    out_one = verify_gpu_or_cpu(
        logits_nontriv, [0], np.array([[1]], dtype=np.int32), [1],
        temperatures=[1.0], seeds=[42], offsets=[7], return_packed=True,
    )
    assert torch.equal(out_neg, out_one)

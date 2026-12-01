"""Phase 0 quick-wins validation (A1/A2/A4/A5/A7/B2 Python halves).

Run on sapir-dev (torch + CUDA). GPU-free sections (rotary math, metrics) run
anywhere torch is importable; the sampler sections are gated on CUDA.

    python -m pytest tests/test_phase0_quickwins.py -v
"""

import math

import numpy as np
import pytest
import torch

# ---------------------------------------------------------------------------
# A5 — RoPE scaling factory
# ---------------------------------------------------------------------------
from tnd.rotary_embedding import (
    RotaryEmbedding,
    Llama3RotaryEmbedding,
    get_rope,
)


def _ref_llama3_inv_freq(head_dim, base, factor, low_ff, high_ff, orig_max):
    """Independent numpy port of HF ROPE_INIT_FUNCTIONS['llama3']."""
    inv = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    low_wl = orig_max / low_ff
    high_wl = orig_max / high_ff
    wave_len = 2 * math.pi / inv
    out = np.empty_like(inv)
    for i, wl in enumerate(wave_len):
        if wl < high_wl:
            out[i] = inv[i]
        elif wl > low_wl:
            out[i] = inv[i] / factor
        else:
            smooth = (orig_max / wl - low_ff) / (high_ff - low_ff)
            out[i] = (1 - smooth) * inv[i] / factor + smooth * inv[i]
    return out


def test_rope_no_scaling_bit_identical():
    """A model without rope_scaling must be bit-identical to base RoPE."""
    head_dim = 64
    a = RotaryEmbedding(head_dim, max_position=2048, base=10000.0)
    b = get_rope(head_dim, 2048, 10000.0, None)
    assert torch.equal(a.cos_cached, b.cos_cached)
    assert torch.equal(a.sin_cached, b.sin_cached)


def test_rope_llama3_inv_freq_matches_reference():
    head_dim = 128
    rope_scaling = {
        "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
        "high_freq_factor": 4.0, "original_max_position_embeddings": 8192,
    }
    emb = get_rope(head_dim, 131072, 500000.0, rope_scaling)
    assert isinstance(emb, Llama3RotaryEmbedding)
    got = emb._compute_inv_freq().double().cpu().numpy()
    ref = _ref_llama3_inv_freq(head_dim, 500000.0, 8.0, 1.0, 4.0, 8192)
    assert np.allclose(got, ref, rtol=1e-5, atol=1e-8), np.abs(got - ref).max()


def test_rope_factory_memoization():
    rs = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
          "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}
    e1 = get_rope(128, 4096, 500000.0, dict(rs))
    e2 = get_rope(128, 4096, 500000.0, dict(rs))
    assert e1 is e2  # same object — cache hit


def test_rope_unknown_type_fails_open():
    """Unknown rope_type must fall open to un-scaled RoPE, never crash."""
    emb = get_rope(64, 2048, 10000.0, {"rope_type": "totally_made_up"})
    base = RotaryEmbedding(64, 2048, 10000.0)
    assert torch.equal(emb.cos_cached, base.cos_cached)


def test_rope_legacy_type_key():
    """HF legacy key 'type' must be accepted as well as 'rope_type'."""
    rs = {"type": "linear", "factor": 4.0}
    emb = get_rope(64, 4096, 10000.0, rs)
    # linear divides positions by factor: position p uses angle of p/factor.
    base = RotaryEmbedding(64, 4096, 10000.0)
    # cos at position 4 under linear == cos at position 1 under base (4/4==1).
    assert torch.allclose(emb.cos_cached[4], base.cos_cached[1], atol=1e-5)


# ---------------------------------------------------------------------------
# A7 — metrics collector
# ---------------------------------------------------------------------------
from tnd.observability import MetricsCollector


def test_metrics_collector_noop_or_render():
    mc = MetricsCollector("test-model")
    # Must never raise regardless of prometheus_client availability.
    mc.observe_ttft(0.05)
    mc.observe_step(0.012, n_tokens=8)
    mc.observe_request(queue_s=0.01, total_s=1.2, prompt_tokens=10, output_tokens=8)
    body, ctype = mc.render()
    if mc.enabled:
        text = body.decode() if isinstance(body, (bytes, bytearray)) else body
        assert "vllm:time_to_first_token_seconds" in text
        assert "vllm:generation_tokens" in text
    else:
        assert body == b""


def test_metrics_gauge_refresh_callback():
    mc = MetricsCollector("test-model")
    mc.engine_stats_fn = lambda: (3, 1, 100, 512)  # running, waiting, free, total
    body, _ = mc.render()
    if mc.enabled:
        text = body.decode()
        assert "vllm:num_requests_running" in text
        assert "vllm:kv_cache_usage_perc" in text


# ---------------------------------------------------------------------------
# A1/A2/A4/B2 — sampler features (GPU)
# ---------------------------------------------------------------------------
from tnd.sampler import Sampler, SamplingParams, _gumbel_argmax_seeded

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _peaked_logits(batch, vocab, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    return torch.randn(batch, vocab, generator=g).to(device).float()


@_cuda
def test_min_p_filters_low_prob_tokens():
    logits = _peaked_logits(4, 256, "cuda")
    p = SamplingParams(temperature=1.0, min_p=0.5)
    toks, _ = Sampler.sample(logits.clone(), p)
    # With min_p=0.5 every sampled token's prob must be >= 0.5 * row peak.
    probs = torch.softmax(logits, dim=-1)
    peak = probs.max(dim=-1).values
    chosen = probs[torch.arange(4), toks]
    assert torch.all(chosen >= 0.5 * peak - 1e-4)


@_cuda
def test_seed_reproducible_and_distinct():
    logits = _peaked_logits(8, 512, "cuda")
    seeds = torch.full((8,), 1234, dtype=torch.int64, device="cuda")
    pos = torch.arange(8, dtype=torch.int64, device="cuda")
    p = SamplingParams(temperature=1.0, seed=1234)
    a, _ = Sampler.sample(logits.clone(), p, seeds=seeds, positions=pos)
    b, _ = Sampler.sample(logits.clone(), p, seeds=seeds, positions=pos)
    assert torch.equal(a, b)  # same seed+pos -> identical
    seeds2 = torch.full((8,), 9999, dtype=torch.int64, device="cuda")
    c, _ = Sampler.sample(logits.clone(), p, seeds=seeds2, positions=pos)
    assert not torch.equal(a, c)  # different seed -> (very likely) different


@_cuda
def test_logprobs_shape_and_rank():
    logits = _peaked_logits(4, 1000, "cuda")
    sampled = logits.argmax(dim=-1)          # pretend greedy
    ids, lps, ranks = Sampler.compute_logprobs(logits, sampled, k=5)
    assert ids.shape == (4, 6) and lps.shape == (4, 6) and ranks.shape == (4,)
    # column 0 is the sampled token (sampled-first invariant)
    assert torch.equal(ids[:, 0].long(), sampled)
    # argmax token has rank 1
    assert torch.all(ranks == 1)
    # logprob of sampled == log_softmax value
    ref = logits.log_softmax(dim=-1)[torch.arange(4), sampled]
    assert torch.allclose(lps[:, 0], ref, atol=1e-4)


@_cuda
def test_frequency_penalty_lowers_repeated_token_logit():
    # A token that appeared in history must have a lower logit after penalty.
    from tnd.sampler import _apply_penalties
    logits = torch.zeros(1, 100, device="cuda", dtype=torch.float32)
    hist = [[7, 7, 7]]  # token 7 appeared 3x
    out = _apply_penalties(logits.clone(), hist, 1.0, 0.5, 0.0)  # freq=0.5
    assert out[0, 7].item() == pytest.approx(-1.5, abs=1e-4)  # -freq*count = -1.5
    out2 = _apply_penalties(logits.clone(), hist, 1.0, 0.0, 0.8)  # pres=0.8
    assert out2[0, 7].item() == pytest.approx(-0.8, abs=1e-4)  # -pres once


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))

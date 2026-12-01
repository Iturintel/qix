#!/usr/bin/env python3
"""Per-row sampling: requests with different sampling settings share a step.

The C++ server no longer keeps requests with different settings apart (the
cohort gate was removed on 2026-10-11).
A step whose rows differ carries `sampling_uniform = 0` and every row's own
settings in the batch dict. These tests pin the Python half:

- the per-row sampler gives each row its own distribution, and a row's result
  does not depend on what the other rows asked for;
- a seeded row gives the same token on the per-row path as on the scalar path;
- a mixed step reaches the per-row path, a uniform one never does;
- slicing a mixed step for the dual-stream overlap keeps every per-row key;
- `ignore_eos` is applied per row.

CPU-only: the sampler is pure torch, and the runner helpers are host code.
"""

import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for extra in (os.path.join(REPO, "python"), REPO):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from tnd.sampler import (  # noqa: E402
    RowSampling,
    Sampler,
    SamplingParams,
    row_filtered_probs,
    sample_rows_tokens,
)
from tnd.cuda_graph import ROW_SAMPLING_COHORT  # noqa: E402
from tnd.model_runner import (  # noqa: E402
    GenerationModelRunner,
    mixed_graph_cohort,
    row_sampling_inputs,
)
from tnd.serve import apply_row_ignore_eos, row_ignore_eos_ids  # noqa: E402
from tnd._tp_runner import TpTokenCheck  # noqa: E402

VOCAB = 16


def _rows(temps, top_ps=None, top_ks=None, min_ps=None):
    n = len(temps)
    host = {
        "temperature": np.asarray(temps, dtype=np.float32),
        "top_p": np.asarray(top_ps or [1.0] * n, dtype=np.float32),
        "top_k": np.asarray(top_ks or [-1] * n, dtype=np.int32),
        "min_p": np.asarray(min_ps or [0.0] * n, dtype=np.float32),
    }
    return host, RowSampling.from_host(host, n, torch.device("cpu"))


def _logits(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, VOCAB, generator=g) * 3.0


# --------------------------------------------------------------------------
# The per-row distribution
# --------------------------------------------------------------------------

def test_top_k_one_keeps_only_the_argmax():
    logits = _logits(1)
    _, rows = _rows([1.0], top_ks=[1])
    probs = row_filtered_probs(logits, rows.temperature, rows.top_p, rows.top_k, rows.min_p)
    assert int(probs.argmax()) == int(logits.argmax())
    assert float(probs.max()) == pytest.approx(1.0)
    assert int((probs > 0).sum()) == 1


def test_top_k_keeps_exactly_k_tokens():
    logits = _logits(1, seed=3)
    _, rows = _rows([1.0], top_ks=[5])
    probs = row_filtered_probs(logits, rows.temperature, rows.top_p, rows.top_k, rows.min_p)
    kept = set(torch.nonzero(probs[0] > 0).flatten().tolist())
    assert kept == set(torch.topk(logits[0], 5).indices.tolist())
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)


def test_top_p_keeps_the_smallest_prefix_reaching_p():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05] + [1e-9] * (VOCAB - 4)]))
    _, rows = _rows([1.0], top_ps=[0.7])
    probs = row_filtered_probs(logits, rows.temperature, rows.top_p, rows.top_k, rows.min_p)
    # 0.5 then 0.3 reaches 0.8 >= 0.7; the third token starts past 0.7.
    assert set(torch.nonzero(probs[0] > 0).flatten().tolist()) == {0, 1}


def test_min_p_drops_tokens_below_the_peak_share():
    logits = torch.log(torch.tensor([[0.6, 0.3, 0.1] + [1e-9] * (VOCAB - 3)]))
    _, rows = _rows([1.0], min_ps=[0.4])
    probs = row_filtered_probs(logits, rows.temperature, rows.top_p, rows.top_k, rows.min_p)
    # The bar is 0.6 * 0.4 = 0.24: 0.3 survives, 0.1 does not.
    assert set(torch.nonzero(probs[0] > 0).flatten().tolist()) == {0, 1}


def test_a_row_is_filtered_by_its_own_settings_only():
    logits = _logits(3, seed=7)
    _, mixed = _rows([1.0, 0.5, 1.3], top_ps=[1.0, 0.6, 1.0], top_ks=[-1, -1, 4],
                     min_ps=[0.0, 0.0, 0.1])
    together = row_filtered_probs(logits, mixed.temperature, mixed.top_p, mixed.top_k, mixed.min_p)
    for i in range(3):
        _, alone = _rows([float(mixed.temperature[i])], top_ps=[float(mixed.top_p[i])],
                         top_ks=[int(mixed.top_k[i])], min_ps=[float(mixed.min_p[i])])
        single = row_filtered_probs(logits[i:i + 1], alone.temperature, alone.top_p,
                                    alone.top_k, alone.min_p)
        torch.testing.assert_close(together[i:i + 1], single)


def test_greedy_rows_take_the_argmax_beside_sampled_rows():
    logits = _logits(4, seed=11)
    _, rows = _rows([0.0, 1.0, 0.0, 0.7])
    torch.manual_seed(0)
    tokens = sample_rows_tokens(logits, rows.temperature, rows.top_p, rows.top_k, rows.min_p)
    assert int(tokens[0]) == int(logits[0].argmax())
    assert int(tokens[2]) == int(logits[2].argmax())


def test_a_sampled_row_draws_from_its_filtered_distribution():
    logits = _logits(1, seed=5)
    _, rows = _rows([1.0], top_ks=[3])
    allowed = set(torch.topk(logits[0], 3).indices.tolist())
    probs = row_filtered_probs(logits, rows.temperature, rows.top_p, rows.top_k, rows.min_p)[0]
    torch.manual_seed(1234)
    draws = 8192
    rep = logits.repeat(draws, 1)
    t = rows.temperature.repeat(draws)
    toks = sample_rows_tokens(rep, t, rows.top_p.repeat(draws), rows.top_k.repeat(draws),
                              rows.min_p.repeat(draws))
    counts = torch.bincount(toks, minlength=VOCAB).double()
    assert set(torch.nonzero(counts).flatten().tolist()) <= allowed
    freq = counts / draws
    for tok in allowed:
        assert float(freq[tok]) == pytest.approx(float(probs[tok]), abs=0.03)


def test_negative_temperature_samples_unscaled_like_the_scalar_path():
    logits = _logits(1, seed=2)
    _, neg = _rows([-0.5])
    _, one = _rows([1.0])
    torch.testing.assert_close(
        row_filtered_probs(logits, neg.temperature, neg.top_p, neg.top_k, neg.min_p),
        row_filtered_probs(logits, one.temperature, one.top_p, one.top_k, one.min_p))


# --------------------------------------------------------------------------
# Sampler.sample_rows
# --------------------------------------------------------------------------

def test_all_greedy_rows_are_flagged_from_the_host_arrays():
    _, rows = _rows([0.0, 0.0], top_ps=[0.9, 1.0])
    assert rows.all_greedy
    _, rows = _rows([0.0, 0.3])
    assert not rows.all_greedy


def test_a_seeded_row_gives_the_scalar_paths_token():
    """Same seed, same settings: the per-row path and the scalar path agree."""
    logits = _logits(1, seed=9)
    seeds = torch.tensor([4242], dtype=torch.int64)
    positions = torch.tensor([17], dtype=torch.int64)
    scalar, _ = Sampler.sample(
        logits, SamplingParams(temperature=0.8, top_p=0.9, seed=4242),
        seeds=seeds, positions=positions)
    _, rows = _rows([0.8], top_ps=[0.9])
    per_row, _ = Sampler.sample_rows(logits, rows, seeds=seeds, positions=positions)
    assert int(per_row[0]) == int(scalar[0])


def test_a_seeded_row_does_not_depend_on_its_neighbours():
    logits = _logits(2, seed=10)
    seeds = torch.tensor([77, 77], dtype=torch.int64)
    positions = torch.tensor([3, 3], dtype=torch.int64)
    _, a = _rows([0.8, 0.8])
    _, b = _rows([0.8, 0.2], top_ks=[-1, 2])
    ta, _ = Sampler.sample_rows(logits, a, seeds=seeds, positions=positions)
    tb, _ = Sampler.sample_rows(logits, b, seeds=seeds, positions=positions)
    assert int(ta[0]) == int(tb[0])


def test_penalty_history_is_refused_not_ignored():
    logits = _logits(1)
    _, rows = _rows([0.5])
    with pytest.raises(NotImplementedError):
        Sampler.sample_rows(logits, rows, output_token_ids=[[1, 2]])


# --------------------------------------------------------------------------
# Routing: which steps take the per-row path
# --------------------------------------------------------------------------

def _batch(temps, uniform, n=None):
    n = n if n is not None else len(temps)
    host, _ = _rows(temps)
    b = {"num_reqs": n, "sampling_uniform": int(uniform),
         "req_ids": np.arange(100, 100 + n, dtype=np.uint64)}
    b.update(host)
    return b


def test_a_uniform_step_never_takes_the_per_row_path():
    assert row_sampling_inputs(_batch([0.7, 0.7], uniform=True)) is None


def test_an_in_process_batch_without_row_keys_never_does_either():
    assert row_sampling_inputs({"num_reqs": 2}) is None
    assert row_sampling_inputs(None) is None


def test_a_mixed_step_takes_the_per_row_path():
    rows = row_sampling_inputs(_batch([0.0, 0.7], uniform=False))
    assert rows is not None
    assert list(rows["temperature"]) == pytest.approx([0.0, 0.7])


def test_an_all_greedy_mixed_step_replays_the_argmax_graph():
    rows = row_sampling_inputs(_batch([0.0, 0.0], uniform=False))
    assert mixed_graph_cohort(rows, 2) == (True, None)


def test_a_sampled_mixed_step_replays_the_per_row_graph():
    rows = row_sampling_inputs(_batch([0.0, 0.7], uniform=False))
    assert mixed_graph_cohort(rows, 2) == (False, ROW_SAMPLING_COHORT)


def _mixed_step(nd, npf):
    nr = nd + npf
    b = _batch([0.0] * nd + [0.9] * npf, uniform=False)
    b.update({
        "num_reqs": nr, "num_decodes": nd, "num_prefills": npf,
        "num_tokens": nd + 4 * npf,
        "token_ids": np.zeros(nd + 4 * npf, np.int32),
        "positions": np.zeros(nd + 4 * npf, np.int32),
        "slot_mapping": np.zeros(nd + 4 * npf, np.int32),
        "block_table": np.zeros((nr, 4), np.int32),
        "seq_lens": np.ones(nr, np.int32),
        "query_start_loc": np.concatenate(
            [np.arange(nd + 1), nd + 4 * np.arange(1, npf + 1)]).astype(np.int32),
        "req_indices": np.arange(nr, dtype=np.int32),
        "sample_indices": np.arange(nr, dtype=np.int32),
        "seeds": np.array([5] * nd + [-1] * npf, np.int64),
        "ignore_eos": np.array([1] * nd + [0] * npf, np.uint8),
        "max_seq_len": 4,
    })
    return b


def test_overlap_slices_keep_every_per_row_key():
    """The decode and prefill slices of a mixed step keep seeds and settings.

    Before, both slicers dropped `seeds`, so on a mixed decode+prefill step
    `seed_inputs` fell back to the scalar seed.
    """
    b = _mixed_step(nd=2, npf=1)
    dec = GenerationModelRunner._batch_slice_decode_only(None, b)
    pre = GenerationModelRunner._batch_slice_prefill_only(None, b)
    for key in ("seeds", "temperature", "top_p", "top_k", "min_p", "ignore_eos"):
        assert list(dec[key]) == list(b[key][:2]), key
        assert list(pre[key]) == list(b[key][2:3]), key
    assert dec["sampling_uniform"] == 0 and pre["sampling_uniform"] == 0


# --------------------------------------------------------------------------
# ignore_eos per row, and the TP token check
# --------------------------------------------------------------------------

def test_ignore_eos_clears_only_the_rows_that_asked():
    b = _batch([0.0, 0.0, 0.0], uniform=True)
    b["ignore_eos"] = np.array([0, 1, 0], np.uint8)
    out = {"req_ids": np.array([100, 101, 102], np.uint64),
           "tokens": np.array([2, 2, 2], np.int32),
           "finished": np.array([True, True, False])}
    got = apply_row_ignore_eos(b, out)
    assert list(got["finished"]) == [True, False, False]


def test_ignore_eos_matches_rows_by_request_id_not_position():
    b = _batch([0.0, 0.0], uniform=True)
    b["ignore_eos"] = np.array([1, 0], np.uint8)
    out = {"req_ids": np.array([101, 100], np.uint64),
           "tokens": np.array([2, 2], np.int32),
           "finished": np.array([True, True])}
    assert list(apply_row_ignore_eos(b, out)["finished"]) == [True, False]


def test_no_ignore_eos_key_leaves_the_output_alone():
    out = {"req_ids": np.array([1], np.uint64), "finished": np.array([True])}
    assert apply_row_ignore_eos({"num_reqs": 1, "req_ids": np.array([1])}, out) is out
    assert row_ignore_eos_ids({"num_reqs": 1}) == set()


def test_tp_token_check_compares_only_greedy_rows_of_a_mixed_step():
    check = TpTokenCheck()
    b = _batch([0.0, 0.8], uniform=False)
    b.update({"num_decodes": 0, "query_start_loc": np.array([0, 1, 2], np.int32),
              "token_ids": np.array([0, 0], np.int32),
              "seeds": np.array([-1, -1], np.int64)})
    # sp_dict holds row 0's settings (greedy); row 1 samples and is not comparable.
    check.observe(b, {"temperature": 0.0},
                  {"req_ids": np.array([100, 101], np.uint64),
                   "tokens": np.array([7, 9], np.int32)})
    assert set(check._pending) == {100}


# --------------------------------------------------------------------------
# The per-row sampling graph
# --------------------------------------------------------------------------

def test_a_cohort_change_never_drops_the_per_row_graphs():
    """Uniform and mixed steps alternate on a live server.

    The per-row graphs bake nothing in, so dropping them on every scalar-cohort
    change would recapture on every switch.
    """
    from tnd.cuda_graph import CUDAGraphRunner

    r = object.__new__(CUDAGraphRunner)
    r._sampling_graphs, r._sampling_graphs_fi, r._sampling_graphs_mla = {1: "s"}, {1: "sf"}, {}
    r._row_sampling_graphs, r._row_sampling_graphs_fi = {1: "r"}, {1: "rf"}
    r._sampling_cohort = (0.7, 1.0, -1, 0.0)
    assert r._sampling_store(False, True) is r._row_sampling_graphs
    assert r._sampling_store(True, True) is r._row_sampling_graphs_fi
    assert r._sampling_store(False, False) is r._sampling_graphs
    r._drop_sampling_graphs()
    assert r._sampling_graphs == {} and r._sampling_graphs_fi == {}
    assert r._row_sampling_graphs == {1: "r"} and r._row_sampling_graphs_fi == {1: "rf"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_one_captured_graph_follows_new_row_settings_without_recapture():
    """One captured per-row chain follows new settings written to its buffers.

    Replays 1 and 2 swap which row is greedy and which is top_k=1, by writing
    the buffers only: every row must still be the argmax. Replay 3 gives row 1
    top_k=2; it must leave the argmax at least once in 64 draws, which a
    chain with settings baked in at capture could never do.
    """
    device = "cuda"
    bs, vocab = 2, 64
    torch.cuda.manual_seed(0)
    logits = torch.randn(bs, vocab, device=device) * 0.1
    temp = torch.zeros(bs, device=device)
    top_p = torch.ones(bs, device=device)
    top_k = torch.full((bs,), -1, dtype=torch.long, device=device)
    min_p = torch.zeros(bs, device=device)
    out = torch.empty(bs, dtype=torch.int64, device=device)

    def body():
        out.copy_(sample_rows_tokens(logits, temp, top_p, top_k, min_p))

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()

    argmax = logits.argmax(dim=-1)
    temp.copy_(torch.tensor([0.0, 1.0], device=device))
    top_k.copy_(torch.tensor([-1, 1], device=device))
    g.replay()
    assert torch.equal(out, argmax)

    temp.copy_(torch.tensor([1.0, 0.0], device=device))
    top_k.copy_(torch.tensor([1, -1], device=device))
    g.replay()
    assert torch.equal(out, argmax)

    temp.fill_(1.0)
    top_k.copy_(torch.tensor([1, 2], device=device))
    left_argmax = False
    for _ in range(64):
        g.replay()
        assert int(out[0]) == int(argmax[0])
        left_argmax |= int(out[1]) != int(argmax[1])
    assert left_argmax, "row 1's new top_k=2 never reached the captured graph"

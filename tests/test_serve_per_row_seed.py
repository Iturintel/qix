#!/usr/bin/env python3
"""The engine must apply each row's own seed, not the cohort opener's.

Two halves, because the defect had two halves. `row_seeds_tensor` is where the
per-row array either wins or is thrown away. The sampler tests below establish
*why* throwing it away mattered: the RNG is a pure function of
(seed, position, vocab-column) with no row identifier in it, so two rows handed
the same seed at the same position draw byte-identical noise.

CPU-only and torch-only: `_murmur_hash32` and `_gumbel_argmax_seeded` are pure
torch, so none of this needs a GPU or a server.
"""

import os
import pathlib
import sys

import numpy as np
import pytest

# The file name puts this in serving's ownership glob, which is also the glob the
# torch-free serving surface is run under. Skip rather than break collection
# there: the seams under test are pure torch and cannot be exercised without it.
torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for extra in (os.path.join(REPO, "python"), REPO):
    if extra not in sys.path:
        sys.path.insert(0, extra)

from tnd.model_runner import row_seeds_tensor                    # noqa: E402
from tnd.sampler import _gumbel_argmax_seeded, _murmur_hash32    # noqa: E402


def _strip_comments(text: str) -> str:
    """Drop `#` comments and docstring prose so a source check reads CODE only.

    Every occurrence this file counts is a real read of the cohort seed. The
    module explains the defect in prose that names the same attribute, and
    counting those would make the assertion depend on how the comments are
    worded.
    """
    out = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        out.append(line.split("  #")[0])
    body = "\n".join(out)
    # Docstrings: keep it simple and drop everything between triple quotes.
    import re as _re

    return _re.sub(r'(?s)""".*?"""', "", body)


class _Params:
    def __init__(self, seed=None):
        self.seed = seed


# ---------------------------------------------------------------------------
# Where the array wins
# ---------------------------------------------------------------------------
def test_the_per_row_array_wins_over_the_cohort_scalar():
    # RED IF: the scalar is broadcast whenever it is present. This is the defect
    # itself -- the cohort's seed is the FIRST admitted request's.
    got, mask = row_seeds_tensor(np.array([11, 22, 33], dtype=np.int64),
                                 _Params(seed=11), 3, "cpu")
    assert got.tolist() == [11, 22, 33]
    assert got.dtype == torch.int64
    assert mask is None, "a fully seeded batch must keep the Gumbel-only fast path"


def test_a_row_that_asked_for_no_seed_is_not_given_one():
    # RED IF: the -1 sentinel is replaced by the cohort's seed, or left in place
    # as a literal seed. Either way that row becomes deterministic on a stream it
    # never chose, and -- because _murmur_hash32 carries no row identifier --
    # every unseeded row handed the same stand-in draws IDENTICAL noise. The row
    # is reported in the mask instead and drawn unseeded.
    got, mask = row_seeds_tensor(np.array([11, -1, 33], dtype=np.int64),
                                 _Params(seed=77), 3, "cpu")
    assert mask is not None, "a mixed batch must report which rows are seeded"
    assert mask.tolist() == [True, False, True]
    assert got[0].item() == 11 and got[2].item() == 33
    assert 77 not in got.tolist(), "the cohort seed must not stand in for a row"


def test_an_unseeded_opener_does_not_seed_its_unseeded_rows():
    # THE ARRIVAL ORDER THAT REGRESSED. Cohort opened by an unseeded request, so
    # there is no scalar at all; a later seeded row creates the array. The
    # unseeded rows must stay unseeded rather than inheriting the -1 sentinel.
    got, mask = row_seeds_tensor(np.array([-1, 42, -1], dtype=np.int64),
                                 _Params(seed=None), 3, "cpu")
    assert mask.tolist() == [False, True, False]
    assert got[1].item() == 42


def test_a_batch_where_nothing_is_seeded_asks_for_no_seeding_at_all():
    # Reachable: the array is sized to the batch, and the seeded row can sit
    # outside the slice actually being sampled. Seeding this slice would seed
    # rows that asked for nothing, so the whole step goes unseeded.
    got, mask = row_seeds_tensor(np.array([-1, -1], dtype=np.int64),
                                 _Params(seed=None), 2, "cpu")
    assert got is None and mask is None


def test_with_no_array_the_scalar_is_broadcast():
    # The in-process engine has one seed per cohort by construction.
    got, mask = row_seeds_tensor(None, _Params(seed=5), 4, "cpu")
    assert got.tolist() == [5, 5, 5, 5]
    assert mask is None


def test_the_array_is_truncated_to_the_rows_being_sampled():
    # The bridge sizes the array to the batch; padding rows may not be sampled.
    got, mask = row_seeds_tensor(np.array([1, 2, 3, 4], dtype=np.int64),
                                 _Params(seed=0), 2, "cpu")
    assert got.tolist() == [1, 2]
    assert mask is None


def test_a_short_array_is_refused_rather_than_silently_padded():
    # RED IF: a short array is accepted. The tail would be seeded by whatever
    # torch decided, with no signal at all.
    with pytest.raises(ValueError, match="short array"):
        row_seeds_tensor(np.array([1, 2], dtype=np.int64), _Params(seed=0), 3, "cpu")


def test_neither_source_is_a_programming_error_not_a_silent_zero():
    with pytest.raises(ValueError, match="want_seed"):
        row_seeds_tensor(None, _Params(seed=None), 2, "cpu")


def test_an_array_with_no_cohort_scalar_is_used_as_given():
    # A cohort opened unseeded can still carry seeded rows.
    got, mask = row_seeds_tensor(np.array([7, 8], dtype=np.int64),
                                 _Params(seed=None), 2, "cpu")
    assert got.tolist() == [7, 8]
    assert mask is None


def test_a_python_list_from_the_bridge_is_accepted():
    # The bridge hands up a numpy view, but nothing in the contract forbids a
    # list, and np.asarray is what makes both work.
    got, _mask = row_seeds_tensor([3, 4], _Params(seed=0), 2, "cpu")
    assert got.tolist() == [3, 4]


# ---------------------------------------------------------------------------
# Why it mattered: the RNG carries no row identifier
# ---------------------------------------------------------------------------
def test_the_hash_has_no_row_identifier_so_equal_seeds_collide():
    # This is the mechanism, pinned. Two rows with the same seed at the same
    # position hash IDENTICALLY -- there is no row or request term in the mix.
    cols = torch.arange(64, dtype=torch.int64)
    pos = torch.tensor([9, 9], dtype=torch.int64)
    same = _murmur_hash32(torch.tensor([1234, 1234], dtype=torch.int64), pos, cols)
    assert torch.equal(same[0], same[1])


def test_distinct_seeds_at_the_same_position_do_not_collide():
    cols = torch.arange(64, dtype=torch.int64)
    pos = torch.tensor([9, 9], dtype=torch.int64)
    diff = _murmur_hash32(torch.tensor([1234, 5678], dtype=torch.int64), pos, cols)
    assert not torch.equal(diff[0], diff[1])


def test_broadcasting_one_seed_makes_two_rows_sample_identically():
    # The consequence, end to end through the real Gumbel path. Same logits,
    # same position, one broadcast seed => the two rows cannot differ. That is
    # what a caller supplying distinct seeds was silently getting.
    g = torch.Generator().manual_seed(0)
    row = torch.randn(1, 512, generator=g)
    logprobs = torch.log_softmax(row.repeat(2, 1), dim=-1)
    pos = torch.tensor([9, 9], dtype=torch.int64)

    broadcast = _gumbel_argmax_seeded(
        logprobs, torch.tensor([1234, 1234], dtype=torch.int64), pos)
    assert broadcast[0].item() == broadcast[1].item()

    per_row = _gumbel_argmax_seeded(
        logprobs, torch.tensor([1234, 5678], dtype=torch.int64), pos)
    # Not a guarantee for any single pair of seeds, so the claim is made over a
    # spread rather than asserted on one draw below.
    assert per_row[0].item() == broadcast[0].item()   # row 0 keeps its own seed


def test_distinct_seeds_spread_the_sampled_token_across_rows():
    # The positive form of the claim, over enough rows that "very likely
    # different" becomes a real assertion rather than a coin flip.
    g = torch.Generator().manual_seed(1)
    row = torch.randn(1, 4096, generator=g)
    n = 32
    logprobs = torch.log_softmax(row.repeat(n, 1), dim=-1)
    pos = torch.full((n,), 9, dtype=torch.int64)

    one = _gumbel_argmax_seeded(logprobs, torch.full((n,), 1234, dtype=torch.int64), pos)
    assert len(set(one.tolist())) == 1, "one broadcast seed must collapse every row"

    many = _gumbel_argmax_seeded(
        logprobs, torch.arange(1000, 1000 + n, dtype=torch.int64), pos)
    assert len(set(many.tolist())) > n // 2, (
        "distinct seeds must spread the draw; got "
        f"{len(set(many.tolist()))} distinct of {n}"
    )


# ---------------------------------------------------------------------------
# The wiring: which source the step reads, and whether the graph path is barred
# ---------------------------------------------------------------------------
from tnd.model_runner import seed_inputs                        # noqa: E402


def test_the_batch_seeds_key_is_consulted():
    # RED IF: the batch dict is ignored and only the cohort scalar is read. That
    # is the defect at its entry point -- the array never even gets looked at.
    arr = np.array([1, 2], dtype=np.int64)
    row_seeds, want = seed_inputs({"seeds": arr}, _Params(seed=None))
    assert row_seeds is arr and want is True


def test_an_array_with_no_cohort_scalar_still_bars_the_graph_path():
    # RED IF: want_seed reads only the scalar. A batch carrying seeded rows would
    # then replay a captured graph, which samples with unseeded multinomial, and
    # every requested seed would be silently discarded.
    _row_seeds, want = seed_inputs({"seeds": np.array([5], dtype=np.int64)},
                                   _Params(seed=None))
    assert want is True


def test_a_scalar_with_no_array_still_wants_the_seeded_path():
    # The in-process engine: one seed per cohort, no batch-level key.
    row_seeds, want = seed_inputs({}, _Params(seed=9))
    assert row_seeds is None and want is True


def test_an_all_unseeded_server_array_does_not_want_the_seeded_path():
    """THE LIVE DEFECT, at its entry point.

    The serve loop publishes a row array on every non-empty step, so an
    all-unseeded step of a cohort a SEEDED request opened arrives here as
    ``[-1, -1]`` with ``sampling_params.seed`` still holding the opener's 4242.
    Reading the scalar there sampled those rows with a seed nobody asked for.

    RED IF: want_seed reads the scalar when an array is present.
    """
    row_seeds, want = seed_inputs({"seeds": np.array([-1, -1], dtype=np.int64)},
                                  _Params(seed=4242))
    assert want is False
    assert row_seeds is not None, "the array must still reach row_seeds_tensor"


def test_an_all_unseeded_array_keeps_cuda_graphs_reachable():
    # The cost side of the same rule. want_seed gates graph replay, so setting it
    # for a batch that needs no seed throws capture away for the rest of the
    # cohort's life.
    _row_seeds, want = seed_inputs({"seeds": np.array([-1], dtype=np.int64)},
                                   _Params(seed=99))
    assert want is False


def test_one_seeded_row_among_unseeded_still_wants_the_seeded_path():
    # The other direction: a single seeded row must bar the graph path, or its
    # seed is silently discarded by a replay that samples unseeded.
    _row_seeds, want = seed_inputs({"seeds": np.array([-1, 777], dtype=np.int64)},
                                   _Params(seed=None))
    assert want is True


def test_the_scalar_is_only_reached_when_there_is_no_array():
    # The in-process engine has no batch-level key, and there one seed per cohort
    # is true by construction. That is the ONLY caller the scalar serves.
    assert seed_inputs({}, _Params(seed=4242))[1] is True
    assert seed_inputs({}, _Params(seed=None))[1] is False


def test_an_unseeded_batch_leaves_the_graph_path_reachable():
    row_seeds, want = seed_inputs({}, _Params(seed=None))
    assert row_seeds is None and want is False


def test_a_missing_batch_is_not_a_crash():
    assert seed_inputs(None, _Params(seed=None)) == (None, False)


def test_the_wiring_and_the_tensor_compose():
    # End to end through both seams, which is what forward() does.
    batch = {"seeds": np.array([11, -1, 33], dtype=np.int64)}
    row_seeds, want = seed_inputs(batch, _Params(seed=77))
    assert want
    seeds, mask = row_seeds_tensor(row_seeds, _Params(seed=77), 3, "cpu")
    assert seeds[0].item() == 11 and seeds[2].item() == 33
    assert mask.tolist() == [True, False, True]


def test_forward_reads_its_seeds_through_the_wiring_seam():
    """A source assertion, and it is worth saying what it does not prove.

    ``forward()`` needs a GPU and a loaded model, so nothing here executes it.
    What this catches is the one mutation the two seams cannot: re-inlining the
    old ``row_seeds = None`` / scalar-only ``want_seed`` pair at the call site,
    which would leave both seams correct, both their test groups green, and the
    defect fully restored. It asserts wiring, not behaviour; the behavioural
    check is a seeded concurrent request against a CUDA build.
    """
    import inspect

    from tnd import model_runner

    src = inspect.getsource(model_runner)
    # NOT a bare substring search: `def seed_inputs(batch, sampling_params):`
    # contains the call text, so searching for it matched the DEFINITION and the
    # assertion could not fail. Match the assignment form, which only a call
    # site can produce.
    assert "def seed_inputs(" in src, "the seam itself must exist"
    assert ", want_seed = seed_inputs(" in src, (
        "forward() must take its seeds through seed_inputs; inlining the read "
        "is how the per-cohort broadcast comes back"
    )
    # THE INVARIANT, stated as code rather than as a name: nothing outside the
    # two seams may read the cohort's seed. Reading it elsewhere is how the
    # broadcast comes back, whatever the seams then do.
    #
    # Two earlier forms of this assertion were vacuous. One searched for a
    # substring that the seam's own `def` line contains, so it matched the
    # definition. The other split the module at the helper and searched the half
    # that cannot contain `forward()`. Both stayed green under the mutation they
    # existed to catch, which is why the check is now a count over an explicit
    # allow-list.
    import re

    reads = re.compile(r'sampling_params(?:\.seed\b|,\s*"seed")')
    seam_src = "\n".join(
        inspect.getsource(fn)
        for fn in (model_runner.seed_inputs, model_runner.row_seeds_tensor)
    )
    total = len(reads.findall(_strip_comments(src)))
    in_seams = len(reads.findall(_strip_comments(seam_src)))
    assert total == in_seams, (
        f"{total - in_seams} read(s) of the cohort seed live outside "
        "seed_inputs/row_seeds_tensor; the per-row array must be the only "
        "source forward() consults"
    )
    assert in_seams >= 2, "both seams must still read the scalar for the fallback"


# ---------------------------------------------------------------------------
# Mixed batches: the seeded rows keep their stream, the unseeded rows keep theirs
# ---------------------------------------------------------------------------
from tnd.sampler import Sampler, SamplingParams                  # noqa: E402


def _coinflip_logits(n_rows: int):
    """n rows of a fair two-way choice. Every row has the same distribution, so
    any correlation between rows comes from the sampler and not from the data."""
    return torch.zeros(n_rows, 2)


def _sample(logits, seeds, positions, mask, temperature=1.0):
    params = SamplingParams(temperature=temperature, top_p=1.0, top_k=-1, min_p=0.0)
    tokens, _finished = Sampler.sample(
        logits, params, None, seeds=seeds, positions=positions, seed_mask=mask)
    return tokens


def test_unseeded_rows_in_a_mixed_batch_stay_independent():
    """THE DEFECT, at the level where it is visible.

    One seeded row and many unseeded ones. Handing the unseeded rows any single
    stand-in seed -- the cohort's, or the -1 sentinel -- makes every one of them
    draw the identical Gumbel vector, because _murmur_hash32 has no row term. So
    they would all sample the SAME token, every step, forever. With 199 fair
    coin flips the chance of that happening honestly is 2 * 0.5**199.

    RED IF: the mask is ignored and the whole batch goes down the Gumbel path.
    """
    n = 200
    logits = _coinflip_logits(n)
    seeds = torch.full((n,), -1, dtype=torch.int64)
    seeds[0] = 4242
    mask = torch.zeros(n, dtype=torch.bool)
    mask[0] = True
    positions = torch.full((n,), 7, dtype=torch.int64)

    tokens = _sample(logits, seeds, positions, mask)
    unseeded = tokens[1:].tolist()
    assert len(set(unseeded)) == 2, (
        "every unseeded row drew the same token; they are sharing one noise "
        "stream instead of being independent"
    )


def test_the_seeded_row_of_a_mixed_batch_is_still_reproducible():
    # The other half of the claim: making the unseeded rows independent must not
    # cost the seeded row its guarantee.
    n = 8
    logits = torch.log_softmax(torch.randn(1, 256).repeat(n, 1), dim=-1).exp().log()
    seeds = torch.full((n,), -1, dtype=torch.int64)
    seeds[3] = 99
    mask = torch.zeros(n, dtype=torch.bool)
    mask[3] = True
    positions = torch.full((n,), 11, dtype=torch.int64)

    first = _sample(logits, seeds, positions, mask)
    second = _sample(logits, seeds, positions, mask)
    assert first[3].item() == second[3].item()

    # And it is the same token the fully-seeded path would have produced for it,
    # so mixing changed nothing about how a seeded row is drawn.
    alone = _sample(logits, torch.full((n,), 99, dtype=torch.int64), positions, None)
    assert first[3].item() == alone[3].item()


def test_both_arrival_orders_give_the_seeded_row_its_own_seed():
    # A cohort is opened by whichever request arrives first, and the seeded row
    # can be either. Neither order may change what that row draws.
    positions = torch.tensor([5, 5], dtype=torch.int64)
    logits = torch.log_softmax(torch.randn(1, 512).repeat(2, 1), dim=-1)

    seeded_first, _ = row_seeds_tensor(np.array([31337, -1], dtype=np.int64),
                                       _Params(seed=31337), 2, "cpu")
    mask_first = torch.tensor([True, False])
    unseeded_first, _ = row_seeds_tensor(np.array([-1, 31337], dtype=np.int64),
                                          _Params(seed=None), 2, "cpu")
    mask_second = torch.tensor([False, True])

    a = _sample(logits, seeded_first, positions, mask_first)
    b = _sample(logits, unseeded_first, positions, mask_second)
    assert a[0].item() == b[1].item(), (
        "the seeded row drew differently depending on which request opened the "
        "cohort; its seed is not its own"
    )


def test_a_fully_unseeded_batch_never_reaches_the_seeded_path():
    # The pure-unseeded fast path, unchanged: seeds None means multinomial only.
    n = 200
    tokens = _sample(_coinflip_logits(n), None, None, None)
    assert len(set(tokens.tolist())) == 2


def test_a_fully_seeded_batch_pays_for_no_second_draw():
    """The fast path Codex asked for, asserted on the source.

    A naive fix draws both generators for every seeded batch. The mask is None
    exactly when every row is seeded, and the second draw sits inside
    `if seed_mask is not None`, so fully-seeded traffic keeps its single draw.

    RED IF: the multinomial call is hoisted out of that guard.
    """
    import inspect

    src = _strip_comments(inspect.getsource(Sampler.sample))
    body = src.split("if seeds is not None and positions is not None:")[1]
    guarded = body.split("if seed_mask is not None:")
    assert len(guarded) == 2, "the second draw is not behind a mixed-batch guard"
    before, after = guarded
    assert "multinomial" not in before.split("else:")[0], (
        "a multinomial draw runs before the mixed-batch guard, so fully seeded "
        "batches pay for a draw they never use"
    )
    assert "multinomial" in after


# ---------------------------------------------------------------------------
# The seed fill must throw INSIDE the guarded fatal path
# ---------------------------------------------------------------------------
def test_the_seed_fill_runs_inside_the_guarded_forward_path():
    """A throw from the seed fill must not escape the driver thread.

    `fill_row_sampling()` aborts when a real request has no `ReqState` -- the only
    honest answer, since neither the cohort's seed nor -1 can be substituted
    without silently changing what the caller asked for, in opposite directions.
    But `driver_main()` installs no outer handler, so a throw raised OUTSIDE
    `step_once()`'s try reaches `std::terminate`: the process dies without
    closing acceptance and without giving in-flight requests their
    `engine_unavailable` terminal.

    The controlled-shutdown behaviour itself is covered by
    `MetricsLoopTest.ForwardFailureClosesAcceptanceDrainsAndSignalsOwner`, which
    throws from the forward stub. What that test cannot show is WHERE the fill
    sits, and no test can inject a missing `ReqState` through `ServeLoop`'s
    public surface. So the placement is pinned here, on the source.

    RED IF: the call is hoisted back above the try.
    """
    src = (pathlib.Path(__file__).resolve().parent.parent
           / "csrc/server/serve_loop.cpp").read_text()

    assert src.count("fill_row_sampling();") == 1, "expected exactly one call site"
    call = src.index("fill_row_sampling();")

    # The guarded region: the `try {` that wraps the forward crossing, up to its
    # handler. Located by the forward call itself so a renamed variable cannot
    # make this assertion vacuous.
    forward = src.index("n = forward_(batch_, step_sp_")
    try_open = src.rindex("  try {", 0, forward)
    catch = src.index("  } catch (const std::exception &e) {", forward)

    assert try_open < call < catch, (
        "fill_row_sampling() is outside the guarded forward path; a missing "
        "ReqState would reach std::terminate instead of a controlled shutdown"
    )

    # And the definition is above the try, so only the CALL moved inside.
    assert src.index("auto fill_row_sampling = [&]()") < try_open

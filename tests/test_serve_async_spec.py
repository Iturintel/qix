#!/usr/bin/env python3
"""The async serve loop under MTP on the Python side.

Phase A3 of the async MTP reserve-for-accept work: `tnd.serve.async_spec_choice` decides whether the C++ serve loop runs
the async loop under speculation. Its conditions: the async loop on, a
model that accepts on the device, K = 1, no EP convoy and a trash block id. With all of them met the async loop is the default
(MTP default-on without EP, D4); ``TND_ASYNC_SPEC=0`` is the
operator's override back to the synchronous loop. The
"until A6" refusal (A4 review F1) waited for the resume fix in the
scheduler and went with it (2026-11-21).
Each refusal has its own log line, tested here.
No GPU and no built module: the model is a stand-in object.
``model_runner`` imports torch, so the file needs torch (CPU is enough).

Runs under pytest, or as a plain script (``python tests/test_serve_async_spec.py``)
where pytest is not installed.
"""

import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

from tnd.serve import (  # noqa: E402
    ASYNC_SPEC_BAD_VALUE_ERROR, ASYNC_SPEC_CONVOY_REFUSAL, ASYNC_SPEC_GRANTED_LINE,
    ASYNC_SPEC_OVERRIDE_LINE, ASYNC_SPEC_REFUSED_LINE, ASYNC_SPEC_SCHED_OFF_REFUSAL,
    MTP_AUTO_MEASURED, MTP_AUTO_OFF_NGRAM, MTP_AUTO_OFF_RAGGED, MTP_AUTO_OFF_UNMEASURED,
    MTP_AUTO_ON_EP_OTHER_RANKS, MTP_AUTO_ON_REASON, MTP_DECISION_LINE, MTP_LAYOUT_REFUSALS, MTP_OFF_REASON, MTP_ON_EP_REASON, MTP_ON_REASON,
    MTP_TAGS, MTP_TAG_ADMIT, MTP_TAG_CONFIG, MTP_TAG_LOOP, MTP_TAG_STATS, SpecStats,
    _config_has_mtp_block, _mtp_case, _mtp_on, _resolve_mtp_speculative, _spec_trash_block,
    async_spec_choice, build_arg_parser,
    mtp_speculative_choice,
)

ON = {}  # the default: no TND_ASYNC_SPEC set


def _v4():
    """A stand-in for V4ForCausalLM with MTP: verifies its own drafts and
    accepts on the device (`_accepts_on_device`)."""
    return types.SimpleNamespace(handles_spec_verify=True,
                                 take_spec_accept=lambda *a, **k: None)


def _choice(env=ON, model=None, spec_k=1, ep_convoy=False, trash_block=40935):
    return async_spec_choice(env, model=_v4() if model is None else model,
                             spec_k=spec_k, ep_convoy=ep_convoy,
                             trash_block=trash_block)


def _refused(reason):
    return (False, ASYNC_SPEC_REFUSED_LINE.format(reason))


def test_on_by_default_and_1_means_the_default():
    assert _choice(env={}) == (True, ASYNC_SPEC_GRANTED_LINE)
    assert _choice(env={"TND_ASYNC_SPEC": "1"}) == (True, ASYNC_SPEC_GRANTED_LINE)


def test_0_is_a_logged_override_to_the_sync_loop():
    assert _choice(env={"TND_ASYNC_SPEC": "0"}) == (False, ASYNC_SPEC_OVERRIDE_LINE)
    assert "operator override" in ASYNC_SPEC_OVERRIDE_LINE


def test_no_speculation_has_nothing_to_lift():
    assert _choice(spec_k=0) == (False, None)
    assert _choice(env={"TND_ASYNC_SPEC": "0"}, spec_k=0) == (False, None)


def test_a_value_neither_0_nor_1_stops_the_start():
    # empty is unset (a conffile key with no value), so the default
    assert _choice(env={"TND_ASYNC_SPEC": ""}) == (True, ASYNC_SPEC_GRANTED_LINE)
    for value in ("true", "yes", "2"):
        for spec_k in (0, 1):
            try:
                _choice(env={"TND_ASYNC_SPEC": value}, spec_k=spec_k)
            except ValueError as e:
                assert str(e) == ASYNC_SPEC_BAD_VALUE_ERROR.format(value)
            else:
                raise AssertionError(f"TND_ASYNC_SPEC={value!r} did not raise")


def test_the_granted_line_names_its_measurement():
    # the line names the run and what is unmeasured, not an opt-in
    assert "opt-in" not in ASYNC_SPEC_GRANTED_LINE
    assert "1x RTX PRO 6000" in ASYNC_SPEC_GRANTED_LINE and "UNMEASURED" in ASYNC_SPEC_GRANTED_LINE


def test_async_loop_off_is_reported():
    env = dict(ON, TND_ASYNC_SCHED="0")
    assert _choice(env=env) == _refused(ASYNC_SPEC_SCHED_OFF_REFUSAL)


def test_host_accepting_speculation_stays_sync_and_silent():
    # n-gram / draft model: not MTP, so no "under MTP" line and no override line
    ngram_like = types.SimpleNamespace(handles_spec_verify=False)
    assert _choice(model=ngram_like) == (False, None)
    assert _choice(env={"TND_ASYNC_SPEC": "0"}, model=ngram_like) == (False, None)


def test_k_above_one_is_refused():
    on, line = _choice(spec_k=2)
    assert not on and "K=2" in line


def test_ep_convoy_runs_async_only_with_the_mtp_convoy_step():
    """Under the EP convoy the async loop runs speculation only for a model with the MTP
    convoy step and pad mode (`V4ForCausalLM._mtp_convoy_on`: MTP loaded, EP with peers);
    a model without it (here, the stand-in has no such method; an EP world of 1 answers
    False) keeps the synchronous loop, as before the last E3b piece of
    ."""
    on, line = _choice(ep_convoy=True)
    assert not on and "EP convoy" in line
    off = types.SimpleNamespace(**vars(_v4()), _mtp_convoy_on=lambda: False)
    assert _choice(ep_convoy=True, model=off) == _refused(ASYNC_SPEC_CONVOY_REFUSAL)
    conv = types.SimpleNamespace(**vars(_v4()), _mtp_convoy_on=lambda: True)
    assert _choice(ep_convoy=True, model=conv) == (True, ASYNC_SPEC_GRANTED_LINE)
    # TND_ASYNC_SPEC=0 still picks the synchronous loop under the convoy
    assert _choice(env={"TND_ASYNC_SPEC": "0"}, ep_convoy=True, model=conv) == (
        False, ASYNC_SPEC_OVERRIDE_LINE)


def test_no_trash_block_is_refused():
    for tb in (None, -1):
        on, line = _choice(trash_block=tb)
        assert not on and "trash block" in line


def test_each_refusal_has_its_own_line():
    lines = [
        _choice(env=dict(ON, TND_ASYNC_SCHED="0"))[1],
        _choice(spec_k=2)[1],
        _choice(ep_convoy=True)[1],
        _choice(trash_block=None)[1],
    ]
    assert all(line is not None and "REFUSED" in line for line in lines)
    assert len(set(lines)) == len(lines)


def test_trash_block_prefers_the_models_id():
    kv = types.SimpleNamespace(trash_block=11)
    runner = types.SimpleNamespace(model=types.SimpleNamespace(_trash_block=7), kv_cache=kv)
    assert _spec_trash_block(runner) == 7
    runner.model._trash_block = None  # window not bound yet
    assert _spec_trash_block(runner) == 11
    assert _spec_trash_block(types.SimpleNamespace()) is None


def test_the_flag_is_a_per_row_batch_key():
    try:
        from tnd.model_runner import PER_ROW_BATCH_KEYS
    except ImportError as e:  # torch missing
        print(f"skipped: {e}")
        return
    assert "row_shift_from_carry" in PER_ROW_BATCH_KEYS


class _EarlyRunner:
    """A runner with the async pair and the early-collect hook; records what it is handed."""

    def __init__(self):
        self.early = []

    def forward(self, batch, sp, oti):
        raise AssertionError("the synchronous forward ran")

    def forward_launch(self, batch, sp, oti, slot):
        raise AssertionError("no step is launched here")

    def forward_collect(self, slot):
        raise AssertionError("no step is collected here")

    def mark_spec_rollback(self, batch, rows, drafts=None):
        pass

    def set_early_collect(self, fn):
        self.early.append(fn)


def test_early_collect_is_honoured_under_async_mtp():
    """``TND_EARLY_COLLECT=1`` collects the step in flight from inside the next launch.
    Under async MTP that collect's EOS cut no longer marks a rollback itself: the C++
    loop marks, after the fold, only the rows whose request still runs on its slot,
    through the callback's ``mark_cut`` (`ServeLoop::mark_surviving_cuts_`). So the
    runner gets the callable with a self-drafting proposer too, and the callback
    carries ``mark_cut``; plain async takes the callable and has no ``mark_cut``."""
    from unittest import mock
    from tnd.serve import make_forward_cb
    from tnd.speculative import ModelDraftProposer
    env = {"TND_EARLY_COLLECT": "1", "TND_ASYNC_SCHED": "1"}
    with mock.patch.dict(os.environ, env), \
            mock.patch("tnd.config.ep_world_size", lambda: 1), \
            mock.patch("tnd.config.tp_world_size", lambda: 1):
        mtp = _EarlyRunner()
        cb = make_forward_cb(mtp, ModelDraftProposer(1), 1, eos_token_ids=[2])
        fn_mtp = lambda: True  # noqa: E731
        assert cb.set_early_collect(fn_mtp) is True
        assert mtp.early == [fn_mtp]
        assert callable(cb.mark_cut)
        plain = _EarlyRunner()
        fn = lambda: True  # noqa: E731
        plain_cb = make_forward_cb(plain)
        assert plain_cb.set_early_collect(fn) is True
        assert plain.early == [fn]
        assert not hasattr(plain_cb, "mark_cut")
    # off: the switch decides, not the proposer
    with mock.patch.dict(os.environ, {"TND_ASYNC_SCHED": "1", "TND_EARLY_COLLECT": "0"}), \
            mock.patch("tnd.config.ep_world_size", lambda: 1), \
            mock.patch("tnd.config.tp_world_size", lambda: 1):
        mtp = _EarlyRunner()
        cb = make_forward_cb(mtp, ModelDraftProposer(1), 1, eos_token_ids=[2])
        assert cb.set_early_collect(lambda: True) is False and mtp.early == []


def test_early_collect_is_still_refused_under_ep():
    """The EP convoy never collects early: auto-config writes ``TND_EARLY_COLLECT=0``
    for the ep and tp layouts (layout_config.py; the C++ gate is ``convoy_ == nullptr``
    in `ServeLoop::step_once_async`). Async MTP under the convoy (since the last E3b
    piece of, only for a model with the MTP convoy step)
    keeps that gate: its collect runs behind or ahead, never inside the launch."""
    from tnd.layout_config import ServeLayout, layout_env_decisions
    for kind in ("ep", "tp"):
        d = {x.name: x for x in layout_env_decisions(ServeLayout(kind, 4, "test"), env={})}
        assert d["TND_EARLY_COLLECT"].value == "0", kind
        assert not d["TND_EARLY_COLLECT"].operator
    on, line = _choice(ep_convoy=True)
    assert not on and "EP convoy" in line


# --mtp-speculative auto|on|off. `auto` is on only where a run measured MTP ahead (2026-12-06).

def test_mtp_auto_is_on_only_where_a_run_measured_it_and_off_with_a_reason_elsewhere():
    """`auto` runs MTP for a model with an MTP block only on the cases a run measured MTP
    ahead of plain decoding (`MTP_AUTO_MEASURED`, owner's decision of 2026-12-06): B300 as
    replicas, and B300 under EP. The EP run had 2 ranks per group; another group size is on
    too (engineer's decision of 2026-12-10) and its line calls that size UNMEASURED. Every
    other case is off and the line names it UNMEASURED: another GPU family, an unknown GPU,
    one B300 alone. Under TP it is off with the layout's refusal, and with an `auto_off` reason it is
    off with that reason: a default never stops the start. A model with no MTP block gets no
    line."""
    assert MTP_AUTO_MEASURED == (("b300", "replicas", None), ("b300", "ep", None))
    for ranks in (3, 4, 8):
        on, line = mtp_speculative_choice("auto", "ep", gpu="b300", ep_ranks=ranks)
        assert on is True, ranks
        assert line == MTP_DECISION_LINE.format("on", MTP_AUTO_ON_EP_OTHER_RANKS.format(
            _mtp_case("b300", "ep", ranks), 2)), line
        assert "UNMEASURED" in line and "with 2 ranks per group" in line
        assert mtp_speculative_choice("auto", "ep", auto_off="why", gpu="b300",
                                      ep_ranks=ranks) == (
            False, MTP_DECISION_LINE.format("off", "why")), ranks
    for kind, ranks in (("replicas", 1), ("ep", 2)):
        case = _mtp_case("b300", kind, ranks)
        assert mtp_speculative_choice("auto", kind, gpu="b300", ep_ranks=ranks) == (
            True, MTP_DECISION_LINE.format("on", MTP_AUTO_ON_REASON.format(case))), kind
        assert mtp_speculative_choice("auto", kind, auto_off="why", gpu="b300",
                                      ep_ranks=ranks) == (
            False, MTP_DECISION_LINE.format("off", "why")), kind
    assert "B300 in the replicas layout" == _mtp_case("b300", "replicas")
    assert "B300 under expert parallelism with 2 ranks per group" == _mtp_case("b300", "ep", 2)
    unmeasured = [("b300", "single", 1), ("b200", "ep", 4),
                  ("b200", "replicas", 1), ("b200", "ep", 2), ("h100", "single", 1),
                  ("h200", "ep", 2), ("other", "replicas", 1), ("", "single", 1)]
    for gpu, kind, ranks in unmeasured:
        on, line = mtp_speculative_choice("auto", kind, gpu=gpu, ep_ranks=ranks)
        assert on is False, (gpu, kind, ranks)
        assert line == MTP_DECISION_LINE.format(
            "off", MTP_AUTO_OFF_UNMEASURED.format(_mtp_case(gpu, kind, ranks))), line
        assert "UNMEASURED" in line and "--mtp-speculative on runs it" in line
    assert "this GPU in the single layout" == _mtp_case("", "single")
    assert "this GPU in the replicas layout" == _mtp_case("other", "replicas")
    # with no GPU family named (a caller that names none), auto is off
    assert mtp_speculative_choice("auto", "replicas")[0] is False
    assert "2x B300" in MTP_AUTO_ON_REASON and "has not run" in MTP_AUTO_ON_REASON
    assert mtp_speculative_choice("auto", "tp", gpu="b300") == (
        False, MTP_DECISION_LINE.format("off", MTP_LAYOUT_REFUSALS["tp"]))
    assert "ep" not in MTP_LAYOUT_REFUSALS
    for kind in ("single", "ep", "tp"):
        assert mtp_speculative_choice("auto", kind, model_drafts=False, gpu="b300",
                                      ep_ranks=2) == (False, None)
    assert mtp_speculative_choice("off", "ep", gpu="b300", ep_ranks=2) == (
        False, MTP_DECISION_LINE.format("off", MTP_OFF_REASON))
    assert mtp_speculative_choice("off", "ep", model_drafts=False) == (False, None)


def test_mtp_auto_reads_the_checkpoint_and_falls_back_where_on_would_stop():
    """`_resolve_mtp_speculative` turns `auto` on only for a checkpoint with an MTP block
    (compressed attention, not V4.1, `num_nextn_predict_layers` above 0) on a measured case,
    read from the GPU family `tnd-serve` names (`TND_SERVE_GPU_FAMILY`), the layout and the
    EP group size; and off where `on` would stop the start: tensor parallelism,
    `--ngram-speculative`, and expert parallelism with the ragged forward off."""
    from unittest import mock
    import tnd.serve as serve
    v4 = {"model_type": "deepseek_v4", "compress_ratios": [0, 4], "num_nextn_predict_layers": 1}
    assert _config_has_mtp_block(v4)
    assert not _config_has_mtp_block(None)
    assert not _config_has_mtp_block({"model_type": "llama"})
    assert not _config_has_mtp_block(dict(v4, num_nextn_predict_layers=0))
    assert not _config_has_mtp_block({k: v for k, v in v4.items() if k != "num_nextn_predict_layers"})
    assert not _config_has_mtp_block(dict(v4, model_type="deepseek_v41"))
    parse = build_arg_parser().parse_args

    def resolve(cfg, env, *argv, ragged=None):
        args = parse(["--model", "m", *argv])
        patches = (
            mock.patch.object(serve, "_read_config_json", lambda *a, **k: cfg),
            mock.patch.object(serve, "_spec_slot_keying_supported", lambda: True),
            mock.patch("tnd.models.deepseek_v4_runner.ragged_off_by", lambda: ragged),
        )
        for patch in patches:
            patch.start()
        try:
            with mock.patch.object(serve.logger, "info") as info:
                on = _resolve_mtp_speculative(args, env)
        finally:
            for patch in patches:
                patch.stop()
        assert args.mtp_speculative is on
        return on, " ".join(str(c.args[0]) for c in info.call_args_list)

    b300 = {"TND_SERVE_GPU_FAMILY": "b300"}
    ep = dict(b300, TND_EP_WORLD_SIZE="2")
    replicas = dict(b300, TND_SERVE_LAYOUT="replicas", TND_SERVE_RANKS="2")
    assert resolve(v4, replicas)[0] is True
    assert resolve(v4, ep)[0] is True
    on, line = resolve(v4, dict(ep, TND_EP_WORLD_SIZE="4"))   # EP4: on, the line says unmeasured
    assert on is True and "with 4 ranks per group MTP is UNMEASURED" in line
    assert resolve(v4, ep, "--expert-parallel-size", "4")[0] is True
    on, line = resolve(v4, b300)                                   # one B300: unmeasured
    assert on is False and MTP_AUTO_OFF_UNMEASURED.format(_mtp_case("b300", "single")) in line
    on, line = resolve(v4, dict(replicas, TND_SERVE_GPU_FAMILY="h100"))
    assert on is False and "H100 in the replicas layout (UNMEASURED)" in line
    assert resolve(None, replicas) == (False, "")                 # no config.json: not V4
    assert resolve({"model_type": "llama"}, replicas) == (False, "")
    assert resolve(dict(v4, num_nextn_predict_layers=0), replicas) == (False, "")
    on, line = resolve(v4, dict(b300, TND_TP_WORLD_SIZE="2"))
    assert on is False and MTP_LAYOUT_REFUSALS["tp"] in line
    on, line = resolve(v4, replicas, "--ngram-speculative")
    assert on is False and MTP_AUTO_OFF_NGRAM in line
    on, line = resolve(v4, ep, ragged="TND_V4_RAGGED='0'")
    assert on is False and MTP_AUTO_OFF_RAGGED.format("TND_V4_RAGGED='0'") in line
    assert resolve(v4, replicas, ragged="TND_V4_RAGGED='0'")[0] is True  # no convoy road needed
    assert resolve(v4, ep, "--mtp-speculative", "off")[0] is False
    assert resolve(v4, ep, "--mtp-speculative", "on", ragged="TND_V4_RAGGED='0'")[0] is True
    assert resolve(v4, dict(ep, TND_SERVE_GPU_FAMILY="b200"), "--mtp-speculative", "on")[0] is True


def test_mtp_on_runs_alone_and_under_ep_and_stops_the_start_under_tp():
    """`on` (or a bool True from a caller that builds its own arguments) runs MTP on one
    process per GPU, and under EP since the last E3b piece of
    (the MTP convoy step; run on 2x B300, 2026-12-04). Under TP it stops
    before the model load; it used to load the MTP block and fail on the first forward."""
    for kind in ("single", "replicas"):
        line = MTP_DECISION_LINE.format("on", MTP_ON_REASON.format(kind))
        assert mtp_speculative_choice("on", kind) == (True, line), kind
        assert mtp_speculative_choice(True, kind) == (True, line), kind
    line = MTP_DECISION_LINE.format("on", MTP_ON_EP_REASON)
    assert mtp_speculative_choice("on", "ep") == (True, line)
    assert "run on 2x b300" in line.lower()
    for kind in ("tp",):
        try:
            mtp_speculative_choice("on", kind)
        except SystemExit as exc:
            assert MTP_LAYOUT_REFUSALS[kind] in str(exc) and kind in str(exc)
        else:
            raise AssertionError(f"on under {kind} did not stop the start")


def test_the_mtp_flag_parses_to_a_word_and_resolves_to_a_bool():
    """The bare flag keeps its meaning (`on`); no flag is `auto`. `auto` and `off` are
    truthy strings, so `_serve_tnd` resolves the value to a bool before any reader, and
    `_mtp_on` is the reader for a caller that has not resolved it."""
    parse = build_arg_parser().parse_args
    words = {(): "auto", ("--mtp-speculative",): "on", ("--mtp-speculative", "off"): "off",
             ("--mtp-speculative", "--port", "1"): "on", ("--mtp-speculative=auto",): "auto"}
    for argv, word in words.items():
        args = parse(["--model", "m", *argv])
        assert args.mtp_speculative == word, argv
        assert _mtp_on(args) is (word == "on"), argv
    env = {"TND_EP_WORLD_SIZE": "4"}
    off = parse(["--model", "m", "--mtp-speculative", "off"])
    assert _resolve_mtp_speculative(off, env) is False and off.mtp_speculative is False
    on = parse(["--model", "m", "--mtp-speculative"])
    assert _resolve_mtp_speculative(on, {}) is True and on.mtp_speculative is True
    assert _resolve_mtp_speculative(on, env) is True      # already a bool: not asked again
    # under EP (world 4): on runs. The refusals of MTP without a convoy road (the ragged
    # forward off, a bare TND_V4_MTP=1 without the flag) no longer fire here, before the
    # load, on one rank alone: the model runner fires them on every rank after the EP
    # ranks agreed what each holds (`GenerationModelRunner._agree_ep_start`; tested in
    # tests/test_v4_ragged_spec.py, ConvoyMtpStartTest).
    forced = parse(["--model", "m", "--mtp-speculative", "on"])
    assert _resolve_mtp_speculative(forced, env) is True and forced.mtp_speculative is True
    for argv, extra in ((("--mtp-speculative", "on"), {"TND_V4_RAGGED": "0"}),
                        (("--mtp-speculative", "off"), {"TND_V4_MTP": "1"})):
        args = parse(["--model", "m", *argv])
        assert _resolve_mtp_speculative(args, dict(env, **extra)) is (argv[1] == "on")


def test_each_part_of_the_mtp_path_logs_under_its_own_tag():
    """One tag per part (config, load, graph, loop, admit, stats), so one grep follows one part
    through a server log. The stats line keeps the text run kits parse and adds the
    accepted share after it; the first verify step logs once."""
    import logging
    import numpy as np
    assert len(set(MTP_TAGS)) == len(MTP_TAGS) == 6
    assert all(t.startswith("[TND-MTP-") and t.endswith("]") for t in MTP_TAGS)
    assert mtp_speculative_choice("auto", "single")[1].startswith(MTP_TAG_CONFIG)
    assert mtp_speculative_choice("on", "single")[1].startswith(MTP_TAG_CONFIG)
    for _, line in (_choice(), _choice(env={"TND_ASYNC_SPEC": "0"}), _choice(ep_convoy=True)):
        assert line.startswith(MTP_TAG_LOOP), line

    seen = []
    handler = logging.Handler()
    handler.emit = lambda record: seen.append(record.getMessage())
    log = logging.getLogger("tnd.serve")
    level = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        stats = SpecStats("MTP", every=2)
        # 3 verify rows per step: 2 drafts accepted, 1 rejected; the fourth row is a prompt row.
        out = {"spec_verify": np.array([True, True, True, False]),
               "accepted_counts": np.array([2, 2, 1, 1], dtype=np.int32)}
        stats.observe({"spec_verify": np.zeros(4, dtype=bool),
                       "accepted_counts": out["accepted_counts"]})
        stats.observe(out)
        stats.observe(out)
        stats.observe(out)
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    assert all(m.startswith(MTP_TAG_STATS) for m in seen) and len(seen) == 3, seen
    assert "first verify step (step 2): 3 verify rows ran, 2 of 3 drafts accepted" in seen[0]
    assert ("MTP speculative stats (step 2): verify_rows=3, mean_accepted_len=1.67, "
            "total_accepted_drafts=2, accept_share=66.7%, emitted_tokens=5, "
            "verify_steps=1 of 2 steps") in seen[1]
    assert "(step 4): verify_rows=9, mean_accepted_len=1.67, total_accepted_drafts=6," in seen[2]


def test_serve_and_scheduler_tags_are_unique_and_keep_the_old_text():
    """`csrc/server/log_tags.h`: one tag per part of the serve loop and of the scheduler's
    policy, no two alike, none equal to an MTP tag except the shared loop tag. Every
    `[tnd]` line of the serve loop carries one, and the `[tnd]` text follows the tag, so a
    check that matches the old text (or the absence of `[tnd] FATAL`) still works."""
    import re
    tags = dict(re.findall(r'#define (TND_TAG_[A-Z_]+) "(\[TND-[A-Z-]+\] )"',
                           open(os.path.join(REPO, "csrc/server/log_tags.h")).read()))
    assert len(tags) == 10 and len(set(tags.values())) == 10, tags
    shared = {"TND_TAG_MTP_LOOP": MTP_TAG_LOOP, "TND_TAG_MTP_ADMIT": MTP_TAG_ADMIT}
    assert all(tags[k].strip() == v for k, v in shared.items())  # the two MTP tags C++ prints
    assert not (set(v.strip() for k, v in tags.items() if k not in shared) & set(MTP_TAGS))
    used = set()
    for name in ("serve_loop.cpp", "py_module.cpp"):
        src = open(os.path.join(REPO, "csrc/server", name)).read()
        bare = re.findall(r'(?<![A-Z_] )"\[tnd\] [^"]{0,40}', src)
        assert not bare, (name, bare[:3])                    # no line with the generic tag alone
        after = re.findall(r'(TND_TAG_[A-Z_]+) "([^"]{0,6})', src)
        assert all(text == "[tnd] " for _, text in after), (name, after[:3])
        used |= {macro for macro, _ in after}
    assert used == set(tags), set(tags) ^ used                # every tag is in use


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")

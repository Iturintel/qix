"""Auto-config derives every setting for the layout this process actually serves in.

Three layouts, DeepSeek-V4-Flash:
EP4 on 4x B300 (`tnd-serve --layout ep`), 4 replicas on 4x B300 (`--layout replicas`, one-GPU
copies behind tnd-node-router), and one B200.

- `--expected-sessions` is the client concurrency of the whole launch. Before 2026-11-24 a replica
  copy bounded its rows by all of it (it divided by its EP world of 1), and every EP rank and copy
  sized its idle-conversation window planes for all of it.
- A hand-set `--max-num-seqs` re-derives what depends on it: the request rings, the plane store and
  the decode graph above the 128-row ladder are priced at the operator's rows, not at the rows
  auto-config would have chosen.
- The per-layout switches (`tnd.layout_config.LAYOUT_ENV_RULES`) follow the layout, the GPU family
  and the model; an operator's value wins and is logged as such.

No GPU, no model load: the config is the repo's V4-Flash fixture and the weights are the
checkpoint's measured bytes.

    PYTHONPATH=python python3 -m pytest tests/test_serve_autoconfig_per_layout.py -v
"""
import argparse
import json
import logging
import os
import types

import pytest

pytest.importorskip("torch")
serve = pytest.importorskip("tnd.serve")

_HERE = os.path.dirname(os.path.abspath(__file__))
_FLASH = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")
B300 = {"name": "NVIDIA B300 SXM6 AC", "cc": "10.3", "vram_gb": 287.4, "bandwidth_gbs": 8000.0,
        "sms": 148}
B200 = {"name": "NVIDIA B200", "cc": "10.0", "vram_gb": 191.5, "bandwidth_gbs": 8000.0, "sms": 148}
GiB = 1024 ** 3
# V4-Flash checkpoint 60d8d70: 8.40 GiB replicated, 140.25 GiB routed experts (split over EP).
DENSE_B, EXPERTS_B = int(8.40 * GiB), int(140.25 * GiB)
_ENV = ("TND_V4_WINDOW_PLANES", "TND_V4_WINDOW_PLANES_CACHED", "TND_WINDOW_PLANES",
        "TND_MAX_PREFILL_TOKENS", "TND_V4_MTP", "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE",
        "WORLD_SIZE", "TND_SERVE_LAYOUT", "TND_SERVE_RANKS", "TND_SERVE_GPU_FAMILY",
        "TND_AUTOCONFIG_ARGS")


def _args(**kw):
    base = dict(model="deepseek-ai/DeepSeek-V4-Flash", model_revision=None,
                trust_remote_code=False, expected_seq_len=0, expected_sessions=0,
                max_num_seqs=64, max_prefill_tokens=None, max_num_batched_tokens=8192,
                quantization=None, gpu_memory_utilization=None, block_size=None,
                expert_parallel_size=1, tensor_parallel_size=1)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def flash(monkeypatch):
    with open(_FLASH) as fh:
        raw = json.load(fh)
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    for k, _d, _ in serve._V4_TP_KNOBS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(serve, "_v41_hf_config",
                        lambda model, revision=None: types.SimpleNamespace(**raw))
    monkeypatch.setattr(serve, "_read_config_json", lambda model, revision=None: raw)
    monkeypatch.setattr(serve, "_checkpoint_weight_bytes",
                        lambda model, revision, ep=1: DENSE_B + EXPERTS_B // max(1, ep))
    import tnd.kv_cache
    monkeypatch.setattr(tnd.kv_cache, "rdma_enabled", lambda: False)
    monkeypatch.raw = raw
    yield monkeypatch
    for k in _ENV:          # auto-config writes some of these straight into os.environ
        os.environ.pop(k, None)


# EP4 on 4x B300, 4 replicas on 4x B300, one B200: (GPU, args, the env tnd-serve gives the rank).
_LAYOUTS = {
    "ep4_b300": (B300, dict(expert_parallel_size=4), {"TND_SERVE_LAYOUT": "ep", "TND_SERVE_RANKS": "4"}),
    "rep4_b300": (B300, {}, {"TND_SERVE_LAYOUT": "replicas", "TND_SERVE_RANKS": "4",
                             "TND_NODE_SERVER_PROCS": "4"}),
    "one_b200": (B200, {}, {"TND_SERVE_LAYOUT": "single", "TND_SERVE_RANKS": "1"}),
}


def _auto(flash, layout, explicit=False, **kw):
    gpu, extra, env = _LAYOUTS[layout]
    flash.setattr(serve, "_device_profile", lambda: dict(gpu))
    os.environ.pop("TND_MAX_PREFILL_TOKENS", None)    # the previous call's published budget
    for k, v in env.items():
        flash.setenv(k, v)
    args = _args(**{**extra, **kw})
    serve._apply_auto_config(args, explicit_max_num_seqs=explicit)
    for k in env:
        flash.delenv(k, raising=False)
    return args


def test_the_sessions_split_over_the_processes_of_each_layout(flash):
    """64 client sessions: an EP4 rank or a replica copy receives 16, up to 32 under the router's
    re-pin watermark. The row ceiling and the idle-conversation planes follow that share; one
    B200 holds all 64. Before: the replica copy took 64 rows (it divided by its EP world of 1)
    and every process sized its cached planes for all 64 sessions."""
    seen = []
    counts = serve._v4_plane_counts
    flash.setattr(serve, "_v4_plane_counts",
                  lambda *a, **k: seen.append(k.get("expected_sessions")) or counts(*a, **k))
    rows = {}
    for layout in _LAYOUTS:
        seen.clear()
        rows[layout] = _auto(flash, layout, expected_sessions=64).max_num_seqs
        assert seen, f"{layout}: the plane store was not priced (window planes off?)"
        assert set(seen) == {64 if layout == "one_b200" else 32}, (layout, seen)
    # EP4: 16 x 2 + 1 convoy pad row = 33 -> the 64 bucket. Replicas: 16 x 2 = 32, no convoy pad.
    assert rows == {"ep4_b300": 64, "rep4_b300": 32, "one_b200": 64}
    # Boundary: no --expected-sessions leaves every layout at the 128-row top.
    assert {k: _auto(flash, k).max_num_seqs for k in _LAYOUTS} == {k: 128 for k in _LAYOUTS}


def test_a_hand_set_max_num_seqs_prices_its_own_rows(flash, caplog):
    """`--max-num-seqs 256` on one B200: the engine builds 256 rows, so the request rings and the
    plane store are priced at 256, and the 256-row decode graph the runner captures as its own
    rung is priced above the 128-row family. The pool left for KV is smaller than auto-config's
    own 128-row choice leaves. Before: rings at 128, store at the auto rows, no graph priced,
    so the pool (and the per-sequence cap and prefill fit read from it) equalled the auto case."""
    import tnd.models.deepseek_v4_runner as runner
    ring_rows, store_rows = [], []
    rings = runner.v4_request_ring_bytes_from_config
    flash.setattr(runner, "v4_request_ring_bytes_from_config",
                  lambda hf, rows: ring_rows.append(rows) or rings(hf, rows))
    store = serve._v4_plane_store_bytes
    flash.setattr(serve, "_v4_plane_store_bytes",
                  lambda hf, args, bs, rows: store_rows.append(rows) or store(hf, args, bs, rows))

    auto = _auto(flash, "one_b200")
    assert auto.max_num_seqs == 128
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        hand = _auto(flash, "one_b200", explicit=True, max_num_seqs=256)
    assert hand.max_num_seqs == 256
    assert ring_rows[-1] == 256 and store_rows[-1] == 256, (ring_rows, store_rows)
    assert hand._auto_pool_tokens < auto._auto_pool_tokens
    assert any("decode graph top bucket = 256" in r.getMessage() for r in caplog.records)
    # Boundary: inside the ladder nothing above it is priced.
    top, extra, _ = serve.v4_operator_graph_top(32, 128, serve._V4_DECODE_GRAPH_BYTES_AT_128)
    assert (top, extra) == (128, 0)
    assert serve.v4_operator_graph_top(256, 128, 128)[:2] == (256, 128)


def test_the_layout_table_follows_layout_gpu_and_operator():
    """The per-layout switches: one row decides per (layout, GPU family, model); an operator's
    value wins and is not overwritten; flipping one layout is one row. Pure functions."""
    from tnd.layout_config import (EnvRule, ServeLayout, apply_layout_env, layout_env_decisions,
                                   rank_sessions, serve_layout)
    ns = argparse.Namespace
    # Where the layout is read from.
    assert serve_layout(ns(expert_parallel_size=1), {}).kind == "single"
    assert serve_layout(ns(expert_parallel_size=4), {}) == ServeLayout("ep", 4, "EP world 4")
    rep = serve_layout(ns(expert_parallel_size=1),
                       {"TND_SERVE_LAYOUT": "replicas", "TND_SERVE_RANKS": "4"})
    assert (rep.kind, rep.ranks, rep.convoy) == ("replicas", 4, False)
    assert serve_layout(ns(expert_parallel_size=1),
                        {"TND_SERVE_LAYOUT": "ep", "TND_SERVE_RANKS": "8"}).kind == "single"
    two_groups = serve_layout(ns(expert_parallel_size=4),
                              {"TND_SERVE_LAYOUT": "ep", "TND_SERVE_RANKS": "8"})
    assert (two_groups.ranks, two_groups.convoy) == (8, True)
    # tnd-serve's tp launch: rank 0 of each TP group schedules, the router splits over the groups.
    tp_two = serve_layout(ns(expert_parallel_size=1, tensor_parallel_size=2),
                          {"TND_SERVE_LAYOUT": "tp", "TND_SERVE_RANKS": "2"})
    assert (tp_two.kind, tp_two.ranks, tp_two.convoy) == ("tp", 2, False)
    assert rank_sessions(64, tp_two)[1].startswith("64 sessions over 2 TP groups = 32 each")
    assert rank_sessions(64, ServeLayout("tp", 4, ""))[0] == 32  # 16 each, x2 watermark
    assert -(-64 // tp_two.ranks) == 32  # serve.py's pool check: the group's even share
    assert serve_layout(ns(tensor_parallel_size=2), {}).ranks == 1  # a group started by hand
    assert serve_layout(ns(tensor_parallel_size=2), {"TND_SERVE_LAYOUT": "tp"}).ranks == 1
    assert serve_layout(ns(tensor_parallel_size=2), {"TND_SERVE_LAYOUT": "tp", "TND_SERVE_RANKS": "3"}).ranks == 3
    assert rank_sessions(512, rep)[0] == 256 and rank_sessions(512, ServeLayout("single", 1, ""))[0] == 512
    assert rank_sessions(0, rep) == (0, "")

    def pick(layout, env, **kw):
        return {d.name: d for d in layout_env_decisions(layout, env, **kw)}

    ep = ServeLayout("ep", 4, "")
    one = ServeLayout("single", 1, "")
    d = pick(rep, {}, gpu="b300", model="deepseek_v4")
    assert d["TND_EARLY_COLLECT"].value == "1"
    assert "measured on 4x B300 replicas" in d["TND_EARLY_COLLECT"].reason
    b200 = pick(rep, {}, gpu="b200", model="deepseek_v4")["TND_EARLY_COLLECT"]
    assert b200.value == "0" and "off until measured" in b200.reason
    assert "convoy" in pick(ep, {})["TND_EARLY_COLLECT"].reason
    assert "off until measured on one GPU" in pick(one, {})["TND_EARLY_COLLECT"].reason
    # The evidence trail is logged only with TND_AUTOCONFIG_EVIDENCE=1.
    assert not any("evidence:" in x.reason or "pending measurement" in x.reason
                   for x in pick(rep, {}, gpu="b200").values())
    trail_rules = {"X": (EnvRule("1", "why", pending="the next arm", evidence="the run"),)}
    assert pick(one, {}, rules=trail_rules)["X"].reason == "why"
    why = pick(one, {"TND_AUTOCONFIG_EVIDENCE": "1"}, rules=trail_rules)["X"].reason
    assert why.startswith("why; evidence: the run; pending measurement") and why.endswith(": the next arm")
    assert {x.value for x in pick(ep, {}).values() if x.name == "TND_KV_HOST_PIN_POLICY"} == {"start"}
    # An operator's value wins, is not overwritten, and says so.
    env = {"TND_EARLY_COLLECT": "1"}
    lines = []
    out = {x.name: x for x in apply_layout_env(rep, env, gpu="b300", log=lines.append)}
    assert env["TND_EARLY_COLLECT"] == "1" and out["TND_EARLY_COLLECT"].operator
    assert env["TND_KV_HOST_PIN_POLICY"] == "start" and env["TND_RELEASE_REUSE_CACHE"] == "1"
    assert len(lines) == len(out) and all(s.startswith("auto-config: TND_") for s in lines)
    # Flipping replicas on B300 is one row; B200 and EP keep theirs.
    rules = {"TND_EARLY_COLLECT": (EnvRule("1", "measured", layouts=("replicas",), gpus=("b300",)),
                                   EnvRule("0", "default"))}
    assert pick(rep, {}, gpu="b300", rules=rules)["TND_EARLY_COLLECT"].value == "1"
    assert pick(rep, {}, gpu="b200", rules=rules)["TND_EARLY_COLLECT"].value == "0"
    assert pick(ep, {}, gpu="b300", rules=rules)["TND_EARLY_COLLECT"].value == "0"


def test_early_collect_is_on_for_b300_replicas_with_and_without_mtp():
    """Replicas on B300: early collect is on without MTP (the 2026-11-24 arms) and, by the
    engineer's decision of 2026-11-26, with ``--mtp-speculative`` too; the reason then names the
    pair as UNMEASURED on a GPU and the owed cell as pending. An operator's value still wins
    (``TND_EARLY_COLLECT=0`` is the A/B switch) and is logged as operator-set."""
    from tnd.layout_config import ServeLayout, apply_layout_env, layout_env_decisions
    rep = ServeLayout("replicas", 4, "")

    def early(env, mtp):
        return {d.name: d for d in layout_env_decisions(
            rep, env, gpu="b300", model="deepseek_v4", mtp=mtp)}["TND_EARLY_COLLECT"]

    assert early({}, mtp=False).value == "1"
    under = early({}, mtp=True)
    assert under.value == "1" and not under.operator
    assert "UNMEASURED on a GPU as a pair" in under.reason
    # the other layouts and GPUs keep their rows under MTP
    b200 = layout_env_decisions(rep, {}, gpu="b200", mtp=True)
    assert {d.value for d in b200 if d.name == "TND_EARLY_COLLECT"} == {"0"}
    # the operator's value wins under MTP, is not overwritten, and the line says so
    env, lines = {"TND_EARLY_COLLECT": "0"}, []
    out = {d.name: d for d in apply_layout_env(rep, env, gpu="b300", model="deepseek_v4",
                                               mtp=True, log=lines.append)}
    assert out["TND_EARLY_COLLECT"].operator and env["TND_EARLY_COLLECT"] == "0"
    line = next(s for s in lines if s.startswith("auto-config: TND_EARLY_COLLECT"))
    assert "operator-set" in line and line.endswith("b300, deepseek_v4, MTP)")
    # the table decision, as the server logs it
    env, lines = {}, []
    apply_layout_env(rep, env, gpu="b300", model="deepseek_v4", mtp=True, log=lines.append)
    assert env["TND_EARLY_COLLECT"] == "1"
    print(next(s for s in lines if s.startswith("auto-config: TND_EARLY_COLLECT")))


def test_apply_layout_settings_reads_mtp_from_the_arguments():
    """`serve.apply_layout_settings` passes ``--mtp-speculative`` to the table."""
    from tnd.serve import apply_layout_settings
    base = {"TND_SERVE_LAYOUT": "replicas", "TND_SERVE_RANKS": "4", "TND_SERVE_GPU_FAMILY": "b300"}
    for mtp, want in ((False, "1"), (True, "1")):
        env = dict(base)
        apply_layout_settings(argparse.Namespace(expert_parallel_size=1, tensor_parallel_size=1,
                                                 model="", mtp_speculative=mtp),
                              env, device_name="", raw_config={})
        assert env["TND_EARLY_COLLECT"] == want, mtp


def test_the_row_ceiling_follows_the_router_seats(flash, caplog):
    """`TND_ROUTER_SEATS=1` places a new conversation by the rank's free seats, so the row
    ceiling is the process's seat budget ``min(S, seats + host_seats)``, not the re-pin
    watermark's ``2 x ceil(S / ranks)`` share. The convoy pad row stays on top of the budget,
    every count lands on a decode-graph bucket, and seats off keeps today's formula. Before,
    a rank sized for the watermark share whether or not the router could ever send it that
    many conversations."""
    from tnd.layout_config import ServeLayout, rank_sessions, seat_budget
    # One rule, shared with `rank_sessions`.
    assert seat_budget(64, 40, 8) == 48
    assert seat_budget(64, 90, 8) == 64          # the launch's sessions cap the budget
    assert seat_budget(64, 0) == 0               # no seat number: no budget, keep the watermark
    assert rank_sessions(64, ServeLayout("replicas", 4, ""), seats=40, host_seats=8)[0] == 48

    # Seats off: today's formula, 64 over 4 ranks = 16, x2 watermark = 32 (a bucket).
    off, off_why = serve._session_rows_ceiling(
        _args(expected_sessions=64), 128, 4, seq_cap_tokens=8192, on_bucket=True, convoy=False)
    assert off == 32 and "re-pin watermark" in off_why
    # Seats on: 40 seats + 8 host seats = 48 -> the smallest bucket that holds it.
    on, on_why = serve._session_rows_ceiling(
        _args(expected_sessions=64), 128, 4, seq_cap_tokens=8192, on_bucket=True, convoy=False,
        seats=40, host_seats=8)
    assert on == 64 and "40 seats + 8 host seats hold 48" in on_why
    # A budget already on a bucket stays there (no rounding up to the next rung).
    exact, _ = serve._session_rows_ceiling(
        _args(expected_sessions=64), 128, 4, seq_cap_tokens=8192, on_bucket=True, convoy=False,
        seats=16)
    assert exact == 16
    # The convoy pad rows are added on top of the budget: 8 x 2 = 16, + 1 pad row (8192
    # tokens over one 8192-token row) = 17 -> the 32 bucket.
    convoy, convoy_why = serve._session_rows_ceiling(
        _args(expected_sessions=32, max_num_batched_tokens=8192), 128, 4,
        seq_cap_tokens=8192, on_bucket=True, convoy=True)
    assert convoy == 32 and "1 convoy pad row" in convoy_why
    seats_convoy, seats_convoy_why = serve._session_rows_ceiling(
        _args(expected_sessions=64, max_num_batched_tokens=8192), 128, 4,
        seq_cap_tokens=8192, on_bucket=True, convoy=True, seats=32)
    assert seats_convoy == 64 and "1 convoy pad row" in seats_convoy_why
    # A row count no bucket holds is a failure, not a silent clamp.
    with pytest.raises(ValueError, match="fit no decode-graph bucket"):
        serve._session_rows_ceiling(_args(expected_sessions=512), 200, 1,
                                    seq_cap_tokens=8192, on_bucket=True, convoy=False)

    # Wired through auto-config: a replica copy's rows stop at the watermark share with seats
    # off and follow the seat budget with seats on (never below the old share, still a bucket).
    assert _auto(flash, "rep4_b300", expected_sessions=64).max_num_seqs == 32
    flash.setenv("TND_ROUTER_SEATS", "1")
    with caplog.at_level(logging.INFO, logger="tnd.serve"):
        on_rows = _auto(flash, "rep4_b300", expected_sessions=64).max_num_seqs
    assert on_rows in (32, 64) and on_rows >= 32, on_rows
    assert any("the router's seat budget" in r.getMessage() for r in caplog.records)

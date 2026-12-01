"""`--kv-fit-cap`, `--kv-fit-cap-linger-steps`, `--lpm-age-steps`, `--lpm-hold` reach the C++ ServeLoop
as TND_KV_FIT_CAP, TND_KV_FIT_CAP_LINGER, TND_LPM_AGE_STEPS, TND_LPM_HOLD (CPU only, no torch).

    PYTHONPATH=python python3 -m pytest tests/test_serve_kv_admission.py -v
"""
import pytest

serve = pytest.importorskip("tnd.serve")


def _parse(*flags):
    return serve.build_arg_parser().parse_args(["--model", "m", *flags])


AUTO_ON = {"TND_LPM_SCHEDULING": "1", "TND_KV_FIT_CAP": "1", "TND_KV_FIT_CAP_LINGER": "1"}
AUTO_OFF = {"TND_LPM_SCHEDULING": "0", "TND_KV_FIT_CAP": "0", "TND_KV_FIT_CAP_LINGER": "0"}


def test_default_with_prefix_caching_is_lpm_fit_cap_linger_1(caplog):
    env = {}
    with caplog.at_level("INFO", logger=serve.logger.name):
        serve.publish_kv_admission(_parse(), env)
    assert env == AUTO_ON
    assert "auto-config: KV admission = LPM + fit cap + linger 1" in caplog.text


def test_default_with_prefix_caching_explicitly_on():
    env = {}
    serve.publish_kv_admission(_parse("--prefix-caching"), env)
    assert env == AUTO_ON


def test_default_without_prefix_caching_is_all_off():
    env = {}
    serve.publish_kv_admission(_parse("--no-prefix-caching"), env)
    assert env == AUTO_OFF


def test_each_flag_overrides_the_default(caplog):
    env = {}
    with caplog.at_level("INFO", logger=serve.logger.name):
        serve.publish_kv_admission(_parse("--no-lpm-scheduling"), env)
    assert env == {**AUTO_ON, "TND_LPM_SCHEDULING": "0"}
    assert "overridden by the operator: TND_LPM_SCHEDULING=0" in caplog.text
    env = {}
    serve.publish_kv_admission(_parse("--no-kv-fit-cap"), env)
    assert env == {**AUTO_ON, "TND_KV_FIT_CAP": "0", "TND_KV_FIT_CAP_LINGER": "0"}
    env = {}
    serve.publish_kv_admission(_parse("--kv-fit-cap-linger-steps", "0"), env)
    assert env == {**AUTO_ON, "TND_KV_FIT_CAP_LINGER": "0"}


def test_operator_env_overrides_the_default():
    env = {"TND_LPM_SCHEDULING": "0", "TND_KV_FIT_CAP": "0"}
    serve.publish_kv_admission(_parse(), env)
    assert env == AUTO_OFF
    env = {"TND_KV_FIT_CAP_LINGER": "0"}
    serve.publish_kv_admission(_parse(), env)
    assert env == {**AUTO_ON, "TND_KV_FIT_CAP_LINGER": "0"}


@pytest.mark.parametrize("flags,env_in", [
    (("--tensor-parallel-size", "2"), {}),
    (("--expert-parallel-size", "2"), {}),
    ((), {"TND_TP_WORLD_SIZE": "4"}),
    ((), {"TND_EP_WORLD_SIZE": "8"}),
])
def test_tp_and_ep_are_left_alone(flags, env_in, caplog, monkeypatch):
    # The parallel-size argparse types may check visible GPUs; only the parsed
    # value matters here.
    args = _parse()
    if flags:
        setattr(args, flags[0].lstrip("-").replace("-", "_"), int(flags[1]))
    env = dict(env_in)
    with caplog.at_level("INFO", logger=serve.logger.name):
        serve.publish_kv_admission(args, env)
    assert env == env_in, "auto-config writes nothing under TP/EP"
    assert "auto-config: KV admission left as set" in caplog.text
    assert "not measured" in caplog.text


def test_ep_world_1_is_one_engine():
    env = {"TND_EP_WORLD_SIZE": "1"}
    serve.publish_kv_admission(_parse(), env)
    assert env == {"TND_EP_WORLD_SIZE": "1", **AUTO_ON}


def test_fit_cap_with_linger():
    env = {}
    serve.publish_kv_admission(_parse("--kv-fit-cap", "--kv-fit-cap-linger-steps", "32"), env)
    assert env == {**AUTO_ON, "TND_KV_FIT_CAP_LINGER": "32"}


def test_no_fit_cap_overrides_the_env():
    env = {"TND_KV_FIT_CAP": "1"}
    serve.publish_kv_admission(_parse("--no-kv-fit-cap"), env)
    assert env["TND_KV_FIT_CAP"] == "0"


def test_age_and_hold_with_lpm():
    env = {"TND_LPM_SCHEDULING": "1"}
    serve.publish_kv_admission(_parse("--lpm-age-steps", "512", "--lpm-hold"), env)
    assert env["TND_LPM_AGE_STEPS"] == "512"
    assert env["TND_LPM_HOLD"] == "1"


def test_age_and_hold_ride_on_the_default_lpm():
    env = {}
    serve.publish_kv_admission(_parse("--lpm-age-steps", "512", "--lpm-hold"), env)
    assert env["TND_LPM_SCHEDULING"] == "1"
    assert env["TND_LPM_AGE_STEPS"] == "512"


def test_age_and_hold_without_lpm_are_refused():
    # Default LPM is on with prefix caching, so the refusal needs LPM turned off.
    with pytest.raises(SystemExit, match="add --lpm-scheduling"):
        serve.publish_kv_admission(_parse("--no-lpm-scheduling", "--lpm-age-steps", "512"), {})
    with pytest.raises(SystemExit, match="add --lpm-scheduling"):
        serve.publish_kv_admission(_parse("--no-lpm-scheduling", "--lpm-hold"), {})


def test_linger_without_the_cap_is_refused():
    with pytest.raises(SystemExit, match="add --kv-fit-cap"):
        serve.publish_kv_admission(
            _parse("--no-kv-fit-cap", "--kv-fit-cap-linger-steps", "8"), {})


def test_linger_and_hold_without_prefix_caching_are_refused():
    with pytest.raises(SystemExit, match="--no-prefix-caching"):
        serve.publish_kv_admission(
            _parse("--kv-fit-cap", "--kv-fit-cap-linger-steps", "8", "--no-prefix-caching"), {})
    with pytest.raises(SystemExit, match="--no-prefix-caching"):
        serve.publish_kv_admission(_parse("--lpm-hold", "--no-prefix-caching"),
                                   {"TND_LPM_SCHEDULING": "1"})


def test_negative_steps_are_refused():
    with pytest.raises(SystemExit, match=">= 0"):
        serve.publish_kv_admission(_parse("--lpm-age-steps", "-1"), {"TND_LPM_SCHEDULING": "1"})

def test_a_convoy_of_one_is_not_a_single_engine():
    """TND_EP_WORLD_SIZE=1 alone is one engine; with TND_EP_WORLD1=1 the EP convoy
    attaches, and the C++ ServeLoop leaves the default off: Python must agree."""
    import types
    from tnd.serve import kv_admission_layout_reason
    args = types.SimpleNamespace(tensor_parallel_size=1, expert_parallel_size=1)
    assert kv_admission_layout_reason(args, {"TND_EP_WORLD_SIZE": "1"}) is None
    why = kv_admission_layout_reason(args, {"TND_EP_WORLD_SIZE": "1", "TND_EP_WORLD1": "1"})
    assert why is not None and "convoy" in why


#: F3.2: the KV admission switches the EP rows carry, off, until F8.3 arms them.
KV_ADMISSION_EP_OFF = ("TND_LPM_SCHEDULING", "TND_KV_FIT_CAP", "TND_KV_FIT_CAP_LINGER",
                       "TND_KV_STAY_SET", "TND_LPM_HOLD")


def test_ep_rows_carry_the_admission_switches_off_and_one_gpu_carries_none():
    """F3.2: under EP the layout table exports each KV admission switch as "0" -- present and
    off -- so F8.3's `tnd_ep_kvadm` arm flips rows and not code; one GPU, a replica copy and TP
    decide through `resolve_kv_admission_auto` and carry none of these rows."""
    from tnd.layout_config import LAYOUT_ENV_RULES, ServeLayout, apply_layout_env
    from tnd.layout_config import layout_env_decisions
    ep = ServeLayout("ep", 4, "")
    env, lines = {}, []
    out = {d.name: d for d in apply_layout_env(ep, env, gpu="b200", model="deepseek_v4",
                                               log=lines.append)}
    for name in KV_ADMISSION_EP_OFF:
        assert name in LAYOUT_ENV_RULES, f"{name} has no row"
        assert env[name] == "0", name
        assert out[name].value == "0" and not out[name].operator, name
        assert "F8.3" in out[name].reason, name
        line = next(s for s in lines if s.startswith(f"auto-config: {name} ="))
        assert line.startswith(f"auto-config: {name} = 0 (")
        assert line.endswith("b200, deepseek_v4)")
    # publish_kv_admission adds nothing under EP: the table's values are what the ServeLoop reads.
    args = _parse()
    args.expert_parallel_size = 4
    serve.publish_kv_admission(args, env)
    for name in KV_ADMISSION_EP_OFF:
        assert env[name] == "0", name
    # An operator's value wins over the row and is logged as operator-set.
    env = {"TND_KV_STAY_SET": "1"}
    out = {d.name: d for d in apply_layout_env(ep, env, log=lambda _s: None)}
    assert env["TND_KV_STAY_SET"] == "1" and out["TND_KV_STAY_SET"].operator
    # No single-engine layout carries them: one GPU, a replica copy, tensor parallelism.
    for layout in (ServeLayout("single", 1, ""), ServeLayout("replicas", 4, ""),
                   ServeLayout("tp", 1, "")):
        picked = {d.name for d in layout_env_decisions(layout, {}, gpu="b200",
                                                       model="deepseek_v4")}
        assert picked.isdisjoint(KV_ADMISSION_EP_OFF), layout.kind
        env = {}
        apply_layout_env(layout, env, gpu="b200", model="deepseek_v4", log=lambda _s: None)
        assert set(env).isdisjoint(KV_ADMISSION_EP_OFF), layout.kind


def test_b300_ep_rows_turn_the_fit_cap_and_stay_set_on():
    """F8.3 treatment arm: on B300 under EP the fit cap and the stay set are on, each row naming
    the c512 runs it rests on; B200 under EP keeps both off."""
    from tnd.layout_config import ServeLayout, apply_layout_env
    ep = ServeLayout("ep", 2, "")
    env = {}
    out = {d.name: d for d in apply_layout_env(ep, env, gpu="b300", model="deepseek_v4",
                                               log=lambda _s: None)}
    assert env["TND_KV_FIT_CAP"] == "1" and env["TND_KV_STAY_SET"] == "1"
    assert "20261128221602" in out["TND_KV_FIT_CAP"].reason
    assert env["TND_LPM_SCHEDULING"] == "0" and env["TND_LPM_HOLD"] == "0"
    env = {}
    apply_layout_env(ep, env, gpu="b200", model="deepseek_v4", log=lambda _s: None)
    assert env["TND_KV_FIT_CAP"] == "0" and env["TND_KV_STAY_SET"] == "0"

def test_in_process_engine_takes_the_stay_set_with_the_fit_cap():
    """PagedAttentionEngine: the stay set follows LPM + fit cap;
    SchedulerConfig.kv_stay_set=False is the off arm."""
    tnd = pytest.importorskip("tnd")
    EngineConfig, PagedAttentionEngine = tnd.EngineConfig, getattr(tnd, "PagedAttentionEngine", None)
    if PagedAttentionEngine is None:
        pytest.skip("no _paged_core build")
    on = PagedAttentionEngine(EngineConfig())
    assert on.kv_admission[0] and on.kv_admission[1]
    assert on._core.kv_stay_set()
    cfg = EngineConfig()
    cfg.scheduler.kv_stay_set = False
    assert not PagedAttentionEngine(cfg)._core.kv_stay_set()
    cfg = EngineConfig()
    cfg.scheduler.kv_fit_cap = False
    assert not PagedAttentionEngine(cfg)._core.kv_stay_set(), "no fit cap, no stay set"

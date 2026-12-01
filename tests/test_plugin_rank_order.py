"""The rank opens a configured model source before it reads the model.

CPU only. The plugin host is the C++ code in a build tree's libtnd_paged_core.so; the
fixture plugins are tests/plugins/fixture_plugin.c built beside it. Both come from
`cmake --build <dir> --target tnd_paged_core tnd_fx_ms_ok tnd_fx_ms_deny`
(TND_TEST_BUILD_DIR, default build-core/).
"""
import ctypes
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import _plugins  # noqa: E402
from tnd import serve  # noqa: E402

_BUILD = os.environ.get("TND_TEST_BUILD_DIR",
                        os.path.join(os.path.dirname(__file__), "..", "build-core"))
_CORE = os.path.join(_BUILD, "libtnd_paged_core.so")
_FX = os.path.join(_BUILD, "test_plugins")

pytestmark = pytest.mark.skipif(
    not (os.path.isfile(_CORE) and os.path.isfile(os.path.join(_FX, "libtnd_fx_ms_ok.so"))),
    reason="needs a build tree with libtnd_paged_core.so and the fixture plugins")


@pytest.fixture
def host(monkeypatch):
    lib = _plugins.bind(ctypes.CDLL(os.path.abspath(_CORE)))
    lib.tnd_ph_reset_for_test()
    monkeypatch.setattr(_plugins, "_lib", lib)
    monkeypatch.delenv("TND_PLUGIN_CONFIG", raising=False)
    yield lib
    lib.tnd_ph_reset_for_test()


@pytest.fixture
def model_dir():
    # Under the build tree, not /tmp: the loader refuses a plugin whose real parents
    # anyone can write, and the fixture plugins live beside this directory.
    d = os.path.join(os.path.abspath(_FX), f"rank-order-{os.getpid()}")
    os.makedirs(d, mode=0o700, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}, f)
    return d


def _config(tmp_dir, mode, root=None):
    entry = {"name": "fx", "path": os.path.join(os.path.abspath(_FX), f"libtnd_fx_{mode}.so"),
             "kinds": ["model_source"]}
    if root:
        entry["config"] = {"root": root}
    p = os.path.join(tmp_dir, f"plugins-{mode}.json")
    with open(p, "w") as f:
        json.dump({"version": 1, "plugins": [entry]}, f)
    return p


def test_no_config_touches_nothing(monkeypatch):
    monkeypatch.delenv("TND_PLUGIN_CONFIG", raising=False)
    monkeypatch.setattr(_plugins, "library", lambda: pytest.fail("loaded the core with no config"))
    guard = []
    args = types.SimpleNamespace(model="org/m", model_revision=None, plugin_config="")
    _plugins.start(args, preload_guard=lambda: guard.append(1))
    assert args.model == "org/m" and args.model_uri == "org/m"
    assert guard == [], "the libstdc++ guard keeps its old place when no plugin is configured"


def test_a_model_source_root_replaces_the_model(host, model_dir):
    cfg = _config(model_dir, "ms_ok", root=model_dir)
    guard = []
    args = types.SimpleNamespace(model="org/secret", model_revision="abc123", plugin_config=cfg)
    # The plugin's own count of calls into it (fixture_plugin.c fx_call_count). This handle
    # is the one the host's dlopen returns, so both read one counter; it outlives the host's
    # reset, hence the difference.
    fx_calls = ctypes.CDLL(os.path.join(os.path.abspath(_FX), "libtnd_fx_ms_ok.so")).fx_call_count
    fx_calls.restype = ctypes.c_ulong
    before = fx_calls()
    _plugins.start(args, preload_guard=lambda: guard.append(1))
    assert guard == [1]
    # P14: the rank calls no provider itself. Its one provider call, MODEL_SOURCE open, is
    # made and counted by the host in tnd_ph_model_open; the host's count equals the plugin's.
    assert fx_calls() - before == 1
    assert host.tnd_ph_counter(_plugins.COUNT_PROVIDER_CALLS) == fx_calls() - before
    assert args.model == model_dir and args.model_revision is None
    assert args.model_uri == "org/secret" and args.model_revision_uri == "abc123"


def test_a_refusing_model_source_stops_the_rank(host, model_dir):
    args = types.SimpleNamespace(model="org/secret", model_revision=None,
                                 plugin_config=_config(model_dir, "ms_deny"))
    with pytest.raises(SystemExit) as e:
        _plugins.start(args)
    assert e.value.code == 2


def test_an_events_provider_with_a_drain_period_of_zero_is_refused_on_the_rank(host, model_dir, caplog):
    """tnd-serve does not open an EVENTS-only plugin (PluginLauncher.AnEventsOnlyPluginIsLeftToTheRank),
    so the rank is where the host's P19 refusal shows: the rank logs it and serves with the builtin."""
    if not os.path.isfile(os.path.join(_FX, "libtnd_fx_ev_no_period.so")):
        pytest.skip("needs the tnd_fx_ev_no_period fixture plugin")
    entry = {"name": "fx", "path": os.path.join(os.path.abspath(_FX), "libtnd_fx_ev_no_period.so"),
             "kinds": ["events"]}
    cfg = os.path.join(model_dir, "plugins-ev.json")
    with open(cfg, "w") as f:
        json.dump({"version": 1, "plugins": [entry]}, f)
    args = types.SimpleNamespace(model="org/m", model_revision=None, plugin_config=cfg)
    with caplog.at_level("INFO", logger="tnd.serve"):
        _plugins.start(args)
    assert "drain_period_steps 0" in caplog.text
    assert "provider events = builtin.events" in caplog.text
    assert args.model == "org/m" and args.model_uri == "org/m"
    assert host.tnd_ph_counter(_plugins.COUNT_PROVIDER_CALLS) == 0


def test_main_opens_the_source_before_any_read_of_the_model(host, model_dir, monkeypatch):
    """Drive tnd.serve.main to the engine hand-off: nothing reads the model by its name,
    and _serve_tnd receives the root, with the name kept for identity."""
    cfg = _config(model_dir, "ms_ok", root=model_dir)
    monkeypatch.setenv("TND_AUTOCONFIG_CHILD", "1")  # a rank tnd-serve started
    events = []

    def by_name(fn):
        def spy(*a, **k):
            if "org/secret" in [str(x) for x in a] + [str(v) for v in k.values()]:
                events.append(("read-by-name", fn))
            raise RuntimeError("no hub on this machine")
        return spy

    # A stand-in hub: any read through it before the hand-off is recorded.
    hub = types.ModuleType("huggingface_hub")
    for fn in ("hf_hub_download", "snapshot_download"):
        setattr(hub, fn, by_name(fn))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    real_start = _plugins.start
    monkeypatch.setattr(_plugins, "start",
                        lambda a, **k: (events.append(("open", a.model)), real_start(a, **k))[1])
    monkeypatch.setattr(serve, "_libstdcxx_preload_guard", lambda: None)
    monkeypatch.setattr(serve, "_ep_nccl_preload_guard", lambda: None)
    monkeypatch.setattr(serve, "apply_cpu_affinity", lambda *_: None)

    class Handed(Exception):
        pass

    def fake_serve(args):
        events.append(("serve", args.model, args.model_uri))
        raise Handed

    monkeypatch.setattr(serve, "_serve_tnd", fake_serve)
    with pytest.raises(Handed):
        serve.main(["--model", "org/secret", "--plugin-config", cfg, "--device", "cpu"])
    assert events[0] == ("open", "org/secret"), events
    assert ("read-by-name", "hf_hub_download") not in events, events
    assert events[-1] == ("serve", model_dir, "org/secret"), events


def test_the_parser_takes_the_flag():
    args = serve.build_arg_parser().parse_args(["--model", "m", "--plugin-config", "/x.json"])
    assert args.plugin_config == "/x.json"
    assert serve.build_arg_parser().parse_args(["--model", "m"]).plugin_config == ""

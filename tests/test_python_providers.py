"""The Python provider registry (python/tnd/providers.py).

Done when: a test registers a stand-in module, and the open fallback runs without it.
Gate: a test package with a tnd.providers entry point that the plugin configuration
does not name is refused and listed; a named one loads.
Each test uses its own Registry, so the process-wide one stays untouched.
"""
import json
import logging
import os
import pathlib
import shutil
import sys
import tempfile
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import providers as P  # noqa: E402

SLOT = P.Slot(name="test.quantiser", version=1, open_module="tnd_test_open_quantiser",
              required=("quantise", "calibrate"))


@pytest.fixture
def reg(monkeypatch):
    open_mod = types.ModuleType("tnd_test_open_quantiser")
    open_mod.quantise = lambda x: ("open", x)
    open_mod.calibrate = lambda: "open"
    monkeypatch.setitem(sys.modules, "tnd_test_open_quantiser", open_mod)
    monkeypatch.setattr(P.importlib.metadata, "entry_points", lambda group: [])
    monkeypatch.delenv(P.PLUGIN_CONFIG_ENV, raising=False)
    r = P.Registry()
    r.declare_slot(SLOT)
    return r


def stand_in(**names):
    m = types.ModuleType("tnd_test_pro_quantiser")
    for k, v in names.items():
        setattr(m, k, v)
    return m


def test_a_registered_stand_in_replaces_the_open_module(reg):
    pro = stand_in(quantise=lambda x: ("pro", x), calibrate=lambda: "pro")
    reg.offer("test.quantiser", pro, name="acme.quantiser", version=1)
    assert reg.resolve("test.quantiser").quantise(3) == ("pro", 3)
    assert reg.table() == [
        "python providers: none configured (no --plugin-config, TND_PLUGIN_CONFIG unset); "
        "no distribution is named",
        "python provider test.quantiser = acme.quantiser -- provider from caller"]


def test_without_a_provider_the_open_module_runs(reg):
    assert reg.resolve("test.quantiser").quantise(3) == ("open", 3)
    assert "open.test.quantiser -- open module tnd_test_open_quantiser" in reg.table()[1]


@pytest.mark.parametrize("pro,why", [
    (stand_in(quantise=lambda x: x, calibrate=lambda: 0), "interface version 2, this engine reads 1"),
    (stand_in(quantise=lambda x: x), "missing calibrate"),
])
def test_a_provider_that_does_not_match_falls_back_and_says_why(reg, pro, why):
    version = 2 if "version" in why else 1
    reg.offer("test.quantiser", pro, name="acme.quantiser", version=version)
    assert reg.resolve("test.quantiser").quantise(3) == ("open", 3)
    assert why in reg.table()[1]


@pytest.fixture
def cfg_dir():
    """A directory the loading rule accepts: it and every parent are owned by root or this user
    and have no group or world write. pytest's tmp_path sits under /tmp, which is world-writable,
    so a configuration there is refused (as the C host refuses it)."""
    reasons = []
    for base in (pathlib.Path(__file__).resolve().parents[1], pathlib.Path.home()):
        d = pathlib.Path(tempfile.mkdtemp(prefix=".tnd-test-plugin-config-", dir=base))  # 0700
        try:
            P._real_path_check(write_text(d / "probe.json", "{}"))
        except Exception as e:  # noqa: BLE001
            reasons.append(str(e))
            shutil.rmtree(d)
            continue
        yield d
        shutil.rmtree(d)
        return
    pytest.fail("no directory here passes the plugin loading rule: " + "; ".join(reasons))


def write_text(path, text):
    path.write_text(text)
    path.chmod(0o600)
    return str(path)


def write_config(cfg_dir, plugins):
    return write_text(cfg_dir / "plugins.json", json.dumps({"version": 1, "plugins": plugins}))


def entry(dist, **more):
    """One plugin entry in the C host's shape (csrc/plugin_host/config.cpp), naming ``dist``."""
    return {"name": dist, "path": f"/opt/tnd/plugins/libtnd-plugin-{dist}.so", "kinds": ["kernels"],
            "config": {P.PYTHON_DISTRIBUTION_KEY: dist}, **more}


def install(root, monkeypatch, dist, module, body, site="site"):
    """Install a test package the way pip leaves one: a module and a ``.dist-info`` directory
    whose ``entry_points.txt`` puts ``module:register`` in the ``tnd.providers`` group. ``root``
    is ``cfg_dir`` for a package that must pass the path rule: pytest's tmp_path does not."""
    site = root / site
    site.mkdir(mode=0o755, exist_ok=True)
    (site / f"{module}.py").write_text(body)
    info = site / f"{dist.replace('-', '_')}-1.0.dist-info"
    info.mkdir(mode=0o755)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[{P.ENTRY_POINT_GROUP}]\n{module} = {module}:register\n")
    for p in (site, info, site / f"{module}.py", info / "METADATA", info / "entry_points.txt"):
        p.chmod(0o755 if p.is_dir() else 0o644)  # whatever the umask is
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, module, raising=False)


PRO_BODY = """
import types
pro = types.SimpleNamespace(quantise=lambda x: ("{tag}", x), calibrate=lambda: "{tag}")
def register(registry):
    registry.offer("test.quantiser", pro, name="{tag}.quantiser", version=1)
"""


@pytest.fixture
def real_reg(monkeypatch):
    """A registry that reads the real package index (the installed test packages)."""
    open_mod = types.ModuleType("tnd_test_open_quantiser")
    open_mod.quantise = lambda x: ("open", x)
    open_mod.calibrate = lambda: "open"
    monkeypatch.setitem(sys.modules, "tnd_test_open_quantiser", open_mod)
    monkeypatch.delenv(P.PLUGIN_CONFIG_ENV, raising=False)

    def make(config_path=None):
        r = P.Registry(config_path)
        r.declare_slot(SLOT)
        return r
    return make


def test_an_unnamed_package_is_refused_and_listed_and_a_named_one_loads(
        tmp_path, cfg_dir, monkeypatch, real_reg, caplog):
    """The named-distribution gate, with two installed test packages."""
    install(cfg_dir, monkeypatch, "acme-tnd", "tnd_test_acme", PRO_BODY.format(tag="acme"))
    install(tmp_path, monkeypatch, "rogue-tnd", "tnd_test_rogue", PRO_BODY.format(tag="rogue"))
    # The configuration spells the name as a person would; pip's comparison rule applies.
    reg = real_reg(write_config(cfg_dir, [entry("Acme_TND")]))
    with caplog.at_level(logging.WARNING, logger=P.logger.name):
        assert reg.resolve("test.quantiser").quantise(1) == ("acme", 1)
    assert "tnd_test_rogue" not in sys.modules, "a refused entry point must not be imported"
    table = reg.table()
    assert table[0].endswith("names acme-tnd")
    assert "acme.quantiser -- provider from entry point tnd_test_acme" in table[1]
    refused = [line for line in table if "tnd_test_rogue" in line]
    assert len(refused) == 1 and "entry point refused" in refused[0]
    assert "from distribution rogue-tnd 1.0" in refused[0]
    assert "the plugin configuration does not name this distribution" in refused[0]
    assert any(r.levelno == logging.WARNING and "tnd_test_rogue" in r.getMessage()
               for r in caplog.records), "the refusal is a warning, not an info line"
    assert not any("has no installed" in line for line in table)


def test_a_named_distribution_that_is_not_installed_is_said_so(cfg_dir, real_reg, caplog):
    """The pro wheel is missing from this interpreter, or its name is misspelled in the file."""
    reg = real_reg(write_config(cfg_dir, [entry("absent-tnd")]))
    with caplog.at_level(logging.WARNING, logger=P.logger.name):
        assert reg.resolve("test.quantiser").quantise(1) == ("open", 1)
    absent = [line for line in reg.table() if "named distribution absent-tnd has no installed" in line]
    assert len(absent) == 1
    assert any(r.levelno == logging.WARNING and "absent-tnd has no installed" in r.getMessage()
               for r in caplog.records)


def test_a_named_name_in_a_directory_others_can_write_is_refused(
        tmp_path, cfg_dir, monkeypatch, real_reg):
    """A world-writable directory on sys.path declares the named name. The name matches, the
    files fail the path rule, and the module is never imported. Placed first on sys.path, it
    also hides the real package of that name, so nothing loads and the table says why."""
    install(cfg_dir, monkeypatch, "acme-tnd", "tnd_test_acme", PRO_BODY.format(tag="acme"))
    loose = cfg_dir / "loose"
    loose.mkdir()
    install(loose, monkeypatch, "acme-tnd", "tnd_test_evil", PRO_BODY.format(tag="evil"))
    loose.chmod(0o777)
    reg = real_reg(write_config(cfg_dir, [entry("acme-tnd")]))
    assert reg.resolve("test.quantiser").quantise(1) == ("open", 1)
    assert "tnd_test_evil" not in sys.modules
    refused = [line for line in reg.table() if "entry point refused: tnd_test_evil" in line]
    assert len(refused) == 1 and "is world-writable" in refused[0] and "not imported" in refused[0]
    assert not any("has no installed" in line for line in reg.table())


def dup_enabled(dist):
    """``"enabled": false`` then ``"enabled": true``: json.load alone would keep the second."""
    return ('{"version": 1, "plugins": [{"name": "a", "path": "/p.so", "kinds": ["kernels"], '
            '"enabled": false, "enabled": true, "config": {"python_distribution": "%s"}}]}' % dist)


# Each value is the file's text, given the distribution name. Every one is a file the C host
# refuses (csrc/plugin_host/config.cpp) or one that names nothing.
BAD_FILES = {
    "disabled": lambda d: json.dumps({"version": 1, "plugins": [entry(d, enabled=False)]}),
    "malformed": lambda d: "{not json",
    "deep": lambda d: "[" * 100_000,  # json.load raises RecursionError, not ValueError
    "duplicate_key": dup_enabled,
    "version_true": lambda d: json.dumps({"version": True, "plugins": [entry(d)]}),
    "version_float": lambda d: '{"version": 1.0, "plugins": [%s]}' % json.dumps(entry(d)),
    "unknown_top_key": lambda d: json.dumps({"version": 1, "plugins": [entry(d)], "bogus": 1}),
    "unknown_entry_key": lambda d: json.dumps({"version": 1, "plugins": [entry(d, python=d)]}),
    "enabled_not_bool": lambda d: json.dumps({"version": 1, "plugins": [entry(d, enabled=1)]}),
    "no_kinds": lambda d: json.dumps({"version": 1, "plugins": [entry(d, kinds=[])]}),
    "name_twice": lambda d: json.dumps({"version": 1, "plugins": [entry(d), entry(d)]}),
    "one_bad_entry": lambda d: json.dumps({"version": 1, "plugins": [entry(d), {"name": 3}]}),
}


@pytest.mark.parametrize("config", ["none", "env", "missing", "world_writable", "loose_dir",
                                    *BAD_FILES])
def test_without_a_usable_naming_entry_no_installed_package_loads(
        tmp_path, cfg_dir, monkeypatch, real_reg, config):
    install(cfg_dir, monkeypatch, "acme-tnd", "tnd_test_acme", PRO_BODY.format(tag="acme"))
    flag = None
    if config == "env":  # TND_PLUGIN_CONFIG is read when no flag is given, and it names acme-tnd
        monkeypatch.setenv(P.PLUGIN_CONFIG_ENV, write_config(cfg_dir, [entry("acme-tnd")]))
    elif config == "missing":
        flag = str(cfg_dir / "absent.json")
    elif config == "world_writable":  # a good file that any user could rewrite
        flag = write_config(cfg_dir, [entry("acme-tnd")])
        os.chmod(flag, 0o666)
    elif config == "loose_dir":  # a good file under a directory that fails the rule
        loose = cfg_dir / "loose"
        loose.mkdir()
        loose.chmod(0o777)
        flag = write_config(loose, [entry("acme-tnd")])
    elif config in BAD_FILES:
        flag = write_text(cfg_dir / "plugins.json", BAD_FILES[config]("acme-tnd"))
    reg = real_reg(flag)
    loaded = reg.resolve("test.quantiser").quantise(1)[0]  # never raises (plan Y2)
    assert loaded == ("acme" if config == "env" else "open")
    if config != "env":
        table = reg.table()
        assert "tnd_test_acme" not in sys.modules
        assert any("entry point refused: tnd_test_acme" in line for line in table)
        assert table[0].startswith("python providers: ") and "no distribution" in table[0]
        if config not in ("none", "disabled"):
            assert flag in table[0], "the first line names the file and why it is not used"
        assert reg.table() == table, "a second call reads nothing again and says the same"


def test_the_entry_point_group_is_how_a_wheel_registers(cfg_dir, monkeypatch, real_reg):
    install(cfg_dir, monkeypatch, "acme-tnd", "tnd_test_acme", PRO_BODY.format(tag="pro"))
    reg = real_reg()
    reg.configure(write_config(cfg_dir, [entry("acme-tnd")]))
    assert reg.resolve("test.quantiser").quantise(1) == ("pro", 1)
    assert "entry point tnd_test_acme (tnd_test_acme:register) of acme-tnd" in reg.table()[1]
    with pytest.raises(RuntimeError):
        reg.configure(None)  # the entry points were read once


def test_a_broken_wheel_falls_back_and_keeps_none_of_its_offers(cfg_dir, monkeypatch, real_reg):
    body = PRO_BODY.format(tag="pro") + '    raise ImportError("licence check failed")\n'
    install(cfg_dir, monkeypatch, "acme-tnd", "tnd_test_acme", body)
    reg = real_reg(write_config(cfg_dir, [entry("acme-tnd")]))
    assert reg.resolve("test.quantiser").quantise(1) == ("open", 1)
    assert any("licence check failed" in line for line in reg.table())


def test_names_and_order_are_guarded(reg):
    with pytest.raises(ValueError):
        reg.offer("test.quantiser", object(), name="open.fake", version=1)
    with pytest.raises(ValueError):
        reg.declare_slot(P.Slot(name="test.quantiser", version=2, open_module="x"))
    with pytest.raises(KeyError):
        reg.resolve("test.unknown")
    reg.resolve("test.quantiser")
    with pytest.raises(RuntimeError):
        reg.offer("test.quantiser", object(), name="late.quantiser", version=1)

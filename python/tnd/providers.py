"""The Python provider registry (D46 §3 "Python plug points", memo 1 option A3).

v1 still runs Python for DeepSeek-V4 (D41), so the parts the pro pack keeps closed are Python
modules. This registry is how they plug in without the open code importing anything closed:

* A **slot** names one replaceable module: its name, the version of its interface, the open
  module that runs when nothing replaces it, and the names a replacement must provide.
  Open code declares slots (:func:`declare_slot`) and asks for one (:func:`resolve`).
* A **provider** is any object with those names, usually a compiled module from the pro wheel.
  The pro wheel offers it through the ``tnd.providers`` entry-point group: each entry point is a
  callable ``register(registry)`` that calls ``registry.offer(...)``. Open code never names a
  provider.
* :func:`resolve` picks the first offered provider whose version matches the slot's and that has
  every required name; otherwise it imports the open module. Every refusal is kept with its
  reason and printed by :func:`table`, the Python half of the provider table.
* **Only a distribution the plugin configuration names is loaded** (D46 §3 "Must change
  before the freeze"). The plugin configuration is the one JSON file the C plugin host reads
  (``csrc/plugin_host/config.cpp``): ``--plugin-config``, else ``TND_PLUGIN_CONFIG``. An enabled
  entry of its ``plugins`` array names a Python distribution with the string
  ``config.python_distribution``::

      {"version": 1,
       "plugins": [{"name": "acme", "path": "/opt/tnd/plugins/libtnd-plugin-acme.so",
                    "kinds": ["kernels"], "config": {"python_distribution": "acme-tnd"}}]}

  Every other installed ``tnd.providers`` entry point is **refused without being imported**: it
  gets a warning in the log and a line in :func:`table`. With no configuration no distribution is
  named, so installing a package never changes which module runs.
* **A named distribution is matched by name, then its files get the C host's path rule.** The
  name is the ``Name:`` line of the first ``.dist-info`` on ``sys.path`` that carries it, so a
  name alone is whatever a directory on ``sys.path`` declares. Before an entry point is imported,
  :func:`_distribution_files_check` applies the rule the C host applies to a plugin file
  (``csrc/plugin_host/hygiene.cpp``) to the metadata directory, to its ``entry_points.txt`` and to
  the file of the entry point's module and of each parent package: owner root or the engine's
  user, no group or world write, for the file and every real parent directory. A distribution
  that fails is refused with a table line and is not imported. The rule does not cover what the
  module imports next. It checks no signature and proves nothing about what a named distribution
  does.
* **A named distribution that is not installed is said so**: the table gets a line and the log a
  warning, so a missing or misspelled pro wheel does not read as a configured one.

This mirrors the C plugin host's rule (``csrc/plugin_host``): a provider replaces the open code
only when it loads and matches; otherwise the open code runs and the table says why. No Python
slot is fail-closed: none of them gates what model the engine may read.

Resolve once, at import or model load, and keep the result. Nothing here runs per step.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import stat
import threading
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

#: The entry-point group a provider wheel uses (``[project.entry-points."tnd.providers"]``).
ENTRY_POINT_GROUP = "tnd.providers"

#: The variable the C plugin host reads when no ``--plugin-config`` is given
#: (``csrc/plugin_host/loader.cpp:tnd_ph_config_path``). The Python side reads the same file.
PLUGIN_CONFIG_ENV = "TND_PLUGIN_CONFIG"

#: The key, inside a plugin entry's ``config`` object, that names a Python distribution. It sits
#: there because the C parser refuses any unknown key at the top level or in an entry
#: (``config.cpp:only_keys``) and accepts any string key inside ``config``.
PYTHON_DISTRIBUTION_KEY = "python_distribution"


def plugin_config_path(flag: str | None = None) -> str | None:
    """The plugin configuration's path: ``flag`` (the ``--plugin-config`` value), else
    ``TND_PLUGIN_CONFIG``, else None. The same rule as the C host's ``tnd_ph_config_path``."""
    if flag:
        return flag
    return os.environ.get(PLUGIN_CONFIG_ENV) or None


def _dist_key(name: str) -> str:
    """A distribution name as pip compares it (PEP 503): ``Acme_TND`` and ``acme-tnd`` are one."""
    return re.sub(r"[-_.]+", "-", name).lower()


class _Refused(ValueError):
    """The plugin configuration is one the C host refuses; the message is the reason."""


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """``json.load`` keeps the last of two equal keys, so a second ``"enabled": true`` would hide
    a first ``false``. The C host refuses such a file (``config.cpp``, the parser callback)."""
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise _Refused(f'has the key "{key}" twice in one object')
        out[key] = value
    return out


def _refuse_constant(text: str) -> object:
    raise _Refused(f"has {text}, which is not JSON")  # json.load would accept NaN and Infinity


def _only_keys(obj: dict, allowed: tuple[str, ...], where: str) -> None:
    for key in obj:
        if key not in allowed:
            raise _Refused(f'has the unknown key "{key}" in {where}')


def _owner_and_mode(path: str, is_dir: bool) -> None:
    """The C host's loading rule for one real path (``csrc/plugin_host/hygiene.cpp:owner_and_mode``):
    owned by root or by this process's user, and no group or world write."""
    st = os.stat(path)
    if not (stat.S_ISDIR(st.st_mode) if is_dir else stat.S_ISREG(st.st_mode)):
        raise _Refused(f"{path} is not a {'directory' if is_dir else 'regular file'}")
    if st.st_uid != 0 and st.st_uid != os.geteuid():
        raise _Refused(f"{path} is owned by uid {st.st_uid}; loading rule: owner root or the "
                       f"engine's user")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        who = "world" if st.st_mode & stat.S_IWOTH else "group"
        raise _Refused(f"{path} is {who}-writable (mode {st.st_mode & 0o7777:04o}); loading rule: "
                       f"no group or world write")


def _real_path_check(path: str, is_dir: bool = False) -> str:
    """The real file (or directory, with ``is_dir``) behind ``path`` after the C host's
    ``real_path_check``: every symlink is resolved, then it and each real parent directory up to
    ``/`` pass :func:`_owner_and_mode`. The caller opens the returned path, not ``path``."""
    real = os.path.realpath(path, strict=True)
    _owner_and_mode(real, is_dir=is_dir)
    parent = os.path.dirname(real)
    while True:
        _owner_and_mode(parent, is_dir=True)
        if parent == os.path.dirname(parent):
            return real
        parent = os.path.dirname(parent)


def _distribution_files_check(ep: object, dist: object) -> str:
    """Why the files of entry point ``ep`` of distribution ``dist`` fail the path rule, else "".

    Checked with :func:`_real_path_check`, so each parent directory is checked too:

    * the distribution's metadata directory (``<name>-<version>.dist-info``) and its
      ``entry_points.txt``, the two things that made this entry point carry a named name;
    * the file of the entry point's module, and of each parent package before it. A parent
      package is checked before the next ``find_spec`` call, because that call imports it.

    A distribution with no directory on disk (a zip import) and a module with no file (built-in,
    frozen) are refused: the rule has nothing to check. Nothing is imported from a file that was
    not checked first, and no failure raises out of here."""
    try:
        info = os.fspath(getattr(dist, "_path"))  # importlib.metadata.PathDistribution
        if os.path.isdir(info):
            _real_path_check(info, is_dir=True)
            _real_path_check(os.path.join(info, "entry_points.txt"))
        else:
            _real_path_check(info)  # a one-file .egg-info
        parts = str(getattr(ep, "module")).split(".")
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            spec = importlib.util.find_spec(name)
            if spec is None:
                raise _Refused(f"module {name} is not installed")
            if spec.has_location and spec.origin:
                _real_path_check(spec.origin)
            elif spec.submodule_search_locations:  # a namespace package: directories only
                for d in spec.submodule_search_locations:
                    _real_path_check(d, is_dir=True)
            else:
                raise _Refused(f"module {name} has no file to check (origin {spec.origin})")
        return ""
    except _Refused as e:
        return str(e)[:300]
    except Exception as e:  # noqa: BLE001 -- an unreadable distribution is refused, not fatal
        return f"its files cannot be checked: {type(e).__name__}: {e}"[:300]


def _named(doc: object) -> list[str]:
    """The distributions a parsed configuration names. Raises :class:`_Refused` on every shape
    error ``config.cpp:read_config`` refuses, except an unknown kind name: the kind table lives
    in the C host, so here ``kinds`` and the keys of ``prefer`` are only checked to be strings."""
    if not isinstance(doc, dict):
        raise _Refused("is not a JSON object")
    _only_keys(doc, ("version", "plugins", "prefer"), "the top level")
    if type(doc.get("version")) is not int or doc["version"] != 1:  # True == 1, so test the type
        raise _Refused('"version" must be 1')
    if not isinstance(doc.get("plugins"), list):
        raise _Refused('"plugins" must be an array')
    prefer = doc.get("prefer", {})
    if not isinstance(prefer, dict) or not all(isinstance(v, str) for v in prefer.values()):
        raise _Refused('"prefer" must be an object of kind -> provider name')
    names: list[str] = []
    seen: set[str] = set()
    for i, entry in enumerate(doc["plugins"]):
        where = f"plugins[{i}]"
        if not isinstance(entry, dict):
            raise _Refused(f"{where} is not an object")
        _only_keys(entry, ("name", "path", "enabled", "kinds", "config"), where)
        name, kinds, cfg = entry.get("name"), entry.get("kinds"), entry.get("config", {})
        if not isinstance(name, str) or not name:
            raise _Refused(f"{where}.name must be a non-empty string")
        if not isinstance(entry.get("path"), str):
            raise _Refused(f"{where}.path must be a string")
        if type(entry.get("enabled", True)) is not bool:
            raise _Refused(f"{where}.enabled must be true or false")
        if not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) for k in kinds):
            raise _Refused(f"{where}.kinds must be a non-empty array of kind names")
        if not isinstance(cfg, dict) or not all(isinstance(v, str) for v in cfg.values()):
            raise _Refused(f"{where}.config must be an object of strings")
        if name in seen:
            raise _Refused(f'{where}.name "{name}" is used twice')
        seen.add(name)
        dist = cfg.get(PYTHON_DISTRIBUTION_KEY, "").strip()
        # A disabled entry counts as not configured, as in the C host.
        if entry.get("enabled", True) and dist and _dist_key(dist) not in names:
            names.append(_dist_key(dist))
    return names


def named_distributions(path: str | None) -> tuple[list[str], str]:
    """The Python distributions the plugin configuration at ``path`` names, in file order, and a
    reason when the file names none because it cannot be used.

    This reader refuses what the C host refuses (``loader.cpp:tnd_ph_load`` and
    ``config.cpp:read_config``): a file or a parent directory that fails the owner and mode
    rule, a key that appears twice in one object, an unknown key, a ``version`` that is not the
    integer 1, a field of the wrong type. It cannot lean on the C host for that: a process that
    uses ``tnd.LLM`` in Python may never load the host. A refused file names no distribution,
    for the whole file as in C, so every entry point is refused and every slot runs its open
    module. Nothing the file can hold raises out of here: a parse that fails in any way
    (``RecursionError`` on deep nesting included) is a reason, not an exception.

    One gap against the C host is known: an unknown kind name (see :func:`_named`)."""
    if not path:
        return [], ""
    try:
        with open(_real_path_check(path), encoding="utf-8") as f:
            doc = json.load(f, object_pairs_hook=_no_duplicate_keys,
                            parse_constant=_refuse_constant)
        return _named(doc), ""
    except _Refused as e:
        return [], f"config {path} is refused: {e}"[:300]
    except Exception as e:  # noqa: BLE001 -- no file content may stop the engine (plan Y2, Y7)
        return [], f"cannot read {path}: {type(e).__name__}: {e}"[:300]


@dataclass(frozen=True)
class Slot:
    """One replaceable module."""

    name: str                 # "kernels.deepgemm_quant"
    version: int              # the interface version a provider must declare
    open_module: str          # dotted path of the open module that runs by default
    required: tuple[str, ...] = ()  # names a provider must expose (callables or values)


@dataclass
class _Offer:
    slot: str
    provider: object
    name: str
    version: int
    source: str  # the entry point or caller that offered it


@dataclass
class _Row:
    slot: str
    chosen: str
    origin: str
    refusals: list[str] = field(default_factory=list)


class Registry:
    """The process's slots, offers and resolutions. Use the module-level functions."""

    def __init__(self, config_path: str | None = None) -> None:
        """``config_path`` is the ``--plugin-config`` value; None reads ``TND_PLUGIN_CONFIG`` at
        discovery."""
        self._config_flag = config_path
        self._config_line = ""
        self._refused_eps: list[str] = []
        self._absent: list[str] = []
        self._lock = threading.RLock()
        self._slots: dict[str, Slot] = {}
        self._offers: list[_Offer] = []
        self._resolved: dict[str, tuple[object, _Row]] = {}
        self._discovered = False
        self._load_errors: list[str] = []
        self._current_source = "caller"

    # ---- open code ---------------------------------------------------------
    def declare_slot(self, slot: Slot) -> Slot:
        with self._lock:
            known = self._slots.get(slot.name)
            if known is not None and known != slot:
                raise ValueError(f"slot {slot.name} is already declared differently: {known}")
            self._slots[slot.name] = slot
            return slot

    def resolve(self, name: str) -> object:
        """The provider for slot ``name``, else its open module. Cached after the first call."""
        with self._lock:
            if name in self._resolved:
                return self._resolved[name][0]
            slot = self._slots.get(name)
            if slot is None:
                raise KeyError(f"no slot named {name!r} is declared")
            self._discover()
            row = _Row(slot=name, chosen="", origin="")
            for offer in (o for o in self._offers if o.slot == name):
                why = self._check(slot, offer)
                if why:
                    row.refusals.append(f"{offer.name} ({offer.source}): {why}")
                    continue
                row.chosen, row.origin = offer.name, f"provider from {offer.source}"
                self._resolved[name] = (offer.provider, row)
                logger.info("python provider %s = %s (%s)", name, offer.name, offer.source)
                return offer.provider
            module = importlib.import_module(slot.open_module)
            row.chosen, row.origin = f"open.{name}", f"open module {slot.open_module}"
            self._resolved[name] = (module, row)
            for r in row.refusals:
                logger.warning("python provider %s: refused %s -- the open module runs", name, r)
            return module

    def configure(self, config_path: str | None) -> None:
        """Set the ``--plugin-config`` value. Call before the first :meth:`resolve` or
        :meth:`table`: entry points are read once."""
        with self._lock:
            if self._discovered:
                raise RuntimeError("the tnd.providers entry points were already read; "
                                   "configure the registry before the first resolve")
            self._config_flag = config_path

    def table(self) -> list[str]:
        """The configuration line, one line per declared slot, one line per named distribution
        that is not installed, then one line per entry point that was refused (not named by the
        configuration, or its files fail the path rule) or failed to load."""
        with self._lock:
            self._discover()
            lines = [self._config_line]
            for name in sorted(self._slots):
                if name in self._resolved:
                    row = self._resolved[name][1]
                    line = f"python provider {name} = {row.chosen} -- {row.origin}"
                    if row.refusals:
                        line += "; refused " + "; ".join(row.refusals)
                else:
                    line = (f"python provider {name} = not resolved yet -- open module "
                            f"{self._slots[name].open_module} unless a provider is offered")
                lines.append(line)
            lines += [f"python providers: {e}" for e in self._absent]
            lines += [f"python providers: entry point refused: {e}" for e in self._refused_eps]
            lines += [f"python providers: entry point refused: {e}" for e in self._load_errors]
            return lines

    # ---- provider wheels ---------------------------------------------------
    def offer(self, slot: str, provider: object, *, name: str, version: int) -> None:
        """Offer ``provider`` for ``slot``. Called by an entry point's ``register(registry)``.

        A provider name starting with ``open.`` is reserved for the open modules."""
        if name.startswith("open."):
            raise ValueError(f"provider name {name!r}: the 'open.' prefix is reserved")
        with self._lock:
            if slot in self._resolved:
                raise RuntimeError(f"slot {slot} was already resolved; offer providers before use")
            self._offers.append(_Offer(slot, provider, name, int(version), self._current_source))

    # ---- internals ---------------------------------------------------------
    @staticmethod
    def _check(slot: Slot, offer: _Offer) -> str:
        if offer.version != slot.version:
            return f"interface version {offer.version}, this engine reads {slot.version}"
        missing = [n for n in slot.required if not hasattr(offer.provider, n)]
        if missing:
            return "missing " + ", ".join(missing)
        return ""

    def _discover(self) -> None:
        """Read the plugin configuration and the ``tnd.providers`` entry points, once.

        An entry point is loaded only when its distribution is one the configuration names and
        its files pass the path rule (:func:`_distribution_files_check`). Any other is recorded
        as refused and is never imported, so its code does not run. A named distribution with
        no installed entry point gets its own line."""
        if self._discovered:
            return
        # Set first: a provider's register() may call back into the registry. Every step below
        # catches its own failure, so the config line and the refusal list are always built.
        self._discovered = True
        path, named = None, []
        try:
            path = plugin_config_path(self._config_flag)
            named, why = named_distributions(path)
        except Exception as e:  # noqa: BLE001 -- belt and braces: named_distributions catches its own
            why = f"cannot read the plugin configuration: {e!r}"[:300]
        if why:
            self._config_line = f"python providers: {why}; no distribution is named"
        elif path is None:
            self._config_line = (f"python providers: none configured (no --plugin-config, "
                                 f"{PLUGIN_CONFIG_ENV} unset); no distribution is named")
        else:
            self._config_line = (f"python providers: config {path} names "
                                 + (", ".join(named) if named else "no distribution"))
        if why:
            logger.warning("%s", self._config_line)
        try:
            eps = list(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
        except Exception as e:  # noqa: BLE001 -- a broken metadata index must not stop the engine
            self._load_errors.append(f"cannot list entry points: {e!r}")
            return
        allowed = []
        installed: set[str] = set()  # the named distributions that have an entry point here
        for ep in eps:
            try:
                dist = getattr(ep, "dist", None)
                dist_name = getattr(dist, "name", None) if dist is not None else None
                label = f"{ep.name} ({ep.value})"
            except Exception as e:  # noqa: BLE001 -- a broken record is refused, not fatal
                self._refused_eps.append(f"{ep!r}: its record cannot be read ({e!r}); not imported")
                continue
            if not dist_name:
                self._refused_eps.append(f"{label}: its distribution is unknown, so the plugin "
                                         f"configuration cannot name it; not imported")
            elif _dist_key(dist_name) not in named:
                self._refused_eps.append(
                    f"{label} from distribution {dist_name} {getattr(dist, 'version', '?')}: "
                    f"the plugin configuration does not name this distribution "
                    f"(plugins[].config.{PYTHON_DISTRIBUTION_KEY}); not imported")
            else:
                installed.add(_dist_key(dist_name))
                why_files = _distribution_files_check(ep, dist)
                if why_files:
                    self._refused_eps.append(
                        f"{label} from distribution {dist_name} {getattr(dist, 'version', '?')}: "
                        f"{why_files}; not imported")
                else:
                    allowed.append((named.index(_dist_key(dist_name)), ep.name, ep, dist_name))
        for line in self._refused_eps:
            logger.warning("python providers: entry point refused: %s", line)
        # A name the file gives that no installed package carries: without this line a missing
        # or misspelled pro wheel reads exactly like a configured one.
        self._absent = [f"named distribution {n} has no installed {ENTRY_POINT_GROUP} entry "
                        f"point in this interpreter; the open modules run"
                        for n in named if n not in installed]
        for line in self._absent:
            logger.warning("python providers: %s", line)
        # File order of the naming entries, then entry-point name: the order offers are tried
        # in does not depend on the order the package index happens to list wheels in.
        for _, _, ep, dist_name in sorted(allowed, key=lambda a: a[:2]):
            self._current_source = f"entry point {ep.name} ({ep.value}) of {dist_name}"
            try:
                register = ep.load()
                register(self)
            except Exception as e:  # noqa: BLE001 -- a broken pro wheel falls back to open code
                self._load_errors.append(f"{ep.name} ({ep.value}): {e!r}"[:300])
                # Drop what this entry point offered before it failed: half a registration
                # must not win over the open module.
                self._offers = [o for o in self._offers if o.source != self._current_source]
            finally:
                self._current_source = "caller"


_REGISTRY = Registry()


def declare_slot(slot: Slot) -> Slot:
    """Declare a replaceable module (open code, at import)."""
    return _REGISTRY.declare_slot(slot)


def resolve(name: str) -> object:
    """The provider of slot ``name``, else its open module."""
    return _REGISTRY.resolve(name)


def offer(slot: str, provider: object, *, name: str, version: int) -> None:
    """Offer a provider (for a provider wheel's ``register(registry)`` or a test)."""
    _REGISTRY.offer(slot, provider, name=name, version=version)


def table() -> list[str]:
    """The Python half of the provider table: the configuration line, one line per slot, one
    line per refused entry point."""
    return _REGISTRY.table()


def configure(config_path: str | None) -> None:
    """Hand the registry the ``--plugin-config`` value, before the first resolve."""
    _REGISTRY.configure(config_path)


def registry() -> Registry:
    return _REGISTRY

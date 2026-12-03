"""The QIX_ settings, for a ``python -m tnd.serve`` that serves without ``tnd-serve``.

One set of environment variables that ``tnd-serve`` / ``qix-serve``, ``python -m tnd.serve`` and
``tnd-serve-launch`` read (docs/user/configuration.md). ``tnd-serve`` resolves them first
(``csrc/serve_auto/qix_settings.cpp``) and starts every process with the result as plain flags.
This module resolves them the same way for a ``tnd.serve`` that serves by itself: ``tnd-serve`` is
not installed, or ``--no-auto-config`` keeps the launch here. The two are tested on the same cases
(``tests/test_qix_settings.py``, ``tests/test_serve_auto.cpp`` ``QixSettings.*``).

    QIX_MODEL      --model, when no flag gives it
    QIX_HOST       --host, when no flag gives it (default 127.0.0.1: loopback only)
    QIX_PORT       --port, when no flag gives it (default 8000)
    QIX_CACHE_DIR  --cache-dir, when no flag gives it (default ${XDG_CACHE_HOME:-~/.cache}/qix):
                   the parent of the startup/, flashinfer/, triton/, inductor/ and cuda-home/
                   caches (each only when its own variable is unset). Every process started gets
                   QIX_CACHE_DIR set to the resolved directory.
    QIX_ARGS       more flags, split like a POSIX shell (``shlex.split``; never a shell expansion),
                   placed BEFORE the command line so a command-line flag wins (argparse keeps the
                   last occurrence)

A flag always wins over the environment. HF_TOKEN and HF_HOME are not read here: the process and
everything it starts inherit them unchanged.
"""

from __future__ import annotations

import dataclasses
import os
import shlex
from typing import Mapping, Optional, Sequence

#: The variables QIX_CACHE_DIR / --cache-dir fills, and the subdirectory each gets.
CACHE_ENV = (
    ("TND_STARTUP_CACHE_DIR", "startup"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TND_CUDA_HOME_CACHE", "cuda-home"),
)

_DEDICATED = (
    ("model", "--model", "QIX_MODEL", ""),
    ("host", "--host", "QIX_HOST", "127.0.0.1"),
    ("port", "--port", "QIX_PORT", "8000"),
)


@dataclasses.dataclass
class Setting:
    name: str    # model | host | port | cache-dir | extra args
    value: str   # "" when unset
    source: str  # flag | env QIX_ARGS | env QIX_<NAME> | default


@dataclasses.dataclass
class Resolved:
    argv: list            # the tnd.serve argv to parse, without --cache-dir
    table: list           # Setting rows: model, host, port, cache-dir, extra args
    cache_dir: str = ""   # resolved; never empty once resolve() succeeds
    # The variables to set on every process started: QIX_CACHE_DIR (always, the resolved value)
    # and the cache variables the environment leaves unset.
    env: dict = dataclasses.field(default_factory=dict)
    error: str = ""       # non-empty: refuse the launch


def _last_value(argv: Sequence[str], flag: str) -> Optional[str]:
    out = None
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            out = argv[i + 1]
        elif tok.startswith(flag + "="):
            out = tok[len(flag) + 1:]
    return out


def _without(argv: Sequence[str], flag: str) -> list:
    out, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok == flag:
            skip = True
            continue
        if tok.startswith(flag + "="):
            continue
        out.append(tok)
    return out


def _valid_port(s: str) -> bool:
    # ASCII digits only, as in the C++ resolver (str.isdigit would take other Unicode digits).
    return s.isascii() and s.isdigit() and 1 <= int(s) <= 65535


def default_cache_dir(env: Mapping[str, str]) -> str:
    """``${XDG_CACHE_HOME:-$HOME/.cache}/qix`` (the passwd home when HOME is unset)."""
    if env.get("XDG_CACHE_HOME"):
        return f"{env['XDG_CACHE_HOME']}/qix"
    home = env.get("HOME")
    if not home:
        try:
            import pwd
            home = pwd.getpwuid(os.getuid()).pw_dir
        except (ImportError, KeyError):
            home = "/root"
    return f"{home}/.cache/qix"


def resolve(argv: Sequence[str], env: Mapping[str, str]) -> Resolved:
    """The argv and the settings table for this launch. Pure: reads ``env``, writes nothing."""
    argv = list(argv)
    extra: list = []
    raw = env.get("QIX_ARGS") or ""
    if raw:
        try:
            extra = shlex.split(raw)
        except ValueError as exc:
            return Resolved(argv=argv, table=[], error=f"QIX_ARGS cannot be split: {exc}")
    table, from_vars = [], []
    for name, flag, var, fallback in _DEDICATED:
        v = _last_value(argv, flag)
        w = _last_value(extra, flag)
        e = env.get(var) or ""
        if v is not None:
            table.append(Setting(name, v, "flag"))
        elif w is not None:
            table.append(Setting(name, w, "env QIX_ARGS"))
        elif e:
            if flag == "--port" and not _valid_port(e):
                return Resolved(argv=argv, table=[],
                                error=f"{var} must be a port number from 1 to 65535 (got '{e}')")
            table.append(Setting(name, e, f"env {var}"))
            from_vars += [flag, e]
        else:
            table.append(Setting(name, fallback, "default"))
    v, w, e = _last_value(argv, "--cache-dir"), _last_value(extra, "--cache-dir"), env.get("QIX_CACHE_DIR") or ""
    if v is not None:
        cache = Setting("cache-dir", v, "flag")
    elif w is not None:
        cache = Setting("cache-dir", w, "env QIX_ARGS")
    elif e:
        cache = Setting("cache-dir", e, "env QIX_CACHE_DIR")
    else:
        cache = Setting("cache-dir", default_cache_dir(env), "default")
    table.append(cache)
    cache_env = {var: f"{cache.value}/{sub}" for var, sub in CACHE_ENV if not env.get(var)}
    cache_env["QIX_CACHE_DIR"] = cache.value
    table.append(Setting("extra args", " ".join(extra), "env QIX_ARGS") if extra
                 else Setting("extra args", "", "default"))
    return Resolved(argv=from_vars + _without(extra + argv, "--cache-dir"), table=table,
                    cache_dir=cache.value, env=cache_env)


def lines(r: Resolved, env: Mapping[str, str]) -> list:
    """The start-up log lines, the same text ``tnd-serve`` prints. HF_TOKEN's value is never printed."""
    out = []
    for row in r.table:
        value = row.value or "none"
        out.append(f"settings: {row.name} = {value} ({row.source})")
    for var, value in sorted(r.env.items()):
        if var == "QIX_CACHE_DIR":
            continue
        out.append(f"settings: {var} = {value} (from cache-dir)")
    out.append("settings: HF_TOKEN " + ("set (value not printed)" if env.get("HF_TOKEN") else "not set")
               + "; passed through unchanged")
    out.append("settings: HF_HOME = " + (env.get("HF_HOME") or "not set (~/.cache/huggingface)")
               + "; passed through unchanged")
    return out

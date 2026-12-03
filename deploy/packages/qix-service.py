#!/opt/qix/venv/bin/python3 -I
"""qix-service: the command qix.service runs. It turns the qix settings into qix-serve flags, then runs qix-serve.

systemd reads /etc/qix/qix.env into the environment, then starts this script as the `qix` user. The settings:

    QIX_MODEL   Hugging Face repository id or local directory (required)  -> --model
    QIX_HOST    address to listen on                                      -> --host
    QIX_PORT    port to listen on (1-65535)                               -> --port
    QIX_ARGS    extra qix-serve flags, split like a shell command line

HF_TOKEN, HF_HOME and QIX_CACHE_DIR pass through in the environment. QIX_CACHE_DIR (the service default is
/var/lib/qix/qix) also sets the cache folders the engine and its libraries read today, each only when it is not set
already: TND_STARTUP_CACHE_DIR=<dir>/startup, FLASHINFER_WORKSPACE_BASE=<dir>/flashinfer, TRITON_CACHE_DIR=<dir>/triton
and TORCHINDUCTOR_CACHE_DIR=<dir>/inductor.

Flags given to this script come after the ones it derives, and qix-serve keeps the last value of a flag, so a flag on
the command line wins over the environment.
The four translated variables are removed from qix-serve's environment, so a qix-serve that reads them itself does
not add the same flags twice.

`qix-service --print-command` prints the command it would run and exits.

Exit 78 (EX_CONFIG, sysexits.h) means a setting is missing or wrong; qix.service does not restart on it.
"""
from __future__ import annotations

import os
import shlex
import sys
from typing import Dict, List, Mapping, Sequence

EX_CONFIG = 78
CONFIG_FILE = "/etc/qix/qix.env"
TRANSLATED = ("QIX_MODEL", "QIX_HOST", "QIX_PORT", "QIX_ARGS")
# What QIX_CACHE_DIR sets: variable -> sub-folder. The engine reads the first; FlashInfer, Triton and torch the rest.
CACHE_VARS = (("TND_STARTUP_CACHE_DIR", "startup"), ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
              ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"))


def has_model_flag(args: Sequence[str]) -> bool:
    return any(a == "--model" or a.startswith("--model=") for a in args)


class ConfigError(Exception):
    """A setting is missing or cannot be used."""


def build_args(env: Mapping[str, str], argv: Sequence[str]) -> List[str]:
    """The qix-serve arguments for these settings and these command-line flags, in order."""
    args: List[str] = []
    model = env.get("QIX_MODEL", "").strip()
    if model:
        args += ["--model", model]
    host = env.get("QIX_HOST", "").strip()
    if host:
        args += ["--host", host]
    port = env.get("QIX_PORT", "").strip()
    if port:
        if not port.isdigit() or not 1 <= int(port) <= 65535:
            raise ConfigError(f"QIX_PORT={port!r} is not a port number (1-65535)")
        args += ["--port", port]
    extra = env.get("QIX_ARGS", "")
    try:
        args += shlex.split(extra)
    except ValueError as exc:
        raise ConfigError(f"QIX_ARGS cannot be split like a shell command line ({exc}): {extra!r}") from exc
    args += list(argv)
    # The model may come from QIX_MODEL, QIX_ARGS or the command line.
    if not has_model_flag(args):
        raise ConfigError(f"QIX_MODEL is not set: set it in {CONFIG_FILE}, for example "
                          "QIX_MODEL=Qwen/Qwen2.5-7B-Instruct, then restart qix")
    return args


def child_env(env: Mapping[str, str]) -> Dict[str, str]:
    """The environment qix-serve gets: everything except the settings already turned into flags, plus the cache
    folders QIX_CACHE_DIR derives (a variable already set keeps its value)."""
    out = {k: v for k, v in env.items() if k not in TRANSLATED}
    cache = env.get("QIX_CACHE_DIR", "").strip()
    if cache:
        for var, sub in CACHE_VARS:
            if not out.get(var, "").strip():
                out[var] = os.path.join(cache, sub)
    return out


def main(argv: Sequence[str]) -> int:
    print_only = "--print-command" in argv
    rest = [a for a in argv if a != "--print-command"]
    try:
        args = build_args(os.environ, rest)
    except ConfigError as exc:
        print(f"qix-service: {exc}", file=sys.stderr)
        return EX_CONFIG
    serve = os.path.join(os.path.dirname(os.path.realpath(__file__)), "qix-serve")
    command = [serve, *args]
    if print_only:
        print(shlex.join(command))
        return 0
    os.execve(serve, command, child_env(os.environ))
    return 1  # not reached: execve replaces this process or raises


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

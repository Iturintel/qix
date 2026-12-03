"""`qix`: one command for the server, the plan, the checks and the model short names.

    qix run <name|hf-id|path> [flags...]   start a server: `qix-serve --model <resolved> [flags...]`
    qix serve [flags...]                   `qix-serve [flags...]`, every argument passed through
    qix plan [<name|hf-id|path>] [flags]   `qix-serve --dry-run ...`: print the plan, start nothing
    qix doctor [flags...]                  the machine checks (`qix_doctor`), when present
    qix models [--json]                    the short-name table, with a GPU hint per model

A short name (`qwen2.5-7b`) maps to one Hugging Face checkpoint through `model_aliases.json`, which
ships inside this package. A name that contains `/` (a Hugging Face id) or that names an existing
file or directory (a local checkpoint) passes through unchanged. An unknown short name fails with
the closest names as suggestions, and nothing starts.

`run`, `serve` and `plan` replace this process with the launcher (`os.execv`), so its exit code,
signals and logs are the launcher's own. The launcher is `qix-serve`, else `tnd-serve`, looked up
first beside this interpreter (a venv's `bin/`) and then on PATH.

This module imports only the standard library and needs no GPU, torch or CUDA. It still runs as
part of the installed `tnd` package: `python -m tnd.cli` (the console script, scripts/qix.in) first
imports tnd/__init__.py, which needs the wheel's base dependencies (numpy among them). So `qix
doctor` reports on a machine whose `tnd` install itself imports; a broken install fails earlier.
"""

from __future__ import annotations

import difflib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

ALIASES_FILE = Path(__file__).with_name("model_aliases.json")
# The launcher names, in the order they are tried. `qix-serve` is the public name of `tnd-serve`.
LAUNCHERS = ("qix-serve", "tnd-serve")

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NOT_FOUND = 127

USAGE = """\
usage: qix <command> [args...]

commands:
  run <name|hf-id|path> [flags...]   start a server for a model (flags go to qix-serve)
  serve [flags...]                   run qix-serve with these arguments
  plan [<name|hf-id|path>] [flags]   print the plan qix-serve would run, start nothing
  doctor [flags...]                  check this machine (GPU, driver, CUDA, Python packages)
  models [--json]                    list the short model names

A short name comes from `qix models`. A Hugging Face id (org/name) or a local path is used as given.
`qix run` and `qix plan` with no model read QIX_MODEL from the environment.
"""


class ResolveError(ValueError):
    """A model argument that is neither a short name, a Hugging Face id nor an existing path."""


def load_aliases(path: Path = ALIASES_FILE) -> List[dict]:
    """The short-name rows of model_aliases.json, in file order."""
    with open(path, encoding="utf-8") as f:
        return list(json.load(f)["models"])


def resolve_model(arg: str, aliases: Optional[Sequence[dict]] = None,
                  exists: Callable[[str], bool] = os.path.exists) -> str:
    """The `--model` value for `arg`.

    An existing path wins over a short name of the same spelling, so a local directory named
    `qwen2.5-7b` is never replaced by the Hub checkpoint. A value with `/` is a Hugging Face id.
    A short name matches without regard to case.
    """
    if not arg:
        raise ResolveError("empty model name")
    if exists(arg) or "/" in arg or arg.startswith((".", "~")):
        return arg
    rows = load_aliases() if aliases is None else aliases
    by_name = {row["name"].lower(): row["hf_id"] for row in rows}
    hit = by_name.get(arg.lower())
    if hit:
        return hit
    close = difflib.get_close_matches(arg.lower(), list(by_name), n=3, cutoff=0.5)
    msg = f"unknown model short name {arg!r}"
    if close:
        msg += "; did you mean: " + ", ".join(close)
    msg += ". `qix models` lists the short names; a Hugging Face id (org/name) or a local path also works."
    raise ResolveError(msg)


def find_launcher(which: Callable[[str], Optional[str]] = shutil.which,
                  bindir: Optional[Path] = None) -> Optional[str]:
    """The launcher to exec: beside this interpreter first, then PATH; None when there is none."""
    here = Path(sys.executable).parent if bindir is None else bindir
    for name in LAUNCHERS:
        cand = here / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    for name in LAUNCHERS:
        found = which(name)
        if found:
            return found
    return None


def has_model_flag(args: Sequence[str]) -> bool:
    return any(a == "--model" or a.startswith("--model=") for a in args)


def format_models(rows: Sequence[dict]) -> str:
    """`qix models` as a plain table: short name, Hugging Face id, GPU hint."""
    head = ("NAME", "HUGGING FACE ID", "GPUS")
    table = [head] + [(r["name"], r["hf_id"], r["gpus"]) for r in rows]
    w0 = max(len(r[0]) for r in table)
    w1 = max(len(r[1]) for r in table)
    return "\n".join(f"{a:<{w0}}  {b:<{w1}}  {c}" for a, b, c in table) + "\n"


def build_serve_argv(command: str, args: Sequence[str], env=None) -> List[str]:
    """The launcher arguments (without the program) for `run`, `plan` or `serve`.

    `run` needs a model: the first argument when it is not a flag, else QIX_MODEL.
    `plan` takes the same optional model, QIX_MODEL included, so it previews what `run` would start;
    with neither it passes the flags through as they are.
    Raises ResolveError for an unknown short name or a second `--model`.
    """
    env = os.environ if env is None else env
    args = list(args)
    if command == "serve":
        return args
    model = None
    if args and not args[0].startswith("-"):
        model = args.pop(0)
    elif command in ("run", "plan") and not has_model_flag(args) and env.get("QIX_MODEL"):
        model = env["QIX_MODEL"]
    if model is not None:
        if has_model_flag(args):
            raise ResolveError(f"`qix {command} {model}` names the model already; drop --model")
        args = ["--model", resolve_model(model), *args]
    elif command == "run" and not has_model_flag(args):
        raise ResolveError("`qix run` needs a model: a short name, a Hugging Face id or a local path "
                           "(or set QIX_MODEL)")
    if command == "plan" and "--dry-run" not in args:
        args = ["--dry-run", *args]
    return args


def _exec_launcher(argv: List[str], execv: Callable, err) -> int:
    launcher = find_launcher()
    if launcher is None:
        print("qix: neither qix-serve nor tnd-serve is installed on this machine "
              "(pip install the engine wheel, or put the build's tnd-serve on PATH)", file=err)
        return EXIT_NOT_FOUND
    execv(launcher, [launcher, *argv])
    return EXIT_OK  # reached only when execv is replaced (tests)


# `qix doctor` runs `qix_doctor`, a top-level module (python/qix_doctor.py, console script
# `qix-doctor`) that imports no engine code, when this build has it.
DOCTOR_MODULES = ("qix_doctor",)


def _doctor(args: Sequence[str], err) -> int:
    for name in DOCTOR_MODULES:
        try:
            doctor = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            # Only the module itself being absent means "not in this build"; a missing dependency
            # inside a present doctor is a real error and surfaces as one.
            if exc.name != name:
                raise
            continue
        return int(doctor.main(list(args)) or 0)
    print("qix: qix-doctor is not in this build", file=err)
    return EXIT_NOT_FOUND


def main(argv: Optional[Sequence[str]] = None, *, execv: Callable = os.execv,
         out=None, err=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    if not argv or argv[0] in ("-h", "--help", "help"):
        out.write(USAGE)
        return EXIT_OK if argv else EXIT_USAGE
    command, rest = argv[0], argv[1:]
    if command == "models":
        rows = load_aliases()
        if "--json" in rest:
            out.write(json.dumps(rows, indent=2) + "\n")
        else:
            out.write(format_models(rows))
        return EXIT_OK
    if command == "doctor":
        return _doctor(rest, err)
    if command in ("run", "serve", "plan"):
        try:
            serve_argv = build_serve_argv(command, rest)
        except ResolveError as exc:
            print(f"qix: {exc}", file=err)
            return EXIT_USAGE
        return _exec_launcher(serve_argv, execv, err)
    print(f"qix: unknown command {command!r}", file=err)
    err.write(USAGE)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())

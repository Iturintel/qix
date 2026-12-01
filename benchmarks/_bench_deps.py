"""Self-healing imports for the benchmark *client* scripts.

The measurement clients (``bench_engine_matrix.py``, ``bench_greedy_parity.py``,
``bench_generation_server.py``) are engine-agnostic: one client drives TND
``tnd.serve``, ``vllm serve``, ``trtllm-serve`` or ``sglang.launch_server``.
The *server* for each engine runs in its own isolated venv, but the client is
invoked with a bare ``python3`` from inside the per-engine subshell of
``scripts/bench-node.sh`` -- so which interpreter (and which site-packages) the
client gets depends on whichever engine arm is currently running.

Concretely, ``scripts/bench-node.sh`` starts every arm's subshell in
``~/.venvs/tnd`` (created ``--system-site-packages`` off the node's base
python), and only the ``tnd_serve|tnd_serve_v2`` case arm exports a PYTHONPATH
covering the system ``dist-packages`` trees. That export is deliberately scoped
to that arm so the vLLM/SGLang arms do not shadow their pinned torch/numpy --
but the shared client runs afterwards in the same subshell and therefore
inherits it too. On the vLLM arms it is absent, so ``import httpx`` raised
``ModuleNotFoundError`` and every request was counted as an error
(``completed: 0, errors: 600`` for both vllm and vllm_accel
while the vLLM server itself had booted fine and answered ``/v1/models``).

Rather than widen that PYTHONPATH (which is what the scoping exists to
prevent), the client resolves its own pure-client dependencies at call time,
in whatever interpreter it happens to be running under. Only the client is
affected; no engine's server environment is touched.

Stdlib-only at module scope -- this must import before anything is guaranteed
installed.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

__all__ = ["ensure", "ensure_all"]

# Import name -> distribution name, where they differ.
_DIST_OVERRIDES = {
    "PIL": "pillow",
    "yaml": "pyyaml",
}

# pip flag sets tried in order. A bare install covers the normal venv case;
# --break-system-packages covers a PEP-668 externally-managed base python
# (Ubuntu/Debian system python3); --user covers a read-only site-packages.
# Each is skipped if pip rejects it, so an old pip without the flag is fine.
_PIP_FLAG_SETS = ([], ["--break-system-packages"], ["--user"])


def _try_import(module: str):
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def _refresh_user_site() -> None:
    """Make a fresh ``--user`` install visible to this already-running process."""
    try:
        import site

        user_site = site.getusersitepackages()
    except Exception:
        return
    if user_site and user_site not in sys.path:
        sys.path.append(user_site)


def ensure(module: str, pip_name: str | None = None, *, label: str = "bench"):
    """Import ``module``, pip-installing it into *this* interpreter on a miss.

    Returns the imported module. Raises ImportError with the attempted commands
    if every install strategy failed -- never silently degrades, so a benchmark
    can not report zeros that look like an engine failure when the real cause
    is a missing client dependency.
    """
    mod = _try_import(module)
    if mod is not None:
        return mod

    dist = pip_name or _DIST_OVERRIDES.get(module, module)
    print(
        f"[{label}] '{module}' not importable under {sys.executable} "
        f"-- installing '{dist}'...",
        flush=True,
    )

    attempted = []
    for flags in _PIP_FLAG_SETS:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", *flags, dist]
        attempted.append(" ".join(cmd))
        try:
            subprocess.check_call(cmd)
        except (subprocess.CalledProcessError, OSError):
            continue  # flag unsupported / not permitted here -- try the next
        if "--user" in flags:
            _refresh_user_site()
        importlib.invalidate_caches()
        mod = _try_import(module)
        if mod is not None:
            print(f"[{label}] '{dist}' installed.", flush=True)
            return mod

    raise ImportError(
        f"[{label}] could not import or install '{module}' (distribution "
        f"'{dist}') under {sys.executable}. Attempted:\n  "
        + "\n  ".join(attempted)
    )


def ensure_all(*modules: str, label: str = "bench") -> tuple:
    """``ensure`` several modules, returning them in argument order."""
    return tuple(ensure(m, label=label) for m in modules)

"""tnd.startup_cache -- load-time measurements kept on disk between server starts.

WHY. A server measures before it serves: which mHC kernel and tile wins at each row count, up
to how many rows FlashInfer's sparse decode beats `sparse_attn_2src`, the dense FP8 GEMM route
per weight shape and size, the prompt indexer's route per context bucket, the memory the graphs
and a prompt step need. Until this module every one of those ran again on every start, on every
replica and on every EP rank (4x B300, 2026-11-22: 9.8 min of a 28 min start). Their result is
a function of the GPU model, the software and the shapes, so it is stored here and reused.

WHAT AN ENTRY IS. One JSON file ``<dir>/<name>/<digest>.json`` holding the key and the value.
The key (`make_key`) is everything that must be equal for the value to be reused:

* ``facts``: GPU name, SM count, compute capability, total memory; the NVIDIA driver; torch and
  its CUDA; the CUDA toolkit DeepGEMM compiles with; triton, flashinfer-python / -cubin /
  -jit-cache and deep_gemm versions, and a content digest of DeepGEMM's compiled module
  (`environment_facts`);
* ``code``: the SHA-256 of every file the caller names -- the measuring module and the kernels
  it times, compiled libraries included (`code_digests`);
* ``env``: every ``TND_*`` flag that occurs in a named Python source and is set, except names
  that differ per run (`flags_read_by`);
* ``inputs``: the shapes and sizes of the call.

``digest`` is the SHA-256 of the key's canonical JSON; the stored key is compared again on read.

``facts`` also names the installed package and its version (`package_version`), so an upgrade
measures again even where no named file changed.

WHERE. Everything start-up keeps lives under one root (`cache_root`): ``QIX_CACHE_DIR``, else
``${XDG_CACHE_HOME:-~/.cache}/qix``. ``HF_HOME`` does not move it: the weights and the compiled
state are separate settings. A node whose home directory is a small boot disk sets
``QIX_CACHE_DIR`` (containers use ``/cache/qix``), or the MoE tactic tables under
``FLASHINFER_WORKSPACE_BASE`` land on the boot disk
(`tnd.models.deepseek_v4_stacked_experts.tune_cache_root`). Entries go to ``<root>/startup``
(``TND_STARTUP_CACHE_DIR`` overrides that one directory). `point_compiler_caches` sends the
compilers' own disk caches there too -- ``TRITON_CACHE_DIR`` to ``<root>/triton``,
``FLASHINFER_WORKSPACE_BASE`` to ``<root>/flashinfer`` (FlashInfer's JIT, its CuTe-DSL cache and
TND's tactic tables follow it), ``TORCHINDUCTOR_CACHE_DIR`` to ``<root>/inductor`` -- each only
when the variable is unset, so a value the operator set is kept.

THE SWITCHES. ``TND_STARTUP_CACHE=0`` measures every time and writes nothing;
``TND_STARTUP_CACHE=refresh`` measures every time and overwrites.

THE START-UP LINE. Every hit and miss is tallied in this process, one slot per entry file (a
name looked up for several shapes is several entries; a `lookup` and a later `measured` of one
key are one). At the end of start-up
`start_report` returns one ``auto-config: start-up cache = reused N of M entries (...)`` line
naming the entries reused and the ones measured with the reason, and keeps a run record
``<root>/startup/runs/<digest>.json`` under the run's identity (`run_identity`: GPU name and
count, driver, model id and revision -- or local path and ``config.json`` digest --, package
version, torch and its CUDA). The line says whether this identity started before and what that
start reused. The record is for the operator; reuse is decided per entry by the key above.

MANY PROCESSES. Replicas and EP ranks start together and ask for the same entry. A miss takes
``<entry>.lock`` (``fcntl.flock``) before it measures, so one process measures and the others
read its entry when the lock frees (they wait at most ``TND_STARTUP_CACHE_WAIT_S``, default
900 s, then measure themselves). The write is a temp file in the same directory, fsync'd, then
``os.replace``: a reader sees a whole entry or none. A file that does not parse, or whose key is
not the computed one, is logged and measured again.

Every hit and miss is one log line naming the entry (``startup cache: hit ...`` /
``startup cache: miss ...``).

CLEAN MEASUREMENTS ONLY. A timing the host set is wrong, and a cached one would be wrong on every
later start. `measured` watches each measurement (`tnd.gpu_timing.watch`): every GPU timing must
be proven GPU-bound and the cgroup must not have throttled the process meanwhile
(``nr_throttled``). Otherwise it measures again, up to `MEASURE_TRIES`, and when it never gets a
clean measurement it uses the last one for this start and writes nothing. A written entry holds
the evidence (``evidence``: timings, how many proven GPU-bound, longest enqueue and pre-roll,
retries, throttled periods).

DEEPGEMM WARM-UPS (`warmed_rows`). DeepGEMM compiles one kernel per config, and its config is a
function of the row count. A warm-up that calls every row count meets every config but pays one
launch per row count (19,200 for V4's Mega MoE chain). A miss runs that full sweep once with
DeepGEMM's ``DG_PRINT_CONFIGS`` on and records which row counts brought a config the sweep had
not met (`warm_set`); a hit calls only those.

No torch import at module level: the tests run on any CPU.
"""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import socket
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

logger = logging.getLogger("tnd.startup_cache")

ENV_MODE = "TND_STARTUP_CACHE"
ENV_DIR = "TND_STARTUP_CACHE_DIR"
ENV_WAIT = "TND_STARTUP_CACHE_WAIT_S"
#: The root of everything start-up keeps on disk (the settings contract every channel shares).
ENV_ROOT = "QIX_CACHE_DIR"
#: The installed distributions whose version names this build, in the order tried.
PACKAGE_NAMES = ("iturai-qix", "iturai-qix")
#: ``(variable, subdirectory of the root)`` of the compilers' own disk caches
#: (`point_compiler_caches`).
COMPILER_CACHES = (
    ("TRITON_CACHE_DIR", "triton"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
)
#: 2 since every timed entry carries GPU-bound evidence (`tnd.gpu_timing`); format-1 entries
#: may hold a host-bound timing and are measured again.
FORMAT = 2
WAIT_S_DEFAULT = 900.0
#: How many times one measurement runs before its value is used unkept: again while a timing
#: in it was not proven GPU-bound or the CPU quota throttled the process (`_measure_watched`).
MEASURE_TRIES = 3

#: ``TND_*`` names that differ from run to run without changing any measurement: where logs and
#: caches go, who the engineer is. A name ending in one of `_PER_RUN_SUFFIXES` is per run too.
_PER_RUN_NAMES = frozenset({
    "TND_SERVE_LOG_DIR", ENV_MODE, ENV_DIR, ENV_WAIT, "TND_ENGINEER", "TND_NO_MORNING_BRIEF",
    "TND_NO_PUBLISH", "TND_STEP_TRACE",
})
_PER_RUN_SUFFIXES = ("_DIR", "_PATH", "_FILE", "_LOG", "_PORT", "_HOST", "_ADDR", "_URL", "_RANK")
_FLAG_RE = re.compile(r"\bTND_[A-Z0-9_]*[A-Z0-9]\b")


# ---------------------------------------------------------------------------------------------
# switches and places


def mode(env: Optional[Mapping[str, str]] = None) -> str:
    """``off`` (``TND_STARTUP_CACHE=0``), ``refresh`` (measure again, overwrite) or ``on``."""
    v = ((os.environ if env is None else env).get(ENV_MODE) or "1").strip().lower()
    if v in ("0", "off", "false", "no"):
        return "off"
    if v in ("refresh", "remeasure", "force"):
        return "refresh"
    return "on"


def cache_root(env: Optional[Mapping[str, str]] = None) -> str:
    """The root of what start-up keeps: ``QIX_CACHE_DIR``, else ``$XDG_CACHE_HOME/qix``, else
    ``~/.cache/qix`` (module docstring). A launcher that resolves a cache directory from a flag exports it as
    ``QIX_CACHE_DIR`` before `point_compiler_caches`, so every cache follows the flag."""
    env = os.environ if env is None else env
    d = (env.get(ENV_ROOT) or "").strip()
    if d:
        return os.path.expanduser(d)
    base = (env.get("XDG_CACHE_HOME") or "").strip()
    base = os.path.expanduser(base) if base else os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "qix")


def cache_dir(env: Optional[Mapping[str, str]] = None) -> str:
    """The entry directory: ``TND_STARTUP_CACHE_DIR``, else ``<cache_root>/startup``."""
    env = os.environ if env is None else env
    d = env.get(ENV_DIR)
    if d:
        return d
    return os.path.join(cache_root(env), "startup")


def point_compiler_caches(env: Optional[dict] = None, root: Optional[str] = None) -> list:
    """Point each unset variable of `COMPILER_CACHES` at its subdirectory of ``root`` (default
    `cache_root`).

    Returns ``[(name, value, source)]``, ``source`` = ``qix cache`` when set here, ``operator``
    when it was set already. When the root cannot be created or written, nothing is set (the
    compilers keep their own defaults) and ``source`` is ``unwritable root``. Never raises."""
    env = os.environ if env is None else env
    root = root or cache_root(env)
    writable = True
    try:
        os.makedirs(root, exist_ok=True)
        writable = os.access(root, os.W_OK | os.X_OK)
    except OSError:
        writable = False
    out = []
    for name, sub in COMPILER_CACHES:
        if env.get(name):
            out.append((name, env[name], "operator"))
        elif not writable:
            out.append((name, None, "unwritable root"))
        else:
            env[name] = os.path.join(root, sub)
            out.append((name, env[name], "qix cache"))
    return out


def package_version() -> Optional[str]:
    """``"<distribution> <version>"`` of the installed engine, or None (a source tree run
    without an install)."""
    for dist in PACKAGE_NAMES:
        try:
            return f"{dist} {importlib.metadata.version(dist)}"
        except Exception:  # noqa: BLE001 -- not installed under this name
            continue
    return None


def wait_s(env: Optional[Mapping[str, str]] = None) -> float:
    try:
        return float((os.environ if env is None else env).get(ENV_WAIT) or WAIT_S_DEFAULT)
    except ValueError:
        return WAIT_S_DEFAULT


def per_run_flag(name: str) -> bool:
    """A ``TND_*`` name whose value says where things go, not what is measured."""
    return name in _PER_RUN_NAMES or name.endswith(_PER_RUN_SUFFIXES)


# ---------------------------------------------------------------------------------------------
# the key


_FILE_DIGESTS: dict = {}


def file_digest(path: str) -> str:
    """SHA-256 of a file's bytes (``missing`` when it does not exist), memoised per
    (path, size, mtime) for the life of the process."""
    try:
        st = os.stat(path)
    except OSError:
        return "missing"
    k = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    got = _FILE_DIGESTS.get(k)
    if got is None:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        got = _FILE_DIGESTS[k] = h.hexdigest()
    return got


_TND_ROOT = os.path.dirname(os.path.abspath(__file__))


def _rel(path: str) -> str:
    """A file's name in a key: relative to the ``tnd`` package when inside it, so two trees
    holding the same files give the same key; else its base name."""
    p = os.path.abspath(path)
    if p.startswith(_TND_ROOT + os.sep):
        return "tnd/" + os.path.relpath(p, _TND_ROOT).replace(os.sep, "/")
    return os.path.basename(p)


def code_files(code: Iterable) -> list:
    """``[(name, path)]`` for each item of ``code``: a module object, a dotted module name
    (found, not imported) or a path."""
    out = []
    for item in code:
        path = None
        if isinstance(item, str) and os.sep not in item and not item.endswith((".py", ".so")):
            try:
                spec = importlib.util.find_spec(item)
                path = spec.origin if spec is not None else None
            except (ImportError, ValueError):
                path = None
            if path is None:
                out.append((item, None))
                continue
        elif isinstance(item, str):
            path = item
        else:
            path = getattr(item, "__file__", None)
            if path is None:
                out.append((repr(item), None))
                continue
        out.append((_rel(path), path))
    return out


def code_digests(code: Iterable) -> dict:
    """``{name: sha256}`` of the files of ``code`` (`code_files`)."""
    return {name: (file_digest(path) if path else "unresolved") for name, path in code_files(code)}


def tnd_package_files(exts=(".py", ".so")) -> list:
    """Every file of the installed ``tnd`` package with one of ``exts``, sorted: the code key of
    a measurement that runs the whole server (the memory probe)."""
    out = []
    for root, dirs, files in os.walk(_TND_ROOT):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(tuple(exts)):
                out.append(os.path.join(root, f))
    return out


_FLAG_NAMES: dict = {}


def flags_read_by(paths: Iterable, env: Optional[Mapping[str, str]] = None,
                  extra: Iterable[str] = ()) -> dict:
    """``{name: value}`` of every ``TND_*`` name that occurs in one of the Python sources
    ``paths`` (or in ``extra``) and is set, per-run names (`per_run_flag`) left out."""
    env = os.environ if env is None else env
    names = set(extra)
    for p in paths:
        if not p or not str(p).endswith(".py"):
            continue
        got = _FLAG_NAMES.get(p)
        if got is None:
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    got = frozenset(_FLAG_RE.findall(fh.read()))
            except OSError:
                got = frozenset()
            _FLAG_NAMES[p] = got
        names |= got
    return {n: env[n] for n in sorted(names) if n in env and not per_run_flag(n)}


def _read(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _cuda_toolkit() -> dict:
    """The CUDA toolkit DeepGEMM's JIT compiles with (``CUDA_HOME``): ``CUDA_VERSION`` from
    ``cuda.h`` and the size of ``nvcc``."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    m = re.search(r"#define\s+CUDA_VERSION\s+(\d+)", _read(os.path.join(home, "include", "cuda.h")) or "")
    try:
        nvcc = os.path.getsize(os.path.join(home, "bin", "nvcc"))
    except OSError:
        nvcc = None
    return {"cuda_h": m.group(1) if m else None, "nvcc_bytes": nvcc}


def _deep_gemm_facts() -> dict:
    """deep_gemm's version and a content digest of its compiled module, found without
    importing it."""
    try:
        ver = importlib.metadata.version("deep_gemm")
    except Exception:  # noqa: BLE001 -- not installed, or no metadata
        ver = None
    digest = None
    try:
        spec = importlib.util.find_spec("deep_gemm")
        locs = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
        for loc in locs:
            for f in sorted(os.listdir(loc)):
                if f.startswith("_C") and f.endswith(".so"):
                    digest = file_digest(os.path.join(loc, f))
                    break
    except Exception:  # noqa: BLE001 -- no deep_gemm
        digest = None
    return {"version": ver, "module": digest}


_FACTS: dict = {}


def environment_facts(device=None) -> dict:
    """What identifies this machine's GPU model and software (module docstring). Memoised per
    device index. Torch is imported here, never at module level."""
    from tnd import lib_facts
    idx = None
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            idx = torch.device(device).index if device is not None else None
            if idx is None:
                idx = torch.cuda.current_device()
            p = torch.cuda.get_device_properties(idx)
            gpu = {"name": p.name, "sms": int(p.multi_processor_count),
                   "cc": f"{p.major}.{p.minor}", "mem_mib": int(p.total_memory) >> 20}
        torch_v, torch_cuda = torch.__version__, torch.version.cuda
    except Exception:  # noqa: BLE001 -- no torch: a CPU key
        torch_v = torch_cuda = None
    got = _FACTS.get(idx)
    if got is not None:
        return got
    versions = lib_facts.read_versions()
    facts = {
        "gpu": gpu,
        "driver": lib_facts.driver_version(lib_facts._read(lib_facts.DRIVER_FILE)),
        "torch": torch_v, "torch_cuda": torch_cuda,
        "toolkit": _cuda_toolkit(),
        "triton": versions.get("triton"),
        "flashinfer": [versions.get("flashinfer-python"), versions.get("flashinfer-cubin"),
                       versions.get("flashinfer-jit-cache")],
        "deep_gemm": _deep_gemm_facts(),
        "package": package_version(),
        # An eager price holds the host's launch cost, so the CPU quota and the number of
        # servers sharing it are part of what a price was measured on (`_measure_watched`).
        "cpu": _cpu_facts(),
    }
    _FACTS[idx] = facts
    return facts


def _cpu_facts() -> dict:
    """The CPU quota in CPUs (None: no quota) and the TND servers sharing it."""
    from tnd import cpu_quota
    try:
        quota = cpu_quota.cpu_quota()
    except Exception:  # noqa: BLE001 -- an unreadable cgroup is "no quota"
        quota = None
    return {"quota": None if quota is None else round(float(quota), 2),
            "server_procs": cpu_quota.node_server_procs()}


def _fixed_cpu_quota() -> bool:
    """True when a cgroup CPU quota limits this process (a seam for tests)."""
    return _cpu_facts()["quota"] is not None


def canonical(obj: Any) -> Any:
    """``obj`` as plain JSON values: tuples and sets to lists (sets sorted), dict keys to
    strings, anything else that is not JSON to its ``str``."""
    if isinstance(obj, dict):
        return {str(k): canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [canonical(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((canonical(v) for v in obj), key=lambda v: json.dumps(v, sort_keys=True))
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def make_key(name: str, inputs: Mapping, code: Iterable = (), env_names: Iterable[str] = (),
             facts: Optional[dict] = None, device=None,
             env: Optional[Mapping[str, str]] = None) -> dict:
    """The key of one entry (module docstring)."""
    files = code_files(code)
    return canonical({
        "format": FORMAT,
        "name": name,
        "facts": environment_facts(device) if facts is None else facts,
        "code": {n: (file_digest(p) if p else "unresolved") for n, p in files},
        "env": flags_read_by([p for _, p in files], env=env, extra=env_names),
        "inputs": dict(inputs),
    })


def key_digest(key: Mapping) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entry_path(name: str, key: Mapping, root: Optional[str] = None) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return os.path.join(root or cache_dir(), safe, key_digest(key) + ".json")


def server_env_names(env: Optional[Mapping[str, str]] = None) -> list:
    """Every set ``TND_*`` name and ``PYTORCH_CUDA_ALLOC_CONF``: the flag key of a measurement
    that runs the whole server's forward (the memory probe, the graph families' eager prices).
    Per-run names are dropped later (`flags_read_by`)."""
    env = os.environ if env is None else env
    return sorted(n for n in env if n.startswith("TND_")) + ["PYTORCH_CUDA_ALLOC_CONF"]


def config_digest(config) -> Optional[str]:
    """SHA-256 of a model config (an HF config or a dict) without its path fields, so one model
    read from two places gives one digest."""
    if config is None:
        return None
    if hasattr(config, "to_dict"):
        d = config.to_dict()
    elif isinstance(config, dict):
        d = dict(config)
    else:
        d = dict(vars(config))
    d = {k: v for k, v in d.items() if not str(k).startswith("_") and "name_or_path" not in str(k)}
    return hashlib.sha256(json.dumps(canonical(d), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------
# read, write, lock


def load_entry(path: str, key: Mapping) -> tuple:
    """``(True, value, "")`` for a whole entry of this key; ``(False, None, why)`` otherwise,
    ``why`` = ``absent`` for no file."""
    try:
        with open(path, encoding="utf-8") as fh:
            entry = json.load(fh)
    except FileNotFoundError:
        return False, None, "absent"
    except (OSError, ValueError) as e:
        return False, None, f"unreadable ({type(e).__name__}: {e})"
    if not isinstance(entry, dict) or entry.get("format") != FORMAT or "value" not in entry:
        return False, None, "not an entry of this format"
    if entry.get("key") != canonical(dict(key)):
        return False, None, "its stored key is not this key"
    return True, entry["value"], ""


def write_entry(path: str, key: Mapping, value: Any, seconds: float = 0.0,
                evidence: Optional[Mapping] = None) -> None:
    """Write atomically (`write_json_atomic`). ``evidence``: how the value was measured
    (`tnd.gpu_timing.Watch.evidence`)."""
    entry = {"format": FORMAT, "name": key.get("name"), "key": canonical(dict(key)),
             "value": canonical(value), "measured_s": round(float(seconds), 3),
             "evidence": canonical(dict(evidence)) if evidence is not None else None,
             "written_at": _now(), "host": socket.gethostname(), "pid": os.getpid()}
    write_json_atomic(path, entry)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json_atomic(path: str, obj: Any) -> None:
    """A temp file in ``path``'s directory, fsync'd, then ``os.replace``: a reader sees the
    whole file or the previous one, never a torn one."""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix="." + os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    with contextlib.suppress(OSError):
        dfd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)


@contextlib.contextmanager
def entry_lock(path: str, name: str, timeout_s: Optional[float] = None):
    """Hold ``<path>.lock`` (an exclusive ``flock``) for the block. Yields True when held,
    False when it could not be taken within ``timeout_s`` (the caller measures anyway: two
    measurements of one entry are wasted work, never a wrong entry)."""
    timeout_s = wait_s() if timeout_s is None else timeout_s
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        # a cache directory that cannot be written never stops a start: measure unlocked
        logger.warning("startup cache: %s: no lock file (%s: %s); measuring without it", name,
                       type(e).__name__, e)
        yield False
        return
    held = False
    try:
        t0 = time.monotonic()
        told = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except BlockingIOError:
                if time.monotonic() - t0 >= timeout_s:
                    logger.warning("startup cache: %s: another process held its lock for %.0f s; "
                                   "measuring here as well", name, timeout_s)
                    break
                if not told:
                    logger.info("startup cache: %s: another process is measuring it; waiting "
                                "for its entry", name)
                    told = True
                time.sleep(0.2)
        yield held
    finally:
        if held:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---------------------------------------------------------------------------------------------
# the one entry point


def _measure_watched(name: str, measure: Callable[[], Any], describe: str = "") -> tuple:
    """``(value, watch, clean)``: ``measure()`` under `tnd.gpu_timing.watch`, run again (up to
    `MEASURE_TRIES` times) while a GPU timing in it was not proven GPU-bound or the CPU quota
    throttled the process. A try whose timings are all GPU-bound and whose only fault is a
    fixed cgroup CPU quota is kept and written under a key that holds that quota. ``clean`` False:
    the last value, never written."""
    from tnd import gpu_timing
    tag = f" [{describe}]" if describe else ""
    for attempt in range(1, MEASURE_TRIES + 1):
        with gpu_timing.watch() as w:
            value = measure()
        if w.clean:
            return value, w, True
        if w.host_bound == 0 and w.throttled and _fixed_cpu_quota():
            # Every GPU timing is proven GPU-bound; only a fixed cgroup CPU quota throttled
            # (23.04 of 192 CPUs, every try throttled, 3 walks of
            # 107.9 + 115.3 + 151.4 s, then nothing written). A second try meets the same
            # quota, and a throttled eager timing is what this node pays. The key carries the
            # quota and the server count (`environment_facts`), so the entry is reused only
            # under the same quota. Keep it; the entry carries the throttled periods.
            logger.info("startup cache: %s%s: measurement %d kept: %s; the CPU quota is a "
                        "property of this node, so it is not measured again", name, tag,
                        attempt, w.why())
            return value, w, True
        logger.warning("startup cache: %s%s: measurement %d of %d is not kept: %s; %s", name, tag,
                       attempt, MEASURE_TRIES, w.why(),
                       "measuring again" if attempt < MEASURE_TRIES
                       else "this start uses it, nothing is written")
    return value, w, False


def _hit(name, path, value, decode, on_hit, describe, note=""):
    out = decode(value) if decode is not None else value
    if on_hit is not None:
        on_hit(out)
    note_outcome(name, describe, True, path=path)
    logger.info("startup cache: hit %s%s%s (%s)", name, f" [{describe}]" if describe else "",
                note, path)
    return out


def measured(name: str, inputs: Mapping, measure: Callable[[], Any], *, code: Iterable = (),
             env_names: Iterable[str] = (), encode: Optional[Callable[[Any], Any]] = None,
             decode: Optional[Callable[[Any], Any]] = None,
             on_hit: Optional[Callable[[Any], None]] = None, device=None, lock: bool = True,
             describe: str = "", facts: Optional[dict] = None, root: Optional[str] = None):
    """The value of ``measure()``, from the cache when an entry with this key exists.

    ``encode`` turns the measured value into JSON values (default: as is); ``decode`` turns the
    stored JSON back into what ``measure`` returns, and must install any module state the
    measurement sets. ``on_hit`` runs after a hit's decode: the side effects of a measurement
    the serving path relies on (a buffer allocated, a warm call). A decode or ``on_hit`` that
    raises is logged and the value measured again. ``lock`` False: no file lock (the caller
    measures with collectives that peers wait on, so a peer must never wait on this lock).
    ``measure`` raising propagates and writes nothing."""
    m = mode()
    if m == "off":
        return measure()
    try:
        key = make_key(name, inputs, code=code, env_names=env_names, facts=facts, device=device)
        path = entry_path(name, key, root)
    except Exception as e:  # noqa: BLE001 -- no key: measure, keep nothing
        logger.warning("startup cache: %s: no key could be built (%s: %s); measuring, nothing "
                       "kept", name, type(e).__name__, e)
        note_outcome(name, describe, False, "no key")
        return measure()
    why = "TND_STARTUP_CACHE=refresh" if m == "refresh" else ""
    if m == "on":
        ok, value, why = load_entry(path, key)
        if ok:
            try:
                return _hit(name, path, value, decode, on_hit, describe)
            except Exception as e:  # noqa: BLE001 -- a bad entry is measured again
                why = f"its value did not install ({type(e).__name__}: {e})"
        if why != "absent":
            logger.warning("startup cache: %s: entry %s %s; measuring again", name, path, why)
        why = why or "no entry"
    lock_cm = entry_lock(path, name) if lock else contextlib.nullcontext(False)
    with lock_cm:
        if m == "on" and lock:
            ok, value, _ = load_entry(path, key)        # written while this process waited
            if ok:
                try:
                    return _hit(name, path, value, decode, on_hit, describe,
                                note=" (written by another process while this one waited)")
                except Exception:  # noqa: BLE001 -- measure it here
                    pass
        t0 = time.perf_counter()
        value, watch, clean = _measure_watched(name, measure, describe)
        dt = time.perf_counter() - t0
        stored = f"not written ({watch.why()})"
        if clean:
            try:
                write_entry(path, key, encode(value) if encode is not None else value, dt,
                            evidence=watch.evidence())
                ev = watch.evidence()
                stored = (f"written ({ev['gpu_bound']} of {ev['gpu']} GPU timings proven "
                          f"GPU-bound, {ev['eager']} eager, throttled periods "
                          f"{ev['throttled_periods']})")
            except Exception as e:  # noqa: BLE001 -- the measurement stands; the next start measures
                stored = "not written"
                logger.warning("startup cache: %s: could not write %s (%s: %s)", name, path,
                               type(e).__name__, e)
        logger.info("startup cache: miss %s%s (%s) -- measured in %.1f s, %s %s", name,
                    f" [{describe}]" if describe else "", why or "absent", dt, stored, path)
        note_outcome(name, describe, False, why or "absent", path=path)
    return value


def lookup(name: str, inputs: Mapping, *, code: Iterable = (), env_names: Iterable[str] = (),
           device=None, facts: Optional[dict] = None, root: Optional[str] = None,
           env: Optional[Mapping[str, str]] = None) -> tuple:
    """``(key, path, value or None)`` without measuring or locking: for a caller that must
    agree a hit with its peers before it acts on it (the memory probe under EP). ``value`` is
    None on a miss, with ``TND_STARTUP_CACHE=refresh``, or with the cache off (``key`` None)."""
    m = mode(env)
    if m == "off":
        return None, None, None
    try:
        key = make_key(name, inputs, code=code, env_names=env_names, facts=facts, device=device,
                       env=env)
        path = entry_path(name, key, root)
    except Exception as e:  # noqa: BLE001 -- no key: the caller measures, nothing kept
        logger.warning("startup cache: %s: no key could be built (%s: %s); measuring, nothing "
                       "kept", name, type(e).__name__, e)
        note_outcome(name, "", False, "no key")
        return None, None, None
    if m == "refresh":
        note_outcome(name, "", False, "TND_STARTUP_CACHE=refresh", path=path)
        return key, path, None
    ok, value, why = load_entry(path, key)
    if not ok and why != "absent":
        logger.warning("startup cache: %s: entry %s %s; measuring again", name, path, why)
    # one slot per entry file: a hit the caller later measures anyway (a peer missed) is
    # overwritten by `store`, a miss a later `measured` of the same key hits by its `_hit`
    note_outcome(name, "", ok, "" if ok else why, path=path)
    return key, path, value if ok else None


def store(name: str, key: Optional[Mapping], path: Optional[str], value: Any,
          seconds: float = 0.0, describe: str = "") -> None:
    """Write ``value`` under a key from `lookup` (nothing when the cache is off)."""
    if key is None or path is None:
        return
    prev = _OUTCOMES.get(_slot(name, path, ""))
    why = (prev[2] if prev and not prev[1] and prev[2] else
           "hit here, measured with the peers" if prev and prev[1] else "absent")
    try:
        write_entry(path, key, value, seconds)
    except Exception as e:  # noqa: BLE001
        logger.warning("startup cache: %s: could not write %s (%s: %s)", name, path,
                       type(e).__name__, e)
        note_outcome(name, describe, False, why + "; not written", path=path)
        return
    logger.info("startup cache: miss %s%s -- measured in %.1f s, written %s", name,
                f" [{describe}]" if describe else "", seconds, path)
    note_outcome(name, describe, False, why, path=path)


# ---------------------------------------------------------------------------------------------
# what this start reused: the tally, the run identity and the start-up line


#: ``{slot: (name, reused, why)}`` for this process, one slot per entry file (`_slot`); a later
#: outcome of one entry wins.
_OUTCOMES: dict = {}


def _slot(name: str, path: Optional[str], describe: str = "") -> str:
    """The tally slot of one entry: its file, else (no key could be built) name and label."""
    return str(path) if path else f"{name}\0{describe or ''}"


def note_outcome(name: str, describe: str, reused: bool, why: str = "",
                 path: Optional[str] = None) -> None:
    """Record that entry ``path`` of ``name`` was reused (a hit) or measured (``why``: the miss
    reason). ``describe`` only labels an entry that has no path."""
    _OUTCOMES[_slot(name, path, describe)] = (name, bool(reused), why or "")


def reset_outcomes() -> None:
    _OUTCOMES.clear()


def outcomes() -> dict:
    """``{"reused": {name: count}, "measured": {name: [reasons]}}`` of this process so far."""
    reused: dict = {}
    measured_: dict = {}
    for _, (name, ok, why) in sorted(_OUTCOMES.items(), key=lambda kv: (kv[1][0], kv[0])):
        if ok:
            reused[name] = reused.get(name, 0) + 1
        else:
            measured_.setdefault(name, [])
            if why not in measured_[name]:
                measured_[name].append(why)
    return {"reused": reused, "measured": measured_}


def gpu_inventory() -> Optional[dict]:
    """``{name: count}`` of the visible GPUs, read through torch; None without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        out: dict = {}
        for i in range(torch.cuda.device_count()):
            n = torch.cuda.get_device_name(i)
            out[n] = out.get(n, 0) + 1
        return out
    except Exception:  # noqa: BLE001 -- no torch, no driver
        return None


def model_identity(model: str, revision: Optional[str] = None,
                   model_dir: Optional[str] = None) -> dict:
    """A Hugging Face id with its revision, or a local directory with the digest of its
    ``config.json``. A hub snapshot directory (``.../snapshots/<commit>``) gives the revision
    when none was asked for."""
    model = str(model or "")
    if model and os.path.isdir(model):
        try:
            digest = file_digest(os.path.join(model, "config.json"))
        except OSError:
            digest = "unreadable"
        return {"path": os.path.realpath(model), "config": digest}
    rev = revision
    if not rev and model_dir:
        parts = os.path.normpath(str(model_dir)).split(os.sep)
        if len(parts) >= 2 and parts[-2] == "snapshots":
            rev = parts[-1]
    return {"id": model, "revision": rev or "default branch"}


def run_identity(model: str, revision: Optional[str] = None, model_dir: Optional[str] = None,
                 gpus: Optional[Mapping[str, int]] = None, driver: Optional[str] = None,
                 package: Optional[str] = None, torch_version: Optional[str] = None,
                 torch_cuda: Optional[str] = None) -> dict:
    """What one start runs: GPU names and counts, driver, model, package, torch and its CUDA.
    Unset arguments are read from this machine (no CUDA context beyond torch's own)."""
    if gpus is None:
        gpus = gpu_inventory()
    if driver is None:
        try:
            from tnd import lib_facts
            driver = lib_facts.driver_version(lib_facts._read(lib_facts.DRIVER_FILE))
        except Exception:  # noqa: BLE001
            driver = None
    if torch_version is None:
        try:
            import torch
            torch_version, torch_cuda = torch.__version__, torch.version.cuda
        except Exception:  # noqa: BLE001
            torch_version = torch_cuda = None
    return canonical({
        "gpus": dict(sorted((gpus or {}).items())),
        "driver": driver,
        "model": model_identity(model, revision, model_dir),
        "package": package if package is not None else package_version(),
        "torch": torch_version, "torch_cuda": torch_cuda,
    })


def run_record_path(identity: Mapping, root: Optional[str] = None) -> str:
    return os.path.join(root or cache_dir(), "runs", key_digest(identity) + ".json")


def _load_run_record(path: str, identity: Mapping) -> Optional[dict]:
    """The previous start's record of this identity, or None (absent, torn, or another key)."""
    try:
        with open(path, encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("identity") != canonical(dict(identity)):
        return None
    if not isinstance(rec.get("reused"), dict) or not isinstance(rec.get("measured"), dict):
        return None
    return rec


def _names(counts: Mapping[str, int]) -> str:
    return ", ".join(n if c == 1 else f"{n} x{c}" for n, c in counts.items())


def start_report(identity: Optional[Mapping] = None, root: Optional[str] = None,
                 env: Optional[Mapping[str, str]] = None) -> str:
    """The ``auto-config: start-up cache = ...`` line of this start, and the run record kept
    for ``identity`` (module docstring). Never raises; a record it cannot read or write is
    named in the line."""
    try:
        m = mode(env)
        if m == "off":
            return "auto-config: start-up cache = off -- TND_STARTUP_CACHE=0, every start measures"
        d = root or cache_dir(env)
        got = outcomes()
        reused, measured_ = got["reused"], got["measured"]
        n_reused = sum(reused.values())
        n_all = len(_OUTCOMES)
        if n_all == 0:
            head = "no entries -- nothing this model measures at start-up is cached"
        else:
            head = f"reused {n_reused} of {n_all} entries"
            if reused:
                head += f" ({_names(reused)})"
            if measured_:
                head += "; measured " + ", ".join(
                    f"{n} ({'; '.join(w for w in why if w) or 'absent'})"
                    for n, why in measured_.items())
        if m == "refresh":
            head += " (TND_STARTUP_CACHE=refresh)"
        tail = ""
        if identity is not None:
            path = run_record_path(identity, d)
            prev = _load_run_record(path, identity)
            if prev is None:
                tail = "; first start of this GPU, driver, model and version here"
            else:
                tail = (f"; the previous start of this GPU, driver, model and version "
                        f"({prev.get('written_at', '?')}) reused {sum(prev['reused'].values())}")
            try:
                write_json_atomic(path, {"identity": canonical(dict(identity)),
                                         "reused": reused, "measured": measured_,
                                         "written_at": _now(), "host": socket.gethostname()})
            except Exception as e:  # noqa: BLE001 -- the record is for the operator only
                tail += f"; run record not written ({type(e).__name__}: {e})"
        return f"auto-config: start-up cache = {head}{tail} -- {d}"
    except Exception as e:  # noqa: BLE001 -- a report must never stop a start
        return f"auto-config: start-up cache = unknown -- the report failed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------------------------
# DeepGEMM warm-ups: one call per kernel config


_MHC_LINE = re.compile(r"^(Mega \w+ mHC): T=\d+, (.*)$")
_LAYOUT_INFO = re.compile(r", LayoutInfo\(.*\)$")
_NOISE = re.compile(rb"^Making (\d+D )?TMA desc")   # DeepGEMM's chatter under DG_PRINT_CONFIGS


def split_config_line(line: str) -> tuple:
    """``(family, config)`` of one ``DG_PRINT_CONFIGS`` line, or ``(None, None)``.

    Two forms: ``Family(key...): config`` (GEMM, Mega MoE, the gate: the key names the shape
    and the row count, the config is what the kernel is compiled from; a GEMM's trailing
    ``LayoutInfo(...)`` is the heuristic's score, not compiled, and is dropped) and
    ``Mega normal mHC: T=<rows>, <config>`` (`mega_mhc`, printed on every call)."""
    line = line.strip()
    m = _MHC_LINE.match(line)
    if m:
        return m.group(1), m.group(2)
    i = line.find("): ")
    j = line.find("(")
    if i < 0 or j <= 0 or j > i:
        return None, None
    fam = line[:j]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*", fam):
        return None, None
    return fam, _LAYOUT_INFO.sub("", line[i + 3:])


def triton_class(rows: int) -> str:
    """The class Triton specialises an integer argument by: 1, a multiple of 16, or other. A
    TND Triton kernel the warm-up calls (an activation quantiser) compiles once per class."""
    return "1" if rows == 1 else ("16k" if rows % 16 == 0 else "other")


def warm_set(per_call: Sequence) -> list:
    """The row counts a warm-up must call so that every kernel the full sweep met is met again.

    ``per_call``: ``[(rows, [lines printed by that call], [extra (family, config) pairs])]`` in
    sweep order (the extra pairs optional: kernel parameters TND sets that DeepGEMM does not
    print, such as `mega_mhc`'s SM count). A call's identity is the set of its (family, config)
    pairs plus its Triton class (`triton_class`). A row count is kept when its identity was not
    seen earlier in the sweep, or when it printed nothing for a family the sweep printed
    elsewhere: DeepGEMM prints a GEMM's, the gate's and Mega MoE's config once per process per
    key (shape and row count), so a silent family met its key before the sweep and its config at
    this row count is unknown. No config line at all (a DeepGEMM build that does not print, or a
    failed capture): every row count is kept."""
    parsed, families = [], set()
    for item in per_call:
        rows, lines = int(item[0]), item[1]
        extra = item[2] if len(item) > 2 and item[2] else ()
        pairs = set()
        for ln in lines:
            fam, cfg = split_config_line(ln)
            if fam is not None:
                pairs.add((fam, cfg))
        fams = {f for f, _ in pairs}
        pairs |= {(str(f), str(c)) for f, c in extra}
        pairs.add(("TritonClass", triton_class(rows)))
        parsed.append((rows, frozenset(pairs), fams))
        families |= fams
    if not families:
        return [r for r, _, _ in parsed]
    seen: set = set()
    keep = []
    for rows, pairs, fams in parsed:
        if pairs not in seen or (families - fams):
            keep.append(rows)
        seen.add(pairs)
    return keep


_FFLUSH: list = []


def _libc_fflush() -> None:
    """``fflush(NULL)``: C stdio's buffers to their fds (DeepGEMM prints with ``printf``)."""
    if not _FFLUSH:
        try:
            _FFLUSH.append(ctypes.CDLL(None).fflush)
        except Exception:  # noqa: BLE001
            _FFLUSH.append(None)
    if _FFLUSH[0] is not None:
        with contextlib.suppress(Exception):
            _FFLUSH[0](None)


class _StdoutCapture:
    """The process's stdout (fd 1) sent to an unlinked temp file opened for appending, with
    ``DG_PRINT_CONFIGS=1``. `mark` returns the bytes written so far; `text` the bytes between
    two marks. `close` restores fd 1 and the variable and writes back every line that is neither
    a config line nor DeepGEMM's TMA chatter."""

    def __init__(self):
        import sys
        self._old = os.environ.get("DG_PRINT_CONFIGS")
        os.environ["DG_PRINT_CONFIGS"] = "1"
        with contextlib.suppress(Exception):
            sys.stdout.flush()
        _libc_fflush()
        fd, path = tempfile.mkstemp(prefix="tnd-dg-configs-", suffix=".txt")
        os.close(fd)
        self.fd = os.open(path, os.O_RDWR | os.O_APPEND)
        os.unlink(path)
        self._saved = os.dup(1)
        os.dup2(self.fd, 1)
        self._data = None

    def mark(self) -> int:
        _libc_fflush()
        return os.fstat(self.fd).st_size

    def _all(self) -> bytes:
        if self._data is None:
            chunks, pos = [], 0
            while True:
                b = os.pread(self.fd, 1 << 20, pos)
                if not b:
                    break
                chunks.append(b)
                pos += len(b)
            self._data = b"".join(chunks)
        return self._data

    def lines(self, lo: int, hi: int) -> list:
        return [ln.decode("utf-8", "replace") for ln in self._all()[lo:hi].split(b"\n") if ln]

    def close(self) -> None:
        _libc_fflush()
        data = self._all() if self._data is None else self._data
        os.dup2(self._saved, 1)
        os.close(self._saved)
        os.close(self.fd)
        if self._old is None:
            os.environ.pop("DG_PRINT_CONFIGS", None)
        else:
            os.environ["DG_PRINT_CONFIGS"] = self._old
        rest = [ln for ln in data.split(b"\n") if ln and not _NOISE.match(ln)
                and split_config_line(ln.decode("utf-8", "replace"))[0] is None]
        if rest:
            with contextlib.suppress(OSError):
                os.write(1, b"\n".join(rest) + b"\n")


def sweep_configs(rows: Sequence[int], call: Callable[[int], Any]) -> list:
    """``[(t, [config lines], [extra pairs])]``: ``call(t)`` for every ``t`` with DeepGEMM's
    config printing on. ``call`` may return a list of extra ``(family, config)`` pairs
    (`warm_set`); any other return value is ignored."""
    cap = _StdoutCapture()
    marks, extras = [cap.mark()], []
    try:
        for t in rows:
            got = call(t)
            # only a list or tuple is extra pairs: a call may return its kernel's output
            # (a tensor, whose truth value raises)
            extras.append(got if isinstance(got, (list, tuple)) else ())
            marks.append(cap.mark())
        per_call = []
        for i, t in enumerate(rows):
            lines = [ln for ln in cap.lines(marks[i], marks[i + 1])
                     if split_config_line(ln)[0] is not None]
            per_call.append((t, lines, list(extras[i])))
        return per_call
    finally:
        cap.close()


def warmed_rows(name: str, inputs: Mapping, rows: Sequence[int], call: Callable[[int], Any], *,
                code: Iterable = (), device=None, sync: Optional[Callable[[], None]] = None,
                describe: str = "", agree: Optional[Callable[[bool, Optional[list]], bool]] = None
                ) -> dict:
    """Call ``call(t)`` for the row counts a DeepGEMM warm-up needs (module docstring).

    Miss: every ``t`` of ``rows`` with config printing on (`sweep_configs`), the warm set
    recorded (`warm_set`). Hit: the warm set only. Returns ``{"rows": warm set, "swept":
    len(rows), "called": calls made, "hit": bool}``.

    ``agree(hit, warm_rows) -> bool``: under expert parallelism the calls are collective, so
    every rank must make the same calls. ``agree`` returns True only when every rank hit with
    the same warm set; otherwise every rank sweeps in full and writes its own entry. No file
    lock: a rank waiting on a lock held by a peer inside a collective would never return."""
    rows = [int(t) for t in rows]
    key = path = cached = None
    if mode() != "off":
        try:
            key, path, cached = lookup(name, inputs, code=code, device=device)
        except Exception as e:  # noqa: BLE001 -- no key: the full sweep, nothing kept
            logger.warning("startup cache: %s: no key could be built (%s: %s); full sweep",
                           name, type(e).__name__, e)
            key = path = cached = None
    warm = None
    if isinstance(cached, dict) and isinstance(cached.get("rows"), list):
        warm = [int(t) for t in cached["rows"]]
        if not set(warm) <= set(rows):
            warm = None                          # an entry for other rows: sweep
    if agree is not None and not agree(warm is not None, warm):
        warm = None
    tag = f" [{describe}]" if describe else ""
    if warm is not None:
        t0 = time.perf_counter()
        for t in warm:
            call(t)
        if sync is not None:
            sync()
        note_outcome(name, describe, True, path=path)
        logger.info("startup cache: hit %s%s -- %d of %d row counts called (one per kernel "
                    "config), %.1f s (%s)", name, tag, len(warm), len(rows),
                    time.perf_counter() - t0, path)
        return {"rows": warm, "swept": len(rows), "called": len(warm), "hit": True}
    t0 = time.perf_counter()
    per_call = sweep_configs(rows, call)
    if sync is not None:
        sync()
    ws = warm_set(per_call)
    dt = time.perf_counter() - t0
    fams = sorted({split_config_line(ln)[0] for _, ls, _ in per_call for ln in ls} - {None})
    if key is not None:
        store(name, key, path, {"rows": ws, "swept": len(rows), "families": fams}, dt,
              describe=f"{describe + '; ' if describe else ''}{len(ws)} of {len(rows)} row counts "
                       f"bring a new kernel config ({', '.join(fams) or 'no config lines'})")
    return {"rows": ws, "swept": len(rows), "called": len(rows), "hit": False}

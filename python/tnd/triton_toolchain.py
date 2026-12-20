"""Pick a ptxas that can target this GPU, before Triton compiles anything.

Triton compiles every ``@triton.jit`` kernel to PTX and hands the PTX to a
``ptxas`` it ships next to its backend. That bundled ptxas can be too old for
the card. torch 2.8 pins Triton 3.4.0, whose bundled ptxas is 12.8.93, and 12.8
does not know compute capability 10.3 (B300):

    ptxas fatal   : Value 'sm_103a' is not defined for option 'gpu-name'

Triton reports any ptxas exit 255 as ``PTXASError: Internal Triton PTX codegen
error``. On a 2x B300 node with torch 2.8.0+cu128 (2026-11-29) the FlashMLA probe
and 20 of 37 V4 GPU tests failed this way.

``select_ptxas`` decides which ptxas Triton uses, and ``apply`` writes that
choice into the environment variable Triton reads, before the first compile.

1. Ask Triton which binary and which variable it uses for this arch. Triton 3.4
   reads ``knobs.nvidia.ptxas`` (``TRITON_PTXAS_PATH``) for every arch. From 3.6
   on, an arch >= 100 reads ``knobs.nvidia.ptxas_blackwell``
   (``TRITON_PTXAS_BLACKWELL_PATH``). ``triton.backends.nvidia.compiler.get_ptxas``
   is asked directly, so no Triton version table lives here.
2. **needed**: the bundled binary rejects ``--gpu-name sm_XYa`` by name. When it
   does not, the bundled binary stays (an override that is not needed is pure
   risk: on a B200 a ptxas 13.0 override cost 0/200 requests, 2026-08-23).
3. Candidates, first usable wins:
   ``<purelib>/nvidia/cuda_nvcc/bin/ptxas`` (the cu12 ``nvidia-cuda-nvcc-cu12``
   wheel), ``<purelib>/nvidia/cuNN/bin/ptxas`` (the cu13 wheel tree),
   ``$CUDA_HOME/bin/ptxas``, ``/usr/local/cuda*/bin/ptxas`` (newest first).
4. **usable** needs all three: Triton's own ``ptx_get_version`` accepts the
   candidate's release (Triton 3.4 raises on 13.x); the candidate accepts
   ``--gpu-name sm_XYa``; and one real compile succeeds in a subprocess (a small
   ``tl.dot`` kernel for ``GPUTarget("cuda", cap, 32)`` with the variable set).
   The compile is there because the first two can pass while Triton's LLVM still
   emits code the candidate rejects (vLLM #30245, a GB300 ``tcgen05.wait.st``).
5. A value the operator set is respected and logged as ``override``.
6. Needed and nothing usable: ``source == "none"``. ``refusal_for`` then gives
   the text a Triton-dependent model refuses with.

The decision is cached per process, and on disk per (Triton version, Triton
directory, arch, candidate set), so the subprocess compile is paid once per host.
The disk cache lives under ``$TRITON_CACHE_DIR`` when it is set, else under the
user cache dir. A "none" decision is not kept on disk, and neither is a test
compile that timed out or could not start: either may come from a loaded host,
and keeping it would refuse every later start until a ptxas file changed.

This module imports nothing from ``tnd`` and does not import torch. It reads the
compute capability through NVML, which does not create a CUDA context (a fork
after it is still safe). ``tnd-cuda-env --export`` runs it as a script:
``python -m tnd.triton_toolchain --export``.

UNMEASURED: whether Triton 3.4 with ptxas 12.9 computes correct results on
sm_103. Upstream declined to ship this pairing for "known functional
regressions" (triton-lang/triton PR #7964). The compile check proves the code
assembles, not that it is right.
"""
import argparse
import ctypes
import dataclasses
import glob
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from typing import Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

logger = logging.getLogger("tnd.triton_toolchain")

# The variable Triton 3.4 and 3.5 read for every arch. Used only when Triton
# cannot be asked (a Triton without `knobs`, before 3.4).
LEGACY_ENV = "TRITON_PTXAS_PATH"

# Sources a Decision can carry.
BUNDLED, OVERRIDE, WHEEL, CUDA_HOME, SYSTEM, NONE = (
    "bundled", "override", "wheel", "cuda_home", "system", "none")
_CHOSEN = (WHEEL, CUDA_HOME, SYSTEM)

# The text ptxas prints for an arch it does not know. ptxas exits 255 for this
# and for a missing input file alike, so the text decides, not the exit code.
_UNKNOWN_ARCH = "not defined for option"

# Seconds for one `ptxas --version` / `--gpu-name` probe. These return in
# milliseconds; the bound only stops a hung binary from hanging the start.
_PROBE_TIMEOUT_S = 30
# Seconds for the subprocess compile: one import of Triton plus one small kernel.
# 0.6 s measured offline (Triton 3.4.0, ptxas 12.9.86, sm_103, 2026-11-29); the
# bound is two orders above it so a loaded host does not read as "unusable".
_COMPILE_TIMEOUT_S = 120

FIX_HINT = ("install a ptxas that knows this GPU into this environment: "
            "`pip install 'nvidia-cuda-nvcc-cu12>=12.9'` (torch built for CUDA 12; "
            "`tnd-cuda-env --ensure` does it), or move to torch>=2.10, whose Triton "
            "ships a ptxas that targets sm_103a")

_PROBE_SRC = '''\
import sys
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _tnd_ptxas_probe(a, b, c):
    i = tl.arange(0, 16)
    x = tl.load(a + i[:, None] * 16 + i[None, :])
    y = tl.load(b + i[:, None] * 16 + i[None, :])
    tl.store(c + i[:, None] * 16 + i[None, :], tl.dot(x, y))


src = ASTSource(fn=_tnd_ptxas_probe,
                signature={"a": "*fp16", "b": "*fp16", "c": "*fp32"}, constexprs={})
kernel = triton.compile(src, target=GPUTarget("cuda", int(sys.argv[1]), 32))
assert kernel.asm.get("cubin"), "no cubin"
print("ok")
'''


@dataclasses.dataclass(frozen=True)
class Decision:
    """Which ptxas Triton uses on this host, and why.

    ``env_var`` is the variable Triton reads for this arch. ``path`` and
    ``version`` name the binary (``None`` when ``source == "none"``).
    ``needed`` is True when the bundled binary rejects ``arch``.
    """
    env_var: str
    path: Optional[str]
    version: Optional[str]
    reason: str
    source: str
    arch: str
    needed: bool
    triton_version: Optional[str] = None

    @property
    def usable(self) -> bool:
        return self.source != NONE

    @property
    def exports(self) -> bool:
        """True when auto-config chose a binary other than the bundled one."""
        return self.source in _CHOSEN

    def log_line(self) -> str:
        return (f"auto-config: triton ptxas = {self.path or 'none'} "
                f"({self.version or '-'}), {self.reason}")

    def export_line(self) -> str:
        return f"export {self.env_var}={shlex.quote(self.path or '')}"

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["usable"] = self.usable
        return d


@dataclasses.dataclass
class TritonView:
    """What this module asks Triton. Built by ``triton_view``; tests pass their own."""
    version: str
    env_var: str
    bundled: str
    sm_arch: Callable[[int], str]
    ptx_ok: Callable[[str], bool]
    directory: str = ""


# --------------------------------------------------------------------------- probes

def _run(argv: Sequence[str], env: Optional[Mapping[str, str]] = None,
         timeout: float = _PROBE_TIMEOUT_S) -> Tuple[int, str]:
    """(exit code, stdout+stderr). An exec failure or a timeout is (-1, text)."""
    try:
        p = subprocess.run(list(argv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=dict(env) if env is not None else None, timeout=timeout,
                           check=False)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError) as e:
        return -1, f"{type(e).__name__}: {e}"


def ptxas_version(path: str, run=_run) -> Optional[str]:
    """``"12.8"`` from ``ptxas --version`` (the form Triton's knobs parse), or None."""
    rc, out = run([path, "--version"])
    m = re.search(r"release (\d+\.\d+)", out)
    return m.group(1) if (rc == 0 and m) else None


def rejects_arch(path: str, arch: str, run=_run) -> bool:
    """True when ``path`` rejects ``--gpu-name arch`` by name.

    An unknown arch is refused before the input is read, so ``/dev/null`` is
    enough. ptxas exits 255 both for an unknown arch and for the empty input; the
    message tells them apart."""
    _, out = run([path, "--gpu-name", arch, "-o", os.devnull, os.devnull])
    return _UNKNOWN_ARCH in out


def compile_ok(env_var: str, path: str, cap: int, run=_run,
               python: str = sys.executable) -> Tuple[bool, str, bool]:
    """Compile one ``tl.dot`` kernel for ``cap`` with ``env_var=path``, in a subprocess.

    A fresh ``TRITON_CACHE_DIR`` forces a real compile. Returns (ok, last line,
    transient). ``transient`` is True when the subprocess timed out or could not
    start (``_run`` returned -1): that says nothing about the binary, so the
    verdict must not be kept on disk."""
    with tempfile.TemporaryDirectory(prefix="tnd-ptxas-probe-") as td:
        script = os.path.join(td, "probe.py")
        with open(script, "w") as f:
            f.write(_PROBE_SRC)
        env = dict(os.environ)
        env[env_var] = path
        env["TRITON_CACHE_DIR"] = os.path.join(td, "cache")
        rc, out = run([python, script, str(cap)], env=env, timeout=_COMPILE_TIMEOUT_S)
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    return rc == 0 and last == "ok", last[:300], rc == -1


# ------------------------------------------------------------------ the GPU's arch

def _nvml_capability(index_hint: Optional[str]) -> Optional[Tuple[int, int]]:
    """Compute capability of one GPU through NVML (no CUDA context), or None."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None
    if nvml.nvmlInit_v2() != 0:
        return None
    try:
        handle = ctypes.c_void_p()
        if index_hint and index_hint.startswith(("GPU-", "MIG-")):
            rc = nvml.nvmlDeviceGetHandleByUUID(index_hint.encode(), ctypes.byref(handle))
        else:
            idx = int(index_hint) if index_hint and index_hint.isdigit() else 0
            rc = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(handle))
        if rc != 0:
            return None
        major, minor = ctypes.c_int(), ctypes.c_int()
        if nvml.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major),
                                                   ctypes.byref(minor)) != 0:
            return None
        return int(major.value), int(minor.value)
    except (AttributeError, ValueError, OSError):
        return None
    finally:
        try:
            nvml.nvmlShutdown()
        except (AttributeError, OSError):
            pass


def detect_capability(env: Mapping[str, str] = os.environ) -> Optional[Tuple[int, int]]:
    """The first visible GPU's compute capability, or None when no GPU is visible.

    A process that already holds a CUDA context asks torch. Otherwise NVML, which
    does not create a context. ``CUDA_VISIBLE_DEVICES`` picks the device (its
    first entry); an empty value means no GPU."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            return tuple(torch.cuda.get_device_capability())  # type: ignore[return-value]
    except Exception:  # noqa: BLE001 -- fall through to NVML
        pass
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        first = visible.split(",")[0].strip()
        if not first or first == "-1":
            return None
        return _nvml_capability(first)
    return _nvml_capability(None)


# ------------------------------------------------------------------- ask Triton

def _triton_dir() -> Optional[str]:
    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def _tool_default(d) -> str:
    """The bundled path behind one ``env_nvidia_tool`` knob.

    Triton 3.4 exposes it as the method ``default()``. Triton 3.5 and 3.6 store
    it as the attribute ``default_path`` and have no ``default`` (``knobs.py``
    of v3.5.0 and v3.6.0, class ``env_nvidia_tool``)."""
    path = getattr(d, "default_path", None)
    if isinstance(path, str) and path:
        return path
    return d.default()


def ptxas_knob(knobs_mod, compiler_mod, cap: int,
               environ: MutableMapping[str, str]) -> Tuple[str, str]:
    """(env var, bundled path) Triton uses for ``cap`` (e.g. 103).

    Asks ``compiler.get_ptxas`` with every ptxas variable cleared, then matches
    the binary it returns against each ptxas knob's default. Triton 3.4's
    ``get_ptxas()`` takes no arch and returns ``knobs.nvidia.ptxas``; 3.6's
    ``get_ptxas(arch)`` returns ``ptxas_blackwell`` for arch >= 100."""
    tool_cls = getattr(knobs_mod, "env_nvidia_tool")
    tools = {name: d for name, d in vars(type(knobs_mod.nvidia)).items()
             if isinstance(d, tool_cls) and name.startswith("ptxas")}
    if not tools:
        raise LookupError("Triton's knobs name no ptxas")
    get = getattr(compiler_mod, "get_ptxas", None)
    chosen = None
    if get is not None:
        try:
            takes_arch = len(inspect.signature(get).parameters) > 0
        except (TypeError, ValueError):
            takes_arch = False
        saved = {d.key: environ.pop(d.key) for d in tools.values() if d.key in environ}
        try:
            tool = get(cap) if takes_arch else get()
            got = os.path.realpath(tool.path)
            for d in tools.values():
                if os.path.realpath(_tool_default(d)) == got:
                    chosen = d
                    break
        except Exception:  # noqa: BLE001 -- a missing bundled binary raises; fall back below
            chosen = None
        finally:
            environ.update(saved)
    if chosen is None:
        # Triton could not be asked (its bundled binary is missing). The knob
        # names still say which one an arch >= 100 reads when there are two.
        name = "ptxas_blackwell" if ("ptxas_blackwell" in tools and cap >= 100) else "ptxas"
        chosen = tools.get(name) or next(iter(tools.values()))
    return chosen.key, _tool_default(chosen)


def triton_view(cap: int, environ: MutableMapping[str, str] = os.environ) -> Optional[TritonView]:
    """Ask the installed Triton, or None when Triton is not installed."""
    directory = _triton_dir()
    if directory is None:
        return None
    try:
        version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    from triton.backends.nvidia import compiler as nvc  # noqa: PLC0415
    try:
        import triton.knobs as knobs  # noqa: PLC0415
        env_var, bundled = ptxas_knob(knobs, nvc, cap, environ)
    except (ImportError, LookupError, AttributeError):
        env_var = LEGACY_ENV
        bundled = os.path.join(directory, "backends", "nvidia", "bin", "ptxas")

    def sm_arch(c: int) -> str:
        f = getattr(nvc, "sm_arch_from_capability", None)
        return f(c) if f else f"sm_{c}{'a' if c >= 90 else ''}"

    def ptx_ok(ver: str) -> bool:
        try:
            nvc.ptx_get_version(ver)
            return True
        except Exception:  # noqa: BLE001 -- Triton raises RuntimeError for a CUDA it cannot map
            return False

    return TritonView(version=version, env_var=env_var, bundled=bundled,
                      sm_arch=sm_arch, ptx_ok=ptx_ok, directory=directory)


# ------------------------------------------------------------------ candidates

def _purelibs() -> List[str]:
    out = []
    for p in (sysconfig.get_paths().get("purelib"), os.path.dirname(_triton_dir() or "")):
        if p and os.path.isdir(p) and p not in out:
            out.append(p)
    return out


def _version_key(path: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", path)
    return tuple(int(n) for n in nums)


def candidates(env: Mapping[str, str] = os.environ,
               purelibs: Optional[Sequence[str]] = None,
               system_glob: str = "/usr/local/cuda*/bin/ptxas") -> List[Tuple[str, str]]:
    """(source, path) of every ptxas to try, in order, existing and executable."""
    found: List[Tuple[str, str]] = []
    for lib in (purelibs if purelibs is not None else _purelibs()):
        found.append((WHEEL, os.path.join(lib, "nvidia", "cuda_nvcc", "bin", "ptxas")))
        for p in sorted(glob.glob(os.path.join(lib, "nvidia", "cu[0-9]*", "bin", "ptxas")),
                        key=_version_key, reverse=True):
            found.append((WHEEL, p))
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if env.get(var):
            found.append((CUDA_HOME, os.path.join(env[var], "bin", "ptxas")))
    system = sorted(glob.glob(system_glob), key=_version_key, reverse=True)
    # `/usr/local/cuda` (no version) is usually a link to the newest tree: try it first.
    system.sort(key=lambda p: os.path.basename(os.path.dirname(os.path.dirname(p))) != "cuda")
    found.extend((SYSTEM, p) for p in system)
    out, seen = [], set()
    for source, path in found:
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        out.append((source, path))
    return out


# ------------------------------------------------------------------ disk cache

def cache_path(env: Mapping[str, str] = os.environ) -> str:
    base = env.get("TRITON_CACHE_DIR")
    if base:
        return os.path.join(base, "tnd-ptxas-select.json")
    xdg = env.get("XDG_CACHE_HOME") or os.path.join(env.get("HOME") or "/root", ".cache")
    return os.path.join(xdg, "tnd", "triton-ptxas-select.json")


def _stamp(path: str) -> str:
    try:
        st = os.stat(path)
        return f"{os.path.realpath(path)}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return f"{path}:missing"


def _key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def _load(path: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _store(path: str, data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tnd-ptxas-", dir=os.path.dirname(path))
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        pass  # a read-only home only costs the probe again


# ------------------------------------------------------------------ the decision

def decide(cap: Tuple[int, int], view: TritonView, env: Mapping[str, str],
           cands: Sequence[Tuple[str, str]], *, run=_run,
           compile_check=compile_ok, cache: Optional[dict] = None) -> Decision:
    """The rule, with every probe injected. ``cache`` holds compile verdicts."""
    cap_int = cap[0] * 10 + cap[1]
    arch = view.sm_arch(cap_int)
    base = dict(env_var=view.env_var, arch=arch, triton_version=view.version)

    user = (env.get(view.env_var) or "").strip()
    if user:
        return Decision(path=user, version=ptxas_version(user, run), source=OVERRIDE,
                        needed=False, reason=f"{view.env_var} is set in the environment "
                        f"(not chosen by auto-config)", **base)

    bundled_ok = os.path.isfile(view.bundled) and os.access(view.bundled, os.X_OK)
    bundled_ver = ptxas_version(view.bundled, run) if bundled_ok else None
    needed = (not bundled_ok) or rejects_arch(view.bundled, arch, run)
    if not needed:
        return Decision(path=view.bundled, version=bundled_ver, source=BUNDLED, needed=False,
                        reason=f"Triton {view.version}'s bundled ptxas targets {arch}", **base)

    why_bundled = (f"Triton {view.version}'s bundled ptxas {bundled_ver or '?'} rejects {arch}"
                   if bundled_ok else f"Triton {view.version} has no bundled ptxas at "
                   f"{view.bundled}")
    rejected: List[str] = []
    for source, path in cands:
        ver = ptxas_version(path, run)
        if ver is None:
            rejected.append(f"{path} (no version)")
            continue
        if not view.ptx_ok(ver):
            rejected.append(f"{path} ({ver}: Triton {view.version} cannot map this CUDA "
                            f"to a PTX version)")
            continue
        if rejects_arch(path, arch, run):
            rejected.append(f"{path} ({ver}: rejects {arch})")
            continue
        ck = _key("compile", view.version, view.directory, view.env_var, _stamp(path),
                  str(cap_int))
        verdict = (cache or {}).get(ck)
        if verdict is None:
            res = compile_check(view.env_var, path, cap_int)
            ok, last = res[0], res[1]
            transient = len(res) > 2 and bool(res[2])
            verdict = {"ok": ok, "last": last}
            if cache is not None and not transient:
                # A timeout or an exec failure is not a property of the binary:
                # keeping it would refuse every later start on this host.
                cache[ck] = verdict
        if not verdict["ok"]:
            rejected.append(f"{path} ({ver}: the test compile failed: {verdict['last']})")
            continue
        return Decision(path=path, version=ver, source=source, needed=True,
                        reason=f"{why_bundled}; this one passed Triton's version table, "
                               f"the {arch} probe and a test compile; set {view.env_var}",
                        **base)
    tried = "; ".join(rejected) if rejected else "no candidate ptxas found"
    return Decision(path=None, version=None, source=NONE, needed=True,
                    reason=f"{why_bundled} and no other ptxas is usable ({tried}). Fix: {FIX_HINT}",
                    **base)


_PROCESS: Dict[str, Optional[Decision]] = {}


def select_ptxas(capability=None, *, env: Optional[MutableMapping[str, str]] = None,
                 view: Optional[TritonView] = None,
                 cands: Optional[Sequence[Tuple[str, str]]] = None,
                 run=_run, compile_check=compile_ok,
                 use_cache: bool = True) -> Optional[Decision]:
    """The Decision for ``capability`` (a ``(major, minor)`` tuple, a
    ``torch.device``/index, or None for the first visible GPU).

    Returns None when there is nothing to decide: no GPU, or no Triton.
    Cached per process and on disk (see the module docstring)."""
    env = os.environ if env is None else env
    cap = _as_capability(capability, env)
    if cap is None:
        return None
    if view is None:
        try:
            view = triton_view(cap[0] * 10 + cap[1], env)
        except Exception as e:  # noqa: BLE001 -- a broken Triton must not stop the start
            logger.warning("auto-config: triton ptxas = unknown -- asking Triton failed: %s", e)
            return None
        if view is None:
            return None
    cands = candidates(env) if cands is None else cands
    user = (env.get(view.env_var) or "").strip()
    pkey = _key(str(cap), view.version, view.directory, view.env_var, user,
                *[_stamp(p) for _, p in cands])
    if use_cache and pkey in _PROCESS:
        return _PROCESS[pkey]

    store = cache_path(env)
    disk = _load(store) if use_cache else {}
    decisions = disk.setdefault("decisions", {})
    compiles = disk.setdefault("compiles", {})
    dkey = _key(str(cap), view.version, view.directory, view.env_var, _stamp(view.bundled),
                *[_stamp(p) for _, p in cands])
    hit = decisions.get(dkey) if use_cache else None
    decision: Optional[Decision] = None
    if user and hit and hit.get("path") == user and hit.get("source") in _CHOSEN:
        # The value came from this rule in a parent process (tnd-cuda-env --export,
        # or the launcher's own Python): report the choice, not an operator override.
        decision = Decision(**{k: hit[k] for k in _FIELDS})
        decision = dataclasses.replace(
            decision, reason=decision.reason + " (inherited from the parent process)")
    elif not user and hit:
        decision = Decision(**{k: hit[k] for k in _FIELDS})
    if decision is None:
        decision = decide(cap, view, env, cands, run=run, compile_check=compile_check,
                          cache=compiles if use_cache else None)
        if use_cache and decision.source not in (OVERRIDE, NONE):
            decisions[dkey] = dataclasses.asdict(decision)
            _store(store, disk)
        elif use_cache:
            # An override is the operator's, and "none" may come from a probe that
            # timed out: neither is kept, so the next start asks again. Compile
            # verdicts that are facts about a binary are still kept.
            _store(store, disk)
    if use_cache:
        _PROCESS[pkey] = decision
    return decision


_FIELDS = tuple(f.name for f in dataclasses.fields(Decision))


def _as_capability(capability, env) -> Optional[Tuple[int, int]]:
    if capability is None:
        return detect_capability(env)
    if isinstance(capability, (tuple, list)) and len(capability) == 2:
        return int(capability[0]), int(capability[1])
    if isinstance(capability, int) and capability >= 20:
        # 103 -> (10, 3). No GPU has compute capability below 2.0, and no node has
        # 20 GPUs per process, so an int this large is a capability, not an index.
        return capability // 10, capability % 10
    torch = sys.modules.get("torch")
    if torch is not None:  # a torch.device or a device index
        dev = torch.device(capability) if not isinstance(capability, int) else capability
        if getattr(dev, "type", "cuda") != "cuda":
            return None
        return tuple(torch.cuda.get_device_capability(dev))  # type: ignore[return-value]
    return detect_capability(env)


# ------------------------------------------------------------------ apply / refuse

_APPLIED: Dict[str, object] = {"decision": None, "logged": False, "done": False}


def _logging_ready(log: logging.Logger) -> bool:
    lg: Optional[logging.Logger] = log
    while lg is not None:
        if lg.handlers:
            return True
        if not lg.propagate:
            return False
        lg = lg.parent
    return False


def report(log: logging.Logger = logger) -> None:
    """Log the decision's one line, once per process. ``apply`` calls it; a caller
    that sets up logging later (the model loader) calls it again so a line held
    back at import time is not lost."""
    d = _APPLIED["decision"]
    if d is None or _APPLIED["logged"] or not _logging_ready(log):
        return
    _APPLIED["logged"] = True
    log.log(logging.WARNING if d.source == NONE else logging.INFO, "%s", d.log_line())


def apply(env: Optional[MutableMapping[str, str]] = None, capability=None,
          log: logging.Logger = logger, **kw) -> Optional[Decision]:
    """Decide once per process and write the chosen path into Triton's variable.
    Never raises: a failed probe is logged and Triton keeps its bundled ptxas."""
    env = os.environ if env is None else env
    if _APPLIED["done"] and capability is None and not kw:
        report(log)
        return _APPLIED["decision"]  # type: ignore[return-value]
    try:
        d = select_ptxas(capability, env=env, **kw)
    except Exception as e:  # noqa: BLE001
        log.warning("auto-config: triton ptxas = unknown -- the selection failed: %s", e)
        d = None
    if d is not None and d.exports and not (env.get(d.env_var) or "").strip():
        env[d.env_var] = d.path  # type: ignore[assignment]
    _APPLIED.update(decision=d, done=True)
    report(log)
    return d


def refusal_for(architecture: str, decision: Optional[Decision] = None) -> Optional[str]:
    """The refusal text for a model whose every step runs Triton, or None.

    Refuses only when a ptxas was needed and none is usable. No GPU, no Triton
    and an operator override all return None."""
    d = decision if decision is not None else _APPLIED["decision"]
    if d is None or d.source != NONE:
        return None
    return (f"auto-config: refused -- {architecture} runs Triton kernels on every step, "
            f"and no ptxas on this host can target {d.arch}: {d.reason}")


class TritonToolchainRefusal(RuntimeError):
    """A model that needs Triton, on a host where Triton cannot target the GPU."""


def require_for(architecture: str) -> None:
    """Raise ``TritonToolchainRefusal`` when ``refusal_for`` has a text."""
    apply()
    why = refusal_for(architecture)
    if why:
        raise TritonToolchainRefusal(why)


# ------------------------------------------------------- the launcher Triton builds on the host
#
# Before Triton launches a kernel it builds a small C module (`cuda_utils`, then one launcher per
# kernel signature) with the host C compiler and this Python's headers: triton/runtime/build.py
# `_build` (3.4). It takes `CC`, else `gcc`, else `clang` (never `cc`), and adds the default
# sysconfig scheme's include directory, Debian's `posix_local` read as `posix_prefix`. Missing
# either, the first kernel launch raises `CalledProcessError` or "Failed to find C compiler".
# The sampler's argmax is a Triton kernel with no fallback (tnd/kernels/argmax_rows.py), so the
# server dies on its first request. Seen on a GCP L4 (2026-12-17): a venv from Ubuntu's
# /usr/bin/python3.12 without python3-dev, `Python.h: No such file or directory`.

# "warn" turns the launcher refusal into a warning.
LAUNCHER_CHECK_ENV = "TND_TRITON_LAUNCHER_CHECK"
LAUNCHER_FIX = ("install a C compiler and this Python's headers (Debian/Ubuntu: apt-get install gcc python3-dev; "
                "Fedora/RHEL: dnf install gcc python3-devel), or run qix with uv's own Python, which carries its "
                "headers (uv venv --python-preference only-managed)")


def python_include_dir() -> Optional[str]:
    """The directory Triton 3.4 passes as ``-I`` for Python.h, or None when sysconfig cannot say."""
    try:
        get_scheme = getattr(sysconfig, "get_default_scheme", None) or getattr(sysconfig, "_get_default_scheme")
        scheme = get_scheme()
        if scheme == "posix_local":
            scheme = "posix_prefix"
        return sysconfig.get_paths(scheme=scheme)["include"]
    except Exception:  # noqa: BLE001 -- an odd Python build; the caller reports no headers
        return None


def launcher_compiler(env: Mapping[str, str] = os.environ) -> Optional[str]:
    """The C compiler Triton 3.4 builds its launcher with: ``CC``, else ``gcc``, else ``clang``."""
    if env.get("CC"):
        return env["CC"]
    path = env.get("PATH")
    return shutil.which("gcc", path=path) or shutil.which("clang", path=path)


def launcher_missing(env: Mapping[str, str] = os.environ) -> List[str]:
    """What the launcher build lacks on this host: [] when it has a compiler and Python.h."""
    missing = []
    if not launcher_compiler(env):
        missing.append("no C compiler (CC, gcc or clang)")
    inc = python_include_dir()
    if not inc or not os.path.isfile(os.path.join(inc, "Python.h")):
        missing.append(f"no Python.h in {inc or 'this Python'}")
    return missing


def launcher_refusal(env: Mapping[str, str] = os.environ) -> Optional[str]:
    """The refusal text when Triton is installed, a GPU is visible and the launcher cannot build."""
    if importlib.util.find_spec("triton") is None or detect_capability(env) is None:
        return None
    missing = launcher_missing(env)
    if not missing:
        return None
    return ("auto-config: refused -- Triton cannot build the small C launcher every Triton kernel needs ("
            + " and ".join(missing) + "), so the first request would crash. Fix: " + LAUNCHER_FIX)


def require_launcher(env: Optional[Mapping[str, str]] = None, log: logging.Logger = logger) -> None:
    """Raise ``TritonToolchainRefusal`` when ``launcher_refusal`` has a text; with
    ``TND_TRITON_LAUNCHER_CHECK=warn``, log it and go on."""
    env = os.environ if env is None else env
    why = launcher_refusal(env)
    if not why:
        return
    if (env.get(LAUNCHER_CHECK_ENV) or "").strip().lower() == "warn":
        log.warning("%s (%s=warn: starting anyway)", why, LAUNCHER_CHECK_ENV)
        return
    raise TritonToolchainRefusal(f"{why}. To start anyway: {LAUNCHER_CHECK_ENV}=warn")


# ------------------------------------------------------------------ command line

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tnd.triton_toolchain",
                                 description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true",
                      help="print the `export VAR=path` line when auto-config chose a ptxas")
    mode.add_argument("--json", action="store_true", help="print the decision as JSON")
    ap.add_argument("--capability", help="MAJOR.MINOR instead of the first visible GPU")
    args = ap.parse_args(argv)
    cap = None
    if args.capability:
        ma, mi = args.capability.split(".", 1)
        cap = (int(ma), int(mi))
    d = select_ptxas(cap)
    if d is not None:
        print("[tnd-triton-toolchain] " + d.log_line(), file=sys.stderr)
    if args.json:
        print(json.dumps(d.to_json() if d else None, sort_keys=True))
    elif args.export:
        if d is not None and d.exports:
            print(d.export_line())
    elif d is not None:
        print(d.log_line())
    return 0


if __name__ == "__main__":
    sys.exit(main())

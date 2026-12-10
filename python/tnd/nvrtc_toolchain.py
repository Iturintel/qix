"""Check that torch's run-time compiler (NVRTC) can target this GPU.

Some torch CUDA ops are not compiled into the wheel. torch builds them on first
use with NVRTC, for the GPU's exact arch (the "jiterator":
``aten/src/ATen/native/cuda/jit_utils.cpp``). For NVRTC 12.x and later it asks
for ``--gpu-architecture=sm_XY`` with no fallback to an older arch or to PTX.
In torch 2.8 ``torch.exp2`` is one of them for every float dtype; so are
``erfc``, ``erfinv``, ``lgamma``, ``prod`` and most of ``torch.special``.

torch 2.8.0+cu128 pins ``nvidia-cuda-nvrtc-cu12==12.8.93``, and NVRTC 12.8 does
not know compute capability 10.3 (B300):

    nvrtc: error: invalid value for --gpu-architecture (-arch)

NVRTC 12.9.86 compiles ``sm_103`` (CPU probe of both wheels, 2026-11-30). The
two wheels have the same file layout and the same soname ``libnvrtc.so.12``.

The rule, the same shape as ``triton_toolchain.py``'s ptxas rule:

1. **Which NVRTC torch uses.** torch maps it at ``import torch`` when its CUDA
   runtime came from a wheel (``torch/__init__.py`` ``_preload_cuda_deps``), so
   ``/proc/self/maps`` names it. When it is not mapped yet, the first
   ``nvidia/cuda_nvrtc/lib/libnvrtc.so.*`` (CUDA 12 wheels) or
   ``nvidia/cuNN/lib/libnvrtc.so.*`` (CUDA 13 wheels) in ``sys.path`` order is
   the one torch would preload. Else the soname, through the dynamic loader.
2. **needed**: the GPU's ``sm_XY`` is missing from that library's
   ``nvrtcGetSupportedArchs``.
3. **usable**: ``nvrtcCompileProgram`` of a one-line kernel with the options
   torch passes (``--std=c++17 --gpu-architecture=sm_XY -default-device``)
   returns success. It runs only when the arch is needed: a library that lists
   the arch is taken as able to compile it, as the bundled ptxas is.
4. Nothing is selected at run time. torch has already mapped its NVRTC when this
   runs, and no environment variable redirects a loaded library. The fix is
   applied at setup time: ``tnd-cuda-env --ensure-nvrtc`` (DEB) or
   ``qix-doctor --fix`` (pip install) installs a newer
   ``nvidia-cuda-nvrtc-cu12`` into the venv when this module says "needed and
   not usable".
5. No model refuses on this verdict. TND's own V4 CUDA path builds its powers of
   two without ``exp2`` (``tnd/fp_bits.py``), so the verdict is a log line, and a
   warning when the arch is missing. A model found later whose required path
   still runs a jiterator op would add a refusal here.

The check needs no CUDA context and no GPU launch: NVRTC is a host library. It
reads the GPU's capability the way ``triton_toolchain`` does (torch when a
context exists, else NVML). The decision is cached per process.

``python -m tnd.nvrtc_toolchain [--json] [--capability 10.3]`` runs it as a
script; ``tnd-cuda-env`` calls it by file path, so a venv whose ``import tnd``
fails for another reason still gets an answer.
"""
import argparse
import ctypes
import dataclasses
import glob
import importlib.util
import json
import logging
import os
import re
import shutil
import sys
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger("tnd.nvrtc_toolchain")

# How the library path was found.
MAPS, SYS_PATH, SONAME = "maps", "sys.path", "soname"

# A one-line kernel, compiled with the options torch's jiterator passes for
# NVRTC 12.x (jit_utils.cpp: "--std=c++17", the arch, "-default-device").
_PROBE_SRC = (b'extern "C" __global__ void tnd_nvrtc_probe(float* o, const float* a, int n)'
              b'{int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = exp2f(a[i]);}')

# The fix the warning names depends on how qix was installed. The DEB ships
# `tnd-cuda-env`; a pip install does not, so there the warning names
# `qix-doctor --fix` and the install it runs. torch 2.8.0 pins
# nvidia-cuda-nvrtc-cu12==12.8.93 exactly, so the newer NVRTC cannot be a
# requirement of the wheel and the install needs --no-deps.
NVRTC_REQ_CU12 = "nvidia-cuda-nvrtc-cu12>=12.9,<13"
FIX_HINT_DEB = ("install an NVRTC that knows this GPU into this environment: "
                "`tnd-cuda-env --ensure-nvrtc` (torch built for CUDA 12: it installs "
                f"{NVRTC_REQ_CU12} with --no-deps), then start the server again")
FIX_HINT_PIP = ("install an NVRTC that knows this GPU into this environment: run "
                f"`qix-doctor --fix`, or `pip install \"{NVRTC_REQ_CU12}\" --no-deps` "
                "(with uv: `uv pip install ...`; --no-deps because torch pins 12.8.93), "
                "then start the server again")
FIX_HINT_OTHER = ("install a torch whose NVRTC targets this GPU "
                  "(torch 2.8.0+cu129 pins NVRTC 12.9.86)")


def _pip_distributions() -> List[str]:
    """The pip distributions that installed the ``tnd`` package: ["iturai-qix"] for the wheel.

    The DEB copies ``tnd`` into dist-packages with no metadata, so it gives []."""
    try:
        import importlib.metadata as md  # noqa: PLC0415
        return list(md.packages_distributions().get("tnd") or [])
    except Exception:  # noqa: BLE001 -- a broken metadata tree must not stop the warning
        return []


def fix_hint(major: Optional[int] = None,
             which: Optional[Callable[[str], Optional[str]]] = None,
             pip_dists: Optional[Sequence[str]] = None) -> str:
    """The fix to print for an NVRTC of CUDA ``major`` (None: unknown).

    A newer ``nvidia-cuda-nvrtc-cu12`` helps only a CUDA 12 NVRTC. The DEB's
    command is named only when ``tnd`` did not come from pip and
    ``tnd-cuda-env`` is on PATH. A machine can have both: a B300 image with the
    DEB in /usr/bin and qix installed with pip into a venv (2026-12-09)."""
    if major is not None and major != 12:
        return FIX_HINT_OTHER
    pip_dists = _pip_distributions() if pip_dists is None else pip_dists
    if pip_dists:
        return FIX_HINT_PIP
    which = which or shutil.which
    return FIX_HINT_DEB if which("tnd-cuda-env") else FIX_HINT_PIP


# A soname such as libnvrtc.so.12 or libnvrtc.so.12.8.93. Not libnvrtc-builtins
# and not libnvrtc.alt (a second build of the same API torch does not load).
_LIB_RE = re.compile(r"(^|/)libnvrtc\.so(\.\d+)+$")


class NvrtcLib(Protocol):
    """What the rule asks a library. ``CtypesNvrtc`` is the real one; tests pass a fake."""

    def version(self) -> Tuple[int, int]: ...

    def supported_archs(self) -> List[int]: ...

    def compile(self, arch: str) -> Tuple[bool, str]: ...


@dataclasses.dataclass(frozen=True)
class Decision:
    """Whether torch's NVRTC can build a jiterator kernel for this GPU.

    ``needed`` is True when the GPU's arch is missing from the library's list.
    ``usable`` is True when the arch is listed, or a probe compile for it passed.
    """
    path: Optional[str]
    version: Optional[str]
    arch: str
    needed: bool
    usable: bool
    found_by: str
    reason: str

    @property
    def status(self) -> str:
        return "ok" if self.usable else "missing"

    def log_line(self) -> str:
        line = (f"auto-config: nvrtc = {self.path or 'none'} {self.version or '-'} "
                f"({self.arch}: {self.status})")
        return line if self.usable else f"{line} -- {self.reason}"

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["status"] = self.status
        return d


# --------------------------------------------------------------- the real library

class CtypesNvrtc:
    """``libnvrtc`` through ctypes. Every call is host-only."""

    def __init__(self, path: str):
        self.path = path
        self._lib = ctypes.CDLL(path)
        self._lib.nvrtcGetErrorString.restype = ctypes.c_char_p

    def version(self) -> Tuple[int, int]:
        ma, mi = ctypes.c_int(), ctypes.c_int()
        self._lib.nvrtcVersion(ctypes.byref(ma), ctypes.byref(mi))
        return int(ma.value), int(mi.value)

    def supported_archs(self) -> List[int]:
        n = ctypes.c_int()
        if self._lib.nvrtcGetNumSupportedArchs(ctypes.byref(n)) != 0:
            return []
        arr = (ctypes.c_int * n.value)()
        if self._lib.nvrtcGetSupportedArchs(arr) != 0:
            return []
        return [int(a) for a in arr]

    def compile(self, arch: str) -> Tuple[bool, str]:
        lib = self._lib
        prog = ctypes.c_void_p()
        rc = lib.nvrtcCreateProgram(ctypes.byref(prog), _PROBE_SRC, b"tnd_nvrtc_probe.cu",
                                    0, None, None)
        if rc != 0:
            return False, f"nvrtcCreateProgram: {lib.nvrtcGetErrorString(rc).decode()}"
        try:
            opts = (ctypes.c_char_p * 3)(b"--std=c++17",
                                         b"--gpu-architecture=" + arch.encode(),
                                         b"-default-device")
            rc = lib.nvrtcCompileProgram(prog, 3, opts)
            if rc == 0:
                return True, "compiled"
            size = ctypes.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(max(size.value, 1))
            lib.nvrtcGetProgramLog(prog, log)
            text = log.value.decode("utf-8", "replace").strip().splitlines()
            return False, (f"{lib.nvrtcGetErrorString(rc).decode()}: "
                           f"{text[0] if text else ''}").strip()[:300]
        finally:
            lib.nvrtcDestroyProgram(ctypes.byref(prog))


# ------------------------------------------------------- which library torch uses

def mapped_library(maps_path: str = "/proc/self/maps") -> Optional[str]:
    """The ``libnvrtc.so.N`` this process has mapped, or None."""
    try:
        with open(maps_path) as f:
            for line in f:
                parts = line.split(None, 5)
                if len(parts) == 6:
                    path = parts[5].strip()
                    if _LIB_RE.search(path):
                        return path
    except OSError:
        return None
    return None


def wheel_library(search_path: Sequence[str]) -> Optional[str]:
    """The first NVRTC wheel library in ``search_path`` order, as torch's preload finds it.

    CUDA 12 wheels: ``nvidia/cuda_nvrtc/lib``. CUDA 13 wheels: ``nvidia/cuNN/lib``."""
    for base in search_path:
        if not base:
            continue
        patterns = [os.path.join(base, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*[0-9]"),
                    os.path.join(base, "nvidia", "cu[0-9]*", "lib", "libnvrtc.so.*[0-9]")]
        for pat in patterns:
            hits = sorted(p for p in glob.glob(pat) if _LIB_RE.search(p))
            if hits:
                return hits[0]
    return None


def _cuda_major() -> Optional[str]:
    torch = sys.modules.get("torch")
    ver = getattr(getattr(torch, "version", None), "cuda", None) if torch else None
    return ver.split(".")[0] if ver else None


def locate(maps_path: str = "/proc/self/maps",
           search_path: Optional[Sequence[str]] = None,
           soname_open: Optional[Callable[[str], Optional[str]]] = None
           ) -> Tuple[Optional[str], str]:
    """(library path, how it was found). Path None when there is none."""
    path = mapped_library(maps_path)
    if path:
        return path, MAPS
    path = wheel_library(sys.path if search_path is None else search_path)
    if path:
        return path, SYS_PATH
    major = _cuda_major()
    if major is None:
        return None, SONAME
    opener = soname_open or _open_soname
    return opener(f"libnvrtc.so.{major}"), SONAME


def _open_soname(name: str) -> Optional[str]:
    """Load ``name`` through the dynamic loader and read back where it came from."""
    try:
        ctypes.CDLL(name)
    except OSError:
        return None
    return mapped_library() or name


# ---------------------------------------------------------------- the GPU's arch

def _capability(env: Mapping[str, str]) -> Optional[Tuple[int, int]]:
    """The first visible GPU's capability, read as ``triton_toolchain`` reads it."""
    if __package__ == "tnd":
        from tnd import triton_toolchain as tt  # noqa: PLC0415
    else:
        # Run by file path (tnd-cuda-env): load the sibling module the same way,
        # without `import tnd` (whose package init loads the C++ core).
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "triton_toolchain.py")
        spec = importlib.util.spec_from_file_location("_tnd_triton_toolchain", here)
        if spec is None or spec.loader is None:
            return None
        tt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tt)
    return tt.detect_capability(env)


# ------------------------------------------------------------------ the decision

def decide(cap: Tuple[int, int], lib: Optional[NvrtcLib], path: Optional[str],
           found_by: str) -> Decision:
    """The rule, with the library injected."""
    num = cap[0] * 10 + cap[1]
    arch = f"sm_{num}"
    if lib is None:
        return Decision(path=path, version=None, arch=arch, needed=True, usable=False,
                        found_by=found_by,
                        reason=f"no libnvrtc could be loaded ({path or 'none found'}); "
                               f"torch's run-time compiled ops cannot run. Fix: {fix_hint()}")
    ma, mi = lib.version()
    version = f"{ma}.{mi}"
    archs = lib.supported_archs()
    if num in archs:
        return Decision(path=path, version=version, arch=arch, needed=False, usable=True,
                        found_by=found_by, reason=f"NVRTC {version} lists {arch}")
    ok, msg = lib.compile(arch)
    if ok:
        return Decision(path=path, version=version, arch=arch, needed=True, usable=True,
                        found_by=found_by,
                        reason=f"NVRTC {version} does not list {arch} but a probe compile "
                               f"for it passed")
    return Decision(path=path, version=version, arch=arch, needed=True, usable=False,
                    found_by=found_by,
                    reason=f"NVRTC {version} does not list {arch} and a probe compile for it "
                           f"failed ({msg}); torch ops built at run time (exp2, erfc, lgamma, "
                           f"prod, special.*) raise on this GPU. Fix: {fix_hint(ma)}")


_PROCESS: Dict[str, Optional[Decision]] = {}


def check(capability=None, *, env: Optional[Mapping[str, str]] = None,
          lib_factory: Callable[[str], NvrtcLib] = CtypesNvrtc,
          maps_path: str = "/proc/self/maps",
          search_path: Optional[Sequence[str]] = None,
          use_cache: bool = True) -> Optional[Decision]:
    """The Decision for ``capability`` (``(major, minor)``, or None for the first GPU).

    Returns None when there is nothing to decide: no GPU visible, or a torch
    built without CUDA. Never raises."""
    env = os.environ if env is None else env
    torch = sys.modules.get("torch")
    if torch is not None and not getattr(getattr(torch, "version", None), "cuda", None):
        return None
    cap = (int(capability[0]), int(capability[1])) if capability else _capability(env)
    if cap is None:
        return None
    path, found_by = locate(maps_path, search_path)
    key = f"{cap}|{path}"
    if use_cache and key in _PROCESS:
        return _PROCESS[key]
    lib: Optional[NvrtcLib] = None
    if path:
        try:
            lib = lib_factory(path)
        except (OSError, AttributeError) as e:
            path = f"{path} ({type(e).__name__}: {e})"
    try:
        d = decide(cap, lib, path, found_by)
    except (OSError, AttributeError, ValueError) as e:
        d = Decision(path=path, version=None, arch=f"sm_{cap[0]}{cap[1]}", needed=True,
                     usable=False, found_by=found_by,
                     reason=f"the NVRTC probe failed: {type(e).__name__}: {e}")
    if use_cache:
        _PROCESS[key] = d
    return d


# ------------------------------------------------------------------------ report

_REPORTED: Dict[str, bool] = {"done": False}


def report(log: logging.Logger = logger) -> Optional[Decision]:
    """Log the one ``auto-config: nvrtc = ...`` line, once per process. Never raises.

    The model loader calls it next to ``triton_toolchain.report()``. torch is
    imported by then, so the mapped library is the one torch uses."""
    if _REPORTED["done"]:
        return None
    try:
        d = check()
    except Exception as e:  # noqa: BLE001 -- a probe must never stop the start
        log.warning("auto-config: nvrtc = unknown -- the check failed: %s", e)
        d = None
    _REPORTED["done"] = True
    if d is not None:
        log.log(logging.INFO if d.usable else logging.WARNING, "%s", d.log_line())
    return d


# ------------------------------------------------------------------ command line

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tnd.nvrtc_toolchain",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print the decision as JSON")
    ap.add_argument("--capability", help="MAJOR.MINOR instead of the first visible GPU")
    ap.add_argument("--library", help="probe this libnvrtc instead of the one torch uses")
    args = ap.parse_args(argv)
    cap = None
    if args.capability:
        ma, mi = args.capability.split(".", 1)
        cap = (int(ma), int(mi))
    if args.library:
        if cap is None:
            cap = _capability(os.environ)
        d = None if cap is None else decide(cap, _try_lib(args.library), args.library, "argument")
    else:
        # The library torch maps at import is the answer; without torch the
        # sys.path order torch would use stands in for it.
        try:
            import torch  # noqa: F401,PLC0415
        except Exception:  # noqa: BLE001
            pass
        d = check(cap)
    if d is not None:
        print("[tnd-nvrtc-toolchain] " + d.log_line(), file=sys.stderr)
    if args.json:
        print(json.dumps(d.to_json() if d else None, sort_keys=True))
    elif d is not None:
        print(d.log_line())
    return 0


def _try_lib(path: str) -> Optional[NvrtcLib]:
    try:
        return CtypesNvrtc(path)
    except (OSError, AttributeError):
        return None


if __name__ == "__main__":
    sys.exit(main())

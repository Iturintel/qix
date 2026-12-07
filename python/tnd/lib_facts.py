"""Read the installed library versions and the driver version at engine start.

`apply` runs in `tnd.serve.main` before torch loads. It logs one line of
package versions, one line with the NVIDIA driver version, and decides
``FLASHINFER_DISABLE_VERSION_CHECK`` itself, and ``FLASHINFER_CUDA_ARCH_LIST`` for an SM 12.x
GPU under a torch CUDA older than 12.9 (`flashinfer_arch_list`).

Why the engine decides that variable: FlashInfer's import-time check compares
flashinfer-python with flashinfer-cubin and flashinfer-jit-cache. On CUDA 13,
``debian/postinst:176-202`` installs python 0.6.18 and jit-cache 0.6.18 with
cubin 0.6.13, because cubin's newest release is 0.6.13. The check refuses that
correct install. The launchers (``scripts/deb/tnd-serve-launch``,
``scripts/systemd/tnd-server.conf``) used to turn it off for every install, so
a really mixed install loaded prebuilt ops from another release
(``scripts/deb/tnd-setup:152-160``) and a failed ``import flashinfer`` fell
back to the v1 decode path (``flashinfer_attention.py:140-145``). They no
longer set it: this module is the one place that does, and it turns the check
off only for the one pairing that is known to be correct. Every process the
launchers start runs ``tnd.serve``, so each reaches ``apply`` before any
``import flashinfer``.

An inherited value of the variable is never changed or removed; it is only
labelled ``inherited``. It comes from an operator, a script or an older
``tnd-server.conf`` that dpkg kept. FlashInfer's check is taken as off when the
value is ``"1"`` and on otherwise.

The module imports neither torch nor anything from tnd, so it runs before
torch and its tests run on any CPU. Every probe is injectable.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
import re
from typing import Callable, Mapping, MutableMapping, Optional

logger = logging.getLogger("tnd.lib_facts")

VERSION_CHECK_ENV = "FLASHINFER_DISABLE_VERSION_CHECK"

# The distributions whose versions are read from package metadata.
PACKAGES = ("torch", "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache",
            "triton", "nvidia-nccl-cu12", "nvidia-nccl-cu13")

# Version pairings that FlashInfer's own check refuses and that are correct on
# purpose: (python base, cubin base, minimum torch CUDA major, source).
_KNOWN_PAIRINGS = (
    # CUDA 12 since 2026-11-30: flashinfer_toolchain.choose_release gives a cc 10.x
    # GPU 0.6.18 under a CUDA-12 torch too (V4 sparse decode needs >= 0.6.15).
    # UNMEASURED on a node: python 0.6.18 + cubin 0.6.13 under torch 2.8.0+cu128.
    ("0.6.18", "0.6.13", 12, "flashinfer_toolchain.cubin_for: cubin's newest release is 0.6.13"),
)

DRIVER_FILE = "/proc/driver/nvidia/version"
_DRIVER_RE = re.compile(r"Module(?: for \S+)?\s+([0-9]+\.[0-9.]+)")
_TORCH_CUDA_RE = re.compile(r"""^cuda\s*(?::[^=]*)?=\s*['"]([0-9][0-9.]*)['"]""", re.MULTILINE)


def read_versions(md: Callable[[str], str] = importlib.metadata.version,
                  find_spec: Callable = importlib.util.find_spec) -> dict:
    """Version of each name in `PACKAGES` (``None`` when not installed), plus
    ``deep_gemm``: True when the module is importable. deep_gemm is not imported."""
    out: dict = {}
    for name in PACKAGES:
        try:
            out[name] = md(name)
        except Exception:  # PackageNotFoundError, or broken metadata
            out[name] = None
    try:
        out["deep_gemm"] = find_spec("deep_gemm") is not None
    except Exception:
        out["deep_gemm"] = False
    return out


def torch_cuda(version_py_text: Optional[str]) -> Optional[str]:
    """The ``cuda = '13.0'`` value of ``torch/version.py`` text (a type annotation
    is allowed). ``None`` for no text, a CPU build (``cuda = None``) or no match."""
    if not version_py_text:
        return None
    m = _TORCH_CUDA_RE.search(version_py_text)
    return m.group(1) if m else None


def torch_version_py_text(find_spec: Callable = importlib.util.find_spec) -> Optional[str]:
    """Text of ``torch/version.py``, found without importing torch. ``None`` when absent."""
    try:
        spec = find_spec("torch")
    except Exception:
        return None
    for loc in (getattr(spec, "submodule_search_locations", None) or []) if spec else []:
        try:
            with open(os.path.join(loc, "version.py")) as fh:
                return fh.read()
        except OSError:
            continue
    return None


def driver_version(text: Optional[str]) -> Optional[str]:
    """The driver version from the first line of ``/proc/driver/nvidia/version``."""
    if not text:
        return None
    m = _DRIVER_RE.search(text.splitlines()[0])
    return m.group(1) if m else None


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return None


def _base(version: Optional[str]) -> Optional[str]:
    return version.split("+", 1)[0] if version else None


def _cuda_tag(version: Optional[str]) -> Optional[str]:
    """``130`` from ``0.6.18+cu130``; ``None`` without a ``+cu`` suffix."""
    if not version or "+cu" not in version:
        return None
    tag = version.split("+cu", 1)[1]
    m = re.match(r"[0-9]+", tag)
    return m.group(0) if m else None


def _check_state(env: Mapping[str, str]) -> tuple:
    """(``on``|``off``, label) of FlashInfer's version check from the environment."""
    if VERSION_CHECK_ENV not in env:
        return "on", "code default"
    return ("off" if env[VERSION_CHECK_ENV].strip() == "1" else "on"), "inherited"


def flashinfer_verdict(versions: Mapping, torch_cuda: Optional[str],
                       env: Mapping[str, str]) -> tuple:
    """Decide ``FLASHINFER_DISABLE_VERSION_CHECK``. Pure.

    Returns ``(set_env, lines)``: the variables to write (only when unset) and
    the ``(logging level, text)`` lines to log.
    """
    set_env: dict = {}
    lines: list = []
    py, cubin, jit = (versions.get("flashinfer-python"), versions.get("flashinfer-cubin"),
                      versions.get("flashinfer-jit-cache"))
    py_b, cubin_b, jit_b = _base(py), _base(cubin), _base(jit)
    if py is None:
        lines.append((logging.INFO, "auto-config: flashinfer = absent -- decode uses "
                                    "paged_attention_v1 (flashinfer_attention.py)"))
    elif (cubin_b is None or cubin_b == py_b) and (jit_b is None or jit_b == py_b):
        state, label = _check_state(env)
        lines.append((logging.INFO, f"auto-config: flashinfer version check = {state} ({label}) "
                                    f"-- the installed FlashInfer packages agree"))
    else:
        major = None
        if torch_cuda:
            try:
                major = int(torch_cuda.split(".", 1)[0])
            except ValueError:
                major = None
        known = next((p for p in _KNOWN_PAIRINGS
                      if py_b == p[0] and cubin_b == p[1] and jit_b in (None, py_b)
                      and major is not None and major >= p[2]), None)
        if known is not None:
            if VERSION_CHECK_ENV not in env:
                set_env[VERSION_CHECK_ENV] = "1"
                state, label = "off", "set by auto-config"
            else:
                state, label = _check_state(env)
            lines.append((logging.INFO if state == "off" else logging.WARNING,
                          f"auto-config: flashinfer version check = {state} ({label}) -- "
                          f"flashinfer-python {known[0]} with flashinfer-cubin {known[1]} is the "
                          f"pairing tnd-setup and debian/postinst install on purpose; "
                          f"FlashInfer's own check would refuse it"))
        else:
            lines.append((logging.WARNING,
                          f"auto-config: flashinfer packages disagree (python {py}, cubin {cubin}, "
                          f"jit-cache {jit}) -- with {VERSION_CHECK_ENV}=1 FlashInfer loads prebuilt "
                          f"ops from another release (scripts/deb/tnd-setup:159); a mixed "
                          f"0.6.18/0.6.13 install broke import flashinfer on a node (PLAN item 3b)"))
    jit_tag = _cuda_tag(jit)
    torch_tag = torch_cuda.replace(".", "") if torch_cuda else None
    # A cache of the same CUDA major at or above torch's is the deliberate choice
    # of flashinfer_toolchain.choose (cu129 for a cu128 torch on a cc 10.x GPU:
    # the cu128 build has no sm_103 image, and 0.6.18 has no cu128 build). It
    # links the same libcudart.so.12, so it is not the drift measured below
    # (a cu128 cache under a cu130 torch). Warn on a different major or an
    # older cache only.
    if jit_tag and torch_tag and jit_tag != torch_tag and not (
            jit_tag.isdigit() and torch_tag.isdigit()
            and int(jit_tag) // 10 == int(torch_tag) // 10
            and int(jit_tag) > int(torch_tag)):
        lines.append((logging.WARNING,
                      f"auto-config: flashinfer prebuilt kernels = cu{jit_tag}, torch = cu{torch_tag} "
                      f"-- prefill slower: -27 % gen tok/s measured (1,698 -> 1,239, TTFT p50 "
                      f"496 -> 1,042 ms, B200 2026-08-23, scripts/deb/tnd-serve-launch:230-235)"))
    return set_env, lines


def describe_versions(versions: Mapping, torch_cuda: Optional[str]) -> str:
    """The ``auto-config: libraries = ...`` line."""
    def v(name):
        return versions.get(name) or "absent"
    torch = v("torch")
    if versions.get("torch"):
        torch += f" (CUDA {torch_cuda or 'none'})"
    nccl = [f"{versions[n]} ({n})" for n in ("nvidia-nccl-cu12", "nvidia-nccl-cu13") if versions.get(n)]
    return (f"auto-config: libraries = torch {torch}, flashinfer-python {v('flashinfer-python')}, "
            f"flashinfer-cubin {v('flashinfer-cubin')}, flashinfer-jit-cache "
            f"{v('flashinfer-jit-cache')}, triton {v('triton')}, deep_gemm "
            f"{'present' if versions.get('deep_gemm') else 'absent'}, nccl "
            f"{', '.join(nccl) if nccl else 'absent'} -- package metadata; only the FlashInfer "
            f"verdict reads them")


ARCH_LIST_ENV = "FLASHINFER_CUDA_ARCH_LIST"


def _cuda_at_least(cuda: Optional[str], major: int, minor: int) -> bool:
    parts = (cuda or "").split(".")
    try:
        return (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0) >= (major, minor)
    except ValueError:
        return False


def parse_compute_caps(text: Optional[str]) -> list:
    """``[(12, 0), ...]`` from ``nvidia-smi --query-gpu=compute_cap --format=csv,noheader``."""
    caps = []
    for line in (text or "").splitlines():
        major, _, minor = line.strip().partition(".")
        if major.isdigit() and minor.isdigit():
            caps.append((int(major), int(minor)))
    return caps


def nvidia_smi_caps() -> list:
    """The visible GPUs' compute capabilities from ``nvidia-smi`` (part of the driver); []
    when it is absent or fails. Same query as `tnd.flashinfer_toolchain.gpu_caps`, kept
    here because this module imports nothing from tnd."""
    import subprocess  # noqa: PLC0415
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_compute_caps(out)


def flashinfer_arch_list(caps, torch_cuda: Optional[str], env: Mapping[str, str]) -> tuple:
    """Decide ``FLASHINFER_CUDA_ARCH_LIST``. Pure. Returns (value or None, log line or None).

    FlashInfer 0.6.x names an SM 12.x GPU's target ``12.0f`` only under CUDA >= 12.9; under
    an older torch CUDA (the engine's torch 2.8.0+cu128) its `_normalize_cuda_arch` raises,
    `CompilationContext` catches it and keeps NO target, and the first prefill plan dies with
    the wrong message "FlashInfer requires GPUs with sm75 or higher" (1x RTX PRO
    6000, 2026-12-07). The cu128 flashinfer-jit-cache holds sm_120a kernels, and nvcc 12.8
    builds compute_120a, so naming the GPU ``12.0a`` serves (measured, same node). Set only
    when a 12.x GPU is visible and torch's CUDA is older than 12.9; the list then names every
    visible GPU the way FlashInfer would. An inherited value is never changed."""
    if ARCH_LIST_ENV in env:
        return None, None
    caps = sorted(set(caps or ()))
    if not any(m == 12 for m, _ in caps) or _cuda_at_least(torch_cuda, 12, 9) or not torch_cuda:
        return None, None
    names = [f"{m}.{n}a" if m >= 9 else f"{m}.{n}" for m, n in caps]
    value = " ".join(names)
    return value, (f"auto-config: {ARCH_LIST_ENV} = {value} (an SM 12.x GPU under torch CUDA "
                   f"{torch_cuda}: FlashInfer names SM 12.x only under CUDA >= 12.9 and would "
                   f"otherwise keep no target arch)")


def apply(env: Optional[MutableMapping[str, str]] = None, log: logging.Logger = logger, *,
          md: Callable[[str], str] = importlib.metadata.version,
          find_spec: Callable = importlib.util.find_spec,
          driver_file: str = DRIVER_FILE,
          caps: Optional[Callable[[], list]] = None) -> dict:
    """Read the facts, log them, and write the FlashInfer verdict into ``env``.
    Never raises: a failed probe is logged and the rest still runs. Returns what
    it wrote."""
    env = os.environ if env is None else env
    versions: dict = {}
    cuda = None
    try:
        versions = read_versions(md, find_spec)
        cuda = torch_cuda(torch_version_py_text(find_spec))
        log.info("%s", describe_versions(versions, cuda))
    except Exception as e:  # noqa: BLE001 -- start must not fail on a probe
        log.warning("auto-config: libraries = unknown -- reading package metadata failed: %s", e)
    try:
        drv = driver_version(_read(driver_file))
        log.info("auto-config: driver = %s -- %s; no rule reads it (no driver-specific "
                 "measurement exists)", drv or "unknown", driver_file)
    except Exception as e:  # noqa: BLE001
        log.warning("auto-config: driver = unknown -- reading %s failed: %s", driver_file, e)
    written: dict = {}
    try:
        value, line = flashinfer_arch_list((caps or nvidia_smi_caps)(), cuda, env)
        if value:
            env[ARCH_LIST_ENV] = value
            written[ARCH_LIST_ENV] = value
            log.info("%s", line)
    except Exception as e:  # noqa: BLE001
        log.warning("auto-config: %s skipped -- %s", ARCH_LIST_ENV, e)
    if not versions:
        log.warning("auto-config: flashinfer verdict skipped -- no package versions were read")
        return written
    try:
        set_env, lines = flashinfer_verdict(versions, cuda, env)
        for key, value in set_env.items():
            if key not in env:
                env[key] = value
                written[key] = value
        for level, text in lines:
            log.log(level, "%s", text)
    except Exception as e:  # noqa: BLE001
        log.warning("auto-config: flashinfer verdict skipped -- %s", e)
    return written

"""Does FlashInfer's compiled code have a kernel image for this GPU?

FlashInfer loads each op from ``<aot_dir>/<op>/<op>.so`` when that file exists
and JIT-compiles it with nvcc when it does not (``flashinfer/jit/core.py``
``JitSpec.is_aot``, v0.6.13). The prebuilt ``.so`` files come from the
``flashinfer-jit-cache`` wheel, one build per CUDA variant (``+cu128``,
``+cu129``, ``+cu130``). A build holds machine code (SASS) and PTX only for the
arch list its release CI compiled. A GPU outside that list loads the ``.so`` and
then fails at the first launch:

    no kernel image is available for execution on the device

On a 1x B300 (compute capability 10.3) with torch 2.8.0+cu128 and
``flashinfer-jit-cache 0.6.13+cu128`` the server died that way at warm-up
(2026-11-30, ``trtllm_fused_moe_routing_custom.cu:713``). The cu128 build of
``fused_moe_trtllm_sm100.so`` holds SASS for sm_100a and sm_120a only; the cu129
build of the same file adds sm_103a.

This module answers the question before the engine commits to a route:

* ``fatbin_images(path)`` reads the ``.nv_fatbin`` section of one ``.so`` (pure
  Python, no CUDA) and lists its images: kind (SASS or PTX), SM, and whether the
  image is arch-specific (``a``), family (``f``) or plain.
* ``image_covers(image, cap)`` applies NVIDIA's compatibility rules to one image.
* ``module_has_image(name, cap)`` finds the module the way FlashInfer does and
  says whether this GPU can run it, either from the prebuilt ``.so`` or, when no
  ``.so`` exists, from an nvcc FlashInfer can JIT with.
* ``mxfp8_quantize_usable()`` launches FlashInfer's ``mxfp8_quantize`` once on a
  zero tensor. The image check covers the routing kernel; the launch proves the
  quantize kernel, which runs first on the trtllm route.
* ``choose_jit_cache_variant`` and the ``choose`` / ``check`` commands are what
  ``tnd-setup`` and ``debian/postinst`` run to pick and verify the jit-cache.

Nothing at module level imports torch or FlashInfer: the install scripts run
this file as ``python3 -I flashinfer_toolchain.py ...`` with only the stdlib.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib.util
import logging
import os
import shutil
import struct
import subprocess
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger("tnd.flashinfer_toolchain")

Cap = Tuple[int, int]

# The modules DeepSeek-V4's default route loads from the jit-cache. The trtllm
# MoE (`deepseek_v4_stacked_experts._forward_trtllm`) quantises with
# `mxfp8_quantize` (module mxfp8_quantization_sm100), then runs the routed MoE
# (fused_moe_trtllm_sm100). The indexer's wide `top_k` (`v4_index_score.py`,
# `_probe_wide_topk`) loads `topk`.
V4_ROUTE_MODULES = ("fused_moe_trtllm_sm100", "mxfp8_quantization_sm100", "topk")

# ---------------------------------------------------------------- the fatbin walk
#
# Layout read from the files themselves (flashinfer-jit-cache 0.6.13, cu128 and
# cu129, 2026-11-30). A `.nv_fatbin` section holds one or more containers:
#   container header, 16 bytes: magic u32 0xBA55ED50, version u16,
#     header size u16, payload size u64;
#   then entries until the payload ends. Entry header (its own size at +4):
#     kind u16 (1 = PTX, 2 = ELF/SASS) at +0, header size u32 at +4,
#     payload size u64 at +8, SM u32 at +28, flags u64 at +40.
# Flag bits, read against the release arch lists: 0x100000 on every image built
# for an `a` target (9.0a, 10.0a, 10.3a, 12.0a), 0x200000 on the `12.0f` image of
# the cu129 build, neither on the plain 7.5 / 8.0 / 8.9 images.
#
# NOT READ: the CUDA-13 builds (flashinfer-jit-cache 0.6.18+cu130). Their layout may
# differ. So a fatbin this walk cannot read is "unknown", never "no image": no
# `.nv_fatbin` section, a walk that finds zero images, or an SM outside 3.0-19.9.
# Unknown refuses nothing and fails no install; on the engine side the one
# `mxfp8_quantize` launch decides (`mxfp8_quantize_usable`). This keeps a GPU that
# works today (B200/B300 on cu130) on its route if the format moved.
_FATBIN_MAGIC = 0xBA55ED50
_KIND_PTX, _KIND_SASS = 1, 2
_FLAG_ARCH_SPECIFIC = 0x100000
_FLAG_FAMILY = 0x200000
# Real SMs run from sm_30 to sm_121 today; a value outside this range means the
# entry layout was misread, so the whole file reads as unknown.
_SM_PLAUSIBLE = range(30, 200)


@dataclasses.dataclass(frozen=True)
class Image:
    kind: str      # "sass" or "ptx"
    sm: int        # 103 for sm_103
    variant: str   # "a", "f" or ""

    def label(self) -> str:
        return f"{self.kind} {self.sm}{self.variant}"


def _elf_section(data: bytes, name: str) -> Optional[Tuple[int, int]]:
    """(offset, size) of a named section in a little-endian ELF64 file, or None
    when the file has no section table or no such section. Raises ValueError on a
    file that is not a whole ELF64 (an interrupted install leaves a stub): such a
    `.so` does not load, so `so_covers` reads it as "no image"."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"not a complete little-endian ELF64 file ({len(data)} bytes)")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if not shoff or shstrndx >= shnum:
        return None

    if shentsize < 64 or shoff + shnum * shentsize > len(data):
        raise ValueError(f"truncated: the section table ends past the file's {len(data)} bytes")

    def header(i):
        return struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)

    strtab = header(shstrndx)[4]
    want = name.encode()
    for i in range(shnum):
        h = header(i)
        start = strtab + h[0]
        end = data.index(b"\0", start)
        if data[start:end] == want:
            return h[4], h[5]
    return None


def parse_fatbin(blob: bytes) -> List[Image]:
    """Every image in a fatbin blob (the raw `.nv_fatbin` section bytes)."""
    out: List[Image] = []
    p, end = 0, len(blob)
    while p + 16 <= end:
        magic, _ver, hsize, fsize = struct.unpack_from("<IHHQ", blob, p)
        if magic != _FATBIN_MAGIC:
            p += 8          # containers are 8-byte aligned; skip padding
            continue
        if hsize < 16 or p + hsize + fsize > end:
            raise ValueError("invalid or truncated fatbin container")
        q, cend = p + hsize, p + hsize + fsize
        while q + 48 <= cend:
            kind, = struct.unpack_from("<H", blob, q)
            ehs, size = struct.unpack_from("<IQ", blob, q + 4)
            sm, = struct.unpack_from("<I", blob, q + 28)
            flags, = struct.unpack_from("<Q", blob, q + 40)
            if ehs == 0:
                break
            if kind in (_KIND_PTX, _KIND_SASS):
                variant = "a" if flags & _FLAG_ARCH_SPECIFIC else ("f" if flags & _FLAG_FAMILY else "")
                out.append(Image("ptx" if kind == _KIND_PTX else "sass", int(sm), variant))
            q += ehs + size
        p = cend
    return out


def fatbin_images(path: str) -> Optional[List[Image]]:
    """The images in one `.so`'s `.nv_fatbin` section; None when the file has none."""
    with open(path, "rb") as f:
        data = f.read()
    sec = _elf_section(data, ".nv_fatbin")
    if sec is None:
        return None
    off, size = sec
    return parse_fatbin(data[off:off + size])


def image_covers(img: Image, cap: Cap) -> bool:
    """NVIDIA's rules for one image on a GPU of compute capability ``cap``.

    SASS: an ``a`` image runs on exactly its SM; an ``f`` image and a plain image
    run on the same major at an equal or higher minor (sm_100f on 10.0 and 10.3;
    plain sm_80 on 8.0, 8.6, 8.9). PTX is JIT-compiled by the driver: plain PTX
    runs on any equal or higher capability, ``a`` and ``f`` PTX follow the SASS
    rules."""
    major, minor = cap
    want = major * 10 + minor
    img_major, img_minor = divmod(img.sm, 10)
    if img.variant == "a":
        return img.sm == want
    if img.variant == "f" or img.kind == "sass":
        return img_major == major and img_minor <= minor
    return img.sm <= want


def so_covers(path: str, cap: Cap) -> Tuple[Optional[bool], str]:
    """Whether the `.so` at ``path`` has an image for ``cap``, and what it holds.

    True or False when the fatbin was read. None ("unknown") when the walk could
    not read it: no `.nv_fatbin` section, zero images, or an implausible SM (see
    the layout note above). False with the error when the file is not a whole ELF
    (unreadable, a stub, a truncated section table): such a `.so` does not load.
    Never raises."""
    try:
        images = fatbin_images(path)
    except Exception as e:  # noqa: BLE001 -- a broken file is an answer, not a crash
        return False, f"cannot read {path}: {type(e).__name__}: {e}"
    if images is None:
        return None, "unknown: no .nv_fatbin section this walk can read"
    if not images:
        return None, "unknown: the .nv_fatbin walk found no images"
    held = ",".join(sorted({i.label() for i in images}))
    if any(i.sm not in _SM_PLAUSIBLE for i in images):
        return None, f"unknown: the .nv_fatbin walk read implausible SMs ({held})"
    if any(image_covers(i, cap) for i in images):
        return True, held
    return False, held


# ------------------------------------------------------ where FlashInfer looks

def aot_dir() -> Optional[str]:
    """FlashInfer's AOT directory, as ``flashinfer/jit/env.py`` `_get_aot_dir`
    computes it (v0.6.13, lines 100-129): the jit-cache package's directory when it
    is installed, else ``<flashinfer>/data/aot``. Imports neither torch nor
    FlashInfer itself; None when neither package is installed."""
    if importlib.util.find_spec("flashinfer_jit_cache") is not None:
        try:
            import flashinfer_jit_cache
            return str(flashinfer_jit_cache.get_jit_cache_dir())
        except Exception:  # noqa: BLE001 -- a broken package reads as "not installed"
            pass
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or not spec.origin:
        return None
    return os.path.join(os.path.dirname(spec.origin), "data", "aot")


def module_path(name: str, directory: Optional[str] = None) -> Optional[str]:
    d = aot_dir() if directory is None else directory
    return None if d is None else os.path.join(d, name, f"{name}.so")


def _cuda_home() -> Optional[str]:
    """``flashinfer/jit/cpp_ext.py`` `get_cuda_path` (v0.6.13): CUDA_HOME, CUDA_PATH,
    the directory of `which nvcc`, /usr/local/cuda."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if home:
        return home
    nvcc = shutil.which("nvcc")
    if nvcc:
        return os.path.dirname(os.path.dirname(nvcc))
    return "/usr/local/cuda" if os.path.isdir("/usr/local/cuda") else None


@functools.lru_cache(maxsize=None)
def _nvcc_archs(nvcc: str) -> Tuple[str, ...]:
    try:
        out = subprocess.run([nvcc, "--list-gpu-arch"], capture_output=True, text=True,
                             timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(out.split())


def _nvcc_candidate() -> str:
    """The nvcc FlashInfer's JIT would run (``FLASHINFER_NVCC``, else
    ``$cuda_home/bin/nvcc``, cpp_ext.py:268), whether or not it exists; "" when
    there is no CUDA home at all."""
    nvcc = os.environ.get("FLASHINFER_NVCC")
    if not nvcc:
        home = _cuda_home()
        nvcc = os.path.join(home, "bin", "nvcc") if home else ""
    return nvcc


def nvcc_path() -> Optional[str]:
    """That nvcc when the file exists, else None: FlashInfer cannot compile here."""
    nvcc = _nvcc_candidate()
    return nvcc if nvcc and os.path.isfile(nvcc) else None


def jit_can_build(cap: Cap) -> Tuple[bool, str]:
    """Whether FlashInfer's JIT can compile for ``cap`` on this host: the nvcc it
    would run exists and lists ``compute_XY``."""
    nvcc = _nvcc_candidate()
    if not nvcc or not os.path.isfile(nvcc):
        return False, f"no prebuilt .so and no nvcc to JIT-compile it ({nvcc or 'no CUDA home'})"
    want = f"compute_{cap[0]}{cap[1]}"
    if want in _nvcc_archs(nvcc):
        return True, f"no prebuilt .so; {nvcc} can JIT-compile {want}"
    return False, f"no prebuilt .so, and {nvcc} does not list {want}"


def module_has_image(name: str, cap: Cap, directory: Optional[str] = None) -> Tuple[bool, str]:
    """Whether FlashInfer's module ``name`` can run on a GPU of capability ``cap``.

    With the prebuilt ``.so`` present, its fatbin decides: SASS for this exact
    capability or its ``a`` form, a family or plain image that covers it, or PTX
    at or below it. A fatbin the walk cannot read is unknown and answers True, so
    a launch decides (`so_covers`). With no ``.so`` FlashInfer JIT-compiles, so
    the answer is whether an nvcc it would use lists ``compute_XY``. CPU only; no
    CUDA call."""
    path = module_path(name, directory)
    if path is None:
        return False, "FlashInfer is not installed"
    if not os.path.isfile(path):
        return jit_can_build(cap)
    ok, held = so_covers(path, cap)
    sm = f"sm_{cap[0]}{cap[1]}"
    if ok is None:
        return True, f"{sm} not checked ({held}); a launch decides"
    return ok, (f"{sm} ok ({held})" if ok else f"{sm} missing from {path} ({held})")


# ------------------------------------------------- serving with the driver only
#
# Where the serving path compiles code at run time (flashinfer-python 0.6.13,
# torch 2.8.0+cu128, read 2026-12-03):
#
# * FlashInfer. Every op is a `JitSpec`; `build_and_load` (jit/core.py:307)
#   loads `<aot_dir>/<op>/<op>.so` when it exists and otherwise runs nvcc
#   through ninja (`build`, core.py:289). The prebuilt ops come from the
#   `flashinfer-jit-cache` wheel. It is NOT on PyPI (pypi.org answers 404 for
#   it), only on FlashInfer's own index, https://flashinfer.ai/whl/cu<NNN>/.
#   0.6.13+cu128 holds 562 ops: batch decode / prefill for head sizes 64, 128
#   and 256 with fp16, bf16 and fp8 KV, single decode / prefill, attention-sink
#   prefill (head size 64), 4 MLA variants, sampling, norm, rope, page, topk,
#   the MoE and GEMM families. An op outside that set (another head size, say)
#   still needs nvcc.
# * FlashInfer's trtllm-gen cubins. Without `flashinfer-cubin` (on PyPI,
#   0.6.13 is its newest release, 458 MB) FlashInfer downloads them at first use.
#   That needs network, not a compiler.
# * Triton. It compiles its kernels with its own bundled ptxas, but builds a
#   small C launcher (`cuda_utils.so`) with the host C compiler and Python.h at
#   first use (scripts/deb/postinst installs python3-dev for this).
# * torch's NVRTC (tnd/nvrtc_toolchain.py): a runtime library from a pip
#   wheel; no toolkit.
#
# `startup_check` runs before the model class loads (tnd.models.get_model_class).
# With no nvcc it refuses a start that would compile every FlashInfer op, and it
# wraps `JitSpec.build` so that a single op missing from the prebuilt set fails
# at once with the op's name and the fix, not inside a ninja/nvcc call.

# "warn" turns the start-up refusal into a warning.
JIT_CHECK_ENV = "TND_FLASHINFER_JIT_CHECK"
# The index that holds flashinfer-jit-cache for one CUDA variant.
JIT_CACHE_LINKS = "https://flashinfer.ai/whl/cu{variant}/flashinfer-jit-cache/"


class KernelUnavailable(RuntimeError):
    """A FlashInfer op is neither prebuilt nor compilable on this machine."""


def _dist_version(dist: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:  # noqa: BLE001 -- not installed, or broken metadata
        return None


def torch_cuda_variant() -> Optional[int]:
    """torch's CUDA as FlashInfer's index names it: ``2.8.0+cu128`` -> 128.
    Read from the package metadata, so torch is not imported. None when torch
    is absent or is not a CUDA build."""
    v = _dist_version("torch") or ""
    _, _, local = v.partition("+")
    if local.startswith("cu") and local[2:].isdigit():
        return int(local[2:])
    if local:
        return None  # +cpu, +rocm6.4, ...
    # PyPI's own torch carries no local tag: torch 2.8.0 from PyPI is "2.8.0" and is a
    # CUDA 12.8 build. Its torch/version.py still says so (`cuda = '12.8'`). Without this
    # a plain `pip install` of the wheel printed no install command.
    from tnd import lib_facts  # noqa: PLC0415 -- imports neither torch nor tnd
    cuda = lib_facts.torch_cuda(lib_facts.torch_version_py_text())
    if cuda:
        major, _, minor = cuda.partition(".")
        if major.isdigit() and minor.split(".")[0].isdigit():
            return int(major) * 10 + int(minor.split(".")[0])
    return None


def gpu_caps() -> List[Cap]:
    """The visible GPUs' compute capabilities from ``nvidia-smi`` (part of the
    driver); [] when it is absent or fails."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_caps(out)


def flashinfer_workspace_base() -> str:
    """The ``FLASHINFER_WORKSPACE_BASE`` the server runs FlashInfer with: the variable when
    set, else ``<QIX_CACHE_DIR>/flashinfer``, where `tnd.serve.main` points it
    (`tnd.startup_cache.point_compiler_caches`) before any FlashInfer call. So
    ``python -m tnd.flashinfer_toolchain prebuilt`` and ``qix-doctor``, which run without
    that step, look where the server will."""
    base = os.environ.get("FLASHINFER_WORKSPACE_BASE")
    if base:
        return base
    from tnd import startup_cache  # noqa: PLC0415 -- light (no torch); only when the variable is unset
    return os.path.join(startup_cache.cache_root(),
                        dict(startup_cache.COMPILER_CACHES)["FLASHINFER_WORKSPACE_BASE"])


def jit_dir_modules() -> List[str]:
    """Ops FlashInfer already compiled on this machine for the installed
    flashinfer-python, in its JIT cache (`flashinfer_workspace_base`, then
    ``.cache/flashinfer/<version>/<archs>/cached_ops/<op>/<op>.so``,
    jit/env.py). They load without nvcc (`install_jit_guard`). Ops another
    flashinfer-python version compiled are not counted: FlashInfer never loads
    them. [] when flashinfer-python is not installed."""
    import glob
    version = _dist_version("flashinfer-python")
    if not version:
        return []
    base = flashinfer_workspace_base()
    root = glob.escape(os.path.join(base, ".cache", "flashinfer", version))
    # <archs> is empty when FlashInfer saw no GPU and no FLASHINFER_CUDA_ARCH_LIST.
    found = glob.glob(os.path.join(root, "*", "cached_ops", "*", "*.so"))
    found += glob.glob(os.path.join(root, "cached_ops", "*", "*.so"))
    return sorted({os.path.basename(os.path.dirname(p)) for p in found})


def pip_install(python: str, *, has_pip: Optional[bool] = None,
                uv: Optional[str] = None) -> Tuple[List[str], str]:
    """How to install into ``python``'s environment: (lines to run first, the
    install command). A venv made by ``uv venv`` has no pip, so
    ``python -m pip`` fails there: use ``uv pip install --python`` when uv is
    on PATH, else bootstrap pip with ``ensurepip``. ``has_pip`` and ``uv``
    default to this interpreter's pip and ``shutil.which("uv")``."""
    if has_pip is None:
        has_pip = importlib.util.find_spec("pip") is not None
    if has_pip:
        return [], f"{python} -m pip install"
    if uv is None:
        uv = shutil.which("uv")
    if uv:
        return [], f"uv pip install --python {python}"
    return [f"{python} -m ensurepip --upgrade"], f"{python} -m pip install"


def install_release(installed: Optional[str], cu: int, caps: Sequence[Cap]) -> Tuple[str, str]:
    """``(flashinfer-python version, reason)``: the release to install into an
    environment whose flashinfer-python is ``installed`` (None when absent), under
    torch CUDA variant ``cu`` with the visible GPUs ``caps``.

    `prebuilt_commands` and ``qix-doctor``'s FlashInfer hint both ask this, so
    the doctor never names a release the engine's own install command would not
    . An installed release from 0.6.13 to 0.6.18 that has a jit-cache
    for this GPU and is not below `choose_release`'s pick is kept; anything else,
    0.7 or later included, gets `choose_release`, which picks only measured 0.6.x
    releases. So it upgrades exactly where the ``release`` command (tnd-setup)
    says ``upgrade``: a 0.6.14 to 0.6.17 on a Blackwell GPU or under CUDA 13,
    whose floor is 0.6.18 (`_FLOORS`)."""
    pick = choose_release(cu, caps)
    if installed:
        base = ".".join(installed.split("+")[0].split(".")[:3])
        # Every release from 0.6.13 to 0.6.18 has a published jit-cache (`_PUBLISHED`
        # keys the variants), so any of them at or above the floor is kept: the wheel's
        # default 0.6.17 is not moved to 0.6.13 on a Hopper. Below the floor it is
        # upgraded, as tnd-setup does: on a B300 that is 0.6.18, outside the wheel's
        # `flashinfer-python<0.6.18` (setup.py CUDA_DEPENDENCIES
        # amendment 2026-12-07).
        span = sorted(_PUBLISHED, key=_version_tuple)
        if (_version_tuple(span[0]) <= _version_tuple(base) <= _version_tuple(span[-1])
                and not is_below(base, pick[0])):
            variant, _ = choose_jit_cache_variant(cu, caps, base)
            if variant is not None:
                return base, f"{base}: the installed release (jit-cache cu{variant})"
    return pick


def published_jit_cache(cu: int, caps: Sequence[Cap], version: str) -> Optional[int]:
    """The CUDA variant of the published flashinfer-jit-cache ``version`` that
    covers ``caps`` under torch CUDA ``cu``; None when none is published, and
    FlashInfer then compiles each op at first use (where an nvcc exists)."""
    variant, _ = choose_jit_cache_variant(cu, caps, version)
    if variant is None or variant not in _PUBLISHED[_published_key(version)]:
        return None
    return variant


def prebuilt_commands(python: str, installed: Optional[str], cu: Optional[int],
                      caps: Sequence[Cap],
                      installer: Optional[Tuple[List[str], str]] = None) -> List[str]:
    """The commands that install FlashInfer's prebuilt kernels into this
    environment. ``installed`` is the flashinfer-python version, ``cu`` torch's
    CUDA variant (128), ``caps`` the visible GPUs. [] when no published
    jit-cache fits this torch.

    The jit-cache must carry the same version as flashinfer-python
    (jit/env.py `_get_aot_dir` raises otherwise), so the installed release is
    kept when a jit-cache is published for it; else `choose_release` picks one.
    ``installer`` is `pip_install`'s answer, computed for ``python`` when None."""
    if cu is None:
        return []
    want, _ = install_release(installed, cu, caps)
    variant = published_jit_cache(cu, caps, want)
    if variant is None:
        return []
    cubin = cubin_for(want)
    # flashinfer-cubin has no release newer than 0.6.13, and FlashInfer's import refuses
    # a mismatched cubin unless FLASHINFER_DISABLE_VERSION_CHECK=1 (jit/env.py
    # `_get_cubin_dir`). The server sets that variable itself only for a pairing in
    # `lib_facts._KNOWN_PAIRINGS`; for any other (0.6.17 with 0.6.13, the wheel's default,
    #) a fix that relied on the user's `export` failed at import in every shell
    # unit or container without it. Then leave the cubin out: FlashInfer fetches the
    # trtllm-gen cubins at first use (network, no compiler); the jit-cache alone serves a
    # Hopper and compiles nothing (1x H100, 2026-12-07).
    from tnd import lib_facts  # noqa: PLC0415 -- imports neither torch nor tnd
    paired = cubin == want or any(want == p[0] and cubin == p[1] and cu // 10 >= p[2]
                                  for p in lib_facts._KNOWN_PAIRINGS)
    first, pip = installer if installer is not None else pip_install(python)
    lines = list(first) + [
             f'{pip} "flashinfer-python=={want}"' + (f' "flashinfer-cubin=={cubin}"' if paired else ""),
             f'{pip} "flashinfer-jit-cache=={want}" --no-index '
             f'--find-links {JIT_CACHE_LINKS.format(variant=variant)}']
    if paired and cubin != want:
        # A known pairing: the server sets the variable itself; the export is for
        # `import flashinfer` outside it (qix-doctor, a user's own script).
        lines.append("export FLASHINFER_DISABLE_VERSION_CHECK=1")
    return lines


def _fix_text(commands: Sequence[str]) -> str:
    steps = []
    if commands:
        steps.append("install FlashInfer's prebuilt kernels:\n      " + "\n      ".join(commands))
    steps.append("or install a CUDA toolkit with nvcc that matches torch's CUDA and set "
                 "CUDA_HOME (FlashInfer then compiles each missing kernel once and caches it)")
    return "Fix: " + "\n    ".join(steps)


def missing_kernel_message(name: str, commands: Sequence[str], jit_cache: Optional[str]) -> str:
    where = (f"flashinfer-jit-cache {jit_cache} does not include it" if jit_cache
             else "flashinfer-jit-cache is not installed")
    cmds = [] if jit_cache else commands
    return (f"FlashInfer kernel '{name}' is not prebuilt ({where}), and this machine has no "
            f"CUDA compiler (nvcc) to build it.\n    {_fix_text(cmds)}")


@dataclasses.dataclass
class StartupVerdict:
    """What `startup_check` found. ``level`` is "ok", "warn" or "fail"."""
    level: str
    lines: List[str]
    nvcc: Optional[str] = None
    commands: List[str] = dataclasses.field(default_factory=list)


def startup_check(env: Optional[Dict[str, str]] = None) -> StartupVerdict:
    """Can this machine run FlashInfer's kernels without compiling them?

    * FlashInfer not installed, or an nvcc found: "ok".
    * No nvcc and flashinfer-jit-cache installed: "ok"; an op outside the cache
      fails at first use with its name (`install_jit_guard`).
    * No nvcc, no jit-cache, but ops already compiled in FlashInfer's JIT cache:
      "warn"; those ops load, any other fails at first use.
    * No nvcc, no jit-cache, nothing compiled: "fail", unless
      ``TND_FLASHINFER_JIT_CHECK=warn``.

    A Triton install with no C compiler adds a warning line. CPU only."""
    env = os.environ if env is None else env
    lines: List[str] = []
    level = "ok"
    if importlib.util.find_spec("triton") is not None:
        cc = env.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if not cc:
            level = "warn"
            lines.append("auto-config: triton = no C compiler (CC, gcc, clang): Triton builds "
                         "its launcher with one at first use. Fix: install g++ (it brings gcc) and the Python "
                         "headers (Debian/Ubuntu: apt-get install g++ python3-dev)")
    if importlib.util.find_spec("flashinfer") is None:
        return StartupVerdict(level, lines)
    nvcc = nvcc_path()
    if nvcc:
        lines.append(f"auto-config: flashinfer kernels = prebuilt where installed; "
                     f"nvcc {nvcc} compiles the rest")
        return StartupVerdict(level, lines, nvcc=nvcc)
    jit_cache = _dist_version("flashinfer-jit-cache")
    installed = _dist_version("flashinfer-python")
    commands = prebuilt_commands(sys.executable, installed, torch_cuda_variant(), gpu_caps())
    if jit_cache:
        lines.append(f"auto-config: flashinfer kernels = flashinfer-jit-cache {jit_cache}, no nvcc: "
                     "a kernel outside it stops the server at first use, naming the kernel")
        return StartupVerdict(level, lines, commands=commands)
    compiled = jit_dir_modules()
    if compiled:
        lines.append(f"auto-config: flashinfer kernels = {len(compiled)} compiled earlier in "
                     "FlashInfer's JIT cache, no jit-cache, no nvcc: any other kernel stops the "
                     f"server at first use. {_fix_text(commands)}")
        return StartupVerdict("warn", lines, commands=commands)
    msg = ("no prebuilt FlashInfer kernels (flashinfer-jit-cache is not installed) and no "
           f"CUDA compiler (nvcc), so FlashInfer cannot load its attention kernels. {_fix_text(commands)}")
    if (env.get(JIT_CHECK_ENV) or "").strip().lower() == "warn":
        lines.append(f"auto-config: flashinfer kernels = {msg} ({JIT_CHECK_ENV}=warn: starting anyway)")
        return StartupVerdict("warn", lines, commands=commands)
    lines.append(f"auto-config: flashinfer kernels = {msg}\n    To start anyway: {JIT_CHECK_ENV}=warn")
    return StartupVerdict("fail", lines, commands=commands)


_GUARD_INSTALLED = False


def install_jit_guard(commands: Sequence[str] = ()) -> bool:
    """Wrap FlashInfer's ``JitSpec.build`` so that, with no nvcc, an op that is
    neither prebuilt nor already compiled raises `KernelUnavailable` naming it,
    instead of failing inside ninja, and an op compiled earlier loads its .so
    without the build step (which needs nvcc even when nothing is stale). ``build`` runs only when the op is not in
    the AOT dir (core.py:307), so a prebuilt op never reaches the wrapper.
    Imports FlashInfer (and so torch). False when FlashInfer cannot be imported."""
    global _GUARD_INSTALLED
    if _GUARD_INSTALLED:
        return True
    try:
        from flashinfer.jit import core
    except Exception:  # noqa: BLE001 -- the import guard elsewhere reports it
        return False
    original = core.JitSpec.build
    cmds = list(commands)

    def build(self, *args, **kwargs):
        if nvcc_path() is None:
            if os.path.isfile(str(self.jit_library_path)):
                # Compiled earlier on this machine. FlashInfer's own build always
                # writes the ninja file first, and that asks for nvcc
                # (`write_ninja` -> `generate_ninja_build_for_op` -> `get_cuda_path`,
                # v0.6.13), so it is skipped: `build_and_load` then loads the .so.
                return None
            raise KernelUnavailable(missing_kernel_message(
                self.name, cmds, _dist_version("flashinfer-jit-cache")))
        return original(self, *args, **kwargs)

    build.__wrapped__ = original  # type: ignore[attr-defined]
    core.JitSpec.build = build
    _GUARD_INSTALLED = True
    return True


def require_kernels(log: logging.Logger = logger) -> None:
    """Run `startup_check` once per process, on a machine with a CUDA GPU, and
    log its lines. Raise `KernelUnavailable` on "fail"; install the JIT guard
    when there is no nvcc.

    Called only where FlashInfer will load, so a model served without it starts
    as before: the attach of the decode / MLA runners (`model_runner_base`), the
    gpt-oss sink runners, a DeepSeek-V4 / V4.1 model (`tnd.models.get_model_class`)
    and auto-config's fp8 paged-prefill probe (`tnd.serve._fp8_paged_prefill_verdict`).
    A (head_dim, page) outside `FLASHINFER_SUPPORTED`, or ``TND_DISABLE_FLASHINFER=1``,
    reaches none of them."""
    global _CHECKED
    if _CHECKED:
        return
    torch = sys.modules.get("torch")
    try:
        if torch is None or not torch.cuda.is_available():
            return
    except Exception:  # noqa: BLE001
        return
    _CHECKED = True
    verdict = startup_check()
    for line in verdict.lines:
        log.log(logging.ERROR if verdict.level == "fail" else
                logging.WARNING if verdict.level == "warn" else logging.INFO, "%s", line)
    if verdict.level == "fail":
        raise KernelUnavailable("\n".join(verdict.lines))
    if verdict.nvcc is None and importlib.util.find_spec("flashinfer") is not None:
        install_jit_guard(verdict.commands)


_CHECKED = False


# ------------------------------------------- fetch the prebuilt kernels at start

# `QIX_PREBUILT_KERNELS=0` stops `fetch_prebuilt` from installing anything; the start
# then refuses or compiles exactly as it did before this step existed.
PREBUILT_ENV = "QIX_PREBUILT_KERNELS"


def cxx_missing(env: Optional[Dict[str, str]] = None) -> List[str]:
    """The compilers FlashInfer's JIT runs that cannot preprocess C++ (`-x c++ -E -`).

    The same probe as ``qix_doctor._cxx_missing`` (flashinfer/jit/cpp_ext.py, 0.6.17): nvcc's
    host compiler is ``CC``, else ``NVCC_CCBIN``, else gcc; the ninja C++ rule runs ``CXX``,
    else ``c++``. A gcc with no cc1plus (Debian's ``gcc`` package without ``g++``) fails it:
    the first start then stops with "cannot execute 'cc1plus'" (GCP L4, 2026-12-16)."""
    import shlex
    env = os.environ if env is None else env
    missing: List[str] = []
    for cmd in (env.get("CC") or env.get("NVCC_CCBIN") or "gcc", env.get("CXX") or "c++"):
        try:
            r = subprocess.run([*shlex.split(cmd), "-x", "c++", "-E", "-"], input="",
                               capture_output=True, text=True, timeout=30, check=False)
            ok = r.returncode == 0
        except (OSError, ValueError, subprocess.SubprocessError):
            ok = False
        if not ok and cmd not in missing:
            missing.append(cmd)
    return missing


def _base(version: Optional[str]) -> str:
    return (version or "").split("+")[0]


def fetch_reason(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Why this start would need FlashInfer's prebuilt kernels it does not have, or None.

    None when FlashInfer is not installed, ``TND_DISABLE_FLASHINFER=1`` keeps it from loading, or
    nvidia-smi lists no GPU (`require_kernels` checks nothing there either). Otherwise a reason when:
    * a flashinfer-jit-cache is installed whose version is not flashinfer-python's: FlashInfer's
      import refuses that pair (jit/env.py `_get_aot_dir`); a later re-resolve of iturai-qix can
      move flashinfer-python back below a jit-cache this function installed;
    * no jit-cache, no nvcc and no op compiled earlier: `startup_check` says "fail";
    * no jit-cache, an nvcc, but no working C++ compiler: the first op FlashInfer compiles fails.
    A model that never reaches a FlashInfer runner (an unsupported head size) still gets the install:
    the model is not read this early."""
    env = os.environ if env is None else env
    if importlib.util.find_spec("flashinfer") is None or env.get("TND_DISABLE_FLASHINFER", "0") == "1":
        return None
    if not gpu_caps():
        return None
    jit, fi = _dist_version("flashinfer-jit-cache"), _dist_version("flashinfer-python")
    if jit:
        if fi and _base(jit) != _base(fi):
            return (f"flashinfer-jit-cache {jit} does not match flashinfer-python {fi}, and FlashInfer "
                    "refuses that pair")
        return None
    if nvcc_path() is None:
        if jit_dir_modules():
            return None  # `startup_check` warns; those ops load without a compiler
        return "no nvcc to compile FlashInfer's kernels"
    missing = cxx_missing(env)
    if missing:
        return (f"nvcc is here, but {' and '.join(missing)} cannot compile C++ "
                "(no g++), so FlashInfer cannot build its kernels")
    return None


def fetch_prebuilt(env: Optional[Dict[str, str]] = None, log: logging.Logger = logger,
                   run=subprocess.run) -> bool:
    """Install FlashInfer's prebuilt kernels into this environment when the start needs them.

    `tnd.serve.main` calls this once per serving process, before FlashInfer or torch is imported.
    It runs the commands `startup_check` prints as the fix (`prebuilt_commands`), so a
    `pip install iturai-qix` or `uvx` start needs neither nvcc nor g++. ``QIX_PREBUILT_KERNELS=0``
    (or ``false``, ``no``, ``off``) turns it off. A failed install is logged and the start goes on:
    `require_kernels` then refuses with the commands, as before. True when a matching jit-cache is
    installed afterwards."""
    env = os.environ if env is None else env
    if (env.get(PREBUILT_ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if fetch_reason(env) is None:
        return False
    _launch_key(env)
    # tnd-serve may start several ranks of one environment at once: one installs, the others
    # wait on the lock and then find the jit-cache in place (`fetch_reason` answers None), or
    # find the first rank's failure recorded and do not repeat it.
    with _prebuilt_lock() as marker:
        return _fetch_locked(env, log, run, marker)


def _prebuilt_lock():
    """Hold an exclusive flock on ``<dir>/.qix-prebuilt-kernels.lock`` (the environment's prefix, else
    the temp dir); yield the path of the failure marker beside it, or None when no lock file could be
    opened. A file system that refuses flock (ENOLCK on some NFS and overlay mounts) runs the install
    unlocked rather than stopping the start. Neither file is opened through a symlink."""
    import contextlib
    import fcntl
    import tempfile

    @contextlib.contextmanager
    def held():
        fd, where = None, None
        for d in (sys.prefix, tempfile.gettempdir()):
            try:
                fd = os.open(os.path.join(d, ".qix-prebuilt-kernels.lock"),
                             os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o644)
                where = d
                break
            except OSError:
                continue
        try:
            if fd is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                except OSError:
                    pass
            yield os.path.join(where, ".qix-prebuilt-kernels.failed") if where else None
        finally:
            if fd is not None:
                os.close(fd)  # closing the descriptor releases the lock
    return held()


LAUNCH_ENV = "QIX_PREBUILT_LAUNCH"


def _launch_key(env: Dict[str, str]) -> str:
    """The same for every rank and re-exec of one launch, which inherit ``QIX_PREBUILT_LAUNCH`` from
    the first process; set here when absent. A restart (systemd, `docker restart`, a new shell)
    starts without it, so it tries the install once more. The parent's PID could not tell a restart
    apart under systemd or as a container's PID 1, where it never changes."""
    key = env.get(LAUNCH_ENV)
    if not key:
        key = f"{os.getpid()}.{time.time_ns()}"
        env[LAUNCH_ENV] = key
    return f"{key} {_dist_version('flashinfer-python')}"


def _fetch_locked(env: Dict[str, str], log: logging.Logger, run, marker: Optional[str] = None) -> bool:
    importlib.invalidate_caches()
    reason = fetch_reason(env)
    if reason is None:
        return _dist_version("flashinfer-jit-cache") is not None
    if marker:
        try:
            with open(marker) as fh:
                if fh.read().strip() == _launch_key(env):
                    log.warning("auto-config: flashinfer kernels = %s; another rank of this launch "
                                "failed to install the prebuilt kernels, so this one does not retry", reason)
                    return False
        except OSError:
            pass
    cmds = [c for c in prebuilt_commands(sys.executable, _dist_version("flashinfer-python"),
                                         torch_cuda_variant(), gpu_caps())
            if not c.startswith("export ")]  # the server sets the variable itself (lib_facts)
    if not cmds:
        log.warning("auto-config: flashinfer kernels = %s, and no prebuilt kernels are published "
                    "for this torch and GPU; install a CUDA toolkit with nvcc and g++", reason)
        return False
    import shlex
    log.info("auto-config: flashinfer kernels = %s: installing FlashInfer's prebuilt kernels "
             "into this environment (%s=0 turns this off)", reason, PREBUILT_ENV)
    for cmd in cmds:
        log.info("auto-config: flashinfer kernels = running: %s", cmd)
        try:
            r = run(shlex.split(cmd), check=False)
            code = r.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            code, cmd = None, f"{cmd} ({type(exc).__name__}: {exc})"
        if code != 0:
            log.warning("auto-config: flashinfer kernels = the install failed (exit %s): %s. "
                        "Run it by hand, or install a CUDA toolkit with nvcc and g++", code, cmd)
            if marker:
                try:
                    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                                 0o644)
                    with os.fdopen(fd, "w") as fh:
                        fh.write(_launch_key(env) + "\n")
                except OSError:
                    pass
            return False
    importlib.invalidate_caches()
    jit = _dist_version("flashinfer-jit-cache")
    ok = jit is not None and _base(jit) == _base(_dist_version("flashinfer-python"))
    log.info("auto-config: flashinfer kernels = flashinfer-jit-cache %s installed", jit if ok else "NOT")
    return ok


# ---------------------------------------------------------- one launch, once

_MXFP8: Optional[Tuple[bool, str]] = None


class GpuDeviceFault(RuntimeError):
    """The GPU or its driver failed the probe launch; the kernel was never judged.

    A probe that reads this as "the kernel cannot run here" picks the slower
    route for the whole process and logs the wrong cause. Autobench run
    (4x B300): GPU 1 had 2 uncorrected ECC errors from boot, and
    rank g0r1 logged "mxfp8_quantize does not run on sm_103" for
    "CUDA-capable device(s) is/are busy or unavailable"."""


# cudaError_t values (CUDA runtime API, `driver_types.h`) that name a failed
# device, driver or memory state. None of them says the code lacks an image for
# this GPU: that is cudaErrorNoKernelImageForDevice (209) and the PTX errors
# (218, 222), which stay "not usable".
# The 7xx launch errors and 999 leave the CUDA context unusable: every later
# launch in the process fails with the same error, so caching "not usable" and
# serving another route only moves the failure to the next kernel.
_DEVICE_FAULT_CODES = {
    2: "cudaErrorMemoryAllocation",
    46: "cudaErrorDevicesUnavailable",
    100: "cudaErrorNoDevice",
    101: "cudaErrorInvalidDevice",
    214: "cudaErrorECCUncorrectable",
    220: "cudaErrorNvlinkUncorrectable",
    700: "cudaErrorIllegalAddress",
    702: "cudaErrorLaunchTimeout",
    710: "cudaErrorAssert",
    714: "cudaErrorHardwareStackError",
    715: "cudaErrorIllegalInstruction",
    716: "cudaErrorMisalignedAddress",
    717: "cudaErrorInvalidAddressSpace",
    718: "cudaErrorInvalidPc",
    719: "cudaErrorLaunchFailure",
    999: "cudaErrorUnknown",
}
# The same errors as torch prints them (cudaGetErrorString), for the exception path.
_DEVICE_FAULT_TEXT = (
    "out of memory",
    "busy or unavailable",
    "no cuda-capable device",
    "invalid device ordinal",
    "uncorrectable ecc",
    "uncorrectable nvlink",
    "illegal memory access",
    "launch timed out",
    "device-side assert",
    "hardware stack error",
    "illegal instruction",
    "misaligned address",
    "not supported on global/shared address space",
    "invalid program counter",
    "unspecified launch failure",
    "cuda error: unknown error",   # 999 as torch prints it; bare "unknown error" is too common a phrase
)
# Out of memory stops the rank too, but the GPU is not damaged: another process
# holds the memory. It gets its own message, so nobody chases ECC errors for it.
_OUT_OF_MEMORY = ("cudaErrorMemoryAllocation", "out of memory")


def device_fault(text: str, code: int = 0) -> str:
    """The name of the device fault in ``text`` / ``code``, or "" when the error
    can be a kernel-support error. CPU only."""
    if code in _DEVICE_FAULT_CODES:
        return _DEVICE_FAULT_CODES[code]
    low = text.lower()
    for needle in _DEVICE_FAULT_TEXT:
        if needle in low:
            return needle
    return ""


def _which_gpu() -> str:
    """CUDA device 0 named so a person can find it: the rank's
    ``CUDA_VISIBLE_DEVICES`` entry (each EP rank sees only its own GPU, so "GPU 0"
    is logical) and, when torch can still read it, the PCI bus id."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    name = f"GPU {vis} (CUDA_VISIBLE_DEVICES={vis}, CUDA device 0)" if vis else "GPU 0"
    try:
        import torch
        props = torch.cuda.get_device_properties(0)
        bus = getattr(props, "pci_bus_id", None)
        if bus is not None:
            name += (f", PCI {int(getattr(props, 'pci_domain_id', 0)):08X}:{int(bus):02X}:"
                     f"{int(getattr(props, 'pci_device_id', 0)):02X}.0")
    except Exception:  # noqa: BLE001 -- a faulted GPU may not answer; the name is enough
        pass
    return name


def _raise_on_device_fault(text: str, code: int = 0, cause: Optional[BaseException] = None) -> None:
    fault = device_fault(text, code)
    if not fault:
        return
    where = _which_gpu()
    shown = " ".join(text.split())[:300]
    if fault in _OUT_OF_MEMORY:
        raise GpuDeviceFault(
            f"{where} ran out of memory in FlashInfer's mxfp8_quantize probe ({shown}). "
            f"The GPU memory is full: another process holds it (`nvidia-smi` lists it). "
            f"This is not a missing kernel image and not a hardware fault") from cause
    raise GpuDeviceFault(
        f"{where} failed FlashInfer's mxfp8_quantize probe with a device error ({fault}: "
        f"{shown}). This is a GPU or driver fault, not a missing kernel image: check "
        f"`nvidia-smi -q -d ECC,ROW_REMAPPER` on that GPU and move off it") from cause


def mxfp8_quantize_usable() -> Tuple[bool, str]:
    """``(usable, reason)`` for FlashInfer's ``mxfp8_quantize`` on CUDA device 0.

    One call on a zero ``[1, 128]`` bf16 tensor on device 0 (the GPU the image
    check read), then a synchronize and ``cudaGetLastError``, inside ``try``;
    decided once per process. The last-error read catches a launch error the
    wrapper did not check, which would otherwise stay pending and surface in the
    next checked kernel. A "no kernel image" launch error does not
    poison the CUDA context, so this runs in the serving process (the same pattern
    as ``v4_index_score._probe_wide_topk``). The trtllm MoE, the EP exchanges and
    the Mega MoE staged path all quantise with it.

    A device fault (`device_fault`) raises `GpuDeviceFault` and caches nothing:
    the GPU failed, so the kernel was never judged, and a server on that GPU
    must stop with the true cause rather than serve a slower route."""
    global _MXFP8
    if _MXFP8 is not None:
        return _MXFP8
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        _MXFP8 = (False, f"torch does not import ({e})")
        return _MXFP8
    if not torch.cuda.is_available():
        _MXFP8 = (False, "no CUDA device")
        return _MXFP8
    if torch.cuda.is_current_stream_capturing():
        return False, "a CUDA graph is capturing; not decided"
    try:
        cap = tuple(torch.cuda.get_device_capability(0))
        if cap[0] == 10:
            ok, why = module_has_image("mxfp8_quantization_sm100", cap)  # type: ignore[arg-type]
            if not ok:
                _MXFP8 = (False, why)
                return _MXFP8
    except Exception as e:  # noqa: BLE001 -- the check failing is a reason, not a crash
        # CUDA's lazy init runs here first: a GPU that is busy or broken fails in
        # get_device_capability, and that is a device fault, not a verdict.
        _raise_on_device_fault(str(e), 0, e)
        _MXFP8 = (False, f"the image check failed: {type(e).__name__}: {e}")
        return _MXFP8
    try:
        from flashinfer import mxfp8_quantize
        with torch.cuda.device(0):
            x = torch.zeros(1, 128, dtype=torch.bfloat16, device="cuda:0")
            mxfp8_quantize(x)
            torch.cuda.synchronize(0)
            err = _cuda_last_error(torch)
        if err:
            _raise_on_device_fault(f"CUDA error {err}", err)
        _MXFP8 = (False, f"one launch left CUDA error {err}") if err else (True, "one launch ran")
    except GpuDeviceFault:
        raise
    except Exception as e:  # noqa: BLE001 -- a kernel-support failure routes around FlashInfer
        # The whole text: FlashInfer and TVM-FFI put the location on line 1 and the
        # CUDA error string on a later line. Only the cached reason is trimmed.
        _raise_on_device_fault(str(e), 0, e)
        first = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
        _MXFP8 = (False, f"one launch failed: {first}")
    return _MXFP8


def _cuda_last_error(torch) -> int:
    """``cudaGetLastError`` (which also clears it) from the libcudart this process
    loaded, or 0 when it cannot be read. torch's ``cudart()`` binding is used when
    it has the call; otherwise the loaded ``libcudart`` through ctypes (the
    jit-cache ``.so`` files link the same ``libcudart.so.12``)."""
    try:
        fn = getattr(torch.cuda.cudart(), "cudaGetLastError", None)
        if fn is not None:
            return int(fn())
    except Exception:  # noqa: BLE001
        pass
    try:
        import ctypes
        with open("/proc/self/maps") as f:
            paths = sorted({ln.split()[-1] for ln in f if "libcudart" in ln and "/" in ln})
        for path in paths:
            lib = ctypes.CDLL(path)
            lib.cudaGetLastError.restype = ctypes.c_int
            return int(lib.cudaGetLastError())
    except Exception:  # noqa: BLE001 -- no reader: rely on the exception path
        pass
    return 0


# --------------------------------------------------------------- the log line

_REPORTED = False


def _flashinfer_version() -> str:
    for dist in ("flashinfer-jit-cache", "flashinfer-python"):
        try:
            from importlib.metadata import version
            return version(dist)
        except Exception:  # noqa: BLE001
            continue
    return "unknown"


def report_lines(cap: Cap, modules: Sequence[str] = V4_ROUTE_MODULES,
                 directory: Optional[str] = None) -> List[str]:
    """One ``auto-config: flashinfer ...`` line per module, plus the trtllm-gen
    FMHA cubins of ``v4_fi_sparse_decode`` (``flashinfer-cubin``, family code
    ``sm100f``), which no jit-cache variant carries."""
    ver = _flashinfer_version()
    lines = []
    for name in modules:
        ok, why = module_has_image(name, cap, directory)
        lines.append(f"auto-config: flashinfer {ver} {name} = {why}")
    if importlib.util.find_spec("flashinfer_cubin") is not None:
        lines.append(f"auto-config: flashinfer {ver} trtllm-gen fmha cubins = flashinfer-cubin "
                     f"(sm100f family code; runs on sm_{cap[0]}{cap[1]} when major is 10)")
    return lines


def report(log: logging.Logger = logger) -> None:
    """Log the module lines once per process, on an sm_100-family GPU with
    FlashInfer installed. ``tnd.models.get_model_class`` calls it next to
    ``triton_toolchain.report()``. Never raises."""
    global _REPORTED
    if _REPORTED:
        return
    try:
        if importlib.util.find_spec("flashinfer") is None:
            return
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return
        cap = tuple(torch.cuda.get_device_capability(0))
        if cap[0] != 10:
            return
        _REPORTED = True
        for line in report_lines(cap):  # type: ignore[arg-type]
            bad = " missing " in line or ("no prebuilt" in line and "can JIT" not in line)
            log.log(logging.WARNING if bad else logging.INFO, "%s", line)
    except Exception as e:  # noqa: BLE001
        log.warning("auto-config: flashinfer = unknown -- the image check failed: %s", e)


# ------------------------------------------------ which jit-cache to install

# The bootstrap fact, read before any cache is installed (nothing else can be
# read then). FlashInfer's release CI, `.github/workflows/release.yml:185` at
# tags v0.6.13 to v0.6.17, x86_64:
#   CUDA < 12.9: 7.5 8.0 8.9 9.0a 10.0a 12.0a
#   CUDA < 13.0: 7.5 8.0 8.9 9.0a 10.0a 10.3a 12.0f
#   otherwise:   7.5 8.0 8.9 9.0a 10.0a 10.3a 12.0f
# v0.6.18 (`ci/cuda-versions.json`) builds cu129 and cu130 for
# 8.0 8.9 9.0a 10.0a 10.3a 12.0f and no cu128. The installed cache's own fatbins
# are the authority afterwards (`check`); this table only picks what to fetch.
_ARCHS_BEFORE_129 = "7.5 8.0 8.9 9.0a 10.0a 12.0a"
_ARCHS_FROM_129 = "7.5 8.0 8.9 9.0a 10.0a 10.3a 12.0f"
# The CUDA variants a FlashInfer 0.6.x jit-cache is published for.
_PUBLISHED = {"0.6.13": (128, 129, 130), "0.6.18": (129, 130)}


def _version_tuple(v: str) -> Tuple[int, ...]:
    out = []
    for part in v.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _published_key(version: str) -> str:
    """The newest `_PUBLISHED` release at or below ``version``: 0.6.19 reads as
    0.6.18 (no cu128), 0.6.15 as 0.6.13. Older than every entry: 0.6.13."""
    want = _version_tuple(version)
    known = sorted(_PUBLISHED, key=_version_tuple)
    best = known[0]
    for k in known:
        if _version_tuple(k) <= want:
            best = k
    return best


def release_arch_list(cu: int) -> List[Image]:
    """The SASS images FlashInfer's release CI builds for CUDA variant ``cu``."""
    text = _ARCHS_BEFORE_129 if cu < 129 else _ARCHS_FROM_129
    out = []
    for tok in text.split():
        variant = tok[-1] if tok[-1] in "af" else ""
        major, minor = tok.rstrip("af").split(".")
        out.append(Image("sass", int(major) * 10 + int(minor), variant))
    return out


def parse_caps(text: str) -> List[Cap]:
    """``"10.3, 10.3 9.0"`` -> ``[(9, 0), (10, 3)]``, unique, sorted."""
    caps = set()
    for tok in text.replace(",", " ").split():
        try:
            major, minor = tok.split(".")
            caps.add((int(major), int(minor)))
        except ValueError:
            continue
    return sorted(caps)


def choose_jit_cache_variant(cu: int, caps: Iterable[Cap],
                             version: str = "0.6.13") -> Tuple[Optional[int], str]:
    """``(variant, reason)``: the lowest CUDA variant at or above torch's CUDA,
    with the same major, whose release arch list covers every capability.

    Same major because a jit-cache ``.so`` links ``libcudart.so.<major>`` (both the
    cu128 and cu129 builds of fused_moe_trtllm_sm100.so NEED only
    ``libcudart.so.12`` and ``libcuda.so.1``), and a venv holds one CUDA major.
    No capability: torch's own CUDA, the rule before 2026-11-30. None when no
    published variant covers every capability."""
    caps = list(caps)
    if not caps:
        return cu, "no GPU visible: torch's CUDA"
    base = ".".join(version.split("+")[0].split(".")[:3])
    published = _PUBLISHED[_published_key(base)]
    for v in sorted(published):
        if v < cu or v // 10 != cu // 10:
            continue
        images = release_arch_list(v)
        if all(any(image_covers(i, c) for i in images) for c in caps):
            sms = ", ".join(f"sm_{c[0]}{c[1]}" for c in caps)
            why = f"cu{v} builds {sms}" + ("" if v == cu else f"; cu{cu} does not")
            return v, why
    sms = ", ".join(f"sm_{c[0]}{c[1]}" for c in caps)
    return None, (f"no flashinfer-jit-cache {base} for CUDA {cu // 10}.x covers {sms} "
                  f"(published: {', '.join(f'cu{v}' for v in published)}; FlashInfer's release.yml "
                  "arch lists); FlashInfer compiles each op at first use where an nvcc for "
                  "this GPU exists, and TND's route probe falls back where none does")


# ------------------------------------------------ which FlashInfer release

# The releases TND has measured. 0.7.x is UNMEASURED, and its jit-cache moved to
# a provider/shim packaging (v0.7.6 release.yml: jit-cache-provider-*,
# jit-cache-shim-*) that `check` has never read.
_MEASURED = ("0.6.13", "0.6.18")
# flashinfer-cubin releases on PyPI, checked 2026-11-30: the newest is 0.6.13.
_CUBIN_RELEASES = ("0.6.13",)
# Feature floors: (what keys it, major, minimum flashinfer-python, why).
# "gpu" keys on a visible GPU's compute-capability major; "cuda" on torch's
# CUDA major. The evidence: docs/PERFORMANCE.md row v4-fi-sparse-decode (2026-10-17) for 0.6.15,
# section 4.2 for 0.6.18.
_FLOORS = (
    ("gpu", 10, "0.6.15",
     "V4 sparse MLA decode imports get_trtllm_gen_multi_ctas_kv_counter_bytes "
     "(flashinfer v0.6.15 utils.py:772; absent in 0.6.13 and 0.6.14); fallback "
     "sparse_attn_2src is 2.88 vs 1.49 ms of decode attention at 64 rows"),
    ("gpu", 10, "0.6.18",
     "V4 fused MXFP8 x MXFP4 MoE: 1.9k-token prefill 6,659 -> 13,000 tok/s on a B300"),
    ("cuda", 13, "0.6.18",
     "every CUDA-13 run TND measured used 0.6.18; 0.6.13 on CUDA 13 is UNMEASURED"),
)


def cubin_for(version: str) -> str:
    """flashinfer-cubin for flashinfer-python ``version``: the same release when
    PyPI has one, else the newest cubin release at or below it."""
    base = ".".join(version.split("+")[0].split(".")[:3])
    if base in _CUBIN_RELEASES:
        return base
    older = [c for c in _CUBIN_RELEASES if _version_tuple(c) <= _version_tuple(base)]
    return max(older or _CUBIN_RELEASES, key=_version_tuple)


def choose_release(cu: int, caps: Iterable[Cap]) -> Tuple[str, str]:
    """``(flashinfer-python version, reason)``: the lowest measured release that
    meets every feature floor of the visible GPUs and torch's CUDA, and that
    has a published jit-cache variant `choose_jit_cache_variant` accepts.

    torch 2.8 + cu128 on a B300 (cc 10.3): 0.6.18 (cache cu129). Hopper on
    cu128: 0.6.13. CUDA 13: 0.6.18. No GPU visible: the CUDA floor alone."""
    caps = list(caps)
    floors = [(ver, why) for kind, major, ver, why in _FLOORS
              if (kind == "gpu" and any(c[0] == major for c in caps))
              or (kind == "cuda" and cu // 10 >= major)]
    need = max((f[0] for f in floors), key=_version_tuple, default="0")
    meets = [v for v in sorted(_MEASURED, key=_version_tuple)
             if _version_tuple(v) >= _version_tuple(need)]
    floor_txt = "; ".join(f">= {v}: {w}" for v, w in floors) or "no feature floor"
    for v in meets:
        variant, _ = choose_jit_cache_variant(cu, caps, v)
        if variant is not None and variant in _PUBLISHED[_published_key(v)]:
            return v, f"{v} (jit-cache cu{variant}); {floor_txt}"
    if meets:
        return meets[0], (f"{meets[0]} with no jit-cache for cu{cu} on this GPU "
                          f"(each op compiles at first use); {floor_txt}")
    top = max(_MEASURED, key=_version_tuple)
    return top, (f"{top}: the newest measured release; the floor {need} is above "
                 f"every measured release (UNMEASURED); {floor_txt}")


# The first FlashInfer release no install path keeps or picks: 0.7.x is
# UNMEASURED (`_MEASURED`;, amended 2026-12-05).
UNSUPPORTED_FROM = "0.7"


def is_unsupported(installed: str) -> bool:
    """True when the installed flashinfer-python is 0.7 or later."""
    return not is_below(installed, UNSUPPORTED_FROM)


def is_below(installed: str, want: str) -> bool:
    """True when the installed flashinfer-python is older than ``want``."""
    return _version_tuple(installed.split("+")[0]) < _version_tuple(want)


def check(directory: str, caps: Sequence[Cap], modules: Sequence[str]) -> Tuple[bool, List[str]]:
    """The install check: for every module and capability, the cache's own fatbin.
    A missing ``.so`` is not a failure here (FlashInfer compiles it at first use),
    nor is a fatbin this walk cannot read (UNKNOWN: the engine's launch decides);
    a ``.so`` read as holding no image for a visible GPU is."""
    ok, lines = True, []
    for name in modules:
        path = os.path.join(directory, name, f"{name}.so")
        if not os.path.isfile(path):
            lines.append(f"{name}: not prebuilt (compiled at first use)")
            continue
        for cap in caps:
            good, held = so_covers(path, cap)
            sm = f"sm_{cap[0]}{cap[1]}"
            word = "UNKNOWN" if good is None else ("ok" if good else "MISSING")
            lines.append(f"{name}: {sm} {word} ({held})")
            ok = ok and good is not False
    return ok, lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="flashinfer_toolchain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("choose", help="print the jit-cache CUDA variant (e.g. 129); exit 1 with a reason when none fits")
    c.add_argument("--cu", type=int, required=True)
    c.add_argument("--caps", default="")
    c.add_argument("--version", default="0.6.13")
    r = sub.add_parser("release", help="print '<python> <cubin> <install|upgrade|replace|keep>' then a reason "
                       "line; replace: the installed release is 0.7 or later")
    r.add_argument("--cu", type=int, required=True)
    r.add_argument("--caps", default="")
    r.add_argument("--installed", default="", help="the venv's flashinfer-python, empty when absent")
    k = sub.add_parser("check", help="read each module's fatbin; exit 1 when a visible GPU has no image")
    k.add_argument("--dir", required=True)
    k.add_argument("--caps", default="")
    k.add_argument("--ops", default=" ".join(V4_ROUTE_MODULES))
    sub.add_parser("prebuilt", help="say whether FlashInfer can load its kernels here without "
                   "nvcc, and print the commands that install the prebuilt ones; exit 1 when "
                   "a server would refuse to start")
    a = ap.parse_args(argv)
    if a.cmd == "prebuilt":
        verdict = startup_check()
        for ln in verdict.lines or ["auto-config: flashinfer = not installed"]:
            print(ln)
        cmds = verdict.commands
        if not cmds and _dist_version("flashinfer-jit-cache") is None:
            cmds = prebuilt_commands(sys.executable, _dist_version("flashinfer-python"),
                                     torch_cuda_variant(), gpu_caps())
        if cmds:
            print("Prebuilt kernels for this environment:")
            for ln in cmds:
                print(f"  {ln}")
        return 1 if verdict.level == "fail" else 0
    if a.cmd == "choose":
        v, why = choose_jit_cache_variant(a.cu, parse_caps(a.caps), a.version)
        if v is None:
            print(why)
            return 1
        print(v)
        return 0
    if a.cmd == "release":
        ver, why = choose_release(a.cu, parse_caps(a.caps))
        if not a.installed:
            action = "install"
        elif is_unsupported(a.installed):
            # 0.7 or later is UNMEASURED (amended 2026-12-05): tnd-setup
            # replaces it with the measured choice rather than keeping it.
            action = "replace"
        else:
            action = "upgrade" if is_below(a.installed, ver) else "keep"
        print(f"{ver} {cubin_for(ver)} {action}")
        print(why)
        return 0
    good, lines = check(a.dir, parse_caps(a.caps), a.ops.split())
    for ln in lines:
        print(ln)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())

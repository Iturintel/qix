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


def jit_can_build(cap: Cap) -> Tuple[bool, str]:
    """Whether FlashInfer's JIT can compile for ``cap`` on this host: the nvcc it
    would run (``FLASHINFER_NVCC``, else ``$cuda_home/bin/nvcc``, cpp_ext.py:268)
    exists and lists ``compute_XY``."""
    nvcc = os.environ.get("FLASHINFER_NVCC")
    if not nvcc:
        home = _cuda_home()
        nvcc = os.path.join(home, "bin", "nvcc") if home else ""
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


# ---------------------------------------------------------- one launch, once

_MXFP8: Optional[Tuple[bool, str]] = None


class GpuDeviceFault(RuntimeError):
    """The GPU or its driver failed the probe launch; the kernel was never judged.

    A probe that reads this as "the kernel cannot run here" picks the slower
    route for the whole process and logs the wrong cause. Autobench run
    20261130132420 (4x B300): GPU 1 had 2 uncorrected ECC errors from boot, and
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
# CUDA major.
_FLOORS = (
    ("gpu", 10, "0.6.15",
     "V4 sparse MLA decode imports get_trtllm_gen_multi_ctas_kv_counter_bytes "
     "(flashinfer v0.6.15 utils.py:772; absent in 0.6.13 and 0.6.14); fallback "
     "sparse_attn_2src is 2.88 vs 1.49 ms of decode attention at 64 rows "
     "(docs/PERFORMANCE.md row v4-fi-sparse-decode, 2026-10-17)"),
    ("gpu", 10, "0.6.18",
     "V4 fused MXFP8 x MXFP4 MoE: 1.9k-token prefill 6,659 -> 13,000 tok/s on a B300 "
     "(docs/sessions/2026-10-13-v4-long-prompt-integration.md section 4.2)"),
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
    r = sub.add_parser("release", help="print '<python> <cubin> <install|upgrade|keep>' then a reason line")
    r.add_argument("--cu", type=int, required=True)
    r.add_argument("--caps", default="")
    r.add_argument("--installed", default="", help="the venv's flashinfer-python, empty when absent")
    k = sub.add_parser("check", help="read each module's fatbin; exit 1 when a visible GPU has no image")
    k.add_argument("--dir", required=True)
    k.add_argument("--caps", default="")
    k.add_argument("--ops", default=" ".join(V4_ROUTE_MODULES))
    a = ap.parse_args(argv)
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

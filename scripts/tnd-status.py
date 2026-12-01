#!/usr/bin/env python3
"""tnd-status -- post-install verification dashboard for the TensorNativeDriver
unified auto-integration.

Answers, in one screen, the two questions a client / QA has right after
``apt install ./tensor-native-driver_*.deb`` (a blackbox to them):

  1. What engines did we find on this box? (transformers / vLLM / TensorRT-LLM,
     plus the native TND C++ HTTP server and the shipped TND Python bits.)
  2. What did the driver actually WIRE, and how do I turn each accel path on?

It is intentionally ZERO-dependency (stdlib only) and NEVER imports torch / the
heavy ``tnd`` engine package -- it probes via ``importlib.util.find_spec`` (which
does not execute a module) and on-disk file checks, so running it costs nothing
and cannot itself trip a CUDA/ABI error. Read-only: it changes no state.

Exit code is always 0 (a status tool, not a gate). ``--json`` emits a machine
-readable snapshot for QA automation; ``--no-color`` forces plain text.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import site
import subprocess
import sys

# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
_USE_COLOR = True


def _c(code: str, s: str) -> str:
    if not _USE_COLOR:
        return s
    return f"\033[{code}m{s}\033[0m"


def _green(s):  return _c("0;32", s)
def _red(s):    return _c("0;31", s)
def _yellow(s): return _c("1;33", s)
def _cyan(s):   return _c("0;36", s)
def _bold(s):   return _c("1", s)


# status tokens
OK = "ok"        # present / active
MISS = "miss"    # absent
OPT = "opt"      # available but not armed (opt-in)


def _badge(state: str) -> str:
    return {
        OK:   _green("[ ACTIVE  ]"),
        MISS: _red("[ MISSING ]"),
        OPT:  _yellow("[ OPT-IN  ]"),
    }.get(state, "[ ??? ]")


def _read_abi_unmatched(path="/etc/tnd/abi_unmatched"):
    """The postinst's marker for "no bundled torch-ABI variant loads here".

    A dict of its KEY=value lines, or None when absent. Absent is the normal case
    and means a variant WAS activated -- the postinst removes the file on every
    successful activation, so a stale marker cannot outlive the condition.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            out = {}
            for line in fh:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    out[k] = v
            return out or None
    except OSError:
        return None


def _present_badge(present: bool) -> str:
    return _green("[ FOUND   ]") if present else _red("[  none   ]")


# ---------------------------------------------------------------------------
# Probes (all side-effect-free; never execute heavy modules)
# ---------------------------------------------------------------------------
def _module_present(name: str) -> bool:
    """True iff ``name`` is importable, WITHOUT importing it. For a submodule
    (dotted) this can import the parent package, so callers avoid dotted heavy
    names (e.g. tnd.*) and use file checks instead."""
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _tnd_pkg_dir() -> str | None:
    """Locate the installed ``tnd`` package directory WITHOUT executing its
    __init__ (which would import numpy + the engine)."""
    try:
        spec = importlib.util.find_spec("tnd")
    except Exception:
        return None
    if spec is None:
        return None
    locs = list(spec.submodule_search_locations or [])
    return locs[0] if locs else None


def _tnd_has(relpath_glob: str) -> bool:
    """Check a file exists inside the tnd package dir (glob for the .so)."""
    d = _tnd_pkg_dir()
    if not d:
        return False
    import glob
    return bool(glob.glob(os.path.join(d, relpath_glob)))


def _find_paged_cuda_lib() -> str | None:
    candidates = [
        os.environ.get("TND_PAGED_CUDA_LIB") or "",
        "/opt/tnd/trtllm/libtnd_paged_cuda.so",
        "/usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so",
        "/usr/lib/libtnd_paged_cuda.so",
    ]
    d = _tnd_pkg_dir()
    if d:
        candidates.append(os.path.join(d, "libtnd_paged_cuda.so"))
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _pth_installed() -> str | None:
    """Return the path of the tnd_autowire.pth activation file if present in any
    site dir, else None."""
    dirs = []
    try:
        dirs.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        dirs.append(site.getusersitepackages())
    except Exception:
        pass
    for d in dirs:
        if not d:
            continue
        p = os.path.join(d, "tnd_autowire.pth")
        if os.path.exists(p):
            return p
    return None


def _systemctl(*args: str) -> str | None:
    if not shutil.which("systemctl"):
        return None
    try:
        out = subprocess.run(["systemctl", *args], capture_output=True,
                             text=True, timeout=5)
        return (out.stdout or out.stderr).strip()
    except Exception:
        return None


def _read_status_log() -> tuple[str | None, list[str]]:
    """Return (logfile, last status block lines) from the unified-driver log."""
    for lf in ("/var/log/tnd-unified-driver.log",
               os.path.join(os.path.expanduser("~"), "tnd-unified-driver.log")):
        if os.path.exists(lf):
            try:
                text = open(lf, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            blocks = text.split("=== TensorNativeDriver unified-driver status")
            if len(blocks) > 1:
                last = "=== TensorNativeDriver unified-driver status" + blocks[-1]
                return lf, last.strip().splitlines()
            return lf, text.strip().splitlines()[-8:]
    return None, []


def _read_active_abi(path="/etc/tnd/active_abi") -> dict[str, str]:
    """The variant tnd-abi-activate selected, as a dict of its KEY=value lines."""
    try:
        with open(path, encoding="utf-8") as fh:
            return dict(
                line.strip().split("=", 1) for line in fh if "=" in line)
    except OSError:
        return {}


def _active_variant_still_loads() -> tuple[bool | None, str]:
    """Does the RECORDED variant still load under the interpreter it was chosen for?

    WHY THIS IS NOT PARANOIA. /etc/tnd/accel_verdict is a cache: it is a claim
    about the moment it was written. Selection happens when a variant is
    activated, but the serving venv keeps changing afterwards -- and pip will
    move torch out from under it without being asked.

    Measured on a fresh B300 (2026-08-19). A venv on torch 2.11+cu130 activated
    cu130-torch2.11 and reported ACCELERATED. Installing FlashInfer into that same
    venv silently DOWNGRADED torch to 2.9.1+cu128, which breaks the libtorch C++
    ABI by one character in one mangled name:

        torch 2.9.1 provides : _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_ib
        the shipped .so needs: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb

    The core then failed to load, tnd_serve fell back to an eager path -- 1219.8
    vs 9559.2 gen tok/s on that card, 7.8x -- and this screen still said
    ACCELERATED, because the verdict was cached from before the downgrade. One
    warning line in the engine's own output was the only symptom.

    Returns (loads, detail). loads is None when the check could not run at all,
    which is NOT a failure -- it is the honest answer on a host with no recorded
    interpreter.
    """
    info = _read_active_abi()
    so, py = info.get("TND_ACTIVE_SO"), info.get("TND_ACTIVE_PY")
    if not so or not py or not os.path.exists(py) or not os.path.exists(so):
        return None, ""
    try:
        res = subprocess.run(
            [py, "-c",
             "import sys,torch;torch.ops.load_library(sys.argv[1]);"
             "print('OK', torch.__version__)", so],
            capture_output=True, text=True, timeout=120)
    except Exception as exc:
        return None, f"probe could not run: {exc}"
    if res.returncode == 0:
        return True, (res.stdout or "").strip()
    tail = [ln for ln in (res.stderr or "").strip().splitlines() if ln.strip()]
    return False, tail[-1] if tail else "load failed with no message"


def _read_accel_verdict() -> dict[str, str | None]:
    """Read the cached acceleration verdict written by tnd-verify-arch.

    Returns {"verdict": "ACCELERATED"|"FALLBACK"|"UNVERIFIED"|None,
             "timestamp": "..."|None, "file": path|None}.
    """
    paths = ["/etc/tnd/accel_verdict", "/var/lib/tnd/accel_verdict"]
    for p in paths:
        if os.path.isfile(p):
            try:
                line = open(p, encoding="utf-8").readline().strip()
                parts = line.split(None, 1)
                return {"verdict": parts[0] if parts else None,
                        "timestamp": parts[1] if len(parts) > 1 else None,
                        "file": p}
            except Exception:
                continue
    return {"verdict": None, "timestamp": None, "file": None}


# ---------------------------------------------------------------------------
# Snapshot assembly
# ---------------------------------------------------------------------------
def _driver_info() -> dict:
    """NVIDIA driver version + CUDA-13 capability (driver major >= 580).

    The CUDA-13 boundary is the driver MAJOR (>= 580), matching
    tools/trtllm/setup_trtllm_accel.sh and scripts/deb/tnd-vllm-launch. The DEB
    core is a cu128 build and runs on driver 570.x; only TensorRT-LLM
    (tnd-trtllm-setup) and vLLM>=0.23 cu130 wheels need >= 580. Best-effort:
    every field is None when nvidia-smi is absent (CPU-only / no driver)."""
    out = {"driver_version": None, "driver_major": None, "cuda13_capable": None}
    smi = shutil.which("nvidia-smi")
    if not smi:
        return out
    try:
        res = subprocess.run(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    except Exception:
        return out
    if not lines:
        return out
    ver = lines[0]
    out["driver_version"] = ver
    major = ver.split(".", 1)[0]
    if major.isdigit():
        out["driver_major"] = int(major)
        out["cuda13_capable"] = int(major) >= 580
    return out


def collect() -> dict:
    disabled = os.environ.get("TND_DISABLE_AUTO_INTEGRATION") == "1"

    engines = {
        "transformers":  _module_present("transformers"),
        "vllm":          _module_present("vllm"),
        "tensorrt_llm":  _module_present("tensorrt_llm"),
    }

    tnd_core = {
        "tnd_package":       _tnd_pkg_dir() is not None,
        "paged_core_ext":    _tnd_has("_paged_core*.so"),
        "vllm_adapter":      _tnd_has("vllm_adapter.py"),
        "transformers_tnd":  _module_present("transformers_tnd"),
        "autowire_module":   _module_present("tnd_autowire"),
        # FlashInfer = optional fast paged-decode path (postinst pip-installs it
        # into system python3). Surface it so a silent install failure -> slow
        # decode fallback is visible, not a mystery. (Client finding 6.)
        "flashinfer":        _module_present("flashinfer"),
    }

    cuda_lib = _find_paged_cuda_lib()
    pth = _pth_installed()

    # Wiring status
    def wiring():
        # transformers: ON unless globally or per-engine disabled, AND the
        # activation path exists (pth + module) or transformers_tnd present.
        tf_disabled = disabled or os.environ.get("TRANSFORMERS_TND_DISABLE") == "1"
        tf_ready = tnd_core["autowire_module"] and (pth is not None)
        if not tnd_core["transformers_tnd"]:
            tf = MISS  # integration package not installed -> nothing to wire
        elif tf_disabled or not tf_ready:
            tf = OPT
        else:
            tf = OK

        # vLLM scheduler: default-ON, opt-out via TND_VLLM_SCHEDULER=0
        if not tnd_core["vllm_adapter"]:
            vl = MISS
        elif disabled:
            vl = OPT
        elif os.environ.get("TND_VLLM_SCHEDULER", "").lower() in ("0", "false", "no", "off"):
            vl = OPT
        else:
            vl = OK

        # TRT-LLM fused sampler: opt-in, needs the ABI lib
        if cuda_lib is None:
            tr = MISS
        elif os.environ.get("TND_FUSED_SAMPLER") == "1" and not disabled:
            tr = OK
        else:
            tr = OPT
        return {"transformers": tf, "vllm_scheduler": vl, "trtllm_sampler": tr}

    logfile, log_tail = _read_status_log()

    return {
        "auto_integration_disabled": disabled,
        "engines": engines,
        "tnd_core": tnd_core,
        "paged_cuda_lib": cuda_lib,
        "pth_file": pth,
        "wiring": wiring(),
        "systemd_tnd_server": {
            "active": _systemctl("is-active", "tnd-server"),
            "enabled": _systemctl("is-enabled", "tnd-server"),
        },
        "status_log": {"file": logfile, "tail": log_tail},
        "driver": _driver_info(),
        "python": sys.executable,
        # Cached acceleration verdict (written by tnd-verify-arch on last run;
        # postinst runs it before calling tnd-status, so this is always fresh
        # on install). Absent file = never run.
        "accel_verdict": _read_accel_verdict(),
        "active_abi": _read_active_abi(),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render(snap: dict) -> None:
    line = "=" * 66
    print(_cyan(line))
    print(_cyan(_bold("  TensorNativeDriver -- unified auto-integration status")))
    print(_cyan(line))
    print(f"  python : {snap['python']}")
    if snap["auto_integration_disabled"]:
        print(_yellow("  NOTE   : TND_DISABLE_AUTO_INTEGRATION=1 -- all auto-wiring OFF"))
    print()

    print(_bold("  DETECTED SERVING ENGINES"))
    labels = {"transformers": "Hugging Face Transformers",
              "vllm": "vLLM",
              "tensorrt_llm": "TensorRT-LLM"}
    for k, lbl in labels.items():
        print(f"    {_present_badge(snap['engines'][k])}  {lbl}")
    print()

    print(_bold("  GPU ACCELERATION VERDICT"))
    av = snap.get("accel_verdict", {})
    verdict = av.get("verdict")
    ts = av.get("timestamp")
    # AN UNMATCHED ABI OUTRANKS EVERY OTHER VERDICT, because it explains them.
    #
    # When the postinst could activate no torch-ABI variant, the C++ core cannot
    # load at all -- so the arch probe is inconclusive for a reason that has
    # nothing to do with the GPU, and reporting UNVERIFIED sends the reader to
    # `tnd-verify-arch`, which will also be inconclusive. Measured on a fresh
    # B300: a working card, correct output, 34x less throughput, and this screen
    # said UNVERIFIED. The marker is written by debian/postinst and cleared on any
    # successful activation.
    _unmatched = _read_abi_unmatched()
    if _unmatched:
        # TWO CONDITIONS, TWO REMEDIES, and they used to print the same screen.
        #
        # "No torch on this host yet" is NOT an incompatibility -- nothing is
        # broken, there is just nothing to match against. Reporting it as
        # "the C++ core cannot load on this host" is false, and on a fresh B300
        # (2026-08-19, stock Ubuntu 24.04 CUDA-13 image, which ships no torch)
        # that is exactly what this screen said.
        #
        # The FIX line was also wrong in a worse way: it said to install a
        # matching torch "in the environment that runs the engine, then re-run
        # tnd-status". Doing that -- a venv with torch 2.11+cu130, an exact match
        # for the bundled cu130-torch2.11 -- changed nothing, because selection
        # only ever ran inside debian/postinst at install time. Re-running
        # tnd-status cannot activate anything; tnd-abi-activate can, and now does.
        if _unmatched.get("TND_NO_HOST_TORCH") == "1":
            print(f"    {_yellow('NOT YET SELECTED')} — this host has no PyTorch, so no variant is chosen")
            print(f"      bundled    : {_unmatched.get('TND_BUNDLED_ABIS', 'unknown')}")
            print(f"      Nothing is broken and nothing is incompatible. One step left:")
            print(f"      install torch (matching a MAJOR.MINOR above) in the environment")
            print(f"      that will serve, then run:")
            print()
            print(f"          sudo tnd-abi-activate        # or: sudo tnd-setup --native")
            print()
            return
        if _unmatched.get("TND_GPU_UNCOVERED") == "1":
            # THE THIRD CONDITION. The torch matches a bundled variant, and no matching
            # variant has a kernel image for this GPU. "Pin a matching MAJOR.MINOR" is
            # what this operator already did; the remedy is a torch built for a CUDA that
            # covers the card.
            print(f"    {_red('UNAVAILABLE')} — the torch matches a bundled variant, but none has a kernel image for this GPU")
            print(f"      host torch : {_unmatched.get('TND_HOST_TORCH', 'unknown')}")
            print(f"      GPU        : compute capability {_unmatched.get('TND_GPU_CAPS', 'unknown')}")
            print(f"      variants   : {_unmatched.get('TND_VARIANT_ARCHS', 'unknown')}")
            print(f"      Every TND kernel would return cudaErrorNoKernelImageForDevice.")
            print(f"      FIX: install the torch build whose variant covers this GPU (a +cu130")
            print(f"      torch selects the cu130 variant, which carries sm_103), in the")
            print(f"      environment that runs the engine, then run:")
            print()
            print(f"          sudo tnd-abi-activate")
            print()
            return
        print(f"    {_red('UNAVAILABLE')} — no bundled torch-ABI variant loads on this host")
        print(f"      host torch : {_unmatched.get('TND_HOST_TORCH', 'unknown')}")
        print(f"      bundled    : {_unmatched.get('TND_BUNDLED_ABIS', 'unknown')}")
        print(f"      Output stays CORRECT, but the loss differs by engine:")
        print(f"        tnd_serve    — TND's OWN engine loses its core and runs an")
        print(f"                       eager PyTorch path (measured 66 vs 2292 tok/s)")
        print(f"        vllm_accel / — lose the wedge only; the stock engine")
        print(f"        sglang_accel   underneath serves normally")
        print(f"      FIX: install a torch whose MAJOR.MINOR matches a bundled variant")
        print(f"      in the environment that runs the engine, then run:")
        print()
        print(f"          sudo tnd-abi-activate")
        print()
        return
    # A LIVE CHECK OUTRANKS A CACHED ONE. If the recorded variant no longer loads,
    # every cached verdict above it is describing a host that no longer exists.
    _loads, _detail = _active_variant_still_loads()
    if _loads is False:
        _abi = _read_active_abi()
        print(f"    {_red('STALE')} — the activated variant NO LONGER LOADS in the environment")
        print(f"            it was selected for. The C++ core is not running.")
        print(f"      variant    : {_abi.get('TND_ACTIVE_ABI', 'unknown')}")
        print(f"      python     : {_abi.get('TND_ACTIVE_PY', 'unknown')}")
        print(f"      error      : {_detail[:150]}")
        print(f"      Almost always pip moved torch in that environment after")
        print(f"      activation (installing FlashInfer does it). Measured cost on a")
        print(f"      B300: 1219.8 vs 9559.2 gen tok/s, with no error raised.")
        print(f"      FIX: reinstall the torch that environment is meant to have,")
        print(f"      then run:")
        print()
        print(f"          sudo tnd-abi-activate")
        print()
        return
    if verdict == "ACCELERATED":
        print(f"    {_green('ACCELERATED')}  — INT8 W8A8 kernels are LIVE on this GPU")
    elif verdict == "FALLBACK":
        print(f"    {_red('FALLBACK')}    — GPU cannot run accelerated kernels; serving at stock speed")
        print(f"      Run 'tnd-verify-arch' for details, or 'tnd-status --verify-accel' to re-probe.")
    elif verdict == "UNVERIFIED":
        print(f"    {_yellow('UNVERIFIED')}  — no GPU, no torch, or probe inconclusive")
    else:
        print(f"    {_yellow('UNKNOWN')}    — acceleration not yet verified on this host")
        print(f"      Run 'tnd-verify-arch' to probe, then re-run tnd-status.")
    if ts:
        print(f"      last checked: {ts}")
    print()

    # Driver compatibility for CUDA-13 engines. The DEB core is cu128 and runs
    # on driver 570.x; TensorRT-LLM (tnd-trtllm-setup) and vLLM>=0.23 cu130
    # wheels need driver >= 580. Surfacing this at install (the one DEB is a
    # blackbox to the client) turns a later cryptic cuda_init crash into a
    # known, actionable state up front.
    drv = snap.get("driver", {})
    dver = drv.get("driver_version")
    if dver:
        print(_bold("  NVIDIA DRIVER"))
        if drv.get("cuda13_capable"):
            print(f"    {_green('OK')}          {dver} — CUDA-13 capable (TRT-LLM / vLLM cu130 run)")
        else:
            print(f"    {_yellow('CUDA 12.x')}   {dver} (< 580)")
            print("      TND core runs here (cu128 .so). TensorRT-LLM and vLLM>=0.23 cu130")
            print("      wheels need driver >= 580 — upgrade the driver, or serve via the")
            print("      TND core path (tnd-server / transformers autowire) on this box.")
        print()

    print(_bold("  TND DRIVER COMPONENTS"))
    core = snap["tnd_core"]
    rows = [
        ("tnd Python package",            core["tnd_package"]),
        ("_paged_core C++ core (.so)",    core["paged_core_ext"]),
        ("tnd.vllm_adapter (scheduler)",  core["vllm_adapter"]),
        ("transformers_tnd integration",  core["transformers_tnd"]),
        ("tnd_autowire bootstrap",        core["autowire_module"]),
    ]
    for lbl, present in rows:
        print(f"    {_present_badge(present)}  {lbl}")
    print(f"    {_present_badge(snap['paged_cuda_lib'] is not None)}  "
          f"libtnd_paged_cuda.so  {('-> ' + snap['paged_cuda_lib']) if snap['paged_cuda_lib'] else ''}")
    print(f"    {_present_badge(snap['pth_file'] is not None)}  "
          f"tnd_autowire.pth (startup activation)  "
          f"{('-> ' + snap['pth_file']) if snap['pth_file'] else ''}")
    fi_present = core.get("flashinfer", False)
    print(f"    {_present_badge(fi_present)}  "
          f"FlashInfer fast-decode path  "
          f"{'' if fi_present else '(absent -> built-in paged_attention_v1 fallback, slower)'}")
    print()

    print(_bold("  AUTO-INTEGRATION WIRING"))
    w = snap["wiring"]
    print(f"    {_badge(w['transformers'])}  transformers  "
          "(AutoModelForCausalLM -> tnd.LLM; default ON)")
    print(f"    {_badge(w['vllm_scheduler'])}  vLLM scheduler  "
          "(TndScheduler; default ON, opt-out TND_VLLM_SCHEDULER=0)")
    print(f"    {_badge(w['trtllm_sampler'])}  TensorRT-LLM sampler  "
          "(fused-greedy wedge; opt-in TND_FUSED_SAMPLER=1)")
    print()

    sd = snap["systemd_tnd_server"]
    if sd["active"] is not None or sd["enabled"] is not None:
        print(_bold("  NATIVE TND C++ HTTP SERVER (systemd: tnd-server)"))
        print(f"    active={sd['active']}  enabled={sd['enabled']}")
        print()

    sl = snap["status_log"]
    if sl["file"]:
        print(_bold(f"  UNIFIED-DRIVER STATUS LOG  ({sl['file']})"))
        for l in sl["tail"]:
            painted = l
            if "[OK]" in l:
                painted = _green(l)
            elif "[WARN]" in l or "WARN" in l:
                painted = _yellow(l)
            print("    " + painted)
        print()

    # Actionable guidance
    print(_bold("  HOW TO ENABLE / SERVE"))
    if snap["engines"]["tensorrt_llm"]:
        print("    TensorRT-LLM (accelerated):")
        print("      " + _cyan("TND_FUSED_SAMPLER=1 TND_PAGED_CUDA_LIB=%s trtllm-serve <MODEL>"
                               % (snap["paged_cuda_lib"] or "/opt/tnd/trtllm/libtnd_paged_cuda.so")))
        print("      " + _cyan("# or the shipped wrapper:  tnd-trtllm-launch --accel -- serve <MODEL>"))
    if snap["engines"]["vllm"]:
        print("    vLLM (TND scheduler, default ON):")
        print("      " + _cyan("vllm serve <MODEL> --no-async-scheduling"))
        print("      " + _cyan("# to disable:  TND_VLLM_SCHEDULER=0 vllm serve <MODEL>"))
        print("      " + _cyan("# BERT/embedding fusion auto-loads via the vllm-tnd plugin entrypoint"))
    if snap["engines"]["transformers"]:
        if w["transformers"] == OK:
            print("    Transformers: accelerated automatically -- just run your HF code.")
        else:
            # Do NOT print success-style guidance when the wiring is not active:
            # that misled clients into believing a half-installed build worked.
            print("    Transformers: " + _yellow("acceleration NOT active -- install incomplete."))
            missing = []
            if not core["transformers_tnd"]:
                missing.append("transformers_tnd integration package (not installed)")
            if not core["autowire_module"]:
                missing.append("tnd_autowire bootstrap")
            if snap["pth_file"] is None:
                missing.append("tnd_autowire.pth startup activator")
            if snap["auto_integration_disabled"] or os.environ.get("TRANSFORMERS_TND_DISABLE") == "1":
                missing.append("disabled via env (TND_DISABLE_AUTO_INTEGRATION / TRANSFORMERS_TND_DISABLE)")
            for m in (missing or ["unknown component"]):
                print("      " + _yellow("- missing: " + m))
            print("      Until resolved, your Hugging Face code runs STOCK (no TND acceleration).")
    if not any(snap["engines"].values()):
        print("    No transformers/vLLM/TensorRT-LLM found. The native TND engine serves via:")
        print("      " + _cyan("python -m tnd.serve --model <MODEL> --host 0.0.0.0 --port 8000"))
        # transformers is FALSE in this branch (it's one of the values `any()`
        # checked above), but tnd.serve's own model_loader.py hard-depends on
        # it (AutoConfig/PretrainedConfig) to load ANY model -- it is not an
        # optional acceleration target here, it is required infrastructure.
        # Surface that explicitly instead of letting a client discover it via
        # a ModuleNotFoundError crash loop the first time they start the
        # service (T-091).
        print("      " + _yellow(
            "WARN: transformers is not importable here -- tnd.serve will fail "
            "to start (model_loader.py requires it to read the model config). "
            "Install it first: python3 -m pip install transformers"))
    print(_cyan(line))


def main() -> int:
    global _USE_COLOR
    ap = argparse.ArgumentParser(description="TensorNativeDriver auto-integration status")
    ap.add_argument("--json", action="store_true", help="emit a machine-readable snapshot")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI color")
    ap.add_argument("--verify-accel", action="store_true",
                    help="re-run the GPU acceleration probe (tnd-verify-arch) and display the fresh verdict")
    args = ap.parse_args()

    _USE_COLOR = (not args.no_color) and sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    if args.verify_accel:
        rc = subprocess.run(["tnd-verify-arch"], capture_output=False).returncode
        # tnd-verify-arch writes the verdict to /etc/tnd/accel_verdict on exit;
        # re-collect to pick up the fresh file.

    snap = collect()
    if args.json:
        print(json.dumps(snap, indent=2))
    else:
        render(snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

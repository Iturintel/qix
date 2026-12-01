#!/usr/bin/env bash
# =============================================================================
# configure_unified_driver.sh — one driver, many engines.
#
# TND ships as ONE C++/CUDA core that backs several serving engines (see
# MEMORY.md INV-002 / D-029). This script is the single seam the installer
# consults to answer: "which engine should this box be built + wired for?" and
# then hands back the exact build profile so the SAME source tree recompiles
# into whatever the detected/served engine needs — no per-engine forks.
#
# Supported engines (extend by adding a case branch + a detection line; the
# design is table-driven so future engines drop in without touching callers):
#
#   • tnd         — the native TND paged engine, served over the C++ HTTP
#                   server (`python -m tnd.serve`). Full CUDA build. Default.
#   • vllm_accel  — TND's C++ GIL-free SchedulerCore injected UNDER vLLM v1 via
#                   the supported `--scheduler-cls` seam. Needs ONLY the
#                   torch-free host core (`_paged_core`, built without CUDA) —
#                   so it never triggers the libtorch cxx11-ABI rebuild.
#   • trt_accel   — TND kernels/allocator injected UNDER TensorRT-LLM
#                   (`_torch`/PyExecutor). Needs the CUDA lib
#                   (`libtnd_paged_cuda.so`) built with a torch-matched ABI.
#
# USAGE (as a sourced library, from scripts/tnd-install.sh):
#     source "${SCRIPT_DIR}/configure_unified_driver.sh"
#     tnd_configure_engine          # -> sets TARGET_ENGINE + the profile vars
#     cmake "${cmake_args[@]}" "${TND_ENGINE_CMAKE_ARGS[@]}" ..
#     make -j"$JOBS" ${TND_ENGINE_MAKE_TARGET}
#     tnd_engine_postbuild "$build_dir"
#
# USAGE (standalone, for debugging / verification):
#     ./scripts/configure_unified_driver.sh            # print detection + profile
#     TND_TARGET_ENGINE=vllm_accel ./scripts/configure_unified_driver.sh
#
# Detection precedence: an explicit TND_TARGET_ENGINE always wins; otherwise a
# RUNNING engine (a live host process OR a docker container serving vLLM /
# TensorRT-LLM) is preferred over a merely-importable one; otherwise the static
# python import probe applies (TensorRT-LLM > vLLM > native, mirroring D-018 /
# tnd-install.sh install_from_bundle). When both a TRT-LLM and a vLLM signal are
# present at the same tier the choice is logged loudly with the exact override,
# so a box is never silently built for the wrong backend. Detection works even
# when the engine runs inside Docker (matched via `docker ps`).
#
# Inputs (environment, all optional):
#   TND_TARGET_ENGINE   tnd|trt_accel|vllm_accel — force the engine.
#   PYTHON              interpreter to probe (default: active python/python3).
#   REPO_ROOT           repo checkout root (set by the installer; auto-derived
#                       here when run standalone).
#   HAS_CUDA            true|false — the installer's CUDA detection result.
#   TND_TRTLLM_SETUP    1 -> also stand up the isolated TRT-LLM serving venv in
#                       the trt_accel post-build step (multi-GB; needs driver>=580).
#
# Outputs (shell variables, set by tnd_configure_engine):
#   TARGET_ENGINE                 resolved engine name.
#   TND_ENGINE_CMAKE_ARGS[@]      extra -D... cmake flags for this engine.
#   TND_ENGINE_MAKE_TARGET        make target ("" = all; "_paged_core" = core only).
#   TND_ENGINE_CUDA               ON|OFF|KEEP — reconcile with the installer HAS_CUDA.
#   TND_ENGINE_SKIP_MAKE_INSTALL  true|false — skip `make install` (wheel path).
#   TND_ENGINE_SERVE_HINT         copy-paste command to serve this engine.
#   TND_DETECT_SOURCE             forced|running-process|running-docker|import|default.
#   TND_RUNNING_ENGINE            engine inferred from a live process/container ("" if none).
#   TND_DOCKER_CONTAINER          name of a running vLLM/TRT-LLM container, if any.
#   TND_ENGINE_READY              true|false — set by tnd_engine_postbuild.
#   TND_ENGINE_ARTIFACT           path to the key built artifact (.so / wheel).
#
# Also: tnd_write_status_log appends a status block to /var/log/tnd-unified-driver.log
#       (fallback ~/tnd-unified-driver.log) confirming the driver is set + ready.
# =============================================================================

# The set of engines this driver knows how to build. Adding one is: append it
# here, add a detection clause in tnd_detect_engine, and a case arm in
# tnd_configure_engine + tnd_engine_postbuild.
TND_KNOWN_ENGINES="tnd trt_accel vllm_accel"

# ---------------------------------------------------------------------------
# Logging — reuse the installer's helpers when sourced; define fallbacks so the
# script is fully functional when run standalone.
# ---------------------------------------------------------------------------
if ! declare -F info >/dev/null 2>&1; then
    _UD_C='\033[0;36m'; _UD_G='\033[0;32m'; _UD_Y='\033[1;33m'; _UD_R='\033[0;31m'; _UD_N='\033[0m'
    info()  { echo -e "${_UD_C}[INFO]${_UD_N}  $*"; }
    ok()    { echo -e "${_UD_G}[OK]${_UD_N}    $*"; }
    warn()  { echo -e "${_UD_Y}[WARN]${_UD_N}  $*"; }
    err()   { echo -e "${_UD_R}[ERROR]${_UD_N} $*" >&2; }
    die()   { err "$@"; exit 1; }
fi

# ---------------------------------------------------------------------------
# Resolve the interpreter to probe/serve. Prefer an explicit PYTHON, then an
# active venv's python, then python3. This is the SAME interpreter the installer
# has already `source`d its venv into, so import probes reflect the served env.
# ---------------------------------------------------------------------------
tnd_ud_python() {
    if [ -n "${PYTHON:-}" ]; then echo "$PYTHON"; return; fi
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
        echo "${VIRTUAL_ENV}/bin/python"; return
    fi
    if command -v python >/dev/null 2>&1; then echo "python"; return; fi
    echo "python3"
}

# Return 0 iff `import <module>` succeeds in the resolved interpreter.
tnd_ud_has_module() {
    local mod="$1" py
    py="$(tnd_ud_python)"
    "$py" -c "import ${mod}" >/dev/null 2>&1
}

# Echo the interpreter's PyTorch cxx11 ABI marker ("0" or "1"); empty if torch
# is absent. This is the value CMakeLists uses to align libtnd_paged_cuda.so
# with the host torch (avoids the std::string layout mismatch documented there).
tnd_ud_torch_abi() {
    local py; py="$(tnd_ud_python)"
    "$py" -c "import torch,sys; sys.stdout.write('1' if torch._C._GLIBCXX_USE_CXX11_ABI else '0')" 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# tnd_detect_running_engine — inspect the BOX for a LIVE engine: a host process
# or a docker container currently serving vLLM or TensorRT-LLM. Sets globals
# (never echoes a result — command substitution runs in a subshell and would
# lose the globals). Safe under `set -euo pipefail` and when docker/pgrep are
# absent or the docker daemon is unreachable.
#   Sets: TND_RUNNING_ENGINE (trt_accel|vllm_accel|""), TND_DETECT_SOURCE,
#         TND_DOCKER_CONTAINER (a matching container's name, "" if none).
# ---------------------------------------------------------------------------
tnd_detect_running_engine() {
    TND_RUNNING_ENGINE=""
    local found_trtllm="" found_vllm="" dcontainer=""

    # Host processes (pgrep -f matches the full command line).
    if command -v pgrep >/dev/null 2>&1; then
        if pgrep -af 'trtllm-serve|tensorrt_llm' >/dev/null 2>&1; then found_trtllm="process"; fi
        if pgrep -af 'vllm serve|vllm[ ./]entrypoints|-m vllm' >/dev/null 2>&1; then found_vllm="process"; fi
    fi

    # Docker containers (only when the daemon is reachable — `docker ps` doubles
    # as the reachability gate). Match image/name/command substrings.
    if command -v docker >/dev/null 2>&1 && docker ps >/dev/null 2>&1; then
        local cid image names cmd hay
        while IFS=$'\t' read -r cid image names cmd; do
            [ -z "${cid:-}" ] && continue
            hay="${image} ${names} ${cmd}"
            case "$hay" in
                *trtllm*|*tensorrt_llm*|*tensorrt-llm*)
                    [ -z "$found_trtllm" ] && found_trtllm="docker"
                    [ -z "$dcontainer" ] && dcontainer="$names" ;;
            esac
            case "$hay" in
                *vllm*)
                    [ -z "$found_vllm" ] && found_vllm="docker"
                    [ -z "$dcontainer" ] && dcontainer="$names" ;;
            esac
        done < <(docker ps --format '{{.ID}}'$'\t''{{.Image}}'$'\t''{{.Names}}'$'\t''{{.Command}}' 2>/dev/null)
    fi

    TND_DOCKER_CONTAINER="$dcontainer"
    if [ -n "$found_trtllm" ] && [ -n "$found_vllm" ]; then
        warn "Both a RUNNING TensorRT-LLM and a RUNNING vLLM detected; selecting trt_accel (D-018 precedence)."
        warn "  Override with: TND_TARGET_ENGINE=vllm_accel (or =tnd) and re-run."
        TND_RUNNING_ENGINE="trt_accel"; TND_DETECT_SOURCE="running-${found_trtllm}"
    elif [ -n "$found_trtllm" ]; then
        TND_RUNNING_ENGINE="trt_accel"; TND_DETECT_SOURCE="running-${found_trtllm}"
    elif [ -n "$found_vllm" ]; then
        TND_RUNNING_ENGINE="vllm_accel"; TND_DETECT_SOURCE="running-${found_vllm}"
    fi
}

# ---------------------------------------------------------------------------
# tnd_detect_engine — resolve TARGET_ENGINE. Precedence: TND_TARGET_ENGINE
# override > a RUNNING engine (host process / docker container) > static python
# import probe > native default. The running-engine scan always runs first so
# the docker container name is available to the post-build guidance even when
# the engine is forced or import-detected.
# ---------------------------------------------------------------------------
tnd_detect_engine() {
    local py; py="$(tnd_ud_python)"
    TND_DETECT_SOURCE="default"
    TND_DOCKER_CONTAINER=""
    TND_RUNNING_ENGINE=""

    tnd_detect_running_engine   # populates TND_RUNNING_ENGINE + TND_DOCKER_CONTAINER

    # 1. Explicit override always wins (running/docker context is still recorded).
    if [ -n "${TND_TARGET_ENGINE:-}" ]; then
        case " ${TND_KNOWN_ENGINES} " in
            *" ${TND_TARGET_ENGINE} "*)
                TARGET_ENGINE="${TND_TARGET_ENGINE}"
                TND_DETECT_SOURCE="forced"
                info "Engine forced via TND_TARGET_ENGINE=${TARGET_ENGINE}"
                return ;;
            *)
                die "TND_TARGET_ENGINE='${TND_TARGET_ENGINE}' is not one of: ${TND_KNOWN_ENGINES}" ;;
        esac
    fi

    # 2. A LIVE engine on the box wins over a merely-importable one.
    if [ -n "$TND_RUNNING_ENGINE" ]; then
        TARGET_ENGINE="$TND_RUNNING_ENGINE"
        info "Detected RUNNING engine -> ${TARGET_ENGINE} (via ${TND_DETECT_SOURCE}${TND_DOCKER_CONTAINER:+, container=${TND_DOCKER_CONTAINER}})"
        return
    fi

    # 3. Static python import probe (D-018 precedence).
    local has_trtllm=false has_vllm=false
    tnd_ud_has_module tensorrt_llm && has_trtllm=true
    tnd_ud_has_module vllm         && has_vllm=true

    info "Engine probe (python: ${py}): tensorrt_llm=${has_trtllm} vllm=${has_vllm}"

    if [ "$has_trtllm" = true ] && [ "$has_vllm" = true ]; then
        warn "BOTH TensorRT-LLM and vLLM are importable. Selecting trt_accel (D-018 precedence)."
        warn "  Override with: TND_TARGET_ENGINE=vllm_accel  (or =tnd) and re-run."
        TARGET_ENGINE="trt_accel"; TND_DETECT_SOURCE="import"
    elif [ "$has_trtllm" = true ]; then
        TARGET_ENGINE="trt_accel"; TND_DETECT_SOURCE="import"
    elif [ "$has_vllm" = true ]; then
        TARGET_ENGINE="vllm_accel"; TND_DETECT_SOURCE="import"
    else
        TARGET_ENGINE="tnd"; TND_DETECT_SOURCE="default"
    fi
}

# ---------------------------------------------------------------------------
# tnd_configure_engine — detect, then populate the build profile for the
# resolved engine.
# ---------------------------------------------------------------------------
tnd_configure_engine() {
    tnd_detect_engine
    local py; py="$(tnd_ud_python)"

    # Reset outputs (arrays + scalars) so a re-invocation is clean.
    TND_ENGINE_CMAKE_ARGS=()
    TND_ENGINE_MAKE_TARGET=""
    TND_ENGINE_CUDA="KEEP"
    TND_ENGINE_SKIP_MAKE_INSTALL=false
    TND_ENGINE_SERVE_HINT=""
    TND_ENGINE_READY=true
    TND_ENGINE_ARTIFACT=""

    case "$TARGET_ENGINE" in
        tnd)
            # Native paged engine: full CUDA build (when the box has CUDA),
            # installed system-wide, served by the C++ HTTP server.
            if [ "${HAS_CUDA:-false}" = true ]; then
                TND_ENGINE_CMAKE_ARGS+=(-DTND_FORCE_CUDA=ON)
            fi
            TND_ENGINE_CUDA="KEEP"
            TND_ENGINE_SERVE_HINT="python -m tnd.serve --engine tnd --model <MODEL> --host 0.0.0.0 --port 8000"
            ;;

        vllm_accel)
            # vLLM scheduler wedge: build ONLY the torch-free host core. The
            # `_paged_core` TARGET is CUDA-free by construction, so we do not
            # rely on -DTND_HAS_CUDA=OFF sticking (it is derived from nvcc
            # detection in CMakeLists and would be re-forced ON when nvcc is
            # present) — the target selection is what guarantees a torch-free,
            # ABI-pin-free .so. TND_REQUIRE_TORCH=OFF keeps the (unused) CUDA
            # ABI probe from hard-failing if nvcc IS present but torch is not.
            # NOTE: The plugin package `vllm-tnd-decoder` is a runtime dependency
            # for the vllm_accel profile.
            local py_path pybind11_dir
            py_path="$(command -v "$py")" || die "vllm_accel: selected interpreter not found: $py"
            pybind11_dir="$("$py_path" -m pybind11 --cmakedir 2>/dev/null)" || \
                die "vllm_accel: pybind11 is unavailable for $py_path"
            [ -n "$pybind11_dir" ] || die "vllm_accel: pybind11 reported no CMake directory for $py_path"
            TND_ENGINE_CMAKE_ARGS+=(
                -DTND_HAS_CUDA=OFF
                -DTND_BUILD_TESTS=OFF
                -DTND_REQUIRE_TORCH=OFF
                -DPython_EXECUTABLE="$py_path"
                -DPython3_EXECUTABLE="$py_path"
                -Dpybind11_DIR="$pybind11_dir"
            )
            TND_ENGINE_MAKE_TARGET="_paged_core"
            TND_ENGINE_CUDA="OFF"
            TND_ENGINE_SKIP_MAKE_INSTALL=true   # delivered as a pip wheel instead
            TND_ENGINE_SERVE_HINT="TND_VLLM_DECODER=1 TND_VLLM_INT8=1 VLLM_PLUGINS=vllm_tnd_decoder vllm serve <MODEL> --scheduler-cls 'tnd_vllm.scheduler.TndScheduler' --no-async-scheduling"
            ;;

        trt_accel)
            # TensorRT-LLM acceleration layer: the CUDA lib MUST be built and
            # its libtorch cxx11-ABI MUST match the torch tensorrt_llm runs.
            local abi; abi="$(tnd_ud_torch_abi)"
            TND_ENGINE_CMAKE_ARGS+=(-DTND_FORCE_CUDA=ON)
            if [ -n "$abi" ]; then
                TND_ENGINE_CMAKE_ARGS+=(-DTND_FORCE_CXX11_ABI="${abi}")
                info "trt_accel: pinning libtnd_paged_cuda.so to torch cxx11 ABI=${abi}"
            else
                warn "trt_accel: no torch in ${py:-python} to read the cxx11 ABI from — CMake will auto-detect at configure time."
            fi
            TND_ENGINE_CUDA="ON"
            TND_ENGINE_SERVE_HINT="tnd-trtllm-launch --accel -- serve <MODEL> --host 0.0.0.0 --port 8000"
            ;;

        *)
            die "internal: unhandled engine '${TARGET_ENGINE}'"
            ;;
    esac

    ok "Configured unified driver for engine: ${TARGET_ENGINE}"
    info "  cmake extra : ${TND_ENGINE_CMAKE_ARGS[*]:-(none)}"
    info "  make target : ${TND_ENGINE_MAKE_TARGET:-all}"
    info "  cuda        : ${TND_ENGINE_CUDA}"
}

# ---------------------------------------------------------------------------
# tnd_engine_postbuild <build_dir> — per-engine wiring after the build lands.
# Turns the freshly compiled driver into something serveable for the engine.
# ---------------------------------------------------------------------------
tnd_engine_postbuild() {
    local build_dir="$1"
    local py; py="$(tnd_ud_python)"
    local repo="${REPO_ROOT:-}"

    case "${TARGET_ENGINE:-tnd}" in
        tnd)
            # Native install already placed the libs + python package; nothing
            # engine-specific to wire. Just surface the serve command.
            TND_ENGINE_ARTIFACT="$(ls "${build_dir}"/tnd/libtnd_paged_core.so "${build_dir}"/libtnd_paged_core.so 2>/dev/null | head -n1 || true)"
            TND_ENGINE_READY=true
            ;;

        vllm_accel)
            _ud_vllm_postbuild "$build_dir" "$py" "$repo"
            ;;

        trt_accel)
            _ud_trtaccel_postbuild "$build_dir" "$py" "$repo"
            ;;
    esac

    if [ -n "${TND_ENGINE_SERVE_HINT:-}" ]; then
        echo ""
        info "Serve this engine with:"
        info "  ${TND_ENGINE_SERVE_HINT}"
    fi

    # If a LIVE engine (host process / docker container) was detected, tell the
    # operator exactly how to switch it onto the freshly-built accel layer.
    _ud_runtime_hint
}

# vllm_accel: run the P0 ABI gate, then bundle + install the client wheel so
# the stable `tnd_vllm.scheduler.TndScheduler` compatibility path is importable
# with no PYTHONPATH and re-exports the authoritative `tnd.vllm_adapter` class.
_ud_vllm_postbuild() {
    local build_dir="$1" py="$2" repo="$3"

    local ext_suffix so
    ext_suffix="$("$py" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or "")')"
    [ -n "$ext_suffix" ] || die "vllm_accel: ${py} reported no EXT_SUFFIX"
    so="${build_dir}/_paged_core${ext_suffix}"
    if [ ! -f "$so" ]; then
        die "vllm_accel: canonical _paged_core${ext_suffix} not found in ${build_dir} after build."
    fi
    ok "vllm_accel core: ${so}"
    TND_ENGINE_READY=false
    TND_ENGINE_ARTIFACT=""

    # P0 ABI/import gate — the authoritative proof the core imports and links no
    # libtorch (so vLLM's ABI pin does not apply). Reuses the shipped smoke test.
    local abi_smoke="${repo}/integrations/vllm-tnd-scheduler/abi_smoke.py"
    local core_so
    core_so="${build_dir}/libtnd_paged_core.so"
    [ -f "$abi_smoke" ] || die "vllm_accel: ABI smoke gate missing: ${abi_smoke}"
    [ -f "$core_so" ] || die "vllm_accel: canonical core library missing: ${core_so}"
    info "vllm_accel P0 ABI gate: abi_smoke.py"
    PYTHONPATH="${build_dir}:${PYTHONPATH:-}" \
        "$py" "$abi_smoke" "$so" "$core_so" || \
        die "vllm_accel: P0 ABI gate failed; refusing to package or install the wheel"
    ok "P0 ABI gate PASS"

    # Bundle the prebuilt .so into the canonical tnd_vllm_scheduler wheel and install it
    # into the active (vLLM) environment — the validated client path.
    local wheel_script="${repo}/integrations/vllm-tnd-scheduler/packaging/build_tnd_wheel.sh"
    local dist="${repo}/dist"
    [ -f "$wheel_script" ] || die "vllm_accel: wheel producer missing: ${wheel_script}"
    info "Building the tnd_vllm_scheduler wheel (bundles the no-CUDA core) -> ${dist}"
    if ! "$py" -c 'import setuptools, wheel' >/dev/null 2>&1; then
        info "Installing wheel build prerequisites into ${py}"
        "$py" -m pip install --quiet setuptools wheel || \
            die "vllm_accel: could not install setuptools/wheel into ${py}"
    fi
    bash "$wheel_script" "$repo" "$build_dir" "$dist" "0.1.0" "$py" || \
        die "vllm_accel: current scheduler wheel build failed"

    local py_tag whl
    local -a matching_wheels
    py_tag="$("$py" -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
    shopt -s nullglob
    matching_wheels=("${dist}"/tnd_vllm_scheduler-*-"${py_tag}"-"${py_tag}"-*.whl)
    shopt -u nullglob
    [ "${#matching_wheels[@]}" -eq 1 ] || \
        die "vllm_accel: expected exactly one current ${py_tag} wheel in ${dist}; found ${#matching_wheels[@]}"
    whl="${matching_wheels[0]}"
    info "Installing ${whl} into ${py}"
    "$py" -m pip install --force-reinstall --no-deps "$whl" || \
        die "vllm_accel: failed to install the current wheel: ${whl}"

    # Tie readiness to the just-installed distribution, not to any old module
    # that happened to be importable before this build.
    PYTHONPATH= "$py" -I - "$whl" <<'PY' || \
        die "vllm_accel: installed-wheel provenance/import verification failed"
from email.parser import Parser
from importlib import metadata
import importlib
from pathlib import Path
import sys
import zipfile

wheel = Path(sys.argv[1]).resolve(strict=True)
with zipfile.ZipFile(wheel) as archive:
    metadata_name = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
    expected_version = Parser().parsestr(archive.read(metadata_name).decode())["Version"]

distribution = metadata.distribution("tnd_vllm_scheduler")
if distribution.version != expected_version:
    raise RuntimeError(
        f"installed version {distribution.version} != wheel version {expected_version}"
    )

import _paged_core
import tnd._paged_core as package_core
import tnd.vllm_adapter as authoritative_module
from tnd.vllm_adapter import TndScheduler as authoritative_scheduler
from tnd_vllm.scheduler import TndScheduler as compatibility_scheduler

if _paged_core is not package_core:
    raise RuntimeError("top-level core is not the package extension module")
if compatibility_scheduler is not authoritative_scheduler:
    raise RuntimeError("compatibility scheduler is not the authoritative class")
module = importlib.import_module("tnd_vllm.scheduler")
installed_module = Path(distribution.locate_file("tnd_vllm/scheduler.py")).resolve()
if Path(module.__file__).resolve() != installed_module:
    raise RuntimeError(f"import resolved outside installed distribution: {module.__file__}")
tnd_root = Path(distribution.locate_file("tnd")).resolve()
for label, imported_path in (
    ("package core", Path(package_core.__file__).resolve()),
    ("authoritative scheduler", Path(authoritative_module.__file__).resolve()),
):
    if not imported_path.is_relative_to(tnd_root):
        raise RuntimeError(f"{label} resolved outside current wheel: {imported_path}")
PY
    ok "current tnd_vllm_scheduler wheel installed and provenance-verified in ${py}"
    TND_ENGINE_ARTIFACT="$whl"
    TND_ENGINE_READY=true
}

# trt_accel: verify the CUDA lib built, then (optionally) stand up the isolated
# TensorRT-LLM serving venv + run its P0 abi_smoke gate.
_ud_trtaccel_postbuild() {
    local build_dir="$1" py="$2" repo="$3"

    local so
    so="$(ls "${build_dir}"/libtnd_paged_cuda.so 2>/dev/null | head -n1 || true)"
    if [ -z "$so" ]; then
        warn "trt_accel: libtnd_paged_cuda.so not found in ${build_dir} -- the accel wedge needs the CUDA lib; confirm the build had CUDA."
        TND_ENGINE_READY=false
    else
        ok "trt_accel accel lib: ${so}"
        TND_ENGINE_ARTIFACT="$so"
        TND_ENGINE_READY=true
    fi

    local setup="${repo}/tools/trtllm/setup_trtllm_accel.sh"
    if [ ! -f "$setup" ]; then
        warn "setup_trtllm_accel.sh not found at ${setup}; skipping serving-env handoff."
        return
    fi

    if [ "${TND_TRTLLM_SETUP:-0}" = "1" ] && [ -n "$so" ]; then
        info "TND_TRTLLM_SETUP=1 → standing up the isolated TensorRT-LLM serving venv (multi-GB; needs NVIDIA driver >= 580)"
        TND_PAGED_CUDA_LIB="$so" bash "$setup" --lib "$so"
    else
        info "To finish the trt_accel serving env (isolated cu13 venv + P0 abi_smoke), run:"
        info "  bash tools/trtllm/setup_trtllm_accel.sh --lib ${so:-${build_dir}/libtnd_paged_cuda.so}"
        info "  (or re-run this installer with TND_TRTLLM_SETUP=1 to do it now)"
    fi
}

# ---------------------------------------------------------------------------
# _ud_runtime_hint -- when a LIVE engine was detected (host process / docker
# container), print the exact copy-paste steps to switch it onto the accel
# layer. EMIT-ONLY: never mutates or restarts a running container/process (that
# is a runtime-orchestration concern, and changes to an immutable-image
# container are lost on recreation).
# ---------------------------------------------------------------------------
_ud_runtime_hint() {
    case "${TND_DETECT_SOURCE:-}" in
        running-process|running-docker) : ;;
        *) return ;;   # nothing live detected -> no runtime hint
    esac

    echo ""
    info "A LIVE ${TARGET_ENGINE} was detected on this box (${TND_DETECT_SOURCE}${TND_DOCKER_CONTAINER:+, container=${TND_DOCKER_CONTAINER}})."
    info "Switch it onto the TND accel layer as follows:"

    if [ "$TARGET_ENGINE" = "vllm_accel" ]; then
        if [ -n "${TND_DOCKER_CONTAINER:-}" ]; then
            info "  * Bake the wheel into the image (persistent) -- add to its Dockerfile:"
            info "      COPY ${TND_ENGINE_ARTIFACT:-dist/tnd_vllm_scheduler-*.whl}  /tmp/tnd.whl"
            info "      RUN  pip install /tmp/tnd.whl"
            info "  * Then restart the container, adding to its vllm command:"
            info "      --scheduler-cls 'tnd_vllm.scheduler.TndScheduler' --no-async-scheduling"
            info "  (This installer does NOT mutate the running container -- restart with the flags above.)"
        else
            info "  * Restart your vLLM server, adding:"
            info "      --scheduler-cls 'tnd_vllm.scheduler.TndScheduler' --no-async-scheduling"
        fi
    elif [ "$TARGET_ENGINE" = "trt_accel" ]; then
        if [ -n "${TND_DOCKER_CONTAINER:-}" ]; then
            info "  * Restart the container mounting the accel lib + arming the wedge:"
            info "      -v ${TND_ENGINE_ARTIFACT:-/opt/tnd/trtllm/libtnd_paged_cuda.so}:/opt/tnd/libtnd_paged_cuda.so"
            info "      -e TND_FUSED_SAMPLER=1 -e TND_PAGED_CUDA_LIB=/opt/tnd/libtnd_paged_cuda.so"
            info "      -e PYTHONPATH=/opt/tnd/trtllm   (ships sitecustomize.py that arms the wedge)"
        else
            info "  * Serve via the accel launcher:  tnd-trtllm-launch --accel -- serve <MODEL>"
            info "    (or set TND_FUSED_SAMPLER=1 + PYTHONPATH=<tools/trtllm> before trtllm-serve)"
        fi
    fi
}

# ---------------------------------------------------------------------------
# tnd_write_status_log -- append a status block to /var/log/tnd-unified-driver.log
# (fallback ~/tnd-unified-driver.log) so an operator can confirm, in ONE file,
# that the unified driver is set + ready for the detected engine. Idempotent and
# safe under `set -euo pipefail`; degrades to a home-dir file when /var/log is
# not writable and no sudo is available.
# ---------------------------------------------------------------------------
tnd_write_status_log() {
    # Self-detect the engine if a caller (e.g. bundle-mode install) never ran
    # tnd_configure_engine.
    if [ -z "${TARGET_ENGINE:-}" ] && declare -F tnd_detect_engine >/dev/null 2>&1; then
        tnd_detect_engine || true
    fi

    local logfile="/var/log/tnd-unified-driver.log"
    local engine="${TARGET_ENGINE:-unknown}"
    local ts; ts="$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date)"
    local host; host="$(hostname 2>/dev/null || echo unknown)"
    local ready="${TND_ENGINE_READY:-true}"
    local artifact="${TND_ENGINE_ARTIFACT:-n/a}"
    local source="${TND_DETECT_SOURCE:-unknown}"
    local container="${TND_DOCKER_CONTAINER:-}"
    local result_line
    if [ "$ready" = true ]; then
        result_line="[OK] TensorNativeDriver unified solution is set and ready for ${engine}."
    else
        result_line="[WARN] TensorNativeDriver for ${engine} installed but needs attention (see the install output above)."
    fi

    local block
    block="$(cat <<EOF
=== TensorNativeDriver unified-driver status @ ${ts} ===
host        : ${host}
engine      : ${engine}
detected via: ${source}${container:+, container=${container}}
artifact    : ${artifact}
serve       : ${TND_ENGINE_SERVE_HINT:-n/a}
result      : ${result_line}
EOF
)"

    # Direct write -> sudo tee -> home-dir fallback.
    if { echo "$block" >> "$logfile"; } 2>/dev/null; then
        :
    elif command -v sudo >/dev/null 2>&1 && echo "$block" | sudo tee -a "$logfile" >/dev/null 2>&1; then
        :
    else
        logfile="${REAL_HOME:-$HOME}/tnd-unified-driver.log"
        if ! { echo "$block" >> "$logfile"; } 2>/dev/null; then
            warn "Could not write the unified-driver status log (tried /var/log and ${logfile})."
            return
        fi
    fi
    ok "Unified-driver status logged -> ${logfile}"
    info "${result_line}"
}

# ---------------------------------------------------------------------------
# Standalone entrypoint: when executed directly (not sourced), just print the
# detection + resolved profile. Lets an operator verify what a box will build
# (and what engine is RUNNING) without running the full installer.
# ---------------------------------------------------------------------------
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
    set -euo pipefail
    # Derive REPO_ROOT if not provided (parent of this script's scripts/ dir).
    if [ -z "${REPO_ROOT:-}" ]; then
        _ud_self_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
        if [ -f "${_ud_self_dir}/../CMakeLists.txt" ]; then
            REPO_ROOT="$(cd "${_ud_self_dir}/.." && pwd)"
        fi
    fi
    tnd_configure_engine
    echo ""
    info "Resolved profile:"
    info "  TARGET_ENGINE            = ${TARGET_ENGINE}"
    info "  detected via             = ${TND_DETECT_SOURCE:-unknown}${TND_DOCKER_CONTAINER:+ (container=${TND_DOCKER_CONTAINER})}"
    info "  running engine           = ${TND_RUNNING_ENGINE:-none}"
    info "  TND_ENGINE_CMAKE_ARGS    = ${TND_ENGINE_CMAKE_ARGS[*]:-(none)}"
    info "  TND_ENGINE_MAKE_TARGET   = ${TND_ENGINE_MAKE_TARGET:-all}"
    info "  TND_ENGINE_CUDA          = ${TND_ENGINE_CUDA}"
    info "  TND_ENGINE_SKIP_MAKE_INSTALL = ${TND_ENGINE_SKIP_MAKE_INSTALL}"
    info "  TND_ENGINE_SERVE_HINT    = ${TND_ENGINE_SERVE_HINT}"
fi

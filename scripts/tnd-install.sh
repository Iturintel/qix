#!/usr/bin/env bash
# =============================================================================
# tnd-install.sh — TensorNativeDriver installer
#
# This script can be used in two modes:
#   1. From a pre-built install bundle (ZIP artifact from CI)
#   2. From a source checkout (builds everything from scratch)
#
# Usage:
#   ./tnd-install.sh [OPTIONS]
#
# Options:
#   --prefix DIR       Install prefix (default: /usr/local)
#   --cuda             Build with CUDA support (default: auto-detect)
#   --no-cuda          Build without CUDA support
#   --build-type TYPE  CMake build type: Release|Debug (default: Release)
#   --deb              Build and install DEB package instead of raw install
#   --skip-tests       Skip running tests after build
#   --skip-deps        Skip installing system dependencies
#   --venv DIR         Create/use Python venv at DIR (default: ~/.venvs/tnd)
#   --no-venv          Skip Python venv setup
#   --no-rc            Don't modify shell RC files (~/.bashrc, ~/.zshrc)
#   --jobs N           Parallel build jobs (default: nproc)
#   --help             Show this help
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
PREFIX="/usr/local"
BUILD_TYPE="Release"
CUDA_MODE="auto"
INSTALL_DEB=false
SKIP_TESTS=false
SKIP_DEPS=false
MODIFY_RC=true
USE_VENV=true
JOBS=""

# ---------------------------------------------------------------------------
# Detect real (non-root) user — when running via sudo, root is $USER but the
# actual human is in SUDO_USER.  We need their home directory for the venv.
# ---------------------------------------------------------------------------
REAL_USER="${SUDO_USER:-${LOGNAME:-$(whoami)}}"
if [ "$REAL_USER" = "root" ]; then
    # Last-resort: check who owns the tty
    REAL_USER="$(stat -c '%U' "$(tty)" 2>/dev/null || echo root)"
fi

# Resolve the real user's home directory
if [ "$REAL_USER" != "root" ]; then
    REAL_HOME="$(getent passwd "$REAL_USER" 2>/dev/null | cut -d: -f6 || true)"
    [ -z "$REAL_HOME" ] && REAL_HOME="/home/${REAL_USER}"
else
    REAL_HOME="$(getent passwd root 2>/dev/null | cut -d: -f6 || true)"
    : "${REAL_HOME:=/root}"
fi

VENV_DIR="${REAL_HOME}/.venvs/tnd"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# If running from inside the bundle, SCRIPT_DIR is the bundle root.
# If running from the repo, the repo root is one level up.
if [ -f "${SCRIPT_DIR}/../CMakeLists.txt" ]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    REPO_ROOT=""
fi

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

info()  { echo -e "${CYAN}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }
die()   { err "$@"; exit 1; }

# ---------------------------------------------------------------------------
# Unified-driver library: engine detection (incl. RUNNING host process / docker
# container) + per-engine build profile + the /var/log status log. Defines
# tnd_detect_engine / tnd_configure_engine / tnd_engine_postbuild /
# tnd_write_status_log. Sourced here (top level) so both source- and bundle-mode
# installs can write the status log. Guarded: an older bundle without it still
# installs (build_from_source falls back to the native tnd engine).
# ---------------------------------------------------------------------------
if [ -f "${SCRIPT_DIR}/configure_unified_driver.sh" ]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/configure_unified_driver.sh"
fi

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)      PREFIX="$2"; shift 2 ;;
        --cuda)        CUDA_MODE="on"; shift ;;
        --no-cuda)     CUDA_MODE="off"; shift ;;
        --build-type)  BUILD_TYPE="$2"; shift 2 ;;
        --deb)         INSTALL_DEB=true; shift ;;
        --skip-tests)  SKIP_TESTS=true; shift ;;
        --skip-deps)   SKIP_DEPS=true; shift ;;
        --venv)        VENV_DIR="$2"; USE_VENV=true; shift 2 ;;
        --no-venv)     USE_VENV=false; shift ;;
        --no-rc)       MODIFY_RC=false; shift ;;
        --jobs)        JOBS="$2"; shift 2 ;;
        --help|-h)
            sed -n '2,/^# =====/{ /^# =====/d; s/^# //; s/^#//; p; }' "$0"
            exit 0
            ;;
        *) die "Unknown option: $1 (use --help for usage)" ;;
    esac
done

JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

# ---------------------------------------------------------------------------
# Detect platform
# ---------------------------------------------------------------------------
OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
    Linux)  PLATFORM="linux" ;;
    Darwin) PLATFORM="macos" ;;
    *)      die "Unsupported OS: $OS" ;;
esac

info "Platform: ${PLATFORM}-${ARCH}"

# ---------------------------------------------------------------------------
# CUDA detection
# ---------------------------------------------------------------------------
# Find nvcc in PATH or common CUDA toolkit locations.
find_nvcc() {
    # 1. Already in PATH
    if command -v nvcc &>/dev/null; then
        command -v nvcc
        return 0
    fi
    # 2. CUDA_HOME / CUDA_PATH environment variables
    local dir
    for dir in "${CUDA_HOME:-}" "${CUDA_PATH:-}"; do
        if [ -n "$dir" ] && [ -x "${dir}/bin/nvcc" ]; then
            echo "${dir}/bin/nvcc"
            return 0
        fi
    done
    # 3. Well-known install locations (newest first)
    for dir in /usr/local/cuda/bin /opt/cuda/bin /usr/lib/cuda/bin; do
        if [ -x "${dir}/nvcc" ]; then
            echo "${dir}/nvcc"
            return 0
        fi
    done
    return 1
}

detect_cuda() {
    if [ "$CUDA_MODE" = "off" ]; then
        info "CUDA disabled by --no-cuda"
        return 1
    fi
    if [ "$PLATFORM" = "macos" ]; then
        if [ "$CUDA_MODE" = "on" ]; then
            warn "CUDA is not supported on macOS — ignoring --cuda"
        fi
        return 1
    fi

    local nvcc_path
    nvcc_path="$(find_nvcc 2>/dev/null)" || nvcc_path=""

    if [ -n "$nvcc_path" ]; then
        # nvcc --version prints version info and exits 0.
        # Plain nvcc (no args) exits non-zero — don't use that.
        local cuda_ver=""
        cuda_ver="$("$nvcc_path" --version 2>/dev/null \
            | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')" || true
        info "Found CUDA ${cuda_ver:-unknown} (${nvcc_path})"

        # Ensure nvcc's directory is in PATH for the rest of the build
        local nvcc_dir
        nvcc_dir="$(dirname "$nvcc_path")"
        case ":${PATH}:" in
            *":${nvcc_dir}:"*) ;;
            *) export PATH="${nvcc_dir}:${PATH}"
               info "Added ${nvcc_dir} to PATH"
               ;;
        esac
        return 0
    fi

    # No nvcc found anywhere — check for the CUDA runtime library as a last resort
    if ldconfig -p 2>/dev/null | grep -q libcudart; then
        warn "CUDA runtime library found but nvcc is missing — install cuda-toolkit for build support"
    fi

    if [ "$CUDA_MODE" = "on" ]; then
        die "CUDA requested (--cuda) but nvcc not found. Install CUDA toolkit first."
    fi
    warn "CUDA toolkit not found — building without CUDA"
    return 1
}

HAS_CUDA=false
if detect_cuda; then
    HAS_CUDA=true
fi

# ---------------------------------------------------------------------------
# Step 1: System dependencies
# ---------------------------------------------------------------------------
install_system_deps() {
    if [ "$SKIP_DEPS" = true ]; then
        info "Skipping system dependencies (--skip-deps)"
        return
    fi

    info "Installing system dependencies..."

    if [ "$PLATFORM" = "linux" ]; then
        if command -v apt-get &>/dev/null; then
            sudo apt-get update -qq
            sudo apt-get install -y -qq \
                build-essential \
                cmake \
                git \
                python3 \
                python3-pip \
                python3-dev \
                python3-venv \
                file \
                zip \
                dpkg-dev
        elif command -v dnf &>/dev/null; then
            sudo dnf install -y \
                gcc gcc-c++ make \
                cmake \
                git \
                python3 python3-pip python3-devel \
                file \
                zip \
                rpm-build
        elif command -v yum &>/dev/null; then
            sudo yum install -y \
                gcc gcc-c++ make \
                cmake3 \
                git \
                python3 python3-pip python3-devel \
                file \
                zip \
                rpm-build
        else
            warn "Unknown Linux package manager — skipping system deps"
        fi
    elif [ "$PLATFORM" = "macos" ]; then
        if ! command -v brew &>/dev/null; then
            die "Homebrew is required on macOS. Install from https://brew.sh"
        fi
        brew update
        brew install cmake python@3 pybind11
    fi

    ok "System dependencies installed"
}

install_system_deps

# ---------------------------------------------------------------------------
# Step 2: Python virtual environment
# ---------------------------------------------------------------------------
setup_python_venv() {
    if [ "$USE_VENV" = false ]; then
        info "Skipping Python venv (--no-venv)"
        return
    fi

    info "Setting up Python venv at ${VENV_DIR}..."
    info "The supported/served PRODUCTION path is system python3.10 (what tnd-server.service runs)."
    info "This venv is a developer convenience that now inherits the system binding."

    # Ensure parent directory exists
    mkdir -p "$(dirname "$VENV_DIR")"

    if [ ! -d "$VENV_DIR" ]; then
        python3 -m venv --system-site-packages "$VENV_DIR"
        ok "Created venv at ${VENV_DIR}"
    else
        ok "Using existing venv at ${VENV_DIR}"
    fi

    # ---- Set ownership & permissions so both root and real user can use it ---
    if [ "$REAL_USER" != "root" ]; then
        info "Setting venv ownership to ${REAL_USER} and group-readable for root..."
        # The real user owns it; root can use it because root can read anything.
        chown -R "${REAL_USER}:${REAL_USER}" "$(dirname "$VENV_DIR")"
        chmod -R u+rwX,g+rX,o+rX "$(dirname "$VENV_DIR")"
    fi

    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"

    python3 -m pip install --upgrade pip -q
    python3 -m pip install -q pybind11 numpy transformers safetensors huggingface_hub
    # Pin torch to the cu128 build libtnd_paged_cuda.so is ABI-locked to
    # (must match scripts/deb/postinst TND_PIN_TORCH).
    # `--index-url` REPLACES PyPI; the `--extra-index-url` fallback covers
    # transitive NVIDIA runtime deps whose torch pin can drift ahead of
    # the pytorch mirror (e.g. cp312 torch 2.8.0+cu128 nvidia-nccl-cu12).
    python3 -m pip install -q torch==2.8.0 \
        --index-url https://download.pytorch.org/whl/cu128 \
        --extra-index-url https://pypi.org/simple
    # FlashInfer = the engine's fast paged-decode path (best-effort; the engine
    # is correct without it via the built-in paged_attention_v1 fallback).
    python3 -m pip install -q --retries 5 --timeout 120 flashinfer-python==0.6.13 flashinfer-cubin==0.6.13 \
        && python3 -m pip install -q --retries 5 --timeout 120 flashinfer-jit-cache==0.6.13 --index-url https://flashinfer.ai/whl/cu128 \
        || echo "WARN: FlashInfer install failed — engine will use the built-in paged_attention_v1 decode path (slower)."

    # Re-apply ownership after pip installed new files
    if [ "$REAL_USER" != "root" ]; then
        chown -R "${REAL_USER}:${REAL_USER}" "$(dirname "$VENV_DIR")"
    fi

    ok "Python dependencies installed"
}

setup_python_venv

# ---------------------------------------------------------------------------
# Step 2b: Auto-activate venv in shell RC files
# ---------------------------------------------------------------------------
setup_auto_activate() {
    if [ "$USE_VENV" = false ]; then
        return
    fi
    if [ "$MODIFY_RC" = false ]; then
        info "Skipping shell RC modification (--no-rc)"
        return
    fi

    local activate_line="source \"${VENV_DIR}/bin/activate\""
    local marker="# TND venv auto-activate"

    # Helper: inject activate line into a given RC file
    _inject_activate() {
        local rc_file="$1"
        local owner="$2"   # user who should own the RC file
        if [ ! -f "$rc_file" ]; then
            touch "$rc_file"
            [ -n "$owner" ] && chown "$owner" "$rc_file" 2>/dev/null || true
        fi
        if grep -qF "$marker" "$rc_file" 2>/dev/null; then
            ok "Auto-activate already present in ${rc_file}"
        else
            info "Adding venv auto-activate to ${rc_file}..."
            {
                echo ""
                echo "$marker"
                echo "if [ -f \"${VENV_DIR}/bin/activate\" ]; then"
                echo "    ${activate_line}"
                echo "fi"
            } >> "$rc_file"
            [ -n "$owner" ] && chown "$owner" "$rc_file" 2>/dev/null || true
            ok "Added auto-activate to ${rc_file}"
        fi
    }

    # Determine which RC files to modify (.bashrc and/or .zshrc)
    local shells=()
    if [ -f /bin/bash ] || [ -f /usr/bin/bash ]; then shells+=(bashrc); fi
    if [ -f /bin/zsh ]  || [ -f /usr/bin/zsh ];  then shells+=(zshrc); fi
    # Fallback: at least do bashrc
    if [ ${#shells[@]} -eq 0 ]; then shells+=(bashrc); fi

    # 1. Real user's RC files
    for rc in "${shells[@]}"; do
        _inject_activate "${REAL_HOME}/.${rc}" "$REAL_USER"
    done

    # 2. Root's RC files (if we are root and the real user is someone else)
    if [ "$(id -u)" -eq 0 ] && [ "$REAL_USER" != "root" ]; then
        for rc in "${shells[@]}"; do
            _inject_activate "/root/.${rc}" "root"
        done
    fi
}

setup_auto_activate

# ---------------------------------------------------------------------------
# Step 3: CUDA driver stub (for build machines without a real GPU)
# ---------------------------------------------------------------------------
setup_cuda_stubs() {
    if [ "$HAS_CUDA" = false ]; then
        return
    fi

    local stub_path="/usr/local/cuda/lib64/stubs/libcuda.so"
    local stub_link="/usr/local/cuda/lib64/stubs/libcuda.so.1"

    if [ -f "$stub_path" ] && [ ! -f "$stub_link" ] && ! nvidia-smi &>/dev/null; then
        info "Creating CUDA driver stub symlink (no GPU detected)..."
        sudo ln -sf libcuda.so "$stub_link"
        echo "/usr/local/cuda/lib64/stubs" | sudo tee /etc/ld.so.conf.d/cuda-stubs.conf >/dev/null
        sudo ldconfig
        ok "CUDA stub symlink created"
    fi
}

setup_cuda_stubs

# ---------------------------------------------------------------------------
# Post-install verification: C++ ↔ Python binding
# ---------------------------------------------------------------------------
verify_cpp_python_binding() {
    echo ""
    info "Running C++ ↔ Python binding verification..."

    # Locate the verification script — try bundle dir, then repo scripts/
    local verify_script=""
    for candidate in \
        "${SCRIPT_DIR}/verify_install.py" \
        "${SCRIPT_DIR}/scripts/verify_install.py" \
        "${REPO_ROOT:+${REPO_ROOT}/scripts/verify_install.py}"; do
        if [ -f "$candidate" ]; then
            verify_script="$candidate"
            break
        fi
    done

    if [ -z "$verify_script" ]; then
        warn "verify_install.py not found — skipping C++/Python verification"
        return
    fi

    if python3 "$verify_script"; then
        ok "C++ ↔ Python verification passed"
    else
        local rc=$?
        if [ "$rc" -eq 1 ]; then
            err "C++ module import failed — the pybind11 binding is not usable"
            warn "Installation completed but the C++ core will not work from Python"
        else
            warn "Some C++ ↔ Python verification checks failed (exit code ${rc})"
        fi
    fi
}

# ---------------------------------------------------------------------------
# Auto-integration deploy: put the top-level bootstrap (tnd_autowire.py) + its
# .pth activator into the active python's primary site dir, so a plain
# `import transformers|vllm|tensorrt_llm` transparently wires in TND at startup
# (see docs/specs/auto_integration_spec.md). Mode-agnostic belt-and-suspenders,
# identical to the DEB postinst self-heal. Non-fatal throughout.
# ---------------------------------------------------------------------------
deploy_auto_integration() {
    local src=""
    for cand in \
        "${REPO_ROOT:-}/python/tnd_autowire.py" \
        "${SCRIPT_DIR}/python/tnd_autowire.py" \
        "${SCRIPT_DIR}/../python/tnd_autowire.py"; do
        if [ -f "$cand" ]; then src="$cand"; break; fi
    done
    if [ -z "$src" ]; then
        warn "tnd_autowire.py not found in source/bundle — skipping auto-integration activation"
        return
    fi
    local site
    site="$(python3 -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"
    if [ -z "$site" ]; then
        warn "Could not resolve site-packages — skipping auto-integration activation"
        return
    fi
    local sudo_cmd=""
    [ -w "$site" ] || sudo_cmd="sudo"
    $sudo_cmd cp "$src" "${site}/tnd_autowire.py" 2>/dev/null || { warn "Could not copy tnd_autowire.py to ${site}"; return; }
    local pth_line="import os,importlib.util as _u; (os.environ.get('TND_DISABLE_AUTO_INTEGRATION')!='1' and _u.find_spec('tnd_autowire')) and __import__('tnd_autowire').install()"
    if [ -n "$sudo_cmd" ]; then
        printf '%s\n' "$pth_line" | sudo tee "${site}/tnd_autowire.pth" >/dev/null 2>&1 || true
    else
        printf '%s\n' "$pth_line" > "${site}/tnd_autowire.pth" 2>/dev/null || true
    fi
    if [ -f "${site}/tnd_autowire.pth" ]; then
        ok "Auto-integration active -> ${site}/tnd_autowire.pth"
    fi
}

# ---------------------------------------------------------------------------
# tnd-status deploy: install the verification TUI as ${PREFIX}/bin/tnd-status.
# ---------------------------------------------------------------------------
deploy_tnd_status() {
    local src=""
    for cand in \
        "${REPO_ROOT:-}/scripts/tnd-status.py" \
        "${SCRIPT_DIR}/tnd-status.py" \
        "${SCRIPT_DIR}/scripts/tnd-status.py"; do
        if [ -f "$cand" ]; then src="$cand"; break; fi
    done
    [ -z "$src" ] && return
    local dest="${PREFIX}/bin/tnd-status"
    local sudo_cmd=""
    [ -w "$(dirname "$dest")" ] || sudo_cmd="sudo"
    $sudo_cmd install -m 0755 "$src" "$dest" 2>/dev/null \
        && ok "Installed verification TUI -> ${dest}  (run: tnd-status)" \
        || warn "Could not install tnd-status to ${dest}"
}

# ---------------------------------------------------------------------------
# Mode A: Install from pre-built bundle
# ---------------------------------------------------------------------------
install_from_bundle() {
    local bundle_dir="$SCRIPT_DIR"
    info "Installing from pre-built bundle at ${bundle_dir}..."

    # List what the bundle contains
    info "Bundle contents:"
    ls -1 "${bundle_dir}/lib/" 2>/dev/null | sed 's/^/  lib\//' || true
    ls -1 "${bundle_dir}"/python/tnd/*.so 2>/dev/null | xargs -I{} basename {} | sed 's/^/  python\/tnd\//' || true
    ls -1 "${bundle_dir}"/*.deb 2>/dev/null | xargs -I{} basename {} | sed 's/^/  /' || true

    # --- Environment-aware DEB selection (Linux only) ---
    # Detect which serving framework is present and install ONLY the matching
    # package(s) actually shipped in this bundle. On a TRT-LLM box we install
    # the standalone accel bundle (never the core .so, whose torch ABI would
    # clash); otherwise (vLLM or nothing) we install the core package, adding
    # the TRT plugin layer when plain TensorRT is present.
    local -a deb_files=()
    local manual_fallback=false
    if [ "$PLATFORM" = "linux" ]; then
        local py="${PYTHON:-python3}"
        local has_trtllm=false has_vllm=false has_trt=false
        "$py" -c "import tensorrt_llm" >/dev/null 2>&1 && has_trtllm=true
        "$py" -c "import vllm"         >/dev/null 2>&1 && has_vllm=true
        "$py" -c "import tensorrt"     >/dev/null 2>&1 && has_trt=true

        # Resolve the concrete .deb paths present in this bundle (empty if absent).
        local core_deb trtllm_deb trt_plugin_deb
        core_deb="$(find "$bundle_dir" -maxdepth 1 -name 'tensor-native-driver_[0-9]*.deb' -print -quit 2>/dev/null)" || core_deb=""
        trtllm_deb="$(find "$bundle_dir" -maxdepth 1 -name 'tensor-native-driver-trtllm-accel_*.deb' -print -quit 2>/dev/null)" || trtllm_deb=""
        trt_plugin_deb="$(find "$bundle_dir" -maxdepth 1 -name 'tensor-native-driver-trt-plugin_*.deb' -print -quit 2>/dev/null)" || trt_plugin_deb=""

        local installing_core=false
        if [ "$has_trtllm" = true ]; then
            info "Detected TensorRT-LLM — selecting the trt_accel bundle (core .so skipped to avoid torch ABI clash)."
            if [ -n "$trtllm_deb" ]; then
                deb_files+=("$trtllm_deb")
            else
                warn "TensorRT-LLM detected but no tensor-native-driver-trtllm-accel .deb in bundle."
            fi
        else
            if [ "$has_vllm" = true ]; then
                info "Detected vLLM — selecting the core tensor-native-driver package."
            else
                info "No vLLM / TensorRT-LLM detected — installing the core tensor-native-driver package."
            fi
            if [ -n "$core_deb" ]; then
                deb_files+=("$core_deb")
                installing_core=true
            else
                warn "No core tensor-native-driver .deb found in bundle."
            fi
        fi

        # The TRT plugin layer depends on the core package, so add it only when
        # the core package is being installed AND plain TensorRT is present.
        if [ "$has_trt" = true ] && [ "$installing_core" = true ] && [ -n "$trt_plugin_deb" ]; then
            info "Detected TensorRT — adding the tensor-native-driver-trt-plugin layer."
            deb_files+=("$trt_plugin_deb")
        fi
    fi

    if [ "${#deb_files[@]}" -gt 0 ]; then
        for deb in "${deb_files[@]}"; do
            info "Installing DEB package: $(basename "$deb")"
            if sudo dpkg -i "$deb"; then
                ok "DEB package installed: $(basename "$deb")"
            else
                warn "dpkg reported errors, attempting to fix dependencies..."
                if ! sudo apt-get install -f -y -qq 2>/dev/null; then
                    warn "Could not resolve DEB dependencies — falling back to manual install"
                    manual_fallback=true
                else
                    ok "DEB dependencies resolved"
                fi
            fi
        done
        sudo ldconfig 2>/dev/null || true
    fi

    # Manual install if no DEB or DEB failed
    if [ "$manual_fallback" = true ] || [ "${#deb_files[@]}" -eq 0 ]; then
        info "Installing files manually to ${PREFIX}..."

        # --- Libraries ---
        if [ -d "${bundle_dir}/lib" ]; then
            sudo mkdir -p "${PREFIX}/lib"
            local count=0
            for lib in "${bundle_dir}"/lib/*.so "${bundle_dir}"/lib/*.dylib; do
                [ -f "$lib" ] || continue
                
                local lib_name
                lib_name="$(basename "$lib")"
                
                # 1. Standard Prefix copy
                sudo cp -v "$lib" "${PREFIX}/lib/"
                sudo chmod 755 "${PREFIX}/lib/${lib_name}" 2>/dev/null || true
                
                # 2. Architecture-specific copy
                if [ -d "/usr/lib/x86_64-linux-gnu" ]; then
                    sudo cp -v "$lib" "/usr/lib/x86_64-linux-gnu/"
                    sudo chmod 755 "/usr/lib/x86_64-linux-gnu/${lib_name}" 2>/dev/null || true
                fi
                
                # 3. General /usr/lib copy
                if [ -d "/usr/lib" ]; then
                    sudo cp -v "$lib" "/usr/lib/"
                    sudo chmod 755 "/usr/lib/${lib_name}" 2>/dev/null || true
                fi

                count=$((count + 1))
            done
            if [ "$count" -gt 0 ]; then
                ok "Installed ${count} libraries to ${PREFIX}/lib, /usr/lib, and /usr/lib/x86_64-linux-gnu"
            else
                warn "No libraries found in bundle lib/ directory"
            fi
        else
            warn "No lib/ directory in bundle"
        fi

        # --- Headers ---
        if [ -d "${bundle_dir}/include/tnd" ]; then
            sudo mkdir -p "${PREFIX}/include"
            sudo cp -r "${bundle_dir}/include/tnd" "${PREFIX}/include/"
            ok "Headers installed to ${PREFIX}/include/tnd"
        fi

        sudo ldconfig 2>/dev/null || true
    fi

    # --- Python module (always, regardless of DEB vs manual) ---
    if [ -d "${bundle_dir}/python/tnd" ]; then
        local site_packages=""
        site_packages="$(python3 -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null)" || true

        if [ -n "$site_packages" ]; then
            info "Installing Python package to ${site_packages}/tnd..."
            sudo mkdir -p "${site_packages}/tnd"
            sudo cp -r "${bundle_dir}/python/tnd/"* "${site_packages}/tnd/"
            ok "Python package installed"
        else
            warn "Could not determine site-packages — set PYTHONPATH manually"
        fi
    fi

    # --- Library presence check ---
    echo ""
    info "Checking installed libraries..."
    local ok_count=0 warn_count=0

    for lib in libtnd_paged_core.so libtnd_paged_cuda.so; do
        if ldconfig -p 2>/dev/null | grep -q "$lib"; then
            ok "  ${lib} (library cache)"
            ok_count=$((ok_count + 1))
        elif [ -f "${PREFIX}/lib/${lib}" ]; then
            ok "  ${lib} (${PREFIX}/lib)"
            ok_count=$((ok_count + 1))
        elif [ -f "/usr/lib/x86_64-linux-gnu/${lib}" ]; then
            ok "  ${lib} (/usr/lib/x86_64-linux-gnu)"
            ok_count=$((ok_count + 1))
        elif [ -f "/usr/lib/${lib}" ]; then
            ok "  ${lib} (/usr/lib)"
            ok_count=$((ok_count + 1))
        else
            warn "  ${lib} not found (may not have been built for this config)"
            warn_count=$((warn_count + 1))
        fi
    done

    if python3 -c "from tnd import PagedAttentionEngine" 2>/dev/null; then
        ok "  Python import: tnd.PagedAttentionEngine"
        ok_count=$((ok_count + 1))
    else
        warn "  Python import failed (check PYTHONPATH or site-packages)"
        warn_count=$((warn_count + 1))
    fi

    echo ""
    info "Library check: ${ok_count} OK, ${warn_count} warnings"

    # --- C++ ↔ Python binding verification ---
    verify_cpp_python_binding

    ok "Bundle installation complete"
}

# ---------------------------------------------------------------------------
# Mode B: Build from source
# ---------------------------------------------------------------------------
build_from_source() {
    info "Building TensorNativeDriver from source..."
    info "  Build type: ${BUILD_TYPE}"
    info "  CUDA:       ${HAS_CUDA}"
    info "  Jobs:       ${JOBS}"
    info "  Prefix:     ${PREFIX}"

    cd "$REPO_ROOT"

    # --- Unified driver: detect the target engine + its build profile ---
    # One source tree, many engines (tnd / vllm_accel / trt_accel). The engine
    # profile owns the CUDA + ABI cmake flags and the make target, so the SAME
    # build recompiles into whatever the served engine needs.
    if declare -F tnd_configure_engine >/dev/null 2>&1; then
        tnd_configure_engine
        # Reconcile the installer's CUDA switch with the engine's requirement.
        case "${TND_ENGINE_CUDA:-KEEP}" in
            ON)  HAS_CUDA=true ;;
            OFF) HAS_CUDA=false ;;
        esac
    else
        warn "configure_unified_driver.sh not found — defaulting to the native tnd engine."
        TARGET_ENGINE="tnd"
        TND_ENGINE_CMAKE_ARGS=()
        TND_ENGINE_MAKE_TARGET=""
        TND_ENGINE_SKIP_MAKE_INSTALL=false
        TND_ENGINE_SERVE_HINT=""
        if [ "$HAS_CUDA" = true ]; then TND_ENGINE_CMAKE_ARGS+=(-DTND_FORCE_CUDA=ON); fi
    fi

    # Clean previous build
    if [ -d build ]; then
        warn "Removing existing build/ directory"
        rm -rf build
    fi
    mkdir -p build && cd build

    # --- CMake configure ---
    local cmake_args=(
        -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
        -DCMAKE_INSTALL_PREFIX="${PREFIX}"
        -DTND_BUILD_TESTS=ON
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    )

    # Engine profile owns the CUDA / ABI flags (see configure_unified_driver.sh).
    if [ "${#TND_ENGINE_CMAKE_ARGS[@]}" -gt 0 ]; then
        cmake_args+=("${TND_ENGINE_CMAKE_ARGS[@]}")
    fi

    info "Running cmake configure..."
    cmake "${cmake_args[@]}" ..

    # --- Build ---
    if [ -n "${TND_ENGINE_MAKE_TARGET:-}" ]; then
        info "Building target '${TND_ENGINE_MAKE_TARGET}' with ${JOBS} parallel jobs..."
        make -j"${JOBS}" "${TND_ENGINE_MAKE_TARGET}"
    else
        info "Building with ${JOBS} parallel jobs..."
        make -j"${JOBS}"
    fi

    ok "Build complete"

    # --- Tests ---
    if [ "$SKIP_TESTS" = false ]; then
        info "Running tests..."

        if ctest --output-on-failure -R tnd_paged_core_tests; then
            ok "C++ paged core tests passed"
        else
            warn "Some C++ tests failed (continuing anyway)"
        fi

        if [ "$HAS_CUDA" = true ] && [ -f ./tnd_kernel_tests ]; then
            if ./tnd_kernel_tests; then
                ok "CUDA kernel tests passed"
            else
                warn "CUDA kernel tests failed (may require a GPU)"
            fi
        fi

        if PYTHONPATH="$(pwd):${PYTHONPATH:-}" python3 ../tests/test_engine_python.py -v; then
            ok "Python tests passed"
        else
            warn "Python tests failed (continuing anyway)"
        fi
    fi

    # --- Install / package ---
    if [ "${TND_ENGINE_SKIP_MAKE_INSTALL:-false}" = true ]; then
        info "Skipping system make install for ${TARGET_ENGINE} — delivered as a pip wheel in the post-build step."
    elif [ "$INSTALL_DEB" = true ]; then
        if [ "$PLATFORM" = "linux" ]; then
            if [ ! -f CPackConfig.cmake ]; then
                die "CPackConfig.cmake not found — ensure CPack is configured in CMakeLists.txt"
            fi
            info "Building DEB package..."
            cpack -G DEB --config CPackConfig.cmake
            local deb_file
            deb_file="$(find . -maxdepth 1 -name '*.deb' -print -quit 2>/dev/null)" || deb_file=""
            if [ -f "$deb_file" ]; then
                ok "DEB package built: ${deb_file}"
                info "Installing DEB package..."
                sudo dpkg -i "$deb_file"
                sudo ldconfig
                ok "DEB package installed"
            else
                err "DEB package build failed — no .deb file found"
            fi
        else
            warn "DEB packaging is only supported on Linux — using make install"
            sudo make install
            ok "Installed via make install"
        fi
    else
        # Standard make install
        info "Installing to ${PREFIX}..."
        sudo make install
        if [ "$PLATFORM" = "linux" ]; then
            sudo ldconfig
        fi
        ok "Installed to ${PREFIX}"
    fi

    # --- Python path setup ---
    local build_dir
    build_dir="$(pwd)"

    if [ "$MODIFY_RC" = true ]; then
        local shell_rc="${REAL_HOME}/.bashrc"
        if [ -n "${ZSH_VERSION:-}" ] || [ "$(basename "${SHELL:-}")" = "zsh" ]; then
            shell_rc="${REAL_HOME}/.zshrc"
        fi

        local pythonpath_line="export PYTHONPATH=\"${build_dir}:\${PYTHONPATH:-}\""
        if ! grep -qF "${build_dir}" "$shell_rc" 2>/dev/null; then
            info "Adding PYTHONPATH to ${shell_rc}..."
            echo "" >> "$shell_rc"
            echo "# TensorNativeDriver Python path" >> "$shell_rc"
            echo "$pythonpath_line" >> "$shell_rc"
            ok "Added PYTHONPATH to ${shell_rc}"
        else
            ok "PYTHONPATH already configured in ${shell_rc}"
        fi
    else
        info "Skipping shell RC modification (--no-rc)"
        info "Add manually:  export PYTHONPATH=\"${build_dir}:\${PYTHONPATH:-}\""
    fi

    # Verify import works
    if PYTHONPATH="${build_dir}:${PYTHONPATH:-}" python3 -c "from tnd import PagedAttentionEngine, EngineConfig; print('TND imported successfully')" 2>/dev/null; then
        ok "Python import verified"
    else
        warn "Python import failed — check PYTHONPATH or rebuild with pybind11"
    fi

    # --- C++ <-> Python binding verification ---
    verify_cpp_python_binding

    # --- Unified driver: per-engine post-build wiring (wheel / serving env) ---
    if declare -F tnd_engine_postbuild >/dev/null 2>&1; then
        tnd_engine_postbuild "$build_dir"
    fi
}

# ---------------------------------------------------------------------------
# Main: decide which mode to run
# ---------------------------------------------------------------------------
echo ""
echo "========================================"
echo " TensorNativeDriver Installer"
echo "========================================"
echo ""

if [ -z "$REPO_ROOT" ]; then
    # No CMakeLists.txt found — assume we're in a pre-built bundle
    if [ -d "${SCRIPT_DIR}/lib" ] || [ -d "${SCRIPT_DIR}/python" ]; then
        install_from_bundle
    else
        die "No source repo or install bundle found. Run from the repo root or an install bundle."
    fi
else
    build_from_source
fi

# Auto-integration: activate the transparent transformers/vLLM/TRT-LLM wiring +
# ship the verification TUI (mode-agnostic; safe no-op when sources are absent).
deploy_auto_integration
deploy_tnd_status

echo ""
echo "========================================"
ok "TensorNativeDriver installation complete!"
echo "========================================"
echo ""

# Unified-driver audit log: one file to confirm the whole solution is set +
# which engine was detected/wired. Written for source- and bundle-mode installs.
if declare -F tnd_write_status_log >/dev/null 2>&1; then
    tnd_write_status_log
fi

if [ "$USE_VENV" = true ]; then
    info "Venv location:       ${VENV_DIR}"
    info "Auto-activate:       enabled in shell RC files (login/new shell)"
    info "To activate now:     source ${VENV_DIR}/bin/activate"
fi
info "Verify installation:  python3 -c \"from tnd import PagedAttentionEngine; print('OK')\""
info "Full C++/Python test: python3 scripts/verify_install.py"
echo ""

# One-click verification: show detected engines + what was auto-wired.
if command -v tnd-status >/dev/null 2>&1; then
    info "Auto-integration status (tnd-status):"
    tnd-status --no-color 2>/dev/null || true
elif [ -x "${PREFIX}/bin/tnd-status" ]; then
    "${PREFIX}/bin/tnd-status" --no-color 2>/dev/null || true
fi
echo ""


### Save info to file including example of usage using full environment variable to support the library in any environment
info "Saving info to file..."
echo "" > "${REAL_HOME}/tnd-info.txt"
echo "TensorNativeDriver installed successfully" >> "${REAL_HOME}/tnd-info.txt"
echo "Example of usage:" >> "${REAL_HOME}/tnd-info.txt"
echo "python3 -c \"from tnd import PagedAttentionEngine; print('OK')\"" >> "${REAL_HOME}/tnd-info.txt"
echo "" >> "${REAL_HOME}/tnd-info.txt"
echo "To use the library in any environment, add the following line to your shell RC file (e.g. ~/.bashrc or ~/.zshrc):" >> "${REAL_HOME}/tnd-info.txt"
echo "export PYTHONPATH=\"${PREFIX}/python:\${PYTHONPATH:-}\"" >> "${REAL_HOME}/tnd-info.txt"
echo "" >> "${PREFIX}/tnd-info.txt"
echo "To activate the venv, run: source ${VENV_DIR}/bin/activate" >> "${PREFIX}/tnd-info.txt"
echo "" >> "$REAL_HOME/tnd-info.txt"

cp $REAL_HOME/tnd-info.txt $PREFIX/tnd-info.txt

cp ${SCRIPT_DIR}/run_llm.py $REAL_HOME/run_llm.py
cp ${SCRIPT_DIR}/verify_install.py $REAL_HOME/verify_install.py
cp ${SCRIPT_DIR}/tnd-install.sh $REAL_HOME/tnd-install.sh

### SHOW WHERE PARTS ARE STORED
info "Parts are stored in the following locations:"
info ""
info "  Python: ${PREFIX}/python"
info "  Lib:    ${PREFIX}/lib"
info "  Bin:    ${PREFIX}/bin"
info "  Include: ${PREFIX}/include"
info "  Venv:   ${VENV_DIR}"
if [ -n "${ZSH_VERSION:-}" ] || [ "$(basename "${SHELL:-}")" = "zsh" ]; then
    info "  RC:     $REAL_HOME/.zshrc"
else
    info "  RC:     $REAL_HOME/.bashrc"
fi
info "  Info:   ${PREFIX}/tnd-info.txt"
info ""

if [ "$USE_VENV" = true ]; then
    info "Activating venv..."
    source ${VENV_DIR}/bin/activate
    ok "Venv activated"
fi
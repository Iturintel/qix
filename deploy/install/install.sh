#!/bin/sh
# Install qix on a Linux x86_64 machine with an NVIDIA GPU.
#
#   curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sudo sh -s -- --service
#
# What it does, in order (`--help` lists the options, docs/user/install-script.md explains them):
#   1. checks the machine: Linux, x86_64, an NVIDIA driver that answers `nvidia-smi`;
#   1b. installs a C compiler (the g++ package, which brings gcc) with apt-get, dnf, yum or zypper when the machine has
#      none: Triton builds a small launcher with one at first start. --no-system-packages only warns instead;
#   2. installs a pinned uv into a private folder (the install never touches a system Python);
#   3. makes a Python 3.12 environment at /opt/qix (root) or ~/.local/share/qix (any other user);
#   4. installs the iturai-qix package into it, and puts small qix-serve (and qix, qix-doctor when the package has
#      them) commands into /usr/local/bin or ~/.local/bin that run the ones in the environment;
#   5. installs FlashInfer's prebuilt kernels (flashinfer-jit-cache) matching the installed flashinfer-python, so
#      the machine needs only the NVIDIA driver; when they cannot be installed it says that nvcc is then required;
#   6. with --service: writes /etc/qix/qix.env (only when it does not exist) and the qix.service systemd unit;
#   7. runs qix-doctor when the package has it.
# Running it again repairs or upgrades the same install. `--uninstall` removes what it installed.
#
# Every line of this file is a function definition except the last one, which calls main. A download cut short
# therefore defines nothing that runs, or fails to parse; it never runs half an install.

defaults() {
  UV_VERSION=0.13.9            # uv release used for the private install (published 2026-11-17)
  # SHA-256 of that release's uv-x86_64-unknown-linux-gnu.tar.gz: the release's own .sha256 file, and the hash of
  # the archive downloaded on 2026-12-06, agree. A new UV_VERSION needs its own hash here.
  UV_SHA256=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5
  UV_ARCHIVE=uv-x86_64-unknown-linux-gnu  # the only CPU the script installs on (detect_platform)
  PYTHON_VERSION=3.12
  PACKAGE=iturai-qix
  MIN_DRIVER_MAJOR=525         # the oldest NVIDIA driver branch that runs CUDA 12 programs
  DOCS_URL=https://github.com/Iturintel/qix/blob/main/docs/user/install-script.md
  BUILD_URL=https://github.com/Iturintel/qix/blob/main/docs/user/build-from-source.md
  INSTALL_DOCS_URL=https://github.com/Iturintel/qix/blob/main/docs/user/installation.md
  PACKAGES_DOCS_URL=https://github.com/Iturintel/qix/blob/main/docs/user/linux-packages.md
  UNIT_PATH=/etc/systemd/system/qix.service
  ENV_DIR=/etc/qix
  ENV_PATH=/etc/qix/qix.env
  SERVICE_USER=qix
  SERVICE_HOME=/var/lib/qix
  SERVICE_CACHE=/var/lib/qix/qix   # QIX_CACHE_DIR of the service: startup/, flashinfer/, triton/, ... below it
  SERVICE_HF=/var/lib/qix/huggingface
  FLASHINFER_INDEX=https://flashinfer.ai/whl/cu128   # FlashInfer's prebuilt JIT kernels (flashinfer-jit-cache)
  USER_COMMENT="qix inference server"
  COMMANDS="qix-serve qix qix-doctor"
  # The apt/dnf packages built from deploy/packages: qix itself (nfpm.yaml) and the runtime packages split-bundle.py
  # moves torch, the CUDA libraries and FlashInfer's kernels into. Each one installs files under /opt/qix.
  QIX_PACKAGES="qix qix-runtime-cu12-torch qix-runtime-cu12-dnn qix-runtime-cu12-libs qix-flashinfer-cu12"

  VERSION=""
  WHEEL=""
  FIND_LINKS=""
  INDEX_URL=""
  PYPI_SIMPLE=https://pypi.org/simple/
  PREFIX=""
  BIN_DIR=""
  MODEL=""
  SERVICE=0
  UNINSTALL=0
  PURGE=0
  FORCE=0
  DRY_RUN=0
  NO_DOCTOR=0
  NO_SYSTEM_PACKAGES=0
  UV=""
}

usage() {
  cat <<'EOF'
Install qix (pip package iturai-qix) on Linux x86_64 with an NVIDIA GPU.

Usage: install.sh [options]
       curl -fsSL <url>/install.sh | sh -s -- [options]

If the qix apt or dnf package is installed, the script stops and says how to use or remove it.

Options:
  --version V       install iturai-qix==V (default: the newest release; a re-run upgrades)
  --wheel PATH      install this wheel file instead of a release from the package index
  --find-links DIR  also look for wheels in DIR (a folder or URL), as pip's --find-links
  --index-url URL   also look for packages on this index, after PyPI (for example a test index)
  --python V        Python version of the environment (default 3.12)
  --prefix DIR      where the environment goes (default /opt/qix as root, ~/.local/share/qix otherwise);
                    a new or empty folder, or one this script installed into before
  --bin-dir DIR     where the qix commands go (default /usr/local/bin as root, ~/.local/bin otherwise)
  --service         as root: also install /etc/qix/qix.env and the qix.service systemd unit
  --model ID        with --service: the QIX_MODEL written into a new /etc/qix/qix.env
  --no-doctor       do not run qix-doctor at the end
  --no-system-packages
                    do not install a C compiler with the system package manager when none is found; only warn
  --force           install even when the OS, CPU or NVIDIA driver check fails
  --dry-run         print every action instead of doing it; changes nothing
  --uninstall       remove what this script installed (keeps caches and /etc/qix/qix.env)
  --purge           with --uninstall: also remove the caches, /etc/qix and the qix user it created
  -h, --help        print this help
EOF
}

say() { printf 'qix-install: %s\n' "$*"; }
warn() { printf 'qix-install: warning: %s\n' "$*" >&2; }
die() { printf 'qix-install: error: %s\n' "$*" >&2; exit 1; }

# run CMD...: run a command, or print it under --dry-run.
run() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ %s\n' "$*"
  else
    "$@"
  fi
}

# write_file PATH MODE: write stdin to PATH with MODE, or print it under --dry-run.
write_file() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ write %s (mode %s):\n' "$1" "$2"
    sed 's/^/  | /'
  else
    cat >"$1.qix-tmp"
    chmod "$2" "$1.qix-tmp"
    mv -f "$1.qix-tmp" "$1"
  fi
}

# refuse MESSAGE: stop on a failed machine check, unless --force.
refuse() {
  if [ "$FORCE" = 1 ]; then
    warn "$1"
    warn "continuing because of --force"
  else
    printf 'qix-install: error: %s\n' "$1" >&2
    printf 'qix-install: rerun with --force to install anyway.\n' >&2
    exit 1
  fi
}

need_value() {
  [ "$2" -ge 2 ] || die "$1 needs a value (see --help)"
}

parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --version) need_value "$1" $#; VERSION=$2; shift ;;
      --version=*) VERSION=${1#*=} ;;
      --wheel) need_value "$1" $#; WHEEL=$2; shift ;;
      --wheel=*) WHEEL=${1#*=} ;;
      --find-links) need_value "$1" $#; FIND_LINKS=$2; shift ;;
      --find-links=*) FIND_LINKS=${1#*=} ;;
      --index-url) need_value "$1" $#; INDEX_URL=$2; shift ;;
      --index-url=*) INDEX_URL=${1#*=} ;;
      --python) need_value "$1" $#; PYTHON_VERSION=$2; shift ;;
      --python=*) PYTHON_VERSION=${1#*=} ;;
      --prefix) need_value "$1" $#; PREFIX=$2; shift ;;
      --prefix=*) PREFIX=${1#*=} ;;
      --bin-dir) need_value "$1" $#; BIN_DIR=$2; shift ;;
      --bin-dir=*) BIN_DIR=${1#*=} ;;
      --model) need_value "$1" $#; MODEL=$2; shift ;;
      --model=*) MODEL=${1#*=} ;;
      --service) SERVICE=1 ;;
      --no-doctor) NO_DOCTOR=1 ;;
      --no-system-packages) NO_SYSTEM_PACKAGES=1 ;;
      --force) FORCE=1 ;;
      --dry-run) DRY_RUN=1 ;;
      --uninstall) UNINSTALL=1 ;;
      --purge) PURGE=1 ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option: $1 (see --help)" ;;
    esac
    shift
  done
  if [ -n "$VERSION" ] && [ -n "$WHEEL" ]; then
    die "--version and --wheel cannot be used together"
  fi
  if [ "$PURGE" = 1 ] && [ "$UNINSTALL" = 0 ]; then
    die "--purge only goes with --uninstall"
  fi
  if [ -n "$MODEL" ] && [ "$SERVICE" = 0 ]; then
    die "--model only goes with --service (otherwise pass --model to qix-serve)"
  fi
}

choose_layout() {
  if [ "$(id -u)" = 0 ]; then
    IS_ROOT=1
    [ -n "$PREFIX" ] || PREFIX=/opt/qix
    [ -n "$BIN_DIR" ] || BIN_DIR=/usr/local/bin
  else
    IS_ROOT=0
    [ -n "${HOME:-}" ] || die "HOME is not set"
    [ -n "$PREFIX" ] || PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/qix"
    [ -n "$BIN_DIR" ] || BIN_DIR="$HOME/.local/bin"
  fi
  case "$PREFIX" in
    /*) ;;
    *) die "--prefix must be an absolute path (got $PREFIX)" ;;
  esac
  case "$PREFIX" in
    *[!A-Za-z0-9._/+-]*) die "--prefix may hold only letters, digits and . _ - + / (got $PREFIX)" ;;
  esac
  # Check the path as written (slashes tidied) and as resolved, so neither a trailing slash nor a symlink gets past.
  written=$(printf '%s\n' "$PREFIX" | sed 's#//*#/#g; s#\(.\)/$#\1#')
  PREFIX=$(normalise_dir "$PREFIX") || exit 1
  for p in "$written" "$PREFIX"; do
    case "$p" in
      /|/usr|/usr/local|/usr/local/bin|/usr/local/lib|/usr/local/share|/opt|/home|/root|/etc|/var|/var/cache|/var/lib|/srv|/bin|/sbin|/lib|/lib64|/boot|/dev|/proc|/sys|/run|/tmp)
        die "--prefix $p is a system folder; give a folder of its own, such as /opt/qix" ;;
      /usr/local/*) ;;
      /usr/*|/etc/*) die "--prefix $p is a system folder; give a folder of its own, such as /opt/qix" ;;
    esac
  done
  if [ -n "${HOME:-}" ] && home=$(normalise_dir "$HOME" 2>/dev/null); then
    case "$home/" in
      "$PREFIX"/*) die "--prefix $PREFIX holds your home folder; give a folder of its own, such as $HOME/.local/share/qix" ;;
    esac
  fi
  TOOLS="$PREFIX/.qix-tools"
  STATE="$PREFIX/.qix-install"
  SERVICE_PROGRAM="$STATE/qix-service"
  if [ "$SERVICE" = 1 ] && [ "$IS_ROOT" = 0 ] && [ "$DRY_RUN" = 0 ]; then
    die "--service writes /etc and creates the qix user, so it must run as root: ... | sudo sh -s -- --service"
  fi
}

# normalise_dir PATH: PATH with repeated and trailing slashes removed; an existing folder is resolved with cd -P,
# so a symlink or a trailing slash cannot slip a system folder or the home folder past the checks.
normalise_dir() {
  p=$(printf '%s\n' "$1" | sed 's#//*#/#g; s#\(.\)/$#\1#')
  if [ -d "$p" ]; then
    (cd -P "$p" && pwd -P)
    return
  fi
  case "/$p/" in
    */./*|*/../*) printf 'qix-install: error: %s: give a path without . or .. in it\n' "$1" >&2; return 1 ;;
  esac
  printf '%s\n' "$p"
}

# check_prefix: install only into a new or empty folder, or one this script installed into before. --uninstall
# deletes the prefix, so a folder holding anything else must never become one.
check_prefix() {
  if pkg=$(package_owner "$PREFIX"); then
    is_qix_package "$pkg" && package_stop "$PREFIX belongs to the system package $pkg."
    die "$PREFIX belongs to the system package $pkg; manage it with your package manager, or give another --prefix"
  fi
  if [ -d "$PREFIX" ] && [ ! -d "$STATE" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
    die "--prefix $PREFIX already holds files and no qix install; give a new or empty folder, such as $PREFIX/qix"
  fi
  if [ -e "$PREFIX" ] && [ ! -d "$PREFIX" ]; then
    die "--prefix $PREFIX exists and is not a folder"
  fi
}

# package_owner PATH: print the dpkg or rpm package that owns PATH (the qix .deb or .rpm owns /opt/qix), else fail.
package_owner() {
  if command -v dpkg-query >/dev/null 2>&1 && owner=$(dpkg-query -S "$1" 2>/dev/null); then
    printf '%s\n' "${owner%%:*}"
    return 0
  fi
  if command -v rpm >/dev/null 2>&1 && owner=$(rpm -qf --queryformat '%{NAME}\n' "$1" 2>/dev/null); then
    printf '%s\n' "$owner"
    return 0
  fi
  return 1
}

is_qix_package() {
  case " $QIX_PACKAGES " in
    *" $1 "*) return 0 ;;
  esac
  return 1
}

# qix_packages: set PKG_FOUND to the qix apt/dnf packages installed here (space-separated) and PKG_TOOL to apt or
# dnf; fail when there are none. A package removed with its settings kept (dpkg status "deinstall ok config-files") is not
# installed.
qix_packages() {
  found=""
  PKG_TOOL=""
  for name in $QIX_PACKAGES; do
    if command -v dpkg-query >/dev/null 2>&1; then
      case "$(dpkg-query -W -f='${Status}' "$name" 2>/dev/null)" in
        *" installed")
          found="$found $name"
          PKG_TOOL=apt
          continue
          ;;
      esac
    fi
    if command -v rpm >/dev/null 2>&1 && rpm -q --quiet "$name" 2>/dev/null; then
      found="$found $name"
      PKG_TOOL=dnf
    fi
  done
  PKG_FOUND=${found# }
  [ -n "$PKG_FOUND" ]
}

# package_stop [REASON]: stop because the qix apt/dnf package is installed. The package already gives qix-serve,
# the service and upgrades; a second copy from this script would shadow its commands and its unit. Say how to use the
# package, and how to remove it before using this script instead.
package_stop() {
  qix_packages || PKG_FOUND=qix
  pkgs=$PKG_FOUND
  tool=${PKG_TOOL:-apt}
  {
    printf 'qix-install: error: the qix system package is installed (%s: %s).\n' "$tool" "$pkgs"
    [ -z "${1:-}" ] || printf 'qix-install: %s\n' "$1"
    printf 'qix-install: It already provides qix; use it instead of this script:\n'
    printf 'qix-install:   run a model:   qix-serve --model <model>      (/usr/bin/qix-serve)\n'
    printf 'qix-install:   the service:   set QIX_MODEL in /etc/qix/qix.env, then: sudo systemctl enable --now qix\n'
    # There is no apt or dnf repository: an upgrade installs the newer release's package files, as the first install did.
    printf 'qix-install:   upgrade:       install the package files of a newer release together (there is no apt or dnf repository)\n'
    if [ "$tool" = dnf ]; then
      printf 'qix-install: To use this script instead, remove the package first: sudo dnf remove %s\n' "$pkgs"
    else
      printf 'qix-install: To use this script instead, remove the package first: sudo apt remove %s\n' "$pkgs"
    fi
    printf 'qix-install: Removing it keeps /etc/qix/qix.env and the models in /var/lib/qix. See %s\n' "$PACKAGES_DOCS_URL"
  } >&2
  exit 1
}

detect_platform() {
  os=$(uname -s 2>/dev/null || echo unknown)
  arch=$(uname -m 2>/dev/null || echo unknown)
  if [ "$os" != Linux ]; then
    refuse "qix runs on Linux only; this machine runs $os. Use a Linux machine (or a Linux VM or container) with an NVIDIA GPU."
  fi
  case "$arch" in
    x86_64|amd64) ;;
    aarch64|arm64)
      refuse "qix publishes wheels for x86_64 only; this machine is $arch. Build qix from source on it instead: $BUILD_URL" ;;
    *)
      refuse "qix publishes wheels for x86_64 only; this machine is $arch." ;;
  esac
}

detect_gpu() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    refuse "no NVIDIA driver found: nvidia-smi is not on PATH. Install the NVIDIA driver for your GPU (your distribution's nvidia-driver package, or https://www.nvidia.com/Download/index.aspx), reboot, and check that nvidia-smi lists the GPU."
    return 0
  fi
  if ! gpu_lines=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1); then
    first=$(printf '%s\n' "$gpu_lines" | head -n 1)
    refuse "nvidia-smi is installed but failed: $first. The NVIDIA kernel module is not loaded or does not match the driver; reboot after a driver install, or reinstall the driver."
    return 0
  fi
  gpu_lines=$(printf '%s\n' "$gpu_lines" | sed '/^[[:space:]]*$/d')
  if [ -z "$gpu_lines" ]; then
    refuse "nvidia-smi lists no GPU. Check that the GPU is attached to this machine (or passed into this container with --gpus all)."
    return 0
  fi
  gpu_count=$(printf '%s\n' "$gpu_lines" | wc -l | tr -d ' ')
  first=$(printf '%s\n' "$gpu_lines" | head -n 1)
  gpu_name=${first%,*}
  driver=$(printf '%s' "${first##*,}" | tr -d ' ')
  driver_major=${driver%%.*}
  say "found $gpu_count NVIDIA GPU(s): $gpu_name, driver $driver"
  case "$driver_major" in
    ''|*[!0-9]*) warn "could not read the driver version from nvidia-smi ($first)" ;;
    *)
      if [ "$driver_major" -lt "$MIN_DRIVER_MAJOR" ]; then
        refuse "NVIDIA driver $driver is older than $MIN_DRIVER_MAJOR, the oldest that runs CUDA 12 programs. Update the driver."
      fi ;;
  esac
}

# have_c_compiler: a C compiler Triton can find. Triton's runtime/build.py takes CC, else gcc, else clang; a plain
# `cc` is not enough.
have_c_compiler() {
  if [ -n "${CC:-}" ] && command -v "${CC%% *}" >/dev/null 2>&1; then
    return 0
  fi
  for c in gcc clang; do
    command -v "$c" >/dev/null 2>&1 && return 0
  done
  return 1
}

# sudo_usable: sudo works without a password, or there is a terminal to ask for one on (`curl | sh` reads the script
# from stdin, so sudo asks on /dev/tty). It asks once here, so the install commands after it do not ask again. A
# user without sudo rights gets one failed attempt, then the warning.
sudo_usable() {
  if sudo -n true 2>/dev/null; then
    return 0
  fi
  if ! (: </dev/tty) 2>/dev/null; then
    return 1
  fi
  say "installing a C compiler needs root: sudo may ask for your password (--no-system-packages skips this)"
  # shellcheck disable=SC2024  # the shell opens /dev/tty for sudo's prompt; no root redirect is meant
  sudo -v </dev/tty
}

# ensure_c_compiler: Triton compiles a small C launcher at the first start, so a machine with no C compiler fails
# there. Install the g++ package (it brings gcc; FlashInfer needs g++ for any kernel it compiles) with the system
# package manager, as root or through sudo. Under --no-system-packages, or with no package manager or no sudo, warn
# with the command instead.
ensure_c_compiler() {
  if have_c_compiler; then
    return 0
  fi
  if command -v apt-get >/dev/null 2>&1; then
    pm=apt-get; pkg=g++
  elif command -v dnf >/dev/null 2>&1; then
    pm=dnf; pkg=gcc-c++
  elif command -v yum >/dev/null 2>&1; then
    pm=yum; pkg=gcc-c++
  elif command -v zypper >/dev/null 2>&1; then
    pm=zypper; pkg=gcc-c++
  else
    warn "no C compiler found, and no apt-get, dnf, yum or zypper to install one. Install gcc and g++ before the" \
      "first qix-serve: Triton builds a small launcher with them at first start"
    return 0
  fi
  if [ "$NO_SYSTEM_PACKAGES" = 1 ]; then
    sudo="none"
  elif [ "$IS_ROOT" = 1 ]; then
    sudo=""
  elif command -v sudo >/dev/null 2>&1 && { [ "$DRY_RUN" = 1 ] || sudo_usable; }; then
    sudo="sudo"
  else
    sudo="none"
  fi
  if [ "$sudo" = none ]; then
    warn "no C compiler found. Install one before the first qix-serve (Triton builds a small launcher with it):" \
      "sudo $pm install -y $pkg"
    return 0
  fi
  say "no C compiler found; installing $pkg with $pm${sudo:+ through sudo} (--no-system-packages skips this)"
  case "$pm" in
    apt-get)
      # A fresh image or container often has no package lists yet: update once when the first try fails.
      if ! run $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$pkg"; then
        run $sudo apt-get update && run $sudo env DEBIAN_FRONTEND=noninteractive \
          apt-get install -y --no-install-recommends "$pkg" || pm_failed=1
      fi ;;
    zypper) run $sudo zypper --non-interactive install "$pkg" || pm_failed=1 ;;
    *) run $sudo "$pm" install -y "$pkg" || pm_failed=1 ;;
  esac
  if [ "${pm_failed:-0}" = 1 ]; then
    warn "could not install $pkg with $pm. Install a C compiler before the first qix-serve: sudo $pm install -y $pkg"
  fi
}

# fetch URL FILE: download with curl or wget.
fetch() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    return 127
  fi
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    return 127
  fi
}

uv_release_url() {
  printf 'https://github.com/astral-sh/uv/releases/download/%s/%s.tar.gz' "$UV_VERSION" "$UV_ARCHIVE"
}

# The uv release archive, checked against UV_SHA256 before anything in it is unpacked or run. Replaces astral.sh's
# install.sh, which ran as a shell script with nothing checked.
uv_from_release() {
  uv_tgz="$TOOLS/$UV_ARCHIVE.tar.gz"
  if ! fetch "$(uv_release_url)" "$uv_tgz"; then
    rm -f "$uv_tgz"
    warn "could not download $(uv_release_url) (no curl or wget, or no network to github.com)"
    return 1
  fi
  if ! uv_got=$(sha256_of "$uv_tgz"); then
    rm -f "$uv_tgz"
    warn "no sha256sum or shasum to check the uv download; it was deleted unopened"
    return 1
  fi
  if [ "$uv_got" != "$UV_SHA256" ]; then
    rm -f "$uv_tgz"
    warn "the uv download's SHA-256 is $uv_got, not $UV_SHA256; it was deleted unopened"
    return 1
  fi
  rm -rf "$TOOLS/uv-unpack"
  uv_status=0
  mkdir -p "$TOOLS/uv-unpack" "$TOOLS/bin" &&
    tar -xzf "$uv_tgz" -C "$TOOLS/uv-unpack" &&
    mv -f "$TOOLS/uv-unpack/$UV_ARCHIVE/uv" "$TOOLS/uv-unpack/$UV_ARCHIVE/uvx" "$TOOLS/bin/" || uv_status=1
  rm -rf "$TOOLS/uv-unpack" "$uv_tgz"
  [ "$uv_status" = 0 ] && [ -x "$TOOLS/bin/uv" ]
}

ensure_uv() {
  if [ -x "$TOOLS/bin/uv" ]; then
    UV="$TOOLS/bin/uv"
    say "using uv already installed at $UV"
    return 0
  fi
  if [ -x "$TOOLS/uv-pip/bin/uv" ]; then
    UV="$TOOLS/uv-pip/bin/uv"
    say "using uv already installed at $UV"
    return 0
  fi
  say "installing uv $UV_VERSION into $TOOLS/bin"
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ fetch %s > %s/%s.tar.gz\n' "$(uv_release_url)" "$TOOLS" "$UV_ARCHIVE"
    printf '+ check its sha256 is %s, then unpack uv and uvx into %s/bin\n' "$UV_SHA256" "$TOOLS"
    UV="$TOOLS/bin/uv"
    return 0
  fi
  if uv_from_release; then
    UV="$TOOLS/bin/uv"
    return 0
  fi
  warn "uv $UV_VERSION was not installed from its release archive (see above); trying pip"
  if command -v python3 >/dev/null 2>&1 &&
     python3 -m pip install --quiet --disable-pip-version-check --target "$TOOLS/uv-pip" "uv==$UV_VERSION" </dev/null &&
     [ -x "$TOOLS/uv-pip/bin/uv" ]; then
    UV="$TOOLS/uv-pip/bin/uv"
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    UV=$(command -v uv)
    warn "using the uv already on PATH ($UV); its version may differ from $UV_VERSION"
    return 0
  fi
  die "could not install uv. Install curl (or wget) and rerun, or install uv yourself: https://docs.astral.sh/uv/"
}

make_env() {
  # The managed Python and uv's download cache stay inside the install, so --uninstall removes them too.
  UV_PYTHON_INSTALL_DIR="$TOOLS/python"
  UV_CACHE_DIR="$TOOLS/cache"
  export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR
  if [ -f "$PREFIX/pyvenv.cfg" ] && [ -x "$PREFIX/bin/python" ]; then
    say "reusing the environment at $PREFIX"
    return 0
  fi
  say "creating a Python $PYTHON_VERSION environment at $PREFIX"
  run "$UV" venv --quiet --python "$PYTHON_VERSION" --python-preference only-managed --allow-existing \
    --prompt qix "$PREFIX"
}

install_package() {
  if [ -n "$WHEEL" ]; then
    if [ "$DRY_RUN" = 0 ] && [ ! -f "$WHEEL" ]; then
      die "--wheel $WHEEL: no such file"
    fi
    set -- "$WHEEL" --reinstall-package "$PACKAGE"
    say "installing $WHEEL"
  elif [ -n "$VERSION" ]; then
    set -- "$PACKAGE==$VERSION"
    say "installing $PACKAGE $VERSION"
  else
    set -- "$PACKAGE" --upgrade-package "$PACKAGE"
    say "installing the newest $PACKAGE"
  fi
  if [ -n "$FIND_LINKS" ]; then
    set -- "$@" --find-links "$FIND_LINKS"
  fi
  if [ -n "$INDEX_URL" ]; then
    # uv searches an --extra-index-url before the --index-url, so PyPI comes first and the given index only
    # supplies what PyPI does not have (a test release of iturai-qix, for example).
    set -- "$@" --index-url "$INDEX_URL" --extra-index-url "$PYPI_SIMPLE"
  fi
  run "$UV" pip install --python "$PREFIX/bin/python" "$@"
  if [ "$DRY_RUN" = 0 ] && [ ! -x "$PREFIX/bin/qix-serve" ]; then
    die "the package installed no qix-serve in $PREFIX/bin; this is not a qix package"
  fi
}

# install_prebuilt_kernels: FlashInfer compiles its kernels with nvcc on first use unless its prebuilt JIT cache
# (flashinfer-jit-cache, the same version as flashinfer-python) is installed. With it, the driver alone is enough.
install_prebuilt_kernels() {
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ %s pip install --python %s --no-deps flashinfer-jit-cache==<flashinfer-python version> --index-url %s\n' \
      "$UV" "$PREFIX/bin/python" "$FLASHINFER_INDEX"
    return 0
  fi
  fi_version=$("$PREFIX/bin/python" -c \
    'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null) || fi_version=""
  if [ -z "$fi_version" ]; then
    say "this package does not use FlashInfer; no prebuilt kernels to install"
    return 0
  fi
  fi_version=${fi_version%%+*}
  say "installing FlashInfer's prebuilt kernels (flashinfer-jit-cache $fi_version)"
  if ! run "$UV" pip install --quiet --python "$PREFIX/bin/python" --no-deps "flashinfer-jit-cache==$fi_version" \
    --index-url "$FLASHINFER_INDEX"; then
    warn "could not install flashinfer-jit-cache $fi_version from $FLASHINFER_INDEX. qix then needs a CUDA toolkit" \
      "with nvcc on this machine to build its kernels; see $INSTALL_DOCS_URL"
  fi
}

# record KIND VALUE: remember one thing this script made, for --uninstall.
record() {
  line="$1 $2"
  if [ "$DRY_RUN" = 1 ]; then
    return 0
  fi
  if [ -f "$STATE/manifest" ] && grep -qxF "$line" "$STATE/manifest"; then
    return 0
  fi
  printf '%s\n' "$line" >>"$STATE/manifest"
}

recorded() {
  [ -f "$STATE/manifest" ] && grep -qxF "$1 $2" "$STATE/manifest"
}

# wrapper_text TARGET: a two-line command that runs TARGET. A symlink would not do: the package's qix-serve finds
# the program beside it from its own $0, which a symlink in another folder does not give.
wrapper_text() {
  printf '#!/bin/sh\n# Written by the qix installer; --uninstall removes it.\nexec "%s" "$@"\n' "$1"
}

# is_wrapper FILE TARGET: FILE is a command this script wrote to run TARGET.
is_wrapper() {
  [ -f "$1" ] && [ ! -L "$1" ] && grep -qxF "exec \"$2\" \"\$@\"" "$1"
}

# installed_command FILE TARGET: FILE runs TARGET, as a wrapper or as a link an earlier version of this script made.
installed_command() {
  is_wrapper "$1" "$2" || { [ -L "$1" ] && [ "$(readlink "$1")" = "$2" ]; }
}

link_commands() {
  run mkdir -p "$BIN_DIR"
  for cmd in $COMMANDS; do
    target="$PREFIX/bin/$cmd"
    dest="$BIN_DIR/$cmd"
    if [ "$DRY_RUN" = 0 ] && [ ! -x "$target" ]; then
      continue
    fi
    if [ -e "$dest" ] || [ -L "$dest" ]; then
      if ! installed_command "$dest" "$target"; then
        warn "$dest exists and was not made by this installer; left alone. Run $target directly."
        continue
      fi
      [ ! -L "$dest" ] || run rm -f "$dest"
    fi
    wrapper_text "$target" | write_file "$dest" 0755
    record command "$dest"
  done
  case ":${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *) warn "$BIN_DIR is not on your PATH. Add it: export PATH=\"$BIN_DIR:\$PATH\" (in ~/.profile to keep it)" ;;
  esac
}

nologin_shell() {
  for shell in /usr/sbin/nologin /sbin/nologin /usr/bin/false /bin/false; do
    if [ -x "$shell" ]; then
      printf '%s\n' "$shell"
      return 0
    fi
  done
  printf '/bin/false\n'
}

env_file_text() {
  cat <<EOF
# qix settings for the qix.service systemd unit: one KEY=value per line, no quotes needed.
# A flag in QIX_ARGS wins over the matching setting here. After an edit: systemctl restart qix
# Written by the qix installer. The installer never overwrites this file; --uninstall --purge removes it.

# Hugging Face repository id or local folder of the model to serve. The service does not start while it is empty.
QIX_MODEL=$MODEL

# Address and port the server listens on. 127.0.0.1 accepts connections from this machine only.
# qix has no authentication and no TLS: before setting 0.0.0.0, firewall the port so only trusted hosts reach it.
QIX_HOST=127.0.0.1
QIX_PORT=8000

# qix's cache folder (start-up cache under startup/, kernel caches beside it) and the Hugging Face download
# cache (model weights).
QIX_CACHE_DIR=$SERVICE_CACHE
HF_HOME=$SERVICE_HF

# Extra qix-serve flags, split the way a shell splits words (quotes group; nothing is expanded or globbed), for
# example: QIX_ARGS=--max-num-seqs 64
# systemd removes quotes when it reads this file, so to keep a space inside one value wrap the whole line in single
# quotes: QIX_ARGS='--plugin-config "/etc/qix/my plugins.json"'
QIX_ARGS=

# Token for gated or private Hugging Face models. Keep this file readable by root and the qix group only.
#HF_TOKEN=
EOF
}

# service_text: the program the unit runs. It passes the settings to qix-serve as flags, so it also works with a
# qix-serve that reads only flags; splits QIX_ARGS with shlex (shell quoting, no expansion, no globbing) and takes it
# off the environment, so a qix-serve that reads QIX_ARGS itself does not apply it twice; and sets
# TND_STARTUP_CACHE_DIR to $QIX_CACHE_DIR/startup, the folder qix-serve derives from QIX_CACHE_DIR itself, so a
# qix-serve older than that keeps the same layout.
service_text() {
  cat <<EOF
#!$PREFIX/bin/python
# Written by the qix installer for qix.service; a re-run rewrites it, --uninstall removes it.
import os
import shlex
import sys

env = os.environ
model = env.get("QIX_MODEL", "")
if not model:
    sys.stderr.write("qix: set QIX_MODEL in $ENV_PATH, then: systemctl restart qix\\n")
    sys.exit(78)
cache = env.get("QIX_CACHE_DIR") or "$SERVICE_CACHE"
env["QIX_CACHE_DIR"] = cache
env.setdefault("TND_STARTUP_CACHE_DIR", os.path.join(cache, "startup"))
serve = "$PREFIX/bin/qix-serve"
argv = [serve, "--model", model, "--host", env.get("QIX_HOST") or "127.0.0.1", "--port", env.get("QIX_PORT") or "8000"]
extra = shlex.split(env.pop("QIX_ARGS", ""))  # taken off the environment so qix-serve does not apply it again
os.execv(serve, argv + extra)
EOF
}

unit_text() {
  cat <<EOF
[Unit]
Description=qix LLM inference server
Documentation=$DOCS_URL
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$SERVICE_USER
Group=$SERVICE_USER
EnvironmentFile=$ENV_PATH
Environment=HOME=$SERVICE_HOME
WorkingDirectory=$SERVICE_HOME
ExecStart=$SERVICE_PROGRAM
Restart=on-failure
RestartSec=10
RestartPreventExitStatus=78
TimeoutStopSec=60
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF
}

systemd_running() {
  [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1
}

install_service() {
  say "installing the qix systemd service"
  if id "$SERVICE_USER" >/dev/null 2>&1; then
    say "user $SERVICE_USER exists"
  else
    command -v useradd >/dev/null 2>&1 || die "useradd is not installed; create a system user named $SERVICE_USER and rerun"
    run useradd --system --user-group --home-dir "$SERVICE_HOME" --create-home \
      --shell "$(nologin_shell)" --comment "$USER_COMMENT" "$SERVICE_USER"
    record user "$SERVICE_USER"
  fi
  if [ "$DRY_RUN" = 1 ] && ! id "$SERVICE_USER" >/dev/null 2>&1; then
    # The user does not exist yet in a dry run, so print the chown instead of running it.
    printf '+ install -d -m 0750 -o %s -g %s %s %s %s\n' "$SERVICE_USER" "$SERVICE_USER" "$SERVICE_HOME" \
      "$SERVICE_CACHE" "$SERVICE_HF"
  else
    run install -d -m 0750 -o "$SERVICE_USER" -g "$SERVICE_USER" "$SERVICE_HOME" "$SERVICE_CACHE" "$SERVICE_HF"
  fi
  record dir "$SERVICE_CACHE"
  record dir "$SERVICE_HF"
  run install -d -m 0755 "$ENV_DIR"
  if [ -e "$ENV_PATH" ]; then
    say "kept the existing $ENV_PATH"
  else
    env_file_text | write_file "$ENV_PATH" 0640
    run chown "root:$SERVICE_USER" "$ENV_PATH"
    record envfile "$ENV_PATH"
  fi
  service_text | write_file "$SERVICE_PROGRAM" 0755
  # A machine without systemd (a container, a minimal image) has no unit folder; make it so the write does not fail.
  run install -d -m 0755 "$(dirname "$UNIT_PATH")"
  unit_text | write_file "$UNIT_PATH" 0644
  record unit "$UNIT_PATH"
  if systemd_running; then
    run systemctl daemon-reload
    run systemctl enable qix.service
    if [ "$DRY_RUN" = 0 ] && grep -q '^QIX_MODEL=..*' "$ENV_PATH"; then
      run systemctl restart qix.service
      say "qix.service (re)started; follow it with: journalctl -u qix -f"
    else
      say "qix.service is enabled but not started: set QIX_MODEL in $ENV_PATH, then: systemctl start qix"
    fi
  else
    say "systemd is not running here (a container?): $UNIT_PATH is written but not enabled"
  fi
}

run_doctor() {
  [ "$NO_DOCTOR" = 0 ] || return 0
  doctor="$PREFIX/bin/qix-doctor"
  if [ "$DRY_RUN" = 1 ]; then
    printf '+ %s   (when the package has qix-doctor)\n' "$doctor"
    return 0
  fi
  if [ ! -x "$doctor" ]; then
    say "this qix version has no qix-doctor; skipped the machine check"
    return 0
  fi
  say "running qix-doctor"
  if ! "$doctor" </dev/null; then
    warn "qix-doctor found problems (listed above). qix is installed; fix them before serving."
  fi
}

summary() {
  if [ "$DRY_RUN" = 1 ]; then
    say "dry run: nothing was changed"
    return 0
  fi
  say "qix is installed in $PREFIX"
  if [ "$SERVICE" = 0 ]; then
    say "start a server: $BIN_DIR/qix-serve --model Qwen/Qwen2.5-7B-Instruct"
    say "it listens on 127.0.0.1:8000; read $DOCS_URL before exposing it to a network"
  fi
}

# remove_dir DIR: delete a folder this script made, refusing anything that looks like a system folder.
remove_dir() {
  case "$1" in
    ''|/|/usr|/usr/*bin|/usr/local|/opt|/home|/root|/etc|/var|/var/cache|/var/lib) die "refusing to delete $1" ;;
  esac
  if [ -n "${HOME:-}" ] && [ "$1" = "$HOME" ]; then
    die "refusing to delete $1"
  fi
  if [ -e "$1" ] || [ "$DRY_RUN" = 1 ]; then
    run rm -rf "$1"
  fi
}

# remove_command FILE: delete FILE when it runs a command of this install.
remove_command() {
  if installed_command "$1" "$PREFIX/bin/${1##*/}"; then
    run rm -f "$1"
  elif [ -L "$1" ] || [ -e "$1" ]; then
    warn "$1 was not made by this installer for $PREFIX; left alone"
  fi
}

# service_user_is_ours: the qix user exists and carries the comment this script gives it.
service_user_is_ours() {
  entry=$(getent passwd "$SERVICE_USER" 2>/dev/null || grep "^$SERVICE_USER:" /etc/passwd 2>/dev/null || true)
  [ -n "$entry" ] && [ "$(printf '%s' "$entry" | cut -d: -f5)" = "$USER_COMMENT" ]
}

uninstall() {
  if pkg=$(package_owner "$PREFIX"); then
    is_qix_package "$pkg" && package_stop "$PREFIX belongs to the system package $pkg; --uninstall removes only what this script installed."
    die "$PREFIX belongs to the system package $pkg; remove it with your package manager"
  fi
  # With the qix package installed, /etc/qix, /var/lib/qix and the qix user are the package's, and the unit in
  # /etc/systemd/system may be an override of the package's unit: --purge would delete the package's settings and
  # models, so it stops, and the unit is removed only when this script's manifest says it wrote it.
  has_package=0
  if qix_packages; then
    has_package=1
    if [ "$PURGE" = 1 ] && [ "$IS_ROOT" = 1 ]; then
      package_stop "--purge would delete the package's /etc/qix and /var/lib/qix; rerun without --purge."
    fi
  fi
  # Only a root uninstall, or one whose manifest names the unit, touches the system service.
  has_unit=0
  if [ -e "$UNIT_PATH" ] && { recorded unit "$UNIT_PATH" || { [ "$IS_ROOT" = 1 ] && [ "$has_package" = 0 ]; }; }; then
    has_unit=1
  fi
  if [ "$has_unit" = 1 ]; then
    if [ "$IS_ROOT" = 0 ] && [ "$DRY_RUN" = 0 ]; then
      die "$UNIT_PATH exists: run --uninstall as root to remove the service"
    fi
    if systemd_running; then
      run systemctl disable --now qix.service || true
    fi
    run rm -f "$UNIT_PATH"
    if systemd_running; then
      run systemctl daemon-reload
    fi
  fi
  for cmd in $COMMANDS; do
    if installed_command "$BIN_DIR/$cmd" "$PREFIX/bin/$cmd"; then
      run rm -f "$BIN_DIR/$cmd"
    fi
  done
  if [ -f "$STATE/manifest" ]; then
    while read -r kind value; do
      case "$kind" in
        command|link) remove_command "$value" ;;
      esac
    done <"$STATE/manifest"
  fi
  if recorded prefix owned; then
    remove_dir "$PREFIX"
  elif [ -e "$PREFIX" ]; then
    warn "$PREFIX holds no qix install made by this script; left alone"
  else
    say "no qix environment at $PREFIX"
  fi
  if [ "$PURGE" = 1 ]; then
    if [ "$IS_ROOT" = 1 ]; then
      remove_dir "$SERVICE_CACHE"
      remove_dir "$SERVICE_HF"
      remove_dir "$ENV_DIR"
      if service_user_is_ours; then
        run userdel "$SERVICE_USER"
        remove_dir "$SERVICE_HOME"
      fi
    else
      remove_dir "${QIX_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/qix}"
      remove_dir "${XDG_CACHE_HOME:-$HOME/.cache}/tnd/startup"
      say "kept the Hugging Face cache (${HF_HOME:-$HOME/.cache/huggingface}): other tools share it"
    fi
  elif [ "$IS_ROOT" = 1 ] && { [ -e "$SERVICE_CACHE" ] || [ -e "$SERVICE_HF" ] || [ -e "$ENV_PATH" ]; }; then
    say "kept $SERVICE_CACHE, $SERVICE_HF (downloaded models) and $ENV_PATH; --uninstall --purge removes them"
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "dry run: nothing was changed"
  else
    say "qix is uninstalled"
  fi
}

main() {
  set -eu
  umask 022
  defaults
  parse_args "$@"
  choose_layout
  if [ "$UNINSTALL" = 1 ]; then
    uninstall
    return 0
  fi
  # Before any check or write: the qix apt/dnf package already gives the commands and the unit this script makes.
  if qix_packages; then
    package_stop
  fi
  detect_platform
  detect_gpu
  [ "$DRY_RUN" = 0 ] || say "dry run: printing the actions, changing nothing"
  check_prefix
  run mkdir -p "$TOOLS" "$STATE"
  if [ "$DRY_RUN" = 0 ]; then
    # The prefix exists now: resolve it the way --uninstall will, so the commands name the same path.
    PREFIX=$(normalise_dir "$PREFIX")
    TOOLS="$PREFIX/.qix-tools"
    STATE="$PREFIX/.qix-install"
    SERVICE_PROGRAM="$STATE/qix-service"
  fi
  record prefix owned
  ensure_c_compiler
  ensure_uv
  make_env
  install_package
  install_prebuilt_kernels
  link_commands
  if [ "$SERVICE" = 1 ]; then
    install_service
  fi
  run_doctor
  summary
}

main "$@"

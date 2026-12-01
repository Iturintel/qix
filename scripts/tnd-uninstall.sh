#!/usr/bin/env bash
# =============================================================================
# tnd-uninstall.sh — TensorNativeDriver uninstaller
#
# Removes all installed TND components and optionally restarts the server.
#
# Usage:
#   ./tnd-uninstall.sh [OPTIONS]
#
# Options:
#   --prefix DIR       Install prefix to clean (default: /usr/local)
#   --venv DIR         Python venv to remove (default: ~/.venvs/tnd)
#   --no-venv          Don't remove the Python venv
#   --no-rc            Don't clean shell RC files
#   --no-restart       Don't restart the server after uninstall
#   --restart-cmd CMD  Custom restart command (default: sudo reboot)
#   --dry-run          Show what would be removed without actually removing
#   --yes              Skip confirmation prompt
#   --help             Show this help
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
PREFIX="/usr/local"
VENV_DIR="$HOME/.venvs/tnd"
REMOVE_VENV=true
MODIFY_RC=true
RESTART=true
RESTART_CMD=""
DRY_RUN=false
SKIP_CONFIRM=false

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
# Parse arguments
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)       PREFIX="$2"; shift 2 ;;
        --venv)         VENV_DIR="$2"; REMOVE_VENV=true; shift 2 ;;
        --no-venv)      REMOVE_VENV=false; shift ;;
        --no-rc)        MODIFY_RC=false; shift ;;
        --no-restart)   RESTART=false; shift ;;
        --restart-cmd)  RESTART_CMD="$2"; shift 2 ;;
        --dry-run)      DRY_RUN=true; shift ;;
        --yes|-y)       SKIP_CONFIRM=true; shift ;;
        --help|-h)
            sed -n '2,/^# =====/{ /^# =====/d; s/^# //; s/^#//; p; }' "$0"
            exit 0
            ;;
        *) die "Unknown option: $1 (use --help for usage)" ;;
    esac
done

# ---------------------------------------------------------------------------
# Detect platform
# ---------------------------------------------------------------------------
OS="$(uname -s)"
case "$OS" in
    Linux)  PLATFORM="linux" ;;
    Darwin) PLATFORM="macos" ;;
    *)      die "Unsupported OS: $OS" ;;
esac

# ---------------------------------------------------------------------------
# Determine shell RC file
# ---------------------------------------------------------------------------
SHELL_RC="$HOME/.bashrc"
if [ -n "${ZSH_VERSION:-}" ] || [ "$(basename "${SHELL:-}")" = "zsh" ]; then
    SHELL_RC="$HOME/.zshrc"
fi

# ---------------------------------------------------------------------------
# Build removal plan
# ---------------------------------------------------------------------------
echo ""
echo "========================================"
echo " TensorNativeDriver Uninstaller"
echo "========================================"
echo ""

ITEMS_TO_REMOVE=()

# Libraries
for lib in libtnd_paged_core.so libtnd_paged_core.dylib libtnd_paged_cuda.so; do
    if [ -f "${PREFIX}/lib/${lib}" ]; then
        ITEMS_TO_REMOVE+=("${PREFIX}/lib/${lib}")
    fi
done

# Headers
if [ -d "${PREFIX}/include/tnd" ]; then
    ITEMS_TO_REMOVE+=("${PREFIX}/include/tnd/")
fi

# Info file
if [ -f "${PREFIX}/tnd-info.txt" ]; then
    ITEMS_TO_REMOVE+=("${PREFIX}/tnd-info.txt")
fi

# Python site-packages
SITE_TND=""
SITE_TND="$(python3 -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null)/tnd" || true
if [ -n "$SITE_TND" ] && [ -d "$SITE_TND" ]; then
    ITEMS_TO_REMOVE+=("${SITE_TND}/")
fi

# DEB package (Linux)
DEB_INSTALLED=false
if [ "$PLATFORM" = "linux" ] && dpkg -l tensornativedriver &>/dev/null 2>&1; then
    DEB_INSTALLED=true
fi

# Python venv
VENV_EXISTS=false
if [ "$REMOVE_VENV" = true ] && [ -d "$VENV_DIR" ]; then
    VENV_EXISTS=true
fi

# ---------------------------------------------------------------------------
# Show removal plan
# ---------------------------------------------------------------------------
info "The following will be removed:"
echo ""

if [ "$DEB_INSTALLED" = true ]; then
    info "  [deb] tensornativedriver package"
fi

for item in "${ITEMS_TO_REMOVE[@]}"; do
    info "  [file] ${item}"
done

if [ "$VENV_EXISTS" = true ]; then
    info "  [venv] ${VENV_DIR}"
fi

if [ "$MODIFY_RC" = true ]; then
    if grep -q "TensorNativeDriver\|tnd" "$SHELL_RC" 2>/dev/null; then
        info "  [rc]   TND entries in ${SHELL_RC}"
    fi
fi

if [ "$RESTART" = true ]; then
    info "  [action] Server restart after uninstall"
fi

echo ""

if [ ${#ITEMS_TO_REMOVE[@]} -eq 0 ] && [ "$DEB_INSTALLED" = false ] && [ "$VENV_EXISTS" = false ]; then
    warn "Nothing found to remove."
    exit 0
fi

# ---------------------------------------------------------------------------
# Confirm
# ---------------------------------------------------------------------------
if [ "$DRY_RUN" = true ]; then
    info "Dry run — nothing will be removed."
    exit 0
fi

if [ "$SKIP_CONFIRM" = false ]; then
    echo -e "${YELLOW}Proceed with uninstall? [y/N]${NC} "
    read -r answer
    case "$answer" in
        [yY]|[yY][eE][sS]) ;;
        *) info "Aborted."; exit 0 ;;
    esac
fi

# ---------------------------------------------------------------------------
# Step 1: Remove DEB package (if installed)
# ---------------------------------------------------------------------------
if [ "$DEB_INSTALLED" = true ]; then
    info "Removing DEB package..."
    sudo dpkg --purge tensornativedriver
    ok "DEB package removed"
fi

# ---------------------------------------------------------------------------
# Step 2: Remove files
# ---------------------------------------------------------------------------
for item in "${ITEMS_TO_REMOVE[@]}"; do
    if [ -d "$item" ]; then
        info "Removing directory: ${item}"
        sudo rm -rf "$item"
        ok "Removed ${item}"
    elif [ -f "$item" ]; then
        info "Removing file: ${item}"
        sudo rm -f "$item"
        ok "Removed ${item}"
    fi
done

# Update library cache on Linux
if [ "$PLATFORM" = "linux" ]; then
    sudo ldconfig 2>/dev/null || true
fi

# ---------------------------------------------------------------------------
# Step 3: Remove Python venv
# ---------------------------------------------------------------------------
if [ "$VENV_EXISTS" = true ]; then
    info "Removing Python venv at ${VENV_DIR}..."
    rm -rf "$VENV_DIR"
    ok "Venv removed"
fi

# ---------------------------------------------------------------------------
# Step 4: Clean shell RC
# ---------------------------------------------------------------------------
if [ "$MODIFY_RC" = true ] && [ -f "$SHELL_RC" ]; then
    if grep -q "TensorNativeDriver\|PYTHONPATH.*tnd\|PYTHONPATH.*build" "$SHELL_RC" 2>/dev/null; then
        info "Cleaning TND entries from ${SHELL_RC}..."
        # Remove the comment line and the export line added by the installer
        sed -i.tnd-backup '/# TensorNativeDriver Python path/d' "$SHELL_RC"
        sed -i.tnd-backup '/PYTHONPATH.*tnd\|PYTHONPATH.*build.*tnd/d' "$SHELL_RC"
        # Clean up the backup
        rm -f "${SHELL_RC}.tnd-backup"
        ok "Shell RC cleaned"
    else
        ok "No TND entries found in ${SHELL_RC}"
    fi
fi

# ---------------------------------------------------------------------------
# Step 5: Verify removal
# ---------------------------------------------------------------------------
echo ""
info "Verifying removal..."

CLEAN=true

for lib in libtnd_paged_core.so libtnd_paged_cuda.so; do
    if [ -f "${PREFIX}/lib/${lib}" ]; then
        warn "  ${lib} still present at ${PREFIX}/lib"
        CLEAN=false
    fi
done

if python3 -c "from tnd import PagedAttentionEngine" 2>/dev/null; then
    warn "  Python module 'tnd' is still importable"
    CLEAN=false
fi

if [ "$CLEAN" = true ]; then
    ok "All TND components removed successfully"
fi

echo ""
echo "========================================"
ok "TensorNativeDriver uninstall complete!"
echo "========================================"
echo ""

# ---------------------------------------------------------------------------
# Step 6: Restart server
# ---------------------------------------------------------------------------
if [ "$RESTART" = true ]; then
    if [ -n "$RESTART_CMD" ]; then
        info "Restarting server with custom command: ${RESTART_CMD}"
        eval "$RESTART_CMD"
    else
        info "Restarting server..."
        if [ "$PLATFORM" = "linux" ]; then
            sudo reboot
        elif [ "$PLATFORM" = "macos" ]; then
            sudo shutdown -r now
        fi
    fi
fi

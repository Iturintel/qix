#!/usr/bin/env bash
#
# tnd-enable — activate the TND LD_PRELOAD allocator on this host.
#
# Two modes:
#   --system   Write the libtnd_preload.so path to /etc/ld.so.preload.
#              Affects EVERY process that links libc on this host.
#              Requires root. Use with care on hosts running unrelated
#              CUDA workloads.
#   --user     Print the LD_PRELOAD assignment to stdout for use in a
#              shell session. Does not modify any system file.
#
# It is opt-in rather than auto-installed because --system changes every
# process on the host (see above).

set -euo pipefail

readonly PRELOAD_LIB_DEFAULT="/usr/lib/x86_64-linux-gnu/libtnd_preload.so"
readonly PRELOAD_LIB_ARM64="/usr/lib/aarch64-linux-gnu/libtnd_preload.so"
readonly LD_PRELOAD_FILE="/etc/ld.so.preload"
readonly MARKER="# managed by tnd-enable"

usage() {
    cat <<EOF
Usage: $(basename "$0") --system | --user [--lib PATH]

  --system     Write the preload path to ${LD_PRELOAD_FILE} (root required).
  --user       Print the LD_PRELOAD line to stdout. Use:
                 eval "\$(tnd-enable --user)"
  --lib PATH   Override the path to libtnd_preload.so.
  -h, --help   Show this help.

The system-wide preload affects every process. Disable with:
  sudo tnd-disable --system

EOF
}

mode=""
lib_path=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --system) mode="system"; shift ;;
        --user)   mode="user";   shift ;;
        --lib)    lib_path="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "$mode" ]]; then
    usage
    exit 2
fi

# Resolve preload path. Caller override wins; otherwise probe Debian
# multiarch paths in order.
if [[ -z "$lib_path" ]]; then
    if [[ -f "$PRELOAD_LIB_DEFAULT" ]]; then
        lib_path="$PRELOAD_LIB_DEFAULT"
    elif [[ -f "$PRELOAD_LIB_ARM64" ]]; then
        lib_path="$PRELOAD_LIB_ARM64"
    else
        echo "tnd-enable: libtnd_preload.so not found in any standard location." >&2
        echo "tnd-enable: pass --lib PATH or install the tensor-native-driver package." >&2
        exit 1
    fi
fi

if [[ ! -f "$lib_path" ]]; then
    echo "tnd-enable: $lib_path does not exist." >&2
    exit 1
fi

case "$mode" in
    user)
        echo "export LD_PRELOAD=\"${lib_path}\${LD_PRELOAD:+:\$LD_PRELOAD}\""
        ;;
    system)
        if [[ "$(id -u)" -ne 0 ]]; then
            echo "tnd-enable --system requires root (writes ${LD_PRELOAD_FILE})." >&2
            exit 1
        fi
        # Idempotent: if the entry is already present, do nothing.
        if [[ -f "$LD_PRELOAD_FILE" ]] && grep -qxF "$lib_path" "$LD_PRELOAD_FILE"; then
            echo "tnd-enable: ${lib_path} already present in ${LD_PRELOAD_FILE}."
            exit 0
        fi
        # Append the path on its own line, with a managed-by marker just
        # above so a future tnd-disable can find and remove the right line
        # without touching operator-added entries.
        {
            [[ -f "$LD_PRELOAD_FILE" ]] && cat "$LD_PRELOAD_FILE"
            echo "$MARKER"
            echo "$lib_path"
        } >"${LD_PRELOAD_FILE}.tnd.tmp"
        mv "${LD_PRELOAD_FILE}.tnd.tmp" "$LD_PRELOAD_FILE"
        chmod 0644 "$LD_PRELOAD_FILE"
        ldconfig
        echo "tnd-enable: ${lib_path} added to ${LD_PRELOAD_FILE}."
        echo "tnd-enable: every NEW process on this host will route its CUDA"
        echo "tnd-enable: allocations through the TND pool. Existing processes"
        echo "tnd-enable: are unaffected until they restart."
        ;;
esac

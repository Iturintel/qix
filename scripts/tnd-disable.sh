#!/usr/bin/env bash
#
# tnd-disable — remove the TND LD_PRELOAD entry from this host.
#
# Inverse of tnd-enable. Removes the managed-by-tnd-enable lines from
# /etc/ld.so.preload (system mode) or prints the unset/restore line for
# the current shell (user mode).

set -euo pipefail

readonly LD_PRELOAD_FILE="/etc/ld.so.preload"
readonly MARKER="# managed by tnd-enable"

usage() {
    cat <<EOF
Usage: $(basename "$0") --system | --user

  --system   Remove the tnd-enable lines from ${LD_PRELOAD_FILE} (root).
  --user     Print 'unset LD_PRELOAD' to stdout. Use:
               eval "\$(tnd-disable --user)"
  -h, --help Show this help.

EOF
}

mode=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --system) mode="system"; shift ;;
        --user)   mode="user";   shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "$mode" ]]; then
    usage
    exit 2
fi

case "$mode" in
    user)
        echo "unset LD_PRELOAD"
        ;;
    system)
        if [[ "$(id -u)" -ne 0 ]]; then
            echo "tnd-disable --system requires root (modifies ${LD_PRELOAD_FILE})." >&2
            exit 1
        fi
        if [[ ! -f "$LD_PRELOAD_FILE" ]]; then
            echo "tnd-disable: ${LD_PRELOAD_FILE} does not exist; nothing to do."
            exit 0
        fi
        # Remove the marker line and every following line that names a
        # libtnd_preload.so path. Operator-added entries outside our
        # marker block are preserved. We use awk for precise control:
        #   * MARKER line drops itself + the next line (the .so path).
        #   * Any other line is kept verbatim.
        awk -v marker="$MARKER" '
            $0 == marker { skip = 1; next }
            skip == 1    { skip = 0; next }
            { print }
        ' "$LD_PRELOAD_FILE" >"${LD_PRELOAD_FILE}.tnd.tmp"
        # If the result is empty, remove the file entirely — leaving an
        # empty /etc/ld.so.preload is a footgun (some loaders treat it as
        # invalid).
        if [[ ! -s "${LD_PRELOAD_FILE}.tnd.tmp" ]]; then
            rm -f "${LD_PRELOAD_FILE}.tnd.tmp"
            rm -f "$LD_PRELOAD_FILE"
            echo "tnd-disable: removed ${LD_PRELOAD_FILE} (no other entries)."
        else
            mv "${LD_PRELOAD_FILE}.tnd.tmp" "$LD_PRELOAD_FILE"
            chmod 0644 "$LD_PRELOAD_FILE"
            echo "tnd-disable: removed tnd-managed entries from ${LD_PRELOAD_FILE}."
        fi
        ldconfig
        echo "tnd-disable: new processes will use native libcuda allocator."
        echo "tnd-disable: existing processes are unaffected until they restart."
        ;;
esac

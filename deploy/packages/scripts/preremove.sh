#!/bin/sh
# qix package: before removal. One script for both formats:
#   deb: $1 = remove, upgrade, deconfigure or failed-upgrade
#   rpm: $1 = how many qix packages stay installed after this step (0 removal, 1 or more upgrade)
# On an upgrade it does nothing: the service keeps running and the new postinstall restarts it.
set -e

case "${1:-}" in
    remove|0) ;;
    *) exit 0 ;;
esac

if command -v systemctl >/dev/null 2>&1; then
    systemctl --no-reload disable qix.service >/dev/null 2>&1 || true
    if [ -d /run/systemd/system ]; then
        systemctl stop qix.service >/dev/null 2>&1 || true
    fi
fi

# The links postinstall made, only while they still point into the bundle.
for cmd in qix qix-doctor; do
    link="/usr/bin/$cmd"
    if [ -L "$link" ]; then
        case "$(readlink "$link")" in
            /opt/qix/*) rm -f "$link" ;;
        esac
    fi
done

# Bytecode Python wrote at run time (a run as root can write it). The package does not ship these files, so without
# this step the package manager would leave /opt/qix behind, non-empty.
if [ -d /opt/qix ]; then
    find /opt/qix -depth -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
fi
exit 0

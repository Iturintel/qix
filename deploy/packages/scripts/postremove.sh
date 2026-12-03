#!/bin/sh
# qix package: after removal. One script for both formats:
#   deb: $1 = remove, purge, upgrade, failed-upgrade, abort-install, abort-upgrade or disappear
#   rpm: $1 = how many qix packages stay installed (0 removal, 1 or more upgrade)
# It keeps /var/lib/qix (downloaded models, possibly hundreds of GB) and the qix user. `apt purge qix` also deletes
# the cache in /var/lib/qix/qix; dpkg deletes /etc/qix/qix.env itself on a purge. rpm has no purge.
set -e

if [ -d /run/systemd/system ]; then
    systemctl daemon-reload >/dev/null 2>&1 || true
fi

if [ "${1:-}" = purge ]; then
    rm -rf /var/lib/qix/qix
fi
exit 0

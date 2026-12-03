#!/bin/sh
# qix package: after install or upgrade. One script for both formats:
#   deb: $1 = configure, $2 = the version replaced (empty on a first install)
#   rpm: $1 = how many qix packages are installed after this step (1 install, 2 or more upgrade)
# It never enables or starts qix.service. On an upgrade it restarts the service only if it is already running.
set -e

upgrade=0
case "${1:-}" in
    configure) [ -n "${2:-}" ] && upgrade=1 ;;
    1) ;;
    [0-9]*) upgrade=1 ;;
esac

# The service account: a system user with no login shell, home /var/lib/qix.
if ! getent group qix >/dev/null 2>&1; then
    groupadd --system qix
fi
if ! getent passwd qix >/dev/null 2>&1; then
    nologin=/usr/sbin/nologin
    [ -x "$nologin" ] || nologin=/sbin/nologin
    useradd --system --gid qix --home-dir /var/lib/qix --no-create-home --shell "$nologin" \
        --comment "qix inference server" qix
fi
# systemd creates /var/lib/qix too (StateDirectory=); it is made here for a run without systemd. It holds the models
# (huggingface/) and the cache (qix/).
install -d -o qix -g qix -m 0750 /var/lib/qix /var/lib/qix/qix

# Commands the bundle may carry beyond qix-serve. Linked only when present and when nothing else owns the name.
for cmd in qix qix-doctor; do
    target="/opt/qix/venv/bin/$cmd"
    link="/usr/bin/$cmd"
    if [ -x "$target" ] && [ ! -e "$link" ] && [ ! -L "$link" ]; then
        ln -s "$target" "$link"
    fi
done

if [ -d /run/systemd/system ]; then
    systemctl daemon-reload >/dev/null 2>&1 || true
    if [ "$upgrade" = 1 ]; then
        systemctl try-restart qix.service >/dev/null 2>&1 || true
    fi
fi

if [ "$upgrade" = 0 ]; then
    cat <<'EOF'
qix is installed. The service is not started.
  Run once:        qix-serve --model Qwen/Qwen2.5-7B-Instruct
  As a service:    set QIX_MODEL in /etc/qix/qix.env, then: sudo systemctl enable --now qix
qix needs the NVIDIA driver (nvidia-smi must work); the package does not install it.
EOF
    if [ ! -d /opt/qix/venv/lib/python3.12/site-packages/flashinfer_jit_cache ]; then
        cat <<'EOF'
This release has no FlashInfer prebuilt kernels (qix-flashinfer-cu12), so qix needs a CUDA toolkit with nvcc
to compile them at the first start.
EOF
    fi
fi
exit 0

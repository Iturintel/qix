#!/bin/sh
# Build-time provisioner for a qix cloud image. Packer (deploy/cloud-images/qix.pkr.hcl) copies this folder to
# /tmp/qix-image and runs this script as root. It needs no GPU: the base image already holds the NVIDIA driver.
#
#   QIX_IMAGE  container image to pre-pull, e.g. ghcr.io/iturintel/qix:0.1.3-cu12 (required)
#   QIX_CLOUD  aws | google | azure: which metadata service qix-firstboot asks at boot (required)
set -eu

: "${QIX_IMAGE:?set QIX_IMAGE}"
: "${QIX_CLOUD:?set QIX_CLOUD}"
SRC=$(dirname "$0")
export DEBIAN_FRONTEND=noninteractive
APT="apt-get -o DPkg::Lock::Timeout=600 -y -q"

log() { printf '[qix-image] %s\n' "$*"; }

# The base image may still be finishing its own first boot (cloud-init, unattended upgrades).
if command -v cloud-init >/dev/null 2>&1; then
    cloud-init status --wait >/dev/null 2>&1 || true
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    log "WARNING: nvidia-smi is missing; the base image should carry the NVIDIA driver"
fi

need_update=1
apt_update() { [ "$need_update" = 0 ] || { $APT update; need_update=0; }; }

for tool in curl gpg; do
    command -v "$tool" >/dev/null 2>&1 || { apt_update; $APT install curl gnupg ca-certificates; break; }
done

if command -v docker >/dev/null 2>&1; then
    log "docker present: $(docker --version)"
else
    log "installing docker (Ubuntu docker.io)"
    apt_update
    $APT install docker.io
fi
systemctl enable --now docker

if command -v nvidia-ctk >/dev/null 2>&1; then
    log "nvidia-container-toolkit present: $(nvidia-ctk --version | head -n 1)"
else
    log "installing nvidia-container-toolkit (NVIDIA apt repository)"
    keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --batch --yes --dearmor -o "$keyring"
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
        sed "s#deb https://#deb [signed-by=$keyring] https://#g" >/etc/apt/sources.list.d/nvidia-container-toolkit.list
    need_update=1
    apt_update
    $APT install nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

log "pulling $QIX_IMAGE"
docker pull "$QIX_IMAGE"

install -d -m 0755 /etc/qix
# /var/lib/qix is /cache in the container, which runs as uid 1000 and exits (73) when it cannot write there.
install -d -m 0755 -o 1000 -g 1000 /var/lib/qix /var/lib/qix/qix /var/lib/qix/huggingface
install -m 0755 "$SRC/qix-firstboot" /usr/local/sbin/qix-firstboot
for unit in qix-firstboot.service qix.service qix-ready.service; do
    install -m 0644 "$SRC/$unit" "/etc/systemd/system/$unit"
done
printf 'QIX_IMAGE=%s\n' "$QIX_IMAGE" >/etc/qix/image.env
printf '%s\n' "$QIX_CLOUD" >/etc/qix/cloud
# No settings are baked in: each instance brings its own through user-data.
rm -f /etc/qix/qix.env
install -d /usr/local/share/doc/qix
install -m 0644 "$SRC/README.txt" /usr/local/share/doc/qix/README.txt

systemctl daemon-reload
systemctl enable qix-firstboot.service qix.service qix-ready.service
log "done: qix starts at boot from user-data (see /usr/local/share/doc/qix/README.txt)"

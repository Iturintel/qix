#!/usr/bin/env bash
# Check the qix packaging end to end, without a GPU and without torch:
#   1. build a fake bundle (build-bundle.sh --fake) into ./build/qix and split it (split-bundle.py) into qix and the
#      runtime packages, as a release does
#   2. pack each part with nfpm into a .deb and an .rpm in ./dist
#   3. install the .debs in ubuntu:24.04 and the .rpms in rockylinux:9 (docker, linux/amd64) and check: qix alone is
#      refused (it depends on the runtime packages), qix-serve --help through /usr/bin/qix-serve, the qix user, the
#      unit, the settings file kept on reinstall, and a clean removal.
#
#   deploy/packages/smoke-test.sh                  # all three steps
#   deploy/packages/smoke-test.sh --pack-only      # steps 1 and 2 (no docker needed when nfpm is installed)
#   deploy/packages/smoke-test.sh --install-only   # step 3, on packages already in ./dist (the release workflow)
#
# nfpm: the `nfpm` on PATH, else the goreleaser/nfpm docker image. Settings: NFPM_IMAGE, QIX_VERSION (default 0.0.0).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
mode=${1:-all}
nfpm_image=${NFPM_IMAGE:-goreleaser/nfpm:v2.49.0}
export QIX_VERSION=${QIX_VERSION:-0.0.0}
export QIX_PRERELEASE=${QIX_PRERELEASE:-}

say() { echo "smoke-test: $*"; }

pack() {
    rm -rf build dist
    mkdir -p build dist
    ./build-bundle.sh --fake "$here/build/qix"
    python3 -I ./split-bundle.py "$here/build"
    for config in build/*.nfpm.yaml; do
        for packager in deb rpm; do
            if command -v nfpm >/dev/null 2>&1; then
                nfpm pkg --packager "$packager" --config "$config" --target dist/
            else
                docker run --rm -e QIX_VERSION -e QIX_PRERELEASE -v "$here:/work" -w /work "$nfpm_image" \
                    pkg --packager "$packager" --config "$config" --target dist/
            fi
        done
    done
    ls -l dist/
}

# The checks inside each container. $1 is the package manager family: deb or rpm.
# shellcheck disable=SC2016  # expanded inside the container, not here
in_container_checks='
set -eu
fam=$1
base=$(ls /dist/qix[_-][0-9]*."$fam")
if [ "$fam" = deb ]; then
    if dpkg -i "$base" >/dev/null 2>&1; then echo "qix installed without its runtime packages"; exit 1; fi
    dpkg -r qix >/dev/null 2>&1 || true
    # apt, not dpkg: it fetches the system dependencies (gcc, libc6-dev), with recommends off as in most images.
    apt-get update -qq >/dev/null
    apt-get install -y -qq --no-install-recommends /dist/*.deb >/dev/null
else
    if rpm -i "$base" >/dev/null 2>&1; then echo "qix installed without its runtime packages"; exit 1; fi
    dnf install -y -q /dist/*.rpm >/dev/null
fi
# The compiler the dependencies brought builds C against the libc headers into a shared object, as Triton does. (The
# stand-in bundle has no real Python, so Python.h is not part of this check; the real bundle carries it.)
printf "#include <stdio.h>\n#include <dlfcn.h>\nint f(void) { return 0; }\n" > /tmp/launcher.c
gcc -shared -fPIC /tmp/launcher.c -o /tmp/launcher.so
test "$(readlink /usr/bin/qix-serve)" = /opt/qix/bin/qix-serve
qix-serve --help | grep -q "usage: qix-serve"
id qix
test -f /usr/lib/systemd/system/qix.service
test "$(stat -c %a /etc/qix/qix.env)" = 600
test -L /opt/qix/venv/bin/python3
test "$(readlink /opt/qix/venv/bin/python3)" = /opt/qix/python/bin/python3.12
# Each runtime package put its files into the same tree.
test -f /opt/qix/venv/lib/python3.12/site-packages/torch/__init__.py
test -f /opt/qix/venv/lib/python3.12/site-packages/nvidia/cudnn/lib/libcudnn.so.9
test -f /opt/qix/venv/lib/python3.12/site-packages/flashinfer_jit_cache/__init__.py
# An edited settings file survives a reinstall of the same package.
echo "QIX_MODEL=kept/by-reinstall" >> /etc/qix/qix.env
if [ "$fam" = deb ]; then dpkg -i "$base"; else rpm -U --replacepkgs "$base"; fi
grep -q "kept/by-reinstall" /etc/qix/qix.env
runtime=$(grep "^PACKAGES=" /opt/qix/BUNDLE | cut -d= -f2 | sed "s/^qix //")
if [ "$fam" = deb ]; then dpkg -r qix $runtime; else rpm -e qix $runtime; fi
test ! -e /usr/bin/qix-serve
test ! -e /opt/qix
if [ "$fam" = deb ]; then
    test -f /etc/qix/qix.env   # a removed (not purged) package keeps its conffile
    dpkg -P qix
    test ! -e /etc/qix/qix.env
else
    # rpm keeps an edited %config(noreplace) file as .rpmsave and deletes an unedited one.
    test ! -e /etc/qix/qix.env
    test -f /etc/qix/qix.env.rpmsave
fi
echo "smoke-test: $fam install, reinstall and removal passed"
'

install_checks() {
    ls dist/*.deb dist/*.rpm >/dev/null
    say "install the .deb in ubuntu:24.04"
    docker run --rm --platform linux/amd64 -v "$here/dist:/dist:ro" ubuntu:24.04 sh -c "$in_container_checks" sh deb
    say "install the .rpm in rockylinux:9"
    docker run --rm --platform linux/amd64 -v "$here/dist:/dist:ro" rockylinux:9 sh -c "$in_container_checks" sh rpm
}

case "$mode" in
    all) pack; install_checks ;;
    --pack-only) pack ;;
    --install-only) install_checks ;;
    *) echo "usage: smoke-test.sh [--pack-only|--install-only]" >&2; exit 2 ;;
esac
say "passed"

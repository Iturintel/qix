#!/usr/bin/env bash
# Build the self-contained qix tree that the Linux package installs at /opt/qix.
#
#   deploy/packages/build-bundle.sh WHEEL [PREFIX]     # PREFIX defaults to /opt/qix
#   deploy/packages/build-bundle.sh --fake PREFIX      # a tiny stand-in tree, to test the packaging without torch
#
# WHEEL is a CUDA wheel of qix (iturai_qix-<version>-cp312-cp312-manylinux_2_28_x86_64.whl). The script writes:
#   PREFIX/python/   a standalone CPython from python-build-standalone, installed by `uv python install`
#   PREFIX/venv/     a venv on that Python, holding the exact torch the wheel requires, then the wheel itself, then
#                    FlashInfer's prebuilt JIT kernels (flashinfer-jit-cache) at the installed flashinfer-python version,
#                    never 0.7 or later (jit-cache-version.py)
#   PREFIX/BUNDLE    one KEY=value line each for the Python, torch, FlashInfer, kernel cache and qix versions
#
# The bundle is too big for one package: split-bundle.py then divides it into the qix package and the runtime
# packages (docs/user/linux-packages.md, "Why several files").
#
# Build at the path the package installs to. A venv records its interpreter's absolute path (venv/bin/python links
# to PREFIX/python/...), so a tree built in one place does not run from another. The release workflow builds at
# /opt/qix on the runner; nfpm.yaml then packs /opt/qix.
#
# Needs: uv (https://docs.astral.sh/uv/) and network access to PyPI and the torch index. No system Python is used.
# Settings: QIX_PYTHON (default 3.12; must match the wheel's cpXY tag), QIX_TORCH_INDEX (default the CUDA 12.8
# torch index, the one the release wheels are built against; torch and its nvidia-* wheels come from this index
# only), QIX_FLASHINFER_INDEX (default https://flashinfer.ai/whl/cu128, where flashinfer-jit-cache is published).
set -euo pipefail

die() { echo "build-bundle: $*" >&2; exit 1; }

fake=0
if [ "${1:-}" = --fake ]; then
    fake=1
    shift
fi
if [ "$fake" = 1 ]; then
    [ $# -eq 1 ] || die "usage: build-bundle.sh --fake PREFIX"
    wheel=""
    prefix=$1
else
    [ $# -ge 1 ] && [ $# -le 2 ] || die "usage: build-bundle.sh WHEEL [PREFIX]"
    wheel=$1
    prefix=${2:-/opt/qix}
    [ -f "$wheel" ] || die "no wheel at $wheel"
    case "$(basename "$wheel")" in
        *.whl) ;;
        *) die "$wheel is not a wheel file" ;;
    esac
    wheel=$(cd "$(dirname "$wheel")" && pwd)/$(basename "$wheel")
fi
case "$prefix" in
    /*) ;;
    *) die "PREFIX must be an absolute path, got $prefix" ;;
esac
if [ -e "$prefix" ] && [ -n "$(ls -A "$prefix" 2>/dev/null)" ]; then
    die "$prefix is not empty; the bundle is built into an empty directory"
fi
mkdir -p "$prefix"

if [ "$fake" = 1 ]; then
    # The same layout as a real bundle, with shell scripts in place of Python: enough for nfpm to pack and for a
    # test install to run `qix-serve --help` through /usr/bin/qix-serve and /opt/qix/bin/qix-serve.
    mkdir -p "$prefix/python/bin" "$prefix/venv/bin"
    printf '#!/bin/sh\necho "fake python $*"\n' > "$prefix/python/bin/python3.12"
    chmod 755 "$prefix/python/bin/python3.12"
    # An absolute link, as uv writes it, to check the package keeps links as links.
    ln -s /opt/qix/python/bin/python3.12 "$prefix/venv/bin/python3"
    cat > "$prefix/venv/bin/qix-serve" <<'EOF'
#!/bin/sh
case "${1:-}" in
    -h|--help) echo "usage: qix-serve --model MODEL [--host HOST] [--port PORT] (fake bundle)"; exit 0 ;;
esac
echo "qix-serve (fake bundle) $*"
EOF
    chmod 755 "$prefix/venv/bin/qix-serve"
    # Stand-in distributions, so split-bundle.py has something to move: torch and cuDNN share nvidia/__init__.py,
    # as the real nvidia-* wheels may, and a qix-only dependency stays in the qix package.
    site="$prefix/venv/lib/python3.12/site-packages"
    fake_dist() {  # NAME DIST_DIR FILE...
        local name=$1 dir=$2.dist-info f
        local info="$site/$dir"
        shift 2
        mkdir -p "$info"
        printf 'Metadata-Version: 2.1\nName: %s\nVersion: 0.0.0\n' "$name" > "$info/METADATA"
        : > "$info/RECORD"
        for f in "$@"; do
            mkdir -p "$(dirname "$site/$f")"
            echo "fake $name" > "$site/$f"
            echo "$f,," >> "$info/RECORD"
        done
        echo "$dir/METADATA,," >> "$site/$dir/RECORD"
    }
    fake_dist torch torch-0.0.0 torch/__init__.py nvidia/__init__.py
    fake_dist nvidia-cudnn-cu12 nvidia_cudnn_cu12-0.0.0 nvidia/__init__.py nvidia/cudnn/lib/libcudnn.so.9
    fake_dist nvidia-nccl-cu12 nvidia_nccl_cu12-0.0.0 nvidia/nccl/lib/libnccl.so.2
    fake_dist flashinfer-jit-cache flashinfer_jit_cache-0.0.0 flashinfer_jit_cache/__init__.py
    fake_dist requests requests-0.0.0 requests/__init__.py
    printf 'PYTHON=fake\nTORCH=fake\nFLASHINFER=fake\nFLASHINFER_JIT_CACHE=fake\nQIX=fake\n' > "$prefix/BUNDLE"
    echo "build-bundle: fake bundle at $prefix"
    exit 0
fi

command -v uv >/dev/null 2>&1 || die "uv is not installed (https://docs.astral.sh/uv/getting-started/installation/)"
py_version=${QIX_PYTHON:-3.12}
torch_index=${QIX_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
flashinfer_index=${QIX_FLASHINFER_INDEX:-https://flashinfer.ai/whl/cu128}

# Keep uv away from the builder's own settings, caches of other Pythons and ~/.local/bin.
export UV_PYTHON_INSTALL_DIR="$prefix/python"
export UV_NO_CONFIG=1
unset UV_PYTHON VIRTUAL_ENV PYTHONHOME PYTHONPATH

echo "build-bundle: 1/6 standalone Python $py_version into $prefix/python"
no_bin=()
if uv python install --help 2>/dev/null | grep -q -- '--no-bin'; then
    no_bin=(--no-bin)
fi
uv python install ${no_bin[@]+"${no_bin[@]}"} "$py_version"
python=$(uv python find --python-preference only-managed "$py_version")
case "$python" in
    "$prefix"/*) ;;
    *) die "uv found $python, which is outside $prefix" ;;
esac

echo "build-bundle: 2/6 venv at $prefix/venv"
uv venv --python "$python" "$prefix/venv"
vpy="$prefix/venv/bin/python"

echo "build-bundle: 3/6 read the torch the wheel requires"
torch=$("$vpy" -I - "$wheel" <<'EOF'
import re, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
    text = z.read(meta).decode()
pins = [m.group(1) for m in re.finditer(r"^Requires-Dist: torch\s*\(?==\s*([^\s;,)]+)", text, re.M)]
if len(pins) != 1:
    sys.exit("the wheel must require exactly one torch==X; found: %r" % pins)
print(pins[0])
EOF
) || die "cannot read a torch==X requirement from $wheel; a host-only wheel cannot make a GPU bundle"
echo "build-bundle:     torch==$torch from $torch_index"

echo "build-bundle: 4/6 torch==$torch from $torch_index only, then the wheel"
# The torch index alone. Given a second index (--extra-index-url pypi.org), uv prefers that one and installs PyPI's
# torch, so the index setting would do nothing. download.pytorch.org also carries torch's nvidia-* and other
# dependencies.
uv pip install --python "$vpy" --no-cache --index-url "$torch_index" "torch==$torch"
uv pip install --python "$vpy" --no-cache "$wheel"

echo "build-bundle: 5/6 FlashInfer's prebuilt kernels (flashinfer-jit-cache) from $flashinfer_index"
# With them FlashInfer loads its kernels instead of compiling them with nvcc at warm-up, so the packages run with
# the NVIDIA driver only. The kernel cache must be the same version as flashinfer-python.
fi_version=$("$vpy" -I -c 'import importlib.metadata as m; print(m.version("flashinfer-python"))' 2>/dev/null || true)
# jit-cache-version.py holds the ceiling: no FlashInfer 0.7 or later goes in a bundle until a GPU run measures it
#. A wheel without the cap (PyPI iturai-qix 0.1.0)
# installs 0.7.x; that version is treated like one with no kernel cache, so the fallback below replaces it.
pick="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/jit-cache-version.py"
jit_cache=none
if [ -z "$fi_version" ]; then
    echo "build-bundle:     the wheel installed no flashinfer-python; no kernel cache"
elif "$vpy" -I "$pick" allowed "$fi_version" \
    && uv pip install --python "$vpy" --no-cache --no-deps --index-url "$flashinfer_index" \
        "flashinfer-jit-cache==$fi_version"; then
    jit_cache=$fi_version
else
    # The index often trails flashinfer-python (2026-12-03: PyPI has 0.7.6, the cu128 index stops at 0.6.17). Take
    # the newest final release below 0.7 the index has, install flashinfer-python at that version too, and keep the
    # pair only if every requirement in the venv still holds (a current wheel asks for flashinfer-python>=0.6.13,<0.6.18).
    alt=$("$vpy" -I "$pick" newest "$flashinfer_index/flashinfer-jit-cache/" || true)
    if [ -n "$alt" ] \
        && uv pip install --python "$vpy" --no-cache "flashinfer-python==$alt" \
        && uv pip install --python "$vpy" --no-cache --no-deps --index-url "$flashinfer_index" \
            "flashinfer-jit-cache==$alt" \
        && uv pip check --python "$vpy"; then
        echo "build-bundle:     no kernel cache for flashinfer-python $fi_version; using $alt for both"
        jit_cache=$alt
        fi_version=$alt
    elif ! "$vpy" -I "$pick" allowed "$fi_version"; then
        die "the wheel installed flashinfer-python $fi_version and the index has no kernel cache below 0.7 to replace it; FlashInfer 0.7 is not supported yet. Build from a wheel that caps it (iturai-qix 0.1.1 or newer)"
    else
        echo "build-bundle:     WARNING: no flashinfer-jit-cache matches flashinfer-python $fi_version." >&2
        echo "build-bundle:     The packages will need a CUDA toolkit with nvcc on the machine that runs qix." >&2
        uv pip uninstall --python "$vpy" flashinfer-jit-cache >/dev/null 2>&1 || true
        uv pip install --python "$vpy" --no-cache "flashinfer-python==$fi_version"
    fi
fi

echo "build-bundle: 6/6 check the venv"
"$vpy" -I - "$torch" "$torch_index" <<'EOF'
import importlib.metadata as md, re, sys
want, index = sys.argv[1], sys.argv[2]
got = md.version("torch")
if got.split("+")[0] != want.split("+")[0]:
    sys.exit(f"torch {got} was installed, the wheel requires {want}")
# A cuXYZ (or cpu) index serves torch with that local version; anything else came from another index.
tag = re.search(r"/(cu\d+|cpu)/?$", index)
if tag and not got.endswith("+" + tag.group(1)):
    sys.exit(f"torch {got} was installed, but {index} serves {want}+{tag.group(1)}: torch came from another index")
EOF
[ -x "$prefix/venv/bin/qix-serve" ] || [ -x "$prefix/venv/bin/tnd-serve" ] \
    || die "the wheel installed neither qix-serve nor tnd-serve into $prefix/venv/bin"
qix_version=$("$vpy" -I -c 'import importlib.metadata as m; print(m.version("iturai-qix"))' 2>/dev/null \
    || "$vpy" -I -c 'import importlib.metadata as m; print(m.version("iturai-qix"))')
{
    echo "PYTHON=$("$vpy" -I -c 'import platform; print(platform.python_version())')"
    echo "TORCH=$("$vpy" -I -c 'import importlib.metadata as m; print(m.version("torch"))')"
    echo "FLASHINFER=${fi_version:-none}"
    echo "FLASHINFER_JIT_CACHE=$jit_cache"
    echo "QIX=$qix_version"
} > "$prefix/BUNDLE"
du -sh "$prefix" | sed 's/^/build-bundle: size /'
echo "build-bundle: done: $prefix"

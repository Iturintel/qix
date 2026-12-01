#!/usr/bin/env bash
# Assert that a built libtnd_paged_cuda.so actually carries an sm_90a cubin.
#
# WHY. Hopper WGMMA is architecture-conditional: nvcc emits it only for
# compute_90a/sm_90a, never for plain sm_90. Until the CMake arch contract
# learned to express the suffix, no shipped artifact could contain a WGMMA
# cubin at all -- which is why csrc/quant/fp8_gemm_sm90.cu had never been
# compiled and an Sm80 INT8 kernel was still the best thing available on H100.
#
# A build that silently produces no sm_90a image looks identical to a working
# one until a benchmark quietly runs the fallback and publishes a number. This
# gate is the difference between "the kernel is off" and "the kernel is off and
# nobody noticed" -- the same class of defect as the VOID H100 vllm_accel +3%.
#
# INV-010: a MISSING TOOL must never read as a MISSING SYMBOL. Every probe is
# `command -v`-guarded, and no-tooling exits 0 with a warning while a genuinely
# absent cubin exits 1.
#
# CALLED FOR sm_100a TOO. The Blackwell probe leg
# (.github/workflows/build-package-release.yml::build-fp8-sm100-probe) reuses this
# script with ARCH=sm_100a, because the claim is identical in shape: tcgen05 is
# architecture-conditional and is not emitted for plain sm_100 any more than
# WGMMA is for plain sm_90. The arch-specific parts -- the fallback symbol and
# the failure text -- are therefore DERIVED from $ARCH rather than hardcoded to
# Hopper, so a sm_100a failure does not print advice about WGMMA.
#
# STRICT MODE, FOR ONE OBJECT FILE: TND_VERIFY_ONLY=1. Since 2026-11-13 both FP8
# TMA TUs build in their own directory scope (csrc/quant/sm90/, csrc/quant/sm100/),
# which REPLACES Torch's -gencode set instead of appending to it. So each object
# must carry exactly one cubin, its own. With TND_VERIFY_ONLY=1 any other cubin
# in the file fails the check. Use it on a TU's .o only: a linked .so carries
# every arch of the build by design.
#
# Usage: cmake/verify-sm90a-cubin.sh <path/to/.so|.o> [arch] [symbol]
#        TND_VERIFY_ONLY=1 cmake/verify-sm90a-cubin.sh <path/to/.o> [arch]
set -euo pipefail

SO="${1:-}"
ARCH="${2:-sm_90a}"

# The op symbol that proves this TU linked, per arch. Overridable as $3.
case "$ARCH" in
    sm_90a)  _DEFAULT_SYM="fp8_w8a8_linear_sm90";  _FEATURE="Hopper WGMMA" ;;
    sm_100a) _DEFAULT_SYM="fp8_w8a8_linear_sm100"; _FEATURE="Blackwell tcgen05" ;;
    *)       _DEFAULT_SYM="";                      _FEATURE="the architecture-conditional instructions" ;;
esac
SYM="${3:-$_DEFAULT_SYM}"

if [ -z "$SO" ]; then
    echo "usage: $0 <path/to/.so|.o> [arch, default sm_90a] [symbol]" >&2
    exit 2
fi
if [ ! -f "$SO" ]; then
    echo "[verify-sm90a] FAIL: no such file: $SO" >&2
    exit 1
fi

# cuobjdump is authoritative: it lists the ELF images actually embedded in the
# fatbinary. `--list-elf` names each as ...<stem>.<arch>.cubin.
if command -v cuobjdump >/dev/null 2>&1; then
    ELVES="$(cuobjdump --list-elf "$SO" 2>/dev/null || true)"
    if [ -z "$ELVES" ]; then
        echo "[verify-sm90a] WARN: cuobjdump produced no output for $SO (not a fatbinary?); cannot judge." >&2
        exit 0
    fi
    echo "[verify-sm90a] embedded cubins:"
    echo "$ELVES" | sed 's/^/    /'
    if echo "$ELVES" | grep -qF ".$ARCH."; then
        echo "[verify-sm90a] OK: $SO carries a $ARCH cubin"
        if [ "${TND_VERIFY_ONLY:-0}" = "1" ]; then
            # Collect into a variable, then test it: never pipe into grep -q
            # under pipefail (run 30906281186).
            _OTHERS="$(echo "$ELVES" | grep -F ".cubin" | grep -vF ".$ARCH." || true)"
            if [ -n "$_OTHERS" ]; then
                echo "[verify-sm90a] FAIL: TND_VERIFY_ONLY=1 and $SO carries other cubins:" >&2
                echo "$_OTHERS" | sed 's/^/    /' >&2
                echo "    The TU's directory scope must REPLACE the inherited -gencode" >&2
                echo "    set. A second image means the strip in its CMakeLists.txt failed." >&2
                exit 1
            fi
            echo "[verify-sm90a] OK: $ARCH is the only cubin in $SO"
            exit 0
        fi
        # THE PLAIN SIBLING IS ALSO WORTH SAYING OUT LOUD.
        #
        # This gate was written to catch "the `a` cubin is MISSING". It never
        # looked at what ELSE is in the fatbinary, and the answer turns out to be
        # "the plain arches too": on run 32126112315 the sm_100a object carried
        # sm_90 + sm_100 + sm_100a, and the sm_90a object beside it carried
        # sm_90 + sm_100 + sm_90a.
        #
        # WHY, in one line: CMake always emits $CMAKE_CUDA_FLAGS (where Torch
        # injects its -gencode set) BEFORE any target_compile_options, so the
        # "strip a scoped copy and re-add compute_XXa" pattern that both FP8 TUs
        # used only ever ADDED the architecture-conditional target. Both now
        # build in their own directory scope (csrc/quant/sm90/, sm100/), which
        # removes the others; a linked .so still carries every arch it was
        # built for, so on a .so this note is expected.
        #
        # WHY IT IS A WARNING AND NOT A FAILURE. The non-`a` passes do not emit
        # the kernel at all -- that is what makes an sm_90a kernel on B200 return
        # cudaErrorNoKernelImageForDevice rather than trap -- so this has failed
        # SAFELY so far. But "which image does the driver pick when both sm_100
        # and sm_100a are present" is not something this repo has tested, and a
        # fatbinary should not depend on the answer. Reported, not enforced,
        # because the Hopper object has the same shape and reddening it would
        # block work that is not what this script is gating.
        _PLAIN="${ARCH%a}"
        if [ "$_PLAIN" != "$ARCH" ] && echo "$ELVES" | grep -qF ".$_PLAIN."; then
            echo "[verify-sm90a] NOTE: it ALSO carries a plain $_PLAIN cubin." >&2
            echo "    Both images match a $_PLAIN device and only the $ARCH one holds" >&2
            echo "    the kernel, so selection is left to the driver. See the comment" >&2
            echo "    above: target_compile_options cannot strip Torch's -gencode set" >&2
            echo "    out of CMAKE_CUDA_FLAGS; that needs a scoped subdirectory." >&2
        fi
        exit 0
    fi
    _BASE="${ARCH%a}"          # sm_90a -> sm_90
    _NUM="${_BASE#sm_}"        # sm_90  -> 90
    echo "[verify-sm90a] FAIL: $SO carries NO $ARCH cubin." >&2
    echo "    A plain $_BASE image is NOT a substitute: $_FEATURE is" >&2
    echo "    architecture-conditional and is simply not emitted for $_BASE." >&2
    echo "    Check that the build ran with TND_ENABLE_FP8_SM${_NUM}=ON and that" >&2
    echo "    ${_NUM} or ${_NUM}a is in CMAKE_CUDA_ARCHITECTURES." >&2
    exit 1
fi

# Fallback: the op symbol proves the TU was compiled and linked, though not
# which arch it targets. Weaker evidence, reported honestly as such.
echo "[verify-sm90a] WARN: cuobjdump not installed; falling back to a symbol probe." >&2
# INV-010: a MISSING TOOL must never read as a MISSING SYMBOL -- and an UNKNOWN
# ARCH must not read as a missing symbol either. Without a symbol to look for
# there is no evidence to gather, so say so and exit 0 rather than inventing a
# verdict from the Hopper symbol.
if [ -z "$SYM" ]; then
    echo "[verify-sm90a] WARN: no default symbol known for arch '$ARCH' and none" >&2
    echo "    given as \$3; cannot judge without cuobjdump. Skipping." >&2
    exit 0
fi
for probe in nm objdump strings; do
    command -v "$probe" >/dev/null 2>&1 || continue
    case "$probe" in
        nm)      OUT="$(nm -D --defined-only "$SO" 2>/dev/null || true)" ;;
        objdump) OUT="$(objdump -T "$SO" 2>/dev/null || true)" ;;
        strings) OUT="$(strings -a "$SO" 2>/dev/null || true)" ;;
    esac
    [ -n "$OUT" ] || continue
    if printf '%s' "$OUT" | grep -qF "$SYM"; then
        echo "[verify-sm90a] PARTIAL: $SYM present via $probe (arch NOT verified — install cuobjdump for a real check)"
        exit 0
    fi
    echo "[verify-sm90a] FAIL: $SYM absent from $SO (probe: $probe)" >&2
    exit 1
done

echo "[verify-sm90a] WARN: no usable probe (cuobjdump/nm/objdump/strings all missing); skipping." >&2
exit 0

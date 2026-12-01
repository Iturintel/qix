#!/usr/bin/env bash
# tnd-verify-arch.sh — verify the shipped TND ops library can actually run the
# accelerated kernels on THIS machine's GPU.
#
# WHY THIS EXISTS
# ---------------
# Every other gate we ship passes a wrong-architecture .so:
#   * dlopen / torch.ops.load_library succeeds  (valid ELF, symbols resolve)
#   * `nm -D | grep int8_w8a8_linear` succeeds  (symbol presence is arch-blind)
#   * verify_install.py has no arch check at all
# The failure only appears at the FIRST GEMM LAUNCH, deep inside serving, where
# csrc/quant/int8_gemm_cutlass.cu catches it and LATCHES to the high-precision
# dequant fallback (int8_gemm_cutlass.cu:463). The server then keeps serving,
# numerically correct, at stock speed — with the acceleration silently gone.
#
# Root cause is build provenance: debian/rules defaults to the full fleet
# (TND_CUDA_ARCHS ?= 70;75;80;86;89;90;100), but CI can override it
# (build-package-release.yml sets cuda_arch_deb=80 on non-`full` builds). A DEB
# built that way runs only on Ampere.
#
# STRATEGY (two tiers, because customer boxes often lack the CUDA toolkit)
#   Tier 1 STATIC   — cuobjdump --list-elf: does the .so carry a native cubin
#                     for this GPU's compute capability? Needs the CUDA toolkit.
#   Tier 2 FUNCTIONAL — execute one tiny INT8 GEMM and watch for the fallback
#                     latch message. Definitive, needs only torch + the driver.
# Tier 2 is the ground truth; Tier 1 explains WHY when Tier 2 fails.
#   Tier 2b FP8     — on Hopper (major 9) or Blackwell (major 10), run one FP8 GEMM
#                     (fp8_w8a8_linear_sm90 / _sm100) and compare it with cuBLASLt
#                     (fp8_w8a8_linear) on the same operands. WARN-ONLY: it never
#                     changes the exit code (INV-005, the postinst never fails on it).
#
# EXIT CODES
#   0  verified — native cubin present, or the functional probe ran accelerated
#   1  FAILED   — this GPU cannot run the accelerated path
#   2  SKIPPED  — cannot determine (no GPU, no torch, no tooling); never fatal
#
# Usage:
#   tnd-verify-arch.sh [--so PATH] [--strict] [--quiet]
#     --strict  treat "PTX-only / JIT" and inconclusive probes as failure (exit 1)
#     --quiet   suppress informational output; print only failures

set -uo pipefail

# Persist the acceleration verdict to a state file so tnd-status (the
# post-install dashboard) can display it without re-running the GPU probe.
# Called by an EXIT trap; reads $? to map exit code -> verdict.
_persist_accel_verdict() {
    local rc=$?
    local dest="/etc/tnd/accel_verdict"
    mkdir -p "$(dirname "$dest")" 2>/dev/null || true
    # Suppress permission errors: non-root users can run the verifier but
    # cannot write to /etc/tnd; the verdict still prints to stdout.
    case "$rc" in
        0) echo "ACCELERATED $(date -u +%Y-%m-%dT%H:%M:%SZ)" 2>/dev/null > "$dest" || true ;;
        1) echo "FALLBACK   $(date -u +%Y-%m-%dT%H:%M:%SZ)" 2>/dev/null > "$dest" || true ;;
        *) echo "UNVERIFIED $(date -u +%Y-%m-%dT%H:%M:%SZ)" 2>/dev/null > "$dest" || true ;;
    esac
}
trap _persist_accel_verdict EXIT

# Map the FP8 probe's output to one verdict word. Pure: no I/O, so a test can run it.
# The probe prints exactly one `FP8_PROBE=<word> ...` line. Anything else (the
# interpreter died inside the kernel, torch printed a traceback) is `unknown`.
fp8_probe_verdict() {
    _fp8_word=$(printf '%s\n' "$1" | sed -n 's/^FP8_PROBE=\([a-z_]*\).*/\1/p' | tail -n 1)
    case "$_fp8_word" in
        agrees|disagrees|launch_failed|absent|not_applicable|no_reference|no_cuda|load_error)
            printf '%s' "$_fp8_word" ;;
        *) printf 'unknown' ;;
    esac
}

SO_PATH=""
STRICT=false
QUIET=false

while [ $# -gt 0 ]; do
    case "$1" in
        --so)     SO_PATH="${2:-}"; shift 2 ;;
        --strict) STRICT=true; shift ;;
        --quiet)  QUIET=true; shift ;;
        -h|--help)
            sed -n '2,40p' "$0"
            exit 0 ;;
        *)
            echo "tnd-verify-arch: unknown argument '$1'" >&2
            exit 1 ;;
    esac
done

log()  { [ "$QUIET" = true ] || echo "$*"; }
warn() { echo "$*" >&2; }

# ---------- locate the ops library -------------------------------------------
if [ -z "$SO_PATH" ]; then
    for cand in \
        /usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so \
        /usr/lib/libtnd_paged_cuda.so \
        /opt/tnd/vllm/libtnd_paged_cuda.so \
        /opt/tnd/trtllm/libtnd_paged_cuda.so; do
        if [ -f "$cand" ]; then SO_PATH="$cand"; break; fi
    done
fi

if [ -z "$SO_PATH" ] || [ ! -f "$SO_PATH" ]; then
    warn "tnd-verify-arch: no libtnd_paged_cuda.so found — nothing to verify."
    exit 2
fi

log "[tnd-verify-arch] library: $SO_PATH"

# ---------- detect this box's GPU architecture(s) ----------------------------
# A host can hold mixed GPUs; every distinct capability must be covered.
if ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "tnd-verify-arch: nvidia-smi not found (no NVIDIA driver?) — skipping arch verification."
    exit 2
fi

CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
        | tr -d ' ' | grep -E '^[0-9]+\.[0-9]+$' | sort -u)"

if [ -z "$CAPS" ]; then
    # Older drivers do not support the compute_cap query field.
    warn "tnd-verify-arch: could not query compute capability (old driver?) — falling back to the functional probe."
    CAPS=""
fi

REQUIRED_SMS=""
for cap in $CAPS; do
    major="${cap%%.*}"
    minor="${cap##*.}"
    REQUIRED_SMS="${REQUIRED_SMS} sm_${major}${minor}"
done
REQUIRED_SMS="$(echo "$REQUIRED_SMS" | tr ' ' '\n' | grep -v '^$' | sort -u | tr '\n' ' ')"

[ -n "$REQUIRED_SMS" ] && log "[tnd-verify-arch] GPU arch(s) present: ${REQUIRED_SMS}"

# ---------- Tier 1: static cubin inspection ----------------------------------
# `cuobjdump` ships with the CUDA toolkit, which many customer hosts lack
# (driver-only installs are common). Absence is not a failure — Tier 2 decides.
STATIC_VERDICT="unknown"
MISSING_SMS=""

# FIND cuobjdump IN THE TOOLKIT, NOT JUST ON $PATH.
#
# `command -v cuobjdump` fails under dpkg: the postinst runs with root's minimal
# PATH, and the toolkit installs to /usr/local/cuda*/bin, which is not on it.
# Measured on an 8xB300 (2026-09-03): the binary was at
# /usr/local/cuda-13.0/bin/cuobjdump and Tier 1 still logged "cuobjdump
# unavailable", so the static signal was missing for every DEB install -- the
# case it is most needed in, because that is where nobody is watching.
#
# Newest toolkit first, so a host with several picks the one most likely to
# understand a recent fatbinary.
CUOBJDUMP=""
if command -v cuobjdump >/dev/null 2>&1; then
    CUOBJDUMP="cuobjdump"
else
    for _c in $(ls -d /usr/local/cuda-*/bin/cuobjdump /usr/local/cuda/bin/cuobjdump 2>/dev/null | sort -rV); do
        [ -x "$_c" ] && { CUOBJDUMP="$_c"; break; }
    done
fi

if [ -n "$CUOBJDUMP" ] && [ -n "$REQUIRED_SMS" ]; then
    ELF_LIST="$("$CUOBJDUMP" --list-elf "$SO_PATH" 2>/dev/null || true)"
    PTX_LIST="$("$CUOBJDUMP" --list-ptx "$SO_PATH" 2>/dev/null || true)"

    if [ -z "$ELF_LIST" ] && [ -z "$PTX_LIST" ]; then
        warn "tnd-verify-arch: cuobjdump produced no output for $SO_PATH (not a CUDA fatbinary?)."
        STATIC_VERDICT="unknown"
    else
        for sm in $REQUIRED_SMS; do
            if echo "$ELF_LIST" | grep -q "$sm"; then
                log "[tnd-verify-arch]   native cubin ${sm}: PRESENT"
            else
                MISSING_SMS="${MISSING_SMS}${sm} "
                # MISSING IS NOT THE SAME AS UNRUNNABLE, and this line used to
                # imply it was. MEASURED on an sm_103 B300 (2026-09-03): the
                # cu128 variant carries sm_90a and sm_100 only, no sm_103 cubin
                # -- and both `int8_w8a8_linear` and `reshape_and_cache` RAN on
                # the card, because CUDA selects a compatible image from the
                # fatbinary. So this is a note about what was compiled, not a
                # verdict about what will run. Tier 2 decides, by execution.
                log "[tnd-verify-arch]   native cubin ${sm}: not compiled (a compatible image may still run -- Tier 2 decides)"
            fi
        done
        if [ -z "$MISSING_SMS" ]; then
            STATIC_VERDICT="pass"
        else
            STATIC_VERDICT="missing"
        fi
    fi
else
    log "[tnd-verify-arch] cuobjdump unavailable — skipping static inspection, using the functional probe."
fi

# ---------- Tier 2: functional probe -----------------------------------------
# Ground truth: run one tiny INT8 W8A8 GEMM and detect the fallback latch.
# The kernel prints a distinctive banner to stderr on its first failed launch
# (int8_gemm_cutlass.cu:465), so a fallback is directly observable.
# THE INTERPRETER THAT MATTERS IS THE ONE THE ACTIVE VARIANT WAS CHOSEN FOR.
# This searched only `python3 python`, which on a real GPU box is usually the one
# environment WITHOUT torch -- vLLM, SGLang and tnd_serve each run in a venv. It
# therefore found no torch, wrote UNVERIFIED, and that cached verdict outlived the
# activation: measured on a fresh B300 (2026-08-19), where `tnd-status` reported
# UNVERIFIED immediately after cu130-torch2.11 was activated against a venv
# holding torch 2.11+cu130. tnd-abi-activate records that interpreter as
# TND_ACTIVE_PY, so prefer it, then fall back to the system ones.
PY=""
_tnd_active_py=""
if [ -r /etc/tnd/active_abi ]; then
    _tnd_active_py=$(sed -n 's/^TND_ACTIVE_PY=//p' /etc/tnd/active_abi 2>/dev/null | head -1)
fi
for cand in "$_tnd_active_py" python3 python; do
    [ -n "$cand" ] || continue
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch" >/dev/null 2>&1; then
        PY="$cand"; break
    fi
done

FUNC_VERDICT="unknown"
if [ -n "$PY" ]; then
    log "[tnd-verify-arch] running functional INT8 probe under ${PY} ..."
    PROBE_OUT="$("$PY" - "$SO_PATH" 2>&1 <<'PYEOF'
import sys, torch

so = sys.argv[1]
try:
    torch.ops.load_library(so)
except Exception as exc:                      # dlopen/ABI failure
    print(f"PROBE_RESULT=load_error {exc}")
    raise SystemExit(0)

if not torch.cuda.is_available():
    print("PROBE_RESULT=no_cuda")
    raise SystemExit(0)

ops = getattr(torch.ops, "tnd_paged", None)
if ops is None or not hasattr(ops, "int8_w8a8_linear"):
    print("PROBE_RESULT=op_absent")
    raise SystemExit(0)

# Shapes wide enough to exercise the real tensor-op path rather than a
# degenerate edge case; small enough to be instant on any supported GPU.
M, N, K = 512, 512, 512
dev = "cuda"
try:
    x = torch.randn(M, K, device=dev, dtype=torch.float16)
    w_s8 = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8)
    w_scale = torch.rand(N, device=dev, dtype=torch.float32) * 0.01 + 0.001
    out = ops.int8_w8a8_linear(x, w_s8, w_scale, None)
    torch.cuda.synchronize()
except Exception as exc:
    print(f"PROBE_RESULT=exception {type(exc).__name__}: {exc}")
    raise SystemExit(0)

if out.shape != (M, N):
    print(f"PROBE_RESULT=bad_shape {tuple(out.shape)}")
    raise SystemExit(0)
if not torch.isfinite(out).all():
    print("PROBE_RESULT=non_finite")
    raise SystemExit(0)

print("PROBE_RESULT=ran")
PYEOF
)" || true

    # The latch banner is emitted by the kernel on stderr, which we captured.
    if echo "$PROBE_OUT" | grep -q "latched to dequant fallback"; then
        FUNC_VERDICT="fallback"
    elif echo "$PROBE_OUT" | grep -q "PROBE_RESULT=ran"; then
        FUNC_VERDICT="accelerated"
    elif echo "$PROBE_OUT" | grep -q "PROBE_RESULT=no_cuda"; then
        FUNC_VERDICT="no_cuda"
    elif echo "$PROBE_OUT" | grep -q "PROBE_RESULT=op_absent"; then
        FUNC_VERDICT="op_absent"
    # A PROVEN INCOMPATIBILITY IS NOT AN INCONCLUSIVE ONE.
    #
    # `cudaErrorNoKernelImageForDevice` is the runtime saying, unambiguously,
    # that the fatbinary carries no image this device can execute. It is the
    # same finding Tier 1 reports as a missing cubin, arrived at by execution
    # instead of by inspection -- and on a driver-only host, which is most of
    # them, Tier 1 cannot run at all.
    #
    # Before this branch that verdict fell through to the generic `error`
    # bucket, which the verdict block treats as "could not determine" and exits
    # 2 on. Run 31309894909 is what that costs: this probe reported the
    # exception at the very first minute of the node's life, the script printed
    # INCONCLUSIVE, the install continued, and the benchmark then spent 27
    # minutes measuring an sm_89-only DEB on an H100 before three arms died of
    # the failure already proven here.
    elif echo "$PROBE_OUT" | grep -qE \
            "no kernel image is available|cudaErrorNoKernelImageForDevice|CUDA error: invalid device function"; then
        FUNC_VERDICT="no_cubin"
        warn "[tnd-verify-arch] probe output: ${PROBE_OUT}"
    else
        FUNC_VERDICT="error"
        warn "[tnd-verify-arch] probe output: ${PROBE_OUT}"
    fi
    log "[tnd-verify-arch] functional probe: ${FUNC_VERDICT}"
else
    log "[tnd-verify-arch] no python with torch — skipping functional probe."
fi

# ---------- Tier 2a: which CUDA runtime and cuBLASLt the library bound to -----------
# WHY. The cu128-torch2.8 core library is compiled by nvcc 12.9 and runs on the 12.8
# libcudart.so.12 and libcublasLt.so.12 that torch ships in its nvidia wheels. A system
# cuBLAS on the default library path (the DEB Recommends one) can put a second cuBLASLt
# in the process. That mix is unmeasured (docs/delivery/plans/plan-2026-08-24-sm103-support.md,
# Q3), so this prints the path and version of each and warns when cuBLASLt is not the
# one inside the torch install. WARN-ONLY: it never changes the exit code.
if [ -n "$PY" ]; then
    RT_OUT="$("$PY" - "$SO_PATH" 2>&1 <<'PYEOF'
import ctypes, os, sys, torch
try:
    torch.ops.load_library(sys.argv[1])
except Exception as exc:
    print(f"RT_RESULT=load_error {exc}")
    raise SystemExit(0)
maps = [ln.split()[-1] for ln in open("/proc/self/maps", encoding="utf-8") if ln.split()]
torch_root = os.path.dirname(os.path.dirname(torch.__file__))
for soname, fn in (("libcudart.so.12", "cudaRuntimeGetVersion"), ("libcublasLt.so.12", "cublasLtGetVersion")):
    paths = sorted({m for m in maps if os.path.basename(m).startswith(soname)})
    ver = "unknown"
    if paths:
        try:
            lib = ctypes.CDLL(paths[0])
            if fn == "cudaRuntimeGetVersion":
                v = ctypes.c_int(0)
                lib.cudaRuntimeGetVersion(ctypes.byref(v))
                ver = str(v.value)
            else:
                lib.cublasLtGetVersion.restype = ctypes.c_size_t
                ver = str(lib.cublasLtGetVersion())
        except Exception as exc:
            ver = f"unreadable ({exc})"
    print(f"RT_LIB {soname} path={paths or None} version={ver}")
    if soname.startswith("libcublasLt") and paths and not all(p.startswith(torch_root) for p in paths):
        print(f"RT_WARN loaded cuBLASLt is not the one inside torch ({torch_root}): {paths}")
PYEOF
)" || true
    while IFS= read -r _rt_line; do
        case "$_rt_line" in
            RT_WARN*) warn "[tnd-verify-arch] WARNING: ${_rt_line#RT_WARN }" ;;
            RT_LIB*|RT_RESULT*) log "[tnd-verify-arch] runtime: ${_rt_line#* }" ;;
        esac
    done <<< "$RT_OUT"
fi

# ---------- Tier 2b: the FP8 GEMM for this GPU's generation --------------------
# WHY. The INT8 probe above says nothing about FP8. Whether `fp8_w8a8_linear_sm90`
# (Hopper) or `fp8_w8a8_linear_sm100` (Blackwell) runs on THIS card was first decided
# at serve time, by the vLLM and SGLang plugins' numerics self-check, after the node was
# paid for. The Hopper kernel had never executed on an H100 or H200 when this was written.
#
# WHAT. The same check the plugins run (`fp8_sm90_correct` in sglang_tnd/_ops.py): the
# kernel and cuBLASLt consume IDENTICAL fp8 operands, so a difference is accumulation
# order, and 2% of the reference's max-abs element is loose enough for a different tiling
# and far tighter than a wrong epilogue. A CONSISTENCY check against the incumbent, not a
# proof of correctness. Major 8 and below run no probe: they have no TMA FP8 kernel.
#
# WARN-ONLY. The verdict is printed and recorded in /etc/tnd/fp8_verdict. It never
# changes this script's exit code.
FP8_VERDICT="skipped"
FP8_LINE=""
if [ -n "$PY" ]; then
    # Keep apostrophes paired in this heredoc body: macOS /bin/bash 3.2 mis-parses an unpaired
    # one inside $( ) and the whole script fails to load (tests/test_delivery_arch_verifier.py).
    FP8_OUT="$("$PY" - "$SO_PATH" 2>&1 <<'PYEOF'
import sys, torch

so = sys.argv[1]
try:
    torch.ops.load_library(so)
except Exception as exc:                      # dlopen/ABI failure
    print(f"FP8_PROBE=load_error {exc}")
    raise SystemExit(0)

if not torch.cuda.is_available():
    print("FP8_PROBE=no_cuda")
    raise SystemExit(0)

major = torch.cuda.get_device_capability(0)[0]
op_name = {9: "fp8_w8a8_linear_sm90", 10: "fp8_w8a8_linear_sm100"}.get(major)
if op_name is None:
    print(f"FP8_PROBE=not_applicable major={major}")
    raise SystemExit(0)

ops = getattr(torch.ops, "tnd_paged", None)
if ops is None or not hasattr(ops, op_name):
    print(f"FP8_PROBE=absent {op_name}")
    raise SystemExit(0)
if not hasattr(ops, "fp8_w8a8_linear") or not hasattr(ops, "fp8_quantize_rows"):
    print(f"FP8_PROBE=no_reference {op_name}")
    raise SystemExit(0)

# MLP-ish shape, the same one the plugins use: wide enough to exercise the real tiling.
M, N, K = 256, 4096, 4096
try:
    x = torch.randn(M, K, dtype=torch.float16, device="cuda")
    w = torch.randn(N, K, dtype=torch.float16, device="cuda")
    w_fp8, w_scale = ops.fp8_quantize_rows(w)
    ref = ops.fp8_w8a8_linear(x, w_fp8, w_scale, None)
    got = getattr(ops, op_name)(x, w_fp8, w_scale, None)
    torch.cuda.synchronize()
except Exception as exc:
    print(f"FP8_PROBE=launch_failed {op_name} {type(exc).__name__}: {exc}")
    raise SystemExit(0)

if tuple(got.shape) != tuple(ref.shape):
    print(f"FP8_PROBE=disagrees {op_name} shape={tuple(got.shape)} reference={tuple(ref.shape)}")
    raise SystemExit(0)
if not torch.isfinite(got).all():
    print(f"FP8_PROBE=disagrees {op_name} non_finite")
    raise SystemExit(0)
scale = float(ref.abs().max())
if scale == 0.0:
    print(f"FP8_PROBE=no_reference {op_name} reference_all_zero")
    raise SystemExit(0)
rel = float((got.float() - ref.float()).abs().max()) / scale
print(f"FP8_PROBE={'agrees' if rel <= 0.02 else 'disagrees'} {op_name} rel={rel:.5f}")
PYEOF
)" || true
    FP8_VERDICT="$(fp8_probe_verdict "$FP8_OUT")"
    FP8_LINE="$(printf '%s\n' "$FP8_OUT" | sed -n 's/^FP8_PROBE=//p' | tail -n 1)"
    case "$FP8_VERDICT" in
        agrees)
            log "[tnd-verify-arch] FP8 probe: ran and agrees with cuBLASLt (${FP8_LINE})." ;;
        disagrees)
            warn "[tnd-verify-arch] FP8 probe: ran but DISAGREES with cuBLASLt (${FP8_LINE})."
            warn "                  The serving plugins will not select this kernel; FP8 serves through cuBLASLt." ;;
        launch_failed)
            warn "[tnd-verify-arch] FP8 probe: the kernel FAILED TO LAUNCH (${FP8_LINE})."
            warn "                  The serving plugins will not select it; FP8 serves through cuBLASLt." ;;
        absent)
            log "[tnd-verify-arch] FP8 probe: ${FP8_LINE#absent } is not in this build; FP8 serves through cuBLASLt." ;;
        not_applicable)
            log "[tnd-verify-arch] FP8 probe: no TMA FP8 kernel for this GPU generation (${FP8_LINE})." ;;
        no_reference)
            warn "[tnd-verify-arch] FP8 probe: no cuBLASLt reference to compare with (${FP8_LINE})." ;;
        no_cuda|load_error)
            log "[tnd-verify-arch] FP8 probe: not run (${FP8_LINE:-$FP8_VERDICT})." ;;
        *)
            warn "[tnd-verify-arch] FP8 probe: no verdict (the probe printed no result line). Output: ${FP8_OUT}" ;;
    esac
    mkdir -p /etc/tnd 2>/dev/null || true
    echo "${FP8_VERDICT} ${FP8_LINE} $(date -u +%Y-%m-%dT%H:%M:%SZ)" 2>/dev/null > /etc/tnd/fp8_verdict || true
fi

# ---------- verdict ----------------------------------------------------------
emit_missing_cubin_report() {
    warn ""
    warn "  ####################################################################"
    warn "  ##  TND ACCELERATION IS NOT AVAILABLE ON THIS GPU                 ##"
    warn "  ####################################################################"
    warn "  library : $SO_PATH"
    [ -n "$REQUIRED_SMS" ] && warn "  this GPU: ${REQUIRED_SMS}"
    [ -n "$MISSING_SMS" ]  && warn "  missing : ${MISSING_SMS}(no native cubin in the shipped library)"
    warn ""
    warn "  CONSEQUENCE: the CUTLASS INT8 W8A8 kernel cannot launch. The engine"
    warn "  will fall back to full-precision at::linear. Output stays CORRECT,"
    warn "  but you get NO throughput benefit from the accelerated package."
    warn ""
    warn "  CAUSE: this package was built for a narrower GPU set than this host."
    warn "  A release DEB ships 70;75;80;86;89;90;100 (debian/rules); a trimmed"
    warn "  CI build may ship only sm_80 (Ampere)."
    warn ""
    warn "  FIX: install a full-architecture package (release tag, or a build"
    warn "  dispatched with an empty advanced input). Verify with:"
    warn "      cuobjdump --list-elf $SO_PATH | grep sm_"
    warn "  ####################################################################"
    warn ""
}

case "$FUNC_VERDICT" in
    accelerated)
        log "[tnd-verify-arch] OK — accelerated INT8 path is LIVE on this GPU."
        exit 0
        ;;
    fallback)
        emit_missing_cubin_report
        exit 1
        ;;
    no_cubin)
        # Same verdict as `fallback`, reached one step earlier: the launch did
        # not even get as far as latching, because there was no image to launch.
        emit_missing_cubin_report
        exit 1
        ;;
    op_absent)
        warn "[tnd-verify-arch] the shipped library exposes no int8_w8a8_linear op;"
        warn "                  this build has INT8 acceleration compiled out."
        [ "$STRICT" = true ] && exit 1
        exit 2
        ;;
    no_cuda)
        warn "[tnd-verify-arch] no CUDA device visible to torch — skipping."
        exit 2
        ;;
esac

# No functional verdict — fall back to the static result.
case "$STATIC_VERDICT" in
    pass)
        log "[tnd-verify-arch] OK — native cubin(s) present for this GPU."
        exit 0
        ;;
    missing)
        emit_missing_cubin_report
        exit 1
        ;;
    *)
        warn "[tnd-verify-arch] INCONCLUSIVE — could not verify GPU/library compatibility."
        warn "                  Install the CUDA toolkit (for cuobjdump) or a torch-enabled"
        warn "                  python to enable verification."
        [ "$STRICT" = true ] && exit 1
        exit 2
        ;;
esac

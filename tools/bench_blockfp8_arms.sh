#!/usr/bin/env bash
# Three arms on ONE GPU: what does TND's block-FP8 kernel actually cost or save?
#
# WHY THREE AND NOT TWO
# ---------------------
# TND's block-FP8 route cannot coexist with SGLang's DeepGEMM runner: on sm_100
# DeepGEMM requantizes the fp32 block-scale grid to ue8m0 (packed int32), which
# TND's kernel refuses (see the plan's section 7). Engaging TND therefore requires
# --fp8-gemm-backend triton, which changes TWO things at once -- the kernel AND
# SGLang's backend choice. A two-arm run would confound them.
#
#   arm  accel  --fp8-gemm-backend   kernel serving gate_up_proj
#   ---  -----  ------------------   ----------------------------------------
#   A    no     auto (-> deep_gemm)  DeepGEMM W8A8, native Blackwell FP8
#   B    no     triton               SGLang's own Triton W8A8
#   C    yes    triton               TND's Triton W8A16
#
#   C vs B  the clean one-kernel swap: same backend selection, our kernel instead
#           of theirs. This is "is our kernel faster than theirs".
#   C vs A  the honest product answer on Blackwell today.
#   B vs A  the price of leaving DeepGEMM -- which is exactly what a
#           pre-process_weights_after_loading hook (option 2b) would recover, so
#           this arm is what decides whether that hook is worth building.
#
# W8A16 vs W8A8 is the expected weakness: TND dequantizes to bf16 and multiplies in
# bf16, while both stock arms multiply in fp8. Losing is a real possible outcome and
# a useful one.
#
# WHAT ARM C SHOULD SHOW, PRE-REGISTERED (Qwen2.5-7B-Instruct, the default)
# ------------------------------------------------------------------------
# Written before the run, so a mismatch is a finding rather than something to
# explain away afterwards. From config.json alone (`--dry-run`, downloads nothing):
#
#   hidden 3584, intermediate 18944, 28 layers; every projection tiles 128x128
#   gate_up_proj fused  max(2*18944, 3584) = 37888   clears the default 8192 floor
#   down_proj           max(3584, 18944)   = 18944   ALSO clears it
#
# so `_PROJ_NAMES` matches 56 modules and the expected line is
#
#   patched 28/56 projection modules in FP8 mode
#
# i.e. all 28 gate_up_proj, no down_proj.
#
# THIS FIXTURE ISOLATES THE PLACEMENT TABLE, WHICH TINYLLAMA COULD NOT. On
# TinyLlama `down_proj` is [2048, 5632] -> max(N,K)=5632, BELOW the 8192 floor, so it
# failed the shape gate and the cap-90 placement row at the same time and the two
# reasons were indistinguishable. Here down_proj clears the floor by 2.3x, so if it
# still does not engage, placement is the only remaining explanation -- which is the
# open question recorded in the plan's section 6.
#
# USAGE
#   bash tools/bench_blockfp8_arms.sh
#   MODEL_SRC=Qwen/Qwen2.5-3B-Instruct TRIALS=2 bash tools/bench_blockfp8_arms.sh
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/.venvs/sglang}"
MODEL_SRC="${MODEL_SRC:-Qwen/Qwen2.5-7B-Instruct}"
CKPT="${CKPT:-$HOME/bench-fp8}"
PORT="${PORT:-8137}"
TRIALS="${TRIALS:-5}"
NUM_PROMPTS="${NUM_PROMPTS:-200}"
IN_LEN="${IN_LEN:-512}"
OUT_LEN="${OUT_LEN:-128}"
# FIXED REQUEST LENGTHS. sglang's sampler is
#   np.random.randint(max(int(full_len * range_ratio), 1), full_len + 1, size=num)
# so the DEFAULT range_ratio of 0.0 draws input lengths uniformly from [1, 512] and
# output lengths from [1, 128]. Every trial then benchmarks a different workload, and
# on 2026-08-20 that produced a 3.4x spread WITHIN one arm (3,882 / 12,823 / 13,315
# tok/s) and made all three deltas unrankable. 1.0 pins every request to exactly
# IN_LEN/OUT_LEN, which is what a kernel comparison needs.
RANGE_RATIO="${RANGE_RATIO:-1.0}"

# SERVE AN EXISTING CHECKPOINT INSTEAD OF BUILDING ONE. GLM-5.1-FP8 already ships
# block-quantized, so there is nothing to quantize -- point MODEL_PATH at it and the
# fixture step is skipped entirely.
MODEL_PATH="${MODEL_PATH:-}"
TP="${TP:-1}"
# GLM-5.x expert widths are 6144 (moe_intermediate_size 2048 -> max(N,K)=6144), BELOW
# the wedge's default 8192 floor, so nothing would wrap without lowering it. This IS a
# relaxation and any result must say so.
BLOCKFP8_MIN_DIM="${BLOCKFP8_MIN_DIM:-}"
# Which marker proves engagement. GLM-5.1 is 75/78 MoE layers, so the MoE route is the
# one that matters there; a dense-only model uses the linear route.
REQUIRE_MARKER="${REQUIRE_MARKER:-blockfp8_w8a16_linear LIVE \[TND-ROUTE\]}"
# Which arms to run. A smoke on an 8-GPU node skips B to save ~30 min of a $31.60/hr
# machine; A-vs-C is the product question.
ARMS="${ARMS:-A B C}"
OUTDIR="${OUTDIR:-$HOME/arm-results}"

say() { echo "[arms] $*"; }
die() { echo "[arms] FATAL: $*" >&2; exit 1; }

mkdir -p "$OUTDIR"

# ------------------------------------------------------------------ preflight
OPS=""
for c in "$HOME/tnd-vllm-ops/libtnd_paged_cuda.so" \
         /usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so \
         /opt/tnd/abi/*/libtnd_paged_cuda.so; do
  [ -f "$c" ] && { OPS="$c"; break; }
done
[ -n "$OPS" ] || die "no libtnd_paged_cuda.so; install the DEB (apply_patch needs its fp8 symbols)"
# BUILD THE VENV IF IT IS NOT THERE. The first launch of this script assumed the
# engagement smoke had already run and left one behind, which is true on a warm box
# and false on the fresh node this is usually pointed at. Same install as
# engagement_smoke_blockfp8.sh, so a warm box skips it.
if [ ! -x "$VENV/bin/python" ]; then
  say "building the sglang venv (the slow part, ~10-15 min)"
  python3 -m venv "$VENV" || die "venv creation failed"
  "$VENV/bin/pip" install --quiet --upgrade pip
  "$VENV/bin/pip" install --quiet "sglang[all]==0.5.17" || die "sglang install failed"
  "$VENV/bin/pip" install --quiet -e "$REPO/integrations/sglang-tnd" || die "plugin install failed"
fi
[ -x "$VENV/bin/python" ] || die "no venv at $VENV and the build did not produce one"

# The .pth that makes tnd.kernels reachable from inside the venv. Same mechanism as
# bench-node.sh::_link_tnd_into_venv -- a .pth, NOT PYTHONPATH, which would shadow
# the venv's torch with the system one.
SP="$("$VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
echo /usr/lib/python3/dist-packages > "$SP/tnd-dist-packages.pth"
"$VENV/bin/python" -c 'import tnd.kernels.fp8_linear_triton' \
  || die "tnd.kernels not importable in $VENV; arm C would silently run stock"

nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sed 's/^/[arms]   gpu: /'

# ------------------------------------------------------------------ fixture
if [ -n "$MODEL_PATH" ]; then
  SERVE="$MODEL_PATH"
  say "serving $SERVE directly (already block-quantized; no fixture to build)"
else
  SERVE="$CKPT"
  if [ ! -f "$CKPT/config.json" ]; then
    say "quantizing $MODEL_SRC to block-FP8 (one checkpoint, shared by every arm)"
    "$VENV/bin/python" "$REPO/tools/make_blockfp8_checkpoint.py" \
        --model "$MODEL_SRC" --out "$CKPT" || die "checkpoint build failed"
  fi
  grep -q '"weight_block_size"' "$CKPT/config.json" || die "no weight_block_size in the checkpoint"
fi

# ------------------------------------------------------------------ one arm
# $1 name  $2 accel(0|1)  $3 fp8-gemm-backend
run_arm() {
  local name="$1" accel="$2" backend="$3"
  local log="$OUTDIR/$name.server.log"
  say "================= arm $name (accel=$accel, backend=$backend) ================="
  rm -f "$log"

  (
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
    export TND_OPS_LIB="$OPS"
    if [ "$accel" = "1" ]; then
      export TND_SGLANG_ACCEL=1 TND_SGLANG_FP8_WEIGHTS=1
      [ -n "$BLOCKFP8_MIN_DIM" ] && export TND_SGLANG_BLOCKFP8_MIN_DIM="$BLOCKFP8_MIN_DIM"
      exec python -c 'import sglang_tnd, runpy; runpy.run_module("sglang.launch_server", run_name="__main__")' \
        --model-path "$SERVE" --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
        --tp-size "$TP" \
        --mem-fraction-static 0.85 --trust-remote-code --fp8-gemm-backend "$backend"
    else
      # NOTE: sglang_tnd is NOT imported here, so a TND marker in this log would
      # mean the arm is mislabelled.
      exec python -m sglang.launch_server \
        --model-path "$SERVE" --host 127.0.0.1 --port "$PORT" --dtype bfloat16 \
        --tp-size "$TP" \
        --mem-fraction-static 0.85 --trust-remote-code --fp8-gemm-backend "$backend"
    fi
  ) > "$log" 2>&1 &
  local srv=$!

  local ready=0
  for _ in $(seq 1 "${READY_TICKS:-150}"); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
    kill -0 $srv 2>/dev/null || break
    sleep 4
  done
  if [ "$ready" != "1" ]; then
    say "  arm $name: server never became ready"; tail -20 "$log" | sed 's/^/    /'
    kill $srv 2>/dev/null; wait $srv 2>/dev/null; echo "$name FAILED" >> "$OUTDIR/summary.txt"; return 1
  fi

  # ENGAGEMENT, CHECKED BEFORE ANY NUMBER IS KEPT. A mislabelled arm produces a
  # number that looks fine and means nothing.
  local marker="$REQUIRE_MARKER"
  if [ "$accel" = "1" ]; then
    grep -q "$marker" "$log" || {
      say "  arm $name: TND marker ABSENT -- this arm did not engage, so its number"
      say "  would be a second copy of arm B. Refusing to record it."
      grep -oE "NOT accelerated:[^\"]{0,90}|patched [0-9]+/[0-9]+[^\"]{0,40}" "$log" | sort -u | sed 's/^/    /'
      kill $srv 2>/dev/null; wait $srv 2>/dev/null
      echo "$name NOT-ENGAGED" >> "$OUTDIR/summary.txt"; return 1
    }
    grep -oE "patched [0-9]+/[0-9]+[^\"]{0,40}" "$log" | sort -u | sed 's/^/[arms]   /'
  else
    grep -q "$marker" "$log" && {
      say "  arm $name: TND marker PRESENT in a stock arm -- mislabelled. Refusing."
      kill $srv 2>/dev/null; wait $srv 2>/dev/null
      echo "$name MISLABELLED" >> "$OUTDIR/summary.txt"; return 1
    }
  fi

  # warmup, then TRIALS measured runs
  local jsonl="$OUTDIR/$name.bench.jsonl"; rm -f "$jsonl"
  # A WARMUP THE SIZE OF A REAL TRIAL. 32 prompts against 200 measured left the first
  # trial of every arm slower than the rest; the server had not reached steady state
  # and the caches/graphs were cold. Same shape, same volume, result discarded.
  say "  warmup (full size, not recorded)"
  "$VENV/bin/python" -m sglang.benchmark.serving --backend sglang \
      --host 127.0.0.1 --port "$PORT" --dataset-name random \
      --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
      --random-range-ratio "$RANGE_RATIO" \
      --num-prompts "$NUM_PROMPTS" >/dev/null 2>&1
  local t
  for t in $(seq 1 "$TRIALS"); do
    say "  trial $t/$TRIALS"
    "$VENV/bin/python" -m sglang.benchmark.serving --backend sglang \
        --host 127.0.0.1 --port "$PORT" --dataset-name random \
        --random-input-len "$IN_LEN" --random-output-len "$OUT_LEN" \
        --random-range-ratio "$RANGE_RATIO" \
        --num-prompts "$NUM_PROMPTS" --output-file "$jsonl" 2>&1 \
      | grep -E "Output token throughput|Request throughput" | sed 's/^/    /'
  done

  kill $srv 2>/dev/null; wait $srv 2>/dev/null
  sleep 8   # let the port and GPU memory come back before the next arm
  return 0
}

# THE ACCEL ARM'S BACKEND DEPENDS ON THE CHIP, so it is a variable with an sm_100
# default rather than a constant.
#
#   sm_100 (B200): `auto` resolves to deep_gemm, which requantizes the block scales to
#     ue8m0 and makes engagement IMPOSSIBLE. The accel arm must use `triton`, and arm B
#     exists so C-vs-B is still a one-kernel swap.
#   sm_90 (H100): `DEEPGEMM_SCALE_UE8M0 = ENABLE_JIT_DEEPGEMM and is_sm100_supported()`
#     is False, so the scales stay fp32 and the wedge engages against sglang's DEFAULT
#     configuration. Set ACCEL_BACKEND=auto there and C-vs-A becomes the clean
#     comparison with nothing disabled.
ACCEL_BACKEND="${ACCEL_BACKEND:-triton}"
say "accel arm backend: $ACCEL_BACKEND$([ "$ACCEL_BACKEND" = auto ] && echo '  (sglang default — nothing disabled)')"

case "$ARMS" in *A*) run_arm A_stock_deepgemm 0 auto      ;; esac
case "$ARMS" in *B*) run_arm B_stock_triton   0 triton    ;; esac
case "$ARMS" in *C*) run_arm C_accel          1 "$ACCEL_BACKEND" ;; esac

# ------------------------------------------------------------------ the table
say "=============== RESULTS ==============="
"$VENV/bin/python" - "$OUTDIR" "$TRIALS" <<'PY'
import json, os, sys, statistics
outdir, trials = sys.argv[1], int(sys.argv[2])
arms = ["A_stock_deepgemm", "B_stock_triton", "C_accel"]
got = {}
for a in arms:
    f = os.path.join(outdir, f"{a}.bench.jsonl")
    if not os.path.exists(f):
        continue
    vals = []
    for line in open(f):
        line = line.strip()
        if not line:
            continue
        try:
            v = json.loads(line).get("output_throughput")
        except Exception:
            continue
        if v:
            vals.append(float(v))
    if vals:
        got[a] = vals

print(f"  {'arm':<20} {'gen tok/s (median)':>20} {'min':>9} {'max':>9} {'n':>3}")
for a in arms:
    v = got.get(a)
    if not v:
        print(f"  {a:<20} {'-- no result --':>20}")
        continue
    print(f"  {a:<20} {statistics.median(v):>20.1f} {min(v):>9.1f} {max(v):>9.1f} {len(v):>3}")

def delta(x, y, label, meaning):
    if x in got and y in got:
        a, b = statistics.median(got[x]), statistics.median(got[y])
        overlap = not (min(got[x]) > max(got[y]) or min(got[y]) > max(got[x]))
        flag = "  (RANGES OVERLAP -- not rankable)" if overlap else ""
        print(f"  {label:<12} {(a/b - 1) * 100:+7.2f}%   {meaning}{flag}")

print()
print("  deltas (positive = first arm faster):")
delta("C_accel",         "B_stock_triton",   "C vs B", "clean one-kernel swap: TND W8A16 vs sglang Triton W8A8")
delta("C_accel",         "A_stock_deepgemm", "C vs A", "honest product answer on Blackwell today")
delta("B_stock_triton",  "A_stock_deepgemm", "B vs A", "price of leaving DeepGEMM = what the 2b hook would recover")
print()
print("  Ranges that overlap are not rankable; re-run with more trials before quoting.")
json.dump(got, open(os.path.join(outdir, "arms.json"), "w"), indent=2)
PY
say "raw results in $OUTDIR"

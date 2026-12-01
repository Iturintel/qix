#!/usr/bin/env bash
# Prove the sglang block-FP8 wedge ENGAGES -- on one GPU, in minutes, for ~$1.
#
# WHY THIS EXISTS
# ---------------
# Until now the only way to ask "does the wedge engage?" was an 8-GPU node and a
# 704 GiB download, because the route needs a checkpoint that ARRIVES block
# quantized and every such checkpoint in this repo is a frontier MoE. On
# 2026-08-18 that cost ~$580 and 17 hours to discover one packaging bug: `tnd` is
# not importable inside the engine venv, so `_blockfp8_bundle` returned None and
# 0/156 projections were wrapped while the arm reported NOT ENGAGED.
#
# tools/make_blockfp8_checkpoint.py removes the download. This removes the rest.
#
# WHAT IT PROVES, AND WHAT IT DOES NOT
# ------------------------------------
# PROVES: a real sglang server loads a real block-FP8 checkpoint and routes a
# serving-path GEMM through TND's Triton kernel, evidenced by the same
# `[TND-ROUTE]` marker the benchmark harness gates on.
# DOES NOT PROVE: that it is faster. The shape here is one request; throughput
# needs the full benchmark. Nothing printed by this script is a perf number.
#
# NO GATE IS RELAXED, DELIBERATELY
# --------------------------------
# A pass that required lowered thresholds would not tell us the default path
# works. So:
#   * TinyLlama's fused gate_up_proj is [11264, 2048] -> max(N,K)=11264, which
#     clears the DEFAULT TND_SGLANG_QUANT_MIN_DIM of 8192. No width override.
#   * the prompt is sized past TND_SGLANG_QUANT_MIN_M (512) so `_m_eligible`
#     passes on a real prefill rather than via TND_SGLANG_QUANT_ALWAYS.
#   * down_proj is expected NOT to engage: the cap-90 placement row leaves the
#     down-projections on stock, and B200 inherits that row. Partial engagement
#     is the correct outcome, not a failure.
#
# THE BLACKWELL BLOCKER THIS SCRIPT FOUND (2026-08-19, 1x B200, ~$2)
# -----------------------------------------------------------------
# On sm_100 the wedge reaches the per-weight decision and then correctly refuses:
#   "block-FP8 linear NOT accelerated: weight_scale_inv is torch.int32, not fp32
#    (a ue8m0/mxfp8 grid is not consumable)"       -> patched 0/44 projections
#
# The checkpoint on disk is fine -- fp32 scales, as our fixture builder writes
# them. SGLANG rewrites them during load. The chain, in v0.5.17:
#   environ.py:724                 SGLANG_ENABLE_JIT_DEEPGEMM = EnvBool(True)
#   deep_gemm_wrapper/configurer.py:37-39
#       DEEPGEMM_BLACKWELL   = ENABLE_JIT_DEEPGEMM and is_sm100_supported()
#       DEEPGEMM_SCALE_UE8M0 = DEEPGEMM_BLACKWELL
#   fp8.py:692-704 -> fp8_utils.py:requant_block_scale_ue8m0_for_deepgemm
#       requantizes weight AND scale IN PLACE to ue8m0 (packed int32) whenever the
#       DeepGEMM runner was selected and weight_block_size == [128, 128].
#
# So this is not a Blackwell hardware limit. It is SGLang choosing its
# Blackwell-native DeepGEMM path, which wants power-of-two (ue8m0) scales. On
# Hopper the same code leaves scales fp32, because is_sm100_supported() is False.
#
# SGL_FP8_BACKEND=triton selects a non-DeepGEMM runner, so no requant happens and
# the scales stay fp32. THIS CHANGES THE BASELINE, so it is opt-in and printed
# loudly: it proves the TND route engages, and it is NOT a fair stock comparison.
#
# USAGE
#   bash tools/engagement_smoke_blockfp8.sh                 # full run
#   SKIP_SETUP=1 bash tools/engagement_smoke_blockfp8.sh    # re-run on a warm box
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/.venvs/sglang}"
CKPT="${CKPT:-$HOME/tiny-fp8}"
PORT="${PORT:-8123}"
LOG="${LOG:-$HOME/engagement.log}"
MODEL_SRC="${MODEL_SRC:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
# empty = sglang decides (auto -> deep_gemm on sm_100, which blocks the route)
SGL_FP8_BACKEND="${SGL_FP8_BACKEND:-}"

say() { echo "[engagement] $*"; }
die() { echo "[engagement] FATAL: $*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. the ops lib
# apply_patch() refuses to wrap anything unless the FP8 op symbols are present
# (`_ops.has_fp8_ops`), even though the block-FP8 route itself uses no CUDA op.
# There is no env bypass, so the DEB has to be installed.
say "checking for the TND op library"
OPS=""
for c in "$HOME/tnd-vllm-ops/libtnd_paged_cuda.so" \
         /usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so \
         /opt/tnd/abi/*/libtnd_paged_cuda.so; do
  [ -f "$c" ] && { OPS="$c"; break; }
done
[ -n "$OPS" ] || die "no libtnd_paged_cuda.so found. Install the DEB first:
  sudo apt-get install -y ./tensor-native-driver_*_amd64.deb
It also ships the \`tnd\` python package this test needs."
say "  ops lib: $OPS"

# PRESENCE ON DISK, NOT IMPORTABILITY BY THE SYSTEM PYTHON -- and the difference
# bit once already. `tnd/__init__.py` eagerly imports PagedAttentionEngine, which
# imports numpy, so `import tnd` needs numpy+torch even to reach
# tnd.kernels.fp8_linear_triton. A bare system python has neither, so this check
# used to fail on a node where the DEB had installed everything correctly.
# The requirement is that the kernels import inside the VENV, which is asserted
# below where torch and numpy exist; here we only need the payload to be present.
TND_DIR=/usr/lib/python3/dist-packages/tnd
[ -f "$TND_DIR/kernels/fp8_linear_triton.py" ] && [ -f "$TND_DIR/kernels/fused_moe_triton.py" ] \
  || die "the DEB did not ship the tnd python payload (looked in $TND_DIR/kernels).
Without it there are no Triton kernels to route to and this test cannot mean anything."

# ---------------------------------------------------------------- 2. environment
if [ -z "${SKIP_SETUP:-}" ]; then
  say "building the sglang venv (this is the slow part, ~10-15 min)"
  python3 -m venv "$VENV" || die "venv creation failed"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  pip install --quiet --upgrade pip
  pip install --quiet "sglang[all]==0.5.17" || die "sglang install failed"
  pip install --quiet -e "$REPO/integrations/sglang-tnd" || die "plugin install failed"
  deactivate
fi
[ -x "$VENV/bin/python" ] || die "no venv at $VENV (drop SKIP_SETUP?)"

# --------------------------------------------------- 3. the fix under test
# THE VENV IS ISOLATED AND THE KERNELS ARE OUTSIDE IT. Same mechanism as
# bench-node.sh::_link_tnd_into_venv -- a .pth, NOT PYTHONPATH: PYTHONPATH is
# inserted before site-packages and would shadow the venv's torch with the system
# torch 2.8 the DEB installer puts there.
SP="$("$VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
[ -d "$SP" ] || die "could not locate site-packages for $VENV"
echo /usr/lib/python3/dist-packages > "$SP/tnd-dist-packages.pth"
say "linked tnd into the venv via $SP/tnd-dist-packages.pth"

"$VENV/bin/python" - <<'PY' || die "the Triton kernels are still not importable; the .pth did not take"
import os, torch, tnd.kernels.fp8_linear_triton, tnd.kernels.fused_moe_triton
print(f"[engagement]   torch {torch.__version__} from {os.path.dirname(torch.__file__)}")
print(f"[engagement]   tnd   from {os.path.dirname(tnd.__file__)}")
assert ".venvs" in torch.__file__, "torch resolved OUTSIDE the venv -- the path fix shadowed it"
PY

# ---------------------------------------------------------------- 4. the fixture
if [ ! -f "$CKPT/config.json" ]; then
  say "building the tiny block-FP8 checkpoint from $MODEL_SRC"
  "$VENV/bin/python" "$REPO/tools/make_blockfp8_checkpoint.py" \
      --model "$MODEL_SRC" --out "$CKPT" || die "checkpoint build failed"
else
  say "reusing checkpoint at $CKPT"
fi
grep -q '"weight_block_size"' "$CKPT/config.json" \
  || die "$CKPT/config.json has no weight_block_size; the wedge would refuse it"

# ---------------------------------------------------------------- 5. serve
say "launching sglang WITH the wedge (TND_SGLANG_ACCEL=1 TND_SGLANG_FP8_WEIGHTS=1)"
EXTRA=()
if [ -n "$SGL_FP8_BACKEND" ]; then
  EXTRA+=(--fp8-gemm-backend "$SGL_FP8_BACKEND")
  say "  !! --fp8-gemm-backend=$SGL_FP8_BACKEND -- sglang's OWN runner choice is"
  say "  !! overridden. On sm_100 the default (deep_gemm) requantizes the block"
  say "  !! scales to ue8m0/int32, which the TND kernel cannot consume. Engagement"
  say "  !! proven this way is NOT a fair stock-vs-accel throughput comparison."
fi
rm -f "$LOG"
(
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  export TND_OPS_LIB="$OPS" TND_SGLANG_ACCEL=1 TND_SGLANG_FP8_WEIGHTS=1
  exec python -c 'import sglang_tnd, runpy; runpy.run_module("sglang.launch_server", run_name="__main__")' \
    --model-path "$CKPT" --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 --mem-fraction-static 0.80 --trust-remote-code "${EXTRA[@]+"${EXTRA[@]}"}"
) > "$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT

say "waiting for readiness (up to 600s)"
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SRV 2>/dev/null || { tail -25 "$LOG"; die "server died during startup"; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { tail -25 "$LOG"; die "server never became ready"; }

# A PREFILL BIG ENOUGH TO CLEAR min_M=512 ON ITS OWN. The wedge routes per call
# on token count; a short prompt legitimately falls back to stock and would make
# a non-engagement look like a bug.
say "sending one request with a >512-token prefill"
PROMPT="$("$VENV/bin/python" -c 'print("The quick brown fox jumps over the lazy dog. " * 160)')"
curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$("$VENV/bin/python" - "$PROMPT" <<'PY'
import json, sys
print(json.dumps({"model": "tiny", "max_tokens": 8, "temperature": 0,
                  "messages": [{"role": "user", "content": sys.argv[1]}]}))
PY
)" >/dev/null || say "  (request errored; the markers below are still the verdict)"
sleep 3

# ---------------------------------------------------------------- 6. the verdict
echo
say "=============== EVIDENCE ==============="
grep -ioE "blockfp8_w8a16_linear LIVE[^\"]{0,90}|moe_fused_experts LIVE[^\"]{0,60}|patched [0-9]+/[0-9]+ projection[^\"]{0,80}|block-FP8 linear NOT accelerated:[^\"]{0,80}|MoE NOT accelerated:[^\"]{0,80}|kernel unavailable[^\"]{0,60}|installed in FP8 mode[^\"]{0,40}" \
  "$LOG" | sort -u | sed 's/^/  /'
echo
if grep -q "blockfp8_w8a16_linear LIVE \[TND-ROUTE\]" "$LOG"; then
  say "RESULT: ENGAGED -- a serving-path GEMM routed through the Triton block-FP8 kernel"
  RC=0
else
  say "RESULT: NOT ENGAGED -- see the reasons above; full log at $LOG"
  RC=1
fi
say "reminder: this is engagement evidence only, never a throughput verdict"
exit $RC

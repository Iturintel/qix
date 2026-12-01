#!/usr/bin/env bash
# =============================================================================
# validate-tp-serve.sh — bring `tnd_serve` up at TP=N, prove the C++ cores
# actually ran, and exercise the OpenAI surface, as one command.
#
# WHY THIS EXISTS
# ---------------
# A multi-rank tnd_serve run can return correct tokens while none of the work
# TND exists to do actually happened. Three independent ways, all measured:
#
#   * No ops library on the loader path -> the model runs eager Python. A fresh
#     B300 measured 66 tok/s against 2292 after a manual symlink, and
#     `tnd-status` said UNVERIFIED the whole time.
#   * Ranks 1..N-1 never spawn. Rank 0 alone waits on a rendezvous that will
#     never complete, the EP bootstrap times out after 180 s, and TP group init
#     hangs with no error naming the cause.
#   * The forward raises, whole batches fail, and the run still writes whatever
#     numbers it produced first. Those numbers measure a truncated workload.
#
# So this script does not stop at "the server answered". Every phase prints the
# evidence it read, and the run exits non-zero if any check fails.
#
# PHASES
#   A  preflight -- enough GPUs, a checkpoint this loader can read, and the
#      weights fit after whatever expansion the residency flags imply
#   B  the shipped library can run on THIS card (tnd-status, tnd-verify-arch)
#   C  N ranks launch and rank 0 answers /health
#   D  the C++ core and the TP collectives engaged -- on every rank
#   E  the OpenAI surface answers: /v1/models, chat, chat+SSE+usage, completions
#   F  nothing was degraded; verdict
#
# USAGE
#   scripts/validate-tp-serve.sh                          # GLM-5.2-FP8, TP=8
#   scripts/validate-tp-serve.sh --model X --tp 4
#   scripts/validate-tp-serve.sh --phases A,B             # preflight only, no launch
#   scripts/validate-tp-serve.sh --attach --port 8000     # a server is already up
#   scripts/validate-tp-serve.sh --keep-alive             # leave it running
#
# The defaults encode the 8xH200 GLM case: `tnd_serve` dequantises FP8 to bf16
# on load unless TND_{EXPERT,DENSE}_FP8_RESIDENT=1, which is the difference
# between ~176 GiB/GPU (does not fit an H200) and ~88 GiB/GPU (does). Phase A
# does that arithmetic out loud rather than letting an OOM 40 minutes into a
# weight download be the first sign.
# =============================================================================
set -uo pipefail

MODEL="${TND_VALIDATE_MODEL:-zai-org/GLM-5.2-FP8}"
TP="${TENSOR_PARALLEL:-8}"
PORT="${TND_VALIDATE_PORT:-8000}"
TP_MASTER_PORT="${TND_TP_MASTER_PORT:-29500}"
DTYPE="${DTYPE:-bfloat16}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
PHASES="A,B,C,D,E,F"
LOGDIR="${TND_VALIDATE_LOGDIR:-/tmp/tnd-tp-validate}"
READY_TIMEOUT="${TND_VALIDATE_READY_TIMEOUT:-1800}"
ATTACH=0
KEEP_ALIVE=0
# FP8 residency is what makes a 700 GiB checkpoint fit 8 GPUs of 141 GiB. It is
# default-OFF in the engine (config.py: "no parity run exists yet"), so the
# script states the choice rather than inheriting it silently.
FP8_RESIDENT="${TND_VALIDATE_FP8_RESIDENT:-auto}"

while [ $# -gt 0 ]; do
    case "$1" in
        --model)        MODEL="${2:-}"; shift 2 ;;
        --tp)           TP="${2:-}"; shift 2 ;;
        --port)         PORT="${2:-}"; shift 2 ;;
        --dtype)        DTYPE="${2:-}"; shift 2 ;;
        --max-num-seqs) MAX_NUM_SEQS="${2:-}"; shift 2 ;;
        --phases)       PHASES="${2:-}"; shift 2 ;;
        --logdir)       LOGDIR="${2:-}"; shift 2 ;;
        --fp8-resident) FP8_RESIDENT="${2:-}"; shift 2 ;;
        --ready-timeout) READY_TIMEOUT="${2:-}"; shift 2 ;;
        --attach)       ATTACH=1; shift ;;
        --keep-alive)   KEEP_ALIVE=1; shift ;;
        -h|--help)      sed -n '2,45p' "$0"; exit 0 ;;
        *) echo "validate-tp-serve: unknown argument '$1'" >&2; exit 1 ;;
    esac
done

mkdir -p "$LOGDIR"
RESULTS=()
FAILED=0
RANK_PIDS=()

pass()  { RESULTS+=("PASS|$1|$2"); printf '  \033[32mPASS\033[0m  %-44s %s\n' "$1" "$2"; }
fail()  { RESULTS+=("FAIL|$1|$2"); FAILED=1; printf '  \033[31mFAIL\033[0m  %-44s %s\n' "$1" "$2"; }
warn()  { RESULTS+=("WARN|$1|$2"); printf '  \033[33mWARN\033[0m  %-44s %s\n' "$1" "$2"; }
skip()  { RESULTS+=("SKIP|$1|$2"); printf '  ----  %-44s %s\n' "$1" "$2"; }
head1() { printf '\n=== %s ===\n' "$1"; }
note()  { printf '  [*] %s\n' "$1"; }

want_phase() { case ",$PHASES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# Print the tail of a log when a check fails, so the reader can adjudicate
# instead of trusting a one-word verdict.
tail_log() {
    local f="$1" n="${2:-25}"
    [ -f "$f" ] || return 0
    printf '  --- tail -%s %s ---\n' "$n" "$f"
    tail -n "$n" "$f" | sed 's/^/  | /'
}

# REAP THE RANKS BY PORT, NOT BY PID. `kill $pid` kills the launcher, not the
# process tree: tnd_serve fans out into a forward bridge and NCCL threads that
# survive it and keep their VRAM. A leaked rank holds its whole GPU, and the
# next attempt fails at weight load reading as "the model does not fit".
stop_ranks() {
    local r port waited
    for r in $(seq 0 $((TP - 1))); do
        port=$((PORT + r))
        if command -v fuser >/dev/null 2>&1; then
            fuser -k -n tcp "$port" >/dev/null 2>&1 || true
        fi
        pkill -f -- "--tp-rank $r --tp-master-addr" >/dev/null 2>&1 || true
    done
    pkill -f -- "-m tnd.serve" >/dev/null 2>&1 || true
    waited=0
    while [ "$waited" -lt 60 ]; do
        curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || break
        sleep 2; waited=$((waited + 2))
    done
    sleep 3
}

cleanup() {
    if [ "$KEEP_ALIVE" = "1" ] || [ "$ATTACH" = "1" ]; then
        return
    fi
    if [ "${#RANK_PIDS[@]}" -gt 0 ]; then
        note "stopping $TP rank(s)"
        stop_ranks
    fi
}
trap cleanup EXIT

rank_log() { if [ "$1" = "0" ]; then echo "$LOGDIR/server_rank0.log"; else echo "$LOGDIR/server_rank$1.log"; fi; }

printf '\n'
printf 'validate-tp-serve\n'
printf '  model        %s\n' "$MODEL"
printf '  TP           %s (rank 0 on port %s; ranks 1..%s on %s..%s)\n' \
    "$TP" "$PORT" "$((TP - 1))" "$((PORT + 1))" "$((PORT + TP - 1))"
printf '  dtype        %s\n' "$DTYPE"
printf '  logs         %s\n' "$LOGDIR"
printf '  phases       %s\n' "$PHASES"

# =============================================================================
# PHASE A — preflight: the card, the checkpoint format, and the arithmetic
# =============================================================================
GPU_COUNT=0
GPU_MEM_GIB=0
EXPAND="1.0"
RESIDENT_ON=0

if want_phase A; then
    head1 "A — preflight"

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        fail "A1 nvidia-smi" "not found; no NVIDIA driver on this host"
    else
        GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
        GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
        CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u | tr '\n' ' ')"
        # Bytes, reported in MiB, converted to whole GiB. The spec sheet is not
        # the number that matters: TP sizing has to fit what the cloud gives us.
        GPU_MEM_GIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
                        | head -1 | tr -d ' ' | awk '{printf "%d", $1/1024}')"
        if [ "$GPU_COUNT" -ge "$TP" ]; then
            pass "A1 GPU count" "$GPU_COUNT x $GPU_NAME (cap $CAPS), TP=$TP fits"
        else
            fail "A1 GPU count" "$GPU_COUNT GPU(s) present but TP=$TP requested"
        fi
        note "per-GPU memory: ${GPU_MEM_GIB} GiB"
    fi

    # Decide the residency flags BEFORE the capacity arithmetic, because they
    # are what the arithmetic depends on.
    case "$FP8_RESIDENT" in
        1|true|on)  RESIDENT_ON=1 ;;
        0|false|off) RESIDENT_ON=0 ;;
        auto)
            # auto = respect an explicit environment, else leave engine defaults
            # alone. Never turn residency on behind the operator's back: the
            # numerics differ from the dequantised path (W8A16 vs bf16) and no
            # parity run exists.
            if [ "${TND_EXPERT_FP8_RESIDENT:-0}" = "1" ] || [ "${TND_DENSE_FP8_RESIDENT:-0}" = "1" ]; then
                RESIDENT_ON=1
            fi ;;
        *) fail "A0 --fp8-resident" "unrecognised value '$FP8_RESIDENT' (1|0|auto)" ;;
    esac

    # THE CHECKPOINT FORMAT GATE. `model_loader._reject_unsupported_checkpoint_quant`
    # refuses anything that is not unquantized or block-FP8 -- but it refuses
    # AFTER transformers has resolved the repo. Asking here, from config.json
    # alone, costs seconds and names the gap before a node-hour is spent.
    CKPT_JSON="$(timeout 120 python3 - "$MODEL" <<'PY' 2>/dev/null || echo '{}'
import json, os, sys
ref = sys.argv[1]
out = {"quant": None, "bits": None, "arch": None, "bytes": None, "experts": None}
try:
    if os.path.isdir(ref):
        cfg = json.load(open(os.path.join(ref, "config.json")))
    else:
        from huggingface_hub import hf_hub_download
        cfg = json.load(open(hf_hub_download(ref, "config.json")))
    qc = cfg.get("quantization_config") or {}
    out["quant"] = qc.get("quant_method")
    out["bits"] = qc.get("num_bits") or qc.get("bits")
    archs = cfg.get("architectures") or []
    out["arch"] = archs[0] if archs else None
    out["experts"] = cfg.get("n_routed_experts")
    # On-disk size from the safetensors index -- one small JSON, exact.
    try:
        if os.path.isdir(ref):
            idx = json.load(open(os.path.join(ref, "model.safetensors.index.json")))
        else:
            from huggingface_hub import hf_hub_download as dl
            idx = json.load(open(dl(ref, "model.safetensors.index.json")))
        out["bytes"] = idx.get("metadata", {}).get("total_size")
    except Exception:
        pass
except Exception:
    pass
print(json.dumps(out))
PY
)"
    CKPT_QUANT="$(printf '%s' "$CKPT_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("quant") or "")' 2>/dev/null)"
    CKPT_ARCH="$(printf '%s' "$CKPT_JSON"  | python3 -c 'import json,sys; print(json.load(sys.stdin).get("arch") or "")' 2>/dev/null)"
    CKPT_BYTES="$(printf '%s' "$CKPT_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("bytes") or 0)' 2>/dev/null)"
    CKPT_EXPERTS="$(printf '%s' "$CKPT_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("experts") or 0)' 2>/dev/null)"

    if [ -z "$CKPT_ARCH" ]; then
        warn "A2 checkpoint config" "could not read config.json (offline? gated repo?); format and capacity unchecked"
    else
        # The registry is the authority on what can be served; ask it rather
        # than hardcoding a list that will drift.
        ARCH_OK="$(timeout 60 python3 - "$CKPT_ARCH" <<'PY' 2>/dev/null || echo unknown
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(".")), "python"))
sys.path.insert(0, "python")
try:
    from tnd.models import SUPPORTED_ARCHITECTURES, REGISTERED_ARCHITECTURES
    a = sys.argv[1]
    if a in SUPPORTED_ARCHITECTURES:
        print("supported")
    elif a in REGISTERED_ARCHITECTURES:
        print("refusing")
    else:
        print("absent")
except Exception:
    print("unknown")
PY
)"
        case "$ARCH_OK" in
            supported) pass "A2 architecture" "$CKPT_ARCH is in the TND model registry" ;;
            refusing)  fail "A2 architecture" "$CKPT_ARCH is registered but REFUSES at construction (see models/__init__.py REFUSING_ARCHITECTURES)" ;;
            absent)    fail "A2 architecture" "$CKPT_ARCH is not in the TND model registry -- tnd_serve cannot load it" ;;
            *)         warn "A2 architecture" "$CKPT_ARCH -- registry not importable from here, unchecked" ;;
        esac

        FORMAT_OK=1
        if [ -z "$CKPT_QUANT" ] || [ "$CKPT_QUANT" = "fp8" ]; then
            pass "A3 checkpoint format" "quant_method='${CKPT_QUANT:-none}' -- the loader reads this"
        else
            FORMAT_OK=0
            fail "A3 checkpoint format" "quant_method='$CKPT_QUANT' is refused by model_loader._reject_unsupported_checkpoint_quant (supported: unquantized, or block-FP8)"
        fi

        # CAPACITY. tnd_serve has no native quantised kernels -- the loader
        # dequantises to bf16 -- so a checkpoint that fits on disk at TP=N may
        # not fit in VRAM. The residency flags are the exception, and they are
        # exactly why this arithmetic has to be printed rather than assumed.
        if [ "$CKPT_QUANT" = "fp8" ] && [ "$RESIDENT_ON" = "0" ]; then
            EXPAND="2.0"
        else
            EXPAND="1.0"
        fi
        # TWO ABSENCES, DIFFERENT CAUSES, DIFFERENT MESSAGES. A skip that says
        # "checkpoint size unknown" when the missing input was the GPU sends
        # the reader to the wrong place -- the exact failure class the rest of
        # this script exists to prevent.
        if [ "$FORMAT_OK" = "0" ]; then
            # A checkpoint the loader refuses has no meaningful per-GPU
            # footprint: the expansion factor for a layout we do not implement
            # is not a number, and printing one invites someone to believe the
            # model would fit if only the node were bigger.
            skip "A4 capacity" "not computed -- A3 refused this checkpoint's format, so its resident size is undefined"
        elif [ "${CKPT_BYTES:-0}" -le 0 ]; then
            skip "A4 capacity" "checkpoint size unknown (no model.safetensors.index.json, or the repo is gated); arithmetic not run"
        elif [ "${GPU_MEM_GIB:-0}" -le 0 ]; then
            NEED_TOTAL="$(awk -v b="$CKPT_BYTES" -v e="$EXPAND" -v n="$TP" \
                'BEGIN{printf "%d", (b/1073741824.0)*e/n}')"
            skip "A4 capacity" "needs ~${NEED_TOTAL} GiB/GPU (expand x${EXPAND} at TP=$TP) but this host has no GPU to compare against"
        else
            NEED_GIB="$(awk -v b="$CKPT_BYTES" -v e="$EXPAND" -v n="$TP" \
                'BEGIN{printf "%d", (b/1073741824.0)*e/n}')"
            if [ "$NEED_GIB" -lt "$GPU_MEM_GIB" ]; then
                pass "A4 capacity" "~${NEED_GIB} GiB/GPU needed (expand x${EXPAND} at TP=$TP) vs ${GPU_MEM_GIB} GiB available"
            else
                fail "A4 capacity" "~${NEED_GIB} GiB/GPU needed (expand x${EXPAND} at TP=$TP) exceeds ${GPU_MEM_GIB} GiB -- set --fp8-resident 1, raise TP, or pick a smaller checkpoint"
            fi
        fi
    fi

    # Expert count vs TP decides whether serve.py auto-enables hybrid EP. The
    # script pins it off: EP adds a convoy rendezvous and a 180 s bootstrap
    # timeout, and the point here is to validate TP.
    if [ "${CKPT_EXPERTS:-0}" -gt 0 ] && [ "$((CKPT_EXPERTS % TP))" -eq 0 ]; then
        note "n_routed_experts=$CKPT_EXPERTS divides TP=$TP, so serve.py would auto-enable hybrid EP; pinning TND_MOE_EP_HYBRID=0"
    fi

    if [ "$RESIDENT_ON" = "1" ]; then
        note "FP8 residency ON (TND_EXPERT_FP8_RESIDENT=1 TND_DENSE_FP8_RESIDENT=1) -- default-off in the engine, numerics unvalidated (W8A16 vs bf16)"
        note "known defect: fused_experts_fp8 takes an illegal memory access above ~2k input under residency (docs/audits/2026-09-01-fused-moe-fp8-long-context-ima.md); TND_DISABLE_FUSED_MOE=1 is the workaround"
    fi
fi

# =============================================================================
# PHASE B — the shipped library can run on THIS card
# =============================================================================
if want_phase B; then
    head1 "B — the shipped library runs here"

    if command -v tnd-status >/dev/null 2>&1; then
        TND_STATUS_OUT="$(tnd-status 2>&1 || true)"
        printf '%s\n' "$TND_STATUS_OUT" | sed 's/^/  | /' | head -30
        if printf '%s' "$TND_STATUS_OUT" | grep -q 'ACCELERATED'; then
            pass "B1 tnd-status" "ACCELERATED"
        elif printf '%s' "$TND_STATUS_OUT" | grep -q 'FALLBACK'; then
            fail "B1 tnd-status" "FALLBACK -- this GPU cannot run the accelerated path"
        else
            warn "B1 tnd-status" "neither ACCELERATED nor FALLBACK; the verdict is stale or unset"
        fi
    else
        skip "B1 tnd-status" "not installed (source checkout, not a DEB host)"
    fi

    # tnd-verify-arch is the only check that inspects the REAL library against
    # the REAL card: cuobjdump --list-elf vs nvidia-smi compute_cap, then a live
    # INT8 GEMM. --strict makes "PTX-only / JIT" a failure, which is what we
    # want: a JIT path is correct and slow, and slow-and-silent is the outcome
    # every other gate here exists to prevent.
    VERIFY_ARCH=""
    if command -v tnd-verify-arch >/dev/null 2>&1; then
        VERIFY_ARCH="tnd-verify-arch"
    elif [ -x "scripts/tnd-verify-arch.sh" ]; then
        VERIFY_ARCH="scripts/tnd-verify-arch.sh"
    fi
    if [ -n "$VERIFY_ARCH" ]; then
        "$VERIFY_ARCH" --strict 2>&1 | sed 's/^/  | /' | tail -20
        ARCH_RC="${PIPESTATUS[0]}"
        case "$ARCH_RC" in
            0) pass "B2 tnd-verify-arch" "native cubin present or the functional probe ran accelerated" ;;
            1) fail "B2 tnd-verify-arch" "this GPU cannot run the accelerated path (exit 1)" ;;
            *) warn "B2 tnd-verify-arch" "inconclusive (exit $ARCH_RC) -- the engagement markers in phase D are the backstop" ;;
        esac
    else
        skip "B2 tnd-verify-arch" "verifier not found"
    fi

    if [ -f /etc/tnd/active_abi ]; then
        pass "B3 active ABI variant" "$(tr '\n' ' ' < /etc/tnd/active_abi)"
    else
        skip "B3 active ABI variant" "/etc/tnd/active_abi absent (not a DEB host, or no variant activated)"
    fi
fi

# =============================================================================
# PHASE C — launch N ranks, reach /health on rank 0
# =============================================================================
if want_phase C; then
    head1 "C — launch $TP rank(s)"

    if [ "$ATTACH" = "1" ]; then
        skip "C1 launch" "--attach: using the server already on port $PORT"
    else
        # USE THE LAUNCHER, NOT BARE PYTHON. tnd-serve-launch resolves the venv,
        # the torch-ABI variant and tnd-cuda-env -- which is what puts nvcc,
        # ninja and (where it is both needed AND usable) TRITON_PTXAS_PATH on
        # PATH. Without it the arm may load no ops library at all.
        if command -v tnd-serve-launch >/dev/null 2>&1; then
            SERVE_CMD=(tnd-serve-launch --)
            note "launcher: tnd-serve-launch"
        else
            SERVE_CMD=(python3 -m tnd.serve)
            warn "C0 launcher" "tnd-serve-launch absent -- falling back to 'python3 -m tnd.serve'; the ops library and FlashInfer image may be missing"
        fi

        # Keep ALL GPUs visible to EVERY rank. serve.py calls
        # torch.cuda.set_device(tp_rank); pinning one device per process gives
        # 'invalid device ordinal' for rank > 0.
        ALL_GPUS="$(seq -s, 0 $((TP - 1)))"

        RESIDENT_ENV=()
        if [ "$RESIDENT_ON" = "1" ]; then
            RESIDENT_ENV=(TND_EXPERT_FP8_RESIDENT=1 TND_DENSE_FP8_RESIDENT=1)
        fi

        stop_ranks
        for r in $(seq 0 $((TP - 1))); do
            log="$(rank_log "$r")"
            : > "$log"
            env CUDA_VISIBLE_DEVICES="$ALL_GPUS" \
                TND_TP_WORLD_SIZE="$TP" \
                TND_TP_RANK="$r" \
                TND_TP_MASTER_ADDR=127.0.0.1 \
                TND_TP_MASTER_PORT="$TP_MASTER_PORT" \
                TND_MOE_EP_HYBRID=0 \
                "${RESIDENT_ENV[@]}" \
                "${SERVE_CMD[@]}" \
                  --engine tnd --model "$MODEL" --dtype "$DTYPE" \
                  --host 0.0.0.0 --port "$((PORT + r))" \
                  --tensor-parallel-size "$TP" --tp-rank "$r" \
                  --tp-master-addr 127.0.0.1 --tp-master-port "$TP_MASTER_PORT" \
                  --max-num-seqs "$MAX_NUM_SEQS" \
                  --trust-remote-code > "$log" 2>&1 &
            RANK_PIDS+=("$!")
        done
        note "spawned ${#RANK_PIDS[@]} rank(s); logs in $LOGDIR"
    fi

    # READINESS IS /health ON RANK 0, NOT A SLEEP. Weight load for a large MoE
    # is minutes to tens of minutes; a fixed sleep either wastes the difference
    # or reports a failure that was only slowness. Poll, and fail loudly with
    # the log tail if a rank dies on the way.
    waited=0
    ready=0
    while [ "$waited" -lt "$READY_TIMEOUT" ]; do
        if curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            ready=1; break
        fi
        if [ "$ATTACH" = "0" ] && [ "${#RANK_PIDS[@]}" -gt 0 ]; then
            dead=""
            for i in "${!RANK_PIDS[@]}"; do
                kill -0 "${RANK_PIDS[$i]}" 2>/dev/null || dead="$dead $i"
            done
            if [ -n "$dead" ]; then
                fail "C2 readiness" "rank(s)$dead exited before /health answered"
                for i in $dead; do tail_log "$(rank_log "$i")" 30; done
                break
            fi
        fi
        sleep 5; waited=$((waited + 5))
    done

    if [ "$ready" = "1" ]; then
        pass "C2 readiness" "/health answered after ${waited}s: $(curl -s -m 5 "http://127.0.0.1:$PORT/health")"
    elif [ "$waited" -ge "$READY_TIMEOUT" ]; then
        fail "C2 readiness" "/health did not answer within ${READY_TIMEOUT}s"
        tail_log "$(rank_log 0)" 40
    fi
fi

# =============================================================================
# PHASE D — the C++ core and the TP collectives engaged, on every rank
# =============================================================================
#
# Order matters: the [TND-ENGAGE][core] markers fire on FIRST INVOCATION of each
# op, so they cannot appear until traffic has flowed. Phase E sends that
# traffic; this phase runs the rendezvous checks now (they fire at init) and
# re-checks the op markers at the end.
if want_phase D; then
    head1 "D — the cores engaged"

    if [ "$TP" -gt 1 ]; then
        # Every rank must speak. If only rank 0 does, the others never spawned
        # and rank 0 is waiting on a rendezvous that will not complete.
        missing=""
        for r in $(seq 0 $((TP - 1))); do
            log="$(rank_log "$r")"
            if ! grep -qE 'tnd_tp (bootstrap|NCCL communicator LIVE)' "$log" 2>/dev/null; then
                missing="$missing $r"
            fi
        done
        if [ -z "$missing" ]; then
            pass "D1 TP collectives" "all $TP rank(s) logged tnd_tp bootstrap / NCCL communicator LIVE"
        else
            fail "D1 TP collectives" "no tnd_tp marker from rank(s)$missing -- those ranks never joined the group"
            for r in $missing; do tail_log "$(rank_log "$r")" 20; done
        fi
    else
        skip "D1 TP collectives" "TP=1, no collectives expected"
    fi

    # FLASHINFER: TWO REASONS IT CAN BE ABSENT, AND ONLY ONE IS A DEFECT.
    #   * the library did not import  -> the install broke; any number is invalid
    #   * it imported, but this model's (head_size, page_size) is outside
    #     FLASHINFER_SUPPORTED {(128,16),(64,16)} -> paged_attention IS the
    #     correct path for this shape and demoting the arm would be wrong.
    # MLA models (DeepSeek, GLM-5.x) land in the second case by construction:
    # the absorbed head size is kv_lora_rank + qk_rope_head_dim = 576.
    RANK0_LOG="$(rank_log 0)"
    if grep -qE '\[TND-ENGAGE\]\[py\] flashinfer_[a-z_]+ LIVE' "$RANK0_LOG" 2>/dev/null; then
        pass "D2 FlashInfer decode" "$(grep -m1 -oE 'flashinfer_[a-z_]+ LIVE' "$RANK0_LOG")"
    elif grep -q 'flashinfer UNAVAILABLE' "$RANK0_LOG" 2>/dev/null; then
        fail "D2 FlashInfer decode" "import failed -- long-context decode fell back to paged_attention_v1, the kernel FlashInfer replaces"
        grep -m1 'flashinfer UNAVAILABLE' "$RANK0_LOG" | sed 's/^/  | /'
    else
        warn "D2 FlashInfer decode" "no marker, but no import failure either -- this model's (head_size, page_size) is outside FLASHINFER_SUPPORTED, so paged_attention is correct"
    fi
fi

# =============================================================================
# PHASE E — the OpenAI surface answers
# =============================================================================
if want_phase E; then
    head1 "E — the OpenAI surface"
    BASE="http://127.0.0.1:$PORT"

    # E1 — /v1/models. The served id, not whatever a request body claims: the
    # handler overwrites `model` with model_id_, so a typo in the body is
    # invisible and this is the only place the real id is stated.
    MODELS_OUT="$(curl -s -m 15 "$BASE/v1/models" 2>&1)"
    if printf '%s' "$MODELS_OUT" | grep -q '"id"'; then
        pass "E1 /v1/models" "$(printf '%s' "$MODELS_OUT" | tr -d '\n' | cut -c1-120)"
    else
        fail "E1 /v1/models" "unexpected body: $(printf '%s' "$MODELS_OUT" | head -c 200)"
    fi

    # E2 — non-streaming chat. The chat endpoint applies the checkpoint's chat
    # template server-side; /v1/completions does not.
    CHAT_BODY='{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"max_tokens":16,"temperature":0}'
    CHAT_OUT="$(curl -s -m 180 -w '\n%{http_code}' "$BASE/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$CHAT_BODY" 2>&1)"
    CHAT_CODE="$(printf '%s' "$CHAT_OUT" | tail -n1)"
    CHAT_JSON="$(printf '%s' "$CHAT_OUT" | sed '$d')"
    CHAT_TEXT="$(printf '%s' "$CHAT_JSON" | python3 -c '
import json,sys
try:
    d = json.load(sys.stdin)
    print((d["choices"][0]["message"]["content"] or "").strip())
except Exception:
    print("")' 2>/dev/null)"
    if [ "$CHAT_CODE" = "200" ] && [ -n "$CHAT_TEXT" ]; then
        pass "E2 chat (non-stream)" "200, $(printf '%s' "$CHAT_TEXT" | head -c 60)"
    elif [ "$CHAT_CODE" = "503" ]; then
        fail "E2 chat (non-stream)" "503 -- the serve loop is stopping or stopped; the request was never enqueued"
    else
        fail "E2 chat (non-stream)" "HTTP $CHAT_CODE, empty or unparseable content: $(printf '%s' "$CHAT_JSON" | head -c 200)"
    fi

    # E3 — streaming, with the terminal usage chunk. OpenAI sends that chunk
    # with an EMPTY choices array, so a client that skips empty-delta chunks
    # must read usage BEFORE the skip. Asserting on it here is what proves the
    # SSE path produced real token accounting and not just bytes.
    SSE_FILE="$LOGDIR/sse.txt"
    STREAM_BODY='{"model":"'"$MODEL"'","messages":[{"role":"user","content":"Count from one to ten."}],"max_tokens":64,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
    curl -N -s -m 180 "$BASE/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$STREAM_BODY" > "$SSE_FILE" 2>&1
    SSE_EVAL="$(python3 - "$SSE_FILE" <<'PY' 2>/dev/null || echo "0 0 0"
import json, sys
deltas = usage_ct = done = 0
for line in open(sys.argv[1], errors="replace"):
    if not line.startswith("data:"):
        continue
    payload = line[5:].strip()
    if payload == "[DONE]":
        done = 1
        continue
    try:
        obj = json.loads(payload)
    except Exception:
        continue
    # Read usage BEFORE any empty-choices skip -- that is the whole point.
    if obj.get("usage"):
        usage_ct = obj["usage"].get("completion_tokens") or 0
    for ch in obj.get("choices") or []:
        if (ch.get("delta") or {}).get("content"):
            deltas += 1
print(deltas, usage_ct, done)
PY
)"
    read -r SSE_DELTAS SSE_USAGE SSE_DONE <<< "$SSE_EVAL"
    if [ "${SSE_DELTAS:-0}" -ge 2 ] && [ "${SSE_DONE:-0}" = "1" ]; then
        if [ "${SSE_USAGE:-0}" -gt 0 ]; then
            pass "E3 chat (SSE + usage)" "$SSE_DELTAS delta frames, [DONE] seen, usage.completion_tokens=$SSE_USAGE"
        else
            warn "E3 chat (SSE + usage)" "$SSE_DELTAS delta frames and [DONE], but no terminal usage chunk"
        fi
    else
        fail "E3 chat (SSE + usage)" "$SSE_DELTAS delta frame(s), [DONE]=$SSE_DONE -- streaming did not complete"
        tail_log "$SSE_FILE" 15
    fi

    # E4 — /v1/completions, which applies NO chat template. Worth exercising
    # separately: a model that answers on /v1/chat/completions and produces
    # self-conversation here means the template, not the engine, is the seam.
    COMP_BODY='{"model":"'"$MODEL"'","prompt":"def fibonacci(n):","max_tokens":48,"temperature":0}'
    COMP_OUT="$(curl -s -m 180 -w '\n%{http_code}' "$BASE/v1/completions" \
        -H 'Content-Type: application/json' -d "$COMP_BODY" 2>&1)"
    COMP_CODE="$(printf '%s' "$COMP_OUT" | tail -n1)"
    COMP_TEXT="$(printf '%s' "$COMP_OUT" | sed '$d' | python3 -c '
import json,sys
try:
    print((json.load(sys.stdin)["choices"][0]["text"] or "").strip())
except Exception:
    print("")' 2>/dev/null)"
    if [ "$COMP_CODE" = "200" ] && [ -n "$COMP_TEXT" ]; then
        pass "E4 /v1/completions" "200, $(printf '%s' "$COMP_TEXT" | tr '\n' ' ' | head -c 60)"
    else
        fail "E4 /v1/completions" "HTTP $COMP_CODE, empty or unparseable text"
    fi

    # E5 — a malformed body must be 400, not 500 and not a hang. The handler
    # decodes before it does anything else precisely so this is cheap.
    BAD_CODE="$(curl -s -m 30 -o /dev/null -w '%{http_code}' "$BASE/v1/chat/completions" \
        -H 'Content-Type: application/json' -d '{not json' 2>&1)"
    if [ "$BAD_CODE" = "400" ]; then
        pass "E5 malformed body" "400 invalid_request_error, as the decode phase promises"
    else
        warn "E5 malformed body" "HTTP $BAD_CODE (expected 400)"
    fi
fi

# =============================================================================
# PHASE F — nothing was degraded, and the core markers are now readable
# =============================================================================
if want_phase F; then
    head1 "F — engagement and integrity"
    RANK0_LOG="$(rank_log 0)"

    # THE CORE MARKERS, READ AFTER TRAFFIC. engage_mark fires on the FIRST
    # invocation of each op, from the shared C++ core, so this is the single
    # source of truth for "our core executed this engine's decode path".
    if grep -qE '\[TND-ENGAGE\]\[core\]' "$RANK0_LOG" 2>/dev/null; then
        pass "F1 C++ core engaged" "$(grep -cE '\[TND-ENGAGE\]\[core\]' "$RANK0_LOG") marker(s)"
        grep -m 10 -E '\[TND-ENGAGE\]\[core\]' "$RANK0_LOG" | sed 's/^/  | /'
    else
        fail "F1 C++ core engaged" "no [TND-ENGAGE][core] line after serving traffic -- the model ran an eager path; the tokens are real, the acceleration is not"
    fi

    # THE VOID GATE. A forward exception fails the whole in-flight batch. The
    # server drains, closes acceptance and exits non-zero -- but a run that
    # crashed partway still wrote whatever numbers it produced first, and those
    # measure a truncated workload. That is a LIE, not merely a bad number.
    # `grep -c` PRINTS 0 AND EXITS 1 when nothing matches, so `|| echo 0`
    # yields the two-line string "0\n0", `[ -gt ]` then fails with "integer
    # expected", and the `if` takes the ELSE branch -- reporting PASS on a run
    # that degraded. The void gate would never fire. Take grep's own output,
    # keep only the first line, and default an empty capture to 0.
    DEGRADED_LINE="$(grep -m1 -F '[TND-DEGRADED]' "$RANK0_LOG" 2>/dev/null || true)"
    DEGRADED_HITS="$(grep -c 'forward_cb: model forward raised' "$RANK0_LOG" 2>/dev/null | head -n1 | tr -cd '0-9')"
    DEGRADED_HITS="${DEGRADED_HITS:-0}"
    if [ -n "$DEGRADED_LINE" ] || [ "$DEGRADED_HITS" -gt 0 ]; then
        fail "F2 no degraded batches" "$DEGRADED_LINE (forward_cb hits=$DEGRADED_HITS) -- VOIDED"
        grep -m3 'forward_cb: model forward raised' "$RANK0_LOG" | sed 's/^/  | /'
    else
        pass "F2 no degraded batches" "no [TND-DEGRADED], no forward_cb exception"
    fi

    # An illegal memory access is sticky and asynchronous: the error the
    # operator sees names a later cuBLAS call on an unrelated bf16 Linear. Look
    # for the true signature as well as the misleading one.
    if grep -qE 'illegal memory access|CUBLAS_STATUS_EXECUTION_FAILED' "$RANK0_LOG" 2>/dev/null; then
        fail "F3 no CUDA faults" "illegal access / cuBLAS execution failure in the log -- re-run with CUDA_LAUNCH_BLOCKING=1 for the true site; under FP8 residency see docs/audits/2026-09-01-fused-moe-fp8-long-context-ima.md"
        grep -m3 -E 'illegal memory access|CUBLAS_STATUS_EXECUTION_FAILED' "$RANK0_LOG" | sed 's/^/  | /'
    else
        pass "F3 no CUDA faults" "no illegal access, no cuBLAS execution failure"
    fi

    printf '\n  engagement telemetry (first 30 lines):\n'
    grep -m 30 -E 'TND-ENGAGE|LIVE|TndScheduler|fp8_w8a8_linear|int8_w8a8_linear' "$RANK0_LOG" 2>/dev/null \
        | sed 's/^/  | /' || printf '  | (no engagement markers)\n'
fi

# =============================================================================
# Verdict
# =============================================================================
head1 "verdict"
for r in "${RESULTS[@]}"; do
    IFS='|' read -r st name detail <<< "$r"
    printf '  %-5s %-44s %s\n' "$st" "$name" "$detail"
done

if [ "$KEEP_ALIVE" = "1" ]; then
    printf '\n  --keep-alive: %s rank(s) left running; stop them with\n' "$TP"
    printf '    for p in $(seq %s %s); do fuser -k -n tcp $p; done\n' "$PORT" "$((PORT + TP - 1))"
fi

if [ "$FAILED" = "1" ]; then
    printf '\n\033[31mFAILED\033[0m -- at least one check did not pass. Logs: %s\n\n' "$LOGDIR"
    exit 1
fi
printf '\n\033[32mALL CHECKS PASSED\033[0m -- logs: %s\n\n' "$LOGDIR"
exit 0

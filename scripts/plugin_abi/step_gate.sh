#!/usr/bin/env bash
# step_gate.sh -- the step-2 gate on the host replay (D46 step 2; Hillel's decision 2026-11-24).
#
# Usage: scripts/plugin_abi/step_gate.sh BASE_REF [HEAD_REF]
#        scripts/plugin_abi/step_gate.sh --self-test
#   --self-test  checks the provider-call verdict on eight written cases and exits 0 or 1.
#                No build, no valgrind; see self_test below.
#   BASE_REF  the baseline commit (the plugin-host baseline: 4526a66d1aa90b2bd533b9a5f155dc463fcff9fd).
#   HEAD_REF  the commit to judge; default: the working tree.
#
# For each side it builds tests/bench_serve_loop_replay.cpp and the fake clock
# (tests/tools/fake_steady_clock.cpp), then:
#   1. DRIVER instructions per driver iteration: callgrind Ir inside
#      ServeLoop::run_iteration_for_test, minus the replay's stub forward
#      (tnd_gate_stub_forward, the fake model: a byte-wise hash of the batch arrays).
#      callgrind gets two --toggle-collect patterns: the first turns counting on inside
#      run_iteration_for_test, the second turns it off inside the stub. Run twice per
#      side under `env -i LD_BIND_NOW=1 LD_PRELOAD=<fake clock> setarch -R`. The two runs
#      of a side must be equal; head must be within 0.1 % of base ON THIS NUMBER. (perf
#      stat needs a CPU PMU.)
#      Both judged sides run with NO plugin config and the same environment, so the two
#      processes are set up alike (decision H9). callgrind repeats to the instruction
#      only for one binary in one process set-up. The count also moves with where the
#      libraries are mapped and with the heap's state when the first iteration starts:
#      glibc malloc walks different free lists, and an abseil hash table probes from a
#      slot salted with its own heap address. Measured 2026-11-26 on one base build,
#      1829 iterations: one more environment variable +18 Ir in total; a longer --csv
#      path or a longer path to the binary 0; one more preloaded library +2.6 and
#      +11.5 Ir per iteration; on head, reading an empty plugin config +16.8 Ir per
#      iteration and loading the every-kind fixture +31.4, with zero provider calls.
#      Two builds of one source also differ (15.3 Ir per iteration seen; cause
#      UNMEASURED). So a number from one invocation is not compared with another's.
#      A third run per side counts the total, stub included, as the gate did before
#      the stub was excluded. It is printed and written to the JSON for continuity and is not judged.
#   2. bytes per step: the replay's per-iteration CSV (rows, tokens, bytes of the
#      arrays a step uploads, their hash). Head's file must equal base's.
#   3. provider calls per step: a build with a plugin host prints `provider_calls=N`
#      (calls counted through tnd_ph_count_call). N must be 0, and a build with a plugin
#      host that prints no count FAILS. A build with no plugin host shows n/a.
#      TND_GATE_FIXTURE=every_kind builds the fixture plugin of every kind, loads it
#      through a config the gate writes to $OUT, and reads `fixture_calls=M`, the plugin's
#      own count. M must equal N. (TND_GATE_PLUGIN_CONFIG with TND_GATE_FIXTURE_LIB names
#      a config and its library by hand instead.) $OUT must not sit under a group- or
#      world-writable directory: the host refuses such a config and such a library, so
#      the gate checks $OUT first and exits 2.
#      A side with a plugin config gets one MORE run, with the config loaded. That run
#      gives the two counts, and its step file must equal the same side's file from the
#      run with no config. Its driver instructions are printed and NOT judged: they hold
#      the set-up term above, which is not driver code.
#
# A base commit from before the harness gets it overlaid: the harness files and the
# run_iteration_for_test hunk come from TND_GATE_HARNESS_REF (default: the commit that
# added tests/bench_serve_loop_replay.cpp), applied with `git apply --3way`.
#
# Two settings for a change that is meant to cut host work:
#   TND_GATE_VOCAB=V   the replay sizes a token mask for V tokens and counts the mask bytes
#                      a step copies to the GPU (default 0: no mask, as before).
#   TND_GATE_EXPECT=less  instructions may fall without limit (a rise is still held to
#                      0.1 %), and bytes pass when every iteration has the same rows and
#                      tokens and head's bytes are no higher than base's on every row.
#
# Exit 0: every number passes. 1: a number fails. 2: the gate could not run.
# Output goes to stdout and to $OUT/step_gate.json (OUT defaults to build-gate/).
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
fail=0
say() { printf '%s\n' "$*"; }

# has_host SRC: true when that side's source has a plugin host. Such a build MUST print
# a provider-call count (D46, "The step 2 gate harness").
has_host() { [[ -f $1/csrc/plugin_host/plugin_host.h ]]; }

# read_counts LOG: sets M_CALLS (what the host counted: tnd_ph_count_call, summed over
# the kinds) and M_FX (the fixture plugin's own count) from a replay's output. Each is
# `none` when the replay did not print it.
read_counts() {
  M_CALLS=$(sed -n 's/.*provider_calls=\([0-9]*\).*/\1/p' "$1")
  M_FX=$(sed -n 's/.*fixture_calls=\([0-9]*\).*/\1/p' "$1")
  M_CALLS=${M_CALLS:-none}; M_FX=${M_FX:-none}
}

# Provider calls. A side with no plugin host has no count (n/a). A side WITH a plugin host
# must print one: a missing count fails, so a replay that lost its tnd_ph_load cannot
# pass by saying nothing. With a fixture loaded, the fixture's own count must be printed
# and must equal the host's: a difference is a call site that did not count. Both must be 0.
calls_verdict() {
  local side=$1 src=$2 calls=$3 fx=$4 lib=FIXTURE_LIB_$1
  if ! has_host "$src"; then
    printf -v "CALLS_SHOWN_$side" n/a; printf -v "FX_SHOWN_$side" n/a; return
  fi
  printf -v "CALLS_SHOWN_$side" '%s' "$calls"
  printf -v "FX_SHOWN_$side" '%s' "$([[ -n ${!lib} ]] && echo "$fx" || echo n/a)"
  if [[ $calls == none ]]; then
    say "FAIL provider calls: $side has a plugin host and its replay printed no provider_calls="; fail=1
    return
  fi
  if [[ $calls != 0 ]]; then say "FAIL provider calls per step: $side made $calls"; fail=1; fi
  if [[ -n ${!lib} ]]; then
    if [[ $fx == none ]]; then
      say "FAIL provider calls: $side loaded a fixture and its replay printed no fixture_calls="; fail=1
    elif [[ $fx != "$calls" ]]; then
      say "FAIL provider calls: $side's host counted $calls, the fixture counted $fx"; fail=1
    fi
  fi
}
# self_test: runs read_counts and calls_verdict, the code the gate itself runs, on
# replay output written here, and checks each verdict. No build and no valgrind. It also
# checks that this tree's replay still prints the two lines read_counts looks for.
# tests/test_plugin_host.cpp runs it (PluginHost.TheStepGateFailsAHostBuildWithNoCount).
self_test() {
  local t bad=0 host nohost lib
  t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
  host=$t/host nohost=$t/nohost lib=$t/libfx.so
  mkdir -p "$host/csrc/plugin_host" "$nohost"; : >"$host/csrc/plugin_host/plugin_host.h"
  # case NAME WANT SRC FIXTURE_LIB LINE...: the lines are a replay's output.
  case_() {
    local name=$1 want=$2 src=$3 out
    FIXTURE_LIB_t=$4; shift 4
    printf '%s\n' "replay: iterations=7 requests=3 tokens_out=9" "$@" >"$t/log"
    read_counts "$t/log"
    fail=0; out=$(calls_verdict t "$src" "$M_CALLS" "$M_FX"); fail=0
    calls_verdict t "$src" "$M_CALLS" "$M_FX" >/dev/null
    if [[ $fail == "$want" ]]; then
      echo "self-test ok   $name -> fail=$fail"
    else
      echo "self-test FAIL $name: fail=$fail, expected $want; the gate said: ${out:-nothing}"; bad=1
    fi
  }
  local c0="replay: provider_calls=0 dlopens=0" c3="replay: provider_calls=3 dlopens=1"
  case_ "no plugin host, no count (n/a)"            0 "$nohost" ""
  case_ "plugin host, count 0"                      0 "$host" ""     "$c0"
  case_ "plugin host, no provider_calls= line"      1 "$host" ""
  case_ "plugin host, count 3"                      1 "$host" ""     "$c3"
  case_ "fixture loaded, host 0 and fixture 0"      0 "$host" "$lib" "$c0" "replay: fixture_calls=0"
  case_ "fixture loaded, no fixture_calls= line"    1 "$host" "$lib" "$c0"
  case_ "fixture loaded, host 0 and fixture 2"      1 "$host" "$lib" "$c0" "replay: fixture_calls=2"
  case_ "fixture loaded, no provider_calls= line"   1 "$host" "$lib" "replay: fixture_calls=0"
  # The real tree: has_host must find this tree's plugin host, and the replay must
  # still print both lines, or every case above tests a format nothing writes.
  if has_host "$ROOT"; then
    echo "self-test ok   has_host finds $ROOT/csrc/plugin_host/plugin_host.h"
    local line
    for line in 'replay: provider_calls=%llu' 'replay: fixture_calls=%lu'; do
      if grep -qF "$line" "$ROOT/tests/bench_serve_loop_replay.cpp"; then
        echo "self-test ok   the replay prints \"$line\""
      else
        echo "self-test FAIL tests/bench_serve_loop_replay.cpp no longer prints \"$line\""; bad=1
      fi
    done
  else
    echo "self-test FAIL has_host does not find a plugin host in $ROOT"; bad=1
  fi
  exit $bad
}
if [[ ${1:-} == --self-test ]]; then self_test; fi

BASE_REF=${1:?usage: step_gate.sh BASE_REF [HEAD_REF] | step_gate.sh --self-test}
HEAD_REF=${2:-WORKTREE}
OUT=${OUT:-$ROOT/build-gate}
REQUESTS=${TND_GATE_REQUESTS:-192}
SEED=${TND_GATE_SEED:-1}
TOL_PPM=${TND_GATE_TOL_PPM:-1000} # 0.1 %
VOCAB=${TND_GATE_VOCAB:-0}
EXPECT=${TND_GATE_EXPECT:-same}
mkdir -p "$OUT"

# out_dir_ok: with a plugin config in play, the host refuses a config or a library whose
# real path has a group- or world-writable directory in it, or one owned by another user
# (csrc/plugin_host/hygiene.cpp). The gate writes both under $OUT, so say so now and exit
# 2, before two builds, rather than fail inside the replay.
out_dir_ok() {
  local d uid mode
  d=$(realpath "$OUT")
  while :; do
    read -r uid mode < <(stat -c '%u %a' "$d")
    if (( uid != 0 && uid != EUID )); then
      echo "step_gate: OUT: $d is owned by uid $uid; the plugin host loads nothing under it." \
           "Set OUT to a directory owned by root or by you" >&2
      exit 2
    fi
    if (( (8#$mode & 8#022) != 0 )); then
      echo "step_gate: OUT: $d is group- or world-writable (mode $mode); the plugin host" \
           "loads nothing under it. Set OUT to a directory only you can write" >&2
      exit 2
    fi
    [[ $d == / ]] && break
    d=$(dirname "$d")
  done
}
if [[ -n ${TND_GATE_FIXTURE:-} ]]; then out_dir_ok; fi

need() { command -v "$1" >/dev/null || { echo "step_gate: $1 not found" >&2; exit 2; }; }
need cmake; need ninja; need valgrind; need setarch; need git

HARNESS_FILES=(tests/bench_serve_loop_replay.cpp tests/tools/fake_steady_clock.cpp)
# The harness files come whole from TND_GATE_HARNESS_REF (default: the newest commit in
# this tree that changed them), on BOTH sides, so base and head always run the same
# replay. The run_iteration_for_test hunk comes from the commit that added the replay.
harness_ref() {
  if [[ -n ${TND_GATE_HARNESS_REF:-} ]]; then echo "$TND_GATE_HARNESS_REF"; return; fi
  git -C "$ROOT" log -1 --format=%H -- "${HARNESS_FILES[@]}"
}
harness_add_commit() {
  git -C "$ROOT" log --diff-filter=A --format=%H "$1" -- tests/bench_serve_loop_replay.cpp | tail -1
}

# prepare SIDE REF -> prints the source dir for that side
prepare() {
  local side=$1 ref=$2 src
  if [[ $ref == WORKTREE ]]; then echo "$ROOT"; return; fi
  src=$OUT/src-$side
  if [[ -d $src ]]; then git -C "$ROOT" worktree remove --force "$src" >/dev/null 2>&1 || rm -rf "$src"; fi
  git -C "$ROOT" worktree add --detach "$src" "$ref" >/dev/null 2>&1
  local h; h=$(harness_ref)
  if [[ -z $h ]]; then echo "step_gate: no harness is committed to overlay" >&2; exit 2; fi
  if ! grep -q run_iteration_for_test "$src/csrc/server/serve_loop.h"; then
    local h0; h0=$(harness_add_commit "$h")
    git -C "$ROOT" diff "$h0^" "$h0" -- "${HARNESS_FILES[@]}" csrc/server/serve_loop.h \
        csrc/server/serve_loop.cpp CMakeLists.txt | git -C "$src" apply --3way - >&2 \
      || { echo "step_gate: could not overlay the harness from $h0 onto $ref" >&2; exit 2; }
    echo "step_gate: $side ($ref) has no harness; overlaid it from ${h0:0:12}" >&2
  fi
  local f
  for f in "${HARNESS_FILES[@]}"; do git -C "$ROOT" show "$h:$f" >"$src/$f"; done
  echo "step_gate: $side runs the replay of ${h:0:12}" >&2
  echo "$src"
}

# build SIDE SRC -> prints the build dir
build() {
  local side=$1 src=$2
  local b=$OUT/build-$side
  cmake -S "$src" -B "$b" -G Ninja -DTND_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 >"$OUT/cmake-$side.log" 2>&1 \
    || { echo "step_gate: cmake failed for $side, see $OUT/cmake-$side.log" >&2; exit 2; }
  ninja -C "$b" tnd_serve_loop_replay tnd_fake_steady_clock >"$OUT/ninja-$side.log" 2>&1 \
    || { echo "step_gate: build failed for $side, see $OUT/ninja-$side.log" >&2; exit 2; }
  echo "$b"
}

# fixture SIDE SRC BUILD: with TND_GATE_FIXTURE=every_kind, build the fixture plugin that
# provides every kind on a side that has a plugin host, and write a config that loads it.
# Sets PLUGIN_CONFIG_<side> and FIXTURE_LIB_<side>. A side with no plugin host gets
# neither: its replay loads nothing. TND_GATE_PLUGIN_CONFIG and TND_GATE_FIXTURE_LIB name
# a config and a library by hand instead; they too reach only a side with a plugin host.
fixture() {
  local side=$1 src=$2 b=$3 cfg="" lib=""
  if has_host "$src"; then
    cfg=${TND_GATE_PLUGIN_CONFIG:-}
    lib=${TND_GATE_FIXTURE_LIB:-}
    if [[ -n ${TND_GATE_FIXTURE:-} ]]; then
      ninja -C "$b" "tnd_fx_$TND_GATE_FIXTURE" >>"$OUT/ninja-$side.log" 2>&1 \
        || { echo "step_gate: no fixture tnd_fx_$TND_GATE_FIXTURE in $side, see $OUT/ninja-$side.log" >&2; exit 2; }
      lib=$b/test_plugins/libtnd_fx_$TND_GATE_FIXTURE.so
      cfg=$OUT/plugins-$side.json
      # Every kind the fixture provides is listed, so the role loads it for each.
      printf '{"version":1,"plugins":[{"name":"fx","path":"%s","kinds":[%s]}]}\n' "$lib" \
        "$ALL_KINDS" >"$cfg"
      chmod 0644 "$cfg"
    fi
  fi
  printf -v "PLUGIN_CONFIG_$side" '%s' "$cfg"
  printf -v "FIXTURE_LIB_$side" '%s' "$lib"
}
# The 16 kind names of csrc/plugin_host/builtins.cpp, read from the head source so the
# list cannot drift from the host that parses it.
all_kinds() {
  sed -n 's/^ *{TND_KIND_[A-Z_]*, "\([a-z_]*\)".*/"\1"/p' "$1/csrc/plugin_host/builtins.cpp" | paste -sd, -
}

# measure SIDE BUILD RUN [total|plugin]
# Sets M_IR, M_ITERS, M_CALLS and M_FX. It is called in this shell, never in a pipe or a
# $(...): a replay that cannot run must end the gate with exit 2, and an `exit` inside a
# subshell ends only the subshell.
#   (no 4th word)  the judged run: no plugin config, the stub forward left out of M_IR.
#   total          no plugin config, the stub forward counted.
#   plugin         the side's plugin config and fixture library are loaded; stub left out.
#                  The step file goes to steps-SIDE-plugin.csv.
# M_CALLS and M_FX come from read_counts.
STUB_FN='*tnd_gate_stub_forward*'
measure() {
  local side=$1 b=$2 run=$3 mode=${4:-driver}
  local log=$OUT/cg-$side-$run.log csv=$OUT/steps-$side.csv
  local stub_off=(--toggle-collect="$STUB_FN")
  [[ $mode == total ]] && stub_off=()
  # Only a `plugin` run gets the config the replay loads before its first iteration and
  # the fixture library whose own call count it prints. Every other run of both sides
  # has the same environment, so base and head are set up alike.
  local plugin_env=()
  if [[ $mode == plugin ]]; then
    local cfg=PLUGIN_CONFIG_$side lib=FIXTURE_LIB_$side
    [[ -n ${!cfg} ]] && plugin_env+=(TND_PLUGIN_CONFIG="${!cfg}")
    [[ -n ${!lib} ]] && plugin_env+=(TND_GATE_FIXTURE_LIB="${!lib}")
    csv=$OUT/steps-$side-plugin.csv
  fi
  env -i LD_BIND_NOW=1 LD_PRELOAD="$b/libtnd_fake_steady_clock.so" \
    "${plugin_env[@]}" setarch "$(uname -m)" -R \
    valgrind --tool=callgrind --callgrind-out-file="$OUT/callgrind-$side-$run.out" \
    --toggle-collect='*run_iteration_for_test*' "${stub_off[@]}" \
    "$b/tnd_serve_loop_replay" --requests "$REQUESTS" --seed "$SEED" --vocab "$VOCAB" \
    --csv "$csv" >"$log" 2>&1 \
    || { echo "step_gate: replay failed for $side (run $run), see $log:" >&2
         grep -v '^==' "$log" | tail -3 >&2 || true; exit 2; }
  M_IR=$(sed -n 's/.*Collected : \([0-9]*\).*/\1/p' "$log" | tail -1)
  M_ITERS=$(sed -n 's/.*replay: iterations=\([0-9]*\).*/\1/p' "$log")
  read_counts "$log"
  if [[ -z $M_IR || -z $M_ITERS ]]; then
    echo "step_gate: no instruction or iteration count in $log" >&2; exit 2
  fi
}

SRC_BASE=$(prepare base "$BASE_REF")
SRC_HEAD=$(prepare head "$HEAD_REF")
B_BASE=$(build base "$SRC_BASE")
B_HEAD=$(build head "$SRC_HEAD")
ALL_KINDS=""
if [[ -n ${TND_GATE_FIXTURE:-} ]]; then
  has_host "$SRC_HEAD" || { echo "step_gate: TND_GATE_FIXTURE needs a plugin host in head" >&2; exit 2; }
  ALL_KINDS=$(all_kinds "$SRC_HEAD")
fi
fixture base "$SRC_BASE" "$B_BASE"
fixture head "$SRC_HEAD" "$B_HEAD"

measure base "$B_BASE" 1; IR_B1=$M_IR IT_B=$M_ITERS CALLS_B=$M_CALLS FX_B=$M_FX
measure base "$B_BASE" 2; IR_B2=$M_IR
measure head "$B_HEAD" 1; IR_H1=$M_IR IT_H=$M_ITERS CALLS_H=$M_CALLS FX_H=$M_FX
measure head "$B_HEAD" 2; IR_H2=$M_IR
measure base "$B_BASE" total total; TOT_B=$M_IR
measure head "$B_HEAD" total total; TOT_H=$M_IR
# The plugin arm: one more run for each side that has a plugin config. Its counts replace
# the counts of the run with no config in the provider-call verdict.
IRP_base="" IRP_head=""
if [[ -n $PLUGIN_CONFIG_base ]]; then
  measure base "$B_BASE" plugin plugin; IRP_base=$M_IR CALLS_B=$M_CALLS FX_B=$M_FX
fi
if [[ -n $PLUGIN_CONFIG_head ]]; then
  measure head "$B_HEAD" plugin plugin; IRP_head=$M_IR CALLS_H=$M_CALLS FX_H=$M_FX
fi
STUB_B=$((TOT_B - IR_B1))
STUB_H=$((TOT_H - IR_H1))
# A replay with no tnd_gate_stub_forward (an old TND_GATE_HARNESS_REF) would be judged
# on the total without saying so. Refuse it.
if (( STUB_B <= 0 || STUB_H <= 0 )); then
  echo "step_gate: the stub forward was not excluded (stub Ir base $STUB_B, head $STUB_H);" \
       "the replay must define tnd_gate_stub_forward" >&2
  exit 2
fi

[[ $IR_B1 == "$IR_B2" ]] || { say "FAIL base runs differ: $IR_B1 vs $IR_B2 Ir"; fail=1; }
[[ $IR_H1 == "$IR_H2" ]] || { say "FAIL head runs differ: $IR_H1 vs $IR_H2 Ir"; fail=1; }
[[ $IT_B == "$IT_H" ]] || { say "FAIL iteration count differs: base $IT_B, head $IT_H"; fail=1; }

PER_B=$(awk -v ir="$IR_B1" -v n="$IT_B" 'BEGIN{printf "%.1f", ir/n}')
PER_H=$(awk -v ir="$IR_H1" -v n="$IT_H" 'BEGIN{printf "%.1f", ir/n}')
DELTA_PPM=$(awk -v b="$PER_B" -v h="$PER_H" 'BEGIN{printf "%d", (h-b)/b*1e6}')
DELTA_PCT=$(awk -v d="$DELTA_PPM" 'BEGIN{printf "%+.4f", d/1e4}')
[[ $EXPECT == less ]] && LOW_PPM=-1000000000 || LOW_PPM=-$TOL_PPM
if (( DELTA_PPM > TOL_PPM || DELTA_PPM < LOW_PPM )); then
  say "FAIL driver instructions per iteration: base $PER_B, head $PER_H ($DELTA_PCT %), limit 0.1 %"; fail=1
else
  say "PASS driver instructions per iteration: base $PER_B, head $PER_H ($DELTA_PCT %)"
fi
# Not judged: the total with the stub forward in it, the number the gate printed before.
TPER_B=$(awk -v ir="$TOT_B" -v n="$IT_B" 'BEGIN{printf "%.1f", ir/n}')
TPER_H=$(awk -v ir="$TOT_H" -v n="$IT_H" 'BEGIN{printf "%.1f", ir/n}')
TDELTA_PCT=$(awk -v b="$TPER_B" -v h="$TPER_H" 'BEGIN{printf "%+.4f", (h-b)/b*100}')
SHARE_B=$(awk -v s="$STUB_B" -v t="$TOT_B" 'BEGIN{printf "%.1f", s/t*100}')
SHARE_H=$(awk -v s="$STUB_H" -v t="$TOT_H" 'BEGIN{printf "%.1f", s/t*100}')
say "info total instructions per iteration, stub forward included (not judged):" \
    "base $TPER_B, head $TPER_H ($TDELTA_PCT %); the stub is $SHARE_B % of base's total, $SHARE_H % of head's"

if cmp -s "$OUT/steps-base.csv" "$OUT/steps-head.csv"; then
  BYTES=same; say "PASS bytes per step: the per-iteration files are identical ($IT_B iterations)"
elif [[ $EXPECT == less ]]; then
  # Same iterations, rows and tokens; head's bytes no higher on any row.
  read -r BAD SUM_B SUM_H < <(paste -d, "$OUT/steps-base.csv" "$OUT/steps-head.csv" | awk -F, '
    NR == 1 { next }
    { if ($1 != $7 || $3 != $9 || $4 != $10 || $11 > $5) bad++; sb += $5; sh += $11 }
    END { printf "%d %d %d\n", bad, sb, sh }')
  if [[ $BAD == 0 ]]; then
    BYTES=less; say "PASS bytes per step (expect less): base $SUM_B, head $SUM_H bytes over $IT_B iterations"
  else
    BYTES=differ; say "FAIL bytes per step: $BAD iterations differ in rows or tokens, or head uploads more"; fail=1
  fi
else
  BYTES=differ; say "FAIL bytes per step: $OUT/steps-base.csv and steps-head.csv differ"; fail=1
fi

# The plugin arm of a side: its step file must equal the same side's file from the run
# with no config (a loaded plugin changes no byte a step uploads). Its driver instructions
# are printed against the same side with no config and are not judged: the difference
# holds the set-up term (heap state and mapped addresses), which is not driver code.
plugin_arm() {
  local side=$1 irp=$2 ir=$3 iters=$4
  printf -v "PLUGIN_ARM_$side" 'null'
  [[ -z $irp ]] && return 0
  local per d
  per=$(awk -v ir="$irp" -v n="$iters" 'BEGIN{printf "%.1f", ir/n}')
  d=$(awk -v a="$irp" -v b="$ir" -v n="$iters" 'BEGIN{printf "%+.1f", (a-b)/n}')
  say "info $side with its plugin config loaded (not judged): $per driver instructions per" \
      "iteration, $d against $side with no config; that difference is process set-up" \
      "(heap state, mapped addresses), see the header"
  if cmp -s "$OUT/steps-$side.csv" "$OUT/steps-$side-plugin.csv"; then
    say "PASS bytes per step with the plugin config: $side's file equals its file with no config"
  else
    say "FAIL bytes per step with the plugin config: $OUT/steps-$side.csv and steps-$side-plugin.csv differ"
    fail=1
  fi
  printf -v "PLUGIN_ARM_$side" '{"ir_driver":%s,"per_iteration":%s,"vs_no_config_per_iteration":"%s"}' \
    "$irp" "$per" "$d"
}
plugin_arm base "$IRP_base" "$IR_B1" "$IT_B"
plugin_arm head "$IRP_head" "$IR_H1" "$IT_H"

calls_verdict base "$SRC_BASE" "$CALLS_B" "$FX_B"
calls_verdict head "$SRC_HEAD" "$CALLS_H" "$FX_H"
say "provider calls: base ${CALLS_SHOWN_base}, head ${CALLS_SHOWN_head};" \
    "fixture's own count: base ${FX_SHOWN_base}, head ${FX_SHOWN_head}" \
    "(n/a = no plugin host in that build, or no fixture loaded)"

cat >"$OUT/step_gate.json" <<JSON
{"base_ref":"$BASE_REF","head_ref":"$HEAD_REF","requests":$REQUESTS,"seed":$SEED,
 "iterations":{"base":$IT_B,"head":$IT_H},
 "judged":"driver",
 "ir_driver":{"base":[$IR_B1,$IR_B2],"head":[$IR_H1,$IR_H2]},
 "ir_driver_per_iteration":{"base":$PER_B,"head":$PER_H,"delta_pct":"$DELTA_PCT"},
 "ir_stub":{"base":$STUB_B,"head":$STUB_H},
 "ir_total":{"base":$TOT_B,"head":$TOT_H},
 "ir_total_per_iteration":{"base":$TPER_B,"head":$TPER_H,"delta_pct":"$TDELTA_PCT"},
 "bytes_per_step":"$BYTES","vocab":$VOCAB,"expect":"$EXPECT","provider_calls":{"base":"$CALLS_SHOWN_base","head":"$CALLS_SHOWN_head"},
 "fixture_calls":{"base":"$FX_SHOWN_base","head":"$FX_SHOWN_head"},
 "plugin_config":{"base":"$PLUGIN_CONFIG_base","head":"$PLUGIN_CONFIG_head"},
 "plugin_arm_not_judged":{"base":$PLUGIN_ARM_base,"head":$PLUGIN_ARM_head},
 "pass":$([[ $fail == 0 ]] && echo true || echo false)}
JSON
exit $fail

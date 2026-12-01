#!/usr/bin/env bash
# V11: prove tnd-check issues no nvidia-smi query in daemon mode and keeps the
# full GPU diagnostic in one-shot mode.
#
# A fake nvidia-smi on PATH records every invocation, so the assertion is on
# actual calls rather than on output text. Runs on any host — no GPU required.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT="$REPO_ROOT/driver/scripts/tnd-check.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

fails=0
ok()   { echo "PASS: $1"; }
bad()  { echo "FAIL: $1" >&2; fails=$((fails + 1)); }

[ -f "$SCRIPT" ] || { echo "FAIL: $SCRIPT missing" >&2; exit 1; }

case "$(uname -s)" in
  Linux) ;;
  *) echo "SKIP: tnd-check.sh needs Linux (lsmod, /proc)"; exit 0 ;;
esac

# The daemon redirects run_checks into /var/log/tnd/health.log. Create it when we
# can (the package does this in a real deployment); when we cannot, the
# log-derived assertions are skipped and the zero-query invariant still holds.
HEALTH_DIR=/var/log/tnd
if [ ! -d "$HEALTH_DIR" ]; then
  mkdir -p "$HEALTH_DIR" 2>/dev/null || true
fi
HEALTH_WRITABLE=false
[ -d "$HEALTH_DIR" ] && [ -w "$HEALTH_DIR" ] && HEALTH_WRITABLE=true

# --- fake nvidia-smi: append its args, then answer plausibly ----------------
mkdir -p "$WORK/bin"
CALLS="$WORK/nvidia-smi.calls"
: > "$CALLS"
cat > "$WORK/bin/nvidia-smi" <<EOF
#!/usr/bin/env bash
echo "\$*" >> "$CALLS"
case "\$*" in
  *name*)           echo "FakeGPU A100" ;;
  *driver_version*) echo "999.99" ;;
  *memory.total*)   echo "40960 MiB" ;;
  *memory.free*)    echo "40000 MiB" ;;
  *)                echo "" ;;
esac
exit 0
EOF
chmod 0755 "$WORK/bin/nvidia-smi"

# The script writes its daemon log to /var/log/tnd and may touch other system
# paths; run it with a writable HOME and an isolated PATH prefix.
run_check() {
  env PATH="$WORK/bin:$PATH" HOME="$WORK" timeout 25 bash "$SCRIPT" "$@" \
      > "$WORK/out.txt" 2>&1
  return 0
}

# --- one-shot: the full diagnostic, exactly four queries -------------------
: > "$CALLS"
run_check
oneshot_calls=$(wc -l < "$CALLS" | tr -d ' ')
if [ "$oneshot_calls" -eq 4 ]; then
  ok "one-shot issues exactly 4 nvidia-smi queries"
else
  bad "one-shot issued $oneshot_calls nvidia-smi queries, expected 4"
  cat "$CALLS" >&2
fi
for q in name driver_version memory.total memory.free; do
  if grep -q -- "$q" "$CALLS"; then
    ok "one-shot queries $q"
  else
    bad "one-shot did not query $q"
  fi
done
if grep -q "FakeGPU A100" "$WORK/out.txt"; then
  ok "one-shot reports the GPU it found"
else
  bad "one-shot did not report the GPU name"
fi
if grep -q "skipped in daemon mode" "$WORK/out.txt"; then
  bad "one-shot printed the daemon-mode skip message"
else
  ok "one-shot does not print the daemon skip message"
fi

# --- daemon mode: zero queries across several intervals -------------------
# The daemon loops every 30s, so ~70s covers at least two iterations. It never
# exits on its own; kill it and then assert on the recorded calls.
: > "$CALLS"
DAEMON_LOG="$WORK/daemon.log"
env PATH="$WORK/bin:$PATH" HOME="$WORK" bash "$SCRIPT" --daemon \
    > "$DAEMON_LOG" 2>&1 &
daemon_pid=$!
sleep 70
kill "$daemon_pid" 2>/dev/null || true
wait "$daemon_pid" 2>/dev/null || true

daemon_calls=$(wc -l < "$CALLS" | tr -d ' ')
if [ "$daemon_calls" -eq 0 ]; then
  ok "daemon mode issued zero nvidia-smi queries across ~2 intervals"
else
  bad "daemon mode issued $daemon_calls nvidia-smi queries"
  cat "$CALLS" >&2
fi

# The non-GPU checks must still run, and the skip must be reported. The daemon
# writes run_checks output to /var/log/tnd/health.log when writable, otherwise
# to its stdout; accept either location.
HEALTH_LOG=/var/log/tnd/health.log
combined="$WORK/combined.txt"
cat "$DAEMON_LOG" > "$combined" 2>/dev/null || true
[ -r "$HEALTH_LOG" ] && cat "$HEALTH_LOG" >> "$combined" 2>/dev/null
if [ "$HEALTH_WRITABLE" = true ]; then
  if grep -q "skipped in daemon mode" "$combined"; then
    ok "daemon mode reports the GPU block as skipped"
  else
    bad "daemon mode did not report the GPU skip"
  fi
  if grep -qE "Kernel module|Hugepages|Libraries|GPU:" "$combined"; then
    ok "daemon mode still runs the non-GPU checks"
  else
    bad "daemon mode ran no recognisable non-GPU check"
    sed -n '1,20p' "$combined" >&2
  fi
else
  echo "SKIP: $HEALTH_DIR not writable — daemon log assertions skipped"
fi

# --- watchdog notification continues in daemon mode ------------------------
# The daemon calls the systemd-notify BINARY once per loop when NOTIFY_SOCKET
# is non-empty (tnd-check.sh: `if [ -n "$NOTIFY_SOCKET" ]; then systemd-notify
# WATCHDOG=1`), so a fake on PATH records the calls — the same technique as the
# nvidia-smi stub, and it needs no real AF_UNIX listener.
NOTIFY_CALLS="$WORK/systemd-notify.calls"
: > "$NOTIFY_CALLS"
cat > "$WORK/bin/systemd-notify" <<EOF
#!/usr/bin/env bash
echo "\$*" >> "$NOTIFY_CALLS"
exit 0
EOF
chmod 0755 "$WORK/bin/systemd-notify"

: > "$CALLS"
env PATH="$WORK/bin:$PATH" HOME="$WORK" NOTIFY_SOCKET=/run/systemd/notify-fake \
    bash "$SCRIPT" --daemon > "$WORK/daemon-wd.log" 2>&1 &
wd_pid=$!
sleep 70
kill "$wd_pid" 2>/dev/null || true
wait "$wd_pid" 2>/dev/null || true

wd_calls=$(grep -c 'WATCHDOG=1' "$NOTIFY_CALLS" 2>/dev/null || true)
wd_calls=${wd_calls:-0}
if [ "$wd_calls" -ge 2 ]; then
  ok "watchdog notification continues in daemon mode ($wd_calls across ~2 intervals)"
else
  bad "daemon mode sent $wd_calls WATCHDOG=1 notifications, expected >= 2"
  cat "$NOTIFY_CALLS" >&2
fi

# The zero-query invariant must hold in this arm too: notifying the watchdog
# must not be a back door to the GPU block.
wd_nvsmi=$(wc -l < "$CALLS" | tr -d ' ')
if [ "$wd_nvsmi" -eq 0 ]; then
  ok "watchdog arm still issued zero nvidia-smi queries"
else
  bad "watchdog arm issued $wd_nvsmi nvidia-smi queries"
  cat "$CALLS" >&2
fi

# Negative control. Without it, an assertion that can never fail proves nothing:
# with NOTIFY_SOCKET unset the daemon must send no notification at all.
: > "$NOTIFY_CALLS"
env PATH="$WORK/bin:$PATH" HOME="$WORK" bash "$SCRIPT" --daemon \
    > "$WORK/daemon-nowd.log" 2>&1 &
nowd_pid=$!
sleep 40
kill "$nowd_pid" 2>/dev/null || true
wait "$nowd_pid" 2>/dev/null || true
nowd_calls=$(grep -c 'WATCHDOG=1' "$NOTIFY_CALLS" 2>/dev/null || true)
nowd_calls=${nowd_calls:-0}
if [ "$nowd_calls" -eq 0 ]; then
  ok "no watchdog notification when NOTIFY_SOCKET is unset"
else
  bad "sent $nowd_calls WATCHDOG=1 with NOTIFY_SOCKET unset"
fi

# --- strace corroboration, when available and permitted ------------------
if command -v strace >/dev/null 2>&1; then
  : > "$CALLS"
  strace_out="$WORK/strace.txt"
  env PATH="$WORK/bin:$PATH" HOME="$WORK" timeout 40 \
      strace -f -e trace=execve -o "$strace_out" \
      bash "$SCRIPT" --daemon >/dev/null 2>&1 &
  spid=$!
  sleep 35
  kill "$spid" 2>/dev/null || true
  wait "$spid" 2>/dev/null || true
  if [ -s "$strace_out" ]; then
    if grep -q 'execve.*nvidia-smi' "$strace_out"; then
      bad "strace saw an nvidia-smi execve in daemon mode"
    else
      ok "strace confirms no nvidia-smi execve in daemon mode"
    fi
  else
    echo "SKIP: strace produced no output (likely not permitted here)"
  fi
else
  echo "SKIP: strace not installed"
fi

echo
if [ "$fails" -eq 0 ]; then
  echo "test_tnd_check_modes: ALL CHECKS PASSED"
  exit 0
fi
echo "test_tnd_check_modes: $fails CHECK(S) FAILED" >&2
exit 1

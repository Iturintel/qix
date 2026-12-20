#!/bin/bash
# Start qix on a Vast.ai instance that runs ghcr.io/iturintel/qix in SSH or Jupyter launch mode.
#
# In those modes Vast replaces the image's entry point with its own and runs this script once the instance is up.
# It reads the same settings as the image (QIX_MODEL, QIX_HOST, QIX_PORT, QIX_ARGS, QIX_CACHE_DIR, HF_TOKEN,
# HF_HOME), starts qix-serve in the background, checks that it is still running a few seconds later, and logs to
# qix.log in QIX_LOG_DIR (default: the directory above QIX_CACHE_DIR, /cache). Pass it with
#   vastai create instance <offer> --onstart deploy/recipes/vast/onstart.sh ...
# In entry-point launch mode (`--entrypoint` or `--args`) the image starts qix itself and this script is not needed.
set -eu

# Vast hands the -e variables of the docker options to PID 1; the shell that runs this script may not have them.
# `-r` alone is not enough: when PID 1 runs as another user, the mode bits pass but the read is refused
# ("Permission denied"), and set -e would stop the script there. Read only when a test read succeeds.
if [ -r /proc/1/environ ] && head -c 1 /proc/1/environ >/dev/null 2>&1; then
    while IFS= read -r -d '' kv; do
        case "$kv" in
            QIX_*=* | HF_TOKEN=* | HF_HOME=*)
                name="${kv%%=*}"
                [ -n "${!name:-}" ] || export "${kv?}"
                ;;
        esac
    done </proc/1/environ
fi
# The image puts qix in /opt/qix/bin; that shell may not have the image's PATH either.
case ":$PATH:" in
    *:/opt/qix/bin:*) ;;
    *) [ ! -d /opt/qix/bin ] || PATH="/opt/qix/bin:$PATH" ;;
esac

: "${QIX_MODEL:?set QIX_MODEL in the docker options: -e QIX_MODEL=<Hugging Face id>}"
export QIX_HOST="${QIX_HOST:-0.0.0.0}"
export QIX_PORT="${QIX_PORT:-8000}"
cache="${QIX_CACHE_DIR:-/cache/qix}"
export QIX_CACHE_DIR="$cache"
export HF_HOME="${HF_HOME:-/cache/huggingface}"
# qix-serve points its own caches under QIX_CACHE_DIR; XDG_CACHE_HOME keeps other tools' caches there too.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$cache}"
log_dir="${QIX_LOG_DIR:-${cache%/*}}"
if ! mkdir -p "$cache" "$HF_HOME" "$log_dir" || [ ! -w "$cache" ] || [ ! -w "$HF_HOME" ] || [ ! -w "$log_dir" ]; then
    echo "onstart.sh: $cache, $HF_HOME or $log_dir is not writable as uid $(id -u)" >&2
    exit 73
fi
log="$log_dir/qix.log"

server=""
for s in qix-serve tnd-serve; do
    if command -v "$s" >/dev/null 2>&1; then server=$(command -v "$s"); break; fi
done
if [ -z "$server" ]; then
    echo "onstart.sh: neither qix-serve nor tnd-serve is on PATH ($PATH); is the image ghcr.io/iturintel/qix?" >&2
    exit 127
fi

# QIX_ARGS holds several flags, split with Python's shlex rules (as Modal's recipe does): quotes group words, a
# backslash escapes, nothing is a glob. Python prints the words NUL-separated; -I keeps PYTHON* settings out.
split_qix_args() {
    python3 -I -c '
import shlex, sys
try:
    words = shlex.split(sys.argv[1])
except ValueError:
    sys.exit(2)
sys.stdout.write("".join(w + "\0" for w in words))
' "${QIX_ARGS:-}"
}
split_qix_args >/dev/null || {
    echo "onstart.sh: QIX_ARGS could not be split into words (an unmatched quote?): $QIX_ARGS" >&2
    exit 2
}
extra=()
while IFS= read -r -d '' w; do extra+=("$w"); done < <(split_qix_args)

if command -v qix-doctor >/dev/null 2>&1; then
    rc=0
    qix-doctor --model "$QIX_MODEL" >"$log_dir/qix-doctor.log" 2>&1 || rc=$?
    if [ "$rc" != 0 ]; then
        echo "onstart.sh: qix-doctor reported a failure (exit $rc): see $log_dir/qix-doctor.log" >&2
    fi
fi

# The flags are on the command line; QIX_ARGS stays out of the server's environment so they are not read twice.
nohup env -u QIX_ARGS "$server" --model "$QIX_MODEL" --host "$QIX_HOST" --port "$QIX_PORT" "${extra[@]}" \
    >>"$log" 2>&1 &
pid=$!
sleep "${QIX_START_CHECK_SECONDS:-5}"
if ! kill -0 "$pid" 2>/dev/null; then
    rc=0
    wait "$pid" || rc=$?
    echo "onstart.sh: $server exited (code $rc) right after it started; the end of $log:" >&2
    tail -n 50 "$log" >&2 || true
    exit 1
fi
echo "onstart.sh: $server is running (pid $pid); log: $log"

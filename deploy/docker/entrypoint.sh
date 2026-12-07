#!/bin/sh
# qix container entrypoint: turn the qix settings into qix-serve flags, check the machine, then exec the server.
#
#   docker run --gpus all -p 8000:8000 -v qix:/cache ghcr.io/iturintel/qix Qwen/Qwen2.5-7B-Instruct [qix-serve flags]
#
# The settings every qix channel shares (docs/user/container.md):
#   QIX_MODEL       Hugging Face id or local path. The first argument, when it is not a flag, sets it too.
#   QIX_HOST        bind address (default here 0.0.0.0, so the published port reaches the server)
#   QIX_PORT        port (default 8000)
#   QIX_CACHE_DIR   start-up, plan and kernel caches (default /cache/qix); a --cache-dir flag wins over it
#   QIX_ARGS        extra qix-serve flags, split by POSIX shell word rules (Python shlex; quotes group words).
#                   The entrypoint unsets it before the server starts, so the flags are applied once.
#   HF_TOKEN, HF_HOME   passed to the server unchanged (HF_HOME defaults to /cache/huggingface)
# A flag on the command line wins over the environment: `--port 9000` beats QIX_PORT.
#
# Before the server starts, `qix-doctor` checks the machine when it is installed. Exit 1 (a FAIL line) stops the
# container with code 1; any other non-zero exit (the doctor itself broke) is reported and the server starts anyway.
# The doctor gets the model (`--model`), so it also checks that the weights fit the GPUs and the disk.
# An image without `qix-doctor` skips the check. QIX_SKIP_DOCTOR=1 skips it too.
#
# If the first argument is a command found on PATH and has no `/` (bash, qix-doctor, python), it runs instead of
# the server: `docker run --rm -it ghcr.io/iturintel/qix bash`.
set -eu
set -f  # no file-name expansion anywhere: QIX_ARGS words are never globs

say() { printf 'qix-entrypoint: %s\n' "$*" >&2; }

# Quote one word for `eval`: wrap it in single quotes and escape the single quotes inside it.
quote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

# A command instead of the server.
if [ $# -gt 0 ]; then
    case "$1" in
        -* | */*) ;;
        *) if command -v "$1" >/dev/null 2>&1; then exec "$@"; fi ;;
    esac
fi

# The model: the first argument when it is not a flag, else QIX_MODEL.
model="${QIX_MODEL:-}"
if [ $# -gt 0 ]; then
    case "$1" in
        -*) ;;
        *) model="$1"; shift ;;
    esac
fi

host="${QIX_HOST:-0.0.0.0}"
port="${QIX_PORT:-8000}"
cache="${QIX_CACHE_DIR:-/cache/qix}"
export HF_HOME="${HF_HOME:-/cache/huggingface}"

# QIX_ARGS, split into words by Python's shlex (POSIX rules: quotes group words, a backslash escapes, `""` is an
# empty word). The image's own Python prints each word already single-quoted for `eval`, because POSIX sh cannot hold
# the NUL a word list would otherwise need as its separator. `-I` keeps the working directory and PYTHON* variables
# out of that Python. The script never expands file names (set -f above), so a word such as `*` stays as it is.
# QIX_PYTHON names another Python (the tests use it); the default is the image's venv.
extra=""
if [ -n "${QIX_ARGS:-}" ]; then
    py="${QIX_PYTHON:-/opt/qix/bin/python}"
    if [ ! -x "$py" ]; then
        say "no Python at $py to split QIX_ARGS; set QIX_PYTHON to one."
        exit 2
    fi
    # shlex raises ValueError on an unmatched quote. The Python then prints the one-line reason on stdout instead of
    # the words, with no traceback, and exits 2; the shell prints it in a single error line (a newline in QIX_ARGS
    # shows as a space).
    # shellcheck disable=SC2016  # the Python program is literal text, not for this shell
    extra=$("$py" -I -c 'import os, shlex, sys
try:
    words = shlex.split(os.environ.get("QIX_ARGS", ""))
except ValueError as e:
    sys.stdout.write(str(e))
    sys.exit(2)
sys.stdout.write("".join(" " + shlex.quote(w) for w in words))') || {
        say "QIX_ARGS could not be split into words (${extra:-the splitter failed}): $(printf '%s' "$QIX_ARGS" | tr '\n' ' ')"
        exit 2
    }
fi

# Which flags the caller set, on the command line or in QIX_ARGS. Those win over the environment.
has_model=0 has_host=0 has_port=0
next_is_port=0 next_is_host=0 next_is_cache=0
user_port="" user_host="" user_cache=""
scan() {
    for a in "$@"; do
        if [ "$next_is_port" = 1 ]; then user_port="$a"; next_is_port=0; continue; fi
        if [ "$next_is_host" = 1 ]; then user_host="$a"; next_is_host=0; continue; fi
        if [ "$next_is_cache" = 1 ]; then user_cache="$a"; next_is_cache=0; continue; fi
        case "$a" in
            --model | --model=*) has_model=1 ;;
            --host) has_host=1; next_is_host=1 ;;
            --host=*) has_host=1; user_host="${a#--host=}" ;;
            --port) has_port=1; next_is_port=1 ;;
            --port=*) has_port=1; user_port="${a#--port=}" ;;
            --cache-dir) next_is_cache=1 ;;
            --cache-dir=*) user_cache="${a#--cache-dir=}" ;;
        esac
    done
}
if [ -n "$extra" ]; then eval "scan $extra"; fi
scan "$@"
[ -n "$user_port" ] && port="$user_port"
[ -n "$user_host" ] && host="$user_host"
# qix-serve's --cache-dir wins over QIX_CACHE_DIR; the cache folders below follow it, as qix-serve's own do.
[ -n "$user_cache" ] && cache="$user_cache"

if [ -z "$model" ] && [ "$has_model" = 0 ]; then
    cat >&2 <<'EOF'
qix-entrypoint: no model given.

Pass a Hugging Face model id or a local path as the first argument, or set QIX_MODEL:

  docker run --gpus all -p 8000:8000 -v qix:/cache ghcr.io/iturintel/qix Qwen/Qwen2.5-7B-Instruct
  docker run --gpus all -p 8000:8000 -v qix:/cache -e QIX_MODEL=Qwen/Qwen2.5-7B-Instruct ghcr.io/iturintel/qix

A gated model also needs -e HF_TOKEN=<your token>. More: docs/user/container.md in the qix repository.
EOF
    exit 64
fi

# The caches. Each tool reads its own variable, so point them all under QIX_CACHE_DIR.
if ! mkdir -p "$cache" "$HF_HOME" 2>/dev/null || [ ! -w "$cache" ] || [ ! -w "$HF_HOME" ]; then
    say "cannot write $cache or $HF_HOME as uid $(id -u)."
    say "A host directory mounted at /cache must be writable by that uid: chown it, or run with --user \$(id -u):\$(id -g)."
    exit 73
fi
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$cache}"
export TND_STARTUP_CACHE_DIR="${TND_STARTUP_CACHE_DIR:-$cache/startup}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$cache/inductor}"
# FlashInfer keeps its JIT kernels under $FLASHINFER_WORKSPACE_BASE/.cache/flashinfer (default: the home directory,
# which dies with the container). The server puts the CuTe-DSL cache under the same base.
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$cache/flashinfer}"
export QIX_CACHE_DIR="$cache"

# The machine check. qix-doctor exits 1 only when it printed a FAIL line (a WARN exits 0). Any other code means
# the check itself did not run to the end, which is no reason to keep the server from starting.
if [ "${QIX_SKIP_DOCTOR:-0}" = 1 ]; then
    :
elif ! command -v qix-doctor >/dev/null 2>&1; then
    say "qix-doctor is not in this image; skipping the machine check"
else
    say "checking the machine with qix-doctor (QIX_SKIP_DOCTOR=1 skips this)"
    rc=0
    if [ -n "$model" ] && [ "$has_model" = 0 ]; then
        qix-doctor --model "$model" || rc=$?
    else
        qix-doctor || rc=$?
    fi
    if [ "$rc" = 1 ]; then
        say "qix-doctor reported a failure; the server was not started."
        say "Read the FAIL lines above. With --gpus all missing, the container sees no GPU."
        exit 1
    elif [ "$rc" != 0 ]; then
        say "qix-doctor stopped with exit $rc before it finished its checks; starting the server anyway."
    fi
fi

# The server: qix-serve, or tnd-serve when the wheel has no qix-serve alias.
server=""
for s in qix-serve tnd-serve; do
    if command -v "$s" >/dev/null 2>&1; then server="$s"; break; fi
done
if [ -z "$server" ]; then
    say "neither qix-serve nor tnd-serve is on PATH ($PATH); the image is broken."
    exit 127
fi

# Tell the health check where the server listens (it runs in its own process and cannot see these variables).
case "$host" in
    0.0.0.0 | :: | "[::]") probe_host=127.0.0.1 ;;
    *) probe_host="$host" ;;
esac
run_dir="${QIX_RUN_DIR:-/tmp}"
printf '%s %s\n' "$probe_host" "$port" > "$run_dir/qix-listen" 2>/dev/null || true

cmd="exec $(quote "$server")"
[ -n "$model" ] && [ "$has_model" = 0 ] && cmd="$cmd --model $(quote "$model")"
[ "$has_host" = 0 ] && cmd="$cmd --host $(quote "$host")"
[ "$has_port" = 0 ] && cmd="$cmd --port $(quote "$port")"
cmd="$cmd$extra"
for a in "$@"; do
    cmd="$cmd $(quote "$a")"
done

# QIX_ARGS is in the command line now. Unset it so a server that reads QIX_ARGS itself does not apply it twice.
unset QIX_ARGS
say "starting: ${cmd#exec }"
eval "$cmd"

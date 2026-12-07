#!/bin/sh
# Run install.sh inside clean Linux containers and check what it leaves behind. Needs docker; no GPU.
#
#   deploy/install/test.sh                    # ubuntu:22.04, ubuntu:24.04 and rockylinux:9, full install
#   deploy/install/test.sh --dry-run          # the same images, --dry-run only: no downloads inside the container
#   deploy/install/test.sh ubuntu:24.04       # one image
#
# The full run installs a stub wheel built here (`iturai-qix` 0.0.1, shaped like the real one: a tnd-serve entry
# point that prints its arguments, the public shell qix-serve that finds tnd-serve beside its own $0, and a
# qix-doctor that prints one line), so it exercises the real uv download, the Python 3.12 download, the qix commands,
# the service files, a re-run, a non-root install and both uninstalls, without the CUDA package. A fake nvidia-smi
# stands in for the driver after the first check, which runs with no driver and must refuse.
#
# Inside the container this same file runs with --inside; that part is not meant to be called by hand.

set -eu

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

check() {
  # check DESCRIPTION COMMAND...: run COMMAND, fail the scenario with DESCRIPTION when it fails.
  what=$1
  shift
  if "$@"; then
    printf 'ok   %s\n' "$what"
  else
    fail "$what"
  fi
}

contains() {
  # contains FILE TEXT: FILE holds TEXT as a fixed string.
  grep -qF -- "$2" "$1"
}

fake_nvidia_smi() {
  cat >/usr/local/bin/nvidia-smi <<'EOF'
#!/bin/sh
echo "NVIDIA H100 80GB HBM3, 570.86.15"
EOF
  chmod 0755 /usr/local/bin/nvidia-smi
}

# fake_qix_package: make this system's package tool (dpkg-query on Ubuntu, rpm on Rocky) report the qix package as
# installed, from /usr/local/bin ahead of the real one; it owns no file. Prints apt or dnf.
fake_qix_package() {
  if command -v apt-get >/dev/null 2>&1; then
    cat >/usr/local/bin/dpkg-query <<'EOF'
#!/bin/sh
if [ "$1" = -W ] && [ "$3" = qix ]; then echo "install ok installed"; exit 0; fi
exit 1
EOF
    chmod 0755 /usr/local/bin/dpkg-query
    echo apt
  else
    cat >/usr/local/bin/rpm <<'EOF'
#!/bin/sh
if [ "$1" = -q ] && [ "$2" = --quiet ] && [ "$3" = qix ]; then exit 0; fi
exit 1
EOF
    chmod 0755 /usr/local/bin/rpm
    echo dnf
  fi
}

# The unit's ExecStart, run the way systemd would: as qix's environment, with the settings from the env file.
run_exec_start() {
  cmd=$(sed -n 's/^ExecStart=//p' /etc/systemd/system/qix.service)
  (
    # systemd reads KEY=value lines as they stand (a value may hold spaces), so export each line; the test values
    # hold no quotes, which systemd would remove.
    while IFS= read -r line; do
      case "$line" in
        ''|'#'*) ;;
        *=*) export "${line?}" ;;
      esac
    done </etc/qix/qix.env
    "$cmd"
  )
}

inside_dry_run() {
  log=/tmp/qix-dry.log
  sh /src/install.sh --dry-run --force --version 0.1.0 --service --model Qwen/Qwen2.5-0.5B-Instruct >"$log" 2>&1 ||
    { cat "$log"; fail "dry run exited non-zero"; }
  cat "$log"
  check "dry run plans the uv venv" contains "$log" "venv --quiet --python 3.12"
  check "dry run plans the package" contains "$log" "iturai-qix==0.1.0"
  check "dry run plans the qix-serve link" contains "$log" "/usr/local/bin/qix-serve"
  check "dry run plans the env file" contains "$log" "write /etc/qix/qix.env"
  check "dry run plans FlashInfer's prebuilt kernels" contains "$log" "flashinfer-jit-cache==<flashinfer-python version>"
  check "dry run reaches the doctor step" contains "$log" "/opt/qix/bin/qix-doctor"
  check "dry run wrote nothing" test ! -e /opt/qix -a ! -e /etc/qix -a ! -e /etc/systemd/system/qix.service
  manager=$(fake_qix_package)
  if sh /src/install.sh --dry-run --force --version 0.1.0 >"$log" 2>&1; then
    cat "$log"
    fail "dry run went on beside the qix package"
  fi
  check "dry run stops beside the qix package" contains "$log" "remove the package first: sudo $manager remove qix"
}

inside_full() {
  wheel=$(ls /wheels/*.whl)
  log=/tmp/qix.log

  # 1. No driver: refuse with the fix.
  if sh /src/install.sh --wheel "$wheel" >"$log" 2>&1; then
    cat "$log"
    fail "installed with no nvidia-smi and no --force"
  fi
  check "no driver: refuses and names nvidia-smi" contains "$log" "nvidia-smi is not on PATH"
  check "no driver: names --force" contains "$log" "--force"

  # 2. The qix apt/dnf package is installed: stop before any write, and say how to use or remove the package.
  fake_nvidia_smi
  manager=$(fake_qix_package)
  if sh /src/install.sh --wheel "$wheel" --service --model Qwen/Qwen2.5-0.5B-Instruct >"$log" 2>&1; then
    cat "$log"
    fail "installed beside the qix package"
  fi
  check "qix package: names the package" contains "$log" "the qix system package is installed ($manager: qix)"
  check "qix package: points to the service" contains "$log" "sudo systemctl enable --now qix"
  check "qix package: says how to remove it" contains "$log" "remove the package first: sudo $manager remove qix"
  check "qix package: wrote nothing" test ! -e /opt/qix -a ! -e /usr/local/bin/qix-serve -a ! -e /etc/qix \
    -a ! -e /etc/systemd/system/qix.service
  rm -f /usr/local/bin/dpkg-query /usr/local/bin/rpm

  # 3. Root install with the service.
  sh /src/install.sh --wheel "$wheel" --service --model Qwen/Qwen2.5-0.5B-Instruct >"$log" 2>&1 ||
    { cat "$log"; fail "root install exited non-zero"; }
  cat "$log"
  check "found the (fake) GPU" contains "$log" "found 1 NVIDIA GPU(s): NVIDIA H100 80GB HBM3, driver 570.86.15"
  check "the environment runs Python 3.12" sh -c '/opt/qix/bin/python -V | grep -q "Python 3.12"'
  check "the managed Python lives inside the install" sh -c 'readlink -f /opt/qix/bin/python | grep -q "^/opt/qix/.qix-tools/python/"'
  check "qix-serve is a command, not a symlink" test -f /usr/local/bin/qix-serve -a ! -L /usr/local/bin/qix-serve
  check "qix-doctor is installed" test -x /usr/local/bin/qix-doctor
  check "no tnd-serve on PATH" sh -c '! command -v tnd-serve'
  # The public qix-serve finds tnd-serve beside its own $0; through a symlink it would not.
  check "qix-serve runs tnd-serve" sh -c 'qix-serve --model m | grep -q "stub tnd-serve --model m"'
  check "a package without FlashInfer skips the prebuilt kernels" contains "$log" "does not use FlashInfer"
  check "qix-doctor ran" contains "$log" "stub qix-doctor: ok"
  check "the qix user exists" id qix
  check "env file binds 127.0.0.1" contains /etc/qix/qix.env "QIX_HOST=127.0.0.1"
  check "env file has the model" contains /etc/qix/qix.env "QIX_MODEL=Qwen/Qwen2.5-0.5B-Instruct"
  check "env file is root:qix 0640" test "$(stat -c '%U:%G %a' /etc/qix/qix.env)" = "root:qix 640"
  check "unit names the env file" contains /etc/systemd/system/qix.service "EnvironmentFile=/etc/qix/qix.env"
  check "unit runs as qix" contains /etc/systemd/system/qix.service "User=qix"
  check "unit restarts on failure" contains /etc/systemd/system/qix.service "Restart=on-failure"
  check "cache folder belongs to qix" test "$(stat -c '%U' /var/lib/qix/qix)" = qix
  check "model folder belongs to qix" test "$(stat -c '%U' /var/lib/qix/huggingface)" = qix
  run_exec_start >/tmp/exec.out 2>&1 || { cat /tmp/exec.out; fail "ExecStart failed"; }
  check "ExecStart passes the settings as flags" contains /tmp/exec.out \
    "stub tnd-serve --model Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000"
  check "ExecStart exports QIX_CACHE_DIR" contains /tmp/exec.out "QIX_CACHE_DIR=/var/lib/qix/qix"
  check "ExecStart points the start-up cache into it" contains /tmp/exec.out \
    "TND_STARTUP_CACHE_DIR=/var/lib/qix/qix/startup"
  check "ExecStart exports HF_HOME" contains /tmp/exec.out "HF_HOME=/var/lib/qix/huggingface"

  # 4. Re-run: idempotent, the edited env file is kept.
  printf 'QIX_ARGS=--max-num-seqs 64 *\n' >>/etc/qix/qix.env
  sh /src/install.sh --wheel "$wheel" --service >"$log" 2>&1 || { cat "$log"; fail "re-run exited non-zero"; }
  check "re-run reuses the environment" contains "$log" "reusing the environment at /opt/qix"
  check "re-run keeps the uv it installed" contains "$log" "using uv already installed"
  check "re-run keeps the edited env file" contains /etc/qix/qix.env "QIX_ARGS=--max-num-seqs 64 *"
  check "re-run says it kept the env file" contains "$log" "kept the existing /etc/qix/qix.env"
  run_exec_start >/tmp/exec.out 2>&1 || { cat /tmp/exec.out; fail "ExecStart failed"; }
  check "QIX_ARGS reach qix-serve, not globbed" contains /tmp/exec.out "--port 8000 --max-num-seqs 64 *"
  sed -i 's/^QIX_MODEL=.*/QIX_MODEL=/' /etc/qix/qix.env
  set +e
  run_exec_start >/tmp/exec.out 2>&1
  rc=$?
  set -e
  check "an empty QIX_MODEL stops with exit 78" test "$rc" = 78
  check "an empty QIX_MODEL says what to set" contains /tmp/exec.out "set QIX_MODEL in /etc/qix/qix.env"

  # 5. Non-root install, then its uninstall.
  useradd --create-home tester
  cp "$wheel" /home/tester/
  su tester -c "sh /src/install.sh --wheel /home/tester/$(basename "$wheel") --no-doctor" >"$log" 2>&1 ||
    { cat "$log"; fail "user install exited non-zero"; }
  check "user install goes to ~/.local/share/qix" test -x /home/tester/.local/share/qix/bin/qix-serve
  check "user install puts qix-serve in ~/.local/bin" test -f /home/tester/.local/bin/qix-serve
  # Run it as tester: run as root, Python would leave a root-owned __pycache__ in tester's environment.
  check "the user's qix-serve runs tnd-serve" sh -c \
    'su tester -c "/home/tester/.local/bin/qix-serve --model m" | grep -q "stub tnd-serve --model m"'
  check "user install warns about PATH" contains "$log" "is not on your PATH"
  su tester -c "sh /src/install.sh --uninstall" >"$log" 2>&1 || { cat "$log"; fail "user uninstall exited non-zero"; }
  check "user uninstall removes the environment" test ! -e /home/tester/.local/share/qix
  check "user uninstall removes qix-serve" test ! -e /home/tester/.local/bin/qix-serve
  check "user uninstall leaves the system install" test -x /opt/qix/bin/qix-serve

  # 6. With the qix package installed, --purge would delete the package's /etc/qix and /var/lib/qix: it stops.
  fake_qix_package >/dev/null
  if sh /src/install.sh --uninstall --purge >"$log" 2>&1; then
    cat "$log"
    fail "purged beside the qix package"
  fi
  check "qix package: --purge stops" contains "$log" "rerun without --purge"
  check "qix package: --purge kept everything" test -f /etc/qix/qix.env -a -x /opt/qix/bin/qix-serve
  rm -f /usr/local/bin/dpkg-query /usr/local/bin/rpm

  # 7. Root uninstall keeps caches and settings; --purge removes them.
  sh /src/install.sh --uninstall >"$log" 2>&1 || { cat "$log"; fail "uninstall exited non-zero"; }
  cat "$log"
  check "uninstall removes /opt/qix" test ! -e /opt/qix
  check "uninstall removes the commands" test ! -e /usr/local/bin/qix-serve -a ! -e /usr/local/bin/qix-doctor
  check "uninstall removes the unit" test ! -e /etc/systemd/system/qix.service
  check "uninstall keeps the env file" test -f /etc/qix/qix.env
  check "uninstall keeps the cache" test -d /var/lib/qix/qix -a -d /var/lib/qix/huggingface
  sh /src/install.sh --uninstall --purge >"$log" 2>&1 || { cat "$log"; fail "purge exited non-zero"; }
  check "purge removes /etc/qix" test ! -e /etc/qix
  check "purge removes the caches" test ! -e /var/lib/qix/qix -a ! -e /var/lib/qix/huggingface
  check "purge removes the qix user" sh -c '! id qix >/dev/null 2>&1'
  echo "PASS $(sed -n 's/^PRETTY_NAME=//p' /etc/os-release)"
}

inside() {
  mode=$1
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    if [ "$mode" = full ]; then
      apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends curl ca-certificates >/dev/null
    fi
  fi
  if [ "$mode" = dry-run ]; then
    inside_dry_run
  else
    inside_full
  fi
}

build_stub_wheel() {
  python3 - "$1" <<'PY'
import base64, hashlib, sys, zipfile
out = sys.argv[1]
name, version = "iturai_qix", "0.0.1"
files = {
    "qix_stub/__init__.py": (
        "import os, sys\n"
        "def serve():\n"
        "    print('stub tnd-serve ' + ' '.join(sys.argv[1:]))\n"
        "    for key in ('QIX_CACHE_DIR', 'TND_STARTUP_CACHE_DIR', 'HF_HOME'):\n"
        "        print(key + '=' + os.environ.get(key, ''))\n"
        "def doctor():\n"
        "    print('stub qix-doctor: ok')\n"
    ),
    # The same shape as the public qix-serve (oss/public-qix-serve): a shell script that runs tnd-serve from the
    # folder of its own $0.
    f"{name}-{version}.data/scripts/qix-serve": (
        "#!/bin/sh\n"
        "here=$(dirname \"$0\")\n"
        "if [ -x \"$here/tnd-serve\" ]; then\n"
        "    exec \"$here/tnd-serve\" \"$@\"\n"
        "fi\n"
        "exec tnd-serve \"$@\"\n"
    ),
    f"{name}-{version}.dist-info/METADATA": f"Metadata-Version: 2.1\nName: iturai-qix\nVersion: {version}\n",
    f"{name}-{version}.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: qix-install-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    f"{name}-{version}.dist-info/entry_points.txt": (
        "[console_scripts]\ntnd-serve = qix_stub:serve\nqix-doctor = qix_stub:doctor\n"
    ),
}
record = f"{name}-{version}.dist-info/RECORD"
path = f"{out}/{name}-{version}-py3-none-any.whl"
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    rows = []
    for arc, text in files.items():
        data = text.encode()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{arc},sha256={digest},{len(data)}")
        info = zipfile.ZipInfo(arc, date_time=(2026, 1, 1, 0, 0, 0))
        info.external_attr = (0o755 if "/scripts/" in arc else 0o644) << 16
        z.writestr(info, data, zipfile.ZIP_DEFLATED)
    rows.append(f"{record},,")
    z.writestr(record, "\n".join(rows) + "\n")
print(path)
PY
}

host() {
  mode=full
  images=""
  for arg in "$@"; do
    case "$arg" in
      --dry-run) mode=dry-run ;;
      -*) fail "unknown option $arg" ;;
      *) images="$images $arg" ;;
    esac
  done
  [ -n "$images" ] || images="ubuntu:22.04 ubuntu:24.04 rockylinux:9"
  command -v docker >/dev/null 2>&1 || fail "docker is not installed"
  here=$(cd "$(dirname "$0")" && pwd)
  wheels=$(mktemp -d "${TMPDIR:-/tmp}/qix-install-test.XXXXXX")
  trap 'rm -rf "$wheels"' EXIT
  build_stub_wheel "$wheels" >/dev/null
  failed=""
  for image in $images; do
    printf '\n=== %s (%s) ===\n' "$image" "$mode"
    if docker run --rm --platform linux/amd64 -v "$here:/src:ro" -v "$wheels:/wheels:ro" "$image" \
        sh /src/test.sh --inside "$mode"; then
      :
    else
      failed="$failed $image"
    fi
  done
  if [ -n "$failed" ]; then
    printf '\nFAILED:%s\n' "$failed"
    exit 1
  fi
  printf '\nall images passed (%s)\n' "$mode"
}

if [ "${1:-}" = --inside ]; then
  inside "$2"
else
  host "$@"
fi

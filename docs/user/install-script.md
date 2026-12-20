# Install with one command

`deploy/install/install.sh` installs qix on a Linux machine with an NVIDIA GPU. The install needs no Python on the
machine first: it brings its own `uv` and its own Python 3.12. It also installs FlashInfer's prebuilt kernels, so
qix needs no CUDA toolkit. Serving still needs the NVIDIA driver and a C compiler: Triton builds a small C launcher
with it at the first start. The Python headers come with the script's own Python. When the machine has no C compiler
(no `CC`, `gcc`, `clang` or `cc`), the script installs the `g++` package (`gcc-c++` on dnf, yum and zypper), which
brings `gcc`, with the system package manager: as root directly, otherwise through `sudo`. sudo is used when it
needs no password, or when a terminal is there to ask for one (it asks once). A plain `cc` does not count: Triton looks
for `CC`, `gcc` or `clang`. The step runs after the prefix checks, so a refused install changes nothing.
`--no-system-packages` skips it and prints the command instead. A machine with no apt-get, dnf, yum or zypper, or no
usable `sudo`, gets the same warning. This step is tested with `--dry-run` only. A machine with the driver only has not been tested on a GPU
yet. Without the prebuilt kernels, qix needs a CUDA toolkit with `nvcc` and `g++` (see
[installation.md](installation.md)).

With no `--version` and no `--wheel`, the script installs the newest `iturai-qix` release from PyPI (0.1.0, 0.1.2
and 0.1.3 are published). The script itself is served from the repository's `main` branch at the address below.

```bash
# For your user only: ~/.local/share/qix, commands in ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sh

# For the whole machine, as a systemd service: /opt/qix, commands in /usr/local/bin
curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sudo sh -s -- --service --model Qwen/Qwen2.5-7B-Instruct
```

Then start a server:

```bash
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

To read the script before it runs, download it first: `curl -fsSLO <url>`, read `install.sh`, then
`sh install.sh`. Every line of it except the last defines a function, and the last line calls `main`. A download
cut short therefore runs nothing.

## What it checks first

| Check | Passes when | When it fails |
|---|---|---|
| Operating system | `uname -s` is `Linux` | stops: use a Linux machine, VM or container |
| CPU | `uname -m` is `x86_64` | stops: the wheels are x86_64 only; [build from source](build-from-source.md) on other CPUs |
| NVIDIA driver | `nvidia-smi` lists at least one GPU | stops, and says whether the driver is missing, not loaded, or sees no GPU |
| Driver version | 525 or newer, the oldest driver branch that runs CUDA 12 programs | stops: update the driver |

`--force` turns each stop into a warning and installs anyway: for a machine image built without its GPU, for
example. The script does not check the GPU model. `qix-doctor` does that at the end, when the installed package
has it.

## What it installs, and where

| What | Your user | root |
|---|---|---|
| Python environment holding `iturai-qix` | `~/.local/share/qix` | `/opt/qix` |
| `uv` (pinned to 0.13.9), the Python 3.12 it downloads, uv's cache | `~/.local/share/qix/.qix-tools` | `/opt/qix/.qix-tools` |
| FlashInfer's prebuilt kernels (`flashinfer-jit-cache`), in the same environment | `~/.local/share/qix` | `/opt/qix` |
| `qix-serve`, and `qix` and `qix-doctor` when the package has them: two-line commands that run the ones in the environment | `~/.local/bin` | `/usr/local/bin` |
| What it made, for `--uninstall` | `~/.local/share/qix/.qix-install/manifest` | `/opt/qix/.qix-install/manifest` |

`uv` 0.13.9 comes from its release archive on GitHub
(`https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz`). The script checks
the archive's SHA-256 against the one written in the script before it unpacks anything, and deletes an archive that
does not match. With no `curl`, no `wget`, no network to GitHub, no `sha256sum` or `shasum`, or a wrong hash, the
script tries `python3 -m pip install uv==0.13.9` into the same folder, then a `uv` already on `PATH`. The Python 3.12 is uv's managed build. It lives inside the install, so the
system Python is never used or changed.

The commands in the bin folder are small scripts (`exec /opt/qix/bin/qix-serve "$@"`), not symlinks: the
package's `qix-serve` finds `qix-serve` in its own folder, which a symlink from another folder would hide.

FlashInfer compiles its kernels with `nvcc` the first time they are needed, unless its prebuilt kernels are
installed. After installing the package, the script reads the installed `flashinfer-python` version and installs
`flashinfer-jit-cache` of the same version from `https://flashinfer.ai/whl/cu128`. When that fails (no network to
that address, or no build for that version), the script warns and finishes: qix then needs a CUDA toolkit with
`nvcc`, or FlashInfer's prebuilt kernels (see [installation.md](installation.md)).

**The qix apt or dnf package comes first.** The qix `.deb` and `.rpm` ([linux-packages.md](linux-packages.md))
install `/usr/bin/qix-serve`, `/usr/lib/systemd/system/qix.service` and `/etc/qix/qix.env`, and the packages
`qix-runtime-cu12-torch`, `qix-runtime-cu12-dnn`, `qix-runtime-cu12-libs` and `qix-flashinfer-cu12` that `qix`
depends on. When `dpkg-query` or `rpm -q` reports any of these packages installed, the script stops before it
checks the machine or writes anything, with or without `--force`. A second copy would put a `qix-serve` in
`~/.local/bin` or `/usr/local/bin` ahead of the package's, and an `/etc/systemd/system/qix.service` that hides the
package's unit. The message names the installed packages and the package's commands:

```text
qix-install: error: the qix system package is installed (apt: qix qix-runtime-cu12-torch ...).
qix-install: It already provides qix; use it instead of this script:
qix-install:   run a model:   qix-serve --model <model>      (/usr/bin/qix-serve)
qix-install:   the service:   set QIX_MODEL in /etc/qix/qix.env, then: sudo systemctl enable --now qix
qix-install:   upgrade:       install the package files of a newer release together (there is no apt or dnf repository)
qix-install: To use this script instead, remove the package first: sudo apt remove qix qix-runtime-cu12-torch ...
```

There is no apt or dnf repository, so `apt upgrade` and `dnf upgrade` find no new qix release: an upgrade
installs the newer release's files the same way as the first install ([linux-packages.md](linux-packages.md#upgrade-and-remove)).
On a dnf system the remove command is `sudo dnf remove ...`. To switch to this script instead, remove the package,
then run the script; a later run of the script with `--version V` moves to release `V`. A package removed with its
settings kept (`apt remove` leaves `/etc/qix/qix.env`; dpkg reports `deinstall ok config-files`) does not count
as installed, so after `apt remove` the script runs.

`--prefix` must be a new or empty folder, or one this script installed into before: `--uninstall` deletes the
prefix, so the script refuses a folder that holds anything else, a system folder, and a folder that holds your
home folder. It also refuses a prefix that a system package owns (`dpkg-query -S` or `rpm -qf`), for install and
for `--uninstall`. When that package is one of the qix packages, it prints the message above.

The script does not change your shell start-up files. When `~/.local/bin` is not on `PATH`, it prints the line to
add.

## Options

| Option | What it does |
|---|---|
| `--version V` | install `iturai-qix==V`. Without it, the newest release, and a re-run upgrades to the newest. |
| `--wheel PATH` | install this wheel file, for example one you built ([installation.md](installation.md)) |
| `--find-links DIR` | also look for wheels in `DIR` (a folder or a URL), as `pip --find-links` does |
| `--index-url URL` | also look for packages on this index, after PyPI: for a test release. With the flags the script passes to `uv` today, PyPI is searched first, and `uv` takes a package's versions only from the first index that has it. So a version that exists only on that index is not found: `--version 0.1.0rc4 --index-url https://test.pypi.org/simple/` fails, because PyPI also has `iturai-qix` (checked with `uv pip compile`, 2026-12-16) |
| `--python V` | the Python version of the environment (default `3.12`) |
| `--prefix DIR`, `--bin-dir DIR` | install somewhere else. `--prefix` must be new, empty, or an earlier install by this script |
| `--service` | as root: also install the systemd service (below) |
| `--model ID` | with `--service`: the model written into a new `/etc/qix/qix.env` |
| `--no-doctor` | skip `qix-doctor` at the end |
| `--force` | install even when a check above fails |
| `--dry-run` | print every action, change nothing. The machine checks above still run, so add `--force` to see the plan on a machine without a GPU |
| `--uninstall` | remove what the script installed |
| `--purge` | with `--uninstall`: also remove caches, `/etc/qix` and the `qix` user |

Options go after `sh -s --` when the script comes through a pipe:
`curl -fsSL <url> | sh -s -- --version 0.1.2`.

## The systemd service (`--service`)

`--service` needs root. It adds:

| Path | Contents |
|---|---|
| user `qix` | a system user with no login shell, home `/var/lib/qix`. Made only when it does not exist. |
| `/var/lib/qix/qix` | owned by `qix`: qix's cache (`QIX_CACHE_DIR`), with the start-up cache under `startup/` |
| `/var/lib/qix/huggingface` | owned by `qix`: the Hugging Face cache (`HF_HOME`), with the downloaded models |
| `/etc/qix/qix.env` | the settings, mode `0640`, owner `root:qix`. Written only when the file does not exist, so a re-run never overwrites your edits. |
| `/opt/qix/.qix-install/qix-service` | the program the unit starts: it reads the settings and runs `/opt/qix/bin/qix-serve` with them |
| `/etc/systemd/system/qix.service` | the unit: runs `qix-service` as `qix`, reads `/etc/qix/qix.env`, restarts on failure after 10 s |

`/etc/qix/qix.env` holds one `KEY=value` per line:

| Key | Default | Meaning |
|---|---|---|
| `QIX_MODEL` | empty, or `--model` | Hugging Face id or local folder. The service exits with status 78, and is not restarted, while it is empty. |
| `QIX_HOST` | `127.0.0.1` | address to listen on |
| `QIX_PORT` | `8000` | port to listen on |
| `QIX_CACHE_DIR` | `/var/lib/qix/qix` | qix's cache folder: the start-up cache under `startup/`, and the Triton, FlashInfer and inductor caches beside it ([configuration.md](configuration.md)). The service also sets `TND_STARTUP_CACHE_DIR` to `$QIX_CACHE_DIR/startup`, the folder qix-serve uses itself, so an older qix-serve keeps the same layout. |
| `HF_HOME` | `/var/lib/qix/huggingface` | the Hugging Face download cache |
| `QIX_ARGS` | empty | more `qix-serve` flags, split the way a shell splits words (Python's `shlex`): quotes group words, and nothing is expanded or globbed |
| `HF_TOKEN` | not set | token for gated or private models |

The service passes `QIX_MODEL`, `QIX_HOST`, `QIX_PORT` and `QIX_ARGS` to `qix-serve` as `--model`, `--host`,
`--port` and extra flags, and takes `QIX_ARGS` off the environment so it is applied once. A flag in `QIX_ARGS`
wins over the setting with the same meaning. No shell runs
`QIX_ARGS`. systemd removes quotes when it reads the file, so to keep a space inside one value, wrap the whole value
in single quotes: `QIX_ARGS='--plugin-config "/etc/qix/my plugins.json"'`. After an edit:

```bash
sudo systemctl restart qix
journalctl -u qix -f
```

The service is enabled at install, and started only when `QIX_MODEL` is set. In a container without systemd the
script writes the files and says that it did not enable them.

The `qix` user reaches the GPU through the `/dev/nvidia*` device files. Most driver installs make them readable by
every user. If yours does not, add `qix` to the group that owns them (`ls -l /dev/nvidia0`).

### Network exposure

qix has no authentication and no TLS. The default `QIX_HOST=127.0.0.1` accepts connections from the same machine
only. Setting `QIX_HOST=0.0.0.0` lets every host that can reach the port send requests to the model. Before you do
that, allow the port only from trusted addresses with the host firewall or your cloud's security group, or put an
authenticating reverse proxy in front. [trusted-network.md](trusted-network.md) lists every port qix opens.

## Run it again, or remove it

Running the script again is safe. It reuses the environment and the `uv` it installed, installs the package again
(the newest release, the `--version` given, or the `--wheel` given), replaces the commands, the service program and
the unit file, and keeps `/etc/qix/qix.env`.

To upgrade, run the same command again: with no `--version` it installs the newest release on PyPI, and
`--version V` installs release `V` (`curl -fsSL <url> | sh -s -- --version 0.1.2`). Pass the options of the first install again,
`--service` among them.

```bash
sh install.sh --uninstall            # removes the environment, the commands and the unit
sudo sh install.sh --uninstall --purge
```

| `--uninstall` removes | `--uninstall` keeps | `--purge` also removes |
|---|---|---|
| `/opt/qix` or `~/.local/share/qix` (the environment, `uv`, the Python, uv's cache, the FlashInfer kernels) | `/etc/qix/qix.env` | `/etc/qix` |
| the commands it made in the bin folder | `/var/lib/qix/qix` and `/var/lib/qix/huggingface` (downloaded models) | `/var/lib/qix/qix`, `/var/lib/qix/huggingface`, and `/var/lib/qix` with the user |
| `qix.service` (stopped and disabled first) | the `qix` user | the `qix` user, when the script made it |
| | | as a user: `$QIX_CACHE_DIR`, else `${XDG_CACHE_HOME:-~/.cache}/qix`, and today's start-up cache `~/.cache/tnd/startup`. Your Hugging Face cache is never removed: other tools share it. |

A file in the bin folder that this script did not write for this install is left alone. `--uninstall` deletes the
prefix only when the script's own record says it made the install there, and never a prefix that a system package
owns.

With the qix apt or dnf package installed, `--uninstall` still removes an install this script made earlier (in
`~/.local/share/qix`, say), but it removes `/etc/systemd/system/qix.service` only when the script's record says
it wrote that file, since the file may be your override of the package's unit. As root, `--uninstall --purge`
stops: `/etc/qix`, `/var/lib/qix` and the `qix` user then belong to the package.

## How it is tested

`deploy/install/test.sh` runs the script in `ubuntu:22.04`, `ubuntu:24.04` and `rockylinux:9` containers with
Docker. It installs a small stand-in wheel shaped like the real one (a `qix-serve` entry point and the public shell
`qix-serve` beside it), so it checks the real `uv` and Python downloads, that `qix-serve` from the bin folder reaches
`qix-serve`, the service files, a re-run, an install as a normal user and both uninstalls, but not the CUDA package
or the FlashInfer kernels.
`deploy/install/test.sh --dry-run` runs only the `--dry-run` path and downloads nothing inside the containers.
`deploy/install/install_test.py` (pytest, no container) checks the refusals, the dry-run plan, that a cut
download runs nothing, and how the service program splits `QIX_ARGS`. Both put a fake `dpkg-query` or `rpm` on
`PATH` that reports the qix package installed, and check that the script stops before any write and that
`--uninstall --purge` as root stops.

Verified on 2026-12-16 on one Google Cloud g2-standard-8 (one L4, Ubuntu 24.04, NVIDIA driver 580.196.07), with
`curl -fsSL <url> | sh` as a normal user: the install took 2 min 30 s and put `iturai-qix` 0.1.3 and
`flashinfer-jit-cache` 0.6.17+cu128 in `~/.local/share/qix`. `qix-doctor` passed, and
`qix-serve --model Qwen/Qwen2.5-0.5B-Instruct` answered 63 s after start. That machine had a CUDA toolkit with
`nvcc` and `gcc`, so the driver-only path is still untested. `--service`, `--uninstall` and other GPUs were not run.

# Linux packages: install qix with apt or dnf

qix ships as `.deb` files for apt (Ubuntu, Debian) and `.rpm` files for dnf (RHEL, Rocky, Alma, Fedora). Together
they install one self-contained tree, `/opt/qix`, that holds its own Python, PyTorch, CUDA runtime libraries and
FlashInfer's prebuilt kernels. Nothing else on the machine needs a Python or a torch. The `qix` package adds the
`qix-serve` command and a `qix` systemd service, and it never starts that service on its own.

Each release has five packages per format, because one would be too big for a release file
([below](#why-several-files)). Install all five together.

The packages are files attached to each GitHub release from v0.1.3 on. Earlier releases (0.1.0, 0.1.2) have none;
install those from PyPI ([installation.md](installation.md)). There is no apt or dnf repository
([below](#a-signed-apt-and-dnf-repository)).

**Verified 2026-12-16:** v0.1.3 on Ubuntu 24.04, a GCP g2-standard-8 with one NVIDIA L4 (driver 580.196.07), model
`Qwen/Qwen2.5-0.5B-Instruct`. The five `.deb` files matched `SHA256SUMS`. `sudo apt-get install` took 1 min 45 s and
left the service disabled and inactive. `qix-serve --model` as the user answered `/health` with 200 after 79 s. The
service, with `QIX_MODEL` in `/etc/qix/qix.env`, answered after 78 s on `127.0.0.1:8000`; `systemctl stop` took 1 s.
`apt-get remove` removed `/opt/qix`. The `.rpm` files, other GPUs, other models and the driver-only path (a machine
without `nvcc`) are not verified.

## What the machine needs

| Need | Version | Why |
|---|---|---|
| CPU and OS | x86_64 Linux with glibc 2.28 or newer | The bundled torch wheel is built for `manylinux_2_28`. The package declares `libc6 (>= 2.28)` or `glibc >= 2.28`. |
| Package manager | Ubuntu 22.04 or newer, Debian 12 or newer; RHEL, Rocky or Alma 8 or newer, Fedora | The packages are compressed with zstd. Older dpkg (Debian 11) and rpm cannot read it. |
| NVIDIA driver | R570 or newer | The bundled torch is built for CUDA 12.8, and a CUDA 12.8 build needs an R570 driver. `nvidia-smi` must work. |
| FlashInfer kernels | a CUDA toolkit with nvcc, or FlashInfer's prebuilt kernels (see [installation.md](installation.md)) | The `qix-flashinfer-cu12` package carries the prebuilt kernels, so the driver is enough. A release without that package needs a CUDA toolkit 12.x with `nvcc` on the machine; the install prints a line saying so. |
| C compiler | `gcc` (and `libc6-dev` on Debian and Ubuntu), which the package depends on from the release after 0.1.3 | Triton builds a small C launcher with it at the first start. apt and dnf install it with the package; on 0.1.3 install it yourself (`sudo apt install gcc`, `sudo dnf install gcc`). |
| Disk | 9.5 GB for `/opt/qix`, plus the model | The bundle holds torch, the CUDA libraries and the prebuilt kernels (9.5 GB by `du -sh` on Ubuntu 24.04, v0.1.3; the five compressed packages are 4.2 GB as `.deb`, 4.8 GB as `.rpm`). Models go to `/var/lib/qix/huggingface` for the service, or `~/.cache/huggingface` for you. |

**The package does not install the NVIDIA driver, and does not depend on a driver package.** A driver
package has a different name on each distribution and each driver branch, and a container host has no
driver package at all. Install the driver first:

- Ubuntu: `sudo ubuntu-drivers install --gpgpu`, then reboot.
- Other distributions: NVIDIA's Driver Installation Guide, https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/

## Install

Download the five packages for your system from the release page, then install them with the package manager in
one command, so it can check the dependencies. Replace `0.1.3` with the release you want (0.1.3 or newer; older
releases have no package files). The download is 4.2 GB (`.deb`) or 4.8 GB (`.rpm`); `apt-get install` took 1 min
45 s on the test machine above.

```bash
# Ubuntu, Debian
v=0.1.3
for p in qix qix-runtime-cu12-torch qix-runtime-cu12-dnn qix-runtime-cu12-libs qix-flashinfer-cu12; do
  curl -fLO "https://github.com/Iturintel/qix/releases/download/v$v/${p}_$v-1_amd64.deb"
done
sudo apt install ./qix*_"$v"-1_amd64.deb

# RHEL, Rocky, Alma, Fedora
v=0.1.3
for p in qix qix-runtime-cu12-torch qix-runtime-cu12-dnn qix-runtime-cu12-libs qix-flashinfer-cu12; do
  curl -fLO "https://github.com/Iturintel/qix/releases/download/v$v/$p-$v-1.x86_64.rpm"
done
sudo dnf install ./qix*-"$v"-1.x86_64.rpm
```

`qix` depends on the other four at exactly its own version, so apt and dnf refuse a partial or mixed set. A release
without FlashInfer's prebuilt kernels has no `qix-flashinfer-cu12` file; skip it there (its `curl` fails).

A release candidate is named with a tilde, for example `qix_0.1.0~rc1-1_amd64.deb`. apt and dnf sort it
before `0.1.0`, so the final release upgrades it. A release with packages also carries `SHA256SUMS`; check a download
with `sha256sum -c SHA256SUMS --ignore-missing`.

## Run it once

```bash
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

This runs as you, in the foreground, with every flag the [quickstart](quickstart.md) and
[configuration.md](configuration.md) describe. It downloads the model to your own Hugging Face cache.

## Run it as a service

The package installs the `qix` service and leaves it disabled. To run it:

1. Set the model in `/etc/qix/qix.env`:
   ```bash
   sudoedit /etc/qix/qix.env          # set QIX_MODEL=Qwen/Qwen2.5-7B-Instruct
   ```
2. Enable and start it:
   ```bash
   sudo systemctl enable --now qix
   journalctl -u qix -f               # the start-up log; the server is ready when it prints "listening on"
   curl http://127.0.0.1:8000/health
   ```

The service runs as the `qix` system user. Its downloaded models are in `/var/lib/qix/huggingface` and its
start-up, plan and kernel cache is in `/var/lib/qix/qix`.

### Settings

`/etc/qix/qix.env` holds one `KEY=value` per line. systemd reads it when the service starts, so restart the
service after a change: `sudo systemctl restart qix`.

| Setting | Default | What it does |
|---|---|---|
| `QIX_MODEL` | none (required) | A Hugging Face repository id or a local directory. Becomes `--model`. |
| `QIX_HOST` | `127.0.0.1` | The address the server listens on. Becomes `--host`. |
| `QIX_PORT` | `8000` | The port. Becomes `--port`. |
| `QIX_ARGS` | empty | Extra `qix-serve` flags, split like a shell command line, for example `QIX_ARGS=--trust-remote-code`. `--model` may go here instead of `QIX_MODEL`. |
| `QIX_CACHE_DIR` | `/var/lib/qix/qix` | The start-up, plan and kernel cache. The service puts the start-up cache in `startup/`, FlashInfer's in `flashinfer/`, Triton's in `triton/` and torch's in `inductor/` under it (`TND_STARTUP_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`), unless you set those yourself. |
| `HF_TOKEN` | none | A Hugging Face token, for gated models. |
| `HF_HOME` | `/var/lib/qix/huggingface` | Where model files are downloaded. |

The service runs `/opt/qix/bin/qix-service`. That script turns `QIX_MODEL`, `QIX_HOST`, `QIX_PORT` and
`QIX_ARGS` into flags and then runs `qix-serve`. A flag passed on the command line comes after them, and the
last value of a flag wins. `--print-command` prints the command instead of running it:
`QIX_MODEL=Qwen/Qwen2.5-7B-Instruct /opt/qix/bin/qix-service --print-command`.

When no model is given (`QIX_MODEL`, `--model` in `QIX_ARGS`, or on the command line), `QIX_PORT` is not a port number (1-65535), or `QIX_ARGS` cannot be split like a shell command line, the service exits with code 78 and does not
restart. `journalctl -u qix` names the setting.

`/etc/qix/qix.env` is readable by root only (mode 0600), because it may hold `HF_TOKEN`. systemd reads it
as root before it starts the service.

### Who can reach the server

qix has no authentication and no TLS. The default, `QIX_HOST=127.0.0.1`, answers this machine only. Setting
`QIX_HOST=0.0.0.0` lets every host that can reach the port send requests. Before you do that, allow only
trusted addresses through a firewall (`ufw allow from 10.0.0.0/8 to any port 8000`, or a `firewalld` rich
rule), or put a reverse proxy that checks callers in front of the server. [trusted-network.md](trusted-network.md)
lists every port qix opens.

## What the package installs

| Path | What it is |
|---|---|
| `/opt/qix/python/` | A standalone CPython 3.12 from python-build-standalone |
| `/opt/qix/venv/` | A virtual environment on that Python: qix, its exact torch, the CUDA runtime libraries torch depends on, and FlashInfer's prebuilt kernels. The `qix` package holds qix and its small dependencies; the four runtime packages hold the rest, in the same folder |
| `/opt/qix/BUNDLE` | The Python, torch, FlashInfer, kernel cache and qix versions in the bundle, and the package names |
| `/opt/qix/bin/qix-serve` | Runs the bundle's `qix-serve` with the bundle first on `PATH` |
| `/opt/qix/bin/qix-service` | The service's start command (above) |
| `/usr/bin/qix-serve` | A link to `/opt/qix/bin/qix-serve` |
| `/usr/bin/qix`, `/usr/bin/qix-doctor` | Links into the bundle, made at install only when the bundle has these commands and nothing else uses the name |
| `/usr/lib/systemd/system/qix.service` | The service unit |
| `/etc/qix/qix.env` | The settings file. An upgrade never overwrites it: dpkg keeps your copy, and rpm writes the new one as `qix.env.rpmnew` |
| `/var/lib/qix` | The service's home, owned by the `qix` user: models in `huggingface/`, the cache in `qix/` |

None of these paths belongs to another package, so the package conflicts with nothing.

## Upgrade and remove

- **Upgrade:** install the five newer files the same way, all in one command: `qix` requires its runtime
  packages at exactly its own version. A running service is restarted; a stopped one stays stopped. Your
  `/etc/qix/qix.env` is kept.
- **Remove:** `sudo apt remove 'qix*'` or `sudo dnf remove 'qix*'`. The service is stopped and disabled first. The
  `qix` user and `/var/lib/qix` (the downloaded models and the cache) stay.
  - apt keeps `/etc/qix/qix.env`.
  - dnf keeps an edited `qix.env` as `/etc/qix/qix.env.rpmsave` and deletes an unedited one.
- **Remove everything:** `sudo apt purge 'qix*'` also deletes `/etc/qix/qix.env` and the cache in `/var/lib/qix/qix`.
  dnf has no purge. Delete the models and the user yourself: `sudo rm -rf /var/lib/qix && sudo userdel qix`.

## Build the packages yourself

The `packages` job of the release workflow (`.github/workflows/release.yml`, which calls
`.github/workflows/packages.yml`) runs these steps for each final `v*` tag, in the same run that publishes to PyPI.
Locally they need [uv](https://docs.astral.sh/uv/) and [nfpm](https://nfpm.goreleaser.com/):

```bash
# 1. The bundle, built at the path the packages install to (a venv records its own path).
sudo install -d -o "$USER" /opt/qix
deploy/packages/build-bundle.sh ./iturai_qix-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl /opt/qix
mkdir -p deploy/packages/build && mv /opt/qix deploy/packages/build/qix

# 2. Split it into the five package trees, and write one nfpm config per package.
QIX_VERSION=0.1.0 python3 -I deploy/packages/split-bundle.py deploy/packages/build

# 3. The packages.
cd deploy/packages
for config in build/*.nfpm.yaml; do
  QIX_VERSION=0.1.0 nfpm pkg --packager deb --config "$config" --target dist/
  QIX_VERSION=0.1.0 nfpm pkg --packager rpm --config "$config" --target dist/
done
```

`build-bundle.sh` reads the exact `torch==X` the wheel requires and installs that torch from the CUDA 12.8 torch
index only (`QIX_TORCH_INDEX`), then the wheel, then `flashinfer-jit-cache` at the installed `flashinfer-python`
version from https://flashinfer.ai/whl/cu128. When that index has no matching version, it installs both at the
newest version the index has, if the wheel's requirements still hold; otherwise it prints that the packages need a
CUDA toolkit with nvcc and builds no `qix-flashinfer-cu12`. `deploy/packages/smoke-test.sh` checks the packaging
without a GPU: it splits and packs a small stand-in bundle and installs the `.deb` files in `ubuntu:24.04` and the
`.rpm` files in `rockylinux:9` (Docker).

### Why several files

GitHub refuses a release file over 2 GiB (2,147 MB). The compressed wheels a bundle holds add up to about 5.2 GB
(PyPI and the FlashInfer index, 2026-12-03, torch 2.8.0):

| Package | Holds | Wheel size | Package size (0.1.3, `.deb` / `.rpm`) |
|---|---|---|---|
| `qix` | Python, the venv, qix and its small dependencies, the launcher, the service | small (unmeasured) | 123 / 134 MB |
| `qix-runtime-cu12-torch` | torch, triton, CUDA runtime, nvrtc, cupti, curand, nvjitlink, nvtx, cufile | about 1,250 MB | 912 / 1,031 MB |
| `qix-runtime-cu12-dnn` | cuDNN, cuBLAS | about 1,300 MB | 1,078 / 1,171 MB |
| `qix-runtime-cu12-libs` | NCCL, cuSPARSE, cuSPARSELt, cuSOLVER, cuFFT | about 1,360 MB | 1,252 / 1,415 MB |
| `qix-flashinfer-cu12` | FlashInfer's prebuilt JIT kernels | about 1,280 MB | 871 / 1,017 MB |

The largest file in 0.1.3, the `qix-runtime-cu12-libs` `.rpm`, is 1,415 MB, under the 2,147 MB limit. The workflow
measures each file and fails, naming it, when one is over the limit.

## A signed apt and dnf repository

**Not available yet. It needs the maintainers' decision first.** Today you download a package file and
install it; `apt upgrade` and `dnf upgrade` do not find new releases. A repository would need a signing key
and a place to host the package index. This section will hold its setup lines once it exists.

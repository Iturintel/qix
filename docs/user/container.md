# Container

The qix container image runs the server with one command on any x86_64 Linux machine that has an NVIDIA GPU, its
driver and the NVIDIA Container Toolkit. The image is `linux/amd64` only. Nothing else is installed on the machine:
the image holds Python, torch, the CUDA libraries and qix.

The image is public on GitHub Container Registry as `ghcr.io/iturintel/qix:0.1.3-cu12`; pulling it needs no login. The
download is about 10.1 GB compressed (4 min 14 s on one test machine). Pin the version tag: `latest` currently points
at an older build of 0.1.3 (2026-12-08) than `0.1.3-cu12` (2026-12-10) ([Tags](#tags)).

```bash
docker run --gpus all -p 8000:8000 -v qix:/cache ghcr.io/iturintel/qix:0.1.3-cu12 Qwen/Qwen2.5-7B-Instruct
```

- `--gpus all` gives the container every GPU. `--gpus '"device=0,1"'` gives it two.
- `-p 8000:8000` publishes the server's port.
- `-v qix:/cache` keeps the model download and qix's start-up caches in a Docker volume named `qix`, so the second
  start does not download the model again.
- The first argument is the model: a Hugging Face id, or a path inside the container.

The server is ready when `GET /health` answers `200`:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Say hello."}]}'
```

## The server has no authentication

Anyone who can reach the port can use the model. The image binds the server to `0.0.0.0` inside the container, so the
`-p` flag alone decides who can reach it:

| You publish | Who can reach the server |
|---|---|
| `-p 127.0.0.1:8000:8000` | only this machine. Use this on a shared host. |
| `-p 8000:8000` | every machine that can reach this one on port 8000 |

Docker writes its own firewall rules for a published port, and on many Linux hosts those rules come before the host
firewall (`ufw`, `firewalld`). Do not count on the host firewall to close a port Docker published. To serve other
machines, publish on `127.0.0.1` and put a reverse proxy that checks who is calling (nginx or Envoy with your own
authentication) in front. [trusted-network.md](trusted-network.md) lists every socket qix opens.

## Settings

Every qix channel (the container, the system package, the cloud recipes) reads the same settings. In the container
they are environment variables (`-e NAME=value`). A flag on the command line wins over the variable.

| Variable | Default in the image | Meaning |
|---|---|---|
| `QIX_MODEL` | none | Hugging Face id or local path. The first argument sets it too. |
| `QIX_HOST` | `0.0.0.0` | Bind address inside the container |
| `QIX_PORT` | `8000` | Port inside the container |
| `QIX_CACHE_DIR` | `/cache/qix` | qix's start-up, plan and kernel caches. `--cache-dir` on the command line wins over it |
| `QIX_ARGS` | empty | Extra `qix-serve` flags, split the way a shell splits words (quotes group words, `""` is an empty word, `*` is not expanded); an unmatched quote stops the start with exit 2: `-e QIX_ARGS="--max-num-seqs 64"` |
| `HF_TOKEN` | empty | Your Hugging Face token, for a gated model |
| `HF_HOME` | `/cache/huggingface` | Where model downloads go |
| `QIX_SKIP_DOCTOR` | `0` | `1` skips the machine check below |

Any `qix-serve` flag can also follow the model on the command line
([configuration.md](configuration.md) lists them):

```bash
docker run --gpus all -p 127.0.0.1:8000:8000 -v qix:/cache -e HF_TOKEN \
  ghcr.io/iturintel/qix:0.1.3-cu12 meta-llama/Llama-3.1-8B-Instruct --max-num-seqs 64
```

## What happens at start

The entrypoint, in order:

1. takes the model from the first argument or `QIX_MODEL`. With neither, it prints how to pass one and exits with
   code `64`;
2. creates `QIX_CACHE_DIR` and `HF_HOME` and points the start-up, Triton, torch compile and FlashInfer kernel
   caches into `QIX_CACHE_DIR` (`FLASHINFER_WORKSPACE_BASE` defaults to `QIX_CACHE_DIR/flashinfer`), so a new
   container reuses the kernels the last one compiled. When it cannot write there, it says so and exits with code `73`;
3. runs `qix-doctor --model <model>` (plain `qix-doctor` when the model comes as a `--model` flag), the machine check, when the image has it ([doctor.md](doctor.md)). A FAIL (the doctor's exit code `1`) stops the
   container with code `1`, so a container started without `--gpus` stops at once instead of failing later. WARN
   lines do not stop it, and neither does a doctor that breaks before it finishes (any other exit code): the
   entrypoint says so and starts the server. `QIX_SKIP_DOCTOR=1` skips the check;
4. replaces itself with `qix-serve --model <model> --host <QIX_HOST> --port <QIX_PORT> <QIX_ARGS> <your flags>`. It unsets `QIX_ARGS` first, so a server that reads
   `QIX_ARGS` itself does not apply those flags a second time.

`tini` is the container's first process. It passes `docker stop`'s SIGTERM to the server. The server waits up to
10 s for the requests it holds, aborts what is still running, then shuts down; the whole stop can take up to 30 s
([operations.md](operations.md)). A longer stop timeout does not give a generation more time. Docker's default of
10 s is too short for the shutdown, so stop with `docker stop -t 30`, or start with `docker run --stop-timeout 30`.

The image's health check calls `/health` every 30 s. It does not count a failure in the first 30 minutes, because a
large model takes minutes to download and load. `docker ps` shows `health: starting` until `/health` first answers
`200`, then `healthy`.

Measured start times, `0.1.3-cu12` with Qwen/Qwen2.5-0.5B-Instruct on one NVIDIA L4 (GCP g2-standard-8):

| Start | `/health` answered `200` after |
|---|---|
| first start, empty cache volume (model download included) | 127 s |
| second start, same cache volume | 73 s |

A larger model takes longer; no other model was timed. `docker stop -t 30` took 2 s on that machine.

A command found on the image's `PATH` runs instead of the server: `docker run --rm -it ghcr.io/iturintel/qix:0.1.3-cu12 bash`.

## Local models

Mount the folder and pass its path inside the container:

```bash
docker run --gpus all -p 127.0.0.1:8000:8000 -v qix:/cache -v /srv/models:/models:ro \
  ghcr.io/iturintel/qix:0.1.3-cu12 /models/Qwen2.5-7B-Instruct
```

## Shared memory

A layout that runs several processes (one per GPU, or a group of GPUs per copy) passes tensors through `/dev/shm`.
Docker gives a container 64 MB there, which is too small. On a machine with more than one GPU, add `--ipc=host`, or
`--shm-size=16g` when you cannot share the host's IPC namespace.

## Docker Compose

`deploy/docker/compose.yaml` in the qix repository starts the same server with the GPUs, the volume, `ipc: host` and a
port published on `127.0.0.1`:

```bash
QIX_MODEL=Qwen/Qwen2.5-7B-Instruct docker compose -f deploy/docker/compose.yaml up -d
```

The file uses `ghcr.io/iturintel/qix:0.1.3-cu12`. Compose reads `QIX_MODEL` for every command, so `docker compose ps`
and `docker compose down` stop with an interpolation error unless `QIX_MODEL` is set too.

## The cache volume and file owners

The image runs as user `qix`, uid `1000`. A new named volume (`-v qix:/cache`) starts with the right owner. A host
directory (`-v /srv/qix-cache:/cache`) must be writable by uid `1000`, or run the container as your own user:
`--user "$(id -u):$(id -g)"`.

## Tags

| Tag | What it holds |
|---|---|
| `ghcr.io/iturintel/qix:<version>-cu12` | one release, for example `0.1.3-cu12`, on CUDA 12.9: `iturai-qix==<version>` from PyPI |
| `ghcr.io/iturintel/qix:latest` | meant to be the newest release |

Published today: `0.1.3-cu12` (built 2026-12-10) and `latest` (built 2026-12-08). Both hold iturai-qix 0.1.3 from the
same commit, but they are different builds: `latest` points at the older one and has not been moved. Pin
`0.1.3-cu12`. There is no image for 0.1.0 or 0.1.2.

Each image carries a signed build provenance attestation:
`gh attestation verify oci://ghcr.io/iturintel/qix:<tag> --owner iturintel`.

## Build the image yourself

The Dockerfile is `deploy/docker/Dockerfile`; the build context is `deploy/docker/`.

```bash
docker build -t qix deploy/docker                                  # the newest iturai-qix release on PyPI
docker build -t qix --build-arg QIX_VERSION=0.1.2 deploy/docker    # one release from PyPI
cp dist/iturai_qix-*-cp312-*.whl deploy/docker/wheels/ && docker build -t qix deploy/docker   # a wheel you built
```

The image is for `linux/amd64` only: the wheels are built for x86_64. It is about 19 GB, and a build needs about
40 GB free disk. It starts from the CUDA 12.9 *devel* image. FlashInfer may compile an attention kernel when qix
warms up, and for that it needs a CUDA toolkit with `nvcc`, or FlashInfer's prebuilt kernels (the
`flashinfer-jit-cache` package). The image does not install `flashinfer-jit-cache`, so it keeps the devel base,
which carries `nvcc`.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| `qix-doctor` fails on the GPU check, or `could not select device driver "" with capabilities: [[gpu]]` | the container sees no GPU | add `--gpus all`; install the NVIDIA Container Toolkit on the host |
| `cannot write /cache/qix ... as uid 1000` | a host directory mounted at `/cache` belongs to another user | `chown -R 1000:1000` that directory, or add `--user "$(id -u):$(id -g)"` |
| a gated model fails with `401` | no Hugging Face token | add `-e HF_TOKEN=<token>` |
| ranks die with a shared-memory or NCCL error on a multi-GPU machine | `/dev/shm` is 64 MB | add `--ipc=host` |
| `docker ps` shows `unhealthy` | `/health` did not answer `200` for 90 s after the first 30 minutes | `docker logs <container>` |

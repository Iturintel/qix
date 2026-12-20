# deploy/docker: the qix container image

The files that build and run `ghcr.io/iturintel/qix`. The page for users is
[docs/user/container.md](../../docs/user/container.md).

The image is public: `ghcr.io/iturintel/qix:0.1.3-cu12`, `linux/amd64` only, about 10.1 GB compressed. `latest` currently
points at an older build of 0.1.3 (2026-12-08) than `0.1.3-cu12` (2026-12-10), so pin the version tag. Build the image
yourself only to change it ([Build](#build)).

| File | What it does |
|---|---|
| `Dockerfile` | Two stages. The first installs Python 3.12 with `uv` and `iturai-qix` from PyPI (`QIX_VERSION`; empty = the newest release) into the venv `/opt/qix`, or the wheel in `wheels/` when one is there (CI and development builds). It leaves out `nvidia-cutlass-dsl-libs-cu13`: `nvidia-cudnn-frontend` asks for the CUDA 13 CUTLASS DSL libraries, but torch here is the CUDA 12.8 build, so the image keeps only the cu12 set. The second copies `/opt` onto a clean CUDA 12.9 Ubuntu 24.04 image, adds `curl` and `tini`, and runs as user `qix` (uid 1000). |
| `entrypoint.sh` | POSIX `sh`. Turns the settings (`QIX_MODEL` or the first argument, `QIX_HOST`, `QIX_PORT`, `QIX_CACHE_DIR`, `QIX_ARGS`, `HF_HOME`) into `qix-serve` flags, runs `qix-doctor` when it is installed (only its exit 1, a FAIL, stops the start), then `exec`s the server. A flag on the command line wins over a variable. |
| `healthcheck.sh` | The image's `HEALTHCHECK`: `GET /health` on the address the entrypoint wrote to `/tmp/qix-listen`. |
| `compose.yaml` | Docker Compose example: `ghcr.io/iturintel/qix:0.1.3-cu12`, every GPU, `ipc: host`, the cache volume, the port on `127.0.0.1`. Every compose command, `ps` and `down` too, needs `QIX_MODEL` set. |
| `wheels/` | Empty in git. For CI and development: copy one wheel whose tag matches `PYTHON_VERSION` (`*-cp312-*.whl` by default) here to build the image from it instead of PyPI. |

## Build

```bash
docker build -t qix deploy/docker                                      # newest iturai-qix release on PyPI
docker build -t qix --build-arg QIX_VERSION=0.1.2 deploy/docker        # one PyPI release
cp dist/iturai_qix-*-cp312-*.whl deploy/docker/wheels/ && docker build -t qix deploy/docker   # CI / development
```

The image is about 19 GB (19.0 GB measured with 0.1.0; torch and its CUDA libraries, FlashInfer and the CUDA devel
base make up most of it). A build needs about 40 GB free in the Docker VM: stage 1 and the final stage each hold a
copy of `/opt`.

Build arguments:

| Argument | Default | Meaning |
|---|---|---|
| `BASE` | `nvidia/cuda:12.9.1-devel-ubuntu24.04` | The image both stages start from. FlashInfer's warm-up needs a CUDA toolkit with `nvcc`, or FlashInfer's prebuilt kernels (`flashinfer-jit-cache`). The image does not install `flashinfer-jit-cache`, so it keeps the devel image, which carries `nvcc`. `nvidia/cuda:12.9.1-runtime-ubuntu24.04` fits only an image that installs it. |
| `QIX_VERSION` | empty (newest) | The `iturai-qix` release to install from PyPI. Ignored for the install (still the image's version label) when `wheels/` holds a wheel |
| `PYTHON_VERSION` | `3.12` | The venv's Python; the release wheels are cp310 to cp313, so any of 3.10 to 3.13 works |
| `VCS_REF`, `BUILD_DATE` | empty | Written into the OCI labels |

The release pipeline is `.github/workflows/container.yml` in the qix repository. After the `release` workflow
publishes a final tag's wheels to PyPI, it builds this image with `QIX_VERSION` set to that same version (it waits
until PyPI serves the cp312 wheel), pushes `<version>-cu12` and `latest` to `ghcr.io`, and attaches a build provenance
attestation. A manual run builds the image and pushes nothing.

## Check the files

```bash
shellcheck -s sh deploy/docker/entrypoint.sh deploy/docker/healthcheck.sh
docker run --rm -i hadolint/hadolint < deploy/docker/Dockerfile
python3 -m pytest -q tests/test_qix_container_package.py
```

The server has no authentication: read the "no authentication" section of the user page before you publish the port
beyond `127.0.0.1`.

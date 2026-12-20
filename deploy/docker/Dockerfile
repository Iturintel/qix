# syntax=docker/dockerfile:1.7
#
# The official qix container image: iturai-qix from PyPI in a Python 3.12 virtual environment at /opt/qix, on an
# NVIDIA CUDA 12.9 Ubuntu 24.04 base. The server starts through deploy/docker/entrypoint.sh.
#
# Build from the build context deploy/docker/:
#
#   docker build -t qix deploy/docker                                   # the newest iturai-qix release on PyPI
#   docker build -t qix --build-arg QIX_VERSION=0.1.2 deploy/docker     # one PyPI release (what the release does)
#   cp dist/*.whl deploy/docker/wheels/ && docker build -t qix deploy/docker
#                                                                       # CI and development: a wheel you built
#                                                                       # (wheels/ wins over PyPI)
#
# Run:  docker run --gpus all -p 8000:8000 -v qix:/cache qix Qwen/Qwen2.5-7B-Instruct
#
# The page for users is docs/user/container.md.

# BASE is the CUDA image both stages start from.
#
# FlashInfer may compile an attention kernel at warm-up. For that it needs a CUDA toolkit with `nvcc`, or FlashInfer's
# prebuilt kernels (the flashinfer-jit-cache package). This image does not install flashinfer-jit-cache, so it
# starts from the CUDA *devel* image, which carries `nvcc`; the image is about 19 GB. The devel image is about
# 3.5 GB larger than the runtime image. An image that installs flashinfer-jit-cache can start from the runtime image
# instead:
#
#   --build-arg BASE=nvidia/cuda:12.9.1-runtime-ubuntu24.04
ARG BASE=nvidia/cuda:12.9.1-devel-ubuntu24.04
# uv, the Python installer, copied in from its official image. Pinned so a rebuild installs the same way.
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.12

FROM ${UV_IMAGE} AS uv

# ---------------------------------------------------------------------------------------------------------------
# Stage 1: install Python and the wheel into /opt/qix. Nothing from this stage but /opt reaches the final image.
FROM ${BASE} AS build

# QIX_VERSION: the iturai-qix release to install from PyPI, for example 0.1.2. Empty means the newest release.
# A wheel in wheels/ (CI and development builds) is installed instead, and QIX_VERSION then only labels the image.
ARG QIX_VERSION=""
# The Python the venv runs. The release wheels are built for CPython 3.10, 3.11, 3.12 and 3.13.
ARG PYTHON_VERSION=3.12

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

COPY --from=uv /uv /usr/local/bin/uv
COPY wheels/ /wheels/

# Packages the install leaves out. nvidia-cudnn-frontend (a flashinfer-python dependency; 1.33.0 and 1.34.0 both)
# requires `nvidia-cutlass-dsl[cu13]` on Linux, so a plain install brings the CUTLASS DSL libraries twice:
# nvidia-cutlass-dsl-libs-cu12 (nvidia-cutlass-dsl's default) and nvidia-cutlass-dsl-libs-cu13 (304 MiB unpacked,
# under nvidia_cutlass_dsl/cu13/). torch 2.8.0 here is the CUDA 12.8 build, so the image keeps the cu12 set only.
# The DSL picks the newest flavor the driver supports among those installed, so with cu12 alone it loads cu12 on a
# CUDA 12 or a CUDA 13 driver.

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN echo nvidia-cutlass-dsl-libs-cu13 > /tmp/uv-excludes.txt \
 && uv python install "${PYTHON_VERSION}" \
 && uv venv --python "${PYTHON_VERSION}" /opt/qix \
 && pytag="cp${PYTHON_VERSION//./}" \
 && shopt -s nullglob \
 && wheels=(/wheels/*-"${pytag}"-*.whl) \
 && if [ "${#wheels[@]}" -gt 1 ]; then echo "wheels/ holds ${#wheels[@]} ${pytag} wheels; keep one" >&2; exit 1; fi \
 && if [ "${#wheels[@]}" -eq 1 ]; then \
        echo "installing ${wheels[0]}"; \
        uv pip install --python /opt/qix/bin/python --excludes /tmp/uv-excludes.txt "${wheels[0]}"; \
    else \
        spec="iturai-qix${QIX_VERSION:+==${QIX_VERSION}}"; \
        echo "installing ${spec} from PyPI"; \
        uv pip install --python /opt/qix/bin/python --excludes /tmp/uv-excludes.txt "${spec}"; \
    fi \
 && if uv pip show --python /opt/qix/bin/python nvidia-cutlass-dsl-libs-cu13 >/dev/null 2>&1; then \
        echo "nvidia-cutlass-dsl-libs-cu13 is installed; the excludes did not apply" >&2; exit 1; fi \
 && /opt/qix/bin/python -W ignore -c "import tnd, flashinfer, cutlass, cutlass.cute" \
 && { [ -x /opt/qix/bin/qix-serve ] || [ -x /opt/qix/bin/tnd-serve ]; } \
 && uv pip freeze --python /opt/qix/bin/python > /opt/qix/requirements.lock

# ---------------------------------------------------------------------------------------------------------------
# Stage 2: the image people run.
FROM ${BASE}

ARG QIX_VERSION=""
ARG VCS_REF=""
ARG BUILD_DATE=""

LABEL org.opencontainers.image.title="qix" \
      org.opencontainers.image.description="qix: an OpenAI-compatible LLM inference server for NVIDIA GPUs" \
      org.opencontainers.image.url="https://github.com/Iturintel/qix" \
      org.opencontainers.image.source="https://github.com/Iturintel/qix" \
      org.opencontainers.image.documentation="https://iturintel.github.io/qix/container/" \
      org.opencontainers.image.vendor="Iturintel" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${QIX_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.created="${BUILD_DATE}"

# curl: tnd-serve fetches a model's config.json with it, and the health check uses it.
# tini: PID 1. It forwards SIGTERM to the server and reaps the rank processes a multi-GPU layout starts.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl tini \
 && rm -rf /var/lib/apt/lists/*

# The image's user is `qix`, uid 1000 (Ubuntu's own `ubuntu` user had it). /cache belongs to it, and a named volume
# mounted at /cache starts with that owner. Mode 1777 also lets `docker run --user <uid>` write there.
RUN userdel --remove ubuntu 2>/dev/null || true \
 && useradd --uid 1000 --user-group --create-home --shell /bin/bash qix \
 && mkdir -p /cache/huggingface /cache/qix \
 && chown -R qix:qix /cache \
 && chmod 1777 /cache

COPY --from=build /opt/python /opt/python
COPY --from=build /opt/qix /opt/qix
COPY --chmod=0755 entrypoint.sh /usr/local/bin/qix-entrypoint
COPY --chmod=0755 healthcheck.sh /usr/local/bin/qix-healthcheck

# The settings contract every qix channel shares (docs/user/container.md). The entrypoint turns these into
# qix-serve flags; a flag given on the command line wins.
ENV PATH=/opt/qix/bin:${PATH} \
    VIRTUAL_ENV=/opt/qix \
    QIX_HOST=0.0.0.0 \
    QIX_PORT=8000 \
    QIX_CACHE_DIR=/cache/qix \
    HF_HOME=/cache/huggingface \
    PYTHONUNBUFFERED=1

# Numeric, so Kubernetes `runAsNonRoot` can check it without a runAsUser (uid 1000 is the user `qix` made above).
USER 1000:1000
WORKDIR /home/qix
VOLUME ["/cache"]
EXPOSE 8000

# Loading a large model takes minutes, so the check allows 30 minutes before a failure counts. /health answers 503
# while the model loads and 200 once the server takes requests (docs/user/operations.md).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30m --retries=3 CMD ["/usr/local/bin/qix-healthcheck"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/qix-entrypoint"]
CMD []

<p align="center">
  <img alt="qix: Faster than vLLM. Simpler than Ollama. By IturAI." src="https://raw.githubusercontent.com/Iturintel/qix/main/docs/assets/logo/qix-banner.png" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/iturai-qix/"><img alt="PyPI" src="https://img.shields.io/pypi/v/iturai-qix?label=pypi"></a>
  <a href="https://pypi.org/project/iturai-qix/#files"><img alt="Python 3.10 to 3.13" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue"></a>
  <a href="https://pypistats.org/packages/iturai-qix"><img alt="downloads" src="https://img.shields.io/pypi/dm/iturai-qix"></a>
  <a href="https://github.com/Iturintel/qix/releases"><img alt="release" src="https://img.shields.io/github/v/release/Iturintel/qix"></a>
  <a href="https://github.com/Iturintel/qix/blob/main/LICENSE"><img alt="license Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://github.com/Iturintel/qix/actions/workflows/ci.yml"><img alt="ci" src="https://github.com/Iturintel/qix/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://iturintel.github.io/qix/"><img alt="docs" src="https://github.com/Iturintel/qix/actions/workflows/pages.yml/badge.svg"></a>
  <a href="https://github.com/Iturintel/qix#models-and-gpus"><img alt="GPUs: Ampere, Ada, Hopper, Blackwell" src="https://img.shields.io/badge/GPU-Ampere%20%7C%20Ada%20%7C%20Hopper%20%7C%20Blackwell-76B900?logo=nvidia&logoColor=white"></a>
  <a href="https://github.com/Iturintel/qix#quickstart"><img alt="OpenAI-compatible API" src="https://img.shields.io/badge/API-OpenAI--compatible-412991"></a>
</p>

**qix** tunes itself to your GPU, layer by layer. One command, `qix-serve`, reads your GPUs and the checkpoint,
then picks the parallel layout, sizes the KV cache, captures CUDA graphs and chooses each layer's kernels for that
GPU generation, from FlashInfer, FlashMLA, CUTLASS, DeepGEMM and its own CUDA and Triton kernels. The step loop
(scheduler, paged KV blocks, batching, HTTP server, tokenizer) runs in C++; Python runs only the model's forward
pass. A model starts with no hand-set flags, and existing clients connect over an OpenAI-compatible
HTTP API.

[Benchmarks](#benchmarks) · [Install](#install) · [Quickstart](#quickstart) · [Models and GPUs](#models-and-gpus) · [How it works](#how-it-works) · [Documentation](#documentation) · [Contributing](#contributing)

> **Status.** Early open-source release, licensed under the [Apache License 2.0](https://github.com/Iturintel/qix/blob/main/LICENSE). Each serving rule names
> the measurement behind it, or says `UNMEASURED`.


### Why qix

- **The step loop is C++.** The scheduler, the paged KV block manager, the batch assembler, the HTTP server, the
  tokenizer and the chat template run in C++. Python runs the model's forward pass and holds configuration.
- **No flags to tune.** `qix-serve` probes the GPUs and the checkpoint, then picks the layout (one process, replicas,
  expert-parallel or tensor-parallel), the KV pool, the batch limits and the CUDA graph sizes. `--dry-run` prints
  the plan without loading anything.
- **Kernels per GPU.** FlashInfer, FlashMLA, CUTLASS, DeepGEMM and qix's own CUDA and Triton kernels are chosen per
  model and per GPU generation, from Ampere to Blackwell Ultra.
- **Existing clients work.** OpenAI chat and completions, streaming, tool calls, structured output and `/metrics`.

## Benchmarks

DeepSeek-V4-Flash on 4x B300, 120 concurrent coding-agent sessions (growing multi-turn contexts, prefix cache on, each
session pinned to one GPU rank). qix, vLLM 0.30.0 and SGLang 0.5.23 ran on the same node, with the same prompts, in one
run (20261207000616).

<img alt="120 concurrent sessions, per GPU: qix 207,710 tok/s, SGLang 133,759, vLLM 131,901. Requests per second per node: qix 4.07, SGLang 2.60, vLLM 2.57. TTFT p50/p99: qix 1.2/5.8 s, SGLang 1.7/8.6 s, vLLM 2.5/7.1 s. ITL p50/p99: qix 11/427 ms, SGLang 0.09/919 ms, vLLM 21/608 ms per streamed chunk." src="https://raw.githubusercontent.com/Iturintel/qix/main/docs/assets/benchmarks/v4-flash-4xb300-c120.svg" width="100%">

All three engines hit the prefix cache on 96.3-96.6 % of prompt tokens, so the lead holds on fresh work too: qix
serves 57 % more requests and 56 % more generated tokens per second than SGLang. SGLang streams tokens in bursts,
so its median gap between tokens is 0.09 ms. vLLM's ITL is measured between streamed chunks of 1.12 tokens on
average.

More runs, and the two scripts to measure your own server: [benchmarks/](https://github.com/Iturintel/qix/blob/main/benchmarks/README.md).

## Install

You need:
- Linux on x86_64;
- an NVIDIA GPU and its driver;
- a C and C++ compiler and the Python headers (`apt-get install g++ python3-dev` on Debian and Ubuntu; `g++`
  brings `gcc` with it). Triton builds a small C launcher with them at first use, and FlashInfer compiles C++: with
  `gcc` alone it stops with a `cc1plus` error;
- a CUDA toolkit with `nvcc`, or FlashInfer's prebuilt kernels (see installation.md). Without one of them a model that
  uses FlashInfer refuses to start, because FlashInfer would have to compile its attention kernels. With only the driver, install the prebuilt
  kernels: [docs/user/installation.md](docs/user/installation.md#serving-with-the-driver-only);
- Python 3.10, 3.11, 3.12 or 3.13, the versions PyPI has wheels for (release 0.1.3).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install iturai-qix          # or: pip install iturai-qix
```

Or start the server with one line and no environment to manage. [uv](https://docs.astral.sh/uv/) fetches Python 3.12,
the wheel and its dependencies into a cached environment, then runs the server:

```bash
uvx --python 3.12 --from iturai-qix qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

`--python` takes 3.10, 3.11, 3.12 or 3.13.

On Linux x86_64, one command installs qix with its own `uv` and Python 3.12, and can add a systemd service:
`curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sh`
([docs/user/install-script.md](https://github.com/Iturintel/qix/blob/main/docs/user/install-script.md)).

Other ways to install release 0.1.3, each run on an NVIDIA L4 on 2026-12-16:

- the container image: `docker run --gpus all -p 127.0.0.1:8000:8000 -v qix:/cache ghcr.io/iturintel/qix:0.1.3-cu12 <model>`
  ([docs/user/container.md](https://github.com/Iturintel/qix/blob/main/docs/user/container.md));
- `.deb` and `.rpm` packages on the [v0.1.3 release](https://github.com/Iturintel/qix/releases/tag/v0.1.3)
  ([docs/user/linux-packages.md](https://github.com/Iturintel/qix/blob/main/docs/user/linux-packages.md));
- Kubernetes, with the Helm chart or one manifest
  ([docs/user/kubernetes.md](https://github.com/Iturintel/qix/blob/main/docs/user/kubernetes.md));
- a Google Cloud VM image, family `qix` in project `iturai-qix-images`
  ([docs/user/cloud-images.md](https://github.com/Iturintel/qix/blob/main/docs/user/cloud-images.md)).

A plain `pip install` or `uvx` start compiles FlashInfer's kernels on first use, so it needs `g++`, not only `gcc`. With
`gcc` alone the start stops with `cannot execute 'cc1plus'`.

The wheel installs `qix-serve` and pulls the exact `torch` release it was built against. To build from source
instead, see [docs/user/build-from-source.md](https://github.com/Iturintel/qix/blob/main/docs/user/build-from-source.md). The full install guide, with a
table of common problems, is [docs/user/installation.md](https://github.com/Iturintel/qix/blob/main/docs/user/installation.md).

## Quickstart

```bash
qix-serve --dry-run --model Qwen/Qwen2.5-7B-Instruct   # print the plan for your GPUs, start nothing
qix-serve --model Qwen/Qwen2.5-7B-Instruct             # serve on 127.0.0.1:8000
```

From a second shell:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

To plan for a node you do not have, add `--assume-node <family>x<count>`, for example `b300x8`. The families are
`h100`, `h200`, `b200` and `b300`. The server has no authentication and no TLS. Keep it on a trusted network
([docs/user/trusted-network.md](https://github.com/Iturintel/qix/blob/main/docs/user/trusted-network.md)). The quickstart with the start-up log explained is
[docs/user/quickstart.md](https://github.com/Iturintel/qix/blob/main/docs/user/quickstart.md).

## Models and GPUs

| Family | Example checkpoints | Formats |
| :--- | :--- | :--- |
| Llama, Mistral, GLM | Llama 3.x, Mistral 7B | bf16, fp16, block FP8 |
| Qwen2, Qwen3 dense | Qwen2.5-7B/14B-Instruct | bf16, fp16, block FP8 |
| Qwen3 MoE | Qwen3-30B-A3B, Qwen3-235B-A22B-FP8 | bf16, block FP8 |
| gpt-oss (Hopper) | gpt-oss-20b, gpt-oss-120b | MXFP4 |
| DeepSeek MLA | DeepSeek-V2/V3, GLM-5.1-FP8 | bf16, block FP8 |
| DeepSeek-V4, V4.1 (Blackwell) | DeepSeek-V4-Flash, V4.1-Flash | FP8/MXFP8 dense, FP4/MXFP4 experts |
| Kimi (text tower) | Kimi K2.5 | compressed-tensors int4 |
| Embeddings (Python API) | BGE, E5, gte, GTE-Qwen2 | bf16, fp16 |

GPUs: Ampere (A100, A10), Ada (L4, L40S), Hopper (H100, H200), Blackwell (B200) and Blackwell Ultra (B300). An
architecture outside the table, AWQ and NVFP4 are refused at start, with the reason. The list per architecture,
and the layout `qix-serve` picks on each node, is in [docs/user/supported-models.md](https://github.com/Iturintel/qix/blob/main/docs/user/supported-models.md).

## How it works

```mermaid
flowchart LR
    C["client: OpenAI HTTP"] --> S["C++ server, tokenizer,<br/>scheduler, KV blocks, batch"]
    S --> R["model runner, CUDA graphs<br/>(Python + GPU kernels)"]
    R --> S
    A["auto-config: GPUs + checkpoint<br/>-> serving profile"] -.-> S
```

- Start-up: `qix-serve` reads the GPUs (NVML) and the checkpoint. It picks the first matching rule of a JSON
  serving profile (`csrc/serve_auto/profiles/`), sizes the KV pool from free memory, captures CUDA graphs and times
  kernel variants. It prints every value it chose on `auto-config:` lines.
- Configuration: any engine flag overrides a derived value, and the log says so. See
  [docs/user/configuration.md](https://github.com/Iturintel/qix/blob/main/docs/user/configuration.md).
- Plugins: a shared library can supply admission, events, the model source and channel security through the
  plugin ABI in `include/tnd/plugin/`. See [docs/user/plugins.md](https://github.com/Iturintel/qix/blob/main/docs/user/plugins.md).

## Documentation

| Page | Covers |
| :--- | :--- |
| [installation](https://github.com/Iturintel/qix/blob/main/docs/user/installation.md) · [build-from-source](https://github.com/Iturintel/qix/blob/main/docs/user/build-from-source.md) | What a machine needs; the CMake build |
| [quickstart](https://github.com/Iturintel/qix/blob/main/docs/user/quickstart.md) | One GPU, one request, the start-up log |
| [cloud-recipes](https://github.com/Iturintel/qix/blob/main/docs/user/cloud-recipes.md) | qix on SkyPilot, RunPod, Vast.ai, Modal or Hugging Face Inference Endpoints |
| [openai-server](https://github.com/Iturintel/qix/blob/main/docs/user/openai-server.md) | Routes, request fields, streaming |
| [configuration](https://github.com/Iturintel/qix/blob/main/docs/user/configuration.md) · [supported-models](https://github.com/Iturintel/qix/blob/main/docs/user/supported-models.md) | Derived values and flags; architectures and GPUs |
| [operations](https://github.com/Iturintel/qix/blob/main/docs/user/operations.md) · [metrics](https://github.com/Iturintel/qix/blob/main/docs/user/metrics.md) · [trusted-network](https://github.com/Iturintel/qix/blob/main/docs/user/trusted-network.md) | Readiness, shutdown, `/metrics`, what qix listens on |
| [plugins](https://github.com/Iturintel/qix/blob/main/docs/user/plugins.md) · [not-included](https://github.com/Iturintel/qix/blob/main/docs/user/not-included.md) | The plugin ABI; what this repository leaves out |

## Contributing

Read [CONTRIBUTING.md](https://github.com/Iturintel/qix/blob/main/CONTRIBUTING.md): the build, the core tests (`python3 scripts/core_set.py local --changed`),
the pull request, and the sign-off ([DCO](https://github.com/Iturintel/qix/blob/main/DCO)). The `ci` workflow runs the same core tests and a wheel build on
every pull request. Conduct: [CODE_OF_CONDUCT.md](https://github.com/Iturintel/qix/blob/main/CODE_OF_CONDUCT.md).

- **A bug.** Open an issue with the output of `qix-serve --dry-run --model <model>`, `nvidia-smi -L`, and the
  `auto-config:` lines and the error from the start-up log.
- **A vulnerability.** Do not open an issue. Report it privately as [SECURITY.md](https://github.com/Iturintel/qix/blob/main/SECURITY.md) describes.
- **Third-party code.** [NOTICE](https://github.com/Iturintel/qix/blob/main/NOTICE) lists the code built into qix and each component's licence.

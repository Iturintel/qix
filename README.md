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

### DeepSeek-V4-Flash on 4x B300

120 concurrent coding-agent sessions (growing multi-turn contexts, prefix cache on, each
session pinned to one GPU rank). qix, vLLM 0.30.0 and SGLang 0.5.23 ran on the same node, with the same prompts, in one
run (20261207000616).

<img alt="120 concurrent sessions, per GPU: qix 207,710 tok/s, SGLang 133,759, vLLM 131,901. Requests per second per node: qix 4.07, SGLang 2.60, vLLM 2.57. TTFT p50/p99: qix 1.2/5.8 s, SGLang 1.7/8.6 s, vLLM 2.5/7.1 s. ITL p50/p99: qix 11/427 ms, SGLang 0.09/919 ms, vLLM 21/608 ms per streamed chunk." src="https://raw.githubusercontent.com/Iturintel/qix/main/docs/assets/benchmarks/v4-flash-4xb300-c120.svg" width="100%">

All three engines hit the prefix cache on 96.3-96.6 % of prompt tokens, so the lead holds on fresh work too: qix
serves 57 % more requests and 56 % more generated tokens per second than SGLang. SGLang streams tokens in bursts,
so its median gap between tokens is 0.09 ms. vLLM's ITL is measured between streamed chunks of 1.12 tokens on
average.

### gpt-oss-120b on 1x H100 SXM

Coding-agent sessions, prefix cache on, each session pinned to one GPU rank. qix and vLLM 0.30.0 ran on the same node,
with the same prompts and settings (run 20261219194436). At 256 concurrent requests qix generates 334.6 tok/s against
vLLM's 296.1 (1.13x). Median time between tokens is 24 ms against 959 ms. qix's TTFT p99 is 505.2 s against
264.5 s, so vLLM has the lower tail at c256.

<img alt="gpt-oss-120b, 1x H100 SXM, 256 concurrent requests: qix 334.6 generated tok/s, vLLM 296.1. Requests per second per node: qix 1.22, vLLM 1.08. TTFT p50/p99: qix 164.2/505.2 s, vLLM 205.6/264.5 s. ITL p50/p99: qix 24/218 ms, vLLM 959/3,764 ms. Cache hit: qix 60.7 %, vLLM 0.7 %." src="https://raw.githubusercontent.com/Iturintel/qix/main/docs/assets/benchmarks/gpt-oss-120b-1xh100-c256.png" width="100%">

### Qwen3.6-35B-A3B on 1x H200

Coding-agent sessions, prefix cache on, each session pinned to one GPU rank. qix and vLLM 0.30.0 ran on the same node,
with the same prompts and settings (run 20261219193247). **qix failed the run's correctness probes, so the chart ranks no engine.** qix passed 18 of 21 probes at c12 and
14 of 16 at c8. vLLM passed 11 of 11 and 19 of 21. Read the numbers as measurements, not as a verdict. At 12 concurrent requests qix generates 342.4 tok/s against
vLLM's 131.8, and serves 0.52 requests per second against 0.20. qix's TTFT p99 is 11.3 s against 30.8 s, but its TTFT p50
is 2.2 s against 1.5 s. Median ITL is 21 ms for both. qix's cache hit is 96.3 % against vLLM's 61.9 %, so part of the
gap is cache reuse. At c8 vLLM is ahead on tokens per minute per GPU (6,597,560 against 5,810,810).

<img alt="Qwen3.6-35B-A3B, 1x H200, 12 concurrent requests: qix 342.4 generated tok/s, vLLM 131.8. Requests per second per node: qix 0.52, vLLM 0.20. TTFT p50/p99: qix 2.2/11.3 s, vLLM 1.5/30.8 s. ITL p50/p99: qix 21/409 ms, vLLM 21/512 ms. Cache hit: qix 96.3 %, vLLM 61.9 %. Throughput per GPU including cached prompt tokens: qix 105,016 tok/s, vLLM 41,144. The run's parity check failed, so no engine is ranked." src="https://raw.githubusercontent.com/Iturintel/qix/main/docs/assets/benchmarks/qwen3-6-35b-a3b-1xh200-c12.png" width="100%">

### DeepSeek-V4-Flash on 2x B300

Coding-agent sessions, prefix cache on, each session pinned to one GPU rank. qix and SGLang 0.5.23 ran on the same node,
with the same prompts and settings (run 20261218221730). vLLM was not measured in this run. At 60 concurrent requests
qix generates 2,034.5 tok/s against SGLang's 1,537.9 (1.32x), and serves 3.18 requests per second against 2.41.
Median time between tokens is 5 ms against 14 ms. TTFT p50 is 1.0 s against 0.9 s, so SGLang is slightly ahead there.

<img alt="DeepSeek-V4-Flash, 2x B300, 60 concurrent requests: qix 2,034.5 generated tok/s, SGLang 1,537.9. Requests per second per node: qix 3.18, SGLang 2.41. TTFT p50/p99: qix 1.0/5.5 s, SGLang 0.9/5.3 s. ITL p50/p99: qix 5/495 ms, SGLang 14/526 ms. Cache hit: 96.4 % for both." src="https://raw.githubusercontent.com/Iturintel/qix/main/docs/assets/benchmarks/deepseek-v4-flash-2xb300-c60.png" width="100%">

More runs, and the two scripts to measure your own server: [benchmarks/](https://github.com/Iturintel/qix/blob/main/benchmarks/README.md).

## Install

Pick a way to run qix and open it. Each block can be copied and run as it is. Each one serves
`Qwen/Qwen2.5-7B-Instruct` on port 8000; swap in any [supported model](#models-and-gpus). The **Needs** line lists what
the machine must have before you start. Every channel needs Linux on x86_64 and an NVIDIA GPU from Ampere (A100, A10)
onward. When the server is up, test it with the request in the [Quickstart](#quickstart).

Each channel marked *ran* started release 0.1.3 and answered a request on an NVIDIA L4 on 2026-12-16.

<details>
<summary><b>Docker</b>: one command, everything in the image (<i>ran</i>)</summary>

**Needs:** Docker, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and NVIDIA driver 575 or later. The image is about 10 GB; Python, PyTorch, CUDA, the compilers and FlashInfer's
kernels are inside it.

```bash
docker run --gpus all -p 127.0.0.1:8000:8000 -v qix:/cache \
  ghcr.io/iturintel/qix:0.1.3-cu12 Qwen/Qwen2.5-7B-Instruct
```

The volume `qix` keeps the model and the tuned kernels, so the second start is faster. For a gated model add
`-e HF_TOKEN=<token>`. Docker Compose, settings and upgrades: [docs/user/container.md](https://github.com/Iturintel/qix/blob/main/docs/user/container.md).
</details>

<details>
<summary><b>Kubernetes with Helm</b> (<i>ran</i>)</summary>

**Needs:** a cluster with a GPU node and the
[NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) (or the GPU Operator), so that pods can ask for
`nvidia.com/gpu`; Helm 3; a volume of 100 GB or more for the model cache. On a cluster that runs the NVIDIA runtime
through a RuntimeClass (k3s, for example), add `--set runtimeClassName=nvidia`.

```bash
git clone https://github.com/Iturintel/qix.git && cd qix
helm install qix deploy/helm/qix --set model=Qwen/Qwen2.5-7B-Instruct
kubectl get pods -l app.kubernetes.io/instance=qix -w      # wait for Ready
kubectl port-forward service/qix 8000:8000
```

Gated models, several GPUs and node selection: [docs/user/kubernetes.md](https://github.com/Iturintel/qix/blob/main/docs/user/kubernetes.md).
</details>

<details>
<summary><b>Kubernetes without Helm</b>: one manifest (<i>ran</i>)</summary>

**Needs:** the same cluster as for Helm, without Helm.

```bash
kubectl apply -f https://raw.githubusercontent.com/Iturintel/qix/main/deploy/k8s/qix.yaml
kubectl port-forward service/qix 8000:8000
```

To serve another model, download the file and change `QIX_MODEL` in the ConfigMap at its top.
</details>

<details>
<summary><b>Install script</b>: qix with its own Python, and a systemd service if you want one (<i>ran</i>)</summary>

**Needs:** the NVIDIA driver, `curl` and a C compiler (`gcc`). The script brings its own `uv` and Python 3.12 and
installs FlashInfer's prebuilt kernels, so no CUDA toolkit is needed.

```bash
curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sh
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

Options, the systemd service and uninstalling: [docs/user/install-script.md](https://github.com/Iturintel/qix/blob/main/docs/user/install-script.md).
</details>

<details>
<summary><b>apt or dnf</b>: <code>.deb</code> and <code>.rpm</code> packages with a systemd service (<i>ran</i>, <code>.deb</code>)</summary>

**Needs:** the NVIDIA driver and about 10 GB of disk under `/opt/qix`. The packages carry their own Python, PyTorch,
CUDA libraries and FlashInfer's prebuilt kernels.

Ubuntu or Debian:

```bash
v=0.1.3
for p in qix qix-runtime-cu12-torch qix-runtime-cu12-dnn qix-runtime-cu12-libs qix-flashinfer-cu12; do
  curl -fLO "https://github.com/Iturintel/qix/releases/download/v$v/${p}_$v-1_amd64.deb"
done
sudo apt install ./qix*_"$v"-1_amd64.deb
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

RHEL, Rocky, Alma or Fedora:

```bash
v=0.1.3
for p in qix qix-runtime-cu12-torch qix-runtime-cu12-dnn qix-runtime-cu12-libs qix-flashinfer-cu12; do
  curl -fLO "https://github.com/Iturintel/qix/releases/download/v$v/$p-$v-1.x86_64.rpm"
done
sudo dnf install ./qix*-"$v"-1.x86_64.rpm
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

To run it as a service instead: set `QIX_MODEL` in `/etc/qix/qix.env`, then `sudo systemctl enable --now qix`.
The files are split in five because GitHub refuses a release file over 2 GiB:
[docs/user/linux-packages.md](https://github.com/Iturintel/qix/blob/main/docs/user/linux-packages.md).
</details>

<details>
<summary><b>pip or uv</b>: into your own Python environment (<i>ran</i>)</summary>

**Needs:** the most of any channel:
- Python 3.10, 3.11, 3.12 or 3.13 (the versions PyPI has wheels for);
- a C and C++ compiler and the Python headers: `sudo apt-get install g++ python3-dev` on Debian and Ubuntu. Triton
  builds a small C launcher at first use, and FlashInfer compiles C++. With `gcc` alone the start stops with
  `cannot execute 'cc1plus'`;
- a CUDA toolkit with `nvcc`, or FlashInfer's prebuilt kernels
  ([driver only](https://github.com/Iturintel/qix/blob/main/docs/user/installation.md#serving-with-the-driver-only)).

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install iturai-qix          # or: pip install iturai-qix
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

Or one line with no environment to manage. [uv](https://docs.astral.sh/uv/) fetches Python, the wheel and its
dependencies into a cached environment:

```bash
uvx --python 3.12 --from iturai-qix qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

The wheel pulls the exact `torch` release it was built against. Common problems are listed in a table in
[docs/user/installation.md](https://github.com/Iturintel/qix/blob/main/docs/user/installation.md); to build from source see
[docs/user/build-from-source.md](https://github.com/Iturintel/qix/blob/main/docs/user/build-from-source.md).
</details>

<details>
<summary><b>Google Cloud</b>: a ready VM image (<i>ran</i>)</summary>

**Needs:** a Google Cloud project with GPU quota and the `gcloud` CLI. The public image family `qix` in project
`iturai-qix-images` holds the driver, Docker and the qix container. It starts qix at boot.

```bash
gcloud compute instances create qix-1 --zone us-central1-a --machine-type g2-standard-8 \
  --image-family qix --image-project iturai-qix-images --boot-disk-size 200GB \
  --maintenance-policy TERMINATE --metadata user-data=QIX_MODEL=Qwen/Qwen2.5-7B-Instruct

# wait for the "qix: READY" line on the serial console (2 to 3 minutes for a small model)
gcloud compute instances get-serial-port-output qix-1 --zone us-central1-a | grep 'qix:'

# qix listens on the VM's 127.0.0.1; reach it through an SSH tunnel
gcloud compute ssh qix-1 --zone us-central1-a -- -L 8000:localhost:8000
```

`g2-standard-8` has one L4. When a zone has no L4 left, try another zone. Settings:
[docs/user/cloud-images.md](https://github.com/Iturintel/qix/blob/main/docs/user/cloud-images.md). An AWS AMI and an Azure
image can be built from the same Packer template
([deploy/cloud-images](https://github.com/Iturintel/qix/blob/main/deploy/cloud-images/README.md)); none is published yet.
</details>

<details>
<summary><b>Vast.ai</b>: a rented GPU by the hour (<i>ran</i>)</summary>

**Needs:** a Vast.ai account with credit and the `vastai` CLI (`pip install vastai`, then `vastai set api-key <key>`).

```bash
# the cheapest L40S with a direct port; note the offer id
vastai search offers 'gpu_name=L40S num_gpus=1 disk_space>=200 direct_port_count>=1' -o 'dph'

vastai create instance <offer id> --image ghcr.io/iturintel/qix:0.1.3-cu12 --disk 200 \
  --env '-p 8000:8000 -e QIX_MODEL=Qwen/Qwen2.5-7B-Instruct -e QIX_HOST=0.0.0.0 -e QIX_PORT=8000 -e QIX_CACHE_DIR=/cache/qix -e HF_HOME=/cache/huggingface' \
  --args

vastai show instance <instance id>        # the public <ip>:<port> mapped to 8000
vastai destroy instance <instance id> -y  # stop paying
```

Keep `--args` last. **The mapped port is open to the internet** and qix has no authentication. To keep the server
private, use SSH mode and a tunnel:
[deploy/recipes/vast](https://github.com/Iturintel/qix/blob/main/deploy/recipes/vast/README.md).
</details>

<details>
<summary><b>RunPod</b>: a rented GPU by the hour</summary>

**Needs:** a RunPod account with credit, an API key in `RUNPOD_API_KEY`, and `jq`.

```bash
API=https://api.runpod.io/v2; AUTH="Authorization: Bearer $RUNPOD_API_KEY"

POD=$(curl -s $API/pods -H "$AUTH" -H 'Content-Type: application/json' -d '{
  "name": "qix", "image": "ghcr.io/iturintel/qix:0.1.3-cu12", "disk": 30,
  "mounts": {"persistent": {"size": 200, "path": "/cache"}}, "ports": ["8000/http"],
  "gpu": {"id": "NVIDIA L40S", "count": 1, "minCudaVersion": "12.9"},
  "env": {"QIX_MODEL": "Qwen/Qwen2.5-7B-Instruct", "QIX_HOST": "0.0.0.0", "QIX_PORT": "8000",
          "QIX_CACHE_DIR": "/cache/qix", "HF_HOME": "/cache/huggingface"}
}' | jq -r .id)

curl -s https://$POD-8000.proxy.runpod.net/health     # 200 once the model has loaded
curl -s -X DELETE $API/pods/$POD -H "$AUTH"          # stop paying
```

The proxy URL is public and qix has no authentication. This block follows RunPod's REST API v2 schema; it has not yet
run against a live account. The template form: [deploy/recipes/runpod](https://github.com/Iturintel/qix/blob/main/deploy/recipes/runpod/README.md).
</details>

<details>
<summary><b>SkyPilot, Modal, Hugging Face Inference Endpoints</b></summary>

**Needs:** an account on that service; for SkyPilot, a cloud it can reach.

```bash
git clone https://github.com/Iturintel/qix.git && cd qix

# SkyPilot: the cheapest of L40S, A100 or H100 on any cloud you have set up
sky launch -c qix deploy/recipes/skypilot/qix.yaml --env QIX_MODEL=Qwen/Qwen2.5-7B-Instruct

# Modal: a serverless endpoint
QIX_MODEL=Qwen/Qwen2.5-7B-Instruct modal deploy deploy/recipes/modal/qix_modal.py
```

Hugging Face Inference Endpoints: a custom container `ghcr.io/iturintel/qix:0.1.3-cu12`, port 8000, health route
`/health`, `QIX_MODEL=/repository`. These three have not yet run on their own services:
[docs/user/cloud-recipes.md](https://github.com/Iturintel/qix/blob/main/docs/user/cloud-recipes.md).
</details>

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

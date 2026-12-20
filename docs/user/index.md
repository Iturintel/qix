# qix user documentation

qix is an LLM inference server with a paged KV cache. The work that other
engines do in Python on every step runs in C++ here: the scheduler, the KV block manager, the
batch assembler, the HTTP server, the tokenizer and the chat template. Python loads the model,
runs the forward pass on the GPU, and holds policy and configuration. The server speaks the
OpenAI HTTP API (`/v1/chat/completions`, `/v1/completions`). One command, `qix-serve`, reads the
GPU, the GPU count and the checkpoint's `config.json`, picks a serving layout from a serving
profile, and starts one process or several copies behind a local router.

These pages describe the tree as it is. A feature that is still in review is not described here.

## Pages

| Page | What it covers |
|---|---|
| [installation.md](installation.md) | Every way to install (the wheel, the Linux packages, the install script, the container image, Kubernetes, cloud images and recipes, a source build), what the machine needs, and what each way puts where |
| [cloud-images.md](cloud-images.md) | Machine images for AWS, Google Cloud and Azure that start qix from user-data. They run the container image. One Google Cloud image is public; AWS and Azure images are not built |
| [install-script.md](install-script.md) | The one-command installer for Linux: what it checks, what it puts where (with FlashInfer's prebuilt kernels), the optional systemd service, and how to remove it |
| [linux-packages.md](linux-packages.md) | Install with apt or dnf: the `.deb` and `.rpm` packages (on the GitHub release from v0.1.3), the `qix` service and its settings file |
| [build-from-source.md](build-from-source.md) | The CMake commands, the CUDA architectures a build targets, and the tests |
| [doctor.md](doctor.md) | `qix-doctor`: check a machine (OS, driver, GPUs, torch, FlashInfer, disk, a model's size) and get the fix for each problem |
| [container.md](container.md) | Run the server from the container image with one `docker run`: settings, the cache volume, the port and who can reach it. The image is `ghcr.io/iturintel/qix:0.1.3-cu12`, linux/amd64 |
| [quickstart.md](quickstart.md) | Start a server on one GPU, send a request, read the start-up log |
| [openai-server.md](openai-server.md) | Every HTTP route, the request fields read and ignored, tool calls, structured output, streaming |
| [configuration.md](configuration.md) | The `QIX_` settings every launch reads, what auto-configuration derives, serving profiles, and the flags `qix-serve` takes |
| [supported-models.md](supported-models.md) | The model architectures qix loads, the profiles that cover them, and the GPU families those profiles have rules for |
| [model-validation.md](model-validation.md) | What the CPU planning check proves for each model, and what still needs a GPU |
| [plugins.md](plugins.md) | The plugin ABI headers, what the plugin host loads, which hooks the engine calls, and the Python provider registry |
| [not-included.md](not-included.md) | Parts that are not in this repository |
| [trusted-network.md](trusted-network.md) | What qix listens on and what it trusts |
| [cloud-recipes.md](cloud-recipes.md) | One-command recipes for SkyPilot, RunPod, Vast.ai, Modal and Hugging Face Inference Endpoints, the settings they share, and who can reach each. None has been run on a GPU yet |
| [kubernetes.md](kubernetes.md) | Run the server on Kubernetes with the Helm chart or one manifest: GPUs, the cache volume, the probes and who can reach it. The chart is not in a chart repository |
| [operations.md](operations.md) | Readiness, shutdown, sleep and wake, the queue cap and upgrades |
| [metrics.md](metrics.md) | What `GET /metrics` returns |

## Terms used on these pages

- **Rank**: one `python3 -m tnd.serve` process. It loads the model (or its share of the model) on
  its GPU(s) and serves HTTP.
- **Copy**: one rank, or one group of ranks, that serves requests on its own.
- **Node router**: `tnd-node-router`, the C++ front end that `qix-serve` starts when it runs more
  than one copy, or an expert-parallel group, on one host.
- **Serving profile**: a JSON file under `csrc/serve_auto/profiles/` that says, for one family of
  models, which layout to use on which GPUs.
- **Layout**: how the ranks share the GPUs: `single` (one process), `replicas` (one whole copy per
  GPU) or `ep` (expert-parallel groups).

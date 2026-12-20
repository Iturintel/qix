# Cloud recipes

Each recipe starts qix on one rented GPU with one command or one form, and serves the OpenAI API on port 8000.
Every recipe runs the same public container image, `ghcr.io/iturintel/qix:0.1.3-cu12`, and reads the same settings. The files are in
[`deploy/recipes/`](https://github.com/Iturintel/qix/tree/main/deploy/recipes) of the repository.

| Cloud | Recipe | Start it with |
|---|---|---|
| A VM cloud SkyPilot reaches (AWS, GCP, Azure, Lambda, Nebius and others; not RunPod or Kubernetes, where the task has no Docker) | [`skypilot/qix.yaml`](https://github.com/Iturintel/qix/blob/main/deploy/recipes/skypilot/qix.yaml) | `sky launch -c qix deploy/recipes/skypilot/qix.yaml` |
| RunPod | [`runpod/`](https://github.com/Iturintel/qix/tree/main/deploy/recipes/runpod): a pod template and its README | the console's template form; the REST commands target RunPod's retired v1 API (see below) |
| Vast.ai | [`vast/`](https://github.com/Iturintel/qix/tree/main/deploy/recipes/vast): docker options, a start script and a README | `vastai create instance` |
| Modal | [`modal/qix_modal.py`](https://github.com/Iturintel/qix/blob/main/deploy/recipes/modal/qix_modal.py) | `modal deploy deploy/recipes/modal/qix_modal.py` |
| Hugging Face Inference Endpoints | [`hf-endpoints/README.md`](https://github.com/Iturintel/qix/blob/main/deploy/recipes/hf-endpoints/README.md) | the endpoint form, custom container |

The image needs no registry login. It is about 10.1 GB compressed and for `linux/amd64` only; `docker pull` took
4 min 14 s on a GCP g2-standard-8. The recipes pin the `0.1.3-cu12` tag, because `latest` is an older build of
0.1.3. You can also install qix from PyPI or with the install script on the machine ([installation.md](installation.md)).

None of these recipes has been run on a GPU yet. Each was checked only for syntax and against the provider's
documented format.

## Settings every recipe reads

| Variable | Default in the recipes | What it does |
|---|---|---|
| `QIX_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | a Hugging Face id or a local path |
| `QIX_HOST` | `0.0.0.0` | the address qix listens on; a container must listen beyond `127.0.0.1` for the provider to reach it |
| `QIX_PORT` | `8000` | the port |
| `QIX_ARGS` | empty | extra engine flags, split like a shell command line, for example `--dtype bfloat16 --trust-remote-code` |
| `QIX_CACHE_DIR` | `/cache/qix` | qix's start-up, plan and kernel cache |
| `HF_HOME` | `/cache/huggingface` | where the weights download to |
| `HF_TOKEN` | empty | a Hugging Face token, needed only for a gated model |

A flag on the command line wins over the variable. The flags themselves are in
[configuration.md](configuration.md).

Pick a GPU qix has code for, compute capability 8.0, 8.9, 9.0, 10.0 or 10.3: A100, L4, L40S, H100, H200, B200 or
B300 ([installation.md](installation.md)). The weights must fit: a 7B model in BF16 needs about 15 GB, a 70B model about 140 GB.

## The first start is slow

The first start downloads the weights and tunes kernels for the GPU. Until the model is loaded, the port is
closed or `GET /health` answers `503`. Then it answers `200 {"status":"ok","model":"<id>"}`
([operations.md](operations.md)). Every recipe that has a readiness setting points it at `/health` and allows
30 minutes for it. A recipe with a persistent volume (RunPod, Modal, and SkyPilot on the same cluster) keeps the
weights and the cache, so a restart skips that work.

## Who can reach the server

qix has no authentication. Anyone who can reach the port can send requests and use the GPU you pay for.
What each recipe exposes:

| Recipe | What is reachable | How to keep it private |
|---|---|---|
| SkyPilot | `ports: 8000` opens port 8000 to every address | delete the `ports` line and use `ssh -L 8000:localhost:8000 qix` |
| RunPod | `https://<pod id>-8000.proxy.runpod.net`, for anyone with the address | keep the address private and stop the pod when you are done. An SSH tunnel needs `sshd` in the image and an exposed TCP port, and the qix image has no `sshd` |
| Vast.ai | `<public ip>:<public port>`, over plain HTTP | leave `-p 8000:8000` out, use SSH mode and an SSH tunnel |
| Modal | the `*.modal.run` URL Modal prints, for anyone with the address | Modal's proxy auth: add `requires_proxy_auth=True` to `@modal.web_server` |
| Hugging Face | a Protected endpoint checks a Hugging Face token; a Public one is open | choose Protected |

The checks in the last column belong to the provider, in front of the container. [trusted-network.md](trusted-network.md)
lists what qix listens on.

## SkyPilot

[`qix.yaml`](https://github.com/Iturintel/qix/blob/main/deploy/recipes/skypilot/qix.yaml) asks for one GPU, the
cheapest of L4, L40S, A100-80GB, A100 and H100 that SkyPilot finds, and 200 GB of disk. The task needs Docker on
the host, so it runs on VM clouds only, not on RunPod or Kubernetes.

```bash
pip install 'skypilot[aws]'     # or the extra for your cloud; then `sky check`
sky launch -c qix deploy/recipes/skypilot/qix.yaml --env QIX_MODEL=Qwen/Qwen2.5-7B-Instruct
sky status --endpoint 8000 qix  # the address to send requests to
sky down qix                    # stop paying
```

- On a virtual machine, the task pulls the image and runs it with Docker (`--gpus all`), with `~/qix-cache` on the
  VM mounted at `/cache`.
- The container runs as your VM user's uid, so it can write `~/qix-cache`. The settings reach it through a file,
  `~/.qix.env` (mode 600), so they survive the `sudo docker` fallback.
- `--image-id docker:ghcr.io/iturintel/qix:0.1.3-cu12` (running the task inside the image, as on Kubernetes or RunPod)
  is not supported. SkyPilot installs its runtime inside such a container with root or sudo, and the qix image runs
  as uid 1000 without sudo.
- For a gated model, add `--secret HF_TOKEN`; SkyPilot reads the value from your shell and hides it in its output.
- `sky serve up -n qix deploy/recipes/skypilot/qix.yaml` runs it as a managed service. The `service:` section's
  readiness probe is `GET /health`, with 30 minutes of start-up grace.

## Modal

[`qix_modal.py`](https://github.com/Iturintel/qix/blob/main/deploy/recipes/modal/qix_modal.py) is a Modal app with one
web function. Modal pulls the image, starts `qix-serve` on port 8000 and routes the endpoint's traffic to it.

```bash
pip install modal && modal setup
QIX_MODEL=Qwen/Qwen2.5-7B-Instruct modal deploy deploy/recipes/modal/qix_modal.py
```

The settings are read on your machine when you deploy: `QIX_MODEL`, `QIX_ARGS`, `QIX_MODAL_GPU` (default `L40S`),
and `QIX_MODAL_SECRET`, the name of a Modal secret that holds `HF_TOKEN` for a gated model. The recipe points
the weights and every cache qix uses (start-up, Triton, Inductor, FlashInfer) at the Modal volume `qix-cache`. A
container that has had no request for 15 minutes stops, and the next request starts a new one.

## RunPod, Vast.ai and Hugging Face Inference Endpoints

Each has a README beside its files with the exact form fields:
[RunPod](https://github.com/Iturintel/qix/blob/main/deploy/recipes/runpod/README.md),
[Vast.ai](https://github.com/Iturintel/qix/blob/main/deploy/recipes/vast/README.md),
[Hugging Face Inference Endpoints](https://github.com/Iturintel/qix/blob/main/deploy/recipes/hf-endpoints/README.md).

**RunPod's REST commands do not work today.** The RunPod README's `curl` commands and `qix-template.json` use
RunPod's REST API v1 (`rest.runpod.io`). RunPod retired that API on 2026-11-15, and `rest.runpod.io` no longer
resolves. These commands have not been ported to its current API.
Creating the template in RunPod's web console, from the table in the README, does not use that API, so the retired
API does not affect it.

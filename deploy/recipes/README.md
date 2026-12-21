# Cloud recipes

One recipe per GPU cloud. Each runs the image `ghcr.io/iturintel/qix:0.1.4-cu12` on one GPU and serves the OpenAI API on
port 8000. [docs/user/cloud-recipes.md](../../docs/user/cloud-recipes.md) says how to start each one, the
settings they share, and who can reach the server.

The image is public, so no registry login is needed. It is about 10.1 GB compressed. None of these recipes has been
run on a GPU yet. RunPod's REST commands target RunPod's retired v1 API; the [RunPod README](runpod/README.md) says
what still works.

| Directory | Cloud |
|---|---|
| [skypilot/](skypilot/qix.yaml) | a VM cloud SkyPilot reaches (not RunPod or Kubernetes) |
| [runpod/](runpod/README.md) | RunPod |
| [vast/](vast/README.md) | Vast.ai |
| [modal/](modal/qix_modal.py) | Modal |
| [hf-endpoints/](hf-endpoints/README.md) | Hugging Face Inference Endpoints |

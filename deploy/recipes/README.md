# Cloud recipes

One recipe per GPU cloud. Each runs the image `ghcr.io/iturintel/qix` on one GPU and serves the OpenAI API on
port 8000. [docs/user/cloud-recipes.md](../../docs/user/cloud-recipes.md) says how to start each one, the
settings they share, and who can reach the server.

**The container image is not published yet.** `ghcr.io/iturintel/qix:latest` does not exist today, so every recipe
here fails at its first pull until a release publishes the image.

| Directory | Cloud |
|---|---|
| [skypilot/](skypilot/qix.yaml) | any cloud SkyPilot reaches |
| [runpod/](runpod/README.md) | RunPod |
| [vast/](vast/README.md) | Vast.ai |
| [modal/](modal/qix_modal.py) | Modal |
| [hf-endpoints/](hf-endpoints/README.md) | Hugging Face Inference Endpoints |

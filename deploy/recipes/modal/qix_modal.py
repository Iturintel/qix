"""qix on Modal: the OpenAI API of one model, served from the image ghcr.io/iturintel/qix on one GPU.

The image is public; QIX_IMAGE defaults to release 0.1.3. This app has not been deployed on Modal yet.

    QIX_MODEL=Qwen/Qwen2.5-7B-Instruct modal deploy deploy/recipes/modal/qix_modal.py
    QIX_MODEL=Qwen/Qwen2.5-7B-Instruct modal serve deploy/recipes/modal/qix_modal.py    # dev URL, stops on Ctrl-C

Settings are read on your machine when you deploy, and baked into the app:

    QIX_MODEL         Hugging Face id (default Qwen/Qwen2.5-7B-Instruct)
    QIX_ARGS          extra engine flags, split like a shell command line
    QIX_MODAL_GPU     Modal GPU type (default L40S; qix has GPU code for L4, L40S, A100, H100, H200 and B200)
    QIX_MODAL_SECRET  name of a Modal secret that holds HF_TOKEN, for a gated model (default: none)
    QIX_IMAGE         the image (default ghcr.io/iturintel/qix:0.1.3-cu12)

Weights and qix's start-up, Triton, Inductor and FlashInfer caches live on the Modal volume `qix-cache`, so a cold
start after the first one skips the download and the kernel tuning. The web endpoint Modal prints is reachable by anyone who has the address; qix has no
authentication (docs/user/cloud-recipes.md says what Modal offers for that).
"""

from __future__ import annotations

import os
import shlex
import subprocess

import modal

PORT = 8000
MODEL = os.environ.get("QIX_MODEL", "Qwen/Qwen2.5-7B-Instruct")
EXTRA_ARGS = os.environ.get("QIX_ARGS", "")
GPU = os.environ.get("QIX_MODAL_GPU", "L40S")
SECRET = os.environ.get("QIX_MODAL_SECRET", "")
IMAGE = os.environ.get("QIX_IMAGE", "ghcr.io/iturintel/qix:0.1.3-cu12")
CACHE = "/cache"

image = (
    modal.Image.from_registry(IMAGE)
    # Modal starts its own process in the container; the image's entry point would start a second server.
    .entrypoint([])
    .env(
        {
            "QIX_MODEL": MODEL,
            "QIX_ARGS": EXTRA_ARGS,
            "QIX_HOST": "0.0.0.0",
            "QIX_PORT": str(PORT),
            "QIX_CACHE_DIR": f"{CACHE}/qix",
            "HF_HOME": f"{CACHE}/huggingface",
            # qix-serve points its own caches (start-up, FlashInfer, Triton, Inductor) under QIX_CACHE_DIR;
            # XDG_CACHE_HOME keeps other tools' caches on the volume too.
            "XDG_CACHE_HOME": f"{CACHE}/qix",
        }
    )
)

app = modal.App("qix")
cache = modal.Volume.from_name("qix-cache", create_if_missing=True)


def serve_command(model: str, extra_args: str, port: int = PORT) -> list[str]:
    """The qix-serve command line for one model; extra_args is split like a shell command line."""
    return [
        "qix-serve",
        "--model",
        model,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        *shlex.split(extra_args),
    ]


@app.function(
    image=image,
    gpu=GPU,
    volumes={CACHE: cache},
    secrets=[modal.Secret.from_name(SECRET)] if SECRET else [],
    # The first start downloads the weights and tunes kernels for this GPU.
    timeout=24 * 60 * 60,
    scaledown_window=15 * 60,
)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=PORT, startup_timeout=30 * 60)
def serve() -> None:
    """Start qix-serve; Modal routes the endpoint's HTTP traffic to PORT once it accepts connections."""
    # The flags are on the command line; QIX_ARGS stays out of the server's environment so they are not read twice.
    env = {k: v for k, v in os.environ.items() if k != "QIX_ARGS"}
    subprocess.Popen(serve_command(MODEL, EXTRA_ARGS), env=env)

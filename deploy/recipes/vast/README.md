# qix on Vast.ai

**The image is not published yet.** `ghcr.io/iturintel/qix:latest` does not exist today, so the instance fails to pull
it until a release publishes the image.

A Vast.ai instance runs the image `ghcr.io/iturintel/qix:latest` on one GPU and serves the OpenAI API on port
8000. Vast starts a container in one of two launch modes, and each needs a different setup:

| Launch mode | Who starts qix | What you pass |
|---|---|---|
| Entry point (`--args`) | the image's own entry point | the docker options below and `--args` with nothing after it |
| SSH or Jupyter (`--ssh`, `--jupyter`) | [`onstart.sh`](onstart.sh), because Vast replaces the entry point | the docker options below and `--onstart deploy/recipes/vast/onstart.sh` |

SSH mode lets you log in to read `/cache/qix.log` (`QIX_LOG_DIR` moves it); entry-point mode is the shorter path.
`onstart.sh` exits non-zero when qix-serve is missing or stops within 5 seconds of starting, and prints the end of the log.

## Docker options

```text
-p 8000:8000 -e QIX_MODEL=Qwen/Qwen2.5-7B-Instruct -e QIX_HOST=0.0.0.0 -e QIX_PORT=8000
-e QIX_CACHE_DIR=/cache/qix -e HF_HOME=/cache/huggingface -e HF_TOKEN=<token, only for a gated model>
```

`/cache/qix` and `/cache/huggingface` are paths inside the image, on the instance's disk. Outside the image (the
SkyPilot recipe on a VM) the cache defaults to `$HOME/qix-cache` instead, a host path bind-mounted at `/cache`.
`onstart.sh` itself always defaults to `/cache/qix`; set `QIX_CACHE_DIR` and `HF_HOME` to run it anywhere else.

Add `-e QIX_ARGS="<flags>"` to pass extra engine flags; `onstart.sh` splits them with Python's `shlex` rules (quotes
group words, a backslash escapes, nothing is a glob, an unmatched quote exits 2). Pick a GPU qix has code for: A100, L40S, H100 or H200
(see the [installation page](../../../docs/user/installation.md)). Give the instance enough disk for the weights;
200 GB holds a 70B model in BF16.

## Start an instance with the CLI

```bash
# find an offer: one L40S, 200 GB of disk, a direct port
vastai search offers 'gpu_name=L40S num_gpus=1 disk_space>=200 direct_port_count>=1' -o 'dph'

# entry-point mode
vastai create instance <offer id> --image ghcr.io/iturintel/qix:latest --disk 200 \
  --env '-p 8000:8000 -e QIX_MODEL=Qwen/Qwen2.5-7B-Instruct -e QIX_HOST=0.0.0.0 -e QIX_PORT=8000 -e QIX_CACHE_DIR=/cache/qix -e HF_HOME=/cache/huggingface' \
  --args

# or SSH mode with the start script
vastai create instance <offer id> --image ghcr.io/iturintel/qix:latest --disk 200 --ssh --direct \
  --env '-p 8000:8000 -e QIX_MODEL=Qwen/Qwen2.5-7B-Instruct -e QIX_HOST=0.0.0.0 -e QIX_PORT=8000 -e QIX_CACHE_DIR=/cache/qix -e HF_HOME=/cache/huggingface' \
  --onstart deploy/recipes/vast/onstart.sh
```

To make a reusable template in the web console: **Templates → New**, image `ghcr.io/iturintel/qix:latest`, the
docker options above, and for SSH mode paste the body of `onstart.sh` into **On-start script**.

## Reach the server

Vast maps container port 8000 to a random public port. `vastai show instance <id>` (or the instance card's
**IP Port Info**) shows it, as `<public ip>:<public port> -> 8000/tcp`.

```bash
curl http://<public ip>:<public port>/health
curl http://<public ip>:<public port>/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

The first start downloads the weights and tunes kernels for the GPU; `GET /health` answers `200` when the model
is loaded.

**The mapped port is open to the internet, over plain HTTP.** qix has no authentication, so anyone who finds the
address can use the GPU you pay for. To keep it private, leave `-p 8000:8000` out, start in SSH mode, and reach the
server through an SSH tunnel: `ssh -p <ssh port> -L 8000:localhost:8000 root@<ssh host>`. Read the
[trusted-network page](../../../docs/user/trusted-network.md).

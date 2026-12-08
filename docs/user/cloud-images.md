# Cloud images

A qix cloud image is a machine image for AWS, Google Cloud or Azure that starts qix when the machine boots. You build
it once in your own account with Packer, from the template in `deploy/cloud-images/` of the repository. Then you
launch GPU machines from it and pass the model in the user-data.

The full guide, with the build and launch commands for each cloud, is
[deploy/cloud-images/README.md](https://github.com/Iturintel/qix/blob/main/deploy/cloud-images/README.md).

**Not verified, and waiting for the container image.** No image has been built from this template, and no machine
has booted one. The build pulls `ghcr.io/iturintel/qix`, which is not published yet, so a build fails today. The
template passes Packer's syntax checks only. The base image names have not been checked against a live account, and
the NVIDIA driver version of the AWS and Azure base images has not been checked against the 575 minimum. The README's "Not verified" section has the details.

## What the image does

- It starts from the cloud's GPU base image, which already holds the NVIDIA driver (575 or later: the container uses
  CUDA 12.9).
- It adds docker and the NVIDIA container toolkit when the base image lacks them.
- It pulls the qix container when the image is built, so a new machine does not wait for that download.
- At every boot it reads the settings, runs `qix-doctor` in the container, starts the container, and prints
  `qix: READY http://<host>:<port> ...` on the serial console once `GET /health` answers. A `qix-doctor` failure is
  reported on the console and does not stop the start: the server container runs with `QIX_SKIP_DOCTOR=1`, so its
  entrypoint does not run the check again.

## Settings

Write them in the user-data as `KEY=value` lines, or let cloud-init write `/etc/qix/qix.env`. Only `QIX_*` and `HF_*`
keys are read. On Azure, cloud-init reads custom data only: plain lines go in the user data, a `#cloud-config`
document in the custom data.

```text
QIX_MODEL=Qwen/Qwen2.5-7B-Instruct
QIX_PORT=8000
```

| Key | Meaning | Default |
|---|---|---|
| `QIX_MODEL` | Hugging Face model id or a local path | none: required |
| `QIX_HOST` | host IP address the port is published on | `127.0.0.1` |
| `QIX_PORT` | host port | `8000` |
| `QIX_ARGS` | extra engine flags | none |
| `HF_TOKEN` | Hugging Face token, for gated models | none |

## Network exposure

qix has no authentication. The image publishes the port on `127.0.0.1` by default; reach it through an SSH tunnel.
If you set `QIX_HOST=0.0.0.0`, allow only your own addresses to that port in the cloud firewall. See
[trusted-network.md](trusted-network.md) for what qix listens on and trusts.

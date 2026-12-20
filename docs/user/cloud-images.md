# Cloud images

A qix cloud image is a machine image for AWS, Google Cloud or Azure that starts qix when the machine boots. You
launch GPU machines from it and pass the model in the user-data. On Google Cloud you can launch the public image. On
AWS and Azure you build the image once in your own account with Packer, from the template in `deploy/cloud-images/`
of the repository.

The full guide, with the build and launch commands for each cloud, is
[deploy/cloud-images/README.md](https://github.com/Iturintel/qix/blob/main/deploy/cloud-images/README.md).

## Google Cloud: the public image

The image family `qix` in project `iturai-qix-images` holds a public image with qix 0.1.3. Any signed-in Google
account may launch it; the machine runs in your own project, with your GPU quota. The image is 150 GB, so give the
boot disk 150 GB or more.

To launch it in the Google Cloud console (Compute Engine > VM instances > Create instance):

- Machine type: a GPU type. The machine type brings the GPU: `g2-` has L4, `a2-` has A100, `a3-` has H100.
- Boot disk: Custom images, project `iturai-qix-images`, image family `qix`, 150 GB or more. To pin one image, pick it
  by name instead of the family; the README names it.
- Availability policy: on host maintenance, terminate. A GPU machine cannot live-migrate.
- Metadata: key `user-data`, value `QIX_MODEL=Qwen/Qwen2.5-7B-Instruct` (one `KEY=value` per line).

The serial console prints a line that starts with `qix: READY` once the model has loaded. qix listens on
`127.0.0.1:8000` only, so reach it through an SSH tunnel.

## What was tested

- **Google Cloud, 2026-12-16.** The Packer build took 11 min 36 s. A `g2-standard-8` machine (one L4) booted the
  image with only `QIX_MODEL=Qwen/Qwen2.5-0.5B-Instruct` in the user-data. `qix-doctor` reported no failures, the
  console printed `qix: READY ... (135 s)`, and a chat request over SSH answered.
- **Not verified.** No AWS or Azure image has been built, and none is published. The AWS and Azure base image names
  have not been checked against a live account, and their NVIDIA driver version has not been checked against the 575
  minimum. On Google Cloud only one model and the L4 were tried. The README's "Not verified" section has the details.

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

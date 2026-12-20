# qix cloud images: AWS, Google Cloud and Azure

A qix cloud image is a machine image that starts qix when the machine boots. You launch a GPU machine from it, give it
the model in the user-data, and read one `READY` line on the serial console when the server answers.

**Google Cloud: built, booted and public. AWS and Azure: not built yet.** On 2026-12-16 the Google Cloud build made
image `qix-20261216142530` (family `qix`, project `iturai-qix-images`, 150 GB) from the container
`ghcr.io/iturintel/qix:0.1.3-cu12`. A `g2-standard-8` machine with one L4 booted it and answered a chat request
([Tested](#tested)). Anyone with a Google account can launch it ([Use the public Google Cloud
image](#use-the-public-google-cloud-image)). No AWS or Azure image has been built, and none is published.

Each image starts from its cloud's GPU base image, which already holds the NVIDIA driver:

| Cloud | Base image | Packer builder |
|---|---|---|
| AWS | Deep Learning Base OSS Nvidia Driver GPU AMI, Ubuntu 22.04 or 24.04 (found by name, owner `amazon`) | `amazon-ebs.qix` |
| Google Cloud | Deep Learning VM image family `common-cu129-ubuntu-2204-nvidia-580`, project `deeplearning-platform-release` | `googlecompute.qix` |
| Azure | Ubuntu HPC marketplace image `microsoft-dsvm:ubuntu-hpc:2204` | `azure-arm.qix` |

The qix container uses CUDA 12.9, which needs NVIDIA driver 575 or later on the host. The Google Cloud family is
the one with driver 580; a family with an older driver (such as `...-nvidia-570`) boots, but qix cannot use the GPU.

The build adds docker and the NVIDIA container toolkit when the base image lacks them, pulls the qix container
(`ghcr.io/iturintel/qix:<version>-cu12`), and installs three systemd units and one script. For Google Cloud you can
launch the public image; for AWS and Azure you build your own in your own account.

## What happens at boot

```mermaid
flowchart TD
    A[boot] --> B[cloud-init runs the user-data]
    B --> C{"/etc/qix/qix.env exists and cloud-init wrote it?"}
    C -- yes --> D[check it: only QIX_* and HF_* lines]
    C -- no --> E["ask the metadata service for the raw user-data<br/>and keep its QIX_* and HF_* lines"]
    D --> N["write the accepted lines, plain KEY=value, to /run/qix/qix.env"]
    E --> N
    N --> F[qix-firstboot doctor: run qix-doctor in the container]
    F --> G["qix.service: docker run --gpus all ... -p QIX_HOST:QIX_PORT:8000"]
    G --> H["qix-ready.service: poll /health, then print 'qix: READY' on the console"]
```

- `qix-firstboot.service` runs `qix-firstboot configure`, then `qix-firstboot doctor`, on every boot.
  - `configure` checks an `/etc/qix/qix.env` that cloud-init (or a person) wrote; one line it would ignore stops the
    start. Otherwise it reads the raw user-data from the metadata service and writes `/etc/qix/qix.env` itself:
    - AWS: IMDSv2, with a session token;
    - Google Cloud: the `user-data` metadata key, with the `Metadata-Flavor: Google` header;
    - Azure: IMDS `userData`, which is base64.
  - Either way, `configure` writes the accepted settings to `/run/qix/qix.env` (mode 600) as plain `KEY=value` lines:
    no quotes around a value, no `export`, no blanks around `=`. That file is the only one `qix.service`, `doctor` and
    the READY check read, because `docker run --env-file` takes each line literally.
  - A `#cloud-config` document, a shell script or a MIME archive in the user-data belongs to cloud-init, so
    `configure` leaves it alone.
  - Without `QIX_MODEL`, qix does not start, and the console says why.
- `doctor` runs `qix-doctor` inside the container and prints its report on the console. A failed check does not stop
  the start; the report names the fix. An image without `qix-doctor` skips this step. `qix.service` passes
  `QIX_SKIP_DOCTOR=1` to the container, so the image's entrypoint does not run `qix-doctor` a second time and stop the
  server on a FAIL.
- `qix.service` runs the container with `--gpus all --ipc=host --restart unless-stopped -e QIX_SKIP_DOCTOR=1`. The container listens on
  `0.0.0.0:8000`. The host publishes it on `QIX_HOST:QIX_PORT` only. `/var/lib/qix` on the host is `/cache` in the
  container: the model download (`HF_HOME=/cache/huggingface`) and qix's start-up cache (`QIX_CACHE_DIR=/cache/qix`)
  survive a reboot.
- `qix-ready.service` waits up to 2 hours for `GET /health` to answer 200, because a large model downloads first. It
  prints `qix: waiting ...` every minute and `qix: READY http://<host>:<port> model <model> (<n> s)` once. On a
  timeout it prints `qix: NOT READY` and the last 30 container log lines.

Every line goes to the journal and to the serial console.

## Settings

The user-data holds the settings, one `KEY=value` per line. Only `QIX_*` and `HF_*` keys are read; any other line is
ignored with a warning that names the key, never its value.

| Key | Meaning | Default |
|---|---|---|
| `QIX_MODEL` | Hugging Face model id or a local path | none: required |
| `QIX_HOST` | host IP address the port is published on (`localhost` is read as `127.0.0.1`; a host name is ignored) | `127.0.0.1` |
| `QIX_PORT` | host port | `8000` |
| `QIX_ARGS` | extra engine flags | none |
| `HF_TOKEN` | Hugging Face token, for gated models | none |
| `QIX_IMAGE` | container image to run | the image pulled at build time (`/etc/qix/image.env`) |

`QIX_CACHE_DIR` and `HF_HOME` are fixed inside the container (`/cache/qix`, `/cache/huggingface`). A value may not
hold a quote, a backslash, `$` or a backtick, because docker and systemd read the same file and would read those
differently.

Two ways to write the user-data:

- Plain lines: [examples/user-data.env](examples/user-data.env).
- cloud-init: [examples/cloud-config.yaml](examples/cloud-config.yaml). It writes `/etc/qix/qix.env` with
  `write_files`. Use this form when the user-data must also do other cloud-init work.

## Network exposure: qix has no authentication

qix answers anyone who can reach its port. The image publishes the port on `127.0.0.1` unless `QIX_HOST` says
otherwise.

- With the default, reach qix through SSH: `ssh -L 8000:127.0.0.1:8000 <user>@<address>`, then
  `curl http://127.0.0.1:8000/health` on your own machine.
- With `QIX_HOST=0.0.0.0`, the port is open on every interface of the machine. Allow only your own addresses to that
  port in the cloud firewall: an AWS security group, a Google Cloud VPC firewall rule, an Azure network security
  group. Never allow `0.0.0.0/0`.
- The user-data is not secret. Any process on the machine can read it from the metadata service, and anyone with
  read access to the machine's settings in the cloud account can too. A token in the user-data is visible to them.

`configure` prints a `WARNING` line on the console whenever `QIX_HOST` is not a loopback address.

## Build an image

You need [Packer](https://developer.hashicorp.com/packer) 1.10 or later, and the container tag to bake in.

```bash
packer init deploy/cloud-images
packer validate -only='amazon-ebs.qix' deploy/cloud-images
```

`validate` of the Google Cloud or Azure source needs the same `-var` values as its build command below
(`gcp_project_id`; `azure_subscription_id` and `azure_resource_group`). Without them it stops with
`a project_id must be specified` or `A capture_name_prefix, managed_image_resource_group_name or
shared_image_gallery_destination must be specified`.

### Credentials

None go in a file. Each builder signs in the way its cloud's own tools do:

- AWS: the usual AWS credential chain (`AWS_PROFILE`, environment variables, or an instance role).
- Google Cloud: Application Default Credentials (`GOOGLE_APPLICATION_CREDENTIALS` pointing at a service-account key, or
  the attached service account of the machine that runs Packer).
- Azure: the login of the Azure CLI (`az login`). On an Azure machine with a managed identity, pass
  `-var azure_use_cli_auth=false`.

### Build commands

```bash
# AWS (Ubuntu 22.04 base; -var aws_ubuntu_release=24.04 for the 24.04 base)
packer build -only='amazon-ebs.qix' \
  -var qix_image=ghcr.io/iturintel/qix:<version>-cu12 -var aws_region=us-east-1 deploy/cloud-images

# Google Cloud
packer build -only='googlecompute.qix' \
  -var qix_image=ghcr.io/iturintel/qix:<version>-cu12 -var gcp_project_id=<project> deploy/cloud-images

# Azure (the resource group must exist)
packer build -only='azure-arm.qix' \
  -var qix_image=ghcr.io/iturintel/qix:<version>-cu12 \
  -var azure_subscription_id=<subscription> -var azure_resource_group=<group> deploy/cloud-images
```

The build machine needs no GPU. Google Cloud and Azure default to a CPU machine type (`n1-standard-4`,
`Standard_D4s_v5`). AWS defaults to `g4dn.xlarge`, a GPU instance, though the build uses no GPU; pass
`-var aws_instance_type=<type>` for a cheaper one: any type the base AMI boots on works. Each build takes the time to
boot the base image, install the packages and pull the container: the Google Cloud build took 11 min 36 s (Packer
1.16.3). Every variable, with its default, is in [qix.pkr.hcl](qix.pkr.hcl).

`qix_image` defaults to `ghcr.io/iturintel/qix:0.1.3-cu12`, a version tag. It does not default to `:latest`, because
a tag like that can be moved to another build, and then two builds of the same template would differ. Pass
`-var qix_image=...` to bake in another version.

## Use the public Google Cloud image

The image family `qix` in project `iturai-qix-images` is public: any signed-in Google account may
launch its image. The machine runs in your own project, so you need GPU quota there. The image holds qix 0.1.3
(`ghcr.io/iturintel/qix:0.1.3-cu12`) and is 150 GB, so the boot disk must be 150 GB or more.

In the Google Cloud console, open Compute Engine > VM instances > Create instance and set:

- Machine type: a GPU type with enough GPU memory for the model. The machine type brings the GPU: `g2-standard-8` has
  one L4, an `a2-` type has A100s, an `a3-` type has H100s. Only the L4 has been tested.
- Boot disk: Custom images, project `iturai-qix-images`, image family `qix` (the newest image in the family), size
  150 GB or more. To pin one image, pick it by name (the top of this page names it) instead of the family.
- Availability policy: on host maintenance, terminate. A GPU machine cannot live-migrate.
- Metadata: key `user-data`, value one `KEY=value` per line (see [Settings](#settings)), for example
  `QIX_MODEL=Qwen/Qwen2.5-7B-Instruct`.

Then:

- The serial console (VM instance details > Logs > Serial port 1) prints a line that starts with `qix: READY` once
  the model has loaded.
- Reach qix through an SSH tunnel from your machine to port 8000 of the instance, for example
  `ssh -L 8000:127.0.0.1:8000 <user>@<external IP>`, then `curl http://127.0.0.1:8000/v1/models`. qix listens on
  `127.0.0.1:8000` only.

## Launch a machine

This section launches an image you built yourself. Pick a GPU machine type with enough GPU memory for the model. Give
the boot disk room for the model: the examples use 200 GB.

### AWS

```bash
aws ec2 run-instances --region us-east-1 \
  --image-id <ami-id from the build> --instance-type g6.xlarge \
  --key-name <key pair> --security-group-ids <security group> \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3}' \
  --metadata-options HttpTokens=required \
  --user-data file://deploy/cloud-images/examples/user-data.env

# The READY line, once the model has loaded
aws ec2 get-console-output --region us-east-1 --instance-id <instance id> --latest --output text | grep 'qix:'
```

### Google Cloud

In the console:

1. Compute Engine, VM instances, Create instance.
2. Machine configuration: a GPU machine, for example `g2-standard-8` (one L4).
3. OS and storage: Change, Custom images, pick the `qix` image family, 200 GB.
4. Advanced, Metadata: add the key `user-data` with the lines of
   [examples/user-data.env](examples/user-data.env) as its value.
5. After start: the instance page, Logs, "Serial port 1 (console)". Look for `qix: READY`.

Or with the Compute Engine REST API (`instances.insert`), using an OAuth 2.0 access token for an account that may
create instances:

```bash
curl -fsS -X POST -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  "https://compute.googleapis.com/compute/v1/projects/<project>/zones/us-central1-a/instances" \
  -d '{
    "name": "qix-1",
    "machineType": "zones/us-central1-a/machineTypes/g2-standard-8",
    "scheduling": {"onHostMaintenance": "TERMINATE"},
    "disks": [{"boot": true, "autoDelete": true,
               "initializeParams": {"sourceImage": "projects/<project>/global/images/family/qix", "diskSizeGb": "200"}}],
    "networkInterfaces": [{"network": "global/networks/default", "accessConfigs": [{"type": "ONE_TO_ONE_NAT"}]}],
    "metadata": {"items": [{"key": "user-data", "value": "QIX_MODEL=Qwen/Qwen2.5-7B-Instruct\nQIX_PORT=8000\n"}]}
  }'

# The READY line
curl -fsS -H "Authorization: Bearer $TOKEN" \
  "https://compute.googleapis.com/compute/v1/projects/<project>/zones/us-central1-a/instances/qix-1/serialPort?port=1" |
  grep -o 'qix: [^\\]*'
```

### Azure

```bash
az vm create --resource-group <group> --name qix-1 \
  --image /subscriptions/<subscription>/resourceGroups/<group>/providers/Microsoft.Compute/images/<image name> \
  --size Standard_NC4as_T4_v3 --admin-username azureuser --generate-ssh-keys --os-disk-size-gb 200 \
  --user-data deploy/cloud-images/examples/user-data.env

# Boot diagnostics hold the serial console. Turn them on, then read the READY line once the model has loaded.
az vm boot-diagnostics enable --resource-group <group> --name qix-1
az vm boot-diagnostics get-boot-log --resource-group <group> --name qix-1 | grep 'qix:'
```

`az vm create` opens SSH in the new network security group and nothing else.

On Azure, cloud-init reads custom data, not user data. Plain `KEY=value` lines go in `--user-data`, as above, and
`qix-firstboot` reads them from IMDS. The [cloud-init example](examples/cloud-config.yaml) must go in `--custom-data`:
a `#cloud-config` passed with `--user-data` is never applied, and qix does not start.

## On the machine

| Command | What it shows or does |
|---|---|
| `journalctl -u qix-firstboot -u qix -u qix-ready` | what happened at boot |
| `docker logs -f qix` | the server log |
| `sudo systemctl restart qix-firstboot qix qix-ready` | read the settings again and restart qix |
| `sudo qix-firstboot doctor` | check the machine again |

After a change to the user-data (stop the machine, edit, start), the next boot reads it again.

## Files

| Path | What it is |
|---|---|
| [qix.pkr.hcl](qix.pkr.hcl) | the Packer template: three sources, one build |
| [files/install.sh](files/install.sh) | build-time provisioner: docker, the NVIDIA container toolkit, the pull, the units |
| [files/qix-firstboot](files/qix-firstboot) | boot-time script (POSIX sh): `configure`, `doctor`, `wait-ready`, `parse` |
| [files/qix-firstboot.service](files/qix-firstboot.service) | runs `configure` and `doctor` before qix |
| [files/qix.service](files/qix.service) | runs the container |
| [files/qix-ready.service](files/qix-ready.service) | prints the READY line |
| [files/README.txt](files/README.txt) | the short guide installed on the machine |

## Tested

On 2026-12-16, on Google Cloud only:

- Build: `packer build -only='googlecompute.qix' -var qix_image=ghcr.io/iturintel/qix:0.1.3-cu12
  -var gcp_project_id=<project>`, with every other variable at its default, finished in 11 min 36 s (Packer 1.16.3).
  It made the 150 GB image in family `qix` named at the top of this page. The default base family
  `common-cu129-ubuntu-2204-nvidia-580` exists and built.
- Boot: a `g2-standard-8` machine (one L4) started from that image, with one line in the `user-data` metadata key:
  `QIX_MODEL=Qwen/Qwen2.5-0.5B-Instruct`.
  - `qix-firstboot doctor` printed `No failures, 0 warning(s)`.
  - The serial console printed `qix: READY http://127.0.0.1:8000 model Qwen/Qwen2.5-0.5B-Instruct (135 s)`.
  - The container was healthy and bound `127.0.0.1:8000` only.
  - A chat request over SSH answered.

## Not verified

No AWS or Azure image has been built from this template, and no machine has booted one. Only one model
(`Qwen/Qwen2.5-0.5B-Instruct`) and one GPU (L4) were tried on Google Cloud: no multi-GPU machine, no A100, no H100.
The template passes `packer init`, `packer fmt -check` and `packer validate` (Packer 1.11.2), the three units pass
`systemd-analyze verify` on Ubuntu 22.04 and 24.04, the scripts pass `shellcheck`, and the user-data handling of
`qix-firstboot` is tested against a fake metadata service for each cloud (`tests/test_cloud_image_delivery.py`). The
AWS and Azure base image names were taken from each cloud's documentation and have not been checked against a live
account; if a cloud retires one, change the variable for it. The NVIDIA driver version of the AWS and Azure base
images has not been checked against the 575 minimum.

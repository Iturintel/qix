# Kubernetes: run qix with Helm or one manifest

This page runs the qix server on a Kubernetes cluster that has NVIDIA GPU nodes. There are two ways:

- the Helm chart in `deploy/helm/qix/`;
- the plain manifest `deploy/k8s/qix.yaml`, for `kubectl apply` without Helm.

Both run the same thing: one Deployment with one pod, the container image `ghcr.io/iturintel/qix`, a
PersistentVolumeClaim for the cache and a ClusterIP Service on port 8000. The manifest is what the chart
renders with its default values and `model=Qwen/Qwen2.5-7B-Instruct`, without the labels and annotations only
Helm adds and without the `helm test` pod.

The pod pulls the public image `ghcr.io/iturintel/qix:0.1.3-cu12` (the tag is the chart's `appVersion` plus
`-cu12`, and the `image:` line of the manifest). No login is needed. The image is about 10 GB compressed, so the
first start spends minutes on the pull. For another release, set `image.tag`. The chart is not published to a
chart repository; it is used from a copy of the repository (below).

Terms used on this page:

- **Rank**: one `python -m tnd.serve` process. It loads the model (or its share of the model) on its GPU(s).
- **Cache volume**: the volume mounted at `/cache`. It holds the downloaded weights (`HF_HOME=/cache/huggingface`)
  and the qix start-up, plan and kernel caches (`QIX_CACHE_DIR=/cache/qix`).

## What the cluster needs

| Need | Why | How to check |
|---|---|---|
| A node with an NVIDIA GPU and its driver | the server runs on the GPU | `kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\.com/gpu` shows a number |
| An x86_64 (`linux/amd64`) node | the image is built for `linux/amd64` only, so an Arm node cannot pull it (not verified on an Arm node) | `kubectl get nodes -L kubernetes.io/arch` |
| The NVIDIA device plugin (or the NVIDIA GPU Operator) | it offers the resource `nvidia.com/gpu` that the pod asks for | the same command; an empty `GPU` column means no plugin |
| Without the GPU Operator or Node Feature Discovery: the label `nvidia.com/gpu.present=true` on the GPU nodes | the device plugin's Helm chart (v0.20.2, the version tested) schedules its pod only on nodes with that label or the discovery labels; without it the plugin runs nowhere and the `GPU` column stays empty | `kubectl get daemonset -A` shows the plugin with 0 pods. Label the nodes: `kubectl label node <node> nvidia.com/gpu.present=true` |
| A default StorageClass, or one you name | the cache volume is a PersistentVolumeClaim | `kubectl get storageclass` |
| Room on that volume for the model's weights plus about 10 Gi | the weights are downloaded into it | the model card lists the size |

Some clusters run the NVIDIA runtime through a RuntimeClass (often named `nvidia`). The device plugin needs
`runtimeClassName: nvidia` in that case. The chart finds it itself: its default `runtimeClassName: auto` reads the
cluster at install and uses the RuntimeClass `nvidia` when it exists and `gpus` is above 0 (k3s creates that
RuntimeClass even on a node without the NVIDIA runtime, so a `gpus=0` pod takes none). When no node offers the GPUs
the chart asks for, the notes Helm prints after the install say so and give the device plugin commands above. Both
read cluster-wide objects: a user whose rights end at a namespace gets
`error calling lookup: runtimeclasses.node.k8s.io "nvidia" is forbidden` (or `nodes is forbidden`) from
`helm install` and `helm upgrade`, and `--set clusterChecks=false` skips both checks. `helm template` cannot read a cluster, so it renders no RuntimeClass
for `auto`. The plain manifest has no such check: uncomment its `runtimeClassName` line. k3s is one: it detects the NVIDIA
runtime on the node and creates the RuntimeClass `nvidia` itself. Managed GPU node pools on the big clouds usually
need nothing extra.

## Start it with Helm

The chart and the manifest are files in the repository, so clone it first:

```bash
git clone https://github.com/Iturintel/qix.git && cd qix
helm install qix deploy/helm/qix --set model=Qwen/Qwen2.5-7B-Instruct
```

`model` is the one value you must set. Helm stops with a message when it is missing. After the install Helm
prints how to follow the start and how to reach the server.

The first start downloads the model and builds its kernels. It can take many minutes. Follow it:

```bash
kubectl logs -f deployment/qix
kubectl get pods -l app.kubernetes.io/instance=qix -w
```

The pod turns `Ready` when `GET /health` answers `200`. Then reach it from your machine:

```bash
kubectl port-forward service/qix 8000:8000
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

`helm test qix` sends one request to `/health` through the Service from a small `busybox` pod.

## Start it without Helm

From the same clone:

```bash
kubectl apply -f deploy/k8s/qix.yaml
```

To serve another model, change `QIX_MODEL` in the ConfigMap `qix-env` at the top of the file. The other
settings are commented in the file: the token for a gated model, a RuntimeClass, the size of the volume.

## Settings

The chart passes the settings every qix channel shares as environment variables, from a ConfigMap. The image's
entrypoint turns them into `qix-serve` flags. A flag on the command line wins over a variable; the full order
and the cache folders under `QIX_CACHE_DIR` are in [configuration.md](configuration.md).

| Variable | Chart value | Default in the pod |
|---|---|---|
| `QIX_MODEL` | `model` | none: required |
| `QIX_HOST` | fixed | `0.0.0.0`, so the Service reaches the server inside the pod |
| `QIX_PORT` | `port` | `8000` |
| `QIX_CACHE_DIR` | fixed | `/cache/qix` |
| `QIX_ARGS` | `env.QIX_ARGS` | unset |
| `HF_HOME` | fixed | `/cache/huggingface` |
| `HF_TOKEN` | `hfToken.existingSecret`, `hfToken.key` | unset |
| `QIX_SKIP_DOCTOR` | `skipDoctor: true` sets it to `1` | unset: `qix-doctor` checks the machine before the server starts |

Extra `qix-serve` flags go in `args`, one word per item. They become the container's arguments, each
written as a string, so a number such as `64` is fine:

```bash
helm install qix deploy/helm/qix --set model=Qwen/Qwen2.5-7B-Instruct \
  --set 'args={--max-num-seqs,64}'
```

Do not pass `--port` or `--host` in `args` or `env.QIX_ARGS`, and do not set `env.QIX_PORT` or `env.QIX_HOST`.
The probes and the Service use `port`, so the server would listen where they do not look and the pod would never
turn `Ready`. Change `port` instead.

### A gated model

The chart never holds the token. Create a Secret and name it:

```bash
kubectl create secret generic hf-token --from-literal=HF_TOKEN=<your token>
helm install qix deploy/helm/qix --set model=meta-llama/Llama-3.1-8B-Instruct \
  --set hfToken.existingSecret=hf-token
```

### More than one GPU

```bash
helm install qix deploy/helm/qix --set model=meta-llama/Llama-3.1-70B-Instruct \
  --set gpus=8 --set shm.sizeLimit=64Gi --set cache.persistence.size=300Gi
```

`gpus` sets `resources.limits["nvidia.com/gpu"]`. `qix-serve` uses every GPU the pod is given and chooses
the layout itself ([configuration.md](configuration.md)). All of the pod's GPUs are on one node: the open
engine does not run one model across nodes ([not-included.md](not-included.md)).

Several ranks share memory through `/dev/shm`. The chart mounts an in-memory `emptyDir` there, `16Gi` by
default (`shm.sizeLimit`). It counts against the pod's memory, so leave room for it in `resources.limits.memory`
when you set one.

### Choosing the node

| Value | Use |
|---|---|
| `nodeSelector` | a node label, for example `nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3` (labels from GPU feature discovery) |
| `affinity` | the full affinity rules when a label match is not enough |
| `tolerations` | the default tolerates the common taint `nvidia.com/gpu:NoSchedule`; add your own taints here |
| `runtimeClassName` | the RuntimeClass of the NVIDIA runtime: `auto` (the cluster's `nvidia` when it exists), `""` for none, or a name |
| `clusterChecks` | read the cluster at install, for `runtimeClassName: auto` and the missing-GPU warning |

## How the pod behaves

| What | How | Why |
|---|---|---|
| Update strategy | `Recreate` | the old pod gives its GPUs back before the new one asks for them; a rolling update would wait for GPUs that are still held |
| Startup probe | `GET /health`, every 10 s, 120 tries: 20 minutes | the server opens its port only after the model is loaded and warmed up ([operations.md](operations.md)). Raise `startupProbe.failureThreshold` for a large model on a slow network |
| Readiness probe | `GET /health`, every 10 s | `/health` answers `503` while the server drains or sleeps, and the pod leaves the Service until it answers `200` |
| Liveness probe | a TCP connection to the port, every 20 s, 6 tries | a TCP check and not `/health`, so a rank put to sleep is not restarted |
| Stop | SIGTERM, then 45 s before SIGKILL | a rank drains for at most 10 s, and `qix-serve` waits 30 s for its ranks ([operations.md](operations.md)) |
| User | uid 1000, `fsGroup: 1000` | the image runs as user `qix`; `fsGroup` makes the cache volume writable by it |
| Service links | `enableServiceLinks: false` | Kubernetes would otherwise put `QIX_PORT=tcp://...`, `QIX_SERVICE_HOST` and similar variables for the Service `qix` into the pod, with the same `QIX_` prefix as the server's settings |
| Cache claim | kept after `helm uninstall` | the weights survive a reinstall: a release with the same name takes the claim back, at its old size. Delete the claim `qix-cache` yourself to free the space |

`replicaCount` above 1 starts more whole servers, each with its own GPUs. Every pod mounts the same cache
claim, so the chart refuses it unless the claim is `ReadWriteMany` or `cache.persistence.enabled=false`.
With `cache.persistence.existingClaim` the chart cannot see the claim's access mode and does not check
it: make sure your claim is `ReadWriteMany` before you raise `replicaCount`.

A kept claim keeps its size. A reinstall, or `kubectl apply` of the manifest, that asks for a different
`cache.persistence.size` fails on that claim with `only dynamically provisioned pvc can be resized` when the
StorageClass does not allow expansion (`allowVolumeExpansion`), as with k3s's `local-path`. The rest applies and the
pod uses the claim at its old size. To change the size there, delete the claim `qix-cache` first; the weights are
downloaded again.

## Who can reach the server

The server has no authentication and no TLS. Anything that can open a connection to it can use the model. The
chart and the manifest keep it inside the cluster:

- The Service is `ClusterIP`. Pods in the cluster reach it at `qix.<namespace>.svc:8000`, and you reach it
  through `kubectl port-forward`. Nothing outside the cluster reaches it.
- Inside the pod the server binds `0.0.0.0`, because the Service sends traffic to the pod's address.
- Any pod in the cluster can reach a ClusterIP Service unless a NetworkPolicy says otherwise. Add a
  NetworkPolicy that admits only the pods that should call the model.
- Before you set `service.type` to `NodePort` or `LoadBalancer`, or add an Ingress, put a proxy that checks who
  is calling in front of the server. A `LoadBalancer` on a public cloud usually gets a public address.

[trusted-network.md](trusted-network.md) lists every port the server opens and what it trusts.

## Values

| Value | Default | What it does |
|---|---|---|
| `model` | `""` | Hugging Face id or a path in the container; required |
| `gpus` | `1` | GPUs the pod asks for; `0` asks for none |
| `replicaCount` | `1` | whole servers to run |
| `image.repository` | `ghcr.io/iturintel/qix` | the image |
| `image.tag` | `""` | empty means `<appVersion>-cu12` |
| `image.pullPolicy` | `IfNotPresent` | |
| `imagePullSecrets` | `[]` | for a private registry mirror |
| `args` | `[]` | extra `qix-serve` flags |
| `port` | `8000` | the port in the pod |
| `hfToken.existingSecret`, `hfToken.key` | `""`, `HF_TOKEN` | where `HF_TOKEN` comes from |
| `skipDoctor` | `false` | skip the `qix-doctor` check before the server starts |
| `env` | `{}` | more variables; a name here replaces the chart's value |
| `cache.persistence.enabled` | `true` | `false` uses an `emptyDir`: every restart downloads the model again |
| `cache.persistence.existingClaim` | `""` | a claim you made yourself |
| `cache.persistence.storageClass` | `""` | empty uses the default StorageClass |
| `cache.persistence.accessModes` | `[ReadWriteOnce]` | |
| `cache.persistence.size` | `200Gi` | |
| `cache.persistence.keep` | `true` | keep the claim after `helm uninstall` |
| `shm.sizeLimit` | `16Gi` | size of `/dev/shm` |
| `service.type`, `service.port`, `service.annotations` | `ClusterIP`, `8000`, `{}` | |
| `resources` | `{}` | CPU and memory; the GPU limit comes from `gpus` |
| `startupProbe`, `readinessProbe`, `livenessProbe` | see above | each has `enabled`, `periodSeconds`, `timeoutSeconds`, `failureThreshold` |
| `terminationGracePeriodSeconds` | `45` | |
| `runtimeClassName` | `auto` | |
| `clusterChecks` | `true` | |
| `nodeSelector`, `affinity` | `{}` | |
| `tolerations` | `nvidia.com/gpu` `Exists` `NoSchedule` | |
| `podSecurityContext` | uid and gid 1000, `fsGroup: 1000` | |
| `securityContext` | `allowPrivilegeEscalation: false` | |
| `podAnnotations`, `podLabels` | `{}` | |
| `nameOverride`, `fullnameOverride` | `""` | |

## Common problems

| What you see | Cause | What to do |
|---|---|---|
| Pod `Pending`, event `Insufficient nvidia.com/gpu` | no node offers that many free GPUs, or the device plugin is missing | check the node's allocatable `nvidia.com/gpu`; lower `gpus` |
| Pod `Pending`, event about an untolerated taint | the GPU nodes carry a taint the pod does not tolerate | add it to `tolerations` |
| Pod `Pending`, claim `qix-cache` `Pending` | no default StorageClass, or (with a `WaitForFirstConsumer` StorageClass) the pod itself cannot be scheduled yet | check `kubectl get storageclass` and the pod's events; set `cache.persistence.storageClass` when there is no default |
| `ErrImagePull` on an Arm (`arm64`) node | the image is `linux/amd64` only; the exact pull error on an Arm node was not observed | schedule on x86_64 nodes: `--set nodeSelector.kubernetes\.io/arch=amd64` |
| The `GPU` column stays empty after installing the device plugin's Helm chart | its DaemonSet has no pod: the nodes lack `nvidia.com/gpu.present=true` or the discovery labels | `kubectl label node <node> nvidia.com/gpu.present=true` |
| Container restarts during the first start, event `Startup probe failed` | the model took more than 20 minutes to download and load | raise `startupProbe.failureThreshold` |
| The log stops after a line from `qix-doctor` and the container exits | the machine check failed; its output says what | fix the cause; `skipDoctor: true` skips the check |
| `cannot write /cache/qix` in the log | the volume is not writable by uid 1000 | keep `podSecurityContext.fsGroup: 1000`, or fix the owner of the existing claim |
| `401` or `403` from Hugging Face in the log | a gated model without a token | set `hfToken.existingSecret` |

## Verified

On 2026-12-16 on one GCP `g2-standard-8` with one NVIDIA L4 (24 GB), k3s as a single node, the NVIDIA device plugin
Helm chart v0.20.2 with `runtimeClassName=nvidia`, and the model `Qwen/Qwen2.5-0.5B-Instruct`:

- The device plugin ran only after `kubectl label node --all nvidia.com/gpu.present=true`.
- `helm install qix deploy/helm/qix --set model=Qwen/Qwen2.5-0.5B-Instruct --set runtimeClassName=nvidia
  --set cache.persistence.size=20Gi`: the pod turned `Ready`, a chat request through `kubectl port-forward`
  answered, and `helm test qix` succeeded. A deleted pod was `Ready` again in 62 s, using the same cache claim.
- `deploy/k8s/qix.yaml`, with `QIX_MODEL` and `runtimeClassName` edited as the file says: `Ready` in 60 s with a
  warm cache, and a request from a `curl` pod in the cluster answered.

Not verified: more than one GPU, any other model, the NVIDIA GPU Operator, and managed Kubernetes on a cloud.

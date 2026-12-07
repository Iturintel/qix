# qix Helm chart

Runs the qix server (OpenAI HTTP API) on one Kubernetes node with NVIDIA GPUs: a Deployment with one pod,
a ClusterIP Service on port 8000 and a PersistentVolumeClaim for the cache.

```bash
helm install qix deploy/helm/qix --set model=Qwen/Qwen2.5-7B-Instruct
kubectl port-forward service/qix 8000:8000
```

The server has no authentication. The Service stays inside the cluster; read the page below before you expose it.

The page for users, with every value, is [docs/user/kubernetes.md](../../../docs/user/kubernetes.md). The same
objects without Helm are in [deploy/k8s/qix.yaml](../../k8s/qix.yaml).

| File | What it makes |
|---|---|
| `templates/deployment.yaml` | the pod: GPUs from `gpus`, `/dev/shm` in memory, the cache at `/cache`, startup, readiness and liveness probes, `Recreate` updates |
| `templates/configmap.yaml` | the `QIX_*` settings and `HF_HOME` |
| `templates/pvc.yaml` | the cache claim (unless `cache.persistence.existingClaim` is set) |
| `templates/service.yaml` | the ClusterIP Service |
| `templates/tests/test-connection.yaml` | `helm test`: one request to `/health` |
| `templates/NOTES.txt` | what `helm install` prints: how to follow the start, port-forward, curl, and who can reach the server |

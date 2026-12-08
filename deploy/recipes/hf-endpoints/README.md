# qix on Hugging Face Inference Endpoints

An Inference Endpoint can run any container. With the qix image it serves the model repository you pick with
the OpenAI API, on one GPU, behind Hugging Face's endpoint URL.

**The image is not published yet.** `ghcr.io/iturintel/qix` does not exist today, so the endpoint fails to pull it
until a release publishes the image.

Hugging Face mounts the selected model repository read-only at `/repository` inside the container, so
`QIX_MODEL=/repository` makes qix load exactly that repository.

## Settings

In the endpoint form, pick the model and a GPU qix has code for (A100, L40S, H100 or H200; see the
[installation page](../../../docs/user/installation.md)). Then, under **Advanced configuration → Container
type: Custom**:

| Field | Value |
|---|---|
| Container URL | `ghcr.io/iturintel/qix:latest` |
| Container port | `8000` |
| Health route | `/health` |
| Container arguments | empty: the image's entry point starts `qix-serve` |

Under **Environment variables**:

| Variable | Value | What it does |
|---|---|---|
| `QIX_MODEL` | `/repository` | load the repository Hugging Face mounted |
| `QIX_HOST` | `0.0.0.0` | listen on the container's network, so the endpoint's proxy reaches it |
| `QIX_PORT` | `8000` | keep it equal to the container port |
| `QIX_CACHE_DIR` | `/cache/qix` | qix's plan and kernel cache |
| `HF_HOME` | `/cache/huggingface` | Hugging Face's cache, for files qix fetches beyond `/repository` |
| `QIX_ARGS` | empty | extra engine flags, split like a shell command line |

`/cache` is inside the container, so it starts empty after every scale-from-zero. The first start, and every
cold start, tunes kernels for the GPU before `/health` turns `200`. Raise the endpoint's start-up timeout if the
console reports a failed start while the log still shows qix loading.

## Send a request

The endpoint URL replaces `http://localhost:8000`; the routes are qix's own.

```bash
curl https://<endpoint>.endpoints.huggingface.cloud/v1/chat/completions \
  -H "Authorization: Bearer $HF_TOKEN" -H 'Content-Type: application/json' \
  -d '{"model": "/repository", "messages": [{"role": "user", "content": "Hello"}]}'
```

qix serves one model and does not check the `model` field; `GET /v1/models` shows the name it serves under.

## Who can reach it

A **Protected** endpoint asks every caller for a Hugging Face token with access to the endpoint's organization;
that check is Hugging Face's, in front of the container. A **Public** endpoint lets anyone who has the URL use
the GPU you pay for, because qix itself has no authentication. Read the
[trusted-network page](../../../docs/user/trusted-network.md).

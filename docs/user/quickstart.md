# Quickstart

This page installs qix, starts it on one GPU, sends one chat request and one completion request,
and shows how to read the lines the launcher prints at start.

## 0. Install

There are two ways. Both give you the `qix-serve` command this page uses.

**Install the wheel** with `uv` (recommended) or `pip`. The serving machine needs a C and C++ compiler and
the Python headers (`apt-get install g++ python3-dev` on Debian and Ubuntu; Triton builds a small launcher with them and FlashInfer compiles C++), and a CUDA toolkit with `nvcc`, or
FlashInfer's prebuilt kernels (see [installation.md](installation.md#serving-with-the-driver-only)). Without either, FlashInfer cannot compile its attention kernels
and a model that uses FlashInfer refuses to start:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install iturai-qix
```

The installer takes the newest release from PyPI. [installation.md](installation.md#install-the-wheel) lists what
the machine needs, and how to install a wheel you built. PyPI has wheels for Python 3.10 to 3.13 from release 0.1.3
(0.1.0 and 0.1.2 have 3.10 and 3.12 only).

One line also installs and starts the server, with no environment to manage
([installation.md](installation.md#one-line-with-uvx)):

```bash
uvx --python 3.12 --from iturai-qix qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

Without the prebuilt kernels below, both commands need `g++`, not only `gcc`. FlashInfer compiles its kernels with
`nvcc` at the first start, and on a machine with `gcc` but no `g++` the server stops at warm-up with
`gcc: fatal error: cannot execute ‘cc1plus’: execvp: No such file or directory`, then
`nvcc fatal   : Failed to preprocess host compiler properties.` Install it with `apt-get install g++`.

On a machine with only the NVIDIA driver, add the prebuilt kernels before the first start
([installation.md](installation.md#serving-with-the-driver-only) explains each line;
`python -m tnd.flashinfer_toolchain prebuilt` prints them for your machine):

```bash
uv pip install "flashinfer-python==0.6.17"
uv pip install "flashinfer-jit-cache==0.6.17" --no-index \
    --find-links https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/
```

**Or build from source**, for development: [build-from-source.md](build-from-source.md). A build
does not put `qix-serve` on your `PATH`. Either install it (`cmake --install build`), or run it
from the build tree: every `qix-serve` below is then `PYTHONPATH=$PWD/build ./build/tnd-serve`.

The example model is `Qwen/Qwen2.5-7B-Instruct`. Any model on
[supported-models.md](supported-models.md) works the same way.

### The short way: `qix run`

The wheel also installs `qix`, one command that takes a short model name. `cmake --install` installs
it too. From a build tree, put the build on `PATH` first
(`PATH=$PWD/build:$PATH PYTHONPATH=$PWD/build python3 -m tnd.cli run qwen2.5-7b`), or use
`qix-serve` directly:

```bash
qix models                 # the short names, each with its Hugging Face id and a GPU hint
qix plan qwen2.5-7b        # the plan only: the same as qix-serve --dry-run --model Qwen/Qwen2.5-7B-Instruct
qix run qwen2.5-7b         # start the server: the same as qix-serve --model Qwen/Qwen2.5-7B-Instruct
qix run qwen2.5-7b --port 9000
```

- `qix run` replaces itself with `qix-serve`, so the log, the flags and the exit codes below are
  the same. Every flag after the model goes to `qix-serve` unchanged.
- A Hugging Face id (`org/name`) or a local directory works in place of a short name. An unknown
  short name stops with the closest names; nothing starts.
- `qix serve <flags>` is `qix-serve <flags>`. `qix doctor` checks the machine, when the build has
  the doctor command.
- `qix run` and `qix plan` with no model read `QIX_MODEL`.

The short names are listed on [supported-models.md](supported-models.md#short-names). The steps
below use `qix-serve` directly.

## 1. See the plan without starting anything

```bash
qix-serve --dry-run --model Qwen/Qwen2.5-7B-Instruct
```

`--dry-run` probes the GPUs, reads the checkpoint's `config.json`, picks a serving profile and
prints the commands it would run. It loads no weights and opens no port. Exit code `0` means the
plan resolved; `2` means it was refused (the reason is in the log).

## 2. Start the server

```bash
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

- `--model` takes a Hugging Face repository id or a local directory.
- The server listens on `127.0.0.1:8000` by default. Pass `--host 0.0.0.0` to listen on every
  interface, and `--port` to change the port. Read [trusted-network.md](trusted-network.md) before
  you open the port to a network: qix has no authentication of its own.
- You pass no other flag. `qix-serve` and the rank derive the layout, batch size, KV-cache size
  and kernel choices themselves ([configuration.md](configuration.md)).

The server is ready when the rank logs:

```text
TND server listening on http://127.0.0.1:8000 (model=Qwen/Qwen2.5-7B-Instruct) -- start-up <N> s from process start to ready
```

`GET /health` answers `{"status":"ok","model":"..."}` from then on.

## 3. Send a chat request

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [{"role": "user", "content": "Name three prime numbers."}],
        "max_tokens": 64
      }'
```

The reply has the OpenAI shape: `choices[0].message.content` holds the text, and `usage` holds
`prompt_tokens`, `completion_tokens` and `total_tokens`.

Add `"stream": true` to receive server-sent events instead. The stream ends with
`data: [DONE]`.

## 4. Send a completion request

```bash
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct", "prompt": "The capital of France is", "max_tokens": 16}'
```

`/v1/completions` sends the prompt as text, with no chat template. The reply carries
`choices[0].text`.

Every route and every request field is on [openai-server.md](openai-server.md).

## 5. Read the start-up log

`qix-serve` prints its decisions on stderr, one line each, prefixed `[tnd-serve] auto-config:`.
The lines come from `csrc/serve_auto/tnd_serve_main.cpp:390-398`. Their shape is:

```text
[tnd-serve] auto-config: model <model> -> profile <profile> (config.json: <where it was read>; <n> profile(s) in <dir>)
[tnd-serve] auto-config: node <count>x <GPU name> (sm_<cc>, <memory> GiB, ...)
[tnd-serve] auto-config: layout = <layout> -- <reason>
```

| Line | What it tells you |
|---|---|
| `profile` | Which serving profile matched the checkpoint. `default` means none matched: the model runs as one process. |
| `node` | What the probe found: the GPU count, the first GPU's name, compute capability and memory, and the host memory, driver and CUDA version when known. |
| `layout` | How the GPUs are used, and the rule's reason. `single GPU` is one process; `<n> replicas, one per GPU, behind tnd-node-router` is one copy per GPU; `<g> EP group(s) of <n> ranks` is expert parallelism. |
| `refused --` | The profile has no working layout for this node. `qix-serve` exits with code `2` and starts nothing. |
| `override` | A flag you passed replaced a value the profile would have set. The line names both values. |

Every reason is copied from the profile's rule. A rule with no measurement behind it says
`unmeasured` in its reason.

After `qix-serve` hands over to the rank, the rank logs its own `auto-config:` lines (for example
the batch cap `max_num_seqs` and the prompt-token budget per step), each with its reason.

## 6. Stop the server

Send `SIGTERM` to the `qix-serve` process. On one GPU that process is the rank itself: `qix-serve` replaces itself with the rank (`exec`). What the server does with requests still in flight is on
[operations.md](operations.md).

# qix on Hugging Face model pages

Each model page on the Hugging Face Hub has a **Use this model** menu. Its entries ("local apps": vLLM, SGLang,
llama.cpp and others) come from one file in the `huggingface.js` repository:
`packages/tasks/src/local-apps.ts`. Each entry is a predicate that decides whether the button shows on a model, and a
snippet function that returns the commands the button shows.

This folder holds the qix entry we propose for that file. Nothing here is live: the button appears on the Hub only
after Hugging Face merges a pull request that adds the entry.

| File | What it is |
|---|---|
| [`local-app-qix.ts`](local-app-qix.ts) | the entry: `isQixModel` (the predicate), `snippetQix` (the commands) and `qixLocalApp` (the `LOCAL_APPS` row) |
| [`local-app-qix.test.ts`](local-app-qix.test.ts) | Node tests of the predicate and the snippet |
| [`../../tests/test_package_hf_local_app.py`](../../tests/test_package_hf_local_app.py) | checks that the architecture list equals the "Generation models" table of [supported-models.md](../../docs/user/supported-models.md), then runs the Node tests |

## What the button shows

The entry copies the shape of the `vllm` and `sglang` entries: two snippets, each with a server command and a `curl`
call to the OpenAI-compatible API.

1. **Run with uvx.** Setup installs `uv`. The command runs `qix-serve` from the `iturai-qix` package without a
   separate install step:
   `uvx --python 3.12 --from iturai-qix qix-serve --model "<model id>"`.
2. **Use Docker.** It runs the `ghcr.io/iturintel/qix:0.1.3-cu12` image with the model in `QIX_MODEL` and one named
   volume, `qix`, at `/cache` (the same `-v qix:/cache` as docs/user/container.md; the Hugging Face cache and the qix start-up cache both live there). The image runs
   as uid 1000. A named volume starts owned by that user. A host folder bind-mounted there would not: when the folder
   does not exist, dockerd creates it owned by root, and the image's entrypoint exits 73 because it cannot write it.

Both commands serve on port 8000 and are reachable from the local machine only:

- `qix-serve` binds `127.0.0.1` by default.
- The container binds `0.0.0.0` inside its own network namespace (`QIX_HOST=0.0.0.0`), and `-p 127.0.0.1:8000:8000`
  publishes the port on the host's loopback address only.

qix has no authentication. To serve other machines, read [trusted-network.md](../../docs/user/trusted-network.md)
before you change either bind address.

A model tagged `conversational` gets a `/v1/chat/completions` call; any other gets `/v1/completions`.

## When the button shows

`isQixModel` returns true when all of these hold:

- the model's `pipeline_tag` is `text-generation`, or `image-text-to-text` (Kimi K2.5, whose text tower qix loads);
- the repository is not GGUF-only (qix reads safetensors);
- `config.architectures` names an architecture in `QIX_ARCHITECTURES`, the generation table of
  [supported-models.md](../../docs/user/supported-models.md). Embedding architectures are left out, because the qix
  HTTP server has no embeddings route;
- `quantization_config.quant_method` is absent or `fp8`; or `mxfp4` on `GptOssForCausalLM`; or `compressed-tensors`
  on `KimiK25ForConditionalGeneration`. `qix-serve` refuses every other method before it starts.

`compressed-tensors` is narrowed to one architecture on purpose. qix reads only its pack-quantized int4 layout
(symmetric, group), and refuses its FP8, W8A8 int8 and sparse layouts. The Hub's `quantization_config` gives only
`quant_method`, `bits` and `load_in_*`, and a compressed-tensors checkpoint keeps its bit width inside
`config_groups`, so the predicate cannot tell the layouts apart. Kimi K2.5's published checkpoints are pack-quantized
int4, so the button shows there. Other pack-quantized int4 checkpoints still run with `qix-serve`; they get no button.

The predicate does not look at the GPU. A model it accepts can still be refused on some GPUs (gpt-oss needs an H100
or H200; DeepSeek-V4-Flash refuses Hopper). The docs link on the button leads to that table.

When supported-models.md gains or loses a generation architecture, change `QIX_ARCHITECTURES` in the same pull
request. `tests/test_package_hf_local_app.py` fails until the two agree.

## Run the tests

```bash
node --test deploy/huggingface/local-app-qix.test.ts   # Node 22.18 or newer
python3 -m pytest -q tests/test_package_hf_local_app.py
```

## How to propose it upstream

**The upstream pull request is not opened until the owner signs off.** Nobody forks `huggingface/huggingface.js` or
opens a pull request there before that. Three facts must be true first:

1. `iturai-qix` is on PyPI, so the `uvx` line works for anyone. Done: 0.1.0, 0.1.2 and 0.1.3 are published.
2. `ghcr.io/iturintel/qix:0.1.3-cu12` is public and starts a model given only `QIX_MODEL`. Done: on 2026-12-16 the
   image, started by Docker Compose with only `QIX_MODEL` set, served Qwen/Qwen2.5-0.5B-Instruct on one NVIDIA L4.
3. The `Iturintel/qix` repository is public. Done: it is public since 2026-12-01, and the documentation site
   (`https://iturintel.github.io/qix/`, the button's `docsUrl`) has answered since 2026-12-02.

Then, in a fork of `huggingface/huggingface.js`:

1. Copy `isQixModel`, `QIX_ARCHITECTURES`, `QIX_QUANT_METHODS`, `QIX_ARCH_QUANT_METHODS`, `curlCommand` and
   `snippetQix` into `packages/tasks/src/local-apps.ts`, beside `snippetSglang`. Drop the two `import type` lines; that file already
   imports `ModelData` and defines `LocalAppSnippet`.
2. Upstream, replace the fixed chat message in `curlCommand` with `getModelInputSnippet(model)` and
   `stringifyMessages(...)`, as `snippetVllm` does, so the example prompt matches the model's task.
3. Add the row to `LOCAL_APPS`, after `sglang`:
   ```ts
   qix: {
   	prettyLabel: "qix",
   	docsUrl: "https://iturintel.github.io/qix/",
   	mainTask: "text-generation",
   	displayOnModelPage: isQixModel,
   	snippet: snippetQix,
   },
   ```
4. Port the cases of `local-app-qix.test.ts` to `packages/tasks/src/local-apps.spec.ts` (vitest; upstream's cases
   compare the snippet's `content` with `toEqual`).
5. In `packages/tasks`, run `pnpm lint:check`, `pnpm format:check`, `pnpm check` (tsc) and `pnpm test`.

## What upstream reviewers check

From the comment above `LOCAL_APPS` and from how the existing entries are written:

- [ ] **The predicate is narrow.** The button shows only on models the app runs. A predicate that matches every
      `transformers` model is the most common reason a new entry is sent back.
- [ ] **The commands work as pasted**, with no account, key or sign-up other than `HF_TOKEN` for gated models.
- [ ] **The app is as cross-platform as it can be, and the snippet says where it does not run.** qix needs Linux and
      an NVIDIA GPU; the setup line says so. (`macOSOnly` is for the opposite case.)
- [ ] **Deeplinks** are supported when the app has one. qix is a server with no desktop app, so it gives a snippet,
      like vLLM and SGLang.
- [ ] **`docsUrl` resolves** to public documentation.
- [ ] **`prettyLabel` is the product name** as users see it.
- [ ] **Tests** in `local-apps.spec.ts` cover the conversational and the non-conversational snippet.
- [ ] **Lint, format, `tsc` and vitest pass** in `packages/tasks`.

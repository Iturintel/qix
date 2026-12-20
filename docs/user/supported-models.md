# Supported models and hardware

This page lists the model architectures qix can load, the serving profile that covers each one,
and the GPU families each profile has rules for. It states which rules rest on a measurement and
which are unmeasured. It gives no performance numbers.

Two lists decide what runs:

- **The model registry** (`python/tnd/models/__init__.py:11`, `_MODEL_REGISTRY`) maps a
  checkpoint's `architectures` entry to the qix model class that loads it. An architecture not in
  it is refused at load.
- **The serving profiles** (`csrc/serve_auto/profiles/*.json`) tell `qix-serve` which layout to use
  on which GPUs. An architecture with no profile runs as one process on one GPU (the `default`
  profile). [configuration.md](configuration.md) explains profiles.

## Generation models

| `architectures` entry | qix class | Serving profile |
|---|---|---|
| `LlamaForCausalLM` | `TndLlamaForCausalLM` | `dense-one-gpu` |
| `CodeLlamaForCausalLM` | `TndLlamaForCausalLM` | `dense-one-gpu` (its name contains `LlamaForCausalLM`) |
| `MistralForCausalLM` | `TndLlamaForCausalLM` | `dense-one-gpu` |
| `Qwen2ForCausalLM` | `TndLlamaForCausalLM` | `dense-one-gpu` |
| `Qwen3ForCausalLM` | `TndLlamaForCausalLM` | `dense-one-gpu` |
| `GlmForCausalLM` (GLM-Edge) | `TndLlamaForCausalLM` | none (`default`) |
| `Qwen3MoeForCausalLM` | `TndQwen3MoeForCausalLM` | `moe-hopper` |
| `Qwen3_5MoeForCausalLM`, `Qwen3_5MoeForConditionalGeneration` (Qwen3.5 and Qwen3.6 hybrid MoE; text tower only) | `TndQwen3XMoeForCausalLM` | `qwen3_5-moe-hopper` |
| `GptOssForCausalLM` (gpt-oss-20b, gpt-oss-120b) | `TndGptOssForCausalLM` | `moe-hopper` |
| `DeepseekV2ForCausalLM`, `DeepseekV3ForCausalLM` | `TndDeepseekV2ForCausalLM` | none (`default`) |
| `GlmMoeDsaForCausalLM` | `TndDeepseekV2ForCausalLM` | none (`default`) |
| `KimiK25ForConditionalGeneration` (text tower only) | `TndKimiK25ForCausalLM` | none (`default`) |
| `DeepseekV4ForCausalLM` (DeepSeek-V4-Flash) | `TndDeepseekV4ForCausalLM` | `deepseek-v4-flash` |
| `DeepseekV41ForCausalLM` (DeepSeek-V4.1-Flash) | `TndDeepseekV41ForCausalLM` | `deepseek-v41-flash` |

Notes:

- `DeepseekV41ForCausalLM` is in `REFUSING_ARCHITECTURES` (`python/tnd/models/__init__.py:107`):
  the model class refuses to load unless `TND_V41_SERVE=1` is set. Every rule of the
  `deepseek-v41-flash` profile sets it, so a launch through `qix-serve` gets it without a flag.
- gpt-oss's MXFP4 expert GEMM is built for sm_90 only, so gpt-oss runs on H100 and H200.
- `Qwen3_5MoeForConditionalGeneration` and `KimiK25ForConditionalGeneration` are multimodal wrappers. qix loads only the text tower and drops the vision tower; the server reads only text parts of a message.
- The qix entry proposed for Hugging Face model pages
  (`deploy/huggingface/` in the repository) shows its button on exactly the
  architectures in this table. A change to this table changes its `QIX_ARCHITECTURES` list too;
  `tests/test_package_hf_local_app.py` fails until they agree.

### Weight formats

The loader reads unquantized bf16 and fp16 weights, fp8, compressed-tensors pack-quantized 4-bit
(symmetric, group), and mxfp4 for gpt-oss only. `qix-serve` refuses any other
`quantization_config.quant_method` before it starts a rank
(`csrc/serve_auto/serving_profile.cpp:240-250`).

## Short names

`qix run <short name>` and `qix plan <short name>` accept these names in place of a Hugging Face id.
The list is `python/tnd/model_aliases.json`, which ships inside the package; `qix models` prints it.
Each row is one checkpoint of an architecture listed above. The GPU column is a hint: the serving
profile decides the layout, and refuses a node it has no rule for. Any other supported checkpoint
runs by its full Hugging Face id or a local path.

| Short name | Hugging Face id | `architectures` entry | GPUs |
|---|---|---|---|
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | `Qwen2ForCausalLM` | 1 GPU with 24 GB or more |
| `qwen3-8b` | `Qwen/Qwen3-8B` | `Qwen3ForCausalLM` | 1 GPU with 24 GB or more |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `LlamaForCausalLM` | 1 GPU with 24 GB or more; gated on Hugging Face, set HF_TOKEN |
| `qwen3-30b-a3b` | `Qwen/Qwen3-30B-A3B` | `Qwen3MoeForCausalLM` | 1 GPU with 80 GB or more |
| `gpt-oss-20b` | `openai/gpt-oss-20b` | `GptOssForCausalLM` | 1 H100 or H200 (sm_90 only) |
| `gpt-oss-120b` | `openai/gpt-oss-120b` | `GptOssForCausalLM` | 1 H100 or H200 with 80 GB or more (sm_90 only) |
| `deepseek-v4-flash` | `deepseek-ai/DeepSeek-V4-Flash` | `DeepseekV4ForCausalLM` | 1 or more B200 or B300; refused on H100 and H200 |
| `deepseek-v4.1-flash` | `deepseek-ai/DeepSeek-V4.1-Flash` | `DeepseekV41ForCausalLM` | 2 or more B200 or B300; refused on one GPU and on H100 and H200 |

## Embedding models

These load through the Python API, `tnd.LLM(...).embed(...)`. The HTTP server has no embeddings
route.

| `architectures` entry | qix class |
|---|---|
| `BertModel`, `BertForMaskedLM` | `TndBertModel` |
| `RobertaModel`, `XLMRobertaModel` | `TndBertModel` |
| Any decoder above, used as an embedder | its decoder class, with the LM head skipped |

The pooling method is looked up per model id in `python/tnd/embedding/registry.py`
(`POOLING_REGISTRY`). An id not in that table needs an explicit `pooling=` argument.

## GPU families

`qix-serve` sorts the node into a family: `b300`, `b200`, `h200`, `h100`, `other` or `none`
(`csrc/serve_auto/serve_plan.cpp:14-36`). A profile rule names families; a rule with no family
applies to any GPU, including `other` (for example an A100, an L4 or a GH200).

## Profile rules, and which are measured

"Measured" means the rule's `reason` names a run on that node shape. "Unmeasured" means it does
not, and the rule's reason says so. A single-GPU rule on a model that fits one GPU has no choice to
measure.

### `dense-one-gpu` (`csrc/serve_auto/profiles/dense-one-gpu.json`)

| Node | Layout | Status |
|---|---|---|
| any GPU, 1 GPU | one process | no choice to measure |
| any GPU, 2 or more, weights at most 60 % of one GPU | one copy per GPU | unmeasured for these models |
| any GPU, 2 or more, weights larger or unknown | one process | unmeasured |

### `moe-hopper` (`csrc/serve_auto/profiles/moe-hopper.json`)

| Node | Layout | Status |
|---|---|---|
| H100 or H200, 1 GPU | one process | no choice to measure |
| H100 or H200, 2 or more, weights at most 90 % of one GPU | one copy per GPU | unmeasured for these models |
| H100 or H200, 2 or more, weights larger or unknown | expert-parallel groups of at most 4 | unmeasured; needs the model's expert-parallel path |
| B200 or B300, 2 or more, weights at most 90 % of one GPU | one copy per GPU | unmeasured for these models; Qwen3-MoE only in practice, because gpt-oss refuses to load off sm_90 (`python/tnd/models/gpt_oss.py:532-537`) |
| any other node | one process | unmeasured |

### `qwen3_5-moe-hopper` (`csrc/serve_auto/profiles/qwen3_5-moe-hopper.json`)

| Node | Layout | Status |
|---|---|---|
| H100 or H200, 1 GPU | one process | unmeasured |
| B200 or B300, 1 GPU | one process | unmeasured |
| H100, H200, B200 or B300, 2 or more | one copy per GPU | unmeasured |
| any other GPU, 2 or more | one process | unmeasured |

### `deepseek-v4-flash` (`csrc/serve_auto/profiles/deepseek-v4-flash.json`)

| Node | Layout | Status |
|---|---|---|
| H100 or H200 | refused | no working layout on Hopper |
| B300, 1 GPU | one process | measured |
| B300, 2 or more | one copy per GPU | measured on 4 GPUs; 2 and 8 GPUs unmeasured |
| B200, 1 GPU | one process (the rule adds `--gpu-memory-utilization`) | measured |
| B200, 2 or more | expert-parallel groups of at most 4 | measured on 4 GPUs (EP4 against TP4 and EP8); 2 GPUs unmeasured |
| any other GPU, 1 | one process | unmeasured |
| any other GPU, 2 or more | expert-parallel groups of at most 4 | unmeasured |

### `deepseek-v41-flash` (`csrc/serve_auto/profiles/deepseek-v41-flash.json`)

| Node | Layout | Status |
|---|---|---|
| H100 or H200 | refused | its attention kernels are built for sm_100 and sm_103 only |
| any GPU, 1 | refused | the weights do not fit one GPU |
| B200 or B300, 2 GPUs | one expert-parallel group of 2, lookup tables in host memory | unmeasured |
| B200, 4 or more | expert-parallel groups of 4 | measured on 4 GPUs; 8 GPUs unmeasured |
| B300, 4 or more | expert-parallel groups of 4 | unmeasured |
| any other node | refused | no rule |

## Models without a profile

A model in the registry with no profile starts as one process on one GPU. You can choose a
multi-GPU layout yourself with `--layout` or the `tnd.serve` parallelism flags
([configuration.md](configuration.md)). Such a layout is unmeasured.

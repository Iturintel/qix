// Proposed qix entry for the "Use this model" menu on Hugging Face model pages.
//
// Upstream home: huggingface.js, packages/tasks/src/local-apps.ts. The shape copies the vllm and sglang entries
// there: a predicate that decides whether the button shows, and a snippet function that returns LocalAppSnippet[]
// (title, optional setup, content). README.md in this folder says how the two pieces are pasted into that file.
//
// This file runs as it is under Node 22.18 or newer (type stripping): the two imports below are type-only and are
// erased, so local-app-qix.test.ts can import it without the huggingface.js tree.

import type { ModelData } from "./model-data.js";
import type { LocalAppSnippet } from "./local-apps.js";

/**
 * The `architectures` entries qix serves over HTTP, from docs/user/supported-models.md ("Generation models").
 * Embedding architectures are left out: qix's HTTP server has no embeddings route.
 * tests/test_package_hf_local_app.py fails when this list and that table disagree.
 */
export const QIX_ARCHITECTURES: readonly string[] = [
	"LlamaForCausalLM",
	"CodeLlamaForCausalLM",
	"MistralForCausalLM",
	"Qwen2ForCausalLM",
	"Qwen3ForCausalLM",
	"GlmForCausalLM",
	"Qwen3MoeForCausalLM",
	"Qwen3_5MoeForCausalLM",
	"Qwen3_5MoeForConditionalGeneration",
	"GptOssForCausalLM",
	"DeepseekV2ForCausalLM",
	"DeepseekV3ForCausalLM",
	"GlmMoeDsaForCausalLM",
	"KimiK25ForConditionalGeneration",
	"DeepseekV4ForCausalLM",
	"DeepseekV41ForCausalLM",
];

/**
 * quantization_config.quant_method values qix loads on every architecture above. No value means unquantized bf16
 * or fp16 weights. Two more methods load on one architecture each (QIX_ARCH_QUANT_METHODS); any other method is
 * refused before the server starts.
 */
const QIX_QUANT_METHODS: readonly string[] = ["fp8"];

/**
 * Methods qix loads only on a given architecture.
 * - "mxfp4": gpt-oss only; its packed experts have no other loader.
 * - "compressed-tensors": qix reads only the pack-quantized int4 (symmetric, group) layout, and the Hub's
 *   quantization_config gives no field that tells it apart from compressed-tensors FP8, W8A8 int8 or sparse
 *   checkpoints. So the button shows for it only on Kimi K2.5, whose published checkpoints use that layout.
 */
const QIX_ARCH_QUANT_METHODS: Readonly<Record<string, readonly string[]>> = {
	mxfp4: ["GptOssForCausalLM"],
	"compressed-tensors": ["KimiK25ForConditionalGeneration"],
};

/** The port qix-serve listens on by default. */
const QIX_PORT = 8000;

function qixArchitecture(model: ModelData): string | undefined {
	return model.config?.architectures?.find((arch) => QIX_ARCHITECTURES.includes(arch));
}

/**
 * Whether the qix button shows on a model page: a text-generation (or image-text-to-text, for Qwen3.5/Qwen3.6 MoE and
 * Kimi K2.5 text towers) model whose config.json names an architecture qix loads, in a weight format qix reads (see
 * QIX_ARCH_QUANT_METHODS for the one format the Hub data cannot pin down). GGUF-only
 * repositories are left out: qix reads safetensors.
 */
export function isQixModel(model: ModelData): boolean {
	if (model.pipeline_tag !== "text-generation" && model.pipeline_tag !== "image-text-to-text") {
		return false;
	}
	if (model.tags.includes("gguf") && !model.tags.includes("safetensors")) {
		return false;
	}
	const arch = qixArchitecture(model);
	if (arch === undefined) {
		return false;
	}
	const quant = model.config?.quantization_config?.quant_method;
	if (quant === undefined) {
		return true;
	}
	if (QIX_QUANT_METHODS.includes(quant)) {
		return true;
	}
	return QIX_ARCH_QUANT_METHODS[quant]?.includes(arch) ?? false;
}

function curlCommand(model: ModelData): string {
	if (model.tags.includes("conversational")) {
		return `# Call the server using curl (OpenAI-compatible API):
curl -X POST "http://localhost:${QIX_PORT}/v1/chat/completions" \\
	-H "Content-Type: application/json" \\
	--data '{
		"model": "${model.id}",
		"messages": [
			{
				"role": "user",
				"content": "What is the capital of France?"
			}
		]
	}'`;
	}
	return `# Call the server using curl (OpenAI-compatible API):
curl -X POST "http://localhost:${QIX_PORT}/v1/completions" \\
	-H "Content-Type: application/json" \\
	--data '{
		"model": "${model.id}",
		"prompt": "Once upon a time,",
		"max_tokens": 512,
		"temperature": 0.5
	}'`;
}

/**
 * Two ways to start qix: uvx (no install step beyond uv itself) and the container image. Both serve the
 * OpenAI-compatible API on port 8000, and both bind to the local machine only; qix has no authentication.
 */
export const snippetQix = (model: ModelData): LocalAppSnippet[] => {
	const setup = [
		"# Install uv, which provides uvx (Linux with an NVIDIA GPU):",
		"curl -LsSf https://astral.sh/uv/install.sh | sh",
	].join("\n");
	const serverCommand = `# Start the qix server (listens on 127.0.0.1:${QIX_PORT}):
uvx --python 3.12 --from iturai-qix qix-serve --model "${model.id}"`;
	const dockerCommand = `# Start the qix container (published on 127.0.0.1:${QIX_PORT} only):
docker run --gpus all \\
    --ipc=host \\
    -p 127.0.0.1:${QIX_PORT}:${QIX_PORT} \\
    -v qix:/cache \\
    --env "HF_TOKEN=<secret>" \\
    --env "QIX_MODEL=${model.id}" \\
    --env "QIX_HOST=0.0.0.0" \\
    ghcr.io/iturintel/qix:0.1.4-cu12`;
	const runCommand = curlCommand(model);
	return [
		{
			title: "Run with uvx",
			setup,
			content: [serverCommand, runCommand],
		},
		{
			title: "Use Docker",
			content: [dockerCommand, runCommand],
		},
	];
};

/**
 * The entry for LOCAL_APPS. Upstream it is written inline, keyed `qix`, between `sglang` and `mlx-lm`.
 */
export const qixLocalApp = {
	prettyLabel: "qix",
	docsUrl: "https://iturintel.github.io/qix/",
	mainTask: "text-generation",
	displayOnModelPage: isQixModel,
	snippet: snippetQix,
} as const;

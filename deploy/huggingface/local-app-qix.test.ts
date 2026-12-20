// Run: node --test deploy/huggingface/local-app-qix.test.ts   (Node 22.18 or newer)
import { test } from "node:test";
import assert from "node:assert/strict";

import { isQixModel, qixLocalApp, snippetQix } from "./local-app-qix.ts";

type Model = Parameters<typeof isQixModel>[0];

function model(overrides: Record<string, unknown>): Model {
	return {
		id: "Qwen/Qwen2.5-7B-Instruct",
		inference: "",
		tags: ["transformers", "safetensors", "conversational"],
		pipeline_tag: "text-generation",
		config: { architectures: ["Qwen2ForCausalLM"] },
		...overrides,
	} as Model;
}

test("shows on a supported unquantized text-generation model", () => {
	assert.equal(isQixModel(model({})), true);
});

test("shows on Qwen3.5 and Qwen3.6 hybrid MoE text and conditional checkpoints", () => {
	assert.equal(isQixModel(model({ config: { architectures: ["Qwen3_5MoeForCausalLM"] } })), true);
	assert.equal(
		isQixModel(
			model({
				config: {
					architectures: ["Qwen3_5MoeForCausalLM"],
					quantization_config: { quant_method: "fp8" },
				},
			}),
		),
		true,
	);
	assert.equal(
		isQixModel(
			model({
				pipeline_tag: "image-text-to-text",
				config: {
					architectures: ["Qwen3_5MoeForConditionalGeneration"],
					quantization_config: { quant_method: "fp8" },
				},
			}),
		),
		true,
	);
});

test("hidden for an unsupported architecture, a non-generation task, or a GGUF-only repository", () => {
	assert.equal(isQixModel(model({ config: { architectures: ["Gemma3ForCausalLM"] } })), false);
	assert.equal(isQixModel(model({ config: undefined })), false);
	assert.equal(isQixModel(model({ pipeline_tag: "feature-extraction" })), false);
	assert.equal(isQixModel(model({ tags: ["gguf", "conversational"] })), false);
});

test("weight formats: fp8 loads, compressed-tensors only for Kimi K2.5, mxfp4 only for gpt-oss, awq never", () => {
	const quant = (arch: string, quant_method: string) =>
		model({ config: { architectures: [arch], quantization_config: { quant_method } } });
	assert.equal(isQixModel(quant("Qwen3ForCausalLM", "fp8")), true);
	assert.equal(isQixModel(quant("KimiK25ForConditionalGeneration", "compressed-tensors")), true);
	// A compressed-tensors FP8 or W8A8 Llama: qix reads only the pack-quantized int4 layout and would refuse it.
	assert.equal(isQixModel(quant("LlamaForCausalLM", "compressed-tensors")), false);
	assert.equal(isQixModel(quant("Qwen3ForCausalLM", "compressed-tensors")), false);
	assert.equal(isQixModel(quant("GptOssForCausalLM", "mxfp4")), true);
	assert.equal(isQixModel(quant("Qwen3ForCausalLM", "mxfp4")), false);
	assert.equal(isQixModel(quant("LlamaForCausalLM", "awq")), false);
});

test("snippet gives a uvx and a Docker command that both bind to localhost and name the model", () => {
	const snippets = snippetQix(model({}));
	assert.deepEqual(
		snippets.map((s) => s.title),
		["Run with uvx", "Use Docker"],
	);
	const [uvx, docker] = snippets.map((s) => (Array.isArray(s.content) ? s.content.join("\n") : s.content));
	assert.match(uvx, /uvx --python 3\.12 --from iturai-qix qix-serve --model "Qwen\/Qwen2\.5-7B-Instruct"/);
	assert.match(docker, /-p 127\.0\.0\.1:8000:8000/);
	assert.match(docker, /QIX_MODEL=Qwen\/Qwen2\.5-7B-Instruct/);
	assert.match(docker, /ghcr\.io\/iturintel\/qix:0\.1\.3-cu12/);
	// The image runs as uid 1000. A named volume at /cache starts with that owner; a host bind that dockerd
	// creates is root-owned, and the entrypoint exits 73 when it cannot write there.
	assert.match(docker, /-v qix:\/cache \\/);
	assert.doesNotMatch(docker, /-v [~\/]/);
	assert.match(uvx, /\/v1\/chat\/completions/);
});

test("a base model gets the completions call instead of chat", () => {
	const [uvx] = snippetQix(model({ tags: ["transformers", "safetensors"] }));
	const text = (uvx.content as string[]).join("\n");
	assert.match(text, /\/v1\/completions/);
	assert.doesNotMatch(text, /chat\/completions/);
});

test("entry has the fields LOCAL_APPS requires", () => {
	assert.equal(qixLocalApp.prettyLabel, "qix");
	assert.equal(qixLocalApp.mainTask, "text-generation");
	assert.equal(typeof qixLocalApp.displayOnModelPage, "function");
	assert.equal(typeof qixLocalApp.snippet, "function");
});

#!/usr/bin/env python3
"""Example: Run LLM inference using TND's C++ paged attention engine.

Prerequisites:
    1. Build the C++ core:
       mkdir build && cd build
       cmake -DTND_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release ..
       make -j$(nproc)

    2. Install Python dependencies:
       pip install torch transformers safetensors huggingface_hub

    3. Run:
       PYTHONPATH=build:python python examples/run_llm.py

Architecture:
    User prompt
      → Tokenizer (HuggingFace)
      → PagedAttentionEngine (C++ core: scheduling + block management + batch assembly)
      → ModelRunner (PyTorch forward pass with paged attention using C++ batch metadata)
      → Sampler (logits → tokens)
      → Tokenizer (decode)
    → Generated text
"""

import logging
import sys
import os

# Setup paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s: %(message)s")


def main():
    from tnd import LLM, SamplingParams

    # Initialize: loads model, creates C++ engine, allocates KV cache
    llm = LLM(
        model="meta-llama/Llama-3.2-1B-Instruct",  # Or any Llama-family model
        dtype="float16",
        num_gpu_blocks=2048,      # KV cache blocks (managed by C++ BlockManager)
        block_size=16,            # Tokens per block
        max_num_seqs=32,          # Max concurrent sequences (C++ SchedulerCore)
        max_num_batched_tokens=4096,
    )

    # Generate with greedy decoding
    prompts = [
        "What is paged attention in LLM inference?",
        "Explain the difference between prefill and decode phases.",
    ]

    params = SamplingParams(
        temperature=0,           # Greedy
        max_new_tokens=256,
    )

    outputs = llm.generate(prompts, params)

    for prompt, output in zip(prompts, outputs):
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"Output: {output}")

    # Generate with sampling
    params_sample = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_new_tokens=128,
    )

    outputs = llm.generate("Write a haiku about memory management.", params_sample)
    print(f"\n{'='*60}")
    print(f"Haiku: {outputs[0]}")


if __name__ == "__main__":
    main()

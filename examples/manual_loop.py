#!/usr/bin/env python3
"""Example: Manual inference loop showing the C++ engine ↔ Python model integration.

This example shows the explicit step-by-step data flow:
  C++ Engine.step() → batch metadata → PyTorch forward pass → model output → C++ Engine.step()

Useful for understanding how the C++ core and Python model layer interact.

Prerequisites: Same as run_llm.py
"""

import sys
import os
import logging
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'build'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

logging.basicConfig(level=logging.INFO)


def main():
    import torch
    from tnd import PagedAttentionEngine, EngineConfig, SamplingParams
    from tnd.config import CacheConfig, SchedulerConfig
    from tnd.model_runner import ModelRunner

    model_name = "meta-llama/Llama-3.2-1B-Instruct"
    device = "cuda"
    num_gpu_blocks = 2048
    block_size = 16

    # ── 1. Create the C++ engine (scheduling + batch assembly) ──
    engine = PagedAttentionEngine(EngineConfig(
        cache=CacheConfig(num_gpu_blocks=num_gpu_blocks, block_size=block_size),
        scheduler=SchedulerConfig(max_num_seqs=32, max_num_batched_tokens=4096),
    ))
    print(f"C++ engine created: {engine.num_free_blocks} free blocks")

    # ── 2. Create the model runner (PyTorch forward pass) ──
    runner = ModelRunner(
        model_name_or_path=model_name,
        dtype="float16",
        device=device,
        num_gpu_blocks=num_gpu_blocks,
        block_size=block_size,
    )
    print(f"Model loaded, KV cache: {runner.kv_cache.memory_bytes() / 1e9:.2f} GB")

    # ── 3. Tokenize and submit requests to C++ engine ──
    from tnd.tokenizer import Tokenizer
    tokenizer = Tokenizer(model_name)

    prompts = ["The capital of France is", "Machine learning is"]
    max_new_tokens = 64

    for i, prompt in enumerate(prompts):
        tokens = tokenizer.encode(prompt)
        engine.add_request(i, tokens, max_new_tokens)
        print(f"Request {i}: {len(tokens)} tokens → C++ scheduler")

    # ── 4. Inference loop ──
    sampling_params = SamplingParams(temperature=0, max_new_tokens=max_new_tokens)
    model_output = None
    generated_tokens: dict[int, list[int]] = {i: [] for i in range(len(prompts))}
    step = 0

    while engine.num_running > 0 or engine.num_waiting > 0:
        # C++ engine: schedule + assemble batch
        batch = engine.step(model_output)
        if batch["num_reqs"] == 0:
            break

        step += 1
        print(
            f"Step {step}: {batch['num_reqs']} reqs, "
            f"{batch['num_tokens']} tokens "
            f"(decode={batch['num_decodes']}, prefill={batch['num_prefills']})"
        )

        # PyTorch: forward pass using C++ batch metadata
        model_output = runner.forward(batch, sampling_params)

        # Record tokens
        for i, req_id in enumerate(model_output["req_ids"]):
            req_id = int(req_id)
            if req_id in generated_tokens:
                generated_tokens[req_id].append(int(model_output["tokens"][i]))

        # Check finished
        finished = engine.drain_finished()
        for fid in finished:
            print(f"  Request {fid} finished")

    # ── 5. Decode and print results ──
    for i, prompt in enumerate(prompts):
        text = tokenizer.decode(generated_tokens[i])
        print(f"\nPrompt: {prompt}")
        print(f"Output: {text}")


if __name__ == "__main__":
    main()

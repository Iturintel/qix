"""GPU smoke for the growable KV pool.

Builds an LLM with an AUTO pool (measured at startup, so growable), runs greedy
prompts, grows the pool by 64 blocks by hand, and runs the prompts again. It
checks that the new ids are handed out (a later batch carries a block id past
the old count: new ids are taken first) and that the greedy text is equal.

    python tests/smoke_kv_growth.py Qwen/Qwen2.5-1.5B-Instruct
"""
from __future__ import annotations

import sys

from tnd import LLM, SamplingParams

PROMPTS = [
    "Explain how a hash map handles collisions.",
    "Write a haiku about GPUs.",
    "What is the capital of Australia, and why not Sydney?",
    "List three uses of a Fourier transform.",
    "Describe the water cycle in two sentences.",
    "Translate 'good morning' into French, German and Hebrew.",
    "Why is the sky blue?",
    "Give a one-line definition of entropy.",
]


def main(model: str) -> None:
    llm = LLM(model)
    r = llm.runner
    g = r._kv_grower
    assert g is not None, "the pool is fixed: see the 'KV pool: fixed' log line for why"
    params = SamplingParams(temperature=0, max_new_tokens=64)
    before = llm.generate(PROMPTS, params)

    seen = []
    validate = r._validate_batch_indices

    def spy(batch):
        seen.append(int(batch["block_table"].max()))
        return validate(batch)
    r._validate_batch_indices = spy

    n0, mapped = g.space.blocks, g.space.mapped_bytes()
    assert g.space.capacity >= n0 + 64, (g.space.capacity, n0)
    ptrs = [a.view.data_ptr() for a in g.space.arrays]
    cost = g._grow(n0 + 64, mapped)
    assert r.num_gpu_blocks == n0 + 64, r.num_gpu_blocks
    assert llm.engine._core.num_total_blocks() == n0 + 64
    assert [a.view.data_ptr() for a in g.space.arrays] == ptrs, "an array moved"

    after = llm.generate(PROMPTS, params)
    assert max(seen) >= n0, f"no batch used a new block (max id {max(seen)}, old count {n0})"
    same = sum(a == b for a, b in zip(before, after))
    print(f"grew {n0} -> {n0 + 64} blocks (+{cost / 2**20:.1f} MiB mapped, "
          f"{len(g.space.arrays)} arrays); largest block id after: {max(seen)}; "
          f"greedy equal {same}/{len(PROMPTS)}")
    assert same == len(PROMPTS)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct")

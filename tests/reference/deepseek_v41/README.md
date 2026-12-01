# DeepSeek-V4.1 reference model, vendored as a test oracle

Source: <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>, commit
`2cba9e42aa026125f3ed06c6d98c1db82f7ca027`, folder `inference/`. Licence: MIT (`LICENSE`, copied
unchanged).

| File | What it is |
|---|---|
| `model.py` | the reference model, **unchanged** (61,549 bytes) |
| `engram.py` | the reference Engram hashing, **unchanged** (8,138 bytes) |
| `kernel.py` | **not** the reference's: a torch stand-in for its tilelang kernels, built from qix's torch ops |
| `image_processor.py`, `vision.py` | stubs; the oracle runs text only |

`tests/deepseek_v41_reference.py` loads it. Tests build a small configuration with bf16 weights and run it
on a CPU, then compare qix's V4.1 code against it. This is part of
the V4.1-Flash model port.

To check that `model.py` and `engram.py` are still the upstream files:
`curl -sL https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/2cba9e42aa026125f3ed06c6d98c1db82f7ca027/inference/model.py | cmp - model.py`

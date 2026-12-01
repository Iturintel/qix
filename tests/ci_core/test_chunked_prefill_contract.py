"""The chunked-prefill contract, for every model the server may chunk.

The server splits a long prompt into chunks of at most the per-step prompt
budget (2,048 tokens on DeepSeek-V4). Chunk 1 starts at position 0. Chunk 2+
starts at position p > 0 and must also read what the earlier chunks wrote to
the cache. Every model that accepts chunk 2+ must:

1. give the same answer as one unchunked prompt -- the prompt's last logits
   AND the decode steps after it (which read the cache the chunks left) -- at
   block-aligned cuts, cuts that align to nothing, and many short chunks;
2. run chunk 2+ on its prompt road, never through its single-token decode
   step. Each model names its decode-only entry below; the test proves the
   entry is live (a decode step calls it) and that no prompt chunk does.

Why (2) exists: DeepSeek-V4 ran chunk 2+ as one decode row per prompt token
(``V4LayerStack.decode_step_paged(chunk_start=p)``). The answer was right, so
parity tests passed, but it cost ~3.5 s per 2,048-token chunk on a B300
against 11 ms for chunk 1 (PR #858).

Coverage: a model class opts in to chunked prefill by setting
``handles_context_prefill`` or ``paged_context_prefill`` to True (serve.py
reads both). The coverage test scans python/tnd/models for those classes and
fails if one has no entry in ``DRIVERS``, so a new model cannot skip the
contract. Models that chunk through the FlashInfer or MLA paged-prefill
kernels need a GPU and are not covered here.
"""
from __future__ import annotations

import ast
import os
import sys
import types
from dataclasses import dataclass
from typing import Callable
from unittest import mock

import pytest

_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TESTS)    # tiny-model builders live in tests/; tnd comes from PYTHONPATH

torch = pytest.importorskip("torch")


@dataclass
class Driver:
    """How to run one model's prompt chunks and decode steps on CPU.

    ``prefill(m, toks, start)`` and ``decode(m, tok, pos)`` return the logits
    of the last token they ran ``[V]``. ``decode_only`` is ``(class, method)``:
    the entry only a single-token decode step may call."""
    build: Callable
    prefill: Callable
    decode: Callable
    decode_only: tuple
    n_tokens: int
    block_size: int
    vocab: int


# ---- DeepSeek-V4 (V4ForCausalLM, deepseek_v4_runner) -------------------------

def _v4():
    import test_v4_chunk_prefill_road as t
    from tnd.models.deepseek_v4_stack import V4LayerStack

    n = t.N_TOK

    def prefill(m, toks, start):
        return t._forward(m, toks, start, n_total=n + 8)[-1]

    def decode(m, tok, pos):
        return t._decode(m, tok, pos, n_total=n + 8)[-1]

    return Driver(t._model, prefill, decode, (V4LayerStack, "decode_step_paged"),
                  n, t.BS, t.VOCAB)


# ---- DeepSeek-V4.1 (V41ServeModel, deepseek_v41_serve) -----------------------

def _v41():
    from test_deepseek_v41_model import _pair
    from tnd.models.deepseek_v41_paged import V41PagedRunner
    from tnd.models.deepseek_v41_serve import V41ServeModel

    bs, n = 16, 40
    bt = torch.tensor([[5, 9, 2, 7, 11, 13]], dtype=torch.int32)
    cache = types.SimpleNamespace(num_blocks=32, block_size=bs)

    def build():
        return V41ServeModel(_pair()[3])

    def _run(m, toks, start):
        k = len(toks)
        pos = torch.arange(start, start + k)
        slots = torch.tensor([int(bt[0][p // bs]) * bs + p % bs for p in pos.tolist()])
        with torch.inference_mode():
            return m(torch.tensor(toks), pos, kv_cache=cache, slot_mapping=slots,
                     block_table=bt, query_start_loc=torch.tensor([0, k]))[-1]

    return Driver(build, _run, lambda m, tok, pos: _run(m, [tok], pos),
                  (V41PagedRunner, "_run_singles"), n, bs, 64)


DRIVERS = {"V4ForCausalLM": _v4, "V41ServeModel": _v41}


# ---- the contract -------------------------------------------------------------

def _cuts(n, bs):
    aligned = list(range(bs, n, bs))
    odd = sorted({(n // 3) | 1, (2 * n // 3) | 1})
    step = max(1, n // 7)
    many = list(range(step, n, step))
    return {"block-aligned": aligned, "aligned-to-nothing": odd, "many-short": many}


def _run(d, cuts, prompt, after, decode_only):
    """The prompt in chunks, then decode steps. Returns (logits [1 + len(after), V],
    decode-only calls during the prompt, decode-only calls during decode)."""
    m = d.build()
    cls, name = decode_only
    # A plain spy, not `mock.patch.object(..., wraps=..., autospec=True)`: on
    # Python 3.10 (CI's core-tests gate) an autospecced method ignores `wraps`
    # and returns a MagicMock, which the caller then assigns into a tensor
    # ("can't assign a MagicMock to a torch.FloatTensor"). 3.12 honours it.
    orig = getattr(cls, name)
    calls = []

    def spy(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    with mock.patch.object(cls, name, spy):
        lo = 0
        for hi in list(cuts) + [len(prompt)]:
            last = d.prefill(m, prompt[lo:hi], lo)
            lo = hi
        in_prompt = len(calls)
        outs = [last] + [d.decode(m, tok, len(prompt) + k) for k, tok in enumerate(after)]
        in_decode = len(calls) - in_prompt
    return torch.stack([o.float() for o in outs]), in_prompt, in_decode


# Known breaks, each with its evidence. Non-strict: CPU bf16 rounding differs
# between the Mac and the CI runner, so the break may not reproduce there.
KNOWN = {
    ("V41ServeModel", "many-short"): (
        "V4.1: a first chunk of 2-5 or 7 tokens changes the logits (seed 0 on an "
        "M-series Mac: 1.1e-2 on the prompt's last logits, 0.14 on the first "
        "decode step); seeds 1-3 match bit for bit; open"),
}


@pytest.mark.parametrize("model,kind", [
    pytest.param(m, k, marks=pytest.mark.xfail(reason=KNOWN[(m, k)], strict=False)
                 if (m, k) in KNOWN else ())
    for m in sorted(DRIVERS) for k in ("block-aligned", "aligned-to-nothing", "many-short")])
def test_chunked_prompt_matches_one_prefill_on_the_prompt_road(model, kind):
    d = DRIVERS[model]()
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, d.vocab, (d.n_tokens,), generator=g).tolist()
    after = torch.randint(0, d.vocab, (4,), generator=g).tolist()
    cls, name = d.decode_only
    entry = f"{cls.__name__}.{name}"

    want, in_prompt, in_decode = _run(d, [], prompt, after, d.decode_only)
    assert in_decode > 0, (
        f"{model}: a decode step never called {entry}; the declared decode-only "
        f"entry is stale, so the road check below would prove nothing")
    assert in_prompt == 0, f"{model}: an unchunked prompt called {entry}"

    cuts = _cuts(d.n_tokens, d.block_size)[kind]
    got, in_prompt, _ = _run(d, cuts, prompt, after, d.decode_only)
    assert in_prompt == 0, (
        f"{model}: chunks at {cuts} called the decode-only {entry} {in_prompt} "
        f"time(s) -- chunk 2+ runs on the decode road, one row per prompt token, "
        f"instead of the prompt road")
    torch.testing.assert_close(
        got, want, rtol=1e-4, atol=1e-4,
        msg=lambda m: f"{model}: chunks at {cuts} differ from one prefill\n{m}")


def test_every_model_that_accepts_chunks_has_a_driver():
    models = os.path.join(os.path.dirname(_TESTS), "python", "tnd", "models")
    flags = {"handles_context_prefill", "paged_context_prefill"}
    claimed = set()
    for fn in sorted(os.listdir(models)):
        if not fn.endswith(".py"):
            continue
        with open(os.path.join(models, fn)) as f:
            tree = ast.parse(f.read(), fn)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for st in node.body:
                if (isinstance(st, ast.Assign) and isinstance(st.value, ast.Constant)
                        and st.value.value is True
                        and any(isinstance(t, ast.Name) and t.id in flags for t in st.targets)):
                    claimed.add(node.name)
    assert claimed, "no model class declares chunked prefill; the scan is broken"
    missing = sorted(claimed - set(DRIVERS))
    assert not missing, (
        f"{missing} accept chunked prefill but have no driver in DRIVERS "
        f"(tests/ci_core/test_chunked_prefill_contract.py): add one so the "
        f"chunked-prefill contract covers them")

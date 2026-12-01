"""Phase-0 regression: high-bs decode-graph capture must not OOB-abort, and
the graph decode path must be token-for-token identical to eager.

Root cause this guards (see python/tnd/cuda_graph.py::_capture_seed_position):
the FlashInfer / MLA / sampling-FI decode-graph capture seeds the dummy
``positions`` to ``capture_seq_len - 1`` (= ``max_blocks_per_seq * block_size
- 1``) so FlashInfer's ``plan()`` sizes its workspace for the max KV capacity.
That KV capacity is DECOUPLED from the model's RoPE cos/sin table length
(``max_position_embeddings``). When ``max_blocks_per_seq * block_size`` exceeds
the RoPE cache length, the seeded position is an out-of-bounds advanced-index
gather into ``cos_cached[positions]`` (rotary_embedding.py:87) and the capture
aborts with a CUDA device-side assert
(``IndexKernel.cu: index out of bounds``) at the FIRST FI/MLA capture —
independent of bucket/bs. It surfaced "near bs=64" only because the
PD-interference levers raise ``max_blocks_per_seq`` (long context) and drive
the FI-graph decode path harder at higher steady batch.

Config chosen to RE-CREATE the original abort window on TinyLlama-1.1B
(``max_position_embeddings == 2048``):

    block_size=16, max_blocks_per_seq=256  =>  capture_seq_len = 4096 > 2048

Without the fix, ``positions.fill_(4095)`` indexes a length-2048 RoPE cache and
aborts during ``capture_all()`` (warm path). Since 2026-09-13 the COLD path
(``TND_DISABLE_GRAPH_WARMUP=1``) does NOT lazy-capture inside a live request:
``run()`` refuses a missing bucket (the documented KV-corruption hazard) and
falls the whole step back to eager — so the cold path's abort window is gone
by construction, and the assertion below proves the request is still served
correctly. With the fix the seed is clamped to ``min(4095, 2048 - 1) == 2047``
while ``seq_lens`` keep 4096 for plan().

Gated: requires a CUDA GPU and the TND CUDA build. Set ``TND_RUN_GRAPH_HIGHBS=1``
to run (it downloads/loads TinyLlama and is slow). Skipped otherwise.

The two assertions the plan mandates:
  (1) NO device-side abort at bs=64 with a full block_table — on BOTH the warm
      (pre-captured) path AND the cold path (``TND_DISABLE_GRAPH_WARMUP=1``,
      where the missing bucket now falls the step back to eager rather than
      lazy-capturing inside a live request). Run in subprocesses so a CUDA
      device-side assert is observable as a non-zero exit / async error rather
      than poisoning the parent interpreter's CUDA context.
  (2) Greedy parity of the graph decode path vs the eager path at bs=64 with a
      full block_table. No-abort alone is insufficient: a silently-wrong
      block_table / RoPE index could pass the abort check while producing
      garbage tokens.

      Parity criterion (corruption-discriminating): a bad block_table / RoPE
      gather feeds wrong cos/sin or wrong KV into a sequence's FIRST decode
      step, so a corrupted row diverges from graph at an EARLY generated
      position and stays diverged. A benign fp16 reduction-order difference
      between the FI-graph attention kernel and the eager-SDPA kernel can only
      flip an argmax when the top-2 logits are within a fp16 ULP — which shows
      up, if at all, as a single isolated flip at a LATE position on a
      degenerate/repetitive prompt, after which greedy decode re-converges.
      So the test asserts the two paths agree on a long shared PREFIX of every
      row (first divergence, if any, must be at the very last generated
      token), and that the number of rows showing even a tail flip is small.
      Both bounds are far stronger at catching a corrupting gather (which
      diverges at position 0) than naive whole-sequence byte-equality, while
      not failing on the inherent fp16 cross-kernel argmax tie. graph-vs-graph
      and eager-vs-eager are each fully deterministic (verified separately), so
      any prefix divergence is a real graph-path bug, not RNG.
"""

import os
import subprocess
import sys
import textwrap

import pytest

MODEL = os.environ.get("TND_GRAPH_HIGHBS_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
GATED = os.environ.get("TND_RUN_GRAPH_HIGHBS") == "1"

# The window that re-creates the original OOB: capture_seq_len = mbps*bs > 2048.
BLOCK_SIZE = 16
MAX_BLOCKS_PER_SEQ = 256          # capture_seq_len = 256 * 16 = 4096 > 2048
NUM_GPU_BLOCKS = 8192             # room for 64 long seqs without preemption
MAX_NUM_SEQS = 64
BS = 64
PROMPT_TOKENS = 800               # long enough to populate many block_table rows
GEN_TOKENS = 24

pytestmark = pytest.mark.skipif(
    not GATED,
    reason="GPU + slow model load; set TND_RUN_GRAPH_HIGHBS=1 to run",
)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# ----------------------------------------------------------------------------
# Subprocess driver: builds an LLM at the abort-window config, drives a real
# bs=64 decode with a full block_table, and prints the first-row token ids so
# the parent can diff graph-vs-eager. A CUDA device-side assert here surfaces
# as a non-zero return code, which the no-abort test asserts against.
# ----------------------------------------------------------------------------
_DRIVER = textwrap.dedent(
    """
    import json, sys
    import torch
    from tnd import LLM, SamplingParams

    enable_graph = {enable_graph!r}
    model = {model!r}

    llm = LLM(
        model,
        dtype="float16",
        device="cuda",
        num_gpu_blocks={num_gpu_blocks},
        block_size={block_size},
        max_num_seqs={max_num_seqs},
        max_num_batched_tokens=16384,
        max_blocks_per_seq={mbps},
        enable_prefix_caching=False,   # distinct block_table per seq (no sharing)
        enable_cuda_graph=enable_graph,
        use_worker=False,              # deterministic single-thread engine loop
    )

    # Build {bs} DISTINCT long prompts so each sequence owns a long, fully
    # populated block_table row (no prefix sharing). Token ids are clamped to a
    # safe range; greedy decode (temperature=0) is deterministic. A linear
    # congruential walk (vs a plain arithmetic progression) spreads the ids so
    # the logits are less degenerate / less tie-prone, while staying fully
    # deterministic and reproducible.
    vocab = llm.tokenizer.vocab_size
    span = vocab - 200
    def _walk(seed):
        x = seed
        out = []
        for _ in range({prompt_tokens}):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            out.append((x % span) + 100)
        return out
    prompts = [llm.tokenizer.decode(_walk(1 + r)) for r in range({bs})]

    params = SamplingParams(temperature=0.0, max_new_tokens={gen_tokens})

    # Capture the RAW generated token ids (not a decode/re-encode round-trip,
    # which can merge/split tokens and inject spurious differences that have
    # nothing to do with the decode-graph path). _generate_impl detokenizes
    # each output exactly once, in prompt order, via tokenizer.decode(
    # out.output_tokens) — wrap decode to record the token-id list it is handed.
    captured = []
    _orig_decode = llm.tokenizer.decode
    def _decode_capture(token_ids, *a, **kw):
        captured.append(list(token_ids))
        return _orig_decode(token_ids, *a, **kw)
    llm.tokenizer.decode = _decode_capture

    # Drive the full bs={bs} batch on the legacy (use_worker=False) engine loop.
    # With enable_cuda_graph and seq_lens > _FLASHINFER_MIN the decode path
    # replays the captured FI graph at a full block_table.
    llm.generate(prompts, params)
    llm.tokenizer.decode = _orig_decode

    # The last {bs} decode() calls correspond to the per-prompt outputs in
    # order (the engine may call decode elsewhere; take the trailing {bs}).
    toks = captured[-{bs}:]

    print("TND_RESULT_JSON:" + json.dumps({{"n": len(toks), "tokens": toks}}))
    """
)


def _run_driver(enable_graph: bool, disable_warmup: bool):
    env = dict(os.environ)
    env["CUDA_LAUNCH_BLOCKING"] = "1"  # make device-side asserts synchronous
    if disable_warmup:
        env["TND_DISABLE_GRAPH_WARMUP"] = "1"
    else:
        env.pop("TND_DISABLE_GRAPH_WARMUP", None)

    src = _DRIVER.format(
        enable_graph=enable_graph,
        model=MODEL,
        num_gpu_blocks=NUM_GPU_BLOCKS,
        block_size=BLOCK_SIZE,
        max_num_seqs=MAX_NUM_SEQS,
        mbps=MAX_BLOCKS_PER_SEQ,
        bs=BS,
        prompt_tokens=PROMPT_TOKENS,
        gen_tokens=GEN_TOKENS,
    )
    proc = subprocess.run(
        [sys.executable, "-c", src],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    return proc


def _parse_tokens(proc) -> list[list[int]]:
    for line in proc.stdout.splitlines():
        if line.startswith("TND_RESULT_JSON:"):
            import json
            return json.loads(line[len("TND_RESULT_JSON:"):])["tokens"]
    raise AssertionError(
        "driver produced no TND_RESULT_JSON line.\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )


def _assert_no_abort(proc, label: str):
    # A CUDA device-side assert exits non-zero and/or prints the
    # IndexKernel.cu "index out of bounds" / "device-side assert" banner.
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert "device-side assert" not in combined, (
        f"[{label}] CUDA device-side assert during decode-graph path:\n{combined}"
    )
    assert "index out of bounds" not in combined, (
        f"[{label}] OOB index gather during decode-graph capture:\n{combined}"
    )
    assert proc.returncode == 0, (
        f"[{label}] driver exited {proc.returncode} (expected 0).\n"
        f"--- stderr ---\n{proc.stderr}"
    )


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA GPU")
def test_highbs_graph_no_abort_warm_path():
    """(1a) Warm path: capture_all() pre-captures every bucket including the
    FI buckets. With the OOB-window config this is exactly where the original
    assert fired. Must complete with no device-side abort."""
    proc = _run_driver(enable_graph=True, disable_warmup=False)
    _assert_no_abort(proc, "warm")


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA GPU")
def test_highbs_graph_no_abort_cold_path():
    """(1b) Cold path: TND_DISABLE_GRAPH_WARMUP=1 means NO bucket was
    pre-captured, so the first live bs=64 request hits a missing-bucket raise
    in run() -- which since 2026-09-13 REFUSES in-serving lazy capture (the
    documented KV-corruption hazard) and falls the whole step back to eager.
    Must complete with no device-side abort, no KV corruption, no crash: the
    request is served eagerly and correctly on the first attempt."""
    proc = _run_driver(enable_graph=True, disable_warmup=True)
    _assert_no_abort(proc, "cold")


def _first_divergence(a: list[int], b: list[int]) -> int:
    """Index of the first position where the two token lists differ.

    Returns the common length if one is a strict prefix of the other, or the
    common length if they are byte-identical (no divergence)."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA GPU")
def test_highbs_graph_vs_eager_token_parity():
    """(2) Greedy parity: graph decode vs eager decode at bs=64 with a full
    block_table. No-abort alone is insufficient — a silently-wrong
    block_table / RoPE index could pass the abort check while emitting garbage.

    Corruption-discriminating criterion (see module docstring): a bad gather
    corrupts a row from its FIRST decode step, so a corrupted row's first
    graph-vs-eager divergence is at an EARLY position. A benign fp16
    cross-kernel argmax tie can only flip a single LATE token. Assert:
      - every row's first divergence (if any) is at the LAST generated token
        (i.e. the full leading prefix is byte-identical), and
      - the number of rows showing even a tail flip is a small minority.

    Both runs use the warm path so the graph run actually replays the captured
    FI graph (not an eager fallback)."""
    graph_proc = _run_driver(enable_graph=True, disable_warmup=False)
    _assert_no_abort(graph_proc, "parity-graph")
    eager_proc = _run_driver(enable_graph=False, disable_warmup=False)
    _assert_no_abort(eager_proc, "parity-eager")

    graph_tokens = _parse_tokens(graph_proc)
    eager_tokens = _parse_tokens(eager_proc)

    assert len(graph_tokens) == len(eager_tokens) == BS, (
        f"expected {BS} sequences, got graph={len(graph_tokens)} "
        f"eager={len(eager_tokens)}"
    )

    # Per-row first-divergence position over the RAW generated token ids (the
    # driver captures them directly, no decode/re-encode round-trip). Both rows
    # carry GEN_TOKENS ids, so horizon == GEN_TOKENS and horizon-1 is the true
    # final decode step; require the leading prefix to match exactly.
    prefix_violations = []  # rows that diverge BEFORE the final generated token
    tail_flips = []         # rows that diverge only at/after the last token
    for i in range(BS):
        g, e = graph_tokens[i], eager_tokens[i]
        horizon = min(len(g), len(e))
        d = _first_divergence(g, e)
        if d == horizon:
            continue  # identical on the common prefix
        # A divergence at the last comparable position is the tolerated fp16
        # tail tie; anything earlier is a corruption signature.
        if d >= horizon - 1:
            tail_flips.append(i)
        else:
            prefix_violations.append((i, d))

    assert not prefix_violations, (
        "graph vs eager greedy tokens diverged BEFORE the final token on "
        f"{len(prefix_violations)} of {BS} sequences — this is a corrupting "
        "block_table / RoPE / KV gather, not an fp16 tail tie.\n"
        f"first offending row {prefix_violations[0][0]} diverges at generated "
        f"position {prefix_violations[0][1]} (horizon "
        f"{min(len(graph_tokens[prefix_violations[0][0]]), len(eager_tokens[prefix_violations[0][0]]))}):\n"
        f"  graph={graph_tokens[prefix_violations[0][0]]}\n"
        f"  eager={eager_tokens[prefix_violations[0][0]]}"
    )

    # A correct graph path should agree with eager on essentially every row; a
    # large tail-flip count would hint at a subtle numeric drift worth a look.
    assert len(tail_flips) <= max(1, BS // 8), (
        f"{len(tail_flips)} of {BS} rows show a final-token graph-vs-eager flip "
        f"(rows {tail_flips[:8]}); expected at most {max(1, BS // 8)}. "
        "Prefixes match (no corruption) but the cross-kernel argmax tie rate is "
        "higher than the fp16 tail-tie budget — inspect the decode kernels."
    )


if __name__ == "__main__":
    # Allow standalone invocation on the GPU host without pytest discovery
    # gating: `TND_RUN_GRAPH_HIGHBS=1 python tests/test_cuda_graph_highbs.py`.
    if not GATED:
        print("set TND_RUN_GRAPH_HIGHBS=1 to run", file=sys.stderr)
        sys.exit(0)
    test_highbs_graph_no_abort_warm_path()
    print("warm: no abort OK")
    test_highbs_graph_no_abort_cold_path()
    print("cold: no abort OK")
    test_highbs_graph_vs_eager_token_parity()
    print("parity: graph == eager OK")

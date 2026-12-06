#!/usr/bin/env python3
"""Generation perf benchmark for the TND C++ OpenAI-compatible server.

Two measurement paths, selectable with ``--mode``:

  * ``baseline`` — drive the in-process ``tnd.LLM`` engine directly (no HTTP).
    Builds the LLM the same way ``bench_llm.py`` does (fp16, cuda, CUDA-graph on),
    fires ONE uniform greedy batch of ``--num-prompts`` identical ~``--input-len``
    token prompts, and reports gen tok/s = num_prompts * output_len / wall.

  * ``server`` — assume a TND server is ALREADY running at ``--host:--port``
    (launched separately via ``python -m tnd.serve``). Fires ``--concurrency``
    SIMULTANEOUS streaming POST /v1/chat/completions, all greedy (temperature=0)
    with the SAME prompt so the C++ cohort batcher folds them into one M1 cohort
    and they decode together. Records per-request TTFT (time to first SSE chunk)
    and ITL (mean inter-chunk gap); aggregate gen tok/s = total completion tokens
    / wall of the concurrent batch (steady-state, warmup request excluded).

  * ``both`` — run ``baseline`` first, then ``server`` (the caller must have the
    server already running), and print a comparison line with the ratio.

The two paths are deliberately separate processes: ``baseline`` loads the model
into THIS process; ``server`` only talks HTTP to a server the caller launched.
Running ``both`` in one process is supported but note the baseline LLM and the
server then contend for the same GPU unless they are pointed at different GPUs.

Both paths use GREEDY, UNIFORM prompts on purpose: identical greedy requests are
the cleanest steady-state cohort — every request shares the same prefill/decode
cadence, so the aggregate gen tok/s is a clean read of batched decode throughput.

The trailing ``SUMMARY`` block is line-oriented ``key=value`` so the next stage
can parse it without JSON.

Usage:
    # Baseline (in-process engine)
    python benchmarks/bench_generation_server.py --mode baseline \
        --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --num-prompts 32 --input-len 128 --output-len 64

    # Server (launch the server first, in another shell):
    #   python -m tnd.serve --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    #       --host 127.0.0.1 --port 8000 --max-num-seqs 64
    python benchmarks/bench_generation_server.py --mode server \
        --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --concurrency 32 --input-len 128 --output-len 64 --port 8000

    # Both (baseline in-process, then server over HTTP)
    python benchmarks/bench_generation_server.py --mode both \
        --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --num-prompts 32 --concurrency 32 --input-len 128 --output-len 64
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench_deps as _deps  # noqa: E402  (stdlib-only)

np = _deps.ensure("numpy", label="server")

# Add build directory to path (contains tnd/ with the C++ module + Python files).
# TND_BUILD_DIR lets a caller point at an alternate build (e.g. build_t28).
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
build_dir = os.path.join(_root, os.environ.get("TND_BUILD_DIR", "build"))
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)


# ---------------------------------------------------------------------------
# Prompt construction — deterministic, ~input-len tokens.
#
# Repeat one short word until the tokenizer reports >= input_len tokens. The
# same string is used by every request so the greedy cohort batches together.

_FILLER_WORD = "benchmark "


def _make_prompt(input_len: int, tokenizer=None) -> str:
    """Build a deterministic prompt of ~``input_len`` tokens.

    With a tokenizer, repeat ``benchmark`` until the encoded length reaches
    ``input_len`` (one token per word for most BPE/SentencePiece vocabs, so the
    overshoot is bounded). Without a tokenizer (server mode may run without the
    model loaded locally) fall back to a word-count heuristic (~1 token/word).
    """
    if tokenizer is not None:
        # Grow until we hit the target; start from the word-count estimate.
        n = max(1, input_len)
        text = _FILLER_WORD * n
        # Trim/extend to land just at/above input_len.
        while len(tokenizer.encode(text)) < input_len:
            n += 8
            text = _FILLER_WORD * n
        # Pull back so we do not massively overshoot.
        while n > 1 and len(tokenizer.encode(_FILLER_WORD * (n - 1))) >= input_len:
            n -= 1
            text = _FILLER_WORD * n
        return text.strip()
    return (_FILLER_WORD * max(1, input_len)).strip()


def _pct(values, q):
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q))


# ---------------------------------------------------------------------------
# Baseline: in-process tnd.LLM engine.


def run_baseline(args) -> dict:
    """Drive the in-process engine with one uniform greedy batch."""
    import torch
    from tnd import LLM, SamplingParams

    print(f"[baseline] loading model: {args.model}")
    t_load = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="float16",
        device="cuda",
        num_gpu_blocks=4096,
        block_size=16,
        max_num_seqs=args.concurrency,
        max_num_batched_tokens=8192,
        enable_cuda_graph=True,
    )
    print(f"[baseline] model loaded in {time.perf_counter() - t_load:.1f}s")

    prompt = _make_prompt(args.input_len, llm.tokenizer)
    n_input = len(llm.tokenizer.encode(prompt))
    print(f"[baseline] prompt is {n_input} tokens (target {args.input_len})")

    prompts = [prompt] * args.num_prompts
    params = SamplingParams(
        temperature=0,
        max_new_tokens=args.output_len,
        ignore_eos=getattr(args, "ignore_eos", False),
    )

    # Warmup once (covers first-gen CUDA-graph capture / lazy-capture corruption).
    print("[baseline] warmup...")
    llm.generate([prompt], SamplingParams(temperature=0, max_new_tokens=8))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print(f"[baseline] running {args.num_prompts} prompts x {args.output_len} out...")
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    # Greedy + uniform: every request emits output_len tokens (modulo early EOS).
    # Count actual emitted tokens for honesty.
    gen_tokens = sum(len(llm.tokenizer.encode(o)) for o in outputs)
    expected = args.num_prompts * args.output_len
    gen_tok_s = expected / wall  # nominal (matches CLAUDE.md baseline convention)
    actual_tok_s = gen_tokens / wall
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    res = {
        "mode": "baseline",
        "num_prompts": args.num_prompts,
        "input_len": n_input,
        "output_len": args.output_len,
        "wall_s": wall,
        "gen_tokens_expected": expected,
        "gen_tokens_actual": gen_tokens,
        "gen_tok_s": gen_tok_s,
        "gen_tok_s_actual": actual_tok_s,
        "peak_gpu_mb": peak_mb,
    }
    print(f"\n[baseline] wall={wall:.3f}s  gen_tok/s={gen_tok_s:,.0f} "
          f"(actual {actual_tok_s:,.0f})  peak={peak_mb:,.0f}MB")
    return res


# ---------------------------------------------------------------------------
# Server: concurrent streaming HTTP requests.


def _ensure_httpx():
    """Return the httpx module, pip-installing it on first miss."""
    return _deps.ensure("httpx", label="server")


def run_server(args) -> dict:
    """Fire ``--concurrency`` simultaneous streaming chat completions."""
    import asyncio

    httpx = _ensure_httpx()

    base_url = f"http://{args.host}:{args.port}"
    url = f"{base_url}/v1/chat/completions"

    # Build the prompt. Prefer the local tokenizer for an accurate length; fall
    # back to the word heuristic if the model is not importable in this process.
    tokenizer = None
    try:
        from tnd.tokenizer import Tokenizer
        tokenizer = Tokenizer(args.model)
    except Exception as e:  # noqa: BLE001
        print(f"[server] tokenizer unavailable ({e}); using word heuristic")
    prompt = _make_prompt(args.input_len, tokenizer)
    n_input = len(tokenizer.encode(prompt)) if tokenizer is not None else None
    print(f"[server] target={base_url}  concurrency={args.concurrency}  "
          f"input~{n_input or args.input_len} tok  out={args.output_len}")

    def _body():
        b = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": args.output_len,
            "stream": True,
            # Throughput MUST come from the server's own token count, not from
            # counting visible text chunks: a generated token can render as an
            # empty delta, so chunks systematically undercount (measured 61
            # chunks for 64 tokens — 4.7% low, which alone exceeds the 1%
            # regression bound these runs are compared against). The server
            # sends no usage on a stream unless asked, so ask.
            "stream_options": {"include_usage": True},
        }
        if getattr(args, "ignore_eos", False):
            # Bench-only: server keeps decoding to max_tokens regardless of EOS
            # so the whole cohort sustains full-length decode in one batch.
            b["ignore_eos"] = True
        if getattr(args, "min_tokens", 0):
            # Bench-only full-length lever for servers whose chat path does NOT
            # honor ignore_eos (e.g. TRT-LLM 0.16 trtllm-serve: its
            # ChatCompletionRequest.to_sampling_params() drops ignore_eos but
            # forwards min_tokens -> SamplingParams(min_tokens=...)). min_tokens
            # is a declared field in TRT/SGLang/vLLM OpenAI protocols; it forces
            # the decoder past EOS until at least N tokens are emitted, giving
            # full-length parity with ignore_eos runs.
            b["min_tokens"] = int(args.min_tokens)
        return b

    async def one_request(client, req_idx):
        """Stream one completion.

        Returns (ttft_s, itl_mean_s, n_chunks, ok, chunk_times, usage_tokens).
        chunk_times holds the absolute perf_counter timestamp of each visible
        content chunk and drives TTFT / ITL / the steady window ONLY.
        usage_tokens is the server-reported completion_tokens and is the sole
        basis for throughput; it is None if the server sent no usage.
        """
        t_submit = time.perf_counter()
        first_t = None
        last_t = None
        gaps = []
        chunk_times = []
        n_content_chunks = 0
        usage_tokens = None
        try:
            async with client.stream("POST", url, json=_body()) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    return (None, None, 0,
                            f"HTTP {resp.status_code}: {body[:200]!r}", [], None)
                async for raw in resp.aiter_lines():
                    if not raw or not raw.startswith("data:"):
                        continue
                    payload = raw[len("data:"):].strip()
                    if payload == "[DONE]":
                        break
                    now = time.perf_counter()
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    # The usage chunk carries an empty `choices` list, so it must
                    # be read before the delta handling below skips it.
                    usage = obj.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                        usage_tokens = int(usage["completion_tokens"])
                    delta = ""
                    choices = obj.get("choices") or []
                    if choices:
                        # A thinking model's reasoning arrives as
                        # `reasoning_content` (TND, SGLang; vLLM's newer name is
                        # `reasoning`) before any `content`. It is generated
                        # text too, so it counts, as in vLLM's bench client.
                        d = choices[0].get("delta") or {}
                        delta = (d.get("content") or d.get("reasoning_content")
                                 or d.get("reasoning") or "")
                    if delta == "":
                        # Role-only / finish-reason / usage chunk; not visible text.
                        continue
                    if first_t is None:
                        first_t = now
                    else:
                        gaps.append(now - last_t)
                    last_t = now
                    chunk_times.append(now)
                    n_content_chunks += 1
        except Exception as e:  # noqa: BLE001
            return None, None, 0, f"{type(e).__name__}: {e}", [], None

        if first_t is None:
            return None, None, 0, "no content chunks", [], usage_tokens
        if usage_tokens is None:
            # Without it there is no honest throughput number, so fail loudly
            # rather than silently falling back to the chunk count.
            return (None, None, 0,
                    "server sent no usage.completion_tokens (stream_options "
                    "unsupported?)", [], None)
        ttft = first_t - t_submit
        itl = float(np.mean(gaps)) if gaps else 0.0
        return ttft, itl, n_content_chunks, True, chunk_times, usage_tokens

    async def drive():
        limits = httpx.Limits(
            max_connections=args.concurrency + 4,
            max_keepalive_connections=args.concurrency + 4,
        )
        timeout = httpx.Timeout(args.timeout, connect=10.0)
        async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
            # Warmup: one request, sequentially, to absorb first-gen graph capture.
            print("[server] warmup request...")
            wu = await one_request(client, -1)
            if wu[3] is not True:
                # Abort here. Firing the cohort after a failed warm-up only
                # multiplies the same failure into `concurrency` errors and
                # buries the cause under a wall of identical messages.
                raise SystemExit(
                    f"[server] FATAL: warmup failed ({wu[3]}); aborting before "
                    f"the measured cohort. Fix the server or the request, then "
                    f"re-run.")
            print(f"[server] warmup ok: ttft={wu[0]*1000:.1f}ms "
                  f"chunks={wu[2]} usage_tokens={wu[5]}")

            # Steady-state: fire all `concurrency` at once, time the whole batch.
            print(f"[server] firing {args.concurrency} concurrent requests...")
            t_batch = time.perf_counter()
            tasks = [
                asyncio.create_task(one_request(client, i))
                for i in range(args.concurrency)
            ]
            results = await asyncio.gather(*tasks)
            wall = time.perf_counter() - t_batch
            return results, wall

    results, wall = asyncio.run(drive())

    ttfts, itls, chunk_counts, errors = [], [], [], []
    usage_counts = []
    all_chunk_times = []  # list[list[float]] per completed request
    for ttft, itl, n_chunks, ok, chunk_times, usage_tokens in results:
        if ok is True:
            ttfts.append(ttft)
            itls.append(itl)
            chunk_counts.append(n_chunks)
            usage_counts.append(usage_tokens)
            all_chunk_times.append(chunk_times)
        else:
            errors.append(ok)

    completed = len(ttfts)
    # Throughput from the server's own accounting. chunk_counts stay in play
    # for TTFT / ITL / the steady window, where per-chunk timestamps are what
    # matter and the undercount is irrelevant.
    total_completion_tokens = int(sum(usage_counts))
    total_content_chunks = int(sum(chunk_counts))
    gen_tok_s = total_completion_tokens / wall if wall > 0 else 0.0

    # Under --ignore-eos every request must decode exactly --output-len tokens.
    # A short request means the server stopped early, which silently deflates
    # throughput and makes an A/B incomparable.
    if getattr(args, "ignore_eos", False) and usage_counts:
        short = [n for n in usage_counts if n != args.output_len]
        if short:
            raise SystemExit(
                f"[server] FATAL: --ignore-eos was requested but "
                f"{len(short)}/{len(usage_counts)} completed requests did not "
                f"emit exactly {args.output_len} tokens (saw "
                f"{sorted(set(short))[:8]}). Throughput would be understated "
                f"and the arms incomparable.")

    # Steady-window rate: exclude the ramp (TTFT / prefill skew) and the tail
    # (requests finishing early). Define the window as [t_lo, t_hi] where t_lo
    # is the LAST request's first-token time (all reqs are now decoding) and
    # t_hi is the FIRST request's last-token time (none has finished yet). Count
    # tokens emitted by each request strictly inside [t_lo, t_hi] and divide by
    # the window duration. This is the fair sustained all-concurrent rate.
    steady_tok_s = 0.0
    steady_window_s = 0.0
    steady_tokens = 0
    if all_chunk_times and all(len(ct) >= 2 for ct in all_chunk_times):
        first_times = [ct[0] for ct in all_chunk_times]
        last_times = [ct[-1] for ct in all_chunk_times]
        t_lo = max(first_times)   # all requests have produced >=1 token
        t_hi = min(last_times)    # no request has finished yet
        if t_hi > t_lo:
            steady_window_s = t_hi - t_lo
            # Count chunks landing in (t_lo, t_hi] across all requests.
            cnt = 0
            for ct in all_chunk_times:
                for t in ct:
                    if t_lo < t <= t_hi:
                        cnt += 1
            steady_tokens = cnt
            steady_tok_s = cnt / steady_window_s if steady_window_s > 0 else 0.0

    # ITL-derived rate: concurrency / ITL_p50 — the steady per-token cadence
    # scaled by the number of in-flight streams. Independent of ramp/tail.
    itl_p50_s = _pct(itls, 50)
    itl_derived_tok_s = (completed / itl_p50_s) if itl_p50_s > 0 else 0.0

    res = {
        "mode": "server",
        "host": args.host,
        "port": args.port,
        "concurrency": args.concurrency,
        "completed": completed,
        "errors": len(errors),
        "input_len": n_input if n_input is not None else args.input_len,
        "output_len": args.output_len,
        "wall_s": wall,
        "total_completion_tokens": total_completion_tokens,
        # Visible SSE text chunks. Kept for transparency: it is NOT a
        # token count and must never drive throughput.
        "total_content_chunks": total_content_chunks,
        "gen_tok_s": gen_tok_s,
        "steady_tok_s": steady_tok_s,
        "steady_window_s": steady_window_s,
        "steady_tokens": steady_tokens,
        "itl_derived_tok_s": itl_derived_tok_s,
        "ttft_p50_ms": _pct(ttfts, 50) * 1000,
        "ttft_p99_ms": _pct(ttfts, 99) * 1000,
        "ttft_avg_ms": (float(np.mean(ttfts)) * 1000) if ttfts else 0.0,
        "itl_p50_ms": _pct(itls, 50) * 1000,
        "itl_p99_ms": _pct(itls, 99) * 1000,
        "itl_avg_ms": (float(np.mean(itls)) * 1000) if itls else 0.0,
    }
    if errors:
        res["error_samples"] = errors[:3]

    print(f"\n[server] completed={completed}/{args.concurrency}  "
          f"errors={len(errors)}  wall={wall:.3f}s")
    print(f"[server] gen_tok/s(bywall)={gen_tok_s:,.0f}  "
          f"completion_tokens={total_completion_tokens}")
    print(f"[server] steady_tok/s={steady_tok_s:,.0f}  "
          f"(window={steady_window_s:.3f}s tokens={steady_tokens})")
    print(f"[server] itl_derived_tok/s={itl_derived_tok_s:,.0f}  "
          f"(= {completed} / ITL_p50)")
    print(f"[server] TTFT  P50={res['ttft_p50_ms']:.1f}ms  "
          f"P99={res['ttft_p99_ms']:.1f}ms  avg={res['ttft_avg_ms']:.1f}ms")
    print(f"[server] ITL   P50={res['itl_p50_ms']:.2f}ms  "
          f"P99={res['itl_p99_ms']:.2f}ms  avg={res['itl_avg_ms']:.2f}ms")
    if errors:
        print(f"[server] error samples: {errors[:3]}")
    return res


# ---------------------------------------------------------------------------
# Server (CONTINUOUS): sustained roughly-Poisson arrival stream.
#
# Unlike run_server (which fires all `concurrency` at once and then mostly
# decodes), this submits new streaming requests at a sustained rate R req/s for
# `--duration` seconds. Each request streams to its max_tokens with
# min_tokens/ignore_eos so the engine continuously mixes NEW prefills with the
# decodes of in-flight requests — the realistic serving load that exposes
# prefill-decode interference (the MIXED / PREFILL_ONLY steps in the C++
# TND_STAGE_PROFILE). Inter-arrival gaps are exponential (Poisson process) by
# default; pass --arrival-fixed for a deterministic 1/R spacing.


def run_server_continuous(args) -> dict:
    """Submit a sustained ~Poisson stream of streaming completions for a window."""
    import asyncio

    httpx = _ensure_httpx()

    base_url = f"http://{args.host}:{args.port}"
    url = f"{base_url}/v1/chat/completions"

    tokenizer = None
    try:
        from tnd.tokenizer import Tokenizer
        tokenizer = Tokenizer(args.model)
    except Exception as e:  # noqa: BLE001
        print(f"[continuous] tokenizer unavailable ({e}); using word heuristic")
    prompt = _make_prompt(args.input_len, tokenizer)
    n_input = len(tokenizer.encode(prompt)) if tokenizer is not None else None

    rate = float(args.arrival_rate)
    duration = float(args.duration)
    print(f"[continuous] target={base_url}  arrival_rate={rate} req/s  "
          f"duration={duration}s  input~{n_input or args.input_len} tok  "
          f"out={args.output_len}  spacing={'fixed' if args.arrival_fixed else 'poisson'}")

    def _body():
        b = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": args.output_len,
            "stream": True,
            # Throughput MUST come from the server's own token count, not from
            # counting visible text chunks: a generated token can render as an
            # empty delta, so chunks systematically undercount (measured 61
            # chunks for 64 tokens — 4.7% low, which alone exceeds the 1%
            # regression bound these runs are compared against). The server
            # sends no usage on a stream unless asked, so ask.
            "stream_options": {"include_usage": True},
        }
        if getattr(args, "ignore_eos", False):
            b["ignore_eos"] = True
        if getattr(args, "min_tokens", 0):
            b["min_tokens"] = int(args.min_tokens)
        return b

    rng = np.random.default_rng(1234)

    async def one_request(client, results, inflight):
        t_submit = time.perf_counter()
        first_t = None
        last_t = None
        gaps = []
        chunk_times = []
        n_content_chunks = 0
        usage_tokens = None
        inflight[0] += 1
        try:
            async with client.stream("POST", url, json=_body()) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    results.append((None, None, 0,
                                    f"HTTP {resp.status_code}: {body[:120]!r}",
                                    [], None))
                    return
                async for raw in resp.aiter_lines():
                    if not raw or not raw.startswith("data:"):
                        continue
                    payload = raw[len("data:"):].strip()
                    if payload == "[DONE]":
                        break
                    now = time.perf_counter()
                    try:
                        obj = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    # Read before the empty-delta skip: the usage chunk carries
                    # an empty `choices` list.
                    usage = obj.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                        usage_tokens = int(usage["completion_tokens"])
                    choices = obj.get("choices") or []
                    delta = ""
                    if choices:
                        # A thinking model's reasoning arrives as
                        # `reasoning_content` (TND, SGLang; vLLM's newer name is
                        # `reasoning`) before any `content`. It is generated
                        # text too, so it counts, as in vLLM's bench client.
                        d = choices[0].get("delta") or {}
                        delta = (d.get("content") or d.get("reasoning_content")
                                 or d.get("reasoning") or "")
                    if delta == "":
                        continue
                    if first_t is None:
                        first_t = now
                    else:
                        gaps.append(now - last_t)
                    last_t = now
                    chunk_times.append(now)
                    n_content_chunks += 1
        except Exception as e:  # noqa: BLE001
            results.append((None, None, 0, f"{type(e).__name__}: {e}", [], None))
            return
        finally:
            inflight[0] -= 1
        if first_t is None:
            results.append((None, None, 0, "no content chunks", [], usage_tokens))
            return
        if usage_tokens is None:
            results.append((None, None, 0,
                            "server sent no usage.completion_tokens", [], None))
            return
        ttft = first_t - t_submit
        itl = float(np.mean(gaps)) if gaps else 0.0
        results.append((ttft, itl, n_content_chunks, True, chunk_times,
                        usage_tokens))

    async def drive():
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=1024)
        timeout = httpx.Timeout(args.timeout, connect=10.0)
        results: list = []
        inflight = [0]
        peak_inflight = [0]
        async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
            print("[continuous] warmup request...")
            wu_res: list = []
            await one_request(client, wu_res, [0])
            print(f"[continuous] warmup done ({wu_res[0][3] if wu_res else 'n/a'})")

            print(f"[continuous] streaming arrivals for {duration}s...")
            t_start = time.perf_counter()
            tasks = []
            n_submitted = 0
            while True:
                t_now = time.perf_counter()
                if t_now - t_start >= duration:
                    break
                tasks.append(asyncio.create_task(
                    one_request(client, results, inflight)))
                n_submitted += 1
                if inflight[0] > peak_inflight[0]:
                    peak_inflight[0] = inflight[0]
                # Inter-arrival gap.
                if args.arrival_fixed:
                    gap = 1.0 / rate if rate > 0 else 0.0
                else:
                    gap = float(rng.exponential(1.0 / rate)) if rate > 0 else 0.0
                if gap > 0:
                    await asyncio.sleep(gap)
            submit_wall = time.perf_counter() - t_start
            print(f"[continuous] submitted {n_submitted} requests in "
                  f"{submit_wall:.1f}s; draining in-flight...")
            # Drain: wait for all started requests to finish.
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            total_wall = time.perf_counter() - t_start
            return results, n_submitted, submit_wall, total_wall, peak_inflight[0]

    results, n_submitted, submit_wall, total_wall, peak_inflight = asyncio.run(drive())

    ttfts, itls, chunk_counts, errors = [], [], [], []
    usage_counts = []
    for rec in results:
        ttft, itl, n_chunks, ok = rec[0], rec[1], rec[2], rec[3]
        if ok is True:
            ttfts.append(ttft)
            itls.append(itl)
            chunk_counts.append(n_chunks)
            usage_counts.append(rec[5])
        else:
            errors.append(ok)

    completed = len(ttfts)
    # Server-reported tokens, not visible chunks — see the note on _body().
    total_completion_tokens = int(sum(usage_counts))
    total_content_chunks = int(sum(chunk_counts))
    # Sustained throughput over the submission window (the steady serving rate).
    sustained_tok_s = total_completion_tokens / submit_wall if submit_wall > 0 else 0.0
    achieved_req_s = completed / submit_wall if submit_wall > 0 else 0.0

    res = {
        "mode": "continuous",
        "host": args.host,
        "port": args.port,
        "arrival_rate": rate,
        "duration_s": duration,
        "submitted": n_submitted,
        "completed": completed,
        "errors": len(errors),
        "peak_inflight": peak_inflight,
        "input_len": n_input if n_input is not None else args.input_len,
        "output_len": args.output_len,
        "submit_wall_s": submit_wall,
        "total_wall_s": total_wall,
        "total_completion_tokens": total_completion_tokens,
        # Visible SSE text chunks. Kept for transparency: it is NOT a
        # token count and must never drive throughput.
        "total_content_chunks": total_content_chunks,
        "sustained_tok_s": sustained_tok_s,
        "achieved_req_s": achieved_req_s,
        "ttft_p50_ms": _pct(ttfts, 50) * 1000,
        "ttft_p99_ms": _pct(ttfts, 99) * 1000,
        "ttft_avg_ms": (float(np.mean(ttfts)) * 1000) if ttfts else 0.0,
        "itl_p50_ms": _pct(itls, 50) * 1000,
        "itl_p99_ms": _pct(itls, 99) * 1000,
        "itl_avg_ms": (float(np.mean(itls)) * 1000) if itls else 0.0,
    }
    if errors:
        res["error_samples"] = errors[:3]

    print(f"\n[continuous] submitted={n_submitted}  completed={completed}  "
          f"errors={len(errors)}  peak_inflight={peak_inflight}")
    print(f"[continuous] sustained_tok/s={sustained_tok_s:,.0f}  "
          f"achieved_req/s={achieved_req_s:.1f}  "
          f"(target {rate} req/s)  completion_tokens={total_completion_tokens}")
    print(f"[continuous] submit_wall={submit_wall:.1f}s  total_wall={total_wall:.1f}s")
    print(f"[continuous] TTFT  P50={res['ttft_p50_ms']:.1f}ms  "
          f"P99={res['ttft_p99_ms']:.1f}ms  avg={res['ttft_avg_ms']:.1f}ms")
    print(f"[continuous] ITL   P50={res['itl_p50_ms']:.2f}ms  "
          f"P99={res['itl_p99_ms']:.2f}ms  avg={res['itl_avg_ms']:.2f}ms")
    if errors:
        print(f"[continuous] error samples: {errors[:3]}")
    return res


# ---------------------------------------------------------------------------
# Summary block — line-oriented key=value so the next stage can grep it.


def print_summary(baseline_res, server_res, continuous_res=None):
    print(f"\n{'=' * 64}")
    print("  SUMMARY")
    print(f"{'=' * 64}")
    if baseline_res:
        print(f"baseline.gen_tok_s={baseline_res['gen_tok_s']:.1f}")
        print(f"baseline.gen_tok_s_actual={baseline_res['gen_tok_s_actual']:.1f}")
        print(f"baseline.wall_s={baseline_res['wall_s']:.4f}")
        print(f"baseline.num_prompts={baseline_res['num_prompts']}")
        print(f"baseline.input_len={baseline_res['input_len']}")
        print(f"baseline.output_len={baseline_res['output_len']}")
        print(f"baseline.peak_gpu_mb={baseline_res['peak_gpu_mb']:.0f}")
    if server_res:
        print(f"server.gen_tok_s={server_res['gen_tok_s']:.1f}")
        print(f"server.wall_s={server_res['wall_s']:.4f}")
        print(f"server.concurrency={server_res['concurrency']}")
        print(f"server.completed={server_res['completed']}")
        print(f"server.errors={server_res['errors']}")
        print(f"server.input_len={server_res['input_len']}")
        print(f"server.output_len={server_res['output_len']}")
        print(f"server.total_completion_tokens={server_res['total_completion_tokens']}")
        print(f"server.steady_tok_s={server_res.get('steady_tok_s', 0.0):.1f}")
        print(f"server.steady_window_s={server_res.get('steady_window_s', 0.0):.4f}")
        print(f"server.steady_tokens={server_res.get('steady_tokens', 0)}")
        print(f"server.itl_derived_tok_s={server_res.get('itl_derived_tok_s', 0.0):.1f}")
        print(f"server.ttft_p50_ms={server_res['ttft_p50_ms']:.2f}")
        print(f"server.ttft_p99_ms={server_res['ttft_p99_ms']:.2f}")
        print(f"server.itl_p50_ms={server_res['itl_p50_ms']:.3f}")
        print(f"server.itl_p99_ms={server_res['itl_p99_ms']:.3f}")
    if continuous_res:
        print(f"continuous.arrival_rate={continuous_res['arrival_rate']:.1f}")
        print(f"continuous.duration_s={continuous_res['duration_s']:.1f}")
        print(f"continuous.submitted={continuous_res['submitted']}")
        print(f"continuous.completed={continuous_res['completed']}")
        print(f"continuous.errors={continuous_res['errors']}")
        print(f"continuous.peak_inflight={continuous_res['peak_inflight']}")
        print(f"continuous.sustained_tok_s={continuous_res['sustained_tok_s']:.1f}")
        print(f"continuous.achieved_req_s={continuous_res['achieved_req_s']:.2f}")
        print(f"continuous.total_completion_tokens={continuous_res['total_completion_tokens']}")
        print(f"continuous.submit_wall_s={continuous_res['submit_wall_s']:.4f}")
        print(f"continuous.total_wall_s={continuous_res['total_wall_s']:.4f}")
        print(f"continuous.ttft_p50_ms={continuous_res['ttft_p50_ms']:.2f}")
        print(f"continuous.ttft_p99_ms={continuous_res['ttft_p99_ms']:.2f}")
        print(f"continuous.itl_p50_ms={continuous_res['itl_p50_ms']:.3f}")
        print(f"continuous.itl_p99_ms={continuous_res['itl_p99_ms']:.3f}")
    if baseline_res and server_res:
        b = baseline_res["gen_tok_s"]
        s = server_res["gen_tok_s"]
        ratio = (s / b) if b > 0 else 0.0
        print(f"comparison.server_over_baseline={ratio:.3f}")
        print(f"comparison.note=server={s:.0f} tok/s vs baseline={b:.0f} tok/s "
              f"({ratio:.2f}x)")
    print(f"{'=' * 64}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="TND C++ OpenAI generation-server perf benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode",
                        choices=["baseline", "server", "both", "continuous"],
                        default="server",
                        help="baseline: in-process engine; server: burst HTTP "
                             "against an already-running server; both: baseline "
                             "then server; continuous: sustained ~Poisson arrival "
                             "stream against a running server (exposes prefill "
                             "stalls under realistic load).")
    parser.add_argument("--model", type=str,
                        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="HF model id (must match the running server's model).")
    parser.add_argument("--concurrency", type=int, default=32,
                        help="Simultaneous server requests / baseline batch cap.")
    parser.add_argument("--num-prompts", type=int, default=32,
                        help="Baseline batch size (uniform prompts).")
    parser.add_argument("--input-len", type=int, default=128,
                        help="Target prompt length in tokens.")
    parser.add_argument("--output-len", type=int, default=64,
                        help="Max output tokens per request (greedy).")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="Server bind host (server/both mode).")
    parser.add_argument("--port", type=int, default=8000,
                        help="Server bind port (server/both mode).")
    parser.add_argument("--timeout", type=float, default=300.0,
                        help="Per-request HTTP read timeout (seconds).")
    parser.add_argument("--ignore-eos", action="store_true",
                        help="Bench-only: send ignore_eos=true so the server "
                             "decodes the full --output-len regardless of EOS "
                             "(clean full-length parity vs the baseline).")
    parser.add_argument("--min-tokens", type=int, default=0,
                        help="Bench-only: send min_tokens=N so the server keeps "
                             "decoding past EOS until N tokens (full-length "
                             "parity for servers whose chat path ignores "
                             "ignore_eos, e.g. TRT-LLM trtllm-serve).")
    parser.add_argument("--arrival-rate", type=float, default=20.0,
                        help="continuous mode: target arrivals per second.")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="continuous mode: submission window in seconds.")
    parser.add_argument("--arrival-fixed", action="store_true",
                        help="continuous mode: deterministic 1/R spacing instead "
                             "of exponential (Poisson) inter-arrival gaps.")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional JSON results path.")
    args = parser.parse_args(argv)

    baseline_res = None
    server_res = None
    continuous_res = None

    if args.mode in ("baseline", "both"):
        import torch
        if not getattr(torch.cuda, "is_available", lambda: False)():
            print("Skipping baseline: requires NVIDIA CUDA GPU environment")
        else:
            baseline_res = run_baseline(args)

    if args.mode in ("server", "both"):
        server_res = run_server(args)

    if args.mode == "continuous":
        continuous_res = run_server_continuous(args)

    print_summary(baseline_res, server_res, continuous_res)

    if args.output:
        with open(args.output, "w") as f:
            json.dump({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "model": args.model,
                "mode": args.mode,
                "baseline": baseline_res,
                "server": server_res,
                "continuous": continuous_res,
            }, f, indent=2)
        print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()

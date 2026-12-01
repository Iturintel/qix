# Benchmarks

Two scripts and the results of our latest runs.

| file | what it does |
|---|---|
| `bench_generation_server.py` | Load test for any OpenAI-compatible server (qix, vLLM, SGLang): concurrent streaming chat requests, then output tokens/s, TTFT and ITL. Standard library only |
| `plot_results.py` | One image per result file: output tokens/s, requests/s, TTFT and ITL against concurrency, one line per engine. Needs matplotlib |
| `results/*.json` | Our latest runs, each with every engine on the same node in the same run |

## Measure a server

Start the server, then run the load from a second shell:

```bash
tnd-serve --model Qwen/Qwen2.5-7B-Instruct          # or vLLM / SGLang on the same port
python3 benchmarks/bench_generation_server.py --mode server \
    --model Qwen/Qwen2.5-7B-Instruct --port 8000 \
    --concurrency 64 --input-len 1024 --output-len 256 --output run-c64.json
```

- `--mode continuous --arrival-rate R --duration S` sends a Poisson stream instead of one burst. It shows prefill
  stalls that a burst hides.
- Measure at least four concurrencies (for example 16, 64, 128, 256). One concurrency is a point, not a curve.
- Compare engines on the same node, one after the other. Numbers from two machines are two experiments.

## Plot

```bash
python3 benchmarks/plot_results.py                  # every file in benchmarks/results/
python3 benchmarks/plot_results.py my-run.json --out-dir plots/
```

## Results

| file | model, GPUs | workload | summary |
|---|---|---|---|
| `results/2026-12-01-deepseek-v4-flash-4xb300-agent-sessions.json` | DeepSeek-V4-Flash, 4x B300 | growing coding-agent sessions, prompt p50 ~210k tokens | c256: qix 3,367 output tok/s against SGLang 3,008 and vLLM 2,679. c512: qix 2,324 against SGLang 4,130: each rank's KV pool holds about 88 of its 128 sessions. A fix is being measured |
| `results/2026-11-28-qwen3-30b-a3b-1xh200-agent-sessions.json` | Qwen3-30B-A3B, 1x H200 | growing coding-agent sessions, prompt p50 ~15k tokens | qix completes the most requests at every concurrency: +13 % output tok/s over SGLang at c32, +104 % at c64, +60 % at c128, +20 % at c256, with the lowest ITL p99 |
| `results/2026-11-25-qwen2.5-7b-1xh200-sweep.json` | Qwen2.5-7B-Instruct, 1x H200 | ~1,100 tokens in, 256 out | qix trails in throughput (c256: 5,332 output tok/s against vLLM 6,582) and leads on TTFT p50 from c64 up (c256: 0.99 s against 3.4-3.7 s) |

Every number is copied from the run as published. Losses stay in the table: each one names what is being fixed.

### Result file schema

```json
{
  "run_id": "…", "date": "YYYY-MM-DD", "model": "org/name", "gpus": "4x NVIDIA B300",
  "workload": "what the clients sent",
  "engines": {
    "tnd":  [{"concurrency": 64, "completed": 512, "errors": 0, "gen_tok_s": 4212.4, "req_s": 16.454,
              "ttft_p50_ms": 324.2, "ttft_p99_ms": 2215.1, "itl_p50_ms": 7.7, "itl_p99_ms": 37.94}],
    "vllm": [ … ], "sglang": [ … ]
  },
  "note": "one line on what the run shows"
}
```

A record can carry more fields (`tpm_node`, `cache_hit` for session workloads); `plot_results.py` draws the six
above.

"""GPU time of one V4 context-chunk step, by region -- TND_V4_CHUNK_PROFILE=N.

WHY THIS EXISTS. The 7,500 plan (V4 SWE-bench at 7,500 tok/s per
GPU) sets one gate per phase in milliseconds of one 2,048-row context
chunk: attention <= 12 ms, GEMMs <= 16 ms, mHC <= 6 ms, copies and small ops
<= 15 ms. The only breakdown so far (203 ms per chunk, 2026-10-13) came from a
one-off profiler run on a node; nothing in the tree could repeat it. This module
repeats it inside the server, on the chunks the server really runs.

WHAT IT DOES. When armed, the V4 runner wraps the next qualifying step in
`torch.profiler` (CUDA activity only), reads every device kernel, and charges
each kernel to one region by its name:

    attention    sparse attention (Triton `_attn_2src_kernel`, FlashMLA, gather/combine)
    gemm         dense linears (cuBLAS/cuBLASLt `nvjet`, CUTLASS, TND's FP8 GEMM + act-quant)
    moe          routed and shared experts, router gate (TND MoE kernels, FlashInfer MoE)
    mhc          hyper-connections (`_hc_*`, Sinkhorn)
    compressor   CSA/HCA compressor feed and finish
    indexer      lightning indexer scores, lists, top-k
    copy         memcpy/memset and aten copy/cat kernels
    elementwise  the other aten kernels (elementwise, reductions, index/scatter)
    nccl         the TP / EP collectives (`ncclDevKernel_*`)
    other        anything no rule names; the JSON lists them by name

A Triton kernel is named by its Python function, so the region comes from the
file that defines it (`FILE_REGION`, `KERNEL_REGION`). Library kernels are matched
by `LIBRARY_PATTERNS`, in order. The step then prints one line per profile and one
JSON line, and writes the JSON to `TND_V4_CHUNK_PROFILE_DIR` when that is set.

A QUALIFYING STEP has a context row (first position > 0, chunk 2+ of a prompt)
that starts at or after TND_V4_CHUNK_PROFILE_MIN_START and has at least
TND_V4_CHUNK_PROFILE_MIN_ROWS rows. The first TND_V4_CHUNK_PROFILE_SKIP such
steps are skipped, so JIT compiles and lazy graph captures are not timed. A step
under CUDA graph capture is never profiled. The step may also carry prompts and
decode rows (a loaded server mixes them); the record says how many, so a
single-request probe gives the clean chunk.

CALL SITES. TND_V4_CHUNK_PROFILE_STACK=1 (TND_V4_DECODE_PROFILE_STACK=1 for decode)
prints one more line per profile, `[<tag>_SITES]`, with the GPU time of every
(region, tnd source line, op): the source line is the innermost line inside the
tnd package that launched the kernel, or the `def` line of its function when an
operator or index (`a + b`, `x[i] = y`) launched it (`call_stacks`). It turns on
the CPU profiler and the Python tracer for the whole step, so that step's wall_ms
is slower and not comparable with a run without it; off by default.

COST. Off (the default): one attribute check per mixed step. Armed: one host read
of the rows' first positions per mixed step until the last profile is taken, and
one profiled step per profile (two device syncs and the profiler's own cost).

DECODE STEPS. TND_V4_DECODE_PROFILE=N does the same for the pure-decode step
(`_decode_step`): a step of at least TND_V4_DECODE_PROFILE_MIN_ROWS rows (default
4) whose longest sequence is at least TND_V4_DECODE_PROFILE_MIN_START tokens
(default 8192), after skipping TND_V4_DECODE_PROFILE_SKIP such steps (default
20). The runner never profiles a decode step that would capture a selecting
graph (`_decode_would_capture`): those are captured lazily, on first use.

Env:
    TND_V4_CHUNK_PROFILE=N              number of steps to profile (default 0 = off)
    TND_V4_CHUNK_PROFILE_MIN_START=P    least start position of the context row (default 8192)
    TND_V4_CHUNK_PROFILE_MIN_ROWS=R     least rows of the context row (default 2048)
    TND_V4_CHUNK_PROFILE_SKIP=K         qualifying steps to skip first (default 2)
    TND_V4_CHUNK_PROFILE_DIR=path       also write one JSON file per profile here
    TND_V4_CHUNK_PROFILE_STACK=1        also attribute each kernel to its tnd source line
    TND_V4_CHUNK_PROFILE_STACK_FIRST=N  with _STACK: stacks on the first N profiles only (default 0 = all)
    TND_V4_CHUNK_PROFILE_MAX_START=P    a context row starting past P does not qualify (default 0 = no bound)
    TND_V4_CHUNK_PROFILE_CPU=1          a profile without stacks records CPU ops and regions too
    TND_V4_CHUNK_PROFILE_MIN_SEGMENTS=K a qualifying step carries at least K multi-token rows
    TND_V4_CHUNK_PROFILE_TRACE=1        with _DIR: also write the profile's chrome trace
    TND_V4_DECODE_PROFILE[_MIN_START|_MIN_ROWS|_SKIP|_DIR|_STACK]  the decode-step form

The classifier and the summary are torch-free and run on any host
(tests/test_v4_chunk_profile.py).
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import time
from collections.abc import Callable, Iterable


__all__ = ["REGIONS", "classify", "summarise", "summarise_sites", "call_stacks", "format_line",
           "ChunkProfiler", "CHUNK_PROFILE", "DECODE_PROFILE"]

REGIONS = ("attention", "gemm", "moe", "mhc", "compressor", "indexer", "copy", "elementwise", "nccl",
           "other")

# Triton kernels: the region of every kernel a file defines. A file that mixes
# regions is None here and names its kernels in KERNEL_REGION.
FILE_REGION = {
    "v4_sparse_attn_split.py": "attention",
    "v4_sparse_attn_fused.py": "attention",
    "v4_flashmla_prefill.py": "attention",
    "v4_fi_sparse_decode.py": "attention",   # _table_kernel: the FlashInfer index table
    "v4_fp8_linear.py": "gemm",
    "v4_grouped_moe.py": "moe",
    "v4_grouped_moe_tiled.py": "moe",
    "v4_moe_mx4.py": "moe",
    "v4_mxfp4_gemm.py": "moe",
    "v4_mhc_fused.py": "mhc",
    "v4_sinkhorn.py": "mhc",
    "v4_compress_prefill.py": "compressor",
    "v4_window_plan.py": "copy",            # _window_plan_kernel: the decode step's slot/plane map (was ~28 torch index ops)
    "v4_index_lists.py": "indexer",
    "v4_index_prefill.py": "indexer",
    "v4_index_score.py": "indexer",
    "v4_index_score_tc.py": "indexer",       # _mx4_pack_kernel: rows -> MXFP4 for the tcgen05 score
    "v4_index_dg.py": "indexer",             # the DeepGEMM decode score's MXFP4 key + query packs
    "v4_decode_fused.py": None,
}
KERNEL_REGION = {
    "_compressor_step_kernel": "compressor",
    "_rms_weighted_kernel": "elementwise",
    "_rms_weighted_mx_kernel": "elementwise",     # the q norm with its FP8 operand (row M3)
    "_heads_rope_kernel": "elementwise",
    "_heads_rope_tail_kernel": "elementwise",
    "_heads_rope_tiled_kernel": "elementwise",
    # TND_V4_WO_A=deepgemm: the de-rotation writing FP8 for wo_a (plan P2)
    "_heads_rope_fp8_dg_kernel": "elementwise",
    "_heads_rope_fp8_dg_tiled_kernel": "elementwise",
    "_norm_rope_write_kernel": "elementwise",
    "_gate_select_kernel": "moe",
    "_route_prep_kernel": "moe",              # DEC-1 R3: expert ids + sentinel fold
    "_swiglu_kernel": "moe",
    "_mx4_gather_swiglu_kernel": "moe",
    "_mx4_gather_swiglu_quant_kernel": "moe",  # fusion 1/5: SwiGLU + the w2 act-quant
    "_mx4_gather_wsum_kernel": "moe",
}

# Library kernels, first match wins. nccl first: `ncclDevKernel_ReduceScatter`
# matched elementwise's "Reduce" and `AllGather` fell to "other", so the
# 2026-10-27 served profiles counted ~8 ms of collectives as elementwise glue.
# MoE before gemm: FlashInfer's CUTLASS MoE GEMMs carry both words. copy before
# elementwise: aten's copy runs inside `elementwise_kernel<..., direct_copy_kernel_cuda ...>`.
LIBRARY_PATTERNS = (
    ("nccl", re.compile(r"ncclDevKernel|ncclKernel|nccl[A-Z]")),
    ("attention", re.compile(r"sparse_attn_fwd|flashmla|FlashMLA|flash_fwd|fmha")),
    ("moe", re.compile(r"[Mm]oe|MoE|bmm_|[Rr]outing|finalizeKernel|expandInputRows")),
    # DeepGEMM's indexer score (`v4_index_dg`): `sm100_fp8_paged_mqa_logits`, its schedule
    # `paged_mqa_logits_metadata`; before gemm, which "deep_gemm::" would match
    # TND's CUDA indexer query (`csrc/models/v4_index_query.cu`), before elementwise's "index"
    ("indexer", re.compile(r"[Tt]op[Kk]|topk|radixSort|bitonic|mqa_logits|tnd::.*index_query_kernel")),
    ("gemm", re.compile(r"gemm|Gemm|GEMM|nvjet|cutlass|xmma|cublas|Kernel2|scaled_mm|splitK")),
    ("copy", re.compile(r"[Mm]emcpy|[Mm]emset|copy|Copy|CatArrayBatched")),
    # `heads_rope_fp8_dg_kernel` (csrc/models/v4_heads_rope.cu) matches nothing else
    ("elementwise", re.compile(
        r"elementwise|[Rr]educe|vectorized|unrolled|index|scatter|gather|where|fill|arange|"
        r"softmax|norm|at::native|heads_rope")),
)

# record_function spans (TND_V4_REGIONS=1) appear on the GPU timeline as events
# too; they are not kernels.
_MARKER_PREFIXES = ("attn: ", "moe: ", "prefill: ", "hc_pre", "hc_post")
_MARKER_NAMES = ("plan", "head")


def _kernels_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent / "kernels"


def triton_kernel_regions(kernels_dir: pathlib.Path | None = None) -> dict[str, str]:
    """Every `@triton.jit` / `@triton.autotune` / `@gluon.jit` function of the files in
    FILE_REGION, mapped to its region. Parsed with `ast`, nothing is imported. Without
    `gluon.jit`, the tcgen05 decode score (`_score_decode_tc_kernel`) fell to "other":
    0.375 ms of the 4-row step's indexer on 2026-11-21 (B200)."""
    kernels_dir = kernels_dir or _kernels_dir()
    out: dict[str, str] = {}
    for fname, region in FILE_REGION.items():
        path = kernels_dir / fname
        if not path.is_file():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any(ast.unparse(d).startswith(("triton.jit", "triton.autotune", "triton.heuristics",
                                                  "gluon.jit"))
                       for d in node.decorator_list):
                continue
            r = KERNEL_REGION.get(node.name, region)
            if r is not None:
                out[node.name] = r
    return out


def is_marker(name: str) -> bool:
    return name in _MARKER_NAMES or name.startswith(_MARKER_PREFIXES)


def classify(name: str, triton: dict[str, str]) -> str:
    if name in triton:
        return triton[name]
    for region, pat in LIBRARY_PATTERNS:
        if pat.search(name):
            return region
    return "other"


def summarise(events: Iterable[tuple[str, int]], triton: dict[str, str], top: int = 20) -> dict:
    """`events`: (kernel name, duration in ns) per device kernel. Returns ms and
    launch count per region (every region present, in REGIONS order), the total,
    the top kernels by time, and the names that fell to "other"."""
    regions = {r: {"ms": 0.0, "calls": 0} for r in REGIONS}
    by_name: dict[str, list] = {}
    for name, ns in events:
        if is_marker(name):
            continue
        r = classify(name, triton)
        ms = ns / 1e6
        regions[r]["ms"] += ms
        regions[r]["calls"] += 1
        e = by_name.setdefault(name, [r, 0, 0.0])
        e[1] += 1
        e[2] += ms
    for v in regions.values():
        v["ms"] = round(v["ms"], 3)
    ranked = sorted(by_name.items(), key=lambda kv: -kv[1][2])
    return {
        "device_ms": round(sum(v["ms"] for v in regions.values()), 3),
        "kernels": sum(v["calls"] for v in regions.values()),
        "regions": regions,
        "top": [{"kernel": k[:160], "region": r, "calls": n, "ms": round(ms, 3)}
                for k, (r, n, ms) in ranked[:top]],
        "other_names": sorted(k[:160] for k, (r, _n, _ms) in by_name.items() if r == "other"),
    }


NO_TND_FRAME = "<no tnd frame>"

# torch's frame form: "/any/prefix/tnd/models/x.py(812): fn". Built-in frames
# ("<built-in method to of Tensor object at 0x...>") do not match.
_FRAME = re.compile(r"^(?P<path>.*)\((?P<line>\d+)\): (?P<fn>.*)$")


def _tnd_site(frame: str) -> str | None:
    """"tnd/models/x.py:812 fn" when `frame` is a line inside the tnd package, else None."""
    m = _FRAME.match(frame)
    if m is None:
        return None
    path = m["path"]
    if not path.startswith("tnd/"):
        # the last "/tnd/": a checkout directory named tnd above the package
        # must not become part of the site.
        i = path.rfind("/tnd/")
        if i < 0:
            return None
        path = path[i + 1:]
    return f"{path}:{m['line']} {m['fn']}"


def summarise_sites(records: Iterable[tuple[str, list[str], list[tuple[str, float]]]],
                    triton: dict[str, str], top: int = 40) -> dict:
    """GPU time per call site. `records`: one (op name, Python stack innermost
    first, [(kernel name, duration in us)]) per torch op that launched device
    kernels. A kernel's site is the first frame of its op's stack inside the tnd
    package ("tnd/models/x.py:812 fn"), or NO_TND_FRAME.

    Returns the `top` (region, site, op) entries by time, and `by_region`: ms and
    kernels per region over every kernel, the ones below `top` included. Compare
    `by_region` with the main summary's regions to see how much time has a site: a
    kernel launched outside any torch op or record_function (a bare Triton launch)
    has no op, so it is in no record."""
    agg: dict[tuple[str, str, str, str], list] = {}
    by_region: dict[str, list] = {}
    for rec in records:
        # A record may carry a fourth element, the op's input shapes (P6 of
        # plan-2026-10-26: when the stack has no tnd frame, as on the serve
        # loop's driver thread, the shapes of a copy or a fill still say which
        # tensor it was). Older callers pass three.
        op, stack, kernels = rec[0], rec[1], rec[2]
        shapes = _shapes_key(rec[3]) if len(rec) > 3 else ""
        site = next((s for s in map(_tnd_site, stack) if s is not None), NO_TND_FRAME)
        for name, us in kernels:
            if is_marker(name):
                continue
            region = classify(name, triton)
            ms = us / 1e3
            e = agg.setdefault((region, site, op, shapes), [0, 0.0])
            e[0] += 1
            e[1] += ms
            r = by_region.setdefault(region, [0, 0.0])
            r[0] += 1
            r[1] += ms
    ranked = sorted(agg.items(), key=lambda kv: (-kv[1][1], kv[0]))
    return {
        "sites": [dict({"region": r, "site": s, "op": op, "calls": n, "ms": round(ms, 3)},
                       **({"shapes": sh} if sh else {}))
                  for (r, s, op, sh), (n, ms) in ranked[:top]],
        "by_region": {r: {"ms": round(by_region[r][1], 3), "calls": by_region[r][0]}
                      for r in REGIONS if r in by_region},
    }


def _shapes_key(shapes) -> str:
    """``[[8192, 4096], [], [2048, 512]]`` -> ``"8192x4096 | - | 2048x512"``: the
    op's input shapes as one short string (torch's `input_shapes`, one list per
    argument; a scalar or a non-tensor is ``-``)."""
    if not shapes:
        return ""
    parts = []
    for sh in shapes:
        parts.append("x".join(str(int(d)) for d in sh) if sh else "-")
    return " | ".join(parts)


def _frame(state) -> str:
    return f"{state.file_name}({state.line_number}): {state.function_name}"


def call_stacks(roots, wanted: set[int] | None = None) -> dict[int, list[str]]:
    """The Python stack of each torch op of a `with_stack=True` profile, innermost
    frame first, in torch's frame form, keyed by the op's correlation id (the `id`
    of its FunctionEvent). `roots`: `kineto_results.experimental_event_tree()`.
    `wanted`: the ids to keep (default all).

    Each frame is the caller side of one Python call event, so its line is the line
    that made the call: the exact `.to()` or `torch.cat` line. An op run by an
    operator or by indexing (`a + b`, `x[i] = y`) makes no call the Python tracer
    sees; its innermost frame is then the `def` line of the function it runs in.

    Not FunctionEvent.stack: in torch 2.14 that list is empty unless the profiler
    runs with `_ExperimentalConfig(verbose=True)`, and even then each frame carries
    the called function's `def` line, never the line of the call."""
    from torch._C._profiler import _EventType

    py_calls = (_EventType.PyCall, _EventType.PyCCall)
    out: dict[int, list[str]] = {}
    todo = list(roots)
    while todo:
        node = todo.pop()
        todo.extend(node.children)
        if node.tag != _EventType.TorchOp or (wanted is not None and node.correlation_id not in wanted):
            continue
        frames: list[str] = []
        p = node.parent
        while p is not None:
            if p.tag in py_calls:
                if not frames and p.tag == _EventType.PyCall:
                    # the op ran straight from this function's bytecode
                    frames.append(_frame(p.extra_fields.callsite))
                frames.append(_frame(p.extra_fields.caller))
            p = p.parent
        out[node.correlation_id] = frames
    return out


def format_line(summary: dict, step: dict, tag: str = "TND_V4_CHUNK_PROFILE") -> str:
    regions = " | ".join(f"{r} {v['ms']:.1f} ms ({v['calls']})"
                         for r, v in summary["regions"].items() if v["calls"])
    ctx = ",".join(f"{s}+{n}" for s, n in step["context_rows"])
    longest = f" max_seq_len={step['max_seq_len']}" if "max_seq_len" in step else ""
    return (f"[{tag}] profile={step['profile']} context_rows={ctx} "
            f"prompts={step['prompts']} decode_rows={step['decode_rows']}{longest} "
            f"wall_ms={step['wall_ms']:.1f} device_ms={summary['device_ms']:.1f} "
            f"kernels={summary['kernels']} | {regions}")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if raw.strip() == "":
        return default
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}") from None
    if v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return v


class ChunkProfiler:
    """Arms from env; profiles up to `count` qualifying steps, then disarms."""

    def __init__(self, count: int = 0, min_start: int = 8192, min_rows: int = 2048,
                 skip: int = 2, out_dir: str = "", tag: str = "TND_V4_CHUNK_PROFILE",
                 stack: bool = False, trace: bool = False, stack_first: int = 0,
                 max_start: int = 0, cpu: bool = False, min_segments: int = 0):
        self.tag = tag
        # the step carries at least this many multi-token rows (the q_nc shape: 5-7),
        # so a start-up step of one chunk does not take a profile
        self.min_segments = int(min_segments)
        # CPU ops and record_function regions (TND_V4_REGIONS=1) without the Python
        # tracer: the host time of each region at a few us per op
        self.cpu = bool(cpu)
        # a context row past this start does not qualify (0 = no bound): the q_nc
        # shape (rows from 1 to a few thousand) without the start-up probe's deep chunks
        self.max_start = int(max_start)
        self.trace = bool(trace)
        # with `stack`: only the first `stack_first` profiles carry stacks (0 = all), so
        # the later ones time the step without the Python tracer's host cost
        self.stack_first = int(stack_first)
        self.remaining = int(count)
        self.min_start = int(min_start)
        self.min_rows = int(min_rows)
        self.skip = int(skip)
        self.out_dir = out_dir
        self.stack = bool(stack)
        self.taken = 0
        self._triton: dict[str, str] | None = None

    @classmethod
    def from_env(cls, env: str = "TND_V4_CHUNK_PROFILE", min_start: int = 8192,
                 min_rows: int = 2048, skip: int = 2) -> "ChunkProfiler":
        return cls(count=_env_int(env, 0),
                   min_start=_env_int(f"{env}_MIN_START", min_start),
                   min_rows=_env_int(f"{env}_MIN_ROWS", min_rows),
                   skip=_env_int(f"{env}_SKIP", skip),
                   out_dir=os.environ.get(f"{env}_DIR", ""), tag=env,
                   stack=os.environ.get(f"{env}_STACK", "").strip() == "1",
                   trace=os.environ.get(f"{env}_TRACE", "").strip() == "1",
                   stack_first=_env_int(f"{env}_STACK_FIRST", 0),
                   max_start=_env_int(f"{env}_MAX_START", 0),
                   cpu=os.environ.get(f"{env}_CPU", "").strip() == "1",
                   min_segments=_env_int(f"{env}_MIN_SEGMENTS", 0))

    @property
    def armed(self) -> bool:
        return self.remaining > 0

    def step_info(self, lens: list[int], firsts: list[int]) -> dict | None:
        """The step's composition when it qualifies, else None. `lens` and
        `firsts`: rows per sequence and each sequence's first position."""
        context = [(int(p), int(n)) for n, p in zip(lens, firsts) if n > 1 and p > 0]
        if self.min_segments and sum(1 for n in lens if n > 1) < self.min_segments:
            return None
        if not any(p >= self.min_start and n >= self.min_rows
                   and (not self.max_start or p <= self.max_start) for p, n in context):
            return None
        if self.skip > 0:
            self.skip -= 1
            return None
        return {"context_rows": context,
                "prompts": sum(1 for n, p in zip(lens, firsts) if n > 1 and p == 0),
                "decode_rows": sum(1 for n in lens if n == 1)}

    def decode_info(self, rows: int, max_seq_len: int) -> dict | None:
        """A pure-decode step's composition when it qualifies, else None."""
        if rows < self.min_rows or max_seq_len < self.min_start:
            return None
        if self.skip > 0:
            self.skip -= 1
            return None
        return {"context_rows": [], "prompts": 0, "decode_rows": int(rows),
                "max_seq_len": int(max_seq_len)}

    def run(self, fn: Callable[[], object], step: dict):
        """Run `fn` (the step's forward) under the profiler; log and return its output."""
        import torch
        from torch.profiler import ProfilerActivity, profile

        if torch.cuda.is_current_stream_capturing():
            return fn()
        self.remaining -= 1
        self.taken += 1
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        stack = self.stack and (self.stack_first == 0 or self.taken <= self.stack_first)
        if stack:
            # CPU ops plus the Python tracer: every kernel gets its launching op
            # and that op's Python stack (`_print_sites`).
            prof_ctx = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                               with_stack=True, record_shapes=True)
        elif self.cpu:
            prof_ctx = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        else:
            prof_ctx = profile(activities=[ProfilerActivity.CUDA])
        with prof_ctx as prof:
            out = fn()
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1e3
        events = [(e.name(), e.duration_ns()) for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA]
        if self._triton is None:
            self._triton = triton_kernel_regions()
        summary = summarise(events, self._triton)
        record = dict(step, profile=self.taken, wall_ms=round(wall_ms, 3), stacks=stack,
                      device=torch.cuda.get_device_name(), **summary)
        # print, like TND_STEP_PROFILE: the line must reach the server log at
        # any logging level.
        print(format_line(summary, record, self.tag), flush=True)
        print(f"[{self.tag}_JSON] " + json.dumps(record, separators=(",", ":")), flush=True)
        if self.out_dir:
            path = pathlib.Path(self.out_dir)
            path.mkdir(parents=True, exist_ok=True)
            stem = self.tag.lower().removeprefix("tnd_")     # v4_chunk_profile, v4_decode_profile
            (path / f"{stem}_{os.getpid()}_{self.taken}.json").write_text(
                json.dumps(record, indent=1), encoding="utf-8")
        if stack:
            self._print_sites(prof)
        if self.trace and self.out_dir:
            # the whole profile (kernels; with stacks also CPU ops and Python calls)
            # for offline attribution of each kernel and each GPU gap to its source
            stem = self.tag.lower().removeprefix("tnd_")
            prof.export_chrome_trace(str(pathlib.Path(self.out_dir)
                                         / f"{stem}_trace_{os.getpid()}_{self.taken}.json"))
        return out

    def _print_sites(self, prof) -> None:
        """The `_STACK` line: GPU time per (region, tnd source line, op). A failure
        here prints one error line and returns, so the step keeps its output."""
        try:
            # FunctionEvent.kernels: the device kernels and memcpy/memset an op
            # launched, duration in us (torch/autograd/profiler_util.py:Kernel).
            owners = [e for e in prof.events() if e.kernels]
            stacks = call_stacks(prof.profiler.kineto_results.experimental_event_tree(),
                                 {e.id for e in owners})
            records = [(e.name, stacks.get(e.id) or list(e.stack or []),
                        [(k.name, k.duration) for k in e.kernels],
                        list(getattr(e, "input_shapes", None) or [])) for e in owners]
            sites = {"profile": self.taken, **summarise_sites(records, self._triton or {})}
            print(f"[{self.tag}_SITES] " + json.dumps(sites, separators=(",", ":")), flush=True)
            if self.out_dir:
                path = pathlib.Path(self.out_dir)
                path.mkdir(parents=True, exist_ok=True)
                stem = self.tag.lower().removeprefix("tnd_")
                (path / f"{stem}_sites_{os.getpid()}_{self.taken}.json").write_text(
                    json.dumps(sites, indent=1), encoding="utf-8")
        except Exception as exc:
            print(f"[{self.tag}_SITES] error: {type(exc).__name__}: {exc}", flush=True)


CHUNK_PROFILE = ChunkProfiler.from_env()
DECODE_PROFILE = ChunkProfiler.from_env("TND_V4_DECODE_PROFILE", min_start=8192, min_rows=4, skip=20)

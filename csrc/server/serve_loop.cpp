// Single-driver continuous-batching ServeLoop implementation.

#include "csrc/server/serve_loop.h"
#include "csrc/server/log_tags.h"
#include "csrc/server/ep_row_shape.h"
#include "csrc/plugin_host/events.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tnd {
namespace server {

namespace {
std::atomic<int64_t> g_served_steps{0};
}  // namespace

int64_t served_step_count() { return g_served_steps.load(std::memory_order_relaxed); }

// ---------------------------------------------------------------------------
// TND_SERVE_PROFILE step-decomposition profiler.
//
// Env-gated (TND_SERVE_PROFILE=1). When unset, the only cost is one
// thread-local bool read per step (the `enabled` check) — no clocks, no
// accumulation, no branches into the timing path. Decomposes step_once() into
// (a) step_raw  — engine fold + schedule + assemble,
// (b) forward   — the whole Python forward+sample bridge crossing,
// (c) detok     — the per-output IncrementalDetokenizer::push + sink fan-out,
// (d) total     — wall of the whole step.
// "other" = total - (step_raw + forward + detok). Steady-state means we drop
// the first `kWarmup` profiled steps before accumulating, so prefill-heavy and
// graph-capture steps do not pollute the decode-steady averages. Averages are
// printed every `kPrintEvery` profiled steps and once on stop().
// ---------------------------------------------------------------------------
namespace {

struct StepProfiler {
  bool enabled = false;
  uint64_t total_steps = 0; // every profiled step (pre-warmup included)
  uint64_t n = 0;           // counted (post-warmup) steps
  uint64_t ns_step_raw = 0;
  uint64_t ns_forward = 0;
  uint64_t ns_detok = 0;
  uint64_t ns_total = 0;
  static constexpr uint64_t kWarmup = 20;
  static constexpr uint64_t kPrintEvery = 100;

  StepProfiler() {
    const char *e = std::getenv("TND_SERVE_PROFILE");
    enabled = (e != nullptr && e[0] == '1');
  }

  void print() const {
    if (n == 0)
      return;
    const double inv = 1.0 / static_cast<double>(n);
    const double raw = ns_step_raw * inv / 1000.0;
    const double fwd = ns_forward * inv / 1000.0;
    const double det = ns_detok * inv / 1000.0;
    const double tot = ns_total * inv / 1000.0;
    const double other = tot - raw - fwd - det;
    std::fprintf(stderr,
                 "[TND_SERVE_PROFILE] steps=%llu  step_raw=%.1fus  "
                 "forward_fn=%.1fus  detok+fanout=%.1fus  other=%.1fus  "
                 "total=%.1fus\n",
                 static_cast<unsigned long long>(n), raw, fwd, det, other, tot);
    std::fflush(stderr);
  }
};

// now_ns() comes from engine_metrics_page.h — the same steady_clock definition
// this file used to declare locally, now shared so the profilers and the metric
// anchors cannot drift onto different clocks.

// One profiler per driver (the loop is single-driver-thread); static-local so
// it is zero-cost to default-construct and survives for process lifetime.
StepProfiler &profiler() {
  static StepProfiler p;
  return p;
}

// ---------------------------------------------------------------------------
// TND_TTFT_PROFILE — per-request admission/first-token timeline profiler.
//
// Env-gated (TND_TTFT_PROFILE=1). Records, per request:
//   submitted_ns  — when submit() enqueued it (HTTP worker thread)
//   admitted_ns   — when admit_pending() called add_request_raw (driver thread)
//   admit_step    — the driver step index at which it was admitted
//   first_tok_ns  — when its first non-empty delta was fanned out to the sink
//   first_tok_step— the driver step index at which the first delta emitged
// Also records the first prefill step's num_scheduled (how many requests share
// the very first prefill batch). On stop() it prints a per-request table plus
// an admission histogram (admit_step -> count) and a first-token-step
// histogram. All timestamps use the same steady_clock as the rest of the loop.
// ---------------------------------------------------------------------------
struct TtftRec {
  uint64_t submitted_ns = 0;
  uint64_t admitted_ns = 0;
  uint64_t first_tok_ns = 0;
  int32_t admit_step = -1;
  int32_t first_tok_step = -1;
};

struct TtftProfiler {
  bool enabled = false;
  std::mutex mu; // submit() runs on HTTP threads; everything else on driver.
  std::unordered_map<uint64_t, TtftRec> recs;
  int32_t step_idx = -1; // current driver step (pre-increment in step_once)
  int32_t first_prefill_step =
      -1; // step index of the first step with >0 scheduled
  int32_t first_prefill_nreqs = 0; // num_scheduled at that first step
  // Insertion order so the printed table follows submission order.
  std::vector<uint64_t> order;

  TtftProfiler() {
    const char *e = std::getenv("TND_TTFT_PROFILE");
    enabled = (e != nullptr && e[0] == '1');
  }

  void on_submit(uint64_t id, uint64_t ns) {
    if (!enabled)
      return;
    std::lock_guard<std::mutex> lk(mu);
    auto &r = recs[id];
    if (r.submitted_ns == 0) {
      r.submitted_ns = ns;
      order.push_back(id);
    }
  }
  void on_admit(uint64_t id, uint64_t ns, int32_t step) {
    if (!enabled)
      return;
    std::lock_guard<std::mutex> lk(mu);
    auto &r = recs[id];
    r.admitted_ns = ns;
    r.admit_step = step;
  }
  void on_first_tok(uint64_t id, uint64_t ns, int32_t step) {
    if (!enabled)
      return;
    std::lock_guard<std::mutex> lk(mu);
    auto it = recs.find(id);
    if (it == recs.end())
      return;
    if (it->second.first_tok_ns == 0) {
      it->second.first_tok_ns = ns;
      it->second.first_tok_step = step;
    }
  }

  void print() {
    if (!enabled)
      return;
    std::lock_guard<std::mutex> lk(mu);
    std::fprintf(
        stderr,
        "[TND_TTFT_PROFILE] first_prefill_step=%d first_prefill_nreqs=%d "
        "n_requests=%zu\n",
        first_prefill_step, first_prefill_nreqs, order.size());
    std::fprintf(
        stderr,
        "[TND_TTFT_PROFILE] req_id  submit->admit_us  admit->first_tok_us  "
        "submit->first_tok_us(TTFT)  admit_step  first_tok_step\n");
    std::map<int32_t, int32_t> admit_hist;     // admit_step -> count
    std::map<int32_t, int32_t> first_tok_hist; // first_tok_step -> count
    std::vector<double> ttfts;
    for (uint64_t id : order) {
      const TtftRec &r = recs[id];
      const double s2a = r.admitted_ns
                             ? (double)(r.admitted_ns - r.submitted_ns) / 1000.0
                             : -1.0;
      const double a2f = (r.first_tok_ns && r.admitted_ns)
                             ? (double)(r.first_tok_ns - r.admitted_ns) / 1000.0
                             : -1.0;
      const double s2f =
          r.first_tok_ns ? (double)(r.first_tok_ns - r.submitted_ns) / 1000.0
                         : -1.0;
      if (s2f >= 0)
        ttfts.push_back(s2f);
      std::fprintf(stderr,
                   "[TND_TTFT_PROFILE]   %llu  %.1f  %.1f  %.1f  %d  %d\n",
                   (unsigned long long)id, s2a, a2f, s2f, r.admit_step,
                   r.first_tok_step);
      if (r.admit_step >= 0)
        admit_hist[r.admit_step]++;
      if (r.first_tok_step >= 0)
        first_tok_hist[r.first_tok_step]++;
    }
    std::fprintf(stderr,
                 "[TND_TTFT_PROFILE] admission_histogram (step:count):");
    for (auto &kv : admit_hist)
      std::fprintf(stderr, " %d:%d", kv.first, kv.second);
    std::fprintf(stderr,
                 "\n[TND_TTFT_PROFILE] first_tok_histogram (step:count):");
    for (auto &kv : first_tok_hist)
      std::fprintf(stderr, " %d:%d", kv.first, kv.second);
    std::fprintf(stderr, "\n");
    if (!ttfts.empty()) {
      std::sort(ttfts.begin(), ttfts.end());
      auto pct = [&](double p) {
        size_t i = (size_t)((p / 100.0) * (ttfts.size() - 1) + 0.5);
        return ttfts[std::min(i, ttfts.size() - 1)];
      };
      std::fprintf(stderr,
                   "[TND_TTFT_PROFILE] TTFT_us min=%.1f p50=%.1f p99=%.1f "
                   "max=%.1f n=%zu\n",
                   ttfts.front(), pct(50), pct(99), ttfts.back(), ttfts.size());
    }
    std::fflush(stderr);
  }
};

TtftProfiler &ttft_profiler() {
  static TtftProfiler p;
  return p;
}

// ---------------------------------------------------------------------------
// TND_STAGE_PROFILE — per-step-type stage decomposition + ITL-by-step-type.
//
// Env-gated (TND_STAGE_PROFILE=1). Zero cost when off (one thread-local bool
// read per step, no clocks). Classifies every scheduled step by its assembled
// batch composition:
//   PREFILL_ONLY : num_decodes == 0 && num_prefills > 0
//   DECODE_ONLY  : num_prefills == 0  (every row is a decode row: one token,
//                  or one token plus drafts once verify rows are decode rows)
//   MIXED        : num_decodes > 0 && num_prefills > 0
// For each class it accumulates the step count and the summed
// schedule(step_raw), forward, and detok+fanout times, plus num_prefill_tokens
// / num_prefill_seqs / num_decode_seqs totals. It also records, per EMITTED
// token, the inter-token latency (wall gap since this request's previous
// emitted token) tagged by whether the PRODUCING step was prefill-bearing
// (PREFILL_ONLY/MIXED) or pure-decode (DECODE_ONLY) — the head/tail of the
// prefill-vs-decode-interference question. Aggregates print every kPrintEvery
// counted steps and on stop(). Warmup steps (kWarmup) are dropped so
// prefill/graph-capture spikes do not pollute the steady averages — but they
// ARE classified (the counts include them; only the timing sums skip warmup,
// matching StepProfiler).
// ---------------------------------------------------------------------------
// Prompt-phase query tokens of an assembled batch: the tokens past the decode
// region. A decode row is not always one token: a verify row (one confirmed
// token plus spec_k drafts) sits in the decode region from plan-2026-11-10
// phase R step 5 on, so the region's tokens are num_decode_tokens, not
// num_decodes. Equal while every decode row holds one token.
inline int32_t prefill_query_tokens(const BatchAssembler::AssembledBatch &b) {
  return b.num_tokens - b.num_decode_tokens;
}


// The tokens of a speculative row the fan-out streams: the row's accepted
// count, cut so the request never passes max_new_tokens (a verify row yields
// up to K + 1 tokens). At least one: a running request has room, and a step
// always yields the token the main model chose first. No limit (<= 0):
// unchanged. plan-2026-11-09 M1a: this rule moved here from the Python accept
// loop, which cut with the step's first row's limit and its own count. The
// scheduler's fold applies the same rule (`tokens_within_output_limit`), so
// the stream and the engine's token list agree.
inline int32_t spec_tokens_within_limit(int32_t cnt, uint64_t gen_tokens,
                                        int max_new_tokens) {
  if (max_new_tokens <= 0)
    return cnt;
  const int64_t room = static_cast<int64_t>(max_new_tokens) -
                       static_cast<int64_t>(gen_tokens);
  return room < cnt ? static_cast<int32_t>(std::max<int64_t>(room, 1)) : cnt;
}

struct StageProfiler {
  enum StepType { PREFILL_ONLY = 0, DECODE_ONLY = 1, MIXED = 2, NTYPES = 3 };
  static constexpr const char *kNames[NTYPES] = {"PREFILL_ONLY", "DECODE_ONLY",
                                                 "MIXED"};

  bool enabled = false;
  uint64_t total_steps = 0; // every scheduled step (pre-warmup included)
  static constexpr uint64_t kWarmup = 20;
  static constexpr uint64_t kPrintEvery = 200;

  // Per-step-type accumulators (timing sums exclude warmup; counts include
  // all).
  uint64_t steps[NTYPES] = {0, 0, 0};
  uint64_t steps_timed[NTYPES] = {0, 0, 0};
  uint64_t ns_sched[NTYPES] = {0, 0, 0};   // schedule + assemble (step_raw)
  uint64_t ns_forward[NTYPES] = {0, 0, 0}; // the forward+sample crossing
  uint64_t ns_detok[NTYPES] = {0, 0, 0};   // detok + sink fan-out
  uint64_t ns_total[NTYPES] = {0, 0, 0};   // wall of the whole step
  uint64_t prefill_tokens[NTYPES] = {0, 0, 0};
  uint64_t prefill_seqs[NTYPES] = {0, 0, 0};
  uint64_t decode_seqs[NTYPES] = {0, 0, 0};

  // ITL-by-step-type: summed inter-token gap (ns) and token count, split by
  // whether the producing step was prefill-bearing or pure-decode.
  // [0] = prefill-bearing (PREFILL_ONLY|MIXED), [1] = pure-decode
  // (DECODE_ONLY).
  uint64_t itl_ns[2] = {0, 0};
  uint64_t itl_count[2] = {0, 0};
  // Per-request last-emit timestamp for the ITL gap.
  std::unordered_map<uint64_t, uint64_t> last_emit_ns;

  StageProfiler() {
    const char *e = std::getenv("TND_STAGE_PROFILE");
    enabled = (e != nullptr && e[0] == '1');
  }

  static StepType classify(int32_t num_decodes, int32_t num_prefills) {
    if (num_prefills == 0)
      return DECODE_ONLY;
    if (num_decodes == 0)
      return PREFILL_ONLY;
    return MIXED;
  }

  void record_step(StepType t, bool count_timing, int32_t num_decodes,
                   int32_t num_prefills, int32_t num_prefill_tokens,
                   uint64_t ns_sched_v, uint64_t ns_fwd_v, uint64_t ns_det_v,
                   uint64_t ns_tot_v) {
    ++steps[t];
    prefill_tokens[t] += static_cast<uint64_t>(num_prefill_tokens);
    prefill_seqs[t] += static_cast<uint64_t>(num_prefills);
    decode_seqs[t] += static_cast<uint64_t>(num_decodes);
    if (count_timing) {
      ++steps_timed[t];
      ns_sched[t] += ns_sched_v;
      ns_forward[t] += ns_fwd_v;
      ns_detok[t] += ns_det_v;
      ns_total[t] += ns_tot_v;
    }
  }

  void record_emit(uint64_t req_id, uint64_t now, bool prefill_bearing) {
    auto it = last_emit_ns.find(req_id);
    if (it != last_emit_ns.end()) {
      const uint64_t gap = now - it->second;
      const int b = prefill_bearing ? 0 : 1;
      itl_ns[b] += gap;
      itl_count[b] += 1;
      it->second = now;
    } else {
      last_emit_ns[req_id] = now;
    }
  }

  void retire(uint64_t req_id) { last_emit_ns.erase(req_id); }

  void print() const {
    if (!enabled)
      return;
    std::fprintf(stderr,
                 "[TND_STAGE_PROFILE] ==== per-step-type breakdown "
                 "(total_scheduled_steps=%llu) ====\n",
                 static_cast<unsigned long long>(total_steps));
    for (int t = 0; t < NTYPES; ++t) {
      const uint64_t nt = steps_timed[t];
      const double inv = nt ? 1.0 / static_cast<double>(nt) : 0.0;
      const double sch = ns_sched[t] * inv / 1000.0;
      const double fwd = ns_forward[t] * inv / 1000.0;
      const double det = ns_detok[t] * inv / 1000.0;
      const double tot = ns_total[t] * inv / 1000.0;
      const double other = tot - sch - fwd - det;
      const double avg_ptok =
          steps[t] ? (double)prefill_tokens[t] / (double)steps[t] : 0.0;
      const double avg_pseq =
          steps[t] ? (double)prefill_seqs[t] / (double)steps[t] : 0.0;
      const double avg_dseq =
          steps[t] ? (double)decode_seqs[t] / (double)steps[t] : 0.0;
      std::fprintf(
          stderr,
          "[TND_STAGE_PROFILE]   %-12s steps=%llu (timed=%llu)  "
          "sched=%.1fus forward=%.1fus detok=%.1fus other=%.1fus total=%.1fus  "
          "| avg_prefill_tok=%.1f avg_prefill_seq=%.2f avg_decode_seq=%.2f\n",
          kNames[t], (unsigned long long)steps[t], (unsigned long long)nt, sch,
          fwd, det, other, tot, avg_ptok, avg_pseq, avg_dseq);
    }
    // Pure-decode step ms (the steady-state decode-only forward+full step).
    const uint64_t nd = steps_timed[DECODE_ONLY];
    if (nd) {
      const double tot_ms = (double)ns_total[DECODE_ONLY] / (double)nd / 1e6;
      const double fwd_ms = (double)ns_forward[DECODE_ONLY] / (double)nd / 1e6;
      std::fprintf(stderr,
                   "[TND_STAGE_PROFILE]   pure-decode step: total=%.3fms "
                   "forward=%.3fms\n",
                   tot_ms, fwd_ms);
    }
    // ITL by producing-step class.
    auto itl_us = [](uint64_t ns, uint64_t c) {
      return c ? (double)ns / (double)c / 1000.0 : 0.0;
    };
    std::fprintf(
        stderr,
        "[TND_STAGE_PROFILE]   ITL prefill-bearing(MIXED|PREFILL)=%.1fus "
        "n=%llu "
        "| pure-decode(DECODE_ONLY)=%.1fus n=%llu\n",
        itl_us(itl_ns[0], itl_count[0]), (unsigned long long)itl_count[0],
        itl_us(itl_ns[1], itl_count[1]), (unsigned long long)itl_count[1]);
    // Wall-time share in prefill-bearing vs pure-decode steps.
    const double wall_pre = (double)(ns_total[PREFILL_ONLY] + ns_total[MIXED]);
    const double wall_dec = (double)ns_total[DECODE_ONLY];
    const double wall_all = wall_pre + wall_dec;
    if (wall_all > 0) {
      std::fprintf(stderr,
                   "[TND_STAGE_PROFILE]   wall%%: prefill-bearing=%.1f%% "
                   "pure-decode=%.1f%%\n",
                   100.0 * wall_pre / wall_all, 100.0 * wall_dec / wall_all);
    }
    std::fflush(stderr);
  }
};

StageProfiler &stage_profiler() {
  static StageProfiler p;
  return p;
}

// TND_PREFILL_CHUNK_BUCKETS: a comma list of positive ints, e.g.
// "8192,4096,2048". Spaces around an entry are allowed. An entry that is not a
// positive int that fits int32 is skipped, with one stderr line per entry. The
// scheduler sorts and dedupes what is returned.
std::vector<int32_t> parse_chunk_buckets(const char *env) {
  std::vector<int32_t> out;
  const std::string list(env);
  size_t pos = 0;
  while (pos <= list.size()) {
    size_t comma = list.find(',', pos);
    if (comma == std::string::npos)
      comma = list.size();
    std::string item = list.substr(pos, comma - pos);
    const size_t first = item.find_first_not_of(" \t");
    const size_t last = item.find_last_not_of(" \t");
    item = (first == std::string::npos)
               ? std::string()
               : item.substr(first, last - first + 1);
    char *end = nullptr;
    const long long v =
        item.empty() ? 0 : std::strtoll(item.c_str(), &end, 10);
    if (!item.empty() && *end == '\0' && v > 0 &&
        v <= static_cast<long long>(std::numeric_limits<int32_t>::max())) {
      out.push_back(static_cast<int32_t>(v));
    } else {
      std::fprintf(stderr,
                   TND_TAG_SERVE_PREFILL "[tnd] TND_PREFILL_CHUNK_BUCKETS: skipping '%s' (not a "
                   "positive integer)\n",
                   item.c_str());
    }
    pos = comma + 1;
  }
  return out;
}

// TND_AUTOTUNE (off | simulate | apply; default off, opt-in until measured), TND_AUTOTUNE_WINDOW_S (default 300) and
// TND_AUTOTUNE_EPOCH_WINDOWS (default 9, so 45 minutes). A bad number keeps the default.
AutoTuneConfig make_autotune_config() {
  AutoTuneConfig c;
  std::string note;
  c.mode = parse_autotune_mode(std::getenv("TND_AUTOTUNE"), &note);
  if (const char *w = std::getenv("TND_AUTOTUNE_WINDOW_S"); w && w[0] != '\0') {
    char *end = nullptr;
    const double v = std::strtod(w, &end);
    if (end != w && *end == '\0' && std::isfinite(v) && v >= 1.0)
      c.window_s = v;
    else
      std::fprintf(stderr, "auto-config: TND_AUTOTUNE_WINDOW_S='%s' ignored (need a number >= 1)\n", w);
  }
  if (const char *e = std::getenv("TND_AUTOTUNE_EPOCH_WINDOWS"); e && e[0] != '\0') {
    char *end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end != e && *end == '\0' && v >= 1 && v <= 1000)
      c.epoch_windows = static_cast<int>(v);
    else
      std::fprintf(stderr, "auto-config: TND_AUTOTUNE_EPOCH_WINDOWS='%s' ignored (need 1..1000)\n", e);
  }
  if (!note.empty())
    std::fprintf(stderr, "auto-config: %s\n", note.c_str());
  if (c.mode != AutoTuneMode::kOff)
    std::fprintf(stderr,
                 "auto-config: autotune %s (window %.0f s, epoch %d windows): logs what it would change, "
                 "changes nothing\n",
                 c.mode == AutoTuneMode::kApply ? "apply->simulate" : "simulate", c.window_s,
                 c.epoch_windows);
  return c;
}

} // namespace

ServeLoop::ServeLoop(ServeConfig cfg, ForwardSampleFn forward, DecodeFn decode,
                     EngineMetricsPage *metrics)
    : cfg_(cfg), forward_(std::move(forward)), decode_(std::move(decode)),
      engine_(cfg.num_blocks, cfg.block_size, cfg.max_num_seqs,
              cfg.max_num_tokens, cfg.max_blocks_per_seq, cfg.enable_caching,
              /*sliding_window=*/0, cfg.vocab_size),
      metrics_(metrics), autotune_(make_autotune_config()) {
  if (autotune_.mode() != AutoTuneMode::kOff)
    autotune_log_ = std::make_unique<NonBlockingLog>(
        [](const std::string &line) { std::fprintf(stderr, "%s\n", line.c_str()); });
  // Per-row arrays hold one batch: max_num_seqs request rows plus the EP
  // convoy's pad rows (EngineCore::batch_rows).
  // The forward writes one output
  // per batch row, pads included.
  batch_rows_ = engine_.batch_rows();
  const int n = batch_rows_;
  row_seeds_.assign(n, -1);
  row_temperature_.assign(n, 0.0f);
  row_top_p_.assign(n, 1.0f);
  row_top_k_.assign(n, -1);
  row_min_p_.assign(n, 0.0f);
  row_ignore_eos_.assign(n, 0);
  out_req_ids_.assign(n, 0);
  out_tokens_.assign(n, 0);
  out_finished_.reset(new bool[n]);
  for (int i = 0; i < n; ++i)
    out_finished_[i] = false;
  out_indices_.assign(n, 0);
  if (cfg_.num_spec_tokens > 0) {
    spec_non_greedy_verify_.store(cfg_.spec_non_greedy_verify,
                                  std::memory_order_relaxed);
    // A request that must not draft (admit_one) still holds its own draft slot.
    engine_.set_spec_slot_every_request(true);
    accepted_counts_.assign(n, 0);
    new_token_ids_.assign(n * (cfg_.num_spec_tokens + 1), 0);
    new_token_offsets_.assign(n + 1, 0);
    // /metrics: one accepted count per draft position (fold_spec_accepts_).
    spec_accepted_per_pos_.reset(new std::atomic<uint64_t>[cfg_.num_spec_tokens]);
    for (int p = 0; p < cfg_.num_spec_tokens; ++p)
      spec_accepted_per_pos_[p].store(0, std::memory_order_relaxed);
  }

  // Structured output: can this server apply a grammar's
  // token mask to the rows that sample? Decided once, here. Each reason is a
  // layout or a model where the mask would be wrong or absent without a
  // signal; the HTTP layer then answers a grammar request with 400.
  {
    const char *tp = std::getenv("TND_TP_WORLD_SIZE");
    const bool tp_on = tp != nullptr && tp[0] != '\0' && std::atoi(tp) > 1;
    // Words per mask row: the host buffer's (BatchAssembler, from vocab_size)
    // and the mask kernels' (apply_grammar_penalty.cu, from the logits width).
    const int host_words = (cfg_.vocab_size + 31) / 32;
    const int kernel_words = (cfg_.logits_width + 31) / 32;
    if (cfg_.num_spec_tokens > 0) {
      grammar_refusal_ = "structured output (response_format, structured_outputs) is not "
                         "supported on a server that runs speculative decoding";
    } else if (tp_on) {
      grammar_refusal_ = "structured output (response_format, structured_outputs) is not "
                         "supported under tensor parallelism: the token mask does not reach "
                         "the follower ranks";
    } else if (tnd::convoy_env_present()) {
      grammar_refusal_ = "structured output (response_format, structured_outputs) is not "
                         "supported under expert parallelism: the token mask is not verified "
                         "on that layout";
    } else if (cfg_.vocab_size <= 0) {
      grammar_refusal_ = "structured output (response_format, structured_outputs) is not "
                         "available: the server has no token mask (vocab_size is 0)";
    } else if (cfg_.logits_width <= 0) {
      grammar_refusal_ = "structured output (response_format, structured_outputs) is not "
                         "available: the launcher did not state the model's logits width "
                         "(it states it only when the token-mask kernel is loaded)";
    } else if (kernel_words != host_words) {
      grammar_refusal_ =
          "structured output (response_format, structured_outputs) is not supported for this "
          "model: its logits are " + std::to_string(cfg_.logits_width) + " wide (" +
          std::to_string(kernel_words) + " mask words per row) and its tokenizer has " +
          std::to_string(cfg_.vocab_size) + " tokens (" + std::to_string(host_words) +
          " words per row)";
    }
  }

  // L1-A phase-decoupled scheduling (default OFF for clean A/B). When
  // TND_PHASE_DECOUPLE=1, every step is either decode-only (stays on the CUDA
  // decode graph) or prefill-only; prefill rows never co-batch with decodes.
  // TND_PREFILL_STRIDE bounds the worst-case prefill-admission delay to ~K
  // decode steps. Default stride is a finite 4, NOT INT_MAX: strict separation
  // (INT_MAX) can starve prefill indefinitely under saturating decode load and
  // must not be the default (see design §4 TTFT trade-off).
  {
    const char *pd = std::getenv("TND_PHASE_DECOUPLE");
    const bool enable = pd && (pd[0] == '1' || pd[0] == 't' || pd[0] == 'T');
    if (enable) {
      int32_t stride = 4;
      const char *st = std::getenv("TND_PREFILL_STRIDE");
      if (st && st[0] != '\0') {
        long v = std::strtol(st, nullptr, 10);
        if (v > 0 &&
            v <= static_cast<long>(std::numeric_limits<int32_t>::max())) {
          stride = static_cast<int32_t>(v);
        } else if (v <= 0) {
          stride =
              std::numeric_limits<int32_t>::max(); // explicit strict-separation
                                                   // opt-in
        }
      }
      engine_.set_phase_decouple(true, stride);
      std::fprintf(stderr,
                   TND_TAG_SERVE_LOOP "[tnd] L1-A phase-decouple ENABLED (prefill_stride=%d)\n",
                   stride);
    }
  }

  // Chunked prefill:
  // cap per-row prompt-phase tokens per step so a long prefill interleaves
  // with decode steps instead of monopolizing one 200ms+ step. Default OFF
  // (unset/<=0 = unchunked). Installed BEFORE the convoy wrapper below so the
  // convoy's read-wrap-install composes on top of the cap.
  int32_t max_prefill_tokens = 0; // the budget installed below; 0 = off
  {
    const char *mp = std::getenv("TND_MAX_PREFILL_TOKENS");
    if (mp && mp[0] != '\0') {
      long v = std::strtol(mp, nullptr, 10);
      if (v > 0 &&
          v <= static_cast<long>(std::numeric_limits<int32_t>::max())) {
        engine_.set_max_prefill_tokens(static_cast<int32_t>(v));
        max_prefill_tokens = static_cast<int32_t>(v);
        std::fprintf(stderr,
                     TND_TAG_SERVE_PREFILL "[tnd] chunked prefill ENABLED (max_prefill_tokens=%ld)\n",
                     v);
      }
    }
  }

  // TND_PREFILL_CHUNK_BUCKETS=8192,4096,2048: the chunk sizes the model runner
  // captured a graph for (serve.py publishes them after
  // capture). The scheduler cuts
  // every prefill chunk that does not finish its row to one of these sizes, so
  // the chunk replays a graph. Unset = no cut.
  {
    const char *cb = std::getenv("TND_PREFILL_CHUNK_BUCKETS");
    if (cb && cb[0] != '\0') {
      engine_.set_prefill_chunk_buckets(parse_chunk_buckets(cb));
      const std::vector<int32_t> buckets = engine_.prefill_chunk_buckets();
      if (buckets.empty()) {
        std::fprintf(stderr,
                     TND_TAG_SERVE_PREFILL "[tnd] prefill chunk buckets: none (TND_PREFILL_CHUNK_"
                     "BUCKETS='%s' holds no positive size); chunks are not cut\n",
                     cb);
      } else {
        std::string list;
        for (const int32_t b : buckets)
          list += (list.empty() ? "" : ",") + std::to_string(b);
        const int32_t smallest = buckets.front();
        const char *note = "";
        if (smallest > cfg_.max_num_tokens)
          note = "; the smallest is above max_num_tokens, so no chunk is cut";
        else if (max_prefill_tokens > 0 && max_prefill_tokens < smallest)
          note = "; the smallest is above max_prefill_tokens, so no chunk is "
                 "cut unless TND_PREFILL_ITL_TARGET_MS raises the budget";
        std::fprintf(stderr,
                     TND_TAG_SERVE_PREFILL "[tnd] prefill chunk buckets: %s (a prefill chunk that "
                     "does not finish its prompt is cut to one of these)%s\n",
                     list.c_str(), note);
      }
    }
  }

  // TND_PREFILL_ITL_TARGET_MS=<ms> (> 0): L2 of the same plan. Each step's
  // prefill budget becomes the largest chunk bucket whose predicted step time,
  // next to the step's decode rows, stays under the target. The prediction
  // comes from the step times the loop reports: step_once() times its forward
  // call, step_once_async() times launch to collect (collect_inflight_async).
  // Under the EP convoy a rank's step lasts as long as the group's widest
  // rank, so the sample's prefill tokens are the padded batch's, T_group.
  // <= 0 = off, auto-config included (the operator's "no target"). Unset:
  // auto-config derives the depth cap's target at run time (below, after the
  // EP convoy is known).
  bool itl_target_env_set = false;
  {
    const char *tm = std::getenv("TND_PREFILL_ITL_TARGET_MS");
    itl_target_env_set = tm && tm[0] != '\0';
    if (tm && tm[0] != '\0') {
      char *end = nullptr;
      const double v = std::strtod(tm, &end);
      if (end == tm || *end != '\0' || !std::isfinite(v)) {
        std::fprintf(stderr,
                     TND_TAG_SERVE_PREFILL "[tnd] TND_PREFILL_ITL_TARGET_MS='%s' IGNORED: not a "
                     "number; auto-config derives the target as if unset\n",
                     tm);
        itl_target_env_set = false;
      } else if (v > 0.0) {
        if (engine_.prefill_chunk_buckets().empty()) {
          std::fprintf(stderr,
                       TND_TAG_SERVE_PREFILL "[tnd] TND_PREFILL_ITL_TARGET_MS=%g IGNORED: no prefill "
                       "chunk buckets are installed (TND_PREFILL_CHUNK_"
                       "BUCKETS)\n",
                       v);
        } else {
          engine_.set_prefill_itl_target_ms(v);
          observe_prefill_steps_ = true;
          std::fprintf(stderr,
                       TND_TAG_SERVE_PREFILL "[tnd] prefill ITL target %g ms: once %lld steps are "
                       "timed, each step's prefill budget is the largest chunk "
                       "bucket whose predicted step time is <= the target; once "
                       "%lld prompt steps that start past context 0 are timed, "
                       "each prompt chunk next to decode rows is also cut to the "
                       "rows its start depth allows (EP convoy: depth-free fit "
                       "only)\n",
                       v,
                       static_cast<long long>(PrefillBudgetModel::kMinSamples),
                       static_cast<long long>(PrefillBudgetModel::kMinDepthSamples));
          std::fprintf(stderr,
                       TND_TAG_SERVE_PREFILL "[tnd] auto-config: prefill ITL target = %g ms -- operator "
                       "override (TND_PREFILL_ITL_TARGET_MS); not derived\n",
                       v);
        }
      } else {
        std::fprintf(stderr,
                     TND_TAG_SERVE_PREFILL "[tnd] auto-config: prefill ITL target off -- operator "
                     "override (TND_PREFILL_ITL_TARGET_MS=%s); not derived\n",
                     tm);
      }
    }
  }

  // TND_MAX_PREFILL_SEQS=N: prefill-admission cap (the first
  // long-prompt lever). At most N requests in their prompt
  // phase at once; the rest wait in arrival order. Unset/<=0 = off.
  {
    const char *ms = std::getenv("TND_MAX_PREFILL_SEQS");
    if (ms && ms[0] != '\0') {
      long v = std::strtol(ms, nullptr, 10);
      if (v > 0 &&
          v <= static_cast<long>(std::numeric_limits<int32_t>::max())) {
        engine_.set_max_prefill_seqs(static_cast<int32_t>(v));
        std::fprintf(stderr,
                     TND_TAG_SERVE_PREFILL "[tnd] prefill admission cap ENABLED (max_prefill_seqs=%ld)\n",
                     v);
      }
    }
  }

  // KV admission. serve.py publishes these from --[no-]lpm-scheduling, --[no-]kv-fit-cap,
  // --kv-fit-cap-linger-steps, --lpm-age-steps and --[no-]lpm-hold
  // (python/tnd/serve.py resolve_kv_admission_auto / publish_kv_admission).
  //   TND_LPM_SCHEDULING=1|0: longest-prefix-match admission. Phase 1.5 of
  //     SchedulerCore::schedule() reorders the waiting queue so a request whose
  //     prefix is resident goes ahead of one that prefills from scratch.
  //   TND_KV_FIT_CAP=1|0: admit only while the running requests' reserved
  //     blocks fit the pool (SchedulerCore::set_fit_cap).
  //   TND_KV_FIT_CAP_LINGER=S: a finished request's cached blocks stay counted
  //     in the cap for S steps (needs the cap and prefix caching).
  //   TND_LPM_AGE_STEPS=N: under LPM, a request that waited N steps goes ahead
  //     of every cache hit. Off when unset.
  //   TND_LPM_HOLD=1: under LPM, a waiting request holds its cached hit. Off
  //     when unset.
  // Default when a name is unset (kv_admission_auto_on): LPM on, fit cap on,
  // linger 1 step, when prefix caching is on and this engine owns its KV and
  // its queue alone (no EP convoy, TND_TP_WORLD_SIZE unset or 1). Measured on
  // 1x B200 with DeepSeek-V4-Flash and no flag (2026-11-16 KV admission
  // A/B). The rule names no model.
  // Under EP or TP nothing is measured, so unset stays off there.
  {
    auto env_int = [](const char *name) -> long {
      const char *v = std::getenv(name);
      if (!v || v[0] == '\0')
        return 0;
      char *end = nullptr;
      const long n = std::strtol(v, &end, 10);
      if (end == v || *end != '\0' || n < 0) {
        std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] %s='%s' IGNORED: need an integer >= 0\n", name, v);
        return 0;
      }
      return n;
    };
    auto env_set = [](const char *name) {
      const char *v = std::getenv(name);
      return v != nullptr && v[0] != '\0';
    };
    const bool auto_on = kv_admission_auto_on(cfg_.enable_caching);
    const char *lpm = std::getenv("TND_LPM_SCHEDULING");
    const bool want_lpm = env_set("TND_LPM_SCHEDULING") ? lpm[0] == '1' : auto_on;
    if (want_lpm) {
      if (cfg_.enable_caching) {
        engine_.enable_lpm_scheduling(true);
        std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] LPM cache-aware admission ENABLED%s\n",
                     env_set("TND_LPM_SCHEDULING") ? "" : " (default)");
      } else {
        // LPM reorders on cache-hit length; with caching off every probe
        // returns 0 and the reorder is pure cost. Refuse loudly rather than
        // silently doing nothing.
        std::fprintf(stderr,
                     TND_TAG_SCHED_ADMIT "[tnd] TND_LPM_SCHEDULING=1 IGNORED: prefix caching is "
                     "off, so every cache probe would return 0\n");
      }
    }
    const char *fc = std::getenv("TND_KV_FIT_CAP");
    const bool want_fit = env_set("TND_KV_FIT_CAP") ? fc[0] == '1' : auto_on;
    if (want_fit) {
      engine_.set_fit_cap(true);
      const long linger = env_set("TND_KV_FIT_CAP_LINGER")
                              ? env_int("TND_KV_FIT_CAP_LINGER")
                              : (auto_on ? kKvAdmissionAutoLingerSteps : 0L);
      if (linger > 0 && cfg_.enable_caching)
        engine_.set_fit_cap_linger_steps(static_cast<int32_t>(std::min<long>(linger, 1L << 30)));
      std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] KV fit cap ENABLED (linger %d steps)%s\n",
                   engine_.fit_cap_linger_steps(),
                   env_set("TND_KV_FIT_CAP") ? "" : " (default)");
    }
    // TND_KV_STAY_SET=1|0: the stay set (SchedulerCore::set_kv_stay_set):
    // a finished
    // conversation's cached blocks stay pinned for its next turn and a miss
    // is admitted only into blocks no member holds. Default: on with the fit
    // cap. TND_KV_STAY_ROUNDS=k: rotate whole conversations so no request
    // waits more than about k rounds (0 or unset = no rotation, the measured
    // default; see the plan's section 4).
    {
      const char *st = std::getenv("TND_KV_STAY_SET");
      const bool want_stay =
          env_set("TND_KV_STAY_SET") ? st[0] == '1' : (auto_on && engine_.fit_cap());
      if (want_stay) {
        if (engine_.fit_cap() && cfg_.enable_caching) {
          double rounds = 0.0;
          if (const char *r = std::getenv("TND_KV_STAY_ROUNDS"); r && r[0] != '\0') {
            char *end = nullptr;
            rounds = std::strtod(r, &end);
            if (end == r || *end != '\0' || rounds < 0.0) {
              std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] TND_KV_STAY_ROUNDS='%s' IGNORED: need a number >= 0\n", r);
              rounds = 0.0;
            }
          }
          engine_.set_kv_stay_rounds(rounds);
          // TND_KV_FAIR_SLACK=s (A/B override, not an operator setting): the slack of the fair share bound.
          // Unset: the engine derives
          // it from the load it measures (B = K x S / sqrt(rho)); no operator and no benchmark contract sets it.
          // 0 restores the bound of L rounds; a positive number fixes the slack.
          if (const char *sl = std::getenv("TND_KV_FAIR_SLACK"); sl && sl[0] != '\0') {
            char *end = nullptr;
            const double slack = std::strtod(sl, &end);
            if (end == sl || *end != '\0' || slack < 0.0) {
              std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] TND_KV_FAIR_SLACK='%s' IGNORED: need a number >= 0\n", sl);
            } else {
              engine_.set_kv_fair_share_slack(slack);
              std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] KV fair share slack = %.2f (TND_KV_FAIR_SLACK; 0 = the bound of L rounds)\n",
                           slack);
            }
          }
          engine_.set_kv_stay_set(true);
          // Service order and pin pass: on by default.
          // TND_KV_STAY_SERVICE_ORDER=0 / TND_KV_STAY_PIN_PASS=0 turn one off for an A/B
          // (not operator settings).
          if (const char *so = std::getenv("TND_KV_STAY_SERVICE_ORDER"); so && so[0] == '0') {
            engine_.set_kv_stay_service_order(false);
            std::fprintf(stderr,
                         TND_TAG_SCHED_ADMIT "[tnd] KV stay set service order OFF (TND_KV_STAY_SERVICE_ORDER=0)\n");
          }
          if (const char *pp = std::getenv("TND_KV_STAY_PIN_PASS"); pp && pp[0] == '0') {
            engine_.set_kv_stay_pin_pass(false);
            std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] KV stay set pin pass OFF (TND_KV_STAY_PIN_PASS=0)\n");
          }
          if (rounds > 0.0)
            std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] KV stay set ENABLED (rotation: waits bounded at about %.1f rounds)%s\n",
                         rounds, env_set("TND_KV_STAY_SET") ? "" : " (default)");
          else
            std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] KV stay set ENABLED (no rotation)%s\n",
                         env_set("TND_KV_STAY_SET") ? "" : " (default)");
        } else {
          std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] TND_KV_STAY_SET=1 IGNORED: needs the fit cap and prefix caching\n");
        }
      }
    }
    const long age = env_int("TND_LPM_AGE_STEPS");
    const char *hold = std::getenv("TND_LPM_HOLD");
    const bool want_hold = hold && hold[0] == '1';
    if ((age > 0 || want_hold) && !engine_.lpm_scheduling_enabled()) {
      std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] TND_LPM_AGE_STEPS / TND_LPM_HOLD IGNORED: LPM scheduling is off\n");
    } else {
      if (age > 0) {
        engine_.set_lpm_age_steps(static_cast<int32_t>(std::min<long>(age, 1L << 30)));
        std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] LPM age term: %ld steps\n", age);
      }
      if (want_hold) {
        engine_.set_lpm_hold(true);
        std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] LPM hold ENABLED\n");
      }
    }
  }

  // TND_ATOMIC_PREFILL=1: every prefill row is scheduled whole or deferred to a
  // later step, so no row ever reaches the forward with cached context
  // (kv_len > q_len). serve.py sets this when the FlashInfer paged-prefill
  // runner is unavailable — the only backend that can attend cached context —
  // and raises max_num_tokens so a whole row always fits a step. A request too
  // large to EVER fit is rejected at admission below (finish reason
  // "prompt_too_long"), because deferring it forever would head-of-line block
  // the waiting queue. Before this knob, the per-step token budget chunked
  // long prompts regardless of TND_MAX_PREFILL_TOKENS being unset, and the
  // second chunk killed the server through the forward bridge (run
  // 31893969718, DeepSeek-V2-Lite on B200: MLA has no paged-prefill runner,
  // 55k-token prompts, 8192 budget).
  // Window planes.
  // serve.py sets both when the model stores its sliding window in planes
  // (DeepSeek-V4.1 with TND_V41_WINDOW_PLANES=1); unset keeps them off.
  {
    const char *np = std::getenv("TND_WINDOW_PLANES");
    const char *nt = std::getenv("TND_WINDOW_PLANE_TOKENS");
    const int planes = np ? std::atoi(np) : 0;
    if (planes > 0) {
      const int tokens = nt ? std::atoi(nt) : 0;
      engine_.set_window_planes(planes, tokens);
      // TND_PLANE_TAIL_BLOCKS=n: planes a decode step released join the end
      // class, n per request (BlockManager::set_plane_tail_blocks; default 8).
      // 0 = only the deepest block's plane is an end plane (the rule before
      // 2026-11-23), for an A/B.
      if (const char *tb = std::getenv("TND_PLANE_TAIL_BLOCKS"); tb && tb[0] != '\0') {
        char *end = nullptr;
        const long n = std::strtol(tb, &end, 10);
        if (end != tb && *end == '\0' && n >= 0 && n <= (1L << 20))
          engine_.set_plane_tail_blocks(static_cast<int32_t>(n));
        else
          std::fprintf(stderr, TND_TAG_SCHED_KV "[tnd] TND_PLANE_TAIL_BLOCKS='%s' IGNORED: need an integer >= 0\n", tb);
      }
      std::fprintf(stderr,
                   TND_TAG_SCHED_KV "[tnd] window planes ENABLED: %d planes, window %d tokens, "
                   "tail planes %d per request\n",
                   planes, tokens, engine_.plane_tail_blocks());
    }
  }
  // KV prefix-cache eviction. serve.py sets these from
  // --kv-eviction / --kv-eviction-half-life / --[no-]kv-eviction-depth.
  // TND_KV_EVICTION=lru (or unset) keeps the LRU free list, unchanged.
  // TND_KV_EVICTION=lrfu evicts the cached free block with the lowest
  // log2(crf) + log2(1 + 1/depth); the half-life is in scheduler steps.
  {
    const char *ev = std::getenv("TND_KV_EVICTION");
    if (ev && std::strcmp(ev, "lrfu") == 0) {
      if (const char *hl = std::getenv("TND_KV_EVICTION_HALF_LIFE"); hl && hl[0] != '\0') {
        char *end = nullptr;
        const double v = std::strtod(hl, &end);
        if (end != hl && *end == '\0' && std::isfinite(v) && v > 0.0)
          engine_.set_eviction_half_life(v);
        else
          std::fprintf(stderr, TND_TAG_SCHED_KV "[tnd] TND_KV_EVICTION_HALF_LIFE='%s' IGNORED: need a number of steps > 0\n", hl);
      }
      if (const char *dp = std::getenv("TND_KV_EVICTION_DEPTH"); dp && dp[0] == '0')
        engine_.set_eviction_depth(false);
      engine_.set_eviction_policy("lrfu");
      std::fprintf(stderr,
                   TND_TAG_SCHED_KV "[tnd] KV eviction: LRFU, half-life %g steps, depth term %s\n",
                   engine_.eviction_half_life(), engine_.eviction_depth() ? "on" : "off");
    } else if (ev && ev[0] != '\0' && std::strcmp(ev, "lru") != 0) {
      std::fprintf(stderr, TND_TAG_SCHED_KV "[tnd] TND_KV_EVICTION='%s' IGNORED: need lru or lrfu; LRU stays\n", ev);
    }
  }
  // Host tier of the prefix cache. serve.py sets these when the
  // runner has pinned host memory for the slots (python/tnd/kv_host_tier.py);
  // unset or 0 keeps the tier off. Not for TP: rank 0 schedules every rank's
  // blocks, so every rank would need its copy lists (plan §5). Under the EP
  // convoy each rank owns its pool; its copy lists ride its own padded batch
  // (tests/test_convoy_round2.cpp).
  //   TND_KV_HOST_SLOTS           host block slots
  //   TND_KV_HOST_MAX_SPILL       most block spills one step lists (unset/0:
  //                               the slots, i.e. no bound: the runner copies
  //                               any list in staging-sized chunks)
  //   TND_KV_HOST_PLANE_SLOTS     host window-plane slots (default: the block slots)
  //   TND_KV_HOST_PLANE_MAX_SPILL most plane spills one step lists (unset/0:
  //                               the plane slots)
  //   TND_KV_HOST_ARM             "gate": on from the start, each eviction
  //                               spilled only while a spill is expected to
  //                               pay (SchedulerCore::set_host_spill_gate);
  //                               "demand": off until KvDemand first sees the
  //                               returning conversations' tokens above the
  //                               pool;
  //                               anything else: every eviction spills
  //   TND_KV_HOST_COPY_US         one block over the host link, µs, probed at
  //                               start (the gate's copy cost until a restore
  //                               is timed)
  //   TND_KV_HOST_RECOMPUTE_US    a floor of what recomputing one block costs,
  //                               µs, from the decode-graph prices at start (the
  //                               gate's recompute cost while the step-time fit
  //                               is not fed)
  {
    const char *hs = std::getenv("TND_KV_HOST_SLOTS");
    const int slots = hs ? std::atoi(hs) : 0;
    if (slots > 0) {
      host_block_slots_ = slots;
      const char *ms = std::getenv("TND_KV_HOST_MAX_SPILL");
      const char *hp = std::getenv("TND_KV_HOST_PLANE_SLOTS");
      const char *mp = std::getenv("TND_KV_HOST_PLANE_MAX_SPILL");
      const char *arm = std::getenv("TND_KV_HOST_ARM");
      const int max_spill_in = ms ? std::atoi(ms) : 0;
      const int max_spill = max_spill_in > 0 ? max_spill_in : slots;
      const int planes = hp ? std::atoi(hp) : -1;
      const int plane_slots = planes < 0 ? slots : planes;
      const int max_plane_in = mp ? std::atoi(mp) : 0;
      const int max_plane = max_plane_in > 0 ? max_plane_in : std::max(1, plane_slots);
      const bool on_demand = arm && std::strcmp(arm, "demand") == 0;
      const bool gated = arm && std::strcmp(arm, "gate") == 0;
      const char *cu = std::getenv("TND_KV_HOST_COPY_US");
      const char *ru = std::getenv("TND_KV_HOST_RECOMPUTE_US");
      const double copy_us = cu ? std::atof(cu) : 0.0;
      const double rec_us = ru ? std::atof(ru) : 0.0;
      if (on_demand) {
        engine_.arm_host_tier_on_demand(slots, max_spill, planes, max_plane);
      } else {
        engine_.enable_host_tier(slots, max_spill, planes, max_plane);
      }
      engine_.set_host_copy_cost(copy_us);
      engine_.set_host_recompute_floor(rec_us);
      if (gated)
        engine_.set_host_spill_gate(true);
      std::fprintf(stderr,
                   TND_TAG_SCHED_KV "[tnd] KV host tier %s: %d block slots, %d plane slots, %d block / %d "
                   "plane spills per step at most\n",
                   on_demand ? "ARMED (turns on when KV demand exceeds the pool)"
                   : gated   ? "ENABLED, spills gated (an evicted block is spilled while P(its "
                               "conversation returns) x (recompute - restore) > spill cost)"
                             : "ENABLED",
                   slots, plane_slots, max_spill, max_plane);
      if (gated)
        std::fprintf(stderr,
                     TND_TAG_SCHED_KV "[tnd] KV host tier gate costs at start: copy %.1f us/block (%s), "
                     "recompute floor %.1f us/block (%s); the step-time fit and timed "
                     "copies replace them as they are measured\n",
                     copy_us, copy_us > 0 ? "link probe" : "not measured", rec_us,
                     rec_us > 0 ? "decode-graph prices" : "not measured");
      // Detached async host-tier restore-ahead (TND_KV_HOST_RESTORE_AHEAD,
      // default on; =0 keeps synchronous in-step restores bit-for-bit).
      // Actual activation happens in set_host_restore_fns() once non-blocking
      // poll/enqueue callbacks are installed, so loops without a restore
      // worker never park requests in RESTORING.
      const char *ra = std::getenv("TND_KV_HOST_RESTORE_AHEAD");
      host_restore_ahead_want_ =
          (ra != nullptr && ra[0] != '\0') ? (ra[0] != '0') : cfg_.host_restore_ahead;
      int32_t max_reqs = cfg_.max_restoring_reqs;
      int32_t max_blks = cfg_.max_restoring_blocks;
      if (const char *mr = std::getenv("TND_KV_HOST_MAX_RESTORING_REQS"); mr && mr[0] != '\0')
        max_reqs = std::max(0, std::atoi(mr));
      if (const char *mb = std::getenv("TND_KV_HOST_MAX_RESTORING_BLOCKS"); mb && mb[0] != '\0')
        max_blks = std::max(0, std::atoi(mb));
      engine_.set_host_restore_caps(max_reqs, max_blks);
      if (!host_restore_ahead_want_) {
        std::fprintf(stderr,
                     TND_TAG_SCHED_KV "[tnd] KV host tier restore-ahead OFF "
                     "(TND_KV_HOST_RESTORE_AHEAD=0; synchronous in-step restores)\n");
      }
    }
  }
  // After the host-tier read: the cap counts its slots.
  refresh_queue_cap_("start-up");
  {
    // TND_OOM_DEPTH_CAP=0: a forward out-of-memory caps prompt rows for 256
    // steps (the rule before the depth caps), for an A/B.
    const char *dc = std::getenv("TND_OOM_DEPTH_CAP");
    oom_depth_cap_ = !(dc && dc[0] == '0');
  }
  {
    const char *ap = std::getenv("TND_ATOMIC_PREFILL");
    if (ap && ap[0] == '1') {
      atomic_prefill_ = true;
      engine_.set_atomic_prefill(true);
      std::fprintf(stderr,
                   TND_TAG_SERVE_LOOP "[tnd] atomic prefill ENABLED (whole-prompt scheduling; "
                   "max admissible prompt+output = %d tokens)\n",
                   cfg_.max_num_tokens - cfg_.max_num_seqs);
    }
  }

  // EP Phase 1 convoy: attach the step-edge coordinator when tnd::convoy_env_present():
  // TND_EP_WORLD_SIZE is set to a world above 1, or to 1 together with
  // TND_EP_WORLD1=1 (since 3765e487 a world of 1 alone does not attach it) —
  // parsed directly in C++, zero Python added. When attached, step_once()
  // rendezvouses every edge and pads to T_group; when not, convoy_ stays null
  // and the legacy path below is byte-identical.
  //
  // The pad rows must fit the batch on every step:
  //   * decode-only step: the pads fill the batch to T_group rows, a capture
  //     bucket; the bucket list always holds max_num_seqs and a decode-only
  //     round's t_max is at most max_num_seqs, so T_group <= max_num_seqs. Under
  //     speculation the list may reach convoy_bucket_cap (2 x max_num_seqs for
  //     DeepSeek-V4's MTP pairs, E4); those buckets only round prefill-class
  //     rounds, whose pads are prompt-shaped;
  //   * a step where any rank has a multi-token row: T_group is the widest
  //     rank's token count, above every bucket, and each rank short of it gets
  //     at least one prefill-shaped pad row ON TOP of its real rows. The batch
  //     has rows for them past max_num_seqs (EngineCore::batch_rows), so a
  //     rank keeps all max_num_seqs request rows. 4x B300 EP4 at c512: with
  //     128 real rows + 1 pad and a 128-row batch, three ranks aborted
  //     (2026-11-23); with the pad row taken out of the 128, every rank ran
  //     127 requests and kept 1 waiting for the whole cell (2026-11-24).
  if (tnd::convoy_env_present()) {
    convoy_ = std::make_unique<tnd::ConvoyCoordinator>(
        tnd::convoy_config_from_env(cfg_.max_num_seqs, cfg_.max_num_tokens,
                                    cfg_.num_spec_tokens));
    convoy_idle_ms_ = convoy_->config().idle_poll_ms;
    // D12 (review-2026-11-10-autoconfig-optimality §8.6; c256 on 2x B200:
    // 128 of 128 rows taken) and the 4x B300 c512 aborts above are one
    // defect. A world of 1 never pads a full rank past max_num_seqs: its own
    // T_r is T_group, or a bucket no larger than max_num_seqs on a 1-token
    // round. reserve_convoy_pad_rows also turns fair admission off, which
    // only a convoy with peers does.
    if (convoy_->world_size() > 1)
      convoy_pad_rows_ = engine_.reserve_convoy_pad_rows();
    // F3.5: fair admission behind the convoy, priced by the group's round period
    // (note_group_step_ns), never by this rank's local gap. Read AFTER
    // reserve_convoy_pad_rows: that call is what marks the scheduler as a convoy
    // rank, so reading it earlier drops the switch as "no EP convoy". The layout
    // table keeps it at "0" for every layout until F8.3 measures it.
    if (const char *fa = std::getenv("TND_KV_FAIR_ADMISSION_EP"); fa && fa[0] == '1') {
      if (engine_.ep_convoy()) {
        engine_.set_kv_fair_admission_ep(true);
        std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] KV fair admission under EP ENABLED (group step time)\n");
      } else {
        std::fprintf(stderr, TND_TAG_SCHED_ADMIT "[tnd] TND_KV_FAIR_ADMISSION_EP=1 IGNORED: no EP convoy\n");
      }
    }
    std::fprintf(stderr,
                 TND_TAG_SERVE_CONVOY "[tnd] EP convoy ENABLED rank %d/%d — step-edge rendezvous "
                 "every step (TND_EP_CONVOY_* env knobs); %d request rows "
                 "(max_num_seqs) + %d pad row(s) for a peer's prefill round "
                 "= %d batch rows\n",
                 convoy_->rank(), convoy_->world_size(), cfg_.max_num_seqs,
                 convoy_pad_rows_, cfg_.max_num_seqs + convoy_pad_rows_);
    {
      // The buckets T_group rounds to on a decode-only round:
      // tnd-serve's export of what every rank
      // captured, else kConvoyGraphBuckets.
      std::string list;
      for (const int32_t b : convoy_->config().graph_buckets)
        list += (list.empty() ? "" : ",") + std::to_string(b);
      const char *src = std::getenv("TND_EP_CONVOY_BUCKETS");
      std::fprintf(stderr, TND_TAG_SERVE_CONVOY "[tnd] EP convoy decode buckets: %s (%s)\n", list.c_str(),
                   src != nullptr && src[0] != '\0' ? "TND_EP_CONVOY_BUCKETS"
                                                    : "kConvoyGraphBuckets");
    }
    // Test-only T4 leg-D probe: force N pad tokens onto every decode step.
    // Off by default; decode-only (prefill-shaped forcing would trip the
    // assembler's decode-pad/prefill-row invariant).
    if (const char *fp = std::getenv("TND_EP_CONVOY_FORCE_PAD_TOKENS")) {
      const int32_t n = std::atoi(fp);
      if (n > 0) {
        convoy_force_pad_tokens_ = n;
        std::fprintf(stderr,
                     TND_TAG_SERVE_CONVOY "[tnd] EP convoy FORCE-PAD ACTIVE: +%d pad tokens on "
                     "every decode step (TND_EP_CONVOY_FORCE_PAD_TOKENS — "
                     "test-only probe, NOT for production)\n",
                     n);
      }
    }
    // EP aligned admission, decided by auto-config in
    // convoy_config_from_env (convoy_align_choice). The gate starts open: the
    // group starts idle, and an idle group admits at once
    // (convoy_align_release).
    convoy_align_hold_ = convoy_->config().align_hold_max;
    if (!convoy_->config().align_log.empty())
      std::fprintf(stderr, "%s\n", convoy_->config().align_log.c_str());
    // TND_V4_CONTEXT_BATCH: DeepSeek-V4 runs every context row of a step
    // (first position > 0) in ONE forward, so the convoy counts them once
    // (ep_row_shape.h). The Python runner reads the same variable.
    if (const char *cb = std::getenv("TND_V4_CONTEXT_BATCH")) {
      // exactly "1", as the Python side (`context_batch_on`) accepts
      convoy_merge_context_rows_ = cb[0] == '1' && cb[1] == '\0';
      if (convoy_merge_context_rows_)
        std::fprintf(stderr,
                     TND_TAG_SERVE_CONVOY "[tnd] EP convoy: context rows count as ONE forward "
                     "(TND_V4_CONTEXT_BATCH=1)\n");
    }
    // F2: the convoy prompt cap (convoy_prefill_cap_choice). None by default:
    // on 4x B300 EP4 (node A/B 2026-11-24) a
    // cap derived from the step-time fit cost q_mt4 -17.6 % and lg4 c128 -4.5 %
    // against none. TND_EP_CONVOY_PREFILL_CAP=N (A/B only) caps each prefill
    // row's per-step chunk at N by WRAPPING the public SchedulerPolicy::chunk_fn
    // (scheduler internals untouched; composes with any previously registered
    // chunk_fn); the remainder prefills across later steps via the scheduler's
    // chunk continuation.
    {
      const tnd::ConvoyPrefillCapChoice capc = tnd::convoy_prefill_cap_choice(
          convoy_->world_size(), std::getenv("TND_EP_CONVOY_PREFILL_CAP"));
      std::fprintf(stderr, TND_TAG_SERVE_CONVOY "[tnd] %s\n", capc.log_line.c_str());
      const std::vector<int32_t> buckets0 = engine_.prefill_chunk_buckets();
      if (capc.fixed > 0) {
        convoy_prompt_cap_ = std::make_shared<std::atomic<int32_t>>(capc.fixed);
        tnd::SchedulerPolicy pol = engine_.scheduler_policy();
        auto inner = pol.chunk_fn; // may be empty (C++ serve default)
        auto capp = convoy_prompt_cap_;
        auto clamps = std::make_shared<std::atomic<uint64_t>>(0);
        pol.chunk_fn = [capp, inner, clamps](const tnd::RequestView &v,
                                             int32_t budget) -> int32_t {
          const int32_t cap = capp->load(std::memory_order_relaxed);
          // No cap: exactly what the scheduler does with no wrapper.
          if (cap <= 0)
            return inner ? inner(v, budget) : budget;
          // Preserve the scheduler's default chunk when no inner policy is
          // registered: decodes keep exactly their 1 token (never inflated),
          // prefills keep their remaining length; only the cap SHRINKS a
          // chunk. (The serve path runs no spec-decode and no overlap, so the
          // default is prompt+output-computed; the scheduler's own
          // token-budget clamp still applies after this returns.)
          int32_t want = inner ? inner(v, budget)
                               : (v.num_prompt_tokens + v.num_output_tokens -
                                  v.num_computed_tokens);
          // A decode row owes one token; a speculative verify row owes one
          // plus its drafts, which this default formula cannot see. Neither
          // is a prefill chunk, so neither is capped (returning the budget
          // leaves the scheduler's own row size in force).
          if (!inner && want <= 1)
            return budget;
          if (want > cap) {
            const uint64_t n = clamps->fetch_add(1) + 1;
            if (n <= 8 || (n & 0x3FF) == 0) { // loud, but rate-limited
              std::fprintf(stderr,
                           TND_TAG_SERVE_CONVOY "[tnd] EP convoy PREFILL-CAP: prefill chunk %d -> "
                           "%d tokens (the rest continues next step) "
                           "[clamp #%llu]\n",
                           want, cap, static_cast<unsigned long long>(n));
              std::fflush(stderr);
            }
            want = cap;
          }
          return want;
        };
        engine_.set_scheduler_policy(std::move(pol));
        const int32_t cap = capc.fixed;
        std::fprintf(stderr,
                     TND_TAG_SERVE_CONVOY "[tnd] EP convoy PREFILL-CAP ACTIVE: %d tokens per "
                     "prefill row per step (TND_EP_CONVOY_PREFILL_CAP)\n",
                     cap);
        // Chunk buckets above the cap can never be a chunk size now. Drop
        // them: if every bucket were above the cap, the scheduler would cut
        // each non-final chunk (at most `cap` tokens) to 0 on every step,
        // and a prompt longer than the cap would never run.
        if (!buckets0.empty() && buckets0.back() > cap) {
          std::vector<int32_t> kept;
          for (const int32_t b : buckets0) {
            if (b <= cap)
              kept.push_back(b);
          }
          engine_.set_prefill_chunk_buckets(kept);
          std::fprintf(stderr,
                       TND_TAG_SERVE_CONVOY "[tnd] EP convoy PREFILL-CAP: dropped the prefill chunk "
                       "buckets above %d tokens (%zu of %zu kept)\n",
                       cap, kept.size(), buckets0.size());
        }
      }
    }
    std::fflush(stderr);
  }

  // Auto-config's prefill ITL target (SchedulerCore::set_prefill_itl_auto):
  // with no operator value, the depth-aware cap's target is k x the fitted
  // decode step, derived per step once the depth fit is ready.
  if (!itl_target_env_set) {
    if (convoy_ != nullptr) {
      // F4.2: keep feeding the depth-free fit anyway. No cap follows -- the depth
      // fit needs depth work a rank does not know, so no auto ITL target is armed
      // -- but the host-tier spill gate reads R (recompute us per block) from
      // this fit, and with no samples it fell back to the start-time floor.
      observe_prefill_steps_ = true;
      std::fprintf(stderr,
                   TND_TAG_SERVE_PREFILL "[tnd] auto-config: prefill ITL target not derived -- the EP "
                   "convoy feeds the step-time model no depth (a rank does not "
                   "know the group's deepest prompt), so the depth fit never "
                   "forms; the depth-free fit is still fed for the host-tier "
                   "spill gate's R\n");
    } else {
      engine_.set_prefill_itl_auto(true);
      observe_prefill_steps_ = true;
      std::fprintf(stderr,
                   TND_TAG_SERVE_PREFILL "[tnd] auto-config: prefill ITL target = %g x decode step, "
                   "derived once %lld prompt steps past context 0 are timed; "
                   "then each prompt chunk next to decode rows is cut to the "
                   "rows its start depth allows (k = 1 + 1/%g: a cut prompt's "
                   "prefill time grows by at most %g %%; UNMEASURED); not with "
                   "window planes (DeepSeek-V4 keeps its measured prompt step: "
                   "SchedulerCore::prefill_itl_auto_active)\n",
                   tnd::PrefillBudgetModel::kAutoItlStepMultiple,
                   static_cast<long long>(tnd::PrefillBudgetModel::kMinDepthSamples),
                   tnd::PrefillBudgetModel::kAutoItlTtftShare,
                   100.0 * tnd::PrefillBudgetModel::kAutoItlTtftShare);
    }
    std::fflush(stderr);
  }
  // Cold-burst decode hold (SchedulerCore::set_decode_gap_bound_ms). A step that carries an
  // intermediate chunk of a long prompt leaves its decode rows for a later
  // step while every stream's token gap stays under the bound.
  // TND_DECODE_GAP_MS=<ms> turns it on (DecodeHold::kMeasuredBoundMs, 1,000,
  // is the bound measured); unset or 0 = off. OFF BY DEFAULT: on one B200,
  // V4-Flash, served j4, it moved cold TTFT p50 20.75 -> 20.65 s at a
  // 4,096-row budget (two runs each); at 8,192 three runs on gave 15.6 / 15.6
  // / 17.5 s against 15.8 / 15.8 s off, j4 tok/s 251.7 against 255.2, and the
  // worst token gap rose from 0.29 s to 1.07-2.20 s. A decode row riding an
  // eager prompt step costs that step about 1 %, so holding it cannot buy
  // more.
  {
    double gap_ms = 0.0;
    const char *dg = std::getenv("TND_DECODE_GAP_MS");
    if (dg && dg[0] != '\0') {
      char *end = nullptr;
      const double v = std::strtod(dg, &end);
      if (end == dg || *end != '\0' || !std::isfinite(v))
        std::fprintf(stderr,
                     TND_TAG_SERVE_LOOP "[tnd] TND_DECODE_GAP_MS='%s' IGNORED: not a number\n", dg);
      else
        gap_ms = v > 0.0 ? v : 0.0;
    }
    engine_.set_decode_gap_bound_ms(gap_ms);
    if (gap_ms > 0.0)
      std::fprintf(stderr,
                   TND_TAG_SERVE_LOOP "[tnd] cold-burst decode hold: a step with an unfinished "
                   "long prompt leaves its decode rows for a later step while "
                   "each stream's token gap stays under %.0f ms "
                   "(TND_DECODE_GAP_MS; 0 = off)\n",
                   gap_ms);
    else
      std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] cold-burst decode hold: off (TND_DECODE_GAP_MS "
                           "unset or 0; measured neutral on cold TTFT)%s\n",
                   convoy_ ? "; under the EP convoy keep it off, unmeasured" : "");
  }
}

ServeLoop::~ServeLoop() { stop(); }

SubmitResult ServeLoop::submit(std::vector<int32_t> prompt_tokens,
                               ServerSamplingParams sp,
                               std::vector<std::string> stop_strings,
                               std::shared_ptr<RequestSink> sink,
                               uint64_t handler_entry_ns,
                               AdmissionDeadline deadline,
                               std::shared_ptr<tnd::GrammarState> grammar,
                               const tnd_request_ctx *ctx) {
  std::lock_guard<std::mutex> lk(mu_);
  // The check and the push are one critical section: acceptance closes under
  // mu_ before stop() drains, so a request enqueued here is always drained by
  // someone. A refusal enqueues nothing and allocates no ReqState, and the
  // caller owns that request's single terminal.
  if (!accepting_ || draining_.load(std::memory_order_relaxed))
    return SubmitResult{};
  const uint64_t now = now_ns();
  const int64_t ahead = never_placed_.load(std::memory_order_relaxed);
  const uint64_t interval = admit_interval_ns_.load(std::memory_order_relaxed);
  // The queue cap, for every request. The increment below is under
  // the same lock, so never_placed_ cannot pass the cap between two submits.
  const int64_t cap = queue_cap_.load(std::memory_order_relaxed);
  // The pool check counts each waiting request's own prompt and max_tokens.
  // Counting every request at the per-sequence cap refused a burst of 128
  // short requests on 1x RTX 5090 (Qwen3-8B, 512 in + 128 out, develop
  // 141c840): the cap was 84 and 44 of 128 got 503, though all 128 fit the
  // pool many times over.
  const int64_t need = queue_blocks_for(static_cast<int64_t>(prompt_tokens.size()),
                                        sp.max_new_tokens, cfg_.block_size,
                                        cfg_.max_blocks_per_seq);
  const int64_t blocks_ahead = never_placed_blocks_.load(std::memory_order_relaxed);
  const int64_t held = held_blocks_.load(std::memory_order_relaxed);
  if (cap > 0 && ahead >= cap && blocks_ahead + need > held) {
    SubmitResult r;
    r.refused = true;
    r.refusal.queue_cap = static_cast<uint64_t>(ahead);
    r.refusal.blocks_waiting = static_cast<uint64_t>(blocks_ahead);
    r.refusal.blocks_needed = static_cast<uint64_t>(need);
    r.refusal.blocks_held = static_cast<uint64_t>(std::max<int64_t>(0, held));
    r.refusal.deadline_ms = deadline.budget_ms;
    const uint64_t start = deadline.stated() ? deadline.start_ns : handler_entry_ns;
    r.refusal.waited_ms = start != 0 && now > start ? (now - start) / 1000000ull : 0;
    r.refusal.requests_ahead = static_cast<uint64_t>(ahead);
    // The wait predicted for a request that joins now: the requests ahead
    // times the measured mean time per admission. Before the first admission
    // nothing is measured; the answer is then 1,000 ms, because one second is
    // the smallest non-zero value a Retry-After header can carry. It is the
    // header's unit, not a tuned number.
    r.refusal.retry_after_ms =
        interval > 0 ? (static_cast<uint64_t>(ahead) * interval + 999999ull) / 1000000ull
                     : 1000ull;
    return r;
  }
  if (deadline.stated()) {
    // Refuse now what the queue cannot admit in time. Both inputs are
    // measured: the requests ahead, and the mean time per admission over the
    // last max_num_seqs admissions. With nothing ahead, or nothing measured
    // yet, the request is queued and expire_deadlines bounds its wait.
    if (ahead > 0 && interval > 0) {
      const uint64_t predicted_ns = static_cast<uint64_t>(ahead) * interval;
      if (now + predicted_ns > deadline.at_ns()) {
        SubmitResult r;
        r.refused = true;
        r.refusal.deadline_ms = deadline.budget_ms;
        r.refusal.waited_ms = now > deadline.start_ns ? (now - deadline.start_ns) / 1000000ull : 0;
        r.refusal.requests_ahead = static_cast<uint64_t>(ahead);
        r.refusal.retry_after_ms = (predicted_ns + 999999ull) / 1000000ull;
        return r;
      }
    }
  }
  // A context that already has an id got it from reserve_req_id(), before the
  // first `admit` call; the request keeps it.
  uint64_t id = (ctx != nullptr && ctx->req_id != 0) ? ctx->req_id : next_req_id_++;
  ttft_profiler().on_submit(id, now);
  Pending p{id, std::move(prompt_tokens), sp, std::move(stop_strings), std::move(sink),
            handler_entry_ns, deadline, now, need, std::move(grammar)};
  if (ctx) [[unlikely]] {
    p.ctx = std::make_unique<tnd_request_ctx>(*ctx);
    p.ctx->struct_size = sizeof(tnd_request_ctx);
    p.ctx->req_id = id;
  }
  admit_queue_.push(std::move(p));
  never_placed_.fetch_add(1, std::memory_order_relaxed);
  never_placed_blocks_.fetch_add(need, std::memory_order_relaxed);
  cv_.notify_one();
  SubmitResult ok;
  ok.id = id;
  ok.accepted = true;
  return ok;
}

uint64_t ServeLoop::reserve_req_id() {
  std::lock_guard<std::mutex> lk(mu_);
  return next_req_id_++;
}

int64_t queue_cap_sessions(int max_num_seqs, int64_t num_total_blocks, int64_t host_block_slots,
                           int64_t blocks_per_session) {
  const int64_t held = std::max<int64_t>(0, num_total_blocks) + std::max<int64_t>(0, host_block_slots);
  const int64_t sessions = blocks_per_session > 0 ? held / blocks_per_session : 0;
  return std::max<int64_t>(max_num_seqs, sessions);
}

int64_t queue_session_blocks(int max_num_seqs, int64_t num_total_blocks, int max_blocks_per_seq,
                             int64_t observed_blocks) {
  int64_t blocks = observed_blocks > 0
                       ? observed_blocks
                       : std::max<int64_t>(0, num_total_blocks) / std::max(1, max_num_seqs);
  if (max_blocks_per_seq > 0)
    blocks = std::min<int64_t>(blocks, max_blocks_per_seq);
  return std::max<int64_t>(1, blocks);
}

int64_t http_worker_threads() {
  if (const char *env = std::getenv("TND_SERVER_HTTP_THREADS")) {
    char *end = nullptr;
    const unsigned long v = std::strtoul(env, &end, 10);
    if (end != env && v > 0)
      return static_cast<int64_t>(v);
  }
  return 256;
}

int64_t queue_cap_within_http(int64_t cap, int64_t cap_at_longest, int64_t http_threads,
                              int max_num_seqs) {
  const int64_t room = http_threads - max_num_seqs - kHttpControlWorkers;
  return std::max(std::min(cap, room), cap_at_longest);
}

int64_t queue_blocks_for(int64_t prompt_tokens, int64_t max_new_tokens, int block_size,
                         int max_blocks_per_seq) {
  const int64_t bs = std::max(1, block_size);
  if (max_new_tokens <= 0 && max_blocks_per_seq > 0)
    return max_blocks_per_seq;
  const int64_t tokens = std::max<int64_t>(0, prompt_tokens) + std::max<int64_t>(0, max_new_tokens);
  const int64_t blocks = std::max<int64_t>(1, (tokens + bs - 1) / bs);
  return max_blocks_per_seq > 0 ? std::min<int64_t>(blocks, max_blocks_per_seq) : blocks;
}

void ServeLoop::refresh_queue_cap_(const char *why) {
  const int64_t blocks = engine_.num_total_blocks();
  const int64_t held = std::max<int64_t>(0, blocks) + std::max<int64_t>(0, host_block_slots_);
  held_blocks_.store(held, std::memory_order_relaxed);
  const int64_t observed = observed_session_blocks_.load(std::memory_order_relaxed);
  const int64_t session =
      queue_session_blocks(cfg_.max_num_seqs, blocks, cfg_.max_blocks_per_seq, observed);
  const int64_t threads = http_worker_threads();
  const int64_t cap = queue_cap_within_http(
      queue_cap_sessions(cfg_.max_num_seqs, blocks, host_block_slots_, session),
      queue_cap_sessions(cfg_.max_num_seqs, blocks, host_block_slots_, cfg_.max_blocks_per_seq),
      threads, cfg_.max_num_seqs);
  if (queue_cap_.exchange(cap, std::memory_order_relaxed) == cap)
    return;
  // The mean length moves a little with every turn: a line per change would
  // print for the whole run.
  const int64_t logged = queue_cap_logged_.load(std::memory_order_relaxed);
  if (logged > 0 && cap < 2 * logged && 2 * cap > logged)
    return;
  queue_cap_logged_.store(cap, std::memory_order_relaxed);
  std::fprintf(stderr,
               TND_TAG_SERVE_REQUEST "[tnd] auto-config: queue cap = %lld waiting requests -- max(max_num_seqs %d, "
               "(%lld GPU KV blocks + %lld host tier slots) / %lld blocks a session (%s) = %lld "
               "sessions), at most what %lld HTTP threads hold beside %d running requests and "
               "%lld control threads; past it a request waits while the waiting requests' prompts "
               "and max_tokens fit those blocks, else it gets HTTP 503 with Retry-After (%s)\n",
               static_cast<long long>(cap), cfg_.max_num_seqs, static_cast<long long>(blocks),
               static_cast<long long>(host_block_slots_), static_cast<long long>(session),
               observed > 0 ? "the mean of the conversations that came back"
                            : "the GPU pool's share per row, UNMEASURED; no conversation came back yet",
               static_cast<long long>(held / session),
               static_cast<long long>(threads), cfg_.max_num_seqs,
               static_cast<long long>(kHttpControlWorkers), why);
}

void ServeLoop::note_session_length_() {
  const tnd::KvDemand::Stats d = engine_.kv_demand_stats();
  const int64_t block = std::max<int64_t>(1, cfg_.block_size);
  const int64_t seen =
      d.conversations > 0 ? (d.tokens / d.conversations + block - 1) / block : 0;
  if (observed_session_blocks_.exchange(seen, std::memory_order_relaxed) != seen)
    refresh_queue_cap_("the conversations' mean length changed");
}

bool ServeLoop::grow_kv_blocks(int32_t new_num_blocks) {
  const bool grew = engine_.grow_blocks(new_num_blocks);
  if (grew)
    refresh_queue_cap_("KV pool grew");
  return grew;
}

void ServeLoop::request_abort(uint64_t req_id) {
  std::lock_guard<std::mutex> lk(mu_);
  cancel_set_.insert(req_id);
  cv_.notify_one();
}

bool kv_admission_auto_on(bool enable_caching) {
  if (!enable_caching || tnd::convoy_env_present())
    return false;
  const char *tp = std::getenv("TND_TP_WORLD_SIZE");
  return tp == nullptr || tp[0] == '\0' || std::atoi(tp) <= 1;
}

// The settings the Python sampler applies to a whole batch at once on its
// scalar path: temperature, top_p, top_k, min_p, the three penalties, logprobs.
// When every row of a step agrees on these, the step is "uniform" and is
// sampled exactly as it was before per-row sampling existed (one
// SamplingParams, CUDA graph included). seed, ignore_eos, max_new_tokens,
// min_tokens and stop strings are per row on every path and are not compared.
bool ServeLoop::same_batch_sampling(const ServerSamplingParams &a,
                                    const ServerSamplingParams &b) {
  return a.temperature == b.temperature && a.top_p == b.top_p &&
         a.top_k == b.top_k && a.min_p == b.min_p &&
         a.repetition_penalty == b.repetition_penalty &&
         a.frequency_penalty == b.frequency_penalty &&
         a.presence_penalty == b.presence_penalty && a.logprobs == b.logprobs;
}

void ServeLoop::admit_one(Pending &p) {
  const uint64_t admit_ns = now_ns();
  ttft_profiler().on_admit(p.req_id, admit_ns, ttft_profiler().step_idx + 1);
  // The engine gets what is left of a stated deadline, counted from now, which
  // is the request's arrival_time_ns there (RequestState::deadline_ms). At
  // least 1, because 0 means "none stated"; a deadline already past is
  // finished by the next expire_deadlines().
  int64_t deadline_ms = 0;
  if (p.deadline.stated()) {
    const uint64_t at = p.deadline.at_ns();
    deadline_ms = std::max<int64_t>(
        1, at > admit_ns ? static_cast<int64_t>((at - admit_ns) / 1000000ull) : 0);
    deadlines_.emplace(at, p.req_id);
  }
  // K per request: the server's K for a request a verify row answers exactly,
  // 0 for any other (ServerSamplingParams::no_draft_reason). A grammar request
  // (structured output) is one of the others: its mask is one row of the
  // bitmask per request, and a verify row spans K + 1 positions.
  int32_t spec_k = cfg_.num_spec_tokens;
  if (spec_k > 0) {
    ++spec_admitted_;
    const bool allow_non_greedy = spec_non_greedy_verify_enabled();
    const char *why = p.grammar
                          ? "a grammar (structured output) constrains its tokens"
                          : p.sp.no_draft_reason(allow_non_greedy);
    if (why != nullptr) {
      spec_k = 0;
      ++spec_no_draft_;
      // Logged at 1, 10, 100, ... such requests: enough to see it, never a line per request.
      uint64_t pow10 = 1;
      while (pow10 * 10 <= spec_no_draft_)
        pow10 *= 10;
      if (spec_no_draft_ == pow10)
        std::fprintf(stderr,
                     TND_TAG_MTP_ADMIT "[tnd] request %llu takes no draft (K=0): %s. It keeps "
                     "its own sampling and runs at plain speed. %llu of %llu requests "
                     "admitted so far take no draft\n",
                     static_cast<unsigned long long>(p.req_id), why,
                     static_cast<unsigned long long>(spec_no_draft_),
                     static_cast<unsigned long long>(spec_admitted_));
    }
  }
  engine_.add_request_raw(p.req_id, p.tokens.data(),
                          static_cast<int32_t>(p.tokens.size()),
                          p.sp.max_new_tokens, TaskType::GENERATE,
                          std::move(p.grammar), // structured output; null for most
                          spec_k, // #7: K draft tokens per step, 0 = no draft
                          p.ctx ? cache_key_lo(*p.ctx) : 0,
                          p.ctx ? cache_key_hi(*p.ctx) : 0,
                          // EOS floor (plan-2026-11-15 §6): the min_tokens
                          // floor of fan_out / fan_out_async clears an EOS
                          // finish below it; a request that ignores EOS never
                          // finishes on EOS, so it has none.
                          p.sp.ignore_eos ? 0 : p.sp.min_tokens, deadline_ms,
                          p.ctx ? p.ctx->priority : 0); // request priority; 0 = FCFS
  ReqState st;
  DecodeStreamFns stream;
  if (decode_stream_factory_)
    stream = decode_stream_factory_(p.sp.skip_special_tokens);
  if (stream.step) {
    st.detok.reset(
        new IncrementalDetokenizer(std::move(stream), std::move(p.stop_strings)));
  } else {
    const DecodeFn &decode =
        (!p.sp.skip_special_tokens && decode_keep_special_) ? decode_keep_special_ : decode_;
    st.detok.reset(
        new IncrementalDetokenizer(decode, std::move(p.stop_strings)));
  }
  st.sink = std::move(p.sink);
  st.sp = p.sp;
  st.handler_entry_ns = p.handler_entry_ns;
  st.deadline = p.deadline;
  st.submit_ns = p.submit_ns;
  st.queue_blocks = p.queue_blocks;
  if (ev_ops_ != nullptr)
    ev_admit_(p.req_id, p.ctx ? p.ctx->tenant_id : 0); // null ctx = the zero context: no tenant
  st.prompt_tokens = p.tokens.size();
  st.first_block_key = first_block_key(p.tokens.data(), p.tokens.size());
  states_.emplace(p.req_id, std::move(st));
}

std::string ServeLoop::length_refusal(int64_t prompt_tokens, int max_new_tokens) const {
  const int64_t out = max_new_tokens > 0 ? max_new_tokens : 0;
  const int64_t needed = prompt_tokens + out;
  const int64_t seq_capacity =
      static_cast<int64_t>(cfg_.max_blocks_per_seq) * cfg_.block_size;
  if (seq_capacity > 0 && needed > seq_capacity)
    return "prompt (" + std::to_string(prompt_tokens) + ") + max_new_tokens (" +
           std::to_string(out) + ") = " + std::to_string(needed) +
           " exceeds this engine's per-sequence capacity of " + std::to_string(seq_capacity) +
           " tokens (max_blocks_per_seq=" + std::to_string(cfg_.max_blocks_per_seq) +
           " x block_size=" + std::to_string(cfg_.block_size) + ")";
  // The per-sequence cap follows the auto-config's pool estimate, which can be
  // above the pool the runner measured (1x RTX 5070 Ti, Llama-3.2-3B: cap
  // 71,360, pool 63,744 tokens: a 70,002-token prompt got 200 with no text) or
  // missing (TP: cap 131,072, pool 50,928 tokens: 60k prompts waited forever).
  // A sequence needs all its blocks in the pool, so past the ceiling it never
  // runs.
  const int64_t bs = std::max(1, cfg_.block_size);
  const int64_t ceiling_blocks = engine_.kv_pool_ceiling_blocks();
  if (ceiling_blocks > 0 && (needed + bs - 1) / bs > ceiling_blocks)
    return "prompt (" + std::to_string(prompt_tokens) + ") + max_new_tokens (" +
           std::to_string(out) + ") = " + std::to_string(needed) +
           " exceeds this engine's KV pool of " + std::to_string(ceiling_blocks * bs) +
           " tokens (" + std::to_string(ceiling_blocks) + " blocks x block_size=" +
           std::to_string(cfg_.block_size) + ", with what KV growth may still map)";
  if (atomic_prefill_ &&
      needed + cfg_.max_num_seqs - 1 > static_cast<int64_t>(cfg_.max_num_tokens))
    return "prompt (" + std::to_string(prompt_tokens) + ") + max_new_tokens (" +
           std::to_string(out) + ") cannot fit one step (max_num_tokens=" +
           std::to_string(cfg_.max_num_tokens) + ", max_num_seqs=" +
           std::to_string(cfg_.max_num_seqs) + ") under atomic prefill";
  return {};
}

void ServeLoop::admit_pending() {
  // A new driver iteration: its OPERATIONS records get a stamp of their own.
  if (ev_ops_ != nullptr)
    ev_stamp_ns_ = 0;
  std::vector<Pending> batch;
  {
    std::lock_guard<std::mutex> lk(mu_);
    while (!admit_queue_.empty()) {
      batch.push_back(std::move(admit_queue_.front()));
      admit_queue_.pop();
    }
  }

  // Every request that passes the capacity checks is admitted. Its sampling
  // settings travel per row (step_once fills RowSampling), so requests with
  // different settings share a step; nothing waits for another request's
  // settings to drain.
  for (auto &p : batch) {
    // THE ENGINE'S DECLARED PER-SEQUENCE CAPACITY IS A LIMIT, NOT A HINT.
    //
    // `max_blocks_per_seq` blocks of `block_size` tokens is what every per-row
    // buffer is sized for: the block-table row, the CUDA-graph slot map, and
    // (on the default path, where serve.py derives the cap from the model's own
    // config) the rotary cache the model indexes with the row's positions.
    //
    // Nothing checked it. Run 31900202711 admitted a 35,249-token prompt into a
    // 32,768-token capacity (Qwen2.5-7B, --max-blocks-per-seq 2048) and the
    // forward died inside a device-side assert:
    //
    //   IndexKernelUtils.cu:16: vectorized_gather_kernel: Assertion
    //   `ind >= 0 && ind < ind_dim_size` failed
    //
    // A device-side assert poisons the CUDA context: every one of the 256
    // in-flight requests failed, the server never recovered, and the arm
    // reported completed=0/256. One over-long request cost every concurrent
    // user their answer and killed the process.
    //
    // Checked BEFORE the atomic-prefill test below because it is the more
    // fundamental limit (structural capacity, not a scheduling mode) and it
    // applies on every path. Prompt + max_new_tokens, because the generated
    // tokens occupy the same per-sequence blocks — the same accounting vLLM
    // reports as "maximum context length ... however you requested".
    //
    // Atomic prefill: reject what can never be scheduled. The scheduler defers
    // a partial row rather than chunking it, so a row whose worst case
    // (whole prompt at admission; prompt + generated output on a
    // preempt-resume re-prefill) exceeds what one step can hold — alongside a
    // full decode cohort of max_num_seqs-1 single-token rows — would sit at
    // the head of the queue forever and block everything behind it. Failing
    // it now, with a name, is the honest terminal.
    //
    // Both checks live in length_refusal, which the HTTP handlers also call
    // before submit, so a client gets HTTP 400 and the request never queues
    //. This copy stays for callers that submit without the HTTP
    // layer.
    const std::string why =
        length_refusal(static_cast<int64_t>(p.tokens.size()), p.sp.max_new_tokens);
    if (!why.empty()) {
      std::fprintf(stderr, TND_TAG_SERVE_REQUEST "[tnd] REJECT req %llu: %s\n",
                   static_cast<unsigned long long>(p.req_id), why.c_str());
      finish_pending(p, TerminalSlot::kFailed400, "prompt_too_long");
      continue;
    }
    admit_one(p);
  }
}

void ServeLoop::drain_cancellations() {
  std::vector<uint64_t> ids;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (cancel_set_.empty())
      return;
    ids.assign(cancel_set_.begin(), cancel_set_.end());
    cancel_set_.clear();
  }
  // A cancelled request may sit in either of two containers. Every one of them
  // has to be reached, or the request has no terminal at all: it would keep its
  // HTTP worker parked and, for a queued entry, still burn a full generation
  // for a client that is already gone. Removal happens before the terminal is
  // recorded, so nothing can record a second one for the same id.
  std::unordered_set<uint64_t> remaining(ids.begin(), ids.end());

  // 1. Admitted and running.
  for (uint64_t id : ids) {
    auto it = states_.find(id);
    if (it == states_.end())
      continue;
    engine_.abort_request(id);
    remaining.erase(id);
    // The sink keeps the "stop" string it has always sent; only the metric
    // records that this was a cancellation. finish_request drains the
    // detokenizer and reports usage first.
    finish_request(id, it->second, TerminalSlot::kFailedCancelled, "stop");
    states_.erase(it);
  }
  if (remaining.empty())
    return;

  // 2. Still queued, never admitted. Collect under mu_, finish outside it.
  std::vector<Pending> cancelled;
  {
    std::lock_guard<std::mutex> lk(mu_);
    std::queue<Pending> keep;
    while (!admit_queue_.empty()) {
      Pending &p = admit_queue_.front();
      if (remaining.count(p.req_id) != 0)
        cancelled.push_back(std::move(p));
      else
        keep.push(std::move(p));
      admit_queue_.pop();
    }
    admit_queue_.swap(keep);
  }

  for (auto &p : cancelled)
    finish_pending(p, TerminalSlot::kFailedCancelled, "stop");
}

void ServeLoop::expire_deadlines() {
  if (deadlines_.empty())
    return; // no request stated a deadline: no clock read, nothing changes
  const uint64_t now = now_ns();
  while (!deadlines_.empty() && deadlines_.top().first <= now) {
    const uint64_t rid = deadlines_.top().second;
    deadlines_.pop();
    auto it = states_.find(rid);
    // Gone already, or placed in time. A placed request runs on: the deadline
    // bounds the wait for admission, not the generation.
    if (it == states_.end() || it->second.cached_tokens >= 0)
      continue;
    ReqState &st = it->second;
    QueueRefusal r;
    r.deadline_ms = st.deadline.budget_ms;
    r.waited_ms = (now - st.deadline.start_ns) / 1000000ull;
    // Ahead of it: every request submitted earlier (ids grow with submission)
    // that the scheduler has also never placed. Counted here, once per expired
    // request, so no step pays for it.
    for (const auto &kv : states_)
      if (kv.first < rid && kv.second.cached_tokens < 0)
        ++r.requests_ahead;
    r.retry_after_ms = retry_after_ms_(r.waited_ms);
    engine_.abort_request(rid); // frees the waiting request's blocks
    std::fprintf(stderr,
                 TND_TAG_SERVE_REQUEST "[tnd] QUEUE TIMEOUT req %llu: waited %llu ms, past its %llu ms "
                 "deadline (X-Request-Deadline-Ms); %llu requests were ahead; "
                 "answered 503, Retry-After %llu ms\n",
                 static_cast<unsigned long long>(rid),
                 static_cast<unsigned long long>(r.waited_ms),
                 static_cast<unsigned long long>(r.deadline_ms),
                 static_cast<unsigned long long>(r.requests_ahead),
                 static_cast<unsigned long long>(r.retry_after_ms));
    if (st.sink)
      st.sink->on_refused(rid, r);
    finish_request(rid, st, TerminalSlot::kFailedTimeout, "queue_timeout");
    states_.erase(it);
  }
}

// When a client whose deadline passed can try again: the larger of two
// measured numbers. One is the wait predicted for a request that joins the
// queue now (submit's formula). The other is how long this request itself
// waited without being placed: the mean interval comes from past admissions,
// so while the queue is stalled it reads too low, and the request's own wait
// is the newer evidence.
uint64_t ServeLoop::retry_after_ms_(uint64_t waited_ms) const {
  const int64_t ahead = never_placed_.load(std::memory_order_relaxed);
  const uint64_t interval = admit_interval_ns_.load(std::memory_order_relaxed);
  const uint64_t predicted_ms =
      ahead > 0 ? (static_cast<uint64_t>(ahead) * interval + 999999ull) / 1000000ull : 0;
  return std::max(predicted_ms, waited_ms);
}

void ServeLoop::record_admission_(const ReqState &st, uint64_t now) {
  never_placed_.fetch_sub(1, std::memory_order_relaxed);
  never_placed_blocks_.fetch_sub(st.queue_blocks, std::memory_order_relaxed);
  const uint64_t since = std::max(last_place_ns_, st.submit_ns);
  const uint64_t interval = now > since ? now - since : 0;
  last_place_ns_ = now;
  if (admit_ring_.empty())
    admit_ring_.assign(static_cast<size_t>(std::max(1, cfg_.max_num_seqs)), 0);
  if (admit_ring_n_ < admit_ring_.size())
    ++admit_ring_n_;
  else
    admit_ring_sum_ -= admit_ring_[admit_ring_pos_];
  admit_ring_[admit_ring_pos_] = interval;
  admit_ring_sum_ += interval;
  admit_ring_pos_ = (admit_ring_pos_ + 1) % admit_ring_.size();
  admit_interval_ns_.store(admit_ring_sum_ / admit_ring_n_, std::memory_order_relaxed);
}

void ServeLoop::process_finished() {
  for (const auto &f : finished_info_) {
    auto it = states_.find(f.req_id);
    if (it == states_.end())
      continue;
    // Length finish: num_gen reached the request's max_new_tokens, or the
    // scheduler ended a request that outgrew the whole KV pool (pool_limit).
    // Otherwise (EOS detected by the engine) treat as a stop. The
    // detokenizer-driven stop-string path retires its own requests before
    // they reach here.
    const bool length =
        f.pool_limit || (f.num_gen >= it->second.sp.max_new_tokens);
    const char *reason = length ? "length" : "stop";
    finish_request(f.req_id, it->second,
                   length ? TerminalSlot::kSuccessLength
                          : TerminalSlot::kSuccessStop,
                   reason);
    if (stage_profiler().enabled)
      stage_profiler().retire(f.req_id);
    states_.erase(it);
  }
}

// Per-row sampling settings for batch_, in batch-row order. See step_once()
// for the contract (pad rows neutral, a real row with no state throws, step_sp_
// is the first real row's settings with seed -1 and ignore_eos false).
void ServeLoop::fill_rows(RowSampling &rows) {
  const int32_t n_rows = batch_.num_reqs;
  const bool have_rows = (n_rows > 0 && batch_.req_ids != nullptr);
  if (!have_rows)
    return;
  const size_t need = static_cast<size_t>(n_rows);
  if (need > row_seeds_.size()) {
    row_seeds_.resize(need, -1);
    row_temperature_.resize(need, 0.0f);
    row_top_p_.resize(need, 1.0f);
    row_top_k_.resize(need, -1);
    row_min_p_.resize(need, 0.0f);
    row_ignore_eos_.resize(need, 0);
  }
  const ServerSamplingParams *first = nullptr;
  bool uniform = true;
  for (int32_t i = 0; i < n_rows; ++i) {
    const size_t k = static_cast<size_t>(i);
    const uint64_t rid = batch_.req_ids[i];
    auto it = states_.find(rid);
    if (it != states_.end()) {
      const ServerSamplingParams &sp = it->second.sp;
      row_seeds_[k] = static_cast<int64_t>(sp.seed);
      row_temperature_[k] = sp.temperature;
      row_top_p_[k] = sp.top_p;
      row_top_k_[k] = sp.top_k;
      row_min_p_[k] = sp.min_p;
      row_ignore_eos_[k] = sp.ignore_eos ? 1 : 0;
      if (first == nullptr)
        first = &sp;
      else if (uniform && !same_batch_sampling(*first, sp))
        uniform = false;
      continue;
    }
    // A convoy pad row has no request: neutral values. Its output is dropped
    // after the forward, and a seed here would make every pad row read as
    // seeded, which loses the mask that keeps unseeded rows on their own
    // noise stream.
    if (tnd::BatchAssembler::is_pad_req_id(rid, batch_rows_)) {
      row_seeds_[k] = -1;
      row_temperature_[k] = 0.0f;
      row_top_p_[k] = 1.0f;
      row_top_k_[k] = -1;
      row_min_p_[k] = 0.0f;
      row_ignore_eos_[k] = 0;
      continue;
    }
    // A REAL request with no state is an invariant failure, not a default.
    // Any substitute silently changes what the caller asked for.
    throw std::runtime_error(
        "tnd serve: batch row " + std::to_string(i) + " of " +
        std::to_string(n_rows) + " carries req_id " + std::to_string(rid) +
        " with no ReqState and it is not a pad sentinel; its sampling params "
        "are unknown (abort rather than guess)");
  }
  if (first != nullptr) {
    step_sp_ = *first;
    step_sp_.seed = -1;
    step_sp_.ignore_eos = false;
  }
  rows.seeds = row_seeds_.data();
  rows.temperature = row_temperature_.data();
  rows.top_p = row_top_p_.data();
  rows.top_k = row_top_k_.data();
  rows.min_p = row_min_p_.data();
  rows.ignore_eos = row_ignore_eos_.data();
  rows.uniform = uniform;
}

tnd::ConvoyState ServeLoop::convoy_edge(const ScheduleResult &sched,
                                        int32_t &pad_target) {
  // T_r = this rank's real tokens before convoy pads (shape.tokens below: the
  // scheduled tokens, plus the dead positions under pad mode); n_prefill_rows_r
  // keys the group graph gate (the num_prefills == 0 lift, plan §6.1).
  // n_multi_rows / has_single give the row shape a model that runs one
  // forward per multi-token row plus one for the 1-token rows (DeepSeek-V4)
  // needs to issue the same dispatches on every rank. With
  // TND_V4_CONTEXT_BATCH=1 the context rows count as one forward
  // (ep_row_shape.h). Under pad mode (DeepSeek-V4 MTP) a padded row reports
  // as the pair the assembler makes of it: T_r (shape.tokens) counts its dead
  // position and the row is prefill-class. With pad mode off shape.tokens is
  // sched.total_tokens and every field is as before.
  const EpRowShape shape =
      ep_row_shape(sched, convoy_merge_context_rows_, pad_decode_rows_);
  // The T_r this rank sends; the [TND-CONVOY-STEP] line prints the same value.
  const int32_t T_r = shape.tokens;
  // Wire v5: this rank's deepest context, the batch assembler's max_seq_len
  // over its real rows (num_computed + num_scheduled). Rank 0's coordinator
  // picks the graph planner family from the group's maximum.
  int32_t max_ctx = 0;
  for (int32_t k = 0; k < sched.num_scheduled; ++k)
    max_ctx = std::max(max_ctx, sched.num_computed_tokens[k] +
                                    sched.num_scheduled_tokens[k]);
  const int32_t n_prefill_rows = shape.n_prefill_rows;
  const int32_t n_multi_rows = shape.n_multi_rows;
  const bool has_single = shape.has_single;
  const uint64_t t_rvz0 = now_ns();
  // `leaving`: this driver is stopping (stop() or a fatal stop cleared
  // running_). The round still completes once every rank reports, and every
  // rank gets group_stop on this same step (convoy wire v3).
  const bool leaving = driving_ && !running_.load(std::memory_order_acquire);
  // EP aligned admission: `wants_admit` = the next schedule could admit
  // this rank's waiting head (SchedulerCore::waiting_head_admissible), so a
  // request the scheduler would refuse (no free slot, max_num_seqs rows, the
  // fit cap) neither counts as a rank waiting to read nor keeps an idle group
  // awake; `continues` = a prompt chunk that does not finish its prompt, so
  // this rank reads again next step. Reported on every rank: rank 0's
  // coordinator decides (convoy_align_release with its own hold bound).
  const bool wants_admit = engine_.waiting_head_admissible();
  bool continues = false;
  for (int32_t k = 0; k < sched.num_scheduled && !continues; ++k)
    continues = sched.is_prefill[k] && sched.emits_token[k] == 0;
  // Wire v6: this rank's memory bound on prompt rows, as the schedule above
  // applied it (SchedulerCore::prompt_rows_bound; 0 = none). Every rank pads
  // to the group's widest rank, so the group's smallest bound caps every
  // rank's next schedule.
  const int32_t prompt_rows = engine_.prompt_rows_bound();
  // Wire v7: this rank's context forwards (ep_row_shape.h); rank 0 prices the
  // step's lockstep route from the group's largest.
  const tnd::ConvoyState cs = convoy_->rendezvous(
      convoy_step_++, T_r, n_prefill_rows, n_multi_rows,
      has_single, leaving, wants_admit, continues, max_ctx, prompt_rows,
      shape.n_context_rows);
  // F3.5: the group's round period, rendezvous to rendezvous, is the only
  // group-wide step time. Fair admission prices its deadline rule from it; a
  // local gap would price one rank's compute and the ranks step together.
  {
    const auto now = std::chrono::steady_clock::now();
    if (convoy_last_round_end_ != std::chrono::steady_clock::time_point{}) {
      const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          now - convoy_last_round_end_)
                          .count();
      engine_.note_group_step_ns(dt);
    }
    convoy_last_round_end_ = now;
  }
  convoy_group_idle_ = cs.group_idle;
  if (cs.group_prompt_rows != convoy_group_prompt_cap_) {
    // Only on a change: one engine call, under its lock, between two steps.
    // Logged when the cap first binds below this rank's own bound.
    if (cs.group_prompt_rows > 0 && !convoy_group_prompt_logged_ &&
        (prompt_rows <= 0 || cs.group_prompt_rows < prompt_rows)) {
      convoy_group_prompt_logged_ = true;
      std::fprintf(stderr,
                   TND_TAG_SERVE_CONVOY "[tnd] EP convoy rank %d step %lld: a peer's memory carries "
                   "fewer prompt rows than this rank's; every rank's next "
                   "step is capped at %d (this rank's own bound %d, 0 = none; "
                   "logged once, wire v6)\n",
                   convoy_->rank(), static_cast<long long>(convoy_step_ - 1),
                   cs.group_prompt_rows, prompt_rows);
    }
    ++convoy_group_prompt_changes_;
    convoy_group_prompt_cap_ = cs.group_prompt_rows;
    engine_.set_group_prompt_cap(cs.group_prompt_rows);
  }
  // The release applies to the NEXT schedule on every rank at once. With rank
  // 0 off every response releases, so this never holds.
  if (convoy_hold_applied_ == cs.admit_release) {
    convoy_hold_applied_ = !cs.admit_release;
    engine_.set_hold_admission(convoy_hold_applied_);
  }
  if (!cs.admit_release && convoy_align_hold_ <= 0 && !convoy_align_warned_) {
    // Only rank 0's bound acts. A held round means rank 0 holds while this
    // rank chose off: an override set on some ranks only.
    convoy_align_warned_ = true;
    std::fprintf(stderr,
                 TND_TAG_SERVE_CONVOY "[tnd] WARNING: EP convoy rank %d chose aligned admission off, "
                 "but rank 0 holds new turns; rank 0's hold bound governs the "
                 "group (set TND_EP_CONVOY_ALIGN_PREFILL alike on every rank)\n",
                 convoy_->rank());
  }
  if (cs.group_stop) {
    convoy_done_ = true;
    if (running_.load(std::memory_order_acquire))
      stop_for_group_();
  }

  // Per-step convoy evidence (T4/T5): T_r vs T_group gives padding waste,
  // rendezvous_us gives the wire cost, free_blocks tracks KV invariants.
  // Env-gated — off by default so the hot path stays quiet.
  if (std::getenv("TND_EP_CONVOY_LOG_STEPS") != nullptr) {
    std::fprintf(
        stderr,
        "[TND-CONVOY-STEP] rank=%d step=%lld T_r=%d T_group=%d "
        "prefill_rows=%d multi_rows=%d group_multi_rows=%d "
        "group_single=%d group_prefill=%d group_idle=%d free_blocks=%d "
        "prompt_rows=%d group_prompt_rows=%d rendezvous_us=%.1f\n",
        convoy_->rank(), static_cast<long long>(convoy_step_ - 1),
        T_r, cs.T_group, n_prefill_rows, n_multi_rows,
        cs.group_multi_rows, cs.group_has_single ? 1 : 0,
        cs.group_has_prefill ? 1 : 0, cs.group_idle ? 1 : 0,
        engine_.num_free_blocks(), prompt_rows, cs.group_prompt_rows,
        (now_ns() - t_rvz0) / 1000.0);
    std::fprintf(stderr,
                 "[TND-CONVOY-ALIGN] rank=%d step=%lld wants=%d cont=%d "
                 "release=%d\n",
                 convoy_->rank(), static_cast<long long>(convoy_step_ - 1),
                 wants_admit ? 1 : 0, continues ? 1 : 0,
                 cs.admit_release ? 1 : 0);
    std::fflush(stderr);
  }

  pad_target = cs.T_group;
  // Wire v5: rank 0's graph plan for this step, mapped to this rank's own
  // recordings, for the next padded assemble (BatchAssembler::set_convoy_plan).
  // A piece size this rank never recorded means the ranks captured different
  // sets at load: running on would replay different row counts than the other
  // ranks, so the rank stops here, loudly (the callers' fail_convoy).
  if (planner_ != nullptr && cs.plan.version != 0 && cs.T_group > 0 &&
      !cs.group_has_prefill && cs.group_multi_rows == 0) {
    tnd::graphs::StepPlan sp;
    const int32_t miss =
        planner_->convoy_plan(std::max(max_ctx, 1), cs.T_group, cs.plan, sp);
    if (miss != 0) {
      throw std::runtime_error(
          "tnd_convoy rank " + std::to_string(convoy_->rank()) + " step " +
          std::to_string(convoy_step_ - 1) + ": rank 0's graph plan (table v" +
          std::to_string(cs.plan.version) + ", " +
          std::to_string(cs.plan.npieces) + " piece(s) for T_group=" +
          std::to_string(cs.T_group) + ") names " +
          (miss > 0 ? "a " + std::to_string(miss) + "-row recording"
                    : std::string("a split cover")) +
          " this rank does not have at context " + std::to_string(max_ctx) +
          " (the ranks recorded different graphs at load)");
    }
    if (sp.decode_fam != tnd::graphs::kNone) {
      engine_.set_convoy_plan(sp);
    } else {
      // A one-forward answer this rank holds no recording for (or no family
      // for its context): no plan, the rank runs its own one-bucket rule with
      // T_group rows, the same exchange as its peers. Counted; logged once.
      if (convoy_plan_misses_++ == 0)
        std::fprintf(stderr,
                     TND_TAG_SERVE_CONVOY "[tnd] EP convoy rank %d step %lld: no recording for rank "
                     "0's plan (T_group=%d, %s %d rows, context %d); this rank "
                     "runs its own one-bucket rule on such steps (logged once, "
                     "counted)\n",
                     convoy_->rank(), static_cast<long long>(convoy_step_ - 1),
                     cs.T_group,
                     cs.plan.npieces > 0 ? "one piece of" : "an eager forward of",
                     cs.plan.npieces > 0 ? cs.plan.rows[0] : cs.T_group, max_ctx);
    }
  }
  if (cs.T_group > 0 && convoy_force_pad_tokens_ > 0 && !cs.group_has_prefill) {
    // Test-only leg-D probe: decode pads are 1-token rows, so clamp the
    // extra against the rows a decode-shaped batch may hold (max_num_seqs;
    // the rows past it are for prefill-shaped pads only) instead of relying
    // on the assembler's loud abort. real_tokens == T_r here.
    const int32_t extra = std::min(convoy_force_pad_tokens_,
                                   cfg_.max_num_seqs - sched.num_scheduled);
    pad_target = cs.T_group + std::max(extra, 0);
    // Hard per-step evidence for the probe (the TND-CONVOY-STEP line above
    // logs the rendezvous T_group, which the probe deliberately overrides —
    // T5's padding-waste metric keeps its meaning).
    std::fprintf(stderr,
                 "[TND-CONVOY-FORCEPAD] rank=%d step=%lld T_r=%d T_group=%d "
                 "pad_target=%d\n",
                 convoy_->rank(), static_cast<long long>(convoy_step_ - 1),
                 T_r, cs.T_group, pad_target);
    std::fflush(stderr);
  }
  return cs;
}

void ServeLoop::stamp_ep_lockstep(const tnd::ConvoyState &cs,
                                  int32_t pad_target) {
  batch_.ep_lockstep_valid = 1;
  batch_.ep_group_tokens = pad_target;
  batch_.ep_group_multi_rows = cs.group_multi_rows;
  batch_.ep_group_has_single = cs.group_has_single ? 1 : 0;
  batch_.ep_group_has_prefill = cs.group_has_prefill ? 1 : 0;
  // Wire v7: rank 0's route, read by every rank's model
  // (python/tnd/models/deepseek_v4_runner.py lockstep_ragged_wanted).
  batch_.ep_group_context_rows = cs.group_context_rows;
  batch_.ep_lockstep_route = cs.lockstep_route;
  route_shape_ = tnd::convoy_lockstep_shape(cs.T_group, cs.group_multi_rows,
                                            cs.group_context_rows,
                                            cs.group_has_single,
                                            cs.group_has_prefill);
  route_ = cs.lockstep_route;
}

void ServeLoop::observe_lockstep_route_(const tnd::LockstepShape &s,
                                        uint8_t route, double ms) {
  if (convoy_ == nullptr || route == tnd::kLockstepRouteNone)
    return;
  if (convoy_->observe_lockstep(s, route, ms)) {
    const tnd::LockstepRoutePrice *p = convoy_->lockstep_price();
    std::fprintf(stderr, TND_TAG_SERVE_CONVOY "[tnd] %s -- the price decides from this step on\n",
                 p->summary().c_str());
  }
}

int32_t ServeLoop::step_once() {
  if (async_on_)
    return step_once_async();
  poll_completed_restores_();
  StepProfiler &prof = profiler();
  StageProfiler &sprof = stage_profiler();
  // The stage profiler needs the same clocks the step profiler uses; turn on
  // timing whenever EITHER profiler is enabled so the timestamps are captured.
  const bool prof_on = prof.enabled || sprof.enabled;
  const uint64_t t_step0 = prof_on ? now_ns() : 0;
  TtftProfiler &tprof = ttft_profiler();
  const int32_t this_step = ++tprof.step_idx;

  // 1. Fold the previous step's outputs, schedule + assemble the next batch.
  const ScheduleResult *sched = nullptr;
  // Speculative output of the previous step (ragged CSR), or the legacy
  // single-token arrays. Both fold paths take the same three pointers.
  const int32_t *acc_ptr =
      cfg_.num_spec_tokens > 0 ? accepted_counts_.data() : nullptr;
  const int32_t *off_ptr =
      cfg_.num_spec_tokens > 0 ? new_token_offsets_.data() : nullptr;
  int32_t *tok_ptr =
      cfg_.num_spec_tokens > 0 ? new_token_ids_.data() : out_tokens_.data();
  if (convoy_ != nullptr) {
    // --- EP Phase 1 convoy path (plan §6.1-6.4) ---
    // Fold + schedule WITHOUT assembling, rendezvous on the schedule's shape,
    // then assemble padded to the group-agreed T_group. The rendezvous happens
    // with the engine lock RELEASED (step_schedule_raw / assemble_padded_raw
    // bracket it); nothing mutates the engine in between (admission and cancel
    // drain on this same driver thread, before the step).
    sched = &engine_.step_schedule_raw(n_prev_, out_req_ids_.data(), tok_ptr,
                                       out_finished_.get(),
                                       /*indices_ptr=*/nullptr, finished_info_,
                                       acc_ptr, off_ptr);
    first_step_done_ = true;
    n_prev_ = 0;

    // 2. Retire requests the engine finished (length / EOS) during the fold.
    process_finished();

    int32_t pad_target = 0;
    tnd::ConvoyState cs;
    try {
      cs = convoy_edge(*sched, pad_target);
    } catch (const std::exception &e) {
      fail_convoy(e);
      return 0;
    }
    if (cs.T_group == 0) {
      // Group-idle: every rank reported 0 rows. No pad steps are run (plan
      // §6.2); the driver waits bounded on the idle condvar and re-edges.
      // A group stop (wire v3) also arrives with T_group == 0: nothing runs,
      // and the driver leaves its loop because running_ is now false.
      dispatch_pending_restores_();
      return 0;
    }
    // Pad this rank's batch to T_group with inert sentinel rows (slot -1, no
    // K/V write, outputs dropped at fan-out below). A pad-idle rank
    // (num_scheduled == 0) assembles an all-pad batch — LOCKSTEP-M requires
    // every rank to run M = T_group*k every step. A throw here comes after a
    // rendezvous that succeeded: every peer is launching this step, and its
    // exchanges wait for this rank. assemble_failed_ runs the step as an idle
    // rank when it can, then fails the convoy.
    try {
      engine_.assemble_padded_raw(*sched, batch_, convoy_assemble_target_(pad_target),
                                  cs.group_has_prefill);
    } catch (const std::exception &e) {
      assemble_failed_(e, cs, pad_target);
      return 0;
    }
    stamp_ep_lockstep(cs, pad_target);
  } else {
    // --- legacy fused path (byte-identical when no coordinator is attached)
    // ---
    if (!first_step_done_) {
      sched = &engine_.step_initial_raw(batch_);
      first_step_done_ = true;
    } else {
      // indices_ptr MUST be nullptr: the forward bridge fills out_req_ids_ /
      // out_tokens_ / out_finished_ but NEVER populates out_indices_ (it stays
      // zero-initialized). update_from_output()'s output loop uses
      // req_indices[i] as a scheduler-array index when the pointer is non-null,
      // so passing the all-zero out_indices_ folded EVERY sampled token onto
      // requests_[0] and starved every other concurrent request (they prefilled
      // once, got a first token, then were never advanced/re-scheduled — serial
      // decode, huge TTFT, client timeouts). Passing nullptr selects the
      // req_id-lookup fold path — exactly what the in-process engine does
      // (engine_core.cpp step() passes nullptr when the Python driver supplies
      // no indices), which batches concurrent requests correctly.
      sched = &engine_.step_raw(
          n_prev_, out_req_ids_.data(), tok_ptr, out_finished_.get(),
          /*indices_ptr=*/nullptr, batch_, finished_info_, acc_ptr, off_ptr);
    }
    n_prev_ = 0;

    // 2. Retire requests the engine finished (length / EOS) during the fold.
    process_finished();

    if (sched->num_scheduled <= 0) {
      dispatch_pending_restores_();
      return 0;
    }
  }

  note_prompt_cache(*sched);
  note_preemptions(*sched);

  // Record the very first step that scheduled anything (the first prefill batch
  // size). Guarded so it stamps exactly once.
  if (tprof.enabled && tprof.first_prefill_step < 0) {
    tprof.first_prefill_step = this_step;
    tprof.first_prefill_nreqs = sched->num_scheduled;
  }

  const uint64_t t_fwd0 = prof_on ? now_ns() : 0;
  const uint64_t t_fwd_ttft = tprof.enabled ? now_ns() : 0;

  // 3. The one forward + sample crossing. Fills out_* for the NEXT fold.
  //
  // Per-row sampling settings, in batch-row order: batch_.req_ids is the
  // reordered request list (decodes first, then prefills), so index i of every
  // row_* array describes the same row as index i of batch_.req_ids. Each row's
  // settings come from its own ServerSamplingParams; no row inherits another's.
  //
  // A row with no ReqState is one of exactly two things, and they get opposite
  // treatment: a convoy pad row, which has no request and gets neutral values
  // (seed -1, greedy, no filters, EOS honoured), or a real request whose state
  // is gone -- an invariant failure whose sampling params cannot be recovered
  // here.
  //
  // EVERY non-empty step publishes the arrays, all-(-1) seeds included. The
  // Python side reads a missing seed array as "in-process engine, use the
  // scalar seed", so nullptr means one thing only: there is no server-side row
  // information at all.
  //
  // step_sp_ is the first real row's settings. `uniform` says whether every
  // other real row agrees with it on the batch-wide sampling settings
  // (same_batch_sampling). A step with only pad rows keeps the previous step's
  // step_sp_, so a pad-only convoy rank takes the same graph path it took
  // before. step_sp_.seed is forced to -1 and step_sp_.ignore_eos to false:
  // both are per row, and the arrays are authoritative for them.
  const int32_t n_rows = batch_.num_reqs;
  const bool have_rows = (n_rows > 0 && batch_.req_ids != nullptr);
  RowSampling rows;
  auto fill_row_sampling = [&]() { fill_rows(rows); };

  const bool is_spec = cfg_.num_spec_tokens > 0;
  int32_t n = 0;
  // L2 step-time sample: start of the forward call. The async loop takes its
  // own sample (collect_inflight_async).
  uint64_t t_observe0 = 0;
  // Convoy wire v7: start of the forward call of a step that carried a lockstep
  // route, on rank 0 with a price (observe_lockstep_route_).
  uint64_t t_route0 = 0;
  // Its depth work (prefill_depth_work). Under the EP convoy the step lasts as
  // long as the group's widest rank, whose depth this rank does not know, so
  // the sample goes to the depth-free fit only (-1).
  double obs_depth_work = -1.0;
  // The clock read the step-time model makes when the forward returns; 0 when it
  // makes none. A copy with a private metrics page stamps its tokens with it.
  uint64_t t_fwd_done = 0;
  // The forward crossing is the one place engine work re-enters Python. A
  // failure there used to propagate out of driver_main() — a bare thread
  // function with no catch — and hit std::terminate, taking the whole server
  // down on one bad request. The bridge has already converted any Python error
  // into a plain std::exception (no Python state crosses the GIL boundary), so
  // catching it here is safe. Returning 0 alone would not do: the driver would
  // re-present the same batch every step and spin forever.
  //
  // Shutting the loop down takes all four actions below, or the
  // server is left broken rather than stopped: acceptance must close first (an
  // otherwise-accepted request would sit in admit_queue_ with nobody left to
  // drain it, and its client would block until the socket timed out); the
  // driver is told to exit; the owner's handler stops the HTTP accept loop so
  // the socket is released; and fatal_ makes the process exit non-zero. After
  // this step returns, driver_main() runs its normal drain_cancellations() +
  // abort_all_inflight(), giving every in-flight request an engine_unavailable
  // terminal before the driver thread exits.
  try {
    // Inside the guard on purpose. fill_row_sampling() throws when a real
    // request has no state, and this is the only place in step_once() with a
    // handler: driver_main() has no outer catch, so a throw escaping here
    // reaches std::terminate and the process dies without closing acceptance
    // or giving in-flight clients their engine_unavailable terminal.
    fill_row_sampling();
    const bool want_spec_time =
        cpp_spec_proposer_.load(std::memory_order_acquire) &&
        batch_.num_prefills == 0 && batch_.num_decodes > 0;
    if (observe_prefill_steps_ || want_spec_time) {
      if (observe_prefill_steps_ && convoy_ == nullptr)
        obs_depth_work = tnd::prefill_depth_work(*sched);
      t_observe0 = now_ns();
    }
    if (convoy_ != nullptr && batch_.ep_lockstep_valid &&
        route_ != tnd::kLockstepRouteNone &&
        route_timing_.load(std::memory_order_relaxed))
      t_route0 = now_ns();
    g_served_steps.fetch_add(1, std::memory_order_relaxed);
    n = forward_(batch_, step_sp_, /*output_token_ids=*/nullptr,
                 have_rows ? &rows : nullptr, out_req_ids_.data(),
                 out_tokens_.data(),
                 out_finished_.get(),
                 is_spec ? accepted_counts_.data() : nullptr,
                 is_spec ? new_token_ids_.data() : nullptr,
                 is_spec ? new_token_offsets_.data() : nullptr);
  } catch (const ForwardOutOfMemory &e) {
    // A GPU out-of-memory fails or requeues this step's rows only. Under the
    // EP convoy that is safe only when this rank issued every exchange the
    // step owed its peers (lockstep_kept: tnd.serve drained them as dummy
    // exchanges): the peers then finish the step and only this rank's rows
    // are undone. Otherwise a peer waits in an exchange this rank never
    // makes, so the group stops.
    if (convoy_ == nullptr || e.lockstep_kept) {
      recover_forward_oom_(*sched, e);
      dispatch_pending_restores_();
      return 0;
    }
    fail_forward(e);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr,
                 TND_TAG_SERVE_FATAL "[tnd] FATAL: preparing or running the forward crossing "
                 "failed: %s\n"
                 TND_TAG_SERVE_FATAL "[tnd] refusing new requests, failing the in-flight ones, and "
                 "shutting the server down.\n",
                 e.what());
    report_fault_();
    fatal_.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mu_);
      accepting_ = false;
    }
    running_.store(false, std::memory_order_release);
    // Outside the lock: the handler closes the HTTP listen socket, and an HTTP
    // worker may concurrently be inside submit() waiting on mu_. The normal
    // driver drain below wakes workers already waiting on their request sinks.
    if (on_fatal_)
      on_fatal_();
    return 0;
  }

  if (oom_cap_steps_left_ > 0 && --oom_cap_steps_left_ == 0)
    engine_.set_oom_prefill_cap(0); // the steps after an out-of-memory are over
  oom_chain_step_();
  dispatch_pending_restores_();
  // The step-time sample reads `sched` against the full batch_, so it is taken
  // before the undo below compacts `sched`.
  int32_t obs_prefill = -1;
  if (observe_prefill_steps_)
    obs_prefill = sample_prompt_tokens_(
        *sched, convoy_ != nullptr && batch_.ep_group_has_prefill == 0);
  // Rows the runner rewound during the forward: undone before the fold, which
  // never sees them (the runner dropped them from the output).
  apply_pending_undos_();

  // L2: report this forward to the scheduler's step-time model. The forward
  // returns sampled ids to the host, so its wall time covers the GPU work.
  // Prefill tokens = batch tokens minus the decode region's tokens.
  const bool want_spec_time =
      cpp_spec_proposer_.load(std::memory_order_acquire) &&
      batch_.num_prefills == 0 && batch_.num_decodes > 0;
  if (observe_prefill_steps_ || want_spec_time) {
    t_fwd_done = now_ns();
    const double forward_ms =
        static_cast<double>(t_fwd_done - t_observe0) / 1.0e6;
    if (want_spec_time && t_observe0 != 0 && forward_ms > 0.0) {
      engine_.observe_spec_step_time(batch_.num_decodes,
                                     batch_.num_decode_tokens, forward_ms);
    }
    if (observe_prefill_steps_) {
      // Under the convoy a group step with no prompt has pad rows of one token
      // each; they are not prefill work (the async path's rule, at launch).
      // Prompt tokens are the tokens past the decode region
      // (prefill_query_tokens): a verify row's drafts are decode-region tokens.
      // Under pad mode, see sample_prompt_tokens_: -1 = no sample this step.
      if (obs_prefill < 0) {
        prefill_samples_skipped_.fetch_add(1, std::memory_order_relaxed);
      } else {
        if (obs_depth_work >= 0.0)
          engine_.observe_prefill_step_at_depth(obs_prefill, batch_.num_decodes,
                                                obs_depth_work, forward_ms);
        else
          engine_.observe_prefill_step(obs_prefill, batch_.num_decodes, forward_ms);
        sync_prefill_samples_.fetch_add(1, std::memory_order_relaxed);
        sync_prefill_sample_tokens_.fetch_add(obs_prefill, std::memory_order_relaxed);
        note_prefill_time_model_();
      }
    }
  }
  // Convoy wire v7: the step's time prices its lockstep route on rank 0. The
  // forward returns sampled ids to the host, so its wall covers the GPU work,
  // and every MoE layer waited for every rank: it is the group's step.
  if (t_route0 != 0)
    observe_lockstep_route_(route_shape_, route_,
                            static_cast<double>(now_ns() - t_route0) / 1.0e6);

  // /metrics spec counters, before the convoy compaction moves rows away from
  // their batch row and before the fan-out's length cut lowers a count.
  if (is_spec && batch_.spec_k != nullptr && batch_.req_ids != nullptr)
    fold_spec_accepts_(n, out_req_ids_.data(), accepted_counts_.data(), batch_.num_reqs,
                       batch_.req_ids, batch_.spec_k);

  // EP convoy: drop pad-row outputs here — the runner echoes one output per
  // batch row (pad rows included), and pad sentinel req_ids match no live
  // request. Compacting keeps them out of the fan-out below AND out of the
  // scheduler fold (which would otherwise tolerate-and-count them in
  // stale_frames_dropped_ — keep that signal clean). Real-row outputs are
  // untouched; their order is preserved.
  if (convoy_ != nullptr) {
    int32_t w = 0;
    int32_t wtok = 0; // speculative: next free slot of the compacted CSR
    for (int32_t i = 0; i < n; ++i) {
      if (tnd::BatchAssembler::is_pad_req_id(out_req_ids_[i], batch_rows_)) {
        continue;
      }
      out_req_ids_[w] = out_req_ids_[i];
      out_tokens_[w] = out_tokens_[i];
      out_finished_[w] = out_finished_[i];
      if (is_spec) {
        // The fold and the fan-out read accepted_counts_[w] and the token
        // slice offsets[w]..offsets[w+1], so both move with the row. Rows only
        // move left (w <= i), and offsets[i], offsets[i+1] are read before any
        // later iteration can overwrite them.
        const int32_t beg = new_token_offsets_[i];
        const int32_t end = new_token_offsets_[i + 1];
        accepted_counts_[w] = accepted_counts_[i];
        if (wtok != beg)
          std::copy(new_token_ids_.begin() + beg, new_token_ids_.begin() + end,
                    new_token_ids_.begin() + wtok);
        new_token_offsets_[w] = wtok;
        wtok += end - beg;
      }
      ++w;
    }
    if (is_spec)
      new_token_offsets_[w] = wtok;
    n = w;
  }

  // Per-step diagnostic: log the prefill steps (num_scheduled_tokens >
  // num_reqs, i.e. any multi-token / prefill step) with their forward wall
  // time. Cheap enough under the env gate; only fires on prefill-bearing steps.
  if (tprof.enabled) {
    const uint64_t fwd_us = (now_ns() - t_fwd_ttft) / 1000;
    bool has_prefill = false;
    for (int32_t k = 0; k < sched->num_scheduled; ++k) {
      if (sched->num_scheduled_tokens[k] > 1) {
        has_prefill = true;
        break;
      }
    }
    if (has_prefill) {
      std::fprintf(stderr,
                   "[TND_TTFT_STEP] step=%d num_scheduled=%d total_tokens=%d "
                   "forward_us=%llu n_out=%d\n",
                   this_step, sched->num_scheduled, sched->total_tokens,
                   (unsigned long long)fwd_us, n);
      std::fflush(stderr);
    }
  }

  const uint64_t t_detok0 = prof_on ? now_ns() : 0;

  // Stage-profile step classification. The assembled batch_ holds the
  // composition for the batch the forward just ran (num_decodes/num_prefills
  // are post-reorder counts; prefill_query_tokens = the tokens past the
  // decode region). On the very
  // first step (step_initial_raw) batch_ is equally valid.
  StageProfiler::StepType step_type = StageProfiler::DECODE_ONLY;
  bool prefill_bearing = false;
  if (sprof.enabled) {
    const int32_t nd = batch_.num_decodes;
    const int32_t np = batch_.num_prefills;
    step_type = StageProfiler::classify(nd, np);
    prefill_bearing = (step_type != StageProfiler::DECODE_ONLY);
  }

  // Chunked prefill: collect rows whose schedule row was an INTERMEDIATE
  // chunk — their sampled token is garbage and must not reach the client
  // (the scheduler fold drops it from token_ids for the same reason).
  no_emit_scratch_.clear();
  for (int32_t k = 0; k < sched->num_scheduled; ++k) {
    if (!sched->emits_token[k])
      no_emit_scratch_.insert(sched->req_ids[k]);
  }

  // Token stamps for TTFT, TPOT and e2e. The owner of the shared file reads the
  // clock once per output row (stamp_rows), as it always has. A copy with a
  // private page uses one stamp for every row of the step: the clock read made
  // when the forward returned, or one read here when the step made none.
  const bool stamp_rows = metrics_ != nullptr && metrics_->sidecar_reads();
  const uint64_t step_stamp_ns =
      (!stamp_rows && n > 0 &&
       ((metrics_ != nullptr && metrics_->recording()) || ev_ops_ != nullptr))
          ? (t_fwd_done != 0 ? t_fwd_done : now_ns())
          : 0;

  // 4. Fan-out: incremental detok → sink deltas; stop-string retirement.
  // step_gen, step_prompt: vllm:generation_tokens_total and
  // vllm:prompt_tokens_total's adds for this step (count_first_token_).
  uint64_t step_gen = 0, step_prompt = 0;
  for (int32_t i = 0; i < n; ++i) {
    uint64_t rid = out_req_ids_[i];
    auto it = states_.find(rid);
    if (it == states_.end())
      continue; // already retired this step
    // Chunked prefill: an intermediate chunk's sampled token is garbage.
    // A chunk row is never a spec row, so this covers both arms below.
    if (!no_emit_scratch_.empty() && no_emit_scratch_.count(rid))
      continue;
    ReqState &st = it->second;

    // One fan-out stamp per output row (§2.3). A speculative row expands into
    // several tokens and they all share it. Taken at the TOP of emit_token,
    // before detok->push and before the non-empty-delta gate: the debug
    // profiler's first_tok_ns fires on the first non-empty *delta*, which is
    // later than the first *generated* token because early detok can emit "".
    const uint64_t fanout_ns = stamp_rows ? now_ns() : step_stamp_ns;

    auto emit_token = [&](int32_t token_id) {
      // Count BEFORE the empty-delta check: a suppressed delta is still a
      // generated token. Unconditional, because usage.completion_tokens depends
      // on it — which also makes it the right TPOT divisor.
      ++st.gen_tokens;
      if (fanout_ns != 0) {
        if (st.first_token_ns == 0)
          st.first_token_ns = fanout_ns;
        st.last_token_ns = fanout_ns;
      }
      std::string delta = st.detok->push(token_id);
      if (!delta.empty()) {
        const uint64_t emit_ns =
            (tprof.enabled || sprof.enabled) ? now_ns() : 0;
        if (tprof.enabled)
          tprof.on_first_tok(rid, emit_ns, this_step);
        // ITL-by-step-type: tag this emitted token by whether the producing
        // step (the forward that sampled it) was prefill-bearing.
        if (sprof.enabled)
          sprof.record_emit(rid, emit_ns, prefill_bearing);
        st.sink->on_delta(rid, delta);
      }
    };

    const uint64_t gen_before = st.gen_tokens;
    if (is_spec) {
      // The length cut, before anything streams; the next step's fold reads
      // the cut count.
      accepted_counts_[i] = spec_tokens_within_limit(
          accepted_counts_[i], st.gen_tokens, st.sp.max_new_tokens);
      const int32_t beg = new_token_offsets_[i];
      const int32_t end = beg + accepted_counts_[i];
      for (int32_t t = beg; t < end; ++t) {
        emit_token(new_token_ids_[t]);
        if (st.detok->stopped())
          break;
      }
    } else {
      emit_token(out_tokens_[i]);
    }
    count_vllm_tokens_(st, gen_before, step_gen, step_prompt);

    // min_tokens floor (mirrors vllm_adapter.py:_is_stop, :202): an EOS finish
    // reported by the forward is suppressed while the request has produced
    // fewer than sp.min_tokens output tokens. Clearing the flag here keeps the
    // request running — out_finished_ is folded at the start of the NEXT step.
    // Length retirement is engine-side (max_new_tokens) and is NOT gated.
    if (out_finished_[i] && st.sp.min_tokens > 0 &&
        st.gen_tokens < static_cast<uint64_t>(st.sp.min_tokens))
      out_finished_[i] = false;

    if (st.detok->stopped()) {
      engine_.abort_request(rid);
      finish_request(rid, st, TerminalSlot::kSuccessStop, "stop");
      if (sprof.enabled)
        sprof.retire(rid);
      states_.erase(it);
    }
  }
  add_vllm_tokens_(step_gen, step_prompt);
  // EVENTS: FIRST_TOKEN for the rows whose first token this step stamped. Out
  // of the loop above, so the loop's code is the same with no subscriber.
  if (ev_ops_ != nullptr)
    ev_first_tokens_(out_req_ids_.data(), n);

  // 5. The folded outputs become next step's prev outputs.
  n_prev_ = n;

  if (prof_on) {
    const uint64_t t_end = now_ns();
    if (prof.enabled) {
      ++prof.total_steps;
      // Drop warmup (prefill + graph-capture) steps from the steady-state
      // averages.
      if (prof.total_steps > StepProfiler::kWarmup) {
        prof.ns_step_raw += (t_fwd0 - t_step0);
        prof.ns_forward += (t_detok0 - t_fwd0);
        prof.ns_detok += (t_end - t_detok0);
        prof.ns_total += (t_end - t_step0);
        ++prof.n;
        if (prof.n % StepProfiler::kPrintEvery == 0)
          prof.print();
      }
    }
    if (sprof.enabled) {
      ++sprof.total_steps;
      const bool count_timing = sprof.total_steps > StageProfiler::kWarmup;
      const int32_t num_prefill_tokens = prefill_query_tokens(batch_);
      sprof.record_step(step_type, count_timing, batch_.num_decodes,
                        batch_.num_prefills, num_prefill_tokens,
                        /*ns_sched=*/(t_fwd0 - t_step0),
                        /*ns_fwd=*/(t_detok0 - t_fwd0),
                        /*ns_det=*/(t_end - t_detok0),
                        /*ns_tot=*/(t_end - t_step0));
      uint64_t timed_total = sprof.steps_timed[StageProfiler::PREFILL_ONLY] +
                             sprof.steps_timed[StageProfiler::DECODE_ONLY] +
                             sprof.steps_timed[StageProfiler::MIXED];
      if (count_timing && timed_total % StageProfiler::kPrintEvery == 0)
        sprof.print();
    }
  }
  return sched->num_scheduled;
}

void ServeLoop::run_until_drained_for_test(int max_steps) {
  for (int s = 0; s < max_steps; ++s) {
    admit_pending();
    drain_cancellations();
    expire_deadlines();
    int32_t scheduled = step_once();
    publish_gauges();
    // Idle: nothing scheduled this step, nothing running, nothing waiting, and
    // no outputs still pending fold-in. Fold the final outputs once more so the
    // engine can mark the last tokens finished, then stop. With a convoy
    // attached the rank must ALSO see a group-idle round (T_group == 0 on
    // every rank): a pad-idle rank in an ACTIVE group returns 0 from
    // step_once after forwarding an all-pad batch, and breaking there would
    // strand the rest of the group at the next rendezvous.
    const bool idle = (convoy_ != nullptr) ? convoy_group_idle_ : true;
    const bool restoring = host_restore_.valid() && engine_.num_restoring_inflight() > 0;
    if (scheduled == 0 && idle && engine_.num_running() == 0 &&
        engine_.num_waiting() == 0 && !restoring && n_prev_ == 0 && !inflight_) {
      break;
    }
    if (scheduled == 0 && restoring) {
      std::this_thread::yield();
    }
  }
}

int32_t ServeLoop::run_iteration_for_test() {
  // Keep this list equal to driver_main's loop body (above the idle park).
  admit_pending();
  drain_cancellations();
  expire_deadlines();
  const int32_t scheduled = step_once();
  publish_gauges();
  autotune_tick();
  return scheduled;
}

bool ServeLoop::idle_for_test() const {
  const bool idle = (convoy_ != nullptr) ? convoy_group_idle_ : true;
  return idle && engine_.num_running() == 0 && engine_.num_waiting() == 0 &&
         engine_.num_restoring_inflight() == 0 && n_prev_ == 0 && !inflight_;
}

// Lever B (qwen-a100 TTFT, plan 2026-06-15): admission-coalescing window on the
// idle->busy edge only. When the driver wakes from a fully-idle wait and finds
// requests queued, a freshly-arrived concurrent burst can still be mid-flight
// in the HTTP workers' tokenize step: the first request to finish tokenizing
// lands alone and would burn a solo prefill step (~35ms on A100) while the rest
// of the cohort batches one step later. A brief bounded wait lets the burst
// settle so it prefills as ONE batch. This ONLY runs at the idle transition (it
// never fires while the engine is running/decoding), so steady-state ITL is
// untouched. Window is "wait until the queue stops growing for one short
// interval, capped". Disable with TND_ADMIT_COALESCE_US=0; default 1500us with
// a 5000us hard cap.
namespace {
uint64_t admit_coalesce_us() {
  static const uint64_t v = [] {
    const char *e = std::getenv("TND_ADMIT_COALESCE_US");
    if (e == nullptr)
      return uint64_t{1500};
    char *end = nullptr;
    unsigned long long parsed = std::strtoull(e, &end, 10);
    return (end == e) ? uint64_t{1500} : static_cast<uint64_t>(parsed);
  }();
  return v;
}
uint64_t admit_coalesce_cap_us() { return 5000; }
} // namespace

void ServeLoop::coalesce_admit_window() {
  const uint64_t window_us = admit_coalesce_us();
  if (window_us == 0)
    return;
  const uint64_t cap_ns = admit_coalesce_cap_us() * 1000;
  const uint64_t window_ns = window_us * 1000;
  const uint64_t t_start = now_ns();
  size_t last_seen;
  {
    std::lock_guard<std::mutex> lk(mu_);
    last_seen = admit_queue_.size();
    if (last_seen == 0)
      return; // nothing to coalesce
  }
  // A lone arrival after windows that never grew is a client that sends one request at a time
  // (c1-style traffic): the wait only adds its length to the request's TTFT. Skip it then, but
  // still wait on every 8th lone arrival so a burst that starts later is batched again.
  if (last_seen == 1 && coalesce_idle_streak_ > 0 &&
      (++coalesce_skip_count_ % kCoalesceReprobeEvery) != 0)
    return;
  const size_t first_seen = last_seen;
  // Wait until the queue stops growing for one window, or the hard cap elapses.
  // Quiescence is detected by a short cv_.wait_for that returns when the queue
  // grows (or stop/abort fires); if it times out without growth we are settled.
  while (now_ns() - t_start < cap_ns) {
    std::unique_lock<std::mutex> lk(mu_);
    const size_t before = admit_queue_.size();
    const bool changed =
        cv_.wait_for(lk, std::chrono::nanoseconds(window_ns), [&] {
          return !running_.load(std::memory_order_acquire) ||
                 !cancel_set_.empty() || admit_queue_.size() != before;
        });
    if (!running_.load(std::memory_order_acquire) || !cancel_set_.empty())
      return; // stop / abort takes priority — admit immediately
    if (!changed) {
      // Timed out with no growth: the burst has settled. A window in which the queue never grew
      // past the request it started with bought nothing; remember that for the next arrival.
      coalesce_idle_streak_ = (admit_queue_.size() <= first_seen) ? coalesce_idle_streak_ + 1 : 0;
      return;
    }
    last_seen = admit_queue_.size();
    (void)last_seen;
  }
  coalesce_idle_streak_ = 0; // the queue kept growing until the cap: a real burst
}

void ServeLoop::driver_main() {
  // Rank placement: bind THIS thread (the engine thread) to its CUDA device +
  // cpuset before any engine work, and release it on the way out. The HTTP
  // worker threads and the Python calling thread are deliberately not bound —
  // they never touch registered GPU buffers, and tp_group.h / ep_dispatcher.cpp
  // validate whatever device is CURRENT on the thread that constructs them
  // (this one).
  //
  // CPU-only default: rank_ctx_ is null and/or placement_ is inactive (no
  // manifest, or no native backend registered), so nothing is called and the
  // loop is byte-identical to pre-RDMA. A null handle from bind() is also a
  // no-op for unbind().
  void *placement_handle = nullptr;
  if (rank_ctx_ && placement_.active())
    placement_handle = placement_.bind(*rank_ctx_);

  while (running_.load(std::memory_order_acquire)) {
    admit_pending();
    drain_cancellations();
    expire_deadlines();
    int32_t scheduled = step_once();
    // EP convoy: a pad-idle rank in an ACTIVE group (T_group > 0, nothing real
    // scheduled locally) must NOT sleep — the group waits on its next edge.
    // Only a group-idle rendezvous (T_group == 0 on every rank, unanimous)
    // parks the driver, and then only with a bounded wait so a group wake
    // (any rank presenting T>0 at the next edge) is seen within
    // convoy_idle_ms_ (plan §6.2: the per-rank idle condvar extended
    // group-wide; no busy-poll of pad steps).
    // Publish BEFORE the idle branch, not after it. The iteration that retires
    // the last request is usually the one that also parks, and the park blocks
    // on the condvar until new work arrives — so a publish placed after it
    // never runs, leaving running/free frozen at their last busy values for as
    // long as the engine stays idle. That is exactly when a scrape is most
    // likely to land, and it would report a request running with nothing
    // running.
    publish_gauges();
    autotune_tick();

    const bool convoy_quiet = (convoy_ == nullptr) || convoy_group_idle_;
    if (scheduled == 0 && n_prev_ == 0 && !inflight_ &&
        engine_.num_running() == 0 &&
        engine_.num_waiting() == 0 && convoy_quiet) {
      if (host_restore_.valid() && engine_.num_restoring_inflight() > 0) {
        // Background host-tier restores are in flight: do not park forever;
        // wake promptly on submit/abort/stop or after 500 us to poll again.
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::microseconds(500), [this] {
          return !running_.load(std::memory_order_acquire) ||
                 !admit_queue_.empty() || !cancel_set_.empty();
        });
        continue;
      }
      // TND_TTFT_PROFILE: print the per-request timeline when the cohort fully
      // drains (server keeps running, so stop() may never fire under the
      // bench). Guarded to print once per drained cohort.
      ttft_profiler().print();
      if (stage_profiler().enabled)
        stage_profiler().print();
      if (convoy_ != nullptr) {
        // Group-idle: bounded wait — re-edge on local submit/abort (condvar
        // predicate) or on the group poll interval, whichever comes first.
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, std::chrono::milliseconds(convoy_idle_ms_), [this] {
          return !running_.load(std::memory_order_acquire) ||
                 !admit_queue_.empty() || !cancel_set_.empty();
        });
        lk.unlock();
      } else {
        // Idle: wait until a new submission / abort arrives (or we are
        // stopped).
        std::unique_lock<std::mutex> lk(mu_);
        parked_ = true;
        park_cv_.notify_all(); // a sleep waiting in wait_parked
        cv_.wait(lk, [this] {
          return !running_.load(std::memory_order_acquire) ||
                 !admit_queue_.empty() || !cancel_set_.empty();
        });
        parked_ = false;
        lk.unlock();
      }
      // Idle->busy edge: coalesce a concurrent arrival burst into ONE prefill
      // batch before the next admit_pending()+step. Skips when
      // stopped/aborting.
      if (running_.load(std::memory_order_acquire))
        coalesce_admit_window();
    }
  }

  // EP convoy: LEAVE TOGETHER (wire v3). This driver left its loop at its own
  // step edge; the other ranks are at most one edge apart and waiting in a
  // round. Report `leaving` on the next step, so that round completes at once
  // and every rank gets group_stop -- instead of the round ending at the 30 s
  // deadline and the ranks still in it dying in std::terminate (seen in a
  // benchmark run: ranks 1-3 never printed degraded_batches=). Skipped when
  // the group already stopped, or a rendezvous already failed.
  if (convoy_ != nullptr && !convoy_done_) {
    try {
      const tnd::ConvoyState cs = convoy_->rendezvous(
          convoy_step_++, 0, 0, 0, false, /*leaving_r=*/true);
      convoy_done_ = cs.group_stop;
    } catch (const std::exception &e) {
      std::fprintf(stderr,
                   TND_TAG_SERVE_CONVOY "[tnd] EP convoy: the leaving rendezvous failed (%s); this "
                   "rank stops without the group.\n",
                   e.what());
    }
  }
  // Convoy wire v7: rank 0's lockstep route, once at exit (counters, weights).
  if (convoy_ != nullptr && convoy_->lockstep_price() != nullptr)
    std::fprintf(stderr, TND_TAG_SERVE_CONVOY "[tnd] %s\n", convoy_->lockstep_price()->summary().c_str());
  // The convoy's liveness, once at exit:
  // rank 0's waits on live ranks and its bounds; elsewhere this rank's link.
  if (convoy_ != nullptr)
    std::fprintf(stderr, TND_TAG_SERVE_CONVOY "[tnd] %s\n", convoy_->liveness_summary().c_str());

  // The driver owns every accepted request's terminal, shutdown included, so it
  // drains before it returns rather than leaving that to the stop() caller.
  // Order is the precedence rule: the final drain_cancellations() consumes
  // every already-requested cancellation as cancelled, and abort_all_inflight()
  // then assigns engine_unavailable to whatever is left. One thread, that
  // order, no window — and a request_abort arriving after this point is a no-op
  // via the per-request latch.
  drain_cancellations();
  abort_all_inflight();
  if (metrics_ != nullptr)
    metrics_->zero_request_gauges();
  log_window_plane_stats();

  // Release the placement binding taken at the top, on the SAME thread. Only
  // when a real handle came back: bind() may legitimately return nullptr (e.g.
  // hwloc binding unavailable), which is not an error and must not be handed to
  // unbind().
  if (placement_handle != nullptr && placement_.active())
    placement_.unbind(placement_handle);
}

// One line at shutdown with the window-plane counters, when planes are on
// (BlockManager::enable_window_planes). coverage_misses and starved must stay 0;
// the async loop's larger reservation is checked against them (plan-2026-11-15
// §4.6, the A5 gate).
void ServeLoop::log_window_plane_stats() {
  const tnd::BlockManager::WindowPlaneStats s = engine_.window_plane_stats();
  if (s.free + s.cached + s.held == 0)
    return;
  std::fprintf(stderr,
               TND_TAG_SCHED_KV "[tnd] window planes at shutdown: free=%d cached=%d held=%d evicted=%llu "
               "coverage_misses=%llu starved=%llu\n",
               s.free, s.cached, s.held, static_cast<unsigned long long>(s.evicted),
               static_cast<unsigned long long>(s.coverage_misses),
               static_cast<unsigned long long>(s.starved));
}

// ---------------------------------------------------------------------------
// Async serve loop (TND_ASYNC_SCHED=1).
//
// The synchronous step folds step k-1, schedules step k, runs it and waits for
// its tokens before it can schedule step k+1, so the GPU idles through every
// schedule, host copy and detokenize. Here step k is scheduled and LAUNCHED
// first; only then is step k-1 collected, fanned out and folded, while the GPU
// is already running step k.
//
// What makes that legal (all pre-existing, see SchedulerCore overlap mode):
//   * placeholders: a request scheduled again before its last token is folded
//     carries num_output_placeholders, and the assembler marks its row
//     row_token_in_flight -- the forward reads that input token from the
//     device-side last-token store (model_runner.py).
//   * FINISHING: a request that finishes or is aborted while a step is in
//     flight keeps its KV blocks until that step's fold lands.
//   * double-buffered batches: step k's AssembledBatch lives in the other
//     buffer set while step k+1 is assembled.
//
// THE FOLD SKIPS INTERMEDIATE PREFILL CHUNKS. Step k may commit the final
// chunk of a prompt before step k-1's intermediate chunk is folded; the
// scheduler's own garbage-token test (num_computed < num_prompt) then reads
// false for the earlier chunk. The step's own ScheduleResult says which rows
// emit a token, so only those rows are folded. Intermediate chunks carry no
// placeholder, so skipping their fold leaves the accounting exact.
// ---------------------------------------------------------------------------
bool ServeLoop::set_async_forward(AsyncForwardFns fns) {
  if (!fns.valid()) {
    std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] async serve loop: no launch/collect pair; staying synchronous\n");
    return false;
  }
  const bool spec = cfg_.num_spec_tokens > 0;
  if (spec) {
    if (const char *why = spec_async_refusal()) {
      std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] async serve loop REFUSED: %s; staying synchronous\n", why);
      return false;
    }
  }
  // Phase A5: a drafting loop whose forward reports accept counts folds every
  // step in the ragged form, as the synchronous loop does.
  async_ragged_ = spec && static_cast<bool>(fns.collect_spec);
  size_async_buffers();
  if (spec) {
    // Before set_overlap_mode: schedule() asserts on overlap mode with a
    // drafting request unless this is on. No request exists yet, so neither
    // setter's own assert can fire.
    engine_.set_spec_overlap_ok(true);
    engine_.set_trash_block(cfg_.spec_trash_block);
    std::fprintf(stderr,
                 TND_TAG_MTP_LOOP "[tnd] the async serve loop runs speculative decoding (K=%d, "
                 "trash block %d), as python/tnd/serve.py async_spec_choice "
                 "granted (its log line says what is measured)%s\n",
                 cfg_.num_spec_tokens, cfg_.spec_trash_block,
                 async_ragged_ ? ""
                               : "; the forward has no speculative collect, so the "
                                 "first verify fold stops the process");
  }
  engine_.set_overlap_mode(true);
  engine_.set_batch_double_buffer(true);
  async_ = std::move(fns);
  async_on_ = true;
  // L2 stays on: collect_inflight_async() reports each step's time.
  std::fprintf(stderr, TND_TAG_SERVE_LOOP "[tnd] async serve loop ENABLED: step k+1 is launched "
                       "before step k is collected\n");
  return true;
}

void ServeLoop::size_async_buffers() {
  // One output per batch row, the convoy's pad rows included.
  const size_t n = static_cast<size_t>(batch_rows_);
  const size_t width = static_cast<size_t>(cfg_.num_spec_tokens) + 1;
  // The ragged speculative buffers hold one entry per collected row. Without
  // the EP convoy a batch holds request rows only, at most max_num_seqs, and
  // the collect is told max_num_seqs x (K + 1) tokens. Under the convoy the
  // collect hands back the convoy's pad rows too (one output per batch row,
  // pads included), so they hold a whole batch: up to max_num_seqs real rows
  // plus the prompt-shaped pad rows, batch_rows_ in all (BatchAssembler::
  // max_rows), each up to K + 1 tokens. Async speculation runs under the
  // convoy since the last E3b piece of (DeepSeek-V4
  // MTP with pad mode; python/tnd/serve.py _async_spec_refusals checks the model
  // can). `off` holds one entry more than rows (the offsets' end).
  // Empty without async_ragged_.
  const size_t ragged =
      !async_ragged_ ? 0
                     : static_cast<size_t>(convoy_ != nullptr ? batch_rows_ : cfg_.max_num_seqs);
  for (AsyncSlot &a : aslots_) {
    a.out_req_ids.assign(n, 0);
    a.out_tokens.assign(n, 0);
    a.out_finished.reset(new bool[n]());
    a.no_emit.clear();
    a.acc.assign(ragged, 0);
    a.ids.assign(ragged * width, 0);
    a.off.assign(ragged + 1, 0);
    a.spec_row_ids.assign(ragged, 0);
    a.spec_row_k.assign(ragged, 0);
    a.spec_rows = 0;
    const size_t cut = async_ragged_ ? n : 0;
    a.cut_rows.assign(cut, 0);
    a.cut_slots.assign(cut, 0);
    a.cut_live.assign(cut, 0);
    a.cut_ids.assign(cut, 0);
    a.cut_n = 0;
  }
  fold_ids_.assign(n, 0);
  fold_toks_.assign(n, 0);
  fold_fins_.reset(new bool[n]());
  fold_acc_.assign(ragged, 0);
  // ModelOutput's contract: offsets hold num_requests + 1 entries
  // (scheduler_core.h). The fold reads only the first m today.
  fold_off_.assign(async_ragged_ ? ragged + 1 : 0, 0);
}

// The async loop under speculation. python/tnd/serve.py (async_spec_choice) sets async_spec when
// none of its refusals applies, which is the default under MTP since
// 2026-11-26 (accept on the device, K = 1, TND_ASYNC_SPEC not 0; under the EP
// convoy only when the model runs the MTP convoy step with pad mode, since the
// last E3b piece of); the checks here are the ones
// this loop can make itself. The convoy is no longer one of them: under it the
// async speculative buffers hold a convoy batch (size_async_buffers), the
// collect order and the step-time sample read this rank's own prompt rows
// (step_prompt_rows_, sample_prompt_tokens_), and a failed convoy assemble
// fails the convoy (assemble_failed_). The pad flag is set after this check
// (Server::set_pad_decode_rows), so the loop cannot read it here; Python ties
// both to the same model predicate and the EP ranks agree the flag at load.
const char *ServeLoop::spec_async_refusal() const {
  if (cpp_spec_proposer_.load(std::memory_order_acquire))
    return "the async loop under speculation is for device-side MTP only, not "
           "the host-side C++ n-gram proposer";
  if (!cfg_.async_spec)
    return "speculative decoding is on and ServeConfig::async_spec is off "
           "(python/tnd/serve.py decides; see its log)";
  if (cfg_.num_spec_tokens != 1)
    return "the async loop under speculation runs K=1 only (the device fix-up is "
           "written for two groups)";
  if (cfg_.spec_trash_block < 0)
    return "the async loop under speculation needs the model's trash block id for "
           "the async verify rows' block-table column";
  return nullptr;
}

void ServeLoop::fail_forward(const std::exception &e) {
  std::fprintf(stderr,
               TND_TAG_SERVE_FATAL "[tnd] FATAL: the async forward crossing failed: %s\n"
               TND_TAG_SERVE_FATAL "[tnd] refusing new requests, failing the in-flight ones, and "
               "shutting the server down.\n",
               e.what());
  report_fault_();
  fatal_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(mu_);
    accepting_ = false;
  }
  running_.store(false, std::memory_order_release);
  if (on_fatal_)
    on_fatal_();
}

namespace {
// Steps the halved prompt-row cap stays in force after an out-of-memory.
constexpr int32_t kOomCapSteps = 256;
// The finish_reason a failed request's client receives; the HTTP layer answers
// a non-streaming request with 503 for it (http_server.cpp).
constexpr const char *kOomFinishReason = "error";
} // namespace

// Depth-cap arithmetic.
double depth_cap_fit(double measured) {
  // tnd.serve clamps its measurement to [0.5, 0.9]; 0 or anything outside
  // that range means it measured nothing usable.
  return (measured >= 0.5 && measured <= 0.9) ? measured : 0.5;
}

int32_t depth_cap_bucket(int32_t start) {
  // The models bucket contexts by powers of two; 0 stays 0.
  if (start <= 0)
    return 0;
  int32_t p = 1;
  while (p <= start / 2)
    p *= 2;
  return p;
}

int32_t depth_cap_rows(int64_t prompt_rows, double measured_fit, int32_t block_size,
                       int32_t floor_rows) {
  const int32_t bs = std::max(1, block_size);
  int64_t rows = static_cast<int64_t>(static_cast<double>(prompt_rows) *
                                      depth_cap_fit(measured_fit));
  rows -= rows % bs;
  rows = std::max<int64_t>(rows, floor_rows);
  return static_cast<int32_t>(std::min<int64_t>(rows, std::numeric_limits<int32_t>::max()));
}

void ServeLoop::undo_failed_rows(const uint64_t *req_ids, const int32_t *num_tokens,
                                 const uint8_t *requeue, int32_t n) {
  if (n < 0 || (n > 0 && (req_ids == nullptr || num_tokens == nullptr || requeue == nullptr)))
    throw std::invalid_argument("undo_failed_rows: bad row count or null array");
  if (n == 0)
    return;
  std::lock_guard<std::mutex> lk(undo_mu_);
  for (int32_t k = 0; k < n; ++k)
    pending_undos_.push_back({req_ids[k], num_tokens[k], requeue[k]});
  has_pending_undos_.store(true, std::memory_order_release);
}

void ServeLoop::apply_pending_undos_() {
  if (!has_pending_undos_.load(std::memory_order_acquire))
    return;
  std::vector<PendingUndo> rows;
  {
    std::lock_guard<std::mutex> lk(undo_mu_);
    rows.swap(pending_undos_);
    has_pending_undos_.store(false, std::memory_order_release);
  }
  if (rows.empty())
    return;
  std::vector<uint64_t> ids;
  std::vector<int32_t> ntok;
  std::vector<uint8_t> requeue;
  ids.reserve(rows.size());
  for (const PendingUndo &r : rows) {
    ids.push_back(r.id);
    ntok.push_back(r.ntok);
    requeue.push_back(r.requeue);
  }
  engine_.undo_failed_rows(ids.data(), ntok.data(), requeue.data(),
                           static_cast<int32_t>(ids.size()));
}

bool ServeLoop::recover_forward_oom_(const ScheduleResult &s, const ForwardOutOfMemory &e) {
  // The whole step is undone below, rows the runner rewound included: drop its
  // pending rewinds, or they would be undone twice.
  // A row whose restore missed keeps that verdict: its plane was consumed, so a
  // plain requeue would leave it on a slot that never got its state.
  std::vector<uint64_t> missed_ids;
  {
    std::lock_guard<std::mutex> lk(undo_mu_);
    for (const PendingUndo &u : pending_undos_)
      if (u.requeue == SchedulerCore::kUndoRestoreMiss)
        missed_ids.push_back(u.id);
    pending_undos_.clear();
    has_pending_undos_.store(false, std::memory_order_release);
  }
  // Copy the failed step's rows: the collect below folds step k-1 through
  // the same scheduler.
  const int32_t n = s.num_scheduled;
  std::vector<uint64_t> ids(s.req_ids.begin(), s.req_ids.begin() + n);
  std::vector<int32_t> ntok(s.num_scheduled_tokens.begin(),
                            s.num_scheduled_tokens.begin() + n);
  int64_t prompt_tokens = 0;
  int32_t prefill_rows = 0;
  int32_t decode_rows = 0;
  int32_t deepest_start = 0; // the deepest context a prefill row started at
  for (int32_t k = 0; k < n; ++k) {
    if (s.is_prefill[k]) {
      prompt_tokens += ntok[k];
      ++prefill_rows;
      deepest_start = std::max(deepest_start, s.num_computed_tokens[k]);
    } else {
      ++decode_rows;
    }
  }
  // A step still in flight ran: its tokens are real. Collect and fold it
  // first, so no step is in flight when the failed one is undone.
  if (async_on_ && inflight_) {
    if (!collect_inflight_async())
      return false;
    inflight_ = false;
  }
  // A step that can still be made smaller is retried smaller, as often as it
  // takes: a step with more prompt rows than one block is put back whole and
  // the cap below halves its prompt rows. (1x B200, 2026-11-17: a 600k-token
  // prompt ran out of memory at 4,096 and again at 2,048 rows near a 208k
  // context; the old rule failed the request on that second step, and 1,024
  // rows would have fit.) A step that cannot shrink -- decode rows only, or
  // prompt rows already down to one block -- gets one retry per request, then
  // the request fails. A row a fold already retired has no state and needs
  // neither.
  //
  // Under atomic prefill a step's first prompt row is exempt from every prompt
  // cap (scheduler_core.cpp, `atomic_prefill_ && depth_step_rows == 0`): a whole
  // prompt cannot be cut. So a step whose only prompt row is one whole prompt
  // cannot shrink. Requeueing it "to shrink" re-ran the same step forever and the
  // request never finished (review 2026-11-22 of 6facdf7ad).
  const bool can_shrink = prompt_tokens > static_cast<int64_t>(oom_cap_floor_()) &&
                          !(atomic_prefill_ && prefill_rows <= 1);
  std::vector<uint8_t> requeue(n, 0);
  int32_t n_requeue = 0, n_fail = 0;
  for (int32_t k = 0; k < n; ++k) {
    if (states_.find(ids[k]) == states_.end())
      continue;
    if (can_shrink || oom_retried_.insert(ids[k]).second) {
      requeue[k] = std::find(missed_ids.begin(), missed_ids.end(), ids[k]) != missed_ids.end()
                       ? SchedulerCore::kUndoRestoreMiss
                       : 1;
      ++n_requeue;
    } else {
      ++n_fail;
    }
  }
  engine_.undo_failed_rows(ids.data(), ntok.data(), requeue.data(), n);
  for (int32_t k = 0; k < n; ++k) {
    if (requeue[k])
      continue;
    auto it = states_.find(ids[k]);
    if (it == states_.end())
      continue;
    finish_request(ids[k], it->second, TerminalSlot::kFailedOom, kOomFinishReason);
    states_.erase(it);
  }
  // The retried step is smaller. Depth cap (default): chunks that start as
  // deep as this step's deepest prefill row carry fewer prompt rows from now
  // on, until restart -- the 256-step cap below lifted and the same chunk at
  // the same depth failed again (2x B300, 2026-11-17: 19 events in one run).
  // Otherwise: half the prompt rows of the failed one for kOomCapSteps steps,
  // not below one block.
  char what_now[192];
  int32_t cap = engine_.oom_prefill_cap();
  // A request failed at the end of a run of failures: prompt rows were not
  // what it lacked, so the caps that run learned go (see oom_chain_caps_).
  bool dropped = false;
  if (n_fail > 0 && oom_chain_open_) {
    engine_.set_prefill_depth_caps(oom_chain_caps_);
    oom_chain_open_ = false;
    oom_chain_caps_.clear();
    dropped = true;
  }
  if (oom_depth_cap_ && can_shrink) {
    if (!oom_chain_open_) {
      oom_chain_caps_ = engine_.prefill_depth_caps();
      oom_chain_open_ = true;
    }
    oom_chain_quiet_left_ = kOomCapSteps;
    const int32_t from = depth_cap_bucket(deepest_start);
    const int32_t rows = depth_cap_rows(prompt_tokens, e.fit_fraction, cfg_.block_size,
                                        oom_cap_floor_());
    engine_.learn_prefill_depth_cap(from, rows);
    cap = engine_.prefill_rows_cap_at(from);
    std::snprintf(what_now, sizeof(what_now),
                  "prompt rows per step capped at %d for chunks that start at %d "
                  "tokens or deeper, until restart (fit fraction %.2f)",
                  cap, from, depth_cap_fit(e.fit_fraction));
  } else if (atomic_prefill_ && prefill_rows == 1) {
    // A whole prompt cannot be cut, so a cap would only hold it back (256 steps)
    // before the same retry. It retries at once and fails on a second failure.
    std::snprintf(what_now, sizeof(what_now),
                  "a whole prompt under atomic prefill cannot be cut: no cap, one retry");
  } else if (prompt_tokens > 1) {
    const int32_t half = static_cast<int32_t>(
        std::max<int64_t>(can_shrink ? oom_cap_floor_() : 1, prompt_tokens / 2));
    cap = cap > 0 ? std::min(cap, half) : half;
    engine_.set_oom_prefill_cap(cap);
    oom_cap_steps_left_ = kOomCapSteps;
    std::snprintf(what_now, sizeof(what_now),
                  "prompt rows per step capped at %d for %d steps", cap, kOomCapSteps);
  } else {
    std::snprintf(what_now, sizeof(what_now), "no prompt rows to cap");
  }
  const uint64_t total = oom_events_.fetch_add(1, std::memory_order_relaxed) + 1;
  oom_requeued_rows_.fetch_add(static_cast<uint64_t>(n_requeue), std::memory_order_relaxed);
  oom_failed_rows_.fetch_add(static_cast<uint64_t>(n_fail), std::memory_order_relaxed);
  std::string why = e.what();
  if (why.size() > 400)
    why.resize(400);
  // Under the EP convoy: how long the peers waited for this rank's dummy
  // exchanges (tnd.serve's drain), so a node run shows the group's cost.
  char ep_note[160] = "";
  if (convoy_ != nullptr)
    std::snprintf(ep_note, sizeof(ep_note),
                  "; EP convoy: drained %d exchange(s) in %.1f ms, the peers finished "
                  "the step",
                  e.drained_exchanges, e.drain_ms);
  std::fprintf(stderr,
               "[TND-OOM] the forward ran out of GPU memory: step of %d row(s) "
               "(%lld prompt tokens, %d decode rows, deepest prompt start %d); "
               "requeued %d, failed %d; %s%s%s; total %llu; "
               "the server keeps serving. %s\n",
               n, static_cast<long long>(prompt_tokens), decode_rows, deepest_start,
               n_requeue, n_fail, what_now,
               dropped ? "; the depth caps learned on the way to this failure were dropped" : "",
               ep_note, static_cast<unsigned long long>(total), why.c_str());
  std::fflush(stderr);
  return true;
}

std::string ServeLoop::oom_prometheus() const {
  std::string out;
  out += "# HELP tnd_forward_oom_total Steps whose model forward ran out of GPU memory "
         "(the server kept serving).\n# TYPE tnd_forward_oom_total counter\n";
  out += "tnd_forward_oom_total " + std::to_string(forward_oom_events()) + "\n";
  out += "# HELP tnd_forward_oom_requeued_rows_total Rows of those steps put back in the "
         "waiting queue.\n# TYPE tnd_forward_oom_requeued_rows_total counter\n";
  out += "tnd_forward_oom_requeued_rows_total " + std::to_string(forward_oom_requeued_rows()) + "\n";
  out += "# HELP tnd_forward_oom_failed_rows_total Rows of those steps failed with "
         "error_code=\"oom\".\n# TYPE tnd_forward_oom_failed_rows_total counter\n";
  out += "tnd_forward_oom_failed_rows_total " + std::to_string(forward_oom_failed_rows()) + "\n";
  return out;
}

void ServeLoop::stop_for_group_() {
  std::fprintf(stderr,
               TND_TAG_SERVE_CONVOY "[tnd] EP convoy: group stop at step %lld (a rank is leaving); "
               "this rank stops too.\n",
               static_cast<long long>(convoy_step_ - 1));
  {
    std::lock_guard<std::mutex> lk(mu_);
    accepting_ = false;
  }
  running_.store(false, std::memory_order_release);
  // The owner's handler stops the HTTP accept loop, which is what wakes the
  // Python main thread into its normal shutdown. fatal_ stays false: the
  // process exits 0, as every rank of a group that stopped together does.
  if (on_fatal_)
    on_fatal_();
}

void ServeLoop::fail_convoy(const std::exception &e, const char *what, bool fault_reported) {
  std::fprintf(stderr,
               TND_TAG_SERVE_FATAL "[tnd] FATAL: %s: %s\n"
               TND_TAG_SERVE_FATAL "[tnd] refusing new requests, failing the in-flight ones, and "
               "shutting the server down.\n",
               what, e.what());
  convoy_done_ = true;  // no `leaving` round after a failed one
  if (!fault_reported)
    report_fault_();
  fatal_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(mu_);
    accepting_ = false;
  }
  running_.store(false, std::memory_order_release);
  if (on_fatal_)
    on_fatal_();
}

void ServeLoop::assemble_failed_(const std::exception &e, const tnd::ConvoyState &cs,
                                 int32_t pad_target) {
  // Before the idle step, which can block (sync loop: its forward waits for
  // the peers' exchanges): the assembler's error, the fault report, and
  // acceptance closed. Nothing here stops the forward or the launch: fatal_,
  // running_ and on_fatal_ (which wakes the owner's shutdown) wait for
  // fail_convoy below.
  std::fprintf(stderr,
               TND_TAG_SERVE_FATAL "[tnd] FATAL: the convoy assemble threw after its rendezvous "
               "(%s); this rank now runs the step as an idle rank, then stops\n",
               e.what());
  std::fflush(stderr);
  report_fault_();
  {
    std::lock_guard<std::mutex> lk(mu_);
    accepting_ = false;
  }
  const IdleStep idle =
      cs.T_group > 0 ? run_idle_step_after_failure_(cs, pad_target) : IdleStep::kNotRun;
  std::string what = std::string("the convoy assemble threw (") + e.what() + "); ";
  if (idle == IdleStep::kRan)
    what += "this rank ran the step as an idle rank (an all-pad batch at the agreed "
            "T_group=" + std::to_string(pad_target) + ") and waited for it, so its "
            "peers' exchanges of the step were made; it sends no further report, and "
            "each peer stops at its next rendezvous";
  else if (idle == IdleStep::kDrained)
    what += "the idle step ran out of GPU memory and its exchanges were drained "
            "(lockstep kept), so its peers' exchanges of the step were made; it sends "
            "no further report, and each peer stops at its next rendezvous";
  else
    what += "this rank could not run the step, so its peers wait in the step's "
            "exchanges until their transport gives up; the convoy does not end that wait";
  fail_convoy(std::runtime_error(what), "the EP convoy step failed after its rendezvous",
              /*fault_reported=*/true);
}

ServeLoop::IdleStep ServeLoop::run_idle_step_after_failure_(const tnd::ConvoyState &cs,
                                                            int32_t pad_target) {
  // The batch an idle rank of this round runs: no row of its own, pads to the
  // agreed T_group in the round's shape. The model's forward makes an idle
  // rank's exchanges, as on every all-pad convoy step.
  const ScheduleResult none{};
  try {
    engine_.assemble_padded_raw(none, batch_, pad_target, cs.group_has_prefill);
    stamp_ep_lockstep(cs, pad_target);
    RowSampling rows;
    fill_rows(rows);
    const bool have_rows = batch_.num_reqs > 0 && batch_.req_ids != nullptr;
    if (async_on_) {
      // The free slot. Then wait for it: its collect waits on its event, which
      // the stream records after step k-1's work, so step k-1 is done too.
      // The forward's collect is per slot (the runner keys its pending steps
      // by slot), so step k-1 stays uncollected; nothing is folded (no
      // step_end_raw), and the outputs land in the free slot's own buffers,
      // sized for a whole batch (size_async_buffers).
      async_.launch(batch_, step_sp_, have_rows ? &rows : nullptr, next_slot_);
      (void)call_async_collect(next_slot_);
    } else {
      const bool is_spec = cfg_.num_spec_tokens > 0;
      forward_(batch_, step_sp_, /*output_token_ids=*/nullptr, have_rows ? &rows : nullptr,
               out_req_ids_.data(), out_tokens_.data(), out_finished_.get(),
               is_spec ? accepted_counts_.data() : nullptr,
               is_spec ? new_token_ids_.data() : nullptr,
               is_spec ? new_token_offsets_.data() : nullptr);
    }
    return IdleStep::kRan;
  } catch (const ForwardOutOfMemory &e) {
    std::fprintf(stderr,
                 TND_TAG_SERVE_FATAL "[tnd] the idle step after a failed convoy assemble ran "
                 "out of GPU memory: %s\n",
                 e.what());
    return e.lockstep_kept ? IdleStep::kDrained : IdleStep::kNotRun;
  } catch (const std::exception &e) {
    std::fprintf(stderr,
                 TND_TAG_SERVE_FATAL "[tnd] the idle step after a failed convoy assemble did "
                 "not run either: %s\n",
                 e.what());
    return IdleStep::kNotRun;
  }
}

void ServeLoop::note_prompt_cache(const ScheduleResult &s) {
  uint64_t now = 0; // one clock read per step that places a request first
  for (int32_t k = 0; k < s.num_scheduled; ++k) {
    if (!s.is_new_request[k])
      continue;
    auto it = states_.find(s.req_ids[k]);
    if (it != states_.end() && it->second.cached_tokens < 0) {
      it->second.cached_tokens = s.num_computed_tokens[k];
      if (now == 0)
        now = now_ns();
      record_admission_(it->second, now);
      if (ev_ops_ != nullptr) // first placed in a step (events.h TND_EV_OP_START)
        ev_op_(TND_EV_OP_START, s.req_ids[k]);
    }
  }
}

void ServeLoop::note_host_tier_counters(const char *when) {
  if (!engine_.host_tier_enabled())
    return;
  const tnd::HostTierStats h = engine_.host_tier_stats();
  const tnd::SchedulerCore::SpillGateStats g = engine_.host_spill_gate_stats();
  std::fprintf(stderr,
               TND_TAG_SCHED_KV "[tnd] KV host tier counters %s: spilled %llu, already on host %llu, dropped by the "
               "gate %llu, dropped past the bound %llu, no slot %llu, restored %llu, refused %llu, "
               "planes spilled %llu, planes of running replies not spilled %llu | gate %s, p %.4f, "
               "p* %.4f, evicted conversations returned %lld, expired %lld\n",
               when, static_cast<unsigned long long>(h.spilled),
               static_cast<unsigned long long>(h.spill_present),
               static_cast<unsigned long long>(h.dropped_gate),
               static_cast<unsigned long long>(h.dropped_bound),
               static_cast<unsigned long long>(h.dropped_no_slot),
               static_cast<unsigned long long>(h.restored),
               static_cast<unsigned long long>(h.refused_no_gpu),
               static_cast<unsigned long long>(h.plane_spilled),
               static_cast<unsigned long long>(h.plane_live_kept),
               !g.on ? "off" : (g.open ? "open" : "closed"), g.p, g.p_star,
               static_cast<long long>(g.evicted_returned), static_cast<long long>(g.evicted_expired));
  std::fflush(stderr);
}

void ServeLoop::note_kv_pressure() {
  constexpr uint64_t kKvPressureEvery = 64;
  if (++kv_pressure_steps_ % kKvPressureEvery != 0)
    return;
  note_session_length_();
  tnd::KvDemand::Stats d;
  if (engine_.take_kv_demand_warning(&d)) {
    const long long pool = static_cast<long long>(engine_.kv_pool_tokens());
    const int fit = d.tokens > 0
        ? static_cast<int>(static_cast<double>(d.conversations) *
                           static_cast<double>(pool) / static_cast<double>(d.tokens))
        : d.conversations;
    std::fprintf(stderr,
                 TND_TAG_SCHED_KV "[tnd] KV DEMAND > POOL: %d conversations came back within the "
                 "last %lld steps and hold %lld tokens; the KV pool holds %lld. "
                 "About %d of them can stay cached; the others recompute their "
                 "whole prompt each turn (hit rate about %.0f%% at best). No "
                 "eviction policy fixes this: fewer conversations per GPU, or "
                 "more GPUs, does. (Logged once.)\n",
                 d.conversations, static_cast<long long>(d.horizon_steps),
                 static_cast<long long>(d.tokens), pool, fit,
                 100.0 * static_cast<double>(pool) / static_cast<double>(d.tokens));
    std::fflush(stderr);
  }
  tnd::SchedulerCore::StaySetStats st;
  if (engine_.take_stay_rotation_notice(&st)) {
    // bound_steps is -1 while no wait bound is in force: TND_KV_STAY_ROUNDS and
    // TND_LPM_AGE_STEPS unset, or the demand fits the pool (stay_bound_steps()).
    // Admission then rotates only when nothing is running (`stay_idle`,
    // scheduler_core.cpp), so name that instead of printing a negative wait.
    char why[640];
    if (st.bound_steps > 0) {
      // share_derived: the fair share bound the engine derived itself, B = K x S / sqrt(rho)
      // (plan section 14.8). K is fitted on the CPU replay only, so the line says UNMEASURED.
      // N and W go beside K so a served log can check the bound against what misses
      // waited: (gpt-oss, 1x H100) had misses wait about B
      // (c128: B 6477 steps, miss TTFT p50 463.5 s), so the bound sets the miss wait.
      char basis[400] = "";
      if (st.share_derived)
        std::snprintf(basis, sizeof(basis),
                      ", derived: K = %.1f equal shares S over sqrt(demand / pool), %d conversations "
                      "in play, %.0f fit the pool, misses waited %.0f steps (EMA; -1 = no sample); "
                      "K is UNMEASURED on a GPU, fitted on the CPU replay of "
                      "the stay-set fair-share rule",
                      st.share_turns, st.share_convs, st.share_resident, st.miss_wait_steps);
      std::snprintf(why, sizeof(why),
                    "a request waited %lld steps (the bound: turn %.0f steps x %.1f rounds%s%s)",
                    static_cast<long long>(st.bound_steps), st.turn_steps, st.rounds,
                    st.rounds_unmeasured
                        ? ", the host-tier default, UNMEASURED: no served run backs it"
                        : "",
                    basis);
    } else {
      std::snprintf(why, sizeof(why),
                    "a request found no room while nothing was running (no wait bound "
                    "is in force: TND_KV_STAY_ROUNDS and TND_LPM_AGE_STEPS are unset, "
                    "or the demand fits the pool)");
    }
    std::fprintf(stderr,
                 TND_TAG_SCHED_KV "[tnd] KV STAY SET ROTATES: %s and took the room of a whole cached "
                 "conversation; %d conversations stay cached (%lld blocks pinned). "
                 "Each rotation recomputes one conversation on its next turn. "
                 "Counters: stay_set_stats() rotations / rotation_skips. (Logged once.)\n",
                 why, st.members, static_cast<long long>(st.pinned_blocks));
    std::fflush(stderr);
  }
  {
    // Spill gate: a line on every
    // change, and every 64 checks (4,096 steps) while blocks are evicted.
    tnd::SchedulerCore::SpillGateStats g;
    const bool changed = engine_.take_host_spill_gate_change(&g);
    if (!changed)
      g = engine_.host_spill_gate_stats();
    if (g.on) {
      const tnd::HostTierStats h = engine_.host_tier_stats();
      const uint64_t evicted = h.spilled + h.spill_present + h.dropped_gate + h.dropped_bound +
                               h.dropped_no_slot;
      const bool periodic = (kv_pressure_steps_ / kKvPressureEvery) % 64 == 0 &&
                            evicted != gate_logged_evicted_;
      if ((changed || periodic) && !g.measured) {
        gate_logged_evicted_ = evicted;
        std::fprintf(stderr,
                     TND_TAG_SCHED_KV "[tnd] KV host tier gate OPEN%s: costs not measured yet (recompute %.1f, "
                     "copy %.1f us/block), so every eviction spills | blocks spilled %llu, "
                     "restored %llu\n",
                     changed ? "" : " (periodic)", g.recompute_us, g.copy_us,
                     static_cast<unsigned long long>(h.spilled),
                     static_cast<unsigned long long>(h.restored));
        std::fflush(stderr);
      } else if (changed || periodic) {
        gate_logged_evicted_ = evicted;
        static const char *kRec[] = {"not measured", "step-time fit", "start-time floor"};
        static const char *kCopy[] = {"not measured", "timed restores", "link probe at start"};
        std::fprintf(stderr,
                     TND_TAG_SCHED_KV "[tnd] KV host tier gate %s%s: p = %.4f (%lld of %lld evicted conversations "
                     "came back in the last %lld outcomes, Laplace prior) %s p* = %.4f = copy "
                     "%.1f us / (recompute %.1f - restore %.1f) us/block (host time per spilled "
                     "block %.1f us, not priced); "
                     "recompute from %s, copy from %s | blocks spilled %llu, already on host "
                     "%llu, dropped by the gate %llu, restored %llu | evicted conversations "
                     "returned %lld, expired %lld\n",
                     g.open ? "OPEN" : "CLOSED", changed ? "" : " (periodic)", g.p,
                     static_cast<long long>(g.returned), static_cast<long long>(g.outcomes),
                     static_cast<long long>(g.window), g.open ? ">" : "<=", g.p_star,
                     g.copy_us, g.recompute_us, g.copy_us, g.spill_host_us,
                     kRec[std::clamp(g.recompute_from, 0, 2)],
                     kCopy[std::clamp(g.copy_from, 0, 2)],
                     static_cast<unsigned long long>(h.spilled),
                     static_cast<unsigned long long>(h.spill_present),
                     static_cast<unsigned long long>(h.dropped_gate),
                     static_cast<unsigned long long>(h.restored),
                     static_cast<long long>(g.evicted_returned),
                     static_cast<long long>(g.evicted_expired));
        std::fflush(stderr);
      }
    }
  }
  if (engine_.take_host_tier_armed(&d)) {
    std::fprintf(stderr,
                 TND_TAG_SCHED_KV "[tnd] KV host tier ON (demand): %d conversations came back within the "
                 "last %lld steps and hold %lld tokens; the KV pool holds %lld. Evicted "
                 "cached blocks spill to host RAM from now on.\n",
                 d.conversations, static_cast<long long>(d.horizon_steps),
                 static_cast<long long>(d.tokens),
                 static_cast<long long>(engine_.kv_pool_tokens()));
    std::fflush(stderr);
  }
  // planes_enabled(): a taken end plane cuts the next hit for both plane
  // kinds (window planes and state checkpoints share the pool and take_plane).
  if (!kv_planes_warned_ && engine_.planes_enabled()) {
    const auto p = engine_.window_plane_stats();
    if (p.ends_taken > 0) {
      kv_planes_warned_ = true;
      const bool ckpt = engine_.state_checkpoints_enabled();
      std::fprintf(stderr,
                   TND_TAG_SCHED_KV "[tnd] %s LIMIT THE PREFIX CACHE: %llu "
                   "conversation-end or reply-tail plane(s) were taken while their blocks were "
                   "still cached (%d planes: %d cached, %d of them end planes, "
                   "%d held). Each such conversation's next hit stops at an "
                   "earlier block.%s (Logged once.)\n",
                   ckpt ? "STATE CHECKPOINTS" : "WINDOW PLANES",
                   static_cast<unsigned long long>(p.ends_taken),
                   p.free + p.cached + p.held, p.cached, p.cached_end, p.held,
                   ckpt ? "" : " Raise the cached planes (TND_V4_WINDOW_PLANES_CACHED).");
      std::fflush(stderr);
    }
  }
}

void ServeLoop::note_preemptions(const ScheduleResult &s) {
  note_kv_pressure();
  if (s.num_preempted <= 0)
    return;
  if (ev_ops_ != nullptr)
    ev_preempt_(s);
  const uint64_t before = preempted_total_.fetch_add(
      static_cast<uint64_t>(s.num_preempted), std::memory_order_relaxed);
  const uint64_t total = before + static_cast<uint64_t>(s.num_preempted);
  // loud, but rate-limited: the first 8 events, then one line per 1,024
  if (before < 8 || (before >> 10) != (total >> 10)) {
    std::fprintf(stderr,
                 TND_TAG_SCHED_PREEMPT "[tnd] PREEMPT: %d request(s) preempted this step (the KV "
                 "pool ran out of blocks: %lld free of %lld); each prefills "
                 "its whole context again [total %llu]\n",
                 s.num_preempted,
                 static_cast<long long>(engine_.num_free_blocks()),
                 static_cast<long long>(engine_.num_total_blocks()),
                 static_cast<unsigned long long>(total));
    std::fflush(stderr);
  }
}

// A CLOSED-LOOP CLIENT'S NEXT REQUEST JOINS THE NEXT STEP. The collect that
// finishes a request sends its terminal; its client sends the next request a
// few milliseconds later (round trip, parse, tokenize). The synchronous loop
// sends the terminal and then sits in a whole forward, so that request lands
// before the next schedule. This loop used to schedule and launch the next
// decode step microseconds after the terminal; the request then waited behind
// that step, one decode step longer (~20 ms on DeepSeek-V4 at 64 rows).
//
// The decode step in flight was queued behind the step just collected, so it
// started on the GPU when that collect returned and runs about one measured
// period. Wait for an arrival until that period, less a margin, has run out:
// the next launch still lands before the GPU runs dry, so ITL is unchanged. An
// arrival makes the next step a prompt step, which collects the step in flight
// first (see step_once_async), exactly as the synchronous loop would run it.
void ServeLoop::hold_for_resubmission() {
  const bool retired = async_retired_;
  async_retired_ = false;
  if (!retired || !inflight_ || !aslots_[inflight_slot_].decode ||
      !aslots_[inflight_slot_].queued || async_period_prev_ns_ == 0 ||
      engine_.num_waiting() > 0)
    return;
  // ponytail: the step in flight is taken to be as long as the shorter of the
  // last two queued decode steps (one slow step, e.g. a graph capture, is not
  // believed). period/8 absorbs a smaller graph bucket (64 -> 32 rows is ~2.6
  // ms of ~20 on V4), two launch times a slower launch. A step shorter than
  // that leaves the GPU idle once; a mid-graph event would remove the guess.
  const uint64_t period = std::min(async_period_ns_, async_period_prev_ns_);
  const uint64_t margin = period / 8 + 2 * async_launch_ns_;
  if (period <= margin)
    return;
  const uint64_t deadline = async_collect_ns_ + period - margin;
  const uint64_t now = now_ns();
  if (now >= deadline)
    return;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::nanoseconds(deadline - now), [this] {
      return !accepting_ || !cancel_set_.empty() || !admit_queue_.empty();
    });
  }
  admit_pending();
}

int32_t ServeLoop::step_once_async() {
  if (convoy_ == nullptr)
    hold_for_resubmission(); // the convoy's ranks must reach the edge together
  poll_completed_restores_();
  const uint64_t t_begin = now_ns();
  // 1. Schedule + assemble step k into the free buffer set and launch it. The
  //    schedule runs BEFORE step k-1 is folded: that is the overlap.
  //
  //    Under the EP convoy the schedule and the assemble are split around the
  //    rendezvous, as in the synchronous convoy step. A rank with nothing of
  //    its own still launches an all-pad batch whenever the group's T_group is
  //    above 0: every rank must run every step (LOCKSTEP-M). Every rank
  //    launches the steps in the same order, so the experts' collectives pair.
  const ScheduleResult *begun = nullptr;
  bool launch_now = false;
  bool convoy_step_has_no_prompt = false; // L2 sample, see the launch below
  if (convoy_ != nullptr) {
    const ScheduleResult &s = engine_.schedule_ahead_raw();
    int32_t pad_target = 0;
    tnd::ConvoyState cs;
    try {
      cs = convoy_edge(s, pad_target);
    } catch (const std::exception &e) {
      fail_convoy(e);
      return 0;
    }
    if (cs.group_stop) {
      // The group is stopping on this step (wire v3): nothing is launched on
      // any rank, so the rows this rank scheduled are not stranded alone --
      // driver_main's drain gives each of them its terminal. Checked BEFORE
      // the T_group == 0 test below, which would call this a FATAL.
      return 0;
    }
    if (cs.T_group == 0 && s.num_scheduled > 0) {
      // The group says nobody has work while this rank scheduled rows. Running
      // them alone would break lockstep; not running them would strand them.
      // Neither is safe, so stop loudly.
      fail_forward(std::runtime_error(
          "EP convoy agreed T_group=0 while this rank scheduled " +
          std::to_string(s.num_scheduled) + " rows"));
      return 0;
    }
    convoy_step_has_no_prompt = !cs.group_has_prefill;
    // After the rendezvous, as in the synchronous convoy step: on a throw,
    // assemble_failed_ runs the step as an idle rank when it can, then fails
    // the convoy.
    try {
      engine_.assemble_ahead_padded_raw(
          s, batch_, cs.T_group > 0 ? convoy_assemble_target_(pad_target) : 0,
          cs.group_has_prefill);
    } catch (const std::exception &e) {
      assemble_failed_(e, cs, pad_target);
      return 0;
    }
    if (cs.T_group > 0) {
      stamp_ep_lockstep(cs, pad_target);
      launch_now = true;
    }
    begun = &s;
  } else {
    begun = &engine_.step_begin_raw(batch_);
    launch_now = begun->num_scheduled > 0;
  }
  const ScheduleResult &sched = *begun;
  note_prompt_cache(sched);
  note_preemptions(sched);
  first_step_done_ = true;
  const int32_t launched = sched.num_scheduled;
  const int32_t slot = next_slot_;
  // Everything that reads step k's rows' requests runs here, before the
  // early fold below. (The step-time sample after the fold reads only step k's
  // ScheduleResult and batch_; the fold reads the scheduler's result but does
  // not write it, and does not assemble.) That fold of
  // step k-1 can retire a request
  // step k carries (EOS or a stop string) and erase its ReqState; fill_rows
  // would then throw and fail_forward would stop the server. The row still
  // runs, as on the decode path: the engine keeps it FINISHING until step k's
  // fold, and fan_out_async drops its token.
  RowSampling rows;
  if (launch_now) {
    AsyncSlot &a = aslots_[slot];
    a.no_emit.clear();
    a.decode = step_prompt_rows_(sched) == 0;
    for (int32_t k = 0; k < sched.num_scheduled; ++k) {
      if (!sched.emits_token[k])
        a.no_emit.insert(sched.req_ids[k]);
    }
    try {
      fill_rows(rows);
    } catch (const std::exception &e) {
      fail_forward(e);
      return 0;
    }
  }
  // A STEP WITH PROMPT ROWS IS COLLECTED BEHIND, NOT AHEAD. Its launch is the
  // Python enqueue of a prompt forward (60-200 ms on DeepSeek-V4, against ~1 ms
  // for a decode graph replay), so launching it first held step k-1's tokens --
  // and the requests k-1 finishes, and the clients waiting on them -- for that
  // long. Before such a step, step k-1 is collected, fanned out and folded
  // first; the GPU is still busy with step k-1 meanwhile, and the prompt
  // forward's first kernels follow it within the fold. A decode-only step is
  // launched first, as before, so its host work overlaps step k-1's GPU time.
  // Folding k-1 after k was scheduled is what the overlap mode already does
  // (placeholders, FINISHING); the order of fold and launch does not matter to it.
  //
  // EARLY COLLECT (enable_early_collect): the prompt step is launched at once
  // and its launcher collects step k-1 from inside the launch (collect_early),
  // after it has queued part of step k: the GPU goes from k-1 to k without
  // waiting for the host, and k starts with that part as its lead. k-1's tokens
  // still go out when k-1's GPU work ends, as long as the launcher reaches its
  // collect point before then. Not under the EP convoy: there it would run
  // inside the launch, between the enqueues of the step's exchanges, which no
  // rank's peers agree on; it was left off when the async loop reached the
  // convoy. The collect order OUTSIDE the launch (behind or ahead, below) is
  // per rank and not part of the lockstep. Under MTP too: the
  // collect run from inside the launch marks no rollback itself, so a slot a
  // finished request gave back, and the new owner seeded in this launch, is
  // never marked for the dead row (mark_surviving_cuts_).
  //
  // ONLY BEHIND A PROMPT STEP. A prompt step in flight has a GPU tail of
  // 70-130 ms after its own launch returns (1x B200 8,192-row steps, 4x B300
  // 16,384-row steps), longer than the launcher needs to reach its collect
  // point, so its tokens go out on time and the next prompt step's host work
  // runs beside that tail. A decode step in flight (10-20 ms) ends before the
  // collect point: its tokens waited ~20 ms for it and c32 lost 12.2 % on one
  // B200, so it is collected behind.
  //
  // WHICH ROWS ARE PROMPT ROWS (step_prompt_rows_). With pad mode off this is
  // the batch's prefill rows, the convoy's prompt-shaped pad rows included,
  // as before. Under the convoy with pad mode on (DeepSeek-V4 MTP), every
  // decode row is a pair and prefill-class, so every round with a real row
  // pads prompt-shaped: a rank holding pairs at exactly T_group gets no pad
  // row and a narrower rank gets one. Counting pads, the narrower rank would
  // collect behind on every decode round and the wider one ahead. So under
  // pad mode only this rank's real prompt rows count; a pairs-only round is a
  // decode step on every rank, as a pairs-only step is on one GPU. The collect
  // order may still differ between ranks when one rank holds a real prompt
  // row and another does not, as it does with pad mode off: the collect waits
  // on step k-1's event and folds this rank's own scheduler, it enqueues no
  // exchange (tnd.model_runner forward_collect), and every rank has folded
  // step k-1 before its next rendezvous either way.
  const bool behind = launch_now && step_prompt_rows_(sched) > 0 && inflight_;
  const bool early = behind && early_collect_ && convoy_ == nullptr &&
                     !aslots_[inflight_slot_].decode;
  if (behind && !early) {
    if (!collect_inflight_async())
      return 0;
    inflight_ = false;
  }
  if (launch_now) {
    AsyncSlot &a = aslots_[slot];
    a.queued = inflight_;
    // L2 sample inputs. Prefill tokens = batch tokens minus the decode
    // region's tokens (prefill_query_tokens, as the sync path's sample). A
    // verify row's K drafts are decode-region tokens, not prompt tokens; the
    // decode row count alone would count them as prefill. Under the convoy
    // the batch is padded to T_group, so this is the group's width -- what the
    // step's time follows. A group step with no prompt has pad rows of one
    // token each; they are not prefill work. Under pad mode a pairs-only round
    // pads prompt-shaped too, so a rank that cannot tell which round it is
    // gives no sample (-1, sample_prompt_tokens_).
    a.obs_decode_rows = batch_.num_decodes;
    a.obs_decode_tokens = batch_.num_decode_tokens;
    a.obs_prefill_tokens = sample_prompt_tokens_(sched, convoy_step_has_no_prompt);
    // Depth work: this rank's rows; -1 (depth-free fit only) under the convoy,
    // as in step_once.
    a.obs_depth_work = (observe_prefill_steps_ && convoy_ == nullptr)
                           ? tnd::prefill_depth_work(sched)
                           : -1.0;
    a.launch_ns = now_ns();
    // /metrics spec counters: the rows the collect will fold (fold_spec_accepts_).
    // The buffers hold every row of a batch (size_async_buffers: max_num_seqs
    // without the convoy, batch_rows_ with it, pad rows included), so the clamp
    // below never drops a row. A copy into buffers sized at start.
    a.spec_rows = 0;
    if (async_ragged_ && batch_.spec_k != nullptr && batch_.req_ids != nullptr) {
      const int32_t rows = std::min<int32_t>(batch_.num_reqs,
                                             static_cast<int32_t>(a.spec_row_k.size()));
      std::copy(batch_.req_ids, batch_.req_ids + rows, a.spec_row_ids.begin());
      std::copy(batch_.spec_k, batch_.spec_k + rows, a.spec_row_k.begin());
      a.spec_rows = rows;
    }
    // Convoy wire v7: this step's round and route (stamped above), timed launch
    // to collect for rank 0's price (collect_inflight_async).
    a.route_shape = route_shape_;
    a.route = (convoy_ != nullptr && route_timing_.load(std::memory_order_relaxed))
                  ? route_
                  : tnd::kLockstepRouteNone;
    early_ok_ = early;
    early_failed_ = false;
    try {
      const bool have_rows = (batch_.num_reqs > 0 && batch_.req_ids != nullptr);
      g_served_steps.fetch_add(1, std::memory_order_relaxed);
      async_.launch(batch_, step_sp_, have_rows ? &rows : nullptr, slot);
      early_ok_ = false;
    } catch (const ForwardOutOfMemory &e) {
      early_ok_ = false;
      // Under the convoy only when the rank kept the lockstep (see step_once).
      if (convoy_ != nullptr && !e.lockstep_kept) {
        fail_forward(e);
        return 0;
      }
      // Nothing of step k was launched on the host side's books: undo it
      // (collecting step k-1 first if it is still in flight) and go on.
      recover_forward_oom_(sched, e);
      dispatch_pending_restores_();
      return 0;
    } catch (const std::exception &e) {
      early_ok_ = false;
      if (!early_failed_)
        fail_forward(e);
      return 0;
    }
    if (early_failed_)
      return 0; // collect_early's collect failed; fail_forward already ran
    if (oom_cap_steps_left_ > 0 && --oom_cap_steps_left_ == 0)
      engine_.set_oom_prefill_cap(0);
    oom_chain_step_();
    if (a.decode)
      async_launch_ns_ = now_ns() - t_begin;
  }
  // Dispatch detached host-tier restore jobs AFTER forward_launch (never
  // delaying launch, and after step k's spill gathers are on the stream).
  dispatch_pending_restores_();

  // 2. Collect step k-1 (the GPU is now busy with step k), fan it out, fold.
  if (inflight_ && !collect_inflight_async())
    return 0;
  // Step k-1 is folded, step k+1 is not scheduled: the point where rows the
  // runner rewound during step k's launch are undone.
  apply_pending_undos_();

  if (launch_now) {
    inflight_ = true;
    inflight_slot_ = slot;
    next_slot_ = slot ^ 1;
  } else {
    inflight_ = false;
  }
  return launched;
}

int32_t ServeLoop::step_prompt_rows_(const ScheduleResult &s) const {
  if (!convoy_pads_pairs_())
    return batch_.num_prefills;
  int32_t rows = 0;
  for (int32_t k = 0; k < s.num_scheduled; ++k)
    rows += s.is_prefill[k] ? 1 : 0;
  return rows;
}

int32_t ServeLoop::sample_prompt_tokens_(const ScheduleResult &s,
                                         bool group_no_prompt) const {
  // The padded width: every prompt-shaped token the batch holds, the convoy's
  // pad rows included. Under the convoy the step lasts as long as the group's
  // widest rank, so on a round where some rank prefills this stands for it.
  const int32_t padded_width =
      group_no_prompt ? 0 : std::max(0, prefill_query_tokens(batch_));
  if (!convoy_pads_pairs_())
    return padded_width;
  // Pad mode under the convoy: every round with a real row is prefill-shaped,
  // so the padded width alone would count a pairs-only round's pads as prompt
  // work.
  if (step_prompt_rows_(s) > 0)
    return padded_width;  // this rank prefills: the round really is a prompt round
  if (batch_.num_reqs <= s.num_scheduled)
    return 0;  // no prompt row and no convoy pad: this rank's batch is its own
               // pairs, exactly T_group wide, whether or not a peer prefills;
               // it ran no prompt-shaped token
  // No prompt row of its own, but convoy pads: a peer is wider. Two wire
  // fields prove a peer holds a real prompt row (with pad mode every pair
  // reports as a multi-token CONTEXT row, first position past 0, and never as a
  // 1-token row): a 1-token row anywhere (group_has_single, a one-token
  // admission), or a multi-token row that is not a context row on some rank
  // (group_multi_rows > group_context_rows: both are maxima over the ranks and
  // a rank's context rows never exceed its multi rows, so the gap means some
  // rank has a row of 2+ tokens starting at position 0, a fresh prompt).
  if (batch_.ep_group_has_single != 0 ||
      batch_.ep_group_multi_rows > batch_.ep_group_context_rows)
    return padded_width;
  // Otherwise this rank cannot tell a peer's prompt round (a later chunk or a
  // resumed prompt starts past 0 and reports like a pair; a fresh prompt is
  // hidden when a peer's pair count is the larger maximum) from a pairs-only
  // round of a wider peer. No sample (-1): the caller skips it.
  return -1;
}

bool ServeLoop::collect_early() {
  if (!early_ok_ || !inflight_)
    return false;
  early_ok_ = false; // once per launch
  if (!collect_inflight_async()) {
    early_failed_ = true;
    return false;
  }
  inflight_ = false;
  return true;
}

bool ServeLoop::collect_inflight_async() {
  const int32_t pslot = inflight_slot_;
  AsyncSlot &p = aslots_[pslot];
  int32_t n = 0;
  try {
    n = call_async_collect(pslot);
  } catch (const std::exception &e) {
    fail_forward(e);
    return false;
  }
  // /metrics spec counters, before fan_out_async's length cut lowers a count.
  if (async_ragged_ && p.spec_rows > 0)
    fold_spec_accepts_(n, p.out_req_ids.data(), p.acc.data(), p.spec_rows,
                       p.spec_row_ids.data(), p.spec_row_k.data());
  const uint64_t t_collect = now_ns();
  // L2: this step's time. A step launched behind another one started on the
  // GPU when that one's collect returned; any other step started with its own
  // launch call, whose host time is part of what the clients wait for.
  // A negative prompt-token count is a step that gives no sample
  // (sample_prompt_tokens_, pad mode under the convoy only).
  if (observe_prefill_steps_ && p.obs_prefill_tokens < 0)
    prefill_samples_skipped_.fetch_add(1, std::memory_order_relaxed);
  if (observe_prefill_steps_ && p.obs_prefill_tokens >= 0) {
    const uint64_t t_start = (p.queued && async_collect_ns_ > p.launch_ns)
                                 ? async_collect_ns_
                                 : p.launch_ns;
    if (t_start != 0 && t_collect > t_start) {
      const double step_ms = static_cast<double>(t_collect - t_start) / 1.0e6;
      if (p.obs_depth_work >= 0.0)
        engine_.observe_prefill_step_at_depth(p.obs_prefill_tokens, p.obs_decode_rows,
                                              p.obs_depth_work, step_ms);
      else
        engine_.observe_prefill_step(p.obs_prefill_tokens, p.obs_decode_rows, step_ms);
      prefill_samples_sent_.fetch_add(1, std::memory_order_relaxed);
      prefill_sample_tokens_sent_.fetch_add(p.obs_prefill_tokens, std::memory_order_relaxed);
      note_prefill_time_model_();
    }
  }
  if (cpp_spec_proposer_.load(std::memory_order_acquire) && p.decode &&
      p.obs_decode_rows > 0) {
    const uint64_t t_start = (p.queued && async_collect_ns_ > p.launch_ns)
                                 ? async_collect_ns_
                                 : p.launch_ns;
    if (t_start != 0 && t_collect > t_start) {
      const double step_ms = static_cast<double>(t_collect - t_start) / 1.0e6;
      engine_.observe_spec_step_time(p.obs_decode_rows, p.obs_decode_tokens,
                                     step_ms);
    }
  }
  // Convoy wire v7: the step's time, by the L2 rule above, prices its lockstep
  // route on rank 0.
  if (p.route != tnd::kLockstepRouteNone) {
    const uint64_t t_start = (p.queued && async_collect_ns_ > p.launch_ns)
                                 ? async_collect_ns_
                                 : p.launch_ns;
    if (t_start != 0 && t_collect > t_start)
      observe_lockstep_route_(p.route_shape, p.route,
                              static_cast<double>(t_collect - t_start) / 1.0e6);
    p.route = tnd::kLockstepRouteNone;
  }
  if (p.decode && p.queued && async_collect_ns_ != 0) {
    async_period_prev_ns_ = async_period_ns_;
    async_period_ns_ = t_collect - async_collect_ns_;
  }
  async_collect_ns_ = t_collect;
  const size_t live = states_.size(); // only retirements shrink it below
  // Fan-out first: the min_tokens floor rewrites out_finished and the length
  // cut rewrites a ragged count, and the fold must see the rewritten values.
  fan_out_async(pslot, n, t_collect);
  const int32_t m = compact_async_fold(pslot, n);
  // The ragged form (phase A5): each kept row's count and its tokens at its
  // offset into the slot's token array, as the synchronous loop folds.
  engine_.step_end_raw(m, fold_ids_.data(),
                       async_ragged_ ? p.ids.data() : fold_toks_.data(),
                       fold_fins_.get(), /*indices_ptr=*/nullptr, finished_info_,
                       async_ragged_ ? fold_acc_.data() : nullptr,
                       async_ragged_ ? fold_off_.data() : nullptr);
  process_finished();
  async_retired_ = states_.size() < live;
  // After the fold: only now does the engine know which cut rows' requests keep
  // running (the min_tokens floor above, the length limit, stop strings and
  // aborts in the fold). A step with no cut row pays this one compare.
  if (p.cut_n > 0 && !mark_surviving_cuts_(pslot))
    return false;
  return true;
}

int32_t ServeLoop::call_async_collect(int32_t slot) {
  AsyncSlot &p = aslots_[slot];
  if (!async_ragged_)
    return async_.collect(slot, p.out_req_ids.data(), p.out_tokens.data(),
                          p.out_finished.get());
  SpecCutOut cut{p.cut_rows.data(), p.cut_slots.data(), 0,
                 static_cast<int32_t>(p.acc.size())};
  const int32_t n = async_.collect_spec(slot, p.out_req_ids.data(), p.out_tokens.data(),
                                        p.out_finished.get(), p.acc.data(), p.ids.data(),
                                        p.off.data(), static_cast<int32_t>(p.ids.size()),
                                        &cut);
  p.cut_n = cut.n;
  return n;
}

// THE EOS CUT'S ROLLBACK MARK, ONLY FOR A LIVE OWNER. A cut row's rollback mark
// is keyed by the spec slot the row ran on. The scheduler gives a finished or
// aborted request's slot back at once, also with a frame in flight, and a
// request admitted in the step now being launched may hold it already. Under
// early collect this collect runs inside that launch, after the new owner's
// seed (_spec_seed / _clear_admitted_reject), so a mark written for the dead
// row would stay set on the new owner and restore the old owner's shadow on its
// next verify row. A request that keeps running (the min_tokens floor) holds
// its slot and has no row behind the cut frame (SchedulerCore
// held_by_eos_floor), so its mark lands before its next row on every path, as
// it did when the collect itself marked.
bool ServeLoop::mark_surviving_cuts_(int32_t slot) {
  AsyncSlot &p = aslots_[slot];
  const int32_t n = p.cut_n;
  p.cut_n = 0;
  for (int32_t i = 0; i < n; ++i)
    p.cut_ids[i] = p.out_req_ids[p.cut_rows[i]];
  engine_.live_spec_slots(p.cut_ids.data(), n, p.cut_live.data());
  int32_t m = 0;
  for (int32_t i = 0; i < n; ++i) {
    if (p.cut_live[i] >= 0 && p.cut_live[i] == p.cut_slots[i])
      p.cut_rows[m++] = p.cut_rows[i]; // in place: m <= i
  }
  spec_cut_marked_ += m;
  spec_cut_dropped_ += n - m;
  if (m == 0)
    return true;
  try {
    if (!async_.mark_cut)
      throw std::runtime_error(
          "async collect reported EOS-cut rows that keep running, and the forward "
          "has no mark_cut: their model state would stay one token ahead");
    async_.mark_cut(slot, p.cut_rows.data(), m);
  } catch (const std::exception &e) {
    fail_forward(e);
    return false;
  }
  return true;
}

// Whether the fold sees collected row rid: not a convoy pad row (no request
// behind it) and not an intermediate prompt chunk (not a token; see the header
// above).
bool ServeLoop::async_row_folded(const AsyncSlot &p, uint64_t rid) const {
  if (convoy_ != nullptr && tnd::BatchAssembler::is_pad_req_id(rid, batch_rows_))
    return false;
  return p.no_emit.empty() || p.no_emit.count(rid) == 0;
}

int32_t ServeLoop::compact_async_fold(int32_t slot, int32_t n) {
  const AsyncSlot &p = aslots_[slot];
  int32_t m = 0;
  for (int32_t i = 0; i < n; ++i) {
    if (!async_row_folded(p, p.out_req_ids[i]))
      continue;
    fold_ids_[m] = p.out_req_ids[i];
    fold_toks_[m] = p.out_tokens[i];
    fold_fins_[m] = p.out_finished[i];
    if (async_ragged_) {
      fold_acc_[m] = p.acc[i];
      fold_off_[m] = p.off[i];
    }
    ++m;
  }
  return m;
}

int32_t ServeLoop::async_row_tokens(int32_t slot, int32_t i, const ReqState &st,
                                    const int32_t **toks) {
  AsyncSlot &a = aslots_[slot];
  if (!async_ragged_) {
    *toks = &a.out_tokens[i];
    return 1;
  }
  // The length cut, before anything streams (the synchronous fan-out's rule).
  a.acc[i] = spec_tokens_within_limit(a.acc[i], st.gen_tokens, st.sp.max_new_tokens);
  *toks = &a.ids[a.off[i]];
  return a.acc[i];
}

// The fan-out stamp of one collected row (metrics on only): every token of a row
// shares it, as on the synchronous loop.
void ServeLoop::stamp_fanout(ReqState &st, uint64_t fanout_ns) {
  // fanout_ns: fan_out_async's stamp for this row (a clock read per row for the
  // owner of the shared file, the collect's clock read otherwise); 0 = none.
  if (fanout_ns == 0)
    return;
  if (st.first_token_ns == 0)
    st.first_token_ns = fanout_ns;
  st.last_token_ns = fanout_ns;
}

void ServeLoop::stream_async_row(uint64_t rid, ReqState &st, const int32_t *toks,
                                 int32_t cnt, uint64_t fanout_ns) {
  stamp_fanout(st, fanout_ns);
  for (int32_t t = 0; t < cnt; ++t) {
    ++st.gen_tokens;
    std::string delta = st.detok->push(toks[t]);
    if (!delta.empty())
      st.sink->on_delta(rid, delta);
    if (st.detok->stopped())
      break;
  }
}

void ServeLoop::fan_out_async(int32_t slot, int32_t n, uint64_t collect_ns) {
  AsyncSlot &a = aslots_[slot];
  // Token stamps: one clock read per row for the owner of the shared file; the
  // collect's own clock read for a copy with a private page (see step_once).
  const bool stamp_rows = metrics_ != nullptr && metrics_->sidecar_reads();
  const uint64_t step_stamp_ns =
      (!stamp_rows && ((metrics_ != nullptr && metrics_->recording()) || ev_ops_ != nullptr))
          ? collect_ns
          : 0;
  uint64_t step_gen = 0, step_prompt = 0; // vLLM token counters (count_vllm_tokens_)
  for (int32_t i = 0; i < n; ++i) {
    const uint64_t rid = a.out_req_ids[i];
    auto it = states_.find(rid);
    if (it == states_.end())
      continue; // retired while this step was in flight: post-death token
    if (!a.no_emit.empty() && a.no_emit.count(rid))
      continue; // intermediate prefill chunk
    ReqState &st = it->second;
    const uint64_t fanout_ns = stamp_rows ? now_ns() : step_stamp_ns;
    const int32_t *toks = nullptr;
    const int32_t cnt = async_row_tokens(slot, i, st, &toks);
    const uint64_t gen_before = st.gen_tokens;
    stream_async_row(rid, st, toks, cnt, fanout_ns);
    count_vllm_tokens_(st, gen_before, step_gen, step_prompt);
    // min_tokens floor: same rule as the synchronous fan-out.
    if (a.out_finished[i] && st.sp.min_tokens > 0 &&
        st.gen_tokens < static_cast<uint64_t>(st.sp.min_tokens))
      a.out_finished[i] = false;
    if (st.detok->stopped()) {
      // The request may already have step k in flight: abort parks it as
      // FINISHING until that step's fold lands (SchedulerCore overlap mode).
      engine_.abort_request(rid);
      finish_request(rid, st, TerminalSlot::kSuccessStop, "stop");
      states_.erase(it);
    }
  }
  add_vllm_tokens_(step_gen, step_prompt);
  if (ev_ops_ != nullptr) // FIRST_TOKEN, out of the loop (see step_once)
    ev_first_tokens_(a.out_req_ids.data(), n);
}

void ServeLoop::check_seq_capacity() const {
  if (!cfg_.max_blocks_per_seq_explicit)
    return; // auto-config derived it: bounded where it is derived
  const int64_t pool_blocks =
      cfg_.kv_capacity_blocks > 0 ? cfg_.kv_capacity_blocks : cfg_.num_blocks;
  if (static_cast<int64_t>(cfg_.max_blocks_per_seq) <= pool_blocks)
    return;
  const int64_t bs = cfg_.block_size;
  throw std::invalid_argument(
      "--max-blocks-per-seq " + std::to_string(cfg_.max_blocks_per_seq) + " (" +
      std::to_string(cfg_.max_blocks_per_seq * bs) +
      " tokens per sequence) is larger than the whole KV pool (" +
      std::to_string(pool_blocks) + " blocks, " + std::to_string(pool_blocks * bs) +
      " tokens), so a sequence that long can never be served. Lower the flag, or "
      "drop it and let auto-config derive the cap.");
}

void ServeLoop::start() {
  check_seq_capacity();
  bool expected = false;
  if (!running_.compare_exchange_strong(expected, true))
    return; // already running
  {
    std::lock_guard<std::mutex> lk(mu_);
    accepting_ = true;
  }
  driving_ = true;  // before the thread exists: its creation orders this write
  // EVENTS: read the subscription once, here, never per step. With no provider
  // subscribed both stay null and the driver does no event work.
  tnd::plugin_host::EventBus &bus = tnd::plugin_host::EventBus::get();
  ev_ops_ = bus.on(TND_EV_OPERATIONS) ? &bus : nullptr;
  if (bus.on(TND_EV_FAULT) && fault_watch_ == nullptr)
    fault_watch_.reset(new tnd::plugin_host::FaultWatch(bus, kFaultSources));
  driver_ = std::thread(&ServeLoop::driver_main, this);
}

uint64_t ServeLoop::ev_stamp_() {
  if (ev_stamp_ns_ == 0)
    ev_stamp_ns_ = now_ns(); // CLOCK_MONOTONIC, once per driver iteration
  return ev_stamp_ns_;
}

void ServeLoop::ev_op_(uint32_t kind, uint64_t req_id) {
  auto t = ev_tenant_.find(req_id);
  // The payload is zero: events.h defines none for the OPERATIONS codes.
  ev_ops_->op(kind, req_id, t != ev_tenant_.end() ? t->second : 0, ev_stamp_(), nullptr, 0);
}

void ServeLoop::ev_admit_(uint64_t req_id, uint64_t tenant_id) {
  if (tenant_id != 0)
    ev_tenant_[req_id] = tenant_id;
}

void ServeLoop::ev_first_tokens_(const uint64_t *rids, int32_t n) {
  for (int32_t i = 0; i < n; ++i) {
    auto it = states_.find(rids[i]);
    if (it == states_.end())
      continue; // retired this step: ev_finish_ wrote its FIRST_TOKEN
    ReqState &st = it->second;
    if (st.first_token_ns != 0 && !st.ev_first_token_sent) {
      st.ev_first_token_sent = true;
      ev_op_(TND_EV_OP_FIRST_TOKEN, rids[i]);
    }
  }
}

void ServeLoop::ev_finish_(uint64_t req_id, ReqState &st) {
  // A request that got its first token and ended in the same step (a stop
  // string) gets its FIRST_TOKEN here, before its FINISH.
  if (st.first_token_ns != 0 && !st.ev_first_token_sent) {
    st.ev_first_token_sent = true;
    ev_op_(TND_EV_OP_FIRST_TOKEN, req_id);
  }
  ev_op_(TND_EV_OP_FINISH, req_id);
  ev_tenant_.erase(req_id);
}

void ServeLoop::ev_preempt_(const ScheduleResult &s) {
  for (int32_t k = 0; k < s.num_preempted; ++k)
    ev_op_(TND_EV_OP_PREEMPT, s.preempted_req_ids[k]);
}

void ServeLoop::report_fault_() {
  if (fault_watch_ != nullptr)
    (void)fault_watch_->report(0); // the slot of this process's one driver thread
}

bool ServeLoop::begin_drain() {
  // convoy_ is set in the constructor and reset only by stop(), which the
  // caller of this function also makes; no driver state is read here.
  if (convoy_ != nullptr)
    return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (!accepting_)
    return false;
  draining_.store(true, std::memory_order_release);
  return true;
}

bool ServeLoop::end_drain() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!accepting_)
    return false;
  draining_.store(false, std::memory_order_release);
  return true;
}

bool ServeLoop::wait_parked(std::chrono::milliseconds cap) {
  std::unique_lock<std::mutex> lk(mu_);
  return park_cv_.wait_for(lk, cap, [this] {
    return !running_.load(std::memory_order_acquire) || (parked_ && admit_queue_.empty());
  });
}

void ServeLoop::open_for_test() {
  std::lock_guard<std::mutex> lk(mu_);
  accepting_ = true;
}

// The /metrics speculative-decoding counters, with vLLM's meaning
// (vllm/v1/spec_decode/metrics.py SpecDecodingStats.observe_draft_stats_per_req,
// called from vllm/v1/core/sched/scheduler.py update_from_output for every
// request with scheduled spec tokens; main on 2026-11-29):
//   num_drafts           += 1 per request per step with drafts: here one verify
//                           row, a row whose batch spec_k is above 0;
//   num_draft_tokens     += len(scheduled_spec_token_ids): here spec_k;
//   num_accepted_tokens  += len(generated_token_ids) - 1 (one token sampled per
//                           step): here the row's count minus the bonus token,
//                           acc - 1, at least 0 and at most spec_k;
//   num_accepted_tokens_per_pos[p] += 1 for each p < accepted.
// The count is the forward's: after the EOS cut of serve.finish_verify_rows and
// before the serve loop's length cut (spec_tokens_within_limit). vLLM counts
// before its stop check, so a pair cut at an EOS counts one accept fewer here.
// A row whose output id is not its batch row's id is skipped. The forward
// echoes one output per batch row, in batch order (step_once, the EP convoy
// comment), so the test only guards that pairing. Driver thread only: one relaxed add per counter
// per step and one per accepted position; no allocation, lock or clock read.
void ServeLoop::fold_spec_accepts_(int32_t n, const uint64_t *out_ids, const int32_t *acc,
                                   int32_t n_rows, const uint64_t *row_ids,
                                   const int32_t *row_k) {
  const int32_t k_max = cfg_.num_spec_tokens;
  const bool cpp_prop = cpp_spec_proposer_.load(std::memory_order_acquire);
  const int32_t gov_k_cap = std::min(k_max, SpecBudgetGovernor::kMaxK);
  int32_t pos_drafted[SpecBudgetGovernor::kMaxK] = {};
  int32_t pos_accepted[SpecBudgetGovernor::kMaxK] = {};
  uint64_t drafts = 0, draft_tokens = 0, accepted = 0;
  const int32_t m = std::min(n, n_rows);
  for (int32_t i = 0; i < m; ++i) {
    const int32_t k = row_k[i];
    if (k <= 0 || out_ids[i] != row_ids[i])
      continue;
    const int32_t a = std::max(0, std::min(acc[i] - 1, std::min(k, k_max)));
    ++drafts;
    draft_tokens += static_cast<uint64_t>(k);
    accepted += static_cast<uint64_t>(a);
    for (int32_t p = 0; p < a; ++p)
      spec_accepted_per_pos_[p].fetch_add(1, std::memory_order_relaxed);
    if (cpp_prop) {
      const int32_t kc = std::min(k, gov_k_cap);
      const int32_t ac = std::min(a, kc);
      for (int32_t p = 0; p < kc; ++p)
        ++pos_drafted[p];
      for (int32_t p = 0; p < ac; ++p)
        ++pos_accepted[p];
    }
  }
  if (drafts == 0)
    return;
  spec_drafts_.fetch_add(drafts, std::memory_order_relaxed);
  spec_draft_tokens_.fetch_add(draft_tokens, std::memory_order_relaxed);
  spec_accepted_tokens_.fetch_add(accepted, std::memory_order_relaxed);
  if (cpp_prop && gov_k_cap > 0)
    engine_.observe_spec_accepts(pos_drafted, pos_accepted, gov_k_cap);
}

// vllm:generation_tokens_total and vllm:prompt_tokens_total with vLLM's
// population (vllm/v1/metrics/stats.py IterationStats.update_from_output, main
// on 2026-11-29): every engine output adds len(output.new_token_ids) to
// num_generation_tokens; an output of a request still prefilling (its first
// token) adds prefill_stats.num_prompt_tokens, the whole prompt, prefix-cache
// hits included (PromptTokenStats: computed + local_cache_hit +
// external_kv_transfer = total). Here: the tokens a row streamed this step, and
// the request's prompt length (ReqState::prompt_tokens) on the step that
// streams its first token. gen_tokens never returns to 0, so a preemption
// replay or an out-of-memory requeue adds no second prompt.
void ServeLoop::count_vllm_tokens_(const ReqState &st, uint64_t gen_before, uint64_t &step_gen,
                                   uint64_t &step_prompt) {
  step_gen += st.gen_tokens - gen_before;
  if (gen_before == 0 && st.gen_tokens != 0)
    step_prompt += st.prompt_tokens;
}

// One relaxed add per counter per step, only when the step streamed a token.
void ServeLoop::add_vllm_tokens_(uint64_t step_gen, uint64_t step_prompt) {
  if (step_gen != 0)
    generation_tokens_.fetch_add(step_gen, std::memory_order_relaxed);
  if (step_prompt != 0)
    prompt_tokens_.fetch_add(step_prompt, std::memory_order_relaxed);
}

LoopCounters ServeLoop::loop_counters() const {
  LoopCounters c;
  c.prompt_tokens = prompt_tokens_.load(std::memory_order_relaxed);
  c.generation_tokens = generation_tokens_.load(std::memory_order_relaxed);
  c.preemptions = preemptions();
  c.num_spec_tokens = std::max(0, cfg_.num_spec_tokens);
  c.spec_drafts = spec_drafts_.load(std::memory_order_relaxed);
  c.spec_draft_tokens = spec_draft_tokens_.load(std::memory_order_relaxed);
  c.spec_accepted_tokens = spec_accepted_tokens_.load(std::memory_order_relaxed);
  if (spec_accepted_per_pos_ != nullptr) {
    c.spec_accepted_per_pos.resize(static_cast<size_t>(c.num_spec_tokens));
    for (int32_t p = 0; p < c.num_spec_tokens; ++p)
      c.spec_accepted_per_pos[p] = spec_accepted_per_pos_[p].load(std::memory_order_relaxed);
  }
  return c;
}

// The one terminal path for an accepted request. Driver thread only: states_
// and engine_ are driver-owned, and the latch that makes this exactly-once is a
// plain bool for that reason. The metric slot and the sink string are
// independent by design — client-visible behaviour never changes, only the
// classification the metric carries.
void ServeLoop::finish_request(uint64_t rid, ReqState &st, TerminalSlot slot,
                               const char *sink_reason) {
  if (st.terminal_recorded)
    return; // a late cancel, or stale engine output for a retired request
  st.terminal_recorded = true;
  if (ev_ops_ != nullptr) // every terminal of an accepted request, placed or not
    ev_finish_(rid, st);
  if (st.cached_tokens < 0) { // finished without ever being placed
    never_placed_.fetch_sub(1, std::memory_order_relaxed);
    never_placed_blocks_.fetch_sub(st.queue_blocks, std::memory_order_relaxed);
  }
  if (!oom_retried_.empty())
    oom_retried_.erase(rid);

  // Token counters for the autotune window. A successful terminal adds its tokens; any
  // other terminal adds one failure and no tokens. Independent of the metrics page.
  if (static_cast<uint32_t>(slot) <=
      static_cast<uint32_t>(TerminalSlot::kSuccessUnknown))
    window_stats_.record_success(st.prompt_tokens, st.cached_tokens,
                                 st.gen_tokens, st.first_block_key);
  else
    window_stats_.record_failure();

  if (metrics_ != nullptr && metrics_->recording()) {
    const uint32_t idx = static_cast<uint32_t>(slot);
    const bool success =
        idx <= static_cast<uint32_t>(TerminalSlot::kSuccessUnknown);
    // Latencies belong to successful logical requests only, and the histogram
    // writes precede the counter so a reader that sees the count has the
    // latency.
    if (success && st.handler_entry_ns != 0) {
      // An invalid or reversed stamp skips the histogram but still counts the
      // terminal. A zero-token success has no latency at all.
      if (st.first_token_ns > st.handler_entry_ns)
        metrics_->observe_ttft(st.first_token_ns - st.handler_entry_ns);
      if (st.last_token_ns > st.handler_entry_ns)
        metrics_->observe_e2e(st.last_token_ns - st.handler_entry_ns);
      // Request-level mean TPOT. Undefined below two generated tokens, so those
      // requests do not update the histogram at all. gen_tokens is the same
      // count usage.completion_tokens reports, so the two can never disagree.
      if (st.gen_tokens >= 2 && st.last_token_ns > st.first_token_ns)
        metrics_->observe_tpot((st.last_token_ns - st.first_token_ns) /
                               (st.gen_tokens - 1));
    }
    metrics_->record_terminal(slot);
  }

  // BRACES ARE LOAD-BEARING: without them `if (st.sink)` would guard only the
  // first call and the rest would run unconditionally, dereferencing a null
  // sink on shutdown for any request whose sink had already been released.
  if (st.sink) {
    // Drain the detokenizer before the final callbacks: trailing
    // incomplete-UTF-8 bytes (and any stop-string-prefix holdback) withheld by
    // push() must reach the client, not be silently dropped at retirement.
    // Once the detokenizer has stopped this is a no-op — the stop string and
    // everything after it stay excluded.
    std::string tail = st.detok->flush();
    if (!tail.empty())
      st.sink->on_delta(rid, tail);
    // Usage before the terminal, so a sink that renders it (streaming usage
    // chunk, non-streaming body) has the count in hand when it finishes.
    if (st.cached_tokens >= 0)
      st.sink->on_prompt_cache(rid, static_cast<uint64_t>(st.cached_tokens));
    st.sink->on_usage(rid, st.gen_tokens);
    st.sink->on_finish(rid, sink_reason);
  }
}

void ServeLoop::finish_pending(Pending &p, TerminalSlot slot,
                               const char *sink_reason) {
  window_stats_.record_failure(); // never admitted: no tokens
  never_placed_.fetch_sub(1, std::memory_order_relaxed);
  never_placed_blocks_.fetch_sub(p.queue_blocks, std::memory_order_relaxed);
  if (metrics_ != nullptr && metrics_->recording())
    metrics_->record_terminal(slot);
  if (p.sink) {
    p.sink->on_usage(p.req_id, 0); // never admitted, so nothing was generated
    p.sink->on_finish(p.req_id, sink_reason);
  }
}

// Window summary and simulation log. Reads the step-1 counters, the engine's gauges and the current
// settings, and hands the lines AutoTune returns to a logger thread (NonBlockingLog). It calls no
// setter and never waits: the counters are atomics, and a full log ring drops a line. While the engine is idle the
// driver loop is parked and this does not run, so an idle period produces no lines; the first
// window after it covers the whole elapsed time and says so in its "(N s)".
void ServeLoop::autotune_tick() {
  const double now_s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
  if (!autotune_.due(now_s))
    return;
  size_t queued = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    queued = admit_queue_.size();
  }
  AutoTuneGauges g;
  g.running = static_cast<uint64_t>(engine_.num_running());
  g.waiting = static_cast<uint64_t>(engine_.num_waiting()) +
              static_cast<uint64_t>(engine_.num_restoring()) +
              static_cast<uint64_t>(queued);
  g.kv_total_blocks = static_cast<uint64_t>(engine_.num_total_blocks());
  g.kv_free_blocks = static_cast<uint64_t>(engine_.num_free_blocks());
  // The window-plane pool is separate from the block pool: `kv free` can read
  // 94-99 % while every plane is taken (4x B300 EP4 lg4 c512, 2026-11-24).
  // planes_enabled(): the gauge reads the shared plane pool of either kind.
  if (engine_.planes_enabled()) {
    const auto p = engine_.window_plane_stats();
    g.plane_total = static_cast<uint64_t>(p.free + p.cached + p.held);
    g.plane_free = static_cast<uint64_t>(p.free);
    g.plane_cached = static_cast<uint64_t>(p.cached);
  }
  AutoTuneSettings s;
  s.max_num_seqs = cfg_.max_num_seqs;
  s.block_size = cfg_.block_size;
  s.max_prefill_seqs = engine_.max_prefill_seqs();
  const char *planes = std::getenv("TND_WINDOW_PLANES");
  s.planes_on = planes != nullptr && std::atoi(planes) > 0;
  if (const char *c = std::getenv("TND_V4_WINDOW_PLANES_CACHED"); c && c[0] != '\0') {
    s.cached_planes = std::atoll(c);
    s.pinned_cached_planes = true; // only an operator sets it; serve.py only reads it
  }
  // max_prefill_seqs is NOT marked pinned: serve.py exports TND_MAX_PREFILL_SEQS=16 itself for V4,
  // so the loop cannot tell that default from an operator's choice.
  //
  // Rule 4's two inputs, both exported by serve.py:_export_autotune_inputs
  // after graph warmup and before this server was built. max_num_seqs IS distinguishable here,
  // unlike max_prefill_seqs, because serve.py exports the pinned flag only when the operator
  // passed --max-num-seqs; when it derived the value itself it exports nothing.
  if (const char *b = std::getenv("TND_DECODE_GRAPH_MAX_BUCKET"); b && b[0] != '\0')
    s.captured_max = std::max(0, std::atoi(b));
  if (const char *p = std::getenv("TND_MAX_NUM_SEQS_PINNED"); p && std::atoi(p) > 0)
    s.pinned_max_num_seqs = true;
  const TickResult r = autotune_.tick(now_s, window_stats_.snapshot(), g, s);
  // Hand the lines to the logger thread. push() never blocks: a full ring drops the line.
  if (autotune_log_)
    for (const std::string &line : r.lines)
      autotune_log_->push(line);
  if (r.new_epoch)
    window_stats_.new_epoch();
}

void ServeLoop::note_prefill_time_model_() {
  // The engine lock is taken once per 64 observations, not per step.
  constexpr int64_t kCheckEvery = 64;
  constexpr int64_t kLogEvery = 4096;
  if (++prefill_time_obs_ % kCheckEvery != 0)
    return;
  const tnd::SchedulerCore::PrefillTimeStats s = engine_.prefill_time_stats();
  // Auto-config's derived target, once: the first check after a step ran
  // under it.
  if (s.auto_on && s.auto_steps > 0 && !prefill_itl_auto_logged_) {
    prefill_itl_auto_logged_ = true;
    std::fprintf(stderr,
                 TND_TAG_SERVE_PREFILL "[tnd] auto-config: prefill ITL target = %g x decode step (= %.1f "
                 "ms at %d rows) -- no operator target; the decode step is the "
                 "depth fit's a + c*D (a=%.2f c=%.4f), and k = 1 + 1/%g bounds a "
                 "cut prompt's extra prefill time at %g %% (UNMEASURED)\n",
                 s.auto_k, s.auto_target_ms, s.auto_rows, s.da, s.dc,
                 tnd::PrefillBudgetModel::kAutoItlTtftShare,
                 100.0 * tnd::PrefillBudgetModel::kAutoItlTtftShare);
  }
  const bool engaged_now = s.depth_ready && !prefill_time_engaged_logged_;
  if (!engaged_now && prefill_time_obs_ < prefill_time_log_at_)
    return;
  if (engaged_now)
    prefill_time_engaged_logged_ = true;
  prefill_time_log_at_ = prefill_time_obs_ + kLogEvery;
  // d is printed per 1,000 prompt rows per 1,000 tokens of context.
  char target[96];
  if (s.auto_on)
    std::snprintf(target, sizeof(target),
                  "auto %g x decode step (last %.1f ms at %d rows, %lld steps)",
                  s.auto_k, s.auto_target_ms, s.auto_rows,
                  static_cast<long long>(s.auto_steps));
  else
    std::snprintf(target, sizeof(target), "%g ms", s.target_ms);
  std::fprintf(stderr,
               TND_TAG_SERVE_PREFILL "[tnd] step-time model%s: depth fit %s (step_ms = a + b*rows + "
               "c*decode + d*rows*depth: a=%.2f b=%.5f c=%.4f d=%.4f/1k rows/1k "
               "depth), depth-free fit %s (a=%.2f b=%.5f c=%.4f); %lld samples, "
               "%lld with depth (needs %lld); target %s; capped steps %lld\n",
               engaged_now ? " ENGAGED" : "", s.depth_ready ? "in use" : "not ready",
               s.da, s.db, s.dc, s.dd * 1.0e6, s.ready ? "ready" : "not ready", s.a,
               s.b, s.c, static_cast<long long>(s.samples),
               static_cast<long long>(s.depth_samples),
               static_cast<long long>(tnd::PrefillBudgetModel::kMinDepthSamples),
               target, static_cast<long long>(s.capped_steps));
  std::fflush(stderr);
}

int64_t ServeLoop::host_seats_from_blocks(int64_t free_blocks, int64_t block_tokens,
                                          int64_t conversation_tokens) {
  const int64_t tokens =
      std::max<int64_t>(0, free_blocks) * std::max<int64_t>(1, block_tokens);
  return tokens / std::max<int64_t>(1, conversation_tokens);
}

void ServeLoop::publish_gauges() {
  const auto snapshot = engine_.metrics_snapshot();
  if (startup_sessions_ < 0) {
    // http_sessions_held's GPU-only startup prior uses the pool and the
    // per-sequence context cap, both expressed here in blocks.
    startup_sessions_ = std::max<int64_t>(
        1, static_cast<int64_t>(cfg_.num_blocks) / std::max(1, cfg_.max_blocks_per_seq));
  }
  const int64_t conversations = std::max<int64_t>(0, snapshot.kv_demand.conversations);
  const int64_t pool = std::max<int64_t>(0, snapshot.pool_tokens);
  const int64_t draft = std::max<int64_t>(0, snapshot.draft_reserve_estimate_tokens);
  const int64_t pool_after_draft = pool > draft ? pool - draft : 0;
  const int64_t mean = conversations > 0 ? snapshot.kv_demand.tokens / conversations : 0;
  const int64_t seats = conversations > 0
                            ? pool_after_draft / std::max<int64_t>(1, mean)
                            : startup_sessions_;
  // Host tier slots are KV blocks, not conversations (host_tier.h:94), so the
  // block count is published as blocks and only the converted count is a seat.
  const int64_t host_free_blocks =
      snapshot.host_tier_enabled
          ? std::max<int64_t>(0, static_cast<int64_t>(snapshot.host_num_slots) -
                                    snapshot.host_slots_used)
          : 0;
  const int64_t host_seats = host_seats_from_blocks(
      host_free_blocks, std::max<int64_t>(1, cfg_.block_size),
      conversations > 0 ? std::max<int64_t>(1, mean)
                        : std::max<int64_t>(1, static_cast<int64_t>(cfg_.max_blocks_per_seq) *
                                                  std::max<int64_t>(1, cfg_.block_size)));
  // num_waiting() forwards only the scheduler's count; admit_queue_ is an
  // additional backlog a customer calls "waiting", so the gauge sums both
  // rather than reusing that accessor.
  size_t queued = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    queued = admit_queue_.size();
  }
  const int64_t waiting = static_cast<int64_t>(snapshot.num_waiting) +
                          static_cast<int64_t>(snapshot.num_restoring) +
                          static_cast<int64_t>(queued);
  router_snapshot_.seats.store(seats, std::memory_order_relaxed);
  router_snapshot_.host_seats.store(host_seats, std::memory_order_relaxed);
  router_snapshot_.host_free_blocks.store(host_free_blocks, std::memory_order_relaxed);
  router_snapshot_.kv_free_blocks.store(snapshot.num_free_blocks, std::memory_order_relaxed);
  router_snapshot_.waiting.store(waiting, std::memory_order_relaxed);
  router_snapshot_.conversations.store(conversations, std::memory_order_relaxed);
  // Only the shared file is kept current per iteration: the sidecar can read it
  // at any moment. A private page's one reader is GET /metrics, which calls
  // live_gauges() itself, so the driver does nothing for it here. The router
  // snapshot above is written either way.
  if (metrics_ == nullptr || !metrics_->sidecar_reads())
    return;
  metrics_->publish_gauges(static_cast<uint64_t>(snapshot.num_running),
                           static_cast<uint64_t>(waiting),
                           static_cast<uint64_t>(snapshot.num_total_blocks),
                           static_cast<uint64_t>(snapshot.num_free_blocks));

  // Prefix-cache hit rate. Until now this existed in the C++ block manager and
  // was reachable only from the in-process Python API, so a tnd.serve
  // deployment could not answer "what is my cache-hit rate" at all — the one
  // number a prefix-heavy workload is actually tuned against.
  const auto pc = engine_.prefix_cache_stats();
  metrics_->publish_prefix_cache(pc.queries, pc.hits);
}

// The six gauge words, read from the engine now. Safe on any thread:
// admit_queue_ is read under mu_ (HTTP workers already take it in submit()), and
// each engine accessor takes the engine's own lock, as every engine entry point
// does. mu_ is released before the engine calls, so the two locks are never held
// together. The values are not one cut: a step can land between two reads.
LiveGauges ServeLoop::live_gauges() const {
  LiveGauges g;
  // num_waiting() forwards only the scheduler's count; admit_queue_ is an
  // additional backlog a customer calls "waiting", so the gauge sums both
  // rather than reusing that accessor.
  size_t queued = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    queued = admit_queue_.size();
  }
  g.waiting = static_cast<uint64_t>(engine_.num_waiting()) +
              static_cast<uint64_t>(engine_.num_restoring()) +
              static_cast<uint64_t>(queued);
  g.running = static_cast<uint64_t>(engine_.num_running());
  g.kv_total_blocks = static_cast<uint64_t>(engine_.num_total_blocks());
  g.kv_free_blocks = static_cast<uint64_t>(engine_.num_free_blocks());
  // Prefix-cache hit rate. Until now this existed in the C++ block manager and
  // was reachable only from the in-process Python API, so a tnd.serve
  // deployment could not answer "what is my cache-hit rate" at all — the one
  // number a prefix-heavy workload is actually tuned against.
  const auto pc = engine_.prefix_cache_stats();
  g.prefix_cache_queries = pc.queries;
  g.prefix_cache_hits = pc.hits;
  return g;
}

// Release every still-open request: abort it in the engine so KV blocks are
// freed, then call sink->on_finish so any HTTP content-provider thread parked
// in SseSink::next() / CollectingSink::wait_text() wakes, drains, and lets
// httplib finish the response. Without this, blocked SSE workers never return
// and the listen thread / process cannot tear down cleanly.
//
// Runs on the driver thread, at the end of driver_main(), because that is where
// every accepted request's terminal is owned. All three containers are drained:
// missing one means a request with no terminal and a parked HTTP worker.
void ServeLoop::abort_all_inflight() {
  // Drain anything still queued but never admitted: those sinks have HTTP
  // workers blocked on them too.
  std::queue<Pending> leftover;
  {
    std::lock_guard<std::mutex> lk(mu_);
    leftover.swap(admit_queue_);
    cancel_set_.clear();
  }
  while (!leftover.empty()) {
    finish_pending(leftover.front(), TerminalSlot::kFailedEngineUnavailable,
                   "cancelled");
    leftover.pop();
  }
  // Drain admitted/in-flight requests.
  for (auto &kv : states_) {
    const uint64_t rid = kv.first;
    engine_.abort_request(rid);
    finish_request(rid, kv.second, TerminalSlot::kFailedEngineUnavailable,
                   "cancelled");
  }
  states_.clear();
}

void ServeLoop::stop() {
  // Fully idempotent. stop() is reached up to three times on shutdown:
  //   1. the signal path  (python serve.py -> Server::stop() -> loop_->stop())
  //   2. ~Server()        (-> stop() -> loop_->stop())
  //   3. ~ServeLoop()     (-> stop())
  // call_once, not a bool or an atomic exchange: a losing caller must BLOCK
  // until the first stop has completed, so stop() returning always means
  // joined-and-drained. An early-returning second caller could otherwise let
  // ~Server() destroy members while the first drain is still running.
  std::call_once(stop_once_, [this] {
    // One line a log reader can count on, zero included: a run with no
    // such line predates the counter and says nothing about preemption.
    std::fprintf(stderr, "[TND_PREEMPTIONS] total=%llu\n",
                 static_cast<unsigned long long>(
                     preempted_total_.load(std::memory_order_relaxed)));
    // The window planes' account (BlockManager::WindowPlaneStats), so a run
    // shows whether planes, not blocks, cut its prefix hits: ends_taken > 0
    // means end or tail planes were taken while their blocks stayed cached.
    // planes_enabled(): the line reports the shared plane pool of either kind.
    if (engine_.planes_enabled()) {
      const auto p = engine_.window_plane_stats();
      std::fprintf(stderr,
                   "[TND_WINDOW_PLANES] planes=%d free=%d cached=%d held=%d cached_end=%d "
                   "evicted=%llu ends_taken=%llu tails_marked=%llu tail_per_request=%d "
                   "starved=%llu coverage_misses=%llu groups_retired=%llu\n",
                   p.free + p.cached + p.held, p.free, p.cached, p.held, p.cached_end,
                   static_cast<unsigned long long>(p.evicted),
                   static_cast<unsigned long long>(p.ends_taken),
                   static_cast<unsigned long long>(p.tails_marked),
                   engine_.plane_tail_blocks(),
                   static_cast<unsigned long long>(p.starved),
                   static_cast<unsigned long long>(p.coverage_misses),
                   static_cast<unsigned long long>(p.groups_retired));
    }
    // Acceptance closes first, and under mu_, so no request can be enqueued
    // after the driver has stopped draining.
    {
      std::lock_guard<std::mutex> lk(mu_);
      accepting_ = false;
    }
    running_.store(false, std::memory_order_release);
    cv_.notify_all();
    // driver_main() drains all three containers itself, on the driver thread,
    // before it returns; joining is all that is left to do here.
    if (driver_.joinable()) {
      driver_.join();
      // The coordinator (rank 0's acceptor thread) goes with the loop, not at
      // Python garbage collection: no peer can be left waiting on a
      // coordinator whose loop is gone. The driver was its only user.
      convoy_.reset();
    } else {
      // No driver thread ever ran — the synchronous test path, or a loop that
      // was never started. Nothing else will drain, and nothing can race, so
      // do it here to keep the "every accepted request is finished" guarantee.
      drain_cancellations();
      abort_all_inflight();
    }
    // The driver is gone: the watchdog writes a failure it reported last, then
    // its thread is joined.
    fault_watch_.reset();
    if (profiler().enabled) {
      profiler().print();
      print_detok_profile_on_stop();
    }
    if (stage_profiler().enabled)
      stage_profiler().print();
    ttft_profiler().print();
  });
}

bool ServeLoop::set_host_restore_fns(HostRestoreFns fns) {
  host_restore_ = std::move(fns);
  const bool on =
      host_restore_.valid() && host_restore_ahead_want_ && host_block_slots_ > 0;
  engine_.set_host_restore_ahead(on);
  if (on) {
    std::fprintf(stderr,
                 TND_TAG_SCHED_KV "[tnd] KV host tier restore-ahead ENABLED "
                 "(max_restoring_reqs=%d, max_restoring_blocks=%d)\n",
                 engine_.max_restoring_reqs(), engine_.max_restoring_blocks());
  }
  return on;
}

void ServeLoop::poll_completed_restores_() {
  if (!host_restore_.valid() || engine_.num_restoring_inflight() == 0)
    return;
  try {
    auto done = host_restore_.poll_completed();
    if (!done.empty())
      engine_.complete_restores(done);
  } catch (const std::exception &e) {
    fail_forward(e);
  }
}

void ServeLoop::dispatch_pending_restores_() {
  if (!host_restore_.valid() || !engine_.has_pending_restores())
    return;
  auto jobs = engine_.take_pending_restores();
  if (jobs.empty())
    return;
  try {
    host_restore_.enqueue(jobs);
  } catch (const std::exception &e) {
    fail_forward(e);
  }
}

void ServeLoop::release_callbacks() {
  // Drop the GIL-owning std::functions exactly once. The caller (Server, the
  // pybind owner) holds the GIL when invoking this, so the Python objects the
  // forward bridge captured (forward_cb py::object + the cached py::dict /
  // py::array views in its shared State) decref under the GIL. Resetting them
  // to empty here means ~ServeLoop later destroys already-empty std::functions
  // (no Python refcount work), so member teardown never touches the Python heap
  // without the GIL. The driver thread must be joined first (stop() ensures
  // it).
  if (callbacks_released_)
    return;
  callbacks_released_ = true;
  forward_ = nullptr;
  decode_ = nullptr;
  decode_keep_special_ = nullptr;
  decode_stream_factory_ = nullptr;
  host_restore_ = HostRestoreFns{};
}

int ServeLoop::num_running() const { return engine_.num_running(); }
int ServeLoop::num_waiting() const { return engine_.num_waiting(); }
int32_t ServeLoop::num_total_blocks() const {
  return engine_.num_total_blocks();
}
int32_t ServeLoop::num_free_blocks() const { return engine_.num_free_blocks(); }

} // namespace server
} // namespace tnd

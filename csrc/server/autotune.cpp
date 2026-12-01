#include "csrc/server/autotune.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace tnd {
namespace server {

AutoTuneMode parse_autotune_mode(const char *value, std::string *note) {
  if (value == nullptr || value[0] == '\0')
    return AutoTuneMode::kOff;
  if (!std::strcmp(value, "0") || !std::strcmp(value, "off"))
    return AutoTuneMode::kOff;
  if (!std::strcmp(value, "simulate"))
    return AutoTuneMode::kSimulate;
  if (!std::strcmp(value, "apply")) {
    if (note != nullptr)
      *note = "TND_AUTOTUNE=apply is not built yet (plan step 3); simulating instead";
    return AutoTuneMode::kApply;
  }
  if (note != nullptr)
    *note = std::string("TND_AUTOTUNE='") + value +
            "' is not one of off, simulate, apply; staying off";
  return AutoTuneMode::kOff;
}

std::string fmt_tokens(uint64_t n) {
  char b[32];
  if (n >= 1000000ull)
    std::snprintf(b, sizeof b, "%.1fM", static_cast<double>(n) / 1e6);
  else if (n >= 1000ull)
    std::snprintf(b, sizeof b, "%.0fk", static_cast<double>(n) / 1e3);
  else
    std::snprintf(b, sizeof b, "%llu", static_cast<unsigned long long>(n));
  return b;
}

namespace {

uint64_t sub(uint64_t a, uint64_t b) { return a >= b ? a - b : 0; }

// cur - prev for the cumulative fields. The epoch fields are taken from `cur` by the callers.
WindowSnapshot delta(const WindowSnapshot &cur, const WindowSnapshot &prev) {
  WindowSnapshot d;
  d.requests_ok = sub(cur.requests_ok, prev.requests_ok);
  d.requests_failed = sub(cur.requests_failed, prev.requests_failed);
  d.input_tokens = sub(cur.input_tokens, prev.input_tokens);
  d.cached_tokens = sub(cur.cached_tokens, prev.cached_tokens);
  d.output_tokens = sub(cur.output_tokens, prev.output_tokens);
  for (size_t i = 0; i < kCtxBins; ++i)
    d.ctx_bins[i] = sub(cur.ctx_bins[i], prev.ctx_bins[i]);
  return d;
}

void add_into(WindowSnapshot &sum, const WindowSnapshot &d) {
  sum.requests_ok += d.requests_ok;
  sum.requests_failed += d.requests_failed;
  sum.input_tokens += d.input_tokens;
  sum.cached_tokens += d.cached_tokens;
  sum.output_tokens += d.output_tokens;
  for (size_t i = 0; i < kCtxBins; ++i)
    sum.ctx_bins[i] += d.ctx_bins[i];
}

uint64_t ctx_total(const WindowSnapshot &s) {
  uint64_t t = 0;
  for (uint64_t b : s.ctx_bins)
    t += b;
  return t;
}

std::string fmt_ctx(const WindowSnapshot &d, double q) {
  if (ctx_total(d) == 0)
    return "n/a";
  const uint64_t u = ctx_quantile_upper(d, q);
  char b[32];
  if (u == 0)
    std::snprintf(b, sizeof b, ">%llu",
                  static_cast<unsigned long long>(ctx_bin_upper(kCtxFiniteBins - 1)));
  else
    std::snprintf(b, sizeof b, "<=%llu", static_cast<unsigned long long>(u));
  return b;
}

std::string fmt(const char *f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char *f, ...) {
  char b[640];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return b;
}

std::string summary(const char *label, uint64_t n_windows, double secs, const WindowSnapshot &d,
                    const WindowSnapshot &cur, const AutoTuneGauges &g) {
  const double minutes = secs / 60.0;
  const uint64_t tpm_tokens = d.input_tokens + d.output_tokens;
  const std::string tpm =
      minutes > 0 ? fmt_tokens(static_cast<uint64_t>(static_cast<double>(tpm_tokens) / minutes))
                  : std::string("n/a");
  const std::string hit =
      d.input_tokens > 0
          ? fmt("%.1f%%", 100.0 * static_cast<double>(d.cached_tokens) /
                              static_cast<double>(d.input_tokens))
          : std::string("n/a");
  const std::string kv =
      g.kv_total_blocks > 0
          ? fmt("%.0f%%", 100.0 * static_cast<double>(g.kv_free_blocks) /
                              static_cast<double>(g.kv_total_blocks))
          : std::string("n/a");
  // Beside `kv free` (the block pool): the window-plane pool, which fills on
  // its own (free = attached to no block; cached = the LRU new planes come from).
  const std::string planes =
      g.plane_total > 0
          ? fmt(", planes free %llu of %llu (%llu cached)",
                static_cast<unsigned long long>(g.plane_free),
                static_cast<unsigned long long>(g.plane_total),
                static_cast<unsigned long long>(g.plane_cached))
          : std::string();
  return fmt("auto-config: %s %llu (%.0f s): %llu req ok, %llu failed, in %s tok (cached %s, hit %s), "
             "out %s tok, ctx p50%s p99%s, sessions%s%llu (epoch, estimate), TPM %s, running %llu "
             "waiting %llu, kv free %s%s",
             label, static_cast<unsigned long long>(n_windows), secs,
             static_cast<unsigned long long>(d.requests_ok),
             static_cast<unsigned long long>(d.requests_failed), fmt_tokens(d.input_tokens).c_str(),
             fmt_tokens(d.cached_tokens).c_str(), hit.c_str(), fmt_tokens(d.output_tokens).c_str(),
             fmt_ctx(d, 0.50).c_str(), fmt_ctx(d, 0.99).c_str(), "~",
             static_cast<unsigned long long>(cur.distinct_first_blocks), tpm.c_str(),
             static_cast<unsigned long long>(g.running), static_cast<unsigned long long>(g.waiting),
             kv.c_str(), planes.c_str());
}

} // namespace

TickResult AutoTune::tick(double now_s, const WindowSnapshot &cur, const AutoTuneGauges &g,
                          const AutoTuneSettings &s) {
  TickResult out;
  if (cfg_.mode == AutoTuneMode::kOff)
    return out;
  if (!started_) {
    started_ = true;
    window_start_s_ = epoch_start_s_ = now_s;
    return out;
  }
  if (now_s - window_start_s_ < cfg_.window_s)
    return out;

  const double secs = now_s - window_start_s_;
  const WindowSnapshot d = delta(cur, prev_);
  ++window_no_;
  ++windows_in_epoch_;
  add_into(epoch_sum_, d);
  out.lines.push_back(summary("window", window_no_, secs, d, cur, g));

  const char *tag = cfg_.mode == AutoTuneMode::kApply
                        ? "NOT APPLIED: apply is not built (plan step 3)"
                        : "NOT APPLIED: mode=simulate";
  const uint64_t sessions = cur.distinct_first_blocks;

  if (cur.epoch_requests < kMinEpochRequests) {
    out.lines.push_back(fmt("auto-config: simulate: insufficient data (n=%llu requests in this epoch, "
                            "need %llu); no proposals",
                            static_cast<unsigned long long>(cur.epoch_requests),
                            static_cast<unsigned long long>(kMinEpochRequests)));
  } else {
    // Rule 4 (at start; Amendment D7). The row cap is auto-derived at boot as
    // pool_tokens / expected_seq_len, and expected_seq_len defaults to 1,225 -- a guess the
    // engine cannot do better at before traffic arrives. Against 190-200k-token coding sessions
    // that guess is 160x too small, so the cap lands in the thousands, is clipped to 1,024, and the
    // engine admits far more rows than the pool can feed. The engine OBSERVES the real length:
    // WindowStats bins every prompt. This rule reads that histogram and proposes the cap it implies.
    //
    // RUNS BEFORE RULE 1, because rule 1 derives its plane count from max_num_seqs: without this
    // order an operator reads two proposals that assume different values of the same setting.
    //
    // At start, not live: max_num_seqs sizes BlockManager, SchedulerCore and BatchAssembler at
    // construction and nothing resizes them afterwards, so the proposal applies at the next start.
    //
    // Reads the EPOCH histogram, not the window's: a proposal that costs a restart should rest on
    // the longer horizon, and one five-minute window can be unrepresentative.
    int cap_for_rule1 = s.max_num_seqs; // what rule 1 should assume the cap is
    {
      // p90, not p50: a cap sized at the median thrashes on the half of traffic that is longer.
      // The value is the UPPER bound of the bin holding p90, and bins double, so it is already
      // conservative -- at 195k it reads 262,144, about 1.34x. That is the safe direction.
      const uint64_t ctx_p90 = ctx_quantile_upper(epoch_sum_, 0.90);
      const uint64_t pool = g.kv_total_blocks * static_cast<uint64_t>(s.block_size > 0 ? s.block_size : 0);
      if (ctx_p90 > 0 && pool > 0 && s.max_num_seqs > 0) {
        // The ceiling `_resolve_max_num_seqs` already applies at boot: never above the largest
        // decode bucket that captured, nor above the CSR row limit. 0 = bucket unknown.
        const int ceiling = (s.captured_max > 0 && s.captured_max < kMaxSupportedRows)
                                ? s.captured_max
                                : kMaxSupportedRows;
        const uint64_t raw = pool / ctx_p90;
        const int proposed = static_cast<int>(std::max<uint64_t>(
            1, std::min<uint64_t>(raw, static_cast<uint64_t>(ceiling))));
        // A 25 % dead band. A cap that oscillates with traffic is worse than one wrong by a
        // constant, because every change costs a restart. Integer form of |p - c| > c / 4.
        const int diff = proposed > s.max_num_seqs ? proposed - s.max_num_seqs : s.max_num_seqs - proposed;
        if (4 * diff > s.max_num_seqs) {
          out.lines.push_back(fmt(
              "auto-config: simulate (at start): max_num_seqs %d -> %d because ctx p90<=%s of a KV pool "
              "of %s tokens feeds %llu rows%s (rule 4, D7; unvalidated)  [%s; applies at the next start]%s",
              s.max_num_seqs, proposed, fmt_tokens(ctx_p90).c_str(), fmt_tokens(pool).c_str(),
              static_cast<unsigned long long>(raw),
              raw > static_cast<uint64_t>(ceiling)
                  ? fmt(", capped at %d (%s)", ceiling,
                        s.captured_max > 0 && s.captured_max < kMaxSupportedRows
                            ? "largest captured decode bucket"
                            : "CSR row limit").c_str()
                  : "",
              tag, s.pinned_max_num_seqs ? "  [OPERATOR-PINNED: a real run would leave it]" : ""));
          // An operator's own value stays: rule 1 keeps reasoning from it.
          if (!s.pinned_max_num_seqs)
            cap_for_rule1 = proposed;
        }
      }
    }

    // Rule 1 (at start): idle conversations need one window plane each to keep their last window
    // for an exact prefix hit. TND_V4_WINDOW_PLANES_CACHED defaults to 2 x max_num_seqs -- the cap
    // rule 4 just proposed, when it proposed one, so the two lines agree.
    if (s.planes_on) {
      const uint64_t cached = s.cached_planes >= 0 ? static_cast<uint64_t>(s.cached_planes)
                                                   : 2ull * static_cast<uint64_t>(cap_for_rule1);
      if (sessions > cached)
        out.lines.push_back(fmt(
            "auto-config: simulate (at start): TND_V4_WINDOW_PLANES_CACHED %llu -> %llu because ~%llu "
            "sessions were seen this epoch, more than the %llu cached planes (rule v0, unvalidated)  "
            "[%s; applies at the next start]%s",
            static_cast<unsigned long long>(cached), static_cast<unsigned long long>(sessions),
            static_cast<unsigned long long>(sessions), static_cast<unsigned long long>(cached), tag,
            s.pinned_cached_planes ? "  [OPERATOR-PINNED: a real run would leave it]" : ""));
    }
    // Rule 2 (advice, no setting): the resident demand against the KV pool.
    const uint64_t ctx_p50 = ctx_quantile_upper(d, 0.50);
    if (sessions > 0 && ctx_p50 > 0 && g.kv_total_blocks > 0 && s.block_size > 0) {
      const uint64_t demand = sessions * ctx_p50;
      const uint64_t pool = g.kv_total_blocks * static_cast<uint64_t>(s.block_size);
      if (demand > pool)
        out.lines.push_back(fmt(
            "auto-config: simulate (advice, no setting): ~%llu sessions x ctx p50<=%llu = %s tokens "
            "(an upper bound) against a KV pool of %s tokens: prefix blocks are likely evicted between "
            "turns and the hit rate falls (rule v0, unvalidated)",
            static_cast<unsigned long long>(sessions), static_cast<unsigned long long>(ctx_p50),
            fmt_tokens(demand).c_str(), fmt_tokens(pool).c_str()));
    }
    // Rule 3 (live): with prompts waiting and the KV pool nearly full, admit fewer prompts at once.
    const double kv_free_pct = g.kv_total_blocks > 0 ? 100.0 * static_cast<double>(g.kv_free_blocks) /
                                                           static_cast<double>(g.kv_total_blocks)
                                                     : 100.0;
    if (s.max_prefill_seqs > 1 && g.waiting >= 1 && kv_free_pct < 10.0) {
      const int to = std::max(1, s.max_prefill_seqs * 3 / 4);
      if (to < s.max_prefill_seqs) {
        const uint64_t freed = static_cast<uint64_t>(s.max_prefill_seqs - to) * ctx_p50;
        out.lines.push_back(fmt(
            "auto-config: simulate: max_prefill_seqs %d -> %d because %llu prompts wait with %.0f%% of "
            "KV blocks free; predicted: at most %d prompts in flight instead of %d%s (rule v0, "
            "unvalidated)  [%s]%s",
            s.max_prefill_seqs, to, static_cast<unsigned long long>(g.waiting), kv_free_pct, to,
            s.max_prefill_seqs,
            ctx_p50 > 0 ? fmt(", up to %s fewer prompt tokens resident", fmt_tokens(freed).c_str()).c_str()
                        : "",
            tag, s.pinned_max_prefill_seqs ? "  [OPERATOR-PINNED: a real run would leave it]" : ""));
      }
    }
  }

  if (windows_in_epoch_ >= cfg_.epoch_windows) {
    out.lines.push_back(summary("window-epoch", static_cast<uint64_t>(windows_in_epoch_),
                                now_s - epoch_start_s_, epoch_sum_, cur, g));
    out.new_epoch = true;
    windows_in_epoch_ = 0;
    epoch_sum_ = WindowSnapshot{};
    epoch_start_s_ = now_s;
  }
  prev_ = cur;
  window_start_s_ = now_s;
  return out;
}

} // namespace server
} // namespace tnd

// Per-request token counters for the serve loop (step 1).
//
// The metrics page (engine_metrics_page.h, ABI v2) counts latencies, running/waiting rows, KV blocks
// and prefix hits. It has no tokens in or out, so a reader cannot compute TPM (cached input + fresh
// input + output tokens, per wall-clock minute) and cannot tell a 1k-token workload from a 200k-token
// one. This class holds exactly those counters.
//
// It is a separate object on purpose. The metrics page is a 1,024-byte ABI read by another repository,
// and its two spare words are already taken (v2). These counters are read in-process and over HTTP
// (`GET /tnd/window_stats`) first; a page v3 can mirror them later.
//
// NEVER BLOCKS THE WRITER. The writer is the ServeLoop driver thread, the thread that produces
// responses. It must not wait on a reader. So there is no mutex here: every counter is a relaxed
// atomic, the context-length histogram is an array of them, and the distinct-opening count is a
// HyperLogLog sketch of 1,024 one-byte atomic registers. record_success() is a handful of relaxed
// atomic operations plus one compare-exchange loop on a byte, and snapshot() only loads.
//
// A snapshot is not an atomic cut: it may include a request's input tokens and not yet its output
// tokens. Rates are computed from the difference of two snapshots minutes apart, so one request in
// flight does not matter. new_epoch() clears the sketch; a request recorded while it runs may fall
// on either side.
//
// What is counted: a request that finished successfully adds its prompt tokens, the prompt tokens
// the prefix cache served, and its generated tokens. Every other terminal (failed, cancelled, never
// admitted) adds one to `requests_failed` and no tokens.
#ifndef TND_SERVER_WINDOW_STATS_H
#define TND_SERVER_WINDOW_STATS_H

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tnd {
namespace server {

// Context-length histogram: bin i holds prompts of at most `kCtxBinBase << i` tokens
// (128, 256, ... 1,048,576). The last bin holds everything longer.
inline constexpr size_t kCtxFiniteBins = 14;
inline constexpr size_t kCtxBins = kCtxFiniteBins + 1;
inline constexpr uint64_t kCtxBinBase = 128;

// Upper bound, in tokens, of histogram bin `i`. The overflow bin reports 0 (unbounded).
uint64_t ctx_bin_upper(size_t i);

// FNV-1a over the first `min(n, kFirstBlockTokens)` prompt tokens. Two requests with the same
// opening share a key.
inline constexpr size_t kFirstBlockTokens = 128;
uint64_t first_block_key(const int32_t *tokens, size_t n);

// HyperLogLog with 2^10 registers: a fixed 1 KiB, standard error about 3.3%, no cap on the number of
// distinct keys, and exact enough below a few hundred (linear counting) for a session estimate.
inline constexpr unsigned kHllBits = 10;
inline constexpr size_t kHllRegisters = size_t{1} << kHllBits;

struct WindowSnapshot {
  // Cumulative since the process started. A reader takes two snapshots and subtracts.
  uint64_t requests_ok = 0;
  uint64_t requests_failed = 0;
  uint64_t input_tokens = 0;   // prompt tokens of successful requests
  uint64_t cached_tokens = 0;  // of those, the ones the prefix cache served
  uint64_t output_tokens = 0;  // generated tokens of successful requests
  std::array<uint64_t, kCtxBins> ctx_bins{};
  // Since the last new_epoch(). An ESTIMATE of live sessions: the HyperLogLog count of distinct
  // opening-block keys among successful requests. Sessions that share an opening (a long system
  // prompt) look like one, so it undercounts.
  uint64_t epoch_id = 0;
  uint64_t epoch_requests = 0;
  uint64_t distinct_first_blocks = 0;
};

// The context length at quantile `q` in (0, 1], as the upper bound of the bin that holds it.
// Returns 0 when the histogram is empty or the quantile falls in the overflow bin.
uint64_t ctx_quantile_upper(const WindowSnapshot &s, double q);

class WindowStats {
public:
  // `cached_tokens < 0` (the scheduler never placed the request) counts as 0; a value above
  // `input_tokens` is clamped to it. Wait-free for the caller apart from one byte compare-exchange.
  void record_success(uint64_t input_tokens, int64_t cached_tokens,
                      uint64_t output_tokens, uint64_t first_block_key);
  void record_failure();
  WindowSnapshot snapshot() const; // loads only; never blocks the writer
  // Start a new epoch: clears the distinct sketch and the epoch counters. The cumulative counters
  // and the histogram are untouched.
  void new_epoch();

private:
  std::atomic<uint64_t> requests_ok_{0}, requests_failed_{0};
  std::atomic<uint64_t> input_tokens_{0}, cached_tokens_{0}, output_tokens_{0};
  std::array<std::atomic<uint64_t>, kCtxBins> ctx_bins_{};
  std::atomic<uint64_t> epoch_id_{0}, epoch_requests_{0};
  std::array<std::atomic<uint8_t>, kHllRegisters> hll_{};
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_WINDOW_STATS_H

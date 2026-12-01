// Window summary and simulation log for the serve loop (step 2).
//
// Every `window_s` seconds the driver loop hands this class the step-1 counters (WindowStats), the
// engine's gauges and the current settings. It returns log lines: one summary of the window, and one
// line per rule that fired, saying which setting it WOULD change, to what, and why. It calls no setter
// and changes no setting. `TND_AUTOTUNE=apply` is accepted but not built (plan step 3): it simulates.
//
// The class is pure: no engine, no clock, no stderr. The caller passes the time and prints the lines,
// so a unit test can drive it with synthetic windows.
//
// The rules (v0) use only what exists today: the step-1 counters and the engine's running / waiting /
// KV gauges. TTFT is not read, because the metrics page offers no in-process reader for its histogram.
// Each rule is a heuristic that has not been validated against a benchmark; each line says so.
#ifndef TND_SERVER_AUTOTUNE_H
#define TND_SERVER_AUTOTUNE_H

#include <cstdint>
#include <string>
#include <vector>

#include "csrc/server/window_stats.h"

namespace tnd {
namespace server {

enum class AutoTuneMode { kOff, kSimulate, kApply };

// `value` is the TND_AUTOTUNE text. Null or empty = OFF: the feature is opt-in until a served A/B shows it
// leaves TTFT and ITL unchanged (plan §4a). "0" or "off" = off; "simulate" logs what it would change;
// "apply" is accepted but not built yet (plan step 3) and simulates. Anything else is off and sets
// `*note` to a one-line warning. kApply sets `*note` too.
AutoTuneMode parse_autotune_mode(const char *value, std::string *note);

struct AutoTuneConfig {
  AutoTuneMode mode = AutoTuneMode::kOff;
  double window_s = 300.0; // one summary per window
  int epoch_windows = 9;   // 9 x 300 s = 45 minutes: the long window and the session-estimate epoch
};

struct AutoTuneGauges {
  uint64_t running = 0, waiting = 0;
  uint64_t kv_total_blocks = 0, kv_free_blocks = 0;
  // Window planes (DeepSeek-V4; BlockManager::window_plane_stats): the pool,
  // the planes attached to no block, and the cached ones (held by no request,
  // the LRU a new block's plane is taken from when none is free). plane_total
  // 0 = planes off, and the window line prints no plane field.
  uint64_t plane_total = 0, plane_free = 0, plane_cached = 0;
};

struct AutoTuneSettings {
  int max_num_seqs = 0;
  int block_size = 0;
  int max_prefill_seqs = 0;       // 0 = the prefill-admission cap is off
  bool planes_on = false;         // V4 window planes are in use
  int64_t cached_planes = -1;     // TND_V4_WINDOW_PLANES_CACHED in effect; -1 = unknown
  bool pinned_max_prefill_seqs = false; // the operator set TND_MAX_PREFILL_SEQS or the flag
  bool pinned_cached_planes = false;    // the operator set TND_V4_WINDOW_PLANES_CACHED
  // Rule 4 ( D7). The largest CUDA-graph decode bucket that actually captured
  // exported by serve.py after warmup as TND_DECODE_GRAPH_MAX_BUCKET. 0 = unknown, and rule 4
  // then bounds by kMaxSupportedRows alone. A cap above this bucket decodes eagerly: on an
  // A100-40 on 2026-08-02, raising max_num_seqs 128 -> 256 collapsed graph-executed decode work
  // 12,283 ms -> 423 ms in a 30 s window (serve.py:_max_graph_bucket).
  int captured_max = 0;
  // The operator passed --max-num-seqs. Exported by serve.py as TND_MAX_NUM_SEQS_PINNED=1, and
  // ONLY then: serve.py derives max_num_seqs itself when the flag is absent, so this loop cannot
  // tell a derived value from an operator's choice without being told -- the same reason
  // max_prefill_seqs is never marked pinned.
  bool pinned_max_num_seqs = false;
};

// The CSR kernel's row limit, mirroring serve.py:_MAX_SUPPORTED_ROWS. A backstop, not a target.
inline constexpr int kMaxSupportedRows = 1024;

struct TickResult {
  std::vector<std::string> lines; // each already starts with "auto-config: "
  bool new_epoch = false;         // the caller should call WindowStats::new_epoch()
};

// A rule needs at least this many successful requests in the epoch before it proposes anything.
inline constexpr uint64_t kMinEpochRequests = 16;

class AutoTune {
public:
  explicit AutoTune(AutoTuneConfig cfg) : cfg_(cfg) {}
  AutoTuneMode mode() const { return cfg_.mode; }

  // Called often from the driver loop; cheap until a window closes. `now_s` is monotonic seconds.
  // The first call starts the clock and counts from process start (previous counters are zero).
  TickResult tick(double now_s, const WindowSnapshot &cur, const AutoTuneGauges &g,
                  const AutoTuneSettings &s);
  // True when tick() would do work: the clock has not started, or a window has closed. Lets the
  // caller skip building a snapshot on the many loop iterations in between.
  bool due(double now_s) const {
    return cfg_.mode != AutoTuneMode::kOff && (!started_ || now_s - window_start_s_ >= cfg_.window_s);
  }

private:
  AutoTuneConfig cfg_;
  bool started_ = false;
  double window_start_s_ = 0.0, epoch_start_s_ = 0.0;
  WindowSnapshot prev_{};
  uint64_t window_no_ = 0;
  int windows_in_epoch_ = 0;
  // Sums over the windows of the current epoch, for the long-window line.
  WindowSnapshot epoch_sum_{};
};

// "8.2M", "31k", "950". Exposed for tests.
std::string fmt_tokens(uint64_t n);

} // namespace server
} // namespace tnd

#endif // TND_SERVER_AUTOTUNE_H

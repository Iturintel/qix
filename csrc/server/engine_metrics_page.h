#ifndef TND_SERVER_ENGINE_METRICS_PAGE_H
#define TND_SERVER_ENGINE_METRICS_PAGE_H
// Binary layout of /run/tnd/engine-metrics.v1 — the shared mmap page the engine
// writes and the Go metrics sidecar maps read-only.
//
// This layout is a frozen cross-language ABI. Changing any bound, label value,
// field offset or field meaning requires bumping kEngineMetricsAbiVersion and
// regenerating the shared fixture and its digests. Offsets are asserted at
// compile time below, so a reordered field breaks the build rather than the
// sidecar.
//
// Only plain fixed-width integers live in the layout: no std::atomic object may
// appear in a struct Go also decodes. Concurrency is expressed through the
// __atomic_* helpers further down, which the sidecar mirrors with
// sync/atomic.LoadUint64 over the same aligned words.
#include <sys/types.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tnd {
namespace server {

// ---------------------------------------------------------------------------
// Whole-page constants (ABI §1.1)
// ---------------------------------------------------------------------------

inline constexpr char kEnginePagePath[] = "/run/tnd/engine-metrics.v1";
inline constexpr char kEngineMetricsGroup[] = "tnd-metrics";

// "TNDMETR\0" — 8 bytes including the terminating NUL, compared as bytes.
inline constexpr char kEngineMetricsMagic[8] = {'T', 'N', 'D', 'M',
                                                'E', 'T', 'R', '\0'};
// v2 (2026-09-01) adds prefix_cache_queries / prefix_cache_hits, consuming the
// two words v1 reserved. Every v1 field keeps its v1 offset and meaning, so a
// v2 page is byte-identical to a v1 page over [0, 1008) for the same inputs and
// a v1 reader stays correct on it — the only thing that changes for such a
// reader is the version word. The bump is required regardless: v1 documented
// those two words as "must stay zero", and they no longer are.
//
// CROSS-REPO: Orchestra's internal/engine/abi.go pins these digests verbatim and
// must be updated in lockstep, or its version check rejects the page.
inline constexpr uint32_t kEngineMetricsAbiVersion = 2;
inline constexpr uint32_t kEngineMetricsStructureSize = 1024;

// Model capacity includes the terminating NUL, so the longest name is 255 bytes.
inline constexpr size_t kModelNameCapacity = 256;
inline constexpr size_t kModelNameMaxLen = 255;

// feature_flags bits. Bits 2..31 are reserved and must be zero.
inline constexpr uint32_t kFeatureFlagRecordingEnabled = 1u << 0;
inline constexpr uint32_t kFeatureFlagModelNameTransformed = 1u << 1;
inline constexpr uint32_t kFeatureFlagsReservedMask = ~0x3u;

// Substituted for a model id that normalises to the empty string.
inline constexpr char kUnknownModelName[] = "unknown";

// ---------------------------------------------------------------------------
// Terminal counter slots (ABI §1.3)
//
// Four success slots then ten failure slots. Producers exist today (grep of
// csrc, 2026-11-25) for 0, 1, 3, 4, 6, 7, 9, 10, 11 and 12; the rest are
// pre-exposed at zero and no behaviour is added merely to make one nonzero.
// ---------------------------------------------------------------------------

enum class TerminalSlot : uint32_t {
  kSuccessStop = 0,              // success{finished_reason="stop"}
  kSuccessLength = 1,            // success{finished_reason="length"}
  kSuccessToolCalls = 2,         // success{finished_reason="tool_calls"}
  kSuccessUnknown = 3,           // success{finished_reason="unknown"}
  kFailed400 = 4,                // failed{error_code="400"}
  kFailed404 = 5,                // failed{error_code="404"}
  kFailedQueueFull = 6,          // failed{error_code="503"}: refused at
                                 // submit because the queue is full: the
                                 // waiting set is at ServeLoop::queue_cap, or
                                 // the predicted wait exceeds the request's
                                 // stated deadline. HTTP 503 with
                                 // Retry-After. Renamed from kFailed429 and
                                 // relabelled from "429" (D46 §3, 2026-11-25);
                                 // the position is unchanged.
  kFailed500 = 7,                // failed{error_code="500"}
  kFailed503 = 8,                // RETIRED (2026-11-25): never produced, and
                                 // never rendered, so error_code="503" names
                                 // slot 6 alone. The position stays, at zero.
  kFailedTimeout = 9,            // failed{error_code="timeout"}: a stated
                                 // deadline passed while the request waited
                                 // (ServeLoop::expire_deadlines; HTTP 503)
  kFailedCancelled = 10,         // failed{error_code="cancelled"}
  kFailedOom = 11,               // failed{error_code="oom"} — no producer
  kFailedEngineUnavailable = 12, // failed{error_code="engine_unavailable"}
  kFailedUnknown = 13,           // failed{error_code="unknown"}
};
inline constexpr size_t kNumTerminalSlots = 14;

// The label each slot is rendered under, in slot order: success{finished_reason}
// for 0-3, failed{error_code} for 4-13. nullptr = never rendered (slot 8,
// retired 2026-11-25), so no two rendered series share a label.
inline constexpr const char *kTerminalLabels[kNumTerminalSlots] = {
    "stop", "length", "tool_calls", "unknown",                 // success
    "400", "404", "503", "500", nullptr, "timeout", "cancelled", // failed
    "oom", "engine_unavailable", "unknown"};
inline constexpr const char *terminal_label(TerminalSlot s) {
  return kTerminalLabels[static_cast<size_t>(s)];
}

// ---------------------------------------------------------------------------
// Histogram bounds (ABI §1.4)
//
// Stored as integer nanoseconds so the producer never compares floating point.
// Each array holds the finite `le` bounds; the page stores one extra
// non-cumulative overflow bin per histogram, rendered as `+Inf`.
// ---------------------------------------------------------------------------

inline constexpr size_t kTtftFiniteBins = 22;
inline constexpr size_t kTtftBins = kTtftFiniteBins + 1; // 23
inline constexpr uint64_t kTtftBoundsNs[kTtftFiniteBins] = {
    1000000ull,      5000000ull,      10000000ull,    20000000ull,
    40000000ull,     60000000ull,     80000000ull,    100000000ull,
    250000000ull,    500000000ull,    750000000ull,   1000000000ull,
    2500000000ull,   5000000000ull,   7500000000ull,  10000000000ull,
    20000000000ull,  40000000000ull,  80000000000ull, 160000000000ull,
    640000000000ull, 2560000000000ull};

inline constexpr size_t kTpotFiniteBins = 19;
inline constexpr size_t kTpotBins = kTpotFiniteBins + 1; // 20
inline constexpr uint64_t kTpotBoundsNs[kTpotFiniteBins] = {
    10000000ull,    25000000ull,     50000000ull,    75000000ull,
    100000000ull,   150000000ull,    200000000ull,   300000000ull,
    400000000ull,   500000000ull,    750000000ull,   1000000000ull,
    2500000000ull,  5000000000ull,   7500000000ull,  10000000000ull,
    20000000000ull, 40000000000ull,  80000000000ull};

inline constexpr size_t kE2eFiniteBins = 21;
inline constexpr size_t kE2eBins = kE2eFiniteBins + 1; // 22
inline constexpr uint64_t kE2eBoundsNs[kE2eFiniteBins] = {
    300000000ull,     500000000ull,    800000000ull,     1000000000ull,
    1500000000ull,    2000000000ull,   2500000000ull,    5000000000ull,
    10000000000ull,   15000000000ull,  20000000000ull,   30000000000ull,
    40000000000ull,   50000000000ull,  60000000000ull,   120000000000ull,
    240000000000ull,  480000000000ull, 960000000000ull,  1920000000000ull,
    7680000000000ull};

// ---------------------------------------------------------------------------
// Layout (ABI §1.2)
//
// alignas(64) satisfies the "structure alignment >= 64 bytes" rule; 1024 is a
// multiple of 64 so no tail padding is introduced. Every shared uint64 is
// 8-byte aligned by construction, which the offsetof asserts below prove.
// ---------------------------------------------------------------------------

struct alignas(64) EngineMetricsPageLayout {
  char magic[8];                    //    0
  uint32_t abi_version;             //    8
  uint32_t structure_size;          //   12
  uint64_t init_generation_begin;   //   16  == engine_start_ticks
  uint64_t init_generation_end;     //   24  release-stored last
  uint64_t workload_ready;          //   32  0 or 1 only
  uint64_t engine_pid;              //   40
  uint64_t engine_start_ticks;      //   48  /proc/self/stat field 22
  uint32_t model_name_len;          //   56  1..255
  uint32_t feature_flags;           //   60
  char model_name[kModelNameCapacity];              //   64
  uint64_t terminal_counters[kNumTerminalSlots];    //  320
  uint64_t ttft_sum_ns;                             //  432
  uint64_t ttft_bins[kTtftBins];                    //  440
  uint64_t tpot_sum_ns;                             //  624
  uint64_t tpot_bins[kTpotBins];                    //  632
  uint64_t e2e_sum_ns;                              //  792
  uint64_t e2e_bins[kE2eBins];                      //  800
  uint64_t num_requests_running;                    //  976
  uint64_t num_requests_waiting;                    //  984
  uint64_t kv_total_blocks;                         //  992
  uint64_t kv_free_blocks;                          // 1000
  // v2. Monotonic counters over block-hash lookups at allocation time, so
  // hit-rate = hits/queries is the fraction of BLOCKS a request did not have to
  // prefill. Only real allocation lookups are counted — the LPM probe and the
  // fast-forward probe pass out_cached_ids == nullptr and are skipped, so the
  // same prefix is not counted once per step it stays resident.
  uint64_t prefix_cache_queries;                    // 1008 (was reserved_tail[0])
  uint64_t prefix_cache_hits;                       // 1016 (was reserved_tail[1])
};

static_assert(sizeof(EngineMetricsPageLayout) == 1024,
              "engine metrics page must be exactly 1024 bytes");
static_assert(alignof(EngineMetricsPageLayout) >= 64,
              "engine metrics page alignment must be at least 64 bytes");
static_assert(sizeof(EngineMetricsPageLayout) == kEngineMetricsStructureSize,
              "structure_size constant must match the real layout size");

static_assert(offsetof(EngineMetricsPageLayout, magic) == 0, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, abi_version) == 8, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, structure_size) == 12, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, init_generation_begin) == 16, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, init_generation_end) == 24, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, workload_ready) == 32, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, engine_pid) == 40, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, engine_start_ticks) == 48, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, model_name_len) == 56, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, feature_flags) == 60, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, model_name) == 64, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, terminal_counters) == 320, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, ttft_sum_ns) == 432, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, ttft_bins) == 440, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, tpot_sum_ns) == 624, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, tpot_bins) == 632, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, e2e_sum_ns) == 792, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, e2e_bins) == 800, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, num_requests_running) == 976, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, num_requests_waiting) == 984, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, kv_total_blocks) == 992, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, kv_free_blocks) == 1000, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, prefix_cache_queries) == 1008, "offset drift");
static_assert(offsetof(EngineMetricsPageLayout, prefix_cache_hits) == 1016, "offset drift");

static_assert(sizeof(EngineMetricsPageLayout::terminal_counters) == 112, "size drift");
static_assert(sizeof(EngineMetricsPageLayout::ttft_bins) == 184, "size drift");
static_assert(sizeof(EngineMetricsPageLayout::tpot_bins) == 160, "size drift");
static_assert(sizeof(EngineMetricsPageLayout::e2e_bins) == 176, "size drift");


// Every hot-path update must compile to a lock-free instruction, never a
// libatomic call that could take a lock on an engine thread.
static_assert(__atomic_always_lock_free(8, nullptr),
              "64-bit atomics must be lock-free on this target");

// ---------------------------------------------------------------------------
// Shared fixture digests (ABI §1.6)
//
// Authoritative SHA-256 literals for tests/fixtures/engine_metrics/, computed
// once from the canonical bytes. Orchestra declares the same two literals in
// internal/engine/abi.go, copied verbatim — never recomputed from a locally
// regenerated fixture. Each repository hashes only its own copy against them.
// ---------------------------------------------------------------------------

inline constexpr char TND_ENGINE_METRICS_V1_PAGE_SHA256[] =
    "4bf21ca346bf4f462f71ddf20fba017981359d67b4d09e5ec3bf147b9e091337";
inline constexpr char TND_ENGINE_METRICS_V1_EXPECTED_SHA256[] =
    "4859baf7725755fc268d0ff6b1af7c737c537dc19af09b20333a258d839d0d15";

// ---------------------------------------------------------------------------
// Recording primitives (ABI §1.9)
//
// Hot-path counters, bins, sums and gauges are relaxed; the init and readiness
// markers are release/acquire. Addition saturates at UINT64_MAX so nothing
// wraps and the sidecar's "counters never decrease" rule holds.
// ---------------------------------------------------------------------------

inline uint64_t load_relaxed(const uint64_t& w) {
  return __atomic_load_n(&w, __ATOMIC_RELAXED);
}

inline void store_relaxed(uint64_t& w, uint64_t v) {
  __atomic_store_n(&w, v, __ATOMIC_RELAXED);
}

inline uint64_t load_acquire(const uint64_t& w) {
  return __atomic_load_n(&w, __ATOMIC_ACQUIRE);
}

inline void store_release(uint64_t& w, uint64_t v) {
  __atomic_store_n(&w, v, __ATOMIC_RELEASE);
}

// Lock-free CAS loop that clamps at UINT64_MAX instead of wrapping.
inline void saturating_add_relaxed(uint64_t& w, uint64_t delta) {
  uint64_t cur = __atomic_load_n(&w, __ATOMIC_RELAXED);
  for (;;) {
    const uint64_t next =
        (cur > UINT64_MAX - delta) ? UINT64_MAX : (cur + delta);
    if (next == cur)
      return; // already saturated
    if (__atomic_compare_exchange_n(&w, &cur, next, /*weak=*/true,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      return;
  }
}

// First bound >= obs_ns, i.e. std::lower_bound semantics. Prometheus `le` is
// inclusive, so an observation exactly on a boundary belongs to that bucket;
// upper_bound would push it one bucket too far. No match => the overflow bin.
inline size_t bin_index(const uint64_t* bounds, size_t n_finite,
                        uint64_t obs_ns) {
  size_t lo = 0, hi = n_finite;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (bounds[mid] < obs_ns)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo; // == n_finite means overflow
}

inline void record_terminal(EngineMetricsPageLayout& page, TerminalSlot slot) {
  saturating_add_relaxed(page.terminal_counters[static_cast<uint32_t>(slot)], 1);
}

// Histogram writes precede the success counter write, so a reader that sees the
// counter has already seen the latency.
inline void observe_ttft_ns(EngineMetricsPageLayout& page, uint64_t obs_ns) {
  saturating_add_relaxed(page.ttft_bins[bin_index(kTtftBoundsNs, kTtftFiniteBins, obs_ns)], 1);
  saturating_add_relaxed(page.ttft_sum_ns, obs_ns);
}

inline void observe_tpot_ns(EngineMetricsPageLayout& page, uint64_t obs_ns) {
  saturating_add_relaxed(page.tpot_bins[bin_index(kTpotBoundsNs, kTpotFiniteBins, obs_ns)], 1);
  saturating_add_relaxed(page.tpot_sum_ns, obs_ns);
}

inline void observe_e2e_ns(EngineMetricsPageLayout& page, uint64_t obs_ns) {
  saturating_add_relaxed(page.e2e_bins[bin_index(kE2eBoundsNs, kE2eFiniteBins, obs_ns)], 1);
  saturating_add_relaxed(page.e2e_sum_ns, obs_ns);
}

// ---------------------------------------------------------------------------
// The one clock (§2.3)
//
// steady_clock is CLOCK_MONOTONIC on every platform TND ships to, and it is the
// only source for handler-entry, fan-out and terminal stamps. A wall clock would
// let an NTP step corrupt an in-flight TTFT/TPOT/E2E observation. All three
// histograms are differences of stamps from this clock, so no epoch is needed;
// engine_start_ticks is unrelated boot-relative identity, never an arithmetic
// input. Same definition as serve_loop.cpp's file-local copy, so the two agree.
// ---------------------------------------------------------------------------

inline uint64_t now_ns() {
  static_assert(std::chrono::steady_clock::is_steady,
                "the metrics clock must be monotonic, never a wall clock");
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// ---------------------------------------------------------------------------
// Startup helpers, exposed so their rejection cases are unit-testable
// ---------------------------------------------------------------------------

// getgrnam("tnd-metrics"); (gid_t)-1 when the group does not exist.
gid_t gid_of_tnd_metrics();

// /proc/self/stat field 22. Returns 0 on any failure, which fails page creation.
unsigned long long start_ticks_from_proc_self_stat();

// Field 22 out of one /proc/<pid>/stat body. Split out from the file read so the
// parse rules are testable on a host without /proc. Field 2 (comm) is a
// parenthesised basename that may itself contain spaces and parentheses, so the
// body must never be split on whitespace from the left: take rfind(')') and
// index the remainder, where index 19 is starttime. Returns false on an absent
// ')', fewer than 20 remaining tokens, a non-numeric token, or a zero value.
bool parse_start_ticks(const std::string& stat_body, unsigned long long* out);

// Normalise a model id for the page, in this exact order (§1.5 step 2):
//   (a) truncate at the first NUL
//   (b) UTF-8 sanitise by maximal subparts, one U+FFFD per ill-formed subpart
//   (c) substitute the literal "unknown" if the result is empty
//   (d) truncate to <= 255 bytes at a code-point boundary
// Order matters: (b) can *grow* the string, one invalid byte becoming a 3-byte
// U+FFFD, so the length cap has to come last. *transformed is set when any step
// changed the input; transformation is always preferred to failing page creation.
std::string sanitize_model_name(const std::string& raw, bool* transformed);

// Which page this process creates, decided once in the ctor. Pure over its
// arguments so a unit test covers every env combination without mutating the
// process environment. The launcher (serve_auto/launch.cpp rank_commands)
// injects TND_SERVE_SLOT, the process's index among the rank processes the
// node launches: slot absent, "0" or malformed keeps the canonical path (the
// Orchestra sidecar finds the page there), and a decimal N > 0 gets its own
// "<base>.rN" page so no two rank processes race one O_EXCL create. The
// TND_TP_RANK guard is unchanged and still wins: a tensor-parallel group is
// one serving instance behind rank 0's port, so a TP follower never owns a
// page whatever its slot. base_path exists for the PageInit seam; production
// callers omit it and get kEnginePagePath.
struct PageTarget {
  bool owns_page;
  std::string path;
};

PageTarget resolve_page_target(const char* slot_env, const char* tp_rank_env,
                               const std::string& base_path = kEnginePagePath);

// ---------------------------------------------------------------------------
// Producer (§1.5)
//
// One instance per serving process, owned by Server and outliving both ServeLoop
// and HttpServer. A process that cannot own the shared file (another copy
// created it, or the host has no tnd-metrics group or no /run/tnd) records into
// a page in its own memory (process_private()). Every method is a no-op when the
// process has no page at all (a tensor-parallel rank above 0, or
// TND_ENGINE_METRICS_ENABLED=0 without the shared file), so nothing on a request
// path checks for an error.
// ---------------------------------------------------------------------------

// Internal seam for steps 1-8, which are otherwise unreachable in a unit test:
// /run/tnd does not exist on a dev or CI host, getgrnam("tnd-metrics") returns
// null before the package is installed, and /proc/self/stat does not exist on
// macOS. Production defaults are the real constants; this is deliberately not
// settable from configuration, environment or Python. The real ownership, gid and
// /proc parse are proven against the installed package at V12 — the seam narrows
// what unit tests reach, it does not replace that gate.
struct PageInit {
  const char* path = kEnginePagePath;
  gid_t (*resolve_gid)() = &gid_of_tnd_metrics;
  unsigned long long (*read_start_ticks)() = &start_ticks_from_proc_self_stat;
};

// A plain copy of what the page records, for a reader inside this process (GET /metrics on the
// server's own port, prom_render.h). The sidecar reads the mapped file instead. `recording` is false,
// and every number is 0, when this process does not record: it is a tensor-parallel rank above 0, or
// TND_ENGINE_METRICS_ENABLED is 0.
struct EngineMetricsSnapshot {
  bool recording = false;
  uint64_t terminal_counters[kNumTerminalSlots] = {};
  uint64_t ttft_sum_ns = 0;
  uint64_t ttft_bins[kTtftBins] = {};
  uint64_t tpot_sum_ns = 0;
  uint64_t tpot_bins[kTpotBins] = {};
  uint64_t e2e_sum_ns = 0;
  uint64_t e2e_bins[kE2eBins] = {};
  uint64_t num_requests_running = 0;
  uint64_t num_requests_waiting = 0;
  uint64_t kv_total_blocks = 0;
  uint64_t kv_free_blocks = 0;
  uint64_t prefix_cache_queries = 0; // block-hash lookups, not tokens
  uint64_t prefix_cache_hits = 0;    // block-hash lookups that hit
};

// The six gauge values, read from the engine at one moment. The driver writes
// them into the shared file every iteration (ServeLoop::publish_gauges). For a
// private page GET /metrics reads them when a scrape asks
// (ServeLoop::live_gauges) and lays them over the snapshot.
struct LiveGauges {
  uint64_t running = 0;
  uint64_t waiting = 0; // scheduler queue plus the admit queue
  uint64_t kv_total_blocks = 0;
  uint64_t kv_free_blocks = 0;
  uint64_t prefix_cache_queries = 0;
  uint64_t prefix_cache_hits = 0;

  void overlay(EngineMetricsSnapshot &s) const {
    s.num_requests_running = running;
    s.num_requests_waiting = waiting;
    s.kv_total_blocks = kv_total_blocks;
    s.kv_free_blocks = kv_free_blocks;
    s.prefix_cache_queries = prefix_cache_queries;
    s.prefix_cache_hits = prefix_cache_hits;
  }
};

// EngineMetricsPage::why_private() values.
inline constexpr char kWhyPrivateSharedFileExists[] = "shared_file_exists";
inline constexpr char kWhyPrivateNoSharedFile[] = "no_shared_file";

class EngineMetricsPage {
public:
  // model_id is the process's serving model (py_module's reported_id). A request
  // body can never reach this, so no request can create a label value.
  explicit EngineMetricsPage(const std::string& model_id,
                             const PageInit& init = PageInit{});
  ~EngineMetricsPage();

  EngineMetricsPage(const EngineMetricsPage&) = delete;
  EngineMetricsPage& operator=(const EngineMetricsPage&) = delete;

  // True when this process owns the shared file and has it mapped: the page the
  // sidecar reads. False after any failure to create it.
  bool active() const { return fd_ >= 0; }
  // True when this process records into a page in its own memory because it
  // cannot own the shared file: the file is already there (a second
  // data-parallel or expert-parallel copy), or the host has no tnd-metrics
  // group, no readable start ticks or no /run/tnd (why_private() says which).
  // The layout and every write are the same as for the shared file; only
  // GET /metrics on this process's own port reads it.
  bool process_private() const { return private_page_ != nullptr; }
  // Why the page is private: kWhyPrivateSharedFileExists or
  // kWhyPrivateNoSharedFile; nullptr when the page is not private.
  const char* why_private() const { return why_private_; }
  // True when hot-path recording is on: a page exists (shared or private) and
  // TND_ENGINE_METRICS_ENABLED is not 0. Callers use this to skip taking a
  // timestamp at all. False on a tensor-parallel rank above 0, which serves no
  // request.
  bool recording() const { return recording_; }
  // True when this process records into the shared file, which the sidecar can
  // read at any moment. The driver then keeps the gauge words current every
  // iteration and reads the clock once per output row, as it always has. False
  // for a private page: its one reader is this process's GET /metrics, which
  // reads the gauges from the engine when a scrape asks
  // (ServeLoop::live_gauges), and its token stamp is the step's own clock read
  // (_server, section 8.8).
  bool sidecar_reads() const { return sidecar_reads_; }

  // §1.5 step 13a. Runs once before readiness, and runs even when recording is
  // disabled: without the capacity pair the reader would reject the page for
  // total_blocks == 0 and drop the GPU families with it.
  void publish_capacity(uint64_t total_blocks, uint64_t free_blocks);
  // §1.5 steps 13b and 14. Release-store, so a reader that sees ready=1 also
  // sees the capacity pair.
  void set_workload_ready(bool ready);

  // Hot path. All no-ops unless recording().
  void record_terminal(TerminalSlot slot);
  void observe_ttft(uint64_t obs_ns);
  void observe_tpot(uint64_t obs_ns);
  void observe_e2e(uint64_t obs_ns);
  // Prefix-cache counters. Monotonic, published beside the gauges because they
  // are read from the same engine snapshot.
  void publish_prefix_cache(uint64_t queries, uint64_t hits);

  void publish_gauges(uint64_t running, uint64_t waiting, uint64_t total_blocks,
                      uint64_t free_blocks);
  // Shutdown: zero only running and waiting. Zeroing the capacity pair would
  // fail §1.7 rule 7 during the shutdown window and turn a clean stop into an
  // error state.
  void zero_request_gauges();

  // Copy the recorded values out of the page. Relaxed loads only: no lock, no write, never called
  // from the driver. It is for the scrape thread. Not an atomic cut: the terminal counters are loaded
  // before the histograms, and the writer adds a latency before its counter, so a reader never sees a
  // finished request whose latency is missing.
  EngineMetricsSnapshot snapshot() const;

  // Post-normalisation label value, for logging and tests.
  const std::string& model_name() const { return model_name_; }

private:
  // Steps 3-12, on the slot-resolved path_. Returns false with nothing mapped
  // and any partial file removed. *page_exists is set true only when the
  // O_EXCL create failed with EEXIST.
  bool create_and_map(unsigned long long start_ticks, gid_t gid,
                      uint32_t feature_flags, bool* page_exists);

  // The page every write lands in: the shared mapping, or private_page_.get().
  EngineMetricsPageLayout* page_ = nullptr;
  // Set when this process cannot own the shared file (see process_private()).
  std::unique_ptr<EngineMetricsPageLayout> private_page_;
  const char* why_private_ = nullptr;
  int fd_ = -1;
  std::string path_;
  std::string model_name_;
  bool recording_ = false;
  // recording_ and the page is the shared file. One byte, so the driver's
  // per-iteration test is one load.
  bool sidecar_reads_ = false;
};

} // namespace server
} // namespace tnd

#endif // TND_SERVER_ENGINE_METRICS_PAGE_H

// Prometheus text exposition (format 0.0.4) of the WindowStats counters.
//
// The metrics sidecar reads a 1,024-byte page that has no token fields, so it cannot export TPM. The
// server already keeps the token counters (window_stats.h); this renders them as Prometheus metrics for
// `GET /metrics` on the server's own port. It is a pure function of a WindowSnapshot: no I/O, no lock,
// nothing that can make the ServeLoop driver thread wait. The HTTP worker that serves a scrape calls
// WindowStats::snapshot(), which only loads atomics.
//
// Names are chosen not to collide with the sidecar's families. The sidecar already exports
// tnd_requests_success_total and tnd_requests_failed_total; reusing those names here would make a
// dashboard that sums them over both scrape targets count every request twice.
//
// A snapshot is not an atomic cut. The histogram's +Inf bucket and `_count` are both the sum of the
// bins, so they always agree; `_sum` is input_tokens and may run ahead of the bins by one request in
// flight.
#ifndef TND_SERVER_PROM_RENDER_H
#define TND_SERVER_PROM_RENDER_H

#include <string>
#include <vector>

#include "csrc/server/engine_metrics_page.h"
#include "csrc/server/window_stats.h"

namespace tnd {
namespace server {

inline constexpr char kPromContentType[] = "text/plain; version=0.0.4; charset=utf-8";

// Escape a label value per the exposition format: backslash, double quote and newline.
std::string prom_escape_label(const std::string &v);

// The full body for one scrape. `model_name` becomes the model_name label of every series.
std::string render_window_prometheus(const WindowSnapshot &s, const std::string &model_name);

// The request metrics of one EngineMetricsSnapshot, under vLLM's names so a Prometheus that scrapes
// vLLM reads TND with the same queries.
// Pure: no I/O, no lock. Names, label names, bucket bounds and HELP text were read from vLLM main on
// 2026-11-25 (vllm/v1/metrics/loggers.py, buckets.py).
//
//   vllm:time_to_first_token_seconds            histogram  handler entry to first token
//   vllm:request_time_per_output_token_seconds  histogram  per request: (last - first) / (tokens - 1)
//   vllm:e2e_request_latency_seconds            histogram  handler entry to last token
//   vllm:num_requests_running, vllm:num_requests_waiting   gauges
//   vllm:kv_cache_usage_perc                    gauge      1 - free / total, 0 with no blocks
//   vllm:request_success_total{finished_reason} counter    "stop" and "length" only
//   tnd_kv_blocks_total, tnd_kv_blocks_free     gauges     raw blocks: a node sums these, not the percentage
//   tnd_prefix_cache_block_queries_total, tnd_prefix_cache_block_hits_total  counters, in BLOCKS
//
// vLLM families carry engine="0" and model_name (vLLM's label names); tnd_ families carry model_name.
// The prefix-cache counters keep a tnd_ name because vLLM's count tokens and the page counts block
// lookups. vllm:inter_token_latency_seconds is not rendered: the page holds one mean per request, not
// every gap between tokens. The histograms hold successful requests only.
//
// When `s.recording` is false the result is one comment line and no family: a zero gauge from a
// process that serves requests would be a false reading.
std::string render_request_prometheus(const EngineMetricsSnapshot &s, const std::string &model_name);

// The page's failure slots as tnd_request_failures_total{error_code,model_name}, one series per
// labelled failure slot (kTerminalLabels after the four success slots: 400, 404, 503, 500, timeout,
// cancelled, oom, engine_unavailable, unknown; the retired slot 8 is skipped). A tnd_ name because
// vLLM's finished_reason values do not carry these meanings (plan decisions 4 and 28). Not the
// sidecar's tnd_requests_failed_total, which renders the shared file on its own port: a distinct
// name, so a dashboard that sums both scrape targets never counts the owner copy twice. Empty when
// `s.recording` is false.
std::string render_failure_prometheus(const EngineMetricsSnapshot &s, const std::string &model_name);

// Nanoseconds as an exact decimal number of seconds with at least one fraction digit: 1000000 ->
// "0.001", 1000000000 -> "1.0", 2560000000000 -> "2560.0". No floating point, so the `le` strings equal
// the ones prometheus_client writes for vLLM's bucket bounds. Exposed for the test.
std::string prom_seconds_from_ns(uint64_t ns);
// The KV-tier, admission and preemption counters of one engine observation.
// ServeLoop::engine_prom_snapshot()
// fills it from one EngineCore lock acquisition plus the loop's own atomics, so a
// scrape never waits once per counter.
struct EnginePromSnapshot {
  uint64_t kv_host_spilled = 0;     // block copies GPU -> host listed
  uint64_t kv_host_restored = 0;    // block copies host -> GPU listed
  uint64_t kv_host_hits = 0;        // prefix hits the host tier held (restored + refused)
  uint64_t kv_host_evictions = 0;   // host slots taken from an older content (LRU)
  uint64_t kv_host_dropped = 0;     // evicted blocks lost: every host slot was pinned
  // Window planes (DeepSeek-V4) on the host tier: tnd::HostTierStats' plane counters.
  uint64_t kv_host_plane_spilled = 0;           // plane copies GPU -> host listed
  uint64_t kv_host_plane_spill_present = 0;     // left their block, content already on the host
  uint64_t kv_host_plane_dropped_gate = 0;      // not copied: the spill gate was closed
  uint64_t kv_host_plane_dropped_bound = 0;     // not copied: past the per-step plane bound
  uint64_t kv_host_plane_dropped_no_slot = 0;   // not copied: every host plane slot was pinned
  uint64_t kv_host_plane_live_kept = 0;         // taken from a running reply: not copied
  uint64_t kv_host_plane_interior_copied = 0;   // interior planes copied to a reuse-first slot
  uint64_t kv_host_plane_interior_skipped = 0;  // interior planes not copied: only live slots left
  uint64_t kv_host_plane_slots_retired = 0;     // host plane slots moved to the reuse-first list
  uint64_t kv_host_plane_evictions = 0;         // host plane slots overwritten
  uint64_t kv_host_plane_evictions_reuse_first = 0;  // of those, slots of the reuse-first list
  uint64_t kv_host_plane_restored = 0;          // plane copies host -> GPU listed
  uint64_t kv_host_plane_restore_failed = 0;    // a hit's end block got no GPU plane
  uint64_t kv_host_plane_unsaved_skipped = 0;   // a state checkpoint taken before its save ran: not copied
  uint64_t preemptions = 0;
  uint64_t kv_fit_cap_refusals = 0;
  uint64_t kv_stay_drops = 0;
  uint64_t lpm_reorders = 0;
  int64_t kv_seats = 0;             // built: never negative
  uint64_t kv_evictions = 0;        // cached hashes dropped so their block could be reused
};

// The serve loop's own counters for the vLLM families that have no word in the page
// (ServeLoop::loop_counters). Plain values, read with relaxed loads on the scrape thread.
struct LoopCounters {
  // vllm:prompt_tokens_total and vllm:generation_tokens_total: counted per step by the serve loop,
  // every request included, unlike tnd_input_tokens_total and tnd_output_tokens_total, which count
  // successful requests at their end (plan decision 26).
  uint64_t prompt_tokens = 0;     // each request's whole prompt once, prefix-cache hits included
  uint64_t generation_tokens = 0; // tokens streamed to requests
  uint64_t preemptions = 0;       // the counter tnd_preemptions_total reads (decision 27)
  // Speculative decoding (vllm/v1/spec_decode/metrics.py, SpecDecodingStats). 0 = the server does
  // not speculate, and no spec family is rendered.
  int32_t num_spec_tokens = 0;
  uint64_t spec_drafts = 0;          // verify rows: one per drafting step of one request
  uint64_t spec_draft_tokens = 0;    // draft tokens those rows proposed
  uint64_t spec_accepted_tokens = 0; // drafts accepted; the bonus token excluded
  std::vector<uint64_t> spec_accepted_per_pos; // [num_spec_tokens]: rows that accepted pos p
};

// vllm:spec_decode_num_drafts_total, _num_draft_tokens_total, _num_accepted_tokens_total and
// _num_accepted_tokens_per_pos_total{position}, labels engine="0" and model_name, with vLLM's HELP
// text. Empty when c.num_spec_tokens is 0.
std::string render_spec_decode_prometheus(const LoopCounters &c, const std::string &model_name);

// vllm:prompt_tokens_total, vllm:generation_tokens_total and vllm:num_preemptions_total, labels
// engine="0" and model_name, with vLLM's HELP text. Always rendered.
std::string render_vllm_tokens_prometheus(const LoopCounters &c, const std::string &model_name);

// The engine counters as Prometheus text, appended after render_window_prometheus().
std::string render_engine_prometheus(const EnginePromSnapshot &e, const std::string &model_name);

} // namespace server
} // namespace tnd

#endif // TND_SERVER_PROM_RENDER_H

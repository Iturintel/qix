#include "csrc/server/prom_render.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace tnd {
namespace server {

std::string prom_escape_label(const std::string &v) {
  std::string out;
  out.reserve(v.size());
  for (char c : v) {
    if (c == '\\')
      out += "\\\\";
    else if (c == '"')
      out += "\\\"";
    else if (c == '\n')
      out += "\\n";
    else
      out += c;
  }
  return out;
}

namespace {

std::string u64(uint64_t v) {
  char b[32];
  std::snprintf(b, sizeof b, "%llu", static_cast<unsigned long long>(v));
  return b;
}

void family(std::string &o, const char *name, const char *type, const char *help) {
  o += "# HELP ";
  o += name;
  o += ' ';
  o += help;
  o += "\n# TYPE ";
  o += name;
  o += ' ';
  o += type;
  o += '\n';
}

void sample(std::string &o, const char *name, const std::string &labels, uint64_t v) {
  o += name;
  o += '{';
  o += labels;
  o += "} ";
  o += u64(v);
  o += '\n';
}

} // namespace

std::string render_window_prometheus(const WindowSnapshot &s, const std::string &model_name) {
  const std::string m = "model_name=\"" + prom_escape_label(model_name) + "\"";
  std::string o;
  o.reserve(2048);

  family(o, "tnd_input_tokens_total", "counter",
         "Prompt tokens of successful requests, prefix-cache-served tokens included. Since process start.");
  sample(o, "tnd_input_tokens_total", m, s.input_tokens);

  family(o, "tnd_cached_input_tokens_total", "counter",
         "Prompt tokens of successful requests that the prefix cache served. Since process start.");
  sample(o, "tnd_cached_input_tokens_total", m, s.cached_tokens);

  family(o, "tnd_output_tokens_total", "counter",
         "Tokens generated for successful requests. Since process start.");
  sample(o, "tnd_output_tokens_total", m, s.output_tokens);

  family(o, "tnd_stats_requests_total", "counter",
         "Finished requests counted by the token counters, by outcome. Not the sidecar's "
         "tnd_requests_success_total, which carries finished_reason.");
  sample(o, "tnd_stats_requests_total", m + ",outcome=\"ok\"", s.requests_ok);
  sample(o, "tnd_stats_requests_total", m + ",outcome=\"failed\"", s.requests_failed);

  // Prompt-length histogram: the bins are stored non-cumulative; the exposition is cumulative.
  family(o, "tnd_prompt_length_tokens", "histogram",
         "Prompt length in tokens of successful requests.");
  uint64_t cum = 0;
  for (size_t i = 0; i < kCtxFiniteBins; ++i) {
    cum += s.ctx_bins[i];
    sample(o, "tnd_prompt_length_tokens_bucket", m + ",le=\"" + u64(ctx_bin_upper(i)) + "\"", cum);
  }
  cum += s.ctx_bins[kCtxBins - 1]; // the overflow bin
  sample(o, "tnd_prompt_length_tokens_bucket", m + ",le=\"+Inf\"", cum);
  sample(o, "tnd_prompt_length_tokens_sum", m, s.input_tokens);
  sample(o, "tnd_prompt_length_tokens_count", m, cum);

  family(o, "tnd_distinct_prompt_openings", "gauge",
         "HyperLogLog estimate (about 3.3% error) of distinct hashes of each prompt's first 128 tokens "
         "since the last epoch reset. The epoch resets every 45 minutes only when TND_AUTOTUNE is on; "
         "otherwise this counts since process start. Sessions that share a long opening count once.");
  sample(o, "tnd_distinct_prompt_openings", m, s.distinct_first_blocks);
  return o;
}

std::string prom_seconds_from_ns(uint64_t ns) {
  char b[48];
  std::snprintf(b, sizeof b, "%llu.%09llu", static_cast<unsigned long long>(ns / 1000000000ull),
                static_cast<unsigned long long>(ns % 1000000000ull));
  std::string out(b);
  while (out.back() == '0' && out[out.size() - 2] != '.') // keep one fraction digit
    out.pop_back();
  return out;
}

namespace {

// One histogram family. `bins` holds n_finite non-cumulative bins and then the overflow bin; the
// exposition is cumulative. +Inf and _count are both the bin sum, so they always agree.
void seconds_histogram(std::string &o, const char *name, const char *help, const std::string &engine,
                       const std::string &model, const uint64_t *bounds_ns, size_t n_finite,
                       const uint64_t *bins, uint64_t sum_ns) {
  family(o, name, "histogram", help);
  const std::string bucket = std::string(name) + "_bucket";
  uint64_t cum = 0;
  for (size_t i = 0; i < n_finite; ++i) {
    cum += bins[i];
    sample(o, bucket.c_str(), engine + ",le=\"" + prom_seconds_from_ns(bounds_ns[i]) + "\"," + model, cum);
  }
  cum += bins[n_finite];
  sample(o, bucket.c_str(), engine + ",le=\"+Inf\"," + model, cum);
  sample(o, (std::string(name) + "_count").c_str(), engine + "," + model, cum);
  o += name;
  o += "_sum{" + engine + "," + model + "} " + prom_seconds_from_ns(sum_ns) + "\n";
}

} // namespace

std::string render_request_prometheus(const EngineMetricsSnapshot &s, const std::string &model_name) {
  if (!s.recording)
    return "# tnd: request metrics are not recorded in this process (a tensor-parallel rank above 0, "
           "or TND_ENGINE_METRICS_ENABLED=0)\n";

  const std::string m = "model_name=\"" + prom_escape_label(model_name) + "\"";
  // vLLM labels every series with the engine index; a process with one engine is "0".
  const std::string e = "engine=\"0\"";
  const std::string em = e + "," + m;
  std::string o;
  o.reserve(8192);

  // HELP texts of the vllm: families are vLLM's own documentation strings.
  seconds_histogram(o, "vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.",
                    e, m, kTtftBoundsNs, kTtftFiniteBins, s.ttft_bins, s.ttft_sum_ns);
  seconds_histogram(o, "vllm:request_time_per_output_token_seconds",
                    "Histogram of time_per_output_token_seconds per request.", e, m, kTpotBoundsNs,
                    kTpotFiniteBins, s.tpot_bins, s.tpot_sum_ns);
  seconds_histogram(o, "vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.",
                    e, m, kE2eBoundsNs, kE2eFiniteBins, s.e2e_bins, s.e2e_sum_ns);

  family(o, "vllm:num_requests_running", "gauge", "Number of requests in model execution batches.");
  sample(o, "vllm:num_requests_running", em, s.num_requests_running);
  family(o, "vllm:num_requests_waiting", "gauge", "Number of requests waiting to be processed.");
  sample(o, "vllm:num_requests_waiting", em, s.num_requests_waiting);

  // 1 - free / total, read from the pool. Free counts cached blocks that can be evicted, as vLLM's
  // free queue does. No blocks, or a torn read with free above total, reads 0.
  family(o, "vllm:kv_cache_usage_perc", "gauge", "KV-cache usage. 1 means 100 percent usage.");
  double usage = 0.0;
  if (s.kv_total_blocks != 0 && s.kv_free_blocks <= s.kv_total_blocks)
    usage = 1.0 - static_cast<double>(s.kv_free_blocks) / static_cast<double>(s.kv_total_blocks);
  char ub[40];
  std::snprintf(ub, sizeof ub, "%.15g", usage);
  o += "vllm:kv_cache_usage_perc{" + em + "} " + ub + "\n";

  // vLLM's engine has no "tool_calls" reason: it counts such a request under "stop". abort, error and
  // repetition are not rendered; no page slot has exactly their meaning.
  family(o, "vllm:request_success_total", "counter", "Count of successfully processed requests.");
  const auto slot = [&s](TerminalSlot t) { return s.terminal_counters[static_cast<uint32_t>(t)]; };
  const uint64_t stop = slot(TerminalSlot::kSuccessStop);
  const uint64_t tool = slot(TerminalSlot::kSuccessToolCalls);
  sample(o, "vllm:request_success_total", e + ",finished_reason=\"stop\"," + m,
         stop > UINT64_MAX - tool ? UINT64_MAX : stop + tool);
  sample(o, "vllm:request_success_total", e + ",finished_reason=\"length\"," + m,
         slot(TerminalSlot::kSuccessLength));

  family(o, "tnd_kv_blocks_total", "gauge",
         "KV blocks in this process's pool. A node's usage is 1 - sum(free) / sum(total).");
  sample(o, "tnd_kv_blocks_total", m, s.kv_total_blocks);
  family(o, "tnd_kv_blocks_free", "gauge",
         "KV blocks free or holding only evictable cached content.");
  sample(o, "tnd_kv_blocks_free", m, s.kv_free_blocks);

  family(o, "tnd_prefix_cache_block_queries_total", "counter",
         "Prefix-cache lookups, in blocks. vLLM's vllm:prefix_cache_queries counts tokens.");
  sample(o, "tnd_prefix_cache_block_queries_total", m, s.prefix_cache_queries);
  family(o, "tnd_prefix_cache_block_hits_total", "counter",
         "Prefix-cache lookups that found a cached block, in blocks.");
  sample(o, "tnd_prefix_cache_block_hits_total", m, s.prefix_cache_hits);
  return o;
}

std::string render_failure_prometheus(const EngineMetricsSnapshot &s, const std::string &model_name) {
  if (!s.recording)
    return "";
  const std::string m = "model_name=\"" + prom_escape_label(model_name) + "\"";
  std::string o;
  o.reserve(1024);
  family(o, "tnd_request_failures_total", "counter",
         "Requests that ended without a success, by TND error code: 503 is a queue-full refusal, "
         "timeout a stated deadline that passed while waiting. Since process start.");
  // Every failure slot of the page that has a label (engine_metrics_page.h kTerminalLabels, slots
  // after kSuccessUnknown). A retired slot (nullptr) is never rendered, so no two series share a label.
  for (size_t i = static_cast<size_t>(TerminalSlot::kSuccessUnknown) + 1; i < kNumTerminalSlots; ++i) {
    if (kTerminalLabels[i] == nullptr)
      continue;
    sample(o, "tnd_request_failures_total",
           std::string("error_code=\"") + kTerminalLabels[i] + "\"," + m, s.terminal_counters[i]);
  }
  return o;
}

std::string render_spec_decode_prometheus(const LoopCounters &c, const std::string &model_name) {
  if (c.num_spec_tokens <= 0)
    return "";
  const std::string em = "engine=\"0\",model_name=\"" + prom_escape_label(model_name) + "\"";
  std::string o;
  o.reserve(1024);
  // Names and HELP text are vLLM's (vllm/v1/spec_decode/metrics.py, SpecDecodingProm, main on
  // 2026-11-29); prometheus_client exposes a counter with the _total suffix.
  family(o, "vllm:spec_decode_num_drafts_total", "counter", "Number of spec decoding drafts.");
  sample(o, "vllm:spec_decode_num_drafts_total", em, c.spec_drafts);
  family(o, "vllm:spec_decode_num_draft_tokens_total", "counter", "Number of draft tokens.");
  sample(o, "vllm:spec_decode_num_draft_tokens_total", em, c.spec_draft_tokens);
  family(o, "vllm:spec_decode_num_accepted_tokens_total", "counter", "Number of accepted tokens.");
  sample(o, "vllm:spec_decode_num_accepted_tokens_total", em, c.spec_accepted_tokens);
  family(o, "vllm:spec_decode_num_accepted_tokens_per_pos_total", "counter",
         "Accepted tokens per draft position.");
  for (int32_t p = 0; p < c.num_spec_tokens; ++p)
    sample(o, "vllm:spec_decode_num_accepted_tokens_per_pos_total",
           em + ",position=\"" + std::to_string(p) + "\"",
           static_cast<size_t>(p) < c.spec_accepted_per_pos.size() ? c.spec_accepted_per_pos[p] : 0);
  return o;
}

std::string render_vllm_tokens_prometheus(const LoopCounters &c, const std::string &model_name) {
  const std::string em = "engine=\"0\",model_name=\"" + prom_escape_label(model_name) + "\"";
  std::string o;
  o.reserve(768);
  // HELP text is vLLM's (vllm/v1/metrics/loggers.py, PrometheusStatLogger).
  family(o, "vllm:num_preemptions_total", "counter", "Cumulative number of preemption from the engine.");
  sample(o, "vllm:num_preemptions_total", em, c.preemptions);
  family(o, "vllm:prompt_tokens_total", "counter", "Number of prefill tokens processed.");
  sample(o, "vllm:prompt_tokens_total", em, c.prompt_tokens);
  family(o, "vllm:generation_tokens_total", "counter", "Number of generation tokens processed.");
  sample(o, "vllm:generation_tokens_total", em, c.generation_tokens);
  return o;
}

std::string render_engine_prometheus(const EnginePromSnapshot &e, const std::string &model_name) {
  const std::string m = "model_name=\"" + prom_escape_label(model_name) + "\"";
  std::string o;
  o.reserve(4096);

  family(o, "tnd_kv_host_spilled_total", "counter",
         "KV blocks the GPU pool listed for a copy to the host tier. Since process start.");
  sample(o, "tnd_kv_host_spilled_total", m, e.kv_host_spilled);

  family(o, "tnd_kv_host_restored_total", "counter",
         "KV blocks listed for a copy back from the host tier to the GPU. Since process start.");
  sample(o, "tnd_kv_host_restored_total", m, e.kv_host_restored);

  family(o, "tnd_kv_host_hits_total", "counter",
         "Prefix hits whose blocks the host tier held, restored or refused. Since process start.");
  sample(o, "tnd_kv_host_hits_total", m, e.kv_host_hits);

  family(o, "tnd_kv_host_evictions_total", "counter",
         "Host slots the tier's LRU took from an older content. Since process start.");
  sample(o, "tnd_kv_host_evictions_total", m, e.kv_host_evictions);

  family(o, "tnd_kv_host_dropped_total", "counter",
         "Evicted blocks lost because every host slot was pinned that step. Since process start.");
  sample(o, "tnd_kv_host_dropped_total", m, e.kv_host_dropped);

  // Window planes (DeepSeek-V4): one sliding window of KV per block, kept on the
  // host so a returning conversation's hit can end at its block. 0 on a model
  // without window planes.
  family(o, "tnd_kv_host_plane_spilled_total", "counter",
         "Window planes listed for a copy to the host tier. Since process start.");
  sample(o, "tnd_kv_host_plane_spilled_total", m, e.kv_host_plane_spilled);

  family(o, "tnd_kv_host_plane_spill_present_total", "counter",
         "Window planes that left their block while the host tier already held their content: no copy. "
         "Since process start.");
  sample(o, "tnd_kv_host_plane_spill_present_total", m, e.kv_host_plane_spill_present);

  family(o, "tnd_kv_host_plane_dropped_total", "counter",
         "Window planes the host tier did not copy, by reason: the spill gate was closed, past the "
         "per-step plane bound, or every host plane slot was pinned. Since process start.");
  sample(o, "tnd_kv_host_plane_dropped_total", "reason=\"gate\"," + m, e.kv_host_plane_dropped_gate);
  sample(o, "tnd_kv_host_plane_dropped_total", "reason=\"bound\"," + m, e.kv_host_plane_dropped_bound);
  sample(o, "tnd_kv_host_plane_dropped_total", "reason=\"no_slot\"," + m,
         e.kv_host_plane_dropped_no_slot);

  family(o, "tnd_kv_host_plane_live_kept_total", "counter",
         "Window planes taken from the reply blocks of a request still running: not copied, no hit "
         "can end there while it runs. Since process start.");
  sample(o, "tnd_kv_host_plane_live_kept_total", m, e.kv_host_plane_live_kept);

  family(o, "tnd_kv_host_plane_interior_total", "counter",
         "Interior window planes that left their block, by outcome: copied (into a free or "
         "reuse-first host slot, where a new conversation's hit on a shared prefix can end) or "
         "skipped (only slots of the live list were left). Since process start.");
  sample(o, "tnd_kv_host_plane_interior_total", "outcome=\"copied\"," + m,
         e.kv_host_plane_interior_copied);
  sample(o, "tnd_kv_host_plane_interior_total", "outcome=\"skipped\"," + m,
         e.kv_host_plane_interior_skipped);

  family(o, "tnd_kv_host_plane_slots_retired_total", "counter",
         "Host plane slots moved to the reuse-first list because their conversation's next turn was "
         "admitted past them. Since process start.");
  sample(o, "tnd_kv_host_plane_slots_retired_total", m, e.kv_host_plane_slots_retired);

  family(o, "tnd_kv_host_plane_evictions_total", "counter",
         "Host plane slots overwritten with another plane, by the list the slot was taken from: "
         "reuse_first (interior copies and retired conversations' copies) or live. Since process start.");
  sample(o, "tnd_kv_host_plane_evictions_total", "slot=\"reuse_first\"," + m,
         e.kv_host_plane_evictions_reuse_first);
  sample(o, "tnd_kv_host_plane_evictions_total", "slot=\"live\"," + m,
         e.kv_host_plane_evictions - e.kv_host_plane_evictions_reuse_first);

  family(o, "tnd_kv_host_plane_restored_total", "counter",
         "Window planes listed for a copy back from the host tier to the GPU. Since process start.");
  sample(o, "tnd_kv_host_plane_restored_total", m, e.kv_host_plane_restored);

  family(o, "tnd_kv_host_plane_restore_failed_total", "counter",
         "Window planes a prefix hit could not restore: no GPU plane was free, or (state checkpoints) the hit's "
         "last block had a plane on neither the GPU nor the host. Since process start.");
  sample(o, "tnd_kv_host_plane_restore_failed_total", m, e.kv_host_plane_restore_failed);

  family(o, "tnd_kv_host_plane_unsaved_skipped_total", "counter",
         "State-checkpoint planes the LRU took in the same schedule that attached them, before the step wrote "
         "their bytes: not copied to the host tier. Since process start.");
  sample(o, "tnd_kv_host_plane_unsaved_skipped_total", m, e.kv_host_plane_unsaved_skipped);

  family(o, "tnd_preemptions_total", "counter",
         "Requests preempted by the step loop. Since process start.");
  sample(o, "tnd_preemptions_total", m, e.preemptions);

  // The prefix-cache counters are rendered once, by render_request_prometheus
  // (tnd_prefix_cache_block_{queries,hits}_total, PR #1060): GET /metrics must
  // carry each family once (PromRender.MetricsBodyHasEachFamilyOnce).
  family(o, "tnd_kv_fit_cap_refusals_total", "counter",
         "Steps in which the KV fit cap stopped admission. Since process start.");
  sample(o, "tnd_kv_fit_cap_refusals_total", m, e.kv_fit_cap_refusals);

  family(o, "tnd_kv_stay_drops_total", "counter",
         "Stay-set pins dropped because free blocks ran short. Since process start.");
  sample(o, "tnd_kv_stay_drops_total", m, e.kv_stay_drops);

  family(o, "tnd_lpm_reorders_total", "counter",
         "Waiting requests whose LPM ordering key changed. Since process start.");
  sample(o, "tnd_lpm_reorders_total", m, e.lpm_reorders);

  family(o, "tnd_kv_seats", "gauge",
         "Conversations the router may place on this node right now (0 before the first publish).");
  sample(o, "tnd_kv_seats", m, static_cast<uint64_t>(e.kv_seats));

  family(o, "tnd_kv_evictions_total", "counter",
         "Cached block hashes dropped so their block could be reused. Since process start.");
  sample(o, "tnd_kv_evictions_total", m, e.kv_evictions);
  return o;
}

} // namespace server
} // namespace tnd

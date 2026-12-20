// render_window_prometheus: the token counters as Prometheus text for GET /metrics.
// GPU-free.
#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "csrc/server/prom_render.h"
#include "csrc/server/window_stats.h"

using namespace tnd::server;

namespace {

std::vector<std::string> lines_of(const std::string &s) {
  std::vector<std::string> out;
  std::istringstream in(s);
  for (std::string l; std::getline(in, l);) out.push_back(l);
  return out;
}

bool has_line(const std::string &body, const std::string &line) {
  for (const auto &l : lines_of(body)) if (l == line) return true;
  return false;
}

// The base metric a sample line belongs to: strip the histogram suffixes.
std::string family_of(const std::string &sample_name) {
  for (const char *suf : {"_bucket", "_sum", "_count"}) {
    const std::string s(suf);
    if (sample_name.size() > s.size() &&
        sample_name.compare(sample_name.size() - s.size(), s.size(), s) == 0 &&
        sample_name.rfind("tnd_prompt_length_tokens", 0) == 0)
      return sample_name.substr(0, sample_name.size() - s.size());
  }
  return sample_name;
}

TEST(PromRender, EngineCountersRenderEachSeriesOnceWithTheSeededValue) {
  EnginePromSnapshot e;
  e.kv_host_spilled = 11;
  e.kv_host_restored = 22;
  e.kv_host_hits = 33;
  e.kv_host_evictions = 44;
  e.kv_host_dropped = 55;
  e.preemptions = 66;
  e.kv_fit_cap_refusals = 99;
  e.kv_stay_drops = 111;
  e.lpm_reorders = 222;
  e.kv_seats = 333;
  e.kv_evictions = 444;
  const std::vector<std::string> lines = lines_of(render_engine_prometheus(e, "m"));
  const std::pair<const char *, uint64_t> want[] = {
      {"tnd_kv_host_spilled_total", 11},      {"tnd_kv_host_restored_total", 22},
      {"tnd_kv_host_hits_total", 33},         {"tnd_kv_host_evictions_total", 44},
      {"tnd_kv_host_dropped_total", 55},      {"tnd_preemptions_total", 66},
      {"tnd_kv_fit_cap_refusals_total", 99},  {"tnd_kv_stay_drops_total", 111},
      {"tnd_lpm_reorders_total", 222},        {"tnd_kv_seats", 333},
      {"tnd_kv_evictions_total", 444}};
  for (const auto &[name, value] : want) {
    const std::string base(name);
    const std::string line = base + "{model_name=\"m\"} " + std::to_string(value);
    EXPECT_EQ(std::count(lines.begin(), lines.end(), line), 1) << name;
    int help = 0, type = 0;
    for (const std::string &l : lines) {
      if (l.rfind("# HELP " + base + " ", 0) == 0) ++help;
      if (l == "# TYPE " + base + " counter" || l == "# TYPE " + base + " gauge") ++type;
    }
    EXPECT_EQ(help, 1) << name;
    EXPECT_EQ(type, 1) << name;
  }
  EXPECT_EQ(std::count(lines.begin(), lines.end(), "# TYPE tnd_kv_seats gauge"), 1);
  // Every counter is a counter: only kv_seats may be a gauge. 11 families above
  // plus the 10 window-plane families checked below.
  EXPECT_EQ(std::count_if(lines.begin(), lines.end(),
                          [](const std::string &l) { return l.rfind("# TYPE ", 0) == 0; }),
            21);
  // The host tier's window-plane counters, one series each (three families
  // split by a label).
  EnginePromSnapshot p;
  p.kv_host_plane_spilled = 1;
  p.kv_host_plane_spill_present = 2;
  p.kv_host_plane_dropped_gate = 3;
  p.kv_host_plane_dropped_bound = 4;
  p.kv_host_plane_dropped_no_slot = 5;
  p.kv_host_plane_interior_skipped = 6;
  p.kv_host_plane_interior_copied = 12;
  p.kv_host_plane_live_kept = 13;
  p.kv_host_plane_slots_retired = 14;
  p.kv_host_plane_evictions = 9;
  p.kv_host_plane_evictions_reuse_first = 7;
  p.kv_host_plane_restored = 10;
  p.kv_host_plane_restore_failed = 11;
  p.kv_host_plane_unsaved_skipped = 15;
  const std::string planes = render_engine_prometheus(p, "m");
  for (const char *want :
       {"tnd_kv_host_plane_spilled_total{model_name=\"m\"} 1",
        "tnd_kv_host_plane_spill_present_total{model_name=\"m\"} 2",
        "tnd_kv_host_plane_dropped_total{reason=\"gate\",model_name=\"m\"} 3",
        "tnd_kv_host_plane_dropped_total{reason=\"bound\",model_name=\"m\"} 4",
        "tnd_kv_host_plane_dropped_total{reason=\"no_slot\",model_name=\"m\"} 5",
        "tnd_kv_host_plane_interior_total{outcome=\"skipped\",model_name=\"m\"} 6",
        "tnd_kv_host_plane_interior_total{outcome=\"copied\",model_name=\"m\"} 12",
        "tnd_kv_host_plane_live_kept_total{model_name=\"m\"} 13",
        "tnd_kv_host_plane_slots_retired_total{model_name=\"m\"} 14",
        "tnd_kv_host_plane_evictions_total{slot=\"reuse_first\",model_name=\"m\"} 7",
        "tnd_kv_host_plane_evictions_total{slot=\"live\",model_name=\"m\"} 2",
        "tnd_kv_host_plane_restored_total{model_name=\"m\"} 10",
        "tnd_kv_host_plane_restore_failed_total{model_name=\"m\"} 11",
        "tnd_kv_host_plane_unsaved_skipped_total{model_name=\"m\"} 15"})
    EXPECT_TRUE(has_line(planes, want)) << want;
  const std::string zeros = render_engine_prometheus(EnginePromSnapshot{}, "m");
  EXPECT_TRUE(has_line(zeros, "tnd_kv_seats{model_name=\"m\"} 0"));
}

WindowSnapshot sample_snapshot() {
  WindowStats w;
  w.record_success(200000, 196000, 256, 1);
  w.record_success(1000, 0, 50, 2);
  w.record_success(2000000, 0, 10, 3); // overflow bin
  w.record_failure();
  return w.snapshot();
}

} // namespace

TEST(PromRender, EveryFamilyHasOneHelpAndOneTypeBeforeItsSamples) {
  const std::string body = render_window_prometheus(sample_snapshot(), "m");
  std::map<std::string, int> help, type;
  std::set<std::string> seen_sample;
  for (const auto &l : lines_of(body)) {
    if (l.rfind("# HELP ", 0) == 0) {
      const std::string name = l.substr(7, l.find(' ', 7) - 7);
      ++help[name];
      EXPECT_FALSE(seen_sample.count(name)); // HELP before any sample of the family
    } else if (l.rfind("# TYPE ", 0) == 0) {
      const std::string name = l.substr(7, l.find(' ', 7) - 7);
      ++type[name];
      EXPECT_FALSE(seen_sample.count(name));
    } else if (!l.empty() && l[0] != '#') {
      const std::string name = l.substr(0, l.find_first_of("{ "));
      seen_sample.insert(family_of(name));
    }
  }
  EXPECT_EQ(help.size(), 6u);
  for (const auto &kv : help) {
    EXPECT_EQ(kv.second, 1);
    EXPECT_EQ(type[kv.first], 1);
  }
  for (const auto &s : seen_sample) EXPECT_EQ(help.count(s), 1u); // no sample without a family
}

TEST(PromRender, CountersCarryTheSnapshotValues) {
  const std::string body = render_window_prometheus(sample_snapshot(), "m");
  EXPECT_TRUE(has_line(body, "tnd_input_tokens_total{model_name=\"m\"} 2201000"));
  EXPECT_TRUE(has_line(body, "tnd_cached_input_tokens_total{model_name=\"m\"} 196000"));
  EXPECT_TRUE(has_line(body, "tnd_output_tokens_total{model_name=\"m\"} 316"));
  EXPECT_TRUE(has_line(body, "tnd_stats_requests_total{model_name=\"m\",outcome=\"ok\"} 3"));
  EXPECT_TRUE(has_line(body, "tnd_stats_requests_total{model_name=\"m\",outcome=\"failed\"} 1"));
}

TEST(PromRender, TpmIsTheRateOfInputPlusOutput) {
  // The dashboard computes TPM as 60 * rate(input + output): input already holds the cached part.
  const WindowSnapshot s = sample_snapshot();
  EXPECT_EQ(s.input_tokens + s.output_tokens, 2201316u);
}

TEST(PromRender, HistogramIsCumulativeWithInfEqualToCount) {
  const std::string body = render_window_prometheus(sample_snapshot(), "m");
  uint64_t last = 0;
  size_t buckets = 0;
  uint64_t inf = 0, count = 0, sum = 0;
  for (const auto &l : lines_of(body)) {
    if (l.rfind("tnd_prompt_length_tokens_bucket{", 0) == 0) {
      const uint64_t v = std::stoull(l.substr(l.rfind(' ') + 1));
      EXPECT_TRUE(v >= last);                 // cumulative, never decreasing
      last = v;
      ++buckets;
      if (l.find("le=\"+Inf\"") != std::string::npos) inf = v;
    } else if (l.rfind("tnd_prompt_length_tokens_count", 0) == 0) {
      count = std::stoull(l.substr(l.rfind(' ') + 1));
    } else if (l.rfind("tnd_prompt_length_tokens_sum", 0) == 0) {
      sum = std::stoull(l.substr(l.rfind(' ') + 1));
    }
  }
  EXPECT_EQ(buckets, kCtxFiniteBins + 1);     // 14 finite bounds plus +Inf
  EXPECT_EQ(inf, 3u);
  EXPECT_EQ(count, inf);
  EXPECT_EQ(sum, 2201000u);
  EXPECT_TRUE(has_line(body, "tnd_prompt_length_tokens_bucket{model_name=\"m\",le=\"1024\"} 1")); // the 1,000-token prompt
  EXPECT_TRUE(has_line(body, "tnd_prompt_length_tokens_bucket{model_name=\"m\",le=\"262144\"} 2")); // plus the 200,000-token one
  EXPECT_TRUE(has_line(body, "tnd_prompt_length_tokens_bucket{model_name=\"m\",le=\"1048576\"} 2")); // the 2M prompt is above the last bound
}

TEST(PromRender, ModelNameIsEscaped) {
  EXPECT_EQ(prom_escape_label("plain"), "plain");
  EXPECT_EQ(prom_escape_label("a\"b"), "a\\\"b");
  EXPECT_EQ(prom_escape_label("a\\b"), "a\\\\b");
  EXPECT_EQ(prom_escape_label("a\nb"), "a\\nb");
  const std::string body = render_window_prometheus(WindowSnapshot{}, "org/\"x\"\\y");
  EXPECT_TRUE(has_line(body, "tnd_input_tokens_total{model_name=\"org/\\\"x\\\"\\\\y\"} 0"));
}

TEST(PromRender, EmptyStatsRenderZerosAndNoNaN) {
  const std::string body = render_window_prometheus(WindowSnapshot{}, "m");
  EXPECT_TRUE(has_line(body, "tnd_input_tokens_total{model_name=\"m\"} 0"));
  EXPECT_TRUE(has_line(body, "tnd_prompt_length_tokens_bucket{model_name=\"m\",le=\"+Inf\"} 0"));
  EXPECT_TRUE(body.find("nan") == std::string::npos && body.find("inf ") == std::string::npos);
}

TEST(PromRender, NoFamilyReusesASidecarName) {
  // The sidecar exports these; a second exporter must not, or a sum over both targets double counts.
  // A HELP line may mention one (to explain the difference); no TYPE line or sample may use one.
  const std::string body = render_window_prometheus(sample_snapshot(), "m");
  const std::set<std::string> taken = {"tnd_requests_success_total", "tnd_requests_failed_total",
                                       "tnd_time_to_first_token_seconds",
                                       "tnd_time_per_output_token_seconds",
                                       "tnd_e2e_request_latency_seconds", "tnd_num_requests_running",
                                       "tnd_num_requests_waiting", "tnd_cache_usage_perc"};
  for (const auto &l : lines_of(body)) {
    if (l.rfind("# HELP ", 0) == 0) continue;
    const std::string name = l.rfind("# TYPE ", 0) == 0 ? l.substr(7, l.find(' ', 7) - 7)
                                                        : l.substr(0, l.find_first_of("{ "));
    EXPECT_EQ(taken.count(name), 0u);
    EXPECT_EQ(taken.count(family_of(name)), 0u);
  }
}

TEST(PromRender, ContentTypeIsTheTextExpositionVersion) {
  EXPECT_EQ(std::string(kPromContentType), "text/plain; version=0.0.4; charset=utf-8");
}

// ---- render_request_prometheus: the request metrics under vLLM's names ----------------------------
// Names, label names, bucket
// bounds and HELP text were read from vLLM main on 2026-11-25 (vllm/v1/metrics/loggers.py, buckets.py);
// the `le` strings below are what prometheus_client 0.26.0 writes for those bounds.

namespace {

EngineMetricsSnapshot request_snapshot() {
  EngineMetricsSnapshot s;
  s.recording = true;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessStop)] = 3;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessLength)] = 2;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessToolCalls)] = 1;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kFailedCancelled)] = 7; // not rendered
  // TPOT: one request at 20 ms, two at 40 ms, one above the last bound (100 s).
  s.tpot_bins[1] = 1;                 // (0.01, 0.025]
  s.tpot_bins[2] = 2;                 // (0.025, 0.05]
  s.tpot_bins[kTpotBins - 1] = 1;     // overflow
  s.tpot_sum_ns = 100100000000ull;    // 0.02 + 0.04 + 0.04 + 100 s
  s.ttft_bins[0] = 1;
  s.ttft_sum_ns = 1000000ull;
  s.e2e_bins[3] = 1;
  s.e2e_sum_ns = 1000000000ull;
  s.num_requests_running = 3;
  s.num_requests_waiting = 5;
  s.kv_total_blocks = 256;
  s.kv_free_blocks = 192;
  s.prefix_cache_queries = 1000;
  s.prefix_cache_hits = 970;
  return s;
}

std::string joined(std::initializer_list<const char *> ls) {
  std::string o;
  for (const char *l : ls) { o += l; o += '\n'; }
  return o;
}

} // namespace

TEST(PromRenderRequest, SecondsAreExactDecimalsWithOneFractionDigitAtLeast) {
  EXPECT_EQ(prom_seconds_from_ns(1000000ull), "0.001");
  EXPECT_EQ(prom_seconds_from_ns(25000000ull), "0.025");
  EXPECT_EQ(prom_seconds_from_ns(1000000000ull), "1.0");
  EXPECT_EQ(prom_seconds_from_ns(2560000000000ull), "2560.0");
  EXPECT_EQ(prom_seconds_from_ns(0), "0.0");
  EXPECT_EQ(prom_seconds_from_ns(1234567891ull), "1.234567891");
}

// The exact text of one whole histogram family. Every `le` string is vLLM's.
TEST(PromRenderRequest, TpotHistogramIsExactlyVllmsFamily) {
  const std::string body = render_request_prometheus(request_snapshot(), "m");
  const std::string want = joined({
      "# HELP vllm:request_time_per_output_token_seconds Histogram of time_per_output_token_seconds per request.",
      "# TYPE vllm:request_time_per_output_token_seconds histogram",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.01\",model_name=\"m\"} 0",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.025\",model_name=\"m\"} 1",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.05\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.075\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.1\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.15\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.2\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.3\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.4\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.5\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"0.75\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"1.0\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"2.5\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"5.0\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"7.5\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"10.0\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"20.0\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"40.0\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"80.0\",model_name=\"m\"} 3",
      "vllm:request_time_per_output_token_seconds_bucket{engine=\"0\",le=\"+Inf\",model_name=\"m\"} 4",
      "vllm:request_time_per_output_token_seconds_count{engine=\"0\",model_name=\"m\"} 4",
      "vllm:request_time_per_output_token_seconds_sum{engine=\"0\",model_name=\"m\"} 100.1",
  });
  EXPECT_NE(body.find(want), std::string::npos) << body;
}

TEST(PromRenderRequest, GaugesAndCountersAreExact) {
  const std::string body = render_request_prometheus(request_snapshot(), "m");
  for (const char *l : {
           "# TYPE vllm:time_to_first_token_seconds histogram",
           "vllm:time_to_first_token_seconds_bucket{engine=\"0\",le=\"0.001\",model_name=\"m\"} 1",
           "vllm:time_to_first_token_seconds_bucket{engine=\"0\",le=\"2560.0\",model_name=\"m\"} 1",
           "vllm:time_to_first_token_seconds_sum{engine=\"0\",model_name=\"m\"} 0.001",
           "# TYPE vllm:e2e_request_latency_seconds histogram",
           "vllm:e2e_request_latency_seconds_bucket{engine=\"0\",le=\"0.8\",model_name=\"m\"} 0",
           "vllm:e2e_request_latency_seconds_bucket{engine=\"0\",le=\"1.0\",model_name=\"m\"} 1",
           "vllm:e2e_request_latency_seconds_bucket{engine=\"0\",le=\"7680.0\",model_name=\"m\"} 1",
           "vllm:e2e_request_latency_seconds_count{engine=\"0\",model_name=\"m\"} 1",
           "# TYPE vllm:num_requests_running gauge",
           "vllm:num_requests_running{engine=\"0\",model_name=\"m\"} 3",
           "# TYPE vllm:num_requests_waiting gauge",
           "vllm:num_requests_waiting{engine=\"0\",model_name=\"m\"} 5",
           "# TYPE vllm:kv_cache_usage_perc gauge",
           "vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0.25", // 1 - 192/256
           "# TYPE vllm:request_success_total counter",
           // stop = stop + tool_calls: vLLM's engine has no tool_calls reason.
           "vllm:request_success_total{engine=\"0\",finished_reason=\"stop\",model_name=\"m\"} 4",
           "vllm:request_success_total{engine=\"0\",finished_reason=\"length\",model_name=\"m\"} 2",
           "# TYPE tnd_kv_blocks_total gauge",
           "tnd_kv_blocks_total{model_name=\"m\"} 256",
           "# TYPE tnd_kv_blocks_free gauge",
           "tnd_kv_blocks_free{model_name=\"m\"} 192",
           "# TYPE tnd_prefix_cache_block_queries_total counter",
           "tnd_prefix_cache_block_queries_total{model_name=\"m\"} 1000",
           "tnd_prefix_cache_block_hits_total{model_name=\"m\"} 970",
       })
    EXPECT_TRUE(has_line(body, l)) << l;

  // Names this renderer must NOT use: their vLLM meaning differs from what the page stores.
  for (const char *absent : {"vllm:inter_token_latency_seconds", "vllm:prefix_cache_queries",
                             "vllm:prefix_cache_hits", "vllm:time_per_output_token_seconds",
                             "finished_reason=\"abort\"", "_created"})
    for (const auto &l : lines_of(body)) // a HELP line may name one, to explain the difference
      if (l.rfind("# HELP ", 0) != 0) EXPECT_EQ(l.find(absent), std::string::npos) << l;

  // One HELP and one TYPE per family, and no sidecar name.
  std::map<std::string, int> types;
  for (const auto &l : lines_of(body))
    if (l.rfind("# TYPE ", 0) == 0) ++types[l.substr(7, l.find(' ', 7) - 7)];
  EXPECT_EQ(types.size(), 11u);
  for (const auto &kv : types) EXPECT_EQ(kv.second, 1) << kv.first;
  EXPECT_EQ(types.count("tnd_cache_usage_perc") + types.count("tnd_num_requests_running"), 0u);
}

// The request renderer's families, by exact name and count. A presence check per name passes when a
// family is dropped from the renderer and from the check together; this list fails on any change,
// added or dropped, so a change to the body is a change to this test (plan-2026-11-25 step 10).
TEST(PromRenderRequest, EmitsExactlyTheseFamilies) {
  const std::string body = render_request_prometheus(request_snapshot(), "m");
  std::vector<std::string> types;
  for (const auto &l : lines_of(body))
    if (l.rfind("# TYPE ", 0) == 0) types.push_back(l.substr(7));
  const std::vector<std::string> want = {
      "vllm:time_to_first_token_seconds histogram",
      "vllm:request_time_per_output_token_seconds histogram",
      "vllm:e2e_request_latency_seconds histogram",
      "vllm:num_requests_running gauge",
      "vllm:num_requests_waiting gauge",
      "vllm:kv_cache_usage_perc gauge",
      "vllm:request_success_total counter",
      "tnd_kv_blocks_total gauge",
      "tnd_kv_blocks_free gauge",
      "tnd_prefix_cache_block_queries_total counter",
      "tnd_prefix_cache_block_hits_total counter",
  };
  EXPECT_EQ(types, want);
  size_t vllm = 0;
  for (const auto &t : types) vllm += t.rfind("vllm:", 0) == 0;
  EXPECT_EQ(vllm, 7u) << "a vllm: family was dropped or added";
}

TEST(PromRenderRequest, NoBlocksReadsZeroUsageAndAProcessThatDoesNotRecordEmitsNoFamily) {
  EngineMetricsSnapshot empty;
  empty.recording = true;
  const std::string zero = render_request_prometheus(empty, "m");
  EXPECT_TRUE(has_line(zero, "vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"m\"} 0"));
  EXPECT_TRUE(has_line(zero, "vllm:e2e_request_latency_seconds_sum{engine=\"0\",model_name=\"m\"} 0.0"));
  EXPECT_EQ(zero.find("nan"), std::string::npos);

  const std::string off = render_request_prometheus(EngineMetricsSnapshot{}, "m");
  const auto ls = lines_of(off);
  ASSERT_EQ(ls.size(), 1u);
  EXPECT_EQ(ls[0].rfind("# tnd: ", 0), 0u);
  EXPECT_EQ(off.find("# TYPE"), std::string::npos);
}

// PR4 step 7: the page's failure slots, by TND error code. Every labelled failure slot renders, the
// retired slot 8 does not, and a process that does not record renders nothing.
TEST(PromRenderRequest, FailuresRenderEveryLabelledSlotByCode) {
  EngineMetricsSnapshot s = request_snapshot();
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kFailedQueueFull)] = 4;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kFailed400)] = 2;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kFailed500)] = 1;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kFailedTimeout)] = 5;
  s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kFailed503)] = 99; // retired: never rendered
  const std::string body = render_failure_prometheus(s, "m");
  EXPECT_EQ(body, joined({
      "# HELP tnd_request_failures_total Requests that ended without a success, by TND error code: 503 "
      "is a queue-full refusal, timeout a stated deadline that passed while waiting. Since process start.",
      "# TYPE tnd_request_failures_total counter",
      "tnd_request_failures_total{error_code=\"400\",model_name=\"m\"} 2",
      "tnd_request_failures_total{error_code=\"404\",model_name=\"m\"} 0",
      "tnd_request_failures_total{error_code=\"503\",model_name=\"m\"} 4",
      "tnd_request_failures_total{error_code=\"500\",model_name=\"m\"} 1",
      "tnd_request_failures_total{error_code=\"timeout\",model_name=\"m\"} 5",
      "tnd_request_failures_total{error_code=\"cancelled\",model_name=\"m\"} 7",
      "tnd_request_failures_total{error_code=\"oom\",model_name=\"m\"} 0",
      "tnd_request_failures_total{error_code=\"engine_unavailable\",model_name=\"m\"} 0",
      "tnd_request_failures_total{error_code=\"unknown\",model_name=\"m\"} 0",
  }));
  EXPECT_EQ(render_failure_prometheus(EngineMetricsSnapshot{}, "m"), "");
  // The sidecar exports tnd_requests_failed_total from the shared file: this family must not reuse it.
  EXPECT_EQ(body.find("tnd_requests_failed_total"), std::string::npos);
}

// PR4 step 8: vLLM's four speculative-decoding counters, exact text, labels engine and model_name
// (position added on the per-position counter). Nothing when the server does not speculate.
TEST(PromRenderRequest, SpecDecodeCountersAreVllmsFamilies) {
  LoopCounters c;
  c.num_spec_tokens = 2;
  c.spec_drafts = 10;
  c.spec_draft_tokens = 20;
  c.spec_accepted_tokens = 13;
  c.spec_accepted_per_pos = {8, 5};
  EXPECT_EQ(render_spec_decode_prometheus(c, "m"), joined({
      "# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.",
      "# TYPE vllm:spec_decode_num_drafts_total counter",
      "vllm:spec_decode_num_drafts_total{engine=\"0\",model_name=\"m\"} 10",
      "# HELP vllm:spec_decode_num_draft_tokens_total Number of draft tokens.",
      "# TYPE vllm:spec_decode_num_draft_tokens_total counter",
      "vllm:spec_decode_num_draft_tokens_total{engine=\"0\",model_name=\"m\"} 20",
      "# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens.",
      "# TYPE vllm:spec_decode_num_accepted_tokens_total counter",
      "vllm:spec_decode_num_accepted_tokens_total{engine=\"0\",model_name=\"m\"} 13",
      "# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position.",
      "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter",
      "vllm:spec_decode_num_accepted_tokens_per_pos_total{engine=\"0\",model_name=\"m\",position=\"0\"} 8",
      "vllm:spec_decode_num_accepted_tokens_per_pos_total{engine=\"0\",model_name=\"m\",position=\"1\"} 5",
  }));
  EXPECT_EQ(render_spec_decode_prometheus(LoopCounters{}, "m"), "");
}

// PR4 step 9: the vLLM token and preemption counters, exact text. vllm:num_preemptions_total reads
// the counter tnd_preemptions_total reads, so the two render the same value; the tnd_ family's text
// is unchanged.
TEST(PromRenderRequest, VllmTokenAndPreemptionCountersAreExact) {
  LoopCounters c;
  c.prompt_tokens = 1234;
  c.generation_tokens = 567;
  c.preemptions = 66;
  EXPECT_EQ(render_vllm_tokens_prometheus(c, "m"), joined({
      "# HELP vllm:num_preemptions_total Cumulative number of preemption from the engine.",
      "# TYPE vllm:num_preemptions_total counter",
      "vllm:num_preemptions_total{engine=\"0\",model_name=\"m\"} 66",
      "# HELP vllm:prompt_tokens_total Number of prefill tokens processed.",
      "# TYPE vllm:prompt_tokens_total counter",
      "vllm:prompt_tokens_total{engine=\"0\",model_name=\"m\"} 1234",
      "# HELP vllm:generation_tokens_total Number of generation tokens processed.",
      "# TYPE vllm:generation_tokens_total counter",
      "vllm:generation_tokens_total{engine=\"0\",model_name=\"m\"} 567",
  }));
  EnginePromSnapshot e;
  e.preemptions = c.preemptions;
  EXPECT_TRUE(has_line(render_engine_prometheus(e, "m"), "tnd_preemptions_total{model_name=\"m\"} 66"));
}

// Every renderer GET /metrics appends, PR4's included, declares each family once.
TEST(PromRender, MetricsBodyWithThePr4RenderersHasEachFamilyOnce) {
  LoopCounters c;
  c.num_spec_tokens = 1;
  c.spec_accepted_per_pos = {0};
  const std::string body = render_window_prometheus(sample_snapshot(), "m") +
                           render_engine_prometheus(EnginePromSnapshot{}, "m") +
                           render_request_prometheus(request_snapshot(), "m") +
                           render_failure_prometheus(request_snapshot(), "m") +
                           render_vllm_tokens_prometheus(c, "m") +
                           render_spec_decode_prometheus(c, "m");
  std::map<std::string, int> type;
  for (const auto &l : lines_of(body))
    if (l.rfind("# TYPE ", 0) == 0) ++type[l.substr(7, l.find(' ', 7) - 7)];
  for (const auto &kv : type) EXPECT_EQ(kv.second, 1) << kv.first;
  // engine: 11 families + 10 window-plane families of the host tier
  EXPECT_EQ(type.size(), 6u + 21u + 11u + 1u + 3u + 4u);
}

// GET /metrics concatenates several renderers (http_server.cpp: window, engine, OOM, request).
// Prometheus rejects a scrape that declares one family twice, and two names for one counter make a
// dashboard count it twice. Every pure renderer appended to the /metrics body belongs in `body`
// here (oom_prometheus is a ServeLoop member, rendered from its own counters).
TEST(PromRender, MetricsBodyHasEachFamilyOnce) {
  const std::string body = render_window_prometheus(sample_snapshot(), "m") +
                           render_engine_prometheus(EnginePromSnapshot{}, "m") +
                           render_request_prometheus(request_snapshot(), "m");
  std::map<std::string, int> type;
  for (const auto &l : lines_of(body))
    if (l.rfind("# TYPE ", 0) == 0) ++type[l.substr(7, l.find(' ', 7) - 7)];
  for (const auto &kv : type) EXPECT_EQ(kv.second, 1) << kv.first;
  // The prefix-cache counter has one name, rendered once, by the request renderer (PR #1060):
  // develop's engine renderer carried it too until the develop -> official-oss-integration merge.
  EXPECT_EQ(type.count("tnd_prefix_cache_queries_total"), 0u);
  EXPECT_EQ(type.count("tnd_prefix_cache_hits_total"), 0u);
  EXPECT_EQ(type.count("tnd_prefix_cache_block_queries_total"), 1u);
  EXPECT_EQ(type.count("tnd_prefix_cache_block_hits_total"), 1u);
  EXPECT_EQ(render_engine_prometheus(EnginePromSnapshot{}, "m").find("tnd_prefix_cache"),
            std::string::npos);
}

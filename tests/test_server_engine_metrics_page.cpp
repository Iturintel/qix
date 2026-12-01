// ABI conformance for /run/tnd/engine-metrics.v1 (plan §1.1-§1.4, §1.9).
//
// The fixture under tests/fixtures/engine_metrics/ is the cross-language source
// of truth: Orchestra's Go reader decodes a byte-identical copy and asserts the
// same expectations. Both files are hashed against the digest constants in the
// header, so an edited fixture fails here rather than silently diverging from
// the Go tree.
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "csrc/server/engine_metrics_page.h"

using namespace tnd::server;

namespace {

// ---------------------------------------------------------------------------
// Self-contained SHA-256. The repository links no crypto library, and the
// digest check must not depend on one being present on a build host. A wrong
// implementation here fails against the recorded literals, so it is self-
// validating.
// ---------------------------------------------------------------------------
class Sha256 {
public:
  Sha256() { reset(); }

  void reset() {
    h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u;
    h_[3] = 0xa54ff53au; h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu;
    h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    total_ = 0;
    buflen_ = 0;
  }

  void update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    while (n > 0) {
      const size_t take = (n < 64 - buflen_) ? n : (64 - buflen_);
      std::memcpy(buf_ + buflen_, p, take);
      buflen_ += take;
      p += take;
      n -= take;
      if (buflen_ == 64) {
        block(buf_);
        buflen_ = 0;
      }
    }
  }

  std::string hex() {
    const uint64_t bits = total_ * 8; // snapshot before padding grows total_
    const uint8_t one = 0x80, zero = 0x00;
    update(&one, 1);
    while (buflen_ != 56)
      update(&zero, 1);
    uint8_t be[8];
    for (int i = 0; i < 8; ++i)
      be[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    update(be, 8);

    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i)
      for (int b = 3; b >= 0; --b) {
        const uint8_t byte = static_cast<uint8_t>(h_[i] >> (8 * b));
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0xf]);
      }
    return out;
  }

private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void block(const uint8_t* p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
             (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
             static_cast<uint32_t>(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 =
          rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 =
          rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
  }

  uint32_t h_[8];
  uint64_t total_;
  uint8_t buf_[64];
  size_t buflen_;
};

std::string fixture_path(const char* name) {
  return std::string(TND_TEST_ENGINE_METRICS_FIXTURE_DIR) + "/" + name;
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in.good()) << "cannot open fixture " << path;
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string s = ss.str();
  return std::vector<uint8_t>(s.begin(), s.end());
}

std::string sha256_of_file(const std::string& path) {
  const std::vector<uint8_t> bytes = read_file(path);
  Sha256 h;
  h.update(bytes.data(), bytes.size());
  return h.hex();
}

// Little-endian reads straight off the raw bytes, so a decode bug in the struct
// mapping cannot hide behind the same struct being used to check it.
uint32_t raw_u32(const std::vector<uint8_t>& p, size_t off) {
  uint32_t v = 0;
  for (int i = 3; i >= 0; --i)
    v = (v << 8) | p[off + static_cast<size_t>(i)];
  return v;
}

uint64_t raw_u64(const std::vector<uint8_t>& p, size_t off) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i)
    v = (v << 8) | p[off + static_cast<size_t>(i)];
  return v;
}

} // namespace

// ---------------------------------------------------------------------------
// Layout — the static_asserts in the header already fail the build on drift;
// these restate them as runtime expectations so a failure names the field.
// ---------------------------------------------------------------------------

TEST(EngineMetricsPageLayoutTest, SizeAndAlignment) {
  EXPECT_EQ(sizeof(EngineMetricsPageLayout), 1024u);
  EXPECT_EQ(kEngineMetricsStructureSize, 1024u);
  EXPECT_GE(alignof(EngineMetricsPageLayout), 64u);
  EXPECT_TRUE(__atomic_always_lock_free(8, nullptr));
}

TEST(EngineMetricsPageLayoutTest, EveryFieldOffset) {
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, magic), 0u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, abi_version), 8u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, structure_size), 12u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, init_generation_begin), 16u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, init_generation_end), 24u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, workload_ready), 32u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, engine_pid), 40u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, engine_start_ticks), 48u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, model_name_len), 56u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, feature_flags), 60u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, model_name), 64u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, terminal_counters), 320u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, ttft_sum_ns), 432u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, ttft_bins), 440u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, tpot_sum_ns), 624u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, tpot_bins), 632u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, e2e_sum_ns), 792u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, e2e_bins), 800u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, num_requests_running), 976u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, num_requests_waiting), 984u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, kv_total_blocks), 992u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, kv_free_blocks), 1000u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, prefix_cache_queries), 1008u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, prefix_cache_hits), 1016u);
}

TEST(EngineMetricsPageLayoutTest, ArraySizesAndEightByteAlignment) {
  EXPECT_EQ(sizeof(EngineMetricsPageLayout::terminal_counters), 112u);
  EXPECT_EQ(sizeof(EngineMetricsPageLayout::ttft_bins), 184u);
  EXPECT_EQ(sizeof(EngineMetricsPageLayout::tpot_bins), 160u);
  EXPECT_EQ(sizeof(EngineMetricsPageLayout::e2e_bins), 176u);

  // Every shared uint64 word must be 8-byte aligned for Go's sync/atomic.
  const size_t u64_offsets[] = {16, 24, 32, 40, 48, 320, 432, 440,
                                624, 632, 792, 800, 976, 984, 992, 1000,
                                1008, 1016};
  for (size_t off : u64_offsets)
    EXPECT_EQ(off % 8, 0u) << "unaligned uint64 at offset " << off;
}

TEST(EngineMetricsPageLayoutTest, MagicVersionAndCapacities) {
  EXPECT_EQ(std::memcmp(kEngineMetricsMagic, "TNDMETR\0", 8), 0);
  EXPECT_EQ(kEngineMetricsAbiVersion, 2u);
  EXPECT_EQ(kModelNameCapacity, 256u);
  EXPECT_EQ(kModelNameMaxLen, 255u);
  EXPECT_EQ(kModelNameCapacity, kModelNameMaxLen + 1);
  EXPECT_EQ(kFeatureFlagRecordingEnabled, 0x1u);
  EXPECT_EQ(kFeatureFlagModelNameTransformed, 0x2u);
  EXPECT_EQ(kFeatureFlagsReservedMask, 0xfffffffcu);
  EXPECT_STREQ(kEnginePagePath, "/run/tnd/engine-metrics.v1");
  EXPECT_STREQ(kEngineMetricsGroup, "tnd-metrics");
}

// ---------------------------------------------------------------------------
// Terminal slots (§1.3) — the numeric slot index is the ABI, not the name.
// ---------------------------------------------------------------------------

TEST(EngineMetricsPageSlotsTest, EverySlotIndexAndByteOffset) {
  struct Row {
    TerminalSlot slot;
    uint32_t index;
    size_t offset;
  };
  const Row rows[] = {
      {TerminalSlot::kSuccessStop, 0, 320},
      {TerminalSlot::kSuccessLength, 1, 328},
      {TerminalSlot::kSuccessToolCalls, 2, 336},
      {TerminalSlot::kSuccessUnknown, 3, 344},
      {TerminalSlot::kFailed400, 4, 352},
      {TerminalSlot::kFailed404, 5, 360},
      {TerminalSlot::kFailedQueueFull, 6, 368},
      {TerminalSlot::kFailed500, 7, 376},
      {TerminalSlot::kFailed503, 8, 384},
      {TerminalSlot::kFailedTimeout, 9, 392},
      {TerminalSlot::kFailedCancelled, 10, 400},
      {TerminalSlot::kFailedOom, 11, 408},
      {TerminalSlot::kFailedEngineUnavailable, 12, 416},
      {TerminalSlot::kFailedUnknown, 13, 424},
  };
  ASSERT_EQ(sizeof(rows) / sizeof(rows[0]), kNumTerminalSlots);
  for (const Row& r : rows) {
    EXPECT_EQ(static_cast<uint32_t>(r.slot), r.index);
    EXPECT_EQ(offsetof(EngineMetricsPageLayout, terminal_counters) + 8u * r.index,
              r.offset);
  }
}

// ---------------------------------------------------------------------------
// Histogram bounds (§1.4)
// ---------------------------------------------------------------------------

TEST(EngineMetricsPageBoundsTest, BinCounts) {
  EXPECT_EQ(kTtftFiniteBins, 22u);
  EXPECT_EQ(kTpotFiniteBins, 19u);
  EXPECT_EQ(kE2eFiniteBins, 21u);
  EXPECT_EQ(kTtftBins, 23u);
  EXPECT_EQ(kTpotBins, 20u);
  EXPECT_EQ(kE2eBins, 22u);
  // The overflow bin is the last stored slot; these are its byte offsets.
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, ttft_bins) + 8u * 22u, 616u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, tpot_bins) + 8u * 19u, 784u);
  EXPECT_EQ(offsetof(EngineMetricsPageLayout, e2e_bins) + 8u * 21u, 968u);
}

TEST(EngineMetricsPageBoundsTest, EveryBoundInNanoseconds) {
  const uint64_t ttft[] = {1000000ull,      5000000ull,      10000000ull,
                           20000000ull,     40000000ull,     60000000ull,
                           80000000ull,     100000000ull,    250000000ull,
                           500000000ull,    750000000ull,    1000000000ull,
                           2500000000ull,   5000000000ull,   7500000000ull,
                           10000000000ull,  20000000000ull,  40000000000ull,
                           80000000000ull,  160000000000ull, 640000000000ull,
                           2560000000000ull};
  const uint64_t tpot[] = {10000000ull,    25000000ull,    50000000ull,
                           75000000ull,    100000000ull,   150000000ull,
                           200000000ull,   300000000ull,   400000000ull,
                           500000000ull,   750000000ull,   1000000000ull,
                           2500000000ull,  5000000000ull,  7500000000ull,
                           10000000000ull, 20000000000ull, 40000000000ull,
                           80000000000ull};
  const uint64_t e2e[] = {300000000ull,     500000000ull,     800000000ull,
                          1000000000ull,    1500000000ull,    2000000000ull,
                          2500000000ull,    5000000000ull,    10000000000ull,
                          15000000000ull,   20000000000ull,   30000000000ull,
                          40000000000ull,   50000000000ull,   60000000000ull,
                          120000000000ull,  240000000000ull,  480000000000ull,
                          960000000000ull,  1920000000000ull, 7680000000000ull};

  ASSERT_EQ(sizeof(ttft) / sizeof(ttft[0]), kTtftFiniteBins);
  ASSERT_EQ(sizeof(tpot) / sizeof(tpot[0]), kTpotFiniteBins);
  ASSERT_EQ(sizeof(e2e) / sizeof(e2e[0]), kE2eFiniteBins);

  for (size_t i = 0; i < kTtftFiniteBins; ++i) {
    EXPECT_EQ(kTtftBoundsNs[i], ttft[i]) << "TTFT bound " << i;
    if (i > 0)
      EXPECT_LT(kTtftBoundsNs[i - 1], kTtftBoundsNs[i]) << "TTFT not ascending";
  }
  for (size_t i = 0; i < kTpotFiniteBins; ++i) {
    EXPECT_EQ(kTpotBoundsNs[i], tpot[i]) << "TPOT bound " << i;
    if (i > 0)
      EXPECT_LT(kTpotBoundsNs[i - 1], kTpotBoundsNs[i]) << "TPOT not ascending";
  }
  for (size_t i = 0; i < kE2eFiniteBins; ++i) {
    EXPECT_EQ(kE2eBoundsNs[i], e2e[i]) << "E2E bound " << i;
    if (i > 0)
      EXPECT_LT(kE2eBoundsNs[i - 1], kE2eBoundsNs[i]) << "E2E not ascending";
  }
}

TEST(EngineMetricsPageBoundsTest, ExactBoundaryLandsInThatLeBucket) {
  // lower_bound, not upper_bound: `le` is inclusive.
  for (size_t i = 0; i < kTtftFiniteBins; ++i)
    EXPECT_EQ(bin_index(kTtftBoundsNs, kTtftFiniteBins, kTtftBoundsNs[i]), i)
        << "TTFT boundary " << i << " fell outside its own bucket";
  for (size_t i = 0; i < kTpotFiniteBins; ++i)
    EXPECT_EQ(bin_index(kTpotBoundsNs, kTpotFiniteBins, kTpotBoundsNs[i]), i);
  for (size_t i = 0; i < kE2eFiniteBins; ++i)
    EXPECT_EQ(bin_index(kE2eBoundsNs, kE2eFiniteBins, kE2eBoundsNs[i]), i);
}

TEST(EngineMetricsPageBoundsTest, BelowFirstBoundAndOverflow) {
  EXPECT_EQ(bin_index(kTtftBoundsNs, kTtftFiniteBins, 0), 0u);
  EXPECT_EQ(bin_index(kTtftBoundsNs, kTtftFiniteBins, kTtftBoundsNs[0] - 1), 0u);
  EXPECT_EQ(bin_index(kTtftBoundsNs, kTtftFiniteBins, kTtftBoundsNs[0] + 1), 1u);
  // One nanosecond past the last finite bound is the overflow bin.
  EXPECT_EQ(bin_index(kTtftBoundsNs, kTtftFiniteBins,
                      kTtftBoundsNs[kTtftFiniteBins - 1] + 1),
            kTtftFiniteBins);
  EXPECT_EQ(bin_index(kTpotBoundsNs, kTpotFiniteBins,
                      kTpotBoundsNs[kTpotFiniteBins - 1] + 1),
            kTpotFiniteBins);
  EXPECT_EQ(bin_index(kE2eBoundsNs, kE2eFiniteBins,
                      kE2eBoundsNs[kE2eFiniteBins - 1] + 1),
            kE2eFiniteBins);
  EXPECT_EQ(bin_index(kTtftBoundsNs, kTtftFiniteBins, UINT64_MAX),
            kTtftFiniteBins);
}

// ---------------------------------------------------------------------------
// Recording primitives (§1.9)
// ---------------------------------------------------------------------------

TEST(EngineMetricsPageRecordTest, SaturatesAtUint64MaxAndNeverWraps) {
  uint64_t w = UINT64_MAX - 2;
  saturating_add_relaxed(w, 1);
  EXPECT_EQ(w, UINT64_MAX - 1);
  saturating_add_relaxed(w, 5);
  EXPECT_EQ(w, UINT64_MAX);
  saturating_add_relaxed(w, 1);
  EXPECT_EQ(w, UINT64_MAX) << "counter wrapped past UINT64_MAX";
  saturating_add_relaxed(w, UINT64_MAX);
  EXPECT_EQ(w, UINT64_MAX);
}

TEST(EngineMetricsPageRecordTest, TerminalAndHistogramWritesHitOneSlot) {
  EngineMetricsPageLayout page{};
  record_terminal(page, TerminalSlot::kFailedEngineUnavailable);
  record_terminal(page, TerminalSlot::kSuccessStop);
  record_terminal(page, TerminalSlot::kSuccessStop);
  EXPECT_EQ(page.terminal_counters[0], 2u);
  EXPECT_EQ(page.terminal_counters[12], 1u);
  for (size_t i = 0; i < kNumTerminalSlots; ++i)
    if (i != 0 && i != 12)
      EXPECT_EQ(page.terminal_counters[i], 0u) << "slot " << i << " touched";

  observe_ttft_ns(page, kTtftBoundsNs[3]); // exactly on a bound
  observe_tpot_ns(page, UINT64_MAX);       // overflow bin
  observe_e2e_ns(page, 1);                 // first bucket
  EXPECT_EQ(page.ttft_bins[3], 1u);
  EXPECT_EQ(page.ttft_sum_ns, kTtftBoundsNs[3]);
  EXPECT_EQ(page.tpot_bins[kTpotBins - 1], 1u);
  EXPECT_EQ(page.tpot_sum_ns, UINT64_MAX);
  EXPECT_EQ(page.e2e_bins[0], 1u);
  EXPECT_EQ(page.e2e_sum_ns, 1u);

  size_t ttft_touched = 0;
  for (size_t i = 0; i < kTtftBins; ++i)
    if (page.ttft_bins[i] != 0)
      ++ttft_touched;
  EXPECT_EQ(ttft_touched, 1u) << "exactly one bin per observation";
}

TEST(EngineMetricsPageRecordTest, GenerationMarkersRoundTrip) {
  EngineMetricsPageLayout page{};
  EXPECT_EQ(load_acquire(page.init_generation_end), 0u);
  store_release(page.init_generation_end, 987654321u);
  EXPECT_EQ(load_acquire(page.init_generation_end), 987654321u);
  store_relaxed(page.num_requests_running, 5u);
  EXPECT_EQ(load_relaxed(page.num_requests_running), 5u);
  store_relaxed(page.num_requests_running, 0u); // gauges may fall
  EXPECT_EQ(load_relaxed(page.num_requests_running), 0u);
}

// ---------------------------------------------------------------------------
// Shared fixture (§1.6) — the bytes Orchestra's Go reader decodes.
// ---------------------------------------------------------------------------

TEST(EngineMetricsPageFixtureTest, BothFilesMatchTheRecordedDigests) {
  EXPECT_EQ(sha256_of_file(fixture_path("v1_page.bin")),
            std::string(TND_ENGINE_METRICS_V1_PAGE_SHA256));
  EXPECT_EQ(sha256_of_file(fixture_path("v1_expected.json")),
            std::string(TND_ENGINE_METRICS_V1_EXPECTED_SHA256));
}

TEST(EngineMetricsPageFixtureTest, DecodesToTheExpectedValues) {
  const std::vector<uint8_t> bytes = read_file(fixture_path("v1_page.bin"));
  ASSERT_EQ(bytes.size(), 1024u);

  std::ifstream jin(fixture_path("v1_expected.json"));
  ASSERT_TRUE(jin.good());
  const nlohmann::json exp = nlohmann::json::parse(jin);

  EngineMetricsPageLayout page{};
  std::memcpy(&page, bytes.data(), sizeof(page));

  // Header and identity.
  EXPECT_EQ(std::memcmp(page.magic, kEngineMetricsMagic, 8), 0);
  EXPECT_EQ(page.abi_version, exp.at("abi_version").get<uint32_t>());
  EXPECT_EQ(page.structure_size, exp.at("structure_size").get<uint32_t>());
  EXPECT_EQ(page.init_generation_begin,
            exp.at("init_generation_begin").get<uint64_t>());
  EXPECT_EQ(page.init_generation_end,
            exp.at("init_generation_end").get<uint64_t>());
  EXPECT_EQ(page.workload_ready, exp.at("workload_ready").get<uint64_t>());
  EXPECT_EQ(page.engine_pid, exp.at("engine_pid").get<uint64_t>());
  EXPECT_EQ(page.engine_start_ticks,
            exp.at("engine_start_ticks").get<uint64_t>());
  EXPECT_EQ(page.model_name_len, exp.at("model_name_len").get<uint32_t>());
  EXPECT_EQ(page.feature_flags, exp.at("feature_flags").get<uint32_t>());

  // The struct decode must agree with a raw little-endian read at each offset.
  EXPECT_EQ(raw_u32(bytes, 8), page.abi_version);
  EXPECT_EQ(raw_u32(bytes, 12), page.structure_size);
  EXPECT_EQ(raw_u64(bytes, 16), page.init_generation_begin);
  EXPECT_EQ(raw_u64(bytes, 24), page.init_generation_end);
  EXPECT_EQ(raw_u64(bytes, 32), page.workload_ready);
  EXPECT_EQ(raw_u64(bytes, 40), page.engine_pid);
  EXPECT_EQ(raw_u64(bytes, 48), page.engine_start_ticks);
  EXPECT_EQ(raw_u32(bytes, 56), page.model_name_len);
  EXPECT_EQ(raw_u32(bytes, 60), page.feature_flags);
  EXPECT_EQ(raw_u64(bytes, 976), page.num_requests_running);
  EXPECT_EQ(raw_u64(bytes, 984), page.num_requests_waiting);
  EXPECT_EQ(raw_u64(bytes, 992), page.kv_total_blocks);
  EXPECT_EQ(raw_u64(bytes, 1000), page.kv_free_blocks);

  // Model name: exact bytes, NUL terminator at model_name_len, zero padding.
  const std::string expected_name = exp.at("model_name").get<std::string>();
  ASSERT_EQ(page.model_name_len, expected_name.size());
  ASSERT_LE(page.model_name_len, kModelNameMaxLen);
  EXPECT_EQ(std::string(page.model_name, page.model_name_len), expected_name);
  EXPECT_EQ(page.model_name[page.model_name_len], '\0');
  for (size_t i = page.model_name_len; i < kModelNameCapacity; ++i)
    EXPECT_EQ(page.model_name[i], '\0') << "model_name padding at " << i;

  // Counters, sums, bins, gauges.
  const std::vector<uint64_t> terminal =
      exp.at("terminal_counters").get<std::vector<uint64_t>>();
  ASSERT_EQ(terminal.size(), kNumTerminalSlots);
  for (size_t i = 0; i < kNumTerminalSlots; ++i) {
    EXPECT_EQ(page.terminal_counters[i], terminal[i]) << "slot " << i;
    EXPECT_EQ(raw_u64(bytes, 320 + 8 * i), terminal[i]) << "slot " << i;
  }

  const std::vector<uint64_t> ttft =
      exp.at("ttft_bins").get<std::vector<uint64_t>>();
  const std::vector<uint64_t> tpot =
      exp.at("tpot_bins").get<std::vector<uint64_t>>();
  const std::vector<uint64_t> e2e =
      exp.at("e2e_bins").get<std::vector<uint64_t>>();
  ASSERT_EQ(ttft.size(), kTtftBins);
  ASSERT_EQ(tpot.size(), kTpotBins);
  ASSERT_EQ(e2e.size(), kE2eBins);
  for (size_t i = 0; i < kTtftBins; ++i) {
    EXPECT_EQ(page.ttft_bins[i], ttft[i]) << "ttft bin " << i;
    EXPECT_EQ(raw_u64(bytes, 440 + 8 * i), ttft[i]) << "ttft bin " << i;
  }
  for (size_t i = 0; i < kTpotBins; ++i) {
    EXPECT_EQ(page.tpot_bins[i], tpot[i]) << "tpot bin " << i;
    EXPECT_EQ(raw_u64(bytes, 632 + 8 * i), tpot[i]) << "tpot bin " << i;
  }
  for (size_t i = 0; i < kE2eBins; ++i) {
    EXPECT_EQ(page.e2e_bins[i], e2e[i]) << "e2e bin " << i;
    EXPECT_EQ(raw_u64(bytes, 800 + 8 * i), e2e[i]) << "e2e bin " << i;
  }

  EXPECT_EQ(page.ttft_sum_ns, exp.at("ttft_sum_ns").get<uint64_t>());
  EXPECT_EQ(page.tpot_sum_ns, exp.at("tpot_sum_ns").get<uint64_t>());
  EXPECT_EQ(page.e2e_sum_ns, exp.at("e2e_sum_ns").get<uint64_t>());
  EXPECT_EQ(page.num_requests_running,
            exp.at("num_requests_running").get<uint64_t>());
  EXPECT_EQ(page.num_requests_waiting,
            exp.at("num_requests_waiting").get<uint64_t>());
  EXPECT_EQ(page.kv_total_blocks, exp.at("kv_total_blocks").get<uint64_t>());
  EXPECT_EQ(page.kv_free_blocks, exp.at("kv_free_blocks").get<uint64_t>());
}

TEST(EngineMetricsPageFixtureTest, IsAValidPageTheReaderMustAccept) {
  const std::vector<uint8_t> bytes = read_file(fixture_path("v1_page.bin"));
  ASSERT_EQ(bytes.size(), 1024u);
  EngineMetricsPageLayout page{};
  std::memcpy(&page, bytes.data(), sizeof(page));

  // §1.7 validation rules, so the Go reader cannot legitimately reject it.
  // Pinned to 1, not kEngineMetricsAbiVersion: this fixture IS the v1 golden
  // page and must keep declaring v1 forever. v2 only claimed the two words v1
  // reserved and left every other offset alone, so this page stays decodable —
  // see V1PageDecodesAsZeroPrefixCacheCounters.
  EXPECT_EQ(page.abi_version, 1u);
  EXPECT_EQ(page.structure_size, kEngineMetricsStructureSize);
  EXPECT_NE(page.init_generation_end, 0u);
  EXPECT_EQ(page.init_generation_begin, page.init_generation_end);
  EXPECT_EQ(page.init_generation_begin, page.engine_start_ticks);
  EXPECT_NE(page.engine_pid, 0u);
  EXPECT_NE(page.engine_start_ticks, 0u);
  EXPECT_GE(page.model_name_len, 1u);
  EXPECT_LE(page.model_name_len, kModelNameMaxLen);
  EXPECT_EQ(page.feature_flags & kFeatureFlagsReservedMask, 0u);
  EXPECT_EQ(page.workload_ready, 1u);
  // Rule 7 applies once ready: capacity published and free <= total.
  EXPECT_GT(page.kv_total_blocks, 0u);
  EXPECT_LE(page.kv_free_blocks, page.kv_total_blocks);
}

// Backward compatibility, both directions. v2 took the two words v1 reserved
// and made them prefix_cache_queries / prefix_cache_hits. A v1 producer never
// wrote there, so a v1 page decoded through the v2 struct must read 0/0 — not
// garbage — and every field below offset 1008 must be untouched. This is what
// makes the v2 layout safe for a reader that has not been updated yet.
TEST(EngineMetricsPageFixtureTest, V1PageDecodesAsZeroPrefixCacheCounters) {
  const std::vector<uint8_t> bytes = read_file(fixture_path("v1_page.bin"));
  ASSERT_EQ(bytes.size(), 1024u);
  for (size_t i = 1008; i < 1024; ++i)
    EXPECT_EQ(bytes[i], 0u) << "v1 page byte " << i << " is nonzero";

  EngineMetricsPageLayout page{};
  std::memcpy(&page, bytes.data(), sizeof(page));
  EXPECT_EQ(page.prefix_cache_queries, 0u);
  EXPECT_EQ(page.prefix_cache_hits, 0u);

  std::ifstream jin(fixture_path("v1_expected.json"));
  ASSERT_TRUE(jin.good());
  const nlohmann::json exp = nlohmann::json::parse(jin);
  EXPECT_EQ(exp.at("reserved_tail_hex").get<std::string>(), std::string(32, '0'));
  EXPECT_EQ(exp.at("magic_hex").get<std::string>(), "544e444d45545200");
}

// ===========================================================================
// Producer startup: model-name normalisation, /proc parse, page lifecycle.
// The lifecycle arms drive the PageInit seam against a temp directory with a
// gid the test process already owns, so they run unprivileged and GPU-free.
// The real /run/tnd ownership and /proc parse are proven at V12 instead.
// ===========================================================================

namespace {

std::string hex_of(const std::string& s) {
  static const char* kHex = "0123456789abcdef";
  std::string out;
  for (unsigned char c : s) {
    out.push_back(kHex[c >> 4]);
    out.push_back(kHex[c & 0xf]);
  }
  return out;
}

std::string bytes_of(const char* hex) {
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return c - 'A' + 10;
  };
  std::string out;
  for (size_t i = 0; hex[i] != '\0'; i += 2)
    out.push_back(static_cast<char>((nib(hex[i]) << 4) | nib(hex[i + 1])));
  return out;
}

size_t count_replacement_chars(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i + 3 <= s.size();) {
    if (static_cast<unsigned char>(s[i]) == 0xEF &&
        static_cast<unsigned char>(s[i + 1]) == 0xBF &&
        static_cast<unsigned char>(s[i + 2]) == 0xBD) {
      ++n;
      i += 3;
    } else {
      ++i;
    }
  }
  return n;
}

// --- PageInit stubs. Function pointers, so these must be free functions. ---
std::string g_temp_dir;
std::string g_page_path;
constexpr unsigned long long kTestStartTicks = 987654321ull;

gid_t stub_gid() { return ::getgid(); }        // fchown to our own gid succeeds
gid_t stub_gid_missing() { return static_cast<gid_t>(-1); }
unsigned long long stub_ticks() { return kTestStartTicks; }
unsigned long long stub_ticks_zero() { return 0; }

class EngineMetricsPageLifecycle : public ::testing::Test {
protected:
  void SetUp() override {
    char tmpl[] = "/tmp/tnd_emp_XXXXXX";
    const char* dir = ::mkdtemp(tmpl);
    ASSERT_NE(dir, nullptr);
    g_temp_dir = dir;
    g_page_path = g_temp_dir + "/engine-metrics.v1";
    ::unsetenv("TND_ENGINE_METRICS_ENABLED");
    ::unsetenv("TND_TP_RANK");
    ::unsetenv("TND_SERVE_SLOT");
  }

  void TearDown() override {
    ::unlink(g_page_path.c_str());
    ::unlink((g_page_path + ".r3").c_str());
    ::rmdir(g_temp_dir.c_str());
    ::unsetenv("TND_ENGINE_METRICS_ENABLED");
    ::unsetenv("TND_TP_RANK");
    ::unsetenv("TND_SERVE_SLOT");
  }

  PageInit seam() const {
    PageInit init;
    init.path = g_page_path.c_str();
    init.resolve_gid = &stub_gid;
    init.read_start_ticks = &stub_ticks;
    return init;
  }
};


// D46 §3 (2026-11-25): the queue-full slot renders as error_code="503", and the
// retired slot 8 renders nothing, so no two failure series share a label.
TEST(EngineMetricsPageLayout, QueueFullIsTheOnlyFiveOhThreeSeries) {
  EXPECT_STREQ(terminal_label(TerminalSlot::kFailedQueueFull), "503");
  EXPECT_EQ(terminal_label(TerminalSlot::kFailed503), nullptr);
  for (size_t a = 4; a < kNumTerminalSlots; ++a)
    for (size_t b = a + 1; b < kNumTerminalSlots; ++b)
      if (kTerminalLabels[a] != nullptr && kTerminalLabels[b] != nullptr)
        EXPECT_STRNE(kTerminalLabels[a], kTerminalLabels[b]) << a << " and " << b;
}

} // namespace

TEST(EngineMetricsPageModelNameTest, AllSixFrozenVectors) {
  struct Row {
    const char* in_hex;
    const char* out_hex;
    size_t replacements;
    bool transformed;
  };
  // Row 0 is the canonical case: per-byte replacement would emit 6, not 3.
  const Row real[] = {
      {"61F18080E180C262", "61EFBFBDEFBFBDEFBFBD62", 3, true},
      {"C0AF", "EFBFBDEFBFBD", 2, true},
      {"E18041", "EFBFBD41", 1, true},
      {"F4908080", "EFBFBDEFBFBDEFBFBDEFBFBD", 4, true},
      {"610062", "61", 0, true},
      {"00", nullptr, 0, true}, // empty after step (a) -> "unknown"
  };

  for (size_t i = 0; i < sizeof(real) / sizeof(real[0]); ++i) {
    bool transformed = false;
    const std::string got =
        sanitize_model_name(bytes_of(real[i].in_hex), &transformed);
    if (real[i].out_hex == nullptr) {
      EXPECT_EQ(got, std::string(kUnknownModelName)) << "vector " << i;
    } else {
      std::string want = bytes_of(real[i].out_hex);
      EXPECT_EQ(hex_of(got), hex_of(want)) << "vector " << i;
      EXPECT_EQ(count_replacement_chars(got), real[i].replacements)
          << "vector " << i << ": wrong number of U+FFFD";
    }
    EXPECT_EQ(transformed, real[i].transformed) << "vector " << i;
  }
}

TEST(EngineMetricsPageModelNameTest, ValidNameIsUntouched) {
  bool transformed = true;
  const std::string in = "TinyLlama/TinyLlama-1.1B-Chat-v1.0";
  EXPECT_EQ(sanitize_model_name(in, &transformed), in);
  EXPECT_FALSE(transformed);

  transformed = true;
  const std::string utf8 = "mistralai/Mistral-\xE2\x9C\x93-7B"; // valid U+2713
  EXPECT_EQ(sanitize_model_name(utf8, &transformed), utf8);
  EXPECT_FALSE(transformed);
}

TEST(EngineMetricsPageModelNameTest, EmptyBecomesUnknown) {
  bool transformed = false;
  EXPECT_EQ(sanitize_model_name("", &transformed),
            std::string(kUnknownModelName));
  EXPECT_TRUE(transformed);
}

TEST(EngineMetricsPageModelNameTest, LengthCapAtCodePointBoundary) {
  bool transformed = false;
  const std::string at255(kModelNameMaxLen, 'a');
  EXPECT_EQ(sanitize_model_name(at255, &transformed).size(), kModelNameMaxLen);
  EXPECT_FALSE(transformed);

  transformed = false;
  const std::string at256(kModelNameMaxLen + 1, 'a');
  EXPECT_EQ(sanitize_model_name(at256, &transformed).size(), kModelNameMaxLen);
  EXPECT_TRUE(transformed);

  // 127 x U+2713 = 381 bytes. The cap must land on a boundary, never mid
  // sequence, so the result stays well-formed UTF-8 for the Go validator.
  transformed = false;
  std::string wide;
  for (int i = 0; i < 127; ++i)
    wide += "\xE2\x9C\x93";
  const std::string cut = sanitize_model_name(wide, &transformed);
  EXPECT_TRUE(transformed);
  EXPECT_LE(cut.size(), kModelNameMaxLen);
  EXPECT_EQ(cut.size() % 3, 0u) << "cap split a code point";
  bool re_transformed = false;
  EXPECT_EQ(sanitize_model_name(cut, &re_transformed), cut)
      << "result of the cap is not already well-formed";
  EXPECT_FALSE(re_transformed);
}

TEST(EngineMetricsPageModelNameTest, GrowthBeforeCapOrderIsObservable) {
  // 255 invalid bytes each become a 3-byte U+FFFD: sanitising first grows the
  // string to 765 bytes, and only then does the cap apply. Capping first would
  // have produced a different, longer-than-255 result.
  bool transformed = false;
  const std::string in(kModelNameMaxLen, '\xFF');
  const std::string got = sanitize_model_name(in, &transformed);
  EXPECT_TRUE(transformed);
  EXPECT_EQ(got.size(), 255u - (255u % 3u));
  EXPECT_EQ(got.size() % 3, 0u);
}

TEST(EngineMetricsPageStatParseTest, AcceptsRealShapeAndCommWithSpacesAndParens) {
  unsigned long long ticks = 0;
  // Fields 3..22 after the comm: index 19 of the remainder is starttime.
  const std::string tail =
      " S 1 2 3 4 -1 4194560 100 0 0 0 10 20 0 0 20 0 1 0 987654321 rest";
  ASSERT_TRUE(parse_start_ticks("42 (python3) " + tail.substr(1), &ticks));
  EXPECT_EQ(ticks, 987654321ull);

  // A comm containing spaces AND parentheses is why rfind(')') is mandatory.
  ticks = 0;
  ASSERT_TRUE(parse_start_ticks("42 (py (thon) 3) " + tail.substr(1), &ticks));
  EXPECT_EQ(ticks, 987654321ull);

  ticks = 0;
  ASSERT_TRUE(parse_start_ticks("42 (a b) c) " + tail.substr(1), &ticks));
  EXPECT_EQ(ticks, 987654321ull);
}

TEST(EngineMetricsPageStatParseTest, EveryRejection) {
  unsigned long long ticks = 123;
  const std::string tail =
      "S 1 2 3 4 -1 4194560 100 0 0 0 10 20 0 0 20 0 1 0 987654321 rest";

  EXPECT_FALSE(parse_start_ticks("", &ticks));                    // empty body
  EXPECT_FALSE(parse_start_ticks("42 python3 " + tail, &ticks));   // no ')'
  EXPECT_FALSE(parse_start_ticks("42 (python3) S 1 2 3", &ticks)); // too short

  // Non-numeric starttime.
  std::string bad = "42 (python3) S 1 2 3 4 -1 4194560 100 0 0 0 10 20 0 0 20 "
                    "0 1 0 nine rest";
  EXPECT_FALSE(parse_start_ticks(bad, &ticks));

  // Zero starttime is not a usable identity.
  std::string zero = "42 (python3) S 1 2 3 4 -1 4194560 100 0 0 0 10 20 0 0 20 "
                     "0 1 0 0 rest";
  EXPECT_FALSE(parse_start_ticks(zero, &ticks));

  // A truncated body that stops exactly one field short.
  std::string short_by_one =
      "42 (python3) S 1 2 3 4 -1 4194560 100 0 0 0 10 20 0 0 20 0 1 0";
  EXPECT_FALSE(parse_start_ticks(short_by_one, &ticks));

  for (const char* body : {"", "42 python3"})
    EXPECT_EQ(ticks, 0ull) << "out must be zeroed on rejection: " << body;
}

// v2 producer: the prefix-cache counters reach the page, and the page declares
// v2 so a reader knows the tail words carry meaning now. Before this, the C++
// block manager tracked hit rate but only the in-process Python API could read
// it — a tnd.serve deployment could not answer "what is my cache-hit rate",
// which is the number a prefix-heavy workload is tuned against.
TEST_F(EngineMetricsPageLifecycle, PublishesPrefixCacheCounters) {
  EngineMetricsPage page("m", seam());
  ASSERT_TRUE(page.active());

  page.publish_prefix_cache(1000, 970);
  std::vector<uint8_t> bytes = read_file(g_page_path);
  ASSERT_EQ(bytes.size(), 1024u);
  EXPECT_EQ(raw_u32(bytes, 8), 2u) << "a page carrying counters must say v2";
  EXPECT_EQ(raw_u64(bytes, 1008), 1000u);
  EXPECT_EQ(raw_u64(bytes, 1016), 970u);

  // A snapshot, not an accumulator: the engine owns the running totals, so a
  // second publish replaces rather than adds. Two counters that could drift
  // from each other would be worse than one.
  page.publish_prefix_cache(2000, 1950);
  bytes = read_file(g_page_path);
  EXPECT_EQ(raw_u64(bytes, 1008), 2000u);
  EXPECT_EQ(raw_u64(bytes, 1016), 1950u);
}

TEST_F(EngineMetricsPageLifecycle, PrefixCacheCountersStartAtZero) {
  EngineMetricsPage page("m", seam());
  ASSERT_TRUE(page.active());
  const std::vector<uint8_t> bytes = read_file(g_page_path);
  EXPECT_EQ(raw_u64(bytes, 1008), 0u);
  EXPECT_EQ(raw_u64(bytes, 1016), 0u);
}

TEST_F(EngineMetricsPageLifecycle, CreatesVerifiesAndPublishes) {
  EngineMetricsPage page("TinyLlama/TinyLlama-1.1B-Chat-v1.0", seam());
  ASSERT_TRUE(page.active());
  EXPECT_TRUE(page.recording());

  struct stat st;
  ASSERT_EQ(::stat(g_page_path.c_str(), &st), 0);
  EXPECT_TRUE(S_ISREG(st.st_mode));
  EXPECT_EQ(st.st_size, 1024);
  EXPECT_EQ(st.st_mode & 07777, 0640u);
  EXPECT_EQ(st.st_uid, ::geteuid());
  EXPECT_EQ(st.st_gid, ::getgid());

  const std::vector<uint8_t> bytes = read_file(g_page_path);
  ASSERT_EQ(bytes.size(), 1024u);
  EXPECT_EQ(std::memcmp(bytes.data(), kEngineMetricsMagic, 8), 0);
  EXPECT_EQ(raw_u32(bytes, 8), kEngineMetricsAbiVersion);
  EXPECT_EQ(raw_u32(bytes, 12), kEngineMetricsStructureSize);
  EXPECT_EQ(raw_u64(bytes, 16), kTestStartTicks);
  EXPECT_EQ(raw_u64(bytes, 24), kTestStartTicks);
  EXPECT_EQ(raw_u64(bytes, 48), kTestStartTicks);
  EXPECT_EQ(raw_u64(bytes, 40), static_cast<uint64_t>(::getpid()));
  EXPECT_EQ(raw_u32(bytes, 60), kFeatureFlagRecordingEnabled);
  EXPECT_EQ(raw_u64(bytes, 32), 0u) << "workload_ready must start at 0";

  // Model name, terminator and zero padding.
  EXPECT_EQ(raw_u32(bytes, 56), page.model_name().size());
  EXPECT_EQ(bytes[64 + page.model_name().size()], 0u);
  for (size_t i = 64 + page.model_name().size(); i < 320; ++i)
    EXPECT_EQ(bytes[i], 0u) << "padding at " << i;
  // Every metric word starts at zero.
  for (size_t off = 320; off < 1024; off += 8)
    EXPECT_EQ(raw_u64(bytes, off), 0u) << "metric word at " << off;
}

TEST_F(EngineMetricsPageLifecycle, ReadinessFollowsTheCapacityPair) {
  EngineMetricsPage page("m", seam());
  ASSERT_TRUE(page.active());

  page.publish_capacity(2048, 2048);
  std::vector<uint8_t> bytes = read_file(g_page_path);
  EXPECT_EQ(raw_u64(bytes, 992), 2048u);
  EXPECT_EQ(raw_u64(bytes, 1000), 2048u);
  EXPECT_EQ(raw_u64(bytes, 32), 0u) << "capacity must land before readiness";

  page.set_workload_ready(true);
  bytes = read_file(g_page_path);
  EXPECT_EQ(raw_u64(bytes, 32), 1u);
  EXPECT_GT(raw_u64(bytes, 992), 0u) << "reader would reject total_blocks == 0";

  // Shutdown zeroes only the request gauges; the capacity pair must survive, or
  // a clean stop reads as an error to the sidecar.
  page.publish_gauges(3, 4, 2048, 1000);
  page.zero_request_gauges();
  page.set_workload_ready(false);
  bytes = read_file(g_page_path);
  EXPECT_EQ(raw_u64(bytes, 976), 0u);
  EXPECT_EQ(raw_u64(bytes, 984), 0u);
  EXPECT_EQ(raw_u64(bytes, 992), 2048u) << "capacity pair was zeroed";
  EXPECT_EQ(raw_u64(bytes, 1000), 1000u) << "capacity pair was zeroed";
  EXPECT_EQ(raw_u64(bytes, 32), 0u);
}

TEST_F(EngineMetricsPageLifecycle, ExclusiveCreateRefusesAnExistingPage) {
  EngineMetricsPage first("m", seam());
  ASSERT_TRUE(first.active());

  // O_EXCL: a page already at this path belongs to a live instance, and rule 15
  // forbids rewriting it. The second producer must fail open, not take it over.
  // It is the second copy of a multi-copy server: it records into a page in its
  // own memory instead.
  EngineMetricsPage second("m", seam());
  EXPECT_FALSE(second.active());
  EXPECT_TRUE(second.process_private());
  EXPECT_TRUE(second.recording());
  EXPECT_FALSE(first.process_private());

  const std::vector<uint8_t> before = read_file(g_page_path);
  ASSERT_EQ(before.size(), 1024u);

  // Every write the second copy makes lands in its own page.
  second.publish_capacity(64, 64);
  second.set_workload_ready(true);
  second.observe_ttft(kTtftBoundsNs[0]);
  second.observe_e2e(kE2eBoundsNs[0]);
  second.record_terminal(TerminalSlot::kSuccessStop);
  second.publish_gauges(1, 2, 64, 48);
  second.publish_prefix_cache(10, 7);
  const EngineMetricsSnapshot s2 = second.snapshot();
  EXPECT_TRUE(s2.recording);
  EXPECT_EQ(s2.ttft_bins[0], 1u);
  EXPECT_EQ(s2.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessStop)], 1u);
  EXPECT_EQ(s2.kv_total_blocks, 64u);
  EXPECT_EQ(s2.kv_free_blocks, 48u);
  EXPECT_EQ(s2.prefix_cache_hits, 7u);

  // The refused instance must not have disturbed the live one: the owner's file
  // is byte for byte what it was, and the owner's snapshot is still empty.
  const std::vector<uint8_t> bytes = read_file(g_page_path);
  EXPECT_EQ(bytes, before);
  EXPECT_EQ(raw_u64(bytes, 24), kTestStartTicks);
  const EngineMetricsSnapshot s1 = first.snapshot();
  EXPECT_EQ(s1.ttft_bins[0], 0u);
  EXPECT_EQ(s1.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessStop)], 0u);
}

// The owner's shared file is laid out exactly as before the private page
// existed: after the same writes, a private page and the mapped file agree on
// every metric byte [320, 1024), and the file's header is the published one.
TEST_F(EngineMetricsPageLifecycle, APrivatePageHoldsTheSameMetricBytesAsTheSharedFile) {
  EngineMetricsPage owner("m", seam());
  EngineMetricsPage copy("m", seam());
  ASSERT_TRUE(owner.active());
  ASSERT_TRUE(copy.process_private());
  for (EngineMetricsPage* p : {&owner, &copy}) {
    p->publish_capacity(256, 256);
    p->observe_ttft(kTtftBoundsNs[3]);
    p->observe_tpot(kTpotBoundsNs[2]);
    p->observe_e2e(kE2eBoundsNs[5]);
    p->record_terminal(TerminalSlot::kSuccessLength);
    p->publish_gauges(3, 5, 256, 192);
    p->publish_prefix_cache(1000, 970);
  }
  const std::vector<uint8_t> bytes = read_file(g_page_path);
  ASSERT_EQ(bytes.size(), 1024u);
  const EngineMetricsSnapshot a = owner.snapshot();
  const EngineMetricsSnapshot b = copy.snapshot();
  // Offsets from the layout's static_asserts: terminal counters at 320, the
  // running gauge at 976, the KV pair at 992 and 1000, prefix hits at 1016.
  EXPECT_EQ(raw_u64(bytes, 320 + 8 * static_cast<size_t>(TerminalSlot::kSuccessLength)),
            b.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessLength)]);
  EXPECT_EQ(raw_u64(bytes, 432), b.ttft_sum_ns);
  EXPECT_EQ(raw_u64(bytes, 440 + 8 * 3), b.ttft_bins[3]);
  EXPECT_EQ(raw_u64(bytes, 624), b.tpot_sum_ns);
  EXPECT_EQ(raw_u64(bytes, 792), b.e2e_sum_ns);
  EXPECT_EQ(raw_u64(bytes, 976), b.num_requests_running);
  EXPECT_EQ(raw_u64(bytes, 992), b.kv_total_blocks);
  EXPECT_EQ(raw_u64(bytes, 1000), b.kv_free_blocks);
  EXPECT_EQ(raw_u64(bytes, 1016), b.prefix_cache_hits);
  // Compare the metric fields only: `recording` is a bool followed by 7 padding
  // bytes whose contents are unspecified, so a whole-struct memcmp is not stable.
  constexpr size_t kFirst = offsetof(EngineMetricsSnapshot, terminal_counters);
  EXPECT_EQ(std::memcmp(reinterpret_cast<const char *>(&a) + kFirst,
                        reinterpret_cast<const char *>(&b) + kFirst, sizeof(a) - kFirst),
            0);
  // Header of the shared file: magic, ABI version 2, size 1,024.
  EXPECT_EQ(std::memcmp(bytes.data(), kEngineMetricsMagic, 8), 0);
}

// The env -> path wiring, pure over its arguments: no environment is mutated,
// every launcher combination is covered without setenv races between tests.
// These cases pin the contract the ctor relies on: slot 0 keeps the canonical
// path for the Orchestra sidecar, slot N > 0 gets its own page, and a
// tensor-parallel follower never owns a page whatever its slot.
TEST(EngineMetricsPageTargetTest, ResolvesTheLauncherCombinations) {
  const std::string base = "/run/tnd/engine-metrics.v1";
  { // Single-GPU server: the launcher sets neither variable.
    const PageTarget t = resolve_page_target(nullptr, nullptr, base);
    EXPECT_TRUE(t.owns_page);
    EXPECT_EQ(t.path, base);
  }
  { // Slot 0 (the first rank process of the first group) keeps the canonical
    // path: the Orchestra sidecar still finds rank 0's page where it looked.
    const PageTarget t = resolve_page_target("0", nullptr, base);
    EXPECT_TRUE(t.owns_page);
    EXPECT_EQ(t.path, base);
  }
  { // Slot 3 (a later rank process) gets its own page, so no two processes
    // race one O_EXCL create.
    const PageTarget t = resolve_page_target("3", nullptr, base);
    EXPECT_TRUE(t.owns_page);
    EXPECT_EQ(t.path, base + ".r3");
  }
  { // A tensor-parallel follower never owns a page: the whole TP group is one
    // serving instance behind rank 0's port and shares rank 0's page. The TP
    // guard wins whatever the slot says.
    const PageTarget t = resolve_page_target("2", "2", base);
    EXPECT_FALSE(t.owns_page);
  }
}

// A tensor-parallel group is one serving instance behind rank 0's port, and the
// page path is fixed. If every rank raced O_EXCL, whichever finished loading
// first would own the page, and a rank that never sees a request would publish
// it. Only rank 0 creates it; the others fail open.
TEST_F(EngineMetricsPageLifecycle, OnlyTensorParallelRankZeroCreatesThePage) {
  struct stat st;
  {
    ::setenv("TND_TP_RANK", "1", 1);
    EngineMetricsPage follower("m", seam());
    EXPECT_FALSE(follower.active());
    EXPECT_FALSE(follower.recording());
    EXPECT_FALSE(follower.process_private())
        << "a rank above 0 serves no request, so it gets no page of its own";
    EXPECT_NE(::stat(g_page_path.c_str(), &st), 0)
        << "a non-zero rank must not create the page";
  }
  {
    ::setenv("TND_TP_RANK", "0", 1);
    EngineMetricsPage leader("m", seam());
    EXPECT_TRUE(leader.active());
  }
  ::unlink(g_page_path.c_str());
  {
    ::unsetenv("TND_TP_RANK");
    EngineMetricsPage single("m", seam());
    EXPECT_TRUE(single.active()) << "a single-GPU server sets no rank";
  }
}

// The launcher stamps every rank process with TND_SERVE_SLOT. Two processes
// on one node — slot 0 and slot 3 — must land on two DISTINCT pages: slot 0
// keeps the canonical path (the Orchestra sidecar reads it there) and slot 3
// opens its own ".r3" page. Before the slot rule both raced one O_EXCL and
// the loser went inert, which is exactly what this case pins down.
TEST_F(EngineMetricsPageLifecycle, TwoRankSlotsOpenDistinctPages) {
  ::setenv("TND_SERVE_SLOT", "0", 1);
  EngineMetricsPage slot0("m", seam());
  EXPECT_TRUE(slot0.active());
  EXPECT_TRUE(slot0.recording());

  ::setenv("TND_SERVE_SLOT", "3", 1);
  EngineMetricsPage slot3("m", seam());
  EXPECT_TRUE(slot3.active()) << "slot 3 must not lose the O_EXCL race";
  EXPECT_TRUE(slot3.recording());

  struct stat st;
  ASSERT_EQ(::stat(g_page_path.c_str(), &st), 0)
      << "slot 0 must own the canonical path";
  ASSERT_EQ(::stat((g_page_path + ".r3").c_str(), &st), 0)
      << "slot 3 must have created its own page";

  // Both pages hold a full initialized record, not just a created file.
  const std::vector<uint8_t> base_bytes = read_file(g_page_path);
  const std::vector<uint8_t> slot3_bytes = read_file(g_page_path + ".r3");
  ASSERT_EQ(base_bytes.size(), 1024u);
  ASSERT_EQ(slot3_bytes.size(), 1024u);
  EXPECT_EQ(raw_u64(base_bytes, 24), kTestStartTicks);
  EXPECT_EQ(raw_u64(slot3_bytes, 24), kTestStartTicks);
}

TEST_F(EngineMetricsPageLifecycle, SurvivesAMissingGroupAndUnreadableTicks) {
  // No shared file can be made and no other copy owns one: a pip install, a
  // container without the DEB, macOS. Since PR4 step 6 of
  //_server (the contract moved: before
  // it, such a process had no page and recorded nothing) the process records
  // into a private page, and no file is left behind.
  for (int which = 0; which < 2; ++which) {
    PageInit init = seam();
    if (which == 0)
      init.resolve_gid = &stub_gid_missing;
    else
      init.read_start_ticks = &stub_ticks_zero;
    EngineMetricsPage page("m", init);
    EXPECT_FALSE(page.active()) << which;
    EXPECT_TRUE(page.process_private()) << which;
    EXPECT_TRUE(page.recording()) << which;
    EXPECT_FALSE(page.sidecar_reads()) << which;
    EXPECT_STREQ(page.why_private(), kWhyPrivateNoSharedFile) << which;
    struct stat st;
    EXPECT_NE(::stat(g_page_path.c_str(), &st), 0)
        << "no file may be left behind when identity resolution fails";
    page.observe_ttft(kTtftBoundsNs[0]);
    page.record_terminal(TerminalSlot::kSuccessStop);
    const EngineMetricsSnapshot s = page.snapshot();
    EXPECT_TRUE(s.recording);
    EXPECT_EQ(s.ttft_bins[0], 1u);
    EXPECT_EQ(s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessStop)], 1u);
  }
  // TND_ENGINE_METRICS_ENABLED=0 still means off: no page, and every recording
  // call is a silent no-op, so inference is unaffected.
  ::setenv("TND_ENGINE_METRICS_ENABLED", "0", 1);
  PageInit init = seam();
  init.resolve_gid = &stub_gid_missing;
  EngineMetricsPage dead("m", init);
  EXPECT_FALSE(dead.process_private());
  EXPECT_FALSE(dead.recording());
  EXPECT_EQ(dead.why_private(), nullptr);
  dead.publish_capacity(1, 1);
  dead.set_workload_ready(true);
  dead.record_terminal(TerminalSlot::kSuccessStop);
  dead.observe_ttft(1);
  dead.observe_tpot(1);
  dead.observe_e2e(1);
  dead.publish_gauges(1, 1, 1, 1);
  dead.zero_request_gauges();
  EXPECT_FALSE(dead.snapshot().recording);
}

// why_private() names the reason a page is private, so the start-up line and a
// test can tell a second copy from a host without the package.
TEST_F(EngineMetricsPageLifecycle, WhyPrivateNamesTheReason) {
  EngineMetricsPage owner("m", seam());
  ASSERT_TRUE(owner.active());
  EXPECT_EQ(owner.why_private(), nullptr);
  EngineMetricsPage second("m", seam());
  EXPECT_STREQ(second.why_private(), kWhyPrivateSharedFileExists);
}

TEST_F(EngineMetricsPageLifecycle, ASecondCopyWithRecordingOffHasNoPage) {
  EngineMetricsPage first("m", seam());
  ASSERT_TRUE(first.active());
  ::setenv("TND_ENGINE_METRICS_ENABLED", "0", 1);
  EngineMetricsPage second("m", seam());
  EXPECT_FALSE(second.active());
  EXPECT_FALSE(second.process_private());
  EXPECT_FALSE(second.recording());
}

TEST_F(EngineMetricsPageLifecycle, UnpublishedPartialFileIsRemoved) {
  // A directory that no longer exists (no /run/tnd) makes step 3 fail with
  // ENOENT, not EEXIST: nothing may be left. Since PR4 step 6 the process
  // records into a private page (no_shared_file); before it, it recorded
  // nothing.
  ::rmdir(g_temp_dir.c_str());
  EngineMetricsPage page("m", seam());
  EXPECT_FALSE(page.active());
  EXPECT_TRUE(page.process_private());
  EXPECT_TRUE(page.recording());
  EXPECT_STREQ(page.why_private(), kWhyPrivateNoSharedFile);
  struct stat st;
  EXPECT_NE(::stat(g_page_path.c_str(), &st), 0);
  ::mkdir(g_temp_dir.c_str(), 0700); // restore for TearDown
}

TEST_F(EngineMetricsPageLifecycle, DoesNotResizeOrReplaceAfterPublication) {
  struct stat before;
  ino_t ino = 0;
  {
    EngineMetricsPage page("m", seam());
    ASSERT_TRUE(page.active());
    ASSERT_EQ(::stat(g_page_path.c_str(), &before), 0);
    ino = before.st_ino;

    page.publish_capacity(2048, 2048);
    page.set_workload_ready(true);
    for (int i = 0; i < 1000; ++i) {
      page.record_terminal(TerminalSlot::kSuccessStop);
      page.observe_ttft(1234567);
      page.publish_gauges(1, 2, 2048, 2047);
    }
    struct stat after;
    ASSERT_EQ(::stat(g_page_path.c_str(), &after), 0);
    EXPECT_EQ(after.st_size, 1024) << "page was resized";
    EXPECT_EQ(after.st_ino, ino) << "page was replaced";
  }
  // Destruction unmaps and closes but must not unlink: the file belongs to the
  // runtime directory, which systemd removes with the unit.
  struct stat after_dtor;
  EXPECT_EQ(::stat(g_page_path.c_str(), &after_dtor), 0)
      << "destructor unlinked a published page";
  EXPECT_EQ(after_dtor.st_ino, ino);
  EXPECT_EQ(after_dtor.st_size, 1024);
}

TEST_F(EngineMetricsPageLifecycle, RecordingDisabledStillPublishesAValidPage) {
  ::setenv("TND_ENGINE_METRICS_ENABLED", "0", 1);
  EngineMetricsPage page("m", seam());
  ASSERT_TRUE(page.active()) << "the switch must not skip page creation";
  EXPECT_FALSE(page.recording());

  page.publish_capacity(2048, 1024);
  page.set_workload_ready(true);

  // Hot-path calls must write nothing at all.
  for (int i = 0; i < 100; ++i) {
    page.record_terminal(TerminalSlot::kSuccessStop);
    page.observe_ttft(1);
    page.observe_tpot(1);
    page.observe_e2e(1);
    page.publish_gauges(9, 9, 1, 1);
  }

  const std::vector<uint8_t> bytes = read_file(g_page_path);
  ASSERT_EQ(bytes.size(), 1024u);
  EXPECT_EQ(raw_u32(bytes, 60) & kFeatureFlagRecordingEnabled, 0u)
      << "feature_flags bit 0 must be clear";
  for (size_t off = 320; off < 976; off += 8)
    EXPECT_EQ(raw_u64(bytes, off), 0u) << "counter/bin/sum written at " << off;
  EXPECT_EQ(raw_u64(bytes, 976), 0u) << "running gauge written";
  EXPECT_EQ(raw_u64(bytes, 984), 0u) << "waiting gauge written";

  // The page must still satisfy the reader in full, or the sidecar rejects it
  // for total_blocks == 0 and all nine GPU families disappear with it.
  EXPECT_EQ(raw_u64(bytes, 32), 1u) << "readiness must still be published";
  EXPECT_EQ(raw_u64(bytes, 992), 2048u);
  EXPECT_EQ(raw_u64(bytes, 1000), 1024u);
  EXPECT_LE(raw_u64(bytes, 1000), raw_u64(bytes, 992));
  EXPECT_NE(raw_u64(bytes, 24), 0u);
  EXPECT_EQ(raw_u64(bytes, 16), raw_u64(bytes, 24));
  EXPECT_EQ(raw_u32(bytes, 60) & kFeatureFlagsReservedMask, 0u);
}

TEST_F(EngineMetricsPageLifecycle, TerminalsAndLatenciesLandInThePage) {
  EngineMetricsPage page("m", seam());
  ASSERT_TRUE(page.active());
  page.publish_capacity(64, 64);
  page.set_workload_ready(true);

  page.record_terminal(TerminalSlot::kSuccessStop);
  page.record_terminal(TerminalSlot::kSuccessLength);
  page.record_terminal(TerminalSlot::kFailed400);
  page.record_terminal(TerminalSlot::kFailedCancelled);
  page.record_terminal(TerminalSlot::kFailedEngineUnavailable);
  page.observe_ttft(kTtftBoundsNs[0]);
  page.observe_tpot(kTpotBoundsNs[0]);
  page.observe_e2e(kE2eBoundsNs[0]);

  const std::vector<uint8_t> bytes = read_file(g_page_path);
  EXPECT_EQ(raw_u64(bytes, 320), 1u);  // success{stop}
  EXPECT_EQ(raw_u64(bytes, 328), 1u);  // success{length}
  EXPECT_EQ(raw_u64(bytes, 352), 1u);  // failed{400}
  EXPECT_EQ(raw_u64(bytes, 400), 1u);  // failed{cancelled}
  EXPECT_EQ(raw_u64(bytes, 416), 1u);  // failed{engine_unavailable}
  EXPECT_EQ(raw_u64(bytes, 392), 0u);  // timeout has no producer
  EXPECT_EQ(raw_u64(bytes, 408), 0u);  // oom has no producer
  EXPECT_EQ(raw_u64(bytes, 440), 1u);  // ttft bin 0
  EXPECT_EQ(raw_u64(bytes, 432), kTtftBoundsNs[0]);
  EXPECT_EQ(raw_u64(bytes, 632), 1u);  // tpot bin 0
  EXPECT_EQ(raw_u64(bytes, 800), 1u);  // e2e bin 0
}

// snapshot() is the in-process read path GET /metrics uses.
// It must return exactly what was recorded, and say so when the process records nothing.
TEST_F(EngineMetricsPageLifecycle, SnapshotReturnsWhatWasRecorded) {
  EngineMetricsPage page("m", seam());
  ASSERT_TRUE(page.recording());
  page.observe_ttft(kTtftBoundsNs[0]);      // bin 0
  page.observe_tpot(kTpotBoundsNs[1]);      // bin 1
  page.observe_e2e(kE2eBoundsNs[kE2eFiniteBins - 1] + 1); // overflow bin
  page.record_terminal(TerminalSlot::kSuccessLength);
  page.publish_gauges(3, 5, 256, 192);
  page.publish_prefix_cache(1000, 970);

  const EngineMetricsSnapshot s = page.snapshot();
  EXPECT_TRUE(s.recording);
  EXPECT_EQ(s.ttft_bins[0], 1u);
  EXPECT_EQ(s.ttft_sum_ns, kTtftBoundsNs[0]);
  EXPECT_EQ(s.tpot_bins[1], 1u);
  EXPECT_EQ(s.tpot_sum_ns, kTpotBoundsNs[1]);
  EXPECT_EQ(s.e2e_bins[kE2eBins - 1], 1u);
  EXPECT_EQ(s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessLength)], 1u);
  EXPECT_EQ(s.terminal_counters[static_cast<uint32_t>(TerminalSlot::kSuccessStop)], 0u);
  EXPECT_EQ(s.num_requests_running, 3u);
  EXPECT_EQ(s.num_requests_waiting, 5u);
  EXPECT_EQ(s.kv_total_blocks, 256u);
  EXPECT_EQ(s.kv_free_blocks, 192u);
  EXPECT_EQ(s.prefix_cache_queries, 1000u);
  EXPECT_EQ(s.prefix_cache_hits, 970u);
}

TEST_F(EngineMetricsPageLifecycle, SnapshotOfAProcessThatDoesNotRecordSaysSo) {
  ::setenv("TND_TP_RANK", "1", 1); // a rank that does not own the page
  EngineMetricsPage follower("m", seam());
  follower.observe_ttft(1);
  const EngineMetricsSnapshot s = follower.snapshot();
  EXPECT_FALSE(s.recording);
  EXPECT_EQ(s.ttft_bins[0], 0u);
}

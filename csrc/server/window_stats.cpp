#include "csrc/server/window_stats.h"

#include <algorithm>
#include <cmath>

namespace tnd {
namespace server {

uint64_t ctx_bin_upper(size_t i) {
  return i < kCtxFiniteBins ? (kCtxBinBase << i) : 0;
}

uint64_t first_block_key(const int32_t *tokens, size_t n) {
  uint64_t h = 1469598103934665603ull; // FNV-1a offset basis
  const size_t m = std::min(n, kFirstBlockTokens);
  for (size_t i = 0; i < m; ++i) {
    h ^= static_cast<uint32_t>(tokens[i]);
    h *= 1099511628211ull; // FNV-1a prime
  }
  return h;
}

namespace {

size_t ctx_bin_of(uint64_t tokens) {
  for (size_t i = 0; i < kCtxFiniteBins; ++i)
    if (tokens <= (kCtxBinBase << i))
      return i;
  return kCtxBins - 1;
}

// splitmix64 finaliser: spreads the key's bits so the register index and the leading-zero run are
// independent, whatever the key's own structure.
uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// Number of leading zeros of `w` (64 when w == 0).
unsigned clz64(uint64_t w) {
  if (w == 0)
    return 64;
  unsigned n = 0;
  while (!(w & (uint64_t{1} << 63))) {
    w <<= 1;
    ++n;
  }
  return n;
}

} // namespace

uint64_t ctx_quantile_upper(const WindowSnapshot &s, double q) {
  uint64_t total = 0;
  for (uint64_t b : s.ctx_bins)
    total += b;
  if (total == 0 || !(q > 0.0))
    return 0;
  if (q > 1.0)
    q = 1.0;
  // Smallest bin whose running count reaches ceil(q * total).
  const double want = q * static_cast<double>(total);
  uint64_t need = static_cast<uint64_t>(want);
  if (static_cast<double>(need) < want)
    ++need;
  if (need == 0)
    need = 1;
  uint64_t run = 0;
  for (size_t i = 0; i < kCtxBins; ++i) {
    run += s.ctx_bins[i];
    if (run >= need)
      return ctx_bin_upper(i);
  }
  return 0;
}

void WindowStats::record_success(uint64_t input_tokens, int64_t cached_tokens,
                                 uint64_t output_tokens,
                                 uint64_t first_block_key) {
  uint64_t cached = cached_tokens < 0 ? 0 : static_cast<uint64_t>(cached_tokens);
  if (cached > input_tokens)
    cached = input_tokens;
  constexpr auto r = std::memory_order_relaxed;
  requests_ok_.fetch_add(1, r);
  epoch_requests_.fetch_add(1, r);
  input_tokens_.fetch_add(input_tokens, r);
  cached_tokens_.fetch_add(cached, r);
  output_tokens_.fetch_add(output_tokens, r);
  ctx_bins_[ctx_bin_of(input_tokens)].fetch_add(1, r);

  // HyperLogLog: the top kHllBits bits pick a register; the register keeps the longest run of
  // leading zeros seen in the remaining bits, plus one. A byte compare-exchange loop, raised only
  // when the new value is larger, so a repeated key costs one load.
  const uint64_t h = mix(first_block_key);
  const size_t idx = static_cast<size_t>(h >> (64 - kHllBits));
  const uint64_t rest = (h << kHllBits) | (uint64_t{1} << (kHllBits - 1)); // sentinel bounds the run
  const uint8_t rho = static_cast<uint8_t>(clz64(rest) + 1);
  uint8_t cur = hll_[idx].load(r);
  while (cur < rho && !hll_[idx].compare_exchange_weak(cur, rho, r, r)) {
  }
}

void WindowStats::record_failure() {
  requests_failed_.fetch_add(1, std::memory_order_relaxed);
}

WindowSnapshot WindowStats::snapshot() const {
  constexpr auto r = std::memory_order_relaxed;
  WindowSnapshot s;
  s.requests_ok = requests_ok_.load(r);
  s.requests_failed = requests_failed_.load(r);
  s.input_tokens = input_tokens_.load(r);
  s.cached_tokens = cached_tokens_.load(r);
  s.output_tokens = output_tokens_.load(r);
  for (size_t i = 0; i < kCtxBins; ++i)
    s.ctx_bins[i] = ctx_bins_[i].load(r);
  s.epoch_id = epoch_id_.load(r);
  s.epoch_requests = epoch_requests_.load(r);

  // HyperLogLog estimate with the small-range (linear counting) correction.
  const double m = static_cast<double>(kHllRegisters);
  double sum = 0.0;
  size_t zeros = 0;
  for (size_t i = 0; i < kHllRegisters; ++i) {
    const uint8_t v = hll_[i].load(r);
    sum += std::ldexp(1.0, -static_cast<int>(v));
    if (v == 0)
      ++zeros;
  }
  const double alpha = 0.7213 / (1.0 + 1.079 / m);
  double est = alpha * m * m / sum;
  if (est <= 2.5 * m && zeros > 0)
    est = m * std::log(m / static_cast<double>(zeros));
  s.distinct_first_blocks = est < 0.5 ? 0 : static_cast<uint64_t>(est + 0.5);
  return s;
}

void WindowStats::new_epoch() {
  constexpr auto r = std::memory_order_relaxed;
  for (auto &reg : hll_)
    reg.store(0, r);
  epoch_requests_.store(0, r);
  epoch_id_.fetch_add(1, r);
}

} // namespace server
} // namespace tnd

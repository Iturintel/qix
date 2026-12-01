// lockstep_route.cpp — see lockstep_route.h.

#include "csrc/distributed/lockstep_route.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace tnd {

bool lockstep_route_open(const LockstepShape &s) {
  return s.has_prefill && s.tokens > 0 &&
         s.multi_rows + (s.has_single ? 1 : 0) >= 2;
}

uint8_t lockstep_static_route(const LockstepShape &s, int32_t static_max_tokens) {
  if (!lockstep_route_open(s))
    return kLockstepRouteNone;
  return s.tokens > static_max_tokens ? kLockstepRouteRagged : kLockstepRoutePerKind;
}

LockstepRoutePrice::LockstepRoutePrice(int32_t static_max_tokens)
    : static_max_(static_max_tokens) {}

void LockstepRoutePrice::features(const LockstepShape &s, uint8_t route,
                                  double x[kTerms]) {
  for (int j = 0; j < kTerms; ++j)
    x[j] = 0.0;
  const double T = static_cast<double>(std::max(0, s.tokens)) / 1024.0;
  if (route == kLockstepRouteRagged) {
    x[5] = T;
    x[6] = 1.0;
    return;
  }
  const int32_t m = std::max(0, s.multi_rows);
  const int32_t c = std::min(std::max(0, s.context_rows), m);
  x[0] = 1.0;
  x[1] = c;
  x[2] = m - c;
  x[3] = s.has_single ? 1.0 : 0.0;
  x[4] = std::max(m - 1, 0) * T;
  x[5] = T;
}

bool LockstepRoutePrice::ready_locked() const {
  return c_.samples_per_kind >= kMinSamples && c_.samples_ragged >= kMinSamples;
}

double LockstepRoutePrice::dot_locked(const double x[kTerms]) const {
  double y = 0.0;
  for (int j = 0; j < kTerms; ++j)
    y += w_[j] * x[j];
  return y;
}

// Non-negative least squares on the normal equations, by coordinate descent
// (each step minimises the quadratic along one weight, clamped at 0). Converges
// for a positive semi-definite G; a 1e-9 ridge keeps a term with no spread from
// drifting. Warm-started from the last weights: a new sample moves them little.
void LockstepRoutePrice::solve_locked(const double Gin[kTerms][kTerms],
                                      const double hin[kTerms]) {
  double G[kTerms][kTerms], h[kTerms];
  double diag = 0.0;
  for (int i = 0; i < kTerms; ++i) {
    h[i] = hin[i];
    for (int j = 0; j < kTerms; ++j)
      G[i][j] = Gin[i][j];
    diag = std::max(diag, G[i][i]);
  }
  const double ridge = 1e-9 * std::max(1.0, diag);
  for (int i = 0; i < kTerms; ++i)
    if (G[i][i] > 0.0)
      G[i][i] += ridge;
  for (int sweep = 0; sweep < 4000; ++sweep) {
    double moved = 0.0, size = 0.0;
    for (int j = 0; j < kTerms; ++j) {
      if (G[j][j] <= 0.0)
        continue;  // a term no kept sample touches keeps its weight
      double r = h[j];
      for (int k = 0; k < kTerms; ++k)
        r -= G[j][k] * w_[k];
      const double nw = std::max(0.0, w_[j] + r / G[j][j]);
      moved = std::max(moved, std::fabs(nw - w_[j]));
      w_[j] = nw;
      size = std::max(size, nw);
    }
    if (moved <= 1e-10 * (1.0 + size))
      break;
  }
}

void LockstepRoutePrice::refit_locked() {
  for (int pass = 0; pass < 4; ++pass) {
    double G[kTerms][kTerms] = {}, h[kTerms] = {};
    for (int k = 0; k < 2; ++k) {
      const int64_t n = std::min(ring_n_[k], kWindow);
      for (int64_t i = 0; i < n; ++i) {
        const Sample &sm = ring_[k][i];
        if (!sm.kept)
          continue;
        const double age = static_cast<double>(std::max<int64_t>(0, c_.open_rounds - sm.round));
        const double wt = std::pow(kDecay, age);
        for (int a = 0; a < kTerms; ++a) {
          h[a] += wt * sm.x[a] * sm.ms;
          for (int b = 0; b < kTerms; ++b)
            G[a][b] += wt * sm.x[a] * sm.x[b];
        }
      }
    }
    solve_locked(G, h);
    // Re-judge every sample against this fit: a step far above its own price (a
    // first-call compile, a peer's stall) is left out, wherever in the window it
    // is and whether or not the price was ready when it arrived.
    bool changed = false;
    int64_t out = 0;
    for (int k = 0; k < 2; ++k) {
      const int64_t n = std::min(ring_n_[k], kWindow);
      for (int64_t i = 0; i < n; ++i) {
        Sample &sm = ring_[k][i];
        const double pred = dot_locked(sm.x);
        const bool keep = !(pred > 0.0 && sm.ms > kOutlier * pred);
        if (keep != sm.kept) {
          sm.kept = keep;
          changed = true;
        }
        if (!keep)
          ++out;
      }
    }
    c_.outliers = out;
    if (!changed)
      return;
  }
}

uint8_t LockstepRoutePrice::choose(const LockstepShape &s) {
  const uint8_t st = lockstep_static_route(s, static_max_);
  if (st == kLockstepRouteNone)
    return kLockstepRouteNone;
  std::lock_guard<std::mutex> lk(mu_);
  ++c_.open_rounds;
  auto answer = [this](uint8_t r) {
    last_answer_[r == kLockstepRouteRagged ? 1 : 0] = c_.open_rounds;
    if (r == kLockstepRouteRagged)
      ++c_.ragged_rounds;
    return r;
  };
  if (!ready_locked()) {
    // THE PROBE. The token rule sends a round ragged only past static_max_, so
    // a workload whose rounds stay narrow never prices the ragged route. A round
    // with 2+ eager context forwards is where the per-kind route is dearest, so
    // that is where the ragged route is measured, at most kMaxProbes times.
    if (st == kLockstepRoutePerKind && c_.samples_ragged < kMinSamples &&
        c_.probe_rounds < kMaxProbes && s.context_rows >= kProbeContextRows) {
      ++c_.probe_rounds;
      return answer(kLockstepRouteRagged);
    }
    ++c_.static_rounds;
    return answer(st);
  }
  ++c_.priced_rounds;
  double xp[kTerms], xr[kTerms];
  features(s, kLockstepRoutePerKind, xp);
  features(s, kLockstepRouteRagged, xr);
  const double pk = dot_locked(xp), rg = dot_locked(xr);
  uint8_t out = st;
  // A near-tie keeps the static answer: the margin is toward the old rule.
  if (st == kLockstepRoutePerKind && rg < (1.0 - kMargin) * pk)
    out = kLockstepRouteRagged;
  else if (st == kLockstepRouteRagged && pk < (1.0 - kMargin) * rg)
    out = kLockstepRoutePerKind;
  if (out != st)
    ++c_.flipped_rounds;
  // THE RE-PROBE: the other route has not been answered for kWindow open rounds,
  // so its price rests on old samples. Answer it once; its new sample refits.
  const uint8_t other =
      out == kLockstepRouteRagged ? kLockstepRoutePerKind : kLockstepRouteRagged;
  if (c_.open_rounds - last_answer_[other == kLockstepRouteRagged ? 1 : 0] >= kWindow) {
    ++c_.reprobe_rounds;
    out = other;
  }
  return answer(out);
}

LockstepPrice LockstepRoutePrice::price(const LockstepShape &s) const {
  LockstepPrice p;
  double xp[kTerms], xr[kTerms];
  features(s, kLockstepRoutePerKind, xp);
  features(s, kLockstepRouteRagged, xr);
  std::lock_guard<std::mutex> lk(mu_);
  p.priced = ready_locked();
  p.per_kind_ms = dot_locked(xp);
  p.ragged_ms = dot_locked(xr);
  return p;
}

bool LockstepRoutePrice::observe(const LockstepShape &s, uint8_t route, double ms) {
  if ((route != kLockstepRoutePerKind && route != kLockstepRouteRagged) ||
      !lockstep_route_open(s) || !std::isfinite(ms) || ms <= 0.0)
    return false;
  std::lock_guard<std::mutex> lk(mu_);
  const bool was_ready = ready_locked();
  const int k = route == kLockstepRouteRagged ? 1 : 0;
  Sample &sm = ring_[k][ring_n_[k] % kWindow];
  features(s, route, sm.x);
  sm.ms = ms;
  sm.round = c_.open_rounds;
  sm.kept = true;
  ++ring_n_[k];
  if (k == 1)
    ++c_.samples_ragged;
  else
    ++c_.samples_per_kind;
  refit_locked();
  return !was_ready && ready_locked();
}

LockstepRoutePrice::Counters LockstepRoutePrice::counters() const {
  std::lock_guard<std::mutex> lk(mu_);
  return c_;
}

bool LockstepRoutePrice::priced() const {
  std::lock_guard<std::mutex> lk(mu_);
  return ready_locked();
}

std::string LockstepRoutePrice::summary() const {
  std::lock_guard<std::mutex> lk(mu_);
  char buf[768];
  std::snprintf(
      buf, sizeof(buf),
      "EP lockstep route: %lld open rounds -- %lld by the token rule (ragged above "
      "%d tokens), %lld ragged probes, %lld priced (%lld overruled the token "
      "rule), %lld re-probes of a stale route; %lld ragged in all; samples "
      "per-kind %lld, ragged %lld, outliers left out of the fit %lld; weights ms: "
      "per-kind fixed %.1f, context forward %.1f, other forward %.1f, 1-token "
      "forward %.1f, extra pad %.3f/1k rows, token %.3f/1k, ragged fixed %.1f",
      static_cast<long long>(c_.open_rounds), static_cast<long long>(c_.static_rounds),
      static_max_, static_cast<long long>(c_.probe_rounds),
      static_cast<long long>(c_.priced_rounds), static_cast<long long>(c_.flipped_rounds),
      static_cast<long long>(c_.reprobe_rounds), static_cast<long long>(c_.ragged_rounds),
      static_cast<long long>(c_.samples_per_kind), static_cast<long long>(c_.samples_ragged),
      static_cast<long long>(c_.outliers), w_[0], w_[1], w_[2], w_[3], w_[4], w_[5], w_[6]);
  return buf;
}

}  // namespace tnd

#pragma once

// lockstep_route.h — the route of a DeepSeek-V4 convoy step, chosen by measured price.
//
// Under expert parallelism (EP) every rank runs every step together (the convoy,
// convoy_coordinator.h). A step on which some rank prefills can run two ways on
// every rank (python/tnd/models/deepseek_v4_runner.py):
//
//   * PER-KIND (`_forward_paged_lockstep`): one forward per multi-token row
//     (`group_multi_rows` of them, dummies on ranks with fewer), then one for the
//     1-token rows. Each MoE layer waits for every rank, so the step costs the sum
//     over forwards of the slowest rank. A context row (first position past 0)
//     runs as its own eager forward: ~123 ms of host time each on a B300.
//   * RAGGED (`_lockstep_ragged`): one forward over every row of the rank.
//
// Before this, every rank took the ragged route only above a token count
// (`lockstep_ragged_max_step_tokens`, 16,384 on B300). On 4x B300 (q_mt4,
// 2026-11-23) steps with 9-16 context rows per rank at 2.5k-11k tokens ran
// per-kind for 1.19-1.85 s each; ragged steps with more rows and a 16k chunk took
// 234-374 ms (4x B300 EP4 node measurement).
//
// LockstepRoutePrice prices both routes from rank 0's own timed convoy steps and
// answers each round inside the coordinator, so every rank reads one route (wire
// v7, response flags bits 5-6). Host-only, no torch, no CUDA.
//
// THE MODEL. Features of a round (T in units of 1,024 tokens, m = group multi
// rows, c = group context rows, s = group has a 1-token row):
//
//   term  per-kind     ragged   stands for
//   0     1            0        the per-kind step's fixed cost
//   1     c            0        one eager context-row forward
//   2     m - c        0        one other multi-token forward (fresh row, dummy)
//   3     s            0        the 1-token forward
//   4     (m - 1) * T  0        the padded exchange of each extra forward
//   5     T            T        one pass of T tokens (SHARED by both routes)
//   6     0            1        the ragged step's fixed cost
//
// price = w . x, w >= 0, fitted by non-negative least squares over both routes'
// samples. Term 5 is the one term both share: per-kind samples at any T price
// the ragged route at a T it has not run.
//
// THE CHOICE (choose). A closed round (no prefill, or one forward on the
// per-kind route) answers kLockstepRouteNone. Until both routes have kMinSamples
// samples the static rule decides (T_group > static_max_tokens -> ragged), except
// the probe: while ragged has fewer than kMinSamples samples, an open round with 2
// or more context forwards whose static answer is per-kind runs ragged, so a
// workload that never passes the token count still prices the ragged route. After
// that the cheaper price, with a kMargin margin toward the static answer.
//
// THE SAMPLES (2026-11-24, EP turn-1 decode A/B). Each route keeps
// its last kWindow samples. Every observe refits from them: a sample above
// kOutlier x the fit's own price of it is left out, and the fit is redone without
// it. A sample's weight is kDecay^(open rounds since it ran), so a route that has
// not run for a while weighs its old samples less than a new one. Before this, the
// price kept decayed sums and judged outliers only after both routes were priced.
// On 4x B300 (q_mt4, 2026-11-24, run b3t p2) the first ragged step paid a 19 s
// Triton compile (_compressor_feed_kernel, step 1250, every rank) before the price
// was ready. That one 23 s sample of 18 put the ragged fixed cost at 1,002 ms. The
// price then sent every turn-1 prompt step per-kind (866 priced rounds, 460 of
// them against the token rule) and never ran ragged again, so the sample never
// left. Turn-1 prompt steps ran per-kind at 450-700 ms of GPU time for ~16k tokens;
// ragged steps of the same size had run in 208 ms (host p50) / 336 ms (GPU p50).
//
// THE RE-PROBE. Once priced, a route the price has not answered for kWindow open
// rounds is answered once, so a stale price is measured again rather than kept.

#include <cstdint>
#include <mutex>
#include <string>

namespace tnd {

// The route codes on the convoy wire (ConvoyState::lockstep_route).
constexpr uint8_t kLockstepRouteNone = 0;     // no answer: each rank keeps its static rule
constexpr uint8_t kLockstepRoutePerKind = 1;  // one forward per multi-token row + one 1-token forward
constexpr uint8_t kLockstepRouteRagged = 2;   // one forward over every row

// One convoy round as the route sees it. Group-identical: rank 0 computes it.
struct LockstepShape {
  int32_t tokens = 0;        // T_group
  int32_t multi_rows = 0;    // group_multi_rows: max over ranks of multi-token forwards
  int32_t context_rows = 0;  // group_context_rows: max over ranks of context forwards
  bool has_single = false;   // some rank has a 1-token row
  bool has_prefill = false;  // some rank prefills
};

// Can this round go either way? Some rank prefills and the per-kind route would
// run two forwards or more (python: `lockstep_ragged_wanted`'s first clauses).
bool lockstep_route_open(const LockstepShape &s);

// The token rule the price replaces: ragged above `static_max_tokens`.
// kLockstepRouteNone for a closed round.
uint8_t lockstep_static_route(const LockstepShape &s, int32_t static_max_tokens);

struct LockstepPrice {
  bool priced = false;      // both routes have kMinSamples samples
  double per_kind_ms = 0.0;
  double ragged_ms = 0.0;
};

class LockstepRoutePrice {
public:
  static constexpr int kTerms = 7;
  static constexpr int64_t kMinSamples = 8;   // per route, before the price decides
  static constexpr int64_t kMaxProbes = 8;    // ragged probes per start (see choose)
  static constexpr int32_t kProbeContextRows = 2;  // a probe round runs 2+ context forwards
  static constexpr double kMargin = 0.03;     // toward the static answer
  static constexpr double kDecay = 0.98;      // per open round since the sample ran
  static constexpr double kOutlier = 4.0;     // a sample above 4x its fitted price is left out
  // Samples kept per route; also the open rounds after which an unanswered route
  // is re-probed. 0.98^64 = 0.27: the window holds the samples that still weigh.
  static constexpr int64_t kWindow = 64;

  explicit LockstepRoutePrice(int32_t static_max_tokens);

  // The route of one round. Thread-safe (the coordinator's acceptor thread).
  uint8_t choose(const LockstepShape &s);
  // Both routes' prices of one round under the current fit. Thread-safe.
  LockstepPrice price(const LockstepShape &s) const;
  // One timed step: the round, the route it ran, its ms. Thread-safe (rank 0's
  // driver thread). A route other than per-kind or ragged, a closed round or a
  // non-finite / non-positive ms is ignored. Returns true on the one sample that
  // made the price decide for the first time (the caller logs it).
  bool observe(const LockstepShape &s, uint8_t route, double ms);

  // The features of a round on `route` (kLockstepRoutePerKind or kLockstepRouteRagged).
  static void features(const LockstepShape &s, uint8_t route, double x[kTerms]);

  struct Counters {
    int64_t open_rounds = 0;
    int64_t static_rounds = 0;   // decided by the token rule (no price yet)
    int64_t probe_rounds = 0;    // ragged to measure it (see choose)
    int64_t priced_rounds = 0;   // decided by the price
    int64_t ragged_rounds = 0;   // answered ragged, any reason
    int64_t flipped_rounds = 0;  // the price overruled the token rule
    int64_t samples_per_kind = 0;
    int64_t samples_ragged = 0;
    int64_t outliers = 0;        // samples the current fit leaves out (kOutlier)
    int64_t reprobe_rounds = 0;  // a stale route answered once (see the re-probe)
  };
  Counters counters() const;
  bool priced() const;
  int32_t static_max_tokens() const { return static_max_; }
  // One line: counters and weights ("EP lockstep route: ...").
  std::string summary() const;

private:
  struct Sample {
    double x[kTerms] = {};
    double ms = 0.0;
    int64_t round = 0;   // c_.open_rounds when it was observed
    bool kept = true;    // in the current fit (not an outlier)
  };
  bool ready_locked() const;
  double dot_locked(const double x[kTerms]) const;
  // Fit w_ from the kept samples (weighted NNLS), then re-judge every sample
  // against the new fit; repeat while the kept set changes (at most 4 fits).
  void refit_locked();
  void solve_locked(const double G[kTerms][kTerms], const double h[kTerms]);

  const int32_t static_max_;
  mutable std::mutex mu_;
  // The last kWindow samples per route ([0] per-kind, [1] ragged), a ring.
  Sample ring_[2][kWindow];
  int64_t ring_n_[2] = {0, 0};      // samples ever pushed (ring index = n % kWindow)
  int64_t last_answer_[2] = {0, 0};  // c_.open_rounds when choose last answered the route
  double w_[kTerms] = {};
  Counters c_;
};

}  // namespace tnd

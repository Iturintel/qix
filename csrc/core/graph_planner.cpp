#include "csrc/core/graph_planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace tnd {
namespace graphs {

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr int kCostWords = 2;                    // rho, E0 | Fe, a
constexpr int kRowWords = kMaxSlots / 4;         // 64 x uint16 slot rows
constexpr int kFamWords = kCostWords + kRowWords;

inline int32_t ceil_div(int32_t a, int32_t b) { return (a + b - 1) / b; }

inline uint64_t pack2(float a, float b) {
  uint64_t w;
  float v[2] = {a, b};
  std::memcpy(&w, v, sizeof w);
  return w;
}

// max(E0, Fe + a n) from {rho, E0, Fe, a}; kInf when neither part is known.
inline float eager_line(const float* c, int64_t n) {
  float v = -1.f;
  if (!std::isnan(c[1])) v = c[1];
  if (!std::isnan(c[2]) && !std::isnan(c[3])) v = std::max(v, c[2] + c[3] * static_cast<float>(n));
  return v < 0.f ? detail::kInf : v;
}

// More than 5 % apart (both unknown is no move; one unknown is).
inline bool moved(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) != std::isnan(b);
  return std::fabs(a - b) > 0.05f * std::max(std::fabs(a), std::fabs(b));
}

// A clean sample outside [price / kBand, price * kBand] is not a measurement of
// that route (1xB300 2026-10-17: decode replays priced 15-25 ms read 80-100 ms
// a few times per cell, an eager decode priced 84.6 ms read 942.7 ms). After
// kOutlierRun of them in a row the cost has moved, and the fit takes them.
constexpr float kBand = 3.f;
constexpr uint32_t kOutlierRun = 8;

// An explore names the option it wants tested (code + 1). Only a step whose
// entry offers that option as its alternative takes it: the evidence was about
// that option. 1xB300 2026-10-17 (pl4): two n=16 replays of a 32-row cover were
// dearer than the padded 16 (`rec_up`), and the next step -- an entry whose
// alternative was eager -- ran an 83-90 ms eager decode instead of a 15 ms replay.
inline bool take_explore(std::atomic<uint8_t>& x, const PlanEntry& e) {
  uint8_t want = x.load(std::memory_order_relaxed);
  if (want == 0 || e.alt == e.route || want != e.alt + 1) return false;
  return x.compare_exchange_strong(want, 0, std::memory_order_relaxed);
}

}  // namespace

// ---------------------------------------------------------------------------
// detail: the arithmetic
// ---------------------------------------------------------------------------
namespace detail {

float interp(const std::map<int32_t, float>& known, int32_t x) {
  if (known.empty()) return 0.f;
  if (known.size() == 1) return known.begin()->second;
  auto hi = known.lower_bound(x);
  if (hi != known.end() && hi->first == x) return hi->second;
  std::map<int32_t, float>::const_iterator lo;
  if (hi == known.begin()) {
    lo = hi;
    hi = std::next(lo);
  } else if (hi == known.end()) {
    hi = std::prev(known.end());
    lo = std::prev(hi);
  } else {
    lo = std::prev(hi);
  }
  return lo->second + (hi->second - lo->second) * static_cast<float>(x - lo->first) /
                          static_cast<float>(hi->first - lo->first);
}

void build_entries(const BuildInput& in, std::vector<PlanEntry>& out) {
  const int32_t R = std::max(1, in.units);
  const int32_t q = std::max(1, in.quantum);
  PlanEntry blank{};
  blank.route = kEager;
  blank.rec_up = kNone;
  blank.alt = kEager;
  std::memset(blank.rec, kNone, sizeof blank.rec);
  out.assign(static_cast<size_t>(R) + 1, blank);

  // live slots, rows ascending (ties broken by slot id): the order rec_up and the
  // DP's tie-breaking read
  struct S { int slot; int32_t rows, ub; double D; };
  std::vector<S> live;
  for (size_t s = 0; s < in.rows.size(); ++s)
    if (in.rows[s] > 0)
      live.push_back({static_cast<int>(s), in.rows[s], ceil_div(in.rows[s], q),
                      static_cast<double>(in.D[s])});
  std::sort(live.begin(), live.end(), [](const S& a, const S& b) {
    return a.rows != b.rows ? a.rows < b.rows : a.slot < b.slot;
  });
  const int K = static_cast<int>(live.size());
  const int P = in.split_ok ? kMaxPieces : 1;
  constexpr double INF = 1e300;

  // best[j][u]: least sum of D over exactly j pieces covering u units
  std::vector<double> best(static_cast<size_t>(P + 1) * (R + 1), INF);
  std::vector<int16_t> pick(static_cast<size_t>(P + 1) * (R + 1), -1);
  auto at = [R](int j, int u) { return static_cast<size_t>(j) * (R + 1) + u; };
  best[at(0, 0)] = 0.0;
  for (int j = 1; j <= P; ++j) {
    for (int32_t u = 1; u <= R; ++u) {
      double b = INF;
      int16_t k_best = -1;
      for (int k = 0; k < K; ++k) {
        int32_t prev = u - live[k].ub;
        if (prev < 0) {
          if (!in.pad_ok) continue;
          prev = 0;
        }
        const double c = best[at(j - 1, prev)] + live[k].D;
        if (c < b) { b = c; k_best = static_cast<int16_t>(k); }
      }
      best[at(j, u)] = b;
      pick[at(j, u)] = k_best;
    }
  }

  for (int32_t u = 1; u <= R; ++u) {
    PlanEntry& e = out[u];
    const float n = static_cast<float>(u) * q;
    for (int k = 0; k < K; ++k) {
      if (live[k].ub >= u && (in.pad_ok || live[k].ub == u)) {
        e.rec_up = static_cast<uint8_t>(live[k].slot);
        break;
      }
    }
    int jb = 0;
    double cb = INF;
    for (int j = 1; j <= P; ++j)
      if (best[at(j, u)] < cb) { cb = best[at(j, u)]; jb = j; }
    if (jb > 0) {
      int32_t uu = u;
      int np = 0;
      uint8_t rec[kMaxPieces];
      int32_t rr[kMaxPieces];
      for (int j = jb; j >= 1; --j) {
        const int k = pick[at(j, uu)];
        rec[np] = static_cast<uint8_t>(live[k].slot);
        rr[np] = live[k].rows;
        ++np;
        uu = std::max(0, uu - live[k].ub);
      }
      // largest rows first (stable on the DP's order for equal rows)
      for (int a = 1; a < np; ++a)
        for (int b = a; b > 0 && rr[b] > rr[b - 1]; --b) {
          std::swap(rr[b], rr[b - 1]);
          std::swap(rec[b], rec[b - 1]);
        }
      e.npieces = static_cast<uint8_t>(np);
      std::memcpy(e.rec, rec, np);
      e.cover_ms = static_cast<float>(cb);
    }
    const float eager = u < static_cast<int32_t>(in.eager.size()) ? in.eager[u] : kInf;
    const float graph = e.npieces ? e.cover_ms + n * in.rho : kInf;
    e.route = (e.npieces && !(eager < graph)) ? kCover : kEager;
    // the no-lock-in option: the cheapest of the options that lost
    float up = kInf;
    bool up_distinct = false;
    if (e.rec_up != kNone) {
      up_distinct = !(e.npieces == 1 && e.rec[0] == e.rec_up);
      up = static_cast<float>(in.D[e.rec_up]) + n * in.rho;
    }
    struct Opt { uint8_t code; float ms; bool ok; };
    const Opt opts[3] = {{kEager, eager, true}, {kCover, graph, e.npieces > 0},
                         {kRecUp, up, up_distinct}};
    e.alt = e.route;
    float alt_ms = std::numeric_limits<float>::infinity();
    for (const Opt& o : opts) {
      if (!o.ok || o.code == e.route) continue;
      if (e.alt == e.route || o.ms < alt_ms) { e.alt = o.code; alt_ms = o.ms; }
    }
  }
}

void CostFit::add(const uint8_t* slots, int npieces, int32_t real_rows, double ms) {
  int idx[kMaxPieces + 1];
  double val[kMaxPieces + 1];
  int m = 0;
  for (int i = 0; i < npieces; ++i) {
    int j = 0;
    while (j < m && idx[j] != slots[i]) ++j;
    if (j == m) { idx[m] = slots[i]; val[m] = 0.0; ++m; }
    val[j] += 1.0;
  }
  if (real_rows != 0) { idx[m] = K - 1; val[m] = static_cast<double>(real_rows); ++m; }
  for (int a = 0; a < m; ++a) {
    y[idx[a]] += val[a] * ms;
    for (int b = 0; b < m; ++b) A[idx[a]][idx[b]] += val[a] * val[b];
  }
  ++n;
}

namespace {
// Cholesky solve of the sub-system `idx` of (A, b); false when not positive definite.
bool chol_solve(const double (*A)[CostFit::K], const double* b, const std::vector<int>& idx,
                std::vector<double>& x) {
  const int k = static_cast<int>(idx.size());
  if (k == 0) return false;
  std::vector<double> L(static_cast<size_t>(k) * k, 0.0);
  double scale = 0.0;
  for (int i = 0; i < k; ++i) scale = std::max(scale, std::fabs(A[idx[i]][idx[i]]));
  for (int j = 0; j < k; ++j) {
    double s = A[idx[j]][idx[j]];
    for (int p = 0; p < j; ++p) s -= L[j * k + p] * L[j * k + p];
    if (!(s > 1e-10 * scale)) return false;
    const double d = std::sqrt(s);
    L[j * k + j] = d;
    for (int i = j + 1; i < k; ++i) {
      double t = A[idx[i]][idx[j]];
      for (int p = 0; p < j; ++p) t -= L[i * k + p] * L[j * k + p];
      L[i * k + j] = t / d;
    }
  }
  std::vector<double> z(k);
  for (int i = 0; i < k; ++i) {
    double t = b[i];
    for (int p = 0; p < i; ++p) t -= L[i * k + p] * z[p];
    z[i] = t / L[i * k + i];
  }
  x.assign(k, 0.0);
  for (int i = k - 1; i >= 0; --i) {
    double t = z[i];
    for (int p = i + 1; p < k; ++p) t -= L[p * k + i] * x[p];
    x[i] = t / L[i * k + i];
  }
  return true;
}
}  // namespace

bool CostFit::solve(const bool* live) {
  std::vector<int> idx;
  for (int s = 0; s < kMaxSlots; ++s)
    if (live[s] && A[s][s] > 0.0) idx.push_back(s);
  if (idx.empty()) return false;
  std::vector<double> b, x;
  const bool with_rho = A[K - 1][K - 1] > 0.0;
  if (with_rho) {
    idx.push_back(K - 1);
    for (int i : idx) b.push_back(y[i]);
    if (chol_solve(A, b.data(), idx, x)) {
      for (size_t i = 0; i + 1 < idx.size(); ++i) {
        D[idx[i]] = static_cast<float>(std::max(0.0, x[i]));
        has_D[idx[i]] = true;
      }
      rho = static_cast<float>(std::max(0.0, x.back()));
      return true;
    }
    idx.pop_back();
  }
  // rho not identifiable from these samples: hold it at its last value
  b.clear();
  for (int i : idx) b.push_back(y[i] - A[i][K - 1] * rho);
  if (!chol_solve(A, b.data(), idx, x)) return false;
  for (size_t i = 0; i < idx.size(); ++i) {
    D[idx[i]] = static_cast<float>(std::max(0.0, x[i]));
    has_D[idx[i]] = true;
  }
  return true;
}

void CostFit::drop(int slot) {
  const double d = has_D[slot] ? D[slot] : 0.0;
  for (int i = 0; i < K; ++i) {
    if (i != slot) y[i] -= A[i][slot] * d;
    A[i][slot] = 0.0;
    A[slot][i] = 0.0;
  }
  y[slot] = 0.0;
  has_D[slot] = false;
  D[slot] = 0.f;
}

namespace {
// Uncapped covering DP over the live slots (plus an optional extra size):
// cov[u] = least sum of D over covers of u units.
void cover_dp(const BuildInput& in, int32_t extra_ub, double extra_D, std::vector<double>& cov) {
  const int32_t R = std::max(1, in.units);
  const int32_t q = std::max(1, in.quantum);
  cov.assign(R + 1, 1e300);
  cov[0] = 0.0;
  for (int32_t u = 1; u <= R; ++u) {
    for (size_t s = 0; s <= in.rows.size(); ++s) {
      int32_t ub;
      double D;
      if (s == in.rows.size()) {
        if (extra_ub <= 0) continue;
        ub = extra_ub;
        D = extra_D;
      } else {
        if (in.rows[s] <= 0) continue;
        ub = ceil_div(in.rows[s], q);
        D = in.D[s];
      }
      if (!in.split_ok && !(ub >= u && (in.pad_ok || ub == u))) continue;
      int32_t prev = u - ub;
      if (prev < 0) {
        if (!in.pad_ok) continue;
        prev = 0;
      }
      cov[u] = std::min(cov[u], (in.split_ok ? cov[prev] : 0.0) + D);
    }
  }
}

double plan_cost(const BuildInput& in, const std::vector<double>& cov, int32_t u) {
  const double n = static_cast<double>(u) * std::max(1, in.quantum);
  const double g = cov[u] >= 1e299 ? 1e300 : cov[u] + n * in.rho;
  const double e = u < static_cast<int32_t>(in.eager.size()) && in.eager[u] < kInf
                       ? static_cast<double>(in.eager[u]) : 1e300;
  return std::min(g, e);
}
}  // namespace

double add_saving_exact(const BuildInput& in, const std::map<int32_t, float>& known,
                        const std::vector<uint32_t>& counts, int32_t units) {
  return add_saving_with(in, counts, units, interp(known, units * std::max(1, in.quantum)));
}

double add_saving_with(const BuildInput& in, const std::vector<uint32_t>& counts,
                       int32_t units, double D) {
  std::vector<double> c0, c1;
  cover_dp(in, 0, 0.0, c0);
  cover_dp(in, units, D, c1);
  double s = 0.0;
  for (size_t u = 1; u < counts.size() && u < c0.size(); ++u)
    if (counts[u]) s += counts[u] * (plan_cost(in, c0, u) - plan_cost(in, c1, u));
  return s;
}

AddChoice choose_add(const BuildInput& in, const std::map<int32_t, float>& known,
                     const std::vector<uint32_t>& counts, const std::vector<uint8_t>& blocked) {
  AddChoice out;
  if (known.empty()) return out;
  const int32_t q = std::max(1, in.quantum);
  const int32_t R = std::max(1, in.units);
  // live sizes in units, ascending, with their D
  std::vector<std::pair<int32_t, double>> ub;   // (units, D)
  std::vector<std::pair<double, double>> pts;   // (rows, D) for the line
  for (size_t s = 0; s < in.rows.size(); ++s)
    if (in.rows[s] > 0) {
      ub.push_back({ceil_div(in.rows[s], q), in.D[s]});
      pts.push_back({static_cast<double>(in.rows[s]), in.D[s]});
    }
  if (ub.empty()) return out;
  std::sort(ub.begin(), ub.end());
  const int32_t top = ub.back().first;
  // D_b = F + b p over the live sizes: no split pays inside a gap narrower than G = F / p
  double G = std::numeric_limits<double>::infinity();
  if (pts.size() >= 2) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (auto& p : pts) { sx += p.first; sy += p.second; sxx += p.first * p.first; sxy += p.first * p.second; }
    const double m = static_cast<double>(pts.size());
    const double det = m * sxx - sx * sx;
    if (det > 0) {
      const double p = (m * sxy - sx * sy) / det;
      const double F = (sy - p * sx) / m;
      if (p > 0) G = std::max(0.0, F) / p;
    }
  }
  bool case_b = false;
  int32_t prev = 0;
  for (auto& b : ub) {
    if (static_cast<double>(b.first - prev) * q > G) case_b = true;
    prev = b.first;
  }
  // prefix sums of the arrivals
  std::vector<double> S(R + 1, 0.0);
  for (int32_t u = 1; u <= R; ++u) S[u] = S[u - 1] + (u < static_cast<int32_t>(counts.size()) ? counts[u] : 0);
  // case A score of every candidate: the arrivals in (lo, x] move from `up` to x
  std::vector<std::pair<double, int32_t>> scored;
  size_t k = 0;
  for (int32_t x = 1; x < top && x <= R; ++x) {
    while (k < ub.size() && ub[k].first < x) ++k;            // ub[k] = up
    if (x >= static_cast<int32_t>(counts.size()) || !counts[x]) continue;
    if (ub[k].first == x) continue;                           // recorded already
    if (x < static_cast<int32_t>(blocked.size()) && blocked[x]) continue;
    const int32_t lo = k > 0 ? ub[k - 1].first : 0;
    const double d = ub[k].second - interp(known, x * q);
    scored.push_back({d > 0 ? d * (S[x] - S[lo]) : 0.0, x});
  }
  if (scored.empty()) return out;
  if (!case_b) {
    for (auto& c : scored)
      if (c.first > out.saving) { out.saving = c.first; out.units = c.second; }
    return out;
  }
  // case B: a split can pay, so x may also serve as a piece; the 16 best by
  // the case-A score get the exact incremental DP.
  // ponytail: the cut at 16 can miss a size the case-A score ranks low but a
  // split favours; score every candidate exactly (O(R^2)) if the route log shows
  // padding the adds never remove.
  out.case_b = true;
  std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  if (scored.size() > 16) scored.resize(16);
  std::vector<double> cov, nw;
  cover_dp(in, 0, 0.0, cov);
  for (auto& c : scored) {
    const int32_t x = c.second;
    const double Dx = interp(known, x * q);
    nw = cov;
    double s = 0.0;
    for (int32_t u = 1; u <= R; ++u) {
      int32_t p = u - x;
      if (p < 0) {
        if (!in.pad_ok) { continue; }
        p = 0;
      }
      if (in.split_ok || p == 0) nw[u] = std::min(nw[u], (in.split_ok ? nw[p] : 0.0) + Dx);
      if (u < static_cast<int32_t>(counts.size()) && counts[u])
        s += counts[u] * (plan_cost(in, cov, u) - plan_cost(in, nw, u));
    }
    if (s > out.saving) { out.saving = s; out.units = x; }
  }
  return out;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Events through the CUDA driver API, resolved at run time
// ---------------------------------------------------------------------------
namespace {
class CudaDriverEvents final : public EventSource {
 public:
  using Create = int (*)(void**, unsigned);
  using Record = int (*)(void*, void*);
  using Query = int (*)(void*);
  using Elapsed = int (*)(float*, void*, void*);
  using CtxGet = int (*)(void**);
  using CtxSet = int (*)(void*);

  Create create_ = nullptr;
  Record record_ = nullptr;
  Query query_ = nullptr;
  Elapsed elapsed_ = nullptr;
  CtxSet ctx_set_ = nullptr;
  void* ctx_ = nullptr;

  void* create() override {
    void* e = nullptr;
    return create_(&e, 0) == 0 ? e : nullptr;
  }
  void record(void* ev, uint64_t stream) override {
    record_(ev, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
  }
  int query(void* ev) override {
    const int r = query_(ev);
    return r == 0 ? 1 : (r == 600 /* CUDA_ERROR_NOT_READY */ ? 0 : -1);
  }
  float elapsed_ms(void* e0, void* e1) override {
    float ms = -1.f;
    return elapsed_(&ms, e0, e1) == 0 ? ms : -1.f;
  }
  void bind_thread() override {
    if (ctx_) ctx_set_(ctx_);
  }
};
}  // namespace

std::unique_ptr<EventSource> cuda_driver_events() {
#if defined(__linux__)
  // NOLOAD: the process's CUDA (torch's) is already loaded; never pull in a second one
  void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!h) return nullptr;
  auto ev = std::make_unique<CudaDriverEvents>();
  ev->create_ = reinterpret_cast<CudaDriverEvents::Create>(dlsym(h, "cuEventCreate"));
  ev->record_ = reinterpret_cast<CudaDriverEvents::Record>(dlsym(h, "cuEventRecord"));
  ev->query_ = reinterpret_cast<CudaDriverEvents::Query>(dlsym(h, "cuEventQuery"));
  ev->elapsed_ = reinterpret_cast<CudaDriverEvents::Elapsed>(dlsym(h, "cuEventElapsedTime_v2"));
  if (!ev->elapsed_)
    ev->elapsed_ = reinterpret_cast<CudaDriverEvents::Elapsed>(dlsym(h, "cuEventElapsedTime"));
  auto get = reinterpret_cast<CudaDriverEvents::CtxGet>(dlsym(h, "cuCtxGetCurrent"));
  ev->ctx_set_ = reinterpret_cast<CudaDriverEvents::CtxSet>(dlsym(h, "cuCtxSetCurrent"));
  if (!ev->create_ || !ev->record_ || !ev->query_ || !ev->elapsed_ || !get || !ev->ctx_set_)
    return nullptr;
  if (get(&ev->ctx_) != 0 || ev->ctx_ == nullptr) return nullptr;
  return ev;
#else
  return nullptr;
#endif
}

// ---------------------------------------------------------------------------
// GraphPlanner
// ---------------------------------------------------------------------------
GraphPlanner::GraphPlanner() {
  for (auto& e : explore_) e.store(0, std::memory_order_relaxed);
  std::memset(by_kind_, kNone, sizeof by_kind_);
}

GraphPlanner::~GraphPlanner() { stop(); }

int GraphPlanner::add_family(const FamilySpec& spec) {
  std::lock_guard<std::mutex> lk(mu_);
  if (started()) throw std::logic_error("GraphPlanner::add_family after start()");
  if (fams_.size() >= static_cast<size_t>(kMaxFamilies))
    throw std::length_error("GraphPlanner: more than " + std::to_string(kMaxFamilies) +
                            " families");
  if (spec.quantum <= 0 || spec.max_rows <= 0)
    throw std::invalid_argument("GraphPlanner::add_family: quantum and max_rows must be > 0");
  auto F = std::make_unique<Fam>();
  F->spec = spec;
  F->R = ceil_div(spec.max_rows, spec.quantum);
  F->count.assign(static_cast<size_t>(F->R) + 1, 0);
  F->blocked.assign(static_cast<size_t>(F->R) + 1, 0);
  F->failed.assign(static_cast<size_t>(F->R) + 1, 0);
  fams_.push_back(std::move(F));
  return static_cast<int>(fams_.size()) - 1;
}

int GraphPlanner::add_recording(int fam, int32_t rows, double capture_ms, double warm_ms,
                                int64_t bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  if (started()) throw std::logic_error("GraphPlanner::add_recording after start(): use the capture protocol");
  if (fam < 0 || fam >= n_families()) throw std::out_of_range("GraphPlanner: no such family");
  Fam& F = *fams_[fam];
  if (rows <= 0 || rows > 0xFFFF) throw std::invalid_argument("GraphPlanner::add_recording: rows out of range");
  for (int s = 0; s < kMaxSlots; ++s) {
    if (F.rec[s].rows) continue;
    F.rec[s] = Fam::Rec{};
    F.rec[s].rows = rows;
    F.rec[s].capture_ms = static_cast<float>(capture_ms);
    F.rec[s].warm_ms = static_cast<float>(warm_ms);
    F.rec[s].bytes = bytes;
    if (capture_ms > 0) { F.cap_sum += capture_ms; ++F.cap_n; }
    if (bytes > 0) { F.bytes_sum += static_cast<double>(bytes); ++F.bytes_n; }
    F.dirty = true;
    return s;
  }
  throw std::length_error("GraphPlanner: more than 64 recordings in one family");
}

void GraphPlanner::seed(int fam, const std::vector<int>& slots, int32_t real_rows, double ms) {
  std::lock_guard<std::mutex> lk(mu_);
  if (fam < 0 || fam >= n_families()) throw std::out_of_range("GraphPlanner: no such family");
  Fam& F = *fams_[fam];
  if (slots.empty()) {
    if (!started()) {
      F.eager_seed.push_back({real_rows, static_cast<float>(ms)});
    } else {
      F.floor_sum += ms;
      ++F.floor_n;
      solve_eager(F);
    }
  } else {
    if (slots.size() > static_cast<size_t>(kMaxPieces))
      throw std::invalid_argument("GraphPlanner::seed: more than 8 pieces");
    uint8_t s8[kMaxPieces];
    for (size_t i = 0; i < slots.size(); ++i) {
      if (slots[i] < 0 || slots[i] >= kMaxSlots || !F.rec[slots[i]].rows)
        throw std::invalid_argument("GraphPlanner::seed: slot is not a recording");
      s8[i] = static_cast<uint8_t>(slots[i]);
    }
    F.fit.add(s8, static_cast<int>(slots.size()), real_rows, ms);
  }
  F.dirty = true;
}

void GraphPlanner::set_event_source(std::unique_ptr<EventSource> src) {
  std::lock_guard<std::mutex> lk(mu_);
  if (started()) throw std::logic_error("GraphPlanner::set_event_source after start()");
  events_ = std::move(src);
}

void GraphPlanner::solve_eager(Fam& F) {
  F.E0 = F.floor_n ? static_cast<float>(F.floor_sum / F.floor_n) : kNaN;
  F.Fe = F.a = kNaN;
  const double det = F.L00 * F.L11 - F.L01 * F.L01;
  if (F.line_n >= 2 && det > 1e-12 * std::max(1.0, F.L00 * F.L11)) {
    F.Fe = static_cast<float>((F.l0 * F.L11 - F.L01 * F.l1) / det);
    F.a = static_cast<float>(std::max(0.0, (F.L00 * F.l1 - F.L01 * F.l0) / det));
  }
  if (std::isnan(F.E0) && !std::isnan(F.Fe)) F.E0 = F.Fe;
}

// The eager seeds split between the launch floor and the line, by the model the
// seeds themselves give (the two largest sizes set the line). At start(), and
// before a load-time choice (load_next) prices eager.
void GraphPlanner::fold_eager_seeds(Fam& F) {
  if (F.eager_seed.empty()) return;
  auto pts = F.eager_seed;
  std::sort(pts.begin(), pts.end());
  float E0 = pts[0].second;
  for (auto& p : pts) E0 = std::min(E0, p.second);
  float Fe = kNaN, a = kNaN;
  if (pts.size() >= 2) {
    auto p1 = pts[pts.size() - 2], p2 = pts.back();
    if (p2.first > p1.first) {
      a = std::max(0.f, (p2.second - p1.second) / static_cast<float>(p2.first - p1.first));
      Fe = p2.second - a * p2.first;
    }
  }
  for (auto& p : pts) {
    if (!std::isnan(Fe) && Fe + a * p.first >= E0) {
      const double n = p.first, t = p.second;
      F.L00 += 1; F.L01 += n; F.L11 += n * n; F.l0 += t; F.l1 += n * t; ++F.line_n;
    } else {
      F.floor_sum += p.second; ++F.floor_n;
    }
  }
  if (F.floor_n == 0) { F.floor_sum += E0; ++F.floor_n; }
  F.eager_seed.clear();
}

bool GraphPlanner::any_live(const Fam& F) const {
  for (const auto& r : F.rec)
    if (r.rows > 0 && !r.dropping && !r.reserved) return true;
  return false;
}

float GraphPlanner::dhat(const Fam& F, int32_t rows) const {
  return F.known.empty() ? -1.f : detail::interp(F.known, rows);
}

float GraphPlanner::eager_ms(const Fam& F, int32_t n) const {
  const float c[4] = {F.fit.rho, F.E0, F.Fe, F.a};
  float e = eager_line(c, n);
  if (e >= detail::kInf) return e;
  // eager runs the same kernels as a recording of exactly n rows, plus launches
  if (!F.known.empty()) e = std::max(e, detail::interp(F.known, n) + n * F.fit.rho);
  return e;
}

double GraphPlanner::cap_ms(const Fam& F) const {
  if (F.cap_n) return F.cap_sum / F.cap_n;
  double s = 0.0;
  int n = 0;
  for (auto& G : fams_) { s += G->cap_sum; n += G->cap_n; }
  return n ? s / n : 0.0;
}

void GraphPlanner::make_input(const Fam& F, detail::BuildInput& in) const {
  in.quantum = F.spec.quantum;
  in.units = F.R;
  in.split_ok = F.spec.split_ok;
  in.pad_ok = F.spec.pad_ok;
  in.rows.assign(kMaxSlots, 0);
  in.D.assign(kMaxSlots, 0.f);
  for (int s = 0; s < kMaxSlots; ++s) {
    const auto& r = F.rec[s];
    if (r.rows > 0 && !r.dropping && !r.reserved) in.rows[s] = r.rows;
    in.D[s] = F.D[s];
  }
  in.rho = F.fit.rho;
  in.eager.assign(static_cast<size_t>(F.R) + 1, detail::kInf);
  for (int32_t u = 1; u <= F.R; ++u) in.eager[u] = eager_ms(F, u * F.spec.quantum);
}

void GraphPlanner::rebuild(int f) {
  const auto t0 = std::chrono::steady_clock::now();
  Fam& F = *fams_[f];
  bool live[kMaxSlots];
  for (int s = 0; s < kMaxSlots; ++s) live[s] = F.rec[s].rows > 0;
  F.fit.solve(live);
  for (int s = 0; s < kMaxSlots; ++s)
    if (live[s] && F.fit.has_D[s]) F.known[F.rec[s].rows] = F.fit.D[s];
  for (int s = 0; s < kMaxSlots; ++s) {
    if (!live[s]) { F.D[s] = 0.f; continue; }
    if (F.fit.has_D[s]) F.D[s] = F.fit.D[s];
    else if (!F.known.empty()) F.D[s] = detail::interp(F.known, F.rec[s].rows);
    else F.D[s] = 1.f + 1e-6f * F.rec[s].rows;   // unpriced: fewest replays, then least padding
  }
  solve_eager(F);
  detail::BuildInput in;
  make_input(F, in);
  detail::build_entries(in, F.plan);
  F.dirty = false;
  ++stats_.rebuilds;
  stats_.rebuild_us +=
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void GraphPlanner::publish() {
  const int idx = (cur_idx_ + 1) % 4;
  Table* t = tables_[idx].get();
  const uint32_t s = t->seq.load(std::memory_order_relaxed);
  t->seq.store(s + 1, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);
  for (size_t f = 0; f < fams_.size(); ++f) {
    const Fam& F = *fams_[f];
    for (int32_t u = 0; u <= F.R; ++u) {
      uint64_t w[2];
      std::memcpy(w, &F.plan[u], sizeof w);
      const size_t i = 2 * (static_cast<size_t>(first_[f]) + u);
      t->w[i].store(w[0], std::memory_order_relaxed);
      t->w[i + 1].store(w[1], std::memory_order_relaxed);
    }
    const size_t base = 2 * static_cast<size_t>(n_entries_) + f * kFamWords;
    t->w[base].store(pack2(F.fit.rho, F.E0), std::memory_order_relaxed);
    t->w[base + 1].store(pack2(F.Fe, F.a), std::memory_order_relaxed);
    for (int k = 0; k < kRowWords; ++k) {
      uint64_t w = 0;
      for (int j = 0; j < 4; ++j) {
        const auto& r = F.rec[4 * k + j];
        const uint64_t rows = (r.rows > 0 && !r.dropping && !r.reserved) ? static_cast<uint16_t>(r.rows) : 0;
        w |= rows << (16 * j);
      }
      t->w[base + kCostWords + k].store(w, std::memory_order_relaxed);
    }
  }
  t->version.store(++version_, std::memory_order_relaxed);
  t->seq.store(s + 2, std::memory_order_release);
  cur_.store(t, std::memory_order_release);
  cur_idx_ = idx;
  for (auto& F : fams_) {
    F->published = F->plan;
    F->pub_cost[0] = F->fit.rho;
    F->pub_cost[1] = F->E0;
    F->pub_cost[2] = F->Fe;
    F->pub_cost[3] = F->a;
  }
  ++stats_.publishes;
}

void GraphPlanner::start(bool threaded) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (started()) return;
    first_.assign(fams_.size(), 0);
    uint32_t off = 0;
    for (size_t f = 0; f < fams_.size(); ++f) {
      first_[f] = off;
      off += static_cast<uint32_t>(fams_[f]->R) + 1;
    }
    n_entries_ = off;
    std::memset(by_kind_, kNone, sizeof by_kind_);
    for (int k = 0; k < 4; ++k) {
      std::vector<int> ids;
      for (size_t f = 0; f < fams_.size(); ++f)
        if (static_cast<int>(fams_[f]->spec.kind) == k) ids.push_back(static_cast<int>(f));
      std::stable_sort(ids.begin(), ids.end(), [this](int a, int b) {
        return fams_[a]->spec.ctx_limit < fams_[b]->spec.ctx_limit;
      });
      for (size_t i = 0; i < ids.size(); ++i) by_kind_[k][i] = static_cast<uint8_t>(ids[i]);
    }
    for (auto& Fp : fams_) {
      Fam& F = *Fp;
      fold_eager_seeds(F);
      F.count.assign(static_cast<size_t>(F.R) + 1, 0);
      F.blocked = F.failed;    // a size whose load-time capture raised stays blocked
      F.next_check = 0.0;
    }
    const size_t nw = 2 * static_cast<size_t>(n_entries_) + fams_.size() * kFamWords;
    for (auto& t : tables_) {
      t = std::make_unique<Table>();
      t->w = std::make_unique<std::atomic<uint64_t>[]>(nw ? nw : 1);
      t->nw = nw;
      for (size_t i = 0; i < t->nw; ++i) t->w[i].store(0, std::memory_order_relaxed);
    }
    cur_idx_ = 3;
    events_on_ = false;
    if (events_) {
      events_on_ = true;
      for (auto& s : ring_) {
        s.ev[0] = events_->create();
        s.ev[1] = events_->create();
        if (!s.ev[0] || !s.ev[1]) events_on_ = false;
      }
    }
    for (size_t f = 0; f < fams_.size(); ++f) rebuild(static_cast<int>(f));
    publish();
    started_.store(true, std::memory_order_release);
  }
  if (threaded) {
    stop_.store(false);
    thread_ = std::thread([this] { run(); });
  }
}

void GraphPlanner::stop() {
  stop_.store(true);
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void GraphPlanner::run() {
  if (events_on_) events_->bind_thread();
  while (!stop_.load()) {
    tick();
    std::unique_lock<std::mutex> lk(cv_mu_);
    // ponytail: a fixed 0.5 ms poll; a sample is read at most one poll after its
    // events complete. Wake on end() if the route log shows the delay matters.
    cv_.wait_for(lk, std::chrono::microseconds(500), [this] { return stop_.load(); });
  }
}

// ---- the driver's side ----

const GraphPlanner::Table* GraphPlanner::begin_read(uint32_t* seq) const {
  for (;;) {
    const Table* t = cur_.load(std::memory_order_acquire);
    const uint32_t s = t->seq.load(std::memory_order_acquire);
    if (!(s & 1)) { *seq = s; return t; }
  }
}

bool GraphPlanner::end_read(const Table* t, uint32_t seq) const {
  std::atomic_thread_fence(std::memory_order_acquire);
  return t->seq.load(std::memory_order_relaxed) == seq;
}

PlanEntry GraphPlanner::read_entry(const Table* t, uint32_t index) {
  uint64_t w[2] = {t->w[2 * static_cast<size_t>(index)].load(std::memory_order_relaxed),
                   t->w[2 * static_cast<size_t>(index) + 1].load(std::memory_order_relaxed)};
  PlanEntry e;
  std::memcpy(&e, w, sizeof e);
  return e;
}

uint8_t GraphPlanner::family_for(Kind kind, int32_t ctx) const {
  const uint8_t* ids = by_kind_[static_cast<int>(kind)];
  for (int i = 0; i < kMaxFamilies && ids[i] != kNone; ++i)
    if (fams_[ids[i]]->spec.ctx_limit >= ctx) return ids[i];
  return kNone;
}

namespace {
inline void copy_costs(const std::atomic<uint64_t>* w, size_t base, float* out) {
  uint64_t v[2] = {w[base].load(std::memory_order_relaxed),
                   w[base + 1].load(std::memory_order_relaxed)};
  std::memcpy(out, v, sizeof v);
}
inline int32_t table_rows(const std::atomic<uint64_t>* w, size_t base, int slot) {
  const uint64_t v = w[base + kCostWords + slot / 4].load(std::memory_order_relaxed);
  return static_cast<int32_t>((v >> (16 * (slot % 4))) & 0xFFFF);
}
}  // namespace

void GraphPlanner::plan_rows(const Table* t, int32_t first, int32_t nr, const int32_t* qsl,
                             const int32_t* pos, RowPlan* rows, int32_t cap, int* nrow) const {
  const auto* w = t->w.get();
  const uint8_t* chunk = by_kind_[static_cast<int>(Kind::Chunk)];
  for (int32_t i = first; i < nr && *nrow < cap; ++i) {
    const int32_t L = qsl[i + 1] - qsl[i];
    if (L <= 1) continue;
    RowPlan& r = rows[(*nrow)++];
    std::memset(&r, 0, sizeof r);
    r.start = pos[qsl[i]];
    r.len = L;
    r.row = static_cast<int16_t>(i);
    r.fam = kNone;
    std::memset(r.e.rec, kNone, sizeof r.e.rec);
    r.e.rec_up = kNone;
    if (r.start <= 0) continue;   // a prompt: grouping and the cut are phase 2b
    for (int k = 0; k < kMaxFamilies && chunk[k] != kNone; ++k) {
      const int f = chunk[k];
      const FamilySpec& sp = fams_[f]->spec;
      if (sp.ctx_limit < r.start + L) continue;
      if (r.start < sp.min_start || (sp.start_align > 1 && r.start % sp.start_align)) continue;
      if (!sp.pad_ok && L % sp.quantum) continue;
      const int32_t u = ceil_div(L, sp.quantum);
      if (u > fams_[f]->R) continue;
      PlanEntry e = read_entry(t, first_[f] + u);
      const size_t base = 2 * static_cast<size_t>(n_entries_) + f * kFamWords;
      int32_t end = r.start;
      for (int j = 0; j < e.npieces; ++j) end += table_rows(w, base, e.rec[j]);
      if (e.npieces && end > sp.ctx_limit) { e.npieces = 0; e.route = kEager; }
      if (e.rec_up != kNone && r.start + table_rows(w, base, e.rec_up) > sp.ctx_limit) {
        e.rec_up = kNone;
        if (e.alt == kRecUp) e.alt = e.route;
      }
      if (!e.npieces) continue;    // the padded end leaves the bucket: the next one up
      r.fam = static_cast<uint8_t>(f);
      r.kind = 1;
      r.e = e;
      break;
    }
    if (r.fam != kNone) continue;
    // No family's recordings hold the row: it runs eager in the narrowest family
    // that holds it, as a planned eager row, so its time is a sample of that
    // family and its arrivals can ask for a recording (a family left open at
    // load by the worth rule, GraphPlanner::set_kv_bytes).
    for (int k = 0; k < kMaxFamilies && chunk[k] != kNone; ++k) {
      const int f = chunk[k];
      const FamilySpec& sp = fams_[f]->spec;
      if (sp.ctx_limit < r.start + L) continue;
      if (r.start < sp.min_start || (sp.start_align > 1 && r.start % sp.start_align)) continue;
      if (!sp.pad_ok && L % sp.quantum) continue;
      if (ceil_div(L, sp.quantum) > fams_[f]->R) continue;
      r.fam = static_cast<uint8_t>(f);
      r.kind = 1;
      r.e.route = kEager;
      r.e.alt = kEager;
      r.e.npieces = 0;
      break;
    }
  }
}

int GraphPlanner::claim(uint8_t fam, int32_t n, uint8_t route, const PlanEntry& e,
                        uint8_t flags, uint32_t version) {
  if (!events_on_) return -1;
  const uint32_t tk = ring_head_.fetch_add(1, std::memory_order_relaxed);
  Sample& s = ring_[tk % kRing];
  uint8_t z = 0;
  if (!s.state.compare_exchange_strong(z, 1, std::memory_order_acquire)) {
    ring_full_.fetch_add(1, std::memory_order_relaxed);
    return -1;
  }
  s.fam = fam;
  s.n = n;
  s.route = route;
  s.flags = flags;
  s.version = version;
  s.ticket = tk;
  s.e = e;
  return static_cast<int>(tk % kRing);
}

// The verify part: the entry read for nv verify rows, its price, the no-lock-in
// flip and a ring slot. The sample is marked clean: the runner clears it when
// the verify forward shared the GPU (the two-stream split). The planner's
// overlap rule does not price the verify replay: plan_step adds decode_pred_ms
// to the prompt graph price under the split and never verify_pred_ms.
void GraphPlanner::verify_part(uint8_t vf, int32_t nv, const PlanEntry& e, const float* costs,
                               StepPlan& sp) {
  sp.verify_fam = vf;
  sp.verify_n = static_cast<uint16_t>(nv);
  sp.verify_npieces = e.npieces;
  sp.verify_rec_up = e.rec_up;
  std::memcpy(sp.verify_rec, e.rec, sizeof sp.verify_rec);
  uint8_t route = e.route;
  sp.verify_pred_ms = route == kCover ? e.cover_ms + nv * costs[0] : eager_line(costs, nv);
  uint8_t flags = 1;
  if (take_explore(explore_[vf], e)) {
    route = e.alt;
    flags |= 2;
    sp.flags |= 8;
  }
  sp.verify_route = route;
  sp.verify_ring = static_cast<int16_t>(claim(vf, nv, route, e, flags, sp.version));
}

void GraphPlanner::plan_step(int32_t nd, int32_t nr, int32_t max_seq_len, const int32_t* qsl,
                             const int32_t* pos, StepPlan& sp, RowPlan* rows, int32_t cap,
                             int32_t num_draft_rows) {
  clear(sp);
  if (!started_.load(std::memory_order_acquire)) return;

  uint8_t df = nd > 0 ? family_for(Kind::Decode, max_seq_len) : kNone;
  int32_t du = 0;
  if (df != kNone) {
    du = ceil_div(nd, fams_[df]->spec.quantum);
    if (du > fams_[df]->R) df = kNone;
  }
  // Rows that carry drafts (verify rows) sit between the 1-token decode rows
  // and the multi-token rows. They have more than one token, but they are not
  // chunks: the runner runs them in one forward of their own (or, when the step
  // goes ragged, inside the one ragged forward, which reads no row plan),
  // whichever road the prompt rows take. Counted as chunks, each one added the price of
  // a chunk replay to the graph road: on a 1xB200, 2026-11-22, 12 of them
  // beside one 485-row chunk priced the graphs at 14.9 ms against 14.7 ms
  // eager, and the chunk ran eager at 15.3 ms of host wall time. The planner
  // prices its graph replay at 1.445 ms of device time.
  const int32_t nv = std::clamp(num_draft_rows, 0, std::max(0, nr - nd));
  const int32_t first_multi = nd + nv;
  // The verify rows' own family: one unit per verify row (plan §11).
  uint8_t vf = nv > 0 ? family_for(Kind::Verify, max_seq_len) : kNone;
  if (vf != kNone && ceil_div(nv, fams_[vf]->spec.quantum) > fams_[vf]->R) vf = kNone;
  // the multi-token rows' step totals, for the step route
  int64_t T = 0;
  int32_t max_end = 0, n_multi = 0;
  for (int32_t i = first_multi; i < nr; ++i) {
    const int32_t L = qsl[i + 1] - qsl[i];
    if (L <= 1) continue;
    T += L;
    max_end = std::max(max_end, pos[qsl[i]] + L);
    ++n_multi;
  }
  const uint8_t ef = n_multi ? family_for(Kind::Chunk, max_end) : kNone;

  float fc[kMaxFamilies][4];
  float ec[4] = {0.f, kNaN, kNaN, kNaN};
  float vc[4];
  PlanEntry ve{};
  int nrow = 0;
  const Table* t;
  uint32_t s;
  do {  // the seqlock read: copies only
    t = begin_read(&s);
    sp.version = t->version.load(std::memory_order_relaxed);
    const auto* w = t->w.get();
    if (df != kNone) {
      sp.decode = read_entry(t, first_[df] + du);
      copy_costs(w, 2 * static_cast<size_t>(n_entries_) + df * kFamWords, fc[df]);
    }
    if (vf != kNone) {
      ve = read_entry(t, first_[vf] + ceil_div(nv, fams_[vf]->spec.quantum));
      copy_costs(w, 2 * static_cast<size_t>(n_entries_) + vf * kFamWords, vc);
    }
    nrow = 0;
    if (n_multi) {
      plan_rows(t, first_multi, nr, qsl, pos, rows, cap, &nrow);
      for (int i = 0; i < nrow; ++i)
        if (rows[i].fam != kNone)
          copy_costs(w, 2 * static_cast<size_t>(n_entries_) + rows[i].fam * kFamWords, fc[rows[i].fam]);
      if (ef != kNone) copy_costs(w, 2 * static_cast<size_t>(n_entries_) + ef * kFamWords, ec);
    }
  } while (!end_read(t, s));

  // side effects, once
  sp.pending = pending_.load(std::memory_order_relaxed);
  const bool overlap = overlap_.load(std::memory_order_relaxed);
  if (df != kNone) {
    sp.decode_fam = df;
    sp.decode_n = nd;
    uint8_t route = sp.decode.route;
    sp.decode_pred_ms = route == kCover ? sp.decode.cover_ms + nd * fc[df][0] : eager_line(fc[df], nd);
    uint8_t flags = (overlap && nrow > 0) ? 0 : 1;
    if (take_explore(explore_[df], sp.decode)) {
      route = sp.decode.alt;
      flags |= 2;
    }
    sp.decode_route = route;
    sp.flags = flags;
    sp.decode_ring = static_cast<int16_t>(claim(df, nd, route, sp.decode, flags, sp.version));
  }
  // before the multi-token rows' step route, which may weigh it
  if (vf != kNone) verify_part(vf, nv, ve, vc, sp);
  if (nrow > 0) {
    sp.n_row_plans = static_cast<uint16_t>(nrow);
    bool all_graph = true;
    double gsum = 0.0;
    for (int i = 0; i < nrow; ++i) {
      RowPlan& r = rows[i];
      if (r.kind == 1 && r.e.route == kCover)
        gsum += r.e.cover_ms + r.len * fc[r.fam][0];
      else
        all_graph = false;
      r.route = r.kind == 1 ? r.e.route : kEager;
    }
    if (all_graph) {
      // the step's eager road is one forward of all its multi-token rows; under
      // the overlap path the decode replayed beside graphs adds its device time
      if (overlap && sp.decode_fam != kNone && sp.decode_route != kEager) gsum += sp.decode_pred_ms;
      const float step_eager = eager_line(ec, T);
      sp.prefill_route = gsum < step_eager ? 1 : 0;
      sp.prefill_pred_ms = sp.prefill_route ? static_cast<float>(gsum) : step_eager;
      if (!sp.prefill_route)
        for (int i = 0; i < nrow; ++i) rows[i].route = kEager;
    }
    // one later-chunk row and nothing else: a clean sample of its family. A
    // step with draft rows claims no sample. Its chunk would be timed alone on
    // the sync path but beside the decode half under the two-stream split, so
    // sampling it is a separate change. Before draft rows were counted apart,
    // a step of one verify row and nothing else claimed a chunk sample here
    // that the runner never timed (it drops the slot); it now claims none.
    if (nd == 0 && nv == 0 && nrow == 1 && rows[0].kind == 1) {
      RowPlan& r = rows[0];
      uint8_t fl = 1;
      if (r.route == r.e.route && take_explore(explore_[r.fam], r.e)) {
        r.route = r.e.alt;
        sp.prefill_route = r.route != kEager ? 1 : 0;
        fl |= 2;
        sp.flags |= 4;
      }
      sp.prefill_fam = r.fam;
      sp.prefill_ring = static_cast<int16_t>(claim(r.fam, r.len, r.route, r.e, fl, sp.version));
    }
  }
}

// ---- the EP convoy (§10.11) ----

ConvoyPieces GraphPlanner::convoy_answer(int32_t group_max_ctx, int32_t rows,
                                         int max_pieces) const {
  ConvoyPieces a;
  if (!started_.load(std::memory_order_acquire) || rows <= 0) return a;
  const uint8_t f = family_for(Kind::Decode, group_max_ctx);
  if (f == kNone) return a;
  const int32_t q = fams_[f]->spec.quantum;
  const int32_t u = ceil_div(rows, q);
  if (u > fams_[f]->R) return a;
  max_pieces = std::max(1, std::min(max_pieces, kConvoyPieces));

  PlanEntry e;
  int32_t piece_rows[kMaxPieces] = {};
  int32_t up_rows = 0;
  uint32_t version = 0;
  const size_t base = 2 * static_cast<size_t>(n_entries_) + f * kFamWords;
  const Table* t;
  uint32_t s;
  do {  // the seqlock read: copies only
    t = begin_read(&s);
    version = t->version.load(std::memory_order_relaxed);
    e = read_entry(t, first_[f] + u);
    const auto* w = t->w.get();
    for (int j = 0; j < e.npieces && j < kMaxPieces; ++j)
      piece_rows[j] = e.rec[j] < kMaxSlots ? table_rows(w, base, e.rec[j]) : 0;
    up_rows = e.rec_up < kMaxSlots ? table_rows(w, base, e.rec_up) : 0;
  } while (!end_read(t, s));

  a.version = version;
  if (e.route == kCover && e.npieces > 0 && e.npieces <= max_pieces) {
    int32_t sum = 0;
    bool live = true;
    for (int j = 0; j < e.npieces; ++j) {
      live = live && piece_rows[j] > 0;
      sum += piece_rows[j];
    }
    if (live && sum == rows) {
      a.route = kCover;
      a.npieces = e.npieces;
      for (int j = 0; j < e.npieces; ++j) a.rows[j] = static_cast<uint16_t>(piece_rows[j]);
      return a;
    }
  }
  if (e.route == kCover && up_rows == rows) {
    a.route = kRecUp;
    a.npieces = 1;
    a.rows[0] = static_cast<uint16_t>(rows);
    return a;
  }
  // The planner prefers eager, or no recording holds exactly `rows`: one eager
  // forward of `rows`, which every rank can run.
  a.route = kEager;
  a.npieces = 0;
  return a;
}

int32_t GraphPlanner::convoy_plan(int32_t max_ctx, int32_t rows, const ConvoyPieces& in,
                                  StepPlan& sp) const {
  clear(sp);   // no verify part: MTP does not run under the convoy (plan §11.3 question 4)
  if (in.version == 0 || rows <= 0 || !started_.load(std::memory_order_acquire)) return 0;

  const int np = in.route == kEager ? 0 : std::min<int>(in.npieces, kConvoyPieces);
  const uint8_t* ids = by_kind_[static_cast<int>(Kind::Decode)];
  int32_t first_missing = 0;
  for (int i = 0; i < kMaxFamilies && ids[i] != kNone; ++i) {
    const int f = ids[i];
    const Fam& F = *fams_[f];
    if (F.spec.ctx_limit < max_ctx || ceil_div(rows, F.spec.quantum) > F.R) continue;
    const size_t base = 2 * static_cast<size_t>(n_entries_) + f * kFamWords;
    uint8_t slot[kConvoyPieces];
    int32_t missing = 0;
    const Table* t;
    uint32_t s;
    do {
      t = begin_read(&s);
      const auto* w = t->w.get();
      missing = 0;
      for (int j = 0; j < np; ++j) {
        slot[j] = kNone;
        for (int k = 0; k < kMaxSlots; ++k) {
          if (table_rows(w, base, k) == in.rows[j]) {
            slot[j] = static_cast<uint8_t>(k);
            break;
          }
        }
        if (slot[j] == kNone && missing == 0) missing = in.rows[j];
      }
    } while (!end_read(t, s));
    if (missing != 0) {
      if (first_missing == 0) first_missing = missing;
      continue;   // a wider family may record every piece size
    }
    sp.version = in.version;
    sp.decode_fam = static_cast<uint8_t>(f);
    sp.decode_n = rows;
    sp.decode_route = in.route;
    sp.decode.route = in.route == kEager ? kEager : kCover;
    sp.decode.alt = sp.decode.route;
    if (in.route == kRecUp && np > 0) {
      sp.decode.rec_up = slot[0];
    } else {
      sp.decode.npieces = static_cast<uint8_t>(np);
      for (int j = 0; j < np; ++j) sp.decode.rec[j] = slot[j];
    }
    return 0;
  }
  // No decode family of this rank holds its context and records every piece.
  // One forward of `rows` (eager, or a single replay of exactly `rows`) makes
  // the same MoE exchange as an eager forward of the padded batch, so the rank
  // gets no plan and runs its own one-bucket rule, as before wire v5. Only a
  // split cover the rank cannot replay piece by piece is an error.
  const bool one_forward = np == 0 || (np == 1 && in.rows[0] == rows);
  if (one_forward) return 0;
  return first_missing != 0 ? first_missing : -1;
}

// ---- the runner's side ----

void GraphPlanner::begin(int ring, uint64_t stream) {
  if (ring < 0 || ring >= kRing || !events_on_) return;
  Sample& s = ring_[ring];
  if (s.state.load(std::memory_order_acquire) != 1) return;
  events_->record(s.ev[0], stream);
}

void GraphPlanner::end(int ring, uint64_t stream, bool clean, int route) {
  if (ring < 0 || ring >= kRing || !events_on_) return;
  Sample& s = ring_[ring];
  if (s.state.load(std::memory_order_acquire) != 1) return;
  events_->record(s.ev[1], stream);
  if (!clean) s.flags &= static_cast<uint8_t>(~1u);
  if (route >= 0 && route != s.route) {
    s.route = static_cast<uint8_t>(route);
    s.flags |= 2;   // not the planned option: no no-lock-in check on it
  }
  s.state.store(2, std::memory_order_release);
}

void GraphPlanner::discard(int ring) {
  if (ring < 0 || ring >= kRing) return;
  uint8_t one = 1;
  ring_[ring].state.compare_exchange_strong(one, 0, std::memory_order_acq_rel);
}

// ---- the planner thread ----

void GraphPlanner::process(Sample& s, float ms) {
  if (s.fam >= fams_.size()) return;
  Fam& F = *fams_[s.fam];
  ++stats_.samples;
  const int32_t n = s.n;
  uint8_t pieces[kMaxPieces];
  int np = 0;
  if (s.route == kCover) {
    np = s.e.npieces;
    std::memcpy(pieces, s.e.rec, np);
  } else if (s.route == kRecUp && s.e.rec_up != kNone) {
    pieces[0] = s.e.rec_up;
    np = 1;
  }
  for (int i = 0; i < np; ++i) {
    const auto& r = F.rec[pieces[i]];
    if (!r.rows || s.version < r.live_from) { ++stats_.stale; return; }
  }
  bool clean = s.flags & 1;
  const bool eager = np == 0;
  float graph_D = 0.f;
  bool priced = true;       // the route's price comes from samples, not a placeholder
  for (int i = 0; i < np; ++i) {
    graph_D += F.D[pieces[i]];
    priced = priced && F.fit.has_D[pieces[i]];
  }
  const float pred = eager ? eager_ms(F, n) : graph_D + n * F.fit.rho;
  if (eager) priced = pred < detail::kInf;

  RouteStat& rs = routes_[(static_cast<uint32_t>(s.fam) << 8) | (s.route << 1) | (clean ? 1 : 0)];
  rs.fam = s.fam;
  rs.route = s.route;
  rs.clean = clean;
  ++rs.n;
  if (pred < detail::kInf) {
    rs.pred += pred;
    rs.abs_err += std::fabs(ms - pred);
  }
  rs.meas += ms;

  // THE BAND: a clean sample far from its priced route's prediction is something
  // else on the GPU or the host; it moves neither the fit nor the no-lock-in rule
  if (clean && priced && pred > 0.f) {
    if (ms > kBand * pred || ms * kBand < pred) {
      if (++F.outlier_run < kOutlierRun) {
        clean = false;
        ++stats_.outliers;
      } else {
        F.outlier_run = 0;
      }
    } else {
      F.outlier_run = 0;
    }
  }
  const int rt = eager ? 0 : 1;
  const double margin = 3.0 * F.resid[rt];   // this route's noise, before this sample
  if (clean && priced) {
    const double e = std::fabs(static_cast<double>(ms) - pred);
    F.resid[rt] = F.resid_n[rt]++ ? F.resid[rt] + (e - F.resid[rt]) / 16.0 : e;
  }

  if (clean) {
    ++stats_.clean;
    if (eager) {
      const bool on_line = !std::isnan(F.Fe) && !std::isnan(F.E0) && F.Fe + F.a * n >= F.E0;
      if (on_line) {
        F.L00 += 1; F.L01 += n; F.L11 += double(n) * n; F.l0 += ms; F.l1 += double(n) * ms; ++F.line_n;
      } else {
        F.floor_sum += ms; ++F.floor_n;
      }
    } else {
      F.fit.add(pieces, np, n, ms);
    }
    F.dirty = true;
  }
  // arrivals and the padding they paid above an exact recording
  const int32_t u = ceil_div(n, F.spec.quantum);
  if (u <= F.R) ++F.count[u];
  const float dn = dhat(F, n);
  if (dn >= 0.f) {
    if (!eager) {
      F.waste += std::max(0.f, graph_D - dn);
    } else {
      const float e = eager_ms(F, n);
      if (e < detail::kInf) F.waste += std::max(0.f, e - dn - n * F.fit.rho);
    }
  } else if (eager && clean && !F.wants.empty() && !any_live(F)) {
    // no size priced and no recording (every load-time want refused): the eager
    // time paid is the waste, so one capture's worth of it asks for a want again
    F.waste += ms;
  }
  for (int i = 0; i < np; ++i) ++F.rec[pieces[i]].used;
  // NO LOCK-IN: two clean steps in a row dearer than the option they beat, by
  // more than this route's noise, send the next step of this family down that
  // option once. One is not enough: pl2 on the 1xB300 (2026-10-17) still ran 1-3
  // eager decode steps per cell off single 80-90 ms replays at ~28 ms prices,
  // inside the band; none came in pairs.
  bool dearer = false;
  float alt = detail::kInf;
  if (clean && !(s.flags & 2) && s.e.alt != s.route) {
    if (s.e.alt == kEager) {
      alt = eager_ms(F, n);
    } else if (s.e.alt == kCover) {
      float d = 0.f;
      bool ok = s.e.npieces > 0;
      for (int i = 0; i < s.e.npieces; ++i) {
        ok = ok && F.rec[s.e.rec[i]].rows > 0;
        d += F.D[s.e.rec[i]];
      }
      if (ok) alt = d + n * F.fit.rho;
    } else if (s.e.alt == kRecUp && s.e.rec_up != kNone && F.rec[s.e.rec_up].rows > 0) {
      alt = F.D[s.e.rec_up] + n * F.fit.rho;
    }
    dearer = alt < detail::kInf && ms > alt + margin;
  }
  if (clean && !(s.flags & 2)) {
    if (!dearer) {
      F.dearer_run = 0;
    } else {
      const bool fire = ++F.dearer_run >= 2;
      if (fire) {
        F.dearer_run = 0;
        explore_[s.fam].store(static_cast<uint8_t>(s.e.alt + 1), std::memory_order_relaxed);
        ++stats_.explores;
      }
      const Dearer d{s.fam, s.route, s.e.alt, fire, priced, n, ms, pred, alt,
                     static_cast<float>(margin), s.version};
      if (dearer_.size() < 64) dearer_.push_back(d);
      else dearer_[dearer_n_ % 64] = d;
      ++dearer_n_;
    }
  }
}

void GraphPlanner::decide(int f) {
  Fam& F = *fams_[f];
  if (!adapt_.load(std::memory_order_relaxed) || !F.spec.adapt || F.pending_req || !events_on_) return;
  const double cap = cap_ms(F);
  if (cap <= 0.0) return;
  if (F.next_check <= 0.0) F.next_check = cap;
  // ski rental: decide once the padding already paid reaches one capture
  if (F.waste < F.next_check) return;
  F.next_check = F.waste + cap;
  detail::BuildInput in;
  make_input(F, in);
  detail::AddChoice c = detail::choose_add(in, F.known, F.count, F.blocked);
  // The sizes the load refused for room: choose_add scores only sizes below the
  // largest recording, and none in a family with no recording; a refused size is
  // most often the largest. Each gets the exact DP.
  int want_ix = -1;
  for (size_t i = 0; i < F.wants.size(); ++i) {
    const auto& wt = F.wants[i];
    if (wt.state != Fam::Want::NoRoom && wt.state != Fam::Want::Deferred) continue;
    const int32_t u = ceil_div(wt.rows, F.spec.quantum);
    if (u < 1 || u > F.R || F.blocked[u]) continue;
    const double s = detail::add_saving_exact(in, F.known, F.count, u);
    if (s > c.saving) { c.saving = s; c.units = u; want_ix = static_cast<int>(i); }
  }
  if (c.units <= 0 || c.saving < cap) return;
  const int32_t rows = want_ix >= 0 ? F.wants[want_ix].rows : c.units * F.spec.quantum;
  if (rows > F.spec.max_rows || rows > 0xFFFF) return;
  int slot = -1;
  bool any = false;
  for (int s = 0; s < kMaxSlots; ++s) {
    if (F.rec[s].rows) any = true;
    else if (!F.rec[s].reserved && slot < 0) slot = s;
  }
  if (slot < 0) return;
  Work w;
  w.type = Work::NeedRoom;
  w.id = next_req_++;
  w.fam = static_cast<uint8_t>(f);
  w.slot = static_cast<uint8_t>(slot);
  w.rows = rows;
  w.need_bytes = F.bytes_n ? static_cast<int64_t>(F.bytes_sum / F.bytes_n) : 0;
  if (want_ix >= 0 && F.wants[want_ix].bytes > 0) w.need_bytes = F.wants[want_ix].bytes;
  w.warm = any ? 1 : 0;
  F.rec[slot].reserved = true;
  F.pending_req = w.id;
  reqs_[w.id] = Req{w, false};
  pending_.fetch_add(1, std::memory_order_relaxed);
  ++stats_.requests;
}

void GraphPlanner::tick() {
  std::lock_guard<std::mutex> lk(mu_);
  if (!started()) return;
  bool touched[kMaxFamilies] = {};
  if (events_on_ && !events_held_) {
    const uint32_t head = ring_head_.load(std::memory_order_relaxed);
    for (auto& s : ring_) {
      const uint8_t st = s.state.load(std::memory_order_acquire);
      if (st == 2) {
        const int q = events_->query(s.ev[1]);
        if (q == 0) continue;
        if (q > 0) {
          const float ms = events_->elapsed_ms(s.ev[0], s.ev[1]);
          if (ms >= 0.f) {
            process(s, ms);
            if (s.fam < kMaxFamilies) touched[s.fam] = true;
          }
        }
        s.state.store(0, std::memory_order_release);
      } else if (st == 1 && head - s.ticket > static_cast<uint32_t>(kRing / 2)) {
        // claimed 32 claims ago and never marked: the runner did not run it
        uint8_t one = 1;
        s.state.compare_exchange_strong(one, 0, std::memory_order_acq_rel);
      }
    }
  }
  bool changed = false;
  for (size_t f = 0; f < fams_.size(); ++f) {
    Fam& F = *fams_[f];
    if (!F.dirty) continue;
    rebuild(static_cast<int>(f));
    changed = changed || moved_since_publish(F);
  }
  if (changed) publish();
  for (size_t f = 0; f < fams_.size(); ++f)
    if (touched[f]) decide(static_cast<int>(f));
}

// A plan entry changed, or a published price the driver reads (the step route
// weighs cover_ms + n rho against the eager line) is more than 5 % off.
bool GraphPlanner::moved_since_publish(const Fam& F) const {
  const float now[4] = {F.fit.rho, F.E0, F.Fe, F.a};
  for (int32_t u = 1; u <= F.R; ++u) {
    const PlanEntry& a = F.plan[u];
    const PlanEntry& b = F.published[u];
    if (std::memcmp(&a, &b, 12) != 0) return true;
    const float n = static_cast<float>(u) * F.spec.quantum;
    if (a.npieces && moved(a.cover_ms + n * now[0], b.cover_ms + n * F.pub_cost[0])) return true;
    if (moved(eager_line(now, static_cast<int64_t>(n)), eager_line(F.pub_cost, static_cast<int64_t>(n))))
      return true;
  }
  return false;
}

void GraphPlanner::hold_events(bool on) {
  std::lock_guard<std::mutex> lk(mu_);   // tick() queries under mu_: none is in flight after this
  events_held_ = on;
}

// ---- capture protocol ----

std::vector<GraphPlanner::Work> GraphPlanner::take_work() {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<Work> out;
  for (auto& kv : reqs_) {
    if (kv.second.w.type == Work::NeedRoom && !kv.second.taken) {
      kv.second.taken = true;
      out.push_back(kv.second.w);
    }
  }
  if (!out.empty()) pending_.fetch_sub(static_cast<uint8_t>(out.size()), std::memory_order_relaxed);
  return out;
}

GraphPlanner::Work GraphPlanner::room(uint32_t id, int64_t room_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = reqs_.find(id);
  Work out;
  out.type = Work::Refused;
  out.id = id;
  if (it == reqs_.end()) return out;
  Work& w = it->second.w;
  if (w.need_bytes <= room_bytes) {
    w.type = Work::Capture;
    return w;
  }
  // RETIRE only to make room (be7f0c1b): slots unused since their family's last
  // change first, then the least used; never a family's largest recording.
  // A family that records nothing while serving (spec.adapt false: the generic
  // decode graphs, `cuda_graph.CUDAGraphRunner.drop`; V4's verify graphs, see
  // the verify part in graph_planner.h) cannot take a recording back, and its executor refuses the
  // drop: the server stopped on that refusal on 1x B200 (`j8` after the quick set,
  // 2026-11-22).
  struct C { int f, s; uint32_t used; int64_t bytes; };
  std::vector<C> cand;
  for (size_t f = 0; f < fams_.size(); ++f) {
    const Fam& F = *fams_[f];
    if (!F.spec.adapt) continue;
    int top = -1;
    for (int s = 0; s < kMaxSlots; ++s)
      if (F.rec[s].rows && !F.rec[s].dropping && (top < 0 || F.rec[s].rows > F.rec[top].rows)) top = s;
    for (int s = 0; s < kMaxSlots; ++s) {
      const auto& r = F.rec[s];
      if (!r.rows || r.dropping || s == top) continue;
      cand.push_back({static_cast<int>(f), s, r.used, r.bytes});
    }
  }
  std::sort(cand.begin(), cand.end(), [](const C& a, const C& b) {
    return a.used != b.used ? a.used < b.used : a.bytes > b.bytes;
  });
  int64_t acc = room_bytes;
  size_t k = 0;
  while (k < cand.size() && acc < w.need_bytes) acc += std::max<int64_t>(0, cand[k++].bytes);
  Fam& F = *fams_[w.fam];
  if (acc < w.need_bytes) {
    const int32_t u = ceil_div(w.rows, F.spec.quantum);
    if (u < static_cast<int32_t>(F.blocked.size())) F.blocked[u] = 1;
    F.rec[w.slot].reserved = false;
    F.pending_req = 0;
    out = w;
    out.type = Work::Refused;
    reqs_.erase(it);
    ++stats_.refused;
    return out;
  }
  w.drops.clear();
  for (size_t i = 0; i < k; ++i) {
    fams_[cand[i].f]->rec[cand[i].s].dropping = true;
    rebuild(cand[i].f);
    w.drops.push_back({static_cast<uint8_t>(cand[i].f), static_cast<uint8_t>(cand[i].s)});
  }
  publish();   // the tables stop naming the drops at this version
  w.type = Work::DropThenCapture;
  w.after_version = version_;
  stats_.drops += k;
  return w;
}

void GraphPlanner::recording_ready(uint32_t id, bool ok, double capture_ms, double warm_ms,
                                   int64_t bytes, double pad_ms, double real_ms) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = reqs_.find(id);
  if (it == reqs_.end()) return;
  const Work w = it->second.w;
  reqs_.erase(it);
  Fam& F = *fams_[w.fam];
  F.pending_req = 0;
  auto& r = F.rec[w.slot];
  r.reserved = false;
  const int32_t u = ceil_div(w.rows, F.spec.quantum);
  const bool loading = !started();
  // bytes < 0 with !ok: the capture ran out of memory. That is a room refusal
  // found by trying, not a failed size: nothing is wrong with the recording.
  const bool no_room = !ok && bytes < 0;
  for (auto& wt : F.wants) {
    if (wt.rows != w.rows || wt.state == Fam::Want::Recorded || wt.state == Fam::Want::Failed)
      continue;
    // at load a raise is final for the size; an out-of-memory, or any failure while
    // serving, is as any refused request: blocked until the family's next change,
    // then the want may be asked for again
    wt.state = ok ? Fam::Want::Recorded
                  : ((loading && !no_room) ? Fam::Want::Failed : Fam::Want::NoRoom);
  }
  if (!ok) {
    if (u < static_cast<int32_t>(F.blocked.size())) F.blocked[u] = 1;
    if (loading && !no_room && u < static_cast<int32_t>(F.failed.size())) F.failed[u] = 1;
    if (no_room) ++stats_.refused;
    return;
  }
  r = Fam::Rec{};
  r.rows = w.rows;
  r.capture_ms = static_cast<float>(capture_ms);
  r.warm_ms = static_cast<float>(warm_ms);
  r.bytes = bytes;
  r.live_from = version_ + 1;
  if (capture_ms > 0) { F.cap_sum += capture_ms; ++F.cap_n; }
  if (bytes > 0) { F.bytes_sum += static_cast<double>(bytes); ++F.bytes_n; }
  const uint8_t s8 = w.slot;
  if (pad_ms > 0) F.fit.add(&s8, 1, 0, pad_ms);
  if (real_ms > 0) F.fit.add(&s8, 1, w.rows, real_ms);
  // a change: the next decision weighs the arrivals from here
  std::fill(F.count.begin(), F.count.end(), 0u);
  F.blocked = F.failed;
  for (auto& x : F.rec) x.used = 0;
  F.waste = 0.0;
  F.next_check = 0.0;
  ++stats_.captures;
  stats_.capture_ms += capture_ms;
  stats_.warm_ms += warm_ms;
  rebuild(w.fam);
  if (!loading) publish();   // before start() there is no table; start() publishes
}

// ---- load-time captures ----

void GraphPlanner::want(int fam, int32_t rows, int64_t need_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  if (fam < 0 || fam >= n_families()) throw std::out_of_range("GraphPlanner: no such family");
  if (rows <= 0 || rows > 0xFFFF) throw std::invalid_argument("GraphPlanner::want: rows out of range");
  Fam& F = *fams_[fam];
  for (auto& wt : F.wants)
    if (wt.rows == rows) {
      if (need_bytes > 0) wt.bytes = need_bytes;
      return;
    }
  Fam::Want wt;
  wt.rows = rows;
  wt.bytes = std::max<int64_t>(0, need_bytes);
  for (int s = 0; s < kMaxSlots; ++s)
    if (F.rec[s].rows == rows && !F.rec[s].dropping) wt.state = Fam::Want::Recorded;
  F.wants.push_back(wt);
}

std::vector<GraphPlanner::Work> GraphPlanner::load_next(int fam, int64_t room_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  if (fam < 0 || fam >= n_families()) throw std::out_of_range("GraphPlanner: no such family");
  Fam& F = *fams_[fam];
  std::vector<Work> out;
  if (F.pending_req) return out;
  if (!started()) fold_eager_seeds(F);
  rebuild(fam);                        // D and `known` from what is recorded so far
  if (started()) F.dirty = true;       // the planner thread still publishes what changed
  detail::BuildInput in;
  make_input(F, in);
  // traffic is unknown at load: one arrival per row count
  std::vector<uint32_t> ones(static_cast<size_t>(F.R) + 1, 1u);
  ones[0] = 0;
  const int64_t mean = F.bytes_n ? static_cast<int64_t>(F.bytes_sum / F.bytes_n) : 0;
  std::vector<int> cand;               // open wants that fit the room
  for (size_t i = 0; i < F.wants.size(); ++i) {
    auto& wt = F.wants[i];
    if (wt.state != Fam::Want::Open) continue;
    const int32_t u = ceil_div(wt.rows, F.spec.quantum);
    if (u < 1 || u > F.R || F.failed[u] || wt.rows > F.spec.max_rows) {
      wt.state = Fam::Want::Failed;
      continue;
    }
    const int64_t need = wt.bytes > 0 ? wt.bytes : mean;
    if (need > room_bytes) {
      wt.state = Fam::Want::NoRoom;
      Work r;
      r.type = Work::Refused;
      r.fam = static_cast<uint8_t>(fam);
      r.rows = wt.rows;
      r.need_bytes = need;
      r.why = kWhyRoom;
      out.push_back(r);
      ++stats_.refused;
      continue;
    }
    cand.push_back(static_cast<int>(i));
  }
  int best = -1;
  // with no eager price there is nothing to weigh a size against: every want that
  // fits records, largest first (a smaller capture reuses the larger's pool blocks)
  const bool weigh = kv_bytes_ >= 0 && in.eager[F.R] < detail::kInf;
  if (!weigh) {
    // every want that fits, the one that saves the most first
    double best_s = -1.0;
    for (int i : cand) {
      const auto& wt = F.wants[i];
      const int32_t u = ceil_div(wt.rows, F.spec.quantum);
      // D of a size not recorded: from the priced sizes, or the unpriced rule of
      // rebuild() (fewest replays, then least padding)
      const double D = F.known.empty() ? 1.0 + 1e-6 * wt.rows
                                       : static_cast<double>(detail::interp(F.known, wt.rows));
      const double s = detail::add_saving_with(in, ones, u, D);
      // ties (within rounding): more rows first, so a smaller graph can reuse a
      // larger one's blocks in a shared pool
      const double tol = 1e-9 * std::max(1.0, std::fabs(best_s));
      if (best < 0 || s > best_s + tol ||
          (std::fabs(s - best_s) <= tol && wt.rows > F.wants[best].rows)) {
        best = i;
        best_s = s;
      }
    }
  } else {
    // THE WORTH RULE (set_kv_bytes): smallest first, so every size is weighed
    // against the recorded smaller ones, with its D predicted from them
    std::sort(cand.begin(), cand.end(),
              [&F](int a, int b) { return F.wants[a].rows < F.wants[b].rows; });
    std::vector<double> c0;
    detail::cover_dp(in, 0, 0.0, c0);
    for (int i : cand) {
      auto& wt = F.wants[i];
      const int32_t u = ceil_div(wt.rows, F.spec.quantum);
      const double D = F.known.empty() ? prior_D(fam, wt.rows)
                                       : static_cast<double>(detail::interp(F.known, wt.rows));
      if (D < 0.0) {                   // no replay price yet: record it, its capture prices it
        best = i;
        break;
      }
      std::vector<double> c1;
      detail::cover_dp(in, u, D, c1);
      double S = 0.0, W0 = 0.0;
      for (int32_t v = 1; v <= F.R; ++v) {
        const double b0 = detail::plan_cost(in, c0, v);
        W0 += b0;
        S += b0 - detail::plan_cost(in, c1, v);
      }
      const int64_t need = wt.bytes > 0 ? wt.bytes : mean;
      const double sf = W0 > 0.0 && W0 < 1e299 ? S / W0 : 0.0;
      const double bf = kv_bytes_ > 0 ? static_cast<double>(need) / static_cast<double>(kv_bytes_) : 0.0;
      if (sf > 0.0 && S > 1e-9 * std::max(1.0, W0) && sf > bf) {
        best = i;
        break;
      }
      wt.state = Fam::Want::Deferred;
      Work r;
      r.type = Work::Refused;
      r.fam = static_cast<uint8_t>(fam);
      r.rows = wt.rows;
      r.need_bytes = need;
      r.why = (sf > 0.0 && S > 1e-9 * std::max(1.0, W0)) ? kWhyBytes : kWhySavesNothing;
      r.save_frac = static_cast<float>(sf);
      r.byte_frac = static_cast<float>(bf);
      out.push_back(r);
    }
  }
  if (best < 0) return out;
  int slot = -1;
  bool any = false;
  for (int s = 0; s < kMaxSlots; ++s) {
    if (F.rec[s].rows) any = true;
    else if (!F.rec[s].reserved && slot < 0) slot = s;
  }
  if (slot < 0) {                      // 64 recordings: nothing more fits the family
    F.wants[best].state = Fam::Want::Failed;
    return out;
  }
  Work w;
  w.type = Work::Capture;
  w.id = next_req_++;
  w.fam = static_cast<uint8_t>(fam);
  w.slot = static_cast<uint8_t>(slot);
  w.rows = F.wants[best].rows;
  w.need_bytes = F.wants[best].bytes > 0 ? F.wants[best].bytes : mean;
  w.warm = any ? 1 : 0;
  F.rec[slot].reserved = true;
  F.pending_req = w.id;
  F.wants[best].state = Fam::Want::InFlight;
  reqs_[w.id] = Req{w, true};          // taken: take_work() never hands it out
  ++stats_.requests;
  out.push_back(w);
  return out;
}

void GraphPlanner::set_kv_bytes(int64_t kv_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  kv_bytes_ = kv_bytes;
}

std::vector<GraphPlanner::Work> GraphPlanner::defer(int fam) {
  std::lock_guard<std::mutex> lk(mu_);
  if (fam < 0 || fam >= n_families()) throw std::out_of_range("GraphPlanner: no such family");
  Fam& F = *fams_[fam];
  std::vector<Work> out;
  for (auto& wt : F.wants) {
    if (wt.state != Fam::Want::Open) continue;
    wt.state = Fam::Want::Deferred;
    Work r;
    r.type = Work::Refused;
    r.fam = static_cast<uint8_t>(fam);
    r.rows = wt.rows;
    r.need_bytes = wt.bytes;
    r.why = kWhyUnreached;
    out.push_back(r);
  }
  return out;
}

// D of `rows` in a family that has priced nothing yet: the nearest wider family
// of the same kind that has (D grows with the context, so this errs high: a size
// is weighed as saving less than it will). -1 when none has.
double GraphPlanner::prior_D(int f, int32_t rows) const {
  const Fam& F = *fams_[f];
  const Fam* best = nullptr;
  for (size_t g = 0; g < fams_.size(); ++g) {
    const Fam& G = *fams_[g];
    if (static_cast<int>(g) == f || G.spec.kind != F.spec.kind || G.known.empty()) continue;
    if (G.spec.ctx_limit <= F.spec.ctx_limit) continue;
    if (!best || G.spec.ctx_limit < best->spec.ctx_limit) best = &G;
  }
  return best ? static_cast<double>(detail::interp(best->known, rows)) : -1.0;
}

void GraphPlanner::recording_dropped(int fam, int slot) {
  std::lock_guard<std::mutex> lk(mu_);
  if (fam < 0 || fam >= n_families() || slot < 0 || slot >= kMaxSlots) return;
  Fam& F = *fams_[fam];
  if (!F.rec[slot].dropping) return;
  F.fit.drop(slot);
  F.rec[slot] = Fam::Rec{};
  F.dirty = true;
}

// ---- introspection ----

PlanEntry GraphPlanner::plan(int fam, int32_t rows) const {
  PlanEntry e{};
  e.rec_up = kNone;
  std::memset(e.rec, kNone, sizeof e.rec);
  if (!started() || fam < 0 || fam >= n_families()) return e;
  const int32_t u = std::min(fams_[fam]->R, std::max(1, ceil_div(rows, fams_[fam]->spec.quantum)));
  const Table* t;
  uint32_t s;
  do {
    t = begin_read(&s);
    e = read_entry(t, first_[fam] + u);
  } while (!end_read(t, s));
  return e;
}

uint32_t GraphPlanner::version() const {
  const Table* t = cur_.load(std::memory_order_acquire);
  return t ? t->version.load(std::memory_order_relaxed) : 0;
}

int32_t GraphPlanner::slot_rows(int fam, int slot) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (fam < 0 || fam >= n_families() || slot < 0 || slot >= kMaxSlots) return 0;
  return fams_[fam]->rec[slot].rows;
}

GraphPlanner::Costs GraphPlanner::costs(int fam) const {
  std::lock_guard<std::mutex> lk(mu_);
  Costs c;
  if (fam < 0 || fam >= n_families()) return c;
  const Fam& F = *fams_[fam];
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (int s = 0; s < kMaxSlots; ++s) {
    if (!F.rec[s].rows || F.rec[s].dropping) continue;
    c.D.push_back({F.rec[s].rows, F.D[s]});
    const double x = F.rec[s].rows, y = F.D[s];
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  std::sort(c.D.begin(), c.D.end());
  const double m = static_cast<double>(c.D.size());
  const double det = m * sxx - sx * sx;
  if (c.D.size() >= 2 && det > 0) {
    c.p = static_cast<float>((m * sxy - sx * sy) / det);
    c.F = static_cast<float>((sy - c.p * sx) / m);
  } else if (c.D.size() == 1) {
    c.F = c.D[0].second;
  }
  c.rho = F.fit.rho;
  c.E0 = F.E0;
  c.Fe = F.Fe;
  c.a = F.a;
  c.n_graph = F.fit.n;
  c.n_floor = F.floor_n;
  c.n_line = F.line_n;
  c.cap_ms = cap_ms(F);
  return c;
}

GraphPlanner::Report GraphPlanner::report() const {
  std::lock_guard<std::mutex> lk(mu_);
  Report r = stats_;
  r.ring_full = ring_full_.load(std::memory_order_relaxed);
  for (auto& kv : routes_) r.routes.push_back(kv.second);
  for (size_t i = 0; i < dearer_.size(); ++i)
    r.dearer.push_back(dearer_[(dearer_n_ - dearer_.size() + i) % 64]);
  return r;
}

}  // namespace graphs
}  // namespace tnd

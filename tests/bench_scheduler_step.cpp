// Scheduler step timing (A2
// gate): the host time of schedule() + mark_scheduled_ahead() +
// commit_scheduled() ("schedule") and of update_from_output() ("fold") per
// step, at 32 / 128 / 512 running requests. Disabled by default; run with
//   ./tnd_paged_core_tests --gtest_also_run_disabled_tests \
//       --gtest_filter='SchedulerStepBench.*'
// It prints one line per (mode, requests): over repeats, the median and the
// smallest and largest mean step time, and the medians of the two parts. On
// Linux, where perf events are readable, it also prints the user-space
// instructions per step of each part (deterministic, unlike the times).
// TND_BENCH_MODE=<substring> and TND_BENCH_N=<n> run a subset.
// TND_BENCH_STEPS=<s> and TND_BENCH_REPEATS=<r> replace the 200 timed steps
// and the 15 repeats. For an instruction count, run one repeat at two step
// counts under `perf stat -e instructions:u` and divide the difference by the
// difference in steps: setup, warm-up and gtest cancel out.
//
// Modes:
//   sync K=0      overlap off, one-token rows, each step folded before the next
//   sync K=1      overlap off, verify rows, ragged fold (keeps 1 or 2)
//   overlap K=0   overlap on, plain rows, step k folded after step k+1 commits
//   overlap K=1   overlap on, verify rows scheduled ahead (needs
//                 SchedulerCore::set_spec_overlap_ok; skipped where it is absent)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "csrc/core/block_manager.h"
#include "csrc/core/scheduler_core.h"
#include <gtest/gtest.h>

namespace tnd {
namespace {

// set_spec_overlap_ok exists only after phase A2; the same file builds on the
// commit before it, where the overlap K=1 mode is skipped.
template <typename S>
auto enable_spec_overlap(S &s, int) -> decltype(s.set_spec_overlap_ok(true), bool()) {
  s.set_spec_overlap_ok(true);
  return true;
}
template <typename S> bool enable_spec_overlap(S &, long) { return false; }

struct Mode {
  const char *name;
  bool overlap;
  int32_t k;
};

constexpr int32_t kBlock = 128;
constexpr int kWarmSteps = 40;

// An environment override of a default count; unset or <= 0 keeps the default.
int env_count(const char *name, int fallback) {
  const char *v = std::getenv(name);
  const int n = v != nullptr ? std::atoi(v) : 0;
  return n > 0 ? n : fallback;
}
const int kTimedSteps = env_count("TND_BENCH_STEPS", 200);
const int kRepeats = env_count("TND_BENCH_REPEATS", 15);

using Clock = std::chrono::steady_clock;
double us(Clock::duration d) { return std::chrono::duration<double, std::micro>(d).count(); }

// The emitting rows of one schedule, ready to fold.
struct Pending {
  std::vector<uint64_t> ids;
  std::vector<int32_t> counts, offsets, toks;
  std::unique_ptr<bool[]> fin;

  void capture(const ScheduleResult &s, int step) {
    ids.clear();
    counts.clear();
    for (int32_t i = 0; i < s.num_scheduled; ++i) {
      if (!s.emits_token[i])
        continue;
      ids.push_back(s.req_ids[i]);
      counts.push_back(s.spec_k[i] > 0 ? 1 + (step + i) % 2 : 1);
    }
    offsets.assign(ids.size() + 1, 0);
    for (size_t j = 0; j < ids.size(); ++j)
      offsets[j + 1] = offsets[j] + counts[j];
    toks.assign(offsets.back(), 7);
    fin = std::make_unique<bool[]>(ids.size() + 1);
    std::fill(fin.get(), fin.get() + ids.size() + 1, false);
  }

  ModelOutput output(bool ragged) const {
    ModelOutput out{static_cast<int32_t>(ids.size()), ids.data(), nullptr,
                    toks.data(), fin.get()};
    out.accepted_counts = ragged ? counts.data() : nullptr;
    out.new_token_ids_offset = ragged ? offsets.data() : nullptr;
    return out;
  }
};

struct StepTime {
  double schedule_us = 0.0, fold_us = 0.0;
  double schedule_ins = 0.0, fold_ins = 0.0; // 0 where not countable
};

// User-space instructions retired by this thread, from a perf event. Reads 0
// when the event cannot be opened (not Linux, or perf events not allowed).
class InstructionCounter {
public:
  InstructionCounter() {
#ifdef __linux__
    perf_event_attr a{};
    a.type = PERF_TYPE_HARDWARE;
    a.size = sizeof(a);
    a.config = PERF_COUNT_HW_INSTRUCTIONS;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    fd_ = static_cast<int>(syscall(__NR_perf_event_open, &a, 0, -1, -1, 0));
#endif
  }
  ~InstructionCounter() {
#ifdef __linux__
    if (fd_ >= 0)
      close(fd_);
#endif
  }
  InstructionCounter(const InstructionCounter &) = delete;
  InstructionCounter &operator=(const InstructionCounter &) = delete;
  double read() const {
    uint64_t v = 0;
#ifdef __linux__
    if (fd_ < 0 || ::read(fd_, &v, sizeof(v)) != static_cast<ssize_t>(sizeof(v)))
      v = 0;
#endif
    return static_cast<double>(v);
  }

private:
  int fd_ = -1;
};

// One scheduler with n running requests in mode m, stepped the way its driver
// steps it: the sync loop folds each step at once, the async loop one step
// late.
class Driver {
public:
  Driver(const Mode &m, int32_t n)
      : mode_(m), mgr_(8192, kBlock, n + 8, /*enable_caching=*/true),
        sched_(mgr_, /*max_batched=*/16384, n, kBlock, true, 64) {
    sched_.set_overlap_mode(m.overlap);
    // Before the first drafting request: the setter asserts that none exists.
    ready_ = !(m.overlap && m.k > 0) || enable_spec_overlap(sched_, 0);
    std::vector<int32_t> prompt(64);
    for (int32_t i = 0; i < 64; ++i)
      prompt[i] = i + 3;
    for (int32_t r = 0; r < n; ++r) {
      prompt[0] = r + 1000; // distinct prompts: no prefix sharing
      sched_.add_request(static_cast<uint64_t>(r + 1), prompt.data(), 64,
                         100000, TaskType::GENERATE, nullptr, m.k);
    }
  }

  // False when the mode needs set_spec_overlap_ok and it does not exist.
  bool ready() const { return ready_; }

  void step(int index, StepTime &t) {
    const double i0 = ins_.read();
    const auto t0 = Clock::now();
    const ScheduleResult &s = sched_.schedule();
    if (mode_.overlap) {
      sched_.mark_scheduled_ahead();
      sched_.commit_scheduled();
    }
    const auto t1 = Clock::now();
    const double i1 = ins_.read();
    cur_.capture(s, index);
    const ModelOutput out = (mode_.overlap ? prev_ : cur_).output(mode_.k > 0);
    const double i2 = ins_.read();
    const auto t2 = Clock::now();
    if (!mode_.overlap || index > 0)
      sched_.update_from_output(out);
    const auto t3 = Clock::now();
    const double i3 = ins_.read();
    t.schedule_ins += i1 - i0;
    t.fold_ins += i3 - i2;
    if (mode_.overlap)
      std::swap(prev_, cur_);
    t.schedule_us += us(t1 - t0);
    t.fold_us += us(t3 - t2);
  }

  int32_t running() const { return sched_.num_running(); }

private:
  Mode mode_;
  BlockManager mgr_;
  SchedulerCore sched_;
  bool ready_ = true;
  Pending prev_, cur_;
  InstructionCounter ins_;
};

// Mean host time per step over kTimedSteps steps; schedule_us < 0 = skipped.
StepTime run_once(const Mode &m, int32_t n) {
  Driver d(m, n);
  if (!d.ready())
    return StepTime{-1.0, 0.0};
  StepTime warm, t;
  for (int step = 0; step < kWarmSteps; ++step)
    d.step(step, warm);
  for (int step = kWarmSteps; step < kWarmSteps + kTimedSteps; ++step)
    d.step(step, t);
  EXPECT_EQ(d.running(), n);
  return StepTime{t.schedule_us / kTimedSteps, t.fold_us / kTimedSteps,
                  t.schedule_ins / kTimedSteps, t.fold_ins / kTimedSteps};
}

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

bool selected(const Mode &m, int32_t n) {
  const char *mode_filter = std::getenv("TND_BENCH_MODE");
  const char *n_filter = std::getenv("TND_BENCH_N");
  const bool mode_ok = mode_filter == nullptr || std::strstr(m.name, mode_filter);
  return mode_ok && (n_filter == nullptr || std::atoi(n_filter) == n);
}

void report(const Mode &m, int32_t n) {
  std::vector<double> total, sched_part, fold_part, sched_ins, fold_ins;
  for (int r = 0; r < kRepeats; ++r) {
    const StepTime t = run_once(m, n);
    if (t.schedule_us < 0) {
      std::printf("BENCH %-12s n=%3d  skipped (no set_spec_overlap_ok)\n", m.name, n);
      return;
    }
    total.push_back(t.schedule_us + t.fold_us);
    sched_part.push_back(t.schedule_us);
    fold_part.push_back(t.fold_us);
    sched_ins.push_back(t.schedule_ins);
    fold_ins.push_back(t.fold_ins);
  }
  const auto [lo, hi] = std::minmax_element(total.begin(), total.end());
  std::printf("BENCH %-12s n=%3d  median %7.2f us/step  min %7.2f  max %7.2f"
              "  | schedule %7.2f  fold %7.2f  (%d x %d steps)\n",
              m.name, n, median_of(total), *lo, *hi, median_of(sched_part),
              median_of(fold_part), kRepeats, kTimedSteps);
  if (median_of(sched_ins) > 0.0)
    std::printf("BENCH %-12s n=%3d  instructions/step  schedule %10.1f  fold %10.1f\n",
                m.name, n, median_of(sched_ins), median_of(fold_ins));
}

TEST(SchedulerStepBench, DISABLED_ScheduleCommitFoldPerStep) {
  std::printf("BENCH sizeof(RequestState) = %zu bytes\n", sizeof(RequestState));
  const Mode modes[] = {{"sync K=0", false, 0},
                        {"sync K=1", false, 1},
                        {"overlap K=0", true, 0},
                        {"overlap K=1", true, 1}};
  for (const Mode &m : modes)
    for (const int32_t n : {32, 128, 512})
      if (selected(m, n))
        report(m, n);
}

// A priority head that no victim set can admit (plan-2026-11-26 #1090 fix,
// second review). 64 running requests of 2,000 blocks each (block 16, pool
// 130,000, caching off), 32 of them at value 5 and 32 at value 0. A head of
// 70,000 blocks waits: freeing every value-5 victim gives 2,000 + 64,000
// blocks, so it can never be admitted. Each step schedules and folds one
// token for every running row. `head_class` 1 makes the 32 value-5 requests
// eligible victims; 6 makes none eligible (the loop breaks before the check).
// Run with
//   ./tnd_paged_core_tests --gtest_also_run_disabled_tests \
//       --gtest_filter='SchedulerStepBench.DISABLED_StuckPriorityHead*'
double stuck_head_step_us(int32_t head_class) {
  constexpr int32_t kBlk = 16, kPer = 2000, kRun = 64, kHead = 70000;
  constexpr int32_t kPool = kRun * kPer + 2000;
  BlockManager bm(kPool, kBlk, 128, false);
  SchedulerCore s(bm, 1 << 21, 128, kBlk, false, kHead + 8);
  std::vector<int32_t> t(static_cast<size_t>(kHead) * kBlk);
  for (size_t i = 0; i < t.size(); ++i)
    t[i] = static_cast<int32_t>(i % 30000) + 1;
  for (int32_t i = 0; i < kRun; ++i)
    s.add_request(i + 1, t.data(), kPer * kBlk, 1 << 20, TaskType::GENERATE, nullptr, 0, 0,
                  0, /*eos_floor=*/0, /*deadline_ms=*/0, i < kRun / 2 ? 5 : 0);
  std::vector<uint64_t> ids;
  std::vector<int32_t> tok;
  std::unique_ptr<bool[]> fin(new bool[kRun + 1]());
  auto fold = [&](const ScheduleResult &r) {
    ids.assign(r.req_ids.begin(), r.req_ids.begin() + r.num_scheduled);
    tok.assign(r.num_scheduled, 7);
    ModelOutput out{r.num_scheduled, ids.data(), nullptr, tok.data(), fin.get()};
    s.update_from_output(out);
  };
  for (int k = 0; k < 4 && s.num_running() < kRun; ++k)
    fold(s.schedule());
  EXPECT_EQ(s.num_running(), kRun);
  s.add_request(1000, t.data(), kHead * kBlk, 8, TaskType::GENERATE, nullptr, 0, 0, 0,
                /*eos_floor=*/0, /*deadline_ms=*/0, head_class);
  for (int k = 0; k < 4; ++k)
    fold(s.schedule());
  const auto t0 = Clock::now();
  for (int k = 0; k < kTimedSteps; ++k)
    fold(s.schedule());
  const double per = us(Clock::now() - t0) / kTimedSteps;
  EXPECT_EQ(s.num_running(), kRun);
  EXPECT_EQ(s.get_request(1000).status, RequestState::WAITING);
  return per;
}

TEST(SchedulerStepBench, DISABLED_StuckPriorityHeadPerStep) {
  for (const int32_t cls : {1, 6}) {
    std::vector<double> v;
    for (int r = 0; r < 5; ++r)
      v.push_back(stuck_head_step_us(cls));
    const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
    std::printf("BENCH stuck-head class=%d  median %7.2f us/step  min %7.2f  max %7.2f"
                "  (5 x %d steps, schedule+fold)\n",
                cls, median_of(v), *lo, *hi, kTimedSteps);
  }
}

} // namespace
} // namespace tnd
